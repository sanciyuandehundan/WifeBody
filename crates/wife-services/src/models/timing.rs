//! Opt-in local numeric timing logger. Writes nothing when no directory is set; never records transcripts, characters, device IDs, prompts, or audio.
use parking_lot::Mutex;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct Trace {
    start: Instant,
    run: String,
    file: Mutex<File>,
}

fn trace() -> Option<&'static Trace> {
    static OUTPUT: OnceLock<Option<Trace>> = OnceLock::new();
    OUTPUT
        .get_or_init(|| {
            let dir = PathBuf::from(std::env::var_os("WIFE_TIMING_DIR")?);
            if !dir.is_absolute() || !dir.is_dir() {
                return None;
            }
            let file = OpenOptions::new().create(true).append(true).open(dir.join("turns.jsonl")).ok()?;
            let tick = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_millis();
            Some(Trace {
                start: Instant::now(),
                run: format!("{tick}-{}", std::process::id()),
                file: Mutex::new(file),
            })
        })
        .as_ref()
}

/// Monotonic timestamps carried by the same pulse as the accepted
/// utterance. The turn ID does not exist yet on the capture thread.
/// No device, text or session data crosses into the trace.
#[derive(Clone, Copy, Debug)]
pub struct VoiceTiming {
    segment: u64,
    last_vad: Option<u64>,
    check: Option<u64>,
    endpoint: u64,
    queued: Option<u64>,
}

impl VoiceTiming {
    pub(crate) fn at_endpoint(
        packet: Option<u64>, last_vad: Option<u64>, check: Option<u64>,
    ) -> Option<Self> {
        Some(Self {
            segment: packet?,
            last_vad,
            check,
            endpoint: now()?,
            queued: None,
        })
    }

    /// A complete mobile segment has no local microphone clock.
    pub(crate) fn segment() -> Option<Self> {
        Self::at_endpoint(now(), None, None)
    }

    pub(crate) fn enqueue(mut self) -> Self {
        self.queued = now();
        self
    }

    pub(crate) fn record(self, turn: i64) {
        at(turn, "audio_last_vad", "", self.last_vad);
        at(turn, "audio_segment", "", Some(self.segment));
        at(turn, "audio_check", "", self.check);
        at(turn, "audio_endpoint", "", Some(self.endpoint));
        at(turn, "audio_queued", "", self.queued);
    }
}

/// Offset the read time by samples remaining in the same capture packet,
/// including an incomplete trailing frame. VAD execution time is excluded.
pub(crate) fn frame_end(packet_us: u64, remaining: usize, rate: usize) -> u64 {
    packet_us.saturating_sub((remaining as u64 * 1_000_000) / rate as u64)
}

#[cfg(test)]
#[test]
fn capture_clock_keeps_the_incomplete_tail_and_saturates_at_start() {
    assert_eq!(frame_end(91_000, 512 + 128, 16_000), 51_000);
    assert_eq!(frame_end(91_000, 128, 16_000), 83_000);
    assert_eq!(frame_end(10_000, 512, 16_000), 0);
}

// The synchronous native call runs on the caller thread. No turn identity
// is inherited by a background branch, cloud worker or speculative input.
thread_local! {
    static ACTIVE: std::cell::Cell<Option<i64>> = const { std::cell::Cell::new(None) };
}

pub fn with_model_turn<T>(turn: i64, f: impl FnOnce() -> T) -> T {
    if trace().is_none() { return f(); }
    struct Restore(Option<i64>);
    impl Drop for Restore {
        fn drop(&mut self) { ACTIVE.set(self.0); }
    }
    let _guard = Restore(ACTIVE.replace(Some(turn)));
    f()
}

#[cfg(not(cpu_only))]
pub(crate) fn model_stage(event: &'static str) {
    if let Some(turn) = ACTIVE.get() { mark(turn, event, "local"); }
}

pub fn since_start(at: Instant) -> Option<u64> {
    trace().map(|t| at.saturating_duration_since(t.start).as_micros() as u64)
}

pub(crate) fn now() -> Option<u64> {
    trace().map(|t| t.start.elapsed().as_micros() as u64)
}

pub(crate) fn at(turn: i64, event: &'static str, status: &'static str, us: Option<u64>) {
    let (Some(t), Some(us)) = (trace(), us) else { return };
    let row = serde_json::json!({"run":t.run,"turn":turn,"event":event,"status":status,"us":us});
    let _ = writeln!(t.file.lock(), "{row}");
}

pub(crate) fn mark(turn: i64, event: &'static str, status: &'static str) {
    at(turn, event, status, now());
}
