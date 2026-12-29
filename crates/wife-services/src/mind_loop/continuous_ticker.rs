//! Layer 3 (`mind_loop/continuous_ticker`): Dedicated 20Hz single-owner OS-thread ticker
//! for Arch-8 `ContinuousMindEngine` plus lock-free telemetry and async `.w4tl` binary
//! timeline recorder with strict byte-cap rolling rotation.
//!
//! Guarantees:
//! - Single-owner `ContinuousMindEngine` inside the 20Hz thread (ZERO `Mutex` contention on the
//!   hot loop; epoch resets, weight reloads, and channel purges arrive via bounded channel).
//! - Lock-free consumption of `SpatiotemporalWorld::take_continuous_scalars()` and
//!   `BrainClient::last_gdn_surprise_drift()` (zero SQLite, zero ONNX, zero VRAM).
//! - Continuous monotonic `Instant::elapsed()` stepping even across hours of total silence.
//! - Non-blocking `try_send` of scalar-only `TimelineFrame`s to the dedicated `.w4tl` writer
//!   thread (RAM-only camera policy: zero pixels, zero PII).
//! - Deterministic `stop()` / `Drop` joining both ticker and recorder threads cleanly.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use chrono::Datelike;
use wife_continuous::kinematic::{
    encode_timeline_bytes, TimelineFrame, W4TL_FOOTER_BYTES, W4TL_FRAME_BYTES, W4TL_HEADER_BYTES,
};
use wife_continuous::{
    ChannelId, ChannelManifest, ContinuousMindEngine, ContinuousMindWeights, ContinuousSnapshot,
    ContinuousStepInput, ExpressionAction, FastWeightSummaryRecord, PlantContext, NUM_EMOTION_DIMS,
};
use wife_infer::arch7_seka::{ANTI_ASSISTANT_AXIS, JA_LOCK_AXIS};
use wife_mind::brain::BrainClient;

use crate::mind_loop::continuous_bridge::{
    AtomicMindPhase, MindPhase, WAVEOUT_RING_HORIZON_MS,
};
use crate::senses::spatiotemporal::SpatiotemporalWorld;

pub const DEFAULT_TICK_INTERVAL_MS: u64 = 50;
pub const DEFAULT_W4TL_MAX_FILE_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_W4TL_MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_W4TL_MAX_ROLLING_FILES: usize = 512;
pub const DEFAULT_W4TL_CHANNEL_CAPACITY: usize = 512;
pub const DEFAULT_COMMAND_CHANNEL_CAPACITY: usize = 64;
pub const DEFAULT_W4TL_FILE_PREFIX: &str = "timeline";

fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn local_day_yyyymmdd() -> u32 {
    let d = chrono::Local::now().date_naive();
    (d.year().max(0) as u32) * 10_000 + d.month() * 100 + d.day()
}

fn sanitize_ascii_prefix(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(32)
        .collect();
    if clean.is_empty() {
        DEFAULT_W4TL_FILE_PREFIX.to_string()
    } else {
        clean
    }
}

/// Operating mode of `ContinuousMindTicker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ContinuousTickerMode {
    /// Trained `.w4cm` weights active: full 20Hz neural stepping pushing EMA-smoothed 16D live
    /// emotions and `.w4cv v2` axes into `BrainClient` plus hysteresis callbacks and `.w4tl`.
    #[default]
    TrainedNeural = 0,
    /// No trained `.w4cm` weights present yet: deterministic baseline stepping for pure-scalar
    /// `.w4tl` kinematic recording and wait-free telemetry without mutating `BrainClient` live
    /// emotions or `.w4cv v2` steering axes with untrained random weights.
    ScalarCaptureOnly = 1,
}

impl ContinuousTickerMode {
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::ScalarCaptureOnly,
            _ => Self::TrainedNeural,
        }
    }
}

/// Configuration for the dedicated background `.w4tl` binary timeline recorder.
/// Writes each bounded daily segment once on rotation (strict O(N) SSD writes) plus final tail
/// flush on explicit `flush_recorder()`, day rollover, `Shutdown`, or sender disconnect.
#[derive(Debug, Clone)]
pub struct TimelineRecorderConfig {
    pub dir: PathBuf,
    pub file_prefix: String,
    pub max_file_bytes: usize,
    pub max_total_bytes: u64,
    pub max_rolling_files: usize,
    pub channel_capacity: usize,
}

impl TimelineRecorderConfig {
    pub fn with_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            file_prefix: DEFAULT_W4TL_FILE_PREFIX.to_string(),
            max_file_bytes: DEFAULT_W4TL_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_W4TL_MAX_TOTAL_BYTES,
            max_rolling_files: DEFAULT_W4TL_MAX_ROLLING_FILES,
            channel_capacity: DEFAULT_W4TL_CHANNEL_CAPACITY,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let min_bytes = W4TL_HEADER_BYTES + W4TL_FRAME_BYTES + W4TL_FOOTER_BYTES;
        ensure!(
            self.max_file_bytes >= min_bytes,
            "w4tl max_file_bytes ({}) must be >= {min_bytes} (1 frame + header/footer)",
            self.max_file_bytes
        );
        ensure!(
            self.max_total_bytes >= self.max_file_bytes as u64,
            "w4tl max_total_bytes ({}) must be >= max_file_bytes ({})",
            self.max_total_bytes,
            self.max_file_bytes
        );
        ensure!(
            self.max_rolling_files >= 1,
            "w4tl max_rolling_files must be >= 1"
        );
        ensure!(
            self.channel_capacity >= 1,
            "w4tl channel_capacity must be >= 1"
        );
        Ok(())
    }

    fn max_frames_per_file(&self) -> usize {
        let overhead = W4TL_HEADER_BYTES + W4TL_FOOTER_BYTES;
        (self.max_file_bytes.saturating_sub(overhead) / W4TL_FRAME_BYTES).max(1)
    }
}

/// Configuration for `ContinuousMindTicker` (20Hz default, hysteresis thresholds, optional `.w4tl`).
#[derive(Debug, Clone)]
pub struct ContinuousTickerConfig {
    pub tick_interval: Duration,
    pub initial_epoch: u64,
    pub timeline_ring_capacity: usize,
    pub emotion_ema_alpha: f32,
    pub overdue_trigger_threshold: f32,
    pub overdue_reset_threshold: f32,
    pub overdue_cooldown: Duration,
    pub directive_min_dwell: Duration,
    pub mode: ContinuousTickerMode,
    pub recorder: Option<TimelineRecorderConfig>,
}

impl Default for ContinuousTickerConfig {
    fn default() -> Self {
        Self {
            tick_interval: Duration::from_millis(DEFAULT_TICK_INTERVAL_MS),
            initial_epoch: 1,
            timeline_ring_capacity: 1200,
            emotion_ema_alpha: 0.35,
            overdue_trigger_threshold: 0.85,
            overdue_reset_threshold: 0.40,
            overdue_cooldown: Duration::from_secs(60),
            directive_min_dwell: Duration::from_millis(200),
            mode: ContinuousTickerMode::TrainedNeural,
            recorder: None,
        }
    }
}

impl ContinuousTickerConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.tick_interval.is_zero(),
            "continuous ticker interval must be non-zero"
        );
        ensure!(
            self.emotion_ema_alpha.is_finite()
                && self.emotion_ema_alpha > 0.0
                && self.emotion_ema_alpha <= 1.0,
            "emotion_ema_alpha must be in (0.0, 1.0]"
        );
        ensure!(
            self.overdue_trigger_threshold.is_finite()
                && self.overdue_reset_threshold.is_finite()
                && self.overdue_reset_threshold <= self.overdue_trigger_threshold
                && self.overdue_trigger_threshold <= 1.0
                && self.overdue_reset_threshold >= 0.0,
            "invalid overdue hysteresis thresholds"
        );
        if let Some(ref rec) = self.recorder {
            rec.validate()?;
        }
        Ok(())
    }
}

/// Event emitted when continuous hazard non-occurrence (`1 - S(t)`) crosses the overdue threshold
/// under hysteresis and cooldown protection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverdueSilenceEvent {
    pub epoch: u64,
    pub tick_count: u64,
    pub wait_elapsed_secs: f32,
    pub survival_prob: f32,
    pub overdue_surprise: f32,
    pub gdn_surprise_drift: f32,
}

/// Event emitted when the delay-aware 7-action expression policy selects a non-`Continue`
/// directive (with dwell hysteresis; emergency `Stop` fires with zero dwell delay).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpressionDirectiveEvent {
    pub epoch: u64,
    pub tick_count: u64,
    pub phase: MindPhase,
    pub action: ExpressionAction,
    pub surprise_scalar: f32,
    pub gdn_surprise_drift: f32,
    pub overdue_surprise: f32,
}

/// Optional callbacks invoked by the 20Hz ticker when hysteresis thresholds trigger.
/// Callbacks should remain lightweight (e.g., non-blocking inbox push) to keep tick latency sub-ms.
#[derive(Default, Clone)]
pub struct ContinuousTickerCallbacks {
    pub on_overdue_silence: Option<Arc<dyn Fn(OverdueSilenceEvent) + Send + Sync>>,
    pub on_expression_directive: Option<Arc<dyn Fn(ExpressionDirectiveEvent) + Send + Sync>>,
}

/// External lock-free dependencies injected into `ContinuousMindTicker::spawn`.
#[derive(Clone)]
pub struct ContinuousTickerDeps {
    pub world: Arc<SpatiotemporalWorld>,
    pub brain: Arc<dyn BrainClient>,
    pub phase: Arc<AtomicMindPhase>,
    pub tts_speaking: Arc<AtomicBool>,
    pub callbacks: ContinuousTickerCallbacks,
}

/// Wait-free telemetry snapshot published atomically at the end of every 20Hz tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousTelemetrySnapshot {
    pub epoch: u64,
    pub tick_count: u64,
    pub action: ExpressionAction,
    pub hazard_survival: f32,
    pub overdue_surprise: f32,
    pub fast_weight_norm: f32,
    pub gdn_surprise_drift: f32,
    pub last_tick_us: u64,
    pub max_tick_us: u64,
    pub recorder_dropped_frames: u64,
}

impl Default for ContinuousTelemetrySnapshot {
    fn default() -> Self {
        Self {
            epoch: 0,
            tick_count: 0,
            action: ExpressionAction::Continue,
            hazard_survival: 1.0,
            overdue_surprise: 0.0,
            fast_weight_norm: 0.0,
            gdn_surprise_drift: 0.0,
            last_tick_us: 0,
            max_tick_us: 0,
            recorder_dropped_frames: 0,
        }
    }
}

struct AtomicContinuousTelemetry {
    epoch: AtomicU64,
    tick_count: AtomicU64,
    action: AtomicU8,
    hazard_survival_bits: AtomicU32,
    overdue_surprise_bits: AtomicU32,
    fast_weight_norm_bits: AtomicU32,
    gdn_surprise_drift_bits: AtomicU32,
    last_tick_us: AtomicU64,
    max_tick_us: AtomicU64,
    recorder_dropped_frames: AtomicU64,
}

impl AtomicContinuousTelemetry {
    fn new(epoch: u64) -> Self {
        Self {
            epoch: AtomicU64::new(epoch),
            tick_count: AtomicU64::new(0),
            action: AtomicU8::new(ExpressionAction::Continue.index() as u8),
            hazard_survival_bits: AtomicU32::new(1.0f32.to_bits()),
            overdue_surprise_bits: AtomicU32::new(0.0f32.to_bits()),
            fast_weight_norm_bits: AtomicU32::new(0.0f32.to_bits()),
            gdn_surprise_drift_bits: AtomicU32::new(0.0f32.to_bits()),
            last_tick_us: AtomicU64::new(0),
            max_tick_us: AtomicU64::new(0),
            recorder_dropped_frames: AtomicU64::new(0),
        }
    }

    fn store_tick(&self, snap: &ContinuousSnapshot, gdn_drift: f32, tick_us: u64) {
        self.epoch.store(snap.epoch, Ordering::Release);
        self.tick_count.store(snap.tick_count, Ordering::Release);
        self.action
            .store(snap.action.index() as u8, Ordering::Release);
        self.hazard_survival_bits
            .store(snap.hazard.survival_prob.to_bits(), Ordering::Release);
        let overdue = (1.0 - snap.hazard.survival_prob).clamp(0.0, 1.0);
        self.overdue_surprise_bits
            .store(overdue.to_bits(), Ordering::Release);
        self.fast_weight_norm_bits
            .store(snap.fw_frobenius_norm.to_bits(), Ordering::Release);
        self.gdn_surprise_drift_bits
            .store(gdn_drift.to_bits(), Ordering::Release);
        self.last_tick_us.store(tick_us, Ordering::Release);
        self.max_tick_us.fetch_max(tick_us, Ordering::AcqRel);
    }

    fn note_dropped_frame(&self) {
        self.recorder_dropped_frames.fetch_add(1, Ordering::Relaxed);
    }

    fn load(&self) -> ContinuousTelemetrySnapshot {
        let action_idx = self.action.load(Ordering::Acquire) as usize;
        ContinuousTelemetrySnapshot {
            epoch: self.epoch.load(Ordering::Acquire),
            tick_count: self.tick_count.load(Ordering::Acquire),
            action: ExpressionAction::from_index(action_idx)
                .unwrap_or(ExpressionAction::Continue),
            hazard_survival: f32::from_bits(self.hazard_survival_bits.load(Ordering::Acquire)),
            overdue_surprise: f32::from_bits(self.overdue_surprise_bits.load(Ordering::Acquire)),
            fast_weight_norm: f32::from_bits(self.fast_weight_norm_bits.load(Ordering::Acquire)),
            gdn_surprise_drift: f32::from_bits(
                self.gdn_surprise_drift_bits.load(Ordering::Acquire),
            ),
            last_tick_us: self.last_tick_us.load(Ordering::Acquire),
            max_tick_us: self.max_tick_us.load(Ordering::Acquire),
            recorder_dropped_frames: self.recorder_dropped_frames.load(Ordering::Acquire),
        }
    }
}

static RECORDER_PROBE_SEQ: AtomicU64 = AtomicU64::new(0);

fn probe_dir_writable(dir: &Path) -> Result<()> {
    let seq = RECORDER_PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe = dir.join(format!(
        ".wife_w4tl_probe_{}_{}.tmp",
        std::process::id(),
        seq
    ));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .with_context(|| format!("w4tl timeline recorder dir is not writable: {}", dir.display()))?;
    drop(file);
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

enum RecorderMsg {
    Frame(TimelineFrame),
    Flush(Option<SyncSender<bool>>),
    Shutdown,
}

struct AsyncTimelineRecorderHandle {
    tx: Option<SyncSender<RecorderMsg>>,
    join: Option<JoinHandle<()>>,
}

impl AsyncTimelineRecorderHandle {
    fn spawn(cfg: TimelineRecorderConfig) -> Result<Self> {
        cfg.validate()?;
        std::fs::create_dir_all(&cfg.dir).with_context(|| {
            format!(
                "failed to create w4tl timeline recorder dir {}",
                cfg.dir.display()
            )
        })?;
        probe_dir_writable(&cfg.dir)?;
        let (tx, rx) = mpsc::sync_channel::<RecorderMsg>(cfg.channel_capacity);
        let join = thread::Builder::new()
            .name("wife-w4tl-recorder".to_string())
            .spawn(move || recorder_worker_loop(cfg, rx))
            .context("failed to spawn wife-w4tl-recorder thread")?;
        Ok(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    #[inline]
    fn try_send_frame(&self, frame: TimelineFrame) -> bool {
        let Some(ref tx) = self.tx else {
            return false;
        };
        match tx.try_send(RecorderMsg::Frame(frame)) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    fn flush_blocking(&self, timeout: Duration) -> bool {
        let Some(ref tx) = self.tx else {
            return false;
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel::<bool>(1);
        if tx.send(RecorderMsg::Flush(Some(ack_tx))).is_err() {
            return false;
        }
        ack_rx.recv_timeout(timeout).unwrap_or(false)
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.tx.take() {
            // Try explicit shutdown first; dropping `tx` guarantees `rx.recv()` exits cleanly
            // even if the bounded channel was saturated.
            let _ = tx.try_send(RecorderMsg::Shutdown);
            drop(tx);
        }
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AsyncTimelineRecorderHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Metadata for one persisted `.w4tl` timeline segment on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimelineSegmentEntry {
    pub day_yyyymmdd: u32,
    pub seq: u64,
    pub size_bytes: u64,
    pub path: PathBuf,
}

struct SegmentWriteTarget<'a> {
    dir: &'a Path,
    prefix: &'a str,
    day_yyyymmdd: u32,
    seq: u64,
}

fn recorder_worker_loop(cfg: TimelineRecorderConfig, rx: mpsc::Receiver<RecorderMsg>) {
    let prefix = sanitize_ascii_prefix(&cfg.file_prefix);
    let max_frames = cfg.max_frames_per_file();
    let manifest_hash = ChannelManifest::locked_v1().fnv64;
    prune_timeline_segments(&cfg.dir, &prefix, cfg.max_rolling_files, cfg.max_total_bytes);
    let mut current_day = local_day_yyyymmdd();
    let mut seq: u64 = find_next_daily_seq(&cfg.dir, &prefix, current_day);
    let mut active_frames: Vec<TimelineFrame> = Vec::with_capacity(max_frames.min(4096));
    let mut dirty = false;

    while let Ok(msg) = rx.recv() {
        match msg {
            RecorderMsg::Frame(frame) => {
                let day_now = local_day_yyyymmdd();
                if day_now != current_day {
                    if dirty && !active_frames.is_empty() {
                        let target = SegmentWriteTarget {
                            dir: &cfg.dir,
                            prefix: &prefix,
                            day_yyyymmdd: current_day,
                            seq,
                        };
                        if let Err(err) =
                            write_segment_atomic(&target, &active_frames, manifest_hash)
                        {
                            tracing::warn!(%err, day = current_day, seq, "w4tl day rollover write failed");
                        } else {
                            prune_timeline_segments(
                                &cfg.dir,
                                &prefix,
                                cfg.max_rolling_files,
                                cfg.max_total_bytes,
                            );
                        }
                    }
                    active_frames.clear();
                    current_day = day_now;
                    seq = find_next_daily_seq(&cfg.dir, &prefix, current_day);
                }
                active_frames.push(frame);
                dirty = true;
                if active_frames.len() >= max_frames {
                    let target = SegmentWriteTarget {
                        dir: &cfg.dir,
                        prefix: &prefix,
                        day_yyyymmdd: current_day,
                        seq,
                    };
                    if let Err(err) = write_segment_atomic(&target, &active_frames, manifest_hash) {
                        tracing::warn!(%err, day = current_day, seq, "w4tl segment rotation write failed");
                    } else {
                        prune_timeline_segments(
                            &cfg.dir,
                            &prefix,
                            cfg.max_rolling_files,
                            cfg.max_total_bytes,
                        );
                        seq = seq.saturating_add(1);
                    }
                    active_frames.clear();
                    dirty = false;
                }
            }
            RecorderMsg::Flush(ack) => {
                let mut ok = true;
                if dirty && !active_frames.is_empty() {
                    let target = SegmentWriteTarget {
                        dir: &cfg.dir,
                        prefix: &prefix,
                        day_yyyymmdd: current_day,
                        seq,
                    };
                    if let Err(err) = write_segment_atomic(&target, &active_frames, manifest_hash) {
                        tracing::warn!(%err, day = current_day, seq, "w4tl explicit flush failed");
                        ok = false;
                    } else {
                        prune_timeline_segments(
                            &cfg.dir,
                            &prefix,
                            cfg.max_rolling_files,
                            cfg.max_total_bytes,
                        );
                        dirty = false;
                    }
                }
                if let Some(tx) = ack {
                    let _ = tx.send(ok);
                }
            }
            RecorderMsg::Shutdown => {
                break;
            }
        }
    }

    // Flush any remaining dirty tail once on both explicit Shutdown and sender disconnect/unwind.
    if dirty && !active_frames.is_empty() {
        let target = SegmentWriteTarget {
            dir: &cfg.dir,
            prefix: &prefix,
            day_yyyymmdd: current_day,
            seq,
        };
        if let Err(err) = write_segment_atomic(&target, &active_frames, manifest_hash) {
            tracing::warn!(%err, day = current_day, seq, "w4tl final flush failed");
        } else {
            prune_timeline_segments(
                &cfg.dir,
                &prefix,
                cfg.max_rolling_files,
                cfg.max_total_bytes,
            );
        }
    }
}

fn segment_file_path(target: &SegmentWriteTarget<'_>) -> PathBuf {
    target.dir.join(format!(
        "{}_{:08}_{:06}.w4tl",
        target.prefix, target.day_yyyymmdd, target.seq
    ))
}

fn write_segment_atomic(
    target: &SegmentWriteTarget<'_>,
    frames: &[TimelineFrame],
    manifest_hash: u64,
) -> Result<()> {
    let bytes = encode_timeline_bytes(frames, manifest_hash)?;
    let final_path = segment_file_path(target);
    let tmp_path = target.dir.join(format!(
        "{}_{:08}_{:06}.w4tl.tmp",
        target.prefix, target.day_yyyymmdd, target.seq
    ));
    std::fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp w4tl file {}", tmp_path.display()))?;
    if final_path.exists() {
        let _ = std::fs::remove_file(&final_path);
    }
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to rename temp w4tl {} -> {}",
                tmp_path.display(),
                final_path.display()
            )
        });
    }
    Ok(())
}

fn parse_segment_filename(name: &str, prefix: &str) -> Option<(u32, u64)> {
    let head = format!("{prefix}_");
    let rest = name.strip_prefix(&head)?.strip_suffix(".w4tl")?;
    if let Some((day_str, seq_str)) = rest.split_once('_') {
        if day_str.len() == 8
            && day_str.bytes().all(|b| b.is_ascii_digit())
            && !seq_str.is_empty()
            && seq_str.bytes().all(|b| b.is_ascii_digit())
        {
            let day = day_str.parse::<u32>().ok()?;
            let seq = seq_str.parse::<u64>().ok()?;
            return Some((day, seq));
        }
        return None;
    }
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        let seq = rest.parse::<u64>().ok()?;
        return Some((0, seq));
    }
    None
}

/// List all `.w4tl` timeline segments under `dir` matching `prefix`, sorted oldest-first
/// chronologically by `(day_yyyymmdd, seq)`.
pub fn list_timeline_segments(dir: &Path, prefix: &str) -> Vec<TimelineSegmentEntry> {
    let clean_prefix = sanitize_ascii_prefix(prefix);
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((day_yyyymmdd, seq)) = parse_segment_filename(name, &clean_prefix) else {
            continue;
        };
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        found.push(TimelineSegmentEntry {
            day_yyyymmdd,
            seq,
            size_bytes,
            path,
        });
    }
    found.sort_by_key(|s| (s.day_yyyymmdd, s.seq));
    found
}

fn find_next_daily_seq(dir: &Path, prefix: &str, day_yyyymmdd: u32) -> u64 {
    list_timeline_segments(dir, prefix)
        .into_iter()
        .filter(|s| s.day_yyyymmdd == day_yyyymmdd)
        .map(|s| s.seq)
        .max()
        .map_or(0, |seq| seq.saturating_add(1))
}

/// Prune oldest `.w4tl` segments so both `remaining <= max_files` and `total_bytes <= max_total_bytes`
/// hold while preserving at least the newest segment. Returns the number of removed files.
pub fn prune_timeline_segments(
    dir: &Path,
    prefix: &str,
    max_files: usize,
    max_total_bytes: u64,
) -> usize {
    let files = list_timeline_segments(dir, prefix);
    let effective_max_files = max_files.max(1);
    let mut remaining = files.len();
    let mut total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
    let prunable_count = files.len().saturating_sub(1);
    let mut removed = 0usize;
    for seg in files.into_iter().take(prunable_count) {
        let over_count = remaining > effective_max_files;
        let over_bytes = total_bytes > max_total_bytes && remaining > 1;
        if !over_count && !over_bytes {
            break;
        }
        match std::fs::remove_file(&seg.path) {
            Ok(()) => {
                remaining = remaining.saturating_sub(1);
                total_bytes = total_bytes.saturating_sub(seg.size_bytes);
                removed += 1;
            }
            Err(err) => {
                tracing::warn!(
                    path = %seg.path.display(),
                    %err,
                    "failed to prune oldest w4tl timeline segment"
                );
            }
        }
    }
    removed
}

enum TickerCommand {
    ResetEpoch(u64),
    ReloadWeights {
        weights: Box<ContinuousMindWeights>,
        epoch: u64,
    },
    ClearChannel(ChannelId),
    NotifyUserEvent,
    ExtractFastWeightSummary(SyncSender<FastWeightSummaryRecord>),
    FlushRecorder(SyncSender<bool>),
    Shutdown,
}

/// Lightweight clonable handle for flushing the async `.w4tl` recorder without holding caller locks.
#[derive(Clone)]
pub struct TickerFlushHandle {
    cmd_tx: SyncSender<TickerCommand>,
}

impl TickerFlushHandle {
    pub fn flush_blocking(&self, timeout: Duration) -> bool {
        let (tx, rx) = mpsc::sync_channel::<bool>(1);
        if self.cmd_tx.send(TickerCommand::FlushRecorder(tx)).is_err() {
            return false;
        }
        rx.recv_timeout(timeout).unwrap_or(false)
    }
}

/// Dedicated 20Hz OS-thread driver owning `ContinuousMindEngine` exclusively (zero hot-loop locks).
pub struct ContinuousMindTicker {
    cmd_tx: SyncSender<TickerCommand>,
    stop_flag: Arc<AtomicBool>,
    mode_atomic: Arc<AtomicU8>,
    has_recorder: bool,
    telemetry: Arc<AtomicContinuousTelemetry>,
    join: Option<JoinHandle<()>>,
}

impl ContinuousMindTicker {
    /// Spawn the single-owner 20Hz ticker thread (and optional async `.w4tl` recorder thread).
    pub fn spawn(
        weights: ContinuousMindWeights,
        deps: ContinuousTickerDeps,
        cfg: ContinuousTickerConfig,
    ) -> Result<Self> {
        cfg.validate()?;
        let recorder = match cfg.recorder.clone() {
            Some(rec_cfg) => Some(AsyncTimelineRecorderHandle::spawn(rec_cfg)?),
            None => None,
        };
        let has_recorder = recorder.is_some();
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<TickerCommand>(DEFAULT_COMMAND_CHANNEL_CAPACITY);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mode_atomic = Arc::new(AtomicU8::new(cfg.mode as u8));
        let telemetry = Arc::new(AtomicContinuousTelemetry::new(cfg.initial_epoch));

        let stop_clone = Arc::clone(&stop_flag);
        let mode_clone = Arc::clone(&mode_atomic);
        let tel_clone = Arc::clone(&telemetry);
        let thread_ctx = TickerThreadContext {
            weights,
            deps,
            cfg,
            cmd_rx,
            stop_flag: stop_clone,
            mode_atomic: mode_clone,
            telemetry: tel_clone,
            recorder,
        };
        let join = thread::Builder::new()
            .name("wife-arch8-ticker".to_string())
            .spawn(move || ticker_thread_main(thread_ctx))
            .context("failed to spawn wife-arch8-ticker thread")?;

        Ok(Self {
            cmd_tx,
            stop_flag,
            mode_atomic,
            has_recorder,
            telemetry,
            join: Some(join),
        })
    }

    pub fn has_recorder(&self) -> bool {
        self.has_recorder
    }

    /// Current operating mode (`TrainedNeural` vs `ScalarCaptureOnly`).
    pub fn mode(&self) -> ContinuousTickerMode {
        ContinuousTickerMode::from_u8(self.mode_atomic.load(Ordering::Acquire))
    }

    /// Wait-free snapshot of latest 20Hz neural telemetry (action, hazard, surprise, latency).
    pub fn telemetry(&self) -> ContinuousTelemetrySnapshot {
        self.telemetry.load()
    }

    pub fn is_running(&self) -> bool {
        !self.stop_flag.load(Ordering::Acquire) && self.join.is_some()
    }

    pub fn reset_for_epoch(&self, next_epoch: u64) -> Result<()> {
        self.cmd_tx
            .send(TickerCommand::ResetEpoch(next_epoch))
            .map_err(|_| anyhow::anyhow!("continuous ticker thread is not running"))
    }

    pub fn reload_weights(&self, weights: ContinuousMindWeights, epoch: u64) -> Result<()> {
        self.cmd_tx
            .send(TickerCommand::ReloadWeights {
                weights: Box::new(weights),
                epoch,
            })
            .map_err(|_| anyhow::anyhow!("continuous ticker thread is not running"))
    }

    pub fn load_w4cm(&self, path: impl AsRef<Path>, epoch: u64) -> Result<()> {
        let weights = ContinuousMindWeights::load_w4cm(path)?;
        self.reload_weights(weights, epoch)
    }

    pub fn clear_channel(&self, channel: ChannelId) -> Result<()> {
        self.cmd_tx
            .send(TickerCommand::ClearChannel(channel))
            .map_err(|_| anyhow::anyhow!("continuous ticker thread is not running"))
    }

    /// Signal an external user turn / presence event so the continuous hazard wait timer resets.
    pub fn notify_user_event(&self) -> Result<()> {
        self.cmd_tx
            .send(TickerCommand::NotifyUserEvent)
            .map_err(|_| anyhow::anyhow!("continuous ticker thread is not running"))
    }

    /// Non-blocking variant of `notify_user_event` safe to call from latency-critical turn paths.
    pub fn try_notify_user_event(&self) -> bool {
        self.cmd_tx.try_send(TickerCommand::NotifyUserEvent).is_ok()
    }

    /// Request a synchronous snapshot of fast-weight consolidation stats from the ticker thread.
    pub fn extract_fast_weight_summary(&self, timeout: Duration) -> Result<FastWeightSummaryRecord> {
        let (tx, rx) = mpsc::sync_channel::<FastWeightSummaryRecord>(1);
        self.cmd_tx
            .send(TickerCommand::ExtractFastWeightSummary(tx))
            .map_err(|_| anyhow::anyhow!("continuous ticker thread is not running"))?;
        rx.recv_timeout(timeout)
            .context("timed out waiting for fast-weight summary from ticker")
    }

    /// Return a lock-free clonable flush handle for waiting on `.w4tl` flushes outside outer locks.
    pub fn flush_handle(&self) -> TickerFlushHandle {
        TickerFlushHandle {
            cmd_tx: self.cmd_tx.clone(),
        }
    }

    /// Flush the async `.w4tl` recorder thread (if active) so buffered segments land atomically.
    pub fn flush_recorder(&self, timeout: Duration) -> bool {
        self.flush_handle().flush_blocking(timeout)
    }

    /// Deterministically stop and join both the 20Hz ticker thread and `.w4tl` recorder thread.
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.cmd_tx.try_send(TickerCommand::Shutdown);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ContinuousMindTicker {
    fn drop(&mut self) {
        self.stop();
    }
}

struct TickerLoopState {
    engine: ContinuousMindEngine,
    mode: ContinuousTickerMode,
    mono_origin: Instant,
    last_tick: Instant,
    last_action: ExpressionAction,
    last_action_at: Instant,
    last_emitted_directive: ExpressionAction,
    smoothed_emotions: [f32; NUM_EMOTION_DIMS],
    cvec_v2_axes: HashMap<String, f32>,
    overdue_latched: bool,
    last_overdue_at: Option<Instant>,
    pending_event_reset: bool,
    last_tts_speaking: Option<bool>,
}

impl TickerLoopState {
    fn new(
        weights: ContinuousMindWeights,
        epoch: u64,
        ring_capacity: usize,
        mode: ContinuousTickerMode,
    ) -> Self {
        let now = Instant::now();
        let mut cvec_v2_axes = HashMap::with_capacity(2);
        cvec_v2_axes.insert(JA_LOCK_AXIS.to_string(), 0.0);
        cvec_v2_axes.insert(ANTI_ASSISTANT_AXIS.to_string(), 0.0);
        Self {
            engine: ContinuousMindEngine::new(weights, epoch, ring_capacity),
            mode,
            mono_origin: now,
            last_tick: now,
            last_action: ExpressionAction::Continue,
            last_action_at: now,
            last_emitted_directive: ExpressionAction::Continue,
            smoothed_emotions: [0.0; NUM_EMOTION_DIMS],
            cvec_v2_axes,
            overdue_latched: false,
            last_overdue_at: None,
            pending_event_reset: false,
            last_tts_speaking: None,
        }
    }

    fn reset_runtime_markers(&mut self) {
        let now = Instant::now();
        self.last_action = ExpressionAction::Continue;
        self.last_action_at = now;
        self.last_emitted_directive = ExpressionAction::Continue;
        self.smoothed_emotions = [0.0; NUM_EMOTION_DIMS];
        self.overdue_latched = false;
        self.last_overdue_at = None;
        self.pending_event_reset = false;
        self.last_tts_speaking = None;
    }
}

struct TickerThreadContext {
    weights: ContinuousMindWeights,
    deps: ContinuousTickerDeps,
    cfg: ContinuousTickerConfig,
    cmd_rx: mpsc::Receiver<TickerCommand>,
    stop_flag: Arc<AtomicBool>,
    mode_atomic: Arc<AtomicU8>,
    telemetry: Arc<AtomicContinuousTelemetry>,
    recorder: Option<AsyncTimelineRecorderHandle>,
}

fn ticker_thread_main(ctx: TickerThreadContext) {
    let TickerThreadContext {
        weights,
        deps,
        cfg,
        cmd_rx,
        stop_flag,
        mode_atomic,
        telemetry,
        mut recorder,
    } = ctx;
    let mut state = TickerLoopState::new(
        weights,
        cfg.initial_epoch,
        cfg.timeline_ring_capacity,
        cfg.mode,
    );
    let mut next_deadline = Instant::now() + cfg.tick_interval;

    loop {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        let now = Instant::now();
        let wait = next_deadline.saturating_duration_since(now);
        match cmd_rx.recv_timeout(wait) {
            Ok(cmd) => {
                if handle_command(cmd, &mut state, &cfg, &mode_atomic, &mut recorder) {
                    break;
                }
                while !stop_flag.load(Ordering::Acquire) {
                    let Ok(more) = cmd_rx.try_recv() else {
                        break;
                    };
                    if handle_command(more, &mut state, &cfg, &mode_atomic, &mut recorder) {
                        stop_flag.store(true, Ordering::Release);
                        break;
                    }
                }
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                if Instant::now() < next_deadline {
                    continue;
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        // Drain any commands that raced right at the tick boundary before stepping.
        while !stop_flag.load(Ordering::Acquire) {
            let Ok(cmd) = cmd_rx.try_recv() else {
                break;
            };
            if handle_command(cmd, &mut state, &cfg, &mode_atomic, &mut recorder) {
                stop_flag.store(true, Ordering::Release);
                break;
            }
        }
        if stop_flag.load(Ordering::Acquire) {
            break;
        }

        run_single_tick(&mut state, &deps, &cfg, &telemetry, recorder.as_ref());

        let after = Instant::now();
        next_deadline += cfg.tick_interval;
        if next_deadline < after {
            next_deadline = after + cfg.tick_interval;
        }
    }

    if let Some(mut rec) = recorder.take() {
        rec.shutdown();
    }
}

fn handle_command(
    cmd: TickerCommand,
    state: &mut TickerLoopState,
    cfg: &ContinuousTickerConfig,
    mode_atomic: &AtomicU8,
    recorder: &mut Option<AsyncTimelineRecorderHandle>,
) -> bool {
    match cmd {
        TickerCommand::ResetEpoch(next_epoch) => {
            state.engine.reset_for_epoch(next_epoch);
            state.reset_runtime_markers();
            false
        }
        TickerCommand::ReloadWeights { weights, epoch } => {
            state.engine = ContinuousMindEngine::new(*weights, epoch, cfg.timeline_ring_capacity);
            state.mode = ContinuousTickerMode::TrainedNeural;
            mode_atomic.store(ContinuousTickerMode::TrainedNeural as u8, Ordering::Release);
            state.reset_runtime_markers();
            false
        }
        TickerCommand::ClearChannel(ch) => {
            state.engine.clear_channel(ch.index());
            false
        }
        TickerCommand::NotifyUserEvent => {
            state.pending_event_reset = true;
            false
        }
        TickerCommand::ExtractFastWeightSummary(reply) => {
            let _ = reply.send(state.engine.extract_fast_weight_summary());
            false
        }
        TickerCommand::FlushRecorder(reply) => {
            let ok = recorder
                .as_ref()
                .is_some_and(|r| r.flush_blocking(Duration::from_secs(2)));
            let _ = reply.send(ok);
            false
        }
        TickerCommand::Shutdown => true,
    }
}

fn run_single_tick(
    state: &mut TickerLoopState,
    deps: &ContinuousTickerDeps,
    cfg: &ContinuousTickerConfig,
    telemetry: &AtomicContinuousTelemetry,
    recorder: Option<&AsyncTimelineRecorderHandle>,
) {
    let tick_start = Instant::now();
    let dt = tick_start
        .saturating_duration_since(state.last_tick)
        .as_secs_f32()
        .clamp(1e-4, 86400.0);
    state.last_tick = tick_start;

    // 1. Lock-free scalar world read-and-clear so obs_mask never latches across silent ticks.
    let mut scalars = deps.world.take_continuous_scalars();
    // 2. Lock-free GDN DeltaS surprise drift read from live GPU runner.
    let gdn_drift = deps.brain.last_gdn_surprise_drift();
    let phase = deps.phase.load();
    let tts_speaking = deps.tts_speaking.load(Ordering::Acquire);
    if state.last_tts_speaking.is_some_and(|prev| prev != tts_speaking)
        && scalars.obs_mask[ChannelId::TtsSpeaking.index()] == 0.0
    {
        scalars.x_obs[ChannelId::TtsSpeaking.index()] = if tts_speaking { 1.0 } else { 0.0 };
        scalars.obs_mask[ChannelId::TtsSpeaking.index()] = 1.0;
    }
    state.last_tts_speaking = Some(tts_speaking);
    let active_audio = tts_speaking || matches!(phase, MindPhase::Speaking | MindPhase::BeatGap);
    let dwell_ms = tick_start
        .saturating_duration_since(state.last_action_at)
        .as_secs_f32()
        * 1000.0;

    let plant = PlantContext {
        is_speaking: if active_audio { 1.0 } else { 0.0 },
        audio_delay_ms: if active_audio {
            WAVEOUT_RING_HORIZON_MS
        } else {
            0.0
        },
        dwell_ms,
        rem_utt_frac: if active_audio { 0.5 } else { 0.0 },
        barge_in_prob: scalars.x_obs[ChannelId::MicVad.index()].clamp(0.0, 1.0),
        last_action: state.last_action,
        revise_feasible: if matches!(phase, MindPhase::Thinking | MindPhase::BeatGap) {
            1.0
        } else {
            0.0
        },
    };

    let event_reset = if state.pending_event_reset {
        state.pending_event_reset = false;
        Some(1.0)
    } else {
        None
    };

    // 3. Step continuous-time neural kernel with true monotonic dt.
    let snap = state.engine.step(&ContinuousStepInput {
        x_obs: scalars.x_obs,
        obs_mask: scalars.obs_mask,
        dt,
        plant,
        event_reset,
        mono_secs: state.mono_origin.elapsed().as_secs_f64(),
        wall_unix_secs: unix_now_secs(),
    });

    if snap.action != state.last_action {
        state.last_action = snap.action;
        state.last_action_at = tick_start;
    }

    // 4. Push EMA-smoothed 16D live emotions + .w4cv v2 axes ONLY when trained .w4cm weights are active.
    if state.mode == ContinuousTickerMode::TrainedNeural {
        let alpha = cfg.emotion_ema_alpha;
        for dim in 0..NUM_EMOTION_DIMS {
            let target = snap.live_emotions_16[dim];
            let next =
                state.smoothed_emotions[dim] + alpha * (target - state.smoothed_emotions[dim]);
            state.smoothed_emotions[dim] = next;
            deps.brain.set_live_emotion(dim, next);
        }
        if deps.brain.has_cvec_v2_bundle() {
            if let Some(slot) = state.cvec_v2_axes.get_mut(JA_LOCK_AXIS) {
                *slot = snap.cvec_weights_18[16];
            }
            if let Some(slot) = state.cvec_v2_axes.get_mut(ANTI_ASSISTANT_AXIS) {
                *slot = snap.cvec_weights_18[17];
            }
            let _ = deps.brain.set_cvec_v2_axis_weights(&state.cvec_v2_axes);
        }
    }

    // 5. Publish atomic wait-free telemetry including tick latency in microseconds.
    let tick_us = tick_start.elapsed().as_micros() as u64;
    telemetry.store_tick(&snap, gdn_drift, tick_us);

    // 6. Send latest scalar-only TimelineFrame via non-blocking try_send to async .w4tl writer.
    if let Some(rec) = recorder {
        if let Some(&frame) = state.engine.timeline().latest() {
            if !rec.try_send_frame(frame) {
                telemetry.note_dropped_frame();
            }
        }
    }

    if state.mode != ContinuousTickerMode::TrainedNeural {
        return;
    }

    // 7. Hysteresis-gated overdue-silence proactive callback & expression directive callback.
    let overdue = (1.0 - snap.hazard.survival_prob).clamp(0.0, 1.0);
    if event_reset.is_some() {
        // `step()` computed `snap.hazard` from pre-reset `wait_elapsed_secs` before resetting
        // the wait timer to 0.0; unlatch hysteresis now and skip firing on this reset tick.
        state.overdue_latched = false;
    } else if overdue <= cfg.overdue_reset_threshold {
        state.overdue_latched = false;
    } else if overdue >= cfg.overdue_trigger_threshold && !state.overdue_latched {
        let cooldown_ok = state
            .last_overdue_at
            .is_none_or(|prev| tick_start.saturating_duration_since(prev) >= cfg.overdue_cooldown);
        if cooldown_ok {
            state.overdue_latched = true;
            state.last_overdue_at = Some(tick_start);
            if let Some(ref cb) = deps.callbacks.on_overdue_silence {
                let ev = OverdueSilenceEvent {
                    epoch: snap.epoch,
                    tick_count: snap.tick_count,
                    wait_elapsed_secs: snap.hazard.wait_elapsed_secs,
                    survival_prob: snap.hazard.survival_prob,
                    overdue_surprise: overdue,
                    gdn_surprise_drift: gdn_drift,
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(ev))).is_err() {
                    tracing::error!(
                        epoch = snap.epoch,
                        tick_count = snap.tick_count,
                        "on_overdue_silence callback panicked; isolated from 20Hz ticker"
                    );
                }
            }
        }
    }

    if let Some(ref cb) = deps.callbacks.on_expression_directive {
        let action_dwell = tick_start.saturating_duration_since(state.last_action_at);
        let should_emit = if snap.action == ExpressionAction::Stop {
            state.last_emitted_directive != ExpressionAction::Stop
        } else if snap.action == ExpressionAction::Continue {
            state.last_emitted_directive = ExpressionAction::Continue;
            false
        } else {
            snap.action != state.last_emitted_directive && action_dwell >= cfg.directive_min_dwell
        };
        if should_emit {
            state.last_emitted_directive = snap.action;
            let ev = ExpressionDirectiveEvent {
                epoch: snap.epoch,
                tick_count: snap.tick_count,
                phase,
                action: snap.action,
                surprise_scalar: snap.surprise_scalar,
                gdn_surprise_drift: gdn_drift,
                overdue_surprise: overdue,
            };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(ev))).is_err() {
                tracing::error!(
                    epoch = snap.epoch,
                    tick_count = snap.tick_count,
                    action = snap.action.as_str(),
                    "on_expression_directive callback panicked; isolated from 20Hz ticker"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::atomic::AtomicUsize;
    use wife_continuous::kinematic::decode_timeline_bytes;
    use wife_mind::brain::TurnRequest;

    struct MockArch8Brain {
        emotions: [AtomicU32; NUM_EMOTION_DIMS],
        emotion_writes: AtomicUsize,
        cvec_v2_active: AtomicBool,
        cvec_v2_updates: AtomicUsize,
        last_axes: Mutex<HashMap<String, f32>>,
        gdn_drift_bits: AtomicU32,
    }

    impl MockArch8Brain {
        fn new(cvec_v2_active: bool, gdn_drift: f32) -> Self {
            Self {
                emotions: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
                emotion_writes: AtomicUsize::new(0),
                cvec_v2_active: AtomicBool::new(cvec_v2_active),
                cvec_v2_updates: AtomicUsize::new(0),
                last_axes: Mutex::new(HashMap::new()),
                gdn_drift_bits: AtomicU32::new(gdn_drift.to_bits()),
            }
        }
    }

    impl BrainClient for MockArch8Brain {
        fn set_live_emotion(&self, dim: usize, value: f32) {
            if dim < NUM_EMOTION_DIMS {
                self.emotions[dim].store(value.to_bits(), Ordering::Release);
                self.emotion_writes.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn has_cvec_v2_bundle(&self) -> bool {
            self.cvec_v2_active.load(Ordering::Acquire)
        }

        fn set_cvec_v2_axis_weights(&self, weights: &HashMap<String, f32>) -> Result<(), String> {
            *self.last_axes.lock() = weights.clone();
            self.cvec_v2_updates.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn last_gdn_surprise_drift(&self) -> f32 {
            f32::from_bits(self.gdn_drift_bits.load(Ordering::Acquire))
        }

        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_piece: &mut dyn FnMut(&str),
        ) -> Result<(), String> {
            Ok(())
        }

        fn adapter_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> Result<String, String> {
            Ok(String::new())
        }

        fn base_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> Result<String, String> {
            Ok(String::new())
        }
    }

    #[test]
    fn ticker_20hz_evolves_silence_pushes_emotions_cvec_v2_and_triggers_overdue_hysteresis() {
        let world = Arc::new(SpatiotemporalWorld::new());
        let brain = Arc::new(MockArch8Brain::new(true, 0.64));
        let phase = Arc::new(AtomicMindPhase::new(MindPhase::Idle));
        let tts = Arc::new(AtomicBool::new(false));
        let overdue_hits = Arc::new(AtomicUsize::new(0));
        let overdue_hits_cb = Arc::clone(&overdue_hits);

        let mut weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261231).unwrap();
        // Make hazard rates steep enough to cross overdue threshold inside ~100ms of silence!
        weights.haz.b2.fill(20.0);

        let mut cfg = ContinuousTickerConfig::default();
        cfg.tick_interval = Duration::from_millis(15);
        cfg.overdue_trigger_threshold = 0.70;
        cfg.overdue_reset_threshold = 0.25;
        cfg.overdue_cooldown = Duration::from_millis(20);

        let mut ticker = ContinuousMindTicker::spawn(
            weights,
            ContinuousTickerDeps {
                world: Arc::clone(&world),
                brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
                phase,
                tts_speaking: tts,
                callbacks: ContinuousTickerCallbacks {
                    on_overdue_silence: Some(Arc::new(move |_ev| {
                        overdue_hits_cb.fetch_add(1, Ordering::AcqRel);
                    })),
                    on_expression_directive: None,
                },
            },
            cfg,
        )
        .unwrap();

        // Signal an active user event so hazard_rates refresh from the trained head (b2=20.0/s),
        // then observe total silence evolving across real 20Hz-style ticks.
        ticker.notify_user_event().unwrap();
        thread::sleep(Duration::from_millis(160));
        let tel = ticker.telemetry();
        assert!(tel.tick_count >= 5, "expected >=5 ticks, got {}", tel.tick_count);
        assert!(tel.hazard_survival < 0.30, "hazard survival must decay sharply in silence, got {}", tel.hazard_survival);
        assert!((tel.gdn_surprise_drift - 0.64).abs() < 1e-6);
        assert!(brain.emotion_writes.load(Ordering::Relaxed) >= 16);
        assert!(brain.cvec_v2_updates.load(Ordering::Relaxed) >= 5);
        assert!(brain.last_axes.lock().contains_key(JA_LOCK_AXIS));
        assert!(brain.last_axes.lock().contains_key(ANTI_ASSISTANT_AXIS));

        // Hysteresis must latch overdue callback to exactly 1 hit despite many ticks above threshold.
        assert_eq!(
            overdue_hits.load(Ordering::Acquire),
            1,
            "overdue callback must fire once under hysteresis latch"
        );

        // User event resets wait timer and unlatches hysteresis; next overdue silence fires once more.
        ticker.notify_user_event().unwrap();
        thread::sleep(Duration::from_millis(160));
        assert_eq!(
            overdue_hits.load(Ordering::Acquire),
            2,
            "overdue callback must re-arm after user event reset"
        );
        world.publish_continuous_scalar(ChannelId::MicVad, 1.0, 10.0);
        let summary = ticker
            .extract_fast_weight_summary(Duration::from_secs(1))
            .unwrap();
        assert_eq!(summary.epoch, 1);

        ticker.reset_for_epoch(2).unwrap();
        thread::sleep(Duration::from_millis(50));
        assert_eq!(ticker.telemetry().epoch, 2);

        ticker.stop();
        assert!(!ticker.is_running());
    }

    #[test]
    fn async_w4tl_recorder_enforces_byte_cap_rotation_and_lossless_decode() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("wife_arch8_w4tl_test_{stamp}"));
        let _ = std::fs::remove_dir_all(&dir);

        // 2 frames per file max: 32 + 2*344 + 8 = 728 bytes -> use 768 B cap & max 3 rolling files.
        let max_bytes = W4TL_HEADER_BYTES + 2 * W4TL_FRAME_BYTES + W4TL_FOOTER_BYTES + 32;
        let rec_cfg = TimelineRecorderConfig {
            dir: dir.clone(),
            file_prefix: "test_run".to_string(),
            max_file_bytes: max_bytes,
            max_total_bytes: (max_bytes * 3) as u64,
            max_rolling_files: 3,
            channel_capacity: 128,
        };

        let world = Arc::new(SpatiotemporalWorld::new());
        world.publish_continuous_scalar(ChannelId::MicRms, 0.42, 1.0);
        let brain = Arc::new(MockArch8Brain::new(false, 0.12));
        let weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261232).unwrap();

        let mut cfg = ContinuousTickerConfig::default();
        cfg.tick_interval = Duration::from_millis(10);
        cfg.recorder = Some(rec_cfg);

        let mut ticker = ContinuousMindTicker::spawn(
            weights,
            ContinuousTickerDeps {
                world,
                brain,
                phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
                tts_speaking: Arc::new(AtomicBool::new(false)),
                callbacks: ContinuousTickerCallbacks::default(),
            },
            cfg,
        )
        .unwrap();

        thread::sleep(Duration::from_millis(160));
        assert!(ticker.flush_recorder(Duration::from_secs(2)));
        let tel = ticker.telemetry();
        ticker.stop();
        assert!(tel.tick_count >= 8, "expected >=8 ticks, got {}", tel.tick_count);
        assert_eq!(tel.recorder_dropped_frames, 0);

        let segments = list_timeline_segments(&dir, "test_run");
        assert!(
            !segments.is_empty() && segments.len() <= 3,
            "expected 1..=3 rolling w4tl files, got {}",
            segments.len()
        );
        let manifest_hash = ChannelManifest::locked_v1().fnv64;
        let mut total_decoded = 0usize;
        let today = local_day_yyyymmdd();
        for seg in &segments {
            assert_eq!(seg.day_yyyymmdd, today);
            let raw = std::fs::read(&seg.path).unwrap();
            assert!(
                raw.len() <= max_bytes,
                "w4tl file {} exceeded cap ({} > {max_bytes})",
                seg.path.display(),
                raw.len()
            );
            let frames = decode_timeline_bytes(&raw, Some(manifest_hash)).unwrap();
            assert!(!frames.is_empty() && frames.len() <= 2);
            total_decoded += frames.len();
        }
        assert!(total_decoded >= 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ticker_consumes_obs_mask_once_then_evolves_silence_and_fires_overdue() {
        // Blocker #1 regression: publishing a scalar BEFORE silence MUST be consumed once
        // (`take_continuous_scalars`) so obs_mask clears to 0 and hazard wait advances cleanly!
        let world = Arc::new(SpatiotemporalWorld::new());
        world.publish_continuous_scalar(ChannelId::MicVad, 0.95, 1.0);
        assert_eq!(
            world.peek_continuous_scalars().obs_mask[ChannelId::MicVad.index()],
            1.0
        );

        let brain = Arc::new(MockArch8Brain::new(false, 0.2));
        let overdue_wait = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let overdue_hits = Arc::new(AtomicUsize::new(0));
        let overdue_wait_cb = Arc::clone(&overdue_wait);
        let overdue_hits_cb = Arc::clone(&overdue_hits);

        let mut weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261233).unwrap();
        weights.haz.b2.fill(20.0);

        let mut cfg = ContinuousTickerConfig::default();
        cfg.tick_interval = Duration::from_millis(15);
        cfg.overdue_trigger_threshold = 0.70;
        cfg.overdue_reset_threshold = 0.25;
        cfg.overdue_cooldown = Duration::from_millis(10);

        let mut ticker = ContinuousMindTicker::spawn(
            weights,
            ContinuousTickerDeps {
                world: Arc::clone(&world),
                brain,
                phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
                tts_speaking: Arc::new(AtomicBool::new(false)),
                callbacks: ContinuousTickerCallbacks {
                    on_overdue_silence: Some(Arc::new(move |ev| {
                        overdue_wait_cb.store(ev.wait_elapsed_secs.to_bits(), Ordering::Release);
                        overdue_hits_cb.fetch_add(1, Ordering::AcqRel);
                    })),
                    on_expression_directive: None,
                },
            },
            cfg,
        )
        .unwrap();

        thread::sleep(Duration::from_millis(180));
        // obs_mask MUST have been cleared after first consumption (zero latch!).
        assert!(
            world
                .peek_continuous_scalars()
                .obs_mask
                .iter()
                .all(|&m| m == 0.0),
            "obs_mask remained latched after ticker tick"
        );
        let tel = ticker.telemetry();
        assert!(
            tel.hazard_survival < 0.30,
            "hazard survival froze instead of decaying: {}",
            tel.hazard_survival
        );
        assert_eq!(
            overdue_hits.load(Ordering::Acquire),
            1,
            "overdue silence must fire after single MicVad event clears"
        );
        let wait_secs = f32::from_bits(overdue_wait.load(Ordering::Acquire));
        assert!(wait_secs > 0.02, "wait_elapsed_secs failed to advance: {wait_secs}");
        ticker.stop();
    }

    #[test]
    fn panicking_callback_does_not_kill_ticker_or_drop_w4tl_recorder_frames() {
        // Blocker #4 regression: a panicking callback MUST be caught so the 20Hz ticker
        // continues running and the async .w4tl recorder joins cleanly with valid files on disk.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("wife_arch8_w4tl_panic_{stamp}"));
        let _ = std::fs::remove_dir_all(&dir);

        let max_bytes = W4TL_HEADER_BYTES + 4 * W4TL_FRAME_BYTES + W4TL_FOOTER_BYTES + 32;
        let rec_cfg = TimelineRecorderConfig {
            dir: dir.clone(),
            file_prefix: "panic_safe".to_string(),
            max_file_bytes: max_bytes,
            max_total_bytes: (max_bytes * 3) as u64,
            max_rolling_files: 3,
            channel_capacity: 128,
        };

        let world = Arc::new(SpatiotemporalWorld::new());
        world.publish_continuous_scalar(ChannelId::MicVad, 1.0, 1.0);
        let brain = Arc::new(MockArch8Brain::new(false, 0.3));
        let panic_count = Arc::new(AtomicUsize::new(0));
        let panic_count_cb = Arc::clone(&panic_count);

        let mut weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261234).unwrap();
        weights.haz.b2.fill(20.0);

        let mut cfg = ContinuousTickerConfig::default();
        cfg.tick_interval = Duration::from_millis(12);
        cfg.overdue_trigger_threshold = 0.65;
        cfg.overdue_reset_threshold = 0.20;
        cfg.overdue_cooldown = Duration::from_millis(5);
        cfg.recorder = Some(rec_cfg);

        let mut ticker = ContinuousMindTicker::spawn(
            weights,
            ContinuousTickerDeps {
                world,
                brain,
                phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
                tts_speaking: Arc::new(AtomicBool::new(false)),
                callbacks: ContinuousTickerCallbacks {
                    on_overdue_silence: Some(Arc::new(move |_ev| {
                        panic_count_cb.fetch_add(1, Ordering::AcqRel);
                        panic!("simulated downstream callback failure");
                    })),
                    on_expression_directive: None,
                },
            },
            cfg,
        )
        .unwrap();

        thread::sleep(Duration::from_millis(140));
        assert_eq!(panic_count.load(Ordering::Acquire), 1);
        let ticks_after_panic = ticker.telemetry().tick_count;
        thread::sleep(Duration::from_millis(70));
        assert!(
            ticker.telemetry().tick_count > ticks_after_panic,
            "ticker died instead of surviving panicking callback"
        );

        // Deterministic stop must flush & join recorder cleanly.
        ticker.stop();
        assert!(!ticker.is_running());

        let segments = list_timeline_segments(&dir, "panic_safe");
        assert!(
            !segments.is_empty() && segments.len() <= 3,
            "expected valid flushed w4tl segments on disk, got {}",
            segments.len()
        );
        let manifest_hash = ChannelManifest::locked_v1().fnv64;
        let mut decoded_frames = 0usize;
        for seg in &segments {
            let raw = std::fs::read(&seg.path).unwrap();
            assert!(raw.len() <= max_bytes);
            let frames = decode_timeline_bytes(&raw, Some(manifest_hash)).unwrap();
            assert!(!frames.is_empty());
            decoded_frames += frames.len();
        }
        assert!(decoded_frames >= 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn notify_user_event_does_not_spuriously_fire_overdue_on_reset_tick() {
        let world = Arc::new(SpatiotemporalWorld::new());
        let brain = Arc::new(MockArch8Brain::new(false, 0.1));
        let overdue_hits = Arc::new(AtomicUsize::new(0));
        let overdue_hits_cb = Arc::clone(&overdue_hits);

        let mut weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261235).unwrap();
        weights.haz.b2.fill(20.0);

        let mut cfg = ContinuousTickerConfig::default();
        cfg.overdue_trigger_threshold = 0.70;
        cfg.overdue_reset_threshold = 0.25;
        cfg.overdue_cooldown = Duration::from_millis(1);

        let deps = ContinuousTickerDeps {
            world,
            brain,
            phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
            tts_speaking: Arc::new(AtomicBool::new(false)),
            callbacks: ContinuousTickerCallbacks {
                on_overdue_silence: Some(Arc::new(move |_ev| {
                    overdue_hits_cb.fetch_add(1, Ordering::AcqRel);
                })),
                on_expression_directive: None,
            },
        };
        let telemetry = AtomicContinuousTelemetry::new(1);
        let mode_atomic = AtomicU8::new(ContinuousTickerMode::TrainedNeural as u8);
        let mut recorder = None;
        let mut state = TickerLoopState::new(
            weights,
            1,
            cfg.timeline_ring_capacity,
            ContinuousTickerMode::TrainedNeural,
        );

        // Prime hazard rates with an initial user event, then accrue >200ms silence -> 1st overdue hit.
        assert!(!handle_command(
            TickerCommand::NotifyUserEvent,
            &mut state,
            &cfg,
            &mode_atomic,
            &mut recorder,
        ));
        run_single_tick(&mut state, &deps, &cfg, &telemetry, None);
        assert_eq!(overdue_hits.load(Ordering::Acquire), 0);

        state.last_tick = Instant::now() - Duration::from_millis(250);
        run_single_tick(&mut state, &deps, &cfg, &telemetry, None);
        assert_eq!(overdue_hits.load(Ordering::Acquire), 1);
        assert!(state.overdue_latched);

        // Expire cooldown while silence is still overdue, then deliver NotifyUserEvent.
        state.last_overdue_at = Some(Instant::now() - Duration::from_secs(60));
        assert!(!handle_command(
            TickerCommand::NotifyUserEvent,
            &mut state,
            &cfg,
            &mode_atomic,
            &mut recorder,
        ));
        assert!(
            state.overdue_latched,
            "NotifyUserEvent must not clear overdue_latched before pre-reset tick runs"
        );

        // The reset tick evaluates pre-reset overdue >= threshold; MUST NOT fire callback!
        state.last_tick = Instant::now() - Duration::from_millis(50);
        run_single_tick(&mut state, &deps, &cfg, &telemetry, None);
        assert_eq!(
            overdue_hits.load(Ordering::Acquire),
            1,
            "overdue callback must NOT spuriously fire on the user-event reset tick"
        );
        assert!(
            !state.overdue_latched,
            "reset tick must unlatch overdue hysteresis for subsequent fresh silence"
        );

        // Fresh silence accruing from wait_elapsed_secs = 0.0 MUST fire the 2nd overdue hit.
        state.last_tick = Instant::now() - Duration::from_millis(250);
        run_single_tick(&mut state, &deps, &cfg, &telemetry, None);
        assert_eq!(overdue_hits.load(Ordering::Acquire), 2);
    }
}
