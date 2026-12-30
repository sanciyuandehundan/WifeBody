//! Audio playback (`WaveOutPlayer`), unified SPL safety lock (`OutputLevelLock`),
//! Bluetooth HFP keep-alive (`SilenceKeeper`), and device/volume enumeration.
//!
//! Faithful pure-Rust port of `WifeBody/services/windows_wave_player.py` & `output_level.py`.

pub use crate::models::traits::AudioChunk;
pub use crate::drivers::wasapi_endpoint::{
    classify_audio_error, classify_audio_error_message, classify_winmm_result, enumerate_endpoints,
    normalize_endpoint_identity, read_render_volume, resolve_wave_output_device_for_recovery,
    resolve_wave_output_device_for_recovery_with_name, resolve_wave_output_device_id,
    same_bluetooth_headset, wait_interruptible_with_event, wait_interruptible_with_flags,
    AudioDeviceError, AudioEndpointInfo, AudioErrorKind, EndpointDirection, EndpointVolume,
    HotSwapBackoff, HotSwapBackoffConfig,
};
use crate::drivers::wasapi_in::{aec_monotonic_us, AecRefSource, AecReferenceRing};
use anyhow::Result;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::Media::Audio::{
    waveOutClose, waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader,
    waveOutWrite, CALLBACK_EVENT, HWAVEOUT, WAVEFORMATEX, WAVEHDR, WAVE_FORMAT_PCM, WHDR_DONE,
};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};

/// Default interrupt fade-out duration (12 ms, within 10-15 ms anti-click window).
pub const INTERRUPT_FADE_OUT_MS: u32 = 12;

/// Cold-open silent warmup duration (40 ms) written on first `waveOutOpen` handle acquisition
/// to wake Windows audio pipeline / Bluetooth A2DP before very short first clauses play.
pub const COLD_OPEN_WARMUP_MS: u32 = 40;

/// Multi-slot waveOut pipeline depth (8 slots x ~30 ms ~ 240 ms continuous hardware ring).
pub const WAVEOUT_PIPELINE_SLOTS: usize = 8;

/// Target per-slot PCM slice duration in milliseconds (~30 ms).
pub const WAVEOUT_SLICE_MS: u32 = 30;

/// Maximum time an in-flight ~30 ms hardware slot may remain incomplete before the worker
/// classifies the output device as disconnected/stalled and triggers hot-swap recovery.
pub const WAVEOUT_STALLED_SLOT_TIMEOUT: Duration = Duration::from_millis(2_000);

/// Plans frame-aligned byte ranges `(start, end)` covering `total_bytes` in ~`slice_ms` chunks
/// for multi-slot waveOut pipelining. Trailing incomplete frame bytes (if any) are excluded.
pub fn plan_pcm16_slices(
    total_bytes: usize,
    sample_rate: u32,
    channels: u16,
    slice_ms: u32,
) -> Vec<(usize, usize)> {
    let ch = channels.max(1) as usize;
    let sr = sample_rate.max(8000) as usize;
    let frame_bytes = ch * 2;
    let usable = (total_bytes / frame_bytes) * frame_bytes;
    if usable == 0 {
        return Vec::new();
    }
    let slice_frames = ((sr as u64 * slice_ms.max(1) as u64) / 1000).max(1) as usize;
    let slice_bytes = slice_frames * frame_bytes;
    let mut ranges = Vec::with_capacity(usable.div_ceil(slice_bytes));
    let mut offset = 0usize;
    while offset < usable {
        let end = (offset + slice_bytes).min(usable);
        ranges.push((offset, end));
        offset = end;
    }
    ranges
}

/// Builds a ~40 ms zero-filled PCM16 silence buffer for cold-opening a Windows audio handle.
pub fn cold_open_warmup_silence(sample_rate: u32, channels: u16) -> Vec<u8> {
    let sr = sample_rate.max(8000);
    let ch = channels.max(1) as usize;
    let frames = ((sr as u64 * COLD_OPEN_WARMUP_MS as u64) / 1000).max(1) as usize;
    vec![0u8; frames * ch * 2]
}

/// Convenience wrapper for listing active Windows audio output devices (default first).
pub fn list_output_devices() -> Vec<AudioEndpointInfo> {
    enumerate_endpoints(EndpointDirection::Output)
}

/// Convenience wrapper for listing active Windows audio input devices (default first).
pub fn list_input_devices() -> Vec<AudioEndpointInfo> {
    enumerate_endpoints(EndpointDirection::Input)
}


#[inline]
fn amp_to_db(amp: f64) -> f64 {
    if amp > 0.0 {
        20.0 * amp.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// Smooth soft-knee saturator above `knee` (default 0.92) preventing hard digital clipping.
#[inline]
pub fn soft_limit_sample(x: f64, knee: f64) -> f64 {
    let a = x.abs();
    if a <= knee {
        return x;
    }
    let head = (1.0 - knee).max(1e-4);
    let over = (a - knee) / head;
    let shaped = knee + head * (over / (1.0 + over));
    shaped.copysign(x)
}

/// Computes loudest-ear 350 ms sliding RMS and sample peak, both in dBFS (matches `output_level.py`).
pub fn sample_levels_f32(samples: &[[f32; 2]], rate: u32) -> (f64, f64) {
    if samples.is_empty() {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let win = ((rate as f64 * 0.35).round() as usize).max(1);
    let mut peak = 0.0f64;
    for &[l, r] in samples {
        peak = peak.max((l as f64).abs()).max((r as f64).abs());
    }
    if samples.len() <= win {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        for &[l, r] in samples {
            s0 += (l as f64) * (l as f64);
            s1 += (r as f64) * (r as f64);
        }
        let inv = 1.0 / (samples.len() as f64);
        let rms = (s0 * inv).max(s1 * inv).sqrt();
        return (amp_to_db(rms), amp_to_db(peak));
    }

    let mut pref0 = Vec::with_capacity(samples.len() + 1);
    let mut pref1 = Vec::with_capacity(samples.len() + 1);
    pref0.push(0.0);
    pref1.push(0.0);
    let (mut a0, mut a1) = (0.0f64, 0.0f64);
    for &[l, r] in samples {
        a0 += (l as f64) * (l as f64);
        a1 += (r as f64) * (r as f64);
        pref0.push(a0);
        pref1.push(a1);
    }
    let mut max_pow = 0.0f64;
    let inv_w = 1.0 / (win as f64);
    for i in win..=samples.len() {
        let p0 = (pref0[i] - pref0[i - win]) * inv_w;
        let p1 = (pref1[i] - pref1[i - win]) * inv_w;
        max_pow = max_pow.max(p0).max(p1);
    }
    (amp_to_db(max_pow.sqrt()), amp_to_db(peak))
}

/// Output SPL ceiling safety lock (default 72 dB SPL, reference 100 dB SPL),
/// coupled with live Windows `IAudioEndpointVolume` attenuation and soft-knee limiting.
#[derive(Debug, Clone)]
pub struct OutputLevelLock {
    pub limit_db: f64,
    pub reference_db: f64,
    pub headroom_db: f64,
}

impl OutputLevelLock {
    pub fn new(share: f64) -> Self {
        let limit_db = std::env::var("WIFE_MAX_LISTENING_DB")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(72.0);
        let reference_db = std::env::var("WIFE_DB_LOCK_REF_SPL")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(100.0);
        Self::with_limits(limit_db, reference_db, share)
    }

    pub fn with_limits(limit_db: f64, reference_db: f64, share: f64) -> Self {
        let headroom_db = if share > 0.0 { -20.0 * share.log10() } else { 0.0 };
        Self {
            limit_db: limit_db.max(0.0),
            reference_db,
            headroom_db,
        }
    }

    /// Estimates `(rms_spl, peak_spl, linear_gain)` given dBFS levels and live system volume.
    pub fn estimate_spl_and_gain(
        &self,
        rms_dbfs: f64,
        peak_dbfs: f64,
        volume: EndpointVolume,
    ) -> (f64, f64, f64) {
        let reference = self.reference_db + volume.attenuation_db;
        let rms_spl = reference + rms_dbfs;
        let peak_spl = reference + peak_dbfs;
        let over = (rms_spl - self.limit_db)
            .max(peak_spl - (self.limit_db + 10.0))
            .max(peak_dbfs);
        let reduction = (self.headroom_db + over).max(0.0);
        let gain = if self.limit_db > 0.0 {
            10.0f64.powf(-reduction / 20.0)
        } else {
            1.0
        };
        if volume.muted {
            (f64::NEG_INFINITY, f64::NEG_INFINITY, gain)
        } else {
            (rms_spl, peak_spl, gain)
        }
    }

    pub fn pcm16_gain(&self, pcm: &[u8], channels: u16, volume: EndpointVolume) -> f64 {
        if self.limit_db <= 0.0 || pcm.len() < 2 {
            return 1.0;
        }
        let samples = pcm.len() / 2;
        let mut peak = 0.0f64;
        let mut sum_sq = 0.0f64;
        for chunk in pcm.chunks_exact(2) {
            let s = (i16::from_le_bytes([chunk[0], chunk[1]]) as f64) / 32768.0;
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            sum_sq += s * s;
        }
        let rms = (sum_sq / (samples.max(1) as f64 / (channels.max(1) as f64)).max(1.0)).sqrt();
        let (_, _, gain) = self.estimate_spl_and_gain(amp_to_db(rms), amp_to_db(peak), volume);
        gain
    }

    pub fn apply_gain_pcm16(&self, pcm: &[u8], gain: f64) -> Vec<u8> {
        if (gain - 1.0).abs() < 1e-4 {
            return pcm.to_vec();
        }
        let mut out = Vec::with_capacity(pcm.len());
        for c in pcm.chunks_exact(2) {
            let norm = (i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0) * gain;
            let limited = soft_limit_sample(norm, 0.92);
            let clamped = (limited * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&clamped.to_le_bytes());
        }
        out
    }

    /// Real-time stereo block limiter with smooth gain ramping & soft-knee clipping safety.
    pub fn live_block_f32(
        &self,
        samples: &mut [[f32; 2]],
        rate: u32,
        volume: EndpointVolume,
        prev_gain: f32,
    ) -> f32 {
        if self.limit_db <= 0.0 || samples.is_empty() {
            return 1.0;
        }
        let (mut rms_db, peak_db) = sample_levels_f32(samples, rate);
        let win = ((rate as f64 * 0.35).round()).max(1.0);
        rms_db += 10.0 * (1.0 + 2.0 * ((rate / 100) as f64) / win).log10();
        let (_, _, ceil) = self.estimate_spl_and_gain(rms_db, peak_db, volume);
        let start = (prev_gain as f64).min(ceil);
        let max_release = start * 10.0f64.powf(32.0 * (samples.len() as f64) / (20.0 * rate.max(1) as f64));
        let end = ceil.min(max_release);
        let denom = samples.len().saturating_sub(1).max(1) as f64;
        for (i, frame) in samples.iter_mut().enumerate() {
            let g = start + (end - start) * (i as f64 / denom);
            frame[0] = soft_limit_sample(frame[0] as f64 * g, 0.92) as f32;
            frame[1] = soft_limit_sample(frame[1] as f64 * g, 0.92) as f32;
        }
        end as f32
    }
}

/// Generates a smooth `cos^2` fade-out tail (10-15 ms) starting from the last played PCM16 frame
/// to eliminate pops/clicks when playback is interrupted mid-utterance.
pub fn generate_fade_out_tail_pcm16(
    last_frame_samples: &[i16],
    sample_rate: u32,
    fade_ms: u32,
) -> Vec<u8> {
    if last_frame_samples.is_empty() {
        return Vec::new();
    }
    let ch = last_frame_samples.len();
    let frames = ((sample_rate as u64 * fade_ms.clamp(10, 15) as u64) / 1000).max(2) as usize;
    let mut out = Vec::with_capacity(frames * ch * 2);
    let denom = (frames - 1) as f64;
    for i in 0..frames {
        let env = (0.5 * std::f64::consts::PI * (i as f64 / denom)).cos().powi(2);
        for &s in last_frame_samples {
            let v = (s as f64 * env).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Applies an in-place `cos^2` fade-out to the tail `fade_ms` of an interleaved PCM16 buffer.
pub fn apply_fade_out_pcm16(pcm: &mut [u8], channels: u16, sample_rate: u32, fade_ms: u32) {
    let ch = channels.max(1) as usize;
    let frame_bytes = ch * 2;
    let total_frames = pcm.len() / frame_bytes;
    if total_frames < 2 {
        return;
    }
    let fade_frames = (((sample_rate as u64 * fade_ms.clamp(10, 15) as u64) / 1000) as usize)
        .clamp(2, total_frames);
    let start_frame = total_frames - fade_frames;
    let denom = (fade_frames - 1) as f64;
    for i in 0..fade_frames {
        let env = (0.5 * std::f64::consts::PI * (i as f64 / denom)).cos().powi(2);
        let base = (start_frame + i) * frame_bytes;
        for c in 0..ch {
            let off = base + c * 2;
            let s = i16::from_le_bytes([pcm[off], pcm[off + 1]]) as f64;
            let v = (s * env).round().clamp(-32768.0, 32767.0) as i16;
            let b = v.to_le_bytes();
            pcm[off] = b[0];
            pcm[off + 1] = b[1];
        }
    }
}


pub use crate::models::traits::Delivery;

pub trait AudioSink: Send + Sync {
    fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> Result<bool>;
    fn play_for(
        &self,
        chunk: &AudioChunk,
        cancel: &AtomicBool,
        _turn: i64,
        _route: &wife_mind::brain::TurnRoute,
    ) -> Result<Delivery> {
        self.play_chunk(chunk, cancel).map(|ok| if ok { Delivery::Played } else { Delivery::Skipped })
    }
    /// Playback entry with linear volume gain: real soundcard players can fuse volume and soft limiting in f32 to avoid double i16 quantization crushing dynamics.
    fn play_for_with_gain(
        &self,
        chunk: &AudioChunk,
        cancel: &AtomicBool,
        turn: i64,
        route: &wife_mind::brain::TurnRoute,
        volume_gain: f32,
    ) -> Result<Delivery> {
        let g = volume_gain.clamp(0.0, 1.0);
        if (g - 1.0).abs() < 1e-6 {
            return self.play_for(chunk, cancel, turn, route);
        }
        let mut out = Vec::with_capacity(chunk.pcm.len());
        for pair in chunk.pcm.chunks_exact(2) {
            let s = i16::from_le_bytes([pair[0], pair[1]]);
            let scaled = if g <= 0.0 {
                0i16
            } else {
                (s as f32 * g).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
            };
            out.extend_from_slice(&scaled.to_le_bytes());
        }
        let scaled_chunk = AudioChunk {
            pcm: out,
            sample_rate: chunk.sample_rate,
            channels: chunk.channels,
            spatial: chunk.spatial.clone(),
            scene: chunk.scene.clone(),
        };
        self.play_for(&scaled_chunk, cancel, turn, route)
    }
    /// Remote endpoints remain Forwarded when only receiving queued data; outputs with end-of-frame events can confirm actual playback.
    fn drain(&self, _turn: i64, _cancel: &AtomicBool) -> Delivery {
        Delivery::Forwarded
    }
    /// Releases any invalidated output handle and attempts bounded, cancel-interruptible endpoint
    /// re-resolution after a hot-swap/profile-switch disconnect. Returns `true` when ready again.
    fn recover_device(&self, _cancel: &AtomicBool) -> bool {
        false
    }
    /// Opts a primary voice playback sink into feeding hardware-paced post-volume/post-limiter PCM
    /// into `ring` (`AecRefSource::VoicePlayback`). Secondary players (`SilenceKeeper`, ambience,
    /// preview) remain unattached so they never corrupt or clear the primary voice AEC reference.
    fn attach_aec_ring(&self, _ring: Arc<AecReferenceRing>) -> bool {
        false
    }
    /// Returns `true` when this sink feeds hardware-paced post-volume/post-limiter PCM into the
    /// shared AEC reference ring internally (so callers do not double-push bursty enqueue chunks).
    fn feeds_aec_reference_internally(&self) -> bool {
        false
    }
    /// Optional render device selector (Core Audio ID or friendly name) for live WASAPI
    /// `IAudioEndpointVolume` attenuation queries (`None` = default multimedia render endpoint).
    fn output_device_selector(&self) -> Option<String> {
        None
    }
    /// Live system render endpoint attenuation in dB (<= 0.0) read via WASAPI `IAudioEndpointVolume`.
    fn endpoint_attenuation_db(&self) -> f64 {
        read_render_volume(self.output_device_selector().as_deref()).attenuation_db
    }
    fn cancel_turn(&self, _turn: i64) {}
    fn finish_turn(&self, _turn: i64, _completed: bool) {}
    fn stop(&self);
}

/// Test/headless sink that verifies chunk flow and OutputLevelLock without opening real audio devices.
#[derive(Default)]
pub struct NullAudioSink {
    pub chunks_played: Mutex<usize>,
    pub total_pcm_bytes: Mutex<usize>,
    pub stopped: AtomicBool,
    endpoint_attenuation_db: Mutex<f64>,
}

impl NullAudioSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_endpoint_attenuation_db(attenuation_db: f64) -> Self {
        let s = Self::default();
        s.set_endpoint_attenuation_db(attenuation_db);
        s
    }

    pub fn set_endpoint_attenuation_db(&self, attenuation_db: f64) {
        if attenuation_db.is_finite() {
            *self.endpoint_attenuation_db.lock() = attenuation_db.min(0.0);
        }
    }
}

impl AudioSink for NullAudioSink {
    fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> Result<bool> {
        // Consistent with the device side, stop interrupts the current turn; the next turn uses its own cancel flag.
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        self.stopped.store(false, Ordering::Release);
        *self.chunks_played.lock() += 1;
        *self.total_pcm_bytes.lock() += chunk.pcm.len();
        Ok(true)
    }

    fn drain(&self, _turn: i64, cancel: &AtomicBool) -> Delivery {
        if cancel.load(Ordering::Relaxed) || self.stopped.load(Ordering::Acquire) {
            Delivery::Skipped
        } else {
            Delivery::Played
        }
    }

    fn endpoint_attenuation_db(&self) -> f64 {
        *self.endpoint_attenuation_db.lock()
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }
}

struct CachedWaveOut {
    channels: u16,
    sample_rate: u32,
    hwo: isize,
}

fn close_cached_wave_out(dev: CachedWaveOut) {
    if dev.hwo != 0 {
        unsafe {
            waveOutReset(dev.hwo as HWAVEOUT);
            waveOutClose(dev.hwo as HWAVEOUT);
        }
    }
}

#[repr(C, align(8))]
struct AlignedWaveHdr(WAVEHDR);

struct WaveSlot {
    first_write: Option<(i64, u64)>,
    submitted_at: Option<Instant>,
    hdr: Box<AlignedWaveHdr>,
    buf: Vec<u8>,
    in_flight: bool,
}

impl WaveSlot {
    fn new() -> Self {
        Self {
            first_write: None,
            submitted_at: None,
            hdr: Box::new(AlignedWaveHdr(WAVEHDR {
                lpData: std::ptr::null_mut(),
                dwBufferLength: 0,
                dwBytesRecorded: 0,
                dwUser: 0,
                dwFlags: 0,
                dwLoops: 0,
                lpNext: std::ptr::null_mut(),
                reserved: 0,
            })),
            buf: Vec::new(),
            in_flight: false,
        }
    }

    fn is_done(&self) -> bool {
        if !self.in_flight {
            return true;
        }
        // `AlignedWaveHdr` guarantees 8-byte base alignment and `dwFlags` is at a 4-byte aligned offset.
        let flags_ptr = std::ptr::addr_of!(self.hdr.0.dwFlags);
        (unsafe { std::ptr::read_volatile(flags_ptr) } & WHDR_DONE) != 0
    }

    fn is_stalled(&self, now: Instant, timeout: Duration) -> bool {
        self.in_flight
            && !self.is_done()
            && self
                .submitted_at
                .is_some_and(|t| now.saturating_duration_since(t) >= timeout)
    }

    fn submit(&mut self, hwo: HWAVEOUT, data: &[u8]) -> std::result::Result<(), u32> {
        debug_assert!(!self.in_flight);
        self.buf.clear();
        self.buf.extend_from_slice(data);
        let hdr = &mut self.hdr.0;
        hdr.lpData = self.buf.as_mut_ptr();
        hdr.dwBufferLength = self.buf.len() as u32;
        hdr.dwBytesRecorded = 0;
        hdr.dwUser = 0;
        hdr.dwFlags = 0;
        hdr.dwLoops = 0;
        hdr.lpNext = std::ptr::null_mut();
        hdr.reserved = 0;
        let sz = std::mem::size_of::<WAVEHDR>() as u32;
        let prep_rc = unsafe { waveOutPrepareHeader(hwo, hdr, sz) };
        if prep_rc != 0 {
            return Err(prep_rc);
        }
        let write_rc = unsafe { waveOutWrite(hwo, hdr, sz) };
        if write_rc != 0 {
            unsafe { waveOutUnprepareHeader(hwo, hdr, sz) };
            return Err(write_rc);
        }
        self.in_flight = true;
        self.submitted_at = Some(Instant::now());
        Ok(())
    }

    fn unprepare(&mut self, hwo: HWAVEOUT) {
        if self.in_flight {
            let sz = std::mem::size_of::<WAVEHDR>() as u32;
            unsafe { waveOutUnprepareHeader(hwo, &mut self.hdr.0, sz) };
            self.in_flight = false;
            self.first_write = None;
            self.submitted_at = None;
        }
    }
}

struct QueuedSlice {
    first_turn: Option<i64>,
    sr: u32,
    ch: u16,
    gen: u64,
    data: Vec<u8>,
}

struct StreamShared {
    device_selector: Option<String>,
    cached_device_name: Option<String>,
    queue: std::collections::VecDeque<QueuedSlice>,
    generation: u64,
    /// Records the generation of the first chunk actually enqueued for this beat. Hardware may drain the queue before drain() starts.
    queued_turns: HashMap<i64, u64>,
    // Captured on the device worker, flushed by drain outside the audio lock.
    first_buffers: HashMap<i64, (u64, u64)>,
    in_flight: usize,
    reset_needed: bool,
    shutting_down: bool,
    device_dirty: bool,
    last_error: Option<AudioDeviceError>,
    aec_ring: Option<Arc<AecReferenceRing>>,
    prev_gain: f32,
    last_push_at: Option<std::time::Instant>,
    h_wake_event: isize,
}

impl StreamShared {
    fn reset_stream(&mut self) {
        let previous = self.generation;
        // Retain the just-interrupted turn to reject trailing chunks; unnumbered previews and ambience may restart anytime.
        self.queued_turns.retain(|&turn, gen| turn != 0 && *gen == previous);
        self.generation = previous.wrapping_add(1);
        self.first_buffers.clear();
        self.queue.clear();
        self.last_error = None;
        self.reset_needed = true;
        self.prev_gain = 1.0;
    }

    fn accepts(&self, turn: i64, generation: u64) -> bool {
        !self.shutting_down && self.generation == generation
            && self.queued_turns.get(&turn).is_none_or(|&gen| gen == generation)
    }

    fn push_slice(&mut self, turn: i64, mut slice: QueuedSlice) {
        if let std::collections::hash_map::Entry::Vacant(entry) = self.queued_turns.entry(turn) {
            entry.insert(slice.gen);
            slice.first_turn = (turn > 0).then_some(turn);
        }
        self.queue.push_back(slice);
    }

    fn worker_exited(&mut self) {
        self.h_wake_event = 0;
        if (!self.queue.is_empty() || self.in_flight != 0)
            && self.queued_turns.values().any(|&gen| gen == self.generation)
        {
            self.last_error.get_or_insert_with(|| {
                AudioDeviceError::new(
                    AudioErrorKind::Fatal,
                    wife_i18n::his()
                        .error(wife_i18n::ErrKey::ErrorSvcAudioThreadExited)
                        .into_string(),
                )
            });
        }
        self.queue.clear();
        self.in_flight = 0;
    }

    fn take_playback_failure(&mut self) -> Option<Delivery> {
        let error = self.last_error.take()?;
        tracing::warn!("audio device playback incomplete: {error}");
        Some(Delivery::Failed)
    }

    /// Between dequeuing the final chunk and waveOutWrite returning, playback is still pending; drain must not return early on an empty queue.
    fn take_slice(&mut self, sr: u32, ch: u16) -> Option<QueuedSlice> {
        if self.shutting_down || self.device_dirty || self.reset_needed {
            return None;
        }
        while self.queue.front().is_some_and(|s| s.gen != self.generation) {
            self.queue.pop_front();
        }
        let next = self.queue.front()?;
        if self.in_flight > 0 && (next.sr != sr || next.ch != ch) {
            return None;
        }
        self.in_flight += 1;
        self.queue.pop_front()
    }

    fn submission_failed(&mut self, generation: u64, error: AudioDeviceError) {
        self.in_flight -= 1;
        if generation == self.generation {
            self.queue.clear();
            self.last_error = Some(error);
        }
    }

    /// Marks the active generation as failed when an in-flight hardware slot stalls past
    /// `WAVEOUT_STALLED_SLOT_TIMEOUT` (e.g., vanished Bluetooth/USB audio device), so `drain()`
    /// reports `Delivery::Failed` instead of falsely returning `Delivery::Played`.
    fn record_stalled_device_failure(&mut self, active_gen: u64) {
        self.in_flight = 0;
        if active_gen == self.generation && !self.shutting_down {
            self.queue.clear();
            self.last_error = Some(AudioDeviceError::new(
                AudioErrorKind::DeviceInvalidated,
                "waveOut device stalled without WHDR_DONE",
            ));
        }
    }
}

/// Real Win32 WaveOut continuous streaming player with:
/// - Output device selection by Core Audio ID / friendly name / WinMM index
/// - Single-pass f32 volume scaling + smooth gain-ramped `OutputLevelLock` (zero per-chunk pumping or double i16 quantization)
/// - Dedicated background 8-slot (~240 ms) continuous ring queue (zero inter-chunk underrun gaps/clicks!)
/// - Opt-in hardware-paced 30 ms AEC playback reference feed right at `waveOutWrite` submission time
/// - Sub-15 ms cancellation responsiveness + 12 ms `cos^2` anti-click fade-out tail
pub struct WaveOutPlayer {
    lock: OutputLevelLock,
    shared: Arc<(Mutex<StreamShared>, parking_lot::Condvar)>,
    stop_flag: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Default for WaveOutPlayer {
    fn default() -> Self {
        Self::new()
    }
}

struct PcmScaleInput<'a> {
    pcm: &'a [u8],
    ch: u16,
    sr: u32,
    vol: EndpointVolume,
    volume_gain: f32,
}

struct WaveOutOpenRequest<'a> {
    selector: Option<&'a str>,
    cached_name: Option<&'a str>,
    sr: u32,
    ch: u16,
    h_event: HANDLE,
    stop_flag: &'a AtomicBool,
}

struct WaveOutRingState<'a> {
    cached: &'a mut Option<CachedWaveOut>,
    slots: &'a mut [WaveSlot],
    in_flight: &'a mut usize,
    head: &'a mut usize,
    tail: &'a mut usize,
}

impl WaveOutPlayer {
    pub fn new() -> Self {
        Self::with_device_opt(None)
    }

    /// Creates a player targeting a specific Windows audio output endpoint ID or friendly name.
    pub fn with_device(device_id: impl Into<String>) -> Self {
        let id = device_id.into();
        let norm = if id.trim().is_empty() { None } else { Some(id) };
        Self::with_device_opt(norm)
    }

    fn with_device_opt(device: Option<String>) -> Self {
        let shared = Arc::new((
            Mutex::new(StreamShared {
                device_selector: device,
                cached_device_name: None,
                queue: std::collections::VecDeque::new(),
                generation: 1,
                queued_turns: HashMap::new(),
                first_buffers: HashMap::new(),
                in_flight: 0,
                reset_needed: false,
                shutting_down: false,
                device_dirty: false,
                last_error: None,
                aec_ring: None,
                prev_gain: 1.0,
                last_push_at: None,
                h_wake_event: 0,
            }),
            parking_lot::Condvar::new(),
        ));
        Self {
            lock: OutputLevelLock::new(1.0),
            shared,
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        }
    }

    /// Opts this player into feeding hardware-paced `waveOutWrite` slices into `ring`.
    pub fn with_aec_ring(self, ring: Arc<AecReferenceRing>) -> Self {
        self.shared.0.lock().aec_ring = Some(ring);
        self
    }

    fn worker_running(&self) -> bool {
        self.worker.lock().as_ref().is_some_and(|worker| !worker.is_finished())
    }

    fn ensure_worker_started(&self, st: &mut StreamShared) -> Result<()> {
        let mut guard = self.worker.lock();
        if let Some(worker) = guard.as_ref() {
            if !worker.is_finished() {
                return Ok(());
            }
            // In-flight slots left behind by an old thread cannot be reclaimed by a new thread.
            st.worker_exited();
            self.shared.1.notify_all();
        }
        let shared = Arc::clone(&self.shared);
        let stop_flag = Arc::clone(&self.stop_flag);
        let handle = std::thread::Builder::new()
            .name("wife-waveout-stream".into())
            .spawn(move || Self::worker_loop(shared, stop_flag))?;
        *guard = Some(handle);
        Ok(())
    }

    pub fn set_device(&self, device_id: Option<String>) {
        let norm = device_id.filter(|s| !s.trim().is_empty());
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock();
        st.device_selector = norm;
        st.cached_device_name = None;
        st.device_dirty = true;
        st.reset_stream();
        let h_ev = st.h_wake_event;
        drop(st);
        if h_ev != 0 {
            unsafe { SetEvent(h_ev as HANDLE) };
        }
        cv.notify_all();
    }

    pub fn device_id(&self) -> Option<String> {
        self.shared.0.lock().device_selector.clone()
    }

    /// Single-pass f32 volume scaling + smooth gain-ramped OutputLevelLock (continuous `prev_gain` across chunks).
    fn process_pcm16_f32(&self, req: PcmScaleInput<'_>, prev_gain: &mut f32) -> Vec<u8> {
        let PcmScaleInput {
            pcm,
            ch,
            sr,
            vol,
            volume_gain,
        } = req;
        let g = volume_gain.clamp(0.0, 1.0);
        if g <= 0.0 {
            return vec![0u8; pcm.len()];
        }
        let channels = ch.max(1) as usize;
        let frame_bytes = channels * 2;
        let n_frames = pcm.len() / frame_bytes;
        if n_frames == 0 {
            return Vec::new();
        }
        let mut stereo = Vec::with_capacity(n_frames);
        if channels == 1 {
            for c in pcm.chunks_exact(2) {
                let s = (i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0) * g;
                stereo.push([s, s]);
            }
        } else {
            for f in pcm.chunks_exact(frame_bytes) {
                let l = (i16::from_le_bytes([f[0], f[1]]) as f32 / 32768.0) * g;
                let r = (i16::from_le_bytes([f[2], f[3]]) as f32 / 32768.0) * g;
                stereo.push([l, r]);
            }
        }
        *prev_gain = self.lock.live_block_f32(&mut stereo, sr, vol, *prev_gain);
        let mut out = Vec::with_capacity(n_frames * frame_bytes);
        if channels == 1 {
            for &[l, _] in &stereo {
                let s = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                out.extend_from_slice(&s.to_le_bytes());
            }
        } else {
            for &[l, r] in &stereo {
                let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                out.extend_from_slice(&li.to_le_bytes());
                out.extend_from_slice(&ri.to_le_bytes());
                for _ in 2..channels {
                    out.extend_from_slice(&0i16.to_le_bytes());
                }
            }
        }
        out
    }

    fn open_device(req: &WaveOutOpenRequest<'_>) -> Result<(CachedWaveOut, Option<String>)> {
        let (dev_id, resolved_name) =
            resolve_wave_output_device_for_recovery_with_name(req.selector, req.cached_name)?;
        let fmt = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: req.ch,
            nSamplesPerSec: req.sr,
            nAvgBytesPerSec: req.sr * (req.ch as u32) * 2,
            nBlockAlign: req.ch * 2,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        let mut hwo: HWAVEOUT = std::ptr::null_mut();
        let rc = unsafe {
            waveOutOpen(
                &mut hwo,
                dev_id,
                &fmt,
                req.h_event as usize,
                0,
                CALLBACK_EVENT,
            )
        };
        if rc != 0 {
            return Err(AudioDeviceError::new(
                classify_winmm_result(rc),
                format!("waveOutOpen(device={dev_id}) failed with code {rc}"),
            )
            .into());
        }
        let warmup = cold_open_warmup_silence(req.sr, req.ch);
        let never = AtomicBool::new(false);
        let device = CachedWaveOut {
            channels: req.ch,
            sample_rate: req.sr,
            hwo: hwo as isize,
        };
        if !Self::write_buffer_blocking(hwo, req.h_event, &warmup, &never, req.stop_flag) {
            close_cached_wave_out(device);
            return Err(AudioDeviceError::new(
                AudioErrorKind::DeviceInvalidated,
                wife_i18n::his()
                    .error(wife_i18n::ErrKey::ErrorSvcAudioWarmupFailed)
                    .into_string(),
            )
            .into());
        }
        Ok((device, resolved_name))
    }

    /// Opens or re-opens `WaveOut` with bounded exponential backoff on recoverable hot-swap/profile
    /// transition errors, aborting immediately on shutdown, stop, device switch, or generation change.
    fn open_device_with_recovery(
        shared: &(Mutex<StreamShared>, parking_lot::Condvar),
        slice_gen: u64,
        req: &WaveOutOpenRequest<'_>,
    ) -> Result<Option<CachedWaveOut>> {
        let mut backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
            initial_ms: 40,
            max_ms: 600,
            max_attempts: 5,
        });
        loop {
            {
                let st = shared.0.lock();
                if st.shutting_down
                    || st.device_dirty
                    || st.reset_needed
                    || st.generation != slice_gen
                    || req.stop_flag.load(Ordering::Acquire)
                {
                    return Ok(None);
                }
            }
            match Self::open_device(req) {
                Ok((dev, resolved_name)) => {
                    if let Some(name) = resolved_name {
                        let mut st = shared.0.lock();
                        if st.device_selector.as_deref() == req.selector {
                            st.cached_device_name = Some(name);
                        }
                    }
                    return Ok(Some(dev));
                }
                Err(err) => {
                    let kind = classify_audio_error(&err);
                    let retryable = kind.is_recoverable()
                        || req.selector.map(str::trim).is_none_or(str::is_empty);
                    if !retryable {
                        return Err(err);
                    }
                    let Some(delay) = backoff.next_delay() else {
                        return Err(err);
                    };
                    tracing::warn!(
                        "waveOut hot-swap open retry #{} ({kind:?}) in {} ms: {err}",
                        backoff.attempt(),
                        delay.as_millis()
                    );
                    let deadline = Instant::now() + delay;
                    while Instant::now() < deadline {
                        {
                            let st = shared.0.lock();
                            if st.shutting_down
                                || st.device_dirty
                                || st.reset_needed
                                || st.generation != slice_gen
                                || req.stop_flag.load(Ordering::Acquire)
                            {
                                return Ok(None);
                            }
                        }
                        let step = (deadline.saturating_duration_since(Instant::now()))
                            .min(Duration::from_millis(15));
                        if !step.is_zero() {
                            unsafe { WaitForSingleObject(req.h_event, step.as_millis() as u32) };
                        }
                    }
                }
            }
        }
    }

    fn release_in_flight_and_close(ring: &mut WaveOutRingState<'_>, h_event: HANDLE) {
        if let Some(dev) = ring.cached.take() {
            let hwo = dev.hwo as HWAVEOUT;
            if *ring.in_flight > 0 {
                unsafe { waveOutReset(hwo) };
                for _ in 0..12 {
                    if ring.slots.iter().all(|s| s.is_done()) {
                        break;
                    }
                    unsafe { WaitForSingleObject(h_event, 10) };
                }
                for s in ring.slots.iter_mut() {
                    s.unprepare(hwo);
                }
            }
            close_cached_wave_out(dev);
        }
        *ring.in_flight = 0;
        *ring.head = 0;
        *ring.tail = 0;
    }

    fn worker_loop(
        shared: Arc<(Mutex<StreamShared>, parking_lot::Condvar)>,
        stop_flag: Arc<AtomicBool>,
    ) {
        let h_event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if h_event.is_null() {
            let error = std::io::Error::last_os_error();
            let (lock, cv) = &*shared;
            let mut st = lock.lock();
            st.last_error = Some(AudioDeviceError::new(
                AudioErrorKind::Fatal,
                wife_i18n::his()
                    .fmt_error_svc_audio_event_failed(&error.to_string())
                    .into_string(),
            ));
            st.queue.clear();
            cv.notify_all();
            return;
        }
        {
            let mut st = shared.0.lock();
            st.h_wake_event = h_event as isize;
        }

        let mut cached: Option<CachedWaveOut> = None;
        let mut slots: Vec<WaveSlot> = (0..WAVEOUT_PIPELINE_SLOTS).map(|_| WaveSlot::new()).collect();
        let mut head = 0usize;
        let mut tail = 0usize;
        let mut in_flight = 0usize;
        let mut active_gen = 0u64;
        let mut active_ch = 2u16;
        let mut active_sr = 44100u32;
        let mut last_frame = vec![0i16; 2];

        let (lock, cv) = &*shared;
        loop {
            // 1. Reclaim any completed hardware slots in FIFO order (and detect stalled/vanished hardware)
            if let Some(ref dev) = cached {
                let hwo = dev.hwo as HWAVEOUT;
                let frame_bytes = (active_ch as usize).max(1) * 2;
                let mut reclaimed = false;
                while in_flight > 0 && slots[head].is_done() {
                    if slots[head].buf.len() >= frame_bytes {
                        let base = slots[head].buf.len() - frame_bytes;
                        if last_frame.len() != active_ch as usize {
                            last_frame.resize(active_ch as usize, 0);
                        }
                        for c in 0..active_ch as usize {
                            let o = base + c * 2;
                            last_frame[c] = i16::from_le_bytes([slots[head].buf[o], slots[head].buf[o + 1]]);
                        }
                    }
                    if let Some((turn, submitted)) = slots[head].first_write.take() {
                        if let Some(done) = crate::models::timing::now() {
                            let mut st = lock.lock();
                            if st.accepts(turn, active_gen) && !st.reset_needed && !stop_flag.load(Ordering::Acquire) {
                                st.first_buffers.entry(turn).or_insert((submitted, done));
                            }
                        }
                    }
                    slots[head].unprepare(hwo);
                    head = (head + 1) % WAVEOUT_PIPELINE_SLOTS;
                    in_flight -= 1;
                    reclaimed = true;
                }
                if reclaimed {
                    let mut st = lock.lock();
                    st.in_flight = in_flight;
                    cv.notify_all();
                } else if in_flight > 0 && slots[head].is_stalled(Instant::now(), WAVEOUT_STALLED_SLOT_TIMEOUT) {
                    // Device disappeared or wedged without signaling WHDR_DONE: release dead handle and fail drain cleanly.
                    tracing::warn!("waveOut in-flight slot stalled > {} ms; releasing invalidated output handle", WAVEOUT_STALLED_SLOT_TIMEOUT.as_millis());
                    Self::release_in_flight_and_close(
                        &mut WaveOutRingState {
                            cached: &mut cached,
                            slots: &mut slots,
                            in_flight: &mut in_flight,
                            head: &mut head,
                            tail: &mut tail,
                        },
                        h_event,
                    );
                    last_frame.fill(0);
                    let mut st = lock.lock();
                    if let Some(ref ring) = st.aec_ring {
                        ring.clear_source(AecRefSource::VoicePlayback);
                    }
                    st.record_stalled_device_failure(active_gen);
                    cv.notify_all();
                }
            }

            // 2. Check stop / shutdown / device switch (all WinMM HWAVEOUT calls strictly stay on worker thread!)
            let (shutting_down, cur_gen, device_dirty, reset_needed, selector, cached_name, aec_ring) = {
                let mut st = lock.lock();
                let dd = st.device_dirty;
                let rn = st.reset_needed;
                st.device_dirty = false;
                st.reset_needed = false;
                (
                    st.shutting_down,
                    st.generation,
                    dd,
                    rn,
                    st.device_selector.clone(),
                    st.cached_device_name.clone(),
                    st.aec_ring.clone(),
                )
            };

            let interrupted = shutting_down
                || device_dirty
                || reset_needed
                || stop_flag.load(Ordering::Acquire)
                || (in_flight > 0 && active_gen != cur_gen);
            if interrupted && in_flight > 0 {
                if let Some(ref dev) = cached {
                    let hwo = dev.hwo as HWAVEOUT;
                    unsafe { waveOutReset(hwo) };
                    for _ in 0..20 {
                        if slots.iter().all(|s| s.is_done()) {
                            break;
                        }
                        unsafe { WaitForSingleObject(h_event, 10) };
                    }
                    for s in &mut slots {
                        s.unprepare(hwo);
                    }
                    in_flight = 0;
                    head = 0;
                    tail = 0;
                    if !shutting_down && !device_dirty && last_frame.iter().any(|&s| s != 0) {
                        let tail_pcm = generate_fade_out_tail_pcm16(&last_frame, active_sr, INTERRUPT_FADE_OUT_MS);
                        let never = AtomicBool::new(false);
                        let _ = Self::write_buffer_blocking(hwo, h_event, &tail_pcm, &never, &never);
                        last_frame.fill(0);
                    }
                }
                if let Some(ref ring) = aec_ring {
                    ring.clear_source(AecRefSource::VoicePlayback);
                }
                let mut st = lock.lock();
                st.in_flight = 0;
                cv.notify_all();
            } else if reset_needed {
                if let Some(ref ring) = aec_ring {
                    ring.clear_source(AecRefSource::VoicePlayback);
                }
                let _st = lock.lock();
                cv.notify_all();
            }
            if device_dirty {
                if let Some(old) = cached.take() {
                    close_cached_wave_out(old);
                }
            }
            if shutting_down {
                break;
            }

            // 3. Fill free hardware ring slots continuously without draining between chunks!
            let mut submitted_any = false;
            while in_flight < WAVEOUT_PIPELINE_SLOTS && !stop_flag.load(Ordering::Acquire) {
                let next_slice = lock.lock().take_slice(active_sr, active_ch);
                let Some(slice) = next_slice else {
                    break;
                };
                // Open or switch device format if needed (only happens when in_flight == 0)
                let need_open = cached.as_ref().is_none_or(|d| d.sample_rate != slice.sr || d.channels != slice.ch);
                if need_open {
                    if let Some(old) = cached.take() {
                        close_cached_wave_out(old);
                    }
                    let open_req = WaveOutOpenRequest {
                        selector: selector.as_deref(),
                        cached_name: cached_name.as_deref(),
                        sr: slice.sr,
                        ch: slice.ch,
                        h_event,
                        stop_flag: &stop_flag,
                    };
                    match Self::open_device_with_recovery(&shared, slice.gen, &open_req) {
                        Ok(Some(dev)) => {
                            active_sr = slice.sr;
                            active_ch = slice.ch;
                            last_frame = vec![0i16; active_ch as usize];
                            cached = Some(dev);
                            head = 0;
                            tail = 0;
                            in_flight = 0;
                        }
                        Ok(None) => {
                            let mut st = lock.lock();
                            st.in_flight = in_flight;
                            cv.notify_all();
                            break;
                        }
                        Err(e) => {
                            let dev_err = AudioDeviceError::new(
                                classify_audio_error(&e),
                                e.to_string(),
                            );
                            let mut st = lock.lock();
                            st.submission_failed(slice.gen, dev_err);
                            cv.notify_all();
                            break;
                        }
                    }
                }
                if let Some(ref dev) = cached {
                    let hwo = dev.hwo as HWAVEOUT;
                    // Cold startup may already have been interrupted or switched devices.
                    {
                        let mut st = lock.lock();
                        if slice.gen != st.generation || st.shutting_down || stop_flag.load(Ordering::Acquire) {
                            st.in_flight = in_flight;
                            cv.notify_all();
                            break;
                        }
                    }
                    match slots[tail].submit(hwo, &slice.data) {
                        Ok(()) => {
                            if let Some(ref ring) = aec_ring {
                                ring.push_pcm16_le_bytes(
                                    AecRefSource::VoicePlayback,
                                    &slice.data,
                                    active_ch,
                                    active_sr,
                                    aec_monotonic_us(),
                                );
                            }
                            slots[tail].first_write = slice.first_turn.and_then(|id| crate::models::timing::now().map(|us| (id, us)));
                            active_gen = slice.gen;
                            tail = (tail + 1) % WAVEOUT_PIPELINE_SLOTS;
                            in_flight += 1;
                            submitted_any = true;
                            cv.notify_all();
                        }
                        Err(rc) => {
                            let err_kind = classify_winmm_result(rc);
                            tracing::warn!("waveOutWrite failed with code {rc} ({err_kind:?}); releasing output handle");
                            Self::release_in_flight_and_close(
                                &mut WaveOutRingState {
                                    cached: &mut cached,
                                    slots: &mut slots,
                                    in_flight: &mut in_flight,
                                    head: &mut head,
                                    tail: &mut tail,
                                },
                                h_event,
                            );
                            if let Some(ref ring) = aec_ring {
                                ring.clear_source(AecRefSource::VoicePlayback);
                            }
                            let mut recovered = false;
                            if err_kind.is_recoverable() {
                                let open_req = WaveOutOpenRequest {
                                    selector: selector.as_deref(),
                                    cached_name: cached_name.as_deref(),
                                    sr: slice.sr,
                                    ch: slice.ch,
                                    h_event,
                                    stop_flag: &stop_flag,
                                };
                                match Self::open_device_with_recovery(&shared, slice.gen, &open_req) {
                                    Ok(Some(new_dev)) => {
                                        let new_hwo = new_dev.hwo as HWAVEOUT;
                                        active_sr = slice.sr;
                                        active_ch = slice.ch;
                                        last_frame = vec![0i16; active_ch as usize];
                                        cached = Some(new_dev);
                                        if slots[tail].submit(new_hwo, &slice.data).is_ok() {
                                            if let Some(ref ring) = aec_ring {
                                                ring.push_pcm16_le_bytes(
                                                    AecRefSource::VoicePlayback,
                                                    &slice.data,
                                                    active_ch,
                                                    active_sr,
                                                    aec_monotonic_us(),
                                                );
                                            }
                                            slots[tail].first_write = slice.first_turn.and_then(|id| crate::models::timing::now().map(|us| (id, us)));
                                            active_gen = slice.gen;
                                            tail = (tail + 1) % WAVEOUT_PIPELINE_SLOTS;
                                            in_flight += 1;
                                            submitted_any = true;
                                            recovered = true;
                                            let mut st = lock.lock();
                                            st.in_flight = in_flight;
                                            cv.notify_all();
                                        } else {
                                            Self::release_in_flight_and_close(
                                                &mut WaveOutRingState {
                                                    cached: &mut cached,
                                                    slots: &mut slots,
                                                    in_flight: &mut in_flight,
                                                    head: &mut head,
                                                    tail: &mut tail,
                                                },
                                                h_event,
                                            );
                                            if let Some(ref ring) = aec_ring {
                                                ring.clear_source(AecRefSource::VoicePlayback);
                                            }
                                        }
                                    }
                                    Ok(None) => {
                                        let mut st = lock.lock();
                                        st.in_flight = 0;
                                        cv.notify_all();
                                        break;
                                    }
                                    Err(re) => {
                                        let dev_err = AudioDeviceError::new(
                                            classify_audio_error(&re),
                                            re.to_string(),
                                        );
                                        let mut st = lock.lock();
                                        st.in_flight = 1; // match submission_failed decrement
                                        st.submission_failed(slice.gen, dev_err);
                                        cv.notify_all();
                                        break;
                                    }
                                }
                            }
                            if !recovered {
                                let mut st = lock.lock();
                                st.in_flight = 1; // match submission_failed decrement
                                st.submission_failed(
                                    slice.gen,
                                    AudioDeviceError::new(
                                        err_kind,
                                        format!("waveOutWrite failed with code {rc}"),
                                    ),
                                );
                                cv.notify_all();
                                break;
                            }
                        }
                    }
                }
            }

            if submitted_any {
                continue;
            }

            // 4. Wait efficiently on hardware completion event or new queued chunks
            if in_flight > 0 {
                unsafe { WaitForSingleObject(h_event, 15) };
            } else {
                let mut st = lock.lock();
                if st.queue.is_empty() && !st.shutting_down && !st.device_dirty {
                    cv.wait_for(&mut st, Duration::from_millis(50));
                }
            }
        }

        if let Some(old) = cached.take() {
            close_cached_wave_out(old);
        }
        {
            let mut st = lock.lock();
            st.h_wake_event = 0;
            st.in_flight = 0;
            cv.notify_all();
        }
        unsafe { CloseHandle(h_event) };
    }

    fn write_buffer_blocking(
        hwo: HWAVEOUT,
        h_event: HANDLE,
        data: &[u8],
        cancel: &AtomicBool,
        stop: &AtomicBool,
    ) -> bool {
        if data.is_empty() {
            return true;
        }
        let mut slot = WaveSlot::new();
        if slot.submit(hwo, data).is_err() {
            return false;
        }
        let mut interrupted = false;
        let started = Instant::now();
        while !slot.is_done() {
            if cancel.load(Ordering::Relaxed)
                || stop.load(Ordering::Relaxed)
                || started.elapsed() >= WAVEOUT_STALLED_SLOT_TIMEOUT
            {
                interrupted = true;
                break;
            }
            unsafe { WaitForSingleObject(h_event, 15) };
        }
        if interrupted {
            unsafe { waveOutReset(hwo) };
            for _ in 0..20 {
                if slot.is_done() {
                    break;
                }
                unsafe { WaitForSingleObject(h_event, 10) };
            }
        }
        slot.unprepare(hwo);
        !interrupted
    }

    fn enqueue_chunk(
        &self,
        chunk: &AudioChunk,
        cancel: &AtomicBool,
        turn: i64,
        volume_gain: f32,
    ) -> Result<bool> {
        if chunk.pcm.is_empty() || cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let (lock, cv) = &*self.shared;
        let (sel, cached_name, generation, mut prev_gain) = {
            let mut st = lock.lock();
            if cancel.load(Ordering::Acquire) || !st.accepts(turn, st.generation) {
                return Ok(false);
            }
            self.ensure_worker_started(&mut st)?;
            self.stop_flag.store(false, Ordering::Release);
            let gain = if st.last_push_at.is_none_or(|t| t.elapsed() > Duration::from_millis(600)) {
                1.0
            } else {
                st.prev_gain
            };
            (
                st.device_selector.clone(),
                st.cached_device_name.clone(),
                st.generation,
                gain,
            )
        };
        // Verify output device exists before queueing (supports Bluetooth profile switch matching).
        let (_, resolved_name) = resolve_wave_output_device_for_recovery_with_name(
            sel.as_deref(),
            cached_name.as_deref(),
        )?;
        if let Some(name) = resolved_name {
            let mut st = lock.lock();
            if st.device_selector == sel {
                st.cached_device_name = Some(name);
            }
        }
        let vol = read_render_volume(sel.as_deref());
        let ch = chunk.channels.max(1);
        let sr = chunk.sample_rate.max(8000);
        let scaled = self.process_pcm16_f32(
            PcmScaleInput {
                pcm: &chunk.pcm,
                ch,
                sr,
                vol,
                volume_gain,
            },
            &mut prev_gain,
        );
        let slices = plan_pcm16_slices(scaled.len(), sr, ch, WAVEOUT_SLICE_MS);
        if slices.is_empty() {
            return Ok(false);
        }

        let mut st = lock.lock();
        loop {
            // Stop and restart may happen during device resolution, limiting, or throttling wait.
            if !st.accepts(turn, generation) || cancel.load(Ordering::Acquire)
                || self.stop_flag.load(Ordering::Acquire)
            {
                return Ok(false);
            }
            let running = self.worker_running();
            if !running {
                st.worker_exited();
                cv.notify_all();
            }
            if let Some(err) = st.last_error.clone() {
                // Enqueued dialogue turns must still receive the original failure on drain; continuous ambience has no drain step.
                if turn == 0 || !st.queued_turns.contains_key(&turn) {
                    st.last_error = None;
                }
                return Err(err.into());
            }
            if !running {
                return Err(AudioDeviceError::new(
                    AudioErrorKind::Fatal,
                    wife_i18n::his()
                        .error(wife_i18n::ErrKey::ErrorSvcAudioThreadExited)
                        .into_string(),
                )
                .into());
            }
            // ~480 ms queued ahead of the 240 ms hardware ring.
            if st.queue.len() <= 16 {
                break;
            }
            cv.wait_for(&mut st, Duration::from_millis(12));
        }
        st.prev_gain = prev_gain;
        st.last_push_at = Some(std::time::Instant::now());
        for (start, end) in slices {
            st.push_slice(turn, QueuedSlice {
                first_turn: None,
                sr,
                ch,
                gen: generation,
                data: scaled[start..end].to_vec(),
            });
        }
        cv.notify_all();
        if st.h_wake_event != 0 {
            unsafe { SetEvent(st.h_wake_event as HANDLE) };
        }
        Ok(true)
    }

    fn stop_locked(&self, mut st: parking_lot::MutexGuard<'_, StreamShared>) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(ref ring) = st.aec_ring {
            ring.clear_source(AecRefSource::VoicePlayback);
        }
        st.reset_stream();
        let generation = st.generation;
        let cv = &self.shared.1;
        cv.notify_all();
        if st.h_wake_event != 0 {
            unsafe { SetEvent(st.h_wake_event as HANDLE) };
            // Wait briefly for this reset; no need to wait further once a subsequent output starts or the thread exits.
            let deadline = std::time::Instant::now() + Duration::from_millis(35);
            while (st.in_flight > 0 || st.reset_needed) && !st.shutting_down
                && st.generation == generation && self.stop_flag.load(Ordering::Acquire)
                && self.worker_running()
            {
                if cv.wait_until(&mut st, deadline).timed_out() {
                    break;
                }
            }
        }
    }
}

impl Drop for WaveOutPlayer {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let (lock, cv) = &*self.shared;
        let h_ev = {
            let mut st = lock.lock();
            st.shutting_down = true;
            st.reset_needed = true;
            st.queue.clear();
            st.h_wake_event
        };
        if h_ev != 0 {
            unsafe { SetEvent(h_ev as HANDLE) };
        }
        cv.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl AudioSink for WaveOutPlayer {
    fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> Result<bool> {
        self.enqueue_chunk(chunk, cancel, 0, 1.0)
    }

    fn play_for(
        &self,
        chunk: &AudioChunk,
        cancel: &AtomicBool,
        turn: i64,
        route: &wife_mind::brain::TurnRoute,
    ) -> Result<Delivery> {
        self.play_for_with_gain(chunk, cancel, turn, route, 1.0)
    }

    fn play_for_with_gain(
        &self,
        chunk: &AudioChunk,
        cancel: &AtomicBool,
        turn: i64,
        _route: &wife_mind::brain::TurnRoute,
        volume_gain: f32,
    ) -> Result<Delivery> {
        self.enqueue_chunk(chunk, cancel, turn, volume_gain)
            .map(|ok| if ok { Delivery::Played } else { Delivery::Skipped })
    }

    fn drain(&self, turn: i64, cancel: &AtomicBool) -> Delivery {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock();
        let Some(&generation) = st.queued_turns.get(&turn) else {
            // A thread-start failure may have no binding yet; old or unrelated turns must not steal a failure bound to a new turn.
            if !st.shutting_down && !self.stop_flag.load(Ordering::Acquire)
                && !cancel.load(Ordering::Acquire)
                && !st.queued_turns.values().any(|&gen| gen == st.generation)
            {
                return st.take_playback_failure().unwrap_or(Delivery::Skipped);
            }
            return Delivery::Skipped;
        };
        loop {
            if st.queued_turns.get(&turn) != Some(&generation) {
                return Delivery::Skipped;
            }
            if st.shutting_down || generation != st.generation || self.stop_flag.load(Ordering::Acquire) {
                st.queued_turns.remove(&turn);
                return Delivery::Skipped;
            }
            if cancel.load(Ordering::Acquire) {
                // Verify owning generation and reset under the same critical section so late cancels cannot stop a new turn.
                st.queued_turns.remove(&turn);
                self.stop_locked(st);
                return Delivery::Skipped;
            }
            if st.queue.is_empty() && st.in_flight == 0 {
                break;
            }
            if !self.worker_running() {
                st.worker_exited();
                cv.notify_all();
                break;
            }
            cv.wait_for(&mut st, Duration::from_millis(15));
        }
        st.queued_turns.remove(&turn);
        let times = st.first_buffers.remove(&turn);
        let result = st.take_playback_failure().unwrap_or(Delivery::Played);
        drop(st);
        if let Some((written, done)) = times {
            crate::models::timing::at(turn, "device_write", "local", Some(written));
            crate::models::timing::at(turn, "device_first_done", "local", Some(done));
        }
        result
    }

    fn recover_device(&self, cancel: &AtomicBool) -> bool {
        let (lock, cv) = &*self.shared;
        let (sel, cached_name, h_ev) = {
            let mut st = lock.lock();
            if st.shutting_down || cancel.load(Ordering::Acquire) {
                return false;
            }
            st.device_dirty = true;
            st.last_error = None;
            (
                st.device_selector.clone(),
                st.cached_device_name.clone(),
                st.h_wake_event,
            )
        };
        if h_ev != 0 {
            unsafe { SetEvent(h_ev as HANDLE) };
        }
        cv.notify_all();

        let mut backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
            initial_ms: 40,
            max_ms: 320,
            max_attempts: 4,
        });
        while let Some(delay) = backoff.next_delay() {
            if cancel.load(Ordering::Acquire) || self.stop_flag.load(Ordering::Acquire) {
                return false;
            }
            if let Ok((_, resolved_name)) = resolve_wave_output_device_for_recovery_with_name(
                sel.as_deref(),
                cached_name.as_deref(),
            ) {
                if let Some(name) = resolved_name {
                    let mut st = lock.lock();
                    if st.device_selector == sel {
                        st.cached_device_name = Some(name);
                    }
                }
                return true;
            }
            if !wait_interruptible_with_flags(delay, cancel, Some(&self.stop_flag), None) {
                return false;
            }
        }
        if let Ok((_, resolved_name)) = resolve_wave_output_device_for_recovery_with_name(
            sel.as_deref(),
            cached_name.as_deref(),
        ) {
            if let Some(name) = resolved_name {
                let mut st = lock.lock();
                if st.device_selector == sel {
                    st.cached_device_name = Some(name);
                }
            }
            true
        } else {
            false
        }
    }

    fn attach_aec_ring(&self, ring: Arc<AecReferenceRing>) -> bool {
        self.shared.0.lock().aec_ring = Some(ring);
        true
    }

    fn feeds_aec_reference_internally(&self) -> bool {
        self.shared.0.lock().aec_ring.is_some()
    }

    fn output_device_selector(&self) -> Option<String> {
        self.shared.0.lock().device_selector.clone()
    }

    fn stop(&self) {
        self.stop_locked(self.shared.0.lock());
    }
}

// -- Bluetooth Keep-Alive (`SilenceKeeper`) --------------------------------

/// Streams silent PCM frames continuously to keep Bluetooth headsets (e.g. AirPods Pro 3)
/// locked in stereo A2DP playback mode and prevent Windows from toggling HFP hands-free mode.
pub struct SilenceKeeper {
    sink: Arc<dyn AudioSink>,
    sample_rate: u32,
    channels: u16,
    frame_ms: u64,
    stop: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl SilenceKeeper {
    pub fn for_device(device_id: Option<String>) -> Self {
        let player = match device_id {
            Some(id) if !id.trim().is_empty() => WaveOutPlayer::with_device(id),
            _ => WaveOutPlayer::new(),
        };
        Self::with_sink(Arc::new(player), 44100, 2, 100)
    }

    pub fn with_sink(sink: Arc<dyn AudioSink>, sample_rate: u32, channels: u16, frame_ms: u64) -> Self {
        Self {
            sink,
            sample_rate: sample_rate.max(8000),
            channels: channels.max(1),
            frame_ms: frame_ms.clamp(10, 500),
            stop: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(false)),
            thread: Mutex::new(None),
        }
    }

    pub fn start(&self) {
        let mut guard = self.thread.lock();
        if guard.is_some() {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        self.running.store(true, Ordering::SeqCst);

        let sink = Arc::clone(&self.sink);
        let stop = Arc::clone(&self.stop);
        let running = Arc::clone(&self.running);
        let sr = self.sample_rate;
        let ch = self.channels;
        let ms = self.frame_ms;

        let handle = std::thread::Builder::new()
            .name("wife-silence-keeper".into())
            .spawn(move || {
                let frames = ((sr as u64 * ms) / 1000).max(1) as usize;
                let silence = AudioChunk {
                    pcm: vec![0u8; frames * (ch as usize) * 2],
                    sample_rate: sr,
                    channels: ch,
                    spatial: None,
                    scene: None,
                };
                let mut backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
                    initial_ms: 50,
                    max_ms: 800,
                    max_attempts: u32::MAX,
                });
                while !stop.load(Ordering::Acquire) {
                    if sink.play_chunk(&silence, &stop).is_err() {
                        let _ = sink.recover_device(&stop);
                        let delay = backoff
                            .next_delay()
                            .unwrap_or_else(|| Duration::from_millis(250));
                        if !wait_interruptible_with_event(delay, &stop, None) {
                            break;
                        }
                    } else {
                        backoff.reset();
                        if ms >= 10 {
                            // Throttle for non-blocking/mock sinks while real waveOut blocks on buffer drain.
                            if !wait_interruptible_with_event(
                                Duration::from_millis(ms.min(20)),
                                &stop,
                                None,
                            ) {
                                break;
                            }
                        }
                    }
                }
                running.store(false, Ordering::SeqCst);
            })
            .ok();
        *guard = handle;
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.sink.stop();
        if let Some(h) = self.thread.lock().take() {
            let _ = h.join();
        }
        self.running.store(false, Ordering::SeqCst);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }
}

impl Drop for SilenceKeeper {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Simulates PCM enqueueing and hardware reclaim only; does not start WinMM or query real devices.
    fn push_test_slice(state: &mut StreamShared, turn: i64) {
        let gen = state.generation;
        assert!(state.accepts(turn, gen));
        state.push_slice(turn, QueuedSlice { first_turn: None, sr: 44100, ch: 2, gen, data: vec![0; 4] });
    }

    #[test]
    fn waveout_last_slice_is_pending_until_submit_and_failures_reach_drain() {
        let player = WaveOutPlayer::new();
        let cancel = AtomicBool::new(false);
        for error in ["waveOutOpen", "waveOutWrite"] {
            {
                let mut state = player.shared.0.lock();
                // Inject an unbound failure directly; device failure must still be reported.
                let gen = state.generation;
                state.queue.push_back(QueuedSlice { first_turn: None, sr: 44100, ch: 2, gen, data: vec![0; 4] });
                let slice = state.take_slice(44100, 2).unwrap();
                assert!(state.queue.is_empty());
                assert_eq!(state.in_flight, 1);
                state.submission_failed(
                    slice.gen,
                    AudioDeviceError::new(AudioErrorKind::DeviceInvalidated, error),
                );
                assert_eq!(state.in_flight, 0);
            }
            assert_eq!(player.drain(1, &cancel), Delivery::Failed);
        }
        assert_eq!(player.drain(2, &cancel), Delivery::Skipped);
        {
            let mut st = player.shared.0.lock();
            push_test_slice(&mut st, 2);
            st.take_slice(44100, 2).unwrap();
            st.in_flight = 0;
        }
        assert_eq!(player.drain(2, &cancel), Delivery::Played);
        push_test_slice(&mut player.shared.0.lock(), 2);
        cancel.store(true, Ordering::Release);
        assert_eq!(player.drain(2, &cancel), Delivery::Skipped);
        assert!(player.shared.0.lock().queue.is_empty());
    }

    #[test]
    fn waveout_multichunk_beats_and_preview_bind_once_per_drain() {
        let player = WaveOutPlayer::new();
        let cancel = AtomicBool::new(false);
        for turn in [7, 7, 0] {
            {
                let mut st = player.shared.0.lock();
                push_test_slice(&mut st, turn);
                push_test_slice(&mut st, turn);
                assert_eq!(st.queued_turns.len(), 1);
                assert_eq!(st.queue[0].first_turn, (turn > 0).then_some(turn));
                assert_eq!(st.queue[1].first_turn, None);
                assert_eq!(st.take_slice(44100, 2).unwrap().gen, st.generation);
                assert_eq!(st.take_slice(44100, 2).unwrap().gen, st.generation);
                assert_eq!(st.in_flight, 2);
                st.in_flight = 0;
            }
            assert_eq!(player.drain(turn, &cancel), Delivery::Played);
            assert_eq!(player.drain(turn, &cancel), Delivery::Skipped);
            assert!(player.shared.0.lock().queued_turns.is_empty());
        }
    }

    #[test]
    #[ignore = "requires an output device and an isolated WIFE_TIMING_DIR, submits digital silence only"]
    fn real_silent_waveout_first_buffer() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var_os("WIFE_TIMING_DIR").expect("timing dir"));
        let player = WaveOutPlayer::new();
        let cancel = AtomicBool::new(false);
        let turn = 7;
        let chunk = AudioChunk {
            pcm: vec![0; 4 * 4410], sample_rate: 44100, channels: 2, spatial: None, scene: None,
        };
        crate::models::timing::mark(turn, "input", "probe");
        crate::models::timing::mark(turn, "route", "desktop");
        assert!(player.enqueue_chunk(&chunk, &cancel, turn, 1.)?);
        assert_eq!(player.drain(turn, &cancel), Delivery::Played);
        let rows = std::fs::read_to_string(dir.join("turns.jsonl"))?;
        let mut stamps = HashMap::new();
        for line in rows.lines() {
            let row: serde_json::Value = serde_json::from_str(line)?;
            if row["turn"].as_i64() == Some(turn) {
                stamps.insert(row["event"].as_str().unwrap().to_owned(), row["us"].as_u64().unwrap());
            }
        }
        assert!(stamps["device_write"] >= stamps["input"]);
        assert!(stamps["device_first_done"] > stamps["device_write"]);
        Ok(())
    }

    #[test]
    fn waveout_switch_before_drain_cannot_confirm_an_empty_queue() {
        let player = WaveOutPlayer::new();
        let cancel = AtomicBool::new(false);
        push_test_slice(&mut player.shared.0.lock(), 8);
        player.set_device(Some("offline".into()));
        {
            let st = player.shared.0.lock();
            assert!(st.queue.is_empty());
            assert!(!st.accepts(8, st.generation));
        }
        assert_eq!(player.drain(8, &cancel), Delivery::Skipped);
        assert!(player.shared.0.lock().queued_turns.is_empty());
    }

    #[test]
    fn waveout_stop_and_restart_before_drain_preserves_next_turn() {
        for cancelled in [false, true] {
            let player = WaveOutPlayer::new();
            let previous = {
                let mut st = player.shared.0.lock();
                push_test_slice(&mut st, 9);
                st.generation
            };
            player.stop();
            {
                let mut st = player.shared.0.lock();
                player.stop_flag.store(false, Ordering::Release);
                st.reset_needed = false;
                assert!(!st.accepts(9, previous));
                assert!(!st.accepts(9, st.generation));
                push_test_slice(&mut st, 10);
            }
            assert_eq!(player.drain(9, &AtomicBool::new(cancelled)), Delivery::Skipped);
            {
                let mut st = player.shared.0.lock();
                assert!(!player.stop_flag.load(Ordering::Acquire));
                assert_eq!(st.queue.len(), 1);
                let slice = st.take_slice(44100, 2).unwrap();
                st.submission_failed(
                    slice.gen,
                    AudioDeviceError::new(AudioErrorKind::DeviceInvalidated, "next"),
                );
            }
            assert_eq!(player.drain(9, &AtomicBool::new(false)), Delivery::Skipped);
            assert_eq!(player.drain(10, &AtomicBool::new(false)), Delivery::Failed);
        }
    }

    #[test]
    fn waveout_shutdown_or_worker_exit_releases_drain_with_outstanding_audio() {
        for shutting_down in [false, true] {
            let player = WaveOutPlayer::new();
            {
                let mut st = player.shared.0.lock();
                push_test_slice(&mut st, 11);
                push_test_slice(&mut st, 11);
                st.take_slice(44100, 2).unwrap();
                st.shutting_down = shutting_down;
            }
            // Simulate thread exiting unexpectedly before dequeuing the final batch, intentionally omitting completion notice.
            *player.worker.lock() = Some(std::thread::spawn(|| {}));
            let expected = if shutting_down { Delivery::Skipped } else { Delivery::Failed };
            assert_eq!(player.drain(11, &AtomicBool::new(false)), expected);
            let st = player.shared.0.lock();
            assert!(st.queued_turns.is_empty());
            if !shutting_down {
                assert!(st.queue.is_empty());
                assert_eq!(st.in_flight, 0);
                assert!(st.last_error.is_none());
            }
        }
    }

    #[test]
    fn late_waveout_failure_cannot_drop_the_next_turn() {
        let player = WaveOutPlayer::new();
        let mut state = player.shared.0.lock();
        state.in_flight = 1;
        let previous = state.generation;
        let gen = previous + 1;
        state.generation = gen;
        state.queue.push_back(QueuedSlice { first_turn: None, sr: 44100, ch: 2, gen, data: vec![0; 4] });
        state.submission_failed(
            previous,
            AudioDeviceError::new(AudioErrorKind::DeviceInvalidated, "old"),
        );
        assert_eq!(state.in_flight, 0);
        assert!(state.last_error.is_none());
        assert_eq!(state.queue.len(), 1);
    }

    #[test]
    fn test_output_level_lock_attenuation_and_soft_limiting() {
        let lock = OutputLevelLock::with_limits(72.0, 100.0, 1.0);
        // Full-scale stereo sine at 0 dB system attenuation should be strongly attenuated to <= 72 dB SPL
        let mut loud = vec![[0.95f32, 0.95f32]; 4410];
        let g_full = lock.live_block_f32(&mut loud, 44100, EndpointVolume::default(), 1.0);
        assert!(g_full < 0.15, "expected strong attenuation at 100% system volume, got {g_full}");
        assert!(loud.iter().all(|f| f[0].abs() <= 1.0 && f[1].abs() <= 1.0 && f[0].is_finite()));

        // When system volume is turned down by -24 dB, less digital attenuation is needed!
        let mut quiet_sys = vec![[0.5f32, 0.5f32]; 4410];
        let vol_low = EndpointVolume::from_db_range(-24.0, 0.0, Some(25.0), false);
        let g_low = lock.live_block_f32(&mut quiet_sys, 44100, vol_low, 1.0);
        assert!(g_low > g_full * 3.0, "lower system volume should allow higher digital gain: {g_low} vs {g_full}");

        // Soft-knee limiter never exceeds 1.0 even on extreme overload
        assert!(soft_limit_sample(5.0, 0.92) < 1.0);
        assert!(soft_limit_sample(-5.0, 0.92) > -1.0);
        assert_eq!(soft_limit_sample(0.5, 0.92), 0.5);
    }

    #[test]
    fn test_interrupt_fade_out_ramp_reaches_zero_smoothly() {
        let tail = generate_fade_out_tail_pcm16(&[20000, -16000], 44100, 12);
        // 12 ms at 44.1 kHz = 529 frames * 2 channels * 2 bytes
        let frames = tail.len() / 4;
        assert!(frames >= 440 && frames <= 662);
        let first_l = i16::from_le_bytes([tail[0], tail[1]]);
        let last_l = i16::from_le_bytes([tail[tail.len() - 4], tail[tail.len() - 3]]);
        let last_r = i16::from_le_bytes([tail[tail.len() - 2], tail[tail.len() - 1]]);
        assert_eq!(first_l, 20000);
        assert_eq!(last_l, 0);
        assert_eq!(last_r, 0);

        // Also test in-place fade-out on a PCM16 buffer
        let mut buf = Vec::with_capacity(4000);
        for _ in 0..1000 {
            buf.extend_from_slice(&12000i16.to_le_bytes());
            buf.extend_from_slice(&12000i16.to_le_bytes());
        }
        apply_fade_out_pcm16(&mut buf, 2, 44100, 12);
        let end_l = i16::from_le_bytes([buf[buf.len() - 4], buf[buf.len() - 3]]);
        assert_eq!(end_l, 0);
    }

    #[test]
    fn test_silence_keeper_with_null_sink_no_hardware() {
        let sink = Arc::new(NullAudioSink::new());
        let keeper = SilenceKeeper::with_sink(sink.clone(), 48000, 2, 20);
        keeper.start();
        std::thread::sleep(Duration::from_millis(75));
        keeper.stop();
        assert!(!keeper.is_running());
        assert!(*sink.chunks_played.lock() >= 1);
        assert!(*sink.total_pcm_bytes.lock() > 0);
    }

    #[test]
    fn test_cold_open_warmup_silence_is_40ms_zero_pcm16() {
        let stereo_44k = cold_open_warmup_silence(44100, 2);
        assert_eq!(stereo_44k.len(), 1764 * 4);
        assert!(stereo_44k.iter().all(|&b| b == 0));

        let mono_24k = cold_open_warmup_silence(24000, 1);
        assert_eq!(mono_24k.len(), 960 * 2);
        assert!(mono_24k.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_plan_pcm16_slices_alignment_continuity_and_coverage() {
        // 44.1 kHz stereo (4 bytes/frame), 185 ms + 3 trailing garbage bytes
        let sr = 44100u32;
        let ch = 2u16;
        let frame_bytes = (ch as usize) * 2;
        let total_frames = 12000usize;
        let total_bytes = total_frames * frame_bytes + 3;
        let slices = plan_pcm16_slices(total_bytes, sr, ch, WAVEOUT_SLICE_MS);
        assert!(slices.len() > WAVEOUT_PIPELINE_SLOTS, "should exercise multi-slot ring rotation");
        assert_eq!(slices[0].0, 0);
        let expected_slice_bytes = ((sr as usize * WAVEOUT_SLICE_MS as usize) / 1000) * frame_bytes;
        let mut cursor = 0usize;
        for (i, &(start, end)) in slices.iter().enumerate() {
            assert_eq!(start, cursor, "slice {i} must join seamlessly with previous end");
            assert!(end > start && end <= total_frames * frame_bytes);
            assert_eq!((end - start) % frame_bytes, 0, "slice {i} must be frame-aligned");
            if i + 1 < slices.len() {
                assert_eq!(end - start, expected_slice_bytes);
            } else {
                assert!(end - start <= expected_slice_bytes);
            }
            cursor = end;
        }
        assert_eq!(cursor, total_frames * frame_bytes, "must cover all complete frames");

        // Sub-frame / empty input returns no slices without panicking
        assert!(plan_pcm16_slices(0, 44100, 1, WAVEOUT_SLICE_MS).is_empty());
        assert!(plan_pcm16_slices(3, 48000, 2, WAVEOUT_SLICE_MS).is_empty());

        // Single-slot short clip
        let short = plan_pcm16_slices(100 * 2, 44100, 1, WAVEOUT_SLICE_MS);
        assert_eq!(short, vec![(0, 200)]);
    }

    #[test]
    fn test_wave_slot_stall_detection_and_recover_device_interruptible() {
        let mut slot = WaveSlot::new();
        let now = Instant::now();
        assert!(!slot.is_stalled(now, WAVEOUT_STALLED_SLOT_TIMEOUT));

        slot.in_flight = true;
        slot.hdr.0.dwFlags = 0; // WHDR_DONE not set
        slot.submitted_at = Some(now - Duration::from_millis(500));
        assert!(!slot.is_stalled(now, WAVEOUT_STALLED_SLOT_TIMEOUT));

        slot.submitted_at = Some(now - Duration::from_millis(2_500));
        assert!(slot.is_stalled(now, WAVEOUT_STALLED_SLOT_TIMEOUT));

        // Once WHDR_DONE is set, slot is never considered stalled
        slot.hdr.0.dwFlags = WHDR_DONE;
        assert!(!slot.is_stalled(now, WAVEOUT_STALLED_SLOT_TIMEOUT));
        slot.in_flight = false;

        // Pre-cancelled recover_device returns immediately without blocking
        let player = WaveOutPlayer::with_device("nonexistent-headset-id");
        let cancel = AtomicBool::new(true);
        let t0 = Instant::now();
        assert!(!player.recover_device(&cancel));
        assert!(t0.elapsed() < Duration::from_millis(50));

        // stop_flag also aborts recover_device promptly even while cancel is false
        player.stop_flag.store(true, Ordering::Release);
        let cancel_false = AtomicBool::new(false);
        let t1 = Instant::now();
        assert!(!player.recover_device(&cancel_false));
        assert!(t1.elapsed() < Duration::from_millis(50));

        // Secondary players stay detached from AEC so SilenceKeeper/ambience/preview never
        // corrupt or clear the primary voice AEC ring.
        let ring = Arc::new(AecReferenceRing::new());
        let ts = aec_monotonic_us();
        ring.push_f32(AecRefSource::VoicePlayback, &[0.25f32; 160], ts);
        let secondary = WaveOutPlayer::new();
        assert!(!secondary.feeds_aec_reference_internally());
        secondary.stop();
        let mut probe = [0.0f32; 160];
        let status = ring.read_aligned(&mut probe, ts + 100);
        assert!(status.has_reference);
        assert!(probe.iter().all(|&s| (s - 0.25).abs() < 1e-6));

        // Primary player opts in via attach_aec_ring and clears VoicePlayback on stop().
        ring.push_f32(AecRefSource::VoicePlayback, &[0.5f32; 160], ts + 200);
        let primary = WaveOutPlayer::new();
        assert!(primary.attach_aec_ring(Arc::clone(&ring)));
        assert!(primary.feeds_aec_reference_internally());
        primary.stop();
        let mut cleared_probe = [0.0f32; 160];
        assert!(!ring.read_aligned(&mut cleared_probe, ts + 300).has_reference);

        // Stalled-slot watchdog failure preserves typed AudioDeviceError (even if message is localized)
        // AND causes drain() to return Delivery::Failed (never Played!).
        let stalled_player = WaveOutPlayer::new();
        {
            let mut st = stalled_player.shared.0.lock();
            push_test_slice(&mut st, 42);
            let slice = st.take_slice(44100, 2).unwrap();
            assert!(st.queue.is_empty());
            assert_eq!(st.in_flight, 1);
            st.record_stalled_device_failure(slice.gen);
            assert_eq!(st.in_flight, 0);
            let err = st.last_error.clone().expect("typed AudioDeviceError recorded");
            let wrapped: anyhow::Error = err.into();
            assert_eq!(classify_audio_error(&wrapped), AudioErrorKind::DeviceInvalidated);
            assert!(classify_audio_error(&wrapped).is_recoverable());
        }
        assert_eq!(
            stalled_player.drain(42, &AtomicBool::new(false)),
            Delivery::Failed
        );
    }

    #[test]
    fn test_silence_keeper_recovers_and_stops_promptly_on_disconnect() {
        use std::sync::atomic::AtomicUsize;

        struct FlakySink {
            fail_count: AtomicUsize,
            recoveries: AtomicUsize,
            played: AtomicUsize,
        }
        impl AudioSink for FlakySink {
            fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> Result<bool> {
                if cancel.load(Ordering::Acquire) {
                    return Ok(false);
                }
                if self.fail_count.fetch_sub(1, Ordering::AcqRel) > 0 {
                    anyhow::bail!("waveOutWrite failed with code 6");
                }
                self.played.fetch_add(1, Ordering::AcqRel);
                Ok(true)
            }
            fn recover_device(&self, _cancel: &AtomicBool) -> bool {
                self.recoveries.fetch_add(1, Ordering::AcqRel);
                true
            }
            fn stop(&self) {}
        }

        let sink = Arc::new(FlakySink {
            fail_count: AtomicUsize::new(1),
            recoveries: AtomicUsize::new(0),
            played: AtomicUsize::new(0),
        });
        let keeper = SilenceKeeper::with_sink(sink.clone(), 44100, 2, 15);
        keeper.start();
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline && sink.played.load(Ordering::Acquire) == 0 {
            std::thread::sleep(Duration::from_millis(15));
        }
        let t_stop = Instant::now();
        keeper.stop();
        assert!(t_stop.elapsed() < Duration::from_millis(200));
        assert!(sink.recoveries.load(Ordering::Acquire) >= 1);
        assert!(sink.played.load(Ordering::Acquire) >= 1);
    }
}
