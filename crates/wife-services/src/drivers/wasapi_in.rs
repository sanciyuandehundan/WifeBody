use std::collections::VecDeque;
use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use libloading::{Library, Symbol};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use wife_core::config::{write_text_atomic, WifeConfig};
use wife_mind::policy::PreferencePolicy;
use windows_sys::core::GUID;
use windows_sys::Win32::Foundation::{
    CloseHandle, E_FAIL, E_NOINTERFACE, E_POINTER, HANDLE, RPC_E_CHANGED_MODE, S_OK, WAIT_OBJECT_0,
    WAIT_TIMEOUT,
};
use windows_sys::Win32::Media::Audio::{WAVEFORMATEX, WAVE_FORMAT_PCM};
use windows_sys::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_MULTITHREADED,
};
use windows_sys::Win32::System::Threading::{
    CreateEventW, SetEvent, WaitForMultipleObjects, WaitForSingleObject,
};

use crate::drivers::wasapi_endpoint::{
    classify_audio_error, classify_wasapi_hresult, enumerate_endpoints,
    resolve_endpoint, wait_interruptible_with_flags, AudioErrorKind,
    EndpointDirection, HotSwapBackoff, HotSwapBackoffConfig,
};

/// RAII ref-counted backchannel soft-ducking lease shared between `VoiceOutPipeline` and
/// `MicVoiceSense` (desktop capture + per-stream mobile uplink).
/// Holding at least one `DuckLease` engages smooth -10 dB soft-ducking on ongoing TTS;
/// dropping the lease atomically decrements the refcount so cross-thread clobbering and
/// permanent ducking leaks are impossible by construction.
#[derive(Debug)]
pub struct DuckLease {
    counter: Arc<AtomicUsize>,
}

impl DuckLease {
    pub fn acquire(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self { counter }
    }

    pub fn active_count(&self) -> usize {
        self.counter.load(Ordering::Acquire)
    }
}

impl Drop for DuckLease {
    fn drop(&mut self) {
        let _ = self
            .counter
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                Some(n.saturating_sub(1))
            });
    }
}

// Microphone auto-gain and PCM processing.

const DB_EPSILON: f32 = 1e-8;

/// Computes RMS dBFS for normalized `[-1.0, 1.0]` float32 PCM (`-120.0` for silence).
pub fn audio_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let rms = (samples
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt() as f32;
    (20.0 * rms.max(DB_EPSILON).log10()).max(-120.0)
}

fn safe_gain_limit_db(samples: &[f32], peak_limit: f32) -> f32 {
    let peak = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak <= DB_EPSILON {
        return 60.0;
    }
    (20.0 * (peak_limit / peak).log10()).max(0.0)
}

fn float_to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&x| (x.clamp(-0.98, 0.98) * 32767.0).round() as i16)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioGainSnapshot {
    pub input_dbfs: f32,
    pub output_dbfs: f32,
    pub gain_db: f32,
    pub noise_floor_dbfs: f32,
    pub snr_db: f32,
}

/// Single-source configuration for software AGC (`AdaptiveAudioGain`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveAudioGainConfig {
    pub enabled: bool,
    pub target_dbfs: f32,
    pub max_gain_db: f32,
    pub max_gain_cap_db: f32,
    pub noise_gate_dbfs: f32,
}

impl Default for AdaptiveAudioGainConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            target_dbfs: -22.0,
            max_gain_db: 24.0,
            max_gain_cap_db: 36.0,
            noise_gate_dbfs: -62.0,
        }
    }
}

impl AdaptiveAudioGainConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        let cap = (cfg.get_f64("asr_agc_max_gain_cap_db", d.max_gain_cap_db as f64) as f32)
            .clamp(6.0, 48.0);
        let max_gain = (cfg.get_f64("asr_low_volume_max_gain_db", d.max_gain_db as f64) as f32)
            .clamp(0.0, cap);
        Self {
            enabled: max_gain > 0.0,
            target_dbfs: (cfg.get_f64("asr_agc_target_dbfs", d.target_dbfs as f64) as f32)
                .clamp(-32.0, -14.0),
            max_gain_db: max_gain,
            max_gain_cap_db: cap,
            noise_gate_dbfs: (cfg.get_f64("asr_agc_noise_gate_dbfs", d.noise_gate_dbfs as f64) as f32)
                .clamp(-78.0, -42.0),
        }
    }
}

/// Bounded 32 ms frame software AGC enhancing quiet speech for VAD/ASR without pumping noise.
#[derive(Debug, Clone)]
pub struct AdaptiveAudioGain {
    pub enabled: bool,
    pub target_dbfs: f32,
    pub max_gain_db: f32,
    pub noise_gate_dbfs: f32,
    current_gain_db: f32,
    noise_floor_dbfs: f32,
}

impl Default for AdaptiveAudioGain {
    fn default() -> Self {
        Self::from_config(AdaptiveAudioGainConfig::default())
    }
}

impl AdaptiveAudioGain {
    pub fn from_config(cfg: AdaptiveAudioGainConfig) -> Self {
        let cap = cfg.max_gain_cap_db.clamp(0.0, 48.0);
        Self {
            enabled: cfg.enabled,
            target_dbfs: cfg.target_dbfs.clamp(-32.0, -14.0),
            max_gain_db: cfg.max_gain_db.clamp(0.0, cap),
            noise_gate_dbfs: cfg.noise_gate_dbfs.clamp(-78.0, -42.0),
            current_gain_db: 0.0,
            noise_floor_dbfs: -65.0,
        }
    }

    pub fn new(enabled: bool, target_dbfs: f32, max_gain_db: f32, noise_gate_dbfs: f32) -> Self {
        let cap = AdaptiveAudioGainConfig::default().max_gain_cap_db;
        Self::from_config(AdaptiveAudioGainConfig {
            enabled,
            target_dbfs,
            max_gain_db,
            max_gain_cap_db: cap,
            noise_gate_dbfs,
        })
    }

    pub fn current_gain_db(&self) -> f32 {
        self.current_gain_db
    }

    pub fn process_i16(
        &mut self,
        pcm_i16: &[i16],
        speech_active: bool,
    ) -> (Vec<i16>, Vec<f32>, AudioGainSnapshot) {
        if pcm_i16.is_empty() {
            return (
                Vec::new(),
                Vec::new(),
                AudioGainSnapshot {
                    input_dbfs: -120.0,
                    output_dbfs: -120.0,
                    gain_db: 0.0,
                    noise_floor_dbfs: self.noise_floor_dbfs,
                    snr_db: 0.0,
                },
            );
        }
        let raw: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32768.0).collect();
        let mean = raw.iter().copied().sum::<f32>() / raw.len() as f32;
        let centered: Vec<f32> = raw.iter().map(|&s| s - mean).collect();
        let input_dbfs = audio_dbfs(&centered);
        let snr_db = input_dbfs - self.noise_floor_dbfs;

        if !speech_active && input_dbfs < -34.0 {
            let alpha = if input_dbfs > self.noise_floor_dbfs {
                0.015
            } else {
                0.05
            };
            self.noise_floor_dbfs =
                (self.noise_floor_dbfs + alpha * (input_dbfs - self.noise_floor_dbfs))
                    .clamp(-75.0, -38.0);
        }

        let mut desired_gain = 0.0f32;
        if self.enabled && input_dbfs >= self.noise_gate_dbfs {
            desired_gain = (self.target_dbfs - input_dbfs)
                .max(0.0)
                .min(self.max_gain_db)
                .min(safe_gain_limit_db(&centered, 0.96));
            if !speech_active && snr_db < 4.0 {
                desired_gain = 0.0;
            }
        }

        let smoothing = if desired_gain > self.current_gain_db {
            0.68
        } else {
            0.16
        };
        self.current_gain_db += smoothing * (desired_gain - self.current_gain_db);
        if input_dbfs < self.noise_gate_dbfs {
            self.current_gain_db *= 0.55;
        }
        self.current_gain_db = self.current_gain_db.clamp(0.0, self.max_gain_db);

        let scale = 10.0f32.powf(self.current_gain_db / 20.0);
        let enhanced: Vec<f32> = centered
            .iter()
            .map(|&s| (s * scale).clamp(-0.98, 0.98))
            .collect();
        let output_dbfs = audio_dbfs(&enhanced);
        let snap = AudioGainSnapshot {
            input_dbfs: (input_dbfs * 100.0).round() / 100.0,
            output_dbfs: (output_dbfs * 100.0).round() / 100.0,
            gain_db: (self.current_gain_db * 100.0).round() / 100.0,
            noise_floor_dbfs: (self.noise_floor_dbfs * 100.0).round() / 100.0,
            snr_db: ((input_dbfs - self.noise_floor_dbfs) * 100.0).round() / 100.0,
        };
        (float_to_pcm16(&enhanced), enhanced, snap)
    }
}

/// Normalizes a full utterance using active 20 ms frames (65th percentile), preventing silence tails from inflating gain.
pub fn normalize_utterance_pcm(
    pcm_i16: &[i16],
    target_dbfs: f32,
    max_gain_db: f32,
) -> (Vec<i16>, f32) {
    if pcm_i16.is_empty() {
        return (Vec::new(), 0.0);
    }
    let raw: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32768.0).collect();
    let mean = raw.iter().copied().sum::<f32>() / raw.len() as f32;
    let audio: Vec<f32> = raw.iter().map(|&s| s - mean).collect();
    let frame_size = 320usize; // 20 ms @ 16 kHz
    let mut active_levels = Vec::new();
    for ch in audio.chunks(frame_size) {
        if ch.len() >= frame_size / 2 {
            let db = audio_dbfs(ch);
            if db >= -62.0 {
                active_levels.push(db);
            }
        }
    }
    if active_levels.is_empty() {
        return (float_to_pcm16(&audio), 0.0);
    }
    active_levels.sort_by(|a, b| a.total_cmp(b));
    let idx = ((0.65 * (active_levels.len() - 1) as f32).round() as usize)
        .min(active_levels.len() - 1);
    let ref_dbfs = active_levels[idx];
    let gain_db = (target_dbfs - ref_dbfs)
        .clamp(0.0, max_gain_db.max(0.0))
        .min(safe_gain_limit_db(&audio, 0.96));
    let scale = 10.0f32.powf(gain_db / 20.0);
    let norm: Vec<f32> = audio.iter().map(|&s| s * scale).collect();
    (float_to_pcm16(&norm), (gain_db * 100.0).round() / 100.0)
}

/// Mixes interleaved multi-channel PCM16 to mono and linearly resamples to `dst_rate` when needed.
pub fn mix_and_resample_mono(
    interleaved: &[i16],
    channels: u16,
    src_rate: u32,
    dst_rate: u32,
) -> Vec<i16> {
    if interleaved.is_empty() {
        return Vec::new();
    }
    let ch = channels.max(1) as usize;
    let mono: Vec<i16> = if ch == 1 {
        interleaved.to_vec()
    } else {
        interleaved
            .chunks_exact(ch)
            .map(|frame| {
                let sum: i32 = frame.iter().map(|&s| s as i32).sum();
                (sum / ch as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16
            })
            .collect()
    };
    if src_rate == dst_rate || src_rate == 0 || dst_rate == 0 || mono.len() < 2 {
        return mono;
    }
    let out_len = ((mono.len() as u64 * dst_rate as u64) / src_rate as u64).max(1) as usize;
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = pos - idx as f64;
        let v = mono[idx] as f64 * (1.0 - frac) + mono[next] as f64 * frac;
        out.push(v.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
    }
    out
}

/// Encodes mono 16-bit PCM into a standard RIFF WAVE file buffer.
pub fn encode_wav_pcm16_mono(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let pcm: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    encode_wav_pcm16(&pcm, sample_rate, 1)
}

pub fn encode_wav_pcm16(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_bytes = pcm.len() as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2 * channels as u32).to_le_bytes());
    out.extend_from_slice(&(2 * channels).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

// -- Device selection & decoupled capture abstraction --

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInputDevice {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

/// Normalizes Windows audio device names via `wasapi_endpoint::normalize_endpoint_identity`.
pub fn normalize_device_name(name: &str) -> String {
    crate::drivers::wasapi_endpoint::normalize_endpoint_identity(name)
}

/// Selects a microphone by exact endpoint ID, then normalized friendly name, else system default.
pub fn select_input_device<'a>(
    devices: &'a [AudioInputDevice],
    preferred_id: Option<&str>,
    preferred_name: Option<&str>,
) -> Result<&'a AudioInputDevice> {
    if devices.is_empty() {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMicNone));
    }
    if let Some(id) = preferred_id.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(dev) = devices.iter().find(|d| d.id.eq_ignore_ascii_case(id)) {
            return Ok(dev);
        }
    }
    if let Some(name) = preferred_name.map(str::trim).filter(|s| !s.is_empty()) {
        let want = normalize_device_name(name);
        let mut found = devices.iter().filter(|d| normalize_device_name(&d.name) == want);
        if let Some(dev) = found.next() {
            anyhow::ensure!(found.next().is_none(), "{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMicDuplicate));
            return Ok(dev);
        }
        bail!("{}", wife_i18n::his().fmt_error_svc_mic_unavailable(name));
    }
    Ok(devices
        .iter()
        .find(|d| d.is_default)
        .unwrap_or(&devices[0]))
}

/// Decoupled audio capture backend (implemented by WASAPI mic, WASAPI process loopback, and `MockAudioSource`).
pub trait AudioCaptureSource: Send {
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> u16;
    fn device_name(&self) -> &str;
    /// Reads the next available PCM16 frame (`Ok(None)` when stream ends or idle).
    fn read_frame(&mut self) -> Result<Option<Vec<i16>>>;
    fn stop(&mut self) {}
}

/// Pure in-memory mock audio source for isolated tests (never touches real hardware).
pub struct MockAudioSource {
    sample_rate: u32,
    channels: u16,
    device_name: String,
    frames: VecDeque<Vec<i16>>,
    stopped: bool,
}

impl MockAudioSource {
    pub fn new(sample_rate: u32, channels: u16, name: impl Into<String>) -> Self {
        Self {
            sample_rate,
            channels,
            device_name: name.into(),
            frames: VecDeque::new(),
            stopped: false,
        }
    }

    pub fn push_frame(&mut self, samples: Vec<i16>) {
        self.frames.push_back(samples);
    }
}

impl AudioCaptureSource for MockAudioSource {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
        if self.stopped {
            return Ok(None);
        }
        Ok(self.frames.pop_front())
    }

    fn stop(&mut self) {
        self.stopped = true;
    }
}

// -- PreferencePolicy hard gate & audio input pipeline --

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioFocusMode {
    FocusOnly,
    AllExcludingSelf,
}

/// Hard host gate compiled from `wife_mind::policy::PreferencePolicy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceInputGate {
    pub mic_enabled: bool,
    policy_mic: bool,
    pub push_held: bool,
    pub voiceprint_enabled: bool,
    pub record_audio_allowed: bool,
    pub speech_language: String,
    pub audio_focus_mode: AudioFocusMode,
    pub process_blacklist: Vec<String>,
    pub half_duplex_held: bool,
    pub user_typing: bool,
}

impl VoiceInputGate {
    pub fn from_policy(policy: &PreferencePolicy) -> Self {
        Self {
            mic_enabled: true,
            policy_mic: policy.mic_enabled,
            push_held: false,
            voiceprint_enabled: policy.voiceprint_check,
            record_audio_allowed: policy.mic_recordings_enabled,
            speech_language: policy.asr_language.clone(),
            audio_focus_mode: if policy.system_audio_focus_only {
                AudioFocusMode::FocusOnly
            } else {
                AudioFocusMode::AllExcludingSelf
            },
            process_blacklist: policy.process_blacklist.clone(),
            half_duplex_held: false,
            user_typing: false,
        }
    }

    pub fn sync_policy(&mut self, policy: &PreferencePolicy) {
        let (enabled, push) = (self.mic_enabled, self.push_held);
        let held = self.half_duplex_held;
        let typing = self.user_typing;
        *self = Self::from_policy(policy);
        self.mic_enabled = enabled;
        self.push_held = push;
        self.half_duplex_held = held;
        self.user_typing = typing;
    }

    pub fn mic_active(&self) -> bool {
        self.policy_mic && (self.mic_enabled || self.push_held)
    }

    /// Hard mic gate: false when user disabled mic, is typing, or half-duplex is held while she speaks.
    pub fn can_capture_mic(&self) -> bool {
        self.mic_active() && (self.push_held || (!self.half_duplex_held && !self.user_typing))
    }

    /// Hard recording gate: audio is never written to disk unless BOTH `mic_enabled` and `record_audio_allowed` are true.
    pub fn can_record_audio(&self) -> bool {
        self.mic_active() && self.record_audio_allowed
    }

    /// Hard system-audio privacy gate against blacklisted apps/window titles.
    pub fn allows_system_audio_process(&self, policy: &PreferencePolicy, process_or_title: &str) -> bool {
        !policy.is_process_blocked(process_or_title)
    }
}

#[derive(Debug, Clone)]
pub struct ProcessedAudioFrame {
    pub pcm_i16: Vec<i16>,
    pub pcm_f32: Vec<f32>,
    pub gain: AudioGainSnapshot,
    pub speech_language: String,
    pub voiceprint_required: bool,
}

// -- Pure-Rust Timestamped AEC Reference Ring & Two-Path NLMS + Geigel/NCC Echo Canceller --

/// Canonical sample rate (16 kHz mono) shared by AEC reference ring, mic capture, and VAD/ASR.
pub const AEC_SAMPLE_RATE: u32 = 16_000;
/// Bounded power-of-two capacity per reference channel (~1024 ms at 16 kHz).
pub const AEC_RING_CAPACITY: usize = 16_384;
const AEC_RING_MASK: usize = AEC_RING_CAPACITY - 1;
const AEC_DEFAULT_MAX_STALE_US: u64 = 400_000;
const AEC_DEFAULT_MAX_LAG_SAMPLES: u64 = 4_800; // 300 ms @ 16 kHz (matches 240 ms HW ring + jitter)

/// Returns monotonic microseconds (>= 1, reserving 0 as cleared sentinel) since process-local epoch.
pub fn aec_monotonic_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    (START.get_or_init(Instant::now).elapsed().as_micros() as u64).saturating_add(1)
}

/// Independent far-end audio reference channels mixed into the microphone AEC reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum AecRefSource {
    /// System audio captured via WASAPI process loopback (`senses/pc_audio`).
    SystemLoopback = 0,
    /// Companion TTS playback audio (`outputs/voice/voice_out`).
    VoicePlayback = 1,
}

impl AecRefSource {
    #[inline]
    fn bit(self) -> u8 {
        1u8 << (self as usize)
    }
}

/// Metadata returned when reading an aligned reference frame from [`AecReferenceRing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AecRefReadStatus {
    pub has_reference: bool,
    pub ref_rms: f32,
    pub source_mask: u8,
    pub latest_timestamp_us: u64,
}

struct AecChannelRing {
    slots: Box<[AtomicU32]>,
    write_pos: AtomicU64,
    read_pos: AtomicU64,
    last_write_us: AtomicU64,
    write_lock: Mutex<()>,
    max_stale_us: u64,
    max_lag_samples: u64,
}

impl AecChannelRing {
    fn new(max_stale_us: u64, max_lag_samples: u64) -> Self {
        let slots: Vec<AtomicU32> = (0..AEC_RING_CAPACITY).map(|_| AtomicU32::new(0)).collect();
        Self {
            slots: slots.into_boxed_slice(),
            write_pos: AtomicU64::new(0),
            read_pos: AtomicU64::new(0),
            last_write_us: AtomicU64::new(0),
            write_lock: Mutex::new(()),
            max_stale_us,
            max_lag_samples: max_lag_samples.min((AEC_RING_CAPACITY / 2) as u64),
        }
    }

    fn push_f32(&self, samples_16k: &[f32], timestamp_us: u64) {
        if samples_16k.is_empty() {
            return;
        }
        // Clamp oversized writes to trailing capacity so one push can never lap itself mid-read.
        let slice = if samples_16k.len() > AEC_RING_CAPACITY {
            &samples_16k[samples_16k.len() - AEC_RING_CAPACITY..]
        } else {
            samples_16k
        };
        let _guard = self.write_lock.lock();
        let start = self.write_pos.load(Ordering::Relaxed);
        for (i, &s) in slice.iter().enumerate() {
            let clean = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let idx = (start.wrapping_add(i as u64) as usize) & AEC_RING_MASK;
            self.slots[idx].store(clean.to_bits(), Ordering::Relaxed);
        }
        self.last_write_us.store(timestamp_us, Ordering::Release);
        self.write_pos
            .store(start.wrapping_add(slice.len() as u64), Ordering::Release);
    }

    /// Lock-free reader: accumulates aligned samples into `out` without acquiring `write_lock`.
    fn read_accumulate(&self, out: &mut [f32], now_us: u64) -> Option<u64> {
        let written = self.write_pos.load(Ordering::Acquire);
        let last_us = self.last_write_us.load(Ordering::Acquire);
        if written == 0 || last_us == 0 {
            return None;
        }
        if now_us > last_us && now_us.saturating_sub(last_us) > self.max_stale_us {
            self.read_pos.fetch_max(written, Ordering::AcqRel);
            return None;
        }
        let mut read = self.read_pos.load(Ordering::Acquire);
        if read > written {
            read = written;
        }
        let available = written.saturating_sub(read);
        if available == 0 {
            return None;
        }
        let need = out.len() as u64;
        // Clamp excessive backlog so reference stays time-aligned after mic mute/pause.
        if available > self.max_lag_samples.max(need) {
            read = written.saturating_sub(need);
        }
        let take = written.saturating_sub(read).min(need) as usize;
        for (i, dst) in out.iter_mut().take(take).enumerate() {
            let idx = (read.wrapping_add(i as u64) as usize) & AEC_RING_MASK;
            let bits = self.slots[idx].load(Ordering::Relaxed);
            *dst += f32::from_bits(bits);
        }
        // Monotonic fetch_max prevents rewinding `read_pos` behind a concurrent `clear()`.
        self.read_pos
            .fetch_max(read.saturating_add(take as u64), Ordering::AcqRel);
        Some(last_us)
    }

    fn clear(&self) {
        let _guard = self.write_lock.lock();
        let written = self.write_pos.load(Ordering::Acquire);
        self.read_pos.store(written, Ordering::Release);
        self.last_write_us.store(0, Ordering::Release);
    }

    fn buffered(&self) -> usize {
        let written = self.write_pos.load(Ordering::Acquire);
        let read = self.read_pos.load(Ordering::Acquire);
        written.saturating_sub(read).min(AEC_RING_CAPACITY as u64) as usize
    }
}

/// Bounded, lock-free-reader timestamped 16 kHz mono reference ring buffer combining
/// `pc_audio` system loopback and `voice_out` companion playback feeds for acoustic echo cancellation.
pub struct AecReferenceRing {
    channels: [AecChannelRing; 2],
}

impl Default for AecReferenceRing {
    fn default() -> Self {
        Self::new()
    }
}

impl AecReferenceRing {
    pub fn new() -> Self {
        Self::with_limits(AEC_DEFAULT_MAX_STALE_US, AEC_DEFAULT_MAX_LAG_SAMPLES)
    }

    pub fn with_limits(max_stale_us: u64, max_lag_samples: u64) -> Self {
        Self {
            channels: [
                AecChannelRing::new(max_stale_us, max_lag_samples),
                AecChannelRing::new(max_stale_us, max_lag_samples),
            ],
        }
    }

    pub fn push_f32(&self, source: AecRefSource, samples_16k: &[f32], timestamp_us: u64) {
        self.channels[source as usize].push_f32(samples_16k, timestamp_us);
    }

    pub fn push_pcm16(
        &self,
        source: AecRefSource,
        interleaved: &[i16],
        channels: u16,
        sample_rate: u32,
        timestamp_us: u64,
    ) {
        if interleaved.is_empty() {
            return;
        }
        let mono_16k = mix_and_resample_mono(interleaved, channels, sample_rate, AEC_SAMPLE_RATE);
        let f32_samples: Vec<f32> = mono_16k.into_iter().map(|s| s as f32 / 32768.0).collect();
        self.push_f32(source, &f32_samples, timestamp_us);
    }

    pub fn push_pcm16_le_bytes(
        &self,
        source: AecRefSource,
        pcm_bytes: &[u8],
        channels: u16,
        sample_rate: u32,
        timestamp_us: u64,
    ) {
        if pcm_bytes.len() < 2 {
            return;
        }
        let mut samples = Vec::with_capacity(pcm_bytes.len() / 2);
        for chunk in pcm_bytes.chunks_exact(2) {
            samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        self.push_pcm16(source, &samples, channels, sample_rate, timestamp_us);
    }

    /// Reads an aligned 16 kHz mono reference frame into `out`, summing all active sources.
    pub fn read_aligned(&self, out: &mut [f32], now_us: u64) -> AecRefReadStatus {
        out.fill(0.0);
        if out.is_empty() {
            return AecRefReadStatus {
                has_reference: false,
                ref_rms: 0.0,
                source_mask: 0,
                latest_timestamp_us: 0,
            };
        }
        let mut mask = 0u8;
        let mut latest = 0u64;
        for (idx, src) in [AecRefSource::SystemLoopback, AecRefSource::VoicePlayback]
            .into_iter()
            .enumerate()
        {
            if let Some(ts) = self.channels[idx].read_accumulate(out, now_us) {
                mask |= src.bit();
                latest = latest.max(ts);
            }
        }
        if mask == 0 {
            return AecRefReadStatus {
                has_reference: false,
                ref_rms: 0.0,
                source_mask: 0,
                latest_timestamp_us: 0,
            };
        }
        let mut sum_sq = 0.0f64;
        for x in out.iter_mut() {
            *x = x.clamp(-1.0, 1.0);
            sum_sq += (*x as f64) * (*x as f64);
        }
        let rms = (sum_sq / out.len() as f64).sqrt() as f32;
        AecRefReadStatus {
            has_reference: true,
            ref_rms: rms,
            source_mask: mask,
            latest_timestamp_us: latest,
        }
    }

    pub fn clear_source(&self, source: AecRefSource) {
        self.channels[source as usize].clear();
    }

    pub fn clear(&self) {
        for ch in &self.channels {
            ch.clear();
        }
    }

    pub fn buffered_samples(&self, source: AecRefSource) -> usize {
        self.channels[source as usize].buffered()
    }
}

/// Process-wide shared AEC reference ring fed by `pc_audio` loopback and `voice_out` playback.
pub fn global_aec_reference_ring() -> &'static Arc<AecReferenceRing> {
    static GLOBAL_RING: OnceLock<Arc<AecReferenceRing>> = OnceLock::new();
    GLOBAL_RING.get_or_init(|| Arc::new(AecReferenceRing::new()))
}

/// Configuration for [`NlmsEchoCanceller`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AecConfig {
    /// Adaptive NLMS FIR length in samples at 16 kHz (default 512 = 32 ms active echo tail).
    pub filter_len: usize,
    /// Maximum coarse bulk delay compensation in samples (default 2400 = 150 ms).
    pub max_delay_samples: usize,
    /// Normalized LMS step size `mu` in `(0.0, 1.0]`.
    pub step_size: f32,
    /// Energy regularization term avoiding step blow-up on quiet reference frames.
    pub regularization: f32,
    /// Geigel DTD ratio: triggers when `|d| > geigel_threshold * max(|x|)`.
    pub geigel_threshold: f32,
    /// Post-convergence normalized cross-correlation DTD threshold.
    pub ncc_dtd_threshold: f32,
    /// Double-talk freeze hangover duration in samples (default 1600 = 100 ms).
    pub dtd_hangover_samples: usize,
    /// Far-end RMS floor below which AEC bypasses cleanly with zero distortion.
    pub min_ref_rms: f32,
}

impl Default for AecConfig {
    fn default() -> Self {
        Self {
            filter_len: 512,
            max_delay_samples: 2_400,
            step_size: 0.45,
            regularization: 1e-4,
            geigel_threshold: 0.70,
            ncc_dtd_threshold: 0.58,
            dtd_hangover_samples: 1_600,
            min_ref_rms: 5e-4,
        }
    }
}

/// Live telemetry from [`NlmsEchoCanceller`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AecStats {
    pub erle_db: f32,
    pub double_talk: bool,
    pub far_end_active: bool,
    pub bulk_delay_samples: usize,
    pub filter_norm: f32,
}

const AEC_DECIM_FACTOR: usize = 8;
const AEC_DECIM_CORR_LEN: usize = 256; // 256 * 8 = 2048 samples = 128 ms
const AEC_SHADOW_BLOCK_LEN: usize = 160; // 10 ms @ 16 kHz

/// Pure-Rust Two-Path Normalized LMS (NLMS) adaptive acoustic echo canceller with
/// Geigel + Normalized Cross-Correlation (NCC) double-talk detection and coarse bulk-delay tracking.
#[derive(Debug, Clone)]
pub struct NlmsEchoCanceller {
    cfg: AecConfig,
    hist_len: usize,
    /// Mirrored ring buffer (`len = 2 * hist_len`) written backward so any lag slice is contiguous.
    x_buf: Vec<f32>,
    /// Pre-emphasized mirrored ring buffer (`x[n] - 0.75 * x[n-1]`) for fast whitened NLMS convergence.
    x_pre_buf: Vec<f32>,
    prev_x: f32,
    prev_d: f32,
    write_idx: usize,
    w_bg: Vec<f32>,
    w_fg: Vec<f32>,
    bulk_delay: usize,
    // Smoothed power & cross-correlation state for NCC DTD
    p_d: f32,
    p_y_fg: f32,
    r_dy: f32,
    hangover_remaining: usize,
    double_talk: bool,
    far_end_active: bool,
    // Two-path shadow transfer accumulators
    blk_count: usize,
    blk_d2: f64,
    blk_efg2: f64,
    blk_ebg2: f64,
    blk_had_dt: bool,
    copy_confirm_blocks: u32,
    erle_db: f32,
    // 8x boxcar decimated buffers for coarse bulk-delay alignment
    dec_acc_x: f32,
    dec_acc_d: f32,
    dec_sub: usize,
    dec_x: VecDeque<f32>,
    dec_d: VecDeque<f32>,
    dec_since_est: usize,
    scratch_ref: Vec<f32>,
}

impl Default for NlmsEchoCanceller {
    fn default() -> Self {
        Self::new(AecConfig::default())
    }
}

impl NlmsEchoCanceller {
    pub fn new(mut cfg: AecConfig) -> Self {
        cfg.filter_len = cfg.filter_len.clamp(32, 4096);
        cfg.step_size = cfg.step_size.clamp(0.02, 1.0);
        cfg.regularization = cfg.regularization.clamp(1e-7, 1.0);
        cfg.geigel_threshold = cfg.geigel_threshold.clamp(0.25, 2.0);
        cfg.ncc_dtd_threshold = cfg.ncc_dtd_threshold.clamp(0.1, 0.95);
        cfg.min_ref_rms = cfg.min_ref_rms.clamp(1e-6, 0.1);
        let hist_len = cfg.filter_len + cfg.max_delay_samples;
        let dec_x_cap = (cfg.max_delay_samples / AEC_DECIM_FACTOR) + AEC_DECIM_CORR_LEN + 8;
        Self {
            cfg,
            hist_len,
            x_buf: vec![0.0; hist_len * 2],
            x_pre_buf: vec![0.0; hist_len * 2],
            prev_x: 0.0,
            prev_d: 0.0,
            write_idx: 0,
            w_bg: vec![0.0; cfg.filter_len],
            w_fg: vec![0.0; cfg.filter_len],
            bulk_delay: 0,
            p_d: 0.0,
            p_y_fg: 0.0,
            r_dy: 0.0,
            hangover_remaining: 0,
            double_talk: false,
            far_end_active: false,
            blk_count: 0,
            blk_d2: 0.0,
            blk_efg2: 0.0,
            blk_ebg2: 0.0,
            blk_had_dt: false,
            copy_confirm_blocks: 0,
            erle_db: 0.0,
            dec_acc_x: 0.0,
            dec_acc_d: 0.0,
            dec_sub: 0,
            dec_x: VecDeque::with_capacity(dec_x_cap + 1),
            dec_d: VecDeque::with_capacity(AEC_DECIM_CORR_LEN + 1),
            dec_since_est: 0,
            scratch_ref: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.x_buf.fill(0.0);
        self.x_pre_buf.fill(0.0);
        self.prev_x = 0.0;
        self.prev_d = 0.0;
        self.write_idx = 0;
        self.w_bg.fill(0.0);
        self.w_fg.fill(0.0);
        self.bulk_delay = 0;
        self.p_d = 0.0;
        self.p_y_fg = 0.0;
        self.r_dy = 0.0;
        self.hangover_remaining = 0;
        self.double_talk = false;
        self.far_end_active = false;
        self.blk_count = 0;
        self.blk_d2 = 0.0;
        self.blk_efg2 = 0.0;
        self.blk_ebg2 = 0.0;
        self.blk_had_dt = false;
        self.copy_confirm_blocks = 0;
        self.erle_db = 0.0;
        self.dec_acc_x = 0.0;
        self.dec_acc_d = 0.0;
        self.dec_sub = 0;
        self.dec_x.clear();
        self.dec_d.clear();
        self.dec_since_est = 0;
    }

    pub fn stats(&self) -> AecStats {
        let norm = self.w_fg.iter().map(|&w| w * w).sum::<f32>().sqrt();
        AecStats {
            erle_db: self.erle_db,
            double_talk: self.double_talk,
            far_end_active: self.far_end_active,
            bulk_delay_samples: self.bulk_delay,
            filter_norm: norm,
        }
    }

    fn update_bulk_delay_estimate(&mut self) {
        if self.cfg.max_delay_samples == 0
            || self.erle_db >= 6.0
            || self.double_talk
            || self.dec_d.len() < AEC_DECIM_CORR_LEN
        {
            return;
        }
        let max_dec_lag = self.cfg.max_delay_samples / AEC_DECIM_FACTOR;
        if self.dec_x.len() < AEC_DECIM_CORR_LEN + max_dec_lag {
            return;
        }
        let n = AEC_DECIM_CORR_LEN;
        let x_len = self.dec_x.len();
        let d_start = self.dec_d.len() - n;

        let mut e_d = 0.0f64;
        for i in 0..n {
            let v = self.dec_d[d_start + i] as f64;
            e_d += v * v;
        }
        if e_d < 1e-6 {
            return;
        }

        let mut best_lag = 0usize;
        let mut best_corr = 0.0f64;
        for lag in 0..=max_dec_lag {
            let x_start = x_len - n - lag;
            let mut dot = 0.0f64;
            let mut e_x = 0.0f64;
            for i in 0..n {
                let d = self.dec_d[d_start + i] as f64;
                let x = self.dec_x[x_start + i] as f64;
                dot += d * x;
                e_x += x * x;
            }
            if e_x > 1e-6 {
                let corr = dot.abs() / (e_d * e_x).sqrt();
                if corr > best_corr {
                    best_corr = corr;
                    best_lag = lag;
                }
            }
        }

        if best_corr >= 0.25 {
            let raw_lag = best_lag * AEC_DECIM_FACTOR;
            let target = if raw_lag < self.cfg.filter_len.saturating_sub(64) {
                0
            } else {
                raw_lag.saturating_sub(32).min(self.cfg.max_delay_samples)
            };
            if target.abs_diff(self.bulk_delay) >= 32 {
                self.bulk_delay = target;
                self.w_bg.fill(0.0);
                self.w_fg.fill(0.0);
                self.copy_confirm_blocks = 0;
                self.p_y_fg = 0.0;
                self.r_dy = 0.0;
            }
        }
    }

    /// Cancels acoustic echo from `mic_frame` in place given time-aligned far-end `ref_frame` (16 kHz mono).
    pub fn process_frame_f32(&mut self, mic_frame: &mut [f32], ref_frame: &[f32]) -> AecStats {
        let len = mic_frame.len();
        if len == 0 {
            return self.stats();
        }
        let filter_len = self.cfg.filter_len;
        let min_ref_energy =
            self.cfg.min_ref_rms * self.cfg.min_ref_rms * (filter_len as f32);
        let alpha = 0.01f32;
        let dec_x_cap = (self.cfg.max_delay_samples / AEC_DECIM_FACTOR) + AEC_DECIM_CORR_LEN + 8;
        let mut any_far_end_active = false;

        for i in 0..len {
            let raw_d = mic_frame[i];
            let d = if raw_d.is_finite() {
                raw_d.clamp(-1.0, 1.0)
            } else {
                mic_frame[i] = 0.0;
                0.0
            };
            let x_new = ref_frame
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(-1.0, 1.0))
                .unwrap_or(0.0);

            let x_pre_new = x_new - 0.75 * self.prev_x;
            let d_pre = d - 0.75 * self.prev_d;
            self.prev_x = x_new;
            self.prev_d = d;

            // Push into backward mirrored rings so active slices are contiguous.
            self.write_idx = if self.write_idx == 0 {
                self.hist_len - 1
            } else {
                self.write_idx - 1
            };
            self.x_buf[self.write_idx] = x_new;
            self.x_buf[self.write_idx + self.hist_len] = x_new;
            self.x_pre_buf[self.write_idx] = x_pre_new;
            self.x_pre_buf[self.write_idx + self.hist_len] = x_pre_new;

            // Update 8x boxcar decimated streams for coarse delay estimation.
            if self.cfg.max_delay_samples > 0 {
                self.dec_acc_x += x_new;
                self.dec_acc_d += d;
                self.dec_sub += 1;
                if self.dec_sub >= AEC_DECIM_FACTOR {
                    let inv = 1.0 / (AEC_DECIM_FACTOR as f32);
                    self.dec_x.push_back(self.dec_acc_x * inv);
                    while self.dec_x.len() > dec_x_cap {
                        self.dec_x.pop_front();
                    }
                    self.dec_d.push_back(self.dec_acc_d * inv);
                    while self.dec_d.len() > AEC_DECIM_CORR_LEN {
                        self.dec_d.pop_front();
                    }
                    self.dec_acc_x = 0.0;
                    self.dec_acc_d = 0.0;
                    self.dec_sub = 0;
                    self.dec_since_est += 1;
                    if self.dec_since_est >= AEC_DECIM_CORR_LEN / 2 {
                        self.dec_since_est = 0;
                        self.update_bulk_delay_estimate();
                    }
                }
            }

            let base = self.write_idx + self.bulk_delay;
            let x_win = &self.x_buf[base..base + filter_len];
            let x_pre_win = &self.x_pre_buf[base..base + filter_len];

            let mut x_energy = 0.0f32;
            let mut x_pre_energy = 0.0f32;
            let mut x_max_abs = 0.0f32;
            let mut y_fg = 0.0f32;
            let mut y_bg = 0.0f32;
            let mut y_bg_pre = 0.0f32;
            for k in 0..filter_len {
                let xk = x_win[k];
                let xpk = x_pre_win[k];
                x_energy += xk * xk;
                x_pre_energy += xpk * xpk;
                let ax = xk.abs();
                if ax > x_max_abs {
                    x_max_abs = ax;
                }
                y_fg += self.w_fg[k] * xk;
                y_bg += self.w_bg[k] * xk;
                y_bg_pre += self.w_bg[k] * xpk;
            }

            if x_energy < min_ref_energy {
                self.far_end_active = false;
                self.hangover_remaining = self.hangover_remaining.saturating_sub(1);
                self.double_talk = false;
                // Exact passthrough when far-end is silent: zero distortion on near-end speech.
                continue;
            }
            self.far_end_active = true;
            any_far_end_active = true;

            let e_fg = d - y_fg;
            let e_bg = d - y_bg;
            let e_bg_pre = d_pre - y_bg_pre;

            // Update smoothed power/correlation statistics for NCC double-talk detector.
            self.p_d = (1.0 - alpha) * self.p_d + alpha * (d * d);
            self.p_y_fg = (1.0 - alpha) * self.p_y_fg + alpha * (y_fg * y_fg);
            self.r_dy = (1.0 - alpha) * self.r_dy + alpha * (d * y_fg);

            let geigel_dtd = d.abs() > self.cfg.geigel_threshold * x_max_abs;
            let ncc_dtd = if self.erle_db >= 6.0 && self.p_y_fg > 1e-6 && self.p_d > 1.75 * self.p_y_fg {
                let denom = (self.p_d * self.p_y_fg + 1e-12).sqrt();
                let ncc = (self.r_dy / denom).clamp(-1.0, 1.0);
                ncc < self.cfg.ncc_dtd_threshold
            } else {
                false
            };

            if geigel_dtd || ncc_dtd {
                self.hangover_remaining = self.cfg.dtd_hangover_samples;
            } else if self.hangover_remaining > 0 {
                self.hangover_remaining -= 1;
            }
            self.double_talk = self.hangover_remaining > 0;

            // Background pre-whitened NLMS update runs strictly when double-talk is absent.
            // Because LTI echo path commutes with 1-tap pre-emphasis, `w_bg` converges rapidly
            // to the exact raw impulse response even on strongly colored speech.
            if !self.double_talk {
                let step = self.cfg.step_size * e_bg_pre / (x_pre_energy + self.cfg.regularization);
                for k in 0..filter_len {
                    let next = self.w_bg[k] + step * x_pre_win[k];
                    self.w_bg[k] = next.clamp(-4.0, 4.0);
                }
            }

            // Two-path shadow filter validation & transfer every 10 ms.
            self.blk_d2 += (d as f64) * (d as f64);
            self.blk_efg2 += (e_fg as f64) * (e_fg as f64);
            self.blk_ebg2 += (e_bg as f64) * (e_bg as f64);
            self.blk_had_dt |= self.double_talk;
            self.blk_count += 1;

            if self.blk_count >= AEC_SHADOW_BLOCK_LEN {
                if !self.blk_had_dt
                    && self.blk_ebg2 < self.blk_efg2 * 0.985
                    && self.blk_ebg2 < self.blk_d2 * 0.97
                {
                    self.copy_confirm_blocks += 1;
                    if self.copy_confirm_blocks >= 2 {
                        self.w_fg.copy_from_slice(&self.w_bg);
                        self.copy_confirm_blocks = 0;
                    }
                } else if self.blk_ebg2 > self.blk_efg2 * 1.35 + 1e-7 {
                    // Revert diverged background filter back to validated foreground weights.
                    self.w_bg.copy_from_slice(&self.w_fg);
                    self.copy_confirm_blocks = 0;
                } else {
                    self.copy_confirm_blocks = 0;
                }

                if !self.blk_had_dt && self.blk_d2 > 1e-7 {
                    let inst_erle =
                        (10.0 * (self.blk_d2 / self.blk_efg2.max(1e-10)).log10()).clamp(0.0, 60.0)
                            as f32;
                    self.erle_db = 0.8 * self.erle_db + 0.2 * inst_erle;
                }

                self.blk_count = 0;
                self.blk_d2 = 0.0;
                self.blk_efg2 = 0.0;
                self.blk_ebg2 = 0.0;
                self.blk_had_dt = false;
            }

            mic_frame[i] = if e_fg.is_finite() {
                e_fg.clamp(-1.0, 1.0)
            } else {
                d
            };
        }
        let mut st = self.stats();
        st.far_end_active = any_far_end_active;
        st
    }

    /// Cancels acoustic echo on 16 kHz mono PCM16 samples in place using a given float32 reference frame.
    pub fn process_frame_i16(&mut self, mic_pcm: &mut [i16], ref_frame: &[f32]) -> AecStats {
        if mic_pcm.is_empty() {
            return self.stats();
        }
        let mut mic_f32: Vec<f32> = mic_pcm.iter().map(|&s| s as f32 / 32768.0).collect();
        let stats = self.process_frame_f32(&mut mic_f32, ref_frame);
        if stats.far_end_active {
            for (dst, &src) in mic_pcm.iter_mut().zip(mic_f32.iter()) {
                *dst = (src.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            }
        }
        stats
    }

    /// Pulls an aligned reference frame from `ring` and applies echo cancellation to `mic_pcm` in place.
    pub fn process_with_ring_i16(
        &mut self,
        mic_pcm: &mut [i16],
        ring: &AecReferenceRing,
        now_us: u64,
    ) -> AecStats {
        if mic_pcm.is_empty() {
            return self.stats();
        }
        self.scratch_ref.resize(mic_pcm.len(), 0.0);
        let status = ring.read_aligned(&mut self.scratch_ref, now_us);
        if !status.has_reference {
            let zeros = vec![0.0f32; mic_pcm.len()];
            return self.process_frame_i16(mic_pcm, &zeros);
        }
        let ref_copy = self.scratch_ref.clone();
        self.process_frame_i16(mic_pcm, &ref_copy)
    }
}

/// Decoupled voice-input processing pipeline: CaptureSource + mono/16kHz + Optional AEC + Software AGC + PreferencePolicy Gate.
pub struct VoiceInputPipeline<S: AudioCaptureSource> {
    source: S,
    target_rate: u32,
    agc: AdaptiveAudioGain,
    gate: VoiceInputGate,
    speech_active: bool,
    aec: Option<(NlmsEchoCanceller, Arc<AecReferenceRing>)>,
}

impl<S: AudioCaptureSource> VoiceInputPipeline<S> {
    pub fn new(source: S, policy: &PreferencePolicy, agc: AdaptiveAudioGain) -> Self {
        Self {
            source,
            target_rate: 16_000,
            agc,
            gate: VoiceInputGate::from_policy(policy),
            speech_active: false,
            aec: None,
        }
    }

    /// Attaches an NLMS acoustic echo canceller backed by `ring` (runs before AGC/VAD/ASR).
    pub fn with_aec(mut self, ring: Arc<AecReferenceRing>, cfg: AecConfig) -> Self {
        self.aec = Some((NlmsEchoCanceller::new(cfg), ring));
        self
    }

    pub fn aec_stats(&self) -> Option<AecStats> {
        self.aec.as_ref().map(|(aec, _)| aec.stats())
    }

    pub fn gate(&self) -> &VoiceInputGate {
        &self.gate
    }

    pub fn gate_mut(&mut self) -> &mut VoiceInputGate {
        &mut self.gate
    }

    pub fn update_policy(&mut self, policy: &PreferencePolicy) {
        self.gate.sync_policy(policy);
    }

    pub fn set_speech_active(&mut self, active: bool) {
        self.speech_active = active;
    }

    pub fn source(&self) -> &S {
        &self.source
    }

    pub fn source_mut(&mut self) -> &mut S {
        &mut self.source
    }

    /// Reads and processes one frame. Enforces `PreferencePolicy::mic_enabled` as a hard gate.
    pub fn poll_frame(&mut self) -> Result<Option<ProcessedAudioFrame>> {
        if !self.gate.can_capture_mic() {
            return Ok(None);
        }
        let Some(raw) = self.source.read_frame()? else {
            return Ok(None);
        };
        let mut mono_16k = mix_and_resample_mono(
            &raw,
            self.source.channels(),
            self.source.sample_rate(),
            self.target_rate,
        );
        if let Some((ref mut aec, ref ring)) = self.aec {
            aec.process_with_ring_i16(&mut mono_16k, ring, aec_monotonic_us());
        }
        let (pcm_i16, pcm_f32, gain) = self.agc.process_i16(&mono_16k, self.speech_active);
        Ok(Some(ProcessedAudioFrame {
            pcm_i16,
            pcm_f32,
            gain,
            speech_language: self.gate.speech_language.clone(),
            voiceprint_required: self.gate.voiceprint_enabled,
        }))
    }

    /// Saves a WAV clip only if `PreferencePolicy` allows mic recordings; otherwise hard-blocks with `Ok(None)`.
    pub fn save_recording_if_allowed(
        &self,
        dir: impl AsRef<Path>,
        filename: &str,
        pcm_i16: &[i16],
    ) -> Result<Option<PathBuf>> {
        if !self.gate.can_record_audio() || pcm_i16.is_empty() {
            return Ok(None);
        }
        std::fs::create_dir_all(dir.as_ref())?;
        let path = dir.as_ref().join(filename);
        let wav = encode_wav_pcm16_mono(pcm_i16, self.target_rate);
        std::fs::write(&path, wav)?;
        Ok(Some(path))
    }
}

// -- Native Windows WASAPI Microphone & Process Loopback Capture (pure Rust COM, replaces C++ helper) --

const CLSID_MM_DEVICE_ENUMERATOR: GUID = GUID {
    data1: 0xBCDE0395,
    data2: 0xE52F,
    data3: 0x467C,
    data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
};
const IID_IMM_DEVICE_ENUMERATOR: GUID = GUID {
    data1: 0xA95664D2,
    data2: 0x9614,
    data3: 0x4F35,
    data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
};
const IID_IAUDIO_CLIENT: GUID = GUID {
    data1: 0x1CB9AD4C,
    data2: 0xDBFA,
    data3: 0x4C32,
    data4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
};
const IID_IAUDIO_CAPTURE_CLIENT: GUID = GUID {
    data1: 0xC8ADBD64,
    data2: 0xE71E,
    data3: 0x48A0,
    data4: [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
};
const IID_IUNKNOWN: GUID = GUID {
    data1: 0x00000000,
    data2: 0x0000,
    data3: 0x0000,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};
const IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER: GUID = GUID {
    data1: 0x41D949AB,
    data2: 0x9862,
    data3: 0x444A,
    data4: [0x80, 0xF6, 0xC2, 0x61, 0x33, 0x4D, 0xA5, 0xEB],
};
const IID_IAGILE_OBJECT: GUID = GUID {
    data1: 0x94EA2B94,
    data2: 0xE9CC,
    data3: 0x49E0,
    data4: [0xC0, 0xFF, 0xEE, 0x64, 0xCA, 0x8F, 0x5B, 0x90],
};

#[repr(C)]
struct PropertyKey {
    fmtid: GUID,
    pid: u32,
}

const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: GUID {
        data1: 0xA45C254E,
        data2: 0xDF1C,
        data3: 0x4EFD,
        data4: [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
    },
    pid: 14,
};

const E_PENDING: i32 = 0x8000_000Au32 as i32;
const E_CAPTURE: i32 = 1;
const E_CONSOLE: i32 = 0;
const DEVICE_STATE_ACTIVE: u32 = 0x1;
const STGM_READ: u32 = 0x0;
const VT_LPWSTR: u16 = 31;
const VT_BLOB: u16 = 65;

const AUDCLNT_SHAREMODE_SHARED: i32 = 0;
const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x0000_0002;

const AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK: u32 = 1;
const PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE: u32 = 0;
const PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioClientActivationParams {
    activation_type: u32,
    target_process_id: u32,
    process_loopback_mode: u32,
}

#[repr(C)]
struct PropVariantBlob {
    vt: u16,
    reserved1: u16,
    reserved2: u16,
    reserved3: u16,
    cb_size: u32,
    _pad: u32,
    p_blob_data: *mut u8,
}

#[repr(C)]
struct PropVariantLpwstr {
    vt: u16,
    reserved1: u16,
    reserved2: u16,
    reserved3: u16,
    pwsz_val: *mut u16,
    _pad: usize,
}

fn guid_eq(a: &GUID, b: &GUID) -> bool {
    a.data1 == b.data1 && a.data2 == b.data2 && a.data3 == b.data3 && a.data4 == b.data4
}

fn wide_null(s: &str) -> Vec<u16> {
    std::ffi::OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

unsafe fn wstr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while *ptr.add(len) != 0 {
        len += 1;
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
}

unsafe fn com_vtable(obj: *mut c_void) -> *const *const c_void {
    *(obj as *const *const *const c_void)
}

unsafe fn com_release(obj: *mut c_void) {
    if !obj.is_null() {
        let vt = com_vtable(obj);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vt.add(2));
        release(obj);
    }
}

struct ComGuard {
    should_uninit: bool,
}

impl ComGuard {
    fn init_mta() -> Result<Self> {
        let hr = unsafe { CoInitializeEx(ptr::null(), COINIT_MULTITHREADED as u32) };
        if hr == S_OK || hr == 1 {
            Ok(Self { should_uninit: true })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self {
                should_uninit: false,
            })
        } else {
            bail!("CoInitializeEx failed: 0x{:08x}", hr as u32);
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            unsafe { CoUninitialize() };
        }
    }
}

unsafe fn read_device_id_and_name(dev: *mut c_void) -> Result<(String, String)> {
    let vt = com_vtable(dev);
    let get_id: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> i32 =
        std::mem::transmute(*vt.add(5));
    let mut id_ptr: *mut u16 = ptr::null_mut();
    let hr = get_id(dev, &mut id_ptr);
    if hr < 0 {
        bail!("IMMDevice::GetId failed: 0x{:08x}", hr as u32);
    }
    let id = wstr_to_string(id_ptr);
    CoTaskMemFree(id_ptr as *const c_void);

    let open_store: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(*vt.add(4));
    let mut store: *mut c_void = ptr::null_mut();
    let mut name = String::new();
    if open_store(dev, STGM_READ, &mut store) >= 0 && !store.is_null() {
        let svt = com_vtable(store);
        let get_val: unsafe extern "system" fn(
            *mut c_void,
            *const PropertyKey,
            *mut PropVariantLpwstr,
        ) -> i32 = std::mem::transmute(*svt.add(5));
        let mut pv = PropVariantLpwstr {
            vt: 0,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            pwsz_val: ptr::null_mut(),
            _pad: 0,
        };
        if get_val(store, &PKEY_DEVICE_FRIENDLY_NAME, &mut pv) >= 0 && pv.vt == VT_LPWSTR {
            name = wstr_to_string(pv.pwsz_val);
            CoTaskMemFree(pv.pwsz_val as *const c_void);
        }
        com_release(store);
    }
    Ok((id, name))
}

/// Enumerates active Windows WASAPI capture (microphone) endpoints (default device first).
pub fn enumerate_wasapi_input_devices() -> Result<Vec<AudioInputDevice>> {
    let _com = ComGuard::init_mta()?;
    unsafe {
        let mut enumerator: *mut c_void = ptr::null_mut();
        let hr = CoCreateInstance(
            &CLSID_MM_DEVICE_ENUMERATOR,
            ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMM_DEVICE_ENUMERATOR,
            &mut enumerator,
        );
        if hr < 0 || enumerator.is_null() {
            bail!("CoCreateInstance(MMDeviceEnumerator) failed: 0x{:08x}", hr as u32);
        }
        let evt = com_vtable(enumerator);

        // Read default capture device ID
        let get_default: unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*evt.add(4));
        let mut default_id = String::new();
        let mut def_dev: *mut c_void = ptr::null_mut();
        if get_default(enumerator, E_CAPTURE, E_CONSOLE, &mut def_dev) >= 0 && !def_dev.is_null() {
            if let Ok((id, _)) = read_device_id_and_name(def_dev) {
                default_id = id;
            }
            com_release(def_dev);
        }

        // Enumerate all active capture devices
        let enum_eps: unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*evt.add(3));
        let mut coll: *mut c_void = ptr::null_mut();
        let hr = enum_eps(enumerator, E_CAPTURE, DEVICE_STATE_ACTIVE, &mut coll);
        com_release(enumerator);
        if hr < 0 || coll.is_null() {
            bail!("EnumAudioEndpoints(eCapture) failed: 0x{:08x}", hr as u32);
        }

        let cvt = com_vtable(coll);
        let get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
            std::mem::transmute(*cvt.add(3));
        let get_item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*cvt.add(4));
        let mut count = 0u32;
        let _ = get_count(coll, &mut count);
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut dev: *mut c_void = ptr::null_mut();
            if get_item(coll, i, &mut dev) >= 0 && !dev.is_null() {
                if let Ok((id, name)) = read_device_id_and_name(dev) {
                    let is_default = !default_id.is_empty() && id == default_id;
                    out.push(AudioInputDevice {
                        id,
                        name,
                        is_default,
                    });
                }
                com_release(dev);
            }
        }
        com_release(coll);
        out.sort_by(|a, b| b.is_default.cmp(&a.is_default).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }
}

/// Structured WASAPI capture error preserving the exact COM `HRESULT` for hot-swap classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasapiCaptureError {
    pub op: &'static str,
    pub hr: i32,
}

impl WasapiCaptureError {
    pub fn kind(self) -> AudioErrorKind {
        classify_wasapi_hresult(self.hr)
    }
}

impl std::fmt::Display for WasapiCaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} failed: 0x{:08x}", self.op, self.hr as u32)
    }
}

impl std::error::Error for WasapiCaptureError {}

/// Extracts the [`AudioErrorKind`] from any capture error (structured HRESULT, typed device error, or message fallback).
pub fn classify_capture_error(err: &anyhow::Error) -> AudioErrorKind {
    for cause in err.chain() {
        if let Some(we) = cause.downcast_ref::<WasapiCaptureError>() {
            return we.kind();
        }
    }
    classify_audio_error(err)
}

/// Deterministic capture hot-swap recovery driver shared by `WasapiMicCapture` and `ProcessLoopbackCapture`.
/// Guarantees that releasing an invalidated inner handle NEVER sets the parent's `stopped` flag,
/// while honoring both parent `stopped` and an optional external shutdown `Arc<AtomicBool>`.
fn run_capture_recovery_loop<T, F>(
    stopped: &AtomicBool,
    external_cancel: Option<&AtomicBool>,
    stop_event: Option<isize>,
    backoff: &mut HotSwapBackoff,
    mut try_reopen: F,
) -> Result<Option<T>>
where
    F: FnMut() -> Result<T>,
{
    let is_cancelled = || {
        stopped.load(Ordering::Acquire)
            || external_cancel.is_some_and(|ext| ext.load(Ordering::Acquire))
    };
    backoff.reset();
    let mut last_err: Option<anyhow::Error> = None;
    while let Some(delay) = backoff.next_delay() {
        if is_cancelled() {
            return Ok(None);
        }
        if !wait_interruptible_with_flags(delay, stopped, external_cancel, stop_event) {
            return Ok(None);
        }
        match try_reopen() {
            Ok(inner) => {
                backoff.reset();
                return Ok(Some(inner));
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("WASAPI capture hot-swap recovery exhausted")))
}

const IDLE_HEALTH_PROBE_TIMEOUTS: u32 = 10; // ~2.0 s of silent wait triggers GetCurrentPadding probe

/// Shared low-level WASAPI `IAudioClient` + `IAudioCaptureClient` reader used by both Mic and Process Loopback.
struct WasapiCaptureInner {
    _com: ComGuard,
    audio_client: *mut c_void,
    capture_client: *mut c_void,
    event: HANDLE,
    stop_event: HANDLE,
    stopped: Arc<AtomicBool>,
    external_cancel: Option<Arc<AtomicBool>>,
    block_align: usize,
    wait_timeout_ms: u32,
    consecutive_timeouts: u32,
    started: bool,
}

unsafe impl Send for WasapiCaptureInner {}

struct AudioClientInitSpec {
    sample_rate: u32,
    channels: u16,
    extra_flags: u32,
    stopped: Arc<AtomicBool>,
    external_cancel: Option<Arc<AtomicBool>>,
}

impl WasapiCaptureInner {
    fn is_cancelled(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
            || self
                .external_cancel
                .as_ref()
                .is_some_and(|ext| ext.load(Ordering::Acquire))
    }

    unsafe fn init_from_audio_client(
        com: ComGuard,
        audio_client: *mut c_void,
        spec: AudioClientInitSpec,
    ) -> Result<Self> {
        let AudioClientInitSpec {
            sample_rate,
            channels,
            extra_flags,
            stopped,
            external_cancel,
        } = spec;
        let format = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: channels,
            nSamplesPerSec: sample_rate,
            nAvgBytesPerSec: sample_rate * (channels as u32) * 2,
            nBlockAlign: channels * 2,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        let flags = extra_flags
            | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

        let ac_vt = com_vtable(audio_client);
        let init_fn: unsafe extern "system" fn(
            *mut c_void,
            i32,
            u32,
            i64,
            i64,
            *const WAVEFORMATEX,
            *const GUID,
        ) -> i32 = std::mem::transmute(*ac_vt.add(3));
        let hr = init_fn(
            audio_client,
            AUDCLNT_SHAREMODE_SHARED,
            flags,
            0,
            0,
            &format,
            ptr::null(),
        );
        if hr < 0 {
            com_release(audio_client);
            return Err(WasapiCaptureError {
                op: "IAudioClient::Initialize",
                hr,
            }
            .into());
        }

        let event = CreateEventW(ptr::null(), 0, 0, ptr::null());
        if event.is_null() {
            com_release(audio_client);
            bail!("CreateEventW failed for WASAPI capture");
        }
        let stop_event = CreateEventW(ptr::null(), 1, 0, ptr::null());
        if stop_event.is_null() {
            CloseHandle(event);
            com_release(audio_client);
            bail!("CreateEventW(stop) failed for WASAPI capture");
        }
        if stopped.load(Ordering::Acquire)
            || external_cancel
                .as_ref()
                .is_some_and(|ext| ext.load(Ordering::Acquire))
        {
            SetEvent(stop_event);
        }

        let set_event: unsafe extern "system" fn(*mut c_void, HANDLE) -> i32 =
            std::mem::transmute(*ac_vt.add(13));
        let hr = set_event(audio_client, event);
        if hr < 0 {
            CloseHandle(stop_event);
            CloseHandle(event);
            com_release(audio_client);
            return Err(WasapiCaptureError {
                op: "IAudioClient::SetEventHandle",
                hr,
            }
            .into());
        }

        let get_service: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32 =
            std::mem::transmute(*ac_vt.add(14));
        let mut capture_client: *mut c_void = ptr::null_mut();
        let hr = get_service(audio_client, &IID_IAUDIO_CAPTURE_CLIENT, &mut capture_client);
        if hr < 0 || capture_client.is_null() {
            CloseHandle(stop_event);
            CloseHandle(event);
            com_release(audio_client);
            return Err(WasapiCaptureError {
                op: "IAudioClient::GetService(IAudioCaptureClient)",
                hr,
            }
            .into());
        }

        let start_fn: unsafe extern "system" fn(*mut c_void) -> i32 =
            std::mem::transmute(*ac_vt.add(10));
        let hr = start_fn(audio_client);
        if hr < 0 {
            com_release(capture_client);
            CloseHandle(stop_event);
            CloseHandle(event);
            com_release(audio_client);
            return Err(WasapiCaptureError {
                op: "IAudioClient::Start",
                hr,
            }
            .into());
        }

        Ok(Self {
            _com: com,
            audio_client,
            capture_client,
            event,
            stop_event,
            stopped,
            external_cancel,
            block_align: (channels as usize) * 2,
            wait_timeout_ms: 50,
            consecutive_timeouts: 0,
            started: true,
        })
    }

    fn read_packet(&mut self) -> Result<Option<Vec<i16>>> {
        if !self.started || self.is_cancelled() {
            return Ok(None);
        }
        unsafe {
            let handles = [self.stop_event, self.event];
            let wait = WaitForMultipleObjects(2, handles.as_ptr(), 0, self.wait_timeout_ms);
            if wait == WAIT_OBJECT_0 || self.is_cancelled() {
                return Ok(None);
            }
            if wait == WAIT_TIMEOUT {
                self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
                if self.consecutive_timeouts >= IDLE_HEALTH_PROBE_TIMEOUTS * 4 {
                    self.consecutive_timeouts = 0;
                    // Probe IAudioClient::GetCurrentPadding (vtable slot 6) to detect silent unplug/HFP switch.
                    let ac_vt = com_vtable(self.audio_client);
                    let get_padding: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                        std::mem::transmute(*ac_vt.add(6));
                    let mut padding = 0u32;
                    let hr = get_padding(self.audio_client, &mut padding);
                    if hr < 0 {
                        return Err(WasapiCaptureError {
                            op: "IAudioClient::GetCurrentPadding",
                            hr,
                        }
                        .into());
                    }
                }
                return Ok(None);
            }
            if wait != WAIT_OBJECT_0 + 1 {
                return Ok(None);
            }
            self.consecutive_timeouts = 0;

            let cc_vt = com_vtable(self.capture_client);
            let next_pkt: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(*cc_vt.add(5));
            let get_buf: unsafe extern "system" fn(
                *mut c_void,
                *mut *mut u8,
                *mut u32,
                *mut u32,
                *mut u64,
                *mut u64,
            ) -> i32 = std::mem::transmute(*cc_vt.add(3));
            let rel_buf: unsafe extern "system" fn(*mut c_void, u32) -> i32 =
                std::mem::transmute(*cc_vt.add(4));

            let mut out = Vec::new();
            loop {
                let mut frames = 0u32;
                let hr = next_pkt(self.capture_client, &mut frames);
                if hr < 0 {
                    return Err(WasapiCaptureError {
                        op: "IAudioCaptureClient::GetNextPacketSize",
                        hr,
                    }
                    .into());
                }
                if frames == 0 {
                    break;
                }
                let mut data: *mut u8 = ptr::null_mut();
                let mut read_frames = frames;
                let mut flags = 0u32;
                let mut dev_pos = 0u64;
                let mut qpc_pos = 0u64;
                let hr = get_buf(
                    self.capture_client,
                    &mut data,
                    &mut read_frames,
                    &mut flags,
                    &mut dev_pos,
                    &mut qpc_pos,
                );
                if hr < 0 {
                    return Err(WasapiCaptureError {
                        op: "IAudioCaptureClient::GetBuffer",
                        hr,
                    }
                    .into());
                }
                let sample_count = (read_frames as usize) * (self.block_align / 2);
                if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data.is_null() {
                    out.resize(out.len() + sample_count, 0i16);
                } else {
                    let bytes = std::slice::from_raw_parts(data, sample_count * 2);
                    out.reserve(sample_count);
                    for c in bytes.chunks_exact(2) {
                        out.push(i16::from_le_bytes([c[0], c[1]]));
                    }
                }
                let rel_hr = rel_buf(self.capture_client, read_frames);
                if rel_hr < 0 {
                    return Err(WasapiCaptureError {
                        op: "IAudioCaptureClient::ReleaseBuffer",
                        hr: rel_hr,
                    }
                    .into());
                }
            }
            if out.is_empty() {
                Ok(None)
            } else {
                Ok(Some(out))
            }
        }
    }

    /// Stops the COM audio stream and signals this inner handle's local event WITHOUT mutating
    /// the parent's `stopped` flag (safe to invoke from `Drop` during hot-swap recovery).
    fn release_stream(&mut self) {
        unsafe {
            if !self.stop_event.is_null() {
                SetEvent(self.stop_event);
            }
        }
        if self.started {
            self.started = false;
            unsafe {
                let ac_vt = com_vtable(self.audio_client);
                let stop_fn: unsafe extern "system" fn(*mut c_void) -> i32 =
                    std::mem::transmute(*ac_vt.add(11));
                let _ = stop_fn(self.audio_client);
            }
        }
    }

    fn signal_stop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        self.release_stream();
    }
}

impl Drop for WasapiCaptureInner {
    fn drop(&mut self) {
        // Never set parent `self.stopped` here: dropping an invalidated inner handle during
        // hot-swap recovery must leave parent `stopped == false` so recovery retries execute!
        self.release_stream();
        unsafe {
            com_release(self.capture_client);
            if !self.stop_event.is_null() {
                CloseHandle(self.stop_event);
            }
            if !self.event.is_null() {
                CloseHandle(self.event);
            }
            com_release(self.audio_client);
        }
    }
}

/// Native Windows WASAPI microphone capture supporting:
/// - Endpoint selection by ID or normalized friendly name,
/// - Pure-Rust NLMS+DTD acoustic echo cancellation against [`global_aec_reference_ring`],
/// - Automatic hot-swap recovery on `AUDCLNT_E_DEVICE_INVALIDATED`, `AUDCLNT_E_SERVICE_NOT_RUNNING`,
///   and Bluetooth HFP profile transitions with bounded interruptible exponential backoff.
pub struct WasapiMicCapture {
    inner: Option<WasapiCaptureInner>,
    preferred_id: Option<String>,
    preferred_name: Option<String>,
    sample_rate: u32,
    channels: u16,
    device_name: String,
    active_endpoint_id: Option<String>,
    stopped: Arc<AtomicBool>,
    external_cancel: Option<Arc<AtomicBool>>,
    stop_event: isize,
    backoff: HotSwapBackoff,
    aec_enabled: bool,
    aec: NlmsEchoCanceller,
    aec_ring: Arc<AecReferenceRing>,
}

impl WasapiMicCapture {
    fn is_cancelled(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
            || self
                .external_cancel
                .as_ref()
                .is_some_and(|ext| ext.load(Ordering::Acquire))
    }

    fn open_endpoint_inner(
        endpoint_id: &str,
        sample_rate: u32,
        channels: u16,
        stopped: Arc<AtomicBool>,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> Result<WasapiCaptureInner> {
        let com = ComGuard::init_mta()?;
        unsafe {
            let mut enumerator: *mut c_void = ptr::null_mut();
            let hr = CoCreateInstance(
                &CLSID_MM_DEVICE_ENUMERATOR,
                ptr::null_mut(),
                CLSCTX_ALL,
                &IID_IMM_DEVICE_ENUMERATOR,
                &mut enumerator,
            );
            if hr < 0 || enumerator.is_null() {
                return Err(WasapiCaptureError {
                    op: "CoCreateInstance(MMDeviceEnumerator)",
                    hr,
                }
                .into());
            }
            let evt = com_vtable(enumerator);
            let get_dev: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32 =
                std::mem::transmute(*evt.add(5));
            let wid = wide_null(endpoint_id);
            let mut dev: *mut c_void = ptr::null_mut();
            let hr = get_dev(enumerator, wid.as_ptr(), &mut dev);
            com_release(enumerator);
            if hr < 0 || dev.is_null() {
                return Err(WasapiCaptureError {
                    op: "IMMDeviceEnumerator::GetDevice",
                    hr,
                }
                .into());
            }

            let dvt = com_vtable(dev);
            let activate: unsafe extern "system" fn(
                *mut c_void,
                *const GUID,
                u32,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*dvt.add(3));
            let mut audio_client: *mut c_void = ptr::null_mut();
            let hr = activate(dev, &IID_IAUDIO_CLIENT, CLSCTX_ALL, ptr::null_mut(), &mut audio_client);
            com_release(dev);
            if hr < 0 || audio_client.is_null() {
                return Err(WasapiCaptureError {
                    op: "IMMDevice::Activate(IAudioClient)",
                    hr,
                }
                .into());
            }

            WasapiCaptureInner::init_from_audio_client(
                com,
                audio_client,
                AudioClientInitSpec {
                    sample_rate: sample_rate.max(8_000),
                    channels: channels.clamp(1, 2),
                    extra_flags: 0,
                    stopped,
                    external_cancel,
                },
            )
        }
    }

    pub fn open(
        preferred_id: Option<&str>,
        preferred_name: Option<&str>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Self> {
        Self::open_with_cancel(preferred_id, preferred_name, sample_rate, channels, None)
    }

    pub fn open_with_cancel(
        preferred_id: Option<&str>,
        preferred_name: Option<&str>,
        sample_rate: u32,
        channels: u16,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self> {
        let devices = enumerate_wasapi_input_devices()?;
        let chosen = select_input_device(&devices, preferred_id, preferred_name)?.clone();
        let stopped = Arc::new(AtomicBool::new(false));
        let stop_event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
        if stop_event.is_null() {
            bail!("CreateEventW(mic_stop) failed");
        }
        let sr = sample_rate.max(8_000);
        let ch = channels.clamp(1, 2);
        let inner = match Self::open_endpoint_inner(
            &chosen.id,
            sr,
            ch,
            Arc::clone(&stopped),
            external_cancel.clone(),
        ) {
            Ok(inner) => inner,
            Err(err) => {
                unsafe { CloseHandle(stop_event) };
                return Err(err);
            }
        };
        let pref_id = preferred_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        // Preserve the resolved friendly name for Bluetooth A2DP <-> HFP profile-switch matching
        // when the saved preference is a Core Audio GUID (or passed identically as both id & name).
        let pref_name = match preferred_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(name) if pref_id.as_deref() != Some(name) => Some(name.to_string()),
            Some(_) => Some(chosen.name.clone()),
            None if pref_id.is_some() => Some(chosen.name.clone()),
            None => None,
        };
        Ok(Self {
            inner: Some(inner),
            preferred_id: pref_id,
            preferred_name: pref_name,
            sample_rate: sr,
            channels: ch,
            device_name: chosen.name,
            active_endpoint_id: Some(chosen.id),
            stopped,
            external_cancel,
            stop_event: stop_event as isize,
            backoff: HotSwapBackoff::new(HotSwapBackoffConfig {
                initial_ms: 50,
                max_ms: 1_200,
                max_attempts: 6,
            }),
            aec_enabled: sr == AEC_SAMPLE_RATE && ch == 1,
            aec: NlmsEchoCanceller::default(),
            aec_ring: Arc::clone(global_aec_reference_ring()),
        })
    }

    /// Attaches an external shutdown cancellation flag so hot-swap backoff and packet waits abort immediately.
    pub fn with_cancel_flag(mut self, cancel: Arc<AtomicBool>) -> Self {
        if let Some(ref mut inner) = self.inner {
            inner.external_cancel = Some(Arc::clone(&cancel));
        }
        self.external_cancel = Some(cancel);
        self
    }

    pub fn set_aec_enabled(&mut self, enabled: bool) {
        self.aec_enabled = enabled;
        if !enabled {
            self.aec.reset();
        }
    }

    pub fn aec_stats(&self) -> AecStats {
        self.aec.stats()
    }

    fn try_recover_capture(&mut self, trigger_kind: AudioErrorKind) -> Result<bool> {
        // Release the invalidated audio client immediately without flipping parent `self.stopped`.
        self.inner.take();
        let pref_id = self.preferred_id.clone();
        let pref_name = self.preferred_name.clone();
        let sr = self.sample_rate;
        let ch = self.channels;
        let stopped_arc = Arc::clone(&self.stopped);
        let ext_arc = self.external_cancel.clone();

        let recovered = run_capture_recovery_loop(
            &self.stopped,
            self.external_cancel.as_deref(),
            Some(self.stop_event),
            &mut self.backoff,
            move || {
                let endpoints = enumerate_endpoints(EndpointDirection::Input);
                let resolved = resolve_endpoint(
                    &endpoints,
                    pref_id.as_deref(),
                    pref_name.as_deref(),
                )
                .ok_or_else(|| anyhow::anyhow!("no matching active Windows capture endpoint available"))?;
                let new_inner = Self::open_endpoint_inner(
                    &resolved.endpoint.id,
                    sr,
                    ch,
                    Arc::clone(&stopped_arc),
                    ext_arc.clone(),
                )?;
                Ok((new_inner, resolved))
            },
        )?;

        if let Some((new_inner, resolved)) = recovered {
            let endpoint_changed =
                self.active_endpoint_id.as_deref() != Some(resolved.endpoint.id.as_str());
            if endpoint_changed {
                self.aec.reset();
            }
            tracing::info!(
                "WASAPI mic hot-swap recovered ({trigger_kind:?}, match={:?}): {} -> {}",
                resolved.match_kind,
                self.device_name,
                resolved.endpoint.name
            );
            self.device_name = resolved.endpoint.name;
            self.active_endpoint_id = Some(resolved.endpoint.id);
            self.inner = Some(new_inner);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

impl Drop for WasapiMicCapture {
    fn drop(&mut self) {
        self.stop();
        self.inner.take();
        if self.stop_event != 0 {
            unsafe { CloseHandle(self.stop_event as HANDLE) };
            self.stop_event = 0;
        }
    }
}

impl AudioCaptureSource for WasapiMicCapture {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
        if self.is_cancelled() {
            return Ok(None);
        }
        if self.inner.is_none() {
            if !self.try_recover_capture(AudioErrorKind::DeviceInvalidated)? {
                return Ok(None);
            }
        }
        let read_res = match self.inner.as_mut() {
            Some(inner) => inner.read_packet(),
            None => return Ok(None),
        };
        match read_res {
            Ok(Some(mut pcm)) => {
                self.backoff.reset();
                if self.aec_enabled && self.sample_rate == AEC_SAMPLE_RATE && self.channels == 1 {
                    self.aec
                        .process_with_ring_i16(&mut pcm, &self.aec_ring, aec_monotonic_us());
                }
                Ok(Some(pcm))
            }
            Ok(None) => Ok(None),
            Err(err) => {
                let kind = classify_capture_error(&err);
                if kind.is_recoverable() && !self.is_cancelled() {
                    tracing::warn!("WASAPI mic capture interrupted ({kind:?}): {err}");
                    let recovered = self.try_recover_capture(kind)?;
                    if recovered || self.is_cancelled() {
                        return Ok(None);
                    }
                }
                Err(err)
            }
        }
    }

    fn stop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if self.stop_event != 0 {
            unsafe { SetEvent(self.stop_event as HANDLE) };
        }
        if let Some(ref mut inner) = self.inner {
            inner.signal_stop();
        }
    }
}

// -- Pure-Rust WASAPI Process Loopback Capture (replaces `native_audio/process_loopback_capture.cpp`) --

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopbackMode {
    /// Captures audio only from the target PID and its child process tree (focus window mode).
    IncludeProcessTree(u32),
    /// Captures all system audio EXCEPT the target PID and its child process tree (exclude Wife's own voice).
    ExcludeProcessTree(u32),
}

impl LoopbackMode {
    pub fn target_pid(self) -> u32 {
        match self {
            Self::IncludeProcessTree(pid) | Self::ExcludeProcessTree(pid) => pid,
        }
    }

    fn raw_mode(self) -> u32 {
        match self {
            Self::IncludeProcessTree(_) => PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
            Self::ExcludeProcessTree(_) => PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopbackConfig {
    pub mode: LoopbackMode,
    pub sample_rate: u32,
    pub channels: u16,
    pub activation_timeout_ms: u32,
}

impl LoopbackConfig {
    pub fn focus_pid(pid: u32) -> Self {
        Self {
            mode: LoopbackMode::IncludeProcessTree(pid),
            sample_rate: 16_000,
            channels: 1,
            activation_timeout_ms: 5_000,
        }
    }

    pub fn exclude_pid(pid: u32) -> Self {
        Self {
            mode: LoopbackMode::ExcludeProcessTree(pid),
            sample_rate: 16_000,
            channels: 1,
            activation_timeout_ms: 5_000,
        }
    }
}

type ActivateAudioInterfaceAsyncFn = unsafe extern "system" fn(
    device_interface_path: *const u16,
    riid: *const GUID,
    activation_params: *const PropVariantBlob,
    completion_handler: *mut c_void,
    activation_operation: *mut *mut c_void,
) -> i32;

/// Dynamically probes `Mmdevapi.dll` for `ActivateAudioInterfaceAsync` (Windows 10 20348+ process loopback).
pub fn is_process_loopback_supported() -> bool {
    unsafe {
        let Ok(lib) = Library::new("Mmdevapi.dll") else {
            return false;
        };
        lib.get::<ActivateAudioInterfaceAsyncFn>(b"ActivateAudioInterfaceAsync\0")
            .is_ok()
    }
}

#[repr(C)]
struct ActivationHandlerVtable {
    query_interface:
        unsafe extern "system" fn(*mut ActivationHandlerObj, *const GUID, *mut *mut c_void) -> i32,
    add_ref: unsafe extern "system" fn(*mut ActivationHandlerObj) -> u32,
    release: unsafe extern "system" fn(*mut ActivationHandlerObj) -> u32,
    activate_completed:
        unsafe extern "system" fn(*mut ActivationHandlerObj, *mut c_void) -> i32,
}

#[repr(C)]
struct ActivationHandlerObj {
    vtable: *const ActivationHandlerVtable,
    refs: AtomicU32,
    event: HANDLE,
    result_hr: AtomicI32,
    audio_client: AtomicPtr<c_void>,
}

static ACTIVATION_HANDLER_VTABLE: ActivationHandlerVtable = ActivationHandlerVtable {
    query_interface: handler_qi,
    add_ref: handler_add_ref,
    release: handler_release,
    activate_completed: handler_activate_completed,
};

unsafe extern "system" fn handler_qi(
    this: *mut ActivationHandlerObj,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    *out = ptr::null_mut();
    if iid.is_null() {
        return E_NOINTERFACE;
    }
    let g = &*iid;
    if guid_eq(g, &IID_IUNKNOWN)
        || guid_eq(g, &IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER)
        || guid_eq(g, &IID_IAGILE_OBJECT)
    {
        *out = this as *mut c_void;
        handler_add_ref(this);
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "system" fn handler_add_ref(this: *mut ActivationHandlerObj) -> u32 {
    (*this).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn handler_release(this: *mut ActivationHandlerObj) -> u32 {
    let prev = (*this).refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let obj = Box::from_raw(this);
        let client = obj.audio_client.swap(ptr::null_mut(), Ordering::AcqRel);
        if !client.is_null() {
            com_release(client);
        }
        if !obj.event.is_null() {
            CloseHandle(obj.event);
        }
        return 0;
    }
    prev - 1
}

unsafe extern "system" fn handler_activate_completed(
    this: *mut ActivationHandlerObj,
    operation: *mut c_void,
) -> i32 {
    let mut hr_out = E_FAIL;
    if !operation.is_null() {
        let op_vt = com_vtable(operation);
        let get_result: unsafe extern "system" fn(
            *mut c_void,
            *mut i32,
            *mut *mut c_void,
        ) -> i32 = std::mem::transmute(*op_vt.add(3));
        let mut activate_hr = E_FAIL;
        let mut activated: *mut c_void = ptr::null_mut();
        let hr = get_result(operation, &mut activate_hr, &mut activated);
        hr_out = if hr < 0 { hr } else { activate_hr };
        if hr_out >= 0 && !activated.is_null() {
            let unk_vt = com_vtable(activated);
            let qi: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32 =
                std::mem::transmute(*unk_vt.add(0));
            let mut client: *mut c_void = ptr::null_mut();
            hr_out = qi(activated, &IID_IAUDIO_CLIENT, &mut client);
            if hr_out >= 0 && !client.is_null() {
                let prev = (*this).audio_client.swap(client, Ordering::AcqRel);
                if !prev.is_null() {
                    com_release(prev);
                }
            }
        }
        if !activated.is_null() {
            com_release(activated);
        }
    }
    (*this).result_hr.store(hr_out, Ordering::Release);
    let _ = SetEvent((*this).event);
    S_OK
}

/// Pure-Rust WASAPI process-tree loopback capture (zero C++ subprocess, hot-swap auto-recovery).
pub struct ProcessLoopbackCapture {
    _mmdevapi: Library,
    inner: Option<WasapiCaptureInner>,
    config: LoopbackConfig,
    device_name: String,
    stopped: Arc<AtomicBool>,
    external_cancel: Option<Arc<AtomicBool>>,
    stop_event: isize,
    backoff: HotSwapBackoff,
}

impl ProcessLoopbackCapture {
    fn is_cancelled(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
            || self
                .external_cancel
                .as_ref()
                .is_some_and(|ext| ext.load(Ordering::Acquire))
    }

    fn activate_inner(
        mmdevapi: &Library,
        cfg: LoopbackConfig,
        stopped: Arc<AtomicBool>,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(WasapiCaptureInner, String)> {
        let pid = cfg.mode.target_pid();
        let activate_async: Symbol<'_, ActivateAudioInterfaceAsyncFn> = unsafe {
            mmdevapi.get(b"ActivateAudioInterfaceAsync\0")
        }
        .context("Mmdevapi.dll does not export ActivateAudioInterfaceAsync (requires Windows 10 20348+)")?;

        let com = ComGuard::init_mta()?;
        let mut params = AudioClientActivationParams {
            activation_type: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            target_process_id: pid,
            process_loopback_mode: cfg.mode.raw_mode(),
        };
        let prop = PropVariantBlob {
            vt: VT_BLOB,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            cb_size: std::mem::size_of::<AudioClientActivationParams>() as u32,
            _pad: 0,
            p_blob_data: (&mut params as *mut AudioClientActivationParams) as *mut u8,
        };

        let event = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
        if event.is_null() {
            bail!("CreateEventW failed for process loopback activation");
        }
        let handler = Box::into_raw(Box::new(ActivationHandlerObj {
            vtable: &ACTIVATION_HANDLER_VTABLE,
            refs: AtomicU32::new(1),
            event,
            result_hr: AtomicI32::new(E_PENDING),
            audio_client: AtomicPtr::new(ptr::null_mut()),
        }));

        let device_path = wide_null("VAD\\Process_Loopback");
        let mut operation: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            activate_async(
                device_path.as_ptr(),
                &IID_IAUDIO_CLIENT,
                &prop,
                handler as *mut c_void,
                &mut operation,
            )
        };
        if hr < 0 {
            unsafe { handler_release(handler) };
            return Err(WasapiCaptureError {
                op: "ActivateAudioInterfaceAsync",
                hr,
            }
            .into());
        }

        // Slice activation wait into <= 25 ms checks so shutdown cancels promptly instead of hanging.
        let mut wait = WAIT_TIMEOUT;
        let deadline =
            Instant::now() + std::time::Duration::from_millis(cfg.activation_timeout_ms as u64);
        let mut cancelled = false;
        loop {
            if stopped.load(Ordering::Acquire)
                || external_cancel
                    .as_ref()
                    .is_some_and(|ext| ext.load(Ordering::Acquire))
            {
                cancelled = true;
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let slice_ms = (deadline - now).as_millis().min(25).max(1) as u32;
            wait = unsafe { WaitForSingleObject((*handler).event, slice_ms) };
            if wait == WAIT_OBJECT_0 {
                break;
            }
        }
        let res_hr = unsafe { (*handler).result_hr.load(Ordering::Acquire) };
        let audio_client = unsafe {
            (*handler)
                .audio_client
                .swap(ptr::null_mut(), Ordering::AcqRel)
        };
        unsafe {
            if !operation.is_null() {
                com_release(operation);
            }
            handler_release(handler);
        }

        if cancelled {
            unsafe { com_release(audio_client) };
            bail!("WASAPI process loopback activation cancelled");
        }
        if wait != WAIT_OBJECT_0 {
            unsafe { com_release(audio_client) };
            bail!(
                "WASAPI process loopback activation timed out ({} ms)",
                cfg.activation_timeout_ms
            );
        }
        if res_hr < 0 || audio_client.is_null() {
            unsafe { com_release(audio_client) };
            return Err(WasapiCaptureError {
                op: "ActivateAudioInterfaceAsync(completed)",
                hr: res_hr,
            }
            .into());
        }

        let label = format!("ProcessLoopback(pid={pid})");
        let inner = unsafe {
            WasapiCaptureInner::init_from_audio_client(
                com,
                audio_client,
                AudioClientInitSpec {
                    sample_rate: cfg.sample_rate.max(8_000),
                    channels: cfg.channels.clamp(1, 2),
                    extra_flags: AUDCLNT_STREAMFLAGS_LOOPBACK,
                    stopped,
                    external_cancel,
                },
            )?
        };
        Ok((inner, label))
    }

    pub fn open(cfg: LoopbackConfig) -> Result<Self> {
        Self::open_with_cancel(cfg, None)
    }

    pub fn open_with_cancel(
        cfg: LoopbackConfig,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> Result<Self> {
        let pid = cfg.mode.target_pid();
        if pid == 0 {
            bail!("invalid target process id 0 for WASAPI process loopback");
        }
        let mmdevapi = unsafe { Library::new("Mmdevapi.dll") }
            .context("failed to load Mmdevapi.dll (WASAPI process loopback unavailable)")?;
        let stopped = Arc::new(AtomicBool::new(false));
        let stop_event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
        if stop_event.is_null() {
            bail!("CreateEventW(loopback_stop) failed");
        }
        let (inner, device_name) = match Self::activate_inner(
            &mmdevapi,
            cfg,
            Arc::clone(&stopped),
            external_cancel.clone(),
        ) {
            Ok(v) => v,
            Err(err) => {
                unsafe { CloseHandle(stop_event) };
                return Err(err);
            }
        };
        Ok(Self {
            _mmdevapi: mmdevapi,
            inner: Some(inner),
            config: cfg,
            device_name,
            stopped,
            external_cancel,
            stop_event: stop_event as isize,
            backoff: HotSwapBackoff::new(HotSwapBackoffConfig {
                initial_ms: 50,
                max_ms: 1_200,
                max_attempts: 6,
            }),
        })
    }

    /// Attaches an external shutdown cancellation flag so hot-swap backoff and activation abort immediately.
    pub fn with_cancel_flag(mut self, cancel: Arc<AtomicBool>) -> Self {
        if let Some(ref mut inner) = self.inner {
            inner.external_cancel = Some(Arc::clone(&cancel));
        }
        self.external_cancel = Some(cancel);
        self
    }

    pub fn mode(&self) -> LoopbackMode {
        self.config.mode
    }

    fn try_recover_loopback(&mut self, trigger_kind: AudioErrorKind) -> Result<bool> {
        // Release invalidated inner handle without mutating parent `self.stopped`.
        self.inner.take();
        let cfg = self.config;
        let stopped_arc = Arc::clone(&self.stopped);
        let ext_arc = self.external_cancel.clone();
        let mmdevapi = &self._mmdevapi;

        let recovered = run_capture_recovery_loop(
            &self.stopped,
            self.external_cancel.as_deref(),
            Some(self.stop_event),
            &mut self.backoff,
            || Self::activate_inner(mmdevapi, cfg, Arc::clone(&stopped_arc), ext_arc.clone()),
        )?;

        if let Some((new_inner, label)) = recovered {
            tracing::info!("WASAPI process loopback recovered ({trigger_kind:?}): {label}");
            self.device_name = label;
            self.inner = Some(new_inner);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

impl Drop for ProcessLoopbackCapture {
    fn drop(&mut self) {
        self.stop();
        self.inner.take();
        if self.stop_event != 0 {
            unsafe { CloseHandle(self.stop_event as HANDLE) };
            self.stop_event = 0;
        }
    }
}

impl AudioCaptureSource for ProcessLoopbackCapture {
    fn sample_rate(&self) -> u32 {
        self.config.sample_rate.max(8_000)
    }

    fn channels(&self) -> u16 {
        self.config.channels.clamp(1, 2)
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
        if self.is_cancelled() {
            return Ok(None);
        }
        if self.inner.is_none() {
            if !self.try_recover_loopback(AudioErrorKind::DeviceInvalidated)? {
                return Ok(None);
            }
        }
        let read_res = match self.inner.as_mut() {
            Some(inner) => inner.read_packet(),
            None => return Ok(None),
        };
        match read_res {
            Ok(frame) => {
                if frame.is_some() {
                    self.backoff.reset();
                }
                Ok(frame)
            }
            Err(err) => {
                let kind = classify_capture_error(&err);
                if kind.is_recoverable() && !self.is_cancelled() {
                    tracing::warn!("WASAPI loopback capture interrupted ({kind:?}): {err}");
                    let recovered = self.try_recover_loopback(kind)?;
                    if recovered || self.is_cancelled() {
                        return Ok(None);
                    }
                }
                Err(err)
            }
        }
    }

    fn stop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if self.stop_event != 0 {
            unsafe { SetEvent(self.stop_event as HANDLE) };
        }
        if let Some(ref mut inner) = self.inner {
            inner.signal_stop();
        }
    }
}


// -- Speaker Verification Adaptive Threshold Calibrator (100-utterance cycle) --

/// Default cosine similarity threshold for WeSpeaker CAM++ speaker verification.
pub const SPEAKER_THRESHOLD_DEFAULT: f32 = 0.55;
/// Lower guardrail to avoid letting roommates / bystanders pass verification.
pub const SPEAKER_THRESHOLD_MIN: f32 = 0.42;
/// Upper guardrail to avoid rejecting the real user under mic/posture drift.
pub const SPEAKER_THRESHOLD_MAX: f32 = 0.78;
/// Number of verified utterances before recalibrating the threshold.
pub const SPEAKER_CALIBRATION_PERIOD: usize = 100;
/// Maximum sliding-window size of verified cosine similarities retained on disk.
pub const SPEAKER_SIMILARITY_WINDOW: usize = 200;
/// Safety margin subtracted from the robust P10 similarity quantile.
pub const SPEAKER_CALIBRATION_MARGIN: f32 = 0.05;
/// Light JSON state filename stored under each character's `state/` directory for desktop mic.
pub const SPEAKER_THRESHOLD_STATE_FILE: &str = "speaker_threshold.json";
/// Dedicated per-channel JSON state filename for mobile uplink voiceprint calibration.
pub const PHONE_SPEAKER_THRESHOLD_STATE_FILE: &str = "phone_speaker_threshold.json";

/// Single-source configuration for adaptive speaker verification calibration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeakerCalibrationConfig {
    pub default_threshold: f32,
    pub min_threshold: f32,
    pub max_threshold: f32,
    pub calibration_period: usize,
    pub similarity_window: usize,
    pub calibration_margin: f32,
}

impl Default for SpeakerCalibrationConfig {
    fn default() -> Self {
        Self {
            default_threshold: SPEAKER_THRESHOLD_DEFAULT,
            min_threshold: SPEAKER_THRESHOLD_MIN,
            max_threshold: SPEAKER_THRESHOLD_MAX,
            calibration_period: SPEAKER_CALIBRATION_PERIOD,
            similarity_window: SPEAKER_SIMILARITY_WINDOW,
            calibration_margin: SPEAKER_CALIBRATION_MARGIN,
        }
    }
}

impl SpeakerCalibrationConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        let min_thr = (cfg.get_f64("speaker_threshold_min", d.min_threshold as f64) as f32)
            .clamp(0.25, 0.70);
        let max_thr = (cfg.get_f64("speaker_threshold_max", d.max_threshold as f64) as f32)
            .clamp(min_thr + 0.05, 0.92);
        let def_thr = (cfg.get_f64("speaker_threshold_default", d.default_threshold as f64) as f32)
            .clamp(min_thr, max_thr);
        let period = (cfg.get_u64("speaker_calibration_period", d.calibration_period as u64) as usize)
            .clamp(10, 1000);
        let window = (cfg.get_u64("speaker_similarity_window", d.similarity_window as u64) as usize)
            .max(period);
        let margin = (cfg.get_f64("speaker_calibration_margin", d.calibration_margin as f64) as f32)
            .clamp(0.01, 0.20);
        Self {
            default_threshold: def_thr,
            min_threshold: min_thr,
            max_threshold: max_thr,
            calibration_period: period,
            similarity_window: window,
            calibration_margin: margin,
        }
    }
}

/// Lightweight adaptive calibrator for voiceprint verification thresholds.
///
/// Records a sliding window of verified cosine similarities persisted as light JSON
/// under `<character>/state/{speaker_threshold,phone_speaker_threshold}.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerThresholdCalibrator {
    threshold: f32,
    since_last_recalibration: usize,
    recent_similarities: Vec<f32>,
    #[serde(skip)]
    config: SpeakerCalibrationConfig,
    #[serde(skip)]
    state_path: Option<PathBuf>,
}

impl Default for SpeakerThresholdCalibrator {
    fn default() -> Self {
        Self::new_with_config(SpeakerCalibrationConfig::default())
    }
}

impl SpeakerThresholdCalibrator {
    pub fn reset(&mut self) -> Result<()> {
        let path = self.state_path.take();
        let config = self.config;
        *self = Self::new_with_config(config);
        self.state_path = path;
        self.save()
    }

    pub fn new(initial_threshold: f32) -> Self {
        let mut cfg = SpeakerCalibrationConfig::default();
        if initial_threshold.is_finite() {
            cfg.default_threshold = initial_threshold.clamp(cfg.min_threshold, cfg.max_threshold);
        }
        Self::new_with_config(cfg)
    }

    pub fn new_with_config(config: SpeakerCalibrationConfig) -> Self {
        Self {
            threshold: Self::clamp_with(&config, config.default_threshold),
            since_last_recalibration: 0,
            recent_similarities: Vec::new(),
            config,
            state_path: None,
        }
    }

    pub fn load_or_new(state_path: PathBuf, initial_threshold: f32) -> Self {
        let mut cfg = SpeakerCalibrationConfig::default();
        if initial_threshold.is_finite() {
            cfg.default_threshold = initial_threshold.clamp(cfg.min_threshold, cfg.max_threshold);
        }
        Self::load_or_new_with_config(state_path, cfg)
    }

    pub fn load_or_new_with_config(state_path: PathBuf, config: SpeakerCalibrationConfig) -> Self {
        let mut cal = std::fs::read_to_string(&state_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Self>(&raw).ok())
            .unwrap_or_else(|| Self::new_with_config(config));
        cal.config = config;
        cal.threshold = Self::clamp_with(&config, cal.threshold);
        cal.recent_similarities
            .retain(|v| v.is_finite() && (-1.0..=1.0).contains(v));
        if cal.recent_similarities.len() > config.similarity_window {
            let excess = cal.recent_similarities.len() - config.similarity_window;
            cal.recent_similarities.drain(..excess);
        }
        cal.state_path = Some(state_path);
        cal
    }

    #[inline]
    fn clamp_with(cfg: &SpeakerCalibrationConfig, v: f32) -> f32 {
        let base = if v.is_finite() {
            v
        } else {
            cfg.default_threshold
        };
        base.clamp(cfg.min_threshold, cfg.max_threshold)
    }

    pub fn config(&self) -> SpeakerCalibrationConfig {
        self.config
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn since_last_recalibration(&self) -> usize {
        self.since_last_recalibration
    }

    pub fn recent_similarities(&self) -> &[f32] {
        &self.recent_similarities
    }

    /// Computes linear-interpolated quantile `q` in `[0.0, 1.0]` over non-empty samples.
    fn percentile(samples: &[f32], q: f32) -> f32 {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f32::total_cmp);
        let n = sorted.len();
        if n == 1 {
            return sorted[0];
        }
        let pos = ((n - 1) as f32) * q.clamp(0.0, 1.0);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if lo == hi {
            sorted[lo]
        } else {
            let frac = pos - lo as f32;
            sorted[lo] * (1.0 - frac) + sorted[hi] * frac
        }
    }

    /// Records a passed voiceprint cosine similarity.
    ///
    /// Returns `Some(new_threshold)` on every `calibration_period`-th verified utterance after updating
    /// the threshold and resetting the cycle counter; returns `None` otherwise.
    pub fn record_verified_similarity(&mut self, similarity: f32) -> Option<f32> {
        if !similarity.is_finite() {
            return None;
        }
        self.recent_similarities.push(similarity.clamp(-1.0, 1.0));
        if self.recent_similarities.len() > self.config.similarity_window {
            let excess = self.recent_similarities.len() - self.config.similarity_window;
            self.recent_similarities.drain(..excess);
        }
        self.since_last_recalibration += 1;
        let updated = if self.since_last_recalibration >= self.config.calibration_period {
            let p10 = Self::percentile(&self.recent_similarities, 0.10);
            let next = Self::clamp_with(&self.config, p10 - self.config.calibration_margin);
            self.threshold = next;
            self.since_last_recalibration = 0;
            Some(next)
        } else {
            None
        };
        let _ = self.save();
        updated
    }

    pub fn save(&self) -> Result<()> {
        let Some(ref path) = self.state_path else {
            return Ok(());
        };
        let text = serde_json::to_string(self)?;
        write_text_atomic(path, &text)
    }
}

// ---------------------------------------------------------------------------
// Zero-model utterance acoustic prosody (pre-AGC PCM) & near-field breathing
// ---------------------------------------------------------------------------

/// Speaking volume & tempo category derived purely from pre-AGC PCM frames
/// relative to the speaker's rolling personal baseline (0 extra model/VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UtteranceProsody {
    /// Typical personal volume and cadence - emits no extra prompt cue.
    Normal,
    /// Significantly quieter than personal baseline (<= -7.5 dB) without clipping.
    WhisperedLow,
    /// Significantly louder (>= +6.5 dB) with compact, fast delivery.
    LoudRushed,
    /// Noticeably fragmented with internal micro-pauses (>180ms) or slow cadence.
    HesitantSlow,
}

impl UtteranceProsody {
    /// Natural Chinese prosody prefix/cue for the prompt, or `None` for `Normal`.
    pub fn natural_cue(self) -> Option<String> {
        match self {
            Self::Normal => None,
            Self::WhisperedLow => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::VinWhisperedLow).into_string()),
            Self::LoudRushed => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::VinLoudRushed).into_string()),
            Self::HesitantSlow => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::VinHesitantSlow).into_string()),
        }
    }
}

/// Acoustic features extracted from a single pre-AGC utterance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UtteranceProsodyFeatures {
    /// Voiced-frame RMS level in dBFS.
    pub voiced_dbfs: f32,
    /// Offset relative to the speaker's rolling baseline dBFS.
    pub delta_db: f32,
    /// Ratio of voiced 20ms frames within the active speech span (0.0..=1.0).
    pub voiced_ratio: f32,
    /// Count of internal silent gaps longer than 180ms (excluding leading/trailing silence).
    pub internal_pause_count: usize,
    /// Active speech span duration in seconds.
    pub active_duration_secs: f32,
    /// Estimated speaking rate in characters per second when `char_count` is provided.
    pub speech_rate_cps: Option<f32>,
    /// True if raw PCM samples hit near full-scale clipping.
    pub has_clipping: bool,
}

/// Classification result from [`UtteranceProsodyAnalyzer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UtteranceProsodyReport {
    pub prosody: UtteranceProsody,
    pub cue: Option<String>,
    pub features: UtteranceProsodyFeatures,
    pub baseline_dbfs: f32,
    pub baseline_cps: f32,
}

/// Rolling-baseline acoustic prosody extractor on raw pre-AGC PCM frames.
#[derive(Debug, Clone)]
pub struct UtteranceProsodyAnalyzer {
    baseline_dbfs_window: VecDeque<f32>,
    baseline_cps_window: VecDeque<f32>,
    max_window: usize,
    default_dbfs: f32,
    default_cps: f32,
}

impl Default for UtteranceProsodyAnalyzer {
    fn default() -> Self {
        Self::new(32, -24.0, 4.2)
    }
}

impl UtteranceProsodyAnalyzer {
    pub fn new(max_window: usize, default_dbfs: f32, default_cps: f32) -> Self {
        Self {
            baseline_dbfs_window: VecDeque::with_capacity(max_window.max(4)),
            baseline_cps_window: VecDeque::with_capacity(max_window.max(4)),
            max_window: max_window.max(4),
            default_dbfs,
            default_cps: default_cps.max(1.0),
        }
    }

    pub fn baseline_dbfs(&self) -> f32 {
        if self.baseline_dbfs_window.is_empty() {
            return self.default_dbfs;
        }
        let mut vals: Vec<f32> = self.baseline_dbfs_window.iter().copied().collect();
        vals.sort_by(f32::total_cmp);
        vals[vals.len() / 2]
    }

    pub fn baseline_cps(&self) -> f32 {
        if self.baseline_cps_window.is_empty() {
            return self.default_cps;
        }
        let mut vals: Vec<f32> = self.baseline_cps_window.iter().copied().collect();
        vals.sort_by(f32::total_cmp);
        vals[vals.len() / 2]
    }

    /// Seed or update the rolling personal baseline with a known-normal utterance level/rate.
    pub fn push_baseline_sample(&mut self, voiced_dbfs: f32, cps: Option<f32>) {
        if voiced_dbfs.is_finite() && (-56.0..=-3.0).contains(&voiced_dbfs) {
            self.baseline_dbfs_window.push_back(voiced_dbfs);
            while self.baseline_dbfs_window.len() > self.max_window {
                self.baseline_dbfs_window.pop_front();
            }
        }
        if let Some(r) = cps {
            if r.is_finite() && (0.8..=14.0).contains(&r) {
                self.baseline_cps_window.push_back(r);
                while self.baseline_cps_window.len() > self.max_window {
                    self.baseline_cps_window.pop_front();
                }
            }
        }
    }

    /// Analyze a single pre-AGC utterance in 16-bit mono PCM.
    ///
    /// Pass `char_count = Some(n)` when ASR transcript length is available so speaking tempo
    /// can combine acoustic pause structure with character rate.
    pub fn analyze_utterance(
        &mut self,
        pre_agc_pcm: &[i16],
        sample_rate_hz: u32,
        char_count: Option<usize>,
    ) -> UtteranceProsodyReport {
        let sr = sample_rate_hz.max(8_000) as usize;
        let frame_len = (sr * 20 / 1000).max(1); // 20ms frames
        let base_dbfs = self.baseline_dbfs();
        let base_cps = self.baseline_cps();

        if pre_agc_pcm.len() < frame_len {
            let features = UtteranceProsodyFeatures {
                voiced_dbfs: -90.0,
                delta_db: 0.0,
                voiced_ratio: 0.0,
                internal_pause_count: 0,
                active_duration_secs: 0.0,
                speech_rate_cps: None,
                has_clipping: false,
            };
            return UtteranceProsodyReport {
                prosody: UtteranceProsody::Normal,
                cue: None,
                features,
                baseline_dbfs: base_dbfs,
                baseline_cps: base_cps,
            };
        }

        let mut frame_rms_sq: Vec<f64> = Vec::with_capacity(pre_agc_pcm.len() / frame_len);
        let mut frame_dbfs: Vec<f32> = Vec::with_capacity(pre_agc_pcm.len() / frame_len);
        let mut has_clipping = false;

        for chunk in pre_agc_pcm.chunks_exact(frame_len) {
            let mut sum_sq = 0.0f64;
            for &s in chunk {
                if s.saturating_abs() >= 31_800 {
                    has_clipping = true;
                }
                let x = s as f64 / 32768.0;
                sum_sq += x * x;
            }
            let mean_sq = sum_sq / chunk.len() as f64;
            let rms = mean_sq.sqrt().max(1e-6);
            let db = (20.0 * rms.log10()) as f32;
            frame_rms_sq.push(mean_sq);
            frame_dbfs.push(db);
        }

        let peak_frame_db = frame_dbfs
            .iter()
            .copied()
            .fold(-90.0f32, f32::max);
        if peak_frame_db < -56.0 {
            let features = UtteranceProsodyFeatures {
                voiced_dbfs: peak_frame_db,
                delta_db: 0.0,
                voiced_ratio: 0.0,
                internal_pause_count: 0,
                active_duration_secs: 0.0,
                speech_rate_cps: None,
                has_clipping,
            };
            return UtteranceProsodyReport {
                prosody: UtteranceProsody::Normal,
                cue: None,
                features,
                baseline_dbfs: base_dbfs,
                baseline_cps: base_cps,
            };
        }

        // Dynamic voiced threshold tracks both normal and quiet whispered utterances while
        // cleanly separating silent micro-pauses (>180ms).
        let voiced_thresh_db = (peak_frame_db - 18.0).clamp(-56.0, -36.0);
        let voiced_flags: Vec<bool> = frame_dbfs
            .iter()
            .map(|&db| db >= voiced_thresh_db)
            .collect();

        let first_voiced = voiced_flags.iter().position(|&v| v);
        let last_voiced = voiced_flags.iter().rposition(|&v| v);
        let (Some(start), Some(end)) = (first_voiced, last_voiced) else {
            let features = UtteranceProsodyFeatures {
                voiced_dbfs: peak_frame_db,
                delta_db: 0.0,
                voiced_ratio: 0.0,
                internal_pause_count: 0,
                active_duration_secs: 0.0,
                speech_rate_cps: None,
                has_clipping,
            };
            return UtteranceProsodyReport {
                prosody: UtteranceProsody::Normal,
                cue: None,
                features,
                baseline_dbfs: base_dbfs,
                baseline_cps: base_cps,
            };
        };

        let active_frames = end - start + 1;
        let mut voiced_count = 0usize;
        let mut voiced_sum_sq = 0.0f64;
        let mut internal_pause_count = 0usize;
        let mut current_pause_frames = 0usize;

        for idx in start..=end {
            if voiced_flags[idx] {
                if current_pause_frames >= 9 {
                    // >= 9 * 20ms = 180ms internal micro-pause
                    internal_pause_count += 1;
                }
                current_pause_frames = 0;
                voiced_count += 1;
                voiced_sum_sq += frame_rms_sq[idx];
            } else {
                current_pause_frames += 1;
            }
        }

        let voiced_rms = (voiced_sum_sq / voiced_count.max(1) as f64)
            .sqrt()
            .max(1e-6);
        let voiced_dbfs = (20.0 * voiced_rms.log10()) as f32;
        let delta_db = voiced_dbfs - base_dbfs;
        let voiced_ratio = voiced_count as f32 / active_frames.max(1) as f32;
        let active_duration_secs = active_frames as f32 * 0.02;
        let speech_rate_cps = char_count
            .filter(|&c| c > 0 && active_duration_secs >= 0.2)
            .map(|c| c as f32 / active_duration_secs);

        let is_loud_rushed = delta_db >= 6.5
            && voiced_ratio >= 0.72
            && internal_pause_count == 0
            && speech_rate_cps.map(|r| r >= base_cps * 1.15).unwrap_or(true);

        let is_whispered_low = delta_db <= -7.5
            && !has_clipping
            && voiced_dbfs > -56.0;

        let is_hesitant_slow = internal_pause_count >= 2
            || (internal_pause_count >= 1 && voiced_ratio <= 0.65)
            || speech_rate_cps
                .map(|r| r <= base_cps * 0.68 && delta_db <= 1.5)
                .unwrap_or(false);

        let prosody = if is_loud_rushed {
            UtteranceProsody::LoudRushed
        } else if is_whispered_low {
            UtteranceProsody::WhisperedLow
        } else if is_hesitant_slow {
            UtteranceProsody::HesitantSlow
        } else {
            UtteranceProsody::Normal
        };

        // Keep the personal baseline anchored on normal utterances so extreme turns
        // do not drift the speaker's reference profile.
        if active_frames >= 10 && prosody == UtteranceProsody::Normal && !has_clipping {
            self.push_baseline_sample(voiced_dbfs, speech_rate_cps);
        }

        UtteranceProsodyReport {
            prosody,
            cue: prosody.natural_cue(),
            features: UtteranceProsodyFeatures {
                voiced_dbfs,
                delta_db,
                voiced_ratio,
                internal_pause_count,
                active_duration_secs,
                speech_rate_cps,
                has_clipping,
            },
            baseline_dbfs: base_dbfs,
            baseline_cps: base_cps,
        }
    }
}

/// Near-field breathing rhythm state for `SleepCompanionLoop` / quiet non-speech periods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BreathingState {
    /// Disabled outside sleep-companion / quiet near-field mode.
    Inactive,
    /// Enabled, collecting enough quiet envelope history or paused during speech.
    Calibrating,
    /// Regular breathing that has not crossed slow-steady (>=45s) or heavy-rapid thresholds.
    SteadyNormal,
    /// Slow, even, gentle breathing sustained for >= 45 seconds.
    SlowSteady,
    /// Faster breathing rate or surging inhalation/exhalation peak energy.
    HeavyRapid,
}

impl BreathingState {
    pub fn natural_cue(self) -> Option<String> {
        match self {
            Self::SlowSteady => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::VinBreathSlow).into_string()),
            Self::HeavyRapid => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::VinBreathHeavy).into_string()),
            Self::Inactive | Self::Calibrating | Self::SteadyNormal => None,
        }
    }
}

/// Snapshot output from [`BreathingEnvelopeTracker`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreathingReading {
    pub state: BreathingState,
    pub cue: Option<String>,
    pub breaths_per_min: Option<f32>,
    pub periodicity_score: f32,
    pub interval_cv: Option<f32>,
    pub envelope_rms: f32,
    pub slow_steady_secs: f32,
}

/// Pure-DSP near-field breathing envelope tracker (`0.15-0.65 Hz`, ~9-39 breaths/min).
///
/// Only active when explicitly enabled (e.g. `SleepCompanionLoop` or quiet near-field
/// non-speech monitoring). Uses 10 Hz energy envelope autocorrelation and inter-peak
/// interval stability with zero external model overhead.
#[derive(Debug, Clone)]
pub struct BreathingEnvelopeTracker {
    enabled: bool,
    envelope_10hz: VecDeque<f32>,
    max_samples: usize,
    sample_accum_sq: f64,
    sample_accum_count: usize,
    slow_steady_secs: f32,
    baseline_rms: Option<f32>,
    baseline_bpm: Option<f32>,
}

impl Default for BreathingEnvelopeTracker {
    fn default() -> Self {
        Self::new(false)
    }
}

impl BreathingEnvelopeTracker {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            envelope_10hz: VecDeque::with_capacity(600),
            max_samples: 600, // 60 seconds at 10 Hz
            sample_accum_sq: 0.0,
            sample_accum_count: 0,
            slow_steady_secs: 0.0,
            baseline_rms: None,
            baseline_bpm: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            if !enabled {
                self.reset_buffers();
            }
        }
    }

    pub fn reset_buffers(&mut self) {
        self.envelope_10hz.clear();
        self.sample_accum_sq = 0.0;
        self.sample_accum_count = 0;
        self.slow_steady_secs = 0.0;
    }

    /// Feed a chunk of raw pre-AGC PCM frames during sleep-companion / quiet monitoring.
    ///
    /// When `speech_active == true` or the tracker is disabled, no breathing cue is emitted.
    pub fn push_pcm_chunk(
        &mut self,
        pcm_i16: &[i16],
        sample_rate_hz: u32,
        speech_active: bool,
    ) -> BreathingReading {
        if !self.enabled {
            return BreathingReading {
                state: BreathingState::Inactive,
                cue: None,
                breaths_per_min: None,
                periodicity_score: 0.0,
                interval_cv: None,
                envelope_rms: 0.0,
                slow_steady_secs: 0.0,
            };
        }
        if speech_active {
            // Pause steady accumulation while the user is actively speaking.
            self.slow_steady_secs = 0.0;
            self.sample_accum_sq = 0.0;
            self.sample_accum_count = 0;
            return BreathingReading {
                state: BreathingState::Calibrating,
                cue: None,
                breaths_per_min: None,
                periodicity_score: 0.0,
                interval_cv: None,
                envelope_rms: 0.0,
                slow_steady_secs: 0.0,
            };
        }

        let hop = (sample_rate_hz.max(8_000) as usize / 10).max(1); // 100ms -> 10 Hz envelope
        let mut added_steps = 0usize;
        for &s in pcm_i16 {
            let x = s as f64 / 32768.0;
            self.sample_accum_sq += x * x;
            self.sample_accum_count += 1;
            if self.sample_accum_count >= hop {
                let rms = (self.sample_accum_sq / self.sample_accum_count as f64).sqrt() as f32;
                self.envelope_10hz.push_back(rms);
                while self.envelope_10hz.len() > self.max_samples {
                    self.envelope_10hz.pop_front();
                }
                self.sample_accum_sq = 0.0;
                self.sample_accum_count = 0;
                added_steps += 1;
            }
        }

        let dt_secs = added_steps as f32 * 0.1;
        self.evaluate(dt_secs)
    }

    fn evaluate(&mut self, dt_secs: f32) -> BreathingReading {
        // Require at least 12 seconds (120 samples at 10 Hz) to reliably resolve 0.15 Hz cycles.
        if self.envelope_10hz.len() < 120 {
            return BreathingReading {
                state: BreathingState::Calibrating,
                cue: None,
                breaths_per_min: None,
                periodicity_score: 0.0,
                interval_cv: None,
                envelope_rms: 0.0,
                slow_steady_secs: self.slow_steady_secs,
            };
        }

        // Analyze up to the latest 20 seconds (200 samples) for responsive state changes.
        let win_len = self.envelope_10hz.len().min(200);
        let start = self.envelope_10hz.len() - win_len;
        let raw: Vec<f32> = self.envelope_10hz.iter().skip(start).copied().collect();

        let mean_rms = raw.iter().sum::<f32>() / raw.len() as f32;
        if mean_rms < 1e-4 {
            self.slow_steady_secs = 0.0;
            return BreathingReading {
                state: BreathingState::Calibrating,
                cue: None,
                breaths_per_min: None,
                periodicity_score: 0.0,
                interval_cv: None,
                envelope_rms: mean_rms,
                slow_steady_secs: 0.0,
            };
        }

        // Detrend (remove DC / slow ambient drift) and 3-tap smooth (~0.3s) for 0.15-0.65 Hz band.
        let centered: Vec<f32> = raw.iter().map(|&v| v - mean_rms).collect();
        let mut smooth = vec![0.0f32; centered.len()];
        for i in 0..centered.len() {
            let a = centered[i.saturating_sub(1)];
            let b = centered[i];
            let c = centered[(i + 1).min(centered.len() - 1)];
            smooth[i] = (a + b + c) / 3.0;
        }

        let energy_zero: f64 = smooth.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if energy_zero <= 1e-12 {
            self.slow_steady_secs = 0.0;
            return BreathingReading {
                state: BreathingState::Calibrating,
                cue: None,
                breaths_per_min: None,
                periodicity_score: 0.0,
                interval_cv: None,
                envelope_rms: mean_rms,
                slow_steady_secs: 0.0,
            };
        }

        // Normalized autocorrelation across lag 15..=67 (period 1.5s..=6.7s => ~9..40 bpm).
        let min_lag = 15usize;
        let max_lag = 67usize.min(smooth.len().saturating_sub(10));
        let mut best_lag = min_lag;
        let mut best_corr = -1.0f32;

        for lag in min_lag..=max_lag {
            let n = smooth.len() - lag;
            let mut dot = 0.0f64;
            let mut e1 = 0.0f64;
            let mut e2 = 0.0f64;
            for i in 0..n {
                let x = smooth[i] as f64;
                let y = smooth[i + lag] as f64;
                dot += x * y;
                e1 += x * x;
                e2 += y * y;
            }
            let denom = (e1 * e2).sqrt();
            if denom > 1e-12 {
                let corr = (dot / denom) as f32;
                if corr > best_corr {
                    best_corr = corr;
                    best_lag = lag;
                }
            }
        }

        let bpm = 60.0 / (best_lag as f32 * 0.1);

        // Inter-peak interval stability check (coefficient of variation).
        let std_dev = (energy_zero / smooth.len() as f64).sqrt() as f32;
        let peak_thresh = std_dev * 0.45;
        let min_sep = (best_lag * 6 / 10).max(8);
        let mut peaks: Vec<usize> = Vec::new();
        for i in 1..(smooth.len() - 1) {
            if smooth[i] >= peak_thresh
                && smooth[i] >= smooth[i - 1]
                && smooth[i] > smooth[i + 1]
            {
                if peaks.last().map(|&p| i - p >= min_sep).unwrap_or(true) {
                    peaks.push(i);
                }
            }
        }
        let interval_cv = if peaks.len() >= 3 {
            let intervals: Vec<f32> = peaks
                .windows(2)
                .map(|w| (w[1] - w[0]) as f32)
                .collect();
            let mean_iv = intervals.iter().sum::<f32>() / intervals.len() as f32;
            if mean_iv > 1e-3 {
                let var = intervals
                    .iter()
                    .map(|&iv| (iv - mean_iv).powi(2))
                    .sum::<f32>()
                    / intervals.len() as f32;
                Some(var.sqrt() / mean_iv)
            } else {
                None
            }
        } else {
            None
        };

        let energy_surge = self
            .baseline_rms
            .map(|b| b > 1e-4 && mean_rms >= b * 1.75)
            .unwrap_or(false);
        let rate_surge = self
            .baseline_bpm
            .map(|b| b > 6.0 && bpm >= b * 1.35)
            .unwrap_or(false);

        let is_periodic = best_corr >= 0.38;
        let is_heavy_rapid = is_periodic
            && (bpm >= 22.0 || (rate_surge && bpm >= 18.0) || (energy_surge && bpm >= 17.5));

        let is_calm_slow = best_corr >= 0.42
            && (9.0..=16.5).contains(&bpm)
            && interval_cv.map(|cv| cv <= 0.22).unwrap_or(true)
            && !energy_surge;

        let state = if is_heavy_rapid {
            self.slow_steady_secs = 0.0;
            BreathingState::HeavyRapid
        } else if is_calm_slow {
            if self.slow_steady_secs <= 0.0 {
                // Credit the already-verified quiet calibration window on first calm lock.
                self.slow_steady_secs = (self.envelope_10hz.len() as f32 * 0.1).min(12.0);
            } else {
                self.slow_steady_secs += dt_secs;
            }
            // Gently anchor calm baseline energy & BPM.
            self.baseline_rms = Some(match self.baseline_rms {
                Some(b) => b * 0.92 + mean_rms * 0.08,
                None => mean_rms,
            });
            self.baseline_bpm = Some(match self.baseline_bpm {
                Some(b) => b * 0.92 + bpm * 0.08,
                None => bpm,
            });
            if self.slow_steady_secs >= 45.0 {
                BreathingState::SlowSteady
            } else {
                BreathingState::SteadyNormal
            }
        } else {
            self.slow_steady_secs = 0.0;
            if is_periodic && !energy_surge && bpm < 20.0 {
                self.baseline_rms = Some(match self.baseline_rms {
                    Some(b) => b * 0.9 + mean_rms * 0.1,
                    None => mean_rms,
                });
                self.baseline_bpm = Some(match self.baseline_bpm {
                    Some(b) => b * 0.9 + bpm * 0.1,
                    None => bpm,
                });
            }
            BreathingState::SteadyNormal
        };

        BreathingReading {
            state,
            cue: state.natural_cue(),
            breaths_per_min: if is_periodic { Some(bpm) } else { None },
            periodicity_score: best_corr.max(0.0),
            interval_cv,
            envelope_rms: mean_rms,
            slow_steady_secs: self.slow_steady_secs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_agc_boosts_quiet_speech_and_respects_max_gain_and_noise_gate() {
        let mut agc = AdaptiveAudioGain::new(true, -22.0, 18.0, -62.0);

        // Near-silent noise below noise gate (-75 dBFS) must NOT be boosted
        let silence: Vec<i16> = vec![2i16; 512];
        let (_out_s, _f_s, snap_s) = agc.process_i16(&silence, false);
        assert!(snap_s.gain_db <= 0.1, "silence should not be amplified: {:?}", snap_s);

        // Quiet speech (~ -42 dBFS, amp ~ 0.011 = 360) should be boosted smoothly up to <= max_gain_db (18 dB)
        let quiet: Vec<i16> = (0..512)
            .map(|i| (360.0 * (2.0 * PI * 300.0 * i as f32 / 16000.0).sin()) as i16)
            .collect();
        let mut last_snap = snap_s;
        for _ in 0..8 {
            let (_, _, s) = agc.process_i16(&quiet, true);
            last_snap = s;
        }
        assert!(last_snap.gain_db > 10.0, "quiet speech should be boosted: {:?}", last_snap);
        assert!(last_snap.gain_db <= 18.01, "gain must respect max_gain_db: {:?}", last_snap);
        assert!(last_snap.output_dbfs > last_snap.input_dbfs + 10.0);

        // Loud signal near full scale must not clip above 0.98
        let loud: Vec<i16> = (0..512)
            .map(|i| (30000.0 * (2.0 * PI * 300.0 * i as f32 / 16000.0).sin()) as i16)
            .collect();
        let (_pcm_l, f_l, snap_l) = agc.process_i16(&loud, true);
        let peak = f_l.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(peak <= 0.9801, "peak exceeded soft clip limit: {peak}");
        assert!(snap_l.gain_db <= 18.01);
    }

    #[test]
    fn test_mock_audio_pipeline_and_preference_policy_hard_gates() {
        let mut policy = PreferencePolicy::default();
        wife_mind::policy::Settings::parse(serde_json::json!({"asr_language":"zh","voiceprint_check":true,"mic_recordings_enabled":false,"block_processes":["Discord"]})).unwrap().apply(&mut policy);
        assert!(policy.mic_enabled);
        assert!(policy.voiceprint_check);
        assert!(!policy.mic_recordings_enabled);
        assert_eq!(policy.asr_language, "zh");

        // Stereo 32 kHz mock source -> automatically mixed to mono & resampled to 16 kHz
        let mut mock = MockAudioSource::new(32_000, 2, "Mock Mic");
        let stereo_frame: Vec<i16> = (0..1024)
            .flat_map(|i| {
                let s = (2000.0 * (2.0 * PI * 440.0 * i as f32 / 32000.0).sin()) as i16;
                [s, s]
            })
            .collect();
        mock.push_frame(stereo_frame.clone());
        mock.push_frame(stereo_frame.clone());

        let mut policy = policy;
        policy.system_audio_focus_only = true;
        let mut pipe = VoiceInputPipeline::new(mock, &policy, AdaptiveAudioGain::default());
        assert_eq!(pipe.gate().audio_focus_mode, AudioFocusMode::FocusOnly);
        assert!(!pipe.gate().allows_system_audio_process(&policy, "Discord.exe"));
        assert!(pipe.gate().allows_system_audio_process(&policy, "Game.exe"));

        // Frame 1 passes when mic is enabled
        let f1 = pipe.poll_frame().unwrap().expect("expected audio frame");
        assert_eq!(f1.pcm_i16.len(), 512);
        assert_eq!(f1.speech_language, "zh");
        assert!(f1.voiceprint_required);

        // Recording is hard-blocked when `mic_recordings_enabled == false`
        let tmp = std::env::temp_dir().join("wife_re_p2b_rec_test");
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(pipe
            .save_recording_if_allowed(&tmp, "blocked.wav", &f1.pcm_i16)
            .unwrap()
            .is_none());
        assert!(!tmp.exists());

        // Enabling recordings allows writing valid RIFF WAV
        wife_mind::policy::Settings::parse(serde_json::json!({"mic_recordings_enabled":true})).unwrap().apply(&mut policy);
        pipe.update_policy(&policy);
        let saved = pipe
            .save_recording_if_allowed(&tmp, "allowed.wav", &f1.pcm_i16)
            .unwrap()
            .expect("recording should be saved when policy allows");
        let bytes = std::fs::read(&saved).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let _ = std::fs::remove_dir_all(&tmp);

        // Disabling mic hard-blocks both frame capture AND recording
        wife_mind::policy::Settings::parse(serde_json::json!({"mic_enabled":false})).unwrap().apply(&mut policy);
        pipe.update_policy(&policy);
        assert!(!pipe.gate().can_capture_mic());
        assert!(pipe.poll_frame().unwrap().is_none());
        assert!(pipe
            .save_recording_if_allowed(&tmp, "mic_off.wav", &f1.pcm_i16)
            .unwrap()
            .is_none());
    }

    #[test]
    fn mute_survives_refresh_and_push_is_temporary() {
        let mut policy = PreferencePolicy::default();
        let mut gate = VoiceInputGate::from_policy(&policy);
        gate.mic_enabled = false;
        gate.sync_policy(&policy);
        assert!(!gate.can_capture_mic());
        gate.push_held = true;
        assert!(gate.can_capture_mic());
        policy.mic_enabled = false;
        gate.sync_policy(&policy);
        assert!(!gate.can_capture_mic());
        gate.push_held = false;
        policy.mic_enabled = true;
        gate.sync_policy(&policy);
        assert!(!gate.can_capture_mic());
    }

    #[test]
    fn test_device_selection_and_loopback_abi_layout_and_graceful_errors() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/voice_in_cjk.json")).unwrap();
        let devices = vec![
            AudioInputDevice {
                id: "{0.0.1.00000000}.{default-id}".into(),
                name: fx["usb_mic"].as_str().unwrap().into(),
                is_default: true,
            },
            AudioInputDevice {
                id: "{0.0.1.00000000}.{airpods-id}".into(),
                name: fx["airpods_2"].as_str().unwrap().into(),
                is_default: false,
            },
        ];
        // Select by exact ID
        assert_eq!(
            select_input_device(&devices, Some("{0.0.1.00000000}.{airpods-id}"), None)
                .unwrap()
                .id,
            "{0.0.1.00000000}.{airpods-id}"
        );
        // Select by normalized name (ignores "2- " and " - Find My")
        assert_eq!(
            select_input_device(&devices, None, Some(fx["airpods_query"].as_str().unwrap()))
                .unwrap()
                .id,
            "{0.0.1.00000000}.{airpods-id}"
        );
        // Missing preferred name fails explicitly instead of silently hijacking wrong mic
        assert!(select_input_device(&devices, None, Some(fx["missing_mic"].as_str().unwrap())).is_err());
        // No preference picks default
        assert!(select_input_device(&devices, None, None).unwrap().is_default);

        // Verify x64 Windows COM ABI sizes for Process Loopback activation structs
        assert_eq!(std::mem::size_of::<AudioClientActivationParams>(), 12);
        assert_eq!(std::mem::size_of::<PropVariantBlob>(), 24);
        assert_eq!(std::mem::size_of::<PropVariantLpwstr>(), 24);

        // Invalid PID 0 returns a clean graceful error without invoking hardware
        let err = ProcessLoopbackCapture::open(LoopbackConfig::focus_pid(0));
        assert!(err.is_err());
    }

    #[test]
    fn test_speaker_threshold_calibrator_99_no_trigger_100_recalibrates_and_persists() {
        let dir = std::env::temp_dir().join(format!(
            "wife_spk_cal_test_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let path = dir.join(SPEAKER_THRESHOLD_STATE_FILE);

        let mut cal = SpeakerThresholdCalibrator::load_or_new(path.clone(), SPEAKER_THRESHOLD_DEFAULT);
        assert!((cal.threshold() - 0.55).abs() < 1e-6);

        // First 99 verified utterances must NOT trigger recalibration
        for i in 0..99 {
            let sim = 0.70 + (i % 10) as f32 * 0.01;
            assert!(
                cal.record_verified_similarity(sim).is_none(),
                "must not recalibrate at utterance {}",
                i + 1
            );
            assert!((cal.threshold() - 0.55).abs() < 1e-6);
        }
        assert_eq!(cal.since_last_recalibration(), 99);
        assert_eq!(cal.recent_similarities().len(), 99);

        // 100th verified utterance triggers recalibration and resets cycle counter
        let updated = cal
            .record_verified_similarity(0.75)
            .expect("100th utterance must trigger recalibration");
        assert!(
            (SPEAKER_THRESHOLD_MIN..=SPEAKER_THRESHOLD_MAX).contains(&updated),
            "recalibrated threshold out of guardrails: {updated}"
        );
        // P10 of 0.70..0.79 is ~0.709, minus 0.05 margin => ~0.659
        assert!((updated - 0.659).abs() < 0.02, "unexpected recalibrated threshold: {updated}");
        assert_eq!(cal.since_last_recalibration(), 0);
        assert!(path.is_file());

        // Reload from persisted JSON preserves threshold and window
        let reloaded = SpeakerThresholdCalibrator::load_or_new(path.clone(), SPEAKER_THRESHOLD_DEFAULT);
        assert!((reloaded.threshold() - updated).abs() < 1e-6);
        assert_eq!(reloaded.recent_similarities().len(), 100);
        assert_eq!(reloaded.since_last_recalibration(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_speaker_threshold_calibrator_guardrails_and_sliding_window_200() {
        // Upper guardrail: very high similarities clamp to 0.78
        let mut high = SpeakerThresholdCalibrator::new(0.55);
        for _ in 0..99 {
            assert!(high.record_verified_similarity(0.96).is_none());
        }
        let hi_th = high.record_verified_similarity(0.97).unwrap();
        assert!((hi_th - SPEAKER_THRESHOLD_MAX).abs() < 1e-6);

        // Lower guardrail + 200-sample sliding window cap
        let mut low = SpeakerThresholdCalibrator::new(0.55);
        for _ in 0..250 {
            let _ = low.record_verified_similarity(0.35);
        }
        assert_eq!(low.recent_similarities().len(), SPEAKER_SIMILARITY_WINDOW);
        assert!((low.threshold() - SPEAKER_THRESHOLD_MIN).abs() < 1e-6);
    }

    fn synth_tone_pcm(sample_rate: u32, duration_ms: usize, amp: f32, freq_hz: f32) -> Vec<i16> {
        let n = (sample_rate as usize * duration_ms) / 1000;
        (0..n)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                (amp * (2.0 * PI * freq_hz * t).sin()).clamp(-32767.0, 32767.0) as i16
            })
            .collect()
    }

    #[test]
    fn test_utterance_prosody_four_states_from_synthetic_pre_agc_pcm() {
        let sr = 16_000u32;
        let mut analyzer = UtteranceProsodyAnalyzer::default();

        // Calibrate personal normal baseline around -22 dBFS (peak ~ 3680 => rms ~ 2600 => -22 dBFS)
        let normal_pcm = synth_tone_pcm(sr, 1200, 3680.0, 260.0);
        for _ in 0..4 {
            let rep = analyzer.analyze_utterance(&normal_pcm, sr, Some(5));
            assert_eq!(rep.prosody, UtteranceProsody::Normal);
            assert!(rep.cue.is_none(), "Normal prosody must not emit extra cue");
        }

        // WhisperedLow: ~ -32 dBFS (delta_db ~ -10 dB <= -7.5 dB), no clipping
        let whisper_pcm = synth_tone_pcm(sr, 1400, 1150.0, 240.0);
        let rep_w = analyzer.analyze_utterance(&whisper_pcm, sr, Some(5));
        assert_eq!(rep_w.prosody, UtteranceProsody::WhisperedLow);
        assert!(rep_w.features.delta_db <= -7.5);
        assert!(!rep_w.features.has_clipping);
        let her = wife_i18n::global().her();
        assert_eq!(
            rep_w.cue.as_deref(),
            Some(her.text(wife_i18n::PromptKey::VinWhisperedLow).as_str())
        );

        // LoudRushed: ~ -12 dBFS (delta_db ~ +10 dB >= +6.5 dB), compact & fast (9 chars in 1.2s)
        let loud_pcm = synth_tone_pcm(sr, 1200, 11_600.0, 320.0);
        let rep_l = analyzer.analyze_utterance(&loud_pcm, sr, Some(9));
        assert_eq!(rep_l.prosody, UtteranceProsody::LoudRushed);
        assert!(rep_l.features.delta_db >= 6.5);
        assert_eq!(
            rep_l.cue.as_deref(),
            Some(her.text(wife_i18n::PromptKey::VinLoudRushed).as_str())
        );

        // HesitantSlow: multiple internal micro-pauses (>180ms) and slow rate
        let mut hesitant_pcm = Vec::new();
        hesitant_pcm.extend(synth_tone_pcm(sr, 300, 3200.0, 230.0));
        hesitant_pcm.extend(vec![0i16; (sr as usize * 260) / 1000]); // 260ms pause
        hesitant_pcm.extend(synth_tone_pcm(sr, 300, 3100.0, 230.0));
        hesitant_pcm.extend(vec![0i16; (sr as usize * 280) / 1000]); // 280ms pause
        hesitant_pcm.extend(synth_tone_pcm(sr, 300, 3000.0, 230.0));
        let rep_h = analyzer.analyze_utterance(&hesitant_pcm, sr, Some(3));
        assert_eq!(rep_h.prosody, UtteranceProsody::HesitantSlow);
        assert!(rep_h.features.internal_pause_count >= 2);
        assert_eq!(
            rep_h.cue.as_deref(),
            Some(her.text(wife_i18n::PromptKey::VinHesitantSlow).as_str())
        );
    }

    #[test]
    fn test_breathing_envelope_tracker_slow_steady_vs_heavy_rapid_and_gating() {
        let sr = 8_000u32;

        // Helper: generate modulated near-field breathing PCM at given breath_hz & peak amplitude
        let gen_breath = |start_sec: usize, secs: usize, breath_hz: f32, peak_amp: f32| -> Vec<i16> {
            let mut out = Vec::with_capacity(sr as usize * secs);
            for s in 0..(sr as usize * secs) {
                let t = start_sec as f32 + s as f32 / sr as f32;
                let env = 0.25 + 0.75 * (0.5 * (1.0 + (2.0 * PI * breath_hz * t).sin())).powf(1.5);
                let carrier = (2.0 * PI * 310.0 * t).sin();
                out.push((peak_amp * env * carrier) as i16);
            }
            out
        };

        // Disabled by default: must stay Inactive
        let mut tracker = BreathingEnvelopeTracker::default();
        let chunk1 = gen_breath(0, 1, 0.22, 600.0);
        let r0 = tracker.push_pcm_chunk(&chunk1, sr, false);
        assert_eq!(r0.state, BreathingState::Inactive);
        assert!(r0.cue.is_none());

        // Enable sleep-companion mode
        tracker.set_enabled(true);

        // Active speech suppresses breathing cues
        let r_sp = tracker.push_pcm_chunk(&chunk1, sr, true);
        assert_eq!(r_sp.state, BreathingState::Calibrating);
        assert!(r_sp.cue.is_none());

        // Feed 48 seconds of slow, steady 0.22 Hz (~13.2 breaths/min) gentle breathing
        let mut r_at_30 = None;
        let mut r_final = None;
        for sec in 0..48 {
            let chunk = gen_breath(sec, 1, 0.22, 600.0);
            let r = tracker.push_pcm_chunk(&chunk, sr, false);
            if sec == 29 {
                r_at_30 = Some(r.clone());
            }
            r_final = Some(r);
        }
        assert_ne!(
            r_at_30.unwrap().state,
            BreathingState::SlowSteady,
            "SlowSteady must require >= 45s sustained calm rhythm"
        );
        let r_slow = r_final.unwrap();
        assert_eq!(r_slow.state, BreathingState::SlowSteady);
        let her = wife_i18n::global().her();
        assert_eq!(
            r_slow.cue.as_deref(),
            Some(her.text(wife_i18n::PromptKey::VinBreathSlow).as_str())
        );
        let bpm_slow = r_slow.breaths_per_min.expect("expected resolved slow BPM");
        assert!((10.0..=16.5).contains(&bpm_slow), "unexpected slow bpm: {bpm_slow}");

        // Transition to heavy, rapid 0.48 Hz (~28.8 breaths/min) with 2.5x stronger amplitude
        let mut r_rapid = None;
        for sec in 48..70 {
            let chunk = gen_breath(sec, 1, 0.48, 1500.0);
            r_rapid = Some(tracker.push_pcm_chunk(&chunk, sr, false));
        }
        let r_rapid = r_rapid.unwrap();
        assert_eq!(r_rapid.state, BreathingState::HeavyRapid);
        assert_eq!(
            r_rapid.cue.as_deref(),
            Some(her.text(wife_i18n::PromptKey::VinBreathHeavy).as_str())
        );
        let bpm_rapid = r_rapid.breaths_per_min.expect("expected resolved rapid BPM");
        assert!(bpm_rapid >= 22.0, "unexpected rapid bpm: {bpm_rapid}");
    }

    fn synth_pseudo_speech(len: usize, seed: u64) -> Vec<f32> {
        // Deterministic colored noise + harmonic speech-like envelope (zero RNG crates).
        let mut state = seed;
        let mut lp = 0.0f32;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
            lp = 0.72 * lp + 0.28 * u;
            let t = i as f32 / 16_000.0;
            let syll = 0.55 + 0.45 * (2.0 * PI * 3.5 * t).sin().abs();
            let pitch = 0.22 * (2.0 * PI * 195.0 * t).sin() + 0.12 * (2.0 * PI * 390.0 * t).sin();
            out.push(((0.65 * lp + pitch) * syll * 0.65).clamp(-0.9, 0.9));
        }
        out
    }

    fn signal_energy(xs: &[f32]) -> f64 {
        xs.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    #[test]
    fn test_aec_nlms_pure_echo_achieves_high_erle_and_tracks_bulk_delay() {
        // 1. Multi-tap delayed echo within direct filter window (delay 80 + reflections)
        let total = 32_000usize; // 2.0 s @ 16 kHz
        let far = synth_pseudo_speech(total, 0xA1B2_C3D4);
        let mut echo = vec![0.0f32; total];
        for n in 0..total {
            let mut y = 0.0f32;
            if n >= 80 {
                y += 0.42 * far[n - 80];
            }
            if n >= 115 {
                y -= 0.18 * far[n - 115];
            }
            if n >= 165 {
                y += 0.09 * far[n - 165];
            }
            echo[n] = y;
        }

        let mut aec = NlmsEchoCanceller::default();
        let mut residual = echo.clone();
        for start in (0..total).step_by(320) {
            let end = (start + 320).min(total);
            aec.process_frame_f32(&mut residual[start..end], &far[start..end]);
        }

        // Measure steady-state ERLE on second half (1.0s..2.0s)
        let e_in = signal_energy(&echo[16_000..]);
        let e_out = signal_energy(&residual[16_000..]);
        let erle_db = 10.0 * (e_in / e_out.max(1e-12)).log10();
        assert!(
            erle_db >= 18.0,
            "expected >= 18 dB ERLE on multi-tap pure echo, got {erle_db:.2} dB (stats={:?})",
            aec.stats()
        );
        assert!(aec.stats().erle_db >= 12.0);

        // 2. Large bulk transport delay (960 samples = 60 ms > 512-tap filter_len)
        let total_long = 48_000usize; // 3.0 s
        let far_long = synth_pseudo_speech(total_long, 0xCAFE_BABE);
        let mut echo_long = vec![0.0f32; total_long];
        for n in 988..total_long {
            echo_long[n] = 0.38 * far_long[n - 960] - 0.14 * far_long[n - 988];
        }
        let mut aec_long = NlmsEchoCanceller::default();
        let mut res_long = echo_long.clone();
        for start in (0..total_long).step_by(320) {
            let end = (start + 320).min(total_long);
            aec_long.process_frame_f32(&mut res_long[start..end], &far_long[start..end]);
        }
        let e_in_l = signal_energy(&echo_long[32_000..]);
        let e_out_l = signal_energy(&res_long[32_000..]);
        let erle_long = 10.0 * (e_in_l / e_out_l.max(1e-12)).log10();
        assert!(
            erle_long >= 12.0,
            "expected >= 12 dB ERLE with 60 ms bulk delay, got {erle_long:.2} dB (delay={})",
            aec_long.stats().bulk_delay_samples
        );
    }

    #[test]
    fn test_aec_double_talk_preserves_near_end_speech_and_near_end_only_has_zero_distortion() {
        let total = 40_000usize; // 2.5 s
        let far = synth_pseudo_speech(total, 0x1122_3344);
        let near = synth_pseudo_speech(total, 0x9988_7766);

        // Phase 1 (0..1.5s): pure echo so filter converges cleanly
        // Phase 2 (1.5s..2.5s): double-talk (near-end speech + far-end echo)
        let mut mic = vec![0.0f32; total];
        for n in 0..total {
            let e = if n >= 96 { 0.35 * far[n - 96] } else { 0.0 };
            let s = if n >= 24_000 { 0.55 * near[n] } else { 0.0 };
            mic[n] = (e + s).clamp(-0.98, 0.98);
        }

        let mut aec = NlmsEchoCanceller::default();
        let mut out = mic.clone();
        let mut saw_double_talk = false;
        for start in (0..total).step_by(320) {
            let end = (start + 320).min(total);
            let st = aec.process_frame_f32(&mut out[start..end], &far[start..end]);
            if start >= 24_320 && st.double_talk {
                saw_double_talk = true;
            }
        }
        assert!(saw_double_talk, "DTD must activate during double-talk phase");

        // Compare AEC output during double-talk against ground-truth clean near-end speech
        let dt_start = 24_000usize;
        let clean_dt: Vec<f32> = near[dt_start..].iter().map(|&s| 0.55 * s).collect();
        let out_dt = &out[dt_start..];
        let mut dot = 0.0f64;
        let mut e_clean = 0.0f64;
        let mut e_out = 0.0f64;
        let mut e_err = 0.0f64;
        let mut e_raw_err = 0.0f64;
        for i in 0..clean_dt.len() {
            let c = clean_dt[i] as f64;
            let o = out_dt[i] as f64;
            let m = mic[dt_start + i] as f64;
            dot += c * o;
            e_clean += c * c;
            e_out += o * o;
            e_err += (o - c) * (o - c);
            e_raw_err += (m - c) * (m - c);
        }
        let corr = dot / (e_clean * e_out).sqrt();
        assert!(
            corr >= 0.94,
            "near-end voice correlation during double-talk too low: {corr:.4}"
        );
        assert!(
            e_err < e_raw_err * 0.25,
            "AEC should substantially reduce echo error even during double-talk: {e_err:.4} vs raw {e_raw_err:.4}"
        );

        // Phase 3: Near-end-only speech (far-end silent) must have zero distortion
        let mut near_only = clean_dt[..6400].to_vec();
        let ref_copy = near_only.clone();
        let silence = vec![0.0f32; 6400];
        let mut aec_clean = NlmsEchoCanceller::default();
        let st_silent = aec_clean.process_frame_f32(&mut near_only, &silence);
        assert!(!st_silent.far_end_active);
        let max_diff = near_only
            .iter()
            .zip(ref_copy.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-6,
            "near-end-only speech must pass through with near-zero distortion: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_aec_reference_ring_dual_source_alignment_staleness_and_pipeline() {
        let ring = Arc::new(AecReferenceRing::with_limits(200_000, 3_200));
        let now = 1_000_000u64;
        ring.push_f32(AecRefSource::SystemLoopback, &[0.25; 320], now);
        ring.push_f32(AecRefSource::VoicePlayback, &[0.15; 320], now + 1_000);
        assert_eq!(ring.buffered_samples(AecRefSource::SystemLoopback), 320);
        assert_eq!(ring.buffered_samples(AecRefSource::VoicePlayback), 320);

        let mut out = vec![0.0f32; 320];
        let st = ring.read_aligned(&mut out, now + 5_000);
        assert!(st.has_reference);
        assert_eq!(st.source_mask, 0b11);
        assert!((out[0] - 0.40).abs() < 1e-5);
        assert!((st.ref_rms - 0.40).abs() < 1e-4);

        // Stale reference expires cleanly instead of leaking old audio into AEC
        ring.push_f32(AecRefSource::VoicePlayback, &[0.5; 320], now);
        let st_stale = ring.read_aligned(&mut out, now + 500_000);
        assert!(!st_stale.has_reference);
        assert_eq!(st_stale.source_mask, 0);

        // End-to-end VoiceInputPipeline::with_aec cancels echo before AGC
        let far = synth_pseudo_speech(24_000, 0x55AA_1234);
        let pipe_ring = Arc::new(AecReferenceRing::new());
        let mut mock = MockAudioSource::new(16_000, 1, "MockAecMic");
        let frame_len = 320usize;
        let mut echo_i16_frames = Vec::new();
        for start in (0..24_000).step_by(frame_len) {
            let mut frame = Vec::with_capacity(frame_len);
            for n in start..(start + frame_len) {
                let y = if n >= 64 { 0.40 * far[n - 64] } else { 0.0 };
                frame.push((y * 32767.0).round() as i16);
            }
            mock.push_frame(frame.clone());
            echo_i16_frames.push(frame);
        }

        let policy = PreferencePolicy::default();
        let agc = AdaptiveAudioGain::new(false, -22.0, 0.0, -62.0);
        let mut pipe =
            VoiceInputPipeline::new(mock, &policy, agc).with_aec(Arc::clone(&pipe_ring), AecConfig::default());

        let mut raw_energy_tail = 0.0f64;
        let mut clean_energy_tail = 0.0f64;
        for (idx, raw_frame) in echo_i16_frames.iter().enumerate() {
            let start = idx * frame_len;
            pipe_ring.push_f32(
                AecRefSource::VoicePlayback,
                &far[start..start + frame_len],
                aec_monotonic_us(),
            );
            let proc = pipe.poll_frame().unwrap().expect("expected processed frame");
            if idx >= 40 {
                raw_energy_tail += raw_frame
                    .iter()
                    .map(|&s| {
                        let v = s as f64 / 32768.0;
                        v * v
                    })
                    .sum::<f64>();
                clean_energy_tail += signal_energy(&proc.pcm_f32);
            }
        }
        let erle_pipe = 10.0 * (raw_energy_tail / clean_energy_tail.max(1e-12)).log10();
        assert!(
            erle_pipe >= 12.0,
            "VoiceInputPipeline::with_aec ERLE below 12 dB: {erle_pipe:.2} dB"
        );
    }

    #[test]
    fn test_wasapi_capture_error_classification_for_hotswap() {
        use crate::drivers::wasapi_endpoint::{
            AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_E_SERVICE_NOT_RUNNING,
            AUDCLNT_E_UNSUPPORTED_FORMAT,
        };
        let err_inv: anyhow::Error = WasapiCaptureError {
            op: "IAudioCaptureClient::GetNextPacketSize",
            hr: AUDCLNT_E_DEVICE_INVALIDATED,
        }
        .into();
        assert_eq!(
            classify_capture_error(&err_inv),
            AudioErrorKind::DeviceInvalidated
        );
        assert!(classify_capture_error(&err_inv).is_recoverable());

        let err_svc: anyhow::Error = WasapiCaptureError {
            op: "IAudioClient::GetCurrentPadding",
            hr: AUDCLNT_E_SERVICE_NOT_RUNNING,
        }
        .into();
        assert_eq!(
            classify_capture_error(&err_svc),
            AudioErrorKind::ServiceNotRunning
        );

        let err_hfp: anyhow::Error = WasapiCaptureError {
            op: "IAudioClient::Initialize",
            hr: AUDCLNT_E_UNSUPPORTED_FORMAT,
        }
        .into();
        assert_eq!(
            classify_capture_error(&err_hfp),
            AudioErrorKind::ProfileOrFormatChanged
        );
    }

    #[test]
    fn test_capture_recovery_loop_retries_without_mutating_stopped_and_cancels_externally() {
        let stopped = AtomicBool::new(false);
        let mut backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
            initial_ms: 5,
            max_ms: 20,
            max_attempts: 4,
        });
        let mut attempts = 0u32;
        let ok = run_capture_recovery_loop(&stopped, None, None, &mut backoff, || {
            attempts += 1;
            if attempts < 3 {
                anyhow::bail!("transient device busy");
            }
            Ok("recovered-client")
        })
        .unwrap();
        assert_eq!(ok, Some("recovered-client"));
        assert_eq!(attempts, 3);
        assert!(!stopped.load(Ordering::Acquire));

        // External cancel flag aborts recovery cleanly without waiting full backoff
        let ext_cancel = Arc::new(AtomicBool::new(false));
        let ext_c = Arc::clone(&ext_cancel);
        let killer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            ext_c.store(true, Ordering::Release);
        });
        let mut slow_backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
            initial_ms: 1_500,
            max_ms: 3_000,
            max_attempts: 4,
        });
        let t0 = Instant::now();
        let res = run_capture_recovery_loop(
            &stopped,
            Some(&ext_cancel),
            None,
            &mut slow_backoff,
            || -> Result<()> { anyhow::bail!("still offline") },
        )
        .unwrap();
        killer.join().unwrap();
        assert!(res.is_none());
        assert!(t0.elapsed() < std::time::Duration::from_millis(500));
    }

    #[test]
    fn test_aec_nan_inf_sanitization_and_trailing_silence_frame_writeback() {
        let mut aec = NlmsEchoCanceller::default();
        // Train briefly on valid echo
        let far = synth_pseudo_speech(16_000, 0x3344_5566);
        let mut echo = vec![0.0f32; 16_000];
        for n in 64..16_000 {
            echo[n] = 0.40 * far[n - 64];
        }
        for start in (0..16_000).step_by(320) {
            aec.process_frame_f32(&mut echo[start..start + 320], &far[start..start + 320]);
        }

        // Inject NaN / +Inf / -Inf into both mic and ref; must never poison weights or output
        let mut bad_mic = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25];
        let bad_ref = vec![f32::INFINITY, f32::NAN, 0.1, f32::NEG_INFINITY];
        let st = aec.process_frame_f32(&mut bad_mic, &bad_ref);
        assert!(bad_mic.iter().all(|v| v.is_finite()));
        assert!(st.erle_db.is_finite());
        assert!(st.filter_norm.is_finite());

        // Frame whose first half has echo and second half drops to silence must STILL write back i16!
        let mut i16_frame = vec![0i16; 1_600];
        let mut ref_frame = vec![0.0f32; 1_600];
        for n in 0..800 {
            ref_frame[n] = far[15_000 + n];
            let y = 0.40 * far[15_000 + n - 64];
            i16_frame[n] = (y * 32767.0).round() as i16;
        }
        let raw_first_half_energy: f64 = i16_frame[..800]
            .iter()
            .map(|&s| (s as f64 / 32768.0).powi(2))
            .sum();
        let st2 = aec.process_frame_i16(&mut i16_frame, &ref_frame);
        assert!(st2.far_end_active, "frame had active far-end in first half");
        let clean_first_half_energy: f64 = i16_frame[..800]
            .iter()
            .map(|&s| (s as f64 / 32768.0).powi(2))
            .sum();
        assert!(
            clean_first_half_energy < raw_first_half_energy * 0.25,
            "echo in first half must be written back even when frame ends in silence"
        );

        // Oversized push_f32 (> AEC_RING_CAPACITY) clamps safely to trailing capacity without wrapping tear
        let ring = AecReferenceRing::new();
        let huge = vec![0.25f32; AEC_RING_CAPACITY + 2048];
        ring.push_f32(AecRefSource::VoicePlayback, &huge, aec_monotonic_us());
        assert_eq!(
            ring.buffered_samples(AecRefSource::VoicePlayback),
            AEC_RING_CAPACITY
        );
    }
}
