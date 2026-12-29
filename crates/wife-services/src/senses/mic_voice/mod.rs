//! Layer 2a (`senses/mic_voice`): Real live WASAPI microphone & mobile-uplink speech sense.
//!
//! Full production pipeline inside `MicVoiceSense::start()`:
//! - Real WASAPI microphone capture (`crate::drivers::wasapi_in::WasapiMicCapture`),
//! - Pre-AGC `UtteranceProsodyAnalyzer` + software `AdaptiveAudioGain`,
//! - `FireRedVadOrt` (`VadEngine`) + `StreamingTurnTracker` + `TurnSenseEndpoint` (`TurnSenseOrt` / `TurnEndpointEngine`)
//!   cascaded with `LiveKitTurnOrt` (`SemanticTurnEngine`),
//! - Low-latency hot-path ASR (`SenseVoiceOrt` / `AsrEngine`) + optional off-hot-path high-accuracy
//!   Chinese/hotword refinement (`Qwen3AsrOnnx`),
//! - `CamPlusPlusOrt` / `SpeakerEmbedder` + `SpeakerVerifier` + per-channel persisted
//!   voiceprint calibration + parallel `Emotion2VecOrt` (`SpeechEmotionRecognizer`),
//!   `SpeakerThresholdCalibrator` (independent desktop vs phone thresholds, zero static 0.55 lock),
//! - Shared `VoiceprintEnrollmentHandle` (manual + multi-condition slot enrollment),
//! - Echo-aware `BargeInProbe` (voiceprint-gated) & `SustainedBargeInProbe` (anti-echo) while TTS plays,
//! - Speculative partial ASR prefill through `SensoryPulse::PartialAsr`,
//! - Mobile audio uplink ingestion (`ingest_mobile_uplink_pcm`) & mobile voiceprint enrollment,
//! - Writes `SlotId::{VoiceProsody, InputMode, AsrUnsure}` into `LiveWorld` and broadcasts
//!   `SensoryPulse::{UserVoice, BargeIn, PartialAsr, SpeakerChanged}`.
//!
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use parking_lot::{Mutex, RwLock};
use wife_mind::brain::TurnRoute;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::slots::{InputKind, ProsodyKind, SlotId, SlotValue};

use crate::drivers::wasapi_in::{
    audio_dbfs, mix_and_resample_mono, AdaptiveAudioGain, AdaptiveAudioGainConfig,
    AudioCaptureSource, SpeakerCalibrationConfig, SpeakerThresholdCalibrator, UtteranceProsody,
    UtteranceProsodyAnalyzer, VoiceInputGate, WasapiMicCapture,
    PHONE_SPEAKER_THRESHOLD_STATE_FILE, SPEAKER_THRESHOLD_STATE_FILE,
};
use crate::engines::asr_guard::{judge_transcript_with, AsrGuardConfig, SpeechEvidence};
use crate::engines::timing::{self, VoiceTiming};
use crate::engines::emotion2vec::EMOTION2VEC_MAX_SAMPLES;
use crate::engines::livekit_turn::{
    adaptive_eou_silence_ms, normalize_turn_lang, AdaptiveEouWindow,
};
use crate::engines::ort_speech::{
    trim_voice, AutoCollectProbe, CamPlusPlusOrt, EndpointReason, LocalTurn, PcmSpan, SenseVoiceOrt,
    SenseVoiceResult,
    SpeakerVerificationConfig, SpeakerVerifier, StreamingTurnTracker, TurnPrediction,
    TurnSenseOrt, TurnTrackerConfig, TurnTrackerEvent, VoiceprintCondition, VoiceprintExtractor,
    VOICEPRINT_ENROLLMENT_PROMPTS,
};
use crate::engines::qwen3_asr::{HighAccuracyAsrEngine, Qwen3AsrResult};
use crate::engines::traits::{
    AsrEngine, CapabilityHealth, SemanticTurnEngine, ServicesSpec, SpeakerEmbedder,
    SpeechEmotionRecognizer, TurnEndpointEngine, VadEngine, VocalEmotionScore, ASR_SAMPLE_RATE,
};
use crate::senses::text_sanitize::clean_sensor_line;
use crate::senses::world_state::{LiveWorld, RefinedUserTranscript, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

fn mic_unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn chunk_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

/// Optional custom microphone capture source factory (defaults to live `WasapiMicCapture::open`).
pub type MicSourceFactory =
    Arc<dyn Fn(Option<&str>) -> Result<Box<dyn AudioCaptureSource>> + Send + Sync>;

/// Optional callback routing pre-AGC audio / speaker embeddings outward (e.g. to `AmbientSense`
/// via `bootstrap.rs`) while maintaining strictly ZERO cross-sense imports.
pub type MicAmbientForwarder = Arc<dyn Fn(MicAmbientPacket) + Send + Sync>;

/// Packet forwarded outward by `MicVoiceSense` for ambient/breathing/diarization consumers.
#[derive(Debug, Clone)]
pub enum MicAmbientPacket {
    PreAgcPcm {
        pcm_i16: Vec<i16>,
        sample_rate_hz: u32,
        speech_active: bool,
        at: f64,
    },
    NonSpeechBurst {
        samples_16k: Vec<f32>,
        at: f64,
    },
    SpeakerEmbedding {
        embedding: Vec<f32>,
        voiced_secs: f32,
        at: f64,
    },
}

/// Pending voiceprint enrollment request submitted by UI / `VoiceInputController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceprintEnrollRequest {
    Manual,
    Slot {
        slot_index: usize,
        condition: VoiceprintCondition,
    },
}

/// Outcome of the most recent voiceprint enrollment attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceprintEnrollOutcome {
    pub ok: bool,
    pub templates_count: usize,
    pub message: String,
    pub at: f64,
}

/// Shared voiceprint enrollment handle consumed directly by `MicVoiceSense`'s live capture worker
/// and exposed to `VoiceInputController` in `bootstrap.rs`.
pub struct VoiceprintEnrollmentHandle {
    pending: Mutex<Option<VoiceprintEnrollRequest>>,
    last_outcome: Mutex<Option<VoiceprintEnrollOutcome>>,
    speaker_dir: PathBuf,
}

impl VoiceprintEnrollmentHandle {
    pub fn new(speaker_dir: PathBuf) -> Self {
        Self {
            pending: Mutex::new(None),
            last_outcome: Mutex::new(None),
            speaker_dir,
        }
    }

    pub fn speaker_dir(&self) -> &Path {
        &self.speaker_dir
    }

    pub fn request_manual(&self) {
        *self.pending.lock() = Some(VoiceprintEnrollRequest::Manual);
    }

    pub fn request_slot(&self, slot_index: usize, condition: VoiceprintCondition) {
        *self.pending.lock() = Some(VoiceprintEnrollRequest::Slot {
            slot_index,
            condition,
        });
    }

    pub fn has_pending(&self) -> bool {
        self.pending.lock().is_some()
    }

    pub fn take_pending(&self) -> Option<VoiceprintEnrollRequest> {
        self.pending.lock().take()
    }

    pub fn set_outcome(&self, outcome: VoiceprintEnrollOutcome) {
        *self.last_outcome.lock() = Some(outcome);
    }

    pub fn last_outcome(&self) -> Option<VoiceprintEnrollOutcome> {
        self.last_outcome.lock().clone()
    }

    pub fn clear_templates(&self) -> Result<usize> {
        if !self.speaker_dir.is_dir() {
            return Ok(0);
        }
        let mut removed = 0usize;
        for entry in std::fs::read_dir(&self.speaker_dir)?.flatten() {
            let p = entry.path();
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy"))
                && std::fs::remove_file(&p).is_ok()
            {
                removed += 1;
            }
        }
        Ok(removed)
    }
}

/// Declarative full-duplex voice & backchannel parameters parsed from
/// `resources/runtime_spec.toml` `[duplex_voice]`.
#[derive(Debug, Clone, Copy)]
pub struct DuplexVoiceSpec {
    pub speculative_silence_ms: u32,
    pub eou_silence_ms: u32,
    pub speculative_ttl_ms: u64,
    pub adaptive_eou_min_ms: u32,
    pub adaptive_eou_max_ms: u32,
    pub early_acoustic_confidence: f32,
    pub early_semantic_confidence: f32,
    pub early_acoustic_only_confidence: f32,
    pub backchannel_max_ms: u32,
    pub backchannel_max_rms: f32,
    pub barge_in_hard_rms: f32,
    pub interrupted_thought_ttl_turns: u8,
}

impl Default for DuplexVoiceSpec {
    fn default() -> Self {
        Self {
            speculative_silence_ms: 96,
            eou_silence_ms: 192,
            speculative_ttl_ms: 2_500,
            adaptive_eou_min_ms: 160,
            adaptive_eou_max_ms: 420,
            early_acoustic_confidence: 0.78,
            early_semantic_confidence: 0.85,
            early_acoustic_only_confidence: 0.90,
            backchannel_max_ms: 350,
            backchannel_max_rms: 0.045,
            barge_in_hard_rms: 0.065,
            interrupted_thought_ttl_turns: 2,
        }
    }
}

impl DuplexVoiceSpec {
    pub fn global() -> &'static Self {
        static SPEC: std::sync::OnceLock<DuplexVoiceSpec> = std::sync::OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(crate::engines::traits::SERVICES_SPEC_TOML))
    }

    pub fn parse_toml(raw: &str) -> Self {
        let mut out = Self::default();
        let mut in_section = false;
        for line in raw.lines() {
            let clean = line.split('#').next().unwrap_or("").trim();
            if clean.is_empty() {
                continue;
            }
            if clean.starts_with('[') && clean.ends_with(']') {
                in_section = clean[1..clean.len() - 1].trim() == "duplex_voice";
                continue;
            }
            if !in_section {
                continue;
            }
            let Some((k, v)) = clean.split_once('=') else {
                continue;
            };
            let val = v.trim();
            match k.trim() {
                "speculative_silence_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.speculative_silence_ms = x.clamp(64, 160);
                    }
                }
                "eou_silence_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.eou_silence_ms = x.clamp(128, 320);
                    }
                }
                "speculative_ttl_ms" => {
                    if let Ok(x) = val.parse::<u64>() {
                        out.speculative_ttl_ms = x.clamp(500, 10_000);
                    }
                }
                "adaptive_eou_min_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.adaptive_eou_min_ms = x.clamp(96, 240);
                    }
                }
                "adaptive_eou_max_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.adaptive_eou_max_ms = x.clamp(240, 800);
                    }
                }
                "early_acoustic_confidence" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.early_acoustic_confidence = x.clamp(0.5, 0.99);
                    }
                }
                "early_semantic_confidence" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.early_semantic_confidence = x.clamp(0.5, 0.99);
                    }
                }
                "early_acoustic_only_confidence" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.early_acoustic_only_confidence = x.clamp(0.6, 0.99);
                    }
                }
                "backchannel_max_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.backchannel_max_ms = x.clamp(160, 600);
                    }
                }
                "backchannel_max_rms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_max_rms = x.clamp(0.01, 0.20);
                    }
                }
                "barge_in_hard_rms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.barge_in_hard_rms = x.clamp(0.02, 0.40);
                    }
                }
                "interrupted_thought_ttl_turns" => {
                    if let Ok(x) = val.parse::<u8>() {
                        out.interrupted_thought_ttl_turns = x.clamp(1, 4);
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// Acoustic-duration dual-gate configuration distinguishing short low-energy user backchannels
/// (< 350 ms, soft RMS -> smooth -10 dB TTS soft ducking) from genuine barge-in interruptions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackchannelDuckConfig {
    pub max_duration_ms: u32,
    pub max_rms: f32,
    pub hard_barge_in_rms: f32,
}

impl Default for BackchannelDuckConfig {
    fn default() -> Self {
        let s = DuplexVoiceSpec::global();
        Self {
            max_duration_ms: s.backchannel_max_ms,
            max_rms: s.backchannel_max_rms,
            hard_barge_in_rms: s.barge_in_hard_rms,
        }
    }
}

/// Per-frame acoustic snapshot supplied to `BackchannelDuckGate::on_frame` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct BackchannelFrameInput {
    pub tts_active: bool,
    pub is_speaking: bool,
    pub speech_ended: bool,
    pub frame_ms: f32,
    pub vad_prob: f32,
    pub rms: f32,
}

/// Decision emitted by `BackchannelDuckGate::on_frame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackchannelDecision {
    /// No change needed.
    Idle,
    /// User emitted a short, low-energy cue while TTS is speaking: smoothly soft-duck TTS (-10 dB).
    SoftDuck,
    /// Short low-energy backchannel finished within window: smoothly release ducking without interrupting TTS.
    FinishBackchannelReleaseDuck,
    /// User exceeded backchannel duration or energy threshold: escalate to formal barge-in.
    EscalateBargeIn,
    /// Clear soft-ducking because TTS stopped or speech ended outside backchannel criteria.
    ReleaseDuck,
}

/// Pure acoustic-duration state machine separating backchannels from true barge-in interruptions.
#[derive(Debug, Default, Clone)]
pub struct BackchannelDuckGate {
    voiced_ms: f32,
    peak_rms: f32,
    ducking: bool,
    escalated: bool,
}

impl BackchannelDuckGate {
    pub fn reset(&mut self) {
        self.voiced_ms = 0.0;
        self.peak_rms = 0.0;
        self.ducking = false;
        self.escalated = false;
    }

    pub fn is_ducking(&self) -> bool {
        self.ducking
    }

    /// Resolve any active soft-ducking state when an utterance concludes via
    /// `PauseCheckNeeded -> SpeechEnded`, `SpeechEnded`, or stream `Eof`.
    pub fn finish_on_utterance_end(&mut self, cfg: &BackchannelDuckConfig) -> BackchannelDecision {
        let was_ducking = self.ducking;
        let was_escalated = self.escalated;
        let short_soft = was_ducking
            && !was_escalated
            && self.voiced_ms > 0.0
            && self.voiced_ms < cfg.max_duration_ms as f32
            && self.peak_rms <= cfg.max_rms;
        self.reset();
        if short_soft {
            BackchannelDecision::FinishBackchannelReleaseDuck
        } else if was_ducking {
            BackchannelDecision::ReleaseDuck
        } else {
            BackchannelDecision::Idle
        }
    }

    pub fn on_frame(
        &mut self,
        input: BackchannelFrameInput,
        cfg: &BackchannelDuckConfig,
    ) -> BackchannelDecision {
        if !input.tts_active {
            if self.ducking {
                self.reset();
                return BackchannelDecision::ReleaseDuck;
            }
            self.reset();
            return BackchannelDecision::Idle;
        }
        if input.speech_ended || !input.is_speaking {
            let was_ducking = self.ducking;
            let was_escalated = self.escalated;
            let short_soft = was_ducking
                && !was_escalated
                && self.voiced_ms > 0.0
                && self.voiced_ms < cfg.max_duration_ms as f32
                && self.peak_rms <= cfg.max_rms;
            self.reset();
            if short_soft {
                return BackchannelDecision::FinishBackchannelReleaseDuck;
            }
            return if was_ducking {
                BackchannelDecision::ReleaseDuck
            } else {
                BackchannelDecision::Idle
            };
        }
        if self.escalated {
            return BackchannelDecision::EscalateBargeIn;
        }
        if input.vad_prob >= 0.45 && input.rms >= 0.012 {
            self.voiced_ms += input.frame_ms;
            if input.rms > self.peak_rms {
                self.peak_rms = input.rms;
            }
            if input.rms >= cfg.hard_barge_in_rms
                || self.voiced_ms >= cfg.max_duration_ms as f32
            {
                self.ducking = false;
                self.escalated = true;
                return BackchannelDecision::EscalateBargeIn;
            }
            self.ducking = true;
            return BackchannelDecision::SoftDuck;
        }
        if self.ducking {
            BackchannelDecision::SoftDuck
        } else {
            BackchannelDecision::Idle
        }
    }
}

/// Sliding-window schedule for voiceprint-gated barge-in while TTS is playing:
/// gathers ~0.45s voiced audio and verifies trailing 0.75s, retrying at 0.9s/1.0s and 1.5s/1.5s.
#[derive(Debug, Default, Clone)]
pub struct BargeInProbe {
    step: usize,
}

impl BargeInProbe {
    /// `(accumulated_samples, trailing_window_samples)` at 16 kHz.
    const STEPS: [(usize, usize); 3] = [(7_200, 12_000), (14_400, 16_000), (24_000, 24_000)];

    pub fn reset(&mut self) {
        self.step = 0;
    }

    pub fn next_window(&mut self, accumulated_len: usize) -> Option<usize> {
        let (need, window) = *Self::STEPS.get(self.step)?;
        if accumulated_len < need {
            return None;
        }
        self.step += 1;
        Some(accumulated_len.min(window))
    }

    pub fn exhausted(&self) -> bool {
        self.step >= Self::STEPS.len()
    }
}

/// Anti-echo / anti-noise sustained near-field speech barge-in probe used when voiceprint
/// verification is disabled: avoids self-interrupting on speaker playback leakage or transients;
/// triggers only after >= 12 strong frames (~384 ms) with VAD >= 0.55, SNR >= 9 dB, RMS >= 0.022.
#[derive(Debug, Default, Clone)]
pub struct SustainedBargeInProbe {
    strong_frames: usize,
    total_frames: usize,
}

impl SustainedBargeInProbe {
    pub const REQUIRED_STRONG_FRAMES: usize = 12;
    pub const MAX_PROBE_FRAMES: usize = 36;

    pub fn reset(&mut self) {
        self.strong_frames = 0;
        self.total_frames = 0;
    }

    pub fn push_frame(&mut self, vad_prob: f32, snr_db: f32, rms: f32) -> bool {
        self.total_frames += 1;
        if vad_prob >= 0.55 && snr_db >= 9.0 && rms >= 0.022 {
            self.strong_frames += 1;
        } else {
            self.strong_frames = self.strong_frames.saturating_sub(1);
        }
        self.strong_frames >= Self::REQUIRED_STRONG_FRAMES
    }

    pub fn exhausted(&self) -> bool {
        self.total_frames >= Self::MAX_PROBE_FRAMES
    }
}

/// Typed finalized microphone/mobile utterance packet (<= 5 params).
#[derive(Debug, Clone)]
pub struct VoiceUtteranceEvent {
    pub timing: Option<VoiceTiming>,
    pub transcript: String,
    pub alt_hint: String,
    pub unsure: bool,
    pub prosody: Option<UtteranceProsody>,
    pub route: TurnRoute,
    pub at: f64,
}

/// Typed mobile audio uplink ingestion request (zero positional bools).
#[derive(Debug, Clone)]
pub struct MobileUplinkPcmRequest {
    pub pcm_16k: Vec<f32>,
    pub route: TurnRoute,
    pub voiceprint_required: bool,
    pub at: f64,
}

/// Ordered per-stream mobile call PCM frame pushed through a bounded channel into
/// `MicVoiceSense`'s dedicated mobile VAD/endpointing worker (`pcm_16k.is_empty()` = EOF).
#[derive(Debug, Clone)]
pub struct MobileUplinkStreamChunk {
    pub peer_id: u64,
    pub stream_id: u64,
    pub pcm_16k: Vec<f32>,
    pub route: TurnRoute,
    pub voiceprint_required: bool,
    pub at: f64,
}

enum MobileUplinkCmd {
    Chunk(MobileUplinkStreamChunk),
    Eof {
        peer_id: u64,
        stream_id: u64,
        at: f64,
    },
    ClearPeer {
        peer_id: u64,
    },
}

struct MobileUplinkStreamState {
    route: TurnRoute,
    voiceprint_required: bool,
    vad: Option<Box<dyn VadEngine>>,
    tracker: StreamingTurnTracker,
    flushed_any: bool,
    pending: Vec<f32>,
    vp_barge: BargeInProbe,
    barge_triggered: bool,
    sustained_barge: SustainedBargeInProbe,
    backchannel_gate: BackchannelDuckGate,
    early_probe: EarlyTurnProbeState,
}

#[derive(Default)]
struct MobileUplinkMailboxState {
    queue: VecDeque<MobileUplinkCmd>,
    audio_chunk_count: usize,
    pending_clear_peers: HashSet<u64>,
    pending_eof_streams: HashSet<(u64, u64)>,
    shutdown: bool,
}

/// Non-blocking bounded-audio + non-lossy-control mailbox for `wife-mobile-uplink`.
/// Audio chunks obey `MOBILE_UPLINK_QUEUE_CAP`; `ClearPeer`, 0-byte `Eof`, and `Shutdown`
/// are never dropped even if the audio queue is saturated during an ASR stall.
struct MobileUplinkMailbox {
    state: StdMutex<MobileUplinkMailboxState>,
    wake: Condvar,
}

impl MobileUplinkMailbox {
    fn new() -> Self {
        Self {
            state: StdMutex::new(MobileUplinkMailboxState::default()),
            wake: Condvar::new(),
        }
    }

    fn push_chunk(&self, chunk: MobileUplinkStreamChunk) {
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        if st.shutdown {
            return;
        }
        if chunk.pcm_16k.is_empty() {
            let key = (chunk.peer_id, chunk.stream_id);
            if st.pending_eof_streams.insert(key) {
                st.queue.push_back(MobileUplinkCmd::Eof {
                    peer_id: chunk.peer_id,
                    stream_id: chunk.stream_id,
                    at: chunk.at,
                });
                self.wake.notify_one();
            }
            return;
        }
        if st.audio_chunk_count >= MOBILE_UPLINK_QUEUE_CAP {
            return;
        }
        st.audio_chunk_count += 1;
        st.queue.push_back(MobileUplinkCmd::Chunk(chunk));
        self.wake.notify_one();
    }

    fn push_clear_peer(&self, peer_id: u64) {
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        if st.shutdown {
            return;
        }
        // Drop any still-queued audio chunks or pending EOFs for this disconnected peer so
        // stale frames can never re-insert a stream entry after ClearPeer executes.
        let mut removed_audio = 0usize;
        st.queue.retain(|cmd| match cmd {
            MobileUplinkCmd::Chunk(c) if c.peer_id == peer_id => {
                removed_audio += 1;
                false
            }
            MobileUplinkCmd::Eof { peer_id: pid, .. } if *pid == peer_id => false,
            _ => true,
        });
        st.audio_chunk_count = st.audio_chunk_count.saturating_sub(removed_audio);
        st.pending_eof_streams.retain(|&(pid, _)| pid != peer_id);
        if st.pending_clear_peers.insert(peer_id) {
            st.queue.push_back(MobileUplinkCmd::ClearPeer { peer_id });
        }
        self.wake.notify_one();
    }

    fn shutdown(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = true;
            self.wake.notify_all();
        }
    }

    fn recv(&self, running: &AtomicBool) -> Option<MobileUplinkCmd> {
        let mut st = self.state.lock().ok()?;
        loop {
            if st.shutdown || !running.load(Ordering::Acquire) {
                return None;
            }
            if let Some(cmd) = st.queue.pop_front() {
                match &cmd {
                    MobileUplinkCmd::Chunk(_) => {
                        st.audio_chunk_count = st.audio_chunk_count.saturating_sub(1);
                    }
                    MobileUplinkCmd::Eof {
                        peer_id, stream_id, ..
                    } => {
                        st.pending_eof_streams.remove(&(*peer_id, *stream_id));
                    }
                    MobileUplinkCmd::ClearPeer { peer_id } => {
                        st.pending_clear_peers.remove(peer_id);
                    }
                }
                return Some(cmd);
            }
            st = self.wake.wait(st).ok()?;
        }
    }
}

struct MobileUplinkWorkerHandle {
    mailbox: Arc<MobileUplinkMailbox>,
    thread: Option<JoinHandle<()>>,
}

const MOBILE_UPLINK_QUEUE_CAP: usize = 512;

/// Pluggable engine bundle for `MicVoiceSense`.
#[derive(Default)]
pub struct MicVoiceEngines {
    pub vad: Option<Arc<Mutex<dyn VadEngine>>>,
    pub endpoint: Option<Arc<dyn TurnEndpointEngine>>,
    pub semantic_turn: Option<Arc<dyn SemanticTurnEngine>>,
    pub asr: Option<Arc<dyn AsrEngine>>,
    pub speaker: Option<Arc<dyn SpeakerEmbedder>>,
    pub ser: Option<Arc<dyn SpeechEmotionRecognizer>>,
    pub secondary_asr: Option<Arc<dyn AsrEngine>>,
    pub turn_sense: Option<Arc<TurnSenseOrt>>,
    pub sensevoice: Option<Arc<SenseVoiceOrt>>,
    pub high_accuracy_asr: Option<Arc<dyn HighAccuracyAsrEngine>>,
    pub campplus: Option<Arc<CamPlusPlusOrt>>,
}

/// Typed runtime & calibration paths for `MicVoiceConfig`.
#[derive(Debug, Clone, Default)]
pub struct MicVoicePaths {
    pub preferred_device: Option<String>,
    pub speaker_dir: Option<PathBuf>,
    pub phone_speaker_dir: Option<PathBuf>,
    pub desktop_calibrator_path: Option<PathBuf>,
    pub phone_calibrator_path: Option<PathBuf>,
}

impl MicVoicePaths {
    /// Construct standard per-channel desktop and phone voiceprint & calibrator paths
    /// rooted in the active character's `state_dir` and ASR voiceprint directories.
    pub fn from_dirs(
        state_dir: &Path,
        speaker_dir: PathBuf,
        phone_speaker_dir: PathBuf,
        preferred_device: Option<String>,
    ) -> Self {
        Self {
            preferred_device,
            speaker_dir: Some(speaker_dir),
            phone_speaker_dir: Some(phone_speaker_dir),
            desktop_calibrator_path: Some(state_dir.join(SPEAKER_THRESHOLD_STATE_FILE)),
            phone_calibrator_path: Some(state_dir.join(PHONE_SPEAKER_THRESHOLD_STATE_FILE)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceChannel {
    Desktop,
    Phone,
}

struct SpeakerVerifyRequest<'a> {
    samples_16k: &'a [f32],
    embedding: Option<Result<(Vec<f32>, f32)>>,
    channel: VoiceChannel,
    voiceprint_required: bool,
    at: f64,
}

/// Dual-threshold Voice-Light early turn-endpoint configuration:
/// - Stage 1 (`speculative_silence_secs`, default `0.096` s = 80-100 ms): triggers cancellable
///   speculative prefill (memory recall + context assembly + prompt prefix warmup) with zero DB/epoch mutation.
/// - Stage 2 (`silence_secs`, default `0.192` s = 160-192 ms): confirms end-of-utterance on joint
///   `TurnSense + LiveKit Turn` confidence so clean completed utterances finalize with zero wait.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyTurnLaunchConfig {
    pub enabled: bool,
    /// Stage-1 silence pause duration for cancellable speculative prefill (default `0.096` s).
    pub speculative_silence_secs: f32,
    /// Stage-2 silence pause duration for EoU confirmation (default `0.192` s = 6 x 32 ms frames).
    pub silence_secs: f32,
    /// Minimum acoustic `TurnSense` / endpoint confidence required alongside `LiveKit Turn`.
    pub acoustic_confidence: f32,
    /// Minimum `LiveKit Turn` semantic end-of-turn probability required to finalize early.
    pub semantic_confidence: f32,
    /// Strict acoustic-only confidence required when no semantic turn engine is attached.
    pub acoustic_only_confidence: f32,
}

impl Default for EarlyTurnLaunchConfig {
    fn default() -> Self {
        let s = DuplexVoiceSpec::global();
        Self {
            enabled: true,
            speculative_silence_secs: s.speculative_silence_ms as f32 * 0.001,
            silence_secs: s.eou_silence_ms as f32 * 0.001,
            acoustic_confidence: s.early_acoustic_confidence,
            semantic_confidence: s.early_semantic_confidence,
            acoustic_only_confidence: s.early_acoustic_only_confidence,
        }
    }
}

/// Bundled frame input for `EarlyTurnProbeState::step` (<= 5 params, zero adjacent bools).
pub struct EarlyTurnStepInput<'a> {
    pub speaking: bool,
    pub voiced_frame: bool,
    pub allow_probe: bool,
    pub frame_secs: f32,
    pub event: &'a TurnTrackerEvent,
    pub early: &'a EarlyTurnLaunchConfig,
    pub turn: &'a TurnTrackerConfig,
}

/// Two-stage Voice-Light trigger output produced per audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyTurnAction {
    None,
    /// Stage 1 (80-100 ms silence): launch cancellable speculative prefill without committing state.
    SpeculativePrefill { utterance_id: u64 },
    /// User resumed speaking during the speculative window: atomically roll back speculative prefill.
    CancelSpeculative { utterance_id: u64 },
    /// Stage 2 (160-192 ms silence): run joint TurnSense + LiveKit Turn EoU confirmation.
    ConfirmEndOfTurn { utterance_id: u64 },
}

#[derive(Default)]
struct EarlyTurnProbeState {
    utterance_id: u64,
    silence_secs: f32,
    speculative_fired_this_pause: bool,
    probed_this_pause: bool,
    effective_eou_secs: Option<f32>,
    cached_speculative: Option<(usize, PreparedTurn)>,
}

impl EarlyTurnProbeState {
    fn reset(&mut self) {
        self.silence_secs = 0.0;
        self.speculative_fired_this_pause = false;
        self.probed_this_pause = false;
        self.effective_eou_secs = None;
        self.cached_speculative = None;
    }

    fn on_speech_started(&mut self, utterance_id: u64) {
        self.utterance_id = utterance_id;
        self.reset();
    }

    fn set_adaptive_eou_secs(&mut self, secs: f32, turn_check_secs: f32) {
        if secs.is_finite() && secs > 0.0 {
            let max_eou = (turn_check_secs - 0.016).max(0.128);
            self.effective_eou_secs = Some(secs.clamp(0.128, max_eou));
        }
    }

    fn store_speculative_cache(&mut self, audio_len: usize, prepared: PreparedTurn) {
        self.cached_speculative = Some((audio_len, prepared));
    }

    fn take_speculative_cache(&mut self, audio_len: usize) -> Option<PreparedTurn> {
        self.cached_speculative
            .take()
            .filter(|(len, _)| *len == audio_len)
            .map(|(_, prep)| prep)
    }

    fn step(&mut self, input: EarlyTurnStepInput<'_>) -> EarlyTurnAction {
        if let TurnTrackerEvent::SpeechStarted { utterance_id } = input.event {
            self.on_speech_started(*utterance_id);
            return EarlyTurnAction::None;
        }
        if matches!(input.event, TurnTrackerEvent::SpeechEnded { .. }) || !input.speaking {
            self.reset();
            return EarlyTurnAction::None;
        }
        if input.voiced_frame {
            let had_speculative = self.speculative_fired_this_pause;
            let utt = self.utterance_id;
            self.reset();
            return if had_speculative {
                EarlyTurnAction::CancelSpeculative { utterance_id: utt }
            } else {
                EarlyTurnAction::None
            };
        }
        self.silence_secs += input.frame_secs;
        let eou_secs = self.effective_eou_secs.unwrap_or(input.early.silence_secs);
        if !input.allow_probe
            || !input.early.enabled
            || eou_secs <= 0.0
            || eou_secs >= input.turn.turn_check_secs
            || matches!(input.event, TurnTrackerEvent::PauseCheckNeeded { .. })
        {
            return EarlyTurnAction::None;
        }
        // Check Stage-2 EoU confirmation FIRST: if silence already crossed `eou_secs`
        // (e.g. TTS suppression just lifted at >= 192 ms), confirm EoU immediately without
        // wasting an extra frame on Stage-1 speculative prefill.
        if !self.probed_this_pause && self.silence_secs >= eou_secs {
            self.speculative_fired_this_pause = true;
            self.probed_this_pause = true;
            return EarlyTurnAction::ConfirmEndOfTurn {
                utterance_id: self.utterance_id,
            };
        }
        let spec_secs = input.early.speculative_silence_secs;
        if !self.speculative_fired_this_pause
            && spec_secs > 0.0
            && spec_secs < eou_secs
            && self.silence_secs >= spec_secs
        {
            self.speculative_fired_this_pause = true;
            return EarlyTurnAction::SpeculativePrefill {
                utterance_id: self.utterance_id,
            };
        }
        EarlyTurnAction::None
    }
}

enum EarlyTurnProbeOutcome {
    Finalize {
        prediction: TurnPrediction,
        prepared: Option<PreparedTurn>,
    },
    Hold {
        partial_text: Option<String>,
    },
}

/// Typed DSP / verification / guard tuning bundle for `MicVoiceConfig`.
#[derive(Debug, Clone)]
pub struct MicVoiceTuning {
    pub agc: AdaptiveAudioGainConfig,
    pub turn: TurnTrackerConfig,
    pub early_launch: EarlyTurnLaunchConfig,
    pub backchannel: BackchannelDuckConfig,
    pub guard: AsrGuardConfig,
    pub speaker: SpeakerVerificationConfig,
    pub calibration: SpeakerCalibrationConfig,
}

impl Default for MicVoiceTuning {
    fn default() -> Self {
        let spec = &ServicesSpec::global().mic_voice;
        let mut calibration = SpeakerCalibrationConfig::default();
        calibration.default_threshold = spec.speaker_threshold_default;
        calibration.min_threshold = spec.speaker_threshold_min;
        calibration.max_threshold = spec.speaker_threshold_max;
        let mut speaker = SpeakerVerificationConfig::default();
        speaker.min_voiced_secs = spec.min_voiced_secs;
        Self {
            agc: AdaptiveAudioGainConfig::default(),
            turn: TurnTrackerConfig::default(),
            early_launch: EarlyTurnLaunchConfig::default(),
            backchannel: BackchannelDuckConfig::default(),
            guard: AsrGuardConfig::default(),
            speaker,
            calibration,
        }
    }
}

/// Typed dependency & wiring config for `MicVoiceSense::with_config` (<= 5 fields, zero positional bools).
#[derive(Default)]
pub struct MicVoiceConfig {
    pub paths: MicVoicePaths,
    pub tuning: MicVoiceTuning,
    pub gates: MicVoiceGates,
    pub ambient_sink: Option<MicAmbientForwarder>,
    pub source_factory: Option<MicSourceFactory>,
}

/// Runtime gate & enrollment handles shared between `MicVoiceSense` and `bootstrap.rs`.
#[derive(Default)]
pub struct MicVoiceGates {
    pub voice_in_gate: Option<Arc<RwLock<VoiceInputGate>>>,
    pub policy: Option<Arc<RwLock<PreferencePolicy>>>,
    pub tts_speaking: Option<Arc<AtomicBool>>,
    pub enrollment: Option<Arc<VoiceprintEnrollmentHandle>>,
}

fn default_mic_factory(preferred_device: Option<&str>) -> Result<Box<dyn AudioCaptureSource>> {
    let cap = WasapiMicCapture::open(
        preferred_device,
        preferred_device,
        ASR_SAMPLE_RATE as u32,
        1,
    )?;
    Ok(Box::new(cap))
}

fn sleep_interruptible(running: &AtomicBool, wake: &(StdMutex<()>, Condvar), dur: Duration) {
    if !running.load(Ordering::Acquire) || dur.is_zero() {
        return;
    }
    if let Ok(g) = wake.0.lock() {
        let _ = wake
            .1
            .wait_timeout_while(g, dur, |_| running.load(Ordering::Acquire));
    }
}

struct DualAsrTranscript {
    text: String,
    alt_hint: String,
    unsure: bool,
    detected_language: Option<String>,
}

struct PreparedTurn {
    language: String,
    transcript: Option<DualAsrTranscript>,
    embedding: Option<Result<(Vec<f32>, f32)>>,
}

struct CachedTurn {
    snapshot: PcmSpan,
    prepared: PreparedTurn,
}

impl CachedTurn {
    fn for_audio(self, audio: &PcmSpan) -> Option<PreparedTurn> {
        self.snapshot.same_snapshot(audio).then_some(self.prepared)
    }
}

struct PostTurnJob {
    generation: u64,
    pcm_16k: Vec<f32>,
    draft_text: String,
    lang: String,
    unsure: bool,
    at: f64,
}

/// Gate automatic off-hot-path `Qwen3-ASR` refinement strictly to utterances where it adds value:
/// low-confidence/noisy SenseVoice drafts (`unsure == true`) or Chinese utterances where Qwen3-ASR
/// outperforms SenseVoice and applies character/user hotwords. Confident Japanese/English turns
/// never burn background E-core cycles.
fn should_run_qwen3_refinement(unsure: bool, lang: &str) -> bool {
    if unsure {
        return true;
    }
    normalize_turn_lang(lang) == "zh"
}

struct LatestSlotState<T> {
    pending: Option<T>,
    shutdown: bool,
}

impl<T> Default for LatestSlotState<T> {
    fn default() -> Self {
        Self {
            pending: None,
            shutdown: false,
        }
    }
}

/// Capacity-1 latest-wins mailbox for bounded off-hot-path workers (`wife-mic-ser` and
/// `wife-asr-refine`). Guarantees at most one concurrent job and drops stale superseded turns.
struct LatestSlotQueue<T> {
    state: StdMutex<LatestSlotState<T>>,
    wake: Condvar,
}

impl<T> LatestSlotQueue<T> {
    fn new() -> Self {
        Self {
            state: StdMutex::new(LatestSlotState::default()),
            wake: Condvar::new(),
        }
    }

    fn reset(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = false;
            st.pending = None;
        }
    }

    fn submit(&self, job: T) {
        if let Ok(mut st) = self.state.lock() {
            if st.shutdown {
                return;
            }
            st.pending = Some(job);
            self.wake.notify_one();
        }
    }

    fn recv(&self, running: &AtomicBool) -> Option<T> {
        let mut st = self.state.lock().ok()?;
        loop {
            if st.shutdown || !running.load(Ordering::Acquire) {
                return None;
            }
            if let Some(job) = st.pending.take() {
                return Some(job);
            }
            st = self.wake.wait(st).ok()?;
        }
    }

    fn shutdown(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = true;
            st.pending = None;
            self.wake.notify_all();
        }
    }
}

struct MicVoiceCore {
    world: Arc<LiveWorld>,
    engines: MicVoiceEngines,
    paths: MicVoicePaths,
    tuning: MicVoiceTuning,
    gates: MicVoiceGates,
    tts_duck_active: RwLock<Option<Arc<AtomicBool>>>,
    ambient_sink: Option<MicAmbientForwarder>,
    source_factory: MicSourceFactory,
    enrollment: Arc<VoiceprintEnrollmentHandle>,
    desktop_verifier: Mutex<SpeakerVerifier>,
    phone_verifier: Mutex<SpeakerVerifier>,
    desktop_calibrator: Mutex<SpeakerThresholdCalibrator>,
    phone_calibrator: Mutex<SpeakerThresholdCalibrator>,
    last_auto_vp_collect_at: Mutex<f64>,
    prosody: Mutex<UtteranceProsodyAnalyzer>,
    pre_agc_buf: Mutex<Vec<i16>>,
    utterance_gen: AtomicU64,
    post_turn_queue: Arc<LatestSlotQueue<PostTurnJob>>,
    post_turn_worker: Mutex<Option<JoinHandle<()>>>,
    high_accuracy_asr: RwLock<Option<Arc<dyn HighAccuracyAsrEngine>>>,
    mobile_stream_count: AtomicUsize,
    running: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl MicVoiceCore {
    fn mark_health(&self, status: CapabilityHealth) {
        *self.health.write() = status.clone();
        self.world.set_health("sense.mic_voice", status);
    }

    fn has_any_asr(&self) -> bool {
        self.engines.asr.is_some()
            || self.engines.sensevoice.is_some()
            || self.engines.secondary_asr.is_some()
    }

    fn has_any_speaker_embedder(&self) -> bool {
        self.engines.speaker.is_some() || self.engines.campplus.is_some()
    }

    fn extract_embedding(&self, samples_16k: &[f32]) -> Result<(Vec<f32>, f32)> {
        let min_voiced = self.tuning.speaker.min_voiced_secs;
        if let Some(ref spk) = self.engines.campplus {
            return spk.extract_embedding(samples_16k, min_voiced);
        }
        if let Some(ref spk) = self.engines.speaker {
            let emb = spk.embed_speaker(samples_16k)?;
            let voiced = trim_voice(samples_16k, ASR_SAMPLE_RATE)
                .map(|(_, v)| v)
                .unwrap_or(samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32);
            return Ok((emb, voiced));
        }
        bail!("speaker embedder unavailable")
    }

    fn run_dual_asr(&self, samples_16k: &[f32], lang: &str) -> Result<Option<DualAsrTranscript>> {
        self.run_dual_asr_span(samples_16k, None, lang, None)
    }

    fn run_dual_asr_span(
        &self,
        samples_16k: &[f32],
        span: Option<&PcmSpan>,
        lang: &str,
        local_result: Option<Result<SenseVoiceResult>>,
    ) -> Result<Option<DualAsrTranscript>> {
        let mut primary_text = String::new();
        let mut alt_parts: Vec<String> = Vec::new();
        let mut unsure = false;
        let mut detected_language: Option<String> = None;

        if let Some(ref sv) = self.engines.sensevoice {
            match local_result.unwrap_or_else(|| sv.transcribe_span(samples_16k, lang, true, span, &|| false)) {
                Ok(res) => {
                    if res.no_speech {
                        return Ok(None);
                    }
                    if res.speech_noise || !res.low_conf_candidates.is_empty() {
                        unsure = true;
                    }
                    if !res.low_conf_candidates.is_empty() {
                        alt_parts.push(res.low_conf_candidates.join(", "));
                    }
                    let lang_tag = res.language.trim().to_ascii_lowercase();
                    if !lang_tag.is_empty() && !matches!(lang_tag.as_str(), "unknown" | "noise") {
                        detected_language = Some(normalize_turn_lang(&lang_tag));
                    }
                    primary_text = res.text;
                }
                Err(e) => {
                    tracing::debug!("SenseVoice transcribe failed: {e}");
                }
            }
        } else if let Some(ref asr) = self.engines.asr {
            primary_text = asr.transcribe_pcm16k(samples_16k)?;
        }

        // Keep interactive hot path strictly under 500 ms: never block on Qwen3-ASR here.
        let mut secondary_text = String::new();
        if let Some(ref sec) = self.engines.secondary_asr {
            if let Ok(t) = sec.transcribe_pcm16k(samples_16k) {
                secondary_text = t;
            }
        }

        let clean_primary = clean_sensor_line(&primary_text);
        let clean_secondary = clean_sensor_line(&secondary_text);

        let chosen = match (clean_primary, clean_secondary) {
            (Some(p), Some(s)) => {
                if !p.eq_ignore_ascii_case(&s) {
                    alt_parts.push(s);
                }
                p
            }
            (Some(p), None) => p,
            (None, Some(s)) => s,
            (None, None) => return Ok(None),
        };

        Ok(Some(DualAsrTranscript {
            text: chosen,
            alt_hint: alt_parts.join(" | "),
            unsure,
            detected_language,
        }))
    }

    fn ensure_post_turn_worker(self: &Arc<Self>) {
        if (self.engines.ser.is_none() && self.high_accuracy_asr.read().is_none())
            || !self.running.load(Ordering::Acquire)
        {
            return;
        }
        let mut guard = self.post_turn_worker.lock();
        if guard.is_some() {
            return;
        }
        self.post_turn_queue.reset();
        let core = Arc::clone(self);
        let queue = Arc::clone(&self.post_turn_queue);
        if let Ok(handle) = std::thread::Builder::new()
            .name("wife-post-turn".into())
            .spawn(move || {
                while let Some(job) = queue.recv(&core.running) {
                    let is_cancelled = || {
                        !core.running.load(Ordering::Acquire)
                            || core.utterance_gen.load(Ordering::Acquire) != job.generation
                    };
                    if is_cancelled() {
                        continue;
                    }
                    // 1. Run `emotion2vec+ Large` first, completely uncontended on
                    //    `ECoreThreadPool::global()`, on the bounded 3.0 s salient tail window
                    //    so SER reliably finishes inside `<= 2,000 ms`.
                    if let Some(ref ser) = core.engines.ser {
                        let tail = if job.pcm_16k.len() > EMOTION2VEC_MAX_SAMPLES {
                            &job.pcm_16k[job.pcm_16k.len() - EMOTION2VEC_MAX_SAMPLES..]
                        } else {
                            &job.pcm_16k
                        };
                        if let Ok(score) = ser.recognize_emotion_pcm16k(tail) {
                            if !is_cancelled() {
                                if let Some(pk) = map_ser_to_prosody_kind(&score) {
                                    core.world.set_slot(
                                        SlotId::VoiceProsody,
                                        SlotValue::VoiceProsody(pk),
                                        job.at,
                                    );
                                }
                            }
                        }
                    }
                    if is_cancelled() {
                        continue;
                    }
                    // 2. Sequentially run gated `Qwen3-ASR` refinement with cooperative
                    //    mid-decode cancellation so `stop()` and newer turns abort promptly.
                    if job.pcm_16k.len() >= ASR_SAMPLE_RATE / 4
                        && should_run_qwen3_refinement(job.unsure, &job.lang)
                    {
                        if let Some(high_asr) = core.high_accuracy_asr.read().clone() {
                            if let Ok(res) = high_asr.transcribe_high_accuracy_cancellable(
                                &job.pcm_16k,
                                &job.lang,
                                "",
                                &is_cancelled,
                            ) {
                                if !is_cancelled() {
                                    if let Some(refined) = clean_sensor_line(&res.text) {
                                        if !refined.eq_ignore_ascii_case(&job.draft_text) {
                                            core.world.record_refined_asr(RefinedUserTranscript {
                                                generation: job.generation,
                                                draft_text: job.draft_text,
                                                refined_text: refined,
                                                language: res.language,
                                                at: job.at,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            })
        {
            *guard = Some(handle);
        }
    }

    fn shutdown_post_turn_worker(&self) {
        self.post_turn_queue.shutdown();
        if let Some(h) = self.post_turn_worker.lock().take() {
            let _ = h.join();
        }
    }

    /// Submits a single bounded latest-wins post-turn job (SER first, then gated cancellable
    /// Qwen3-ASR refinement) on `wife-post-turn` so SER and Qwen3-ASR never contend on
    /// `ECoreThreadPool::global()`.
    fn submit_post_turn_work(
        self: &Arc<Self>,
        generation: u64,
        samples_16k: &[f32],
        draft_text: &str,
        lang: &str,
        unsure: bool,
        at: f64,
    ) {
        let has_ser = self.engines.ser.is_some();
        let wants_refine = self.high_accuracy_asr.read().is_some()
            && samples_16k.len() >= ASR_SAMPLE_RATE / 4
            && should_run_qwen3_refinement(unsure, lang);
        if (!has_ser && !wants_refine) || !self.running.load(Ordering::Acquire) {
            return;
        }
        self.ensure_post_turn_worker();
        let pcm = if wants_refine {
            samples_16k.to_vec()
        } else if samples_16k.len() > EMOTION2VEC_MAX_SAMPLES {
            samples_16k[samples_16k.len() - EMOTION2VEC_MAX_SAMPLES..].to_vec()
        } else {
            samples_16k.to_vec()
        };
        self.post_turn_queue.submit(PostTurnJob {
            generation,
            pcm_16k: pcm,
            draft_text: draft_text.to_string(),
            lang: lang.to_string(),
            unsure,
            at,
        });
    }

    fn current_asr_language(&self) -> String {
        if let Some(ref gate) = self.gates.voice_in_gate {
            let l = gate.read().speech_language.clone();
            if !l.is_empty() {
                return l;
            }
        }
        if let Some(ref pol) = self.gates.policy {
            let l = pol.read().asr_language.clone();
            if !l.is_empty() {
                return l;
            }
        }
        "auto".to_string()
    }

    fn voiceprint_check_enabled(&self) -> bool {
        if let Some(ref gate) = self.gates.voice_in_gate {
            return gate.read().voiceprint_enabled;
        }
        if let Some(ref pol) = self.gates.policy {
            return pol.read().voiceprint_check;
        }
        false
    }

    fn mic_capture_allowed(&self) -> bool {
        if let Some(ref gate) = self.gates.voice_in_gate {
            return gate.read().can_capture_mic();
        }
        if let Some(ref pol) = self.gates.policy {
            return pol.read().mic_enabled;
        }
        true
    }

    fn notify_partial_asr_inner(&self, utterance_id: u64, partial_text: &str, at: f64) {
        if !self.running.load(Ordering::Acquire) {
            return;
        }
        if let Some(clean) = clean_sensor_line(partial_text) {
            // The scheduler owns speculative prefill. The capture thread
            // only publishes the partial, so it never waits on the brain.
            self.world.emit_pulse(SensoryPulse::PartialAsr {
                utterance_id,
                text: clean,
                at,
            });
        }
    }

    fn cancel_speculative_prefill_inner(&self, utterance_id: u64, at: f64) {
        if !self.running.load(Ordering::Acquire) {
            return;
        }
        // Empty `PartialAsr` signals the scheduler to atomically discard any in-flight
        // speculative prefill for this utterance without touching subtitles or epoch state.
        self.world.emit_pulse(SensoryPulse::PartialAsr {
            utterance_id,
            text: String::new(),
            at,
        });
    }

    fn set_tts_duck_active(&self, active: bool) {
        if let Some(ref flag) = *self.tts_duck_active.read() {
            flag.store(active, Ordering::Release);
        }
    }

    fn publish_utterance(&self, ev: VoiceUtteranceEvent) -> u64 {
        if !self.running.load(Ordering::Acquire) {
            return self.utterance_gen.load(Ordering::Acquire);
        }
        let gen = self.utterance_gen.fetch_add(1, Ordering::AcqRel) + 1;
        self.world
            .set_slot(SlotId::InputMode, SlotValue::InputMode(InputKind::Voice), ev.at);
        if ev.unsure {
            self.world
                .set_slot(SlotId::AsrUnsure, SlotValue::AsrUnsure, ev.at);
        } else {
            self.world.clear_slot(SlotId::AsrUnsure);
        }
        let prosody_label = if let Some(ref p) = ev.prosody {
            let pk = map_prosody_kind(*p);
            self.world
                .set_slot(SlotId::VoiceProsody, SlotValue::VoiceProsody(pk), ev.at);
            p.natural_cue().unwrap_or_default()
        } else {
            String::new()
        };
        self.world.emit_pulse(SensoryPulse::UserVoice {
            timing: ev.timing.map(VoiceTiming::enqueue),
            text: ev.transcript,
            alt_hint: ev.alt_hint,
            prosody: prosody_label,
            route: ev.route,
            at: ev.at,
        });
        gen
    }

    fn handle_enrollment_request(&self, req: VoiceprintEnrollRequest, samples_16k: &[f32], at: f64) {
        let dir = self.enrollment.speaker_dir();
        let slot_index = match req {
            VoiceprintEnrollRequest::Manual => None,
            VoiceprintEnrollRequest::Slot { slot_index, .. } => Some(slot_index),
        };
        let res = (|| -> Result<usize> {
            let (emb, _voiced) = self.extract_embedding(samples_16k)?;
            let mut verifier = self.desktop_verifier.lock();
            match req {
                VoiceprintEnrollRequest::Manual => {
                    let _ = verifier.enroll_embedding(dir, "master", &emb)?;
                }
                VoiceprintEnrollRequest::Slot {
                    slot_index,
                    condition,
                } => {
                    let _ = verifier.enroll_multi_condition_slot(dir, slot_index, condition, &emb)?;
                    let _ = verifier.rebuild_multi_condition_clusters(dir)?;
                }
            }
            Ok(verifier.prototypes.len())
        })();
        match res {
            Ok(count) => {
                self.enrollment.set_outcome(VoiceprintEnrollOutcome {
                    ok: true,
                    templates_count: count,
                    message: "voiceprint_enrolled".into(),
                    at,
                });
                self.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
                    slot_index,
                    sample_count: count,
                    ok: true,
                    at,
                });
            }
            Err(e) => {
                let count = self.desktop_verifier.lock().prototypes.len();
                self.enrollment.set_outcome(VoiceprintEnrollOutcome {
                    ok: false,
                    templates_count: count,
                    message: format!("voiceprint_enroll_failed: {e}"),
                    at,
                });
                self.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
                    slot_index,
                    sample_count: count,
                    ok: false,
                    at,
                });
            }
        }
    }

    fn verify_speaker_channel(&self, req: SpeakerVerifyRequest<'_>) -> bool {
        if !self.has_any_speaker_embedder() {
            return true;
        }
        let is_phone = req.channel == VoiceChannel::Phone;
        let verifier_lock = if is_phone {
            &self.phone_verifier
        } else {
            &self.desktop_verifier
        };
        let has_templates = !verifier_lock.lock().prototypes.is_empty();
        let Ok((emb, voiced_secs)) = req.embedding.unwrap_or_else(|| self.extract_embedding(req.samples_16k)) else {
            return !req.voiceprint_required || !has_templates;
        };

        if !is_phone {
            if let Some(ref sink) = self.ambient_sink {
                sink(MicAmbientPacket::SpeakerEmbedding {
                    embedding: emb.clone(),
                    voiced_secs,
                    at: req.at,
                });
            }
        }

        if !has_templates {
            return true;
        }

        let calibrator_lock = if is_phone {
            &self.phone_calibrator
        } else {
            &self.desktop_calibrator
        };
        let threshold = calibrator_lock.lock().threshold();
        let detail = verifier_lock
            .lock()
            .verify_with_recent_detailed(&emb, voiced_secs, threshold, req.at);

        self.world.emit_pulse(SensoryPulse::SpeakerChanged {
            role: if detail.accepted {
                "master".into()
            } else {
                "other".into()
            },
            similarity: detail.similarity,
            is_master: detail.accepted,
            at: req.at,
        });

        if detail.accepted {
            let _ = calibrator_lock
                .lock()
                .record_verified_similarity(detail.similarity);

            // Auto-collect diverse high-confidence embeddings within spec cooldown & cap.
            let spec = &ServicesSpec::global().mic_voice;
            let speaker_dir = if is_phone {
                self.paths.phone_speaker_dir.as_deref()
            } else {
                self.paths.speaker_dir.as_deref()
            };
            if let Some(dir) = speaker_dir {
                let mut last_at = self.last_auto_vp_collect_at.lock();
                if req.at - *last_at >= spec.auto_vp_collect_cooldown_secs {
                    let mut v = verifier_lock.lock();
                    let probe = AutoCollectProbe {
                        probe: &emb,
                        voiced_secs,
                        accepted: detail.accepted,
                        sim: detail.similarity,
                        source: detail.source,
                        solo_confirmed: false,
                        threshold,
                    };
                    if v.should_auto_collect(&probe)
                        && v.auto_collect_embedding(
                            dir,
                            &emb,
                            req.at.max(0.0) as u64,
                            spec.max_auto_voiceprints,
                        )
                        .is_ok()
                    {
                        *last_at = req.at;
                    }
                }
            }
            return true;
        }

        !req.voiceprint_required
    }

    fn handle_finalized_desktop_utterance(
        self: &Arc<Self>,
        audio: &PcmSpan,
        prepared: Option<PreparedTurn>,
        pre_agc_i16: &[i16],
        at: f64,
        timing: Option<VoiceTiming>,
    ) {
        let samples_cow = audio.samples();
        let samples_16k = samples_cow.as_ref();
        if let Some(enroll_req) = self.enrollment.take_pending() {
            self.handle_enrollment_request(enroll_req, samples_16k, at);
            return;
        }

        let vp_required = self.voiceprint_check_enabled();
        let lang = self.current_asr_language();
        let mut prepared = prepared.filter(|p| p.language == lang);
        let embedding = prepared.as_mut().and_then(|p| p.embedding.take());
        let voiced = embedding.as_ref().and_then(|v| v.as_ref().ok()).map(|(_, secs)| *secs);
        if !self.verify_speaker_channel(SpeakerVerifyRequest {
            samples_16k,
            embedding,
            channel: VoiceChannel::Desktop,
            voiceprint_required: vp_required,
            at,
        }) {
            return;
        }

        let asr_out = match prepared {
            Some(p) => p.transcript,
            None => self.run_dual_asr_span(samples_16k, Some(audio), &lang, None).ok().flatten(),
        };
        let Some(asr_out) = asr_out else { return };

        let evidence = voiced.or_else(|| trim_voice(samples_16k, ASR_SAMPLE_RATE).ok().map(|(_, secs)| secs))
            .map(|voiced_secs| SpeechEvidence {
                voiced_secs,
                total_secs: samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32,
            });
        if judge_transcript_with(&asr_out.text, evidence, &self.tuning.guard).is_some() {
            return;
        }

        let prosody = if !pre_agc_i16.is_empty() {
            let report = self.prosody.lock().analyze_utterance(
                pre_agc_i16,
                ASR_SAMPLE_RATE as u32,
                Some(asr_out.text.chars().count()),
            );
            Some(report.prosody)
        } else {
            None
        };

        let draft_text = asr_out.text.clone();
        let unsure = asr_out.unsure;
        let refine_lang = asr_out
            .detected_language
            .clone()
            .unwrap_or_else(|| self.current_asr_language());
        let gen = self.publish_utterance(VoiceUtteranceEvent {
            timing,
            transcript: asr_out.text,
            alt_hint: asr_out.alt_hint,
            unsure,
            prosody,
            route: TurnRoute::default(),
            at,
        });
        self.submit_post_turn_work(gen, samples_16k, &draft_text, &refine_lang, unsure, at);
        self.mark_health(CapabilityHealth::Active);
    }

    fn quick_tail_asr(&self, cur: &PcmSpan, lang: &str) -> Option<DualAsrTranscript> {
        let samples = cur.samples();
        if samples.len() < ASR_SAMPLE_RATE / 4 {
            return None;
        }
        self.run_dual_asr_span(&samples, Some(cur), lang, None).ok().flatten()
    }

    /// Run independent local inference on one snapshot. External ASR and
    /// the semantic turn policy retain their original conditional routing.
    fn evaluate_turn_endpoint_with_cache(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
    ) -> Option<(TurnPrediction, Option<CachedTurn>)> {
        let lang = self.current_asr_language();
        let complete_thr = self.tuning.turn.complete_confidence;
        let incomplete_thr = self.tuning.turn.incomplete_confidence;
        let mut prepared = None;
        let mut base = if let Some(ts) = &self.engines.turn_sense {
            if let (Some(speech), Some(speaker), None) = (
                &self.engines.sensevoice, &self.engines.campplus, &self.engines.secondary_asr,
            ) {
                let local = ts.analyze_turn(LocalTurn {
                    previous: prev, audio: cur, speech, speaker, language: &lang,
                    min_voiced: self.tuning.speaker.min_voiced_secs,
                    incomplete_confidence: incomplete_thr,
                }).ok()?;
                if local.prediction.label == "invalid" || (local.prediction.label == "incomplete"
                    && local.prediction.confidence() >= incomplete_thr)
                {
                    return Some((local.prediction, None));
                }
                let transcript = self.run_dual_asr_span(
                    &cur.samples(), Some(cur), &lang, Some(local.speech),
                ).ok().flatten();
                prepared = Some(PreparedTurn {
                    language: lang.clone(), transcript, embedding: Some(local.speaker),
                });
                local.prediction
            } else {
                ts.predict_spans(prev, cur).ok()?
            }
        } else if let Some(ref ep) = self.engines.endpoint {
            let p = ep.completion_probability(&cur.samples()).ok()?.clamp(0.0, 1.0);
            let label = if p >= 0.5 { "complete" } else { "incomplete" };
            TurnPrediction { label, probs: [p, 1.0 - p, 0.0] }
        } else {
            return None;
        };

        let decided = base.label == "invalid"
            || (base.label == "complete" && base.confidence() >= complete_thr)
            || (base.label == "incomplete" && base.confidence() >= incomplete_thr);
        if !decided && cur.len() >= ASR_SAMPLE_RATE / 4 {
            if let Some(sem) = &self.engines.semantic_turn {
                if prepared.is_none() {
                    prepared = self.quick_tail_asr(cur, &lang).map(|transcript| PreparedTurn {
                        language: lang.clone(), transcript: Some(transcript), embedding: None,
                    });
                }
                if let Some(asr) = prepared.as_ref().and_then(|p| p.transcript.as_ref()) {
                    let effective_lang = asr.detected_language.as_deref().filter(|l| !l.is_empty()).unwrap_or(&lang);
                    if let Ok((prob, true)) = sem.semantic_completion_probability(&asr.text, effective_lang) {
                        let promoted = prob.clamp(complete_thr, 1.0);
                        base = TurnPrediction {
                            label: "complete",
                            probs: [promoted, (1.0 - promoted).max(0.0), 0.0],
                        };
                    }
                }
            }
        }
        Some((base, prepared.map(|prepared| CachedTurn { snapshot: cur.clone(), prepared })))
    }

    #[cfg(test)]
    fn evaluate_turn_endpoint(&self, prev: &PcmSpan, cur: &PcmSpan) -> Option<TurnPrediction> {
        self.evaluate_turn_endpoint_with_cache(prev, cur)
            .map(|(pred, _)| pred)
    }

    /// Stage-1 speculative prefill probe fired at `~80-100 ms` silence pause: runs a lightweight
    /// non-invalid check + tail ASR so `ContinuousMind` can speculatively warm up memory recall
    /// and prompt context without writing DB or mutating epoch state, and computes an adaptive
    /// Stage-2 EoU window via `adaptive_eou_silence_ms`.
    fn evaluate_speculative_prefill_probe(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
    ) -> Option<(PreparedTurn, Option<f32>)> {
        if cur.len() < ASR_SAMPLE_RATE / 4 {
            return None;
        }
        let lang = self.current_asr_language();
        let mut acoustic_prob: Option<f32> = None;
        let prepared = if let Some(ts) = &self.engines.turn_sense {
            if let (Some(speech), Some(speaker), None) = (
                &self.engines.sensevoice,
                &self.engines.campplus,
                &self.engines.secondary_asr,
            ) {
                let local = ts
                    .analyze_turn(LocalTurn {
                        previous: prev,
                        audio: cur,
                        speech,
                        speaker,
                        language: &lang,
                        min_voiced: self.tuning.speaker.min_voiced_secs,
                        incomplete_confidence: self.tuning.turn.incomplete_confidence,
                    })
                    .ok()?;
                if local.prediction.label == "invalid" {
                    return None;
                }
                acoustic_prob = Some(local.prediction.probs[0]);
                let transcript = self
                    .run_dual_asr_span(&cur.samples(), Some(cur), &lang, Some(local.speech))
                    .ok()
                    .flatten();
                PreparedTurn {
                    language: lang.clone(),
                    transcript,
                    embedding: Some(local.speaker),
                }
            } else {
                if let Ok(pred) = ts.predict_spans(prev, cur) {
                    if pred.label == "invalid" {
                        return None;
                    }
                    acoustic_prob = Some(pred.probs[0]);
                }
                let transcript = self.quick_tail_asr(cur, &lang)?;
                PreparedTurn {
                    language: lang.clone(),
                    transcript: Some(transcript),
                    embedding: None,
                }
            }
        } else {
            if let Some(ref ep) = self.engines.endpoint {
                if let Ok(p) = ep.completion_probability(&cur.samples()) {
                    if p.is_finite() {
                        acoustic_prob = Some(p.clamp(0.0, 1.0));
                    }
                }
            }
            let transcript = self.quick_tail_asr(cur, &lang)?;
            PreparedTurn {
                language: lang.clone(),
                transcript: Some(transcript),
                embedding: None,
            }
        };

        let adaptive_secs = acoustic_prob.map(|a_prob| {
            let semantic_prob = self.engines.semantic_turn.as_ref().and_then(|sem| {
                let asr = prepared.transcript.as_ref()?;
                let eff_lang = asr
                    .detected_language
                    .as_deref()
                    .filter(|l| !l.is_empty())
                    .unwrap_or(&lang);
                sem.semantic_completion_probability(&asr.text, eff_lang)
                    .ok()
                    .map(|(p, _)| p)
            });
            let spec = DuplexVoiceSpec::global();
            let ms = adaptive_eou_silence_ms(
                a_prob,
                semantic_prob,
                AdaptiveEouWindow {
                    min_ms: spec.adaptive_eou_min_ms,
                    nominal_ms: (self.tuning.early_launch.silence_secs * 1000.0).round() as u32,
                    max_ms: spec.adaptive_eou_max_ms,
                },
            );
            ms as f32 * 0.001
        });
        Some((prepared, adaptive_secs))
    }

    /// High-confidence early turn probe evaluated at `~160-192 ms` silence pause.
    /// Finalizes early ONLY when joint `TurnSense + LiveKit Turn` confidence crosses the strict
    /// early-launch thresholds (or strict acoustic-only confidence when LiveKit is absent).
    /// Reuses any Stage-1 speculative `PreparedTurn` when audio length matches.
    #[cfg(test)]
    fn evaluate_early_turn_probe(&self, prev: &PcmSpan, cur: &PcmSpan) -> EarlyTurnProbeOutcome {
        self.evaluate_early_turn_probe_with_cache(prev, cur, None)
    }

    fn evaluate_early_turn_probe_with_cache(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
        cached: Option<PreparedTurn>,
    ) -> EarlyTurnProbeOutcome {
        if cur.len() < ASR_SAMPLE_RATE / 4 {
            return EarlyTurnProbeOutcome::Hold { partial_text: None };
        }
        let early = self.tuning.early_launch;
        let complete_thr = self.tuning.turn.complete_confidence;
        let incomplete_thr = self.tuning.turn.incomplete_confidence;
        let lang = self.current_asr_language();

        let mut prepared: Option<PreparedTurn> = cached.filter(|p| p.language == lang);
        let base = if let Some(ts) = &self.engines.turn_sense {
            if prepared.is_none() {
                if let (Some(speech), Some(speaker), None) = (
                    &self.engines.sensevoice,
                    &self.engines.campplus,
                    &self.engines.secondary_asr,
                ) {
                    let Ok(local) = ts.analyze_turn(LocalTurn {
                        previous: prev,
                        audio: cur,
                        speech,
                        speaker,
                        language: &lang,
                        min_voiced: self.tuning.speaker.min_voiced_secs,
                        incomplete_confidence: incomplete_thr,
                    }) else {
                        return EarlyTurnProbeOutcome::Hold { partial_text: None };
                    };
                    if local.prediction.label == "invalid"
                        || (local.prediction.label == "incomplete"
                            && local.prediction.confidence() >= incomplete_thr)
                    {
                        return EarlyTurnProbeOutcome::Hold { partial_text: None };
                    }
                    let transcript = self
                        .run_dual_asr_span(&cur.samples(), Some(cur), &lang, Some(local.speech))
                        .ok()
                        .flatten();
                    prepared = Some(PreparedTurn {
                        language: lang.clone(),
                        transcript,
                        embedding: Some(local.speaker),
                    });
                    local.prediction
                } else {
                    let Ok(pred) = ts.predict_spans(prev, cur) else {
                        return EarlyTurnProbeOutcome::Hold { partial_text: None };
                    };
                    pred
                }
            } else {
                let Ok(pred) = ts.predict_spans(prev, cur) else {
                    return EarlyTurnProbeOutcome::Hold { partial_text: None };
                };
                pred
            }
        } else if let Some(ref ep) = self.engines.endpoint {
            let Ok(raw_p) = ep.completion_probability(&cur.samples()) else {
                return EarlyTurnProbeOutcome::Hold { partial_text: None };
            };
            let p = raw_p.clamp(0.0, 1.0);
            let label = if p >= 0.5 { "complete" } else { "incomplete" };
            TurnPrediction {
                label,
                probs: [p, 1.0 - p, 0.0],
            }
        } else {
            return EarlyTurnProbeOutcome::Hold { partial_text: None };
        };

        let partial_text = |p: &Option<PreparedTurn>| {
            p.as_ref()
                .and_then(|pt| pt.transcript.as_ref())
                .map(|t| t.text.clone())
        };

        if base.label != "complete" {
            return EarlyTurnProbeOutcome::Hold {
                partial_text: partial_text(&prepared),
            };
        }

        let early_defaults = EarlyTurnLaunchConfig::default();
        let acoustic_conf = if early.acoustic_confidence.is_finite() {
            early.acoustic_confidence
        } else {
            early_defaults.acoustic_confidence
        };
        let semantic_conf = if early.semantic_confidence.is_finite() {
            early.semantic_confidence
        } else {
            early_defaults.semantic_confidence
        };
        let acoustic_only_conf = if early.acoustic_only_confidence.is_finite() {
            early.acoustic_only_confidence
        } else {
            early_defaults.acoustic_only_confidence
        };
        if let Some(sem) = &self.engines.semantic_turn {
            let acoustic_gate = acoustic_conf.max(complete_thr);
            if !(base.confidence() >= acoustic_gate) {
                return EarlyTurnProbeOutcome::Hold {
                    partial_text: partial_text(&prepared),
                };
            }
            if prepared.is_none() {
                prepared = self.quick_tail_asr(cur, &lang).map(|transcript| PreparedTurn {
                    language: lang.clone(),
                    transcript: Some(transcript),
                    embedding: None,
                });
            }
            if let Some(asr) = prepared.as_ref().and_then(|p| p.transcript.as_ref()) {
                let effective_lang = asr
                    .detected_language
                    .as_deref()
                    .filter(|l| !l.is_empty())
                    .unwrap_or(&lang);
                if let Ok((sem_prob, true)) =
                    sem.semantic_completion_probability(&asr.text, effective_lang)
                {
                    if sem_prob.is_finite() && sem_prob >= semantic_conf {
                        let joint = base.confidence().min(sem_prob).max(complete_thr).clamp(0.0, 1.0);
                        return EarlyTurnProbeOutcome::Finalize {
                            prediction: TurnPrediction {
                                label: "complete",
                                probs: [joint, (1.0 - joint).max(0.0), 0.0],
                            },
                            prepared,
                        };
                    }
                }
            }
            EarlyTurnProbeOutcome::Hold {
                partial_text: partial_text(&prepared),
            }
        } else {
            let acoustic_only_gate = acoustic_only_conf.max(complete_thr);
            if base.confidence() >= acoustic_only_gate {
                EarlyTurnProbeOutcome::Finalize {
                    prediction: base,
                    prepared,
                }
            } else {
                EarlyTurnProbeOutcome::Hold {
                    partial_text: partial_text(&prepared),
                }
            }
        }
    }

    fn verify_barge_in_tail(&self, tail_samples: &[f32], at: f64) -> bool {
        if !self.has_any_speaker_embedder() {
            return false;
        }
        let mut verifier = self.desktop_verifier.lock();
        if verifier.prototypes.is_empty() {
            return false;
        }
        let Ok((emb, voiced)) = self.extract_embedding(tail_samples) else {
            return false;
        };
        let threshold = self.desktop_calibrator.lock().threshold();
        let detail = verifier.verify_with_recent_detailed(&emb, voiced, threshold, at);
        detail.accepted
    }

    fn verify_phone_barge_in_tail(&self, tail_samples: &[f32], at: f64) -> bool {
        if !self.has_any_speaker_embedder() {
            return false;
        }
        let mut verifier = self.phone_verifier.lock();
        if verifier.prototypes.is_empty() {
            return false;
        }
        let Ok((emb, voiced)) = self.extract_embedding(tail_samples) else {
            return false;
        };
        let threshold = self.phone_calibrator.lock().threshold();
        let detail = verifier.verify_with_recent_detailed(&emb, voiced, threshold, at);
        detail.accepted
    }

    fn ingest_mobile_uplink_pcm_inner(
        self: &Arc<Self>,
        req: MobileUplinkPcmRequest,
    ) -> Result<Option<String>> {
        self.ingest_mobile_uplink_pcm_with_cache(req, None)
    }

    fn ingest_mobile_uplink_pcm_with_cache(
        self: &Arc<Self>,
        req: MobileUplinkPcmRequest,
        prepared: Option<PreparedTurn>,
    ) -> Result<Option<String>> {
        if !self.running.load(Ordering::Acquire) {
            bail!("mic_voice sense stopped");
        }
        if !self.has_any_asr() {
            let reason = "mic_voice ASR engine unavailable";
            self.mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        if req.pcm_16k.is_empty() {
            return Ok(None);
        }
        let timing = VoiceTiming::segment();
        let lang = self.current_asr_language();
        let mut prepared = prepared.filter(|p| p.language == lang);
        if !self.verify_speaker_channel(SpeakerVerifyRequest {
            samples_16k: &req.pcm_16k,
            embedding: prepared.as_mut().and_then(|p| p.embedding.take()),
            channel: VoiceChannel::Phone,
            voiceprint_required: req.voiceprint_required,
            at: req.at,
        }) {
            return Ok(None);
        }
        let asr_out = match prepared {
            Some(p) => p.transcript,
            None => self.run_dual_asr(&req.pcm_16k, &lang)?,
        };
        let Some(asr_out) = asr_out else { return Ok(None) };
        let pcm_i16: Vec<i16> = req
            .pcm_16k
            .iter()
            .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0) as i16)
            .collect();
        let report = self.prosody.lock().analyze_utterance(
            &pcm_i16,
            ASR_SAMPLE_RATE as u32,
            Some(asr_out.text.chars().count()),
        );
        let transcript = asr_out.text.clone();
        let unsure = asr_out.unsure;
        let refine_lang = asr_out
            .detected_language
            .clone()
            .unwrap_or_else(|| self.current_asr_language());
        let gen = self.publish_utterance(VoiceUtteranceEvent {
            timing,
            transcript: asr_out.text,
            alt_hint: asr_out.alt_hint,
            unsure,
            prosody: Some(report.prosody),
            route: req.route,
            at: req.at,
        });
        self.submit_post_turn_work(gen, &req.pcm_16k, &transcript, &refine_lang, unsure, req.at);
        self.mark_health(CapabilityHealth::Active);
        Ok(Some(transcript))
    }

    fn spawn_isolated_mobile_vad(&self) -> Option<Box<dyn VadEngine>> {
        self.engines
            .vad
            .as_ref()
            .and_then(|v| v.lock().spawn_isolated())
    }

    fn run_mobile_uplink_worker(core: Arc<Self>, mailbox: Arc<MobileUplinkMailbox>) {
        let mut streams: HashMap<(u64, u64), MobileUplinkStreamState> = HashMap::new();
        while let Some(cmd) = mailbox.recv(&core.running) {
            match cmd {
                MobileUplinkCmd::ClearPeer { peer_id } => {
                    // Dropping stream entries naturally drops each stream's isolated VAD state
                    // without ever touching or resetting desktop `core.engines.vad`.
                    let mut cleared_duck = false;
                    streams.retain(|&(pid, _), entry| {
                        if pid == peer_id {
                            if entry.backchannel_gate.is_ducking() {
                                cleared_duck = true;
                            }
                            false
                        } else {
                            true
                        }
                    });
                    if cleared_duck {
                        core.set_tts_duck_active(false);
                    }
                    core.mobile_stream_count
                        .store(streams.len(), Ordering::Release);
                }
                MobileUplinkCmd::Eof {
                    peer_id,
                    stream_id,
                    at,
                } => {
                    let key = (peer_id, stream_id);
                    if let Some(mut entry) = streams.remove(&key) {
                        core.mobile_stream_count
                            .store(streams.len(), Ordering::Release);
                        let end_dec = entry
                            .backchannel_gate
                            .finish_on_utterance_end(&core.tuning.backchannel);
                        core.set_tts_duck_active(false);
                        let suppress_backchannel =
                            end_dec == BackchannelDecision::FinishBackchannelReleaseDuck;
                        let samples = match entry.tracker.stop_utterance() {
                            TurnTrackerEvent::SpeechEnded { reason, audio, .. }
                                if reason != EndpointReason::TurnInvalid =>
                            {
                                let mut assembled = audio.samples().into_owned();
                                assembled.extend_from_slice(&entry.pending);
                                assembled
                            }
                            _ => {
                                if !entry.flushed_any
                                    && !entry.pending.is_empty()
                                    && audio_dbfs(&entry.pending) >= -40.0
                                {
                                    std::mem::take(&mut entry.pending)
                                } else {
                                    Vec::new()
                                }
                            }
                        };
                        if !samples.is_empty() && !suppress_backchannel {
                            let _ = core.ingest_mobile_uplink_pcm_inner(MobileUplinkPcmRequest {
                                pcm_16k: samples,
                                route: entry.route,
                                voiceprint_required: entry.voiceprint_required,
                                at,
                            });
                        }
                    }
                }
                MobileUplinkCmd::Chunk(chunk) => {
                    let key = (chunk.peer_id, chunk.stream_id);
                    let mut completed: Vec<(Vec<f32>, TurnRoute, bool, Option<PreparedTurn>)> =
                        Vec::new();
                    {
                        let entry = streams.entry(key).or_insert_with(|| {
                            MobileUplinkStreamState {
                                route: chunk.route.clone(),
                                voiceprint_required: chunk.voiceprint_required,
                                vad: core.spawn_isolated_mobile_vad(),
                                tracker: StreamingTurnTracker::new(core.tuning.turn.clone()),
                                pending: Vec::with_capacity(1024),
                                vp_barge: BargeInProbe::default(),
                                sustained_barge: SustainedBargeInProbe::default(),
                                backchannel_gate: BackchannelDuckGate::default(),
                                barge_triggered: false,
                                flushed_any: false,
                                early_probe: EarlyTurnProbeState::default(),
                            }
                        });
                        entry.route = chunk.route;
                        entry.voiceprint_required = chunk.voiceprint_required;
                        entry.pending.extend_from_slice(&chunk.pcm_16k);

                        let consumed = (entry.pending.len() / 512) * 512;
                        for idx in (0..consumed).step_by(512) {
                            let frame = &entry.pending[idx..idx + 512];
                            let vad_prob = if let Some(ref mut vad) = entry.vad {
                                vad.speech_probability(frame).unwrap_or(0.0)
                            } else if audio_dbfs(frame) >= -40.0 {
                                0.85
                            } else {
                                0.05
                            };
                            let rms = chunk_rms(frame);
                            let soft_gate_ok = rms >= 0.010 || vad_prob >= 0.50;
                            let mut ev = entry.tracker.push_frame(frame, vad_prob, soft_gate_ok);
                            let mut cached_turn: Option<CachedTurn> = None;
                            let mut early_prepared: Option<(usize, PreparedTurn)> = None;

                            let tts_active = core
                                .gates
                                .tts_speaking
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire));
                            let frame_secs = frame.len() as f32 / ASR_SAMPLE_RATE as f32;
                            // Reset backchannel state BEFORE accumulating frame 0 of a new utterance
                            // so frame 0 is never erased by the post-frame `SpeechStarted` arm.
                            if matches!(ev, TurnTrackerEvent::SpeechStarted { .. }) {
                                entry.backchannel_gate.reset();
                                core.set_tts_duck_active(false);
                            }
                            let bc_decision = entry.backchannel_gate.on_frame(
                                BackchannelFrameInput {
                                    tts_active,
                                    is_speaking: entry.tracker.is_speaking(),
                                    speech_ended: matches!(ev, TurnTrackerEvent::SpeechEnded { .. }),
                                    frame_ms: frame_secs * 1000.0,
                                    vad_prob,
                                    rms,
                                },
                                &core.tuning.backchannel,
                            );
                            let mut suppressed_backchannel_end = false;
                            match bc_decision {
                                BackchannelDecision::SoftDuck => {
                                    core.set_tts_duck_active(true);
                                }
                                BackchannelDecision::FinishBackchannelReleaseDuck => {
                                    core.set_tts_duck_active(false);
                                    suppressed_backchannel_end = true;
                                }
                                BackchannelDecision::ReleaseDuck => {
                                    core.set_tts_duck_active(false);
                                }
                                BackchannelDecision::EscalateBargeIn => {
                                    core.set_tts_duck_active(false);
                                }
                                BackchannelDecision::Idle => {}
                            }
                            let allow_barge_escalation =
                                bc_decision == BackchannelDecision::EscalateBargeIn;
                            // Run barge-in check BEFORE early turn probe (matching desktop).
                            if tts_active
                                && entry.tracker.is_speaking()
                                && !entry.barge_triggered
                                && allow_barge_escalation
                            {
                                let vp_enabled = entry.voiceprint_required
                                    && core.has_any_speaker_embedder()
                                    && !core.phone_verifier.lock().prototypes.is_empty();
                                if vp_enabled {
                                    if let Some(win) =
                                        entry.vp_barge.next_window(entry.tracker.utterance_len())
                                    {
                                        let tail = entry.tracker.utterance_tail(win);
                                        if core.verify_phone_barge_in_tail(&tail, chunk.at) {
                                            entry.barge_triggered = true;
                                            core.set_tts_duck_active(false);
                                            core.world.emit_pulse(SensoryPulse::BargeIn {
                                                source: "mobile_call".into(),
                                                verified: true,
                                                at: chunk.at,
                                            });
                                        }
                                    }
                                } else if !entry.sustained_barge.exhausted() {
                                    let snr_est = (audio_dbfs(frame) + 60.0).max(0.0);
                                    if entry.sustained_barge.push_frame(vad_prob, snr_est, rms) {
                                        entry.barge_triggered = true;
                                        core.set_tts_duck_active(false);
                                        core.world.emit_pulse(SensoryPulse::BargeIn {
                                            source: "mobile_call".into(),
                                            verified: false,
                                            at: chunk.at,
                                        });
                                    }
                                }
                            }

                            let allow_early_probe = !(tts_active && !entry.barge_triggered);
                            match entry.early_probe.step(EarlyTurnStepInput {
                                speaking: entry.tracker.is_speaking(),
                                voiced_frame: entry.tracker.last_frame_voiced(),
                                allow_probe: allow_early_probe,
                                frame_secs,
                                event: &ev,
                                early: &core.tuning.early_launch,
                                turn: &core.tuning.turn,
                            }) {
                                EarlyTurnAction::SpeculativePrefill { utterance_id } => {
                                    let probe_len = entry.tracker.utterance_len();
                                    let probe_span =
                                        PcmSpan::from(entry.tracker.utterance_tail(probe_len));
                                    if let Some((prep, adaptive_secs)) = core
                                        .evaluate_speculative_prefill_probe(
                                            entry.tracker.previous_utterance(),
                                            &probe_span,
                                        )
                                    {
                                        if let Some(secs) = adaptive_secs {
                                            entry.early_probe.set_adaptive_eou_secs(
                                                secs,
                                                core.tuning.turn.turn_check_secs,
                                            );
                                        }
                                        if let Some(ref tr) = prep.transcript {
                                            core.notify_partial_asr_inner(
                                                utterance_id,
                                                &tr.text,
                                                chunk.at,
                                            );
                                        }
                                        entry.early_probe.store_speculative_cache(probe_len, prep);
                                    }
                                }
                                EarlyTurnAction::CancelSpeculative { utterance_id } => {
                                    core.cancel_speculative_prefill_inner(utterance_id, chunk.at);
                                }
                                EarlyTurnAction::ConfirmEndOfTurn { .. } => {
                                    let probe_len = entry.tracker.utterance_len();
                                    let probe_span =
                                        PcmSpan::from(entry.tracker.utterance_tail(probe_len));
                                    let cached_spec =
                                        entry.early_probe.take_speculative_cache(probe_len);
                                    if let EarlyTurnProbeOutcome::Finalize {
                                        prediction,
                                        prepared,
                                    } = core.evaluate_early_turn_probe_with_cache(
                                        entry.tracker.previous_utterance(),
                                        &probe_span,
                                        cached_spec,
                                    ) {
                                        if let Some(prep) = prepared {
                                            early_prepared = Some((probe_len, prep));
                                        }
                                        ev = entry.tracker.apply_turn_prediction(&prediction);
                                    }
                                }
                                EarlyTurnAction::None => {}
                            }

                            if let TurnTrackerEvent::PauseCheckNeeded { audio, .. } = &ev {
                                if let Some((pred, cached)) = core
                                    .evaluate_turn_endpoint_with_cache(
                                        entry.tracker.previous_utterance(),
                                        audio,
                                    )
                                {
                                    cached_turn = cached;
                                    ev = entry.tracker.apply_turn_prediction(&pred);
                                    if matches!(ev, TurnTrackerEvent::SpeechEnded { .. }) {
                                        let end_dec = entry
                                            .backchannel_gate
                                            .finish_on_utterance_end(&core.tuning.backchannel);
                                        core.set_tts_duck_active(false);
                                        if end_dec
                                            == BackchannelDecision::FinishBackchannelReleaseDuck
                                        {
                                            suppressed_backchannel_end = true;
                                        }
                                    }
                                }
                            }

                            match ev {
                                TurnTrackerEvent::SpeechStarted { utterance_id } => {
                                    entry.vp_barge.reset();
                                    entry.sustained_barge.reset();
                                    entry.barge_triggered = false;
                                    entry.early_probe.on_speech_started(utterance_id);
                                }
                                TurnTrackerEvent::SpeechEnded { reason, audio, .. } => {
                                    let end_dec = entry
                                        .backchannel_gate
                                        .finish_on_utterance_end(&core.tuning.backchannel);
                                    if end_dec == BackchannelDecision::FinishBackchannelReleaseDuck {
                                        suppressed_backchannel_end = true;
                                    }
                                    core.set_tts_duck_active(false);
                                    entry.vp_barge.reset();
                                    entry.sustained_barge.reset();
                                    entry.barge_triggered = false;
                                    entry.early_probe.reset();
                                    if reason != EndpointReason::TurnInvalid
                                        && !suppressed_backchannel_end
                                    {
                                        entry.flushed_any = true;
                                        let reused = early_prepared
                                            .filter(|(len, _)| *len == audio.len())
                                            .map(|(_, prep)| prep)
                                            .or_else(|| cached_turn.and_then(|c| c.for_audio(&audio)));
                                        completed.push((
                                            audio.samples().into_owned(),
                                            entry.route.clone(),
                                            entry.voiceprint_required,
                                            reused,
                                        ));
                                    }
                                }
                                _ => {}
                            }
                        }
                        entry.pending.drain(..consumed);
                    }
                    core.mobile_stream_count.store(streams.len(), Ordering::Release);
                    for (pcm_16k, route, voiceprint_required, reused_asr) in completed {
                        let _ = core.ingest_mobile_uplink_pcm_with_cache(
                            MobileUplinkPcmRequest {
                                pcm_16k,
                                route,
                                voiceprint_required,
                                at: chunk.at,
                            },
                            reused_asr,
                        );
                    }
                }
            }
        }
        streams.clear();
        core.set_tts_duck_active(false);
        core.mobile_stream_count.store(0, Ordering::Release);
    }
}

/// Plug-and-play microphone + mobile uplink speech sense writing `SlotId::{VoiceProsody, InputMode, AsrUnsure}`.
pub struct MicVoiceSense {
    core: Arc<MicVoiceCore>,
    wake: Arc<(StdMutex<()>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
    mobile_uplink: Mutex<Option<MobileUplinkWorkerHandle>>,
}

impl MicVoiceSense {
    pub fn new(world: Arc<LiveWorld>, engines: MicVoiceEngines) -> Self {
        Self::with_config(world, engines, MicVoiceConfig::default())
    }

    /// Construct `MicVoiceSense` with full typed dependency, calibration, enrollment, and gate config.
    pub fn with_config(
        world: Arc<LiveWorld>,
        engines: MicVoiceEngines,
        config: MicVoiceConfig,
    ) -> Self {
        let has_asr = engines.asr.is_some()
            || engines.sensevoice.is_some()
            || engines.secondary_asr.is_some();
        let health = if has_asr {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("mic_voice ASR engine unavailable")
        };
        world.set_health("sense.mic_voice", health.clone());

        let enrollment = config.gates.enrollment.clone().unwrap_or_else(|| {
            let dir = config
                .paths
                .speaker_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("voiceprints"));
            Arc::new(VoiceprintEnrollmentHandle::new(dir))
        });

        let desktop_verifier = config
            .paths
            .speaker_dir
            .as_deref()
            .and_then(|d| SpeakerVerifier::load_dir(d).ok())
            .unwrap_or_else(|| SpeakerVerifier::from_vectors(Vec::new()))
            .with_config(config.tuning.speaker);

        let phone_verifier = config
            .paths
            .phone_speaker_dir
            .as_deref()
            .and_then(|d| SpeakerVerifier::load_dir(d).ok())
            .unwrap_or_else(|| SpeakerVerifier::from_vectors(Vec::new()))
            .with_config(config.tuning.speaker);

        let desktop_calibrator = match config.paths.desktop_calibrator_path.clone() {
            Some(path) => {
                SpeakerThresholdCalibrator::load_or_new_with_config(path, config.tuning.calibration)
            }
            None => SpeakerThresholdCalibrator::new_with_config(config.tuning.calibration),
        };
        let phone_calibrator = match config.paths.phone_calibrator_path.clone() {
            Some(path) => {
                SpeakerThresholdCalibrator::load_or_new_with_config(path, config.tuning.calibration)
            }
            None => SpeakerThresholdCalibrator::new_with_config(config.tuning.calibration),
        };

        let initial_high_acc = engines.high_accuracy_asr.clone();
        let core = Arc::new(MicVoiceCore {
            world,
            engines,
            paths: config.paths,
            tuning: config.tuning,
            gates: config.gates,
            tts_duck_active: RwLock::new(None),
            ambient_sink: config.ambient_sink,
            source_factory: config
                .source_factory
                .unwrap_or_else(|| Arc::new(default_mic_factory)),
            enrollment,
            desktop_verifier: Mutex::new(desktop_verifier),
            phone_verifier: Mutex::new(phone_verifier),
            desktop_calibrator: Mutex::new(desktop_calibrator),
            phone_calibrator: Mutex::new(phone_calibrator),
            last_auto_vp_collect_at: Mutex::new(f64::NEG_INFINITY),
            prosody: Mutex::new(UtteranceProsodyAnalyzer::default()),
            pre_agc_buf: Mutex::new(Vec::new()),
            utterance_gen: AtomicU64::new(0),
            post_turn_queue: Arc::new(LatestSlotQueue::new()),
            post_turn_worker: Mutex::new(None),
            high_accuracy_asr: RwLock::new(initial_high_acc),
            mobile_stream_count: AtomicUsize::new(0),
            running: AtomicBool::new(true),
            health: RwLock::new(health),
        });
        Self {
            core,
            wake: Arc::new((StdMutex::new(()), Condvar::new())),
            worker: Mutex::new(None),
            mobile_uplink: Mutex::new(None),
        }
    }

    pub fn enrollment_handle(&self) -> Arc<VoiceprintEnrollmentHandle> {
        Arc::clone(&self.core.enrollment)
    }

    /// Attach a shared smooth -10 dB backchannel soft-ducking flag owned by `VoiceOutPipeline`.
    pub fn with_tts_duck_flag(self, flag: Arc<AtomicBool>) -> Self {
        *self.core.tts_duck_active.write() = Some(flag);
        self
    }

    pub fn desktop_speaker_threshold(&self) -> f32 {
        self.core.desktop_calibrator.lock().threshold()
    }

    pub fn phone_speaker_threshold(&self) -> f32 {
        self.core.phone_calibrator.lock().threshold()
    }

    pub fn reload_voiceprints(&self) -> Result<()> {
        if let Some(ref dir) = self.core.paths.speaker_dir {
            let loaded = SpeakerVerifier::load_dir(dir)?.with_config(self.core.tuning.speaker);
            *self.core.desktop_verifier.lock() = loaded;
        }
        if let Some(ref dir) = self.core.paths.phone_speaker_dir {
            let loaded = SpeakerVerifier::load_dir(dir)?.with_config(self.core.tuning.speaker);
            *self.core.phone_verifier.lock() = loaded;
        }
        Ok(())
    }

    /// Feed pre-AGC raw 16 kHz mono samples into the prosody analyzer buffer.
    pub fn feed_pre_agc_pcm16k(&self, samples: &[f32]) {
        let mut buf = self.core.pre_agc_buf.lock();
        buf.extend(
            samples
                .iter()
                .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0) as i16),
        );
    }

    /// Publish a partial for subtitle delivery and speculative prefill.
    pub fn notify_partial_asr(&self, partial_text: &str) {
        self.core
            .notify_partial_asr_inner(0, partial_text, mic_unix_now());
    }

    /// Transcribe a finalized 16 kHz utterance via the plugged `AsrEngine` (no silent swallow).
    pub fn transcribe_and_publish(
        &self,
        samples_16k: &[f32],
        route: TurnRoute,
        at: f64,
    ) -> Result<Option<String>> {
        if !self.core.running.load(Ordering::Acquire) {
            bail!("mic_voice sense stopped");
        }
        if !self.core.has_any_asr() {
            let reason = "mic_voice ASR engine unavailable";
            self.core
                .mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        let timing = VoiceTiming::segment();
        self.feed_pre_agc_pcm16k(samples_16k);
        let lang = self.core.current_asr_language();
        let Some(asr_out) = self.core.run_dual_asr(samples_16k, &lang)? else {
            let _ = std::mem::take(&mut *self.core.pre_agc_buf.lock());
            return Ok(None);
        };
        let pcm_i16 = std::mem::take(&mut *self.core.pre_agc_buf.lock());
        let report = self.core.prosody.lock().analyze_utterance(
            &pcm_i16,
            ASR_SAMPLE_RATE as u32,
            Some(asr_out.text.chars().count()),
        );
        let transcript = asr_out.text.clone();
        self.publish_utterance(VoiceUtteranceEvent {
            timing,
            transcript: asr_out.text,
            alt_hint: asr_out.alt_hint,
            unsure: asr_out.unsure,
            prosody: Some(report.prosody),
            route,
            at,
        });
        self.core.mark_health(CapabilityHealth::Active);
        Ok(Some(transcript))
    }

    /// Explicit bounded off-hot-path high-accuracy transcription via `Qwen3-ASR-0.6B-ONNX`
    /// (with configured character/user hotwords active). Never runs speculatively or discards results.
    pub fn refine_utterance_high_accuracy(
        &self,
        samples_16k: &[f32],
        lang: &str,
    ) -> Result<Option<Qwen3AsrResult>> {
        let Some(qwen3) = self.core.high_accuracy_asr.read().clone() else {
            return Ok(None);
        };
        if samples_16k.len() < ASR_SAMPLE_RATE / 4 {
            return Ok(None);
        }
        let res = qwen3.transcribe_high_accuracy(samples_16k, lang, "")?;
        Ok(Some(res))
    }

    /// Hot-attaches or replaces the off-hot-path high-accuracy ASR engine (e.g. after onboarding
    /// download completion or runtime model reload).
    pub fn set_high_accuracy_asr(&self, engine: Option<Arc<dyn HighAccuracyAsrEngine>>) {
        *self.core.high_accuracy_asr.write() = engine;
    }

    /// Updates active character/user hotwords on the off-hot-path high-accuracy ASR engine.
    pub fn set_high_accuracy_hotwords(&self, context: &str) {
        if let Some(qwen3) = self.core.high_accuracy_asr.read().clone() {
            qwen3.set_hotwords(context);
        }
    }

    /// Returns the currently configured hotwords string on the high-accuracy ASR engine.
    pub fn high_accuracy_hotwords(&self) -> String {
        self.core
            .high_accuracy_asr
            .read()
            .as_ref()
            .map(|q| q.hotwords())
            .unwrap_or_default()
    }

    /// Ingest a finalized mobile uplink 16 kHz PCM utterance using the dedicated per-channel phone
    /// `SpeakerThresholdCalibrator` + `SpeakerVerifier` + dual-ASR + prosody pipeline.
    pub fn ingest_mobile_uplink_pcm(&self, req: MobileUplinkPcmRequest) -> Result<Option<String>> {
        self.core.ingest_mobile_uplink_pcm_inner(req)
    }

    fn ensure_mobile_uplink_mailbox(&self) -> Option<Arc<MobileUplinkMailbox>> {
        if !self.core.running.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self.mobile_uplink.lock();
        if let Some(ref handle) = *guard {
            return Some(Arc::clone(&handle.mailbox));
        }
        let mailbox = Arc::new(MobileUplinkMailbox::new());
        let core = Arc::clone(&self.core);
        let worker_mailbox = Arc::clone(&mailbox);
        let thread = std::thread::Builder::new()
            .name("wife-mobile-uplink".into())
            .spawn(move || MicVoiceCore::run_mobile_uplink_worker(core, worker_mailbox))
            .ok()?;
        let cloned = Arc::clone(&mailbox);
        *guard = Some(MobileUplinkWorkerHandle {
            mailbox,
            thread: Some(thread),
        });
        Some(cloned)
    }

    /// Push one ordered raw PCM frame (or non-lossy 0-byte EOF) from a live mobile call into the
    /// dedicated per-stream VAD/endpointing worker (non-blocking, strict FIFO order).
    pub fn push_mobile_uplink_chunk(&self, chunk: MobileUplinkStreamChunk) {
        if let Some(mailbox) = self.ensure_mobile_uplink_mailbox() {
            mailbox.push_chunk(chunk);
        }
    }

    /// Cleanly drop any buffered mobile call uplink streams belonging to a disconnected peer
    /// via the non-lossy control path (never dropped even if the audio queue is full).
    pub fn clear_mobile_uplink_peer(&self, peer_id: u64) {
        let mailbox = self
            .mobile_uplink
            .lock()
            .as_ref()
            .map(|h| Arc::clone(&h.mailbox));
        if let Some(mailbox) = mailbox {
            mailbox.push_clear_peer(peer_id);
        }
    }

    /// Number of currently open mobile call uplink stream buffers.
    pub fn active_mobile_uplink_streams(&self) -> usize {
        self.core.mobile_stream_count.load(Ordering::Acquire)
    }

    /// Enroll a mobile uplink voiceprint sample into `phone_speaker_dir` and reload the phone verifier.
    pub fn enroll_mobile_voiceprint_pcm(
        &self,
        pcm_16k: &[f32],
        slot_index: Option<usize>,
    ) -> Result<usize> {
        let dir = self
            .core
            .paths
            .phone_speaker_dir
            .as_deref()
            .context("phone_speaker_dir not configured")?;
        let (emb, _voiced) = self.core.extract_embedding(pcm_16k)?;
        let mut verifier = self.core.phone_verifier.lock();
        let used_slot = if let Some(slot) = slot_index {
            let cond = VoiceprintCondition::from_slot_index(slot);
            let _ = verifier.enroll_multi_condition_slot(dir, slot, cond, &emb)?;
            let _ = verifier.rebuild_multi_condition_clusters(dir)?;
            Some(slot)
        } else {
            let next_slot = verifier.prototypes.len() % VOICEPRINT_ENROLLMENT_PROMPTS;
            let cond = VoiceprintCondition::from_slot_index(next_slot);
            let _ = verifier.enroll_multi_condition_slot(dir, next_slot, cond, &emb)?;
            let _ = verifier.rebuild_multi_condition_clusters(dir)?;
            Some(next_slot)
        };
        let count = verifier.prototypes.len();
        drop(verifier);
        self.core.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
            slot_index: used_slot,
            sample_count: count,
            ok: true,
            at: mic_unix_now(),
        });
        Ok(count)
    }

    pub fn phone_voiceprint_count(&self) -> usize {
        self.core.phone_verifier.lock().prototypes.len()
    }

    pub fn clear_phone_voiceprints(&self) -> Result<usize> {
        let mut removed = 0usize;
        if let Some(ref dir) = self.core.paths.phone_speaker_dir {
            if dir.is_dir() {
                for entry in std::fs::read_dir(dir)?.flatten() {
                    let p = entry.path();
                    if p.is_file() && std::fs::remove_file(&p).is_ok() {
                        removed += 1;
                    }
                }
            }
        }
        self.core.phone_verifier.lock().prototypes.clear();
        Ok(removed)
    }

    /// Transcribe a mobile audio buffer without publishing a live turn (used by v1 `stt` RPC).
    pub fn transcribe_mobile_clip(
        &self,
        pcm_16k: &[f32],
        voiceprint_required: bool,
        at: f64,
    ) -> Result<(bool, Option<String>)> {
        if !self.core.has_any_asr() {
            bail!("mic_voice ASR engine unavailable");
        }
        if pcm_16k.is_empty() {
            return Ok((true, None));
        }
        if voiceprint_required
            && !self.core.verify_speaker_channel(SpeakerVerifyRequest {
                samples_16k: pcm_16k,
                embedding: None,
                channel: VoiceChannel::Phone,
                voiceprint_required: true,
                at,
            })
        {
            return Ok((false, None));
        }
        let lang = self.core.current_asr_language();
        let out = self.core.run_dual_asr(pcm_16k, &lang)?;
        Ok((true, out.map(|o| o.text)))
    }

    /// Publish an already-transcribed voice utterance into `LiveWorld` (`VoiceProsody`, `InputMode`, `AsrUnsure`)
    /// and broadcast `SensoryPulse::UserVoice`.
    pub fn publish_utterance(&self, ev: VoiceUtteranceEvent) {
        self.core.publish_utterance(ev);
    }

    pub fn has_speaker_embedder(&self) -> bool {
        self.core.has_any_speaker_embedder()
    }

    pub fn has_vad(&self) -> bool {
        self.core.engines.vad.is_some()
    }

    pub fn has_endpoint(&self) -> bool {
        self.core.engines.endpoint.is_some() || self.core.engines.turn_sense.is_some()
    }
}

fn map_prosody_kind(p: UtteranceProsody) -> ProsodyKind {
    match p {
        UtteranceProsody::WhisperedLow => ProsodyKind::Low,
        UtteranceProsody::LoudRushed => ProsodyKind::Hurried,
        UtteranceProsody::HesitantSlow => ProsodyKind::Tired,
        UtteranceProsody::Normal => ProsodyKind::Calm,
    }
}

/// Maps high-confidence `emotion2vec+ Large` vocal emotion predictions to canonical `ProsodyKind`.
pub fn map_ser_to_prosody_kind(score: &VocalEmotionScore) -> Option<ProsodyKind> {
    if !score.confidence.is_finite() || score.confidence < 0.45 {
        return None;
    }
    match score.label {
        "happy" => Some(ProsodyKind::Happy),
        "sad" => Some(ProsodyKind::Low),
        "angry" | "disgusted" => Some(ProsodyKind::Irritated),
        "fearful" => Some(ProsodyKind::Hurt),
        "surprised" => Some(ProsodyKind::Hurried),
        "neutral" => Some(ProsodyKind::Calm),
        _ => None,
    }
}

#[cfg(test)]
mod cascade_and_ser_tests {
    use super::*;

    struct MockEndpoint(f32);
    impl TurnEndpointEngine for MockEndpoint {
        fn completion_probability(&self, _samples_16k: &[f32]) -> Result<f32> {
            Ok(self.0)
        }
    }

    struct MockAsr(&'static str);
    impl AsrEngine for MockAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
            Ok(self.0.to_string())
        }
    }

    struct MockSemanticTurn(f32, bool);
    impl SemanticTurnEngine for MockSemanticTurn {
        fn semantic_completion_probability(&self, _text: &str, _lang: &str) -> Result<(f32, bool)> {
            Ok((self.0, self.1))
        }
    }

    #[test]
    fn turnsense_uncertain_cascades_to_livekit_semantic_confirmation() {
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            world,
            MicVoiceEngines {
                endpoint: Some(Arc::new(MockEndpoint(0.35))),
                semantic_turn: Some(Arc::new(MockSemanticTurn(0.92, true))),
                asr: Some(Arc::new(MockAsr("What time is dinner?"))),
                ..Default::default()
            },
        );
        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.1f32; ASR_SAMPLE_RATE / 2]);
        let pred = sense
            .core
            .evaluate_turn_endpoint(&prev, &cur)
            .expect("cascade prediction");
        assert_eq!(pred.label, "complete");
        assert!(pred.confidence() >= sense.core.tuning.turn.complete_confidence);
    }

    #[test]
    fn emotion2vec_mapping_covers_canonical_emotions_and_respects_threshold() {
        let low_conf = VocalEmotionScore {
            label: "happy",
            confidence: 0.30,
            scores: [0.0; 9],
        };
        assert_eq!(map_ser_to_prosody_kind(&low_conf), None);

        let happy = VocalEmotionScore {
            label: "happy",
            confidence: 0.88,
            scores: [0.0; 9],
        };
        assert_eq!(map_ser_to_prosody_kind(&happy), Some(ProsodyKind::Happy));

        let angry = VocalEmotionScore {
            label: "angry",
            confidence: 0.72,
            scores: [0.0; 9],
        };
        assert_eq!(map_ser_to_prosody_kind(&angry), Some(ProsodyKind::Irritated));
    }

    #[test]
    fn high_confidence_incomplete_never_cascades_to_livekit_override() {
        let semantic_calls = Arc::new(AtomicUsize::new(0));
        struct CountingSemantic(Arc<AtomicUsize>);
        impl SemanticTurnEngine for CountingSemantic {
            fn semantic_completion_probability(&self, _text: &str, _lang: &str) -> Result<(f32, bool)> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok((0.99, true))
            }
        }
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            world,
            MicVoiceEngines {
                // p=0.05 -> incomplete confidence 0.95 >= 0.90 (high confidence incomplete)
                endpoint: Some(Arc::new(MockEndpoint(0.05))),
                semantic_turn: Some(Arc::new(CountingSemantic(Arc::clone(&semantic_calls)))),
                asr: Some(Arc::new(MockAsr("I was going to say"))),
                ..Default::default()
            },
        );
        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.1f32; ASR_SAMPLE_RATE / 2]);
        let pred = sense
            .core
            .evaluate_turn_endpoint(&prev, &cur)
            .expect("prediction");
        assert_eq!(pred.label, "incomplete");
        assert_eq!(
            semantic_calls.load(Ordering::SeqCst),
            0,
            "high-confidence incomplete must NOT invoke LiveKit semantic override"
        );
    }

    #[test]
    fn cached_turn_asr_prevents_duplicate_asr_pass_on_finalization() {
        let asr_calls = Arc::new(AtomicUsize::new(0));
        struct CountingAsr(Arc<AtomicUsize>);
        impl AsrEngine for CountingAsr {
            fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok("hello there".into())
            }
        }
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            Arc::clone(&world),
            MicVoiceEngines {
                endpoint: Some(Arc::new(MockEndpoint(0.35))),
                semantic_turn: Some(Arc::new(MockSemanticTurn(0.92, true))),
                asr: Some(Arc::new(CountingAsr(Arc::clone(&asr_calls)))),
                ..Default::default()
            },
        );
        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.15f32; ASR_SAMPLE_RATE / 2]);
        let (pred, cached) = sense
            .core
            .evaluate_turn_endpoint_with_cache(&prev, &cur)
            .expect("cascade with cache");
        assert_eq!(pred.label, "complete");
        let cached = cached.expect("expected cached turn ASR transcript");
        let other = PcmSpan::from(vec![0.15f32; cur.len()]);
        assert!(!cached.snapshot.same_snapshot(&other));
        assert!(cached.snapshot.same_snapshot(&cur));
        assert_eq!(asr_calls.load(Ordering::SeqCst), 1);

        // Finalizing with the cached transcript MUST NOT run ASR a second time.
        sense.core.handle_finalized_desktop_utterance(
            &cur,
            cached.for_audio(&cur),
            &[],
            100.0,
            None,
        );
        assert_eq!(
            asr_calls.load(Ordering::SeqCst),
            1,
            "finalization must reuse cached turn ASR instead of running ASR twice"
        );
    }

    #[test]
    fn bounded_ser_worker_drops_stale_late_results_after_newer_utterance() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        struct BlockingSer {
            entered: Arc<AtomicBool>,
            release: Arc<AtomicBool>,
        }
        impl SpeechEmotionRecognizer for BlockingSer {
            fn recognize_emotion_pcm16k(&self, _samples_16k: &[f32]) -> Result<VocalEmotionScore> {
                self.entered.store(true, Ordering::Release);
                while !self.release.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(VocalEmotionScore {
                    label: "angry",
                    confidence: 0.95,
                    scores: [0.0; 9],
                })
            }
        }
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            Arc::clone(&world),
            MicVoiceEngines {
                ser: Some(Arc::new(BlockingSer {
                    entered: Arc::clone(&entered),
                    release: Arc::clone(&release),
                })),
                ..Default::default()
            },
        );
        let pcm = vec![0.1f32; ASR_SAMPLE_RATE];
        // Turn 1 starts SER (which would classify as Irritated/angry).
        let gen1 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn one".into(),
            alt_hint: String::new(),
            unsure: false,
            prosody: Some(UtteranceProsody::Normal),
            route: TurnRoute::default(),
            at: 10.0,
        });
        sense
            .core
            .submit_post_turn_work(gen1, &pcm, "turn one", "en", false, 10.0);
        let wait_start = std::time::Instant::now();
        while !entered.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(entered.load(Ordering::Acquire));

        // Turn 2 arrives with WhisperedLow -> ProsodyKind::Low before Turn 1 SER finishes.
        let _gen2 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn two".into(),
            alt_hint: String::new(),
            unsure: false,
            prosody: Some(UtteranceProsody::WhisperedLow),
            route: TurnRoute::default(),
            at: 11.0,
        });
        release.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(60));

        // Turn 1's stale Irritated result MUST NOT overwrite Turn 2's ProsodyKind::Low!
        assert_eq!(
            world.get_slot(SlotId::VoiceProsody, 11.5),
            Some(SlotValue::VoiceProsody(ProsodyKind::Low))
        );
        sense.stop();
    }

    #[test]
    fn bounded_asr_refine_worker_delivers_refined_text_and_drops_stale_generations() {
        struct MockHighAccAsr {
            hotwords: RwLock<String>,
            entered: Arc<AtomicBool>,
            aborted: Arc<AtomicBool>,
            calls: Arc<AtomicUsize>,
            hold_until_cancelled: Arc<AtomicBool>,
            next_text: RwLock<String>,
        }
        impl HighAccuracyAsrEngine for MockHighAccAsr {
            fn transcribe_high_accuracy_cancellable(
                &self,
                _pcm_16k: &[f32],
                _lang: &str,
                _hotwords: &str,
                cancelled: &dyn Fn() -> bool,
            ) -> Result<Qwen3AsrResult> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.entered.store(true, Ordering::Release);
                if self.hold_until_cancelled.load(Ordering::Acquire) {
                    let dl = std::time::Instant::now() + Duration::from_secs(2);
                    while std::time::Instant::now() < dl {
                        if cancelled() {
                            self.aborted.store(true, Ordering::Release);
                            bail!("cancelled mid-decode");
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                Ok(Qwen3AsrResult {
                    language: Some("Chinese".into()),
                    text: self.next_text.read().clone(),
                    tokens_generated: 4,
                })
            }
            fn set_hotwords(&self, context: &str) {
                *self.hotwords.write() = context.trim().to_string();
            }
            fn hotwords(&self) -> String {
                self.hotwords.read().clone()
            }
        }

        let entered = Arc::new(AtomicBool::new(false));
        let aborted = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let hold_until_cancelled = Arc::new(AtomicBool::new(false));
        let mock = Arc::new(MockHighAccAsr {
            hotwords: RwLock::new("Alice, Bob".into()),
            entered: Arc::clone(&entered),
            aborted: Arc::clone(&aborted),
            calls: Arc::clone(&calls),
            hold_until_cancelled: Arc::clone(&hold_until_cancelled),
            next_text: RwLock::new("Alice brought warm tea".into()),
        });
        let world = Arc::new(LiveWorld::new());
        let mut rx = world.subscribe();
        let sense = MicVoiceSense::new(
            Arc::clone(&world),
            MicVoiceEngines {
                high_accuracy_asr: Some(Arc::clone(&mock) as Arc<dyn HighAccuracyAsrEngine>),
                ..Default::default()
            },
        );
        let pcm = vec![0.1f32; ASR_SAMPLE_RATE / 2];

        // 0. Confident Japanese turn (unsure=false) MUST NOT waste CPU invoking Qwen3-ASR.
        let gen0 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "konnichiwa".into(),
            alt_hint: String::new(),
            unsure: false,
            prosody: None,
            route: TurnRoute::default(),
            at: 19.0,
        });
        sense
            .core
            .submit_post_turn_work(gen0, &pcm, "konnichiwa", "ja", false, 19.0);
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "confident Japanese turn must not invoke Qwen3-ASR"
        );

        // 1. Chinese or unsure turn delivers differing refined transcript into LiveWorld + RefinedAsr pulse.
        let gen1 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "Alist brought warm tea".into(),
            alt_hint: String::new(),
            unsure: true,
            prosody: None,
            route: TurnRoute::default(),
            at: 20.0,
        });
        sense
            .core
            .submit_post_turn_work(gen1, &pcm, "Alist brought warm tea", "zh", true, 20.0);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while world.latest_refined_asr().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let rec = world
            .latest_refined_asr()
            .expect("refined transcript delivered to LiveWorld");
        assert_eq!(rec.generation, gen1);
        assert_eq!(rec.refined_text, "Alice brought warm tea");
        let mut saw_pulse = false;
        while let Ok(p) = rx.try_recv() {
            if let SensoryPulse::RefinedAsr {
                generation,
                refined_text,
                ..
            } = p
            {
                if generation == gen1 && refined_text == "Alice brought warm tea" {
                    saw_pulse = true;
                }
            }
        }
        assert!(saw_pulse, "expected SensoryPulse::RefinedAsr on LiveWorld");

        // 2. Cooperative cancellation aborts mid-decode promptly when a newer turn supersedes gen2.
        entered.store(false, Ordering::Release);
        aborted.store(false, Ordering::Release);
        hold_until_cancelled.store(true, Ordering::Release);
        *mock.next_text.write() = "stale wrong correction".into();
        let gen2 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn two draft".into(),
            alt_hint: String::new(),
            unsure: true,
            prosody: None,
            route: TurnRoute::default(),
            at: 21.0,
        });
        sense
            .core
            .submit_post_turn_work(gen2, &pcm, "turn two draft", "zh", true, 21.0);
        let wait_enter = std::time::Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && std::time::Instant::now() < wait_enter {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(entered.load(Ordering::Acquire));

        let _gen3 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn three draft".into(),
            alt_hint: String::new(),
            unsure: false,
            prosody: None,
            route: TurnRoute::default(),
            at: 22.0,
        });
        let wait_abort = std::time::Instant::now() + Duration::from_secs(1);
        while !aborted.load(Ordering::Acquire) && std::time::Instant::now() < wait_abort {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            aborted.load(Ordering::Acquire),
            "superseded utterance generation must cooperatively cancel Qwen3-ASR mid-decode"
        );
        assert_eq!(
            world.latest_refined_asr().map(|r| r.refined_text),
            Some("Alice brought warm tea".to_string()),
            "stale gen2 refinement must not overwrite LiveWorld"
        );

        // 3. Explicit hotword update & reachable refine_utterance_high_accuracy API.
        hold_until_cancelled.store(false, Ordering::Release);
        sense.set_high_accuracy_hotwords("Clara, David");
        assert_eq!(sense.high_accuracy_hotwords(), "Clara, David");
        let explicit = sense
            .refine_utterance_high_accuracy(&pcm, "zh")
            .expect("explicit refine")
            .expect("Some result");
        assert_eq!(explicit.text, "stale wrong correction");

        // 4. stop() cooperatively cancels an active decode promptly without stalling.
        entered.store(false, Ordering::Release);
        aborted.store(false, Ordering::Release);
        hold_until_cancelled.store(true, Ordering::Release);
        let gen4 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn four draft".into(),
            alt_hint: String::new(),
            unsure: true,
            prosody: None,
            route: TurnRoute::default(),
            at: 23.0,
        });
        sense
            .core
            .submit_post_turn_work(gen4, &pcm, "turn four draft", "zh", true, 23.0);
        let wait_e4 = std::time::Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && std::time::Instant::now() < wait_e4 {
            std::thread::sleep(Duration::from_millis(5));
        }
        let t_stop = std::time::Instant::now();
        sense.stop();
        assert!(
            t_stop.elapsed() < Duration::from_millis(500),
            "stop() must cancel mid-decode promptly without stalling"
        );
        assert!(aborted.load(Ordering::Acquire));
    }
}

impl SenseSocket for MicVoiceSense {
    fn id(&self) -> SenseId {
        SenseId::MicVoice
    }

    fn name(&self) -> &'static str {
        "sense.mic_voice"
    }

    fn health(&self) -> CapabilityHealth {
        self.core.health.read().clone()
    }

    fn start(&self) -> Result<()> {
        if !self.core.has_any_asr() {
            let reason = "mic_voice cannot start without AsrEngine";
            self.core
                .mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        let mut guard = self.worker.lock();
        if guard.is_some() && self.core.running.load(Ordering::Acquire) {
            return Ok(());
        }
        self.core.running.store(true, Ordering::Release);
        self.core.mark_health(CapabilityHealth::Active);

        let core = Arc::clone(&self.core);
        let wake = Arc::clone(&self.wake);
        let handle = std::thread::Builder::new()
            .name("mic-voice-capture".into())
            .spawn(move || {
                let chunk_sz = ServicesSpec::global()
                    .mic_voice
                    .vad_chunk_samples
                    .max(256);
                let mut agc = AdaptiveAudioGain::from_config(core.tuning.agc);
                let mut tracker = StreamingTurnTracker::new(core.tuning.turn.clone());
                let mut last_vad = None;
                let mut vp_barge = BargeInProbe::default();
                let mut sustained_barge = SustainedBargeInProbe::default();
                let mut backchannel_gate = BackchannelDuckGate::default();
                let mut barge_triggered_for_utt = false;
                let mut early_probe = EarlyTurnProbeState::default();

                let mut pending_i16: Vec<i16> = Vec::with_capacity(chunk_sz * 4);
                let mut utt_pre_agc: Vec<i16> = Vec::with_capacity(ASR_SAMPLE_RATE * 4);
                let mut non_speech_buf: Vec<f32> = Vec::with_capacity(ASR_SAMPLE_RATE * 2);
                let mut non_speech_quiet_frames: usize = 0;
                let mut capture: Option<Box<dyn AudioCaptureSource>> = None;

                while core.running.load(Ordering::Acquire) {
                    if !core.mic_capture_allowed() {
                        if let Some(mut c) = capture.take() {
                            c.stop();
                        }
                        pending_i16.clear();
                        utt_pre_agc.clear();
                        backchannel_gate.reset();
                        core.set_tts_duck_active(false);
                        early_probe.reset();
                        let _ = tracker.stop_utterance();
                        sleep_interruptible(&core.running, &wake, Duration::from_millis(80));
                        continue;
                    }

                    if capture.is_none() {
                        match (core.source_factory)(core.paths.preferred_device.as_deref()) {
                            Ok(src) => {
                                core.mark_health(CapabilityHealth::Active);
                                capture = Some(src);
                            }
                            Err(e) => {
                                core.mark_health(CapabilityHealth::unavailable(format!(
                                    "mic device unavailable: {e}"
                                )));
                                sleep_interruptible(
                                    &core.running,
                                    &wake,
                                    Duration::from_millis(500),
                                );
                                continue;
                            }
                        }
                    }

                    let read_res = capture.as_mut().unwrap().read_frame();
                    match read_res {
                        Ok(Some(raw)) if !raw.is_empty() => {
                            let packet = timing::now();
                            let (ch, sr) = {
                                let src = capture.as_ref().unwrap();
                                (src.channels(), src.sample_rate())
                            };
                            let mono =
                                mix_and_resample_mono(&raw, ch, sr, ASR_SAMPLE_RATE as u32);
                            if let Some(ref sink) = core.ambient_sink {
                                sink(MicAmbientPacket::PreAgcPcm {
                                    pcm_i16: mono.clone(),
                                    sample_rate_hz: ASR_SAMPLE_RATE as u32,
                                    speech_active: tracker.is_speaking(),
                                    at: mic_unix_now(),
                                });
                            }
                            pending_i16.extend_from_slice(&mono);

                            let consumed = (pending_i16.len() / chunk_sz) * chunk_sz;
                            for idx in (0..consumed).step_by(chunk_sz) {
                                let raw_chunk = &pending_i16[idx..idx + chunk_sz];
                                let (_, enhanced_f32, gain_snap) =
                                    agc.process_i16(raw_chunk, tracker.is_speaking());

                                let vad_prob = if let Some(ref vad) = core.engines.vad {
                                    vad.lock()
                                        .speech_probability(&enhanced_f32)
                                        .unwrap_or(0.0)
                                } else {
                                    // Energy activity indicator when no VAD ONNX engine is attached.
                                    if audio_dbfs(&enhanced_f32) >= -40.0 {
                                        0.85
                                    } else {
                                        0.05
                                    }
                                };
                                let soft_gate_ok = gain_snap.snr_db >= 4.0;
                                let ev = tracker.push_frame(&enhanced_f32, vad_prob, soft_gate_ok);
                                if tracker.last_frame_voiced() {
                                    last_vad = packet.map(|us| timing::frame_end(
                                        us, pending_i16.len() - idx - chunk_sz, ASR_SAMPLE_RATE,
                                    ));
                                }

                                if tracker.is_speaking() {
                                    utt_pre_agc.extend_from_slice(raw_chunk);
                                    if !non_speech_buf.is_empty() {
                                        non_speech_buf.clear();
                                        non_speech_quiet_frames = 0;
                                    }
                                } else if let Some(ref sink) = core.ambient_sink {
                                    // Forward non-speech acoustic energy bursts to AmbientSense (CED-Mini / E4B).
                                    let frame_db = audio_dbfs(&enhanced_f32);
                                    if frame_db >= -36.0 {
                                        non_speech_buf.extend_from_slice(&enhanced_f32);
                                        non_speech_quiet_frames = 0;
                                        if non_speech_buf.len() >= ASR_SAMPLE_RATE * 3 / 2 {
                                            let burst = std::mem::take(&mut non_speech_buf);
                                            sink(MicAmbientPacket::NonSpeechBurst {
                                                samples_16k: burst,
                                                at: mic_unix_now(),
                                            });
                                        }
                                    } else if !non_speech_buf.is_empty() {
                                        non_speech_quiet_frames += 1;
                                        if non_speech_quiet_frames >= 6 {
                                            let burst = std::mem::take(&mut non_speech_buf);
                                            non_speech_quiet_frames = 0;
                                            if burst.len() >= ASR_SAMPLE_RATE * 2 / 5 {
                                                sink(MicAmbientPacket::NonSpeechBurst {
                                                    samples_16k: burst,
                                                    at: mic_unix_now(),
                                                });
                                            }
                                        }
                                    }
                                }

                                let tts_active = core
                                    .gates
                                    .tts_speaking
                                    .as_ref()
                                    .is_some_and(|f| f.load(Ordering::Acquire));
                                let frame_secs = chunk_sz as f32 / ASR_SAMPLE_RATE as f32;
                                let rms = chunk_rms(&enhanced_f32);
                                // Reset backchannel state BEFORE accumulating frame 0 of a new utterance
                                // so frame 0 is never erased or flickered by `SpeechStarted`.
                                if matches!(ev, TurnTrackerEvent::SpeechStarted { .. }) {
                                    backchannel_gate.reset();
                                    core.set_tts_duck_active(false);
                                }
                                let bc_decision = backchannel_gate.on_frame(
                                    BackchannelFrameInput {
                                        tts_active,
                                        is_speaking: tracker.is_speaking(),
                                        speech_ended: matches!(
                                            ev,
                                            TurnTrackerEvent::SpeechEnded { .. }
                                        ),
                                        frame_ms: frame_secs * 1000.0,
                                        vad_prob,
                                        rms,
                                    },
                                    &core.tuning.backchannel,
                                );
                                let mut suppressed_backchannel_end = false;
                                match bc_decision {
                                    BackchannelDecision::SoftDuck => {
                                        core.set_tts_duck_active(true);
                                    }
                                    BackchannelDecision::FinishBackchannelReleaseDuck => {
                                        core.set_tts_duck_active(false);
                                        suppressed_backchannel_end = true;
                                    }
                                    BackchannelDecision::ReleaseDuck => {
                                        core.set_tts_duck_active(false);
                                    }
                                    BackchannelDecision::EscalateBargeIn => {
                                        core.set_tts_duck_active(false);
                                    }
                                    BackchannelDecision::Idle => {}
                                }
                                let allow_barge_escalation =
                                    bc_decision == BackchannelDecision::EscalateBargeIn;

                                // Echo-aware / voiceprint-gated barge-in probing while TTS plays.
                                // Short low-energy backchannels (< 350 ms) smoothly soft-duck TTS
                                // at -10 dB instead of hard-cutting her speech.
                                if tts_active
                                    && tracker.is_speaking()
                                    && !barge_triggered_for_utt
                                    && allow_barge_escalation
                                {
                                    let vp_enabled = core.voiceprint_check_enabled()
                                        && core.has_any_speaker_embedder()
                                        && !core.desktop_verifier.lock().prototypes.is_empty();
                                    let now = mic_unix_now();
                                    if vp_enabled {
                                        if let Some(win) =
                                            vp_barge.next_window(tracker.utterance_len())
                                        {
                                            let tail = tracker.utterance_tail(win);
                                            if core.verify_barge_in_tail(&tail, now) {
                                                barge_triggered_for_utt = true;
                                                core.set_tts_duck_active(false);
                                                core.world.emit_pulse(SensoryPulse::BargeIn {
                                                    source: "desktop_mic".into(),
                                                    verified: true,
                                                    at: now,
                                                });
                                            }
                                        }
                                    } else if !sustained_barge.exhausted() {
                                        if sustained_barge.push_frame(
                                            vad_prob,
                                            gain_snap.snr_db,
                                            rms,
                                        ) {
                                            barge_triggered_for_utt = true;
                                            core.set_tts_duck_active(false);
                                            core.world.emit_pulse(SensoryPulse::BargeIn {
                                                source: "desktop_mic".into(),
                                                verified: false,
                                                at: now,
                                            });
                                        }
                                    }
                                }

                                let allow_early_probe = !(tts_active && !barge_triggered_for_utt);
                                let mut early_finalized = false;
                                match early_probe.step(EarlyTurnStepInput {
                                    speaking: tracker.is_speaking(),
                                    voiced_frame: tracker.last_frame_voiced(),
                                    allow_probe: allow_early_probe,
                                    frame_secs,
                                    event: &ev,
                                    early: &core.tuning.early_launch,
                                    turn: &core.tuning.turn,
                                }) {
                                    EarlyTurnAction::SpeculativePrefill { utterance_id } => {
                                        let probe_len = tracker.utterance_len();
                                        let probe_span =
                                            PcmSpan::from(tracker.utterance_tail(probe_len));
                                        if let Some((prep, adaptive_secs)) = core
                                            .evaluate_speculative_prefill_probe(
                                                tracker.previous_utterance(),
                                                &probe_span,
                                            )
                                        {
                                            if let Some(secs) = adaptive_secs {
                                                early_probe.set_adaptive_eou_secs(
                                                    secs,
                                                    core.tuning.turn.turn_check_secs,
                                                );
                                            }
                                            if let Some(ref tr) = prep.transcript {
                                                core.notify_partial_asr_inner(
                                                    utterance_id,
                                                    &tr.text,
                                                    mic_unix_now(),
                                                );
                                            }
                                            early_probe.store_speculative_cache(probe_len, prep);
                                        }
                                    }
                                    EarlyTurnAction::CancelSpeculative { utterance_id } => {
                                        core.cancel_speculative_prefill_inner(
                                            utterance_id,
                                            mic_unix_now(),
                                        );
                                    }
                                    EarlyTurnAction::ConfirmEndOfTurn { .. } => {
                                        let check = timing::now();
                                        let probe_len = tracker.utterance_len();
                                        let probe_span =
                                            PcmSpan::from(tracker.utterance_tail(probe_len));
                                        let cached_spec =
                                            early_probe.take_speculative_cache(probe_len);
                                        match core.evaluate_early_turn_probe_with_cache(
                                            tracker.previous_utterance(),
                                            &probe_span,
                                            cached_spec,
                                        ) {
                                            EarlyTurnProbeOutcome::Finalize {
                                                prediction,
                                                prepared,
                                            } => {
                                                if let TurnTrackerEvent::SpeechEnded {
                                                    reason,
                                                    audio: done_audio,
                                                    ..
                                                } = tracker.apply_turn_prediction(&prediction)
                                                {
                                                    early_finalized = true;
                                                    let pre = std::mem::take(&mut utt_pre_agc);
                                                    let bc_end = backchannel_gate
                                                        .finish_on_utterance_end(&core.tuning.backchannel);
                                                    core.set_tts_duck_active(false);
                                                    let suppress = suppressed_backchannel_end
                                                        || bc_end
                                                            == BackchannelDecision::FinishBackchannelReleaseDuck;
                                                    vp_barge.reset();
                                                    sustained_barge.reset();
                                                    barge_triggered_for_utt = false;
                                                    early_probe.reset();
                                                    if reason != EndpointReason::TurnInvalid && !suppress {
                                                        let reused = prepared
                                                            .filter(|_| done_audio.len() == probe_len);
                                                        core.handle_finalized_desktop_utterance(
                                                            &done_audio,
                                                            reused,
                                                            &pre,
                                                            mic_unix_now(),
                                                            VoiceTiming::at_endpoint(
                                                                packet,
                                                                last_vad,
                                                                check,
                                                            ),
                                                        );
                                                    }
                                                }
                                            }
                                            EarlyTurnProbeOutcome::Hold {
                                                partial_text: Some(text),
                                            } => {
                                                core.notify_partial_asr_inner(
                                                    early_probe.utterance_id,
                                                    &text,
                                                    mic_unix_now(),
                                                );
                                            }
                                            EarlyTurnProbeOutcome::Hold { partial_text: None } => {}
                                        }
                                    }
                                    EarlyTurnAction::None => {}
                                }

                                if !early_finalized {
                                    match ev {
                                        TurnTrackerEvent::SpeechStarted { utterance_id } => {
                                            utt_pre_agc.clear();
                                            utt_pre_agc.extend_from_slice(raw_chunk);
                                            vp_barge.reset();
                                            sustained_barge.reset();
                                            barge_triggered_for_utt = false;
                                            early_probe.on_speech_started(utterance_id);
                                        }
                                        TurnTrackerEvent::PartialReady {
                                            utterance_id,
                                            audio,
                                        }
                                        | TurnTrackerEvent::PausePrepare {
                                            utterance_id,
                                            audio,
                                        } => {
                                            // Never leak short backchannel audio while TTS is playing
                                            // into partial ASR, user subtitles, or brain speculative prefill.
                                            if !backchannel_gate.is_ducking()
                                                && !(tts_active && !barge_triggered_for_utt)
                                            {
                                                let samples = audio.samples();
                                                let lang = core.current_asr_language();
                                                if let Ok(Some(partial)) =
                                                    core.run_dual_asr_span(&samples, Some(&audio), &lang, None)
                                                {
                                                    core.notify_partial_asr_inner(
                                                        utterance_id,
                                                        &partial.text,
                                                        mic_unix_now(),
                                                    );
                                                }
                                            }
                                        }
                                        TurnTrackerEvent::PauseCheckNeeded { audio, .. } => {
                                            let check = timing::now();
                                            if let Some((pred, cached_turn)) = core
                                                .evaluate_turn_endpoint_with_cache(
                                                    tracker.previous_utterance(),
                                                    &audio,
                                                )
                                            {
                                                if let TurnTrackerEvent::SpeechEnded {
                                                    reason,
                                                    audio: done_audio,
                                                    ..
                                                } = tracker.apply_turn_prediction(&pred)
                                                {
                                                    let pre = std::mem::take(&mut utt_pre_agc);
                                                    let bc_end = backchannel_gate
                                                        .finish_on_utterance_end(&core.tuning.backchannel);
                                                    core.set_tts_duck_active(false);
                                                    let suppress = suppressed_backchannel_end
                                                        || bc_end
                                                            == BackchannelDecision::FinishBackchannelReleaseDuck;
                                                    vp_barge.reset();
                                                    sustained_barge.reset();
                                                    barge_triggered_for_utt = false;
                                                    early_probe.reset();
                                                    if reason != EndpointReason::TurnInvalid && !suppress {
                                                        let reused = cached_turn.and_then(|c| c.for_audio(&done_audio));
                                                        core.handle_finalized_desktop_utterance(
                                                            &done_audio,
                                                            reused,
                                                            &pre,
                                                            mic_unix_now(),
                                                            VoiceTiming::at_endpoint(packet, last_vad, check),
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        TurnTrackerEvent::SpeechEnded { reason, audio, .. } => {
                                            let pre = std::mem::take(&mut utt_pre_agc);
                                            let bc_end = backchannel_gate
                                                .finish_on_utterance_end(&core.tuning.backchannel);
                                            core.set_tts_duck_active(false);
                                            let suppress = suppressed_backchannel_end
                                                || bc_end
                                                    == BackchannelDecision::FinishBackchannelReleaseDuck;
                                            vp_barge.reset();
                                            sustained_barge.reset();
                                            barge_triggered_for_utt = false;
                                            early_probe.reset();
                                            if reason != EndpointReason::TurnInvalid && !suppress {
                                                core.handle_finalized_desktop_utterance(
                                                    &audio,
                                                    None,
                                                    &pre,
                                                    mic_unix_now(),
                                                    VoiceTiming::at_endpoint(packet, last_vad, None),
                                                );
                                            }
                                        }
                                        TurnTrackerEvent::None => {}
                                    }
                                }
                            }
                            pending_i16.drain(..consumed);
                        }
                        Ok(_) => {
                            sleep_interruptible(&core.running, &wake, Duration::from_millis(15));
                        }
                        Err(e) => {
                            tracing::debug!("mic capture read ended: {e}");
                            backchannel_gate.reset();
                            core.set_tts_duck_active(false);
                            if let Some(mut old) = capture.take() {
                                old.stop();
                            }
                            sleep_interruptible(&core.running, &wake, Duration::from_millis(250));
                        }
                    }
                }

                if let Some(mut c) = capture.take() {
                    c.stop();
                }
                core.set_tts_duck_active(false);
            })?;
        *guard = Some(handle);
        Ok(())
    }

    fn stop(&self) {
        self.core.running.store(false, Ordering::Release);
        self.wake.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        if let Some(mut handle) = self.mobile_uplink.lock().take() {
            handle.mailbox.shutdown();
            if let Some(t) = handle.thread.take() {
                let _ = t.join();
            }
        }
        self.core.set_tts_duck_active(false);
        self.core.shutdown_post_turn_worker();
        self.core.world.clear_slot(SlotId::VoiceProsody);
        self.core.world.clear_slot(SlotId::AsrUnsure);
        self.core
            .world
            .spatiotemporal()
            .clear_domain(crate::senses::spatiotemporal::SenseDomain::MicVoice);
        self.core.mark_health(CapabilityHealth::DisabledByUser);
    }
}

impl Drop for MicVoiceSense {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::wasapi_in::MockAudioSource;
    use std::f32::consts::PI;

    struct FakeVad;
    impl VadEngine for FakeVad {
        fn speech_probability(&mut self, frame_512: &[f32]) -> Result<f32> {
            Ok(if chunk_rms(frame_512) >= 0.05 { 0.92 } else { 0.02 })
        }
        fn reset_state(&mut self) {}
    }

    struct FakeEndpoint;
    impl TurnEndpointEngine for FakeEndpoint {
        fn completion_probability(&self, _samples_16k: &[f32]) -> Result<f32> {
            Ok(0.95)
        }
    }

    struct FakeAsr {
        text: String,
    }
    impl AsrEngine for FakeAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
            Ok(self.text.clone())
        }
    }

    struct FakeEmbedder {
        vec: Vec<f32>,
    }
    impl SpeakerEmbedder for FakeEmbedder {
        fn embed_speaker(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
            Ok(self.vec.clone())
        }
    }

    #[test]
    fn barge_in_probes_honor_sliding_window_and_sustained_anti_echo() {
        let mut vp = BargeInProbe::default();
        assert!(vp.next_window(4_000).is_none());
        assert_eq!(vp.next_window(7_200), Some(7_200));
        assert_eq!(vp.next_window(16_000), Some(16_000));
        assert_eq!(vp.next_window(25_000), Some(24_000));
        assert!(vp.exhausted());

        let mut anti_echo = SustainedBargeInProbe::default();
        // Low-SNR playback leakage never triggers barge-in.
        for _ in 0..15 {
            assert!(!anti_echo.push_frame(0.80, 4.0, 0.01));
        }
        // 12 strong near-field speech frames trigger barge-in cleanly.
        let mut fired = false;
        for _ in 0..12 {
            if anti_echo.push_frame(0.90, 14.0, 0.08) {
                fired = true;
            }
        }
        assert!(fired);
    }

    #[test]
    fn mic_voice_worker_runs_vad_turns_dual_asr_barge_in_enrollment_and_mobile_uplink() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_mic_voice_worker_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let spk_dir = tmp.join("desktop_vp");
        let phone_dir = tmp.join("phone_vp");
        let desktop_cal = tmp.join(SPEAKER_THRESHOLD_STATE_FILE);
        let phone_cal = tmp.join(PHONE_SPEAKER_THRESHOLD_STATE_FILE);

        let world = Arc::new(LiveWorld::new());
        let mut pulse_rx = world.subscribe();
        let tts_speaking = Arc::new(AtomicBool::new(true));
        let enroll_handle = Arc::new(VoiceprintEnrollmentHandle::new(spk_dir.clone()));

        let speech_i16: Vec<i16> = (0..12_800)
            .map(|i| (8000.0 * (2.0 * PI * 280.0 * i as f32 / 16_000.0).sin()) as i16)
            .collect();
        let silence_i16 = vec![0i16; 16_000];
        let delivered = Arc::new(AtomicBool::new(false));
        let delivered_c = Arc::clone(&delivered);

        let mut tuning = MicVoiceTuning::default();
        tuning.turn.silence_secs = 0.35;
        tuning.turn.turn_check_secs = 0.18;
        tuning.turn.partial_stride_samples = 8_000;

        let engines = MicVoiceEngines {
            vad: Some(Arc::new(Mutex::new(FakeVad))),
            endpoint: Some(Arc::new(FakeEndpoint)),
            asr: Some(Arc::new(FakeAsr {
                text: "good evening".into(),
            })),
            secondary_asr: Some(Arc::new(FakeAsr {
                text: "good evening there".into(),
            })),
            speaker: Some(Arc::new(FakeEmbedder {
                vec: vec![1.0, 0.0, 0.0, 0.0],
            })),
            ..Default::default()
        };

        let config = MicVoiceConfig {
            paths: MicVoicePaths {
                preferred_device: None,
                speaker_dir: Some(spk_dir.clone()),
                phone_speaker_dir: Some(phone_dir.clone()),
                desktop_calibrator_path: Some(desktop_cal),
                phone_calibrator_path: Some(phone_cal),
            },
            tuning,
            gates: MicVoiceGates {
                voice_in_gate: None,
                policy: None,
                tts_speaking: Some(Arc::clone(&tts_speaking)),
                enrollment: Some(Arc::clone(&enroll_handle)),
            },
            ambient_sink: None,
            source_factory: Some(Arc::new(move |_| {
                let mut mock = MockAudioSource::new(16_000, 1, "MockDesktopMic");
                if !delivered_c.swap(true, Ordering::AcqRel) {
                    mock.push_frame(speech_i16.clone());
                    mock.push_frame(silence_i16.clone());
                }
                Ok(Box::new(mock))
            })),
        };

        let sense = MicVoiceSense::with_config(Arc::clone(&world), engines, config);
        sense.start().expect("mic_voice worker starts");

        let mut saw_user_voice = false;
        let mut saw_barge_in = false;
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline && !(saw_user_voice && saw_barge_in) {
            while let Ok(p) = pulse_rx.try_recv() {
                match p {
                    SensoryPulse::UserVoice { text, alt_hint, .. } => {
                        assert_eq!(text, "good evening");
                        assert!(alt_hint.contains("good evening there"));
                        saw_user_voice = true;
                    }
                    SensoryPulse::BargeIn { .. } => {
                        saw_barge_in = true;
                    }
                    _ => {}
                }
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(saw_user_voice, "worker must emit SensoryPulse::UserVoice");
        assert!(saw_barge_in, "worker must emit SensoryPulse::BargeIn while TTS speaking");

        // Test desktop slot voiceprint enrollment via VoiceprintEnrollmentHandle.
        enroll_handle.request_slot(0, VoiceprintCondition::NormalDaily);
        let enroll_pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI * 280.0 * i as f32 / 16_000.0).sin())
            .collect();
        let enroll_span = PcmSpan::from(enroll_pcm);
        sense
            .core
            .handle_finalized_desktop_utterance(&enroll_span, None, &[], 450.0, None);
        let outcome = enroll_handle
            .last_outcome()
            .expect("desktop enrollment outcome recorded");
        assert!(outcome.ok, "desktop slot enrollment failed: {}", outcome.message);
        assert!(outcome.templates_count >= 1);

        // Test mobile voiceprint enrollment + mobile uplink ingestion using phone calibrator.
        let mobile_pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI * 300.0 * i as f32 / 16_000.0).sin())
            .collect();
        let enrolled_count = sense
            .enroll_mobile_voiceprint_pcm(&mobile_pcm, Some(0))
            .expect("mobile voiceprint enrollment succeeds");
        assert!(enrolled_count >= 1);
        let phone_text = sense
            .ingest_mobile_uplink_pcm(MobileUplinkPcmRequest {
                pcm_16k: mobile_pcm,
                route: TurnRoute::new("wife-mobile", "sess-1"),
                voiceprint_required: true,
                at: 500.0,
            })
            .expect("mobile uplink succeeds");
        assert_eq!(phone_text.as_deref(), Some("good evening"));

        sense.stop();
        assert_eq!(sense.health(), CapabilityHealth::DisabledByUser);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn high_confidence_early_turn_launch_finalizes_at_192ms_and_holds_mid_thought_pauses() {
        struct FixedEndpoint(f32);
        impl TurnEndpointEngine for FixedEndpoint {
            fn completion_probability(&self, _samples_16k: &[f32]) -> Result<f32> {
                Ok(self.0)
            }
        }
        struct FixedSemantic(f32, bool, Arc<AtomicUsize>);
        impl SemanticTurnEngine for FixedSemantic {
            fn semantic_completion_probability(&self, _text: &str, _lang: &str) -> Result<(f32, bool)> {
                self.2.fetch_add(1, Ordering::SeqCst);
                Ok((self.0, self.1))
            }
        }

        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.15f32; ASR_SAMPLE_RATE / 2]);

        // 1. Joint high-confidence TurnSense (0.86) + LiveKit Turn (0.91, true) finalizes early.
        let sem_calls = Arc::new(AtomicUsize::new(0));
        let sense_hi = MicVoiceSense::new(
            Arc::new(LiveWorld::new()),
            MicVoiceEngines {
                endpoint: Some(Arc::new(FixedEndpoint(0.86))),
                semantic_turn: Some(Arc::new(FixedSemantic(0.91, true, Arc::clone(&sem_calls)))),
                asr: Some(Arc::new(FakeAsr { text: "see you tomorrow".into() })),
                ..Default::default()
            },
        );
        match sense_hi.core.evaluate_early_turn_probe(&prev, &cur) {
            EarlyTurnProbeOutcome::Finalize { prediction, prepared } => {
                assert_eq!(prediction.label, "complete");
                assert!(prediction.confidence() >= sense_hi.core.tuning.turn.complete_confidence);
                assert!(prepared.is_some());
            }
            EarlyTurnProbeOutcome::Hold { .. } => panic!("expected early finalize on high-confidence joint turn"),
        }
        assert_eq!(sem_calls.load(Ordering::SeqCst), 1);

        // 2. High acoustic (0.90) but LiveKit says mid-thought incomplete (0.35, false) MUST hold.
        let sem_calls_mid = Arc::new(AtomicUsize::new(0));
        let sense_mid = MicVoiceSense::new(
            Arc::new(LiveWorld::new()),
            MicVoiceEngines {
                endpoint: Some(Arc::new(FixedEndpoint(0.90))),
                semantic_turn: Some(Arc::new(FixedSemantic(0.35, false, Arc::clone(&sem_calls_mid)))),
                asr: Some(Arc::new(FakeAsr { text: "I was thinking about".into() })),
                ..Default::default()
            },
        );
        match sense_mid.core.evaluate_early_turn_probe(&prev, &cur) {
            EarlyTurnProbeOutcome::Hold { partial_text } => {
                assert_eq!(partial_text.as_deref(), Some("I was thinking about"));
            }
            EarlyTurnProbeOutcome::Finalize { .. } => panic!("mid-thought semantic incomplete must hold"),
        }

        // 3. Moderate acoustic (0.70: above normal 0.65 but below early 0.78) holds at 192ms,
        // preserving normal 450ms PauseCheckNeeded policy without clipping.
        let sem_calls_mod = Arc::new(AtomicUsize::new(0));
        let sense_mod = MicVoiceSense::new(
            Arc::new(LiveWorld::new()),
            MicVoiceEngines {
                endpoint: Some(Arc::new(FixedEndpoint(0.70))),
                semantic_turn: Some(Arc::new(FixedSemantic(0.95, true, Arc::clone(&sem_calls_mod)))),
                asr: Some(Arc::new(FakeAsr { text: "maybe later".into() })),
                ..Default::default()
            },
        );
        assert!(matches!(
            sense_mod.core.evaluate_early_turn_probe(&prev, &cur),
            EarlyTurnProbeOutcome::Hold { .. }
        ));
        assert_eq!(sem_calls_mod.load(Ordering::SeqCst), 0);

        // 4. High-confidence acoustic incomplete (0.05 -> 0.95 incomplete) NEVER calls LiveKit.
        let sem_calls_inc = Arc::new(AtomicUsize::new(0));
        let sense_inc = MicVoiceSense::new(
            Arc::new(LiveWorld::new()),
            MicVoiceEngines {
                endpoint: Some(Arc::new(FixedEndpoint(0.05))),
                semantic_turn: Some(Arc::new(FixedSemantic(0.99, true, Arc::clone(&sem_calls_inc)))),
                asr: Some(Arc::new(FakeAsr { text: "wait a second".into() })),
                ..Default::default()
            },
        );
        assert!(matches!(
            sense_inc.core.evaluate_early_turn_probe(&prev, &cur),
            EarlyTurnProbeOutcome::Hold { .. }
        ));
        assert_eq!(sem_calls_inc.load(Ordering::SeqCst), 0);

        // 5. Timing & mid-thought resume state machine:
        //    - Fires strictly at 6 silent frames (192 ms < 450 ms turn_check_secs).
        //    - If early probe holds and user resumes speaking, state resets cleanly with 0 clips.
        //    - On final high-confidence pause, finalizes at frame 6 (~256 ms sooner than 480 ms).
        let turn_cfg = TurnTrackerConfig::default();
        let early_cfg = EarlyTurnLaunchConfig::default();
        let mut tracker = StreamingTurnTracker::new(turn_cfg.clone());
        let mut probe_state = EarlyTurnProbeState::default();
        let voiced = vec![0.25f32; 512];
        let silent = vec![0.0f32; 512];
        let frame_secs = 512.0 / ASR_SAMPLE_RATE as f32;

        // First clause: 10 voiced frames (320 ms), then 6 silent frames (192 ms) -> early probe fires.
        for _ in 0..10 {
            let ev = tracker.push_frame(&voiced, 0.92, true);
            assert!(!matches!(
                probe_state.step(EarlyTurnStepInput {
                    speaking: tracker.is_speaking(),
                    voiced_frame: tracker.last_frame_voiced(),
                    allow_probe: true,
                    frame_secs,
                    event: &ev,
                    early: &early_cfg,
                    turn: &turn_cfg,
                }),
                EarlyTurnAction::ConfirmEndOfTurn { .. }
            ));
        }
        let mut fired_at_frame = None;
        for f in 1..=7 {
            let ev = tracker.push_frame(&silent, 0.02, false);
            assert!(
                !matches!(ev, TurnTrackerEvent::PauseCheckNeeded { .. }),
                "PauseCheckNeeded must not fire before 450 ms"
            );
            if matches!(
                probe_state.step(EarlyTurnStepInput {
                    speaking: tracker.is_speaking(),
                    voiced_frame: tracker.last_frame_voiced(),
                    allow_probe: true,
                    frame_secs,
                    event: &ev,
                    early: &early_cfg,
                    turn: &turn_cfg,
                }),
                EarlyTurnAction::ConfirmEndOfTurn { .. }
            ) {
                assert!(fired_at_frame.is_none(), "early probe must fire at most once per pause");
                fired_at_frame = Some(f);
            }
        }
        assert_eq!(fired_at_frame, Some(6), "early probe must trigger at 6 frames (192 ms)");

        // User resumes speaking mid-thought: tracker keeps the same utterance without clipping.
        for _ in 0..8 {
            let ev = tracker.push_frame(&voiced, 0.92, true);
            assert!(!matches!(
                probe_state.step(EarlyTurnStepInput {
                    speaking: tracker.is_speaking(),
                    voiced_frame: tracker.last_frame_voiced(),
                    allow_probe: true,
                    frame_secs,
                    event: &ev,
                    early: &early_cfg,
                    turn: &turn_cfg,
                }),
                EarlyTurnAction::ConfirmEndOfTurn { .. }
            ));
        }
        assert!(tracker.is_speaking());

        // Active TTS suppression at frame 6 must NOT burn `probed_this_pause`; once TTS clears
        // (allow_probe becomes true) on frame 7, the early probe fires immediately and finalizes.
        let mut finalized = false;
        for f in 1..=7 {
            let ev = tracker.push_frame(&silent, 0.02, false);
            let allow_probe = f >= 7;
            let triggered = matches!(
                probe_state.step(EarlyTurnStepInput {
                    speaking: tracker.is_speaking(),
                    voiced_frame: tracker.last_frame_voiced(),
                    allow_probe,
                    frame_secs,
                    event: &ev,
                    early: &early_cfg,
                    turn: &turn_cfg,
                }),
                EarlyTurnAction::ConfirmEndOfTurn { .. }
            );
            if f <= 6 {
                assert!(!triggered, "suppressed TTS frame {f} must not trigger early probe");
            } else {
                assert!(triggered, "early probe must fire once TTS suppression lifts");
                let pred = TurnPrediction {
                    label: "complete",
                    probs: [0.90, 0.10, 0.0],
                };
                let end_ev = tracker.apply_turn_prediction(&pred);
                assert!(matches!(
                    end_ev,
                    TurnTrackerEvent::SpeechEnded {
                        reason: EndpointReason::TurnComplete,
                        ..
                    }
                ));
                finalized = true;
            }
        }
        assert!(finalized, "high-confidence early probe must finalize after TTS clears");
        assert!(!tracker.is_speaking());

        // 6. NaN acoustic probability safely holds without finalizing, and NaN config thresholds
        // fall back to strict defaults instead of lowering gates via `f32::max`.
        let sem_calls_nan = Arc::new(AtomicUsize::new(0));
        let sense_nan = MicVoiceSense::new(
            Arc::new(LiveWorld::new()),
            MicVoiceEngines {
                endpoint: Some(Arc::new(FixedEndpoint(f32::NAN))),
                semantic_turn: Some(Arc::new(FixedSemantic(0.95, true, Arc::clone(&sem_calls_nan)))),
                asr: Some(Arc::new(FakeAsr { text: "hello".into() })),
                ..Default::default()
            },
        );
        assert!(matches!(
            sense_nan.core.evaluate_early_turn_probe(&prev, &cur),
            EarlyTurnProbeOutcome::Hold { .. }
        ));

        let mut nan_cfg = MicVoiceConfig::default();
        nan_cfg.tuning.early_launch.acoustic_confidence = f32::NAN;
        nan_cfg.tuning.early_launch.semantic_confidence = f32::NAN;
        nan_cfg.tuning.early_launch.acoustic_only_confidence = f32::NAN;
        let sense_nan_cfg = MicVoiceSense::with_config(
            Arc::new(LiveWorld::new()),
            MicVoiceEngines {
                endpoint: Some(Arc::new(FixedEndpoint(0.70))),
                semantic_turn: Some(Arc::new(FixedSemantic(0.95, true, Arc::new(AtomicUsize::new(0))))),
                asr: Some(Arc::new(FakeAsr { text: "hello".into() })),
                ..Default::default()
            },
            nan_cfg,
        );
        assert!(matches!(
            sense_nan_cfg.core.evaluate_early_turn_probe(&prev, &cur),
            EarlyTurnProbeOutcome::Hold { .. }
        ));
    }

    #[test]
    fn dual_threshold_voice_light_triggers_speculative_at_96ms_rolls_back_on_resume_and_confirms_at_192ms() {
        let turn_cfg = TurnTrackerConfig::default();
        let early_cfg = EarlyTurnLaunchConfig::default();
        assert!((early_cfg.speculative_silence_secs - 0.096).abs() < 1e-4);
        assert!((early_cfg.silence_secs - 0.192).abs() < 1e-4);

        let mut tracker = StreamingTurnTracker::new(turn_cfg.clone());
        let mut probe_state = EarlyTurnProbeState::default();
        let voiced = vec![0.25f32; 512];
        let silent = vec![0.0f32; 512];
        let frame_secs = 512.0 / ASR_SAMPLE_RATE as f32;

        // 8 voiced frames (256 ms).
        for _ in 0..8 {
            let ev = tracker.push_frame(&voiced, 0.92, true);
            assert_eq!(
                probe_state.step(EarlyTurnStepInput {
                    speaking: tracker.is_speaking(),
                    voiced_frame: tracker.last_frame_voiced(),
                    allow_probe: true,
                    frame_secs,
                    event: &ev,
                    early: &early_cfg,
                    turn: &turn_cfg,
                }),
                EarlyTurnAction::None
            );
        }

        // 3 silent frames (96 ms) -> Stage 1 SpeculativePrefill fires at frame 3.
        let mut spec_frame = None;
        for f in 1..=4 {
            let ev = tracker.push_frame(&silent, 0.02, false);
            let act = probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe: true,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            });
            if matches!(act, EarlyTurnAction::SpeculativePrefill { .. }) {
                spec_frame = Some(f);
            }
        }
        assert_eq!(spec_frame, Some(3), "speculative prefill must fire at 96 ms (3 frames)");

        // User resumes speaking at frame 5 (before 192 ms EoU) -> CancelSpeculative rolls back atomically.
        let ev_resume = tracker.push_frame(&voiced, 0.94, true);
        let resume_act = probe_state.step(EarlyTurnStepInput {
            speaking: tracker.is_speaking(),
            voiced_frame: tracker.last_frame_voiced(),
            allow_probe: true,
            frame_secs,
            event: &ev_resume,
            early: &early_cfg,
            turn: &turn_cfg,
        });
        assert!(matches!(resume_act, EarlyTurnAction::CancelSpeculative { .. }));

        // Subsequent 6 silent frames fire SpeculativePrefill at frame 3 and ConfirmEndOfTurn at frame 6.
        let mut saw_spec = None;
        let mut saw_confirm = None;
        for f in 1..=6 {
            let ev = tracker.push_frame(&silent, 0.02, false);
            match probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe: true,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            }) {
                EarlyTurnAction::SpeculativePrefill { .. } => saw_spec = Some(f),
                EarlyTurnAction::ConfirmEndOfTurn { .. } => saw_confirm = Some(f),
                _ => {}
            }
        }
        assert_eq!(saw_spec, Some(3));
        assert_eq!(saw_confirm, Some(6));
    }

    #[test]
    fn backchannel_duck_gate_soft_ducks_short_low_energy_and_escalates_true_barge_in() {
        let cfg = BackchannelDuckConfig::default();
        let mut gate = BackchannelDuckGate::default();

        // 1. Short low-energy backchannel (5 x 32 ms = 160 ms < 350 ms, rms = 0.025 <= 0.045)
        //    -> SoftDuck during cue, FinishBackchannelReleaseDuck on end (zero hard barge-in).
        for _ in 0..5 {
            assert_eq!(
                gate.on_frame(
                    BackchannelFrameInput {
                        tts_active: true,
                        is_speaking: true,
                        speech_ended: false,
                        frame_ms: 32.0,
                        vad_prob: 0.78,
                        rms: 0.025,
                    },
                    &cfg,
                ),
                BackchannelDecision::SoftDuck
            );
        }
        assert_eq!(
            gate.on_frame(
                BackchannelFrameInput {
                    tts_active: true,
                    is_speaking: false,
                    speech_ended: true,
                    frame_ms: 32.0,
                    vad_prob: 0.05,
                    rms: 0.002,
                },
                &cfg,
            ),
            BackchannelDecision::FinishBackchannelReleaseDuck
        );

        // 2. Sustained speech past 350 ms (12 x 32 ms = 384 ms) escalates to true barge-in.
        let mut escalated = false;
        for _ in 0..12 {
            let d = gate.on_frame(
                BackchannelFrameInput {
                    tts_active: true,
                    is_speaking: true,
                    speech_ended: false,
                    frame_ms: 32.0,
                    vad_prob: 0.85,
                    rms: 0.030,
                },
                &cfg,
            );
            if d == BackchannelDecision::EscalateBargeIn {
                escalated = true;
            }
        }
        assert!(escalated, "sustained speech >= 350 ms must escalate to true barge-in");

        // 3. Strong vocal onset (rms >= 0.065) escalates immediately on frame 1.
        gate.reset();
        assert_eq!(
            gate.on_frame(
                BackchannelFrameInput {
                    tts_active: true,
                    is_speaking: true,
                    speech_ended: false,
                    frame_ms: 32.0,
                    vad_prob: 0.90,
                    rms: 0.12,
                },
                &cfg,
            ),
            BackchannelDecision::EscalateBargeIn
        );
    }

    #[test]
    fn mobile_and_desktop_pause_check_backchannels_release_duck_and_suppress_brain_turn() {
        // 1. Mobile uplink path: short low-energy backchannel (~192 ms, rms ~0.025) followed by
        //    > 450 ms silence triggers `PauseCheckNeeded -> SpeechEnded` while TTS plays.
        //    Must soft-duck during cue, release duck back to false (never stick at -10 dB),
        //    emit ZERO BargeIn, and emit ZERO UserVoice.
        let world_m = Arc::new(LiveWorld::new());
        let mut rx_m = world_m.subscribe();
        let tts_speaking_m = Arc::new(AtomicBool::new(true));
        let duck_flag_m = Arc::new(AtomicBool::new(false));
        let mut tuning_m = MicVoiceTuning::default();
        tuning_m.turn.turn_check_secs = 0.20;
        tuning_m.turn.silence_secs = 0.50;
        let sense_m = MicVoiceSense::with_config(
            Arc::clone(&world_m),
            MicVoiceEngines {
                vad: Some(Arc::new(Mutex::new(FakeVad))),
                endpoint: Some(Arc::new(FakeEndpoint)),
                asr: Some(Arc::new(FakeAsr { text: "uh huh".into() })),
                ..Default::default()
            },
            MicVoiceConfig {
                tuning: tuning_m,
                gates: MicVoiceGates {
                    voice_in_gate: None,
                    policy: None,
                    tts_speaking: Some(Arc::clone(&tts_speaking_m)),
                    enrollment: None,
                },
                ..Default::default()
            },
        )
        .with_tts_duck_flag(Arc::clone(&duck_flag_m));

        // 6 voiced frames (192 ms) at amp 0.035 -> rms ~0.025 (<= 0.045 backchannel_max_rms).
        let short_soft: Vec<f32> = (0..3_072)
            .map(|i| 0.035 * (2.0 * PI * 260.0 * i as f32 / 16_000.0).sin())
            .collect();
        let silence_f32 = vec![0.0f32; 8_192]; // 512 ms silence triggers PauseCheckNeeded -> SpeechEnded
        sense_m.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 7,
            stream_id: 1,
            pcm_16k: short_soft.clone(),
            route: TurnRoute::new("wife-mobile", "m-bc"),
            voiceprint_required: false,
            at: 100.0,
        });
        let dl1 = std::time::Instant::now() + Duration::from_secs(2);
        while !duck_flag_m.load(Ordering::Acquire) && std::time::Instant::now() < dl1 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(duck_flag_m.load(Ordering::Acquire), "mobile backchannel must engage soft duck");

        sense_m.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 7,
            stream_id: 1,
            pcm_16k: silence_f32,
            route: TurnRoute::new("wife-mobile", "m-bc"),
            voiceprint_required: false,
            at: 100.5,
        });
        let dl2 = std::time::Instant::now() + Duration::from_secs(2);
        while duck_flag_m.load(Ordering::Acquire) && std::time::Instant::now() < dl2 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !duck_flag_m.load(Ordering::Acquire),
            "mobile PauseCheckNeeded backchannel end must release duck back to 0 dB"
        );
        std::thread::sleep(Duration::from_millis(60));
        while let Ok(p) = rx_m.try_recv() {
            assert!(
                !matches!(p, SensoryPulse::BargeIn { .. } | SensoryPulse::UserVoice { .. }),
                "mobile backchannel must not trigger BargeIn or UserVoice, got {p:?}"
            );
        }

        // ClearPeer mid-duck must also clear duck flag cleanly.
        sense_m.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 8,
            stream_id: 2,
            pcm_16k: short_soft,
            route: TurnRoute::new("wife-mobile", "m-dc"),
            voiceprint_required: false,
            at: 101.0,
        });
        let dl3 = std::time::Instant::now() + Duration::from_secs(2);
        while !duck_flag_m.load(Ordering::Acquire) && std::time::Instant::now() < dl3 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(duck_flag_m.load(Ordering::Acquire));
        sense_m.clear_mobile_uplink_peer(8);
        let dl4 = std::time::Instant::now() + Duration::from_secs(2);
        while duck_flag_m.load(Ordering::Acquire) && std::time::Instant::now() < dl4 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!duck_flag_m.load(Ordering::Acquire), "ClearPeer mid-duck must release duck flag");
        sense_m.stop();

        // 2. Desktop capture path: short low-energy backchannel ending via PauseCheckNeeded -> SpeechEnded
        //    must genuinely engage duck_flag_d = true, then release back to false, and emit ZERO
        //    PartialAsr / BargeIn / UserVoice (proving PausePrepare & PauseCheckNeeded both suppress).
        struct SoftBackchannelVad;
        impl VadEngine for SoftBackchannelVad {
            fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32> {
                Ok(if chunk_rms(samples_16k) >= 0.015 { 0.90 } else { 0.02 })
            }
            fn reset_state(&mut self) {}
        }
        struct ChannelAudioSource {
            rx: std::sync::mpsc::Receiver<Vec<i16>>,
        }
        impl AudioCaptureSource for ChannelAudioSource {
            fn sample_rate(&self) -> u32 {
                16_000
            }
            fn channels(&self) -> u16 {
                1
            }
            fn device_name(&self) -> &str {
                "ChannelDesktopBackchannel"
            }
            fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
                match self.rx.recv_timeout(Duration::from_millis(10)) {
                    Ok(pcm) => Ok(Some(pcm)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Ok(None),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Ok(None),
                }
            }
            fn stop(&mut self) {}
        }

        let world_d = Arc::new(LiveWorld::new());
        let mut rx_d = world_d.subscribe();
        let tts_speaking_d = Arc::new(AtomicBool::new(true));
        let duck_flag_d = Arc::new(AtomicBool::new(false));
        let mut tuning_d = MicVoiceTuning::default();
        tuning_d.agc.enabled = false;
        tuning_d.turn.turn_check_secs = 0.20;
        tuning_d.turn.silence_secs = 0.50;
        // 6 voiced frames (192 ms) at amp 1100/32768 -> rms ~0.0237 (triggers SoftBackchannelVad & <= 0.045 max_rms).
        let short_i16: Vec<i16> = (0..3_072)
            .map(|i| (1100.0 * (2.0 * PI * 260.0 * i as f32 / 16_000.0).sin()) as i16)
            .collect();
        let sil_i16 = vec![0i16; 9_600];
        let (frame_tx, frame_rx) = std::sync::mpsc::channel::<Vec<i16>>();
        let rx_holder = Arc::new(Mutex::new(Some(frame_rx)));
        let sense_d = MicVoiceSense::with_config(
            Arc::clone(&world_d),
            MicVoiceEngines {
                vad: Some(Arc::new(Mutex::new(SoftBackchannelVad))),
                endpoint: Some(Arc::new(FakeEndpoint)),
                asr: Some(Arc::new(FakeAsr { text: "mm".into() })),
                ..Default::default()
            },
            MicVoiceConfig {
                tuning: tuning_d,
                gates: MicVoiceGates {
                    voice_in_gate: None,
                    policy: None,
                    tts_speaking: Some(Arc::clone(&tts_speaking_d)),
                    enrollment: None,
                },
                source_factory: Some(Arc::new(move |_| {
                    let rx = rx_holder
                        .lock()
                        .take()
                        .unwrap_or_else(|| std::sync::mpsc::channel().1);
                    Ok(Box::new(ChannelAudioSource { rx }))
                })),
                ..Default::default()
            },
        )
        .with_tts_duck_flag(Arc::clone(&duck_flag_d));
        sense_d.start().expect("desktop backchannel worker starts");

        frame_tx.send(short_i16).expect("send short low-energy cue");
        let dl_on = std::time::Instant::now() + Duration::from_secs(2);
        while !duck_flag_d.load(Ordering::Acquire) && std::time::Instant::now() < dl_on {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            duck_flag_d.load(Ordering::Acquire),
            "desktop short low-energy backchannel MUST engage soft duck"
        );

        frame_tx.send(sil_i16).expect("send trailing silence for PauseCheckNeeded");
        let dl_off = std::time::Instant::now() + Duration::from_secs(2);
        while duck_flag_d.load(Ordering::Acquire) && std::time::Instant::now() < dl_off {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !duck_flag_d.load(Ordering::Acquire),
            "desktop PauseCheckNeeded backchannel end must release duck back to 0 dB"
        );
        std::thread::sleep(Duration::from_millis(60));
        while let Ok(p) = rx_d.try_recv() {
            assert!(
                !matches!(
                    p,
                    SensoryPulse::PartialAsr { .. }
                        | SensoryPulse::BargeIn { .. }
                        | SensoryPulse::UserVoice { .. }
                ),
                "desktop backchannel must not emit PartialAsr, BargeIn, or UserVoice, got {p:?}"
            );
        }

        // MicVoiceSense::stop() must unconditionally clear duck_flag even if stuck true.
        duck_flag_d.store(true, Ordering::Release);
        sense_d.stop();
        assert!(
            !duck_flag_d.load(Ordering::Acquire),
            "MicVoiceSense::stop() must unconditionally clear backchannel duck flag"
        );
    }
}
