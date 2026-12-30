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

mod duplex_gate;
mod early_turn;
mod mobile_uplink;
mod post_turn;
mod speaker_verify;

#[cfg(test)]
mod tests;

pub use duplex_gate::{
    BackchannelDecision, BackchannelDuckConfig, BackchannelDuckGate, BackchannelFrameInput,
    BargeInProbe, DuplexVoiceSpec, SustainedBargeInProbe,
};
pub use early_turn::{EarlyTurnAction, EarlyTurnLaunchConfig, EarlyTurnStepInput};
pub use mobile_uplink::{MobileUplinkPcmRequest, MobileUplinkStreamChunk};
pub use post_turn::map_ser_to_prosody_kind;
pub use speaker_verify::{
    VoiceprintEnrollOutcome, VoiceprintEnrollRequest, VoiceprintEnrollmentHandle,
};

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use parking_lot::{Mutex, RwLock};
use wife_mind::brain::TurnRoute;
use wife_mind::policy::PolicyAuthority;
use wife_mind::slots::{InputKind, ProsodyKind, SenseSlotId, SlotValue};

use crate::drivers::wasapi_in::{
    audio_dbfs, mix_and_resample_mono, AdaptiveAudioGain, AdaptiveAudioGainConfig,
    AudioCaptureSource, DuckLease, SpeakerCalibrationConfig, SpeakerThresholdCalibrator,
    UtteranceProsody, UtteranceProsodyAnalyzer, VoiceInputGate, WasapiMicCapture,
    PHONE_SPEAKER_THRESHOLD_STATE_FILE, SPEAKER_THRESHOLD_STATE_FILE,
};
use crate::models::asr_guard::{judge_transcript_with, AsrGuardConfig, SpeechEvidence};
use crate::models::turn_livekit::normalize_turn_lang;
use crate::models::asr_sensevoice::{SenseVoiceOrt, SenseVoiceResult};
use crate::models::audio_dsp::trim_voice;
use crate::models::speaker_campplus::{
    CamPlusPlusOrt, SpeakerVerificationConfig, SpeakerVerifier,
};
use crate::models::turn_sense::{
    EndpointReason, PcmSpan, StreamingTurnTracker, TurnSenseOrt, TurnTrackerConfig,
    TurnTrackerEvent,
};
use crate::models::asr_qwen3::HighAccuracyAsrEngine;
use crate::models::timing::{self, VoiceTiming};
use crate::models::traits::{
    AsrEngine, CapabilityHealth, SemanticTurnEngine, ServicesSpec, SpeakerEmbedder,
    SpeechEmotionRecognizer, TurnEndpointEngine, VadEngine, ASR_SAMPLE_RATE,
};
use crate::senses::text_sanitize::clean_sensor_line;
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

use early_turn::{DualAsrTranscript, EarlyTurnProbeOutcome, EarlyTurnProbeState, PreparedTurn};
use mobile_uplink::MobileUplinkWorkerHandle;
use post_turn::{map_prosody_kind, LatestSlotQueue, PostTurnJob, PostTurnSubmission};
use speaker_verify::{SpeakerVerifyRequest, VoiceChannel};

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

/// Typed finalized microphone/mobile utterance packet (<= 5 params).
#[derive(Debug, Clone)]
pub struct VoiceUtteranceEvent {
    pub timing: Option<VoiceTiming>,
    pub transcript: String,
    pub alt_hint: String,
    pub unsure: bool,
    pub prosody: Option<UtteranceProsody>,
    pub ser_prosody: Option<ProsodyKind>,
    pub route: TurnRoute,
    pub at: f64,
}

/// Unified ASR backend slot (concrete `SenseVoiceOrt` fast-path OR generic `AsrEngine`).
pub enum AsrBackend {
    SenseVoice(Arc<SenseVoiceOrt>),
    Generic(Arc<dyn AsrEngine>),
}

impl From<Arc<SenseVoiceOrt>> for AsrBackend {
    fn from(v: Arc<SenseVoiceOrt>) -> Self {
        Self::SenseVoice(v)
    }
}

impl From<Arc<dyn AsrEngine>> for AsrBackend {
    fn from(v: Arc<dyn AsrEngine>) -> Self {
        Self::Generic(v)
    }
}

/// Unified turn-endpoint backend slot (concrete `TurnSenseOrt` OR generic `TurnEndpointEngine`).
pub enum TurnEndpointBackend {
    TurnSense(Arc<TurnSenseOrt>),
    Generic(Arc<dyn TurnEndpointEngine>),
}

impl From<Arc<TurnSenseOrt>> for TurnEndpointBackend {
    fn from(v: Arc<TurnSenseOrt>) -> Self {
        Self::TurnSense(v)
    }
}

impl From<Arc<dyn TurnEndpointEngine>> for TurnEndpointBackend {
    fn from(v: Arc<dyn TurnEndpointEngine>) -> Self {
        Self::Generic(v)
    }
}

/// Unified speaker embedding backend slot (concrete `CamPlusPlusOrt` OR generic `SpeakerEmbedder`).
pub enum SpeakerBackend {
    CamPlusPlus(Arc<CamPlusPlusOrt>),
    Generic(Arc<dyn SpeakerEmbedder>),
}

impl From<Arc<CamPlusPlusOrt>> for SpeakerBackend {
    fn from(v: Arc<CamPlusPlusOrt>) -> Self {
        Self::CamPlusPlus(v)
    }
}

impl From<Arc<dyn SpeakerEmbedder>> for SpeakerBackend {
    fn from(v: Arc<dyn SpeakerEmbedder>) -> Self {
        Self::Generic(v)
    }
}

/// Pluggable engine bundle for `MicVoiceSense` (zero duplicate trait+concrete handles).
#[derive(Default)]
pub struct MicVoiceEngines {
    pub vad: Option<Arc<Mutex<dyn VadEngine>>>,
    pub endpoint: Option<TurnEndpointBackend>,
    pub semantic_turn: Option<Arc<dyn SemanticTurnEngine>>,
    pub asr: Option<AsrBackend>,
    pub speaker: Option<SpeakerBackend>,
    pub ser: Option<Arc<dyn SpeechEmotionRecognizer>>,
    pub high_accuracy_asr: Option<Arc<dyn HighAccuracyAsrEngine>>,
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
    pub policy: Option<Arc<PolicyAuthority>>,
    pub tts_speaking: Option<Arc<AtomicBool>>,
    pub enrollment: Option<Arc<VoiceprintEnrollmentHandle>>,
    /// Returns true while an Addon v2 client holds an exclusive `ListenLease` blocking host mic.
    pub host_mic_blocked: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Optional observer forwarding finalized `(transcript, lang)` to Addon v2 `voice.final` lease holder.
    pub on_voice_final: Option<Arc<dyn Fn(&str, &str) + Send + Sync>>,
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

fn sleep_interruptible(
    core: &MicVoiceCore,
    seen_gen: u64,
    wake: &(StdMutex<()>, Condvar),
    dur: Duration,
) {
    if !core.running.load(Ordering::Acquire)
        || core.device_gen.load(Ordering::Acquire) != seen_gen
        || dur.is_zero()
    {
        return;
    }
    if let Ok(g) = wake.0.lock() {
        let _ = wake.1.wait_timeout_while(g, dur, |_| {
            core.running.load(Ordering::Acquire)
                && core.device_gen.load(Ordering::Acquire) == seen_gen
        });
    }
}

struct MicVoiceCore {
    world: Arc<LiveWorld>,
    engines: MicVoiceEngines,
    paths: MicVoicePaths,
    preferred_device: RwLock<Option<String>>,
    device_gen: AtomicU64,
    tuning: MicVoiceTuning,
    gates: MicVoiceGates,
    tts_duck_counter: RwLock<Option<Arc<AtomicUsize>>>,
    ambient_sink: Option<MicAmbientForwarder>,
    source_factory: MicSourceFactory,
    enrollment: Arc<VoiceprintEnrollmentHandle>,
    desktop_verifier: Mutex<SpeakerVerifier>,
    phone_verifier: Mutex<SpeakerVerifier>,
    desktop_calibrator: Mutex<SpeakerThresholdCalibrator>,
    phone_calibrator: Mutex<SpeakerThresholdCalibrator>,
    last_auto_vp_collect_at: Mutex<f64>,
    last_other_speaker_at: Mutex<Option<f64>>,
    consecutive_master_turns: AtomicUsize,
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
    }

    fn run_dual_asr(
        &self,
        samples_16k: &[f32],
        lang: &str,
    ) -> Result<Option<DualAsrTranscript>> {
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

        match self.engines.asr.as_ref() {
            Some(AsrBackend::SenseVoice(sv)) => {
                match local_result.unwrap_or_else(|| {
                    sv.transcribe_span(samples_16k, lang, true, span, &|| false)
                }) {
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
                        if !lang_tag.is_empty() && !matches!(lang_tag.as_str(), "unknown" | "noise")
                        {
                            detected_language = Some(normalize_turn_lang(&lang_tag));
                        }
                        primary_text = res.text;
                    }
                    Err(e) => {
                        tracing::debug!("SenseVoice transcribe failed: {e}");
                    }
                }
            }
            Some(AsrBackend::Generic(asr)) => {
                primary_text = asr.transcribe_pcm16k(samples_16k)?;
            }
            None => {}
        }

        let Some(chosen) = clean_sensor_line(&primary_text) else {
            return Ok(None);
        };

        Ok(Some(DualAsrTranscript {
            text: chosen,
            alt_hint: alt_parts.join(" | "),
            unsure,
            detected_language,
        }))
    }

    fn current_asr_language(&self) -> String {
        if let Some(ref pol) = self.gates.policy {
            let l = pol.snapshot().preferences.asr_language.clone();
            if !l.is_empty() {
                return l;
            }
        }
        if let Some(ref gate) = self.gates.voice_in_gate {
            let l = gate.read().speech_language.clone();
            if !l.is_empty() {
                return l;
            }
        }
        "auto".to_string()
    }

    fn voiceprint_check_enabled(&self) -> bool {
        if let Some(ref pol) = self.gates.policy {
            return pol.snapshot().preferences.voiceprint_check;
        }
        if let Some(ref gate) = self.gates.voice_in_gate {
            return gate.read().voiceprint_enabled;
        }
        false
    }

    fn host_turn_dispatch_blocked(&self) -> bool {
        self.gates
            .host_mic_blocked
            .as_ref()
            .is_some_and(|blocked| blocked())
    }

    fn mic_capture_allowed(&self) -> bool {
        // Keep mic capture + ASR active while an addon holds `ListenLease`
        // (`host_mic_blocked() == true`) so `voice.final` streams to the lease holder;
        // desktop host turn dispatch is suppressed in `publish_utterance` and
        // `notify_partial_asr_inner` instead.
        if let Some(ref pol) = self.gates.policy {
            if !pol.snapshot().preferences.mic_enabled {
                return false;
            }
        }
        if let Some(ref gate) = self.gates.voice_in_gate {
            return gate.read().can_capture_mic();
        }
        true
    }

    fn notify_partial_asr_inner(&self, utterance_id: u64, partial_text: &str, at: f64) {
        if !self.running.load(Ordering::Acquire) || self.host_turn_dispatch_blocked() {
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

    pub(super) fn acquire_duck_lease(&self) -> Option<DuckLease> {
        self.tts_duck_counter
            .read()
            .as_ref()
            .map(|c| DuckLease::acquire(Arc::clone(c)))
    }

    fn publish_utterance(&self, ev: VoiceUtteranceEvent) -> u64 {
        if !self.running.load(Ordering::Acquire) {
            return self.utterance_gen.load(Ordering::Acquire);
        }
        let gen = self.utterance_gen.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(ref on_final) = self.gates.on_voice_final {
            on_final(&ev.transcript, &ev.route.session);
        }
        if self.host_turn_dispatch_blocked() && !ev.route.is_mobile() {
            return gen;
        }
        self.world.set_sense_value(
            SenseSlotId::InputMode,
            SlotValue::InputMode(InputKind::Voice),
            ev.at,
        );
        if ev.unsure {
            self.world
                .set_sense_value(SenseSlotId::AsrUnsure, SlotValue::AsrUnsure, ev.at);
        } else {
            self.world.clear_sense_slot(SenseSlotId::AsrUnsure);
        }
        let prosody_label = if let Some(ser_pk) = ev.ser_prosody {
            self.world.set_sense_value(
                SenseSlotId::VoiceProsody,
                SlotValue::VoiceProsody(ser_pk),
                ev.at,
            );
            ev.prosody
                .and_then(|p| p.natural_cue())
                .unwrap_or_default()
        } else if let Some(ref p) = ev.prosody {
            let pk = map_prosody_kind(*p);
            self.world
                .set_sense_value(SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(pk), ev.at);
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
        let voiced = embedding
            .as_ref()
            .and_then(|v| v.as_ref().ok())
            .map(|(_, secs)| *secs);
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
            None => self
                .run_dual_asr_span(samples_16k, Some(audio), &lang, None)
                .ok()
                .flatten(),
        };
        let Some(asr_out) = asr_out else { return };

        let evidence = voiced
            .or_else(|| trim_voice(samples_16k, ASR_SAMPLE_RATE).ok().map(|(_, secs)| secs))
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

        // Run emotion2vec+ SER on the EOU pre-dispatch hot path so `SenseSlotId::VoiceProsody`
        // feeds the CURRENT utterance's turn instead of arriving post-turn for the next turn.
        let ser_prosody = self.recognize_ser_hot_path(samples_16k);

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
            ser_prosody,
            route: TurnRoute::default(),
            at,
        });
        self.submit_post_turn_work(PostTurnSubmission {
            generation: gen,
            samples_16k,
            draft_text: &draft_text,
            lang: &refine_lang,
            unsure,
            at,
        });
        self.mark_health(CapabilityHealth::Active);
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
        let has_asr = engines.asr.is_some();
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

        let initial_preferred_device = config
            .paths
            .preferred_device
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let initial_high_acc = engines.high_accuracy_asr.clone();
        let core = Arc::new(MicVoiceCore {
            world,
            engines,
            paths: config.paths,
            preferred_device: RwLock::new(initial_preferred_device),
            device_gen: AtomicU64::new(0),
            tuning: config.tuning,
            gates: config.gates,
            tts_duck_counter: RwLock::new(None),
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
            last_other_speaker_at: Mutex::new(None),
            consecutive_master_turns: AtomicUsize::new(0),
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

    /// Attach the shared ref-counted RAII soft-ducking counter owned by `VoiceOutPipeline`.
    pub fn with_tts_duck_counter(self, counter: Arc<AtomicUsize>) -> Self {
        *self.core.tts_duck_counter.write() = Some(counter);
        self
    }

    /// Returns the currently configured preferred audio input device (or `None` for OS default).
    pub fn input_device(&self) -> Option<String> {
        self.core.preferred_device.read().clone()
    }

    /// Live-updates the preferred microphone capture device and signals the capture loop
    /// to drop the existing capture stream and rebind cleanly on change.
    pub fn set_input_device(&self, device: Option<String>) {
        let normalized = device
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let changed = {
            let mut cur = self.core.preferred_device.write();
            if *cur != normalized {
                *cur = normalized;
                true
            } else {
                false
            }
        };
        if changed {
            self.core.device_gen.fetch_add(1, Ordering::AcqRel);
            self.wake.1.notify_all();
        }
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
        let ser_prosody = self.core.recognize_ser_hot_path(samples_16k);
        let transcript = asr_out.text.clone();
        self.publish_utterance(VoiceUtteranceEvent {
            timing,
            transcript: asr_out.text,
            alt_hint: asr_out.alt_hint,
            unsure: asr_out.unsure,
            prosody: Some(report.prosody),
            ser_prosody,
            route,
            at,
        });
        self.core.mark_health(CapabilityHealth::Active);
        Ok(Some(transcript))
    }

    /// Publish an already-transcribed voice utterance into `LiveWorld` (`VoiceProsody`, `InputMode`, `AsrUnsure`)
    /// and broadcast `SensoryPulse::UserVoice`.
    pub fn publish_utterance(&self, ev: VoiceUtteranceEvent) {
        self.core.publish_utterance(ev);
    }

    pub fn has_vad(&self) -> bool {
        self.core.engines.vad.is_some()
    }

    pub fn has_endpoint(&self) -> bool {
        self.core.engines.endpoint.is_some()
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
                let mut active_duck: Option<DuckLease> = None;
                let mut barge_triggered_for_utt = false;
                let mut early_probe = EarlyTurnProbeState::default();

                let mut pending_i16: Vec<i16> = Vec::with_capacity(chunk_sz * 4);
                let mut utt_pre_agc: Vec<i16> = Vec::with_capacity(ASR_SAMPLE_RATE * 4);
                let mut non_speech_buf: Vec<f32> = Vec::with_capacity(ASR_SAMPLE_RATE * 2);
                let mut non_speech_quiet_frames: usize = 0;
                let mut capture: Option<Box<dyn AudioCaptureSource>> = None;
                let mut bound_device_gen = core.device_gen.load(Ordering::Acquire);

                while core.running.load(Ordering::Acquire) {
                    let cur_device_gen = core.device_gen.load(Ordering::Acquire);
                    if cur_device_gen != bound_device_gen {
                        if let Some(mut old) = capture.take() {
                            old.stop();
                        }
                        pending_i16.clear();
                        utt_pre_agc.clear();
                        backchannel_gate.reset();
                        active_duck = None;
                        early_probe.reset();
                        let _ = tracker.stop_utterance();
                        bound_device_gen = cur_device_gen;
                    }

                    if !core.mic_capture_allowed() {
                        if let Some(mut c) = capture.take() {
                            c.stop();
                        }
                        pending_i16.clear();
                        utt_pre_agc.clear();
                        backchannel_gate.reset();
                        active_duck = None;
                        early_probe.reset();
                        let _ = tracker.stop_utterance();
                        sleep_interruptible(
                            &core,
                            bound_device_gen,
                            &wake,
                            Duration::from_millis(80),
                        );
                        continue;
                    }

                    if capture.is_none() {
                        bound_device_gen = core.device_gen.load(Ordering::Acquire);
                        let target_device = core.preferred_device.read().clone();
                        match (core.source_factory)(target_device.as_deref()) {
                            Ok(src) => {
                                core.mark_health(CapabilityHealth::Active);
                                capture = Some(src);
                            }
                            Err(e) => {
                                core.mark_health(CapabilityHealth::unavailable(format!(
                                    "mic device unavailable: {e}"
                                )));
                                sleep_interruptible(
                                    &core,
                                    bound_device_gen,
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
                                    last_vad = packet.map(|us| {
                                        timing::frame_end(
                                            us,
                                            pending_i16.len() - idx - chunk_sz,
                                            ASR_SAMPLE_RATE,
                                        )
                                    });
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
                                    active_duck = None;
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
                                        if active_duck.is_none() {
                                            active_duck = core.acquire_duck_lease();
                                        }
                                    }
                                    BackchannelDecision::FinishBackchannelReleaseDuck => {
                                        active_duck = None;
                                        suppressed_backchannel_end = true;
                                    }
                                    BackchannelDecision::ReleaseDuck
                                    | BackchannelDecision::EscalateBargeIn => {
                                        active_duck = None;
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
                                                active_duck = None;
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
                                            active_duck = None;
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
                                                        .finish_on_utterance_end(
                                                            &core.tuning.backchannel,
                                                        );
                                                    active_duck = None;
                                                    let suppress = suppressed_backchannel_end
                                                        || bc_end
                                                            == BackchannelDecision::FinishBackchannelReleaseDuck;
                                                    vp_barge.reset();
                                                    sustained_barge.reset();
                                                    barge_triggered_for_utt = false;
                                                    early_probe.reset();
                                                    if reason != EndpointReason::TurnInvalid
                                                        && !suppress
                                                    {
                                                        let reused = prepared.filter(|_| {
                                                            done_audio.len() == probe_len
                                                        });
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
                                                if let Ok(Some(partial)) = core.run_dual_asr_span(
                                                    &samples,
                                                    Some(&audio),
                                                    &lang,
                                                    None,
                                                ) {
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
                                                        .finish_on_utterance_end(
                                                            &core.tuning.backchannel,
                                                        );
                                                    active_duck = None;
                                                    let suppress = suppressed_backchannel_end
                                                        || bc_end
                                                            == BackchannelDecision::FinishBackchannelReleaseDuck;
                                                    vp_barge.reset();
                                                    sustained_barge.reset();
                                                    barge_triggered_for_utt = false;
                                                    early_probe.reset();
                                                    if reason != EndpointReason::TurnInvalid
                                                        && !suppress
                                                    {
                                                        let reused = cached_turn
                                                            .and_then(|c| c.for_audio(&done_audio));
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
                                        }
                                        TurnTrackerEvent::SpeechEnded { reason, audio, .. } => {
                                            let pre = std::mem::take(&mut utt_pre_agc);
                                            let bc_end = backchannel_gate
                                                .finish_on_utterance_end(&core.tuning.backchannel);
                                            active_duck = None;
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
                                                    VoiceTiming::at_endpoint(
                                                        packet,
                                                        last_vad,
                                                        None,
                                                    ),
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
                            sleep_interruptible(
                                &core,
                                bound_device_gen,
                                &wake,
                                Duration::from_millis(15),
                            );
                        }
                        Err(e) => {
                            tracing::debug!("mic capture read ended: {e}");
                            backchannel_gate.reset();
                            active_duck = None;
                            if let Some(mut old) = capture.take() {
                                old.stop();
                            }
                            sleep_interruptible(
                                &core,
                                bound_device_gen,
                                &wake,
                                Duration::from_millis(250),
                            );
                        }
                    }
                }

                if let Some(mut c) = capture.take() {
                    c.stop();
                }
                drop(active_duck);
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
        self.core.shutdown_post_turn_worker();
        self.core.world.clear_sense_slot(SenseSlotId::VoiceProsody);
        self.core.world.clear_sense_slot(SenseSlotId::AsrUnsure);
        self.core.world.clear_sense_slot(SenseSlotId::MicVoiceTrend);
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
