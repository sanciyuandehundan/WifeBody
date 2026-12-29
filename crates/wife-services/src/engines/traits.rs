//! Layer 0 (`engines/traits`): Pure capability traits, shared Layer-0 data carriers,
//! and single-source `ServicesSpec` loaded from `resources/runtime_spec.toml`.
//!
//! Strictly acyclic leaf module: ZERO imports of `drivers/`, `senses/`, `outputs/`,
//! `mind_loop/`, or `bootstrap`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use wife_mind::brain::TurnRequest;

pub const SERVICES_SPEC_TOML: &str = include_str!("../../../../resources/runtime_spec.toml");

/// Standard 16 kHz mono speech pipeline sample rate.
pub const ASR_SAMPLE_RATE: usize = 16_000;

/// Explicit runtime availability state for every plug-and-play sense, engine, and output socket.
/// Eliminates silent `None` / `Ok(vec![])` / `{"accepted": true}` downgrades across the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", content = "reason", rename_all = "snake_case")]
pub enum CapabilityHealth {
    Active,
    DisabledByUser,
    Unavailable(String),
}

impl CapabilityHealth {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable(_))
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self::Unavailable(reason.into())
    }
}

/// Terminal audio playback delivery outcome shared between WaveOut driver, mobile relay, and voice output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Delivery {
    Played,
    Forwarded,
    Skipped,
    /// Queued for playback, but opening the output endpoint or writing PCM failed.
    Failed,
}

/// Spatial trajectory metadata attached to an audio chunk for binaural or mobile rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialTrack {
    pub frames: usize,
    pub tail_frames: usize,
    pub move_seconds: f64,
    pub positions: Vec<Vec<f64>>,
    #[serde(default)]
    pub arrive_seconds: Option<f64>,
}

/// Interleaved PCM16 audio packet carried across engines, drivers, and output sinks.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub pcm: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u16,
    pub spatial: Option<SpatialTrack>,
    pub scene: Option<Value>,
}

pub use crate::engines::rgb_frame::{PointI32, RgbFrame, ScreenRect};

/// Microphone paralinguistic event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalEventKind {
    Laugh,
    Chuckle,
    Sigh,
    LongSigh,
    Cough,
    Sneeze,
    Sob,
    Sniff,
    ThroatClear,
    Yawn,
    Gasp,
}

impl VocalEventKind {
    pub const ALL: [Self; 11] = [
        Self::Laugh,
        Self::Chuckle,
        Self::Sigh,
        Self::LongSigh,
        Self::Cough,
        Self::Sneeze,
        Self::Sob,
        Self::Sniff,
        Self::ThroatClear,
        Self::Yawn,
        Self::Gasp,
    ];

    pub const fn as_id(self) -> &'static str {
        match self {
            Self::Laugh => "laugh",
            Self::Chuckle => "chuckle",
            Self::Sigh => "sigh",
            Self::LongSigh => "long_sigh",
            Self::Cough => "cough",
            Self::Sneeze => "sneeze",
            Self::Sob => "sob",
            Self::Sniff => "sniff",
            Self::ThroatClear => "throat_clear",
            Self::Yawn => "yawn",
            Self::Gasp => "gasp",
        }
    }
}

/// Ambient / background sound classification produced by acoustic taggers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmbientKind {
    Quiet,
    Rain,
    Wind,
    Typing,
    Music,
    Sigh,
    Laugh,
    Cough,
    Sneeze,
    Cry,
    Yawn,
    BreathHeavy,
    RoomMotion,
    SystemSound,
    Noise,
}

impl AmbientKind {
    pub fn as_str(&self) -> String {
        let her = wife_i18n::global().her();
        let key = match self {
            Self::Quiet => wife_i18n::PromptKey::AsrCueLQuiet,
            Self::Rain => wife_i18n::PromptKey::AsrCueLRain,
            Self::Wind => wife_i18n::PromptKey::AsrCueLWind,
            Self::Typing => wife_i18n::PromptKey::AsrCueLTyping,
            Self::Music => wife_i18n::PromptKey::AsrCueLMusic,
            Self::Sigh => wife_i18n::PromptKey::AsrCueLSigh,
            Self::Laugh => wife_i18n::PromptKey::AsrCueLLaugh,
            Self::Cough => wife_i18n::PromptKey::AsrCueLCough,
            Self::Sneeze => wife_i18n::PromptKey::AsrCueLSneeze,
            Self::Cry => wife_i18n::PromptKey::AsrCueLCry,
            Self::Yawn => wife_i18n::PromptKey::AsrCueLYawn,
            Self::BreathHeavy => wife_i18n::PromptKey::AsrCueLBreathHeavy,
            Self::RoomMotion => wife_i18n::PromptKey::AsrCueLRoomMotion,
            Self::SystemSound => wife_i18n::PromptKey::AsrCueLSystemSound,
            Self::Noise => wife_i18n::PromptKey::AsrCueLNoise,
        };
        her.text(key).into_string()
    }

    pub fn is_paralinguistic(&self) -> bool {
        matches!(
            self,
            Self::Sigh
                | Self::Laugh
                | Self::Cough
                | Self::Sneeze
                | Self::Cry
                | Self::Yawn
                | Self::BreathHeavy
                | Self::RoomMotion
        )
    }

    pub fn intuition_phrase(&self) -> String {
        let her = wife_i18n::global().her();
        match self {
            Self::Rain => her.text(wife_i18n::PromptKey::AsrCuePRain).into_string(),
            Self::Wind => her.text(wife_i18n::PromptKey::AsrCuePWind).into_string(),
            Self::Typing => her.text(wife_i18n::PromptKey::AsrCuePTyping).into_string(),
            Self::Music => her.text(wife_i18n::PromptKey::AsrCuePMusic).into_string(),
            Self::Sigh => her.text(wife_i18n::PromptKey::AsrCuePSigh).into_string(),
            Self::Laugh => her.text(wife_i18n::PromptKey::AsrCuePLaugh).into_string(),
            Self::Cough => her.text(wife_i18n::PromptKey::AsrCuePCough).into_string(),
            Self::Sneeze => her.text(wife_i18n::PromptKey::AsrCuePSneeze).into_string(),
            Self::Cry => her.text(wife_i18n::PromptKey::AsrCuePCry).into_string(),
            Self::Yawn => her.text(wife_i18n::PromptKey::AsrCuePYawn).into_string(),
            Self::BreathHeavy => her.text(wife_i18n::PromptKey::AsrCuePBreathHeavy).into_string(),
            Self::RoomMotion => her.text(wife_i18n::PromptKey::AsrCuePRoomMotion).into_string(),
            Self::SystemSound => her.text(wife_i18n::PromptKey::AsrCuePSystemSound).into_string(),
            Self::Quiet | Self::Noise => String::new(),
        }
    }

    pub fn event_description(&self) -> String {
        let phrase = self.intuition_phrase();
        if phrase.is_empty() {
            String::new()
        } else if self.is_paralinguistic() {
            wife_i18n::global()
                .her()
                .fmt_asr_cue_heard(&phrase)
                .into_string()
        } else {
            phrase
        }
    }
}

/// Pure PCM helper: converts interleaved stereo `f32` frames (`[-1.0, 1.0]`) to little-endian PCM16 bytes.
pub fn stereo_f32_block_to_pcm16(frames: &[[f32; 2]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(frames.len() * 4);
    for &[l, r] in frames {
        let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    out
}

/// Pure PCM helper: scales little-endian PCM16 samples in place by `gain`.
pub fn scale_pcm16_le(pcm: &[u8], gain: f32) -> Vec<u8> {
    let g = gain.clamp(0.0, 4.0);
    let mut out = pcm.to_vec();
    for chunk in out.chunks_exact_mut(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 * g;
        let clamped = s.clamp(i16::MIN as f32, i16::MAX as f32).round() as i16;
        chunk.copy_from_slice(&clamped.to_le_bytes());
    }
    out
}

/// Pure image helper: checks if encoded image bytes decode to a physically dark frame
/// (mean luma <= `ServicesSpec::global().camera.dark_luma_threshold`).
pub fn is_dark_image_bytes(bytes: &[u8]) -> bool {
    let Ok(img) = image::load_from_memory(bytes) else {
        return false;
    };
    let rgb = img.to_rgb8();
    let pixels = rgb.as_raw();
    if pixels.len() < 3 {
        return true;
    }
    let step = (pixels.len() / 3 / 1024).max(1);
    let mut sum = 0.0f64;
    let mut count = 0u64;
    let mut idx = 0usize;
    while idx + 2 < pixels.len() {
        let r = pixels[idx] as f64;
        let g = pixels[idx + 1] as f64;
        let b = pixels[idx + 2] as f64;
        sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        count += 1;
        idx += step * 3;
    }
    if count == 0 {
        return true;
    }
    (sum / count as f64) <= ServicesSpec::global().camera.dark_luma_threshold
}

/// Pure base64 encoder (RFC 4648 standard alphabet) usable across all layers without cycles.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Deterministic control-character and structural delimiter escaping for external sensor
/// fields. Zero regexes and zero natural-language word filtering.
pub fn sanitize_external_data_field(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch as u32 {
            0x3C => escaped.push('('),
            0x3E => escaped.push(')'),
            0x3010 => escaped.push('['),
            0x3011 => escaped.push(']'),
            0x3014 => escaped.push('('),
            0x3015 => escaped.push(')'),
            0x0D | 0x0A | 0x09 => escaped.push(' '),
            _ if ch.is_control() => escaped.push(' '),
            _ => escaped.push(ch),
        }
    }
    escaped.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whitespace-flattening pass-through for sensor output (zero regex filtering).
pub fn sanitize_sensor_output(raw: &str) -> Option<String> {
    let trimmed = wife_mind::saying::clean_model_text(raw);
    if trimmed.is_empty() {
        return None;
    }
    let flattened = trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if flattened.is_empty() {
        None
    } else {
        Some(flattened)
    }
}

/// Pure character-level repetition-loop guard for degenerate sensor decoder outputs.
pub fn has_char_repeat_loop(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 8 {
        return false;
    }
    let mut run = 1usize;
    for w in chars.windows(2) {
        if w[0] == w[1] {
            run += 1;
            if run >= 8 {
                return true;
            }
        } else {
            run = 1;
        }
    }
    for pat_len in 2..=6 {
        if chars.len() < pat_len * 4 {
            continue;
        }
        let mut i = 0usize;
        while i + pat_len * 4 <= chars.len() {
            let pat = &chars[i..i + pat_len];
            let mut reps = 1usize;
            while i + (reps + 1) * pat_len <= chars.len()
                && &chars[i + reps * pat_len..i + (reps + 1) * pat_len] == pat
            {
                reps += 1;
            }
            if reps >= 4 {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Scope mask for microphone non-speech event classification (replaces adjacent positional bools).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MicEventScope {
    pub human: bool,
    pub ambient: bool,
}

impl MicEventScope {
    pub const BOTH: Self = Self {
        human: true,
        ambient: true,
    };
    pub const HUMAN_ONLY: Self = Self {
        human: true,
        ambient: false,
    };
    pub const AMBIENT_ONLY: Self = Self {
        human: false,
        ambient: true,
    };
}

/// Canonical audio channel origin for ambient classification (replaces adjacent positional bools).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioSourceChannel {
    Microphone,
    SystemLoopback,
}

// ---------------------------------------------------------------------------
// Layer 0 Capability Traits (Zero business/sense/orchestration logic)
// ---------------------------------------------------------------------------

/// Core text LLM generation capability (`WifeBrainKernel` / `CloudBrainClient`).
pub trait TextLlm: Send + Sync {
    fn stream_generate(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<()>;

    fn generate_text(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String>;
}

/// Lightweight text condensation capability (e.g., rolling PC audio semantic gist) and
/// schema-constrained structured text analysis for cross-timespan semantic checkpoints.
pub trait TextCondenser: Send + Sync {
    fn condense(
        &self,
        existing_gist: &str,
        new_lines: &[String],
        char_budget: usize,
        cancel: &AtomicBool,
    ) -> Result<String>;

    /// Schema-constrained JSON analysis via native JSON Schema FSM; defaults to `condense` for
    /// lightweight mocks while native and cloud brains enforce `schema` directly.
    fn analyze_json_with_schema(
        &self,
        prompt: &str,
        _schema: serde_json::Value,
        cancel: &AtomicBool,
    ) -> Result<String> {
        self.condense(prompt, &[], ServicesSpec::global().spatiotemporal.max_condenser_chars, cancel)
    }
}

/// Structured acoustic/audio understanding capability (`E4bAudioFrontend`).
pub trait AudioUnderstander: Send + Sync {
    fn understand_audio_pcm16k(&self, samples: &[f32], prompt: &str) -> Result<String>;

    /// Schema-constrained audio understanding via native JSON Schema FSM; defaults to
    /// `understand_audio_pcm16k` for lightweight mocks while `E4bAudioFrontend` enforces
    /// the caller's custom JSON schema under `AudioAdapter::Base`.
    fn understand_audio_pcm16k_with_schema(
        &self,
        samples: &[f32],
        prompt: &str,
        _schema: serde_json::Value,
    ) -> Result<String> {
        self.understand_audio_pcm16k(samples, prompt)
    }
}

/// Multi-label acoustic event tagging capability (`CedAudioTagger`).
pub trait AudioTagger: Send + Sync {
    fn tag_pcm16k(&self, samples: &[f32]) -> Result<Vec<(String, f32)>>;
}

/// Speech-to-text transcription capability (`SenseVoiceOrt` / `Qwen3AsrOnnx`).
pub trait AsrEngine: Send + Sync {
    fn transcribe_pcm16k(&self, samples: &[f32]) -> Result<String>;
}

/// Voice activity detection capability (`FireRedVadOrt`).
pub trait VadEngine: Send + Sync {
    fn speech_probability(&mut self, frame_512: &[f32]) -> Result<f32>;
    fn reset_state(&mut self);

    /// Spawn a fresh, isolated VAD instance sharing immutable model weights/sessions with
    /// independent sliding audio context (used for concurrent per-stream mobile uplinks).
    fn spawn_isolated(&self) -> Option<Box<dyn VadEngine>> {
        None
    }
}

/// Turn-taking endpoint detection capability (`TurnSenseOrt`).
pub trait TurnEndpointEngine: Send + Sync {
    fn completion_probability(&self, samples_16k: &[f32]) -> Result<f32>;
}

/// Semantic text-based end-of-turn confirmation capability (`LiveKitTurnOrt`).
pub trait SemanticTurnEngine: Send + Sync {
    fn semantic_completion_probability(&self, text: &str, lang: &str) -> Result<(f32, bool)>;
}

/// Canonical 9-class vocal emotion recognition output (`Emotion2VecOrt`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VocalEmotionScore {
    pub label: &'static str,
    pub confidence: f32,
    pub scores: [f32; 9],
}

/// Speech emotion recognition capability (`Emotion2VecOrt`).
pub trait SpeechEmotionRecognizer: Send + Sync {
    fn recognize_emotion_pcm16k(&self, samples_16k: &[f32]) -> Result<VocalEmotionScore>;
}

/// Speaker voiceprint embedding capability (`CamPlusPlusOrt`).
pub trait SpeakerEmbedder: Send + Sync {
    fn embed_speaker(&self, samples_16k: &[f32]) -> Result<Vec<f32>>;
}

/// Dry speech synthesis capability (`Zonos3Runtime` / `TTSClient`).
pub trait SpeechTts: Send + Sync {
    fn synthesize_dry(
        &self,
        text: &str,
        ref_audio_path: &str,
        cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(AudioChunk) -> Result<()>,
    ) -> Result<()>;
}

/// Unified text / image / audio multimodal embedding capability (`EmbeddingCache`, `Siglip2ImageEmbedder`).
pub trait MultimodalEmbedder: Send + Sync {
    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_image_rgb(&self, frame: &RgbFrame) -> Result<Vec<f32>>;
}

/// Zero-copy RGB image semantic description capability (`WifeBrainKernel` ViT + M-RoPE).
pub trait ImageSemantic: Send + Sync {
    fn describe_rgb(&self, frame: &Arc<RgbFrame>, prompt: &str) -> Result<String>;

    /// Schema-constrained RGB image semantic description; defaults to `describe_rgb` for
    /// lightweight mocks while native kernels enforce the exact JSON Schema FSM.
    fn describe_rgb_with_schema(
        &self,
        frame: &Arc<RgbFrame>,
        prompt: &str,
        _schema: serde_json::Value,
    ) -> Result<String> {
        self.describe_rgb(frame, prompt)
    }
}

/// OCR line extraction capability (`NativeOcrEngine`).
pub trait OcrEngine: Send + Sync {
    fn recognize_rgb(&self, frame: &RgbFrame) -> Result<Vec<String>>;
}

// ---------------------------------------------------------------------------
// Single-Source `ServicesSpec` parsed from `resources/runtime_spec.toml`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ScreenSenseSpec {
    pub glance_cooldown_secs: f64,
    pub vlm_budget_chars: usize,
    pub ocr_max_lines: usize,
    pub diff_min_change_ratio: f64,
    pub dark_luma_threshold: f64,
}

#[derive(Debug, Clone)]
pub struct CameraSenseSpec {
    pub dark_luma_threshold: f64,
    pub micro_expr_cooldown_secs: f64,
    pub micro_expr_min_confidence: f64,
    pub person_behind_cooldown_secs: f64,
}

#[derive(Debug, Clone)]
pub struct MicVoiceSenseSpec {
    pub speaker_threshold_default: f32,
    pub speaker_threshold_min: f32,
    pub speaker_threshold_max: f32,
    pub auto_vp_collect_cooldown_secs: f64,
    pub max_auto_voiceprints: usize,
    pub min_voiced_secs: f32,
    pub vad_chunk_samples: usize,
    pub barge_in_fade_out_ms: u32,
}

#[derive(Debug, Clone)]
pub struct PcAudioSenseSpec {
    pub gist_window_secs: f64,
    pub gist_char_budget: usize,
    pub gist_max_lines: usize,
    pub ced_gate_min_prob: f32,
    pub loopback_flush_secs: f64,
}

#[derive(Debug, Clone)]
pub struct AmbientSenseSpec {
    pub vocal_window_secs: f64,
    pub breathing_window_secs: f64,
    pub third_person_hold_secs: f64,
    pub diarizer_cluster_threshold: f32,
    pub max_roommate_clusters: usize,
    pub narration_max_sim: f32,
    pub ema_alpha: f32,
    pub min_duration_secs: f32,
}

#[derive(Debug, Clone)]
pub struct DesktopOsSenseSpec {
    pub fg_window_dwell_secs: f64,
    pub micro_poll_interval_ms: u64,
    pub salience_cooldown_secs: f64,
    pub away_idle_secs: f64,
    pub gpu_sample_interval_secs: f64,
}

#[derive(Debug, Clone)]
pub struct MobileSenseSpec {
    pub head_pose_max_age_ms: u64,
    pub telemetry_stale_secs: f64,
    pub geofence_hysteresis_m: f64,
}

#[derive(Debug, Clone)]
pub struct GameWorldSenseSpec {
    pub delta_token_budget: usize,
    pub delta_char_budget: usize,
    pub min_emit_interval_secs: f64,
}

#[derive(Debug, Clone)]
pub struct SubconsciousSpec {
    pub proust_flash_threshold: f32,
    pub novelty_attention_threshold: f32,
    pub third_person_privacy_hold_secs: f64,
    pub emotion_push_interval_ms: u64,
    pub habituation_arousal_floor: f64,
}

#[derive(Debug, Clone)]
pub struct MindLoopSpec {
    pub post_turn_max_concurrency: usize,
    pub live_frame_max_age_secs: f64,
    pub final_voice_capacity: usize,
    pub post_turn_queue_cap: usize,
    pub proactive_tick_secs: f64,
    pub reflection_check_secs: f64,
    pub consolidation_check_secs: f64,
    pub archive_idle_secs: f64,
}

#[derive(Debug, Clone)]
pub struct SpatiotemporalSpec {
    pub checkpoint_interval_secs: f64,
    pub max_semantic_anchors: usize,
    pub max_comparison_anchors: usize,
    pub max_anchor_chars: usize,
    pub max_condenser_chars: usize,
    pub semantic_stagnation_min_secs: f64,
    pub semantic_max_anchor_age_secs: f64,
    pub semantic_min_salience: f32,
    pub semantic_cooldown_secs: f64,
    pub lighting_window_secs: f64,
    pub lighting_max_samples: usize,
    pub lighting_bright_baseline_min: f64,
    pub lighting_dim_luma_max: f64,
    pub lighting_min_luma_drop: f64,
    pub lighting_dim_persist_secs: f64,
    pub lighting_recover_luma_min: f64,
    pub lighting_light_on_jump: f64,
    pub lighting_cooldown_secs: f64,
    pub posture_sedentary_min_secs: f64,
    pub posture_standup_centroid_shift: f32,
    pub posture_standup_structural_diff: f32,
    pub posture_break_reset_secs: f64,
    pub posture_absence_reset_secs: f64,
    pub posture_reset_min_samples: usize,
    pub posture_cooldown_secs: f64,
    pub screen_stagnation_min_secs: f64,
    pub screen_cooldown_secs: f64,
    pub desktop_dwell_min_secs: f64,
    pub desktop_cooldown_secs: f64,
    pub pc_audio_loop_min_secs: f64,
    pub pc_audio_silence_min_secs: f64,
    pub pc_audio_cooldown_secs: f64,
    pub ambient_persist_min_secs: f64,
    pub ambient_vocal_window_secs: f64,
    pub ambient_vocal_min_count: usize,
    pub ambient_cooldown_secs: f64,
    pub mic_fatigue_window_secs: f64,
    pub mic_fatigue_min_count: usize,
    pub mic_fatigue_min_span_secs: f64,
    pub mic_cooldown_secs: f64,
    pub mobile_dark_room_min_secs: f64,
    pub mobile_hr_drift_min_secs: f64,
    pub mobile_posture_min_secs: f64,
    pub mobile_cooldown_secs: f64,
    pub game_stuck_min_secs: f64,
    pub game_marathon_min_secs: f64,
    pub game_cooldown_secs: f64,
    pub user_active_fresh_secs: f64,
    pub screen_active_stale_secs: f64,
    pub pc_audio_active_stale_secs: f64,
    pub ambient_active_stale_secs: f64,
    pub game_active_stale_secs: f64,
    pub observation_ttl_secs: f64,
    pub salience_ambient_darkening: f32,
    pub salience_ambient_darkening_drop_scale: f64,
    pub salience_ambient_darkening_drop_max: f64,
    pub care_ambient_darkening: f32,
    pub salience_posture_base: f32,
    pub salience_posture_slope: f32,
    pub salience_posture_max: f32,
    pub care_posture: f32,
    pub care_semantic_change: f32,
    pub care_semantic_persistence: f32,
    pub salience_screen_stagnation: f32,
    pub care_screen_stagnation: f32,
    pub salience_desktop_dwell: f32,
    pub care_desktop_dwell: f32,
    pub salience_pc_audio_silence: f32,
    pub care_pc_audio_silence: f32,
    pub salience_pc_audio_loop: f32,
    pub care_pc_audio_loop: f32,
    pub salience_ambient_persistence: f32,
    pub care_ambient_persistence: f32,
    pub salience_ambient_vocal_fatigue: f32,
    pub care_ambient_vocal_fatigue: f32,
    pub salience_voice_fatigue: f32,
    pub care_voice_fatigue: f32,
    pub salience_mobile_dark_room: f32,
    pub care_mobile_dark_room: f32,
    pub salience_mobile_hr_drift: f32,
    pub care_mobile_hr_drift: f32,
    pub salience_mobile_posture: f32,
    pub care_mobile_posture: f32,
    pub salience_game_stuck: f32,
    pub care_game_stuck: f32,
    pub salience_game_marathon: f32,
    pub care_game_marathon: f32,
}

#[derive(Debug, Clone)]
pub struct ExternalAttentionSpec {
    pub max_foreground_slots: usize,
    pub max_spatiotemporal_focus: usize,
    pub min_foreground_salience: f32,
    pub proactive_wake_threshold: f32,
    pub proactive_cooldown_secs: f64,
    pub recency_half_life_secs: f64,
    pub weight_recency: f32,
    pub weight_novelty_persistence: f32,
    pub weight_semantic_sim: f32,
    pub weight_intuition_delta: f32,
    pub weight_care_priority: f32,
    pub live_emotion_intuition_scale: f32,
    pub fresh_novelty_window_secs: f64,
    pub fresh_novelty_score: f32,
    pub stale_novelty_scale: f32,
    pub stale_novelty_cap: f32,
    pub domain_care_boost_scale: f32,
    pub st_recency_half_life_mult: f64,
    pub st_recency_half_life_min_secs: f64,
    pub st_query_sim_floor: f32,
    pub st_care_intuition_scale: f32,
    pub affective_micro_expr: f32,
    pub affective_vocal_urgent: f32,
    pub affective_vocal_general: f32,
    pub affective_hr_spike: f32,
    pub affective_hr_elevated: f32,
    pub affective_audio_loud: f32,
    pub affective_head_micro: f32,
    pub affective_phone_night: f32,
    pub affective_default: f32,
    pub care_hr_spike: f32,
    pub care_hr_elevated: f32,
    pub care_audio_loud: f32,
    pub care_vocal_urgent: f32,
    pub care_vocal_general: f32,
    pub care_micro_expr: f32,
    pub care_head_micro: f32,
    pub care_phone_night: f32,
    pub care_camera_scene: f32,
    pub care_screen_vision: f32,
    pub care_screen_ocr: f32,
    pub care_screen_delta: f32,
    pub care_pc_audio: f32,
    pub care_passive_stopped: f32,
    pub care_ambient_quiet: f32,
    pub care_steps: f32,
    pub care_phone_power: f32,
    pub care_earbud: f32,
    pub care_motion: f32,
    pub care_default: f32,
}

#[derive(Debug, Clone)]
pub struct ServicesSpec {
    pub screen: ScreenSenseSpec,
    pub camera: CameraSenseSpec,
    pub mic_voice: MicVoiceSenseSpec,
    pub pc_audio: PcAudioSenseSpec,
    pub ambient: AmbientSenseSpec,
    pub desktop_os: DesktopOsSenseSpec,
    pub mobile: MobileSenseSpec,
    pub game_world: GameWorldSenseSpec,
    pub subconscious: SubconsciousSpec,
    pub mind_loop: MindLoopSpec,
    pub spatiotemporal: SpatiotemporalSpec,
    pub external_attention: ExternalAttentionSpec,
}

fn parse_flat_toml(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut section = String::new();
    for raw_line in raw.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            if !key.is_empty() {
                let full_key = if section.is_empty() {
                    key.to_string()
                } else {
                    format!("{section}.{key}")
                };
                map.insert(full_key, val.to_string());
            }
        }
    }
    map
}

fn get_usize(m: &HashMap<String, String>, key: &str, default: usize) -> usize {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn get_u32(m: &HashMap<String, String>, key: &str, default: u32) -> u32 {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn get_u64(m: &HashMap<String, String>, key: &str, default: u64) -> u64 {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn get_f32(m: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    m.get(key)
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn get_f64(m: &HashMap<String, String>, key: &str, default: f64) -> f64 {
    m.get(key)
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

impl ServicesSpec {
    pub fn parse_toml(raw: &str) -> Self {
        let m = parse_flat_toml(raw);
        Self {
            screen: ScreenSenseSpec {
                glance_cooldown_secs: get_f64(&m, "senses_screen.glance_cooldown_secs", 30.0),
                vlm_budget_chars: get_usize(&m, "senses_screen.vlm_budget_chars", 600),
                ocr_max_lines: get_usize(&m, "senses_screen.ocr_max_lines", 48),
                diff_min_change_ratio: get_f64(&m, "senses_screen.diff_min_change_ratio", 0.06),
                dark_luma_threshold: get_f64(&m, "senses_screen.dark_luma_threshold", 14.0),
            },
            camera: CameraSenseSpec {
                dark_luma_threshold: get_f64(&m, "senses_camera.dark_luma_threshold", 14.0),
                micro_expr_cooldown_secs: get_f64(&m, "senses_camera.micro_expr_cooldown_secs", 12.0),
                micro_expr_min_confidence: get_f64(
                    &m,
                    "senses_camera.micro_expr_min_confidence",
                    0.55,
                ),
                person_behind_cooldown_secs: get_f64(
                    &m,
                    "senses_camera.person_behind_cooldown_secs",
                    45.0,
                ),
            },
            mic_voice: MicVoiceSenseSpec {
                speaker_threshold_default: get_f32(
                    &m,
                    "senses_mic_voice.speaker_threshold_default",
                    0.60,
                ),
                speaker_threshold_min: get_f32(&m, "senses_mic_voice.speaker_threshold_min", 0.45),
                speaker_threshold_max: get_f32(&m, "senses_mic_voice.speaker_threshold_max", 0.80),
                auto_vp_collect_cooldown_secs: get_f64(
                    &m,
                    "senses_mic_voice.auto_vp_collect_cooldown_secs",
                    120.0,
                ),
                max_auto_voiceprints: get_usize(&m, "senses_mic_voice.max_auto_voiceprints", 12),
                min_voiced_secs: get_f32(&m, "senses_mic_voice.min_voiced_secs", 0.8),
                vad_chunk_samples: get_usize(&m, "senses_mic_voice.vad_chunk_samples", 512),
                barge_in_fade_out_ms: get_u32(&m, "senses_mic_voice.barge_in_fade_out_ms", 12),
            },
            pc_audio: PcAudioSenseSpec {
                gist_window_secs: get_f64(&m, "senses_pc_audio.gist_window_secs", 24.0),
                gist_char_budget: get_usize(&m, "senses_pc_audio.gist_char_budget", 420),
                gist_max_lines: get_usize(&m, "senses_pc_audio.gist_max_lines", 8),
                ced_gate_min_prob: get_f32(&m, "senses_pc_audio.ced_gate_min_prob", 0.25),
                loopback_flush_secs: get_f64(&m, "senses_pc_audio.loopback_flush_secs", 4.0),
            },
            ambient: AmbientSenseSpec {
                vocal_window_secs: get_f64(&m, "senses_ambient.vocal_window_secs", 18.0),
                breathing_window_secs: get_f64(&m, "senses_ambient.breathing_window_secs", 8.0),
                third_person_hold_secs: get_f64(&m, "senses_ambient.third_person_hold_secs", 60.0),
                diarizer_cluster_threshold: get_f32(
                    &m,
                    "senses_ambient.diarizer_cluster_threshold",
                    0.62,
                ),
                max_roommate_clusters: get_usize(&m, "senses_ambient.max_roommate_clusters", 6),
                narration_max_sim: get_f32(&m, "senses_ambient.narration_max_sim", 0.42),
                ema_alpha: get_f32(&m, "senses_ambient.ema_alpha", 0.25),
                min_duration_secs: get_f32(&m, "senses_ambient.min_duration_secs", 0.35),
            },
            desktop_os: DesktopOsSenseSpec {
                fg_window_dwell_secs: get_f64(&m, "senses_desktop_os.fg_window_dwell_secs", 1.5),
                micro_poll_interval_ms: get_u64(&m, "senses_desktop_os.micro_poll_interval_ms", 250),
                salience_cooldown_secs: get_f64(&m, "senses_desktop_os.salience_cooldown_secs", 15.0),
                away_idle_secs: get_f64(&m, "senses_desktop_os.away_idle_secs", 180.0),
                gpu_sample_interval_secs: get_f64(
                    &m,
                    "senses_desktop_os.gpu_sample_interval_secs",
                    2.0,
                ),
            },
            mobile: MobileSenseSpec {
                head_pose_max_age_ms: get_u64(&m, "senses_mobile.head_pose_max_age_ms", 350),
                telemetry_stale_secs: get_f64(&m, "senses_mobile.telemetry_stale_secs", 300.0),
                geofence_hysteresis_m: get_f64(&m, "senses_mobile.geofence_hysteresis_m", 40.0),
            },
            game_world: GameWorldSenseSpec {
                delta_token_budget: get_usize(&m, "senses_game_world.delta_token_budget", 256),
                delta_char_budget: get_usize(&m, "senses_game_world.delta_char_budget", 900),
                min_emit_interval_secs: get_f64(
                    &m,
                    "senses_game_world.min_emit_interval_secs",
                    1.0,
                ),
            },
            subconscious: SubconsciousSpec {
                proust_flash_threshold: get_f32(
                    &m,
                    "subconscious.proust_flash_threshold",
                    0.68,
                ),
                novelty_attention_threshold: get_f32(
                    &m,
                    "subconscious.novelty_attention_threshold",
                    0.62,
                ),
                third_person_privacy_hold_secs: get_f64(
                    &m,
                    "subconscious.third_person_privacy_hold_secs",
                    60.0,
                ),
                emotion_push_interval_ms: get_u64(&m, "subconscious.emotion_push_interval_ms", 200),
                habituation_arousal_floor: get_f64(
                    &m,
                    "subconscious.habituation_arousal_floor",
                    0.08,
                ),
            },
            mind_loop: MindLoopSpec {
                live_frame_max_age_secs: get_f64(&m, "mind_loop.live_frame_max_age_secs", 2.0),
                final_voice_capacity: get_usize(&m, "mind_loop.final_voice_capacity", 16),
                post_turn_max_concurrency: get_usize(
                    &m,
                    "mind_loop.post_turn_max_concurrency",
                    2,
                ),
                post_turn_queue_cap: get_usize(&m, "mind_loop.post_turn_queue_cap", 32),
                proactive_tick_secs: get_f64(&m, "mind_loop.proactive_tick_secs", 5.0),
                reflection_check_secs: get_f64(&m, "mind_loop.reflection_check_secs", 60.0),
                consolidation_check_secs: get_f64(&m, "mind_loop.consolidation_check_secs", 300.0),
                archive_idle_secs: get_f64(&m, "mind_loop.archive_idle_secs", 20.0),
            },
            spatiotemporal: SpatiotemporalSpec {
                checkpoint_interval_secs: get_f64(
                    &m,
                    "spatiotemporal.checkpoint_interval_secs",
                    900.0,
                ),
                max_semantic_anchors: get_usize(&m, "spatiotemporal.max_semantic_anchors", 16),
                max_comparison_anchors: get_usize(&m, "spatiotemporal.max_comparison_anchors", 6),
                max_anchor_chars: get_usize(&m, "spatiotemporal.max_anchor_chars", 320),
                max_condenser_chars: get_usize(&m, "spatiotemporal.max_condenser_chars", 420),
                semantic_stagnation_min_secs: get_f64(
                    &m,
                    "spatiotemporal.semantic_stagnation_min_secs",
                    3600.0,
                ),
                semantic_max_anchor_age_secs: get_f64(
                    &m,
                    "spatiotemporal.semantic_max_anchor_age_secs",
                    10800.0,
                ),
                semantic_min_salience: get_f32(&m, "spatiotemporal.semantic_min_salience", 0.65),
                semantic_cooldown_secs: get_f64(
                    &m,
                    "spatiotemporal.semantic_cooldown_secs",
                    7200.0,
                ),
                lighting_window_secs: get_f64(&m, "spatiotemporal.lighting_window_secs", 7200.0),
                lighting_max_samples: get_usize(&m, "spatiotemporal.lighting_max_samples", 256),
                lighting_bright_baseline_min: get_f64(
                    &m,
                    "spatiotemporal.lighting_bright_baseline_min",
                    75.0,
                ),
                lighting_dim_luma_max: get_f64(&m, "spatiotemporal.lighting_dim_luma_max", 55.0),
                lighting_min_luma_drop: get_f64(&m, "spatiotemporal.lighting_min_luma_drop", 30.0),
                lighting_dim_persist_secs: get_f64(
                    &m,
                    "spatiotemporal.lighting_dim_persist_secs",
                    1200.0,
                ),
                lighting_recover_luma_min: get_f64(
                    &m,
                    "spatiotemporal.lighting_recover_luma_min",
                    70.0,
                ),
                lighting_light_on_jump: get_f64(&m, "spatiotemporal.lighting_light_on_jump", 25.0),
                lighting_cooldown_secs: get_f64(&m, "spatiotemporal.lighting_cooldown_secs", 7200.0),
                posture_sedentary_min_secs: get_f64(
                    &m,
                    "spatiotemporal.posture_sedentary_min_secs",
                    3600.0,
                ),
                posture_standup_centroid_shift: get_f32(
                    &m,
                    "spatiotemporal.posture_standup_centroid_shift",
                    0.14,
                ),
                posture_standup_structural_diff: get_f32(
                    &m,
                    "spatiotemporal.posture_standup_structural_diff",
                    0.65,
                ),
                posture_break_reset_secs: get_f64(
                    &m,
                    "spatiotemporal.posture_break_reset_secs",
                    45.0,
                ),
                posture_absence_reset_secs: get_f64(
                    &m,
                    "spatiotemporal.posture_absence_reset_secs",
                    120.0,
                ),
                posture_reset_min_samples: get_usize(
                    &m,
                    "spatiotemporal.posture_reset_min_samples",
                    2,
                ),
                posture_cooldown_secs: get_f64(&m, "spatiotemporal.posture_cooldown_secs", 5400.0),
                screen_stagnation_min_secs: get_f64(
                    &m,
                    "spatiotemporal.screen_stagnation_min_secs",
                    1800.0,
                ),
                screen_cooldown_secs: get_f64(&m, "spatiotemporal.screen_cooldown_secs", 3600.0),
                desktop_dwell_min_secs: get_f64(
                    &m,
                    "spatiotemporal.desktop_dwell_min_secs",
                    5400.0,
                ),
                desktop_cooldown_secs: get_f64(&m, "spatiotemporal.desktop_cooldown_secs", 5400.0),
                pc_audio_loop_min_secs: get_f64(
                    &m,
                    "spatiotemporal.pc_audio_loop_min_secs",
                    2700.0,
                ),
                pc_audio_silence_min_secs: get_f64(
                    &m,
                    "spatiotemporal.pc_audio_silence_min_secs",
                    3600.0,
                ),
                pc_audio_cooldown_secs: get_f64(
                    &m,
                    "spatiotemporal.pc_audio_cooldown_secs",
                    5400.0,
                ),
                ambient_persist_min_secs: get_f64(
                    &m,
                    "spatiotemporal.ambient_persist_min_secs",
                    1800.0,
                ),
                ambient_vocal_window_secs: get_f64(
                    &m,
                    "spatiotemporal.ambient_vocal_window_secs",
                    1800.0,
                ),
                ambient_vocal_min_count: get_usize(
                    &m,
                    "spatiotemporal.ambient_vocal_min_count",
                    3,
                ),
                ambient_cooldown_secs: get_f64(&m, "spatiotemporal.ambient_cooldown_secs", 3600.0),
                mic_fatigue_window_secs: get_f64(
                    &m,
                    "spatiotemporal.mic_fatigue_window_secs",
                    2400.0,
                ),
                mic_fatigue_min_count: get_usize(&m, "spatiotemporal.mic_fatigue_min_count", 3),
                mic_fatigue_min_span_secs: get_f64(
                    &m,
                    "spatiotemporal.mic_fatigue_min_span_secs",
                    900.0,
                ),
                mic_cooldown_secs: get_f64(&m, "spatiotemporal.mic_cooldown_secs", 5400.0),
                mobile_dark_room_min_secs: get_f64(
                    &m,
                    "spatiotemporal.mobile_dark_room_min_secs",
                    1200.0,
                ),
                mobile_hr_drift_min_secs: get_f64(
                    &m,
                    "spatiotemporal.mobile_hr_drift_min_secs",
                    600.0,
                ),
                mobile_posture_min_secs: get_f64(
                    &m,
                    "spatiotemporal.mobile_posture_min_secs",
                    3600.0,
                ),
                mobile_cooldown_secs: get_f64(&m, "spatiotemporal.mobile_cooldown_secs", 5400.0),
                game_stuck_min_secs: get_f64(&m, "spatiotemporal.game_stuck_min_secs", 1800.0),
                game_marathon_min_secs: get_f64(
                    &m,
                    "spatiotemporal.game_marathon_min_secs",
                    5400.0,
                ),
                game_cooldown_secs: get_f64(&m, "spatiotemporal.game_cooldown_secs", 5400.0),
                user_active_fresh_secs: get_f64(&m, "spatiotemporal.user_active_fresh_secs", 300.0),
                screen_active_stale_secs: get_f64(
                    &m,
                    "spatiotemporal.screen_active_stale_secs",
                    120.0,
                ),
                pc_audio_active_stale_secs: get_f64(
                    &m,
                    "spatiotemporal.pc_audio_active_stale_secs",
                    120.0,
                ),
                ambient_active_stale_secs: get_f64(
                    &m,
                    "spatiotemporal.ambient_active_stale_secs",
                    180.0,
                ),
                game_active_stale_secs: get_f64(&m, "spatiotemporal.game_active_stale_secs", 600.0),
                observation_ttl_secs: get_f64(&m, "spatiotemporal.observation_ttl_secs", 1800.0),
                salience_ambient_darkening: get_f32(&m, "spatiotemporal.salience_ambient_darkening", 0.68),
                salience_ambient_darkening_drop_scale: get_f64(
                    &m,
                    "spatiotemporal.salience_ambient_darkening_drop_scale",
                    120.0,
                ),
                salience_ambient_darkening_drop_max: get_f64(
                    &m,
                    "spatiotemporal.salience_ambient_darkening_drop_max",
                    0.25,
                ),
                care_ambient_darkening: get_f32(&m, "spatiotemporal.care_ambient_darkening", 0.78),
                salience_posture_base: get_f32(&m, "spatiotemporal.salience_posture_base", 0.66),
                salience_posture_slope: get_f32(&m, "spatiotemporal.salience_posture_slope", 0.14),
                salience_posture_max: get_f32(&m, "spatiotemporal.salience_posture_max", 0.95),
                care_posture: get_f32(&m, "spatiotemporal.care_posture", 0.80),
                care_semantic_change: get_f32(&m, "spatiotemporal.care_semantic_change", 0.70),
                care_semantic_persistence: get_f32(&m, "spatiotemporal.care_semantic_persistence", 0.82),
                salience_screen_stagnation: get_f32(&m, "spatiotemporal.salience_screen_stagnation", 0.68),
                care_screen_stagnation: get_f32(&m, "spatiotemporal.care_screen_stagnation", 0.65),
                salience_desktop_dwell: get_f32(&m, "spatiotemporal.salience_desktop_dwell", 0.72),
                care_desktop_dwell: get_f32(&m, "spatiotemporal.care_desktop_dwell", 0.76),
                salience_pc_audio_silence: get_f32(&m, "spatiotemporal.salience_pc_audio_silence", 0.62),
                care_pc_audio_silence: get_f32(&m, "spatiotemporal.care_pc_audio_silence", 0.55),
                salience_pc_audio_loop: get_f32(&m, "spatiotemporal.salience_pc_audio_loop", 0.66),
                care_pc_audio_loop: get_f32(&m, "spatiotemporal.care_pc_audio_loop", 0.58),
                salience_ambient_persistence: get_f32(&m, "spatiotemporal.salience_ambient_persistence", 0.64),
                care_ambient_persistence: get_f32(&m, "spatiotemporal.care_ambient_persistence", 0.55),
                salience_ambient_vocal_fatigue: get_f32(&m, "spatiotemporal.salience_ambient_vocal_fatigue", 0.78),
                care_ambient_vocal_fatigue: get_f32(&m, "spatiotemporal.care_ambient_vocal_fatigue", 0.85),
                salience_voice_fatigue: get_f32(&m, "spatiotemporal.salience_voice_fatigue", 0.79),
                care_voice_fatigue: get_f32(&m, "spatiotemporal.care_voice_fatigue", 0.86),
                salience_mobile_dark_room: get_f32(&m, "spatiotemporal.salience_mobile_dark_room", 0.75),
                care_mobile_dark_room: get_f32(&m, "spatiotemporal.care_mobile_dark_room", 0.78),
                salience_mobile_hr_drift: get_f32(&m, "spatiotemporal.salience_mobile_hr_drift", 0.80),
                care_mobile_hr_drift: get_f32(&m, "spatiotemporal.care_mobile_hr_drift", 0.86),
                salience_mobile_posture: get_f32(&m, "spatiotemporal.salience_mobile_posture", 0.72),
                care_mobile_posture: get_f32(&m, "spatiotemporal.care_mobile_posture", 0.75),
                salience_game_stuck: get_f32(&m, "spatiotemporal.salience_game_stuck", 0.68),
                care_game_stuck: get_f32(&m, "spatiotemporal.care_game_stuck", 0.64),
                salience_game_marathon: get_f32(&m, "spatiotemporal.salience_game_marathon", 0.71),
                care_game_marathon: get_f32(&m, "spatiotemporal.care_game_marathon", 0.72),
            },
            external_attention: ExternalAttentionSpec {
                max_foreground_slots: get_usize(
                    &m,
                    "external_attention.max_foreground_slots",
                    8,
                ),
                max_spatiotemporal_focus: get_usize(
                    &m,
                    "external_attention.max_spatiotemporal_focus",
                    3,
                ),
                min_foreground_salience: get_f32(
                    &m,
                    "external_attention.min_foreground_salience",
                    0.25,
                ),
                proactive_wake_threshold: get_f32(
                    &m,
                    "external_attention.proactive_wake_threshold",
                    0.65,
                ),
                proactive_cooldown_secs: get_f64(
                    &m,
                    "external_attention.proactive_cooldown_secs",
                    900.0,
                ),
                recency_half_life_secs: get_f64(
                    &m,
                    "external_attention.recency_half_life_secs",
                    180.0,
                ),
                weight_recency: get_f32(&m, "external_attention.weight_recency", 0.25),
                weight_novelty_persistence: get_f32(
                    &m,
                    "external_attention.weight_novelty_persistence",
                    0.25,
                ),
                weight_semantic_sim: get_f32(&m, "external_attention.weight_semantic_sim", 0.20),
                weight_intuition_delta: get_f32(
                    &m,
                    "external_attention.weight_intuition_delta",
                    0.15,
                ),
                weight_care_priority: get_f32(&m, "external_attention.weight_care_priority", 0.15),
                live_emotion_intuition_scale: get_f32(
                    &m,
                    "external_attention.live_emotion_intuition_scale",
                    0.45,
                ),
                fresh_novelty_window_secs: get_f64(
                    &m,
                    "external_attention.fresh_novelty_window_secs",
                    60.0,
                ),
                fresh_novelty_score: get_f32(&m, "external_attention.fresh_novelty_score", 0.90),
                stale_novelty_scale: get_f32(&m, "external_attention.stale_novelty_scale", 0.15),
                stale_novelty_cap: get_f32(&m, "external_attention.stale_novelty_cap", 0.35),
                domain_care_boost_scale: get_f32(
                    &m,
                    "external_attention.domain_care_boost_scale",
                    0.85,
                ),
                st_recency_half_life_mult: get_f64(
                    &m,
                    "external_attention.st_recency_half_life_mult",
                    3.0,
                ),
                st_recency_half_life_min_secs: get_f64(
                    &m,
                    "external_attention.st_recency_half_life_min_secs",
                    60.0,
                ),
                st_query_sim_floor: get_f32(&m, "external_attention.st_query_sim_floor", 0.30),
                st_care_intuition_scale: get_f32(
                    &m,
                    "external_attention.st_care_intuition_scale",
                    0.65,
                ),
                affective_micro_expr: get_f32(&m, "external_attention.affective_micro_expr", 0.72),
                affective_vocal_urgent: get_f32(
                    &m,
                    "external_attention.affective_vocal_urgent",
                    0.78,
                ),
                affective_vocal_general: get_f32(
                    &m,
                    "external_attention.affective_vocal_general",
                    0.55,
                ),
                affective_hr_spike: get_f32(&m, "external_attention.affective_hr_spike", 0.85),
                affective_hr_elevated: get_f32(
                    &m,
                    "external_attention.affective_hr_elevated",
                    0.58,
                ),
                affective_audio_loud: get_f32(&m, "external_attention.affective_audio_loud", 0.75),
                affective_head_micro: get_f32(&m, "external_attention.affective_head_micro", 0.65),
                affective_phone_night: get_f32(
                    &m,
                    "external_attention.affective_phone_night",
                    0.60,
                ),
                affective_default: get_f32(&m, "external_attention.affective_default", 0.10),
                care_hr_spike: get_f32(&m, "external_attention.care_hr_spike", 0.92),
                care_hr_elevated: get_f32(&m, "external_attention.care_hr_elevated", 0.68),
                care_audio_loud: get_f32(&m, "external_attention.care_audio_loud", 0.84),
                care_vocal_urgent: get_f32(&m, "external_attention.care_vocal_urgent", 0.82),
                care_vocal_general: get_f32(&m, "external_attention.care_vocal_general", 0.60),
                care_micro_expr: get_f32(&m, "external_attention.care_micro_expr", 0.72),
                care_head_micro: get_f32(&m, "external_attention.care_head_micro", 0.70),
                care_phone_night: get_f32(&m, "external_attention.care_phone_night", 0.70),
                care_camera_scene: get_f32(&m, "external_attention.care_camera_scene", 0.48),
                care_screen_vision: get_f32(&m, "external_attention.care_screen_vision", 0.45),
                care_screen_ocr: get_f32(&m, "external_attention.care_screen_ocr", 0.40),
                care_screen_delta: get_f32(&m, "external_attention.care_screen_delta", 0.35),
                care_pc_audio: get_f32(&m, "external_attention.care_pc_audio", 0.35),
                care_passive_stopped: get_f32(&m, "external_attention.care_passive_stopped", 0.08),
                care_ambient_quiet: get_f32(&m, "external_attention.care_ambient_quiet", 0.06),
                care_steps: get_f32(&m, "external_attention.care_steps", 0.12),
                care_phone_power: get_f32(&m, "external_attention.care_phone_power", 0.10),
                care_earbud: get_f32(&m, "external_attention.care_earbud", 0.12),
                care_motion: get_f32(&m, "external_attention.care_motion", 0.15),
                care_default: get_f32(&m, "external_attention.care_default", 0.25),
            },
        }
    }

    pub fn global() -> &'static Self {
        static SPEC: OnceLock<ServicesSpec> = OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(SERVICES_SPEC_TOML))
    }
}

impl Default for ServicesSpec {
    fn default() -> Self {
        Self::parse_toml(SERVICES_SPEC_TOML)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn services_spec_loads_all_sections_from_runtime_spec_toml() {
        let spec = ServicesSpec::global();
        assert!((spec.desktop_os.fg_window_dwell_secs - 1.5).abs() < 1e-9);
        assert_eq!(spec.pc_audio.gist_char_budget, 420);
        assert_eq!(spec.game_world.delta_token_budget, 256);
        assert_eq!(spec.mic_voice.barge_in_fade_out_ms, 12);
        assert_eq!(spec.mind_loop.post_turn_max_concurrency, 2);
    }
}
