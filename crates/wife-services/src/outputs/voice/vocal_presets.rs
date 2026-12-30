//! Layer 2b (`outputs/voice/vocal_presets`): Emotion specs, vocal expression presets,
//! LACI decode overrides, Japanese whisper specs, and `ZonosPresetPlanner` implementing
//! Layer-0 `TtsRequestPlanner` (breaks `tts_client <-> tts_manager` cycle).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use wife_infer::zonos3_tts::{
    Zonos3ControlSpan, Zonos3LaciOptions, Zonos3ShortTextMode, Zonos3SynthRequest,
};

use crate::models::tts_zonos3::{
    ellipsis_onset_spans, tts_emotion_options, TtsOptions, TtsRequestPlanner, ZonosRequestPlanInput,
};

pub const CUE_SCENE_COUNT: usize = 8;
pub const CUE_MIN_CLIPS_PER_SCENE: usize = 10;
pub const CUE_MAX_CLIPS_PER_SCENE: usize = 20;
pub const CUE_MANIFEST_REL_PATH: &str = "cue_pool/cue_manifest.json";
pub const VOICE_VERSIONS_INDEX_FILE: &str = "versions_index.json";

// -- Externalized Tier-2 Vocal Steering Config (`resources/steering/zonos3_controls.json`) --

#[derive(Debug, Clone, Deserialize)]
struct Zonos3ControlsBundleDoc {
    tier2_vocal_controls: Tier2VocalControlsConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoodBlendSpec {
    pub turn_weight: f32,
    pub sustained_weight: f32,
    pub control_clamp: [f32; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct PaceControlSpec {
    #[serde(default)]
    pub speaking_rate_bytes_per_sec: Option<f32>,
    #[serde(default)]
    pub disfluency_disfluent: Option<f32>,
    #[serde(default)]
    pub disfluency_max_ceiling: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BreathyControlSpec {
    pub texture_soft: f32,
    pub delivery_whisper: f32,
    pub loudness_db: f32,
    pub air_shelf_hz: f64,
    pub air_shelf_gain_db: f64,
    pub air_shelf_q: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WhisperTailSpec {
    pub min_chars: usize,
    pub delivery_whisper: f32,
    pub mood_arousal: f32,
    pub control_span_follow: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tier2VocalControlsConfig {
    pub mood_blend: MoodBlendSpec,
    pub moods: BTreeMap<String, BTreeMap<String, f32>>,
    pub sustained_emotion_to_mood: BTreeMap<String, String>,
    pub paces: BTreeMap<String, PaceControlSpec>,
    pub breathy: BreathyControlSpec,
    pub whisper_tail: WhisperTailSpec,
}

pub fn tier2_vocal_controls() -> &'static Tier2VocalControlsConfig {
    static CONFIG: std::sync::OnceLock<Tier2VocalControlsConfig> = std::sync::OnceLock::new();
    CONFIG.get_or_init(|| {
        let doc: Zonos3ControlsBundleDoc = serde_json::from_str(include_str!(
            "../../../../../resources/steering/zonos3_controls.json"
        ))
        .expect("valid resources/steering/zonos3_controls.json with tier2_vocal_controls");
        doc.tier2_vocal_controls
    })
}

/// Returns `(freq_hz, gain_db, q)` for the warm `10-12 kHz` breathy air shelf loaded from `zonos3_controls.json`.
pub fn breathy_air_shelf_params() -> (f64, f64, f64) {
    let b = &tier2_vocal_controls().breathy;
    (b.air_shelf_hz, b.air_shelf_gain_db, b.air_shelf_q)
}

/// Blends `turn_weight * turn_body_mood_axes + sustained_weight * sustained_db_emotion_axes`
/// (`0.75 / 0.25` from `zonos3_controls.json`), returning ZONOS3 steering axes
/// (`mood.valence`, `mood.arousal`, `delivery.pitch`, `expressive.expressive`, `delivery.conversational`, `texture.soft`).
pub fn blend_mood_controls(
    turn_mood: Option<&str>,
    sustained_emotions: &BTreeMap<String, f32>,
    fallback_emotion: &str,
) -> BTreeMap<String, f32> {
    let cfg = tier2_vocal_controls();
    let Some(turn_axes) = turn_mood
        .map(|m| m.trim().to_ascii_lowercase())
        .and_then(|k| cfg.moods.get(&k))
    else {
        return BTreeMap::new();
    };

    let mut sustained_acc: BTreeMap<String, f32> = BTreeMap::new();
    let mut weight_sum = 0.0f32;
    for (emo_key, &raw_level) in sustained_emotions {
        if !raw_level.is_finite() || raw_level <= 0.0 {
            continue;
        }
        let norm = emo_key.trim().to_ascii_lowercase();
        let mood_key = cfg
            .sustained_emotion_to_mood
            .get(&norm)
            .map(String::as_str)
            .unwrap_or(norm.as_str());
        if let Some(axes) = cfg.moods.get(mood_key) {
            for (axis, &val) in axes {
                *sustained_acc.entry(axis.clone()).or_insert(0.0) += val * raw_level;
            }
            weight_sum += raw_level;
        }
    }

    let sustained_axes: Option<BTreeMap<String, f32>> = if weight_sum > 1e-6 {
        for v in sustained_acc.values_mut() {
            *v /= weight_sum;
        }
        Some(sustained_acc)
    } else {
        let fb = fallback_emotion.trim().to_ascii_lowercase();
        let mood_key = cfg
            .sustained_emotion_to_mood
            .get(&fb)
            .map(String::as_str)
            .unwrap_or(fb.as_str());
        cfg.moods.get(mood_key).cloned()
    };

    let [lo, hi] = cfg.mood_blend.control_clamp;
    let w_turn = cfg.mood_blend.turn_weight;
    let w_sust = cfg.mood_blend.sustained_weight;
    let mut out = BTreeMap::new();
    if let Some(sust) = sustained_axes {
        for (axis, &t_val) in turn_axes {
            let s_val = sust.get(axis).copied().unwrap_or(0.0);
            out.insert(axis.clone(), (w_turn * t_val + w_sust * s_val).clamp(lo, hi));
        }
        for (axis, &s_val) in &sust {
            if !out.contains_key(axis) {
                out.insert(axis.clone(), (w_sust * s_val).clamp(lo, hi));
            }
        }
    } else {
        for (axis, &t_val) in turn_axes {
            out.insert(axis.clone(), t_val.clamp(lo, hi));
        }
    }
    out
}

/// Computes the trailing-clause character range `[start_char, end_char)` for `body.whisper_tail == true`
/// strictly from the last punctuation-delimited clause (returns `None` if no clause boundary exists).
pub fn whisper_tail_char_span(text: &str, min_chars: usize) -> Option<(usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n < min_chars.max(2) {
        return None;
    }
    let mut scan_end = n;
    while scan_end > 0
        && (chars[scan_end - 1].is_whitespace()
            || wife_core::text::is_splitter_punct(chars[scan_end - 1]))
    {
        scan_end -= 1;
    }
    for idx in (0..scan_end).rev() {
        let c = chars[idx];
        if wife_core::text::is_clause_punct(c) || wife_core::text::is_hard_sentence_end(c) {
            let mut start = idx + 1;
            while start < n && chars[start].is_whitespace() {
                start += 1;
            }
            let tail_len = n.saturating_sub(start);
            if tail_len >= 2 && tail_len * 3 <= n * 2 && start < n {
                return Some((start, n));
            }
            break;
        }
    }
    None
}

// -- Base 15-D emotion vectors and spatial scene mapping (for existing callers) --

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsEmotionSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub scene: &'static str,
    pub asmr_scene: &'static str,
    pub controls: BTreeMap<String, f32>,
    pub asmr_controls: Option<BTreeMap<String, f32>>,
    pub steer_hold: f32,
}

fn kv(pairs: &[(&str, f32)]) -> BTreeMap<String, f32> {
    pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
}

pub fn emotion_spec(key: &str) -> TtsEmotionSpec {
    let norm = key.trim().to_ascii_lowercase();
    let &(k, label, description) = tts_emotion_options()
        .iter()
        .find(|&&(opt, _, _)| opt == norm)
        .unwrap_or(&tts_emotion_options()[0]);

    let (scene, asmr_scene) = match k {
        "aroused" => ("close_cry_left", "asmr_nsfw_2cm_right"),
        "affectionate" => ("close_cry_left", "asmr_ear_right"),
        "shy" | "worried" => ("everyday_beside_right", "close_cry_left"),
        "languid" => ("everyday_beside_right", "asmr_ear_right"),
        "aggrieved" | "sad" | "scared" => ("close_cry_left", "close_cry_left"),
        _ => ("everyday_beside_right", "asmr_ear_right"),
    };

    let (controls, asmr_controls, steer_hold) = match k {
        "languid" => (
            kv(&[("delivery.whisper", 0.6), ("delivery.tempo", -0.20)]),
            Some(kv(&[
                ("delivery.whisper", 2.0),
                ("emotions.adoring", 1.2),
                ("delivery.tempo", -0.25),
            ])),
            0.80,
        ),
        "happy" => (
            kv(&[("emotions.happy", 1.2)]),
            Some(kv(&[("emotions.happy", 0.9), ("delivery.whisper", 1.4)])),
            0.60,
        ),
        "excited" => (
            kv(&[("emotions.happy", 1.4), ("expressive.expressive", 1.2)]),
            Some(kv(&[
                ("emotions.happy", 1.0),
                ("expressive.expressive", 0.9),
                ("delivery.whisper", 1.2),
            ])),
            0.70,
        ),
        "shy" => (
            kv(&[("emotions.embarrassed", 0.8), ("delivery.whisper", 0.35)]),
            Some(kv(&[
                ("emotions.embarrassed", 1.1),
                ("delivery.whisper", 1.8),
                ("delivery.tempo", -0.20),
            ])),
            0.75,
        ),
        "affectionate" => (
            kv(&[("emotions.adoring", 0.95)]),
            Some(kv(&[("delivery.whisper", 2.0), ("emotions.adoring", 1.4)])),
            0.80,
        ),
        "aroused" => (
            kv(&[
                ("emotions.desirous", 1.6),
                ("emotions.adoring", 1.2),
                ("delivery.whisper", 0.9),
                ("texture.husky", 0.45),
                ("mood.arousal", 0.45),
                ("delivery.tempo", -0.35),
            ]),
            Some(kv(&[
                ("emotions.desirous", 1.8),
                ("emotions.adoring", 1.4),
                ("delivery.whisper", 2.0),
                ("texture.husky", 0.45),
                ("mood.arousal", 0.40),
            ])),
            0.85,
        ),
        "worried" => (
            kv(&[("emotions.sad", 0.65), ("mood.valence", -0.35)]),
            Some(kv(&[
                ("emotions.sad", 0.80),
                ("mood.valence", -0.40),
                ("delivery.whisper", 1.5),
            ])),
            0.75,
        ),
        "aggrieved" => (
            kv(&[
                ("emotions.sad", 1.8),
                ("mood.valence", -0.8),
                ("emotions.happy", -0.60),
                ("delivery.whisper", 0.40),
            ]),
            Some(kv(&[
                ("emotions.sad", 1.9),
                ("mood.valence", -0.85),
                ("emotions.happy", -0.65),
                ("delivery.whisper", 1.6),
                ("delivery.tempo", -0.30),
            ])),
            0.80,
        ),
        "sad" => (
            kv(&[
                ("emotions.sad", 1.4),
                ("mood.valence", -0.65),
                ("emotions.happy", -0.55),
            ]),
            Some(kv(&[
                ("emotions.sad", 1.6),
                ("mood.valence", -0.75),
                ("emotions.happy", -0.60),
                ("delivery.whisper", 1.6),
            ])),
            0.80,
        ),
        "frustrated" => (
            kv(&[("emotions.angry", 0.75), ("mood.valence", -0.55)]),
            None,
            0.75,
        ),
        "scared" => (
            kv(&[("emotions.scared", 1.2), ("emotions.happy", -0.45)]),
            Some(kv(&[
                ("emotions.scared", 1.3),
                ("delivery.whisper", 1.7),
                ("emotions.happy", -0.50),
            ])),
            0.75,
        ),
        "angry" => (
            kv(&[("emotions.angry", 1.4), ("expressive.expressive", 1.5)]),
            None,
            0.80,
        ),
        "determined" => (kv(&[("expressive.expressive", 0.95)]), None, 0.75),
        _ => (BTreeMap::new(), None, 0.75),
    };

    TtsEmotionSpec {
        key: k,
        label,
        description,
        scene,
        asmr_scene,
        controls,
        asmr_controls,
        steer_hold,
    }
}

/// Primary voice still comes from the active character's recordings and presets; secondary emotions blend only along known axes.
pub fn voice_mix(control: &wife_mind::protocol::Control, close: bool) -> serde_json::Value {
    let choose = |key: &str| {
        let spec = emotion_spec(key);
        if close {
            spec.asmr_controls.unwrap_or(spec.controls)
        } else {
            spec.controls
        }
    };
    let lead=control.voice_emotion();
    let mut support=BTreeMap::<String,f64>::new();
    let mut weight=0.0f64;
    let mut peak=0.0f64;
    for (emotion,level) in &control.voice_layers{
        if emotion==lead || !level.is_finite() || *level<=0.0{continue;}
        let params=choose(emotion);
        if params.is_empty(){continue;}
        let strength=level.clamp(0.,1.);
        for (key,v) in params {
            *support.entry(key).or_default()+=strength*f64::from(v);
        }
        weight+=strength;
        peak=peak.max(strength);
    }
    if weight > 0. {
        for v in support.values_mut() {
            *v /= weight;
        }
    }
    serde_json::json!({"primary":choose(lead),"secondary":support,"weight":(peak*0.45).min(0.30)})
}

pub fn all_emotion_specs() -> Vec<TtsEmotionSpec> {
    tts_emotion_options()
        .iter()
        .map(|&(k, _, _)| emotion_spec(k))
        .collect()
}

#[derive(Deserialize)]
pub(crate) struct RawTtsPresetsFile {
    pub(crate) asmr_emotion: RawLabelDesc,
    pub(crate) vocal_presets: BTreeMap<String, RawVocalPresetMeta>,
    pub(crate) cue_scenes: BTreeMap<String, RawCueSceneMeta>,
}
#[derive(Deserialize)]
pub(crate) struct RawLabelDesc {
    pub(crate) label: String,
    pub(crate) description: String,
}
#[derive(Deserialize)]
pub(crate) struct RawVocalPresetMeta {
    pub(crate) label: String,
    pub(crate) sample_cue_ja: String,
}
#[derive(Deserialize)]
pub(crate) struct RawCueSceneMeta {
    pub(crate) label: String,
    pub(crate) prompts_ja: Vec<String>,
}
fn leak_s(s: String) -> &'static str { Box::leak(s.into_boxed_str()) }
pub(crate) fn leak_sv(v: Vec<String>) -> &'static [&'static str] {
    let out: Vec<&'static str> = v.into_iter().map(leak_s).collect();
    Box::leak(out.into_boxed_slice())
}
pub(crate) fn tts_presets_meta() -> &'static RawTtsPresetsFile {
    static DATA: std::sync::OnceLock<RawTtsPresetsFile> = std::sync::OnceLock::new();
    DATA.get_or_init(|| serde_json::from_str(wife_core::embedded_assets::TTS_PRESETS_JSON).expect("valid tts_presets.json"))
}
pub fn asmr_emotion_spec() -> TtsEmotionSpec {
    let m = &tts_presets_meta().asmr_emotion;
    TtsEmotionSpec {
        key: "asmr",
        label: m.label.as_str(),
        description: m.description.as_str(),
        scene: "asmr_ear_right",
        asmr_scene: "asmr_ear_right",
        controls: kv(&[("delivery.whisper", 2.0), ("emotions.adoring", 1.4)]),
        asmr_controls: Some(kv(&[("delivery.whisper", 2.0), ("emotions.adoring", 1.4)])),
        steer_hold: 0.85,
    }
}

// -- Four emotional vocal expression categories (ZONOS3-Mini full_mr + LACI + whisper_ja) --

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmotionalVocalCategory {
    /// Daily emotional nonverbals/short sounds: coquettish hum, light chuckle, shy breath, aggrieved hum, soft gasp, gentle sigh.
    DailyNonverbal,
    /// Crying: natural mid-sentence sobbing/choking (never flat reading, never laughing).
    Crying,
    /// NSFW voice: aroused/panting/low-register vocal delivery.
    NsfwVoice,
    /// NSFW ASMR: 2cm near-ear breath/whisper/soft pant (strictly forbids long-vowel jitter).
    NsfwAsmr,
}

/// Dual-path CFG spec prioritizing `whisper_ja` (`L9.attn` `source_index = 19`, 1024-D activation direction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhisperJaSpec {
    pub enabled: bool,
    pub source_index: u8,
    pub dose: f32,
    pub controls_cfg_scale: f32,
    pub loudness_bucket: Option<u8>,
    pub aroused_blend: bool,
}

impl WhisperJaSpec {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            source_index: 19,
            dose: 0.0,
            controls_cfg_scale: 1.0,
            loudness_bucket: None,
            aroused_blend: false,
        }
    }

    pub const fn near_ear(aroused_blend: bool) -> Self {
        Self {
            enabled: true,
            source_index: 19,
            dose: 1.8,
            controls_cfg_scale: 1.50,
            loudness_bucket: Some(0),
            aroused_blend,
        }
    }
}

/// LACI local-attention constrained decoding config (mutually exclusive with `whisper_ja` dual CFG).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaciDecodeSpec {
    pub enabled: bool,
    pub bin_tokens: u8,
    pub min_stall_frames: u16,
    pub max_retries: u8,
}

impl LaciDecodeSpec {
    pub const fn standard() -> Self {
        Self {
            enabled: true,
            bin_tokens: 3,
            min_stall_frames: 24,
            max_retries: 2,
        }
    }

    pub const fn whisper_tight() -> Self {
        Self {
            enabled: true,
            bin_tokens: 2,
            min_stall_frames: 18,
            max_retries: 2,
        }
    }

    pub const fn disabled_for_dual_cfg() -> Self {
        Self {
            enabled: false,
            bin_tokens: 2,
            min_stall_frames: 18,
            max_retries: 0,
        }
    }
}

/// Cadence, breath pauses, lowered post-ellipsis onset, and anti-long-vowel-jitter constraints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocalCadenceSpec {
    /// Breath/sob pause (ms) after mid-sentence ellipses.
    pub ellipsis_pause_ms: u16,
    /// Pitch adjustment over the first 14 onset frames after an ellipsis (prevents abrupt pitch jump on restart).
    pub after_ellipsis_onset_pitch: f32,
    pub onset_frames: u8,
    /// Character limit for merging short clauses (punctuation controls pauses in whispers/sobs to prevent clipped endings).
    pub join_short_max_chars: usize,
    /// Per-segment decode token cap (tight cap prevents trailing long-vowel wobble in short sounds/whispers).
    pub max_tokens_cap: u16,
    /// Max consecutive repeats of the same vowel/tilde/prolongation mark (prevents pitch wobble jitter).
    pub max_vowel_repeat: usize,
    /// Forbids injecting laughter tokens (crying/aggrieved rule: never laugh).
    pub forbid_laugh_tokens: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmotionalVocalPreset {
    pub key: &'static str,
    pub category: EmotionalVocalCategory,
    pub label: &'static str,
    pub base_emotion: &'static str,
    pub scene: &'static str,
    pub closeness: f64,
    pub distance_cm: f32,
    pub voice_style: &'static str,
    pub sample_cue_ja: &'static str,
    pub controls: BTreeMap<String, f32>,
    pub steer_hold: f32,
    pub whisper_ja: WhisperJaSpec,
    pub laci: LaciDecodeSpec,
    pub cadence: VocalCadenceSpec,
}

pub fn all_vocal_expression_presets() -> Vec<EmotionalVocalPreset> {
    vec![
        // -- 1. Daily emotional nonverbals / short sounds (6 items) ----------
        EmotionalVocalPreset {
            key: "coquettish_hmm",
            category: EmotionalVocalCategory::DailyNonverbal,
            label: tts_presets_meta().vocal_presets["coquettish_hmm"].label.as_str(),
            base_emotion: "affectionate",
            scene: "close_cry_left",
            closeness: 0.72,
            distance_cm: 18.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["coquettish_hmm"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.adoring", 1.35),
                ("emotions.happy", 0.45),
                ("delivery.whisper", 0.55),
                ("delivery.tempo", -0.18),
            ]),
            steer_hold: 0.82,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::standard(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 180,
                after_ellipsis_onset_pitch: -1.5,
                onset_frames: 12,
                join_short_max_chars: 18,
                max_tokens_cap: 76,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "light_chuckle",
            category: EmotionalVocalCategory::DailyNonverbal,
            label: tts_presets_meta().vocal_presets["light_chuckle"].label.as_str(),
            base_emotion: "happy",
            scene: "everyday_beside_right",
            closeness: 0.45,
            distance_cm: 35.0,
            voice_style: "normal",
            sample_cue_ja: tts_presets_meta().vocal_presets["light_chuckle"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.happy", 1.25),
                ("expressive.expressive", 0.65),
                ("delivery.whisper", 0.35),
            ]),
            steer_hold: 0.65,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::standard(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 140,
                after_ellipsis_onset_pitch: -1.0,
                onset_frames: 10,
                join_short_max_chars: 16,
                max_tokens_cap: 72,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "shy_breath",
            category: EmotionalVocalCategory::DailyNonverbal,
            label: tts_presets_meta().vocal_presets["shy_breath"].label.as_str(),
            base_emotion: "shy",
            scene: "close_cry_left",
            closeness: 0.78,
            distance_cm: 14.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["shy_breath"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.embarrassed", 1.15),
                ("delivery.whisper", 0.85),
                ("delivery.tempo", -0.20),
                ("delivery.pitch", 0.30),
            ]),
            steer_hold: 0.80,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::whisper_tight(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 210,
                after_ellipsis_onset_pitch: -1.8,
                onset_frames: 14,
                join_short_max_chars: 20,
                max_tokens_cap: 88,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "aggrieved_hum",
            category: EmotionalVocalCategory::DailyNonverbal,
            label: tts_presets_meta().vocal_presets["aggrieved_hum"].label.as_str(),
            base_emotion: "aggrieved",
            scene: "close_cry_left",
            closeness: 0.74,
            distance_cm: 16.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["aggrieved_hum"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.sad", 1.45),
                ("mood.valence", -0.78),
                ("emotions.happy", -0.55),
                ("delivery.whisper", 0.45),
                ("delivery.tempo", -0.22),
            ]),
            steer_hold: 0.82,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::standard(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 230,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 18,
                max_tokens_cap: 80,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: true,
            },
        },
        EmotionalVocalPreset {
            key: "soft_gasp",
            category: EmotionalVocalCategory::DailyNonverbal,
            label: tts_presets_meta().vocal_presets["soft_gasp"].label.as_str(),
            base_emotion: "scared",
            scene: "everyday_beside_right",
            closeness: 0.50,
            distance_cm: 30.0,
            voice_style: "normal",
            sample_cue_ja: tts_presets_meta().vocal_presets["soft_gasp"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.scared", 0.75),
                ("expressive.expressive", 0.95),
                ("mood.arousal", 0.55),
                ("delivery.whisper", 0.30),
            ]),
            steer_hold: 0.72,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::standard(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 120,
                after_ellipsis_onset_pitch: 0.0,
                onset_frames: 8,
                join_short_max_chars: 12,
                max_tokens_cap: 64,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: true,
            },
        },
        EmotionalVocalPreset {
            key: "gentle_sigh",
            category: EmotionalVocalCategory::DailyNonverbal,
            label: tts_presets_meta().vocal_presets["gentle_sigh"].label.as_str(),
            base_emotion: "languid",
            scene: "everyday_beside_right",
            closeness: 0.58,
            distance_cm: 25.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["gentle_sigh"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("delivery.whisper", 0.78),
                ("mood.valence", -0.35),
                ("delivery.tempo", -0.30),
                ("delivery.pitch", -0.45),
            ]),
            steer_hold: 0.82,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::whisper_tight(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 280,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 16,
                max_tokens_cap: 76,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: true,
            },
        },
        // -- 2. Crying: natural mid-sentence sobbing/choking (3 items) -------
        EmotionalVocalPreset {
            key: "mid_sentence_sob",
            category: EmotionalVocalCategory::Crying,
            label: tts_presets_meta().vocal_presets["mid_sentence_sob"].label.as_str(),
            base_emotion: "aggrieved",
            scene: "close_cry_left",
            closeness: 0.80,
            distance_cm: 12.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["mid_sentence_sob"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.sad", 1.90),
                ("mood.valence", -0.90),
                ("emotions.happy", -0.70),
                ("expressive.expressive", 0.85),
                ("texture.husky", 0.35),
                ("delivery.whisper", 0.50),
                ("delivery.tempo", -0.32),
            ]),
            steer_hold: 0.88,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::standard(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 300,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 20,
                max_tokens_cap: 210,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: true,
            },
        },
        EmotionalVocalPreset {
            key: "choked_whimper",
            category: EmotionalVocalCategory::Crying,
            label: tts_presets_meta().vocal_presets["choked_whimper"].label.as_str(),
            base_emotion: "sad",
            scene: "close_cry_left",
            closeness: 0.78,
            distance_cm: 13.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["choked_whimper"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.sad", 1.75),
                ("mood.valence", -0.85),
                ("emotions.happy", -0.65),
                ("expressive.expressive", 0.80),
                ("texture.husky", 0.32),
                ("delivery.whisper", 0.55),
                ("delivery.tempo", -0.28),
            ]),
            steer_hold: 0.86,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::standard(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 280,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 20,
                max_tokens_cap: 200,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: true,
            },
        },
        EmotionalVocalPreset {
            key: "aggrieved_cry",
            category: EmotionalVocalCategory::Crying,
            label: tts_presets_meta().vocal_presets["aggrieved_cry"].label.as_str(),
            base_emotion: "aggrieved",
            scene: "close_cry_left",
            closeness: 0.84,
            distance_cm: 9.0,
            voice_style: "whisper",
            sample_cue_ja: tts_presets_meta().vocal_presets["aggrieved_cry"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.sad", 1.95),
                ("mood.valence", -0.92),
                ("emotions.happy", -0.75),
                ("emotions.adoring", 0.55),
                ("expressive.expressive", 0.90),
                ("texture.husky", 0.38),
                ("delivery.whisper", 0.60),
                ("delivery.tempo", -0.36),
            ]),
            steer_hold: 0.90,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::whisper_tight(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 320,
                after_ellipsis_onset_pitch: -2.2,
                onset_frames: 14,
                join_short_max_chars: 22,
                max_tokens_cap: 210,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: true,
            },
        },
        // -- 3. NSFW voice: aroused/panting/low-register vocals (3 items) ----
        EmotionalVocalPreset {
            key: "nsfw_aroused_husky",
            category: EmotionalVocalCategory::NsfwVoice,
            label: tts_presets_meta().vocal_presets["nsfw_aroused_husky"].label.as_str(),
            base_emotion: "aroused",
            scene: "close_cry_left",
            closeness: 0.88,
            distance_cm: 7.5,
            voice_style: "aroused",
            sample_cue_ja: tts_presets_meta().vocal_presets["nsfw_aroused_husky"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.desirous", 1.60),
                ("emotions.adoring", 1.20),
                ("texture.husky", 0.45),
                ("mood.arousal", 0.45),
                ("delivery.whisper", 0.90),
                ("delivery.tempo", -0.35),
                ("delivery.pitch", -0.60),
            ]),
            steer_hold: 0.88,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::whisper_tight(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 260,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 22,
                max_tokens_cap: 190,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "nsfw_panting_voice",
            category: EmotionalVocalCategory::NsfwVoice,
            label: tts_presets_meta().vocal_presets["nsfw_panting_voice"].label.as_str(),
            base_emotion: "aroused",
            scene: "close_cry_left",
            closeness: 0.92,
            distance_cm: 5.5,
            voice_style: "aroused",
            sample_cue_ja: tts_presets_meta().vocal_presets["nsfw_panting_voice"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.desirous", 1.75),
                ("emotions.adoring", 1.25),
                ("texture.husky", 0.50),
                ("mood.arousal", 0.55),
                ("delivery.whisper", 0.95),
                ("delivery.tempo", -0.38),
                ("delivery.pitch", -0.50),
            ]),
            steer_hold: 0.90,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::whisper_tight(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 240,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 22,
                max_tokens_cap: 180,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "nsfw_clinging_murmur",
            category: EmotionalVocalCategory::NsfwVoice,
            label: tts_presets_meta().vocal_presets["nsfw_clinging_murmur"].label.as_str(),
            base_emotion: "aroused",
            scene: "close_cry_left",
            closeness: 0.90,
            distance_cm: 6.5,
            voice_style: "aroused",
            sample_cue_ja: tts_presets_meta().vocal_presets["nsfw_clinging_murmur"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.desirous", 1.40),
                ("emotions.adoring", 1.35),
                ("texture.husky", 0.42),
                ("mood.arousal", 0.38),
                ("delivery.whisper", 0.92),
                ("delivery.tempo", -0.40),
                ("delivery.pitch", -0.65),
            ]),
            steer_hold: 0.88,
            whisper_ja: WhisperJaSpec::disabled(),
            laci: LaciDecodeSpec::whisper_tight(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 280,
                after_ellipsis_onset_pitch: -2.0,
                onset_frames: 14,
                join_short_max_chars: 24,
                max_tokens_cap: 185,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        // -- 4. NSFW ASMR: 2cm near-ear breath/whisper/pant (3 items) --------
        EmotionalVocalPreset {
            key: "nsfw_asmr_whisper_2cm",
            category: EmotionalVocalCategory::NsfwAsmr,
            label: tts_presets_meta().vocal_presets["nsfw_asmr_whisper_2cm"].label.as_str(),
            base_emotion: "aroused",
            scene: "asmr_nsfw_2cm_right",
            closeness: 1.0,
            distance_cm: 2.0,
            voice_style: "whisper",
            sample_cue_ja: tts_presets_meta().vocal_presets["nsfw_asmr_whisper_2cm"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.desirous", 0.85),
                ("emotions.adoring", 0.65),
                ("texture.husky", 0.45),
                ("mood.arousal", 0.40),
            ]),
            steer_hold: 1.0,
            whisper_ja: WhisperJaSpec::near_ear(true),
            laci: LaciDecodeSpec::disabled_for_dual_cfg(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 240,
                after_ellipsis_onset_pitch: 0.0,
                onset_frames: 0,
                join_short_max_chars: 24,
                max_tokens_cap: 160,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "nsfw_asmr_breath_2cm",
            category: EmotionalVocalCategory::NsfwAsmr,
            label: tts_presets_meta().vocal_presets["nsfw_asmr_breath_2cm"].label.as_str(),
            base_emotion: "affectionate",
            scene: "asmr_nsfw_2cm_right",
            closeness: 1.0,
            distance_cm: 2.0,
            voice_style: "breathy",
            sample_cue_ja: tts_presets_meta().vocal_presets["nsfw_asmr_breath_2cm"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.desirous", 0.75),
                ("emotions.adoring", 0.80),
                ("texture.husky", 0.40),
                ("mood.arousal", 0.35),
            ]),
            steer_hold: 1.0,
            whisper_ja: WhisperJaSpec::near_ear(true),
            laci: LaciDecodeSpec::disabled_for_dual_cfg(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 250,
                after_ellipsis_onset_pitch: 0.0,
                onset_frames: 0,
                join_short_max_chars: 24,
                max_tokens_cap: 152,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
        EmotionalVocalPreset {
            key: "nsfw_asmr_pant_2cm",
            category: EmotionalVocalCategory::NsfwAsmr,
            label: tts_presets_meta().vocal_presets["nsfw_asmr_pant_2cm"].label.as_str(),
            base_emotion: "aroused",
            scene: "asmr_nsfw_2cm_right",
            closeness: 1.0,
            distance_cm: 2.0,
            voice_style: "aroused",
            sample_cue_ja: tts_presets_meta().vocal_presets["nsfw_asmr_pant_2cm"].sample_cue_ja.as_str(),
            controls: kv(&[
                ("emotions.desirous", 0.95),
                ("emotions.adoring", 0.70),
                ("texture.husky", 0.48),
                ("mood.arousal", 0.45),
            ]),
            steer_hold: 1.0,
            whisper_ja: WhisperJaSpec::near_ear(true),
            laci: LaciDecodeSpec::disabled_for_dual_cfg(),
            cadence: VocalCadenceSpec {
                ellipsis_pause_ms: 260,
                after_ellipsis_onset_pitch: 0.0,
                onset_frames: 0,
                join_short_max_chars: 24,
                max_tokens_cap: 148,
                max_vowel_repeat: 2,
                forbid_laugh_tokens: false,
            },
        },
    ]
}

pub fn vocal_expression_preset(key: &str) -> Option<EmotionalVocalPreset> {
    let norm = key.trim().to_ascii_lowercase();
    all_vocal_expression_presets()
        .into_iter()
        .find(|p| p.key == norm)
}

pub fn vocal_presets_by_category(category: EmotionalVocalCategory) -> Vec<EmotionalVocalPreset> {
    all_vocal_expression_presets()
        .into_iter()
        .filter(|p| p.category == category)
        .collect()
}

/// Applies an emotional vocal expression preset onto `TtsOptions` (automatically matching ear side, 2cm/near-ear scene, and closeness).
pub fn apply_vocal_preset_to_options(
    preset: &EmotionalVocalPreset,
    side: &str,
    opts: &mut TtsOptions,
) {
    let left = side.trim().to_ascii_lowercase().starts_with('l');
    let eff_side = if left { "left" } else { "right" };
    opts.emotion = preset.base_emotion.to_string();
    opts.closeness = Some(preset.closeness);
    opts.side = eff_side.to_string();
    opts.asmr_mode = preset.category == EmotionalVocalCategory::NsfwAsmr || preset.closeness >= 0.85;
    opts.scene = if preset.scene.starts_with("asmr_nsfw_2cm") {
        if left {
            "asmr_nsfw_2cm_left".into()
        } else {
            "asmr_nsfw_2cm_right".into()
        }
    } else if preset.scene.starts_with("asmr_ear") {
        if left {
            "asmr_ear_left".into()
        } else {
            "asmr_ear_right".into()
        }
    } else {
        preset.scene.to_string()
    };
}

fn upsert_control(controls: &mut Vec<(String, f32)>, key: &str, value: f32) {
    if let Some(entry) = controls.iter_mut().find(|(k, _)| k == key) {
        entry.1 = value;
    } else {
        controls.push((key.to_string(), value));
    }
}

fn bump_control_min(controls: &mut Vec<(String, f32)>, key: &str, min_val: f32) {
    if let Some(entry) = controls.iter_mut().find(|(k, _)| k == key) {
        if entry.1 < min_val {
            entry.1 = min_val;
        }
    } else {
        controls.push((key.to_string(), min_val));
    }
}

#[derive(Debug, Clone, Copy)]
struct PresetSelectContext<'a> {
    tone: &'a str,
    close: bool,
    explicit_normal: bool,
}

fn select_vocal_preset(
    opts: &TtsOptions,
    ctx: PresetSelectContext<'_>,
) -> Option<EmotionalVocalPreset> {
    let PresetSelectContext {
        tone,
        close,
        explicit_normal,
    } = ctx;
    if let Some(key) = opts
        .motion
        .as_ref()
        .and_then(|m| m.get("vocal_preset"))
        .and_then(Value::as_str)
    {
        if let Some(p) = vocal_expression_preset(key) {
            return Some(p);
        }
    }
    if explicit_normal {
        return None;
    }
    let emo = opts.emotion.trim().to_ascii_lowercase();
    if emo == "aroused" || tone == "aroused" {
        if close || opts.asmr_mode {
            let key = match tone {
                "breathy" => "nsfw_asmr_breath_2cm",
                "aroused" => "nsfw_asmr_pant_2cm",
                _ => "nsfw_asmr_whisper_2cm",
            };
            return vocal_expression_preset(key);
        }
        return vocal_expression_preset("nsfw_aroused_husky");
    }
    match emo.as_str() {
        "aggrieved" => vocal_expression_preset("mid_sentence_sob"),
        "sad" => vocal_expression_preset("choked_whimper"),
        "shy" if close || tone == "breathy" => vocal_expression_preset("shy_breath"),
        "languid" if close || tone == "breathy" => vocal_expression_preset("gentle_sigh"),
        _ => None,
    }
}

/// Inserts `new_span` into `control_spans` while strictly preserving sorted, non-overlapping
/// character ranges (`w[1].start_char >= w[0].end_char`) and `end_char <= text_chars`.
fn push_non_overlapping_span(
    spans: &mut Vec<Zonos3ControlSpan>,
    mut new_span: Zonos3ControlSpan,
    text_chars: usize,
) {
    if new_span.frame_range.is_some() {
        spans.push(new_span);
        return;
    }
    new_span.end_char = new_span.end_char.min(text_chars);
    if new_span.start_char >= new_span.end_char || new_span.controls.is_empty() {
        return;
    }
    let mut updated = Vec::with_capacity(spans.len() + 1);
    for mut existing in spans.drain(..) {
        if existing.frame_range.is_some() {
            updated.push(existing);
            continue;
        }
        existing.end_char = existing.end_char.min(text_chars);
        if existing.start_char >= existing.end_char {
            continue;
        }
        // Disjoint before or after `new_span` -> keep intact.
        if existing.end_char <= new_span.start_char || existing.start_char >= new_span.end_char {
            updated.push(existing);
            continue;
        }
        // Left overhang before `new_span.start_char` -> keep truncated left prefix.
        if existing.start_char < new_span.start_char {
            let mut left = existing.clone();
            left.end_char = new_span.start_char;
            if left.start_char < left.end_char {
                updated.push(left);
            }
        }
        // Right overhang after `new_span.end_char` -> keep truncated right suffix.
        if existing.end_char > new_span.end_char {
            let mut right = existing;
            right.start_char = new_span.end_char;
            if right.start_char < right.end_char {
                updated.push(right);
            }
        }
    }
    updated.push(new_span);
    updated.sort_by_key(|s| {
        if s.frame_range.is_some() {
            (usize::MAX, usize::MAX)
        } else {
            (s.start_char, s.end_char)
        }
    });
    *spans = updated;
}

pub fn build_synth_request_with_meta(input: ZonosRequestPlanInput<'_>) -> Zonos3SynthRequest {
    let ZonosRequestPlanInput {
        text,
        opts,
        seed,
        voice,
        voice_revision,
        meta,
    } = input;
    // Collapse whitespace identically to `Zonos3Runtime::synthesize_stream` BEFORE computing
    // `control_spans` so every `[start_char, end_char)` index matches `resolve_control_spans` 1:1.
    let normalized_text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let spec = emotion_spec(&opts.emotion);
    let motion = opts.motion.as_ref().and_then(Value::as_object);
    let text_normalization = motion
        .and_then(|m| m.get("text_normalization"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let tone = motion
        .and_then(|m| m.get("tone"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let body_mood = motion
        .and_then(|m| m.get("mood"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let body_pace = motion
        .and_then(|m| m.get("pace"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let whisper_tail = motion
        .and_then(|m| m.get("whisper_tail"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tier2 = tier2_vocal_controls();
    let explicit_voice = motion
        .and_then(|m| m.get("explicit_voice"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let explicit_normal = explicit_voice && tone == "normal";
    let sleep_mode = motion
        .and_then(|m| m.get("sleep_mode"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ease_pace = motion
        .and_then(|m| m.get("ease_pace"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let head = motion
        .and_then(|m| m.get("head"))
        .and_then(Value::as_str)
        .unwrap_or("");

    let close = opts.asmr_mode
        || opts.closeness.is_some_and(|c| c >= 0.85)
        || head == "ear"
        || opts.scene.starts_with("asmr_");
    let use_asmr_controls = close && !explicit_normal;
    let controls_map = if use_asmr_controls {
        spec.asmr_controls.unwrap_or(spec.controls)
    } else {
        spec.controls
    };
    let mut controls: Vec<(String, f32)> = controls_map.into_iter().collect();
    if let Some(ref prof) = meta.profile {
        let pmap = if use_asmr_controls && !prof.asmr_controls.is_empty() {
            &prof.asmr_controls
        } else {
            &prof.controls
        };
        for (k, &v) in pmap {
            if v.is_finite() && !controls.iter().any(|(ek, _)| ek == k) {
                controls.push((k.clone(), v.clamp(-2.0, 2.0)));
            }
        }
    }

    // Blend secondary emotion axes from `motion["voice_mix"]`.
    if let Some(mix) = motion.and_then(|m| m.get("voice_mix")).and_then(Value::as_object) {
        let ratio = mix
            .get("weight")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
            .clamp(0.0, 0.30) as f32;
        if ratio > 0.0 {
            if let Some(sec) = mix.get("secondary").and_then(Value::as_object) {
                for (k, v) in sec {
                    if let Some(val) = v.as_f64() {
                        let clamped = (val as f32).clamp(-2.0, 2.0);
                        if let Some(entry) = controls.iter_mut().find(|(ek, _)| ek == k) {
                            entry.1 = entry.1 + ratio * (clamped - entry.1);
                        } else {
                            controls.push((k.clone(), ratio * clamped));
                        }
                    }
                }
            }
        }
    }

    // Blend `body.mood` (0.75 turn + 0.25 sustained DB emotion axes) from `zonos3_controls.json`.
    if !explicit_normal {
        if let Some(mood_name) = body_mood {
            let mut sustained = BTreeMap::new();
            if let Some(obj) = motion
                .and_then(|m| m.get("sustained_emotions"))
                .and_then(Value::as_object)
            {
                for (k, v) in obj {
                    if let Some(f) = v.as_f64() {
                        if f.is_finite() && f > 0.0 {
                            sustained.insert(k.clone(), f as f32);
                        }
                    }
                }
            }
            let blended = blend_mood_controls(Some(mood_name), &sustained, &opts.emotion);
            for (axis, val) in blended {
                upsert_control(&mut controls, &axis, val);
            }
        }
    }

    // Wire `motion["tone"]`, `motion["pace"]`, and `motion["sleep_mode"]`.
    if explicit_normal {
        controls.retain(|(k, _)| k != "delivery.whisper");
    } else {
        match tone {
            "whisper" => bump_control_min(&mut controls, "delivery.whisper", 1.6),
            "breathy" => {
                bump_control_min(&mut controls, "delivery.whisper", tier2.breathy.delivery_whisper);
                bump_control_min(&mut controls, "texture.soft", tier2.breathy.texture_soft);
            }
            "aroused" => {
                bump_control_min(&mut controls, "emotions.desirous", 1.4);
                bump_control_min(&mut controls, "mood.arousal", 0.40);
                bump_control_min(&mut controls, "delivery.whisper", 1.0);
            }
            "soft" => {
                bump_control_min(&mut controls, "emotions.calm", 0.60);
                bump_control_min(&mut controls, "delivery.whisper", 0.55);
            }
            _ => {}
        }
        if sleep_mode {
            bump_control_min(&mut controls, "emotions.calm", 0.85);
            bump_control_min(&mut controls, "delivery.whisper", 0.90);
        }
        if let Some(pace_name) = body_pace {
            if let Some(pspec) = tier2.paces.get(pace_name) {
                if let Some(disf) = pspec.disfluency_disfluent {
                    let ceiling = pspec.disfluency_max_ceiling.unwrap_or(disf);
                    upsert_control(&mut controls, "disfluency.disfluent", disf.clamp(0.0, ceiling));
                }
            }
        }
    }
    if let Some(max_disf) = tier2
        .paces
        .get("hesitant")
        .and_then(|p| p.disfluency_max_ceiling)
    {
        for (k, v) in &mut controls {
            if k == "disfluency.disfluent" && *v > max_disf {
                *v = max_disf;
            }
        }
    }

    let vocal_preset = select_vocal_preset(opts, PresetSelectContext { tone, close, explicit_normal });
    let mut steer_hold = meta
        .profile
        .as_ref()
        .and_then(|p| p.steer_hold)
        .unwrap_or(spec.steer_hold);
    if sleep_mode {
        steer_hold = steer_hold.max(0.85);
    }
    if let Some(ref vp) = vocal_preset {
        steer_hold = steer_hold.max(vp.steer_hold);
    }

    // Native Zonos3 condition rows: [loudness(0), fmax(1), speaking_rate_bytes_per_sec(2)].
    let mut cond_values: [Option<f32>; 3] = [None, Some(22_050.0), None];
    let mut cond_buckets: [Option<usize>; 3] = [None, None, None];
    if !explicit_normal && (close || tone == "whisper") {
        cond_buckets[0] = Some(0);
    } else if !explicit_normal && tone == "breathy" {
        cond_values[0] = Some(tier2.breathy.loudness_db);
    } else if !explicit_normal
        && (sleep_mode
            || tone == "soft"
            || matches!(head, "chest_hug" | "lap_pillow" | "embrace_back"))
    {
        cond_values[0] = Some(-27.0);
    } else if matches!(head, "far_seat" | "far_lie" | "behind" | "above") {
        cond_values[0] = Some(-19.5);
    }

    // Speaking rate in UTF-8 bytes/sec (= chars/sec * 3.0).
    // Strictly mutually exclusive with `delivery.tempo` steering!
    let has_tempo_steer = controls.iter().any(|(k, v)| k == "delivery.tempo" && v.abs() > 1e-6);
    let pace_rate = if !explicit_normal {
        body_pace
            .and_then(|p| tier2.paces.get(p))
            .and_then(|spec| spec.speaking_rate_bytes_per_sec)
    } else {
        None
    };
    if let Some(rate) = pace_rate {
        cond_values[2] = Some(rate);
    } else if sleep_mode {
        cond_values[2] = Some(3.2 * 3.0); // 9.6 UTF-8 bytes/sec
    } else if ease_pace && body_pace.is_none() {
        cond_values[2] = Some(3.8 * 3.0); // 11.4 UTF-8 bytes/sec
    } else if !explicit_normal && !has_tempo_steer {
        match tone {
            "whisper" | "soft" => cond_values[2] = Some(4.0 * 3.0),
            "aroused" => cond_values[2] = Some(3.9 * 3.0),
            _ => {}
        }
    }

    // Companion TTS is strictly pinned to Japanese (`ja`); non-JA companion voices are retired.
    let resolved_lang = wife_i18n::Lang::Ja.code().to_string();
    let japanese_whisper = !explicit_normal
        && (close || matches!(tone, "whisper" | "aroused") || sleep_mode);
    let is_aroused = opts.emotion.eq_ignore_ascii_case("aroused") || tone == "aroused";
    let (whisper_ja_dose, controls_cfg_scale) = if japanese_whisper {
        let wspec = vocal_preset
            .as_ref()
            .filter(|p| p.whisper_ja.enabled)
            .map(|p| p.whisper_ja.clone())
            .unwrap_or_else(|| WhisperJaSpec::near_ear(is_aroused));
        controls.retain(|(k, _)| k != "delivery.whisper");
        if let Some(b) = wspec.loudness_bucket {
            cond_buckets[0] = Some(b as usize);
        }
        (wspec.dose, wspec.controls_cfg_scale)
    } else {
        (0.0, 1.0)
    };

    // Build mid-utterance `control_spans` from `VocalCadenceSpec::after_ellipsis_onset_pitch`
    // and subtle clause-tail whisper when in soft/sleep/breathy delivery.
    let mut control_spans = if let Some(ref vp) = vocal_preset {
        ellipsis_onset_spans(
            &normalized_text,
            vp.cadence.after_ellipsis_onset_pitch,
            vp.cadence.onset_frames,
        )
    } else {
        let default_pitch = if close || matches!(tone, "whisper" | "breathy" | "soft") || sleep_mode {
            -1.6
        } else {
            0.0
        };
        ellipsis_onset_spans(&normalized_text, default_pitch, 12)
    };
    let char_count = normalized_text.chars().count();
    if whisper_tail && !explicit_normal && !japanese_whisper {
        if let Some((start_char, end_char)) =
            whisper_tail_char_span(&normalized_text, tier2.whisper_tail.min_chars)
        {
            push_non_overlapping_span(
                &mut control_spans,
                Zonos3ControlSpan {
                    start_char,
                    end_char,
                    controls: vec![
                        ("delivery.whisper".into(), tier2.whisper_tail.delivery_whisper),
                        ("mood.arousal".into(), tier2.whisper_tail.mood_arousal),
                    ],
                    frame_range: None,
                },
                char_count,
            );
        }
    } else if !explicit_normal
        && !japanese_whisper
        && (sleep_mode || matches!(tone, "soft" | "breathy"))
        && char_count >= 10
        && control_spans.is_empty()
    {
        let start_c = (char_count * 3) / 4;
        push_non_overlapping_span(
            &mut control_spans,
            Zonos3ControlSpan {
                start_char: start_c,
                end_char: char_count,
                controls: vec![("delivery.whisper".into(), 0.35)],
                frame_range: None,
            },
            char_count,
        );
    }

    // Strict invariant 0: when `japanese_whisper` dual-CFG owns whisper delivery,
    // never leak raw `delivery.whisper` into any mid-utterance `control_spans`.
    if japanese_whisper {
        for sp in &mut control_spans {
            sp.controls.retain(|(k, _)| k != "delivery.whisper");
        }
        control_spans.retain(|sp| !sp.controls.is_empty());
    }

    // Strict invariant 1: speaking_rate condition row vs delivery.tempo steering mutual exclusion.
    if cond_values[2].is_some() || cond_buckets[2].is_some() {
        controls.retain(|(k, _)| k != "delivery.tempo");
        for sp in &mut control_spans {
            sp.controls.retain(|(k, _)| k != "delivery.tempo");
        }
        control_spans.retain(|sp| !sp.controls.is_empty());
    }

    // Strict invariant 2: raw 192-D speaker directions (`texture.*`) apply ONLY in `embedding` mode.
    let embedding_mode = voice.speaker_mode.as_deref() == Some("embedding");
    if !embedding_mode {
        controls.retain(|(k, _)| !k.starts_with("texture."));
        for sp in &mut control_spans {
            sp.controls.retain(|(k, _)| !k.starts_with("texture."));
        }
        control_spans.retain(|sp| !sp.controls.is_empty());
    }
    // Never mix `reference_codes` + `speaker_embedding`.
    let mut clean_voice = voice;
    if clean_voice.reference_codes.is_some() && clean_voice.speaker_embedding.is_some() {
        if embedding_mode {
            clean_voice.reference_codes = None;
        } else {
            clean_voice.speaker_embedding = None;
        }
    }

    let decode_context = clean_voice.speaker_mode.as_deref() == Some("reference")
        || clean_voice.reference_codes.is_some()
        || clean_voice.voice_name.is_some();
    let cfg_active = controls_cfg_scale != 1.0;
    // Strict invariant 3: LACI vs CFG mutual exclusion.
    let laci = if cfg_active {
        Zonos3LaciOptions::default()
    } else if let Some(ref vp) = vocal_preset {
        if vp.laci.enabled {
            Zonos3LaciOptions {
                enabled: true,
                bin_tokens: vp.laci.bin_tokens as usize,
                min_stall_frames: vp.laci.min_stall_frames as usize,
                max_retries: vp.laci.max_retries as usize,
                ..Default::default()
            }
        } else {
            Zonos3LaciOptions::default()
        }
    } else {
        Zonos3LaciOptions {
            enabled: true,
            ..Default::default()
        }
    };
    let short_text = if laci.enabled && control_spans.is_empty() {
        Zonos3ShortTextMode::Auto
    } else {
        Zonos3ShortTextMode::Off
    };
    let control_span_follow_reading =
        !control_spans.is_empty() && !cfg_active && tier2.whisper_tail.control_span_follow == "reading";

    let condition_values = cond_values.iter().any(Option::is_some).then_some(cond_values);
    let condition_buckets = cond_buckets.iter().any(Option::is_some).then_some(cond_buckets);

    let decode_context_frames = decode_context.then(cross_clause_context_frames_from_spec);
    let bridge_session_id = opts.utterance.and_then(|id| u64::try_from(id).ok());

    Zonos3SynthRequest {
        text: normalized_text,
        language: resolved_lang,
        voice: clean_voice,
        voice_revision,
        controls_cfg_scale,
        condition_values,
        condition_buckets,
        decode_context,
        decode_context_frames,
        bridge_session_id,
        stream_codebooks: Some(1),
        stream_codebooks_first_only: true,
        first_chunk_frames: Some(1),
        seed: seed.filter(|&s| s >= 0).map(|s| s as u64),
        whisper_ja_dose,
        controls,
        control_spans,
        control_span_follow_reading,
        steer_hold,
        laci,
        short_text,
        text_normalization,
        ..Default::default()
    }
}



fn cross_clause_context_frames_from_spec() -> usize {
    static FRAMES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        let mut in_section = false;
        for raw_line in crate::models::traits::SERVICES_SPEC_TOML.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                in_section = &line[1..line.len() - 1].trim() == &"duplex_voice";
                continue;
            }
            if in_section {
                if let Some((k, v)) = line.split_once('=') {
                    if k.trim() == "cross_clause_context_frames" {
                        if let Ok(parsed) = v.trim().parse::<usize>() {
                            return parsed.clamp(
                                wife_infer::zonos3_tts::ZONOS3_BRIDGE_MIN_FRAMES,
                                wife_infer::zonos3_tts::ZONOS3_BRIDGE_MAX_FRAMES,
                            );
                        }
                    }
                }
            }
        }
        wife_infer::zonos3_tts::ZONOS3_BRIDGE_DEFAULT_FRAMES
    })
}

/// Layer-2b implementation of `TtsRequestPlanner` wired into `TTSClient::with_voice_hooks`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZonosPresetPlanner;

impl TtsRequestPlanner for ZonosPresetPlanner {
    fn build_request(&self, input: ZonosRequestPlanInput<'_>) -> Zonos3SynthRequest {
        build_synth_request_with_meta(input)
    }
}

#[cfg(test)]
mod tier2_vocal_tests {
    use super::*;
    use crate::models::tts_zonos3::VoiceAssetMeta;
    use serde_json::json;
    use wife_infer::zonos3_tts::Zonos3VoiceAssets;

    fn embedding_voice() -> Zonos3VoiceAssets {
        Zonos3VoiceAssets {
            speaker_mode: Some("embedding".to_string()),
            speaker_embedding: Some(vec![0.1; 192]),
            ..Default::default()
        }
    }

    fn ctrl_of(req: &Zonos3SynthRequest, key: &str) -> Option<f32> {
        req.controls.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
    }

    #[test]
    fn mood_blend_applies_exact_075_025_weights_from_zonos3_controls_json() {
        let cfg = tier2_vocal_controls();
        assert_eq!(cfg.moods.len(), 12, "all 12 moods must be externalized");
        assert!((cfg.mood_blend.turn_weight - 0.75).abs() < 1e-6);
        assert!((cfg.mood_blend.sustained_weight - 0.25).abs() < 1e-6);

        let mut sustained = BTreeMap::new();
        sustained.insert("sleepy".to_string(), 1.0f32);
        let blended = blend_mood_controls(Some("excited"), &sustained, "general");

        let exc = &cfg.moods["excited"];
        let slp = &cfg.moods["sleepy"];
        for axis in [
            "mood.valence",
            "mood.arousal",
            "delivery.pitch",
            "expressive.expressive",
            "delivery.conversational",
            "texture.soft",
        ] {
            let expected = 0.75 * exc[axis] + 0.25 * slp[axis];
            let actual = blended[axis];
            assert!(
                (actual - expected).abs() < 1e-5,
                "axis {axis} mismatch: actual={actual} expected={expected}"
            );
        }

        // Verify end-to-end inside build_synth_request_with_meta (embedding mode preserves texture.soft).
        let mut opts = TtsOptions::for_lang("ja", "general");
        opts.motion = Some(json!({
            "mood": "excited",
            "sustained_emotions": { "sleepy": 1.0 }
        }));
        let meta = VoiceAssetMeta::default();
        let req = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "hello there",
            opts: &opts,
            seed: Some(7),
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert!((ctrl_of(&req, "mood.valence").unwrap() - blended["mood.valence"]).abs() < 1e-5);
        assert!((ctrl_of(&req, "mood.arousal").unwrap() - blended["mood.arousal"]).abs() < 1e-5);
        assert!((ctrl_of(&req, "delivery.pitch").unwrap() - blended["delivery.pitch"]).abs() < 1e-5);
        assert!((ctrl_of(&req, "expressive.expressive").unwrap() - blended["expressive.expressive"]).abs() < 1e-5);
        assert!((ctrl_of(&req, "delivery.conversational").unwrap() - blended["delivery.conversational"]).abs() < 1e-5);
        assert!((ctrl_of(&req, "texture.soft").unwrap() - blended["texture.soft"]).abs() < 1e-5);
    }

    #[test]
    fn pace_slow_fast_hesitant_and_breathy_and_whisper_tail_from_json() {
        let cfg = tier2_vocal_controls();
        let meta = VoiceAssetMeta::default();

        // 1. pace=slow sets speaking_rate and strips delivery.tempo (mutual exclusivity);
        //    companion language is strictly pinned to "ja" even when legacy language tags are passed.
        let mut opts_slow = TtsOptions::for_lang("ja", "languid"); // languid base has delivery.tempo
        opts_slow.motion = Some(json!({ "pace": "slow" }));
        let req_slow = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "take it easy tonight.",
            opts: &opts_slow,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert_eq!(req_slow.language, "ja");
        assert_eq!(
            req_slow.condition_values.and_then(|c| c[2]),
            cfg.paces["slow"].speaking_rate_bytes_per_sec
        );
        assert!(ctrl_of(&req_slow, "delivery.tempo").is_none(), "delivery.tempo must be mutually exclusive with speaking_rate");

        // 2. pace=fast sets higher speaking_rate (and legacy "zh" tag still resolves strictly to "ja").
        let mut opts_fast = TtsOptions::for_lang("zh", "general");
        opts_fast.motion = Some(json!({ "pace": "fast" }));
        let req_fast = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "come look at this right now!",
            opts: &opts_fast,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert_eq!(req_fast.language, "ja");
        let r_slow = req_slow.condition_values.unwrap()[2].unwrap();
        let r_fast = req_fast.condition_values.unwrap()[2].unwrap();
        assert!(r_fast > r_slow, "fast ({r_fast}) must exceed slow ({r_slow})");

        // 3. pace=hesitant injects disfluency.disfluent in +1.5..=+3.0 and <= 3.5 ceiling.
        let mut opts_hes = TtsOptions::for_lang("ja", "shy");
        opts_hes.motion = Some(json!({ "pace": "hesitant" }));
        let req_hes = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "well, maybe just a little.",
            opts: &opts_hes,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        let disf = ctrl_of(&req_hes, "disfluency.disfluent").expect("disfluency.disfluent");
        assert!((1.5..=3.5).contains(&disf), "hesitant disfluency out of safe range: {disf}");

        // 4. tone=breathy sets texture.soft + light delivery.whisper + air shelf in 10-12 kHz.
        let (hz, gain_db, _q) = breathy_air_shelf_params();
        assert!((10_000.0..=12_000.0).contains(&hz), "breathy air shelf hz={hz}");
        assert!(gain_db > 0.0);
        let mut opts_br = TtsOptions::for_lang("ja", "general");
        opts_br.motion = Some(json!({ "tone": "breathy" }));
        let req_br = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "good night, rest well.",
            opts: &opts_br,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert!(ctrl_of(&req_br, "texture.soft").unwrap() >= cfg.breathy.texture_soft - 1e-6);
        assert!(ctrl_of(&req_br, "delivery.whisper").unwrap() >= cfg.breathy.delivery_whisper - 1e-6);

        // 5. whisper_tail=true builds trailing-clause control_span with follow=reading, whisper 3.0..3.5, arousal -1.5.
        let mut opts_wt = TtsOptions::for_lang("ja", "general");
        opts_wt.motion = Some(json!({ "whisper_tail": true }));
        let text = "I waited all day, stay close.";
        let req_wt = build_synth_request_with_meta(ZonosRequestPlanInput {
            text,
            opts: &opts_wt,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert!(req_wt.control_span_follow_reading, "whisper_tail must enable control_span_follow_reading");
        assert_eq!(req_wt.control_spans.len(), 1);
        let span = &req_wt.control_spans[0];
        let tail_slice: String = text.chars().skip(span.start_char).take(span.end_char - span.start_char).collect();
        assert_eq!(tail_slice, "stay close.");
        let sp_w = span.controls.iter().find(|(k, _)| k == "delivery.whisper").map(|(_, v)| *v).unwrap();
        let sp_a = span.controls.iter().find(|(k, _)| k == "mood.arousal").map(|(_, v)| *v).unwrap();
        assert!((3.0..=3.5).contains(&sp_w), "whisper_tail delivery.whisper={sp_w}");
        assert!((sp_a - (-1.5)).abs() < 1e-5, "whisper_tail mood.arousal={sp_a}");
    }

    #[test]
    fn whisper_tail_ellipsis_overlap_whitespace_and_ja_whisper_guard() {
        let meta = VoiceAssetMeta::default();

        // (a) Ellipsis right before trailing clause + whisper_tail must produce strictly sorted, non-overlapping spans.
        for sample in [
            "Wait... stay close.",
            "Wait... a... stay close.",
            "Hold on...   don't go\n   stay right here.  ",
        ] {
            let mut opts = TtsOptions::for_lang("ja", "shy");
            opts.motion = Some(json!({ "tone": "breathy", "whisper_tail": true }));
            let req = build_synth_request_with_meta(ZonosRequestPlanInput {
                text: sample,
                opts: &opts,
                seed: None,
                voice: embedding_voice(),
                voice_revision: None,
                meta: &meta,
            });
            let norm_len = req.text.chars().count();
            assert!(!req.text.contains('\n'), "req.text must collapse newlines");
            assert!(!req.text.contains("  "), "req.text must collapse double spaces");
            assert!(!req.control_spans.is_empty(), "expected control spans for {sample:?}");
            for sp in &req.control_spans {
                assert!(
                    sp.start_char < sp.end_char && sp.end_char <= norm_len,
                    "span [{}, {}) outside normalized len {norm_len} for {:?}",
                    sp.start_char,
                    sp.end_char,
                    req.text
                );
            }
            for w in req.control_spans.windows(2) {
                assert!(
                    w[1].start_char >= w[0].end_char,
                    "overlapping spans [{}, {}) and [{}, {}) for {:?}",
                    w[0].start_char,
                    w[0].end_char,
                    w[1].start_char,
                    w[1].end_char,
                    req.text
                );
            }
        }

        // (c) japanese_whisper == true (dual-CFG whisper_ja) must NEVER inject delivery.whisper into control_spans.
        let mut opts_ja = TtsOptions::for_lang("ja", "affectionate");
        opts_ja.motion = Some(json!({ "tone": "whisper", "whisper_tail": true }));
        let req_ja = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "Wait... stay close.",
            opts: &opts_ja,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert!(req_ja.whisper_ja_dose > 0.0 && req_ja.controls_cfg_scale > 1.0);
        assert!(
            ctrl_of(&req_ja, "delivery.whisper").is_none(),
            "japanese_whisper must strip delivery.whisper from controls"
        );
        assert!(
            req_ja
                .control_spans
                .iter()
                .all(|sp| sp.controls.iter().all(|(k, _)| k != "delivery.whisper")),
            "japanese_whisper must never inject delivery.whisper into control_spans: {:?}",
            req_ja.control_spans
        );

        // (P0-5) text_normalization wired into Zonos3SynthRequest (default true, false when disabled).
        assert!(req_ja.text_normalization, "default text_normalization must be true");
        let mut opts_no_norm = TtsOptions::for_lang("ja", "general");
        opts_no_norm.motion = Some(json!({ "text_normalization": false }));
        let req_no_norm = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "hello",
            opts: &opts_no_norm,
            seed: None,
            voice: embedding_voice(),
            voice_revision: None,
            meta: &meta,
        });
        assert!(!req_no_norm.text_normalization, "motion.text_normalization=false must propagate");
    }

    #[test]
    fn every_control_key_in_tier2_emotions_and_presets_exists_in_directions() {
        let doc: Value = serde_json::from_str(include_str!(
            "../../../../../resources/steering/zonos3_controls.json"
        ))
        .expect("valid zonos3_controls.json");
        let directions = doc["directions"]
            .as_object()
            .expect("zonos3_controls.json must have directions map");
        assert!(!directions.is_empty());

        let cfg = tier2_vocal_controls();
        for (mood, axes) in &cfg.moods {
            assert!(!axes.is_empty(), "mood {mood} must define at least one axis");
            for key in axes.keys() {
                assert!(
                    directions.contains_key(key),
                    "tier2_vocal_controls.moods.{mood} references nonexistent direction key {key:?}"
                );
            }
        }
        assert!(directions.contains_key("disfluency.disfluent"));
        assert!(directions.contains_key("texture.soft"));
        assert!(directions.contains_key("delivery.whisper"));
        assert!(directions.contains_key("mood.arousal"));

        for spec in all_emotion_specs() {
            for key in spec.controls.keys() {
                assert!(
                    directions.contains_key(key),
                    "emotion_spec({}) references nonexistent direction key {key:?}",
                    spec.key
                );
            }
            if let Some(asmr) = &spec.asmr_controls {
                for key in asmr.keys() {
                    assert!(
                        directions.contains_key(key),
                        "emotion_spec({}).asmr_controls references nonexistent direction key {key:?}",
                        spec.key
                    );
                }
            }
        }
        for preset in all_vocal_expression_presets() {
            for key in preset.controls.keys() {
                assert!(
                    directions.contains_key(key),
                    "vocal_preset({}) references nonexistent direction key {key:?}",
                    preset.key
                );
            }
        }
    }

    #[test]
    fn preset_planner_configures_short_first_chunk_and_cross_clause_bridge() {
        let mut opts = TtsOptions::for_lang("ja", "general");
        opts.utterance = Some(42);
        let voice = Zonos3VoiceAssets {
            speaker_mode: Some("reference".to_string()),
            reference_codes: Some((vec![1i32; 20 * 10], 20)),
            ..Default::default()
        };
        let req = ZonosPresetPlanner.build_request(ZonosRequestPlanInput {
            text: "test clause",
            opts: &opts,
            seed: Some(7),
            voice,
            voice_revision: Some(std::sync::Arc::new(())),
            meta: &VoiceAssetMeta::default(),
        });
        assert!(req.decode_context);
        let ctx_frames = req
            .decode_context_frames
            .expect("decode_context_frames populated");
        assert!(
            (12..=20).contains(&ctx_frames),
            "expected 12..=20 bridge frames, got {ctx_frames}"
        );
        assert_eq!(req.bridge_session_id, Some(42));
        assert_eq!(req.first_chunk_frames, Some(1));
        assert_eq!(req.stream_codebooks, Some(1));
    }

    #[test]
    fn ease_pace_never_overrides_explicit_body_pace() {
        let meta = VoiceAssetMeta::default();
        let voice = Zonos3VoiceAssets {
            speaker_mode: Some("embedding".to_string()),
            speaker_embedding: Some(vec![0.05; 192]),
            ..Default::default()
        };

        // Explicit body.pace="fast" must preserve fast rate even when ease_pace=true.
        let fast_expected = tier2_vocal_controls()
            .paces
            .get("fast")
            .and_then(|p| p.speaking_rate_bytes_per_sec);
        let mut opts_fast = TtsOptions::for_lang("ja", "general");
        opts_fast.motion = Some(json!({ "pace": "fast", "ease_pace": true }));
        let req_fast = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "test",
            opts: &opts_fast,
            seed: None,
            voice: voice.clone(),
            voice_revision: None,
            meta: &meta,
        });
        assert_eq!(req_fast.condition_values.and_then(|v| v[2]), fast_expected);
        assert_ne!(
            req_fast.condition_values.and_then(|v| v[2]),
            Some(3.8 * 3.0)
        );

        // Even when explicit_normal disables pace_rate lookup, ease_pace must NOT override an explicit body.pace!
        let mut opts_norm_pace = TtsOptions::for_lang("ja", "general");
        opts_norm_pace.motion = Some(json!({
            "explicit_voice": true,
            "tone": "normal",
            "pace": "hesitant",
            "ease_pace": true
        }));
        let req_norm_pace = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "test",
            opts: &opts_norm_pace,
            seed: None,
            voice: voice.clone(),
            voice_revision: None,
            meta: &meta,
        });
        assert_eq!(
            req_norm_pace.condition_values.and_then(|v| v[2]),
            None,
            "ease_pace must never override explicit body.pace even when pace_rate is None"
        );

        // Without explicit body.pace, ease_pace applies 3.8 * 3.0.
        let mut opts_ease = TtsOptions::for_lang("ja", "general");
        opts_ease.motion = Some(json!({ "ease_pace": true }));
        let req_ease = build_synth_request_with_meta(ZonosRequestPlanInput {
            text: "test",
            opts: &opts_ease,
            seed: None,
            voice,
            voice_revision: None,
            meta: &meta,
        });
        assert_eq!(
            req_ease.condition_values.and_then(|v| v[2]),
            Some(3.8 * 3.0)
        );
    }
}
