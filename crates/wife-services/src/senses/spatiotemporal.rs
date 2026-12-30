//! Layer 2a (`senses/spatiotemporal`): Unified Cross-Modal Spatiotemporal Persistence & Change Buffer.
//!
//! Tracks all 8 sensory domains (`camera`, `screen`, `pc_audio`, `ambient`, `mic_voice`,
//! `desktop_os`, `mobile`, `game_world`) over rolling multi-hour windows with:
//! - Per-channel temporal state (`first_observed_at`, `last_changed_at`, `last_seen_at`,
//!   `unchanged_secs`, `change_count`)
//! - Live clock-driven persistence evaluation (`active_observations(now)` + `tick(now)`) plus
//!   production sensor heartbeats for static screens, unchanged game states, and silent PC audio
//! - Physical / numeric / behavioral persistence trackers (camera luminance & McCamy CCT darkening
//!   while active, illumination-invariant structural posture persistence, screen stagnation,
//!   desktop continuous dwell, PC audio loop/silence, ambient persistence & vocal fatigue clusters,
//!   voice prosody fatigue, mobile dark-room / HR drift / posture persistence, game stuck/marathon)
//! - Bounded in-memory semantic checkpoint rings comparing earlier timestamped anchors (`1-2h`
//!   prior) against current observations through schema-constrained model capabilities
//!   (`ImageSemantic::describe_rgb_with_schema`, `TextCondenser::analyze_json_with_schema`,
//!   `AudioUnderstander`) with ZERO regex and ZERO hardcoded keyword lists
//! - Structured `SpatiotemporalCue` outputs rendered exclusively through `HerLocale`
//!   (`locales/ja/prompt_slots.toml` `[spatiotemporal]`) so zero hardcoded English enters L5
//! - Fine-grained per-capability & per-slot purging, character-switch reset, automatic state-change
//!   reset, and multi-hour anti-nagging cooldowns.
//!
//! Strictly Layer 2a: imports ONLY `engines/` and `senses::text_sanitize`. Zero cross-sense
//! imports, zero imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Result;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use wife_continuous::{ChannelId, NUM_CHANNELS};
use wife_mind::capability::{CapabilityId, CapabilitySet};
use wife_mind::slots::{
    render_spatiotemporal_cue, AudioKind, HrLevel, MotionKind, PhoneStateKind, PostureKind,
    ProsodyKind, SenseSlotId, SlotValue, SpatiotemporalCue, VocalKind,
};

use crate::models::rgb_frame::{RgbFrame, THUMB_H, THUMB_W};
use crate::models::traits::{
    AudioUnderstander, ImageSemantic, ServicesSpec, SpatiotemporalSpec, TextCondenser,
};
use crate::senses::text_sanitize::{clamp_chars, sanitize_sensor_output};

/// Canonical sensory domain across all 8 plug-and-play senses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SenseDomain {
    Camera,
    Screen,
    PcAudio,
    Ambient,
    MicVoice,
    DesktopOs,
    Mobile,
    GameWorld,
}

impl SenseDomain {
    pub const ALL: [Self; 8] = [
        Self::Camera,
        Self::Screen,
        Self::PcAudio,
        Self::Ambient,
        Self::MicVoice,
        Self::DesktopOs,
        Self::Mobile,
        Self::GameWorld,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Screen => "screen",
            Self::PcAudio => "pc_audio",
            Self::Ambient => "ambient",
            Self::MicVoice => "mic_voice",
            Self::DesktopOs => "desktop_os",
            Self::Mobile => "mobile",
            Self::GameWorld => "game_world",
        }
    }
}

/// Maps a `SenseSlotId` to its owning sensory domain (proprioceptive internal slots return `None`).
pub const fn domain_for_slot(slot: SenseSlotId) -> Option<SenseDomain> {
    match slot {
        SenseSlotId::CameraScene | SenseSlotId::MicroExpr | SenseSlotId::CameraTrend => {
            Some(SenseDomain::Camera)
        }
        SenseSlotId::ScreenVision
        | SenseSlotId::ScreenOcr
        | SenseSlotId::ScreenDelta
        | SenseSlotId::ScreenTrend => Some(SenseDomain::Screen),
        SenseSlotId::PcAudio | SenseSlotId::PcAudioTrend => Some(SenseDomain::PcAudio),
        SenseSlotId::AmbientSound | SenseSlotId::VocalEvent | SenseSlotId::AmbientTrend => {
            Some(SenseDomain::Ambient)
        }
        SenseSlotId::VoiceProsody
        | SenseSlotId::AsrUnsure
        | SenseSlotId::InputMode
        | SenseSlotId::MicVoiceTrend => Some(SenseDomain::MicVoice),
        SenseSlotId::FgWindow
        | SenseSlotId::MediaPlaying
        | SenseSlotId::PcRhythm
        | SenseSlotId::BackAfter
        | SenseSlotId::DesktopTrend
        | SenseSlotId::PcControlGate => Some(SenseDomain::DesktopOs),
        SenseSlotId::Hr
        | SenseSlotId::SleepRest
        | SenseSlotId::Steps
        | SenseSlotId::Workout
        | SenseSlotId::AudioExposureLoud
        | SenseSlotId::Motion
        | SenseSlotId::HeadPosture
        | SenseSlotId::HeadGesture
        | SenseSlotId::HeadTurn
        | SenseSlotId::HeadMicro
        | SenseSlotId::MovingAway
        | SenseSlotId::StairsClimbed
        | SenseSlotId::PhonePowerFocus
        | SenseSlotId::Earbud
        | SenseSlotId::PhoneNight
        | SenseSlotId::MobileTrend => Some(SenseDomain::Mobile),
        SenseSlotId::AddonState
        | SenseSlotId::AddonEvents
        | SenseSlotId::AddonActionReceipts
        | SenseSlotId::GameWorldTrend => Some(SenseDomain::GameWorld),
        SenseSlotId::HerMood
        | SenseSlotId::HerBody
        | SenseSlotId::HerSomatic
        | SenseSlotId::IntimatePhase
        | SenseSlotId::ClimateWarm
        | SenseSlotId::SleepCompanion
        | SenseSlotId::InterruptedUnsaid
        | SenseSlotId::HerActivity
        | SenseSlotId::DueThread
        | SenseSlotId::TimeAnchor
        | SenseSlotId::ProactiveTrigger
        | SenseSlotId::VisualObservation
        | SenseSlotId::Calculation
        | SenseSlotId::SupersededFact => None,
    }
}

/// Category of cross-timespan persistence or environmental change detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatiotemporalKind {
    AmbientDarkening,
    ProlongedStillPosture,
    SemanticPersistence,
    SemanticChange,
    ScreenStagnation,
    DesktopContinuousDwell,
    PcAudioLoop,
    PcAudioProlongedSilence,
    AmbientPersistence,
    AmbientVocalFatigue,
    VoiceFatiguePersistence,
    MobileDarkRoomPersistence,
    MobileHrDrift,
    MobileProlongedPosture,
    GameStuckDwell,
    GameMarathonDwell,
}

impl SpatiotemporalKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AmbientDarkening => "ambient_darkening",
            Self::ProlongedStillPosture => "prolonged_still_posture",
            Self::SemanticPersistence => "semantic_persistence",
            Self::SemanticChange => "semantic_change",
            Self::ScreenStagnation => "screen_stagnation",
            Self::DesktopContinuousDwell => "desktop_continuous_dwell",
            Self::PcAudioLoop => "pc_audio_loop",
            Self::PcAudioProlongedSilence => "pc_audio_prolonged_silence",
            Self::AmbientPersistence => "ambient_persistence",
            Self::AmbientVocalFatigue => "ambient_vocal_fatigue",
            Self::VoiceFatiguePersistence => "voice_fatigue_persistence",
            Self::MobileDarkRoomPersistence => "mobile_dark_room_persistence",
            Self::MobileHrDrift => "mobile_hr_drift",
            Self::MobileProlongedPosture => "mobile_prolonged_posture",
            Self::GameStuckDwell => "game_stuck_dwell",
            Self::GameMarathonDwell => "game_marathon_dwell",
        }
    }
}

/// Rolling temporal bookkeeping maintained per sensory channel / slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelTemporalState {
    pub domain: SenseDomain,
    pub channel: String,
    pub first_observed_at: f64,
    pub last_changed_at: f64,
    pub last_seen_at: f64,
    pub unchanged_secs: f64,
    pub change_count: u64,
    pub signature: u64,
    pub latest_summary: String,
}

/// Actionable cross-timespan observation carrying a structured, locale-rendered `SpatiotemporalCue`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatiotemporalObservation {
    pub domain: SenseDomain,
    pub kind: SpatiotemporalKind,
    pub subject_key: String,
    pub cue: SpatiotemporalCue,
    pub elapsed_secs: f64,
    pub salience: f32,
    pub care_priority: f32,
    pub detected_at: f64,
    pub expires_at: f64,
}

impl SpatiotemporalObservation {
    /// Renders the observation strictly via `HerLocale` (`locales/ja/prompt_slots.toml`).
    pub fn render_for_her(&self, her: &wife_i18n::HerLocale<'_>) -> String {
        render_spatiotemporal_cue(her, &self.cue)
    }
}

/// Physical radiometric frame statistics (Rec.709 luminance + McCamy CCT Kelvin).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameLightingSample {
    pub mean_luma: f64,
    pub estimated_cct_k: f64,
    pub warmth_ratio: f64,
}

/// Typed input for feeding a live camera RGB frame into `SpatiotemporalWorld`.
pub struct CameraPhysicalInput<'a> {
    pub frame: &'a RgbFrame,
    pub person_visible: bool,
    pub user_active: bool,
    pub posture_hint: Option<PostureKind>,
    pub at: f64,
}

/// Typed input for running a periodic in-memory camera semantic checkpoint comparison.
pub struct CameraSemanticCheckpointInput<'a> {
    pub frame: &'a Arc<RgbFrame>,
    pub current_description: &'a str,
    pub vlm: &'a dyn ImageSemantic,
    pub at: f64,
}

/// Typed input for running a periodic in-memory text semantic checkpoint comparison
/// (`Screen`, `PcAudio`, `GameWorld`) via `TextCondenser::analyze_json_with_schema`.
pub struct TextSemanticCheckpointInput<'a> {
    pub domain: SenseDomain,
    pub current_summary: &'a str,
    pub condenser: &'a dyn TextCondenser,
    pub cancel: &'a AtomicBool,
    pub at: f64,
}

/// Typed input for running a periodic in-memory audio semantic checkpoint comparison
/// (`Ambient`, `PcAudio`) via `AudioUnderstander`.
pub struct AudioSemanticCheckpointInput<'a> {
    pub domain: SenseDomain,
    pub samples_16k: &'a [f32],
    pub current_summary: &'a str,
    pub understander: &'a dyn AudioUnderstander,
    pub at: f64,
}

/// Structured output parsed from model-driven semantic cross-timespan comparison JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticComparisonResult {
    pub changed: bool,
    pub stagnant: bool,
    pub salience: f32,
    pub subject_key: String,
    pub observation: String,
    pub anchor_summary: String,
}

/// Single-source JSON Schema enforced on model-driven cross-timespan comparisons.
pub fn spatiotemporal_comparison_schema() -> serde_json::Value {
    let max_chars = ServicesSpec::global().spatiotemporal.max_anchor_chars;
    serde_json::json!({
        "type": "object",
        "required": ["changed", "stagnant", "salience", "subject_key", "observation", "anchor_summary"],
        "additionalProperties": false,
        "properties": {
            "changed": { "type": "boolean" },
            "stagnant": { "type": "boolean" },
            "salience": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
            "subject_key": { "type": "string", "maxLength": 64 },
            "observation": { "type": "string", "maxLength": max_chars },
            "anchor_summary": { "type": "string", "maxLength": max_chars }
        }
    })
}

/// Parse a structured JSON cross-timespan comparison response without regex or keyword rules.
pub fn parse_semantic_comparison(raw: &str) -> Option<SemanticComparisonResult> {
    let max_chars = ServicesSpec::global().spatiotemporal.max_anchor_chars;
    let v = wife_mind::protocol::sensor_object(raw)?;
    let changed = v.get("changed")?.as_bool()?;
    let stagnant = v.get("stagnant")?.as_bool()?;
    let salience = v.get("salience")?.as_f64()? as f32;
    if !salience.is_finite() || !(0.0..=1.0).contains(&salience) {
        return None;
    }
    let raw_key = v
        .get("subject_key")
        .and_then(|s| s.as_str())
        .unwrap_or("scene");
    let subject_key = normalize_subject_key(raw_key);
    let observation = v
        .get("observation")
        .and_then(|s| s.as_str())
        .and_then(sanitize_sensor_output)
        .map(|s| clamp_chars(&s, max_chars))
        .unwrap_or_default();
    let anchor_summary = v
        .get("anchor_summary")
        .and_then(|s| s.as_str())
        .and_then(sanitize_sensor_output)
        .map(|s| clamp_chars(&s, max_chars))
        .unwrap_or_default();
    Some(SemanticComparisonResult {
        changed,
        stagnant,
        salience,
        subject_key,
        observation,
        anchor_summary,
    })
}

fn normalize_subject_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.chars() {
        if out.len() >= 64 {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == '_' || ch == '-' || ch.is_whitespace())
            && !out.ends_with('_')
            && !out.is_empty()
        {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "scene".to_string()
    } else {
        trimmed
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Computes fast strided Rec.709 luminance, warmth ratio, and McCamy approximate CCT (Kelvin).
pub fn measure_frame_lighting(frame: &RgbFrame) -> FrameLightingSample {
    if frame.rgb.len() < 3 {
        return FrameLightingSample {
            mean_luma: 0.0,
            estimated_cct_k: 6500.0,
            warmth_ratio: 0.0,
        };
    }
    let step = (frame.rgb.len() / 3 / 1024).max(1);
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut count = 0u64;
    let mut i = 0usize;
    while i + 2 < frame.rgb.len() {
        sum_r += frame.rgb[i] as f64;
        sum_g += frame.rgb[i + 1] as f64;
        sum_b += frame.rgb[i + 2] as f64;
        count += 1;
        i += step * 3;
    }
    if count == 0 {
        return FrameLightingSample {
            mean_luma: 0.0,
            estimated_cct_k: 6500.0,
            warmth_ratio: 0.0,
        };
    }
    let inv = 1.0 / count as f64;
    let r = sum_r * inv;
    let g = sum_g * inv;
    let b = sum_b * inv;
    let mean_luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let warmth_ratio = (r - b) / (r + g + b + 1.0);

    let rn = (r / 255.0).powf(2.2);
    let gn = (g / 255.0).powf(2.2);
    let bn = (b / 255.0).powf(2.2);
    let x_tr = 0.4124 * rn + 0.3576 * gn + 0.1805 * bn;
    let y_tr = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn;
    let z_tr = 0.0193 * rn + 0.1192 * gn + 0.9505 * bn;
    let xyz_sum = x_tr + y_tr + z_tr;
    let estimated_cct_k = if xyz_sum > 1e-6 {
        let cx = x_tr / xyz_sum;
        let cy = y_tr / xyz_sum;
        let denom = 0.1858 - cy;
        if denom.abs() > 1e-4 {
            let n = (cx - 0.3320) / denom;
            let cct = 449.0 * n * n * n + 3525.0 * n * n + 6823.3 * n + 5520.33;
            if cct.is_finite() {
                cct.clamp(1500.0, 12000.0)
            } else {
                6500.0
            }
        } else {
            6500.0
        }
    } else {
        6500.0
    };

    FrameLightingSample {
        mean_luma,
        estimated_cct_k,
        warmth_ratio,
    }
}

fn structural_profile_and_centroid(
    thumb: &[f32; THUMB_W * THUMB_H],
) -> ([f32; THUMB_W * THUMB_H], (f32, f32)) {
    let n = (THUMB_W * THUMB_H) as f32;
    let mean = thumb.iter().copied().sum::<f32>() / n;
    let var = thumb
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n;
    let inv_std = 1.0 / var.sqrt().max(4.0);
    let mut norm = [0.0f32; THUMB_W * THUMB_H];
    for i in 0..norm.len() {
        norm[i] = (thumb[i] - mean) * inv_std;
    }

    let mut sum_w = 0.0f32;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;
    for y in 0..THUMB_H {
        for x in 0..THUMB_W {
            let idx = y * THUMB_W + x;
            let gx = if x + 1 < THUMB_W {
                (norm[idx + 1] - norm[idx]).abs()
            } else {
                0.0
            };
            let gy = if y + 1 < THUMB_H {
                (norm[idx + THUMB_W] - norm[idx]).abs()
            } else {
                0.0
            };
            let w = gx + gy;
            sum_w += w;
            sum_x += w * ((x as f32 + 0.5) / THUMB_W as f32);
            sum_y += w * ((y as f32 + 0.5) / THUMB_H as f32);
        }
    }
    let centroid = if sum_w > 1e-4 {
        (sum_x / sum_w, sum_y / sum_w)
    } else {
        (0.5, 0.5)
    };
    (norm, centroid)
}

fn structural_mad(a: &[f32; THUMB_W * THUMB_H], b: &[f32; THUMB_W * THUMB_H]) -> f32 {
    let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
    sum / (THUMB_W * THUMB_H) as f32
}

// ---------------------------------------------------------------------------
// Camera Physical Tracker 1: Ambient Lighting & Color Temperature Sliding Window
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct TimedLightingSample {
    at: f64,
    luma: f64,
}

#[derive(Debug, Default)]
struct AmbientLightingTracker {
    samples: VecDeque<TimedLightingSample>,
    dim_since: Option<f64>,
    dim_min_luma: f64,
    emitted_for_current_dim: bool,
}

impl AmbientLightingTracker {
    fn reset(&mut self) {
        self.samples.clear();
        self.dim_since = None;
        self.dim_min_luma = 0.0;
        self.emitted_for_current_dim = false;
    }

    fn observe(
        &mut self,
        sample: FrameLightingSample,
        user_active: bool,
        at: f64,
        spec: &SpatiotemporalSpec,
        dark_floor: f64,
    ) -> Option<SpatiotemporalObservation> {
        if !at.is_finite() || sample.mean_luma <= dark_floor {
            return None;
        }
        let cutoff = at - spec.lighting_window_secs.max(60.0);
        while let Some(front) = self.samples.front() {
            if front.at < cutoff || self.samples.len() >= spec.lighting_max_samples.max(8) {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        self.samples.push_back(TimedLightingSample {
            at,
            luma: sample.mean_luma,
        });

        let baseline_luma = self
            .samples
            .iter()
            .map(|s| s.luma)
            .fold(0.0f64, f64::max);

        let light_recovered = sample.mean_luma >= spec.lighting_recover_luma_min
            || (self.dim_since.is_some()
                && sample.mean_luma - self.dim_min_luma >= spec.lighting_light_on_jump);
        if light_recovered || !user_active {
            self.dim_since = None;
            self.dim_min_luma = 0.0;
            self.emitted_for_current_dim = false;
            return None;
        }

        let drop = baseline_luma - sample.mean_luma;
        let is_dimming = baseline_luma >= spec.lighting_bright_baseline_min
            && sample.mean_luma <= spec.lighting_dim_luma_max
            && drop >= spec.lighting_min_luma_drop;
        if !is_dimming {
            return None;
        }

        let dim_start = match self.dim_since {
            Some(t) => {
                if sample.mean_luma < self.dim_min_luma {
                    self.dim_min_luma = sample.mean_luma;
                }
                t
            }
            None => {
                self.dim_since = Some(at);
                self.dim_min_luma = sample.mean_luma;
                at
            }
        };

        let elapsed = (at - dim_start).max(0.0);
        if elapsed < spec.lighting_dim_persist_secs || self.emitted_for_current_dim {
            return None;
        }
        self.emitted_for_current_dim = true;

        let mins = (elapsed / 60.0).round().max(1.0) as u32;
        let drop_bonus = (drop / spec.salience_ambient_darkening_drop_scale.max(1.0))
            .clamp(0.0, spec.salience_ambient_darkening_drop_max);
        let salience = (spec.salience_ambient_darkening as f64 + drop_bonus) as f32;
        Some(SpatiotemporalObservation {
            domain: SenseDomain::Camera,
            kind: SpatiotemporalKind::AmbientDarkening,
            subject_key: "room_lighting".to_string(),
            cue: SpatiotemporalCue::AmbientDarkening { mins },
            elapsed_secs: elapsed,
            salience: salience.clamp(0.0, 1.0),
            care_priority: spec.care_ambient_darkening,
            detected_at: at,
            expires_at: at + spec.observation_ttl_secs,
        })
    }
}

// ---------------------------------------------------------------------------
// Camera Physical Tracker 2: Visual Stillness & Posture Persistence
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct PosturePersistenceTracker {
    seated_since: Option<f64>,
    anchor_profile: Option<[f32; THUMB_W * THUMB_H]>,
    anchor_centroid: Option<(f32, f32)>,
    last_sample_at: Option<f64>,
    break_start_at: Option<f64>,
    break_samples: usize,
    emitted_for_current_bout: bool,
}

impl PosturePersistenceTracker {
    fn reset(&mut self) {
        self.seated_since = None;
        self.anchor_profile = None;
        self.anchor_centroid = None;
        self.last_sample_at = None;
        self.break_start_at = None;
        self.break_samples = 0;
        self.emitted_for_current_bout = false;
    }

    fn reset_bout(&mut self) {
        self.seated_since = None;
        self.anchor_profile = None;
        self.anchor_centroid = None;
        self.break_start_at = None;
        self.break_samples = 0;
        self.emitted_for_current_bout = false;
    }

    fn observe(
        &mut self,
        input: &CameraPhysicalInput<'_>,
        spec: &SpatiotemporalSpec,
    ) -> (Option<SpatiotemporalObservation>, bool) {
        let at = input.at;
        if !at.is_finite() {
            return (None, false);
        }

        if let Some(prev_at) = self.last_sample_at {
            if at - prev_at > spec.posture_absence_reset_secs {
                self.reset_bout();
                self.last_sample_at = Some(at);
                return (None, true);
            }
        }
        self.last_sample_at = Some(at);

        if matches!(
            input.posture_hint,
            Some(
                PostureKind::Standing
                    | PostureKind::Lying
                    | PostureKind::LyingSide
                    | PostureKind::LyingBack
            )
        ) {
            let had_bout = self.seated_since.is_some();
            self.reset_bout();
            return (None, had_bout);
        }

        if !input.person_visible {
            let b_start = *self.break_start_at.get_or_insert(at);
            self.break_samples += 1;
            if at - b_start >= spec.posture_break_reset_secs
                || self.break_samples >= spec.posture_reset_min_samples.max(2)
            {
                let had_bout = self.seated_since.is_some();
                self.reset_bout();
                return (None, had_bout);
            }
            return (None, false);
        }

        let thumb = input.frame.to_grayscale_64x36();
        let (profile, centroid) = structural_profile_and_centroid(&thumb);

        let Some(seated_start) = self.seated_since else {
            self.seated_since = Some(at);
            self.anchor_profile = Some(profile);
            self.anchor_centroid = Some(centroid);
            self.break_start_at = None;
            self.break_samples = 0;
            return (None, false);
        };

        let struct_diff = self
            .anchor_profile
            .as_ref()
            .map(|anchor| structural_mad(anchor, &profile))
            .unwrap_or(0.0);
        let centroid_shift = self
            .anchor_centroid
            .map(|(ax, ay)| (centroid.0 - ax).hypot(centroid.1 - ay))
            .unwrap_or(0.0);

        let macro_movement = centroid_shift >= spec.posture_standup_centroid_shift
            || struct_diff >= spec.posture_standup_structural_diff;
        if macro_movement {
            let b_start = *self.break_start_at.get_or_insert(at);
            self.break_samples += 1;
            if at - b_start >= spec.posture_break_reset_secs
                || self.break_samples >= spec.posture_reset_min_samples.max(2)
            {
                self.reset_bout();
                self.seated_since = Some(at);
                self.anchor_profile = Some(profile);
                self.anchor_centroid = Some(centroid);
                return (None, true);
            }
            return (None, false);
        }

        self.break_start_at = None;
        self.break_samples = 0;

        let elapsed = (at - seated_start).max(0.0);
        if elapsed < spec.posture_sedentary_min_secs || self.emitted_for_current_bout {
            return (None, false);
        }
        self.emitted_for_current_bout = true;
        let mins = (elapsed / 60.0).round().max(1.0) as u32;
        let ratio = (elapsed / spec.posture_sedentary_min_secs.max(1.0)).clamp(1.0, 2.5);
        let salience = (spec.salience_posture_base as f64
            + spec.salience_posture_slope as f64 * (ratio - 1.0))
            .clamp(0.0, spec.salience_posture_max as f64) as f32;
        (
            Some(SpatiotemporalObservation {
                domain: SenseDomain::Camera,
                kind: SpatiotemporalKind::ProlongedStillPosture,
                subject_key: "desk_posture".to_string(),
                cue: SpatiotemporalCue::ProlongedStillPosture { mins },
                elapsed_secs: elapsed,
                salience,
                care_priority: spec.care_posture,
                detected_at: at,
                expires_at: at + spec.observation_ttl_secs,
            }),
            false,
        )
    }

    fn current_seated_secs(&self, now: f64) -> f64 {
        self.seated_since
            .map(|t| (now - t).max(0.0))
            .unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------
// Bounded In-Memory Semantic Checkpoint Ring (Zero Disk Persistence, Zero NLP)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SemanticAnchor {
    at: f64,
    summary: String,
}

#[derive(Debug, Default)]
struct SemanticCheckpointRing {
    anchors: VecDeque<SemanticAnchor>,
    last_checkpoint_at: Option<f64>,
}

impl SemanticCheckpointRing {
    fn reset(&mut self) {
        self.anchors.clear();
        self.last_checkpoint_at = None;
    }

    fn prune(&mut self, now: f64, spec: &SpatiotemporalSpec) {
        let cutoff = now - spec.semantic_max_anchor_age_secs.max(600.0);
        while let Some(front) = self.anchors.front() {
            if front.at < cutoff || self.anchors.len() > spec.max_semantic_anchors.max(2) {
                self.anchors.pop_front();
            } else {
                break;
            }
        }
    }

    fn due_for_checkpoint(&self, now: f64, spec: &SpatiotemporalSpec) -> bool {
        match self.last_checkpoint_at {
            None => true,
            Some(prev) => now - prev >= spec.checkpoint_interval_secs.max(1.0),
        }
    }

    fn push_anchor(&mut self, at: f64, summary: String, spec: &SpatiotemporalSpec) {
        let clean = clamp_chars(summary.trim(), spec.max_anchor_chars.max(32));
        if clean.is_empty() {
            return;
        }
        self.prune(at, spec);
        while self.anchors.len() >= spec.max_semantic_anchors.max(2) {
            self.anchors.pop_front();
        }
        self.anchors.push_back(SemanticAnchor { at, summary: clean });
        self.last_checkpoint_at = Some(at);
    }

    fn oldest_anchor_age(&self, now: f64) -> Option<f64> {
        self.anchors.front().map(|a| (now - a.at).max(0.0))
    }

    fn build_comparison_prompt(
        &self,
        domain: SenseDomain,
        now: f64,
        current_hint: &str,
        spec: &SpatiotemporalSpec,
    ) -> String {
        let her = wife_i18n::global().her();
        let lang_code = her.lang().code();
        let take_n = spec.max_comparison_anchors.max(1);
        let mut lines = Vec::with_capacity(self.anchors.len().min(take_n) + 6);
        if domain == SenseDomain::Camera {
            let cam_fmt = her
                .text(wife_i18n::PromptKey::VisionCueCameraFmt)
                .into_string();
            lines.push(cam_fmt);
        } else {
            lines.push(
                "Be concise and factual; report only directly observed evidence without preamble or speculation."
                    .to_string(),
            );
        }
        lines.push(format!(
            "Compare the current {} observation against the earlier timestamped in-memory anchors below.",
            domain.as_str()
        ));
        lines.push(format!(
            "Report in language `{lang_code}` as strict JSON with keys: changed (bool), stagnant (bool), salience (0.0-1.0), subject_key (short snake_case ASCII identifier for the main persistent/changed subject), observation (terse neutral factual state/duration delta in `{lang_code}` with zero action directives or advice), anchor_summary (concise factual summary of current state)."
        ));
        lines.push("Earlier timestamped anchors:".to_string());
        for anchor in self.anchors.iter().take(take_n) {
            let mins = ((now - anchor.at).max(0.0) / 60.0).round() as u32;
            lines.push(format!("- [{}m ago] {}", mins, anchor.summary));
        }
        if !current_hint.trim().is_empty() {
            lines.push(format!("Current observation hint: {}", current_hint.trim()));
        }
        lines.join("\n")
    }
}

// ---------------------------------------------------------------------------
// Per-Domain Behavioral & Numeric Persistence Trackers (Remaining 7 Domains)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct DomainBehavioralTrackers {
    desktop_session_start: Option<f64>,
    desktop_dwell_emitted: bool,
    pc_audio_had_active: bool,
    pc_audio_active_kind: Option<AudioKind>,
    pc_audio_silence_since: Option<f64>,
    pc_audio_silence_emitted: bool,
    ambient_is_active_sound: bool,
    ambient_fatigue_times: VecDeque<f64>,
    mic_fatigue_times: VecDeque<f64>,
    mobile_dark_room_since: Option<f64>,
    mobile_dark_room_emitted: bool,
    mobile_hr_had_calm: bool,
    mobile_hr_elevated_since: Option<f64>,
    mobile_hr_drift_emitted: bool,
    mobile_still_posture_since: Option<f64>,
    mobile_still_posture_emitted: bool,
    game_session_start: Option<f64>,
    game_marathon_emitted: bool,
}

impl DomainBehavioralTrackers {
    fn clear_domain(&mut self, domain: SenseDomain) {
        match domain {
            SenseDomain::DesktopOs => {
                self.desktop_session_start = None;
                self.desktop_dwell_emitted = false;
            }
            SenseDomain::PcAudio => {
                self.pc_audio_had_active = false;
                self.pc_audio_active_kind = None;
                self.pc_audio_silence_since = None;
                self.pc_audio_silence_emitted = false;
            }
            SenseDomain::Ambient => {
                self.ambient_is_active_sound = false;
                self.ambient_fatigue_times.clear();
            }
            SenseDomain::MicVoice => {
                self.mic_fatigue_times.clear();
            }
            SenseDomain::Mobile => {
                self.mobile_dark_room_since = None;
                self.mobile_dark_room_emitted = false;
                self.mobile_hr_had_calm = false;
                self.mobile_hr_elevated_since = None;
                self.mobile_hr_drift_emitted = false;
                self.mobile_still_posture_since = None;
                self.mobile_still_posture_emitted = false;
            }
            SenseDomain::GameWorld => {
                self.game_session_start = None;
                self.game_marathon_emitted = false;
            }
            SenseDomain::Camera | SenseDomain::Screen => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Cross-Modal SpatiotemporalWorld
// ---------------------------------------------------------------------------

struct SpatiotemporalInner {
    spec: SpatiotemporalSpec,
    dark_luma_threshold: f64,
    channels: HashMap<SenseSlotId, ChannelTemporalState>,
    camera_lighting: AmbientLightingTracker,
    camera_posture: PosturePersistenceTracker,
    semantic_rings: HashMap<SenseDomain, SemanticCheckpointRing>,
    behavioral: DomainBehavioralTrackers,
    active_observations: HashMap<(SenseDomain, String), SpatiotemporalObservation>,
    cooldowns: HashMap<(SenseDomain, String), f64>,
}

/// Lock-free 16-channel scalar feed bridging Layer 2a `SpatiotemporalWorld` to the 20Hz
/// `wife-continuous::ContinuousMindEngine` without taking `RwLock` or allocating heap memory.
pub struct ContinuousScalarFeed {
    values: [AtomicU32; NUM_CHANNELS],
    obs_mask: AtomicU32,
    last_updated_bits: AtomicU64,
}

impl Default for ContinuousScalarFeed {
    fn default() -> Self {
        Self::new()
    }
}

impl ContinuousScalarFeed {
    pub fn new() -> Self {
        Self {
            values: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
            obs_mask: AtomicU32::new(0),
            last_updated_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }

    #[inline]
    pub fn publish(&self, channel: ChannelId, value: f32, at: f64) {
        if !value.is_finite() {
            return;
        }
        let idx = channel.index();
        self.values[idx].store(value.to_bits(), Ordering::Release);
        self.obs_mask.fetch_or(1u32 << idx, Ordering::Release);
        if at.is_finite() {
            self.last_updated_bits.store(at.to_bits(), Ordering::Release);
        }
    }

    #[inline]
    pub fn clear_channel(&self, channel: ChannelId) {
        let idx = channel.index();
        self.values[idx].store(0.0f32.to_bits(), Ordering::Release);
        self.obs_mask.fetch_and(!(1u32 << idx), Ordering::Release);
    }

    pub fn clear_domain(&self, domain: SenseDomain) {
        match domain {
            SenseDomain::Camera => {
                self.clear_channel(ChannelId::CameraLuma);
                self.clear_channel(ChannelId::CameraMotion);
                self.clear_channel(ChannelId::CameraThirdPerson);
            }
            SenseDomain::Screen => self.clear_channel(ChannelId::ScreenActivity),
            SenseDomain::PcAudio => self.clear_channel(ChannelId::PcAudioEnergy),
            SenseDomain::Ambient => {
                self.clear_channel(ChannelId::AmbientCough);
                self.clear_channel(ChannelId::AmbientSigh);
                self.clear_channel(ChannelId::AmbientNoiseFloor);
            }
            SenseDomain::MicVoice => {
                self.clear_channel(ChannelId::MicVad);
                self.clear_channel(ChannelId::MicRms);
                self.clear_channel(ChannelId::MicPitchNorm);
            }
            SenseDomain::DesktopOs => {
                self.clear_channel(ChannelId::DesktopHidRate);
                self.clear_channel(ChannelId::UserPresence);
            }
            SenseDomain::Mobile => self.clear_channel(ChannelId::HrNorm),
            SenseDomain::GameWorld => {}
        }
    }

    /// Snapshot and consume the observed-channel mask atomically (zero locks, zero allocations).
    pub fn take_snapshot(&self) -> ContinuousScalarSnapshot {
        let mask_bits = self.obs_mask.swap(0, Ordering::AcqRel);
        let mut x_obs = [0.0f32; NUM_CHANNELS];
        let mut obs_mask = [0.0f32; NUM_CHANNELS];
        for i in 0..NUM_CHANNELS {
            if (mask_bits & (1u32 << i)) != 0 {
                let v = f32::from_bits(self.values[i].load(Ordering::Acquire));
                if v.is_finite() {
                    x_obs[i] = v;
                    obs_mask[i] = 1.0;
                }
            }
        }
        let at = f64::from_bits(self.last_updated_bits.load(Ordering::Acquire));
        ContinuousScalarSnapshot { x_obs, obs_mask, at }
    }

    /// Peek current scalar values and mask without clearing pending observation bits.
    pub fn peek_snapshot(&self) -> ContinuousScalarSnapshot {
        let mask_bits = self.obs_mask.load(Ordering::Acquire);
        let mut x_obs = [0.0f32; NUM_CHANNELS];
        let mut obs_mask = [0.0f32; NUM_CHANNELS];
        for i in 0..NUM_CHANNELS {
            let v = f32::from_bits(self.values[i].load(Ordering::Acquire));
            if v.is_finite() {
                x_obs[i] = v;
            }
            if (mask_bits & (1u32 << i)) != 0 {
                obs_mask[i] = 1.0;
            }
        }
        let at = f64::from_bits(self.last_updated_bits.load(Ordering::Acquire));
        ContinuousScalarSnapshot { x_obs, obs_mask, at }
    }
}

/// Zero-allocation scalar frame returned by `SpatiotemporalWorld::take_continuous_scalars`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousScalarSnapshot {
    pub x_obs: [f32; NUM_CHANNELS],
    pub obs_mask: [f32; NUM_CHANNELS],
    pub at: f64,
}

/// Thread-safe unified cross-modal spatiotemporal state buffer integrated into `LiveWorld`.
pub struct SpatiotemporalWorld {
    inner: RwLock<SpatiotemporalInner>,
    scalars: ContinuousScalarFeed,
}

impl Default for SpatiotemporalWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatiotemporalWorld {
    pub fn new() -> Self {
        let services = ServicesSpec::global();
        Self::with_spec(
            services.spatiotemporal.clone(),
            services.camera.dark_luma_threshold,
        )
    }

    pub fn with_spec(spec: SpatiotemporalSpec, dark_luma_threshold: f64) -> Self {
        Self {
            inner: RwLock::new(SpatiotemporalInner {
                spec,
                dark_luma_threshold,
                channels: HashMap::new(),
                camera_lighting: AmbientLightingTracker::default(),
                camera_posture: PosturePersistenceTracker::default(),
                semantic_rings: HashMap::new(),
                behavioral: DomainBehavioralTrackers::default(),
                active_observations: HashMap::new(),
                cooldowns: HashMap::new(),
            }),
            scalars: ContinuousScalarFeed::new(),
        }
    }

    /// Lock-free read-and-clear of the latest 16D continuous sensory scalar frame.
    pub fn take_continuous_scalars(&self) -> ContinuousScalarSnapshot {
        self.scalars.take_snapshot()
    }

    /// Lock-free peek of the latest 16D continuous sensory scalar frame.
    pub fn peek_continuous_scalars(&self) -> ContinuousScalarSnapshot {
        self.scalars.peek_snapshot()
    }

    /// Lock-free direct scalar publish for high-frequency senses (mic VAD/RMS, TTS progress).
    pub fn publish_continuous_scalar(&self, channel: ChannelId, value: f32, at: f64) {
        self.scalars.publish(channel, value, at);
    }

    pub fn spec(&self) -> SpatiotemporalSpec {
        self.inner.read().spec.clone()
    }

    pub fn channel_state(&self, slot: SenseSlotId) -> Option<ChannelTemporalState> {
        self.inner.read().channels.get(&slot).cloned()
    }

    /// Advances clock-driven persistence timers and returns all active, non-expired, non-cooldown
    /// spatiotemporal observations sorted by descending salience.
    pub fn active_observations(&self, now: f64) -> Vec<SpatiotemporalObservation> {
        let mut st = self.inner.write();
        if now.is_finite() {
            let _ = advance_clock_locked(&mut st, now);
        }
        st.active_observations
            .retain(|_, obs| obs.expires_at >= now);
        let mut out: Vec<SpatiotemporalObservation> = st
            .active_observations
            .iter()
            .filter(|(key, _)| !is_key_in_cooldown(&st.cooldowns, key, now))
            .map(|(_, obs)| obs.clone())
            .collect();
        out.sort_by(|a, b| {
            b.salience
                .total_cmp(&a.salience)
                .then_with(|| b.detected_at.total_cmp(&a.detected_at))
        });
        out
    }

    pub fn is_in_cooldown(&self, domain: SenseDomain, subject_key: &str, now: f64) -> bool {
        let key = (domain, normalize_subject_key(subject_key));
        is_key_in_cooldown(&self.inner.read().cooldowns, &key, now)
    }

    /// Marks an observation as delivered AFTER turn completion, engaging multi-hour cooldown.
    pub fn mark_delivered(&self, domain: SenseDomain, subject_key: &str, now: f64) {
        let mut st = self.inner.write();
        let key = (domain, normalize_subject_key(subject_key));
        let cd = cooldown_for_domain(&st.spec, domain, &key.1);
        st.cooldowns.insert(key.clone(), now + cd);
        st.active_observations.remove(&key);
    }

    /// Resets queued observations and delivery cooldowns (used on character switch so cooldowns
    /// never leak across distinct companion characters).
    pub fn reset_observations_and_cooldowns(&self) {
        let mut st = self.inner.write();
        st.active_observations.clear();
        st.cooldowns.clear();
    }

    /// Production heartbeat for `ScreenSense` when a poll is skipped as `"static_frame"`.
    pub fn note_screen_static(&self, at: f64) -> Vec<SpatiotemporalObservation> {
        if !at.is_finite() {
            return Vec::new();
        }
        let mut st = self.inner.write();
        for slot in [SenseSlotId::ScreenVision, SenseSlotId::ScreenOcr] {
            if let Some(ch) = st.channels.get_mut(&slot) {
                if at >= ch.last_seen_at {
                    ch.last_seen_at = at;
                    ch.unchanged_secs = (at - ch.last_changed_at).max(0.0);
                }
            }
        }
        advance_screen_locked(&mut st, at)
    }

    /// Production heartbeat for `GameWorldSense` when a live addon snapshot has zero field deltas.
    pub fn note_game_unchanged(&self, at: f64) -> Vec<SpatiotemporalObservation> {
        if !at.is_finite() {
            return Vec::new();
        }
        let mut st = self.inner.write();
        if let Some(ch) = st.channels.get_mut(&SenseSlotId::AddonState) {
            if at >= ch.last_seen_at {
                ch.last_seen_at = at;
                ch.unchanged_secs = (at - ch.last_changed_at).max(0.0);
            }
        }
        advance_game_locked(&mut st, at)
    }

    /// Production heartbeat for `PcAudioSense` when loopback capture is silent (`Ok(None)` or
    /// below-threshold silence frames / CED `AudioKind::Silence`).
    pub fn note_pc_audio_silence(&self, at: f64) -> Vec<SpatiotemporalObservation> {
        if !at.is_finite() {
            return Vec::new();
        }
        let mut st = self.inner.write();
        st.active_observations
            .remove(&(SenseDomain::PcAudio, "audio_loop".to_string()));
        st.behavioral.pc_audio_active_kind = Some(AudioKind::Silence);
        if st.behavioral.pc_audio_had_active {
            st.behavioral.pc_audio_silence_since.get_or_insert(at);
        }
        advance_pc_audio_locked(&mut st, at)
    }

    /// Resets `DesktopContinuousDwell` and `ScreenStagnation` when the desktop OS detects
    /// the user stepped away / went idle, preventing ghost alerts in an empty room.
    pub fn note_desktop_away(&self) {
        self.scalars.publish(ChannelId::UserPresence, 0.0, 0.0);
        self.scalars.clear_channel(ChannelId::ScreenActivity);
        self.scalars.clear_channel(ChannelId::DesktopHidRate);
        let mut st = self.inner.write();
        st.behavioral.desktop_session_start = None;
        st.behavioral.desktop_dwell_emitted = false;
        st.active_observations
            .remove(&(SenseDomain::DesktopOs, "desktop_dwell".to_string()));
        st.channels.remove(&SenseSlotId::ScreenVision);
        st.channels.remove(&SenseSlotId::ScreenOcr);
        st.active_observations
            .remove(&(SenseDomain::Screen, "screen_stagnation".to_string()));
    }

    /// Marks steady ambient background sound inactive when a capture window contains no steady
    /// ambient background sound (e.g. speech-only or transition to quiet).
    pub fn note_ambient_inactive(&self) {
        let mut st = self.inner.write();
        st.behavioral.ambient_is_active_sound = false;
        st.active_observations
            .remove(&(SenseDomain::Ambient, "ambient_sound".to_string()));
    }

    /// Clears all state, anchors, and observations for a disabled/revoked domain (zero leak).
    pub fn clear_domain(&self, domain: SenseDomain) {
        self.scalars.clear_domain(domain);
        let mut st = self.inner.write();
        st.channels.retain(|slot, _| domain_for_slot(*slot) != Some(domain));
        if domain == SenseDomain::Camera {
            st.camera_lighting.reset();
            st.camera_posture.reset();
        }
        st.semantic_rings.remove(&domain);
        st.behavioral.clear_domain(domain);
        st.active_observations.retain(|(d, _), _| *d != domain);
        st.cooldowns.retain(|(d, _), _| *d != domain);
    }

    /// Clears a single slot's temporal state, corresponding tracker/observations, AND cooldowns.
    pub fn clear_slot(&self, slot: SenseSlotId) {
        clear_slot_scalars(&self.scalars, slot);
        let mut st = self.inner.write();
        st.channels.remove(&slot);
        match slot {
            SenseSlotId::CameraScene | SenseSlotId::MicroExpr => {
                if !st.channels.contains_key(&SenseSlotId::CameraScene) {
                    st.camera_lighting.reset();
                    st.camera_posture.reset();
                    st.semantic_rings.remove(&SenseDomain::Camera);
                    st.active_observations
                        .retain(|(d, _), _| *d != SenseDomain::Camera);
                    st.cooldowns.retain(|(d, _), _| *d != SenseDomain::Camera);
                }
            }
            SenseSlotId::ScreenVision | SenseSlotId::ScreenOcr | SenseSlotId::ScreenDelta => {
                if !st.channels.contains_key(&SenseSlotId::ScreenVision)
                    && !st.channels.contains_key(&SenseSlotId::ScreenOcr)
                {
                    st.semantic_rings.remove(&SenseDomain::Screen);
                    st.active_observations
                        .retain(|(d, _), _| *d != SenseDomain::Screen);
                    st.cooldowns.retain(|(d, _), _| *d != SenseDomain::Screen);
                }
            }
            SenseSlotId::FgWindow | SenseSlotId::PcRhythm => {
                if !st.channels.contains_key(&SenseSlotId::FgWindow)
                    && !st.channels.contains_key(&SenseSlotId::PcRhythm)
                {
                    st.behavioral.clear_domain(SenseDomain::DesktopOs);
                    st.active_observations
                        .retain(|(d, _), _| *d != SenseDomain::DesktopOs);
                    st.cooldowns.retain(|(d, _), _| *d != SenseDomain::DesktopOs);
                }
            }
            SenseSlotId::PcAudio => {
                st.behavioral.clear_domain(SenseDomain::PcAudio);
                st.semantic_rings.remove(&SenseDomain::PcAudio);
                st.active_observations
                    .retain(|(d, _), _| *d != SenseDomain::PcAudio);
                st.cooldowns.retain(|(d, _), _| *d != SenseDomain::PcAudio);
            }
            SenseSlotId::AmbientSound => {
                st.behavioral.ambient_is_active_sound = false;
                let key = (SenseDomain::Ambient, "ambient_sound".to_string());
                st.active_observations.remove(&key);
                st.cooldowns.remove(&key);
            }
            SenseSlotId::VocalEvent => {
                st.behavioral.ambient_fatigue_times.clear();
                let key = (SenseDomain::Ambient, "vocal_fatigue_cluster".to_string());
                st.active_observations.remove(&key);
                st.cooldowns.remove(&key);
            }
            SenseSlotId::VoiceProsody => {
                st.behavioral.mic_fatigue_times.clear();
                let key = (SenseDomain::MicVoice, "voice_fatigue".to_string());
                st.active_observations.remove(&key);
                st.cooldowns.remove(&key);
            }
            SenseSlotId::PhoneNight => {
                st.behavioral.mobile_dark_room_since = None;
                st.behavioral.mobile_dark_room_emitted = false;
                let key = (SenseDomain::Mobile, "mobile_dark_room".to_string());
                st.active_observations.remove(&key);
                st.cooldowns.remove(&key);
            }
            SenseSlotId::Hr => {
                st.behavioral.mobile_hr_had_calm = false;
                st.behavioral.mobile_hr_elevated_since = None;
                st.behavioral.mobile_hr_drift_emitted = false;
                let key = (SenseDomain::Mobile, "mobile_hr_drift".to_string());
                st.active_observations.remove(&key);
                st.cooldowns.remove(&key);
            }
            SenseSlotId::HeadPosture | SenseSlotId::Motion => {
                st.behavioral.mobile_still_posture_since = None;
                st.behavioral.mobile_still_posture_emitted = false;
                let key = (SenseDomain::Mobile, "mobile_posture".to_string());
                st.active_observations.remove(&key);
                st.cooldowns.remove(&key);
            }
            SenseSlotId::AddonState => {
                st.behavioral.clear_domain(SenseDomain::GameWorld);
                st.semantic_rings.remove(&SenseDomain::GameWorld);
                st.active_observations
                    .retain(|(d, _), _| *d != SenseDomain::GameWorld);
                st.cooldowns.retain(|(d, _), _| *d != SenseDomain::GameWorld);
            }
            _ => {}
        }
    }

    /// Enforces fine-grained per-capability gates immediately across all 8 domains.
    pub fn apply_capabilities(&self, caps: &CapabilitySet) {
        if !caps.is_enabled(CapabilityId::Camera) {
            self.clear_domain(SenseDomain::Camera);
        }
        if !caps.is_enabled(CapabilityId::ScreenVision) {
            self.clear_domain(SenseDomain::Screen);
        }
        if !caps.is_enabled(CapabilityId::ScreenText) {
            self.clear_slot(SenseSlotId::ScreenOcr);
        }
        if !caps.is_enabled(CapabilityId::AmbientAudio) {
            self.clear_domain(SenseDomain::Ambient);
            self.clear_domain(SenseDomain::PcAudio);
        }
        if !caps.is_enabled(CapabilityId::HeartRate) {
            self.clear_slot(SenseSlotId::Hr);
        }
        if !caps.is_enabled(CapabilityId::MotionHead) {
            for slot in [
                SenseSlotId::Motion,
                SenseSlotId::HeadPosture,
                SenseSlotId::HeadGesture,
                SenseSlotId::HeadTurn,
                SenseSlotId::HeadMicro,
                SenseSlotId::MovingAway,
                SenseSlotId::StairsClimbed,
            ] {
                self.clear_slot(slot);
            }
        }
        if !caps.is_enabled(CapabilityId::DeviceState) {
            for slot in [
                SenseSlotId::PhonePowerFocus,
                SenseSlotId::Earbud,
                SenseSlotId::PhoneNight,
            ] {
                self.clear_slot(slot);
            }
        }
        if !caps.is_enabled(CapabilityId::HealthSleep) {
            for slot in [SenseSlotId::SleepRest, SenseSlotId::Steps, SenseSlotId::Workout] {
                self.clear_slot(slot);
            }
        }
    }

    pub fn camera_seated_secs(&self, now: f64) -> f64 {
        self.inner.read().camera_posture.current_seated_secs(now)
    }

    /// Ingests any `LiveWorld::set_slot` update and runs unified cross-modal persistence/change
    /// detection across all 8 domains. Returns newly triggered observations.
    pub fn record_slot_update(
        &self,
        slot: SenseSlotId,
        value: &SlotValue,
        at: f64,
    ) -> Vec<SpatiotemporalObservation> {
        if !at.is_finite() {
            return Vec::new();
        }
        let Some(domain) = domain_for_slot(slot) else {
            return Vec::new();
        };

        let (sig, summary) = slot_signature_and_summary(slot, value);
        let mut st = self.inner.write();
        let changed_now = {
            let entry = st
                .channels
                .entry(slot)
                .or_insert_with(|| ChannelTemporalState {
                    domain,
                    channel: format!("{slot:?}"),
                    first_observed_at: at,
                    last_changed_at: at,
                    last_seen_at: at,
                    unchanged_secs: 0.0,
                    change_count: 0,
                    signature: sig,
                    latest_summary: summary.clone(),
                });
            if at < entry.last_seen_at {
                false
            } else if entry.signature == sig {
                entry.last_seen_at = at;
                entry.unchanged_secs = (at - entry.last_changed_at).max(0.0);
                false
            } else {
                entry.signature = sig;
                entry.last_changed_at = at;
                entry.last_seen_at = at;
                entry.unchanged_secs = 0.0;
                entry.change_count = entry.change_count.saturating_add(1);
                entry.latest_summary = summary.clone();
                true
            }
        };

        let ctx = SlotUpdateContext {
            slot,
            value,
            changed_now,
            at,
        };
        let mut emitted = Vec::new();
        evaluate_slot_persistence(&mut st, &ctx, &mut emitted);
        drop(st);
        publish_slot_scalars(&self.scalars, slot, value, changed_now, at);
        emitted
    }

    /// Ingests physical camera frame telemetry (luminance/CCT + illumination-invariant posture)
    /// without persisting frames to disk. Returns newly triggered observations.
    pub fn observe_camera_frame(
        &self,
        input: &CameraPhysicalInput<'_>,
    ) -> Vec<SpatiotemporalObservation> {
        let mut st = self.inner.write();
        let spec = st.spec.clone();
        let dark_floor = st.dark_luma_threshold;
        let mut emitted = Vec::new();

        let lighting = measure_frame_lighting(input.frame);
        self.scalars.publish(
            ChannelId::CameraLuma,
            (lighting.mean_luma as f32 / 255.0).clamp(0.0, 1.0),
            input.at,
        );
        self.scalars.publish(
            ChannelId::UserPresence,
            if input.person_visible || input.user_active { 1.0 } else { 0.0 },
            input.at,
        );
        let was_dim = st.camera_lighting.dim_since.is_some();
        if let Some(obs) = st
            .camera_lighting
            .observe(lighting, input.user_active, input.at, &spec, dark_floor)
        {
            if register_observation(&mut st, obs.clone(), input.at) {
                emitted.push(obs);
            }
        } else if was_dim && st.camera_lighting.dim_since.is_none() {
            st.active_observations
                .remove(&(SenseDomain::Camera, "room_lighting".to_string()));
        }

        let (posture_obs, bout_reset) = st.camera_posture.observe(input, &spec);
        if bout_reset {
            st.active_observations
                .remove(&(SenseDomain::Camera, "desk_posture".to_string()));
        }
        if let Some(obs) = posture_obs {
            if register_observation(&mut st, obs.clone(), input.at) {
                emitted.push(obs);
            }
        }

        emitted
    }

    /// Runs a low-frequency in-memory semantic checkpoint comparison for camera frames via
    /// `ImageSemantic::describe_rgb_with_schema`. Zero regex, zero keyword tables, zero disk I/O.
    pub fn evaluate_camera_semantic_checkpoint(
        &self,
        input: &CameraSemanticCheckpointInput<'_>,
    ) -> Result<Option<SpatiotemporalObservation>> {
        let (prompt_opt, elapsed_anchor) =
            self.prepare_semantic_checkpoint(SenseDomain::Camera, input.current_description, input.at);
        let Some(prompt) = prompt_opt else {
            return Ok(None);
        };
        let raw = input.vlm.describe_rgb_with_schema(
            input.frame,
            &prompt,
            spatiotemporal_comparison_schema(),
        )?;
        self.finish_semantic_checkpoint(
            SenseDomain::Camera,
            &raw,
            elapsed_anchor,
            input.at,
        )
    }

    /// Runs a low-frequency in-memory semantic checkpoint comparison for text-based domains
    /// (`Screen`, `PcAudio`, `GameWorld`) via `TextCondenser::analyze_json_with_schema`.
    pub fn evaluate_text_semantic_checkpoint(
        &self,
        input: &TextSemanticCheckpointInput<'_>,
    ) -> Result<Option<SpatiotemporalObservation>> {
        let (prompt_opt, elapsed_anchor) =
            self.prepare_semantic_checkpoint(input.domain, input.current_summary, input.at);
        let Some(prompt) = prompt_opt else {
            return Ok(None);
        };
        let raw = input.condenser.analyze_json_with_schema(
            &prompt,
            spatiotemporal_comparison_schema(),
            input.cancel,
        )?;
        self.finish_semantic_checkpoint(
            input.domain,
            &raw,
            elapsed_anchor,
            input.at,
        )
    }

    /// Runs a low-frequency in-memory semantic checkpoint comparison for audio domains
    /// (`Ambient`, `PcAudio`) via `AudioUnderstander`.
    pub fn evaluate_audio_semantic_checkpoint(
        &self,
        input: &AudioSemanticCheckpointInput<'_>,
    ) -> Result<Option<SpatiotemporalObservation>> {
        let (prompt_opt, elapsed_anchor) =
            self.prepare_semantic_checkpoint(input.domain, input.current_summary, input.at);
        let Some(prompt) = prompt_opt else {
            return Ok(None);
        };
        let raw = input.understander.understand_audio_pcm16k_with_schema(
            input.samples_16k,
            &prompt,
            spatiotemporal_comparison_schema(),
        )?;
        self.finish_semantic_checkpoint(
            input.domain,
            &raw,
            elapsed_anchor,
            input.at,
        )
    }

    fn prepare_semantic_checkpoint(
        &self,
        domain: SenseDomain,
        current_summary: &str,
        at: f64,
    ) -> (Option<String>, f64) {
        let mut st = self.inner.write();
        let spec = st.spec.clone();
        let ring = st.semantic_rings.entry(domain).or_default();
        ring.prune(at, &spec);
        if !ring.due_for_checkpoint(at, &spec) {
            return (None, 0.0);
        }
        let oldest = ring.oldest_anchor_age(at);
        if oldest.is_some_and(|age| age >= spec.semantic_stagnation_min_secs) {
            let prompt = ring.build_comparison_prompt(domain, at, current_summary, &spec);
            (Some(prompt), oldest.unwrap_or(0.0))
        } else {
            ring.push_anchor(at, current_summary.to_string(), &spec);
            (None, 0.0)
        }
    }

    fn finish_semantic_checkpoint(
        &self,
        domain: SenseDomain,
        raw: &str,
        elapsed_anchor: f64,
        at: f64,
    ) -> Result<Option<SpatiotemporalObservation>> {
        let parsed = parse_semantic_comparison(raw).ok_or_else(|| {
            anyhow::anyhow!(
                "invalid spatiotemporal semantic comparison JSON for {:?}",
                domain
            )
        })?;
        let mut st = self.inner.write();
        let spec = st.spec.clone();
        let anchor_text = parsed.anchor_summary.trim().to_string();
        if anchor_text.is_empty() {
            anyhow::bail!(
                "spatiotemporal semantic comparison returned empty anchor_summary for {:?}",
                domain
            );
        }

        if parsed.changed {
            st.active_observations
                .remove(&(domain, parsed.subject_key.clone()));
            let ring = st.semantic_rings.entry(domain).or_default();
            ring.reset();
            ring.push_anchor(at, anchor_text, &spec);

            if parsed.salience >= spec.semantic_min_salience && !parsed.observation.is_empty() {
                let obs = SpatiotemporalObservation {
                    domain,
                    kind: SpatiotemporalKind::SemanticChange,
                    subject_key: parsed.subject_key,
                    cue: SpatiotemporalCue::SemanticObservation {
                        text: parsed.observation,
                    },
                    elapsed_secs: elapsed_anchor,
                    salience: parsed.salience,
                    care_priority: spec.care_semantic_change,
                    detected_at: at,
                    expires_at: at + spec.observation_ttl_secs,
                };
                if register_observation(&mut st, obs.clone(), at) {
                    return Ok(Some(obs));
                }
            }
            return Ok(None);
        }

        st.semantic_rings
            .entry(domain)
            .or_default()
            .push_anchor(at, anchor_text, &spec);

        if parsed.stagnant
            && elapsed_anchor >= spec.semantic_stagnation_min_secs
            && parsed.salience >= spec.semantic_min_salience
            && !parsed.observation.is_empty()
        {
            let obs = SpatiotemporalObservation {
                domain,
                kind: SpatiotemporalKind::SemanticPersistence,
                subject_key: parsed.subject_key,
                cue: SpatiotemporalCue::SemanticObservation {
                    text: parsed.observation,
                },
                elapsed_secs: elapsed_anchor,
                salience: parsed.salience,
                care_priority: spec.care_semantic_persistence,
                detected_at: at,
                expires_at: at + spec.observation_ttl_secs,
            };
            if register_observation(&mut st, obs.clone(), at) {
                return Ok(Some(obs));
            }
        }
        Ok(None)
    }
}

fn is_key_in_cooldown(
    cooldowns: &HashMap<(SenseDomain, String), f64>,
    key: &(SenseDomain, String),
    now: f64,
) -> bool {
    cooldowns.get(key).is_some_and(|&until| now < until)
}

fn cooldown_for_domain(spec: &SpatiotemporalSpec, domain: SenseDomain, subject_key: &str) -> f64 {
    match (domain, subject_key) {
        (SenseDomain::Camera, "room_lighting") => spec.lighting_cooldown_secs,
        (SenseDomain::Camera, "desk_posture") => spec.posture_cooldown_secs,
        (SenseDomain::Camera, _) => spec.semantic_cooldown_secs,
        (SenseDomain::Screen, _) => spec.screen_cooldown_secs,
        (SenseDomain::DesktopOs, _) => spec.desktop_cooldown_secs,
        (SenseDomain::PcAudio, _) => spec.pc_audio_cooldown_secs,
        (SenseDomain::Ambient, _) => spec.ambient_cooldown_secs,
        (SenseDomain::MicVoice, _) => spec.mic_cooldown_secs,
        (SenseDomain::Mobile, _) => spec.mobile_cooldown_secs,
        (SenseDomain::GameWorld, _) => spec.game_cooldown_secs,
    }
}

fn register_observation(
    st: &mut SpatiotemporalInner,
    obs: SpatiotemporalObservation,
    now: f64,
) -> bool {
    let key = (obs.domain, normalize_subject_key(&obs.subject_key));
    if is_key_in_cooldown(&st.cooldowns, &key, now) {
        return false;
    }
    if st.active_observations.contains_key(&key) {
        st.active_observations.insert(key, obs);
        return false;
    }
    st.active_observations.insert(key, obs);
    true
}

fn slot_signature_and_summary(slot: SenseSlotId, value: &SlotValue) -> (u64, String) {
    let serialized = serde_json::to_string(value).unwrap_or_else(|_| format!("{slot:?}"));
    let sig = fnv1a_64(serialized.as_bytes());
    let summary = match value {
        SlotValue::FgWindow { app, title } => format!("{app}: {title}"),
        SlotValue::ScreenVision { description } => description.clone(),
        SlotValue::ScreenOcr { text } => clamp_chars(text, 160),
        SlotValue::MediaPlaying { app, title } => format!("{app}: {title}"),
        SlotValue::PcAudio { content, .. } => clamp_chars(content, 160),
        SlotValue::CameraScene { description } => description.clone(),
        SlotValue::AddonState(entries) => {
            let joined = entries
                .values()
                .map(|e| e.summary.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            clamp_chars(&joined, 160)
        }
        SlotValue::AddonEvents(events) => {
            let joined = events
                .iter()
                .map(|e| e.text.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            clamp_chars(&joined, 160)
        }
        SlotValue::AddonActionReceipts(receipts) => {
            let joined = receipts
                .iter()
                .map(|r| r.summary.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            clamp_chars(&joined, 160)
        }
        _ => format!("{slot:?}"),
    };
    (sig, summary)
}

fn advance_clock_locked(st: &mut SpatiotemporalInner, now: f64) -> Vec<SpatiotemporalObservation> {
    let mut emitted = Vec::new();
    emitted.extend(advance_screen_locked(st, now));
    emitted.extend(advance_desktop_locked(st, now));
    emitted.extend(advance_pc_audio_locked(st, now));
    emitted.extend(advance_ambient_locked(st, now));
    emitted.extend(advance_mobile_locked(st, now));
    emitted.extend(advance_game_locked(st, now));
    emitted
}

fn advance_screen_locked(st: &mut SpatiotemporalInner, now: f64) -> Vec<SpatiotemporalObservation> {
    let spec = st.spec.clone();
    let mut emitted = Vec::new();
    let last_screen_seen = [SenseSlotId::ScreenVision, SenseSlotId::ScreenOcr]
        .into_iter()
        .filter_map(|s| st.channels.get(&s).map(|ch| ch.last_seen_at))
        .fold(f64::NEG_INFINITY, f64::max);
    if !last_screen_seen.is_finite() || (now - last_screen_seen) > spec.screen_active_stale_secs {
        st.active_observations
            .remove(&(SenseDomain::Screen, "screen_stagnation".to_string()));
        return emitted;
    }
    let max_unchanged = [SenseSlotId::ScreenVision, SenseSlotId::ScreenOcr]
        .into_iter()
        .filter_map(|s| st.channels.get(&s))
        .filter(|ch| (now - ch.last_seen_at) <= spec.screen_active_stale_secs)
        .map(|ch| (now - ch.last_changed_at).max(ch.unchanged_secs).max(0.0))
        .fold(0.0f64, f64::max);
    if max_unchanged >= spec.screen_stagnation_min_secs {
        let mins = (max_unchanged / 60.0).round().max(1.0) as u32;
        let obs = SpatiotemporalObservation {
            domain: SenseDomain::Screen,
            kind: SpatiotemporalKind::ScreenStagnation,
            subject_key: "screen_stagnation".to_string(),
            cue: SpatiotemporalCue::ScreenStagnation { mins },
            elapsed_secs: max_unchanged,
            salience: spec.salience_screen_stagnation,
            care_priority: spec.care_screen_stagnation,
            detected_at: now,
            expires_at: now + spec.observation_ttl_secs,
        };
        if register_observation(st, obs.clone(), now) {
            emitted.push(obs);
        }
    }
    emitted
}

fn advance_desktop_locked(st: &mut SpatiotemporalInner, now: f64) -> Vec<SpatiotemporalObservation> {
    let spec = st.spec.clone();
    let mut emitted = Vec::new();
    let last_desktop_seen = [SenseSlotId::FgWindow, SenseSlotId::PcRhythm]
        .into_iter()
        .filter_map(|s| st.channels.get(&s).map(|ch| ch.last_seen_at))
        .fold(f64::NEG_INFINITY, f64::max);
    if !last_desktop_seen.is_finite() || (now - last_desktop_seen) > spec.user_active_fresh_secs {
        st.behavioral.desktop_session_start = None;
        st.behavioral.desktop_dwell_emitted = false;
        st.active_observations
            .remove(&(SenseDomain::DesktopOs, "desktop_dwell".to_string()));
        return emitted;
    }
    if let Some(start) = st.behavioral.desktop_session_start {
        let dwell = (now - start).max(0.0);
        if dwell >= spec.desktop_dwell_min_secs && !st.behavioral.desktop_dwell_emitted {
            st.behavioral.desktop_dwell_emitted = true;
            let mins = (dwell / 60.0).round().max(1.0) as u32;
            let obs = SpatiotemporalObservation {
                domain: SenseDomain::DesktopOs,
                kind: SpatiotemporalKind::DesktopContinuousDwell,
                subject_key: "desktop_dwell".to_string(),
                cue: SpatiotemporalCue::DesktopContinuousDwell { mins },
                elapsed_secs: dwell,
                salience: spec.salience_desktop_dwell,
                care_priority: spec.care_desktop_dwell,
                detected_at: now,
                expires_at: now + spec.observation_ttl_secs,
            };
            if register_observation(st, obs.clone(), now) {
                emitted.push(obs);
            }
        }
    }
    emitted
}

fn advance_pc_audio_locked(
    st: &mut SpatiotemporalInner,
    now: f64,
) -> Vec<SpatiotemporalObservation> {
    let spec = st.spec.clone();
    let mut emitted = Vec::new();
    if !st.behavioral.pc_audio_had_active {
        return emitted;
    }

    // If active audio has not been observed within `pc_audio_active_stale_secs`, playback paused
    // or stopped -> transition cleanly to silence instead of falsely emitting `PcAudioLoop`.
    if st.behavioral.pc_audio_silence_since.is_none()
        && st
            .behavioral
            .pc_audio_active_kind
            .is_some_and(|k| k != AudioKind::Silence)
    {
        if let Some(ch) = st.channels.get(&SenseSlotId::PcAudio) {
            if (now - ch.last_seen_at) > spec.pc_audio_active_stale_secs {
                st.behavioral.pc_audio_active_kind = Some(AudioKind::Silence);
                st.behavioral.pc_audio_silence_since = Some(ch.last_seen_at);
                st.active_observations
                    .remove(&(SenseDomain::PcAudio, "audio_loop".to_string()));
            }
        }
    }

    if let Some(s0) = st.behavioral.pc_audio_silence_since {
        let elapsed = (now - s0).max(0.0);
        if elapsed >= spec.pc_audio_silence_min_secs && !st.behavioral.pc_audio_silence_emitted {
            st.behavioral.pc_audio_silence_emitted = true;
            let mins = (elapsed / 60.0).round().max(1.0) as u32;
            let obs = SpatiotemporalObservation {
                domain: SenseDomain::PcAudio,
                kind: SpatiotemporalKind::PcAudioProlongedSilence,
                subject_key: "audio_silence".to_string(),
                cue: SpatiotemporalCue::PcAudioProlongedSilence { mins },
                elapsed_secs: elapsed,
                salience: spec.salience_pc_audio_silence,
                care_priority: spec.care_pc_audio_silence,
                detected_at: now,
                expires_at: now + spec.observation_ttl_secs,
            };
            if register_observation(st, obs.clone(), now) {
                emitted.push(obs);
            }
        }
    } else if st
        .behavioral
        .pc_audio_active_kind
        .is_some_and(|k| k != AudioKind::Silence)
    {
        if let Some(ch) = st.channels.get(&SenseSlotId::PcAudio) {
            if (now - ch.last_seen_at) <= spec.pc_audio_active_stale_secs {
                let elapsed = (now - ch.last_changed_at).max(ch.unchanged_secs).max(0.0);
                if elapsed >= spec.pc_audio_loop_min_secs {
                    let mins = (elapsed / 60.0).round().max(1.0) as u32;
                    let obs = SpatiotemporalObservation {
                        domain: SenseDomain::PcAudio,
                        kind: SpatiotemporalKind::PcAudioLoop,
                        subject_key: "audio_loop".to_string(),
                        cue: SpatiotemporalCue::PcAudioLoop { mins },
                        elapsed_secs: elapsed,
                        salience: spec.salience_pc_audio_loop,
                        care_priority: spec.care_pc_audio_loop,
                        detected_at: now,
                        expires_at: now + spec.observation_ttl_secs,
                    };
                    if register_observation(st, obs.clone(), now) {
                        emitted.push(obs);
                    }
                }
            }
        }
    }
    emitted
}

fn advance_ambient_locked(st: &mut SpatiotemporalInner, now: f64) -> Vec<SpatiotemporalObservation> {
    let spec = st.spec.clone();
    let mut emitted = Vec::new();
    if st.behavioral.ambient_is_active_sound {
        let is_fresh = st
            .channels
            .get(&SenseSlotId::AmbientSound)
            .is_some_and(|ch| (now - ch.last_seen_at) <= spec.ambient_active_stale_secs);
        if !is_fresh {
            st.behavioral.ambient_is_active_sound = false;
            st.active_observations
                .remove(&(SenseDomain::Ambient, "ambient_sound".to_string()));
            return emitted;
        }
        if let Some(ch) = st.channels.get(&SenseSlotId::AmbientSound) {
            let elapsed = (now - ch.last_changed_at).max(ch.unchanged_secs).max(0.0);
            if elapsed >= spec.ambient_persist_min_secs {
                let mins = (elapsed / 60.0).round().max(1.0) as u32;
                let obs = SpatiotemporalObservation {
                    domain: SenseDomain::Ambient,
                    kind: SpatiotemporalKind::AmbientPersistence,
                    subject_key: "ambient_sound".to_string(),
                    cue: SpatiotemporalCue::AmbientPersistence { mins },
                    elapsed_secs: elapsed,
                    salience: spec.salience_ambient_persistence,
                    care_priority: spec.care_ambient_persistence,
                    detected_at: now,
                    expires_at: now + spec.observation_ttl_secs,
                };
                if register_observation(st, obs.clone(), now) {
                    emitted.push(obs);
                }
            }
        }
    }
    emitted
}

fn slot_ttl_secs_or(slot: SenseSlotId, fallback: f64) -> f64 {
    match slot.spec().default_ttl {
        wife_mind::slots::SlotTtl::Seconds(s) => s.min(fallback),
        wife_mind::slots::SlotTtl::Persistent => fallback,
    }
}

fn advance_mobile_locked(st: &mut SpatiotemporalInner, now: f64) -> Vec<SpatiotemporalObservation> {
    let spec = st.spec.clone();
    let telemetry_stale = ServicesSpec::global().mobile.telemetry_stale_secs;
    let mut emitted = Vec::new();

    if let Some(start) = st.behavioral.mobile_dark_room_since {
        let limit = slot_ttl_secs_or(SenseSlotId::PhoneNight, telemetry_stale);
        let fresh = st
            .channels
            .get(&SenseSlotId::PhoneNight)
            .is_some_and(|ch| (now - ch.last_seen_at) <= limit);
        if !fresh {
            st.behavioral.mobile_dark_room_since = None;
            st.behavioral.mobile_dark_room_emitted = false;
            st.active_observations
                .remove(&(SenseDomain::Mobile, "mobile_dark_room".to_string()));
        } else {
            let elapsed = (now - start).max(0.0);
            if elapsed >= spec.mobile_dark_room_min_secs && !st.behavioral.mobile_dark_room_emitted
            {
                st.behavioral.mobile_dark_room_emitted = true;
                let mins = (elapsed / 60.0).round().max(1.0) as u32;
                let obs = SpatiotemporalObservation {
                    domain: SenseDomain::Mobile,
                    kind: SpatiotemporalKind::MobileDarkRoomPersistence,
                    subject_key: "mobile_dark_room".to_string(),
                    cue: SpatiotemporalCue::MobileDarkRoom { mins },
                    elapsed_secs: elapsed,
                    salience: spec.salience_mobile_dark_room,
                    care_priority: spec.care_mobile_dark_room,
                    detected_at: now,
                    expires_at: now + spec.observation_ttl_secs,
                };
                if register_observation(st, obs.clone(), now) {
                    emitted.push(obs);
                }
            }
        }
    }

    if st.behavioral.mobile_hr_had_calm {
        if let Some(start) = st.behavioral.mobile_hr_elevated_since {
            let limit = slot_ttl_secs_or(SenseSlotId::Hr, telemetry_stale);
            let fresh = st
                .channels
                .get(&SenseSlotId::Hr)
                .is_some_and(|ch| (now - ch.last_seen_at) <= limit);
            if !fresh {
                st.behavioral.mobile_hr_elevated_since = None;
                st.behavioral.mobile_hr_drift_emitted = false;
                st.active_observations
                    .remove(&(SenseDomain::Mobile, "mobile_hr_drift".to_string()));
            } else {
                let elapsed = (now - start).max(0.0);
                if elapsed >= spec.mobile_hr_drift_min_secs
                    && !st.behavioral.mobile_hr_drift_emitted
                {
                    st.behavioral.mobile_hr_drift_emitted = true;
                    let mins = (elapsed / 60.0).round().max(1.0) as u32;
                    let obs = SpatiotemporalObservation {
                        domain: SenseDomain::Mobile,
                        kind: SpatiotemporalKind::MobileHrDrift,
                        subject_key: "mobile_hr_drift".to_string(),
                        cue: SpatiotemporalCue::MobileHrDrift { mins },
                        elapsed_secs: elapsed,
                        salience: spec.salience_mobile_hr_drift,
                        care_priority: spec.care_mobile_hr_drift,
                        detected_at: now,
                        expires_at: now + spec.observation_ttl_secs,
                    };
                    if register_observation(st, obs.clone(), now) {
                        emitted.push(obs);
                    }
                }
            }
        }
    }

    if let Some(start) = st.behavioral.mobile_still_posture_since {
        let limit = slot_ttl_secs_or(SenseSlotId::HeadPosture, telemetry_stale);
        let fresh = st
            .channels
            .get(&SenseSlotId::HeadPosture)
            .is_some_and(|ch| (now - ch.last_seen_at) <= limit);
        if !fresh {
            st.behavioral.mobile_still_posture_since = None;
            st.behavioral.mobile_still_posture_emitted = false;
            st.active_observations
                .remove(&(SenseDomain::Mobile, "mobile_posture".to_string()));
        } else {
            let elapsed = (now - start).max(0.0);
            if elapsed >= spec.mobile_posture_min_secs
                && !st.behavioral.mobile_still_posture_emitted
            {
                st.behavioral.mobile_still_posture_emitted = true;
                let mins = (elapsed / 60.0).round().max(1.0) as u32;
                let obs = SpatiotemporalObservation {
                    domain: SenseDomain::Mobile,
                    kind: SpatiotemporalKind::MobileProlongedPosture,
                    subject_key: "mobile_posture".to_string(),
                    cue: SpatiotemporalCue::MobileProlongedPosture { mins },
                    elapsed_secs: elapsed,
                    salience: spec.salience_mobile_posture,
                    care_priority: spec.care_mobile_posture,
                    detected_at: now,
                    expires_at: now + spec.observation_ttl_secs,
                };
                if register_observation(st, obs.clone(), now) {
                    emitted.push(obs);
                }
            }
        }
    }
    emitted
}

fn advance_game_locked(st: &mut SpatiotemporalInner, now: f64) -> Vec<SpatiotemporalObservation> {
    let spec = st.spec.clone();
    let mut emitted = Vec::new();
    let is_fresh = st
        .channels
        .get(&SenseSlotId::AddonState)
        .is_some_and(|ch| (now - ch.last_seen_at) <= spec.game_active_stale_secs);
    if !is_fresh {
        st.behavioral.game_session_start = None;
        st.behavioral.game_marathon_emitted = false;
        st.active_observations
            .retain(|(d, _), _| *d != SenseDomain::GameWorld);
        return emitted;
    }
    if let Some(ch) = st.channels.get(&SenseSlotId::AddonState) {
        let unchanged = (now - ch.last_changed_at).max(ch.unchanged_secs).max(0.0);
        if unchanged >= spec.game_stuck_min_secs {
            let mins = (unchanged / 60.0).round().max(1.0) as u32;
            let obs = SpatiotemporalObservation {
                domain: SenseDomain::GameWorld,
                kind: SpatiotemporalKind::GameStuckDwell,
                subject_key: "game_stuck".to_string(),
                cue: SpatiotemporalCue::GameStuckDwell { mins },
                elapsed_secs: unchanged,
                salience: spec.salience_game_stuck,
                care_priority: spec.care_game_stuck,
                detected_at: now,
                expires_at: now + spec.observation_ttl_secs,
            };
            if register_observation(st, obs.clone(), now) {
                emitted.push(obs);
            }
        }
    }
    if let Some(start) = st.behavioral.game_session_start {
        let session_secs = (now - start).max(0.0);
        if session_secs >= spec.game_marathon_min_secs && !st.behavioral.game_marathon_emitted {
            st.behavioral.game_marathon_emitted = true;
            let mins = (session_secs / 60.0).round().max(1.0) as u32;
            let obs = SpatiotemporalObservation {
                domain: SenseDomain::GameWorld,
                kind: SpatiotemporalKind::GameMarathonDwell,
                subject_key: "game_marathon".to_string(),
                cue: SpatiotemporalCue::GameMarathonDwell { mins },
                elapsed_secs: session_secs,
                salience: spec.salience_game_marathon,
                care_priority: spec.care_game_marathon,
                detected_at: now,
                expires_at: now + spec.observation_ttl_secs,
            };
            if register_observation(st, obs.clone(), now) {
                emitted.push(obs);
            }
        }
    }
    emitted
}

struct SlotUpdateContext<'a> {
    slot: SenseSlotId,
    value: &'a SlotValue,
    changed_now: bool,
    at: f64,
}

fn evaluate_slot_persistence(
    st: &mut SpatiotemporalInner,
    ctx: &SlotUpdateContext<'_>,
    emitted: &mut Vec<SpatiotemporalObservation>,
) {
    let SlotUpdateContext {
        slot,
        value,
        changed_now,
        at,
    } = *ctx;
    let spec = st.spec.clone();
    match (slot, value) {
        (SenseSlotId::ScreenVision | SenseSlotId::ScreenOcr, _) => {
            if changed_now {
                st.active_observations
                    .remove(&(SenseDomain::Screen, "screen_stagnation".to_string()));
            } else {
                emitted.extend(advance_screen_locked(st, at));
            }
        }
        (SenseSlotId::ScreenDelta, _) => {
            st.active_observations
                .remove(&(SenseDomain::Screen, "screen_stagnation".to_string()));
        }
        (SenseSlotId::BackAfter, _) => {
            st.behavioral.desktop_session_start = Some(at);
            st.behavioral.desktop_dwell_emitted = false;
            st.active_observations
                .remove(&(SenseDomain::DesktopOs, "desktop_dwell".to_string()));
        }
        (SenseSlotId::FgWindow | SenseSlotId::PcRhythm, _) => {
            st.behavioral.desktop_session_start.get_or_insert(at);
            emitted.extend(advance_desktop_locked(st, at));
        }
        (SenseSlotId::PcAudio, SlotValue::PcAudio { kind, .. }) => {
            st.behavioral.pc_audio_active_kind = Some(*kind);
            if *kind == AudioKind::Silence {
                st.active_observations
                    .remove(&(SenseDomain::PcAudio, "audio_loop".to_string()));
                if st.behavioral.pc_audio_had_active {
                    st.behavioral.pc_audio_silence_since.get_or_insert(at);
                }
            } else {
                st.behavioral.pc_audio_had_active = true;
                st.behavioral.pc_audio_silence_since = None;
                st.behavioral.pc_audio_silence_emitted = false;
                st.active_observations
                    .remove(&(SenseDomain::PcAudio, "audio_silence".to_string()));
                if changed_now {
                    st.active_observations
                        .remove(&(SenseDomain::PcAudio, "audio_loop".to_string()));
                }
            }
            emitted.extend(advance_pc_audio_locked(st, at));
        }
        (SenseSlotId::AmbientSound, SlotValue::AmbientSounds(_)) => {
            st.behavioral.ambient_is_active_sound = true;
            if changed_now {
                st.active_observations
                    .remove(&(SenseDomain::Ambient, "ambient_sound".to_string()));
            } else {
                emitted.extend(advance_ambient_locked(st, at));
            }
        }
        (SenseSlotId::AmbientSound, SlotValue::AmbientQuiet) => {
            st.behavioral.ambient_is_active_sound = false;
            st.active_observations
                .remove(&(SenseDomain::Ambient, "ambient_sound".to_string()));
        }
        (SenseSlotId::VocalEvent, SlotValue::VocalEvent(kind)) => {
            let is_fatigue_or_care = matches!(
                kind,
                VocalKind::Sigh
                    | VocalKind::LongSigh
                    | VocalKind::Yawn
                    | VocalKind::Cough
                    | VocalKind::Sneeze
                    | VocalKind::Sniff
                    | VocalKind::Sob
            );
            if is_fatigue_or_care {
                let cutoff = at - spec.ambient_vocal_window_secs;
                while let Some(&front) = st.behavioral.ambient_fatigue_times.front() {
                    if front < cutoff {
                        st.behavioral.ambient_fatigue_times.pop_front();
                    } else {
                        break;
                    }
                }
                st.behavioral.ambient_fatigue_times.push_back(at);
                let count = st.behavioral.ambient_fatigue_times.len();
                if count >= spec.ambient_vocal_min_count.max(2) {
                    let span = st
                        .behavioral
                        .ambient_fatigue_times
                        .front()
                        .map(|&f| (at - f).max(0.0))
                        .unwrap_or(0.0);
                    let mins = (span / 60.0).round().max(1.0) as u32;
                    let obs = SpatiotemporalObservation {
                        domain: SenseDomain::Ambient,
                        kind: SpatiotemporalKind::AmbientVocalFatigue,
                        subject_key: "vocal_fatigue_cluster".to_string(),
                        cue: SpatiotemporalCue::AmbientVocalFatigue {
                            count: count as u32,
                            mins,
                        },
                        elapsed_secs: span,
                        salience: spec.salience_ambient_vocal_fatigue,
                        care_priority: spec.care_ambient_vocal_fatigue,
                        detected_at: at,
                        expires_at: at + spec.observation_ttl_secs,
                    };
                    if register_observation(st, obs.clone(), at) {
                        emitted.push(obs);
                    }
                }
            }
        }
        (SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(prosody)) => {
            let is_tired = matches!(
                prosody,
                ProsodyKind::Tired
                    | ProsodyKind::TiredSigh
                    | ProsodyKind::Low
                    | ProsodyKind::Hurt
                    | ProsodyKind::Choked
                    | ProsodyKind::Irritated
            );
            if is_tired {
                let cutoff = at - spec.mic_fatigue_window_secs;
                while let Some(&front) = st.behavioral.mic_fatigue_times.front() {
                    if front < cutoff {
                        st.behavioral.mic_fatigue_times.pop_front();
                    } else {
                        break;
                    }
                }
                st.behavioral.mic_fatigue_times.push_back(at);
                let count = st.behavioral.mic_fatigue_times.len();
                let span = st
                    .behavioral
                    .mic_fatigue_times
                    .front()
                    .map(|&f| (at - f).max(0.0))
                    .unwrap_or(0.0);
                if count >= spec.mic_fatigue_min_count.max(2)
                    && span >= spec.mic_fatigue_min_span_secs
                {
                    let mins = (span / 60.0).round().max(1.0) as u32;
                    let obs = SpatiotemporalObservation {
                        domain: SenseDomain::MicVoice,
                        kind: SpatiotemporalKind::VoiceFatiguePersistence,
                        subject_key: "voice_fatigue".to_string(),
                        cue: SpatiotemporalCue::VoiceFatiguePersistence {
                            count: count as u32,
                            mins,
                        },
                        elapsed_secs: span,
                        salience: spec.salience_voice_fatigue,
                        care_priority: spec.care_voice_fatigue,
                        detected_at: at,
                        expires_at: at + spec.observation_ttl_secs,
                    };
                    if register_observation(st, obs.clone(), at) {
                        emitted.push(obs);
                    }
                }
            } else if matches!(
                prosody,
                ProsodyKind::Calm | ProsodyKind::Smiling | ProsodyKind::Happy
            ) {
                st.behavioral.mic_fatigue_times.clear();
                st.active_observations
                    .remove(&(SenseDomain::MicVoice, "voice_fatigue".to_string()));
            }
        }
        (SenseSlotId::PhoneNight, SlotValue::PhoneNight(PhoneStateKind::DarkRoom)) => {
            st.behavioral.mobile_dark_room_since.get_or_insert(at);
            emitted.extend(advance_mobile_locked(st, at));
        }
        (SenseSlotId::PhoneNight, _) => {
            st.behavioral.mobile_dark_room_since = None;
            st.behavioral.mobile_dark_room_emitted = false;
            st.active_observations
                .remove(&(SenseDomain::Mobile, "mobile_dark_room".to_string()));
        }
        (SenseSlotId::Hr, SlotValue::Hr(level)) => match level {
            HrLevel::Calm | HrLevel::Steady => {
                st.behavioral.mobile_hr_had_calm = true;
                st.behavioral.mobile_hr_elevated_since = None;
                st.behavioral.mobile_hr_drift_emitted = false;
                st.active_observations
                    .remove(&(SenseDomain::Mobile, "mobile_hr_drift".to_string()));
            }
            HrLevel::Elevated | HrLevel::Spike => {
                st.behavioral.mobile_hr_elevated_since.get_or_insert(at);
                emitted.extend(advance_mobile_locked(st, at));
            }
        },
        (SenseSlotId::HeadPosture, SlotValue::HeadPosture { posture, secs }) => {
            let is_still = matches!(
                posture,
                PostureKind::Sitting
                    | PostureKind::HeadDown
                    | PostureKind::Lying
                    | PostureKind::LyingSide
                    | PostureKind::LyingBack
            );
            if is_still {
                st.behavioral
                    .mobile_still_posture_since
                    .get_or_insert(at - f64::from(*secs));
                emitted.extend(advance_mobile_locked(st, at));
            } else {
                st.behavioral.mobile_still_posture_since = None;
                st.behavioral.mobile_still_posture_emitted = false;
                st.active_observations
                    .remove(&(SenseDomain::Mobile, "mobile_posture".to_string()));
            }
        }
        (SenseSlotId::Motion, SlotValue::Motion(MotionKind::Walking | MotionKind::Running)) => {
            st.behavioral.mobile_still_posture_since = None;
            st.behavioral.mobile_still_posture_emitted = false;
            st.active_observations
                .remove(&(SenseDomain::Mobile, "mobile_posture".to_string()));
        }
        (SenseSlotId::AddonState, SlotValue::AddonState(_)) => {
            st.behavioral.game_session_start.get_or_insert(at);
            if changed_now {
                st.active_observations
                    .remove(&(SenseDomain::GameWorld, "game_stuck".to_string()));
            }
            emitted.extend(advance_game_locked(st, at));
        }
        _ => {}
    }
}

fn clear_slot_scalars(scalars: &ContinuousScalarFeed, slot: SenseSlotId) {
    match slot {
        SenseSlotId::CameraScene | SenseSlotId::MicroExpr => {
            scalars.clear_channel(ChannelId::CameraLuma);
            scalars.clear_channel(ChannelId::CameraMotion);
            scalars.clear_channel(ChannelId::CameraThirdPerson);
        }
        SenseSlotId::ScreenVision | SenseSlotId::ScreenOcr | SenseSlotId::ScreenDelta => {
            scalars.clear_channel(ChannelId::ScreenActivity);
        }
        SenseSlotId::FgWindow | SenseSlotId::PcRhythm => {
            scalars.clear_channel(ChannelId::DesktopHidRate);
            scalars.clear_channel(ChannelId::UserPresence);
        }
        SenseSlotId::PcAudio => scalars.clear_channel(ChannelId::PcAudioEnergy),
        SenseSlotId::AmbientSound => scalars.clear_channel(ChannelId::AmbientNoiseFloor),
        SenseSlotId::VocalEvent => {
            scalars.clear_channel(ChannelId::AmbientCough);
            scalars.clear_channel(ChannelId::AmbientSigh);
        }
        SenseSlotId::VoiceProsody => scalars.clear_channel(ChannelId::MicPitchNorm),
        SenseSlotId::Hr => scalars.clear_channel(ChannelId::HrNorm),
        _ => {}
    }
}

fn publish_slot_scalars(
    scalars: &ContinuousScalarFeed,
    slot: SenseSlotId,
    value: &SlotValue,
    changed_now: bool,
    at: f64,
) {
    match (slot, value) {
        (SenseSlotId::ScreenVision | SenseSlotId::ScreenOcr | SenseSlotId::ScreenDelta, _) => {
            scalars.publish(
                ChannelId::ScreenActivity,
                if changed_now { 1.0 } else { 0.15 },
                at,
            );
        }
        (SenseSlotId::FgWindow | SenseSlotId::PcRhythm, _) => {
            scalars.publish(
                ChannelId::DesktopHidRate,
                if changed_now { 1.0 } else { 0.35 },
                at,
            );
            scalars.publish(ChannelId::UserPresence, 1.0, at);
        }
        (SenseSlotId::PcAudio, SlotValue::PcAudio { kind, .. }) => {
            let energy = if *kind == AudioKind::Silence { 0.0 } else { 0.75 };
            scalars.publish(ChannelId::PcAudioEnergy, energy, at);
        }
        (SenseSlotId::AmbientSound, SlotValue::AmbientSounds(list)) => {
            let floor = (list.len() as f32 * 0.35).clamp(0.2, 1.0);
            scalars.publish(ChannelId::AmbientNoiseFloor, floor, at);
        }
        (SenseSlotId::AmbientSound, SlotValue::AmbientQuiet) => {
            scalars.publish(ChannelId::AmbientNoiseFloor, 0.0, at);
        }
        (SenseSlotId::VocalEvent, SlotValue::VocalEvent(kind)) => match kind {
            VocalKind::Cough | VocalKind::ThroatClear | VocalKind::Sneeze => {
                scalars.publish(ChannelId::AmbientCough, 1.0, at);
            }
            VocalKind::Sigh | VocalKind::LongSigh | VocalKind::Yawn | VocalKind::Sob => {
                scalars.publish(ChannelId::AmbientSigh, 1.0, at);
            }
            _ => {}
        },
        (SenseSlotId::Hr, SlotValue::Hr(level)) => {
            let norm = match level {
                HrLevel::Calm => 0.25,
                HrLevel::Steady => 0.45,
                HrLevel::Elevated => 0.75,
                HrLevel::Spike => 1.0,
            };
            scalars.publish(ChannelId::HrNorm, norm, at);
        }
        (SenseSlotId::CameraScene, _) => {
            scalars.publish(
                ChannelId::CameraMotion,
                if changed_now { 0.85 } else { 0.1 },
                at,
            );
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use wife_i18n::{Lang, LocaleContext};
    use wife_mind::capability::RuntimeHardwareState;
    use wife_mind::policy::PreferencePolicy;
    use wife_mind::slots::AmbientSoundKind;

    fn make_patterned_frame(w: u32, h: u32, base_luma: u8, head_y_frac: f32) -> Arc<RgbFrame> {
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let head_cy = (h as f32 * head_y_frac) as i32;
        let head_cx = (w as f32 * 0.5) as i32;
        let rad = (h as f32 * 0.18).max(3.0) as i32;
        for y in 0..h {
            for x in 0..w {
                let dx = x as i32 - head_cx;
                let dy = y as i32 - head_cy;
                let inside_head = dx * dx + dy * dy <= rad * rad;
                let val = if inside_head {
                    base_luma.saturating_add(45)
                } else {
                    base_luma.saturating_sub(25)
                };
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = val;
                rgb[idx + 1] = val;
                rgb[idx + 2] = val;
            }
        }
        Arc::new(RgbFrame::new(w, h, rgb).unwrap())
    }

    struct SequenceVlm {
        responses: Vec<String>,
        calls: AtomicUsize,
    }

    impl ImageSemantic for SequenceVlm {
        fn describe_rgb(&self, _frame: &Arc<RgbFrame>, _prompt: &str) -> Result<String> {
            let idx = self
                .calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                .min(self.responses.len().saturating_sub(1));
            Ok(self.responses[idx].clone())
        }
    }

    struct SchemaCheckingCondenser {
        reply: String,
        schema_calls: AtomicUsize,
        saw_camera_prompt: AtomicBool,
    }

    impl TextCondenser for SchemaCheckingCondenser {
        fn condense(
            &self,
            _existing_gist: &str,
            _new_lines: &[String],
            _char_budget: usize,
            _cancel: &AtomicBool,
        ) -> Result<String> {
            anyhow::bail!("condense must not be used when analyze_json_with_schema is implemented")
        }

        fn analyze_json_with_schema(
            &self,
            prompt: &str,
            schema: serde_json::Value,
            _cancel: &AtomicBool,
        ) -> Result<String> {
            assert!(schema.get("required").is_some());
            let cam_cue = wife_i18n::global()
                .her()
                .text(wife_i18n::PromptKey::VisionCueCameraFmt)
                .into_string();
            if !cam_cue.is_empty() && prompt.contains(&cam_cue) {
                self.saw_camera_prompt
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            self.schema_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.reply.clone())
        }
    }

    struct MockAudioUnderstander {
        reply: String,
        schema_calls: AtomicUsize,
        saw_camera_prompt: AtomicBool,
    }

    impl AudioUnderstander for MockAudioUnderstander {
        fn understand_audio_pcm16k(&self, _samples: &[f32], _prompt: &str) -> Result<String> {
            anyhow::bail!(
                "understand_audio_pcm16k without schema must not be used for spatiotemporal checkpoints"
            )
        }

        fn understand_audio_pcm16k_with_schema(
            &self,
            _samples: &[f32],
            prompt: &str,
            schema: serde_json::Value,
        ) -> Result<String> {
            let req = schema
                .get("required")
                .and_then(|v| v.as_array())
                .expect("spatiotemporal schema must define required fields");
            assert!(req.iter().any(|v| v.as_str() == Some("stagnant")));
            assert!(req.iter().any(|v| v.as_str() == Some("subject_key")));
            let cam_cue = wife_i18n::global()
                .her()
                .text(wife_i18n::PromptKey::VisionCueCameraFmt)
                .into_string();
            if !cam_cue.is_empty() && prompt.contains(&cam_cue) {
                self.saw_camera_prompt
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            self.schema_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.reply.clone())
        }
    }

    #[test]
    fn runtime_spec_spatiotemporal_section_deserializes_with_expected_defaults() {
        let spec = &ServicesSpec::global().spatiotemporal;
        assert!((spec.checkpoint_interval_secs - 900.0).abs() < 1e-6);
        assert!((spec.semantic_stagnation_min_secs - 3600.0).abs() < 1e-6);
        assert!((spec.lighting_dim_persist_secs - 1200.0).abs() < 1e-6);
        assert!((spec.posture_sedentary_min_secs - 3600.0).abs() < 1e-6);
        assert!((spec.desktop_dwell_min_secs - 5400.0).abs() < 1e-6);
        assert_eq!(spec.ambient_vocal_min_count, 3);
        assert_eq!(spec.mic_fatigue_min_count, 3);
        assert_eq!(spec.max_comparison_anchors, 6);
        assert_eq!(spec.max_anchor_chars, 320);
    }

    #[test]
    fn camera_ambient_darkening_triggers_while_active_and_resets_when_lamp_turns_on() {
        let world = SpatiotemporalWorld::new();
        let bright = Arc::new(RgbFrame::from_solid(64, 36, [130, 125, 115]));
        let dim = Arc::new(RgbFrame::from_solid(64, 36, [36, 40, 48]));
        let lamp_on = Arc::new(RgbFrame::from_solid(64, 36, [115, 108, 92]));

        assert!(world
            .observe_camera_frame(&CameraPhysicalInput {
                frame: &bright,
                person_visible: true,
                user_active: true,
                posture_hint: None,
                at: 0.0,
            })
            .is_empty());
        assert!(world
            .observe_camera_frame(&CameraPhysicalInput {
                frame: &dim,
                person_visible: true,
                user_active: true,
                posture_hint: None,
                at: 600.0,
            })
            .is_empty());

        let fired = world.observe_camera_frame(&CameraPhysicalInput {
            frame: &dim,
            person_visible: true,
            user_active: true,
            posture_hint: None,
            at: 1860.0,
        });
        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].kind, SpatiotemporalKind::AmbientDarkening);
        assert_eq!(fired[0].domain, SenseDomain::Camera);
        // Rendered through HerLocale (pure Japanese, zero hardcoded English).
        let ctx = LocaleContext::new(Lang::Zh);
        let rendered = fired[0].render_for_her(&ctx.her());
        assert!(!rendered.is_empty() && !rendered.contains("room dim"));

        world.mark_delivered(SenseDomain::Camera, "room_lighting", 1860.0);
        assert!(world.is_in_cooldown(SenseDomain::Camera, "room_lighting", 3000.0));

        assert!(world
            .observe_camera_frame(&CameraPhysicalInput {
                frame: &lamp_on,
                person_visible: true,
                user_active: true,
                posture_hint: None,
                at: 2000.0,
            })
            .is_empty());
        assert!(world.active_observations(2000.0).is_empty());
    }

    #[test]
    fn camera_posture_persists_across_dimming_triggers_at_60m_and_resets_on_standup() {
        let world = SpatiotemporalWorld::new();
        let seated_bright = make_patterned_frame(64, 36, 140, 0.35);
        let seated_dimmer = make_patterned_frame(64, 36, 95, 0.35);
        let stood_up = make_patterned_frame(64, 36, 140, 0.78);

        let mut triggered = Vec::new();
        for step in 0..=62 {
            let t = (step * 60) as f64;
            let frame = if step < 30 {
                &seated_bright
            } else {
                &seated_dimmer
            };
            triggered.extend(world.observe_camera_frame(&CameraPhysicalInput {
                frame,
                person_visible: true,
                user_active: true,
                posture_hint: Some(PostureKind::Sitting),
                at: t,
            }));
        }
        assert!(triggered
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::ProlongedStillPosture));

        let _ = world.observe_camera_frame(&CameraPhysicalInput {
            frame: &stood_up,
            person_visible: true,
            user_active: true,
            posture_hint: Some(PostureKind::Standing),
            at: 3780.0,
        });
        assert!(world.camera_seated_secs(3780.0) < 1.0);
        assert!(world
            .active_observations(3780.0)
            .iter()
            .all(|o| o.kind != SpatiotemporalKind::ProlongedStillPosture));
    }

    #[test]
    fn semantic_checkpoints_work_across_camera_text_and_audio_with_schema_fsm() {
        let world = SpatiotemporalWorld::new();
        let frame = make_patterned_frame(64, 36, 120, 0.4);
        let vlm = SequenceVlm {
            responses: vec![
                r#"{"changed":false,"stagnant":true,"salience":0.84,"subject_key":"desk_vessel","observation":"vessel_level_unchanged_75m","anchor_summary":"half-full vessel on right desk"}"#.into(),
                r#"{"changed":true,"stagnant":false,"salience":0.20,"subject_key":"desk_vessel","observation":"vessel_moved","anchor_summary":"vessel moved closer"}"#.into(),
            ],
            calls: AtomicUsize::new(0),
        };

        assert!(world
            .evaluate_camera_semantic_checkpoint(&CameraSemanticCheckpointInput {
                frame: &frame,
                current_description: "half-full vessel on right desk",
                vlm: &vlm,
                at: 0.0,
            })
            .unwrap()
            .is_none());
        let cam_obs = world
            .evaluate_camera_semantic_checkpoint(&CameraSemanticCheckpointInput {
                frame: &frame,
                current_description: "half-full vessel on right desk",
                vlm: &vlm,
                at: 4500.0,
            })
            .unwrap()
            .expect("camera semantic persistence fires");
        assert_eq!(cam_obs.kind, SpatiotemporalKind::SemanticPersistence);
        world.mark_delivered(SenseDomain::Camera, "desk_vessel", 4500.0);
        assert!(world
            .evaluate_camera_semantic_checkpoint(&CameraSemanticCheckpointInput {
                frame: &frame,
                current_description: "vessel moved closer",
                vlm: &vlm,
                at: 5500.0,
            })
            .unwrap()
            .is_none());

        // Text semantic checkpoint uses TextCondenser::analyze_json_with_schema without camera prompt.
        let condenser = SchemaCheckingCondenser {
            reply: r#"{"changed":false,"stagnant":true,"salience":0.79,"subject_key":"audio_topic","observation":"same_audio_stream_70m","anchor_summary":"repeat stream"}"#.into(),
            schema_calls: AtomicUsize::new(0),
            saw_camera_prompt: AtomicBool::new(false),
        };
        let cancel = AtomicBool::new(false);
        assert!(world
            .evaluate_text_semantic_checkpoint(&TextSemanticCheckpointInput {
                domain: SenseDomain::PcAudio,
                current_summary: "repeat stream",
                condenser: &condenser,
                cancel: &cancel,
                at: 100.0,
            })
            .unwrap()
            .is_none());
        let txt_obs = world
            .evaluate_text_semantic_checkpoint(&TextSemanticCheckpointInput {
                domain: SenseDomain::PcAudio,
                current_summary: "repeat stream",
                condenser: &condenser,
                cancel: &cancel,
                at: 4300.0,
            })
            .unwrap()
            .expect("text semantic persistence fires");
        assert_eq!(txt_obs.domain, SenseDomain::PcAudio);
        assert_eq!(
            condenser.schema_calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert!(
            !condenser.saw_camera_prompt.load(std::sync::atomic::Ordering::SeqCst),
            "non-camera domains must never prepend VisionCueCameraFmt"
        );

        // Audio semantic checkpoint uses AudioUnderstander::understand_audio_pcm16k_with_schema.
        let understander = MockAudioUnderstander {
            reply: r#"{"changed":false,"stagnant":true,"salience":0.76,"subject_key":"steady_rain","observation":"steady_rain_70m","anchor_summary":"steady rain"}"#.into(),
            schema_calls: AtomicUsize::new(0),
            saw_camera_prompt: AtomicBool::new(false),
        };
        assert!(world
            .evaluate_audio_semantic_checkpoint(&AudioSemanticCheckpointInput {
                domain: SenseDomain::Ambient,
                samples_16k: &[0.0f32; 160],
                current_summary: "steady rain",
                understander: &understander,
                at: 100.0,
            })
            .unwrap()
            .is_none());
        let aud_obs = world
            .evaluate_audio_semantic_checkpoint(&AudioSemanticCheckpointInput {
                domain: SenseDomain::Ambient,
                samples_16k: &[0.0f32; 160],
                current_summary: "steady rain",
                understander: &understander,
                at: 4300.0,
            })
            .unwrap()
            .expect("audio semantic persistence fires");
        assert_eq!(aud_obs.domain, SenseDomain::Ambient);
        assert_eq!(
            understander.schema_calls.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert!(
            !understander.saw_camera_prompt.load(std::sync::atomic::Ordering::SeqCst),
            "audio domains must never prepend VisionCueCameraFmt"
        );
    }

    #[test]
    fn clock_advancement_and_silent_heartbeats_reach_screen_game_and_pc_audio_persistence() {
        let world = SpatiotemporalWorld::new();

        // Screen: single initial ScreenVision, then static_frame heartbeat 31m later -> ScreenStagnation!
        let _ = world.record_slot_update(
            SenseSlotId::ScreenVision,
            &SlotValue::ScreenVision {
                description: "compiler output".into(),
            },
            100.0,
        );
        let screen_obs = world.note_screen_static(2000.0);
        assert!(screen_obs
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::ScreenStagnation));

        // GameWorld: single initial addon state, then unchanged heartbeat 31m later -> GameStuckDwell!
        let mut game_entries = std::collections::BTreeMap::new();
        game_entries.insert(
            "game".to_string(),
            wife_mind::slots::AddonStateEntry {
                addon_id: "game".into(),
                summary: "dungeon_room_4".into(),
                abilities: Vec::new(),
                updated_at: 100.0,
                ttl_secs: None,
                trust: wife_mind::provenance::TrustLevel::AppFact,
            },
        );
        let _ = world.record_slot_update(
            SenseSlotId::AddonState,
            &SlotValue::AddonState(game_entries),
            100.0,
        );
        let game_obs = world.note_game_unchanged(2000.0);
        assert!(game_obs
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::GameStuckDwell));

        // PcAudio: active playback followed by CED silence heartbeat -> PcAudioProlongedSilence!
        let _ = world.record_slot_update(
            SenseSlotId::PcAudio,
            &SlotValue::PcAudio {
                kind: AudioKind::Music,
                content: "track_1".into(),
            },
            100.0,
        );
        assert!(world.note_pc_audio_silence(200.0).is_empty());
        let sil_obs = world.note_pc_audio_silence(3900.0);
        assert!(sil_obs
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::PcAudioProlongedSilence));
    }

    #[test]
    fn fine_grained_capability_disable_purges_only_revoked_channel() {
        let world = SpatiotemporalWorld::new();
        // Trigger BOTH mobile_hr_drift (HeartRate) and mobile_dark_room (DeviceState)
        // with fresh live telemetry heartbeats within telemetry_stale_secs.
        let _ = world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Calm), 100.0);
        let _ = world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Elevated), 200.0);
        let _ = world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Elevated), 1440.0);
        let _ = world.record_slot_update(
            SenseSlotId::PhoneNight,
            &SlotValue::PhoneNight(PhoneStateKind::DarkRoom),
            100.0,
        );
        let _ = world.record_slot_update(
            SenseSlotId::PhoneNight,
            &SlotValue::PhoneNight(PhoneStateKind::DarkRoom),
            1440.0,
        );
        let active = world.active_observations(1500.0);
        assert!(active.iter().any(|o| o.kind == SpatiotemporalKind::MobileHrDrift));
        assert!(active
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::MobileDarkRoomPersistence));

        // Revoke ONLY HeartRate while keeping DeviceState enabled.
        let mut policy = PreferencePolicy::default();
        policy.heart_rate_enabled = false;
        policy.device_state_enabled = true;
        let hw = RuntimeHardwareState {
            heart_rate_connected: true,
            device_state_available: true,
            ..Default::default()
        };
        let caps = CapabilitySet::from_policy(&policy, &hw);
        world.apply_capabilities(&caps);

        let after = world.active_observations(1500.0);
        assert!(after.iter().all(|o| o.kind != SpatiotemporalKind::MobileHrDrift));
        assert!(after
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::MobileDarkRoomPersistence));
    }

    #[test]
    fn ambient_mic_desktop_and_live_world_activity_freshness_work_end_to_end() {
        let live = crate::senses::world_state::LiveWorld::new();
        live.record_user_activity(true, 100.0);
        assert!(live.is_user_active(350.0));
        // Past user_active_fresh_secs (300s) -> stale activity returns false!
        assert!(!live.is_user_active(500.0));

        // Ambient sound persistence with live heartbeat + vocal fatigue cluster.
        live.set_sense_value(
            SenseSlotId::AmbientSound,
            SlotValue::AmbientSounds(vec![AmbientSoundKind::Rain]),
            100.0,
        );
        live.set_sense_value(
            SenseSlotId::AmbientSound,
            SlotValue::AmbientSounds(vec![AmbientSoundKind::Rain]),
            1940.0,
        );
        assert!(live
            .spatiotemporal()
            .active_observations(2000.0)
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::AmbientPersistence));
        live.set_sense_value(SenseSlotId::VocalEvent, SlotValue::VocalEvent(VocalKind::LongSigh), 100.0);
        live.set_sense_value(SenseSlotId::VocalEvent, SlotValue::VocalEvent(VocalKind::LongSigh), 300.0);
        live.set_sense_value(SenseSlotId::VocalEvent, SlotValue::VocalEvent(VocalKind::LongSigh), 500.0);
        assert!(live
            .spatiotemporal()
            .active_observations(500.0)
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::AmbientVocalFatigue));

        // Mic voice prosody fatigue + reset on recovery.
        live.set_sense_value(SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(ProsodyKind::Tired), 100.0);
        live.set_sense_value(SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(ProsodyKind::Tired), 600.0);
        live.set_sense_value(SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(ProsodyKind::Tired), 1100.0);
        assert!(live
            .spatiotemporal()
            .active_observations(1100.0)
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::VoiceFatiguePersistence));
        live.set_sense_value(SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(ProsodyKind::Smiling), 1200.0);
        assert!(live
            .spatiotemporal()
            .active_observations(1200.0)
            .iter()
            .all(|o| o.kind != SpatiotemporalKind::VoiceFatiguePersistence));
    }

    #[test]
    fn pc_audio_paused_past_staleness_transitions_to_silence_instead_of_false_loop() {
        let world = SpatiotemporalWorld::new();
        let _ = world.record_slot_update(
            SenseSlotId::PcAudio,
            &SlotValue::PcAudio {
                kind: AudioKind::Music,
                content: "chill playlist".into(),
            },
            100.0,
        );
        // Music pauses and no more active audio arrives for 45 minutes:
        // must NEVER falsely trigger PcAudioLoop!
        let at_45m = world.active_observations(2800.0);
        assert!(
            at_45m.iter().all(|o| o.kind != SpatiotemporalKind::PcAudioLoop),
            "paused PC audio must not trigger PcAudioLoop: {at_45m:?}"
        );
        // After 60 minutes without active audio -> transitions to PcAudioProlongedSilence.
        let at_62m = world.active_observations(3820.0);
        assert!(
            at_62m
                .iter()
                .any(|o| o.kind == SpatiotemporalKind::PcAudioProlongedSilence),
            "paused PC audio must transition to PcAudioProlongedSilence: {at_62m:?}"
        );

        // Conversely, live repeating active audio within pc_audio_active_stale_secs DOES trigger PcAudioLoop.
        let live_world = SpatiotemporalWorld::new();
        let _ = live_world.record_slot_update(
            SenseSlotId::PcAudio,
            &SlotValue::PcAudio {
                kind: AudioKind::Music,
                content: "chill playlist".into(),
            },
            100.0,
        );
        let _ = live_world.record_slot_update(
            SenseSlotId::PcAudio,
            &SlotValue::PcAudio {
                kind: AudioKind::Music,
                content: "chill playlist".into(),
            },
            2760.0,
        );
        let loop_obs = live_world.active_observations(2820.0);
        assert!(loop_obs
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::PcAudioLoop));
    }

    #[test]
    fn liveness_staleness_and_away_gates_prevent_ghost_alerts_across_domains() {
        // 1. DesktopOs: away reset and stale lack of heartbeat prevent DesktopContinuousDwell.
        let desktop_world = SpatiotemporalWorld::new();
        let fg = SlotValue::FgWindow {
            app: "code.exe".into(),
            title: "main.rs".into(),
        };
        let _ = desktop_world.record_slot_update(SenseSlotId::FgWindow, &fg, 100.0);
        desktop_world.note_desktop_away();
        assert!(desktop_world
            .active_observations(6000.0)
            .iter()
            .all(|o| o.kind != SpatiotemporalKind::DesktopContinuousDwell));

        let stale_desktop = SpatiotemporalWorld::new();
        let _ = stale_desktop.record_slot_update(SenseSlotId::FgWindow, &fg, 100.0);
        assert!(stale_desktop
            .active_observations(6000.0)
            .iter()
            .all(|o| o.kind != SpatiotemporalKind::DesktopContinuousDwell));

        // 2. GameWorld: stale addon past game_active_stale_secs emits neither Stuck nor Marathon.
        let game_world = SpatiotemporalWorld::new();
        let mut boss_entries = std::collections::BTreeMap::new();
        boss_entries.insert(
            "game".to_string(),
            wife_mind::slots::AddonStateEntry {
                addon_id: "game".into(),
                summary: "boss_room".into(),
                abilities: Vec::new(),
                updated_at: 100.0,
                ttl_secs: None,
                trust: wife_mind::provenance::TrustLevel::AppFact,
            },
        );
        let _ = game_world.record_slot_update(
            SenseSlotId::AddonState,
            &SlotValue::AddonState(boss_entries),
            100.0,
        );
        let stale_game = game_world.active_observations(7500.0);
        assert!(stale_game.is_empty(), "stale game addon must emit nothing: {stale_game:?}");

        // 3. Mobile: single HR/DarkRoom/HeadPosture sample followed by disconnect emits zero ghost alerts.
        let mobile_world = SpatiotemporalWorld::new();
        let _ = mobile_world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Calm), 100.0);
        let _ = mobile_world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Elevated), 200.0);
        let _ = mobile_world.record_slot_update(
            SenseSlotId::PhoneNight,
            &SlotValue::PhoneNight(PhoneStateKind::DarkRoom),
            100.0,
        );
        let _ = mobile_world.record_slot_update(
            SenseSlotId::HeadPosture,
            &SlotValue::HeadPosture {
                posture: PostureKind::Sitting,
                secs: 60,
            },
            100.0,
        );
        let stale_mobile = mobile_world.active_observations(4000.0);
        assert!(
            stale_mobile.is_empty(),
            "disconnected mobile telemetry must emit zero ghost alerts: {stale_mobile:?}"
        );

        // 4. Ambient: stale sound past ambient_active_stale_secs or explicit note_ambient_inactive clears state.
        let amb_world = SpatiotemporalWorld::new();
        let _ = amb_world.record_slot_update(
            SenseSlotId::AmbientSound,
            &SlotValue::AmbientSounds(vec![AmbientSoundKind::Rain]),
            100.0,
        );
        assert!(amb_world.active_observations(2000.0).is_empty());

        let amb_inactive = SpatiotemporalWorld::new();
        let _ = amb_inactive.record_slot_update(
            SenseSlotId::AmbientSound,
            &SlotValue::AmbientSounds(vec![AmbientSoundKind::Rain]),
            100.0,
        );
        amb_inactive.note_ambient_inactive();
        assert!(amb_inactive.active_observations(150.0).is_empty());

        // 5. Screen: single capture followed by stopped/stale polling (> screen_active_stale_secs)
        // or note_desktop_away() must emit zero ghost ScreenStagnation.
        let stale_screen = SpatiotemporalWorld::new();
        let _ = stale_screen.record_slot_update(
            SenseSlotId::ScreenVision,
            &SlotValue::ScreenVision {
                description: "editor open".into(),
            },
            100.0,
        );
        assert!(
            stale_screen
                .active_observations(2000.0)
                .iter()
                .all(|o| o.kind != SpatiotemporalKind::ScreenStagnation),
            "stale screen channel without fresh heartbeat must never emit ScreenStagnation"
        );
        stale_screen.note_desktop_away();
        assert!(stale_screen.channel_state(SenseSlotId::ScreenVision).is_none());
    }

    #[test]
    fn clear_slot_purges_associated_cooldowns_for_clean_reenable() {
        let world = SpatiotemporalWorld::new();
        let _ = world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Calm), 100.0);
        let _ = world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Elevated), 200.0);
        let _ = world.record_slot_update(SenseSlotId::Hr, &SlotValue::Hr(HrLevel::Elevated), 1440.0);
        let obs = world.active_observations(1500.0);
        assert!(obs.iter().any(|o| o.kind == SpatiotemporalKind::MobileHrDrift));
        world.mark_delivered(SenseDomain::Mobile, "mobile_hr_drift", 1500.0);
        assert!(world.is_in_cooldown(SenseDomain::Mobile, "mobile_hr_drift", 1600.0));

        // Disabling HeartRate clears slot + purges associated cooldown so re-enable starts fresh.
        world.clear_slot(SenseSlotId::Hr);
        assert!(!world.is_in_cooldown(SenseDomain::Mobile, "mobile_hr_drift", 1600.0));

        // Same check for PhoneNight and HeadPosture.
        world.mark_delivered(SenseDomain::Mobile, "mobile_dark_room", 1500.0);
        world.clear_slot(SenseSlotId::PhoneNight);
        assert!(!world.is_in_cooldown(SenseDomain::Mobile, "mobile_dark_room", 1600.0));

        world.mark_delivered(SenseDomain::Mobile, "mobile_posture", 1500.0);
        world.clear_slot(SenseSlotId::HeadPosture);
        assert!(!world.is_in_cooldown(SenseDomain::Mobile, "mobile_posture", 1600.0));
    }
}
