use crate::core_types::capability::{CapabilityId, CapabilitySet, ClosedChannel};
use crate::core_types::emotion_constants::FeelingId;
use crate::core_types::provenance::TrustLevel;
use crate::core_types::spec::MindSpec;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use wife_i18n::{HerLocale, PromptKey, PromptText};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefreshMode {
    Timer,
    Event,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotTtl {
    Persistent,
    Seconds(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Degree {
    Slight,
    Quite,
    Very,
    Extreme,
}

impl Degree {
    pub const fn prompt_key(self) -> PromptKey {
        match self {
            Self::Slight => PromptKey::DegreeSlight,
            Self::Quite => PromptKey::DegreeQuite,
            Self::Very => PromptKey::DegreeVery,
            Self::Extreme => PromptKey::DegreeExtreme,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HrLevel {
    Calm,
    Steady,
    Elevated,
    Spike,
}

impl HrLevel {
    pub const fn prompt_key(self) -> PromptKey {
        match self {
            Self::Calm => PromptKey::HrCalm,
            Self::Steady => PromptKey::HrSteady,
            Self::Elevated => PromptKey::HrElevated,
            Self::Spike => PromptKey::HrSpike,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepsActivity {
    Active,
    Sedentary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkoutKind {
    Running,
    Walking,
    Cycling,
    Swimming,
    Strength,
    Yoga,
    Hiit,
    Hiking,
    BallSport,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionKind {
    Walking,
    Running,
    Cycling,
    Vehicle,
    Stationary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostureKind {
    Unknown,
    Sitting,
    Standing,
    Lying,
    HeadDown,
    LyingSide,
    LyingBack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GestureKind {
    Nod,
    Shake,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnKind {
    TowardHer,
    AwayFromHer,
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicroMotionKind {
    BedTossing,
    ChairLeanBack,
    DeskHeadRest,
    RhythmicBob,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpressionKind {
    SilentSmile,
    Frown,
    SilentSigh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalKind {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProsodyKind {
    Calm,
    Smiling,
    Tired,
    TiredSigh,
    Hurried,
    Choked,
    Hurt,
    Happy,
    Irritated,
    Low,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputKind {
    Text,
    Voice,
    Photo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmbientSoundKind {
    Rain,
    Wind,
    Waves,
    Water,
    Birds,
    Insects,
    Thunder,
    Fire,
    LightMusic,
    Voices,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioKind {
    Speech,
    Music,
    Sfx,
    Ambient,
    Silence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameChangeKind {
    Window,
    Scene,
    Scroll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhoneStateKind {
    Charging,
    Focused,
    Settled,
    DarkRoom,
    AboveFace,
    PluggedIn,
    LateWake,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EarbudStateKind {
    Connected,
    JustConnected,
    SingleOff,
    Removed,
    Disconnected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SomaticKind {
    Afterglow,
    Sleepiness,
    Arousal,
    Inertia(FeelingId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntimacyPhaseKind {
    Approach,
    Mutual,
    Slower,
    Aftercare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperienceLevel {
    L0,
    L1,
    L2,
    L3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepPhaseKind {
    P1,
    P2,
    P3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepVoiceMode {
    Breath,
    Whisper,
    Story,
}

/// Maximum bounded transient events retained in `SenseSlotId::AddonEvents`.
pub const MAX_ADDON_EVENTS_RING: usize = 8;
/// Maximum bounded action receipts retained in `SenseSlotId::AddonActionReceipts`.
pub const MAX_ADDON_RECEIPTS_RING: usize = 8;
/// Default short TTL (seconds) for transient addon events.
pub const DEFAULT_ADDON_EVENT_TTL_SECS: f64 = 60.0;
/// Default TTL (seconds) for addon action receipts.
pub const DEFAULT_ADDON_RECEIPT_TTL_SECS: f64 = 180.0;

/// Persistent per-addon state entry stored in `SenseSlotId::AddonState`.
/// Disconnecting one addon removes ONLY its own key without clobbering other addons.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddonStateEntry {
    pub addon_id: String,
    pub summary: String,
    #[serde(default)]
    pub abilities: Vec<String>,
    pub updated_at: f64,
    #[serde(default)]
    pub ttl_secs: Option<f64>,
    #[serde(default)]
    pub trust: TrustLevel,
}

impl AddonStateEntry {
    pub fn is_valid(&self, now: f64) -> bool {
        if self.summary.trim().is_empty() || !now.is_finite() || !self.updated_at.is_finite() {
            return false;
        }
        match self.ttl_secs {
            None => true,
            Some(ttl) if ttl.is_finite() && ttl > 0.0 => {
                now >= self.updated_at && (now - self.updated_at) <= ttl
            }
            Some(_) => false,
        }
    }
}

/// Bounded transient event item stored in `SenseSlotId::AddonEvents`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddonEventItem {
    pub addon_id: String,
    pub kind: String,
    pub text: String,
    pub at: f64,
    pub ttl_secs: f64,
    #[serde(default)]
    pub trust: TrustLevel,
}

impl AddonEventItem {
    pub fn is_valid(&self, now: f64) -> bool {
        !self.text.trim().is_empty()
            && now.is_finite()
            && self.at.is_finite()
            && self.ttl_secs.is_finite()
            && self.ttl_secs > 0.0
            && now >= self.at
            && (now - self.at) <= self.ttl_secs
    }
}

/// Bounded action receipt item stored in `SenseSlotId::AddonActionReceipts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AddonActionReceipt {
    pub addon_id: String,
    pub action: String,
    pub ok: bool,
    pub summary: String,
    pub at: f64,
    pub ttl_secs: f64,
    #[serde(default)]
    pub trust: TrustLevel,
}

impl AddonActionReceipt {
    pub fn is_valid(&self, now: f64) -> bool {
        !self.summary.trim().is_empty()
            && now.is_finite()
            && self.at.is_finite()
            && self.ttl_secs.is_finite()
            && self.ttl_secs > 0.0
            && now >= self.at
            && (now - self.at) <= self.ttl_secs
    }
}

/// Structured cross-modal spatiotemporal observation cue rendered strictly via `HerLocale`
/// templates (`locales/ja/prompt_slots.toml` `[spatiotemporal]`), ensuring zero hardcoded
/// English leaks into pure-Japanese L5 context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpatiotemporalCue {
    AmbientDarkening { mins: u32 },
    ProlongedStillPosture { mins: u32 },
    ScreenStagnation { mins: u32 },
    DesktopContinuousDwell { mins: u32 },
    PcAudioLoop { mins: u32 },
    PcAudioProlongedSilence { mins: u32 },
    AmbientPersistence { mins: u32 },
    AmbientVocalFatigue { count: u32, mins: u32 },
    VoiceFatiguePersistence { count: u32, mins: u32 },
    MobileDarkRoom { mins: u32 },
    MobileHrDrift { mins: u32 },
    MobileProlongedPosture { mins: u32 },
    GameStuckDwell { mins: u32 },
    GameMarathonDwell { mins: u32 },
    /// Model-generated cross-timespan semantic observation (already generated in `her_lang`).
    SemanticObservation { text: String },
}

fn st_span(her: &HerLocale<'_>, mins: u32) -> PromptText {
    let key = if mins < 45 {
        PromptKey::SpanMedium
    } else {
        PromptKey::SpanVeryLong
    };
    her.text(key)
}

fn st_freq(her: &HerLocale<'_>, count: u32) -> PromptText {
    let key = if count >= 3 {
        PromptKey::FreqMany
    } else {
        PromptKey::FreqFew
    };
    her.text(key)
}

/// Render a qualitative return-after-away cue strictly through `HerLocale`.
pub fn render_back_after(her: &HerLocale<'_>, secs: u32) -> PromptText {
    let span_key = if secs < 300 {
        PromptKey::AwaySpanShort
    } else if secs < 1800 {
        PromptKey::AwaySpanMedium
    } else {
        PromptKey::AwaySpanLong
    };
    her.fmt_slot_back_after(her.text(span_key).as_str())
}

/// Render a structured `SpatiotemporalCue` strictly through `HerLocale`.
pub fn render_spatiotemporal_cue(her: &HerLocale<'_>, cue: &SpatiotemporalCue) -> String {
    match cue {
        SpatiotemporalCue::AmbientDarkening { mins } => her
            .fmt_spatiotemporal_ambient_darkening(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::ProlongedStillPosture { mins } => her
            .fmt_spatiotemporal_prolonged_still_posture(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::ScreenStagnation { mins } => her
            .fmt_spatiotemporal_screen_stagnation(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::DesktopContinuousDwell { mins } => her
            .fmt_spatiotemporal_desktop_continuous_dwell(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::PcAudioLoop { mins } => her
            .fmt_spatiotemporal_pc_audio_loop(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::PcAudioProlongedSilence { mins } => her
            .fmt_spatiotemporal_pc_audio_prolonged_silence(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::AmbientPersistence { mins } => her
            .fmt_spatiotemporal_ambient_persistence(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::AmbientVocalFatigue { count, mins } => her
            .fmt_spatiotemporal_ambient_vocal_fatigue(
                st_freq(her, *count).as_str(),
                st_span(her, *mins).as_str(),
            )
            .into_string(),
        SpatiotemporalCue::VoiceFatiguePersistence { count, mins } => her
            .fmt_spatiotemporal_voice_fatigue_persistence(
                st_freq(her, *count).as_str(),
                st_span(her, *mins).as_str(),
            )
            .into_string(),
        SpatiotemporalCue::MobileDarkRoom { mins } => her
            .fmt_spatiotemporal_mobile_dark_room(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::MobileHrDrift { mins } => her
            .fmt_spatiotemporal_mobile_hr_drift(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::MobileProlongedPosture { mins } => her
            .fmt_spatiotemporal_mobile_prolonged_posture(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::GameStuckDwell { mins } => her
            .fmt_spatiotemporal_game_stuck_dwell(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::GameMarathonDwell { mins } => her
            .fmt_spatiotemporal_game_marathon_dwell(st_span(her, *mins).as_str())
            .into_string(),
        SpatiotemporalCue::SemanticObservation { text } => text.trim().to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotValue {
    FgWindow {
        app: String,
        title: String,
    },
    ScreenVision {
        description: String,
    },
    ScreenOcr {
        text: String,
    },
    ScreenDelta {
        change: FrameChangeKind,
    },
    MediaPlaying {
        app: String,
        title: String,
    },
    MediaStopped,
    PcAudio {
        kind: AudioKind,
        content: String,
    },
    PcRhythm {
        mins: u32,
        secs: u32,
        switches: u32,
    },
    AmbientSounds(Vec<AmbientSoundKind>),
    AmbientQuiet,
    VocalEvent(VocalKind),
    VoiceProsody(ProsodyKind),
    InputMode(InputKind),
    AsrUnsure,
    CameraScene {
        description: String,
    },
    MicroExpr(ExpressionKind),
    Hr(HrLevel),
    SleepRest {
        hours: f32,
    },
    Steps {
        steps: u32,
        activity: StepsActivity,
    },
    Workout {
        mins: u32,
        kind: WorkoutKind,
    },
    AudioExposureLoud,
    Motion(MotionKind),
    HeadPosture {
        posture: PostureKind,
        secs: u32,
    },
    HeadGesture(GestureKind),
    HeadTurn(TurnKind),
    HeadMicro(MicroMotionKind),
    MovingAway {
        meters: f32,
    },
    StairsClimbed {
        floors: u32,
    },
    PhonePowerFocus(PhoneStateKind),
    Earbud(EarbudStateKind),
    PhoneNight(PhoneStateKind),
    HerMood(Vec<(FeelingId, Degree)>),
    HerBody {
        posture: PostureKind,
        pose: String,
    },
    HerSomatic(SomaticKind),
    IntimatePhase {
        phase: IntimacyPhaseKind,
        experience: ExperienceLevel,
    },
    ClimateWarm,
    SleepCompanion {
        mins: u32,
        sound: SleepVoiceMode,
        phase: SleepPhaseKind,
    },
    InterruptedUnsaid {
        words: String,
    },
    BackAfter {
        secs: u32,
    },
    HerActivity {
        summary: String,
    },
    DueThread {
        summary: String,
    },
    TimeAnchor {
        anchor: String,
    },
    ProactiveTrigger {
        reason: String,
    },
    VisualObservation {
        description: String,
    },
    Calculation {
        result: String,
    },
    SupersededFact {
        summary: String,
    },
    AddonState(BTreeMap<String, AddonStateEntry>),
    AddonEvents(Vec<AddonEventItem>),
    AddonActionReceipts(Vec<AddonActionReceipt>),
}

pub fn quantize_steps(steps: u32) -> u32 {
    if steps == 0 {
        return 0;
    }
    let spec = &MindSpec::global().slots;
    let band = if steps >= spec.steps_large_threshold {
        spec.steps_large_band.max(1)
    } else {
        spec.steps_small_band.max(1)
    };
    (steps / band) * band
}

pub fn quantize_posture_secs(secs: u32) -> u32 {
    let spec = &MindSpec::global().slots;
    if secs == 0 {
        0
    } else if secs < spec.posture_bucket_1_secs {
        spec.posture_bucket_1_secs / 2
    } else if secs < spec.posture_bucket_2_secs {
        spec.posture_bucket_1_secs
    } else if secs < spec.posture_bucket_3_secs {
        spec.posture_bucket_2_secs
    } else if secs < spec.posture_bucket_4_secs {
        spec.posture_bucket_3_secs
    } else if secs < spec.posture_bucket_5_secs {
        spec.posture_bucket_4_secs
    } else {
        spec.posture_bucket_5_secs
    }
}

fn normalize_slot_value(value: SlotValue) -> SlotValue {
    match value {
        SlotValue::Steps { steps, activity } => SlotValue::Steps {
            steps: quantize_steps(steps),
            activity,
        },
        SlotValue::HeadPosture { posture, secs } => SlotValue::HeadPosture {
            posture,
            secs: quantize_posture_secs(secs),
        },
        other => other,
    }
}

pub fn render_slot_value(her: &HerLocale<'_>, value: &SlotValue) -> PromptText {
    match value {
        SlotValue::FgWindow { app, title } => her.fmt_slot_fg_window(app, title),
        SlotValue::ScreenVision { description } => her.fmt_slot_screen_vision(description),
        SlotValue::ScreenOcr { text } => her.fmt_slot_screen_ocr(text),
        SlotValue::ScreenDelta { change } => {
            let k = match change {
                FrameChangeKind::Window => PromptKey::FrameWindow,
                FrameChangeKind::Scene => PromptKey::FrameScene,
                FrameChangeKind::Scroll => PromptKey::FrameScroll,
            };
            her.fmt_slot_screen_delta(her.text(k).as_str())
        }
        SlotValue::MediaPlaying { app, title } => her.fmt_slot_media_playing(app, title),
        SlotValue::MediaStopped => her.text(PromptKey::DetailMediaStopped),
        SlotValue::PcAudio { kind, content } => {
            let k = match kind {
                AudioKind::Speech => PromptKey::AudioSpeech,
                AudioKind::Music => PromptKey::AudioMusic,
                AudioKind::Sfx => PromptKey::AudioSfx,
                AudioKind::Ambient => PromptKey::AudioAmbient,
                AudioKind::Silence => PromptKey::DetailAmbientQuiet,
            };
            her.fmt_slot_pc_audio(content, her.text(k).as_str())
        }
        SlotValue::PcRhythm {
            mins,
            secs,
            switches,
        } => {
            let k = if *switches >= 8 {
                PromptKey::PcRhythmRestless
            } else if *mins >= 30 && *secs >= 10 {
                PromptKey::PcRhythmLongFocusPause
            } else if *mins >= 30 {
                PromptKey::PcRhythmLongFocus
            } else if *secs >= 10 {
                PromptKey::PcRhythmBriefPause
            } else {
                PromptKey::PcRhythmSteady
            };
            her.fmt_slot_pc_rhythm(her.text(k).as_str())
        }
        SlotValue::AmbientSounds(list) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = list
                .iter()
                .map(|s| {
                    let k = match s {
                        AmbientSoundKind::Rain => PromptKey::AmbientRain,
                        AmbientSoundKind::Wind => PromptKey::AmbientWind,
                        AmbientSoundKind::Waves => PromptKey::AmbientWaves,
                        AmbientSoundKind::Water => PromptKey::AmbientWater,
                        AmbientSoundKind::Birds => PromptKey::AmbientBirds,
                        AmbientSoundKind::Insects => PromptKey::AmbientInsects,
                        AmbientSoundKind::Thunder => PromptKey::AmbientThunder,
                        AmbientSoundKind::Fire => PromptKey::AmbientFire,
                        AmbientSoundKind::LightMusic => PromptKey::AmbientLightMusic,
                        AmbientSoundKind::Voices => PromptKey::AmbientVoices,
                    };
                    her.text(k).into_string()
                })
                .collect::<Vec<_>>()
                .join(sep.as_str());
            her.fmt_slot_ambient_sound(&joined)
        }
        SlotValue::AmbientQuiet => her.text(PromptKey::DetailAmbientQuiet),
        SlotValue::VocalEvent(kind) => {
            let k = match kind {
                VocalKind::Laugh => PromptKey::VocalLaugh,
                VocalKind::Chuckle => PromptKey::VocalChuckle,
                VocalKind::Sigh => PromptKey::VocalSigh,
                VocalKind::LongSigh => PromptKey::VocalLongSigh,
                VocalKind::Cough => PromptKey::VocalCough,
                VocalKind::Sneeze => PromptKey::VocalSneeze,
                VocalKind::Sob => PromptKey::VocalSob,
                VocalKind::Sniff => PromptKey::VocalSniff,
                VocalKind::ThroatClear => PromptKey::VocalThroatClear,
                VocalKind::Yawn => PromptKey::VocalYawn,
                VocalKind::Gasp => PromptKey::VocalGasp,
            };
            her.fmt_slot_vocal_event(her.text(k).as_str())
        }
        SlotValue::VoiceProsody(kind) => {
            let k = match kind {
                ProsodyKind::Calm => PromptKey::ProsodyCalm,
                ProsodyKind::Smiling => PromptKey::ProsodySmiling,
                ProsodyKind::Tired => PromptKey::ProsodyTired,
                ProsodyKind::TiredSigh => PromptKey::ProsodyTiredSigh,
                ProsodyKind::Hurried => PromptKey::ProsodyHurried,
                ProsodyKind::Choked => PromptKey::ProsodyChoked,
                ProsodyKind::Hurt => PromptKey::ProsodyHurt,
                ProsodyKind::Happy => PromptKey::ProsodyHappy,
                ProsodyKind::Irritated => PromptKey::ProsodyIrritated,
                ProsodyKind::Low => PromptKey::ProsodyLow,
            };
            her.fmt_slot_voice_prosody(her.text(k).as_str())
        }
        SlotValue::InputMode(kind) => {
            let k = match kind {
                InputKind::Text => PromptKey::InputText,
                InputKind::Voice => PromptKey::InputVoice,
                InputKind::Photo => PromptKey::InputPhoto,
            };
            her.fmt_slot_input_mode(her.text(k).as_str())
        }
        SlotValue::AsrUnsure => her.text(PromptKey::SlotAsrUnsure),
        SlotValue::CameraScene { description } => her.fmt_slot_camera_scene(description),
        SlotValue::MicroExpr(kind) => {
            let k = match kind {
                ExpressionKind::SilentSmile => PromptKey::ExpressionSilentSmile,
                ExpressionKind::Frown => PromptKey::ExpressionFrown,
                ExpressionKind::SilentSigh => PromptKey::ExpressionSilentSigh,
            };
            her.fmt_slot_micro_expr(her.text(k).as_str())
        }
        SlotValue::Hr(level) => her.fmt_slot_hr(her.text(level.prompt_key()).as_str()),
        SlotValue::SleepRest { hours } => {
            let k = if *hours < 5.0 {
                PromptKey::SleepBandVeryShort
            } else if *hours < 6.5 {
                PromptKey::SleepBandShort
            } else if *hours <= 9.0 {
                PromptKey::SleepBandNormal
            } else {
                PromptKey::SleepBandLong
            };
            her.fmt_slot_sleep_rest(her.text(k).as_str())
        }
        SlotValue::Steps { activity, .. } => {
            let k = match activity {
                StepsActivity::Active => PromptKey::StepsActive,
                StepsActivity::Sedentary => PromptKey::StepsSedentary,
            };
            her.fmt_slot_steps(her.text(k).as_str())
        }
        SlotValue::Workout { mins, kind } => {
            let k = match kind {
                WorkoutKind::Running => PromptKey::WorkoutRunning,
                WorkoutKind::Walking => PromptKey::WorkoutWalking,
                WorkoutKind::Cycling => PromptKey::WorkoutCycling,
                WorkoutKind::Swimming => PromptKey::WorkoutSwimming,
                WorkoutKind::Strength => PromptKey::WorkoutStrength,
                WorkoutKind::Yoga => PromptKey::WorkoutYoga,
                WorkoutKind::Hiit => PromptKey::WorkoutHiit,
                WorkoutKind::Hiking => PromptKey::WorkoutHiking,
                WorkoutKind::BallSport => PromptKey::WorkoutBallSport,
                WorkoutKind::Other => PromptKey::WorkoutOther,
            };
            let span_k = if *mins < 20 {
                PromptKey::WorkoutSpanLight
            } else if *mins < 50 {
                PromptKey::WorkoutSpanModerate
            } else {
                PromptKey::WorkoutSpanLong
            };
            her.fmt_slot_workout(her.text(k).as_str(), her.text(span_k).as_str())
        }
        SlotValue::AudioExposureLoud => her.text(PromptKey::SlotAudioExposureLoud),
        SlotValue::Motion(kind) => {
            let k = match kind {
                MotionKind::Walking => PromptKey::MotionWalking,
                MotionKind::Running => PromptKey::MotionRunning,
                MotionKind::Cycling => PromptKey::MotionCycling,
                MotionKind::Vehicle => PromptKey::MotionVehicle,
                MotionKind::Stationary => PromptKey::MotionStationary,
            };
            her.fmt_slot_motion(her.text(k).as_str())
        }
        SlotValue::HeadPosture { posture, secs } => {
            let k = posture_key(*posture);
            let span_k = if *secs < 600 {
                PromptKey::SpanShort
            } else if *secs < 1800 {
                PromptKey::SpanMedium
            } else if *secs < 3600 {
                PromptKey::SpanLong
            } else {
                PromptKey::SpanVeryLong
            };
            her.fmt_slot_head_posture(her.text(k).as_str(), her.text(span_k).as_str())
        }
        SlotValue::HeadGesture(kind) => {
            let k = match kind {
                GestureKind::Nod => PromptKey::GestureNod,
                GestureKind::Shake => PromptKey::GestureShake,
            };
            her.fmt_slot_head_gesture(her.text(k).as_str())
        }
        SlotValue::HeadTurn(kind) => {
            let k = match kind {
                TurnKind::TowardHer => PromptKey::TurnTowardHer,
                TurnKind::AwayFromHer => PromptKey::TurnAwayFromHer,
                TurnKind::Left => PromptKey::TurnLeft,
                TurnKind::Right => PromptKey::TurnRight,
            };
            her.fmt_slot_head_turn(her.text(k).as_str())
        }
        SlotValue::HeadMicro(kind) => {
            let k = match kind {
                MicroMotionKind::BedTossing => PromptKey::MicroMotionBedTossing,
                MicroMotionKind::ChairLeanBack => PromptKey::MicroMotionChairLeanBack,
                MicroMotionKind::DeskHeadRest => PromptKey::MicroMotionDeskHeadRest,
                MicroMotionKind::RhythmicBob => PromptKey::MicroMotionRhythmicBob,
            };
            her.fmt_slot_head_micro(her.text(k).as_str())
        }
        SlotValue::MovingAway { meters } => {
            let k = if *meters < 5.0 {
                PromptKey::DistanceNear
            } else {
                PromptKey::DistanceFar
            };
            her.fmt_slot_moving_away(her.text(k).as_str())
        }
        SlotValue::StairsClimbed { floors } => {
            let k = if *floors <= 2 {
                PromptKey::StairsSpanFew
            } else {
                PromptKey::StairsSpanMany
            };
            her.fmt_slot_stairs_climbed(her.text(k).as_str())
        }
        SlotValue::PhonePowerFocus(state) => {
            her.fmt_slot_phone_power_focus(her.text(phone_key(*state)).as_str())
        }
        SlotValue::Earbud(state) => {
            let k = match state {
                EarbudStateKind::Connected => PromptKey::EarbudConnected,
                EarbudStateKind::JustConnected => PromptKey::EarbudJustConnected,
                EarbudStateKind::SingleOff => PromptKey::EarbudSingleOff,
                EarbudStateKind::Removed => PromptKey::EarbudRemoved,
                EarbudStateKind::Disconnected => PromptKey::EarbudDisconnected,
            };
            her.fmt_slot_earbud(her.text(k).as_str())
        }
        SlotValue::PhoneNight(cue) => her.fmt_slot_phone_night(her.text(phone_key(*cue)).as_str()),
        SlotValue::HerMood(items) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = items
                .iter()
                .map(|(feeling, degree)| {
                    her.fmt_detail_feeling(
                        her.text(degree.prompt_key()).as_str(),
                        her.text(feeling.prompt_key()).as_str(),
                    )
                    .into_string()
                })
                .collect::<Vec<_>>()
                .join(sep.as_str());
            her.fmt_slot_her_mood(&joined)
        }
        SlotValue::HerBody { posture, pose } => {
            her.fmt_slot_her_body(pose, her.text(posture_key(*posture)).as_str())
        }
        SlotValue::HerSomatic(state) => {
            let text = match state {
                SomaticKind::Afterglow => her.text(PromptKey::SomaticAfterglow),
                SomaticKind::Sleepiness => her.text(PromptKey::SomaticSleepiness),
                SomaticKind::Arousal => her.text(PromptKey::SomaticArousal),
                SomaticKind::Inertia(f) => {
                    her.fmt_somatic_inertia(her.text(f.prompt_key()).as_str())
                }
            };
            her.fmt_slot_her_somatic(text.as_str())
        }
        SlotValue::IntimatePhase { phase, experience } => {
            let pk = match phase {
                IntimacyPhaseKind::Approach => PromptKey::IntimacyApproach,
                IntimacyPhaseKind::Mutual => PromptKey::IntimacyMutual,
                IntimacyPhaseKind::Slower => PromptKey::IntimacySlower,
                IntimacyPhaseKind::Aftercare => PromptKey::IntimacyAftercare,
            };
            let ek = match experience {
                ExperienceLevel::L0 => PromptKey::ExperienceL0,
                ExperienceLevel::L1 => PromptKey::ExperienceL1,
                ExperienceLevel::L2 => PromptKey::ExperienceL2,
                ExperienceLevel::L3 => PromptKey::ExperienceL3,
            };
            her.fmt_slot_intimate_phase(her.text(ek).as_str(), her.text(pk).as_str())
        }
        SlotValue::ClimateWarm => her.text(PromptKey::SlotClimateWarm),
        SlotValue::SleepCompanion { sound, phase, .. } => {
            let sk = match sound {
                SleepVoiceMode::Breath => PromptKey::SleepBreath,
                SleepVoiceMode::Whisper => PromptKey::SleepWhisper,
                SleepVoiceMode::Story => PromptKey::SleepStory,
            };
            let pk = match phase {
                SleepPhaseKind::P1 => PromptKey::SleepP1,
                SleepPhaseKind::P2 => PromptKey::SleepP2,
                SleepPhaseKind::P3 => PromptKey::SleepP3,
            };
            her.fmt_slot_sleep_companion(her.text(pk).as_str(), her.text(sk).as_str())
        }
        SlotValue::InterruptedUnsaid { words } => her.fmt_slot_interrupted_unsaid(words),
        SlotValue::BackAfter { secs } => render_back_after(her, *secs),
        SlotValue::HerActivity { summary } => her.fmt_slot_her_activity(summary),
        SlotValue::DueThread { summary } => her.fmt_slot_due_thread(summary),
        SlotValue::TimeAnchor { anchor } => her.fmt_slot_time_anchor(anchor),
        SlotValue::ProactiveTrigger { reason } => her.fmt_slot_proactive_trigger(reason),
        SlotValue::VisualObservation { description } => {
            her.fmt_slot_visual_observation(description)
        }
        SlotValue::Calculation { result } => her.fmt_slot_calculation(result),
        SlotValue::SupersededFact { summary } => her.fmt_slot_superseded_fact(summary),
        SlotValue::AddonState(map) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = map
                .values()
                .filter(|e| !e.summary.trim().is_empty())
                .map(|e| format!("[{}] {}", e.addon_id, e.summary.trim()))
                .collect::<Vec<_>>()
                .join(sep.as_str());
            her.fmt_slot_addon_state(&joined)
        }
        SlotValue::AddonEvents(items) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = items
                .iter()
                .filter(|e| !e.text.trim().is_empty())
                .map(|e| format!("[{}] {}", e.addon_id, e.text.trim()))
                .collect::<Vec<_>>()
                .join(sep.as_str());
            her.fmt_slot_addon_events(&joined)
        }
        SlotValue::AddonActionReceipts(items) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = items
                .iter()
                .filter(|e| !e.summary.trim().is_empty())
                .map(|e| format!("[{}:{}] {}", e.addon_id, e.action, e.summary.trim()))
                .collect::<Vec<_>>()
                .join(sep.as_str());
            her.fmt_slot_addon_action_receipts(&joined)
        }
    }
}

fn render_slot_value_at(her: &HerLocale<'_>, value: &SlotValue, now: f64) -> Option<String> {
    match value {
        SlotValue::AddonState(map) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = map
                .values()
                .filter(|e| e.is_valid(now))
                .map(|e| format!("[{}] {}", e.addon_id, e.summary.trim()))
                .collect::<Vec<_>>()
                .join(sep.as_str());
            if joined.is_empty() {
                None
            } else {
                Some(her.fmt_slot_addon_state(&joined).into_string())
            }
        }
        SlotValue::AddonEvents(items) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = items
                .iter()
                .filter(|e| e.is_valid(now))
                .map(|e| format!("[{}] {}", e.addon_id, e.text.trim()))
                .collect::<Vec<_>>()
                .join(sep.as_str());
            if joined.is_empty() {
                None
            } else {
                Some(her.fmt_slot_addon_events(&joined).into_string())
            }
        }
        SlotValue::AddonActionReceipts(items) => {
            let sep = her.text(PromptKey::DetailListSep);
            let joined = items
                .iter()
                .filter(|e| e.is_valid(now))
                .map(|e| format!("[{}:{}] {}", e.addon_id, e.action, e.summary.trim()))
                .collect::<Vec<_>>()
                .join(sep.as_str());
            if joined.is_empty() {
                None
            } else {
                Some(her.fmt_slot_addon_action_receipts(&joined).into_string())
            }
        }
        other => {
            let text = render_slot_value(her, other).into_string();
            (!text.is_empty()).then_some(text)
        }
    }
}

const fn posture_key(p: PostureKind) -> PromptKey {
    match p {
        PostureKind::Unknown => PromptKey::PostureUnknown,
        PostureKind::Sitting => PromptKey::PostureSitting,
        PostureKind::Standing => PromptKey::PostureStanding,
        PostureKind::Lying => PromptKey::PostureLying,
        PostureKind::HeadDown => PromptKey::PostureHeadDown,
        PostureKind::LyingSide => PromptKey::PostureLyingSide,
        PostureKind::LyingBack => PromptKey::PostureLyingBack,
    }
}

const fn phone_key(p: PhoneStateKind) -> PromptKey {
    match p {
        PhoneStateKind::Charging => PromptKey::PhoneCharging,
        PhoneStateKind::Focused => PromptKey::PhoneFocused,
        PhoneStateKind::Settled => PromptKey::PhoneSettled,
        PhoneStateKind::DarkRoom => PromptKey::PhoneDarkRoom,
        PhoneStateKind::AboveFace => PromptKey::PhoneAboveFace,
        PhoneStateKind::PluggedIn => PromptKey::PhonePluggedIn,
        PhoneStateKind::LateWake => PromptKey::PhoneLateWake,
    }
}

/// Owning sense domain for each canonical slot in `SENSE_LIST`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SenseDomain {
    DesktopOs,
    Screen,
    PcAudio,
    Ambient,
    MicVoice,
    Camera,
    Mobile,
    GameWorld,
    Proprioception,
}

/// Canonical 56-slot identifier in fixed compile-time `SENSE_LIST` order.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SenseSlotId {
    FgWindow = 0,
    ScreenVision = 1,
    ScreenOcr = 2,
    ScreenDelta = 3,
    ScreenTrend = 4,
    MediaPlaying = 5,
    PcAudio = 6,
    PcAudioTrend = 7,
    PcRhythm = 8,
    DesktopTrend = 9,
    AmbientSound = 10,
    VocalEvent = 11,
    AmbientTrend = 12,
    VoiceProsody = 13,
    InputMode = 14,
    AsrUnsure = 15,
    MicVoiceTrend = 16,
    CameraScene = 17,
    MicroExpr = 18,
    CameraTrend = 19,
    Hr = 20,
    SleepRest = 21,
    Steps = 22,
    Workout = 23,
    AudioExposureLoud = 24,
    Motion = 25,
    HeadPosture = 26,
    HeadGesture = 27,
    HeadTurn = 28,
    HeadMicro = 29,
    MovingAway = 30,
    StairsClimbed = 31,
    PhonePowerFocus = 32,
    Earbud = 33,
    PhoneNight = 34,
    MobileTrend = 35,
    PcControlGate = 36,
    HerMood = 37,
    HerBody = 38,
    HerSomatic = 39,
    IntimatePhase = 40,
    ClimateWarm = 41,
    SleepCompanion = 42,
    InterruptedUnsaid = 43,
    BackAfter = 44,
    HerActivity = 45,
    DueThread = 46,
    TimeAnchor = 47,
    ProactiveTrigger = 48,
    VisualObservation = 49,
    Calculation = 50,
    SupersededFact = 51,
    AddonState = 52,
    AddonEvents = 53,
    AddonActionReceipts = 54,
    GameWorldTrend = 55,
}

impl SenseSlotId {
    pub const COUNT: usize = 56;

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn spec(self) -> &'static SenseSlotSpec {
        &SENSE_LIST[self as usize]
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FgWindow => "fg_window",
            Self::ScreenVision => "screen_vision",
            Self::ScreenOcr => "screen_ocr",
            Self::ScreenDelta => "screen_delta",
            Self::ScreenTrend => "screen_trend",
            Self::MediaPlaying => "media_playing",
            Self::PcAudio => "pc_audio",
            Self::PcAudioTrend => "pc_audio_trend",
            Self::PcRhythm => "pc_rhythm",
            Self::DesktopTrend => "desktop_trend",
            Self::AmbientSound => "ambient_sound",
            Self::VocalEvent => "vocal_event",
            Self::AmbientTrend => "ambient_trend",
            Self::VoiceProsody => "voice_prosody",
            Self::InputMode => "input_mode",
            Self::AsrUnsure => "asr_unsure",
            Self::MicVoiceTrend => "mic_voice_trend",
            Self::CameraScene => "camera_scene",
            Self::MicroExpr => "micro_expr",
            Self::CameraTrend => "camera_trend",
            Self::Hr => "hr",
            Self::SleepRest => "sleep_rest",
            Self::Steps => "steps",
            Self::Workout => "workout",
            Self::AudioExposureLoud => "audio_exposure_loud",
            Self::Motion => "motion",
            Self::HeadPosture => "head_posture",
            Self::HeadGesture => "head_gesture",
            Self::HeadTurn => "head_turn",
            Self::HeadMicro => "head_micro",
            Self::MovingAway => "moving_away",
            Self::StairsClimbed => "stairs_climbed",
            Self::PhonePowerFocus => "phone_power_focus",
            Self::Earbud => "earbud",
            Self::PhoneNight => "phone_night",
            Self::MobileTrend => "mobile_trend",
            Self::PcControlGate => "pc_control_gate",
            Self::HerMood => "her_mood",
            Self::HerBody => "her_body",
            Self::HerSomatic => "her_somatic",
            Self::IntimatePhase => "intimate_phase",
            Self::ClimateWarm => "climate_warm",
            Self::SleepCompanion => "sleep_companion",
            Self::InterruptedUnsaid => "interrupted_unsaid",
            Self::BackAfter => "back_after",
            Self::HerActivity => "her_activity",
            Self::DueThread => "due_thread",
            Self::TimeAnchor => "time_anchor",
            Self::ProactiveTrigger => "proactive_trigger",
            Self::VisualObservation => "visual_observation",
            Self::Calculation => "calculation",
            Self::SupersededFact => "superseded_fact",
            Self::AddonState => "addon_state",
            Self::AddonEvents => "addon_events",
            Self::AddonActionReceipts => "addon_action_receipts",
            Self::GameWorldTrend => "game_world_trend",
        }
    }
}

/// Reason a sense slot is currently powered off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OffReason {
    DisabledByUser,
    HardwareUnavailable,
    PrivacyGuard,
    TurnInputEnded,
}

/// Self-owned power state for every slot in `SenseSlotStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SlotPowerState {
    On,
    TurnScopedOn { turn_id: u64 },
    /// Temporarily enabled via `CapabilitySet` turn input (`photo_now` / `screen_now`);
    /// cleanly reverts to `Off(TurnInputEnded)` on the next `apply_capabilities` call once closed.
    CapabilityTurnScoped,
    Off { reason: OffReason },
}

impl SlotPowerState {
    pub const fn off(reason: OffReason) -> Self {
        Self::Off { reason }
    }

    pub const fn is_on(self) -> bool {
        matches!(
            self,
            Self::On | Self::TurnScopedOn { .. } | Self::CapabilityTurnScoped
        )
    }

    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off { .. })
    }
}

/// Declarative per-slot OFF behavior:
/// - `AntiHallucination`: the 5 physically falsifiable channels return their own localized
///   anti-hallucination line and `StateAnchor` glyph when OFF, and map declaratively to their
///   corresponding `ClosedChannel` for `CapabilitySet` synchronization.
/// - `Empty`: the 51 low-hallucination channels emit nothing when OFF (zero pink-elephant effect).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffPolicy {
    AntiHallucination {
        channel: ClosedChannel,
        off_key: PromptKey,
        anchor_glyph: PromptKey,
        anchor_rank: u8,
    },
    Empty,
}

/// Compile-time declarative specification for one slot in `SENSE_LIST`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SenseSlotSpec {
    pub id: SenseSlotId,
    pub domain: SenseDomain,
    pub gate: Option<CapabilityId>,
    pub off_policy: OffPolicy,
    pub refresh_mode: RefreshMode,
    pub default_ttl: SlotTtl,
    pub essential: bool,
    pub suppressed_by: Option<SenseSlotId>,
}

const fn slot_spec(
    id: SenseSlotId,
    domain: SenseDomain,
    gate: Option<CapabilityId>,
    refresh_mode: RefreshMode,
    default_ttl: SlotTtl,
) -> SenseSlotSpec {
    SenseSlotSpec {
        id,
        domain,
        gate,
        off_policy: OffPolicy::Empty,
        refresh_mode,
        default_ttl,
        essential: false,
        suppressed_by: None,
    }
}

const fn anti_hallucination_spec(
    mut spec: SenseSlotSpec,
    channel: ClosedChannel,
    off_key: PromptKey,
    anchor_glyph: PromptKey,
    anchor_rank: u8,
) -> SenseSlotSpec {
    spec.off_policy = OffPolicy::AntiHallucination {
        channel,
        off_key,
        anchor_glyph,
        anchor_rank,
    };
    spec
}

const fn essential_spec(mut spec: SenseSlotSpec) -> SenseSlotSpec {
    spec.essential = true;
    spec
}

const fn suppressed_spec(mut spec: SenseSlotSpec, parent: SenseSlotId) -> SenseSlotSpec {
    spec.suppressed_by = Some(parent);
    spec
}

/// Single fixed canonical ordering of all 56 sense slots.
/// `SenseAssembler` iterates strictly over `SENSE_LIST` with zero per-slot branches.
pub const SENSE_LIST: [SenseSlotSpec; SenseSlotId::COUNT] = [
    slot_spec(
        SenseSlotId::FgWindow,
        SenseDomain::DesktopOs,
        Some(CapabilityId::ScreenVision),
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    ),
    anti_hallucination_spec(
        slot_spec(
            SenseSlotId::ScreenVision,
            SenseDomain::Screen,
            Some(CapabilityId::ScreenVision),
            RefreshMode::Timer,
            SlotTtl::Seconds(600.0),
        ),
        ClosedChannel::Screen,
        PromptKey::ClosedScreen,
        PromptKey::StateAnchorGlyphScreen,
        0,
    ),
    slot_spec(
        SenseSlotId::ScreenOcr,
        SenseDomain::Screen,
        Some(CapabilityId::ScreenText),
        RefreshMode::Timer,
        SlotTtl::Seconds(600.0),
    ),
    slot_spec(
        SenseSlotId::ScreenDelta,
        SenseDomain::Screen,
        Some(CapabilityId::ScreenVision),
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::ScreenTrend,
        SenseDomain::Screen,
        Some(CapabilityId::ScreenVision),
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    slot_spec(
        SenseSlotId::MediaPlaying,
        SenseDomain::DesktopOs,
        Some(CapabilityId::AmbientAudio),
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    ),
    slot_spec(
        SenseSlotId::PcAudio,
        SenseDomain::PcAudio,
        Some(CapabilityId::AmbientAudio),
        RefreshMode::Hybrid,
        SlotTtl::Seconds(180.0),
    ),
    slot_spec(
        SenseSlotId::PcAudioTrend,
        SenseDomain::PcAudio,
        Some(CapabilityId::AmbientAudio),
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    suppressed_spec(
        slot_spec(
            SenseSlotId::PcRhythm,
            SenseDomain::DesktopOs,
            None,
            RefreshMode::Timer,
            SlotTtl::Seconds(600.0),
        ),
        SenseSlotId::DesktopTrend,
    ),
    slot_spec(
        SenseSlotId::DesktopTrend,
        SenseDomain::DesktopOs,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    anti_hallucination_spec(
        slot_spec(
            SenseSlotId::AmbientSound,
            SenseDomain::Ambient,
            Some(CapabilityId::AmbientAudio),
            RefreshMode::Hybrid,
            SlotTtl::Seconds(180.0),
        ),
        ClosedChannel::Ambient,
        PromptKey::ClosedAmbient,
        PromptKey::StateAnchorGlyphAmbient,
        3,
    ),
    essential_spec(slot_spec(
        SenseSlotId::VocalEvent,
        SenseDomain::Ambient,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    )),
    slot_spec(
        SenseSlotId::AmbientTrend,
        SenseDomain::Ambient,
        Some(CapabilityId::AmbientAudio),
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    essential_spec(slot_spec(
        SenseSlotId::VoiceProsody,
        SenseDomain::MicVoice,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    )),
    essential_spec(slot_spec(
        SenseSlotId::InputMode,
        SenseDomain::MicVoice,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    )),
    essential_spec(slot_spec(
        SenseSlotId::AsrUnsure,
        SenseDomain::MicVoice,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    )),
    slot_spec(
        SenseSlotId::MicVoiceTrend,
        SenseDomain::MicVoice,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    anti_hallucination_spec(
        slot_spec(
            SenseSlotId::CameraScene,
            SenseDomain::Camera,
            Some(CapabilityId::Camera),
            RefreshMode::Timer,
            SlotTtl::Seconds(300.0),
        ),
        ClosedChannel::Sight,
        PromptKey::ClosedSight,
        PromptKey::StateAnchorGlyphSight,
        1,
    ),
    slot_spec(
        SenseSlotId::MicroExpr,
        SenseDomain::Camera,
        Some(CapabilityId::Camera),
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::CameraTrend,
        SenseDomain::Camera,
        Some(CapabilityId::Camera),
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    anti_hallucination_spec(
        slot_spec(
            SenseSlotId::Hr,
            SenseDomain::Mobile,
            Some(CapabilityId::HeartRate),
            RefreshMode::Timer,
            SlotTtl::Seconds(300.0),
        ),
        ClosedChannel::Heartbeat,
        PromptKey::ClosedHeartbeat,
        PromptKey::StateAnchorGlyphHr,
        2,
    ),
    slot_spec(
        SenseSlotId::SleepRest,
        SenseDomain::Mobile,
        Some(CapabilityId::HealthSleep),
        RefreshMode::Timer,
        SlotTtl::Seconds(12.0 * 3600.0),
    ),
    slot_spec(
        SenseSlotId::Steps,
        SenseDomain::Mobile,
        Some(CapabilityId::HealthSleep),
        RefreshMode::Timer,
        SlotTtl::Seconds(12.0 * 3600.0),
    ),
    slot_spec(
        SenseSlotId::Workout,
        SenseDomain::Mobile,
        Some(CapabilityId::HealthSleep),
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    slot_spec(
        SenseSlotId::AudioExposureLoud,
        SenseDomain::Mobile,
        Some(CapabilityId::HealthSleep),
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::Motion,
        SenseDomain::Mobile,
        Some(CapabilityId::MotionHead),
        RefreshMode::Hybrid,
        SlotTtl::Seconds(300.0),
    ),
    suppressed_spec(
        slot_spec(
            SenseSlotId::HeadPosture,
            SenseDomain::Mobile,
            Some(CapabilityId::MotionHead),
            RefreshMode::Hybrid,
            SlotTtl::Seconds(300.0),
        ),
        SenseSlotId::CameraTrend,
    ),
    slot_spec(
        SenseSlotId::HeadGesture,
        SenseDomain::Mobile,
        Some(CapabilityId::MotionHead),
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::HeadTurn,
        SenseDomain::Mobile,
        Some(CapabilityId::MotionHead),
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::HeadMicro,
        SenseDomain::Mobile,
        Some(CapabilityId::MotionHead),
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::MovingAway,
        SenseDomain::Mobile,
        Some(CapabilityId::MotionHead),
        RefreshMode::Event,
        SlotTtl::Seconds(180.0),
    ),
    slot_spec(
        SenseSlotId::StairsClimbed,
        SenseDomain::Mobile,
        Some(CapabilityId::MotionHead),
        RefreshMode::Event,
        SlotTtl::Seconds(900.0),
    ),
    slot_spec(
        SenseSlotId::PhonePowerFocus,
        SenseDomain::Mobile,
        Some(CapabilityId::DeviceState),
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    ),
    slot_spec(
        SenseSlotId::Earbud,
        SenseDomain::Mobile,
        Some(CapabilityId::DeviceState),
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    ),
    slot_spec(
        SenseSlotId::PhoneNight,
        SenseDomain::Mobile,
        Some(CapabilityId::DeviceState),
        RefreshMode::Event,
        SlotTtl::Seconds(180.0),
    ),
    slot_spec(
        SenseSlotId::MobileTrend,
        SenseDomain::Mobile,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
    anti_hallucination_spec(
        slot_spec(
            SenseSlotId::PcControlGate,
            SenseDomain::DesktopOs,
            Some(CapabilityId::HisPcControl),
            RefreshMode::Hybrid,
            SlotTtl::Persistent,
        ),
        ClosedChannel::Pc,
        PromptKey::ClosedPc,
        PromptKey::StateAnchorGlyphPc,
        4,
    ),
    essential_spec(slot_spec(
        SenseSlotId::HerMood,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Timer,
        SlotTtl::Persistent,
    )),
    essential_spec(slot_spec(
        SenseSlotId::HerBody,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    )),
    essential_spec(slot_spec(
        SenseSlotId::HerSomatic,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Timer,
        SlotTtl::Persistent,
    )),
    essential_spec(slot_spec(
        SenseSlotId::IntimatePhase,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    )),
    slot_spec(
        SenseSlotId::ClimateWarm,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Hybrid,
        SlotTtl::Seconds(36.0 * 3600.0),
    ),
    essential_spec(slot_spec(
        SenseSlotId::SleepCompanion,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Timer,
        SlotTtl::Persistent,
    )),
    essential_spec(slot_spec(
        SenseSlotId::InterruptedUnsaid,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    )),
    slot_spec(
        SenseSlotId::BackAfter,
        SenseDomain::DesktopOs,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::HerActivity,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(900.0),
    ),
    essential_spec(slot_spec(
        SenseSlotId::DueThread,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(300.0),
    )),
    essential_spec(slot_spec(
        SenseSlotId::TimeAnchor,
        SenseDomain::DesktopOs,
        None,
        RefreshMode::Hybrid,
        SlotTtl::Seconds(600.0),
    )),
    essential_spec(slot_spec(
        SenseSlotId::ProactiveTrigger,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(120.0),
    )),
    slot_spec(
        SenseSlotId::VisualObservation,
        SenseDomain::Screen,
        Some(CapabilityId::ScreenVision),
        RefreshMode::Event,
        SlotTtl::Seconds(120.0),
    ),
    essential_spec(slot_spec(
        SenseSlotId::Calculation,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(120.0),
    )),
    slot_spec(
        SenseSlotId::SupersededFact,
        SenseDomain::Proprioception,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(300.0),
    ),
    slot_spec(
        SenseSlotId::AddonState,
        SenseDomain::GameWorld,
        None,
        RefreshMode::Hybrid,
        SlotTtl::Persistent,
    ),
    slot_spec(
        SenseSlotId::AddonEvents,
        SenseDomain::GameWorld,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(90.0),
    ),
    slot_spec(
        SenseSlotId::AddonActionReceipts,
        SenseDomain::GameWorld,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(180.0),
    ),
    slot_spec(
        SenseSlotId::GameWorldTrend,
        SenseDomain::GameWorld,
        Some(CapabilityId::GameAddon),
        RefreshMode::Event,
        SlotTtl::Seconds(600.0),
    ),
];

/// Typed payload stored inside an active `SenseSlot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "payload_kind", rename_all = "snake_case")]
pub enum SensePayload {
    Value(SlotValue),
    Trend(SpatiotemporalCue),
    /// Concise mutual-intimacy signal owned directly by `SenseSlotId::IntimatePhase` when no
    /// explicit `ExperienceLevel` is attached.
    IntimacyMutualSignal,
    /// Positive capability gate marker (`PcControlGate` renders empty in L5 when ON; L2 declares it).
    GateOpen,
}

pub fn render_sense_payload(her: &HerLocale<'_>, payload: &SensePayload) -> Option<String> {
    match payload {
        SensePayload::Value(v) => {
            let text = render_slot_value(her, v).into_string();
            (!text.is_empty()).then_some(text)
        }
        SensePayload::Trend(cue) => {
            let text = render_spatiotemporal_cue(her, cue);
            (!text.is_empty()).then_some(text)
        }
        SensePayload::IntimacyMutualSignal => {
            let text = her.text(PromptKey::IntimacyMutualSignal).into_string();
            (!text.is_empty()).then_some(text)
        }
        SensePayload::GateOpen => None,
    }
}

pub fn render_sense_payload_at(
    her: &HerLocale<'_>,
    payload: &SensePayload,
    now: f64,
) -> Option<String> {
    match payload {
        SensePayload::Value(v) => render_slot_value_at(her, v, now),
        other => render_sense_payload(her, other),
    }
}

/// Controls whether L5 slot rendering emits full epoch-head state or revision deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderMode {
    #[default]
    FullEpochHead,
    Delta,
}

/// Query parameters for rendering a single slot inside `SenseSlotStore`.
#[derive(Debug, Clone, Copy)]
pub struct SlotRenderQuery {
    pub now: f64,
    pub mode: RenderMode,
    pub last_emitted_rev: u64,
}

/// Rendering output for a single slot in L5.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedSlot {
    pub text: String,
    pub revision: u64,
    pub is_off_notice: bool,
}

/// Self-contained sense slot owning its power state, payload, TTL, revision, and OFF semantics.
#[derive(Debug, Clone, PartialEq)]
pub struct SenseSlot {
    pub spec: &'static SenseSlotSpec,
    pub power: SlotPowerState,
    pub payload: Option<SensePayload>,
    pub updated_at: f64,
    pub revision: u64,
    pub power_revision: u64,
}

impl SenseSlot {
    pub const fn is_on(&self) -> bool {
        self.power.is_on()
    }

    pub const fn is_off(&self) -> bool {
        self.power.is_off()
    }

    pub const fn has_anti_hallucination(&self) -> bool {
        matches!(self.spec.off_policy, OffPolicy::AntiHallucination { .. })
    }

    pub fn is_payload_valid(&self, now: f64) -> bool {
        if self.is_off()
            || self.payload.is_none()
            || !now.is_finite()
            || !self.updated_at.is_finite()
            || now < self.updated_at
        {
            return false;
        }
        match self.spec.default_ttl {
            SlotTtl::Persistent => true,
            SlotTtl::Seconds(secs) => {
                secs.is_finite() && secs >= 0.0 && now - self.updated_at <= secs
            }
        }
    }

    /// Renders this slot's L2 OFF anti-hallucination notice (if OFF and hallucination-prone).
    /// Returns `None` for ON slots and for all 42 `OffPolicy::Empty` slots.
    pub fn render_l2_off(&self, her: &HerLocale<'_>) -> Option<PromptText> {
        if self.is_on() {
            return None;
        }
        match self.spec.off_policy {
            OffPolicy::AntiHallucination { off_key, .. } => Some(her.text(off_key)),
            OffPolicy::Empty => None,
        }
    }

    /// Renders this slot's `(anchor_rank, glyph+flag)` pair for the trailing `StateAnchor` line.
    pub fn anchor_pair(&self, her: &HerLocale<'_>) -> Option<(u8, PromptText)> {
        match self.spec.off_policy {
            OffPolicy::AntiHallucination {
                anchor_glyph,
                anchor_rank,
                ..
            } => {
                let flag_key = if self.is_on() {
                    PromptKey::StateAnchorFlagOn
                } else {
                    PromptKey::StateAnchorFlagOff
                };
                let glyph = her.text(anchor_glyph);
                let flag = her.text(flag_key);
                Some((
                    anchor_rank,
                    her.fmt_state_anchor_sensor_pair(glyph.as_str(), flag.as_str()),
                ))
            }
            OffPolicy::Empty => None,
        }
    }

    /// Evaluates self-owned suppression against `parent` when `self.spec.suppressed_by` is set.
    /// Specific payload pairs refine suppression (e.g. `PcRhythm` with pause/restless activity
    /// keeps distinct signal alongside `DesktopContinuousDwell`; `HeadPosture` is suppressed only
    /// by `ProlongedStillPosture`), while generic pairs defer to `parent.is_payload_valid(now)`.
    pub fn is_suppressed_by(&self, parent: &SenseSlot, now: f64) -> bool {
        if !parent.is_payload_valid(now) {
            return false;
        }
        match (&self.payload, &parent.payload) {
            (
                Some(SensePayload::Value(SlotValue::PcRhythm { secs, switches, .. })),
                Some(SensePayload::Trend(cue)),
            ) => matches!(cue, SpatiotemporalCue::DesktopContinuousDwell { .. })
                && *secs < 10
                && *switches < 8,
            (
                Some(SensePayload::Value(SlotValue::HeadPosture { .. })),
                Some(SensePayload::Trend(cue)),
            ) => matches!(cue, SpatiotemporalCue::ProlongedStillPosture { .. }),
            _ => true,
        }
    }

    /// Renders this slot's L5 contribution (ON payload, OFF anti-hallucination notice on epoch head
    /// or ON->OFF transition, or `None` for OFF `OffPolicy::Empty` / suppressed / unchanged delta).
    pub fn render_for_turn(
        &self,
        her: &HerLocale<'_>,
        query: &SlotRenderQuery,
        suppressed: bool,
    ) -> Option<RenderedSlot> {
        if suppressed {
            return None;
        }
        if self.is_off() {
            return match self.spec.off_policy {
                OffPolicy::Empty => None,
                OffPolicy::AntiHallucination { off_key, .. } => {
                    let should_emit = match query.mode {
                        RenderMode::FullEpochHead => true,
                        RenderMode::Delta => self.power_revision > query.last_emitted_rev,
                    };
                    if should_emit {
                        Some(RenderedSlot {
                            text: her.text(off_key).into_string(),
                            revision: self.power_revision,
                            is_off_notice: true,
                        })
                    } else {
                        None
                    }
                }
            };
        }
        if !self.is_payload_valid(query.now) {
            return None;
        }
        if query.mode == RenderMode::Delta && self.revision <= query.last_emitted_rev {
            return None;
        }
        let text = render_sense_payload_at(her, self.payload.as_ref()?, query.now)?;
        Some(RenderedSlot {
            text,
            revision: self.revision,
            is_off_notice: false,
        })
    }
}

/// Self-owned 47-slot store backing `SenseAssembler` in fixed `SENSE_LIST` order.
#[derive(Debug, Clone)]
pub struct SenseSlotStore {
    slots: Vec<SenseSlot>,
    next_rev: u64,
}

impl Default for SenseSlotStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SenseSlotStore {
    pub fn new() -> Self {
        let slots = SENSE_LIST
            .iter()
            .map(|spec| {
                let power = if spec.gate.is_some() {
                    SlotPowerState::off(OffReason::DisabledByUser)
                } else {
                    SlotPowerState::On
                };
                SenseSlot {
                    spec,
                    power,
                    payload: None,
                    updated_at: 0.0,
                    revision: 0,
                    power_revision: 1,
                }
            })
            .collect();
        Self { slots, next_rev: 2 }
    }

    pub fn slot(&self, id: SenseSlotId) -> &SenseSlot {
        &self.slots[id.index()]
    }

    pub fn iter(&self) -> impl Iterator<Item = &SenseSlot> {
        self.slots.iter()
    }

    fn bump_rev(&mut self) -> u64 {
        let rev = self.next_rev;
        self.next_rev = self.next_rev.saturating_add(1);
        rev
    }

    /// Constructs a `SenseSlotStore` whose slot power states match `caps` (including one-shot
    /// turn inputs such as `photo_now` / `screen_now`).
    pub fn from_capabilities(caps: &CapabilitySet) -> Self {
        let mut store = Self::new();
        store.apply_capabilities(caps);
        store
    }

    /// Evaluates declarative `suppressed_by` metadata without hardcoding any slot IDs.
    pub fn is_suppressed(&self, id: SenseSlotId, now: f64) -> bool {
        let slot = &self.slots[id.index()];
        let Some(parent_id) = slot.spec.suppressed_by else {
            return false;
        };
        slot.is_suppressed_by(&self.slots[parent_id.index()], now)
    }

    /// Sets explicit power state on a slot. Transitioning to `Off` immediately purges any live payload.
    /// Transitioning `Off(reason1) -> Off(reason2)` preserves `power_revision` so delta rendering
    /// does not spuriously re-emit identical OFF anti-hallucination text.
    pub fn set_power(&mut self, id: SenseSlotId, power: SlotPowerState) -> u64 {
        let idx = id.index();
        let prev = self.slots[idx].power;
        if prev == power {
            return self.slots[idx].power_revision;
        }
        if prev.is_off() && power.is_off() {
            self.slots[idx].power = power;
            self.slots[idx].payload = None;
            return self.slots[idx].power_revision;
        }
        let rev = self.bump_rev();
        let slot = &mut self.slots[idx];
        slot.power = power;
        slot.power_revision = rev;
        if power.is_off() {
            slot.payload = None;
        }
        rev
    }

    /// Enables a slot strictly for `turn_id` (e.g. one-shot phone photo or screen share).
    /// Never downgrades an already persistently-`On` slot to `TurnScopedOn`.
    pub fn set_turn_scoped_on(&mut self, id: SenseSlotId, turn_id: u64) -> u64 {
        let idx = id.index();
        if self.slots[idx].power == SlotPowerState::On {
            return self.slots[idx].power_revision;
        }
        self.set_power(id, SlotPowerState::TurnScopedOn { turn_id })
    }

    /// Reverts all `TurnScopedOn { turn_id }` slots matching `turn_id` back to `Off(TurnInputEnded)`
    /// and clears their payloads.
    pub fn end_turn(&mut self, turn_id: u64) -> Vec<SenseSlotId> {
        let mut reverted = Vec::new();
        for idx in 0..self.slots.len() {
            if self.slots[idx].power == (SlotPowerState::TurnScopedOn { turn_id }) {
                let id = self.slots[idx].spec.id;
                self.set_power(id, SlotPowerState::off(OffReason::TurnInputEnded));
                reverted.push(id);
            }
        }
        reverted
    }

    /// Synchronizes all capability-gated slots with `CapabilitySet` using declarative
    /// `OffPolicy::AntiHallucination { channel, .. }` metadata (ZERO per-sense `if/else`!).
    /// - Persistent capability enabled -> `On`.
    /// - Caller-managed `TurnScopedOn { turn_id }` -> preserved untouched until `end_turn(turn_id)`.
    /// - Persistent capability disabled & `!caps.is_closed(channel)` -> `CapabilityTurnScoped`.
    /// - Persistent capability disabled & `caps.is_closed(channel)` -> reverts `CapabilityTurnScoped`
    ///   (to `Off(TurnInputEnded)`) or `On` (to `Off(DisabledByUser)`), purging any stale payload.
    pub fn apply_capabilities(&mut self, caps: &CapabilitySet) {
        for idx in 0..self.slots.len() {
            let Some(gate) = self.slots[idx].spec.gate else {
                continue;
            };
            let id = self.slots[idx].spec.id;
            let off_policy = self.slots[idx].spec.off_policy;
            if caps.is_enabled(gate) {
                self.set_power(id, SlotPowerState::On);
                continue;
            }
            if matches!(self.slots[idx].power, SlotPowerState::TurnScopedOn { .. }) {
                continue;
            }
            let turn_open = matches!(
                off_policy,
                OffPolicy::AntiHallucination { channel, .. } if !caps.is_closed(channel)
            );
            if turn_open {
                self.set_power(id, SlotPowerState::CapabilityTurnScoped);
            } else {
                let reason = if self.slots[idx].power == SlotPowerState::CapabilityTurnScoped {
                    OffReason::TurnInputEnded
                } else {
                    OffReason::DisabledByUser
                };
                self.set_power(id, SlotPowerState::off(reason));
            }
        }
    }

    /// Stores a live payload into an ON slot. Fails closed (`None`) when the slot is OFF.
    pub fn set_payload(&mut self, id: SenseSlotId, payload: SensePayload, now: f64) -> Option<u64> {
        let idx = id.index();
        if self.slots[idx].is_off() {
            return None;
        }
        if !now.is_finite() || (self.slots[idx].revision != 0 && now < self.slots[idx].updated_at) {
            return Some(self.slots[idx].revision);
        }
        let normalized = match payload {
            SensePayload::Value(v) => SensePayload::Value(normalize_slot_value(v)),
            other => other,
        };
        if self.slots[idx].is_payload_valid(now)
            && self.slots[idx].payload.as_ref() == Some(&normalized)
            && (self.slots[idx].spec.refresh_mode != RefreshMode::Event
                || now == self.slots[idx].updated_at)
        {
            self.slots[idx].updated_at = now;
            return Some(self.slots[idx].revision);
        }
        let rev = self.bump_rev();
        let slot = &mut self.slots[idx];
        slot.payload = Some(normalized);
        slot.updated_at = now;
        slot.revision = rev;
        Some(rev)
    }

    pub fn clear_payload(&mut self, id: SenseSlotId) {
        self.slots[id.index()].payload = None;
    }

    pub fn clear_all_payloads(&mut self) {
        for slot in &mut self.slots {
            slot.payload = None;
        }
    }

    /// Upserts persistent state for one addon inside `SenseSlotId::AddonState` without touching
    /// any other addon's entry, and prunes expired addon entries cleanly.
    pub fn upsert_addon_state(&mut self, mut entry: AddonStateEntry, now: f64) -> Option<u64> {
        if entry.addon_id.trim().is_empty() || entry.summary.trim().is_empty() || !now.is_finite() {
            return None;
        }
        // External addons can never claim OwnerDirect trust.
        if entry.trust == TrustLevel::OwnerDirect {
            entry.trust = TrustLevel::UntrustedExternal;
        }
        entry.updated_at = now;
        let mut map = match &self.slots[SenseSlotId::AddonState.index()].payload {
            Some(SensePayload::Value(SlotValue::AddonState(existing))) => existing.clone(),
            _ => BTreeMap::new(),
        };
        map.retain(|_, v| v.is_valid(now));
        map.insert(entry.addon_id.clone(), entry);
        self.set_payload(
            SenseSlotId::AddonState,
            SensePayload::Value(SlotValue::AddonState(map)),
            now,
        )
    }

    /// Removes ONLY `addon_id` from `SenseSlotId::AddonState` on disconnect (zero cross-addon wipe).
    pub fn remove_addon_state(&mut self, addon_id: &str, now: f64) -> Option<u64> {
        let mut map = match &self.slots[SenseSlotId::AddonState.index()].payload {
            Some(SensePayload::Value(SlotValue::AddonState(existing))) => existing.clone(),
            _ => return None,
        };
        let removed = map.remove(addon_id).is_some();
        map.retain(|_, v| v.is_valid(now));
        if !removed && map.is_empty() {
            return None;
        }
        if map.is_empty() {
            self.clear_payload(SenseSlotId::AddonState);
            return Some(self.slots[SenseSlotId::AddonState.index()].revision);
        }
        self.set_payload(
            SenseSlotId::AddonState,
            SensePayload::Value(SlotValue::AddonState(map)),
            now,
        )
    }

    /// Appends a transient addon event into the bounded `SenseSlotId::AddonEvents` ring.
    pub fn push_addon_event(&mut self, mut event: AddonEventItem, now: f64) -> Option<u64> {
        if event.addon_id.trim().is_empty() || event.text.trim().is_empty() || !now.is_finite() {
            return None;
        }
        if event.trust == TrustLevel::OwnerDirect {
            event.trust = TrustLevel::UntrustedExternal;
        }
        if !event.ttl_secs.is_finite() || event.ttl_secs <= 0.0 {
            event.ttl_secs = DEFAULT_ADDON_EVENT_TTL_SECS;
        }
        event.at = now;
        let mut ring = match &self.slots[SenseSlotId::AddonEvents.index()].payload {
            Some(SensePayload::Value(SlotValue::AddonEvents(existing))) => existing.clone(),
            _ => Vec::new(),
        };
        ring.retain(|e| e.is_valid(now));
        ring.push(event);
        if ring.len() > MAX_ADDON_EVENTS_RING {
            let trim = ring.len() - MAX_ADDON_EVENTS_RING;
            ring.drain(..trim);
        }
        self.set_payload(
            SenseSlotId::AddonEvents,
            SensePayload::Value(SlotValue::AddonEvents(ring)),
            now,
        )
    }

    /// Appends an action receipt into the bounded `SenseSlotId::AddonActionReceipts` ring.
    pub fn push_addon_receipt(&mut self, mut receipt: AddonActionReceipt, now: f64) -> Option<u64> {
        if receipt.addon_id.trim().is_empty()
            || receipt.summary.trim().is_empty()
            || !now.is_finite()
        {
            return None;
        }
        if receipt.trust == TrustLevel::OwnerDirect {
            receipt.trust = TrustLevel::UntrustedExternal;
        }
        if !receipt.ttl_secs.is_finite() || receipt.ttl_secs <= 0.0 {
            receipt.ttl_secs = DEFAULT_ADDON_RECEIPT_TTL_SECS;
        }
        receipt.at = now;
        let mut ring = match &self.slots[SenseSlotId::AddonActionReceipts.index()].payload {
            Some(SensePayload::Value(SlotValue::AddonActionReceipts(existing))) => existing.clone(),
            _ => Vec::new(),
        };
        ring.retain(|r| r.is_valid(now));
        ring.push(receipt);
        if ring.len() > MAX_ADDON_RECEIPTS_RING {
            let trim = ring.len() - MAX_ADDON_RECEIPTS_RING;
            ring.drain(..trim);
        }
        self.set_payload(
            SenseSlotId::AddonActionReceipts,
            SensePayload::Value(SlotValue::AddonActionReceipts(ring)),
            now,
        )
    }

    pub fn render_slot(
        &self,
        id: SenseSlotId,
        her: &HerLocale<'_>,
        query: &SlotRenderQuery,
    ) -> Option<RenderedSlot> {
        let suppressed = self.is_suppressed(id, query.now);
        self.slots[id.index()].render_for_turn(her, query, suppressed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_i18n::{Lang, LocaleContext};

    #[test]
    fn sense_list_has_56_canonical_slots_with_5_anti_hallucination_and_51_empty() {
        assert_eq!(SENSE_LIST.len(), 56);
        assert_eq!(
            SenseSlotId::AudioExposureLoud.spec().gate,
            Some(CapabilityId::HealthSleep)
        );
        let mut anti_ids = Vec::new();
        let mut empty_count = 0usize;
        for (idx, spec) in SENSE_LIST.iter().enumerate() {
            assert_eq!(spec.id.index(), idx, "SENSE_LIST index mismatch at {idx}");
            assert_eq!(spec.id.spec().id, spec.id);
            match spec.off_policy {
                OffPolicy::AntiHallucination { .. } => anti_ids.push(spec.id),
                OffPolicy::Empty => empty_count += 1,
            }
        }
        assert_eq!(
            anti_ids,
            vec![
                SenseSlotId::ScreenVision,
                SenseSlotId::AmbientSound,
                SenseSlotId::CameraScene,
                SenseSlotId::Hr,
                SenseSlotId::PcControlGate,
            ]
        );
        assert_eq!(empty_count, 51);
    }

    #[test]
    fn orthogonal_addon_slots_never_clobber_each_other_and_enforce_ttl_and_trust() {
        let mut store = SenseSlotStore::new();
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();

        store
            .upsert_addon_state(
                AddonStateEntry {
                    addon_id: "addon-a".into(),
                    summary: "village night".into(),
                    abilities: vec!["follow".into()],
                    updated_at: 100.0,
                    ttl_secs: Some(300.0),
                    trust: TrustLevel::OwnerDirect,
                },
                100.0,
            )
            .unwrap();
        store
            .upsert_addon_state(
                AddonStateEntry {
                    addon_id: "addon-b".into(),
                    summary: "vr room".into(),
                    abilities: vec![],
                    updated_at: 100.0,
                    ttl_secs: None,
                    trust: TrustLevel::AppFact,
                },
                100.0,
            )
            .unwrap();
        store
            .push_addon_event(
                AddonEventItem {
                    addon_id: "addon-a".into(),
                    kind: "combat".into(),
                    text: "skeleton spotted".into(),
                    at: 100.0,
                    ttl_secs: 30.0,
                    trust: TrustLevel::AppFact,
                },
                100.0,
            )
            .unwrap();
        store
            .push_addon_receipt(
                AddonActionReceipt {
                    addon_id: "addon-a".into(),
                    action: "wave".into(),
                    ok: true,
                    summary: "waved hand".into(),
                    at: 100.0,
                    ttl_secs: 120.0,
                    trust: TrustLevel::AppFact,
                },
                100.0,
            )
            .unwrap();

        // OwnerDirect request on addon state is clamped to UntrustedExternal.
        let Some(SensePayload::Value(SlotValue::AddonState(map))) =
            &store.slot(SenseSlotId::AddonState).payload
        else {
            panic!("expected AddonState map");
        };
        assert_eq!(map["addon-a"].trust, TrustLevel::UntrustedExternal);
        assert_eq!(map["addon-b"].trust, TrustLevel::AppFact);

        // Disconnecting addon-a leaves addon-b untouched.
        store.remove_addon_state("addon-a", 105.0);
        let q_live = SlotRenderQuery {
            now: 110.0,
            mode: RenderMode::FullEpochHead,
            last_emitted_rev: 0,
        };
        let state_text = store
            .render_slot(SenseSlotId::AddonState, &her, &q_live)
            .unwrap()
            .text;
        assert!(state_text.contains("vr room"));
        assert!(!state_text.contains("village night"));

        // Transient event expires after 30s while receipt stays alive up to 120s.
        assert!(store
            .render_slot(SenseSlotId::AddonEvents, &her, &q_live)
            .unwrap()
            .text
            .contains("skeleton spotted"));
        let q_after_event = SlotRenderQuery {
            now: 150.0,
            mode: RenderMode::FullEpochHead,
            last_emitted_rev: 0,
        };
        assert!(store
            .render_slot(SenseSlotId::AddonEvents, &her, &q_after_event)
            .is_none());
        assert!(store
            .render_slot(SenseSlotId::AddonActionReceipts, &her, &q_after_event)
            .unwrap()
            .text
            .contains("waved hand"));
    }

    #[test]
    fn off_slots_return_own_anti_hallucination_for_5_and_empty_for_42() {
        let mut store = SenseSlotStore::new();
        for spec in SENSE_LIST {
            store.set_power(spec.id, SlotPowerState::off(OffReason::DisabledByUser));
        }
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let query = SlotRenderQuery {
            now: 1000.0,
            mode: RenderMode::FullEpochHead,
            last_emitted_rev: 0,
        };

        let expected_keys = [
            (SenseSlotId::ScreenVision, PromptKey::ClosedScreen),
            (SenseSlotId::AmbientSound, PromptKey::ClosedAmbient),
            (SenseSlotId::CameraScene, PromptKey::ClosedSight),
            (SenseSlotId::Hr, PromptKey::ClosedHeartbeat),
            (SenseSlotId::PcControlGate, PromptKey::ClosedPc),
        ];

        for spec in SENSE_LIST {
            let l2 = store.slot(spec.id).render_l2_off(&her);
            let l5 = store.render_slot(spec.id, &her, &query);
            if let Some((_, key)) = expected_keys.iter().find(|(id, _)| *id == spec.id) {
                let expected = her.text(*key).into_string();
                assert!(!expected.is_empty());
                assert_eq!(l2.as_ref().map(|t| t.as_str()), Some(expected.as_str()));
                let rendered = l5.expect("anti-hallucination OFF slot must emit in L5");
                assert_eq!(rendered.text, expected);
                assert!(rendered.is_off_notice);
            } else {
                assert!(
                    l2.is_none(),
                    "low-hallucination slot {:?} must emit None in L2 when OFF",
                    spec.id
                );
                assert!(
                    l5.is_none(),
                    "low-hallucination slot {:?} must emit None in L5 when OFF",
                    spec.id
                );
            }
        }
    }

    #[test]
    fn turn_scoped_on_reverts_cleanly_on_end_turn() {
        let mut store = SenseSlotStore::new();
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        assert!(store.slot(SenseSlotId::CameraScene).is_off());
        assert!(store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "desk".into(),
                }),
                100.0,
            )
            .is_none());

        store.set_turn_scoped_on(SenseSlotId::CameraScene, 77);
        store.set_turn_scoped_on(SenseSlotId::ScreenVision, 78);
        assert!(store.slot(SenseSlotId::CameraScene).render_l2_off(&her).is_none());
        let rev = store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "desk mug".into(),
                }),
                100.0,
            )
            .expect("TurnScopedOn slot accepts payload");
        assert!(rev > 0);

        // Ending turn 77 reverts CameraScene but leaves turn 78 ScreenVision untouched
        let reverted = store.end_turn(77);
        assert_eq!(reverted, vec![SenseSlotId::CameraScene]);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::off(OffReason::TurnInputEnded)
        );
        assert!(store.slot(SenseSlotId::CameraScene).payload.is_none());
        assert!(store.slot(SenseSlotId::CameraScene).render_l2_off(&her).is_some());
        assert_eq!(
            store.slot(SenseSlotId::ScreenVision).power,
            SlotPowerState::TurnScopedOn { turn_id: 78 }
        );
    }

    #[test]
    fn declarative_suppressed_by_hides_redundant_child_slots() {
        let mut store = SenseSlotStore::new();
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        store.set_power(SenseSlotId::HeadPosture, SlotPowerState::On);
        store.set_power(SenseSlotId::CameraTrend, SlotPowerState::On);

        store
            .set_payload(
                SenseSlotId::HeadPosture,
                SensePayload::Value(SlotValue::HeadPosture {
                    posture: PostureKind::Sitting,
                    secs: 1200,
                }),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::PcRhythm,
                SensePayload::Value(SlotValue::PcRhythm {
                    mins: 45,
                    secs: 0,
                    switches: 1,
                }),
                100.0,
            )
            .unwrap();

        let q = SlotRenderQuery {
            now: 120.0,
            mode: RenderMode::FullEpochHead,
            last_emitted_rev: 0,
        };
        assert!(!store.is_suppressed(SenseSlotId::HeadPosture, 120.0));
        assert!(store.render_slot(SenseSlotId::HeadPosture, &her, &q).is_some());
        assert!(!store.is_suppressed(SenseSlotId::PcRhythm, 120.0));
        assert!(store.render_slot(SenseSlotId::PcRhythm, &her, &q).is_some());

        // Populate parent trend slots -> child slots become suppressed declaratively
        store
            .set_payload(
                SenseSlotId::CameraTrend,
                SensePayload::Trend(SpatiotemporalCue::ProlongedStillPosture { mins: 60 }),
                110.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::DesktopTrend,
                SensePayload::Trend(SpatiotemporalCue::DesktopContinuousDwell { mins: 60 }),
                110.0,
            )
            .unwrap();
        assert!(store.is_suppressed(SenseSlotId::HeadPosture, 120.0));
        assert!(store.render_slot(SenseSlotId::HeadPosture, &her, &q).is_none());
        assert!(store.is_suppressed(SenseSlotId::PcRhythm, 120.0));
        assert!(store.render_slot(SenseSlotId::PcRhythm, &her, &q).is_none());

        // Once parent trend expires (TTL 600s -> at 800s), child suppression clears
        assert!(!store.is_suppressed(SenseSlotId::HeadPosture, 800.0));
        assert!(!store.is_suppressed(SenseSlotId::PcRhythm, 800.0));
    }

    #[test]
    fn turn_scoped_on_never_downgrades_persistently_on_slot() {
        let mut store = SenseSlotStore::new();
        store.set_power(SenseSlotId::CameraScene, SlotPowerState::On);
        store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "live desk".into(),
                }),
                100.0,
            )
            .unwrap();
        let rev_before = store.slot(SenseSlotId::CameraScene).power_revision;
        let rev_after = store.set_turn_scoped_on(SenseSlotId::CameraScene, 55);
        assert_eq!(rev_after, rev_before);
        assert_eq!(store.slot(SenseSlotId::CameraScene).power, SlotPowerState::On);

        let reverted = store.end_turn(55);
        assert!(reverted.is_empty());
        assert_eq!(store.slot(SenseSlotId::CameraScene).power, SlotPowerState::On);
        assert!(store.slot(SenseSlotId::CameraScene).payload.is_some());
    }

    #[test]
    fn off_to_off_reason_change_does_not_reemit_identical_delta_notice() {
        let mut store = SenseSlotStore::new();
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let rev1 = store.set_power(
            SenseSlotId::CameraScene,
            SlotPowerState::off(OffReason::DisabledByUser),
        );
        let rev2 = store.set_power(
            SenseSlotId::CameraScene,
            SlotPowerState::off(OffReason::HardwareUnavailable),
        );
        assert_eq!(rev1, rev2);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::off(OffReason::HardwareUnavailable)
        );
        let q = SlotRenderQuery {
            now: 100.0,
            mode: RenderMode::Delta,
            last_emitted_rev: rev1,
        };
        assert!(store.render_slot(SenseSlotId::CameraScene, &her, &q).is_none());
    }

    #[test]
    fn apply_capabilities_reverts_capability_turn_scoped_without_disturbing_caller_turn_scoped() {
        use crate::core_types::capability::{BodyCapabilityGate, TurnInputPresence};

        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let base_caps = CapabilitySet::new([false; 19], BodyCapabilityGate::default());
        let photo_caps = base_caps.with_turn_inputs(TurnInputPresence {
            photo_now: true,
            screen_now: false,
        });
        let screen_caps = base_caps.with_turn_inputs(TurnInputPresence {
            photo_now: false,
            screen_now: true,
        });

        let mut store = SenseSlotStore::from_capabilities(&base_caps);
        assert!(store.slot(SenseSlotId::CameraScene).is_off());
        assert!(store.slot(SenseSlotId::ScreenVision).is_off());

        // 1. Photo turn input opens CameraScene as CapabilityTurnScoped, then reverts cleanly.
        store.apply_capabilities(&photo_caps);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::CapabilityTurnScoped
        );
        assert!(store.slot(SenseSlotId::CameraScene).render_l2_off(&her).is_none());
        let rev_photo = store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "one-shot photo".into(),
                }),
                100.0,
            )
            .expect("CapabilityTurnScoped accepts payload");
        assert!(rev_photo > 0);

        store.apply_capabilities(&base_caps);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::off(OffReason::TurnInputEnded)
        );
        assert!(store.slot(SenseSlotId::CameraScene).payload.is_none());
        assert_eq!(
            store
                .slot(SenseSlotId::CameraScene)
                .render_l2_off(&her)
                .as_ref()
                .map(|t| t.as_str()),
            Some(her.text(PromptKey::ClosedSight).as_str())
        );

        // 2. Screen turn input opens ScreenVision as CapabilityTurnScoped, then reverts cleanly.
        store.apply_capabilities(&screen_caps);
        assert_eq!(
            store.slot(SenseSlotId::ScreenVision).power,
            SlotPowerState::CapabilityTurnScoped
        );
        store
            .set_payload(
                SenseSlotId::ScreenVision,
                SensePayload::Value(SlotValue::ScreenVision {
                    description: "one-shot screen".into(),
                }),
                110.0,
            )
            .expect("CapabilityTurnScoped accepts screen payload");
        store.apply_capabilities(&base_caps);
        assert_eq!(
            store.slot(SenseSlotId::ScreenVision).power,
            SlotPowerState::off(OffReason::TurnInputEnded)
        );
        assert!(store.slot(SenseSlotId::ScreenVision).payload.is_none());
        assert_eq!(
            store
                .slot(SenseSlotId::ScreenVision)
                .render_l2_off(&her)
                .as_ref()
                .map(|t| t.as_str()),
            Some(her.text(PromptKey::ClosedScreen).as_str())
        );

        // 3. Explicit caller TurnScopedOn { turn_id: 77 } is NEVER disturbed by apply_capabilities.
        store.set_turn_scoped_on(SenseSlotId::CameraScene, 77);
        store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "caller photo".into(),
                }),
                120.0,
            )
            .unwrap();
        store.apply_capabilities(&photo_caps);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::TurnScopedOn { turn_id: 77 }
        );
        store.apply_capabilities(&base_caps);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::TurnScopedOn { turn_id: 77 }
        );
        assert!(store.slot(SenseSlotId::CameraScene).payload.is_some());

        assert_eq!(store.end_turn(77), vec![SenseSlotId::CameraScene]);
        assert_eq!(
            store.slot(SenseSlotId::CameraScene).power,
            SlotPowerState::off(OffReason::TurnInputEnded)
        );
        assert!(store.slot(SenseSlotId::CameraScene).payload.is_none());
    }
}
