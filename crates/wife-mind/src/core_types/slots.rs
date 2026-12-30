use crate::core_types::capability::{CapabilityId, CapabilitySet};
use crate::core_types::emotion_constants::FeelingId;
use crate::core_types::spec::MindSpec;
use serde::{Deserialize, Serialize};
use wife_i18n::{HerLocale, PromptKey, PromptText};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotId {
    FgWindow,
    ScreenVision,
    ScreenOcr,
    ScreenDelta,
    MediaPlaying,
    PcAudio,
    PcRhythm,
    AmbientSound,
    VocalEvent,
    VoiceProsody,
    InputMode,
    AsrUnsure,
    CameraScene,
    MicroExpr,
    Hr,
    SleepRest,
    Steps,
    Workout,
    AudioExposureLoud,
    Motion,
    HeadPosture,
    HeadGesture,
    HeadTurn,
    HeadMicro,
    MovingAway,
    StairsClimbed,
    PhonePowerFocus,
    Earbud,
    PhoneNight,
    HerMood,
    HerBody,
    HerSomatic,
    IntimatePhase,
    ClimateWarm,
    SleepCompanion,
    InterruptedUnsaid,
    BackAfter,
    ExternalContext,
}

impl SlotId {
    pub const ALL: [Self; 38] = [
        Self::FgWindow,
        Self::ScreenVision,
        Self::ScreenOcr,
        Self::ScreenDelta,
        Self::MediaPlaying,
        Self::PcAudio,
        Self::PcRhythm,
        Self::AmbientSound,
        Self::VocalEvent,
        Self::VoiceProsody,
        Self::InputMode,
        Self::AsrUnsure,
        Self::CameraScene,
        Self::MicroExpr,
        Self::Hr,
        Self::SleepRest,
        Self::Steps,
        Self::Workout,
        Self::AudioExposureLoud,
        Self::Motion,
        Self::HeadPosture,
        Self::HeadGesture,
        Self::HeadTurn,
        Self::HeadMicro,
        Self::MovingAway,
        Self::StairsClimbed,
        Self::PhonePowerFocus,
        Self::Earbud,
        Self::PhoneNight,
        Self::HerMood,
        Self::HerBody,
        Self::HerSomatic,
        Self::IntimatePhase,
        Self::ClimateWarm,
        Self::SleepCompanion,
        Self::InterruptedUnsaid,
        Self::BackAfter,
        Self::ExternalContext,
    ];

    pub const fn gate(self) -> Option<CapabilityId> {
        match self {
            Self::FgWindow | Self::ScreenVision | Self::ScreenDelta => {
                Some(CapabilityId::ScreenVision)
            }
            Self::ScreenOcr => Some(CapabilityId::ScreenText),
            Self::MediaPlaying
            | Self::PcAudio
            | Self::AmbientSound
            | Self::AudioExposureLoud => Some(CapabilityId::AmbientAudio),
            Self::CameraScene | Self::MicroExpr => Some(CapabilityId::Camera),
            Self::Hr => Some(CapabilityId::HeartRate),
            Self::SleepRest | Self::Steps | Self::Workout => Some(CapabilityId::HealthSleep),
            Self::Motion
            | Self::HeadPosture
            | Self::HeadGesture
            | Self::HeadTurn
            | Self::HeadMicro
            | Self::MovingAway
            | Self::StairsClimbed => Some(CapabilityId::MotionHead),
            Self::PhonePowerFocus | Self::Earbud | Self::PhoneNight => {
                Some(CapabilityId::DeviceState)
            }
            Self::PcRhythm
            | Self::VocalEvent
            | Self::VoiceProsody
            | Self::InputMode
            | Self::AsrUnsure
            | Self::HerMood
            | Self::HerBody
            | Self::HerSomatic
            | Self::IntimatePhase
            | Self::ClimateWarm
            | Self::SleepCompanion
            | Self::InterruptedUnsaid
            | Self::BackAfter
            | Self::ExternalContext => None,
        }
    }

    pub const fn refresh_mode(self) -> RefreshMode {
        match self {
            Self::ScreenVision
            | Self::ScreenOcr
            | Self::PcRhythm
            | Self::Hr
            | Self::SleepRest
            | Self::Steps
            | Self::CameraScene
            | Self::HerMood
            | Self::HerSomatic
            | Self::SleepCompanion => RefreshMode::Timer,
            Self::ScreenDelta
            | Self::VocalEvent
            | Self::VoiceProsody
            | Self::InputMode
            | Self::AsrUnsure
            | Self::MicroExpr
            | Self::Workout
            | Self::AudioExposureLoud
            | Self::HeadGesture
            | Self::HeadTurn
            | Self::HeadMicro
            | Self::MovingAway
            | Self::StairsClimbed
            | Self::PhoneNight
            | Self::InterruptedUnsaid
            | Self::BackAfter
            | Self::ExternalContext => RefreshMode::Event,
            Self::FgWindow
            | Self::MediaPlaying
            | Self::PcAudio
            | Self::AmbientSound
            | Self::Motion
            | Self::HeadPosture
            | Self::PhonePowerFocus
            | Self::Earbud
            | Self::HerBody
            | Self::IntimatePhase
            | Self::ClimateWarm => RefreshMode::Hybrid,
        }
    }

    pub const fn default_ttl(self) -> SlotTtl {
        match self {
            Self::VocalEvent
            | Self::VoiceProsody
            | Self::InputMode
            | Self::AsrUnsure
            | Self::MicroExpr
            | Self::HeadGesture
            | Self::HeadTurn
            | Self::HeadMicro
            | Self::AudioExposureLoud
            | Self::ScreenDelta
            | Self::BackAfter
            | Self::InterruptedUnsaid => SlotTtl::Seconds(90.0),
            Self::PcAudio | Self::AmbientSound | Self::MovingAway | Self::PhoneNight => {
                SlotTtl::Seconds(180.0)
            }
            Self::CameraScene | Self::Hr | Self::Motion | Self::HeadPosture => {
                SlotTtl::Seconds(300.0)
            }
            Self::ScreenVision | Self::ScreenOcr | Self::PcRhythm | Self::Workout => {
                SlotTtl::Seconds(600.0)
            }
            Self::StairsClimbed | Self::ExternalContext => SlotTtl::Seconds(900.0),
            Self::SleepRest | Self::Steps => SlotTtl::Seconds(12.0 * 3600.0),
            Self::ClimateWarm => SlotTtl::Seconds(36.0 * 3600.0),
            Self::FgWindow
            | Self::MediaPlaying
            | Self::PhonePowerFocus
            | Self::Earbud
            | Self::HerMood
            | Self::HerBody
            | Self::HerSomatic
            | Self::IntimatePhase
            | Self::SleepCompanion => SlotTtl::Persistent,
        }
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalSourceKind {
    Addon,
    HerActivity,
    DueThread,
    Calc,
    Superseded,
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
    ExternalContext {
        source: ExternalSourceKind,
        content: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotEntry {
    pub id: SlotId,
    pub value: Option<SlotValue>,
    pub refresh_mode: RefreshMode,
    pub ttl: SlotTtl,
    pub updated_at: f64,
    pub revision: u64,
}

impl SlotEntry {
    pub fn is_valid(&self, now: f64) -> bool {
        if self.value.is_none() || !now.is_finite() || !self.updated_at.is_finite() || now < self.updated_at {
            return false;
        }
        match self.ttl {
            SlotTtl::Persistent => true,
            SlotTtl::Seconds(secs) => {
                secs.is_finite() && secs >= 0.0 && now >= self.updated_at && now - self.updated_at <= secs
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SensorySlotStore {
    slots: Vec<SlotEntry>,
    next_rev: u64,
}

impl Default for SensorySlotStore {
    fn default() -> Self {
        Self::new()
    }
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

impl SensorySlotStore {
    pub fn new() -> Self {
        let slots = SlotId::ALL
            .into_iter()
            .map(|id| SlotEntry {
                id,
                value: None,
                refresh_mode: id.refresh_mode(),
                ttl: id.default_ttl(),
                updated_at: 0.0,
                revision: 0,
            })
            .collect();
        Self { slots, next_rev: 1 }
    }

    pub fn apply_capabilities(&mut self, caps: &CapabilitySet) {
        for entry in &mut self.slots {
            if let Some(gate) = entry.id.gate() {
                if !caps.is_enabled(gate) {
                    entry.value = None;
                }
            }
        }
    }

    pub fn set(&mut self, id: SlotId, value: SlotValue, now: f64) -> u64 {
        let value = normalize_slot_value(value);
        let entry = &mut self.slots[id as usize];
        if !now.is_finite() || (entry.revision != 0 && now < entry.updated_at) {
            return entry.revision;
        }
        if entry.is_valid(now) && entry.value.as_ref() == Some(&value)
            && (entry.refresh_mode != RefreshMode::Event || now == entry.updated_at)
        {
            entry.updated_at = now;
            return entry.revision;
        }
        let rev = self.next_rev;
        self.next_rev = self.next_rev.saturating_add(1);
        entry.value = Some(value);
        entry.updated_at = now;
        entry.revision = rev;
        rev
    }

    pub fn set_if_allowed(
        &mut self,
        id: SlotId,
        value: SlotValue,
        caps: &CapabilitySet,
        now: f64,
    ) -> Option<u64> {
        if let Some(gate) = id.gate() {
            if !caps.is_enabled(gate) {
                self.clear(id);
                return None;
            }
        }
        Some(self.set(id, value, now))
    }

    pub fn clear(&mut self, id: SlotId) {
        self.slots[id as usize].value = None;
    }

    pub fn entry(&self, id: SlotId) -> &SlotEntry {
        &self.slots[id as usize]
    }

    pub fn get(&self, id: SlotId, now: f64) -> Option<&SlotValue> {
        let entry = &self.slots[id as usize];
        entry.is_valid(now).then_some(entry.value.as_ref()).flatten()
    }

    pub fn valid_entries(&self, now: f64) -> Vec<&SlotEntry> {
        self.slots.iter().filter(|e| e.is_valid(now)).collect()
    }

    pub fn render_valid(&self, her: &HerLocale<'_>, now: f64) -> Vec<(SlotId, PromptText)> {
        self.slots
            .iter()
            .filter(|e| e.is_valid(now))
            .filter_map(|e| e.value.as_ref().map(|v| (e.id, render_slot_value(her, v))))
            .collect()
    }

    pub fn render_delta(
        &self,
        her: &HerLocale<'_>,
        since_rev: u64,
        now: f64,
    ) -> Vec<(SlotId, PromptText)> {
        self.slots
            .iter()
            .filter(|e| e.revision > since_rev && e.is_valid(now))
            .filter_map(|e| e.value.as_ref().map(|v| (e.id, render_slot_value(her, v))))
            .collect()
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
        SlotValue::ExternalContext { source, content } => {
            let k = match source {
                ExternalSourceKind::Addon => PromptKey::ExternalAddon,
                ExternalSourceKind::HerActivity => PromptKey::ExternalHerActivity,
                ExternalSourceKind::DueThread => PromptKey::ExternalDueThread,
                ExternalSourceKind::Calc => PromptKey::ExternalCalc,
                ExternalSourceKind::Superseded => PromptKey::ExternalSuperseded,
            };
            her.fmt_slot_external_context(content, her.text(k).as_str())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_types::capability::RuntimeHardwareState;
    use crate::core_types::policy::PreferencePolicy;
    use wife_i18n::{Lang, LocaleContext};

    #[test]
    fn refresh_renews_ttl_without_replaying_state_and_rejects_late_samples() {
        let mut store = SensorySlotStore::new();
        let id = SlotId::Hr;
        let v = SlotValue::Hr(HrLevel::Calm);
        let rev = store.set(id, v.clone(), 10.);
        assert_eq!(store.set(id, v.clone(), 100.), rev);
        store.set(id, SlotValue::Hr(HrLevel::Spike), 50.);
        assert_eq!(store.get(id, 400.), Some(&v));
        assert_eq!(store.get(id, 401.), None);
        assert!(store.set(id, v, 402.) > rev);
        let id = SlotId::AsrUnsure;
        let ev = store.set(id, SlotValue::AsrUnsure, 10.);
        assert!(store.set(id, SlotValue::AsrUnsure, 11.) > ev);
    }

    #[test]
    fn slot_store_has_38_slots_and_zero_leakage_rules() {
        assert_eq!(SlotId::ALL.len(), 38);
        let mut store = SensorySlotStore::new();
        let mut policy = PreferencePolicy::default();
        policy.camera_enabled = true;
        policy.heart_rate_enabled = true;
        let hw = RuntimeHardwareState {
            camera_connected: true,
            heart_rate_connected: true,
            ..Default::default()
        };
        let caps_on = CapabilitySet::from_policy(&policy, &hw);
        let rev1 = store
            .set_if_allowed(
                SlotId::CameraScene,
                SlotValue::CameraScene {
                    description: "desk".into(),
                },
                &caps_on,
                100.0,
            )
            .unwrap();
        let rev2 = store
            .set_if_allowed(SlotId::Hr, SlotValue::Hr(HrLevel::Elevated), &caps_on, 100.0)
            .unwrap();
        assert!(rev2 > rev1);

        // Rule 1: closing capability immediately clears value with zero placeholder text
        policy.camera_enabled = false;
        let caps_off = CapabilitySet::from_policy(&policy, &hw);
        store.apply_capabilities(&caps_off);
        assert!(store.entry(SlotId::CameraScene).value.is_none());
        assert!(store.get(SlotId::Hr, 150.0).is_some());

        // Rule 2: expired slot disappears completely
        assert!(store.get(SlotId::Hr, 500.0).is_none());
        assert!(store.valid_entries(500.0).is_empty());

        let ctx = LocaleContext::new(Lang::En, Lang::En);
        assert!(store.render_valid(&ctx.her(), 500.0).is_empty());
    }
}
