use crate::core_types::capability::{CapabilityId, CapabilitySet, ClosedChannel};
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

/// Canonical 47-slot identifier in fixed compile-time `SENSE_LIST` order.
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
    ExternalContext = 45,
    GameWorldTrend = 46,
}

impl SenseSlotId {
    pub const COUNT: usize = 47;

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn spec(self) -> &'static SenseSlotSpec {
        &SENSE_LIST[self as usize]
    }

    pub const fn from_legacy(id: SlotId) -> Self {
        match id {
            SlotId::FgWindow => Self::FgWindow,
            SlotId::ScreenVision => Self::ScreenVision,
            SlotId::ScreenOcr => Self::ScreenOcr,
            SlotId::ScreenDelta => Self::ScreenDelta,
            SlotId::MediaPlaying => Self::MediaPlaying,
            SlotId::PcAudio => Self::PcAudio,
            SlotId::PcRhythm => Self::PcRhythm,
            SlotId::AmbientSound => Self::AmbientSound,
            SlotId::VocalEvent => Self::VocalEvent,
            SlotId::VoiceProsody => Self::VoiceProsody,
            SlotId::InputMode => Self::InputMode,
            SlotId::AsrUnsure => Self::AsrUnsure,
            SlotId::CameraScene => Self::CameraScene,
            SlotId::MicroExpr => Self::MicroExpr,
            SlotId::Hr => Self::Hr,
            SlotId::SleepRest => Self::SleepRest,
            SlotId::Steps => Self::Steps,
            SlotId::Workout => Self::Workout,
            SlotId::AudioExposureLoud => Self::AudioExposureLoud,
            SlotId::Motion => Self::Motion,
            SlotId::HeadPosture => Self::HeadPosture,
            SlotId::HeadGesture => Self::HeadGesture,
            SlotId::HeadTurn => Self::HeadTurn,
            SlotId::HeadMicro => Self::HeadMicro,
            SlotId::MovingAway => Self::MovingAway,
            SlotId::StairsClimbed => Self::StairsClimbed,
            SlotId::PhonePowerFocus => Self::PhonePowerFocus,
            SlotId::Earbud => Self::Earbud,
            SlotId::PhoneNight => Self::PhoneNight,
            SlotId::HerMood => Self::HerMood,
            SlotId::HerBody => Self::HerBody,
            SlotId::HerSomatic => Self::HerSomatic,
            SlotId::IntimatePhase => Self::IntimatePhase,
            SlotId::ClimateWarm => Self::ClimateWarm,
            SlotId::SleepCompanion => Self::SleepCompanion,
            SlotId::InterruptedUnsaid => Self::InterruptedUnsaid,
            SlotId::BackAfter => Self::BackAfter,
            SlotId::ExternalContext => Self::ExternalContext,
        }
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
            Self::ExternalContext => "external_context",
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
/// - `Empty`: the 42 low-hallucination channels emit nothing when OFF (zero pink-elephant effect).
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

/// Single fixed canonical ordering of all 47 sense slots.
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
        Some(CapabilityId::AmbientAudio),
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
        SenseSlotId::ExternalContext,
        SenseDomain::GameWorld,
        None,
        RefreshMode::Event,
        SlotTtl::Seconds(900.0),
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
        let text = render_sense_payload(her, self.payload.as_ref()?)?;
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

        let ctx = LocaleContext::new(Lang::En);
        assert!(store.render_valid(&ctx.her(), 500.0).is_empty());
    }

    #[test]
    fn sense_list_has_47_canonical_slots_with_5_anti_hallucination_and_42_empty() {
        assert_eq!(SENSE_LIST.len(), 47);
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
        assert_eq!(empty_count, 42);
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
