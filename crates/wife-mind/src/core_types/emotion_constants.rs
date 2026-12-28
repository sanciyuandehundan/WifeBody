//! Layer 0 canonical emotion identifiers, half-lives, degree labels, and somatic constants.
//! Zero imports from Layers 1-3.

use serde::{Deserialize, Serialize};
use wife_i18n::{HerLocale, PromptKey};

/// Strongly typed ASCII primary keys for the 15 base emotions (single source of truth across DB, control vectors, HashMap, and event IPC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeelingId {
    Longing,
    Happy,
    Shy,
    Aroused,
    Relaxed,
    Excited,
    Worried,
    Puzzled,
    Aggrieved,
    Sad,
    Frustrated,
    Angry,
    Anxious,
    Scared,
    Sleepy,
}

impl FeelingId {
    pub const ALL: [Self; 15] = [
        Self::Longing,
        Self::Happy,
        Self::Shy,
        Self::Aroused,
        Self::Relaxed,
        Self::Excited,
        Self::Worried,
        Self::Puzzled,
        Self::Aggrieved,
        Self::Sad,
        Self::Frustrated,
        Self::Angry,
        Self::Anxious,
        Self::Scared,
        Self::Sleepy,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Longing => "longing",
            Self::Happy => "happy",
            Self::Shy => "shy",
            Self::Aroused => "aroused",
            Self::Relaxed => "relaxed",
            Self::Excited => "excited",
            Self::Worried => "worried",
            Self::Puzzled => "puzzled",
            Self::Aggrieved => "aggrieved",
            Self::Sad => "sad",
            Self::Frustrated => "frustrated",
            Self::Angry => "angry",
            Self::Anxious => "anxious",
            Self::Scared => "scared",
            Self::Sleepy => "sleepy",
        }
    }

    pub const fn prompt_key(self) -> PromptKey {
        match self {
            Self::Longing => PromptKey::FeelingLonging,
            Self::Happy => PromptKey::FeelingHappy,
            Self::Shy => PromptKey::FeelingShy,
            Self::Aroused => PromptKey::FeelingAroused,
            Self::Relaxed => PromptKey::FeelingRelaxed,
            Self::Excited => PromptKey::FeelingExcited,
            Self::Worried => PromptKey::FeelingWorried,
            Self::Puzzled => PromptKey::FeelingPuzzled,
            Self::Aggrieved => PromptKey::FeelingAggrieved,
            Self::Sad => PromptKey::FeelingSad,
            Self::Frustrated => PromptKey::FeelingFrustrated,
            Self::Angry => PromptKey::FeelingAngry,
            Self::Anxious => PromptKey::FeelingAnxious,
            Self::Scared => PromptKey::FeelingScared,
            Self::Sleepy => PromptKey::FeelingSleepy,
        }
    }

    pub const fn half_life_hours(self) -> f64 {
        match self {
            Self::Longing => 6.0,
            Self::Happy => 1.5,
            Self::Shy => 0.3,
            Self::Aroused => 1.5,
            Self::Relaxed => 0.5,
            Self::Excited => 12.0,
            Self::Worried => 6.0,
            Self::Puzzled => 0.5,
            Self::Aggrieved => 1.5,
            Self::Sad => 1.5,
            Self::Frustrated => 0.6,
            Self::Angry => 1.0,
            Self::Anxious => 3.0,
            Self::Scared => 2.0,
            Self::Sleepy => 1.0,
        }
    }

    pub const fn voice(self) -> &'static str {
        match self {
            Self::Longing => "affectionate",
            Self::Happy => "happy",
            Self::Shy => "shy",
            Self::Aroused => "aroused",
            Self::Relaxed => "languid",
            Self::Excited => "excited",
            Self::Worried => "worried",
            Self::Puzzled => "puzzled",
            Self::Aggrieved => "aggrieved",
            Self::Sad => "sad",
            Self::Frustrated => "frustrated",
            Self::Angry => "angry",
            Self::Anxious | Self::Scared => "scared",
            Self::Sleepy => "languid",
        }
    }

    pub fn from_ascii_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "longing" => Some(Self::Longing),
            "happy" => Some(Self::Happy),
            "shy" => Some(Self::Shy),
            "aroused" => Some(Self::Aroused),
            "relaxed" => Some(Self::Relaxed),
            "excited" => Some(Self::Excited),
            "worried" => Some(Self::Worried),
            "puzzled" => Some(Self::Puzzled),
            "aggrieved" => Some(Self::Aggrieved),
            "sad" => Some(Self::Sad),
            "frustrated" => Some(Self::Frustrated),
            "angry" => Some(Self::Angry),
            "anxious" => Some(Self::Anxious),
            "scared" => Some(Self::Scared),
            "sleepy" => Some(Self::Sleepy),
            _ => None,
        }
    }

    /// Resolves canonical ASCII IDs or localized feeling labels via `wife-i18n` (zero hardcoded CJK).
    /// Also strips accidental legacy degree prefixes (e.g. `"quiteworried"` -> `FeelingId::Worried`).
    pub fn from_card_or_ascii(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if let Some(id) = Self::from_ascii_id(trimmed) {
            return Some(id);
        }
        let low = trimmed.to_ascii_lowercase();
        for prefix in ["extreme", "very", "quite", "slight"] {
            if let Some(rest) = low.strip_prefix(prefix) {
                if let Some(id) = Self::from_ascii_id(rest) {
                    return Some(id);
                }
            }
        }
        let ctx = wife_i18n::global();
        for lang in wife_i18n::Lang::ALL {
            let view = ctx.for_lang(lang);
            for id in Self::ALL {
                if view.text(id.prompt_key()).as_str() == trimmed {
                    return Some(id);
                }
            }
        }
        None
    }
}

pub const FEELINGS: [&str; 15] = [
    "longing",
    "happy",
    "shy",
    "aroused",
    "relaxed",
    "excited",
    "worried",
    "puzzled",
    "aggrieved",
    "sad",
    "frustrated",
    "angry",
    "anxious",
    "scared",
    "sleepy",
];

pub fn normalize_feeling_id(name: &str) -> Option<FeelingId> {
    FeelingId::from_card_or_ascii(name)
}

/// Normalizes any raw emotion label to canonical lowercase ASCII `FeelingId::as_str()` (or empty if unrecognized).
pub fn canonical_emotion_name(raw: &str) -> String {
    normalize_feeling_id(raw)
        .map(|id| id.as_str().to_string())
        .unwrap_or_default()
}

pub fn half_life_hours(name: &str) -> f64 {
    normalize_feeling_id(name)
        .map(FeelingId::half_life_hours)
        .unwrap_or(1.0)
}

pub const DEGREES: [(f64, &str); 4] = [
    (0.85, "extreme"),
    (0.6, "very"),
    (0.35, "quite"),
    (0.15, "slight"),
];

pub fn degree_prompt_key(degree: &str) -> PromptKey {
    let trimmed = degree.trim();
    if trimmed == "extreme"
        || trimmed
            == wife_i18n::global()
                .her()
                .text(PromptKey::EmotionExtraDegreeExtreme)
                .as_str()
    {
        return PromptKey::DegreeExtreme;
    }
    if trimmed == "very"
        || trimmed
            == wife_i18n::global()
                .her()
                .text(PromptKey::EmotionExtraDegreeVery)
                .as_str()
    {
        return PromptKey::DegreeVery;
    }
    if trimmed == "quite"
        || trimmed
            == wife_i18n::global()
                .her()
                .text(PromptKey::EmotionExtraDegreeQuite)
                .as_str()
    {
        return PromptKey::DegreeQuite;
    }
    PromptKey::DegreeSlight
}

pub fn format_feeling_for_locale(her: &HerLocale<'_>, feeling: &str, degree: &str) -> String {
    let f_text = normalize_feeling_id(feeling)
        .map(|id| her.text(id.prompt_key()).into_string())
        .unwrap_or_else(|| feeling.to_owned());
    let d_text = her.text(degree_prompt_key(degree));
    her.fmt_detail_feeling(d_text.as_str(), &f_text)
        .into_string()
}

pub fn voice_of(feeling: &str) -> &'static str {
    normalize_feeling_id(feeling)
        .map(FeelingId::voice)
        .unwrap_or("general")
}

pub const LET_DOWN: f64 = 0.20;
pub const OWN_GLAD: f64 = 0.3;
pub const OWN_GLAD_UP_TO: f64 = 0.6;
pub const SET_BACK: f64 = 0.5;
pub const AROUSED_USER: f64 = 0.65;
pub const AROUSED_STATE: f64 = 0.72;
pub const SCARED: f64 = 0.3;
pub const CARRIED: f64 = 0.15;
pub const THOUGHT_LIFT: f64 = 0.22;
pub const HIGH_AROUSAL_SLEEP_SUPPRESS_START: f64 = 0.60;
pub const HIGH_AROUSAL_SLEEP_SUPPRESS_MAX: f64 = 0.30;

pub const AFTERGLOW_HALF_LIFE: f64 = 720.0;
pub const AFTERGLOW_RENDER_MIN: f64 = 0.15;
pub const INERTIA_FEELINGS: [&str; 4] = ["aggrieved", "angry", "sad", "shy"];
pub const INERTIA_PEAK_MIN: f64 = 0.55;
pub const INERTIA_MIN_SECS: f64 = 8.0 * 60.0;
pub const INERTIA_MAX_SECS: f64 = 20.0 * 60.0;
pub const SLEEPINESS_RENDER_MIN: f64 = 0.25;
pub const POSTURE_HOLD_SECS: f64 = 180.0;
