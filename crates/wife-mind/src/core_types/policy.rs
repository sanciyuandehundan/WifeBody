//! Raw requirement text stays with the brain; the host enforces validated settings and hardware limits.

use crate::core_types::capability::{CapabilitySet, RuntimeHardwareState};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::watch;
use wife_core::config::WifeConfig;
use wife_core::privacy::REDACTED;
use wife_i18n::Lang;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettingsState {
    Pending,
    Ready,
    Failed,
    Review,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreferenceRow {
    pub id: i64,
    pub kind: String,
    pub content: String,
    #[serde(default)]
    pub her_text: String,
    pub settings: Option<Settings>,
    pub settings_state: SettingsState,
    pub proposal: Option<Settings>,
    pub settings_at: Option<f64>,
    #[serde(default)]
    pub source_ids: Vec<i64>,
    pub active: bool,
    pub created_at: f64,
    pub source_event_id: Option<i64>,
}

/// Layer-0 read abstraction implemented by `storage::db::Database`.
pub trait PreferenceStore {
    fn active_preferences_list(&self) -> Vec<PreferenceRow>;
}

impl<T: PreferenceStore + ?Sized> PreferenceStore for std::sync::Arc<T> {
    fn active_preferences_list(&self) -> Vec<PreferenceRow> {
        (**self).active_preferences_list()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NudgeLevel {
    Quiet,
    Normal,
    Frequent,
}

impl Default for NudgeLevel {
    fn default() -> Self {
        Self::Normal
    }
}

impl NudgeLevel {
    /// Maps discrete level to numeric `nudge_frequency` (0..=100) for `thinking::remark_gap`.
    pub fn to_frequency(self) -> f64 {
        match self {
            Self::Quiet => 20.0,
            Self::Normal => 50.0,
            Self::Frequent => 85.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuietMask {
    pub always: bool,
    pub gaming: bool,
    pub watching_video: bool,
    pub busy: bool,
}

impl QuietMask {
    pub fn is_quiet_for(&self, user_state: &str) -> bool {
        if self.always {
            return true;
        }
        match user_state {
            "game" | "gaming" => self.gaming,
            "video" | "watching_video" => self.watching_video,
            "work" | "busy" => self.busy,
            _ => false,
        }
    }

    pub fn any(&self) -> bool {
        self.always || self.gaming || self.watching_video || self.busy
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreferencePolicy {
    // -- Proactive & Do-Not-Disturb --
    pub proactive_enabled: bool,
    pub nudge_level: NudgeLevel,
    pub quiet_modes: QuietMask,
    pub dnd_range: Option<(u8, u8)>,
    pub wake_hour: Option<u8>,
    #[serde(default = "default_away_minutes")]
    pub away_minutes: u32,

    // -- Her life and tool permissions (enabled by default, tightened on user request) --
    pub her_life_enabled: bool,
    pub her_pc_enabled: bool,
    pub his_pc_control_allowed: bool,
    #[serde(default)]
    pub her_sandbox_enabled: bool,
    pub her_sandbox_install_allowed: bool,
    pub phone_messages_enabled: bool,
    pub addons_acting_allowed: bool,

    // -- Dialogue / voice / subtitles / input --
    pub voice_reply_enabled: bool,
    pub text_input_voice_reply: bool,
    pub backchannels_enabled: bool,
    pub reply_subtitles: bool,
    pub voice_subtitles: bool,
    pub voice_confirm_before_send: bool,
    pub mic_enabled: bool,
    pub asr_language: String,
    pub system_audio_focus_only: bool,
    pub voiceprint_check: bool,

    // -- Screen and privacy hard floor --
    pub sees_screen: bool,
    pub screen_text_enabled: bool,
    pub screen_private_names: Vec<String>,
    pub blocked_processes: Vec<String>,
    pub mic_recordings_enabled: bool,
    pub window_title_redacted: bool,
    #[serde(default)]
    pub mask_ocr: bool,
    #[serde(default)]
    pub disabled_addons: Vec<String>,

    // -- Six sensory gates (enabled by default so real inputs arrive normally) --
    pub camera_enabled: bool,
    pub ambient_audio_enabled: bool,
    pub heart_rate_enabled: bool,
    pub rhythm_sense_enabled: bool,

    // -- iOS/device life-sensing hard gates --
    #[serde(default)]
    pub health_sleep_enabled: bool,
    #[serde(default)]
    pub motion_activity_enabled: bool,
    #[serde(default = "default_true")]
    pub device_state_enabled: bool,
    #[serde(default = "default_true")]
    pub location_enabled: bool,

    // -- Dynamic relationship stage and sexual experience overrides (None = auto-evolve) --
    #[serde(default)]
    pub relationship_stage_override: Option<u8>,
    #[serde(default)]
    pub sex_experience_override: Option<u32>,

    // -- Physical doll carrier mode (disabled by default) --
    #[serde(default)]
    pub doll_carrier: bool,
}

fn default_true() -> bool {
    true
}

fn default_away_minutes() -> u32 {
    30
}

impl Default for PreferencePolicy {
    fn default() -> Self {
        Self {
            // Proactive & Do-Not-Disturb
            proactive_enabled: true,
            nudge_level: NudgeLevel::Normal,
            quiet_modes: QuietMask::default(),
            dnd_range: None,
            wake_hour: None,
            away_minutes: default_away_minutes(),
            // Her life and tool permissions (enabled by default; Windows Sandbox opt-in disabled)
            her_life_enabled: true,
            her_pc_enabled: true,
            his_pc_control_allowed: true,
            her_sandbox_enabled: false,
            her_sandbox_install_allowed: true,
            phone_messages_enabled: true,
            addons_acting_allowed: true,
            // Dialogue / voice / subtitles / input (enabled by default)
            voice_reply_enabled: true,
            text_input_voice_reply: true,
            backchannels_enabled: true,
            reply_subtitles: true,
            voice_subtitles: true,
            voice_confirm_before_send: false,
            mic_enabled: true,
            asr_language: "auto".to_string(),
            system_audio_focus_only: true,
            voiceprint_check: true,
            // Screen and perception (enabled by default)
            sees_screen: true,
            screen_text_enabled: true,
            screen_private_names: Vec::new(),
            blocked_processes: Vec::new(),
            mic_recordings_enabled: true,
            window_title_redacted: false,
            mask_ocr: false,
            disabled_addons: Vec::new(),
            // Sensory gates enabled by default
            camera_enabled: true,
            ambient_audio_enabled: true,
            heart_rate_enabled: true,
            rhythm_sense_enabled: true,
            // iOS/device life-sensing gates (enabled by default)
            health_sleep_enabled: true,
            motion_activity_enabled: true,
            device_state_enabled: true,
            location_enabled: true,
            // Dynamic relationship stage and sexual experience overrides
            relationship_stage_override: None,
            sex_experience_override: None,
            // Physical doll carrier mode
            doll_carrier: false,
        }
    }
}

/// The same declaration generates allowed values for the brain and enforces strict field type validation.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Settings(serde_json::Value);

impl<'de> Deserialize<'de> for Settings {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> serde::de::Visitor<'de> for Fields {
            type Value = Settings;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(
                    wife_i18n::his()
                        .error(wife_i18n::ErrKey::ErrorMindPolicyExpectObj)
                        .as_str(),
                )
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut src: A) -> Result<Settings, A::Error> {
                use serde::de::Error;
                let mut values = serde_json::Map::new();
                while let Some((key, item)) = src.next_entry::<String, serde_json::Value>()? {
                    if values.insert(key, item).is_some() {
                        return Err(A::Error::custom(
                            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindPolicyDupField),
                        ));
                    }
                }
                Settings::parse(values.into()).map_err(A::Error::custom)
            }
        }
        de.deserialize_map(Fields)
    }
}

macro_rules! switches {
    ($($key:ident => $ui_key:ident,)+) => {
        fn switch<'a>(policy: &'a mut PreferencePolicy, key: &str) -> Option<&'a mut bool> {
            match key { $(stringify!($key) => Some(&mut policy.$key),)+ _ => None }
        }
        const SWITCHES: &[(&str, wife_i18n::UiKey)] = &[$((stringify!($key), wife_i18n::UiKey::$ui_key)),+];
    }
}

switches! {
    proactive_enabled => PolicySwProactiveEnabled,
    her_life_enabled => PolicySwHerLifeEnabled,
    her_pc_enabled => PolicySwHerPcEnabled,
    his_pc_control_allowed => PolicySwHisPcControlAllowed,
    her_sandbox_install_allowed => PolicySwHerSandboxInstallAllowed,
    phone_messages_enabled => PolicySwPhoneMessagesEnabled,
    addons_acting_allowed => PolicySwAddonsActingAllowed,
    voice_reply_enabled => PolicySwVoiceReplyEnabled,
    text_input_voice_reply => PolicySwTextInputVoiceReply,
    backchannels_enabled => PolicySwBackchannelsEnabled,
    reply_subtitles => PolicySwReplySubtitles,
    voice_subtitles => PolicySwVoiceSubtitles,
    voice_confirm_before_send => PolicySwVoiceConfirmBeforeSend,
    mic_enabled => PolicySwMicEnabled,
    system_audio_focus_only => PolicySwSystemAudioFocusOnly,
    voiceprint_check => PolicySwVoiceprintCheck,
    sees_screen => PolicySwSeesScreen,
    screen_text_enabled => PolicySwScreenTextEnabled,
    mic_recordings_enabled => PolicySwMicRecordingsEnabled,
    window_title_redacted => PolicySwWindowTitleRedacted,
    camera_enabled => PolicySwCameraEnabled,
    ambient_audio_enabled => PolicySwAmbientAudioEnabled,
    heart_rate_enabled => PolicySwHeartRateEnabled,
    rhythm_sense_enabled => PolicySwRhythmSenseEnabled,
    health_sleep_enabled => PolicySwHealthSleepEnabled,
    motion_activity_enabled => PolicySwMotionActivityEnabled,
    device_state_enabled => PolicySwDeviceStateEnabled,
    location_enabled => PolicySwLocationEnabled,
    doll_carrier => PolicySwDollCarrier,
}

const EXTRA: &[(&str, wife_i18n::UiKey)] = &[
    ("quiet_always", wife_i18n::UiKey::PolicyExtraQuietAlways),
    ("quiet_gaming", wife_i18n::UiKey::PolicyExtraQuietGaming),
    ("quiet_video", wife_i18n::UiKey::PolicyExtraQuietVideo),
    ("quiet_busy", wife_i18n::UiKey::PolicyExtraQuietBusy),
    ("nudge_level", wife_i18n::UiKey::PolicyExtraNudgeLevel),
    ("dnd_range", wife_i18n::UiKey::PolicyExtraDndRange),
    ("wake_hour", wife_i18n::UiKey::PolicyExtraWakeHour),
    ("asr_language", wife_i18n::UiKey::PolicyExtraAsrLanguage),
    ("relationship_stage_override", wife_i18n::UiKey::PolicyExtraRelationshipStageOverride),
    ("sex_experience_override", wife_i18n::UiKey::PolicyExtraSexExperienceOverride),
    ("block_processes", wife_i18n::UiKey::PolicyExtraBlockProcesses),
    ("unblock_processes", wife_i18n::UiKey::PolicyExtraUnblockProcesses),
    ("hide_names", wife_i18n::UiKey::PolicyExtraHideNames),
    ("unhide_names", wife_i18n::UiKey::PolicyExtraUnhideNames),
];

impl Settings {
    pub fn parse(value: serde_json::Value) -> anyhow::Result<Self> {
        let his = wife_i18n::his();
        let fields = value.as_object().ok_or_else(|| {
            anyhow::anyhow!("{}", his.error(wife_i18n::ErrKey::ErrorMindPolicyMustObj))
        })?;
        let mut test = PreferencePolicy::default();
        for (key, v) in fields {
            if switch(&mut test, key).is_some() {
                anyhow::ensure!(
                    v.is_boolean(),
                    "{}",
                    his.error(wife_i18n::ErrKey::ErrorMindPolicyMustBool)
                );
                continue;
            }
            anyhow::ensure!(
                EXTRA.iter().any(|(name, _)| key == name),
                "{}",
                his.error(wife_i18n::ErrKey::ErrorMindPolicyUnknownField)
            );
            let valid = match key.as_str() {
                "quiet_always" | "quiet_gaming" | "quiet_video" | "quiet_busy" => v.is_boolean(),
                "nudge_level" => matches!(v.as_str(), Some("quiet" | "normal" | "frequent")),
                "asr_language" => matches!(v.as_str(), Some("auto" | "zh" | "ja" | "en")),
                "wake_hour" => v.is_null() || v.as_u64().is_some_and(|x| x < 24),
                "dnd_range" => {
                    v.is_null()
                        || v.as_array().is_some_and(|a| {
                            a.len() == 2 && a.iter().all(|n| n.as_u64().is_some_and(|x| x < 24))
                        })
                }
                "relationship_stage_override" => v.is_null() || v.as_u64().is_some_and(|x| x <= 4),
                "sex_experience_override" => {
                    v.is_null() || v.as_u64().is_some_and(|x| u32::try_from(x).is_ok())
                }
                "block_processes" | "unblock_processes" | "hide_names" | "unhide_names" => {
                    v.as_array().is_some_and(|a| {
                        !a.is_empty()
                            && a.len() <= 64
                            && a.iter().all(|s| {
                                s.as_str().is_some_and(|t| {
                                    !t.trim().is_empty() && t.len() <= 512 && !t.contains(['\r', '\n', '\0'])
                                })
                            })
                    })
                }
                _ => false,
            };
            anyhow::ensure!(
                valid,
                "{}",
                his.error(wife_i18n::ErrKey::ErrorMindPolicyBadType)
            );
        }
        for (add, remove) in [("block_processes", "unblock_processes"), ("hide_names", "unhide_names")] {
            if let (Some(a), Some(b)) = (value[add].as_array(), value[remove].as_array()) {
                anyhow::ensure!(
                    !a.iter().any(|v| {
                        let Some(vs) = v.as_str() else {
                            return false;
                        };
                        b.iter().any(|w| {
                            w.as_str()
                                .is_some_and(|ws| vs.trim().eq_ignore_ascii_case(ws.trim()))
                        })
                    }),
                    "{}",
                    his.error(wife_i18n::ErrKey::ErrorMindPolicyConflict)
                );
            }
        }
        Ok(Self(value))
    }

    // Each switch explicitly marks the access-widening direction. Unknown new fields require confirmation.
    fn extends_access(key:&str,value:&serde_json::Value)->bool{
        match key {
            "her_life_enabled" | "her_pc_enabled" | "his_pc_control_allowed" |
            "her_sandbox_install_allowed" | "phone_messages_enabled" | "addons_acting_allowed" |
            "mic_enabled" | "sees_screen" | "screen_text_enabled" | "mic_recordings_enabled" |
            "camera_enabled" | "ambient_audio_enabled" |
            "heart_rate_enabled" | "rhythm_sense_enabled" | "health_sleep_enabled" |
            "motion_activity_enabled" | "device_state_enabled" | "location_enabled" | "doll_carrier" => value==true,
            "voice_confirm_before_send" | "system_audio_focus_only" | "voiceprint_check" |
            "window_title_redacted" => value==false,
            "proactive_enabled" | "voice_reply_enabled" | "text_input_voice_reply" |
            "backchannels_enabled" | "reply_subtitles" | "voice_subtitles" |
            "quiet_always" | "quiet_gaming" | "quiet_video" | "quiet_busy" | "nudge_level" |
            "dnd_range" | "wake_hour" | "asr_language" | "relationship_stage_override" |
            "sex_experience_override" | "block_processes" | "hide_names" => false,
            _ => true,
        }
    }

    /// The main brain may only write ordinary preferences and tightenings directly. Omitting an old restriction during edit also counts as widening.
    /// Returns immediately saved content and the full candidate; widening parts require owner confirmation before taking effect.
    pub(crate) fn stage(&self, previous: &Self) -> (Option<Self>, Option<Self>) {
        let mut safe = self.0.clone();
        let Some(fields) = safe.as_object_mut() else {
            return (None, Some(self.clone()));
        };
        fields.retain(|key, v| !Self::extends_access(key, v));
        if let Some(prev_fields) = previous.0.as_object() {
            for (key, v) in prev_fields {
                if matches!(key.as_str(), "block_processes" | "hide_names") {
                    if let (Some(items), Some(prev_items)) = (
                        fields
                            .entry(key)
                            .or_insert_with(|| serde_json::json!([]))
                            .as_array_mut(),
                        v.as_array(),
                    ) {
                        for item in prev_items {
                            let Some(item_str) = item.as_str() else {
                                continue;
                            };
                            if !items.iter().any(|x| {
                                x.as_str().is_some_and(|xs| {
                                    xs.trim().eq_ignore_ascii_case(item_str.trim())
                                })
                            }) {
                                items.push(item.clone());
                            }
                        }
                    }
                } else if let Some(b) = v.as_bool() {
                    if Self::extends_access(key, &serde_json::Value::Bool(!b)) {
                        fields.insert(key.clone(), v.clone());
                    }
                }
            }
        }
        // When merging two lists would exceed capacity, keep the previous state and priority without truncating any blocked entry.
        let Ok(safe) = Self::parse(safe) else {
            return (None, Some(self.clone()));
        };
        let pending = (safe != *self).then(|| self.clone());
        (Some(safe), pending)
    }

    pub fn preview(&self)->String{
        let mut policy=PreferencePolicy::default();
        self.apply(&mut policy);
        let text=self.summary(&policy);
        if text.is_empty(){
            wife_i18n::his().text(wife_i18n::UiKey::PolicyLabelNoteOnly).into_string()
        }else{
            text
        }
    }

    pub fn as_json(&self) -> &serde_json::Value {
        &self.0
    }

    pub fn apply(&self, policy: &mut PreferencePolicy) {
        let Some(fields) = self.0.as_object() else {
            return;
        };
        for (key, v) in fields {
            if let Some(flag) = switch(policy, key) {
                if let Some(b) = v.as_bool() {
                    *flag = b;
                }
                continue;
            }
            match key.as_str() {
                "quiet_always" => {
                    if let Some(b) = v.as_bool() {
                        policy.quiet_modes.always = b;
                    }
                }
                "quiet_gaming" => {
                    if let Some(b) = v.as_bool() {
                        policy.quiet_modes.gaming = b;
                    }
                }
                "quiet_video" => {
                    if let Some(b) = v.as_bool() {
                        policy.quiet_modes.watching_video = b;
                    }
                }
                "quiet_busy" => {
                    if let Some(b) = v.as_bool() {
                        policy.quiet_modes.busy = b;
                    }
                }
                "nudge_level" => {
                    if let Ok(level) = serde_json::from_value(v.clone()) {
                        policy.nudge_level = level;
                    }
                }
                "asr_language" => {
                    if let Some(lang) = v.as_str() {
                        policy.asr_language = lang.to_string();
                    }
                }
                "dnd_range" => {
                    if let Ok(range) = serde_json::from_value(v.clone()) {
                        policy.dnd_range = range;
                    }
                }
                "wake_hour" => policy.wake_hour = v.as_u64().map(|n| n as u8),
                "relationship_stage_override" => {
                    policy.relationship_stage_override = v.as_u64().map(|n| n as u8)
                }
                "sex_experience_override" => policy.sex_experience_override = v.as_u64().map(|n| n as u32),
                "block_processes" | "unblock_processes" | "hide_names" | "unhide_names" => {
                    let list = if matches!(key.as_str(), "block_processes" | "unblock_processes") {
                        &mut policy.blocked_processes
                    } else {
                        &mut policy.screen_private_names
                    };
                    if let Some(items) = v.as_array() {
                        for item in items {
                            let Some(t) = item.as_str().map(str::trim) else {
                                continue;
                            };
                            if matches!(key.as_str(), "block_processes" | "hide_names") {
                                if !list.iter().any(|s| s.eq_ignore_ascii_case(t)) {
                                    list.push(t.to_owned());
                                }
                            } else {
                                list.retain(|s| !s.eq_ignore_ascii_case(t));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn summary(&self, effective: &PreferencePolicy) -> String {
        let his = wife_i18n::his();
        let mut current = effective.clone();
        let Some(fields) = self.0.as_object() else {
            return String::new();
        };
        fields
            .iter()
            .map(|(key, v)| {
                if let Some((_, ui_key)) = SWITCHES.iter().find(|(k, _)| *k == key) {
                    let label = his.text(*ui_key);
                    let requested = his.text(if v == true {
                        wife_i18n::UiKey::PolicyLabelOn
                    } else {
                        wife_i18n::UiKey::PolicyLabelOff
                    });
                    let state = if let Some(requested_bool) = v.as_bool() {
                        if switch(&mut current, key).is_some_and(|f| *f != requested_bool) {
                            his.text(wife_i18n::UiKey::PolicyLabelNotActive)
                                .into_string()
                        } else {
                            String::new()
                        }
                    } else {
                        String::new()
                    };
                    format!("{label}{requested}{state}")
                } else {
                    let label = match key.as_str() {
                        "quiet_always" => his.text(wife_i18n::UiKey::PolicyLabelQuietAlways).into_string(),
                        "quiet_gaming" => his.text(wife_i18n::UiKey::PolicyLabelQuietGaming).into_string(),
                        "quiet_video" => his.text(wife_i18n::UiKey::PolicyLabelQuietVideo).into_string(),
                        "quiet_busy" => his.text(wife_i18n::UiKey::PolicyLabelQuietBusy).into_string(),
                        "nudge_level" => his.text(wife_i18n::UiKey::PolicyLabelNudgeLevel).into_string(),
                        "dnd_range" => his.text(wife_i18n::UiKey::PolicyLabelDndRange).into_string(),
                        "wake_hour" => his.text(wife_i18n::UiKey::PolicyLabelWakeHour).into_string(),
                        "asr_language" => his.text(wife_i18n::UiKey::PolicyLabelAsrLanguage).into_string(),
                        "relationship_stage_override" => his.text(wife_i18n::UiKey::PolicyLabelRelationshipStageOverride).into_string(),
                        "sex_experience_override" => his.text(wife_i18n::UiKey::PolicyLabelSexExperienceOverride).into_string(),
                        "block_processes" => his.text(wife_i18n::UiKey::PolicyLabelBlockProcesses).into_string(),
                        "unblock_processes" => his.text(wife_i18n::UiKey::PolicyLabelUnblockProcesses).into_string(),
                        "hide_names" => his.text(wife_i18n::UiKey::PolicyLabelHideNames).into_string(),
                        "unhide_names" => his.text(wife_i18n::UiKey::PolicyLabelUnhideNames).into_string(),
                        _ => key.clone(),
                    };
                    let value = match v {
                        serde_json::Value::Null => his.text(wife_i18n::UiKey::PolicyLabelAutoReset).into_string(),
                        serde_json::Value::Bool(true) => his.text(wife_i18n::UiKey::PolicyLabelOn).into_string(),
                        serde_json::Value::Bool(false) => his.text(wife_i18n::UiKey::PolicyLabelOff).into_string(),
                        _ => v.to_string(),
                    };
                    format!("{label} {value}")
                }
            })
            .collect::<Vec<_>>()
            .join(wife_i18n::his().text(wife_i18n::UiKey::GlyphSeparator).as_str())
    }

    pub fn catalog() -> serde_json::Value {
        let his = wife_i18n::his();
        let bool_map: std::collections::BTreeMap<&'static str, String> = SWITCHES
            .iter()
            .map(|(k, ui_key)| (*k, his.text(*ui_key).into_string()))
            .collect();
        let extra_map: std::collections::BTreeMap<&'static str, String> = EXTRA
            .iter()
            .map(|(k, ui_key)| (*k, his.text(*ui_key).into_string()))
            .collect();
        let mut root = serde_json::Map::new();
        root.insert(
            his.text(wife_i18n::UiKey::PolicyLabelCatalogBool).into_string(),
            serde_json::json!(bool_map),
        );
        root.insert(
            his.text(wife_i18n::UiKey::PolicyLabelCatalogExtra).into_string(),
            serde_json::json!(extra_map),
        );
        serde_json::Value::Object(root)
    }

    /// Native JSON Schema matching every allowed field in `Settings::parse` 1:1.
    pub fn json_schema() -> serde_json::Value {
        let mut props = serde_json::Map::new();
        for &(key, _) in SWITCHES {
            props.insert(key.to_string(), serde_json::json!({ "type": "boolean" }));
        }
        for &(key, _) in EXTRA {
            let schema = match key {
                "quiet_always" | "quiet_gaming" | "quiet_video" | "quiet_busy" => {
                    serde_json::json!({ "type": "boolean" })
                }
                "nudge_level" => serde_json::json!({
                    "type": "string",
                    "enum": ["quiet", "normal", "frequent"]
                }),
                "asr_language" => serde_json::json!({
                    "type": "string",
                    "enum": ["auto", "zh", "ja", "en"]
                }),
                "wake_hour" => serde_json::json!({
                    "anyOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": 0, "maximum": 23 }
                    ]
                }),
                "dnd_range" => serde_json::json!({
                    "anyOf": [
                        { "type": "null" },
                        {
                            "type": "array",
                            "items": { "type": "integer", "minimum": 0, "maximum": 23 },
                            "minItems": 2,
                            "maxItems": 2
                        }
                    ]
                }),
                "relationship_stage_override" => serde_json::json!({
                    "anyOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": 0, "maximum": 4 }
                    ]
                }),
                "sex_experience_override" => serde_json::json!({
                    "anyOf": [
                        { "type": "null" },
                        { "type": "integer", "minimum": 0, "maximum": 1000000 }
                    ]
                }),
                "block_processes" | "unblock_processes" | "hide_names" | "unhide_names" => {
                    serde_json::json!({
                        "type": "array",
                        "items": { "type": "string", "minLength": 1, "maxLength": 512 },
                        "minItems": 1,
                        "maxItems": 64
                    })
                }
                _ => continue,
            };
            props.insert(key.to_string(), schema);
        }
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": serde_json::Value::Object(props)
        })
    }
}

impl PreferencePolicy {
    pub fn away_seconds(&self) -> f64 {
        (self.away_minutes.clamp(1, 240) as f64) * 60.0
    }

    pub fn allows_reply_voice(&self, input_is_text: bool) -> bool {
        self.voice_reply_enabled && (!input_is_text || self.text_input_voice_reply)
    }

    pub fn merge(&mut self, items: &[PreferenceRow]) {
        let mut active: Vec<_> = items.iter().filter(|row| row.active).collect();
        // While an edit has not succeeded yet, the old delta keeps its original priority and cannot jump after a newer ban.
        let applied_at = |row: &PreferenceRow| row.settings_at.unwrap_or(row.created_at);
        active.sort_by(|a, b| applied_at(a).total_cmp(&applied_at(b)).then_with(|| a.id.cmp(&b.id)));
        for row in active {
            if let Some(settings) = &row.settings {
                settings.apply(self);
            }
        }
    }

    pub fn from_requirements(items: &[PreferenceRow]) -> Self {
        let mut p = Self::default();
        p.merge(items);
        p
    }

    /// Whether `hour` (0..24) falls within the configured DND range (supports overnight wrap).
    pub fn is_dnd_at(&self, hour: u8) -> bool {
        let Some((start, end)) = self.dnd_range else {
            return false;
        };
        let h = hour % 24;
        let s = start % 24;
        let e = end % 24;
        if s == e {
            true
        } else if s < e {
            h >= s && h < e
        } else {
            h >= s || h < e
        }
    }

    /// Hard host gate: whether she may speak proactively given current `user_state` and local `hour`.
    pub fn allows_proactive(&self, user_state: &str, hour: u8) -> bool {
        self.proactive_enabled && !self.quiet_modes.is_quiet_for(user_state) && !self.is_dnd_at(hour)
    }

    /// Hard host gate: whether a process name or window title matches `blocked_processes`.
    pub fn is_process_blocked(&self, process_or_title: &str) -> bool {
        if self.blocked_processes.is_empty() || process_or_title.is_empty() {
            return false;
        }
        let hay = process_or_title.to_lowercase();
        let hay_stem = hay.strip_suffix(".exe").unwrap_or(&hay);
        for blocked in &self.blocked_processes {
            let b = blocked.to_lowercase();
            let b_stem = b.strip_suffix(".exe").unwrap_or(&b);
            if b_stem.is_empty() {
                continue;
            }
            if hay.contains(b_stem) || hay_stem.contains(b_stem) {
                return true;
            }
        }
        false
    }

    /// User blocklist always applies; automatic process masking follows desktop privacy settings.
    pub fn blocks_window(&self, process: &str, title: &str) -> bool {
        !self.sees_screen
            || self.is_process_blocked(process)
            || self.is_process_blocked(title)
            || (self.mask_ocr && wife_core::privacy::is_private_process(process))
    }

    /// Hard host redaction: replaces all `screen_private_names` occurrences with the localized redacted marker.
    pub fn redact_screen_text(&self, text: &str) -> String {
        if self.screen_private_names.is_empty() || text.is_empty() {
            return text.to_string();
        }
        let mut out = text.to_string();
        // Sort longest-first so compound names are redacted before shorter substrings
        let mut names: Vec<&str> =
            self.screen_private_names.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
        names.sort_by(|a, b| b.len().cmp(&a.len()));
        for name in names {
            if name.is_ascii() {
                out = replace_ascii_case_insensitive(&out, name, REDACTED);
            } else {
                out = out.replace(name, REDACTED);
            }
        }
        out
    }

    /// Hard host redaction for window titles.
    pub fn redact_window_title(&self, title: &str) -> String {
        if self.window_title_redacted {
            return String::new();
        }
        self.redact_screen_text(title)
    }
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let nlen = nb.len();
    if hb.len() < nlen {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut i = 0usize;
    let mut copied = 0usize;
    while i + nlen <= hb.len() {
        if hb[i..i + nlen].eq_ignore_ascii_case(nb) {
            out.push_str(&haystack[copied..i]);
            out.push_str(replacement);
            i += nlen;
            copied = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&haystack[copied..]);
    out
}

/// Hardware / desktop master ceilings loaded directly from canonical `WifeConfig` keys.
/// Zero renamed key translations; every boolean master switch caps the effective runtime policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareMasterPolicy {
    pub sees_screen: bool,
    pub screen_text_enabled: bool,
    pub system_audio_enabled: bool,
    pub system_audio_focus_only: bool,
    pub microphone_enabled: bool,
    pub voiceprint_check: bool,
    pub camera: bool,
    pub heart_rate: bool,
    pub health_sleep: bool,
    pub motion_activity: bool,
    pub device_state: bool,
    pub location_enabled: bool,
    pub her_life_enabled: bool,
    pub her_pc: bool,
    pub his_pc_control: bool,
    pub her_sandbox_enabled: bool,
    pub her_sandbox_install: bool,
    pub addons_acting_allowed: bool,
    pub phone_messages_enabled: bool,
    pub window_title_redacted: bool,
    pub reply_subtitles: bool,
    pub voice_subtitles: bool,
    pub voice_confirm_before_send: bool,
    pub backchannels_enabled: bool,
    pub mic_recordings_enabled: bool,
    pub doll_carrier: bool,
    pub mobile_enabled: bool,
    pub asr_language: String,
    #[serde(default = "default_away_minutes")]
    pub away_minutes: u32,
    #[serde(default)]
    pub nudge_level: NudgeLevel,
    #[serde(default)]
    pub dnd_range: Option<(u8, u8)>,
    pub disabled_addons: Vec<String>,
    pub screen_private_names: Vec<String>,
    pub blocked_processes: Vec<String>,
    pub ui_language: Lang,
}

impl Default for HardwareMasterPolicy {
    fn default() -> Self {
        Self {
            sees_screen: true,
            screen_text_enabled: true,
            system_audio_enabled: true,
            system_audio_focus_only: true,
            microphone_enabled: true,
            voiceprint_check: true,
            camera: true,
            heart_rate: true,
            health_sleep: true,
            motion_activity: true,
            device_state: true,
            location_enabled: true,
            her_life_enabled: true,
            her_pc: true,
            his_pc_control: true,
            her_sandbox_enabled: false,
            her_sandbox_install: true,
            addons_acting_allowed: true,
            phone_messages_enabled: true,
            window_title_redacted: false,
            reply_subtitles: true,
            voice_subtitles: true,
            voice_confirm_before_send: false,
            backchannels_enabled: true,
            mic_recordings_enabled: true,
            doll_carrier: false,
            mobile_enabled: true,
            asr_language: "auto".to_string(),
            away_minutes: default_away_minutes(),
            nudge_level: NudgeLevel::Normal,
            dnd_range: None,
            disabled_addons: Vec::new(),
            screen_private_names: Vec::new(),
            blocked_processes: Vec::new(),
            ui_language: Lang::En,
        }
    }
}

impl HardwareMasterPolicy {
    /// Builds `HardwareMasterPolicy` directly from canonical `WifeConfig` keys (zero key aliasing).
    pub fn from_config(cfg: &WifeConfig) -> Self {
        let asr_raw = cfg.get_str("asr_language").trim().to_ascii_lowercase();
        let asr_language = match asr_raw.as_str() {
            "zh" | "ja" | "en" | "auto" => asr_raw,
            _ => "auto".to_string(),
        };
        let away_minutes = cfg.get_u64("away_minutes", 30).clamp(1, 240) as u32;
        let nudge_level = match cfg.get_str("nudge_level").trim().to_ascii_lowercase().as_str() {
            "quiet" => NudgeLevel::Quiet,
            "frequent" => NudgeLevel::Frequent,
            _ => NudgeLevel::Normal,
        };
        let dnd_range = cfg.values.get("dnd_range").and_then(|v| {
            let arr = v.as_array()?;
            if arr.len() != 2 {
                return None;
            }
            let s = arr[0].as_u64()?;
            let e = arr[1].as_u64()?;
            (s < 24 && e < 24).then_some((s as u8, e as u8))
        });
        Self {
            sees_screen: cfg.get_bool("sees_screen", true),
            screen_text_enabled: cfg.get_bool("screen_text_enabled", true),
            system_audio_enabled: cfg.get_bool("system_audio_enabled", true),
            system_audio_focus_only: cfg.get_bool("system_audio_focus_only", true),
            microphone_enabled: cfg.get_bool("microphone_enabled", true),
            voiceprint_check: cfg.get_bool("voiceprint_check", true),
            camera: cfg.get_bool("camera", true),
            heart_rate: cfg.get_bool("heart_rate", true),
            health_sleep: cfg.get_bool("health_sleep", true),
            motion_activity: cfg.get_bool("motion_activity", true),
            device_state: cfg.get_bool("device_state", true),
            location_enabled: cfg.get_bool("location_enabled", true),
            her_life_enabled: cfg.get_bool("her_life_enabled", true),
            her_pc: cfg.get_bool("her_pc", true),
            his_pc_control: cfg.get_bool("his_pc_control", true),
            her_sandbox_enabled: cfg.get_bool("her_sandbox_enabled", false),
            her_sandbox_install: cfg.get_bool("her_sandbox_install", true),
            addons_acting_allowed: cfg.get_bool("addons_acting_allowed", true),
            phone_messages_enabled: cfg.get_bool("phone_messages_enabled", true),
            window_title_redacted: cfg.get_bool("window_title_redacted", false),
            reply_subtitles: cfg.get_bool("reply_subtitles", true),
            voice_subtitles: cfg.get_bool("voice_subtitles", true),
            voice_confirm_before_send: cfg.get_bool("voice_confirm_before_send", false),
            backchannels_enabled: cfg.get_bool("backchannels_enabled", true),
            mic_recordings_enabled: cfg.get_bool("mic_recordings_enabled", true),
            doll_carrier: cfg.get_bool("doll_carrier", false),
            mobile_enabled: cfg.get_bool("mobile_enabled", true),
            asr_language,
            away_minutes,
            nudge_level,
            dnd_range,
            disabled_addons: cfg.get_string_list("disabled_addons"),
            screen_private_names: cfg.get_string_list("screen_private_names"),
            blocked_processes: cfg.get_string_list("blocked_processes"),
            ui_language: cfg.ui_language(),
        }
    }
}

/// Confirmed per-character owner preference overrides loaded once on session start and pushed on edit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CharacterPolicyOverrides {
    pub rows: Vec<PreferenceRow>,
}

impl CharacterPolicyOverrides {
    pub fn from_rows(rows: Vec<PreferenceRow>) -> Self {
        Self { rows }
    }

    pub fn from_store(store: &impl PreferenceStore) -> Self {
        Self {
            rows: store.active_preferences_list(),
        }
    }
}

/// Immutable folded runtime policy snapshot published by `PolicyAuthority`.
/// Hardware ceilings ALWAYS win over permissive character overrides; privacy tightenings combine monotonically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectivePolicy {
    pub version: u64,
    pub hardware: HardwareMasterPolicy,
    pub preferences: PreferencePolicy,
}

impl Default for EffectivePolicy {
    fn default() -> Self {
        Self::fold(
            1,
            HardwareMasterPolicy::default(),
            &CharacterPolicyOverrides::default(),
        )
    }
}

impl EffectivePolicy {
    /// Pure deterministic fold: `HardwareMasterPolicy` + `CharacterPolicyOverrides` -> immutable `EffectivePolicy`.
    pub fn fold(
        version: u64,
        hardware: HardwareMasterPolicy,
        overrides: &CharacterPolicyOverrides,
    ) -> Self {
        let mut p = PreferencePolicy::default();
        p.away_minutes = hardware.away_minutes.clamp(1, 240);
        p.nudge_level = hardware.nudge_level;
        p.dnd_range = hardware.dnd_range;
        p.system_audio_focus_only = hardware.system_audio_focus_only;
        p.merge(&overrides.rows);

        // Hardware master ceilings cap permissive preferences (hardware OFF always wins).
        p.sees_screen = p.sees_screen && hardware.sees_screen;
        p.screen_text_enabled = p.screen_text_enabled && hardware.screen_text_enabled && p.sees_screen;
        p.ambient_audio_enabled = p.ambient_audio_enabled && hardware.system_audio_enabled;
        p.mic_enabled = p.mic_enabled && hardware.microphone_enabled;
        p.camera_enabled = p.camera_enabled && hardware.camera;
        p.heart_rate_enabled = p.heart_rate_enabled && hardware.heart_rate;
        p.health_sleep_enabled = p.health_sleep_enabled && hardware.health_sleep;
        p.motion_activity_enabled = p.motion_activity_enabled && hardware.motion_activity;
        p.device_state_enabled = p.device_state_enabled && hardware.device_state;
        p.location_enabled = p.location_enabled && hardware.location_enabled;
        p.her_life_enabled = p.her_life_enabled && hardware.her_life_enabled;
        p.her_pc_enabled = p.her_pc_enabled && hardware.her_pc;
        p.his_pc_control_allowed = p.his_pc_control_allowed && hardware.his_pc_control;
        p.her_sandbox_install_allowed =
            p.her_sandbox_install_allowed && hardware.her_sandbox_install;
        p.addons_acting_allowed = p.addons_acting_allowed && hardware.addons_acting_allowed;
        p.phone_messages_enabled = p.phone_messages_enabled && hardware.phone_messages_enabled;
        p.reply_subtitles = p.reply_subtitles && hardware.reply_subtitles;
        p.voice_subtitles = p.voice_subtitles && hardware.voice_subtitles;
        p.backchannels_enabled = p.backchannels_enabled && hardware.backchannels_enabled;
        p.mic_recordings_enabled = p.mic_recordings_enabled && hardware.mic_recordings_enabled;

        // Privacy tightenings combine monotonically (strictest setting wins).
        p.window_title_redacted = p.window_title_redacted || hardware.window_title_redacted;
        p.voice_confirm_before_send =
            p.voice_confirm_before_send || hardware.voice_confirm_before_send;
        p.system_audio_focus_only = p.system_audio_focus_only || hardware.system_audio_focus_only;
        p.voiceprint_check = p.voiceprint_check || hardware.voiceprint_check;

        // Hardware ceiling semantics for opt-in hardware flags (doll carrier & Windows Sandbox):
        // turning OFF in hardware Settings always disables it, and turning OFF in confirmed owner
        // preferences keeps it disabled.
        let mut active_rows: Vec<&PreferenceRow> =
            overrides.rows.iter().filter(|row| row.active).collect();
        let applied_at = |row: &PreferenceRow| row.settings_at.unwrap_or(row.created_at);
        active_rows
            .sort_by(|a, b| applied_at(a).total_cmp(&applied_at(b)).then_with(|| a.id.cmp(&b.id)));
        let mut overrides_allow_doll_carrier = true;
        for row in active_rows {
            if let Some(b) = row
                .settings
                .as_ref()
                .and_then(|s| s.as_json().get("doll_carrier"))
                .and_then(|v| v.as_bool())
            {
                overrides_allow_doll_carrier = b;
            }
        }
        p.doll_carrier = hardware.doll_carrier && overrides_allow_doll_carrier;
        p.her_sandbox_enabled =
            hardware.her_sandbox_enabled && p.her_life_enabled && p.her_pc_enabled;

        // ASR language: preference override wins if non-"auto", else hardware default.
        if p.asr_language == "auto" && hardware.asr_language != "auto" {
            p.asr_language = hardware.asr_language.clone();
        }

        // Union disabled addons without duplicates.
        for addon in &hardware.disabled_addons {
            let trimmed = addon.trim();
            if !trimmed.is_empty()
                && !p
                    .disabled_addons
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(trimmed))
            {
                p.disabled_addons.push(trimmed.to_string());
            }
        }

        // Union hardware privacy lists monotonically (hardware rules always apply).
        for name in &hardware.screen_private_names {
            let trimmed = name.trim();
            if !trimmed.is_empty()
                && !p
                    .screen_private_names
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(trimmed))
            {
                p.screen_private_names.push(trimmed.to_string());
            }
        }
        for proc_name in &hardware.blocked_processes {
            let trimmed = proc_name.trim();
            if !trimmed.is_empty()
                && !p
                    .blocked_processes
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(trimmed))
            {
                p.blocked_processes.push(trimmed.to_string());
            }
        }

        Self {
            version,
            hardware,
            preferences: p,
        }
    }

    pub fn to_capability_set(&self, hw: &RuntimeHardwareState) -> CapabilitySet {
        CapabilitySet::from_policy(&self.preferences, hw)
    }

    /// Canonical map of sensory & action gates broadcast to UI, mobile peers, and Addon v2 clients.
    /// Always includes `"addons_acting_allowed"` per Addon Wire Protocol v2.
    pub fn to_sensory_gates_map(&self) -> BTreeMap<String, bool> {
        let p = &self.preferences;
        let mut gates = BTreeMap::new();
        gates.insert("addons_acting_allowed".to_string(), p.addons_acting_allowed);
        gates.insert("ambient_audio".to_string(), p.ambient_audio_enabled);
        gates.insert("camera".to_string(), p.camera_enabled);
        gates.insert("device_state".to_string(), p.device_state_enabled);
        gates.insert("doll_carrier".to_string(), p.doll_carrier);
        gates.insert("health_sleep".to_string(), p.health_sleep_enabled);
        gates.insert("heart_rate".to_string(), p.heart_rate_enabled);
        gates.insert("her_life".to_string(), p.her_life_enabled);
        gates.insert("her_pc".to_string(), p.her_pc_enabled);
        gates.insert("her_sandbox_enabled".to_string(), p.her_sandbox_enabled);
        gates.insert("her_sandbox_install".to_string(), p.her_sandbox_install_allowed);
        gates.insert("his_pc_control".to_string(), p.his_pc_control_allowed);
        gates.insert("location".to_string(), p.location_enabled);
        gates.insert("mic".to_string(), p.mic_enabled);
        gates.insert("mic_recordings".to_string(), p.mic_recordings_enabled);
        gates.insert("mobile".to_string(), self.hardware.mobile_enabled);
        gates.insert("motion_activity".to_string(), p.motion_activity_enabled);
        gates.insert("phone_messages".to_string(), p.phone_messages_enabled);
        gates.insert("screen".to_string(), p.sees_screen);
        gates.insert("screen_text".to_string(), p.screen_text_enabled);
        gates
    }

    /// JSON projection of `to_sensory_gates_map()` for Addon Wire Protocol v2 (`ready`, `health`,
    /// and `sensory_gates` change events).
    pub fn to_sensory_gates_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        for (k, v) in self.to_sensory_gates_map() {
            map.insert(k, serde_json::Value::Bool(v));
        }
        serde_json::Value::Object(map)
    }

    pub fn is_addon_disabled(&self, addon_id: &str) -> bool {
        self.preferences
            .disabled_addons
            .iter()
            .any(|id| id.eq_ignore_ascii_case(addon_id.trim()))
    }

    pub fn allows_proactive(&self, user_state: &str, hour: u8) -> bool {
        self.preferences.allows_proactive(user_state, hour)
    }

    pub fn allows_reply_voice(&self, input_is_text: bool) -> bool {
        self.preferences.allows_reply_voice(input_is_text)
    }

    pub fn blocks_window(&self, process: &str, title: &str) -> bool {
        self.preferences.blocks_window(process, title)
    }

    pub fn redact_screen_text(&self, text: &str) -> String {
        self.preferences.redact_screen_text(text)
    }

    pub fn redact_window_title(&self, title: &str) -> String {
        self.preferences.redact_window_title(title)
    }
}

struct PolicyAuthorityState {
    version: u64,
    hardware: HardwareMasterPolicy,
    overrides: CharacterPolicyOverrides,
}

/// Single authoritative runtime policy publisher backed by `tokio::sync::watch`.
/// Every subsystem reads `snapshot() -> Arc<EffectivePolicy>` in O(1) or subscribes via `subscribe()`.
pub struct PolicyAuthority {
    state: RwLock<PolicyAuthorityState>,
    tx: watch::Sender<Arc<EffectivePolicy>>,
}

impl Default for PolicyAuthority {
    fn default() -> Self {
        Self::new(
            HardwareMasterPolicy::default(),
            CharacterPolicyOverrides::default(),
        )
    }
}

impl PolicyAuthority {
    pub fn new(hardware: HardwareMasterPolicy, overrides: CharacterPolicyOverrides) -> Self {
        let initial = Arc::new(EffectivePolicy::fold(1, hardware.clone(), &overrides));
        let (tx, _rx) = watch::channel(initial);
        Self {
            state: RwLock::new(PolicyAuthorityState {
                version: 1,
                hardware,
                overrides,
            }),
            tx,
        }
    }

    pub fn from_config(cfg: &WifeConfig, overrides: CharacterPolicyOverrides) -> Self {
        Self::new(HardwareMasterPolicy::from_config(cfg), overrides)
    }

    pub fn snapshot(&self) -> Arc<EffectivePolicy> {
        Arc::clone(&self.tx.borrow())
    }

    pub fn subscribe(&self) -> watch::Receiver<Arc<EffectivePolicy>> {
        self.tx.subscribe()
    }

    pub fn update_hardware(&self, hardware: HardwareMasterPolicy) -> Arc<EffectivePolicy> {
        let mut st = self.state.write();
        st.version = st.version.saturating_add(1);
        st.hardware = hardware;
        let next = Arc::new(EffectivePolicy::fold(
            st.version,
            st.hardware.clone(),
            &st.overrides,
        ));
        self.tx.send_replace(Arc::clone(&next));
        next
    }

    pub fn update_from_config(&self, cfg: &WifeConfig) -> Arc<EffectivePolicy> {
        self.update_hardware(HardwareMasterPolicy::from_config(cfg))
    }

    pub fn update_overrides(&self, overrides: CharacterPolicyOverrides) -> Arc<EffectivePolicy> {
        let mut st = self.state.write();
        st.version = st.version.saturating_add(1);
        st.overrides = overrides;
        let next = Arc::new(EffectivePolicy::fold(
            st.version,
            st.hardware.clone(),
            &st.overrides,
        ));
        self.tx.send_replace(Arc::clone(&next));
        next
    }

    pub fn reload_overrides_from_store(
        &self,
        store: &impl PreferenceStore,
    ) -> Arc<EffectivePolicy> {
        self.update_overrides(CharacterPolicyOverrides::from_store(store))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn row(id: i64, fields: serde_json::Value) -> PreferenceRow {
        PreferenceRow {
            id,
            kind: "preference".into(),
            content: "1".into(),
            her_text: String::new(),
            active: true,
            settings: Some(Settings::parse(fields).unwrap()),
            proposal: None,
            source_ids: vec![],
            settings_state: SettingsState::Ready,
            settings_at: None,
            created_at: id as f64,
            source_event_id: None,
        }
    }

    #[test]
    fn catalog_keys_roundtrip_and_wrong_types_are_rejected() {
        let mut keys = std::collections::HashSet::new();
        for (key, _) in SWITCHES {
            assert!(keys.insert(key));
            let mut policy = PreferencePolicy::default();
            let initial = *switch(&mut policy, key).unwrap();
            let patch = Settings::parse(json!({(*key):!initial})).unwrap();
            patch.apply(&mut policy);
            assert_eq!(*switch(&mut policy, key).unwrap(), !initial);
            assert!(Settings::parse(json!({(*key):1})).is_err());
        }
        for (key, _) in EXTRA {
            assert!(keys.insert(key));
        }
        for bad in [
            json!({"mic_enabled":"false"}),
            json!({"mask_ocr":false}),
            json!({"disabled_addons":[]}),
            json!({"camera_enabled":true,"system":true}),
            json!({"nudge_level":"more"}),
            json!({"wake_hour":24}),
            json!({"dnd_range":[1,99]}),
            json!({"relationship_stage_override":5}),
            json!({"sex_experience_override":-1}),
            json!({"block_processes":[""]}),
            json!({"block_processes":["test"],"unblock_processes":["TEST"]}),
            json!({"asr_language":"other"}),
        ] {
            assert!(Settings::parse(bad).is_err());
        }
        assert!(serde_json::from_str::<Settings>(r#"{"mic_enabled":false,"mic_enabled":true}"#).is_err());
    }

    #[test]
    fn compound_settings_and_null_resets() {
        let first = row(
            1,
            json!({"relationship_stage_override":4,"sex_experience_override":3,
            "doll_carrier":true,"quiet_gaming":true,"nudge_level":"quiet","wake_hour":8,"dnd_range":[23,7],
            "quiet_busy":true,"quiet_video":true,"asr_language":"ja","voice_confirm_before_send":true}),
        );
        let p = PreferencePolicy::from_requirements(std::slice::from_ref(&first));
        assert_eq!((p.relationship_stage_override, p.sex_experience_override), (Some(4), Some(3)));
        assert!(p.doll_carrier && p.voice_confirm_before_send);
        assert_eq!(p.nudge_level, NudgeLevel::Quiet);
        assert_eq!(p.wake_hour, Some(8));
        assert!(p.is_dnd_at(0) && p.is_dnd_at(23) && !p.is_dnd_at(7));
        for mode in ["game", "video", "busy"] {
            assert!(!p.allows_proactive(mode, 10));
        }
        let second = row(
            2,
            json!({"relationship_stage_override":null,"sex_experience_override":null,
            "doll_carrier":false,"quiet_gaming":false,"wake_hour":null,"dnd_range":null}),
        );
        let p = PreferencePolicy::from_requirements(&[second, first]);
        assert_eq!((p.relationship_stage_override, p.sex_experience_override), (None, None));
        assert!(!p.doll_carrier && p.allows_proactive("game", 0) && !p.allows_proactive("video", 12));
        assert_eq!((p.wake_hour, p.dnd_range), (None, None));
    }

    #[test]
    fn test_defaults_are_open_for_inputs() {
        let p = PreferencePolicy::default();
        assert!(p.proactive_enabled);
        assert_eq!(p.nudge_level, NudgeLevel::Normal);
        assert!(!p.quiet_modes.any());
        assert_eq!(p.dnd_range, None);
        assert_eq!(p.wake_hour, None);
        assert!(p.her_life_enabled);
        assert!(p.her_pc_enabled);
        assert!(p.his_pc_control_allowed);
        assert!(!p.her_sandbox_enabled);
        assert!(p.her_sandbox_install_allowed);
        assert!(p.phone_messages_enabled);
        assert!(p.addons_acting_allowed);
        assert!(p.voice_reply_enabled);
        assert!(p.text_input_voice_reply);
        assert!(p.backchannels_enabled);
        assert!(p.reply_subtitles);
        assert!(p.voice_subtitles);
        assert!(!p.voice_confirm_before_send);
        assert!(p.mic_enabled);
        assert_eq!(p.asr_language, "auto");
        assert!(p.system_audio_focus_only);
        assert_eq!(p.away_minutes, 30);
        assert_eq!(p.away_seconds(), 1800.0);
        assert!(p.voiceprint_check);
        assert!(p.sees_screen);
        assert!(p.screen_text_enabled);
        assert!(p.mic_recordings_enabled);
        assert!(!p.window_title_redacted);
        assert!(!p.mask_ocr, "100% local brain defaults mask_ocr to false");
        assert!(p.camera_enabled);
        assert!(p.ambient_audio_enabled);
        assert!(p.heart_rate_enabled);
        assert!(p.rhythm_sense_enabled);
        assert!(p.health_sleep_enabled);
        assert!(p.motion_activity_enabled);
        assert!(p.device_state_enabled);
        assert!(p.location_enabled);
        assert_eq!(p.relationship_stage_override, None);
        assert_eq!(p.sex_experience_override, None);
        assert!(!p.doll_carrier);
    }

    #[test]
    fn screen_mask_never_overrides_explicit_blocks() {
        let mut policy = PreferencePolicy::default();
        assert!(!policy.mask_ocr);
        assert!(!policy.blocks_window("consent.exe", "A"));
        policy.mask_ocr = true;
        assert!(policy.blocks_window("consent.exe", "A"));
        policy.mask_ocr = false;
        assert!(!policy.blocks_window("consent.exe", "A"));
        policy.blocked_processes = vec!["1password".into(), "doc-42".into()];
        assert!(policy.blocks_window("1password.exe", "A"));
        assert!(policy.blocks_window("other.exe", "Doc-42"));
        policy.sees_screen = false;
        assert!(policy.blocks_window("other.exe", "B"));
    }

    #[test]
    fn quiet_busy_does_not_block_idle_pc_state() {
        let q = QuietMask {
            busy: true,
            ..Default::default()
        };
        assert!(q.is_quiet_for("busy"));
        assert!(q.is_quiet_for("work"));
        assert!(!q.is_quiet_for("idle"));
    }

    #[test]
    fn policy_authority_folds_hardware_ceilings_and_broadcasts_sensory_gates() {
        let mut hw = HardwareMasterPolicy::default();
        hw.camera = false;
        hw.addons_acting_allowed = false;
        hw.window_title_redacted = true;
        hw.asr_language = "ja".to_string();
        hw.disabled_addons = vec!["alpha-addon".to_string()];

        let overrides = CharacterPolicyOverrides::from_rows(vec![row(
            1,
            json!({
                "camera_enabled": true,
                "addons_acting_allowed": true,
                "his_pc_control_allowed": false,
                "window_title_redacted": false
            }),
        )]);
        let auth = PolicyAuthority::new(hw.clone(), overrides);
        let rx = auth.subscribe();
        let snap = auth.snapshot();
        assert_eq!(snap.version, 1);
        assert!(!snap.preferences.camera_enabled, "hardware ceiling must win");
        assert!(!snap.preferences.addons_acting_allowed);
        assert!(!snap.preferences.his_pc_control_allowed);
        assert!(snap.preferences.window_title_redacted, "privacy tightening must win");
        assert_eq!(snap.preferences.asr_language, "ja");
        assert!(snap.is_addon_disabled("ALPHA-ADDON"));

        let gates = snap.to_sensory_gates_json();
        assert_eq!(gates["addons_acting_allowed"], false);
        assert_eq!(gates["camera"], false);
        assert_eq!(gates["his_pc_control"], false);

        // Updating hardware bumps version and updates watch subscribers immediately.
        let mut hw2 = hw;
        hw2.addons_acting_allowed = true;
        let next = auth.update_hardware(hw2);
        assert_eq!(next.version, 2);
        assert!(next.preferences.addons_acting_allowed);
        assert_eq!(rx.borrow().version, 2);
        assert_eq!(rx.borrow().to_sensory_gates_json()["addons_acting_allowed"], true);

        let caps = next.to_capability_set(&RuntimeHardwareState {
            game_addon_active: true,
            ..Default::default()
        });
        assert!(caps.is_enabled(crate::core_types::capability::CapabilityId::GameAddon));
        assert!(!caps.is_enabled(crate::core_types::capability::CapabilityId::Camera));
    }

    #[test]
    fn doll_carrier_enforces_hardware_ceiling_and_preference_disable() {
        let mut hw_off = HardwareMasterPolicy::default();
        hw_off.doll_carrier = false;
        let mut hw_on = HardwareMasterPolicy::default();
        hw_on.doll_carrier = true;

        // Default hardware OFF + no overrides => OFF.
        let eff = EffectivePolicy::fold(1, hw_off.clone(), &CharacterPolicyOverrides::default());
        assert!(!eff.preferences.doll_carrier);

        // Hardware OFF + confirmed override ON => OFF (hardware ceiling wins).
        let pref_on = CharacterPolicyOverrides::from_rows(vec![row(1, json!({"doll_carrier": true}))]);
        let eff_ceiling = EffectivePolicy::fold(2, hw_off.clone(), &pref_on);
        assert!(!eff_ceiling.preferences.doll_carrier);

        // Hardware ON + no overrides => ON.
        let eff_hw_on = EffectivePolicy::fold(3, hw_on.clone(), &CharacterPolicyOverrides::default());
        assert!(eff_hw_on.preferences.doll_carrier);

        // Hardware ON + confirmed override OFF => OFF (preference disable respected).
        let pref_off = CharacterPolicyOverrides::from_rows(vec![row(2, json!({"doll_carrier": false}))]);
        let eff_pref_off = EffectivePolicy::fold(4, hw_on.clone(), &pref_off);
        assert!(!eff_pref_off.preferences.doll_carrier);

        // Hardware ON + override OFF then later override ON => ON.
        let pref_re_on = CharacterPolicyOverrides::from_rows(vec![
            row(1, json!({"doll_carrier": false})),
            row(2, json!({"doll_carrier": true})),
        ]);
        let eff_re_on = EffectivePolicy::fold(5, hw_on, &pref_re_on);
        assert!(eff_re_on.preferences.doll_carrier);

        // Hardware OFF + override OFF then later override ON => still OFF.
        let eff_still_off = EffectivePolicy::fold(6, hw_off, &pref_re_on);
        assert!(!eff_still_off.preferences.doll_carrier);
    }

    #[test]
    fn hardware_privacy_lists_fold_monotonically_into_effective_policy() {
        let mut hw = HardwareMasterPolicy::default();
        hw.screen_private_names = vec!["Alice Secret".into(), "BankTag".into()];
        hw.blocked_processes = vec!["keepass.exe".into()];

        // Even if overrides try to unhide/unblock hardware entries, hardware privacy lists win,
        // while character-level additions are preserved.
        let overrides = CharacterPolicyOverrides::from_rows(vec![
            row(
                1,
                json!({
                    "hide_names": ["CharSecret", "banktag"],
                    "block_processes": ["vault.exe"]
                }),
            ),
            row(
                2,
                json!({
                    "unhide_names": ["Alice Secret"],
                    "unblock_processes": ["keepass.exe"]
                }),
            ),
        ]);
        let eff = EffectivePolicy::fold(1, hw, &overrides);
        assert!(eff.blocks_window("keepass.exe", "Main"));
        assert!(eff.blocks_window("vault.exe", "Main"));
        assert_eq!(
            eff.redact_screen_text("Hello Alice Secret and CharSecret"),
            format!("Hello {REDACTED} and {REDACTED}")
        );
        // Case-insensitive dedup on BankTag / banktag.
        let bank_count = eff
            .preferences
            .screen_private_names
            .iter()
            .filter(|s| s.eq_ignore_ascii_case("banktag"))
            .count();
        assert_eq!(bank_count, 1);
    }

    #[test]
    fn her_sandbox_enabled_enforces_hardware_ceiling_and_config_default() {
        // Default HardwareMasterPolicy and EffectivePolicy keep her_sandbox_enabled OFF.
        let default_hw = HardwareMasterPolicy::default();
        assert!(!default_hw.her_sandbox_enabled);
        let default_eff = EffectivePolicy::default();
        assert!(!default_eff.preferences.her_sandbox_enabled);
        assert_eq!(
            default_eff.to_sensory_gates_json()["her_sandbox_enabled"],
            false
        );

        // WifeConfig::load + HardwareMasterPolicy::from_config reads "her_sandbox_enabled" directly (default false).
        let ws = wife_core::TestWorkspace::new("policy_her_sandbox_cfg");
        let mut cfg = WifeConfig::load(&ws.path(), None).unwrap();
        assert!(!HardwareMasterPolicy::from_config(&cfg).her_sandbox_enabled);
        cfg.values
            .insert("her_sandbox_enabled".into(), json!(true));
        assert!(HardwareMasterPolicy::from_config(&cfg).her_sandbox_enabled);

        // Hardware ON enables her_sandbox_enabled when her_life and her_pc are ON.
        let mut hw_on = HardwareMasterPolicy::default();
        hw_on.her_sandbox_enabled = true;
        let eff_on = EffectivePolicy::fold(2, hw_on.clone(), &CharacterPolicyOverrides::default());
        assert!(eff_on.preferences.her_sandbox_enabled);
        assert_eq!(eff_on.to_sensory_gates_json()["her_sandbox_enabled"], true);

        // Character preference disabling her_pc_enabled or her_life_enabled also caps her_sandbox_enabled.
        let pref_no_pc =
            CharacterPolicyOverrides::from_rows(vec![row(1, json!({"her_pc_enabled": false}))]);
        let eff_no_pc = EffectivePolicy::fold(3, hw_on.clone(), &pref_no_pc);
        assert!(!eff_no_pc.preferences.her_sandbox_enabled);

        // Hardware OFF strictly overrides everything (strict hardware ceiling).
        let mut hw_off = hw_on;
        hw_off.her_sandbox_enabled = false;
        let eff_off = EffectivePolicy::fold(4, hw_off, &CharacterPolicyOverrides::default());
        assert!(!eff_off.preferences.her_sandbox_enabled);
    }

    #[test]
    fn away_minutes_nudge_dnd_and_system_audio_focus_only_fold_from_config() {
        let ws = wife_core::TestWorkspace::new("policy_slice_c_defaults");
        let mut cfg = WifeConfig::load(&ws.path(), None).unwrap();
        let hw_default = HardwareMasterPolicy::from_config(&cfg);
        assert!(hw_default.system_audio_focus_only);
        assert_eq!(hw_default.away_minutes, 30);
        assert_eq!(hw_default.nudge_level, NudgeLevel::Normal);
        assert_eq!(hw_default.dnd_range, None);

        // User turns system_audio_focus_only OFF and configures away_minutes/nudge_level/dnd_range.
        cfg.values.insert("system_audio_focus_only".into(), json!(false));
        cfg.values.insert("away_minutes".into(), json!(15));
        cfg.values.insert("nudge_level".into(), json!("quiet"));
        cfg.values.insert("dnd_range".into(), json!([22, 8]));
        let hw = HardwareMasterPolicy::from_config(&cfg);
        let eff = EffectivePolicy::fold(1, hw, &CharacterPolicyOverrides::default());
        assert!(!eff.preferences.system_audio_focus_only);
        assert_eq!(eff.preferences.away_minutes, 15);
        assert_eq!(eff.preferences.away_seconds(), 900.0);
        assert_eq!(eff.preferences.nudge_level, NudgeLevel::Quiet);
        assert_eq!(eff.preferences.dnd_range, Some((22, 8)));

        // Character preference explicitly tightening system_audio_focus_only to true still wins.
        let tighten = CharacterPolicyOverrides::from_rows(vec![row(
            1,
            json!({ "system_audio_focus_only": true }),
        )]);
        let eff_tight = EffectivePolicy::fold(2, eff.hardware, &tighten);
        assert!(eff_tight.preferences.system_audio_focus_only);
    }
}
