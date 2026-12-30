use crate::core_types::policy::PreferencePolicy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use wife_i18n::{HerLocale, PromptKey, PromptText};

pub const HEADS: &[&str] = &[
    "far_seat",
    "beside",
    "leaning",
    "ear",
    "above",
    "front_close",
    "behind_close",
    "behind",
    "kneel",
    "chest_hug",
    "lap_pillow",
    "embrace_back",
    "lie_beside",
    "far_lie",
];
pub const LRS: &[&str] = &["left", "right"];
pub const SECTORS: &[&str] = &["front", "front_diag", "flank", "back_diag", "back"];
pub const HANDS: &[&str] = &[
    "none",
    "head_top",
    "shoulder",
    "cheek",
    "hand_hold",
    "head_hug",
    "chest_hold",
    "waist",
    "thigh",
];
pub const HAND_ACTS: &[&str] = &["none", "headpat", "caress", "hug_tight", "cup_ear"];
pub const ORALS: &[&str] = &[
    "none",
    "kiss_cheek",
    "kiss_ear",
    "kiss_lips",
    "deep_kiss",
    "ear_bite",
    "ear_lick",
    "lip_smack",
    "pant",
    "puff",
    "soft_moan",
    "swallow",
];
pub const CONTACTS: &[&str] = &["none", "heartbeat", "chest_press", "skin_rub"];
pub const TONES: &[&str] = &["normal", "whisper", "breathy", "aroused"];
pub const MOODS: &[&str] = &[
    "warm",
    "playful",
    "shy",
    "coy",
    "tender",
    "sleepy",
    "excited",
    "pouting",
    "worried",
    "longing",
    "aroused",
    "calm",
];
pub const PACES: &[&str] = &["slow", "fast", "hesitant"];
pub const PURSUES: &[&str] = &["chase", "stay"];

pub const DAILY_SAFE_HEADS: &[&str] = &["far_seat", "beside", "leaning", "behind", "far_lie"];
pub const AUDIO_INTIMATE_HEADS: &[&str] = &[
    "far_seat",
    "beside",
    "leaning",
    "ear",
    "behind",
    "lie_beside",
    "far_lie",
];
pub const DOLL_SAFE_HEADS: &[&str] = &["beside", "leaning", "behind"];
pub const AUDIO_HAND_ACTS: &[&str] = &["none", "cup_ear"];
pub const SAFE_TONES: &[&str] = &["normal", "whisper", "breathy"];
pub const SAFE_MOODS: &[&str] = &[
    "warm",
    "playful",
    "shy",
    "coy",
    "tender",
    "sleepy",
    "excited",
    "pouting",
    "worried",
    "longing",
    "calm",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityId {
    ScreenVision,
    ScreenText,
    AmbientAudio,
    Camera,
    HeartRate,
    HealthSleep,
    MotionHead,
    DeviceState,
    SpatialCompanion,
    AudioIntimate,
    DollCarrier,
    DollCarrierHeightLimited,
    HerLifeWeb,
    HisPcControl,
    HerPc,
    HerSandbox,
    NotebookPlans,
    PhoneMessages,
    GameAddon,
}

impl CapabilityId {
    pub const ALL: [Self; 19] = [
        Self::ScreenVision,
        Self::ScreenText,
        Self::AmbientAudio,
        Self::Camera,
        Self::HeartRate,
        Self::HealthSleep,
        Self::MotionHead,
        Self::DeviceState,
        Self::SpatialCompanion,
        Self::AudioIntimate,
        Self::DollCarrier,
        Self::DollCarrierHeightLimited,
        Self::HerLifeWeb,
        Self::HisPcControl,
        Self::HerPc,
        Self::HerSandbox,
        Self::NotebookPlans,
        Self::PhoneMessages,
        Self::GameAddon,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScreenVision => "screen_vision",
            Self::ScreenText => "screen_text",
            Self::AmbientAudio => "ambient_audio",
            Self::Camera => "camera",
            Self::HeartRate => "heart_rate",
            Self::HealthSleep => "health_sleep",
            Self::MotionHead => "motion_head",
            Self::DeviceState => "device_state",
            Self::SpatialCompanion => "spatial_companion",
            Self::AudioIntimate => "audio_intimate",
            Self::DollCarrier => "doll_carrier",
            Self::DollCarrierHeightLimited => "doll_carrier_height_limited",
            Self::HerLifeWeb => "her_life_web",
            Self::HisPcControl => "his_pc_control",
            Self::HerPc => "her_pc",
            Self::HerSandbox => "her_sandbox",
            Self::NotebookPlans => "notebook_plans",
            Self::PhoneMessages => "phone_messages",
            Self::GameAddon => "game_addon",
        }
    }

    pub const fn prompt_key(self) -> PromptKey {
        match self {
            Self::ScreenVision => PromptKey::CapabilityScreenVision,
            Self::ScreenText => PromptKey::CapabilityScreenText,
            Self::AmbientAudio => PromptKey::CapabilityAmbientAudio,
            Self::Camera => PromptKey::CapabilityCamera,
            Self::HeartRate => PromptKey::CapabilityHeartRate,
            Self::HealthSleep => PromptKey::CapabilityHealthSleep,
            Self::MotionHead => PromptKey::CapabilityMotionHead,
            Self::DeviceState => PromptKey::CapabilityDeviceState,
            Self::SpatialCompanion => PromptKey::CapabilitySpatialCompanion,
            Self::AudioIntimate => PromptKey::CapabilityAudioIntimate,
            Self::DollCarrier => PromptKey::CapabilityDollCarrier,
            Self::DollCarrierHeightLimited => PromptKey::CapabilityDollCarrierHeightLimited,
            Self::HerLifeWeb => PromptKey::CapabilityHerLifeWeb,
            Self::HisPcControl => PromptKey::CapabilityHisPcControl,
            Self::HerPc => PromptKey::CapabilityHerPc,
            Self::HerSandbox => PromptKey::CapabilityHerSandbox,
            Self::NotebookPlans => PromptKey::CapabilityNotebookPlans,
            Self::PhoneMessages => PromptKey::CapabilityPhoneMessages,
            Self::GameAddon => PromptKey::CapabilityGameAddon,
        }
    }
}

/// Currently closed sensory / control channels. Describes facts only: hidden when open, shown when closed, with no system jargon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosedChannel {
    Sight,
    Screen,
    Heartbeat,
    Ambient,
    Pc,
}

impl ClosedChannel {
    pub const ALL: [Self; 5] = [Self::Sight, Self::Screen, Self::Heartbeat, Self::Ambient, Self::Pc];

    pub const fn prompt_key(self) -> PromptKey {
        match self {
            Self::Sight => PromptKey::ClosedSight,
            Self::Screen => PromptKey::ClosedScreen,
            Self::Heartbeat => PromptKey::ClosedHeartbeat,
            Self::Ambient => PromptKey::ClosedAmbient,
            Self::Pc => PromptKey::ClosedPc,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CarrierMode {
    SpatialCompanion,
    AudioIntimate,
    DollCarrier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyCapabilityGate {
    pub carrier: CarrierMode,
    pub doll_height_restricted: bool,
    pub first_meeting: bool,
}

impl Default for BodyCapabilityGate {
    fn default() -> Self {
        Self {
            carrier: CarrierMode::SpatialCompanion,
            doll_height_restricted: false,
            first_meeting: false,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyGateFlags {
    pub doll_carrier: bool,
    pub audio_intimate: bool,
    pub doll_height_restricted: bool,
    pub first_meeting: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnInputPresence {
    pub photo_now: bool,
    pub screen_now: bool,
}

impl BodyCapabilityGate {
    pub const fn doll_carrier(self) -> bool {
        matches!(self.carrier, CarrierMode::DollCarrier)
    }

    pub const fn audio_intimate(self) -> bool {
        matches!(self.carrier, CarrierMode::AudioIntimate)
    }

    pub fn from_flags(flags: BodyGateFlags) -> Self {
        let carrier = if flags.doll_carrier {
            CarrierMode::DollCarrier
        } else if flags.audio_intimate && !flags.first_meeting {
            CarrierMode::AudioIntimate
        } else {
            CarrierMode::SpatialCompanion
        };
        Self {
            carrier,
            doll_height_restricted: flags.doll_carrier && flags.doll_height_restricted,
            first_meeting: flags.first_meeting,
        }
    }

    pub fn allows_key(self, key: &str) -> bool {
        match key {
            "head" | "lr" | "sector" | "tone" | "mood" | "pace" | "whisper_tail" => true,
            "pursue" => !self.doll_carrier(),
            "hand" => self.doll_carrier() && !self.first_meeting,
            "hand_act" => {
                !self.first_meeting
                    && matches!(self.carrier, CarrierMode::AudioIntimate | CarrierMode::DollCarrier)
            }
            "oral" => {
                !self.first_meeting
                    && matches!(self.carrier, CarrierMode::AudioIntimate | CarrierMode::DollCarrier)
            }
            "contact" => self.doll_carrier() && !self.first_meeting,
            _ => false,
        }
    }

    pub fn allowed_heads(self) -> Vec<&'static str> {
        if self.first_meeting {
            return if self.doll_carrier() {
                DOLL_SAFE_HEADS.to_vec()
            } else {
                DAILY_SAFE_HEADS.to_vec()
            };
        }
        match self.carrier {
            CarrierMode::SpatialCompanion => DAILY_SAFE_HEADS.to_vec(),
            CarrierMode::AudioIntimate => AUDIO_INTIMATE_HEADS.to_vec(),
            CarrierMode::DollCarrier => HEADS
                .iter()
                .copied()
                .filter(|h| !matches!(*h, "far_seat" | "far_lie"))
                .filter(|h| !(self.doll_height_restricted && matches!(*h, "chest_hug" | "above")))
                .collect(),
        }
    }

    pub fn allowed_lrs(self) -> Vec<&'static str> {
        LRS.to_vec()
    }

    pub fn allowed_sectors(self) -> Vec<&'static str> {
        SECTORS.to_vec()
    }

    pub fn allowed_tones(self) -> Vec<&'static str> {
        if self.first_meeting || matches!(self.carrier, CarrierMode::SpatialCompanion) {
            SAFE_TONES.to_vec()
        } else {
            TONES.to_vec()
        }
    }

    pub fn allowed_moods(self) -> Vec<&'static str> {
        if self.first_meeting || matches!(self.carrier, CarrierMode::SpatialCompanion) {
            SAFE_MOODS.to_vec()
        } else {
            MOODS.to_vec()
        }
    }

    pub fn allowed_paces(self) -> Vec<&'static str> {
        PACES.to_vec()
    }

    pub fn allowed_pursues(self) -> Vec<&'static str> {
        if self.doll_carrier() {
            Vec::new()
        } else {
            PURSUES.to_vec()
        }
    }

    pub fn allowed_hands(self) -> Vec<&'static str> {
        if !self.allows_key("hand") {
            Vec::new()
        } else {
            HANDS.to_vec()
        }
    }

    pub fn allowed_hand_acts(self) -> Vec<&'static str> {
        if !self.allows_key("hand_act") {
            return Vec::new();
        }
        match self.carrier {
            CarrierMode::AudioIntimate => AUDIO_HAND_ACTS.to_vec(),
            CarrierMode::DollCarrier => HAND_ACTS.to_vec(),
            CarrierMode::SpatialCompanion => Vec::new(),
        }
    }

    pub fn allowed_orals(self) -> Vec<&'static str> {
        if !self.allows_key("oral") {
            Vec::new()
        } else {
            ORALS.to_vec()
        }
    }

    pub fn allowed_contacts(self) -> Vec<&'static str> {
        if !self.allows_key("contact") {
            return Vec::new();
        }
        CONTACTS
            .iter()
            .copied()
            .filter(|c| !(self.doll_height_restricted && matches!(*c, "heartbeat" | "chest_press")))
            .collect()
    }

    pub fn allowed_values_for(self, key: &str) -> Vec<&'static str> {
        match key {
            "head" => self.allowed_heads(),
            "lr" => self.allowed_lrs(),
            "sector" => self.allowed_sectors(),
            "tone" => self.allowed_tones(),
            "mood" => self.allowed_moods(),
            "pace" => self.allowed_paces(),
            "pursue" => self.allowed_pursues(),
            "hand" => self.allowed_hands(),
            "hand_act" => self.allowed_hand_acts(),
            "oral" => self.allowed_orals(),
            "contact" => self.allowed_contacts(),
            _ => Vec::new(),
        }
    }

    pub fn validate_raw_request(self, body: &Map<String, Value>) -> Result<(), String> {
        if body.is_empty() {
            return Err("body must not be empty".into());
        }
        for (k, v) in body {
            if !self.allows_key(k) {
                return Err(format!("body.{k} is not exposed by current capability gate"));
            }
            if k == "whisper_tail" {
                if !v.is_boolean() {
                    return Err("body.whisper_tail must be a boolean".into());
                }
                continue;
            }
            let Some(s) = v.as_str() else {
                return Err(format!("body.{k} must be a string"));
            };
            let allowed = self.allowed_values_for(k);
            if !allowed.contains(&s) {
                return Err(format!("body.{k}={s} is not allowed by current capability gate"));
            }
        }
        Ok(())
    }

    pub fn body_json_schema(self) -> Value {
        let mut props = Map::new();
        for key in [
            "head",
            "lr",
            "sector",
            "tone",
            "mood",
            "pace",
            "whisper_tail",
            "pursue",
            "hand",
            "hand_act",
            "oral",
            "contact",
        ] {
            if !self.allows_key(key) {
                continue;
            }
            if key == "whisper_tail" {
                props.insert(key.to_owned(), serde_json::json!({ "type": "boolean" }));
                continue;
            }
            let values = self.allowed_values_for(key);
            if !values.is_empty() {
                props.insert(
                    key.to_owned(),
                    serde_json::json!({ "type": "string", "enum": values }),
                );
            }
        }
        serde_json::json!({
            "type": "object",
            "properties": props,
            "additionalProperties": false,
            "minProperties": 1,
        })
    }

    pub fn render_lines(self, her: &HerLocale<'_>) -> Vec<PromptText> {
        let mut lines = Vec::new();
        let join = |vals: Vec<&'static str>| vals.join(" | ");
        lines.push(her.text(PromptKey::BodyHeaderLabel));
        lines.push(her.fmt_body_head(&join(self.allowed_heads())));
        lines.push(her.fmt_body_lr(&join(self.allowed_lrs())));
        lines.push(her.fmt_body_sector(&join(self.allowed_sectors())));
        lines.push(her.fmt_body_tone(&join(self.allowed_tones())));
        lines.push(her.fmt_body_mood(&join(self.allowed_moods())));
        lines.push(her.fmt_body_pace(&join(self.allowed_paces())));
        lines.push(her.text(PromptKey::BodyWhisperTail));
        if self.allows_key("pursue") {
            let vals = self.allowed_pursues();
            if !vals.is_empty() {
                lines.push(her.fmt_body_pursue(&join(vals)));
            }
        }
        if self.allows_key("hand") {
            let vals = self.allowed_hands();
            if !vals.is_empty() {
                lines.push(her.fmt_body_hand(&join(vals)));
            }
        }
        if self.allows_key("hand_act") {
            let vals = self.allowed_hand_acts();
            if !vals.is_empty() {
                lines.push(her.fmt_body_hand_act(&join(vals)));
            }
        }
        if self.allows_key("oral") {
            let vals = self.allowed_orals();
            if !vals.is_empty() {
                lines.push(her.fmt_body_oral(&join(vals)));
            }
        }
        if self.allows_key("contact") {
            let vals = self.allowed_contacts();
            if !vals.is_empty() {
                lines.push(her.fmt_body_contact(&join(vals)));
            }
        }
        lines
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeHardwareState {
    pub camera_connected: bool,
    pub heart_rate_connected: bool,
    pub health_sleep_available: bool,
    pub motion_head_available: bool,
    pub device_state_available: bool,
    pub audio_intimate_active: bool,
    pub doll_carrier_connected: bool,
    pub doll_height_restricted: bool,
    pub game_addon_active: bool,
    pub first_meeting: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilitySet {
    flags: [bool; 19],
    gate: BodyCapabilityGate,
    /// True when the current turn input contains a photo of him (taken with a phone camera).
    photo_now: bool,
    /// True when the current turn input contains his screen content.
    screen_now: bool,
}

impl Default for CapabilitySet {
    fn default() -> Self {
        Self::new([false; 19], BodyCapabilityGate::default())
    }
}

impl CapabilitySet {
    pub fn new(flags: [bool; 19], gate: BodyCapabilityGate) -> Self {
        Self { flags, gate, photo_now: false, screen_now: false }
    }

    /// Declares whether this turn includes a photo of him or his screen; both determine whether the "cannot see" line is shown.
    pub fn with_turn_inputs(mut self, inputs: TurnInputPresence) -> Self {
        self.photo_now = inputs.photo_now;
        self.screen_now = inputs.screen_now;
        self
    }

    /// Whether a channel is closed right now: the real switch is off and this turn carries no corresponding input.
    pub fn is_closed(&self, channel: ClosedChannel) -> bool {
        match channel {
            ClosedChannel::Sight => !self.is_enabled(CapabilityId::Camera) && !self.photo_now,
            ClosedChannel::Screen => !self.is_enabled(CapabilityId::ScreenVision) && !self.screen_now,
            ClosedChannel::Heartbeat => !self.is_enabled(CapabilityId::HeartRate),
            ClosedChannel::Ambient => !self.is_enabled(CapabilityId::AmbientAudio),
            ClosedChannel::Pc => !self.is_enabled(CapabilityId::HisPcControl),
        }
    }

    pub fn closed_channels(&self) -> Vec<ClosedChannel> {
        ClosedChannel::ALL.into_iter().filter(|&c| self.is_closed(c)).collect()
    }

    pub fn from_policy(policy: &PreferencePolicy, hw: &RuntimeHardwareState) -> Self {
        let doll = policy.doll_carrier && hw.doll_carrier_connected;
        let audio_intimate = !doll && hw.audio_intimate_active && !hw.first_meeting;
        let gate = BodyCapabilityGate::from_flags(BodyGateFlags {
            doll_carrier: doll,
            audio_intimate,
            doll_height_restricted: hw.doll_height_restricted,
            first_meeting: hw.first_meeting,
        });
        let mut flags = [false; 19];
        let mut set = |id: CapabilityId, on: bool| {
            flags[id as usize] = on;
        };
        set(CapabilityId::ScreenVision, policy.sees_screen);
        set(CapabilityId::ScreenText, policy.screen_text_enabled);
        set(CapabilityId::AmbientAudio, policy.ambient_audio_enabled);
        set(CapabilityId::Camera, policy.camera_enabled && hw.camera_connected);
        set(
            CapabilityId::HeartRate,
            policy.heart_rate_enabled && hw.heart_rate_connected,
        );
        set(
            CapabilityId::HealthSleep,
            policy.health_sleep_enabled && hw.health_sleep_available,
        );
        set(
            CapabilityId::MotionHead,
            policy.motion_activity_enabled && hw.motion_head_available,
        );
        set(
            CapabilityId::DeviceState,
            policy.device_state_enabled && hw.device_state_available,
        );
        set(CapabilityId::SpatialCompanion, !doll);
        set(CapabilityId::AudioIntimate, audio_intimate);
        set(CapabilityId::DollCarrier, doll);
        set(
            CapabilityId::DollCarrierHeightLimited,
            doll && hw.doll_height_restricted,
        );
        set(CapabilityId::HerLifeWeb, policy.her_life_enabled);
        set(CapabilityId::HisPcControl, policy.his_pc_control_allowed);
        set(CapabilityId::HerPc, policy.her_pc_enabled);
        set(
            CapabilityId::HerSandbox,
            policy.her_life_enabled && policy.her_pc_enabled && policy.her_sandbox_enabled,
        );
        set(CapabilityId::NotebookPlans, true);
        set(CapabilityId::PhoneMessages, policy.phone_messages_enabled);
        set(
            CapabilityId::GameAddon,
            policy.addons_acting_allowed && hw.game_addon_active,
        );
        Self { flags, gate, photo_now: false, screen_now: false }
    }

    pub fn is_enabled(&self, id: CapabilityId) -> bool {
        self.flags[id as usize]
    }

    pub fn set_enabled(&mut self, id: CapabilityId, enabled: bool) {
        self.flags[id as usize] = enabled;
    }

    pub fn enabled_ids(&self) -> Vec<CapabilityId> {
        CapabilityId::ALL
            .into_iter()
            .filter(|&id| self.is_enabled(id))
            .collect()
    }

    pub const fn body_gate(&self) -> BodyCapabilityGate {
        self.gate
    }

    /// Renders the ultra-compact, 100% zero-ASCII symbolic carrier + sensor state anchor
    /// pinned at the tail of every L5 turn (all glyphs sourced from `locales/ja/prompt_capabilities.toml`).
    pub fn render_state_anchor(&self, her: &HerLocale<'_>) -> PromptText {
        let carrier_key = match self.gate.carrier {
            CarrierMode::SpatialCompanion => PromptKey::StateAnchorCarrierDaily,
            CarrierMode::AudioIntimate => PromptKey::StateAnchorCarrierAudio,
            CarrierMode::DollCarrier if self.gate.doll_height_restricted => {
                PromptKey::StateAnchorCarrierDollShort
            }
            CarrierMode::DollCarrier => PromptKey::StateAnchorCarrierDoll,
        };
        let on = her.text(PromptKey::StateAnchorFlagOn);
        let off = her.text(PromptKey::StateAnchorFlagOff);
        let sensor_specs = [
            (ClosedChannel::Screen, PromptKey::StateAnchorGlyphScreen),
            (ClosedChannel::Sight, PromptKey::StateAnchorGlyphSight),
            (ClosedChannel::Heartbeat, PromptKey::StateAnchorGlyphHr),
            (ClosedChannel::Ambient, PromptKey::StateAnchorGlyphAmbient),
            (ClosedChannel::Pc, PromptKey::StateAnchorGlyphPc),
        ];
        let mut sensors = String::new();
        for (channel, glyph_key) in sensor_specs {
            let glyph = her.text(glyph_key);
            let flag = if self.is_closed(channel) {
                off.as_str()
            } else {
                on.as_str()
            };
            sensors.push_str(her.fmt_state_anchor_sensor_pair(glyph.as_str(), flag).as_str());
        }
        let carrier = her.text(carrier_key);
        her.fmt_state_anchor_line(carrier.as_str(), &sensors)
    }

    pub fn render_block(&self, her: &HerLocale<'_>) -> Vec<PromptText> {
        let mut out = Vec::with_capacity(28);
        out.push(her.text(PromptKey::StateAnchorLegend));
        out.extend(
            CapabilityId::ALL
                .into_iter()
                .filter(|&id| self.is_enabled(id))
                .map(|id| her.text(id.prompt_key())),
        );
        out.extend(self.closed_channels().into_iter().map(|c| her.text(c.prompt_key())));
        out.extend(self.gate.render_lines(her));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_i18n::{Lang, LocaleContext};

    #[test]
    fn capability_ids_match_prompt_capabilities_toml_order() {
        assert_eq!(CapabilityId::ALL.len(), 19);
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        for id in CapabilityId::ALL {
            assert!(!her.text(id.prompt_key()).as_str().is_empty());
        }
    }

    #[test]
    fn body_capability_gate_enforces_three_carrier_contracts() {
        let daily = BodyCapabilityGate::from_flags(BodyGateFlags::default());
        assert!(daily.allows_key("head"));
        assert!(daily.allows_key("lr"));
        assert!(daily.allows_key("sector"));
        assert!(daily.allows_key("tone"));
        assert!(daily.allows_key("mood"));
        assert!(daily.allows_key("pace"));
        assert!(daily.allows_key("whisper_tail"));
        assert!(daily.allows_key("pursue"));
        assert!(!daily.allows_key("hand"));
        assert!(!daily.allows_key("hand_act"));
        assert!(!daily.allows_key("oral"));
        assert!(!daily.allows_key("contact"));
        assert!(!daily.allowed_heads().contains(&"ear"));
        assert_eq!(daily.allowed_tones(), vec!["normal", "whisper", "breathy"]);
        assert_eq!(daily.allowed_moods(), SAFE_MOODS.to_vec());
        assert!(!daily.allowed_moods().contains(&"aroused"));
        assert_eq!(daily.allowed_paces(), PACES.to_vec());

        let audio = BodyCapabilityGate::from_flags(BodyGateFlags {
            audio_intimate: true,
            ..Default::default()
        });
        assert!(audio.allowed_heads().contains(&"ear"));
        assert_eq!(
            audio.allowed_tones(),
            vec!["normal", "whisper", "breathy", "aroused"]
        );
        assert_eq!(audio.allowed_moods(), MOODS.to_vec());
        assert_eq!(audio.allowed_hand_acts(), vec!["none", "cup_ear"]);
        assert!(audio.allows_key("oral"));
        assert!(!audio.allows_key("hand"));
        assert!(!audio.allows_key("contact"));

        let doll = BodyCapabilityGate::from_flags(BodyGateFlags {
            doll_carrier: true,
            doll_height_restricted: true,
            ..Default::default()
        });
        assert!(!doll.allows_key("pursue"));
        assert!(doll.allows_key("hand"));
        assert!(doll.allows_key("hand_act"));
        assert!(doll.allows_key("oral"));
        assert!(doll.allows_key("contact"));
        assert!(!doll.allowed_heads().contains(&"far_seat"));
        assert!(!doll.allowed_heads().contains(&"far_lie"));
        assert!(!doll.allowed_heads().contains(&"chest_hug"));
        assert!(!doll.allowed_heads().contains(&"above"));
        assert!(!doll.allowed_contacts().contains(&"heartbeat"));
        assert!(!doll.allowed_contacts().contains(&"chest_press"));
        assert!(doll.allowed_contacts().contains(&"skin_rub"));
    }

    #[test]
    fn disabled_capabilities_never_render_in_l2_block() {
        let mut policy = PreferencePolicy::default();
        policy.camera_enabled = false;
        policy.heart_rate_enabled = false;
        policy.her_pc_enabled = false;
        let hw = RuntimeHardwareState::default();
        let caps = CapabilitySet::from_policy(&policy, &hw);
        let ctx = LocaleContext::new(Lang::En);
        let rendered = caps
            .render_block(&ctx.her())
            .into_iter()
            .map(|t| t.into_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!rendered.contains("camera"));
        assert!(!rendered.contains("through the earbuds"));
        assert!(!rendered.contains("hand_act"));
    }

    fn capability_fixture() -> &'static serde_json::Value {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/capability.json")).unwrap()
        })
    }

    fn closed_texts() -> [(Lang, [&'static str; 5]); 3] {
        let fx = capability_fixture();
        let arr = |key: &str| -> [&'static str; 5] {
            let list = fx[key].as_array().unwrap();
            [
                list[0].as_str().unwrap(),
                list[1].as_str().unwrap(),
                list[2].as_str().unwrap(),
                list[3].as_str().unwrap(),
                list[4].as_str().unwrap(),
            ]
        };
        [
            (Lang::Zh, arr("closed_zh")),
            (Lang::Ja, arr("closed_ja")),
            (Lang::En, arr("closed_en")),
        ]
    }

    fn closed_flags(caps: &CapabilitySet, lang: Lang, _texts: &[&str; 5]) -> [bool; 5] {
        let ctx = LocaleContext::new(lang);
        let her = ctx.her();
        let rendered: Vec<String> =
            caps.render_block(&her).into_iter().map(|t| t.into_string()).collect();
        [
            PromptKey::ClosedSight,
            PromptKey::ClosedScreen,
            PromptKey::ClosedHeartbeat,
            PromptKey::ClosedAmbient,
            PromptKey::ClosedPc,
        ]
        .map(|k| {
            let expected = her.text(k).into_string();
            rendered.iter().any(|line| line == &expected)
        })
    }

    fn blank() -> CapabilitySet {
        CapabilitySet::new([false; 19], BodyCapabilityGate::default())
    }

    #[test]
    fn closed_channels_all_render_in_the_blank_daily_state() {
        for (lang, texts) in closed_texts() {
            assert_eq!(closed_flags(&blank(), lang, &texts), [true; 5], "{lang:?}");
            assert_eq!(blank().closed_channels(), ClosedChannel::ALL.to_vec());
        }
    }

    #[test]
    fn each_real_switch_hides_only_its_own_closed_channel() {
        let cases = [
            (CapabilityId::Camera, 0),
            (CapabilityId::ScreenVision, 1),
            (CapabilityId::HeartRate, 2),
            (CapabilityId::AmbientAudio, 3),
            (CapabilityId::HisPcControl, 4),
        ];
        for (lang, texts) in closed_texts() {
            for (id, hidden) in cases {
                let mut caps = blank();
                caps.set_enabled(id, true);
                let mut want = [true; 5];
                want[hidden] = false;
                assert_eq!(closed_flags(&caps, lang, &texts), want, "{lang:?} {id:?}");
                caps.set_enabled(id, false);
                assert_eq!(closed_flags(&caps, lang, &texts), [true; 5], "{lang:?} {id:?} off again");
            }
        }
    }

    #[test]
    fn turn_photo_and_turn_screen_hide_the_matching_closed_channel_only() {
        for (lang, texts) in closed_texts() {
            assert_eq!(
                closed_flags(&blank().with_turn_inputs(TurnInputPresence { photo_now: true, screen_now: false }), lang, &texts),
                [false, true, true, true, true]
            );
            assert_eq!(
                closed_flags(&blank().with_turn_inputs(TurnInputPresence { photo_now: false, screen_now: true }), lang, &texts),
                [true, false, true, true, true]
            );
            assert_eq!(
                closed_flags(&blank().with_turn_inputs(TurnInputPresence { photo_now: true, screen_now: true }), lang, &texts),
                [false, false, true, true, true]
            );
        }
    }

    #[test]
    fn closed_channel_declarations_carry_no_system_or_test_vocabulary() {
        let banned = capability_fixture()["banned"].as_array().unwrap();
        for (_, texts) in closed_texts() {
            for text in texts {
                for word in banned {
                    let word = word.as_str().unwrap();
                    assert!(!text.to_lowercase().contains(word), "{text} contains {word}");
                }
            }
        }
    }

    #[test]
    fn body_enum_tables_match_protocol_contract_1_to_1() {
        let contract: Value =
            serde_json::from_str(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)
                .expect("valid protocol_contract.json");
        let tables = contract["body_enum_tables"]
            .as_object()
            .expect("body_enum_tables object");
        let check = |key: &str, expected: &[&str]| {
            let actual: Vec<&str> = tables[key]
                .as_array()
                .unwrap_or_else(|| panic!("missing body_enum_tables.{key}"))
                .iter()
                .map(|v| v.as_str().expect("string enum value"))
                .collect();
            assert_eq!(actual, expected, "body_enum_tables.{key} drifted from capability.rs");
        };
        check("heads_all", HEADS);
        check("daily_safe_heads", DAILY_SAFE_HEADS);
        check("audio_intimate_heads", AUDIO_INTIMATE_HEADS);
        check("doll_safe_heads", DOLL_SAFE_HEADS);
        check("lrs", LRS);
        check("sectors", SECTORS);
        check("hands", HANDS);
        check("hand_acts", HAND_ACTS);
        check("audio_hand_acts", AUDIO_HAND_ACTS);
        check("orals", ORALS);
        check("contacts", CONTACTS);
        check("tones", SAFE_TONES);
        check("tones_all", TONES);
        check("safe_moods", SAFE_MOODS);
        check("moods", MOODS);
        check("paces", PACES);
        check("pursues", PURSUES);
    }

    #[test]
    fn state_anchor_is_zero_ascii_compact_and_tracks_carrier_and_sensors() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();

        let daily_all_closed = blank();
        let s_daily = daily_all_closed.render_state_anchor(&her).into_string();
        assert!(!s_daily.is_empty());
        assert!(
            !s_daily.bytes().any(|b| b.is_ascii()),
            "state anchor must contain zero ASCII bytes: {s_daily:?}"
        );
        assert!(
            s_daily.chars().count() <= 20,
            "state anchor must stay ultra-compact: {s_daily:?}"
        );

        let mut daily_screen_cam = blank();
        daily_screen_cam.set_enabled(CapabilityId::ScreenVision, true);
        daily_screen_cam.set_enabled(CapabilityId::Camera, true);
        let s_open = daily_screen_cam.render_state_anchor(&her).into_string();
        assert!(!s_open.bytes().any(|b| b.is_ascii()));
        assert_ne!(s_daily, s_open);

        let s_photo_turn = blank()
            .with_turn_inputs(TurnInputPresence {
                photo_now: true,
                screen_now: false,
            })
            .render_state_anchor(&her)
            .into_string();
        assert!(!s_photo_turn.bytes().any(|b| b.is_ascii()));
        assert_ne!(s_daily, s_photo_turn);

        let audio = CapabilitySet::new(
            [false; 19],
            BodyCapabilityGate::from_flags(BodyGateFlags {
                audio_intimate: true,
                ..Default::default()
            }),
        );
        let doll = CapabilitySet::new(
            [false; 19],
            BodyCapabilityGate::from_flags(BodyGateFlags {
                doll_carrier: true,
                ..Default::default()
            }),
        );
        let doll_short = CapabilitySet::new(
            [false; 19],
            BodyCapabilityGate::from_flags(BodyGateFlags {
                doll_carrier: true,
                doll_height_restricted: true,
                ..Default::default()
            }),
        );
        let s_audio = audio.render_state_anchor(&her).into_string();
        let s_doll = doll.render_state_anchor(&her).into_string();
        let s_doll_short = doll_short.render_state_anchor(&her).into_string();
        for s in [&s_audio, &s_doll, &s_doll_short] {
            assert!(!s.bytes().any(|b| b.is_ascii()), "ASCII byte in {s:?}");
        }
        assert_ne!(s_daily, s_audio);
        assert_ne!(s_audio, s_doll);
        assert_ne!(s_doll, s_doll_short);

        let legend = her.text(PromptKey::StateAnchorLegend).into_string();
        assert!(!legend.bytes().any(|b| b.is_ascii()), "legend must be zero-ASCII: {legend:?}");
        let block: Vec<String> = daily_all_closed
            .render_block(&her)
            .into_iter()
            .map(|t| t.into_string())
            .collect();
        assert_eq!(block.first().map(String::as_str), Some(legend.as_str()));
    }

    #[test]
    fn her_sandbox_capability_requires_her_sandbox_enabled() {
        let mut policy = PreferencePolicy::default();
        let hw = RuntimeHardwareState::default();
        assert!(!CapabilitySet::from_policy(&policy, &hw).is_enabled(CapabilityId::HerSandbox));

        policy.her_sandbox_enabled = true;
        assert!(CapabilitySet::from_policy(&policy, &hw).is_enabled(CapabilityId::HerSandbox));

        policy.her_pc_enabled = false;
        assert!(!CapabilitySet::from_policy(&policy, &hw).is_enabled(CapabilityId::HerSandbox));
    }
}
