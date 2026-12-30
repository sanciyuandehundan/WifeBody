//! Headless unidirectional view-state projection and intent controller for the Wife desktop UI.
//!
//! Strictly ZERO `Arc<Database>`, ZERO direct `WifeConfig::save()` writes, ZERO local
//! `PreferencePolicy` compilation, ZERO `db_dirty` polling, and ZERO imperative `UiCallbacks`.
//! All mutations emit typed `RuntimeCommand`s over `RuntimeCommandSender` into `LifecycleActor`;
//! all state updates flow back in through `watch::Receiver<Arc<UiProjection>>`,
//! `watch::Receiver<Arc<DesktopProjection>>`, and `OutputBus`.

use crate::commands::{
    CreateCharacterCommand, DesktopProjection, RuntimeCommand, RuntimeCommandSender,
    SaveCharacterProfileCommand, UiRuntimeChannels,
};
use crate::onboarding_modal::{FirstLaunchModalState, FirstLaunchStep, ModelCatalogUiState};
use crate::spotlight::{DesktopMessage, GlassAppearanceSettings, SpotlightAction, SpotlightState};
use crate::theme::ThemePreference;
use crate::tray::{TrayCommand, TrayMenuModel};
use anyhow::{bail, Result};
use chrono::{DateTime, Local};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use wife_core::autostart::{is_enabled_with, AutoStartBackend, Win32RunRegistry};
use wife_core::character::{load_character, Character};
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent};
use wife_core::projection::UiProjection;
use wife_i18n::{his, ErrKey, UiKey};
use wife_mind::emotions::Leanings;
use wife_mind::policy::{NudgeLevel, PreferencePolicy, PreferenceRow};
use wife_mind::threads::ThreadRecord;
use wife_services::models::gpu_mem::LiveGpuProcessSnapshot;
use wife_services::drivers::wasapi_endpoint::{
    enumerate_endpoints, same_bluetooth_headset, unique_output, AudioEndpointInfo,
    EndpointDirection,
};
use wife_services::drivers::wasapi_in::{enumerate_wasapi_input_devices, AudioInputDevice};
use wife_services::mind_loop::characters::{
    scan_characters, scan_voice_samples, CharacterSummary, VoiceEmotionAsset,
};
use wife_services::models::catalog::BrainShelfItem;
use wife_services::models::speaker_campplus::VoiceprintCondition;
use wife_services::models::NativeAsrPaths;
use wife_services::outputs::addons::process_mgr::{desktop_addons, AddonManifest};
use wife_services::outputs::tools::her_pc::{HerPcActionRecord, HerPcStatus};

/// Target number of natural utterances for automatic voiceprint enrollment during cold start.
pub const AUTO_VOICEPRINT_TARGET_UTTERANCES: usize = 3;

/// One-click natural-language preset chips for user requirements.
pub const REQUIREMENT_PRESETS: &[(UiKey, UiKey)] = &[
    (UiKey::PolicyPresetDndLabel, UiKey::PolicyPresetDndText),
    (UiKey::PolicyPresetMuteTypingLabel, UiKey::PolicyPresetMuteTypingText),
    (UiKey::PolicyPresetHidePrivateLabel, UiKey::PolicyPresetHidePrivateText),
    (UiKey::PolicyPresetGamingLabel, UiKey::PolicyPresetGamingText),
    (UiKey::PolicyPresetVoiceConfirmLabel, UiKey::PolicyPresetVoiceConfirmText),
    (UiKey::PolicyPresetPcCtrlLabel, UiKey::PolicyPresetPcCtrlText),
];

/// Active view shown in the on-demand borderless transparent calm modal window.
/// `Closed` means true Zero-UI: ONLY the floating circular avatar capsule exists on desktop.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ModalMode {
    #[default]
    Closed,
    Settings {
        tab: String,
    },
    FirstLaunch,
    MindInspector,
    HerPc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainTab {
    Companionship,
    WhoIsShe,
    Memories,
    Settings,
}

impl MainTab {
    pub fn label(self) -> String {
        let his = his();
        his.text(match self {
            Self::Companionship => UiKey::MainCompanion,
            Self::WhoIsShe => UiKey::MainWhoIsShe,
            Self::Memories => UiKey::MainMemories,
            Self::Settings => UiKey::MainSettings,
        })
        .into_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhoIsSheSubTab {
    Profile,
    Voice,
}

impl WhoIsSheSubTab {
    pub fn label(self) -> String {
        let his = his();
        his.text(match self {
            Self::Profile => UiKey::MainHerProfile,
            Self::Voice => UiKey::MainHerVoice,
        })
        .into_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySubTab {
    Dialogue,
    Mood,
    Remembered,
    Requirements,
}

impl MemorySubTab {
    pub fn label(self) -> String {
        let his = his();
        his.text(match self {
            Self::Dialogue => UiKey::MainDialogue,
            Self::Mood => UiKey::MainMood,
            Self::Remembered => UiKey::MainRemembered,
            Self::Requirements => UiKey::MainRequirements,
        })
        .into_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HumanThoughtEntry {
    pub id: i64,
    pub time_label: String,
    pub trigger_label: String,
    pub spoke_label: String,
    pub inner_thought: String,
    pub interpretation: String,
    pub reply_summary: String,
    pub next_seed: String,
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsaidEntry {
    pub id: i64,
    pub time_label: String,
    pub reason_label: String,
    pub text: String,
    pub about: String,
}

/// Cold-start onboarding state for mandatory first-meet greeting and early automatic voiceprint capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdStartOnboardingState {
    pub is_first_meet: bool,
    pub first_meet_greet_triggered: bool,
    pub auto_voiceprint_target: usize,
    pub auto_voiceprint_collected: usize,
    pub(crate) counted_utterances: Vec<i64>,
    pub dismissed: bool,
}

impl Default for ColdStartOnboardingState {
    fn default() -> Self {
        Self {
            is_first_meet: true,
            first_meet_greet_triggered: false,
            auto_voiceprint_target: AUTO_VOICEPRINT_TARGET_UTTERANCES,
            auto_voiceprint_collected: 0,
            counted_utterances: Vec::new(),
            dismissed: false,
        }
    }
}

impl ColdStartOnboardingState {
    /// A persisted notification and final ASR partial may come from the same recording; track only the onboarding utterances.
    pub(crate) fn count_once(&mut self, utterance: Option<i64>) -> bool {
        if self.voiceprint_ready() {
            return false;
        }
        if let Some(id) = utterance {
            if self.counted_utterances.contains(&id) {
                return false;
            }
            if self.counted_utterances.len() >= self.auto_voiceprint_target {
                self.counted_utterances.remove(0);
            }
            self.counted_utterances.push(id);
        }
        true
    }

    pub fn voiceprint_ready(&self) -> bool {
        self.auto_voiceprint_collected >= self.auto_voiceprint_target
    }

    pub fn should_show_card(&self) -> bool {
        !self.dismissed
            && ((self.is_first_meet && !self.first_meet_greet_triggered) || !self.voiceprint_ready())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DialogueItem {
    pub id: i64,
    pub at: f64,
    pub time_label: String,
    pub is_user: bool,
    pub speaker: String,
    pub text: String,
    pub media_type: String,
    pub media_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryItem {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub updated_at: f64,
    pub source_channel: String,
    pub media_type: String,
    pub media_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HerPcPreviewState {
    pub open: bool,
    pub focus: bool,
    pub polling: bool,
    pub allowed: bool,
    pub running: bool,
    pub doing: String,
    pub last_title: String,
    pub last_url: String,
    pub sandbox_status: String,
    pub recent_actions: Vec<HerPcActionRecord>,
    pub latest_screenshot_path: Option<PathBuf>,
    pub latest_screenshot_rgba: Option<(usize, usize, Vec<u8>)>,
    pub screenshot_caption: String,
    pub screenshot_version: u64,
}

impl HerPcPreviewState {
    pub fn apply_status(&mut self, status: &HerPcStatus) {
        self.allowed = status.allowed;
        self.running = status.running;
        self.last_title = status.last_title.clone();
        self.last_url = status.last_url.clone();
        self.recent_actions = status.recent_actions.clone();
    }

    pub fn update_frame(&mut self,status:&HerPcStatus,frame:Option<String>){
        use base64::Engine;
        self.apply_status(status);
        if let Some(img)=frame.and_then(|v|base64::engine::general_purpose::STANDARD.decode(v).ok()).and_then(|data|image::load_from_memory(&data).ok()){
            self.set_screenshot_rgba(img.width() as usize,img.height() as usize,img.into_rgba8().into_raw(),his().text(UiKey::MainHerPcLiveFrame).into_string());
        } else {self.latest_screenshot_rgba=None;}
    }

    pub fn set_screenshot_rgba(
        &mut self,
        width: usize,
        height: usize,
        rgba: Vec<u8>,
        caption: impl Into<String>,
    ) {
        if width > 0 && height > 0 && rgba.len() == width.saturating_mul(height).saturating_mul(4) {
            self.latest_screenshot_rgba = Some((width, height, rgba));
            self.screenshot_caption = caption.into();
            self.screenshot_version = self.screenshot_version.wrapping_add(1);
        }
    }

    pub fn set_screenshot_path(&mut self, path: Option<PathBuf>, caption: impl Into<String>) {
        self.latest_screenshot_path = path;
        self.screenshot_caption = caption.into();
        self.screenshot_version = self.screenshot_version.wrapping_add(1);
    }

    pub fn status_summary(&self) -> String {
        let his = his();
        if !self.allowed {
            return his.text(UiKey::MainHerPcDisabled).into_string();
        }
        if self.running {
            let blank = his.text(UiKey::MainHerPcBlank);
            let title = if self.last_title.trim().is_empty() {
                blank.as_str()
            } else {
                self.last_title.trim()
            };
            return his.fmt_main_her_pc_watching(title).into_string();
        }
        if !self.doing.trim().is_empty() {
            let doing = self.doing.trim();
            if doing.to_ascii_lowercase().contains("world") {
                return his.fmt_main_her_pc_doing_world(doing).into_string();
            }
            return his.fmt_main_her_pc_doing_now(doing).into_string();
        }
        if self.latest_screenshot_rgba.is_some()
            || self.latest_screenshot_path.is_some()
            || !self.last_title.trim().is_empty()
        {
            let prev = his.text(UiKey::MainHerPcPrevFrame);
            let title = if self.last_title.trim().is_empty() {
                prev.as_str()
            } else {
                self.last_title.trim()
            };
            return his.fmt_main_her_pc_was_watching(title).into_string();
        }
        his.text(UiKey::MainHerPcIdle).into_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicySummaryItem {
    pub category: String,
    pub text: String,
    pub is_custom: bool,
}

/// Human-readable projection of `PreferencePolicy` in `his_lang`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PolicySummary {
    pub headline: String,
    pub items: Vec<PolicySummaryItem>,
}

impl PolicySummary {
    pub fn from_policy(p: &PreferencePolicy) -> Self {
        let his = his();
        let mut items = Vec::new();

        // 1. Presence & quiet hours
        let dnd_desc = match p.dnd_range {
            Some((s, e)) => {
                let range = format!("{:02}:00-{:02}:00", s % 24, e % 24);
                his.fmt_policy_dnd_range(&range).into_string()
            }
            None => his.text(UiKey::PolicyDndNone).into_string(),
        };
        let mut quiet_parts = Vec::new();
        if !p.proactive_enabled || p.quiet_modes.always {
            quiet_parts.push(his.text(UiKey::PolicyQuietAlways).into_string());
        } else {
            if p.quiet_modes.gaming {
                quiet_parts.push(his.text(UiKey::PolicyQuietGaming).into_string());
            }
            if p.quiet_modes.watching_video {
                quiet_parts.push(his.text(UiKey::PolicyQuietVideo).into_string());
            }
            if p.quiet_modes.busy {
                quiet_parts.push(his.text(UiKey::PolicyQuietBusy).into_string());
            }
        }
        let nudge_desc = his
            .text(match p.nudge_level {
                NudgeLevel::Quiet => UiKey::PolicyNudgeQuiet,
                NudgeLevel::Normal => UiKey::PolicyNudgeNormal,
                NudgeLevel::Frequent => UiKey::PolicyNudgeFrequent,
            })
            .into_string();
        let separator = his.text(UiKey::GlyphSeparator).into_string();
        let proactive_text = if quiet_parts.is_empty() {
            format!("{nudge_desc}{separator}{dnd_desc}")
        } else {
            format!("{}{separator}{dnd_desc}", quiet_parts.join(", "))
        };
        let proactive_custom = !p.proactive_enabled
            || p.quiet_modes.any()
            || p.dnd_range.is_some()
            || p.nudge_level != NudgeLevel::Normal;
        items.push(PolicySummaryItem {
            category: his.text(UiKey::PolicyCatProactive).into_string(),
            text: proactive_text,
            is_custom: proactive_custom,
        });

        // 2. Voice & chat
        let mut voice_parts = Vec::new();
        if !p.voice_reply_enabled {
            voice_parts.push(his.text(UiKey::PolicyVoiceTextOnly).into_string());
        } else if !p.text_input_voice_reply {
            voice_parts.push(his.text(UiKey::PolicyVoiceNoOnText).into_string());
        } else {
            voice_parts.push(his.text(UiKey::PolicyVoiceBoth).into_string());
        }
        if !p.mic_enabled {
            voice_parts.push(his.text(UiKey::PolicyVoiceMicOff).into_string());
        }
        if p.voice_confirm_before_send {
            voice_parts.push(his.text(UiKey::PolicyVoiceConfirm).into_string());
        }
        if p.voiceprint_check {
            voice_parts.push(his.text(UiKey::PolicyVoiceVpOnly).into_string());
        }
        if !p.backchannels_enabled {
            voice_parts.push(his.text(UiKey::PolicyVoiceNoBc).into_string());
        }
        if !p.reply_subtitles || !p.voice_subtitles {
            voice_parts.push(his.text(UiKey::PolicyVoicePartialSub).into_string());
        }
        let voice_custom = !p.voice_reply_enabled
            || !p.text_input_voice_reply
            || !p.mic_enabled
            || p.voice_confirm_before_send
            || !p.voiceprint_check
            || !p.backchannels_enabled
            || !p.reply_subtitles
            || !p.voice_subtitles;
        items.push(PolicySummaryItem {
            category: his.text(UiKey::PolicyCatVoice).into_string(),
            text: voice_parts.join(&separator),
            is_custom: voice_custom,
        });

        // 3. Screen & privacy
        let mut privacy_owned: Vec<String> = Vec::new();
        if !p.sees_screen {
            privacy_owned.push(his.text(UiKey::PolicyScreenOff).into_string());
        } else if !p.screen_text_enabled {
            privacy_owned.push(his.text(UiKey::PolicyScreenNoText).into_string());
        } else {
            privacy_owned.push(his.text(UiKey::PolicyScreenOn).into_string());
        }
        if !p.blocked_processes.is_empty() {
            privacy_owned.push(his.fmt_policy_blocked_apps(&p.blocked_processes.join(", ")).into_string());
        }
        if !p.screen_private_names.is_empty() {
            privacy_owned.push(his.fmt_policy_masked_words(&p.screen_private_names.join(", ")).into_string());
        }
        if p.window_title_redacted {
            privacy_owned.push(his.text(UiKey::PolicyHideTitles).into_string());
        }
        privacy_owned.push(his.text(UiKey::PolicyLocalOn).into_string());
        if p.mic_recordings_enabled {
            privacy_owned.push(his.text(UiKey::PolicyMicRecOn).into_string());
        }
        if !p.location_enabled {
            privacy_owned.push(his.text(UiKey::PolicyLocOff).into_string());
        }
        let privacy_custom = !p.sees_screen
            || !p.screen_text_enabled
            || !p.blocked_processes.is_empty()
            || !p.screen_private_names.is_empty()
            || p.window_title_redacted
            || !p.mic_recordings_enabled
            || !p.location_enabled;
        items.push(PolicySummaryItem {
            category: his.text(UiKey::PolicyCatPrivacy).into_string(),
            text: privacy_owned.join(&separator),
            is_custom: privacy_custom,
        });

        // 4. Permissions & phone
        let mut perm_parts = Vec::new();
        perm_parts.push(
            his.text(if p.his_pc_control_allowed {
                UiKey::PolicyPcCtrlOn
            } else {
                UiKey::PolicyPcCtrlOff
            })
            .into_string(),
        );
        perm_parts.push(
            his.text(if p.phone_messages_enabled {
                UiKey::PolicyPhoneMsgOn
            } else {
                UiKey::PolicyPhoneMsgOff
            })
            .into_string(),
        );
        if !p.her_life_enabled {
            perm_parts.push(his.text(UiKey::PolicyHerLifeOff).into_string());
        }
        if !p.her_pc_enabled {
            perm_parts.push(his.text(UiKey::PolicyHerPcOff).into_string());
        }
        if p.her_sandbox_install_allowed {
            perm_parts.push(his.text(UiKey::PolicySandboxInstOn).into_string());
        }
        if !p.addons_acting_allowed {
            perm_parts.push(his.text(UiKey::PolicyAddonsOff).into_string());
        }
        let perm_custom = !p.his_pc_control_allowed
            || !p.phone_messages_enabled
            || !p.her_life_enabled
            || !p.her_pc_enabled
            || !p.her_sandbox_install_allowed
            || !p.addons_acting_allowed;
        items.push(PolicySummaryItem {
            category: his.text(UiKey::PolicyCatPerms).into_string(),
            text: perm_parts.join(&separator),
            is_custom: perm_custom,
        });

        let custom_count = items.iter().filter(|i| i.is_custom).count();
        let headline = if custom_count == 0 {
            his.text(UiKey::PolicyHeadlineEmpty).into_string()
        } else {
            his.fmt_policy_headline_count(custom_count as u32).into_string()
        };

        Self { headline, items }
    }
}

/// Device settings and auto-discovered capabilities shown on the Settings tab.
#[derive(Debug, Clone)]
pub struct DeviceSettings {
    pub brains: Vec<BrainShelfItem>,
    pub world: Option<(String, String)>,
    pub igpu_snapshot: LiveGpuProcessSnapshot,
    pub gpu_status: BTreeMap<String, bool>,
    // Audio output
    pub output_devices: Vec<AudioEndpointInfo>,
    pub selected_output_device: String,
    pub tts_output_volume_percent: u8,
    pub bluetooth_always_listen: bool,
    pub bluetooth_hfp_warning: bool,
    // Microphone input
    pub input_devices: Vec<AudioInputDevice>,
    pub selected_input_device: String,
    // Autostart and wake-on-launch
    pub auto_start: bool,
    pub auto_wake: bool,
    // Hotkeys and floating bar (Settings)
    pub hotkey_toggle_window: String,
    pub hotkey_type_focus: String,
    pub hotkey_toggle_recap: String,
    pub hotkey_toggle_mic: String,
    pub hotkey_push_to_talk: String,
    pub spotlight_pinned: bool,
    pub discovered_addons: Vec<AddonManifest>,
    pub sandbox_available: bool,
}

impl Default for DeviceSettings {
    fn default() -> Self {
        Self {
            brains: Vec::new(),
            world: None,
            igpu_snapshot: LiveGpuProcessSnapshot::default(),
            gpu_status: BTreeMap::new(),
            output_devices: Vec::new(),
            selected_output_device: String::new(),
            tts_output_volume_percent: 100,
            bluetooth_always_listen: false,
            bluetooth_hfp_warning: false,
            input_devices: Vec::new(),
            selected_input_device: String::new(),
            auto_start: false,
            auto_wake: false,
            hotkey_toggle_window: "rctrl".to_string(),
            hotkey_type_focus: "alt+space".to_string(),
            hotkey_toggle_recap: crate::hotkeys::DEFAULT_HOTKEY_TOGGLE_RECAP.to_string(),
            hotkey_toggle_mic: String::new(),
            hotkey_push_to_talk: String::new(),
            spotlight_pinned: false,
            discovered_addons: Vec::new(),
            sandbox_available: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CharacterEditorState {
    pub name: String,
    pub address: String,
    pub primary_language: String,
    pub profile_summary: String,
    pub scenario: String,
    pub persona: crate::profile::PersonaDraft,
    pub avatar_path_input: String,
    pub creating_new: bool,
    pub new_name: String,
    pub new_address: String,
    pub new_language: String,
    pub new_profile: String,
    pub new_scenario: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VoiceprintStatus {
    pub sample_count: usize,
    pub recording: bool,
}

/// Complete headless unidirectional view-state projection for the Wife desktop UI.
///
/// Holds ZERO `Arc<Database>`, ZERO direct `WifeConfig` file persistence, ZERO local
/// `PreferencePolicy` compilation, ZERO `db_dirty` polling, and ZERO imperative `UiCallbacks`.
pub struct WifeUiState {
    pub project_root: PathBuf,
    pub exe_path: PathBuf,
    /// Read-only projected config snapshot (mutations flow exclusively through `cmd_tx`).
    pub config: WifeConfig,
    pub bus: OutputBus,
    pub cmd_tx: RuntimeCommandSender,
    pub ui_projection_rx: watch::Receiver<Arc<UiProjection>>,
    pub desktop_projection_rx: watch::Receiver<Arc<DesktopProjection>>,
    pub latest_ui_projection: Arc<UiProjection>,
    pub applied_projection_rev: u64,

    // Navigation state
    pub active_tab: MainTab,
    pub who_is_she_tab: WhoIsSheSubTab,
    pub memory_tab: MemorySubTab,

    // Projected companion character & read-only view snapshots
    pub character: Character,
    pub characters: Vec<CharacterSummary>,
    pub voice_assets: Vec<VoiceEmotionAsset>,
    pub editor: CharacterEditorState,
    pub voiceprint: VoiceprintStatus,
    pub cold_start: ColdStartOnboardingState,

    // Live companionship state
    pub awake: bool,
    pub days_together: u64,
    pub status_message: String,

    // Projected memories / dialogue / mood / thought inspector views
    pub dialogue: Vec<DialogueItem>,
    pub dialogue_filter: String,
    pub mood_items: Vec<(String, String)>,
    pub emotion_values: Vec<(String, f64)>,
    pub leanings: Leanings,
    pub memories: Vec<MemoryItem>,
    pub open_threads: Vec<ThreadRecord>,
    pub recent_thoughts: Vec<HumanThoughtEntry>,
    pub recent_unsaid: Vec<UnsaidEntry>,

    // Projected owner requirements & effective policy (compiled solely by PolicyAuthority)
    pub requirements: Vec<PreferenceRow>,
    pub new_requirement_input: String,
    pub editing_requirement_id: Option<i64>,
    pub editing_requirement_buf: String,
    pub policy: PreferencePolicy,
    pub policy_summary: PolicySummary,

    pub inspector_open: bool,
    pub focus_inspector: bool,
    pub voice_work: crate::voice::VoiceWork,
    pub(crate) mobile: crate::mobile_panel::MobilePanel,
    pub devices: DeviceSettings,
    pub hotkeys_version: u64,
    pub her_pc_preview: HerPcPreviewState,
    pub(crate) preview_request: Option<(std::time::Instant, std::sync::mpsc::Sender<bool>)>,
    pub spotlight: SpotlightState,
    pub theme_pref: ThemePreference,
    pub model_catalog: ModelCatalogUiState,
    pub first_launch: FirstLaunchModalState,
    pub wizard_session_id: u64,
    pub modal_mode: ModalMode,
    pub avatar_revision: u64,
    pub(crate) hide_desktop_captions: bool,
    pub(crate) hide_desktop_transcripts: bool,
}

struct ProjectionInit {
    project_root: PathBuf,
    exe_path: PathBuf,
    bus: OutputBus,
    channels: UiRuntimeChannels,
    initial_ui: Arc<UiProjection>,
    initial_desk: Arc<DesktopProjection>,
}

impl WifeUiState {
    /// Production initializer driven exclusively by unidirectional `UiRuntimeChannels` from
    /// `LifecycleActor` (ZERO `Database` handle, ZERO direct config writes).
    pub fn with_channels(
        project_root: PathBuf,
        exe_path: PathBuf,
        bus: OutputBus,
        channels: UiRuntimeChannels,
        autostart_backend: Option<&dyn AutoStartBackend>,
    ) -> Self {
        let initial_ui = Arc::clone(&channels.ui_projection_rx.borrow());
        let initial_desk = Arc::clone(&channels.desktop_projection_rx.borrow());
        wife_i18n::global().set_his_lang(initial_desk.config.ui_language());
        let mut state = Self::from_projection(ProjectionInit {
            project_root,
            exe_path,
            bus,
            channels,
            initial_ui,
            initial_desk,
        });
        state.load_device_settings_from_config(autostart_backend);
        state.refresh_model_catalog_status();
        if state.model_catalog.has_missing_models() {
            state.first_launch.open = true;
            state.first_launch.step = FirstLaunchStep::Models;
            state.first_launch.auto_opened_for_missing_models = true;
            state.modal_mode = ModalMode::FirstLaunch;
        } else {
            state.modal_mode = ModalMode::Closed;
        }
        state
    }

    /// Headless initializer for unit tests: creates an in-memory command channel and watch
    /// projection without opening SQLite or writing config files.
    pub fn open_headless(
        project_root: PathBuf,
        exe_path: PathBuf,
        config_override: Option<&Path>,
        bus: OutputBus,
        autostart_backend: Option<&dyn AutoStartBackend>,
    ) -> Result<Self> {
        let (state, _cmd_rx, _desk_tx) = Self::open_headless_with_channels(
            project_root,
            exe_path,
            config_override,
            bus,
            autostart_backend,
        )?;
        Ok(state)
    }

    /// Headless initializer returning the command receiver and desktop projection sender so tests
    /// can inspect emitted `RuntimeCommand`s and push new `DesktopProjection` snapshots directly.
    pub fn open_headless_with_channels(
        project_root: PathBuf,
        exe_path: PathBuf,
        config_override: Option<&Path>,
        bus: OutputBus,
        autostart_backend: Option<&dyn AutoStartBackend>,
    ) -> Result<(
        Self,
        mpsc::UnboundedReceiver<RuntimeCommand>,
        watch::Sender<Arc<DesktopProjection>>,
    )> {
        let config = WifeConfig::load(&project_root, config_override)?;
        wife_i18n::global().set_his_lang(config.ui_language());
        let character = load_or_default_character(&config);
        let mut initial = DesktopProjection::minimal(config.clone(), character);
        let chars_dir = config.data_dir.join("characters");
        initial.characters = scan_characters(&chars_dir, &project_root).unwrap_or_default();
        let active_vdir = wife_services::bootstrap::resolve_active_voice_dir(
            &initial.character.voice_dir,
            &initial.character.id,
        );
        initial.voice_assets = scan_voice_samples(&active_vdir);
        let (cmd_tx, cmd_rx) = RuntimeCommandSender::channel();
        let (_ui_tx, ui_projection_rx) = watch::channel(Arc::new(UiProjection::default()));
        let (desk_tx, desktop_projection_rx) = watch::channel(Arc::new(initial));
        let state = Self::with_channels(
            project_root,
            exe_path,
            bus,
            UiRuntimeChannels::new(cmd_tx, ui_projection_rx, desktop_projection_rx),
            autostart_backend,
        );
        Ok((state, cmd_rx, desk_tx))
    }

    /// Production desktop startup initializer bound to `LifecycleActor` channels.
    pub fn open_desktop_with_channels(
        project_root: PathBuf,
        exe_path: PathBuf,
        bus: OutputBus,
        channels: UiRuntimeChannels,
    ) -> Self {
        let mut state = Self::with_channels(
            project_root,
            exe_path,
            bus,
            channels,
            Some(&Win32RunRegistry),
        );
        state.refresh_hardware_devices();
        state.refresh_discovered_addons();
        state
    }

    fn from_projection(init: ProjectionInit) -> Self {
        let ProjectionInit {
            project_root,
            exe_path,
            bus,
            channels,
            initial_ui,
            initial_desk,
        } = init;
        let policy_summary = PolicySummary::from_policy(&initial_desk.policy);
        let hide_desktop_captions = initial_ui.hide_desktop_captions;
        let hide_desktop_transcripts = initial_ui.hide_desktop_transcripts;
        let mut state = Self {
            project_root,
            exe_path,
            config: initial_desk.config.clone(),
            bus,
            cmd_tx: channels.cmd_tx,
            ui_projection_rx: channels.ui_projection_rx,
            desktop_projection_rx: channels.desktop_projection_rx,
            latest_ui_projection: initial_ui,
            applied_projection_rev: initial_desk.revision,
            active_tab: MainTab::Companionship,
            who_is_she_tab: WhoIsSheSubTab::Profile,
            memory_tab: MemorySubTab::Dialogue,
            character: initial_desk.character.clone(),
            characters: initial_desk.characters.clone(),
            voice_assets: initial_desk.voice_assets.clone(),
            editor: CharacterEditorState::default(),
            voiceprint: VoiceprintStatus {
                sample_count: initial_desk.voiceprint_sample_count,
                recording: false,
            },
            cold_start: ColdStartOnboardingState::default(),
            awake: initial_desk.awake,
            days_together: initial_desk.days_together,
            status_message: initial_desk.status_message.clone().unwrap_or_default(),
            dialogue: initial_desk.dialogue.clone(),
            dialogue_filter: String::new(),
            mood_items: initial_desk.mood_items.clone(),
            emotion_values: initial_desk.emotion_values.clone(),
            leanings: initial_desk.leanings.clone(),
            memories: initial_desk.memories.clone(),
            open_threads: initial_desk.open_threads.clone(),
            recent_thoughts: initial_desk.recent_thoughts.clone(),
            recent_unsaid: initial_desk.recent_unsaid.clone(),
            requirements: initial_desk.requirements.clone(),
            new_requirement_input: String::new(),
            editing_requirement_id: None,
            editing_requirement_buf: String::new(),
            policy: initial_desk.policy.clone(),
            policy_summary,
            inspector_open: false,
            focus_inspector: false,
            voice_work: Default::default(),
            mobile: Default::default(),
            devices: DeviceSettings::default(),
            hotkeys_version: 0,
            her_pc_preview: HerPcPreviewState {
                allowed: initial_desk.policy.her_life_enabled
                    && initial_desk.policy.her_pc_enabled,
                ..Default::default()
            },
            preview_request: None,
            spotlight: SpotlightState::default(),
            theme_pref: ThemePreference::System,
            model_catalog: ModelCatalogUiState::default(),
            first_launch: FirstLaunchModalState::default(),
            wizard_session_id: 0,
            modal_mode: ModalMode::Closed,
            avatar_revision: initial_desk.avatar_revision,
            hide_desktop_captions,
            hide_desktop_transcripts,
        };
        state.sync_editor_from_character();
        state.apply_cold_start_projection(&initial_desk);
        state
    }

    /// Dispatches a typed `RuntimeCommand` into `LifecycleActor` (non-blocking, lock-safe).
    pub fn send_command(&self, cmd: RuntimeCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    /// Requests a fresh read-only `DesktopProjection` from `LifecycleActor`.
    pub fn request_projection_refresh(&self) {
        self.send_command(RuntimeCommand::RefreshProjection);
    }

    /// Pulls any newly published `Arc<UiProjection>` and `Arc<DesktopProjection>` from
    /// `LifecycleActor` watch channels. Returns `true` when any projected field changed.
    pub fn sync_from_projection(&mut self) -> bool {
        let mut changed = false;
        if self.ui_projection_rx.has_changed().unwrap_or(false) {
            let next_ui = Arc::clone(&self.ui_projection_rx.borrow_and_update());
            self.awake = next_ui.host.awake;
            self.hide_desktop_captions = next_ui.hide_desktop_captions;
            self.hide_desktop_transcripts = next_ui.hide_desktop_transcripts;
            if self.hide_desktop_captions {
                self.spotlight.her_reply.clear();
            }
            if self.hide_desktop_transcripts {
                self.spotlight.voice_partial.clear();
            }
            self.latest_ui_projection = next_ui;
            changed = true;
        }
        if self.desktop_projection_rx.has_changed().unwrap_or(false) {
            let next = Arc::clone(&self.desktop_projection_rx.borrow_and_update());
            self.apply_desktop_projection(&next);
            changed = true;
        }
        changed
    }

    fn apply_cold_start_projection(&mut self, proj: &DesktopProjection) {
        let had_any_talk =
            !proj.dialogue.is_empty() || proj.cold_start_has_first_met || proj.cold_start_has_greeted;
        self.cold_start.is_first_meet = !had_any_talk;
        if proj.cold_start_has_greeted || !proj.dialogue.is_empty() {
            self.cold_start.first_meet_greet_triggered = true;
        }
        self.cold_start.auto_voiceprint_collected = self
            .cold_start
            .auto_voiceprint_collected
            .max(proj.cold_start_voiceprint_collected)
            .max(proj.voiceprint_sample_count)
            .min(self.cold_start.auto_voiceprint_target);
    }

    /// Applies an authoritative `DesktopProjection` snapshot pushed by `LifecycleActor`.
    pub fn apply_desktop_projection(&mut self, proj: &DesktopProjection) {
        let id_changed = self.character.id != proj.character.id;
        let char_changed = id_changed || self.character.profile != proj.character.profile;
        self.applied_projection_rev = proj.revision;
        self.config = proj.config.clone();
        self.character = proj.character.clone();
        self.characters = proj.characters.clone();
        self.voice_assets = proj.voice_assets.clone();
        self.voiceprint.sample_count = proj.voiceprint_sample_count;
        self.awake = proj.awake;
        self.days_together = proj.days_together;
        if let Some(ref msg) = proj.status_message {
            if !msg.is_empty() {
                self.status_message = msg.clone();
            }
        }
        self.dialogue = proj.dialogue.clone();
        self.mood_items = proj.mood_items.clone();
        self.emotion_values = proj.emotion_values.clone();
        self.leanings = proj.leanings.clone();
        self.memories = proj.memories.clone();
        self.open_threads = proj.open_threads.clone();
        self.recent_thoughts = proj.recent_thoughts.clone();
        self.recent_unsaid = proj.recent_unsaid.clone();
        self.requirements = proj.requirements.clone();
        self.policy = proj.policy.clone();
        self.policy_summary = PolicySummary::from_policy(&self.policy);
        self.her_pc_preview.allowed = self.policy.her_life_enabled && self.policy.her_pc_enabled;
        if proj.avatar_revision > self.avatar_revision {
            self.avatar_revision = proj.avatar_revision;
        }
        self.apply_cold_start_projection(proj);
        if id_changed {
            self.new_requirement_input.clear();
            self.editing_requirement_id = None;
            self.editing_requirement_buf.clear();
            self.spotlight.reset_for_character();
        }
        if char_changed {
            self.sync_editor_from_character();
        }
    }

    pub fn start_voice_analysis(&mut self) {
        let dir = self.active_voice_dir();
        self.send_command(RuntimeCommand::StartVoiceAnalysis(dir));
    }

    pub fn commit_voice_extraction(&mut self) {
        let dir = self.active_voice_dir();
        self.send_command(RuntimeCommand::CommitVoiceExtraction(dir));
    }

    pub fn preview_voice(&mut self, path: &Path) {
        self.send_command(RuntimeCommand::PreviewVoice(path.to_path_buf()));
    }

    pub fn preview_reference_voice(&mut self, emotion: &str, path: &Path) {
        self.send_command(RuntimeCommand::PreviewReferenceVoice {
            emotion: emotion.to_string(),
            path: path.to_path_buf(),
        });
    }

    pub fn preview_draft_clip(&mut self, index: usize, path: &Path) {
        self.send_command(RuntimeCommand::PreviewDraftClip {
            index,
            path: path.to_path_buf(),
        });
    }

    pub fn tray_menu_model(&self) -> TrayMenuModel {
        TrayMenuModel {
            character_name: self.display_character_name().to_string(),
            awake: self.awake,
            typing_open: self.spotlight.typing_open,
            recap_open: self.spotlight.recap_open,
            mouse_invisible: self.spotlight.appearance.mouse_invisible,
            reposition_mode: self.spotlight.reposition_mode,
            auto_start: self.devices.auto_start,
            auto_wake: self.devices.auto_wake,
        }
    }

    pub fn display_character_name(&self) -> &str {
        self.character.ui_display_name(his().lang())
    }

    pub fn apply_ui_language(&mut self, lang: wife_i18n::Lang) -> Result<()> {
        self.config.set_ui_language(lang);
        wife_i18n::global().set_his_lang(lang);
        self.policy_summary = PolicySummary::from_policy(&self.policy);
        self.send_command(RuntimeCommand::SetUiLanguage(lang));
        Ok(())
    }

    // -- Read-only view refreshes (projections come from LifecycleActor) --

    pub fn refresh_all(&mut self) {
        self.refresh_characters_list();
        self.sync_editor_from_character();
        self.refresh_voice_assets();
        self.refresh_voiceprint_status();
        self.request_projection_refresh();
    }

    pub fn refresh_characters_list(&mut self) {
        let chars_dir = self.config.data_dir.join("characters");
        self.characters = scan_characters(&chars_dir, &self.project_root).unwrap_or_default();
    }

    pub fn active_voice_dir(&self) -> PathBuf {
        wife_services::bootstrap::resolve_active_voice_dir(
            &self.character.voice_dir,
            &self.character.id,
        )
    }

    pub fn refresh_voice_assets(&mut self) {
        self.voice_assets = scan_voice_samples(&self.active_voice_dir());
    }

    /// Desktop counts only its own read-only templates; clearing flows via `RuntimeCommand::ClearVoiceprint`.
    fn desktop_voiceprints(&self) -> Result<Vec<PathBuf>> {
        let mut paths = Vec::new();
        let native = NativeAsrPaths::from_base_dir(&self.project_root);
        if !native.speaker_dir.is_dir() {
            return Ok(paths);
        }
        for entry in std::fs::read_dir(&native.speaker_dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_file()
                && path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("npy"))
            {
                paths.push(path);
            }
        }
        Ok(paths)
    }

    pub fn real_voiceprint_template_count(&self) -> usize {
        self.desktop_voiceprints().map_or(0, |paths| paths.len())
    }

    pub fn refresh_voiceprint_status(&mut self) {
        self.voiceprint.sample_count = self.real_voiceprint_template_count();
    }

    pub fn sync_editor_from_character(&mut self) {
        let p = &self.character.profile;
        let notes = p.get("user_notes");
        self.editor.name = self.character.name.clone();
        self.editor.address = self.character.address.clone();
        self.editor.primary_language =
            crate::profile::language(&self.character.primary_language).into();
        self.editor.profile_summary = notes
            .and_then(|n| n.get("personality"))
            .and_then(|v| v.as_str())
            .or_else(|| p.get("character_profile").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        self.editor.scenario = notes
            .and_then(|n| n.get("scenario"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        self.editor.persona = crate::profile::PersonaDraft::load(p);
        self.editor.avatar_path_input.clear();
    }

    /// Shows only thoughts from the current turn; database history arrives via `DesktopProjection`.
    pub fn latest_human_thought_summary(&self) -> Option<String> {
        let thought = self.spotlight.her_inner_thought.trim();
        (!thought.is_empty()).then(|| thought.to_owned())
    }

    pub fn filtered_dialogue(&self) -> Vec<&DialogueItem> {
        let q = self.dialogue_filter.trim().to_lowercase();
        if q.is_empty() {
            return self.dialogue.iter().collect();
        }
        self.dialogue
            .iter()
            .filter(|d| {
                d.text.to_lowercase().contains(&q) || d.speaker.to_lowercase().contains(&q)
            })
            .collect()
    }

    // -- Owner requirements intents (executed exclusively by LifecycleActor -> PolicyAuthority) --

    pub fn add_requirement(&mut self, text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.send_command(RuntimeCommand::AddRequirement {
            text: trimmed.to_string(),
        });
        self.status_message = his().text(UiKey::MainRuleSavedWait).into_string();
        true
    }

    pub fn update_requirement(&mut self, id: i64, new_text: &str) -> bool {
        let trimmed = new_text.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.editing_requirement_id = None;
        self.editing_requirement_buf.clear();
        self.send_command(RuntimeCommand::UpdateRequirement {
            id,
            text: trimmed.to_string(),
        });
        self.status_message = his().text(UiKey::MainRuleUpdatedWait).into_string();
        true
    }

    pub fn decide_requirement(&mut self, row: &PreferenceRow, accept: bool) {
        self.send_command(RuntimeCommand::DecideRequirement {
            id: row.id,
            accept,
        });
        self.status_message = his()
            .text(if accept {
                UiKey::MainRuleConfirmedNotice
            } else {
                UiKey::MainRuleKeptNotice
            })
            .into_string();
    }

    pub fn retry_requirement(&mut self, id: i64) {
        self.send_command(RuntimeCommand::RetryRequirement { id });
        self.status_message = his().text(UiKey::MainRuleRetrySent).into_string();
    }

    pub fn remove_requirement(&mut self, id: i64) -> bool {
        if self.editing_requirement_id == Some(id) {
            self.editing_requirement_id = None;
            self.editing_requirement_buf.clear();
        }
        self.send_command(RuntimeCommand::RemoveRequirement { id });
        self.status_message = his().text(UiKey::MainRuleRemoved).into_string();
        true
    }

    // -- Character switching, profile edits & voiceprint intents --

    pub fn switch_character(&mut self, char_dir: &Path) -> Result<()> {
        self.voice_work.stop();
        self.voice_work.clear_draft();
        self.voice_work.preview_text.clear();
        self.spotlight.reset_for_character();
        self.dialogue_filter.clear();
        self.new_requirement_input.clear();
        self.editing_requirement_buf.clear();
        self.her_pc_preview = HerPcPreviewState::default();
        self.preview_request = None;
        self.reset_first_launch_draft();
        self.editing_requirement_id = None;
        self.cold_start = ColdStartOnboardingState::default();
        self.send_command(RuntimeCommand::SwitchCharacter {
            char_dir: char_dir.to_path_buf(),
        });
        Ok(())
    }

    pub fn create_and_switch_character(
        &mut self,
        name: &str,
        husband_address: &str,
        primary_language: &str,
        profile_text: &str,
        scenario: &str,
    ) -> Result<()> {
        if name.trim().is_empty() {
            bail!("{}", his().text(UiKey::ProfileNeedName));
        }
        self.send_command(RuntimeCommand::CreateCharacter(CreateCharacterCommand {
            name: name.trim().to_string(),
            husband_address: husband_address.trim().to_string(),
            primary_language: primary_language.trim().to_string(),
            profile_text: profile_text.trim().to_string(),
            scenario: scenario.trim().to_string(),
            avatar_data_url: None,
        }));
        self.editor.creating_new = false;
        self.editor.new_name.clear();
        self.editor.new_profile.clear();
        self.editor.new_scenario.clear();
        Ok(())
    }

    pub fn save_unified_character_profile(
        &mut self,
        name: &str,
        address: &str,
        personality: &str,
        scenario: &str,
    ) -> Result<()> {
        self.editor.name = name.to_string();
        self.editor.address = address.to_string();
        self.editor.primary_language = "ja".to_string();
        self.editor.profile_summary = personality.to_string();
        self.editor.scenario = scenario.to_string();
        self.send_command(RuntimeCommand::SaveCharacterProfile(
            SaveCharacterProfileCommand {
                name: name.trim().to_string(),
                address: address.trim().to_string(),
                primary_language: "ja".to_string(),
                personality: personality.trim().to_string(),
                scenario: scenario.trim().to_string(),
                persona_patch: None,
            },
        ));
        if self.first_launch.draft.created {
            self.first_launch.draft.name = self.editor.name.clone();
            self.first_launch.draft.address = self.editor.address.clone();
            self.first_launch.draft.personality = self.editor.profile_summary.clone();
            self.first_launch.draft.scenario = self.editor.scenario.clone();
        }
        self.status_message = his().text(UiKey::MainProfileSaved).into_string();
        Ok(())
    }

    pub fn save_character_edits(&mut self) -> Result<()> {
        let persona_modified =
            self.editor.persona != crate::profile::PersonaDraft::load(&self.character.profile);
        let persona_patch = if persona_modified {
            let mut rp_obj = Map::new();
            self.editor.persona.merge(&mut rp_obj)?;
            Some(Value::Object(rp_obj))
        } else {
            None
        };
        let lang = crate::profile::language(&self.editor.primary_language).to_string();
        self.send_command(RuntimeCommand::SaveCharacterProfile(
            SaveCharacterProfileCommand {
                name: self.editor.name.trim().to_string(),
                address: self.editor.address.trim().to_string(),
                primary_language: lang,
                personality: self.editor.profile_summary.trim().to_string(),
                scenario: self.editor.scenario.trim().to_string(),
                persona_patch,
            },
        ));
        self.status_message = his().text(UiKey::MainProfileSaved).into_string();
        Ok(())
    }

    pub fn import_character_card_json(
        &mut self,
        raw_json: &str,
        replace_active: bool,
        avatar_data_url: Option<&str>,
    ) -> Result<()> {
        let _: Value = serde_json::from_str(raw_json)?;
        self.send_command(RuntimeCommand::ImportCharacterCard {
            card_json: raw_json.to_string(),
            replace_active,
            avatar_data_url: avatar_data_url
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        });
        if !replace_active {
            self.first_launch.draft.created = true;
        }
        self.status_message = his().text(UiKey::MainProfileSaved).into_string();
        Ok(())
    }

    pub fn enroll_voiceprint(&mut self) {
        self.voiceprint.recording = true;
        self.send_command(RuntimeCommand::EnrollVoiceprint);
        self.status_message = his().text(UiKey::VoiceUiVoiceprintPrompt).into_string();
    }

    pub fn enroll_voiceprint_slot(&mut self, slot_index: usize, condition: VoiceprintCondition) {
        self.first_launch.vp.current_index = slot_index;
        self.first_launch.vp.start_recording_current();
        self.voiceprint.recording = true;
        self.send_command(RuntimeCommand::EnrollVoiceprintSlot {
            slot_index,
            condition,
        });
        self.status_message = his().text(UiKey::OnboardingVpRecordingBtn).into_string();
    }

    /// Checks model catalog status under portable `AppHome` (plus any configured extra read-only dirs).
    pub fn refresh_model_catalog_status(&mut self) {
        let home = AppHome::from_root(&self.project_root)
            .with_extra_model_dirs(self.config.model_search_dirs());
        self.model_catalog.refresh(&home);
    }

    pub fn request_model_download(&mut self, slot_id: &str) {
        if let Some(cancel) = self.model_catalog.mark_downloading(slot_id) {
            self.send_command(RuntimeCommand::DownloadModelSlot {
                slot_id: slot_id.to_string(),
                cancel,
            });
        }
    }

    pub fn download_all_missing_models(&mut self) {
        let missing: Vec<String> = self
            .model_catalog
            .slots
            .iter()
            .filter(|s| {
                matches!(
                    s.state,
                    crate::onboarding_modal::SlotDownloadState::Missing
                        | crate::onboarding_modal::SlotDownloadState::Paused { .. }
                        | crate::onboarding_modal::SlotDownloadState::Error(_)
                )
            })
            .map(|s| s.slot_id.clone())
            .collect();
        for slot in missing {
            self.request_model_download(&slot);
        }
    }

    pub fn reset_first_launch_draft(&mut self) {
        self.first_launch.draft = crate::onboarding_modal::BlankCanvasCharacterDraft::blank();
        self.wizard_session_id = self.wizard_session_id.wrapping_add(1);
    }

    pub fn commit_blank_canvas_draft(&mut self) -> Result<()> {
        self.commit_blank_canvas_draft_with_avatar(None)
    }

    pub fn commit_blank_canvas_draft_with_avatar(
        &mut self,
        avatar_data_url: Option<&str>,
    ) -> Result<()> {
        let draft = self.first_launch.draft.clone();
        if draft.name.trim().is_empty() {
            bail!("{}", his().text(UiKey::ProfileNeedName));
        }
        self.send_command(RuntimeCommand::CreateCharacter(CreateCharacterCommand {
            name: draft.name.trim().to_string(),
            husband_address: draft.address.trim().to_string(),
            primary_language: draft.primary_language.trim().to_string(),
            profile_text: draft.personality.trim().to_string(),
            scenario: draft.scenario.trim().to_string(),
            avatar_data_url: avatar_data_url
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        }));
        self.first_launch.draft.created = true;
        Ok(())
    }

    /// Inserts ONLY the provided changed keys into local projected `config.values` and dispatches
    /// a minimal delta `RuntimeCommand::UpdateConfigPatch` to `LifecycleActor`
    /// (ZERO direct `WifeConfig::save()` disk writes and ZERO full-map overwrites inside `wife-ui`).
    pub(crate) fn emit_config_patch(&mut self, patch: Map<String, Value>, reload_policy: bool) {
        if patch.is_empty() {
            return;
        }
        for (k, v) in &patch {
            self.config.values.insert(k.clone(), v.clone());
        }
        self.send_command(RuntimeCommand::UpdateConfigPatch {
            patch,
            reload_policy,
        });
    }

    pub(crate) fn emit_config_key(
        &mut self,
        key: impl Into<String>,
        value: Value,
        reload_policy: bool,
    ) {
        let mut patch = Map::new();
        patch.insert(key.into(), value);
        self.emit_config_patch(patch, reload_policy);
    }

    /// Completes the First-Launch modal and reveals the warm liquid-glass floating avatar strip.
    pub fn complete_first_launch_and_reveal_avatar(&mut self) {
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.modal_mode = ModalMode::Closed;
        self.emit_config_key("first_launch_completed", json!(true), false);
        self.spotlight.visible = true;
        self.spotlight.close_typing();
    }

    fn stop_her_pc_preview_if_active(&mut self) {
        let was_active = self.her_pc_preview.open || self.her_pc_preview.polling;
        self.her_pc_preview.open = false;
        self.her_pc_preview.polling = false;
        if was_active {
            self.send_command(RuntimeCommand::CloseHerPc);
        }
    }

    pub fn open_settings_modal(&mut self, tab: &str) {
        let t = if tab.trim().is_empty() {
            "character".to_string()
        } else {
            tab.trim().to_string()
        };
        self.stop_her_pc_preview_if_active();
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.modal_mode = ModalMode::Settings { tab: t };
        crate::settings::refresh(self);
        self.request_projection_refresh();
    }

    pub fn open_first_launch_modal(&mut self, step: FirstLaunchStep) {
        self.stop_her_pc_preview_if_active();
        self.first_launch.open_at(step);
        self.reset_first_launch_draft();
        self.modal_mode = ModalMode::FirstLaunch;
        self.refresh_model_catalog_status();
    }

    pub fn close_modal(&mut self) {
        self.stop_her_pc_preview_if_active();
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.inspector_open = false;
        self.modal_mode = ModalMode::Closed;
        self.mobile.leave_settings();
    }

    pub fn is_modal_open(&self) -> bool {
        !matches!(self.modal_mode, ModalMode::Closed)
    }

    /// Routes an uploaded avatar data URL to `LifecycleActor` for validated disk persistence.
    pub fn save_uploaded_avatar_data_url(&mut self, data_url: &str, target: &str) -> Result<PathBuf> {
        self.send_command(RuntimeCommand::UploadAvatar {
            data_url: data_url.to_string(),
            target: target.to_string(),
        });
        self.avatar_revision = self.avatar_revision.wrapping_add(1);
        Ok(self.character.state_dir.join("avatar.png"))
    }

    pub fn set_theme_preference(&mut self, pref: ThemePreference) {
        self.theme_pref = pref;
        self.emit_config_key("theme_mode", json!(pref.as_config_str()), false);
    }

    pub fn clear_voiceprint(&mut self) -> Result<()> {
        self.voiceprint.recording = false;
        self.voiceprint.sample_count = 0;
        self.first_launch.vp.reset();
        self.cold_start.auto_voiceprint_collected = 0;
        self.cold_start.counted_utterances.clear();
        self.send_command(RuntimeCommand::ClearVoiceprint);
        self.status_message = his().text(UiKey::VoiceUiVoiceprintCleared).into_string();
        Ok(())
    }

    // -- Cold start: mandatory first-meet greeting + automatic early voiceprint capture --

    pub fn trigger_first_meet_greeting_if_needed(&mut self) -> bool {
        if !self.cold_start.is_first_meet || self.cold_start.first_meet_greet_triggered {
            return false;
        }
        self.cold_start.first_meet_greet_triggered = true;
        self.send_command(RuntimeCommand::MarkFirstMeetGreeted);
        self.send_command(RuntimeCommand::FirstMeetGreet);
        self.bus.post(OutputEvent::Notify {
            notice: "cold_start_first_meet_wake".into(),
            payload: json!({
                "kind": "cold_start_first_meet_wake",
                "character_id": self.character.id,
                "must_speak": true,
            }),
        });
        self.status_message = his()
            .fmt_main_first_meet_preparing(self.display_character_name())
            .into_string();
        true
    }

    pub fn record_user_voice_for_auto_voiceprint(&mut self, utterance: &str) -> bool {
        if !self.policy.voiceprint_check {
            return false;
        }
        if self.cold_start.voiceprint_ready() {
            return false;
        }
        let clean = utterance.trim();
        if clean.chars().count() < 2 {
            return false;
        }
        let next = (self.cold_start.auto_voiceprint_collected + 1)
            .min(self.cold_start.auto_voiceprint_target);
        self.cold_start.auto_voiceprint_collected = next;
        self.send_command(RuntimeCommand::RecordAutoVoiceprintUtterance { count: next });

        self.refresh_voiceprint_status();
        let real_templates = self.voiceprint.sample_count;
        let already_persisted_enough = real_templates >= self.cold_start.auto_voiceprint_target
            || (self.cold_start.voiceprint_ready() && real_templates > 0);
        if !already_persisted_enough {
            self.send_command(RuntimeCommand::EnrollVoiceprint);
        }
        self.bus.post(OutputEvent::Notify {
            notice: "auto_voiceprint_capture".into(),
            payload: json!({
                "kind": "auto_voiceprint_capture",
                "sample_index": next,
                "target": self.cold_start.auto_voiceprint_target,
            }),
        });
        if self.cold_start.voiceprint_ready() && real_templates > 0 {
            self.status_message = his()
                .fmt_main_vp_auto_done(real_templates as u32)
                .into_string();
        } else if self.cold_start.voiceprint_ready() {
            self.status_message = his()
                .fmt_main_vp_auto_recognizing(
                    &next.to_string(),
                    &self.cold_start.auto_voiceprint_target.to_string(),
                )
                .into_string();
        } else {
            self.status_message = his()
                .fmt_main_vp_auto_progress(
                    real_templates as u32,
                    &next.to_string(),
                    &self.cold_start.auto_voiceprint_target.to_string(),
                )
                .into_string();
        }
        true
    }

    // -- Devices and autostart --

    pub fn load_device_settings_from_config(
        &mut self,
        autostart_backend: Option<&dyn AutoStartBackend>,
    ) {
        let cfg = &self.config;
        let dp = &mut self.devices;
        dp.selected_output_device = cfg.get_str("audio_output_device").to_string();
        dp.selected_input_device = cfg.get_str("audio_input_device").to_string();
        dp.tts_output_volume_percent = cfg.get_u64("tts_output_volume_percent", 100).clamp(0, 150) as u8;
        dp.bluetooth_always_listen = cfg.get_bool("bluetooth_always_listen", false);
        dp.auto_wake = cfg.get_bool("auto_wake", false);
        dp.hotkey_toggle_window=cfg.get_str("hotkey_toggle_window").trim().to_string();
        dp.hotkey_type_focus = cfg.get_str("hotkey_type_focus").trim().to_string();
        dp.hotkey_toggle_recap = match cfg.values.get("hotkey_toggle_recap").and_then(|v| v.as_str()) {
            Some(s) => s.trim().to_string(),
            None => crate::hotkeys::DEFAULT_HOTKEY_TOGGLE_RECAP.to_string(),
        };
        dp.hotkey_toggle_mic = cfg.get_str("hotkey_toggle_mic").to_string();
        dp.hotkey_push_to_talk = cfg.get_str("hotkey_push_to_talk").to_string();
        dp.spotlight_pinned = cfg.get_bool("spotlight_pinned", false);
        self.spotlight.pinned = dp.spotlight_pinned;
        self.spotlight.show_inner_thought = cfg.get_bool("show_inner_thought", true);
        self.theme_pref = ThemePreference::from_config_str(cfg.get_str("theme_mode"));
        self.spotlight.appearance = GlassAppearanceSettings {
            idle_opacity: (cfg.get_f64("glass_idle_opacity", 0.46) as f32).clamp(0.15, 1.0),
            active_opacity: (cfg.get_f64("glass_active_opacity", 0.94) as f32).clamp(0.50, 1.0),
            her_text_opacity: (cfg.get_f64("her_text_opacity", 1.0) as f32).clamp(0.88, 1.0),
            glass_blur: cfg.get_u64("glass_blur_px", 24).clamp(8, 36) as u32,
            collapse_delay_secs: cfg.get_u64("glass_collapse_delay_secs", 10).min(120) as u32,
            avatar_size: (cfg.get_f64("avatar_size_px", 56.0) as f32).clamp(40.0, 84.0),
            mouse_invisible: cfg.get_bool("mouse_invisible", true),
        };
        if let (Some(ax), Some(ay)) = (
            cfg.values.get("capsule_anchor_x").and_then(|v| v.as_f64()),
            cfg.values.get("capsule_anchor_y").and_then(|v| v.as_f64()),
        ) {
            if ax.is_finite() && ay.is_finite() {
                self.spotlight.anchor_pos = crate::spotlight::Point2::new(ax as f32, ay as f32);
            }
        }
        if let Some(backend) = autostart_backend {
            dp.auto_start = is_enabled_with(backend, &self.exe_path);
        }
    }

    pub fn refresh_hardware_devices(&mut self) {
        let outputs = enumerate_endpoints(EndpointDirection::Output);
        let inputs = enumerate_wasapi_input_devices().unwrap_or_default();
        let in_as_ep: Vec<AudioEndpointInfo> = inputs
            .iter()
            .map(|d| AudioEndpointInfo {
                id: d.id.clone(),
                name: d.name.clone(),
                direction: EndpointDirection::Input,
                is_default: d.is_default,
                form_factor: None,
                wave_device_id: None,
            })
            .collect();
        self.devices.bluetooth_hfp_warning = same_bluetooth_headset(
            &in_as_ep,
            &outputs,
            &self.devices.selected_input_device,
            &self.devices.selected_output_device,
        );
        if let Some(ep) = unique_output(&outputs, &self.devices.selected_output_device) {
            self.devices.selected_output_device = ep.id.clone();
        }
        self.devices.output_devices = outputs;
        self.devices.input_devices = inputs;
    }

    pub fn refresh_discovered_addons(&mut self) {
        self.devices.discovered_addons = desktop_addons(&self.config)
            .into_iter()
            .filter(|a| a.addon_id != "wife-mobile")
            .collect();
    }

    /// Emits audio device, volume, hotkey, and autostart updates into `LifecycleActor`
    /// (ZERO direct `WifeConfig::save()` writes inside `wife-ui`).
    pub fn save_device_settings(
        &mut self,
        _autostart_backend: Option<&dyn AutoStartBackend>,
    ) -> Result<()> {
        let old_toggle_win = self.config.get_str("hotkey_toggle_window").trim().to_string();
        let old_type_focus = self.config.get_str("hotkey_type_focus").trim().to_string();
        let old_toggle_recap = match self
            .config
            .values
            .get("hotkey_toggle_recap")
            .and_then(|v| v.as_str())
        {
            Some(s) => s.trim().to_string(),
            None => crate::hotkeys::DEFAULT_HOTKEY_TOGGLE_RECAP.to_string(),
        };
        let old_toggle_mic = self.config.get_str("hotkey_toggle_mic").trim().to_string();
        let old_ptt = self.config.get_str("hotkey_push_to_talk").trim().to_string();

        let old_out_dev = self.config.get_str("audio_output_device").trim().to_string();
        let old_in_dev = self.config.get_str("audio_input_device").trim().to_string();
        let old_volume = self
            .config
            .get_u64("tts_output_volume_percent", 100)
            .clamp(0, 150) as u8;
        let old_bt = self.config.get_bool("bluetooth_always_listen", false);
        let old_auto_wake = self.config.get_bool("auto_wake", false);
        let old_pinned = self.config.get_bool("spotlight_pinned", false);
        let old_thought = self.config.get_bool("show_inner_thought", true);
        let old_theme = ThemePreference::from_config_str(self.config.get_str("theme_mode"))
            .as_config_str()
            .to_string();
        let old_idle_op = (self.config.get_f64("glass_idle_opacity", 0.46) as f32).clamp(0.15, 1.0);
        let old_act_op =
            (self.config.get_f64("glass_active_opacity", 0.94) as f32).clamp(0.50, 1.0);
        let old_text_op =
            (self.config.get_f64("her_text_opacity", 1.0) as f32).clamp(0.88, 1.0);
        let old_blur = self.config.get_u64("glass_blur_px", 24).clamp(8, 36) as u32;
        let old_collapse = self
            .config
            .get_u64("glass_collapse_delay_secs", 10)
            .min(120) as u32;
        let old_avatar_sz =
            (self.config.get_f64("avatar_size_px", 56.0) as f32).clamp(40.0, 84.0);
        let old_mouse_inv = self.config.get_bool("mouse_invisible", true);
        let old_anchor_x = self
            .config
            .values
            .get("capsule_anchor_x")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let old_anchor_y = self
            .config
            .values
            .get("capsule_anchor_y")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let dp = &mut self.devices;
        let new_out_dev = dp.selected_output_device.trim().to_string();
        let new_in_dev = dp.selected_input_device.trim().to_string();
        let new_toggle_win = dp.hotkey_toggle_window.trim().to_string();
        let new_type_focus = dp.hotkey_type_focus.trim().to_string();
        let new_toggle_recap = dp.hotkey_toggle_recap.trim().to_string();
        let new_toggle_mic = dp.hotkey_toggle_mic.trim().to_string();
        let new_ptt = dp.hotkey_push_to_talk.trim().to_string();
        let hotkeys_changed = old_toggle_win != new_toggle_win
            || old_type_focus != new_type_focus
            || old_toggle_recap != new_toggle_recap
            || old_toggle_mic != new_toggle_mic
            || old_ptt != new_ptt;

        let mut patch = Map::new();
        if new_out_dev != old_out_dev {
            patch.insert("audio_output_device".into(), json!(new_out_dev));
        }
        if new_in_dev != old_in_dev {
            patch.insert("audio_input_device".into(), json!(new_in_dev));
        }
        if dp.tts_output_volume_percent != old_volume {
            patch.insert(
                "tts_output_volume_percent".into(),
                json!(dp.tts_output_volume_percent),
            );
        }
        if dp.bluetooth_always_listen != old_bt {
            patch.insert(
                "bluetooth_always_listen".into(),
                json!(dp.bluetooth_always_listen),
            );
        }
        if dp.auto_wake != old_auto_wake {
            patch.insert("auto_wake".into(), json!(dp.auto_wake));
        }
        if new_toggle_win != old_toggle_win {
            patch.insert("hotkey_toggle_window".into(), json!(new_toggle_win));
        }
        if new_type_focus != old_type_focus {
            patch.insert("hotkey_type_focus".into(), json!(new_type_focus));
        }
        if new_toggle_recap != old_toggle_recap {
            patch.insert("hotkey_toggle_recap".into(), json!(new_toggle_recap));
        }
        if new_toggle_mic != old_toggle_mic {
            patch.insert("hotkey_toggle_mic".into(), json!(new_toggle_mic));
        }
        if new_ptt != old_ptt {
            patch.insert("hotkey_push_to_talk".into(), json!(new_ptt));
        }
        if dp.spotlight_pinned != old_pinned {
            patch.insert("spotlight_pinned".into(), json!(dp.spotlight_pinned));
        }
        if self.spotlight.show_inner_thought != old_thought {
            patch.insert(
                "show_inner_thought".into(),
                json!(self.spotlight.show_inner_thought),
            );
        }
        if self.theme_pref.as_config_str() != old_theme {
            patch.insert("theme_mode".into(), json!(self.theme_pref.as_config_str()));
        }
        if (self.spotlight.appearance.idle_opacity - old_idle_op).abs() > 1e-4 {
            patch.insert(
                "glass_idle_opacity".into(),
                json!(self.spotlight.appearance.idle_opacity),
            );
        }
        if (self.spotlight.appearance.active_opacity - old_act_op).abs() > 1e-4 {
            patch.insert(
                "glass_active_opacity".into(),
                json!(self.spotlight.appearance.active_opacity),
            );
        }
        if (self.spotlight.appearance.her_text_opacity - old_text_op).abs() > 1e-4 {
            patch.insert(
                "her_text_opacity".into(),
                json!(self.spotlight.appearance.her_text_opacity),
            );
        }
        if self.spotlight.appearance.glass_blur != old_blur {
            patch.insert(
                "glass_blur_px".into(),
                json!(self.spotlight.appearance.glass_blur),
            );
        }
        if self.spotlight.appearance.collapse_delay_secs != old_collapse {
            patch.insert(
                "glass_collapse_delay_secs".into(),
                json!(self.spotlight.appearance.collapse_delay_secs),
            );
        }
        if (self.spotlight.appearance.avatar_size - old_avatar_sz).abs() > 1e-4 {
            patch.insert(
                "avatar_size_px".into(),
                json!(self.spotlight.appearance.avatar_size),
            );
        }
        if self.spotlight.appearance.mouse_invisible != old_mouse_inv {
            patch.insert(
                "mouse_invisible".into(),
                json!(self.spotlight.appearance.mouse_invisible),
            );
        }
        if old_anchor_x.is_some_and(|x| (self.spotlight.anchor_pos.x - x).abs() > 1e-4) {
            patch.insert(
                "capsule_anchor_x".into(),
                json!(self.spotlight.anchor_pos.x),
            );
        }
        if old_anchor_y.is_some_and(|y| (self.spotlight.anchor_pos.y - y).abs() > 1e-4) {
            patch.insert(
                "capsule_anchor_y".into(),
                json!(self.spotlight.anchor_pos.y),
            );
        }

        self.spotlight.pinned = dp.spotlight_pinned;
        if hotkeys_changed {
            self.hotkeys_version = self.hotkeys_version.wrapping_add(1);
        }

        let bt_enabled = dp.bluetooth_always_listen;
        let bt_device = dp.selected_output_device.clone();
        let hk_win = dp.hotkey_toggle_window.clone();
        let hk_mic = dp.hotkey_toggle_mic.clone();
        let hk_ptt = dp.hotkey_push_to_talk.clone();
        let auto_start = dp.auto_start;
        let exe_path = self.exe_path.clone();

        self.emit_config_patch(patch, true);
        self.send_command(RuntimeCommand::SetAutoStart {
            enabled: auto_start,
            exe_path,
        });
        self.send_command(RuntimeCommand::BluetoothKeepaliveChanged {
            enabled: bt_enabled,
            device: bt_device,
        });
        self.send_command(RuntimeCommand::HotkeysChanged {
            toggle_window: hk_win,
            toggle_mic: hk_mic,
            push_to_talk: hk_ptt,
        });

        self.status_message = his().text(UiKey::SettingsSavedNeedRewake).into_string();
        Ok(())
    }

    // -- Companionship, inspector, Spotlight, and tray command dispatch --

    pub fn wake_her(&mut self) {
        self.awake = true;
        self.send_command(RuntimeCommand::Wake);
        if !self.trigger_first_meet_greeting_if_needed() {
            self.status_message = his()
                .fmt_main_woke_up(self.display_character_name())
                .into_string();
        }
    }

    pub fn rest_her(&mut self) {
        self.awake = false;
        self.spotlight.is_speaking = false;
        self.spotlight.audio_playing = false;
        self.spotlight.subtitle_hold_until = None;
        self.send_command(RuntimeCommand::Rest);
        self.status_message = his()
            .fmt_main_went_to_rest(self.display_character_name())
            .into_string();
    }

    pub fn open_chat(&mut self) {
        self.spotlight.show(true);
    }

    /// Opens the inspector view focused on the human-readable "What She Thinks" view.
    pub fn open_mind_inspector(&mut self) {
        self.stop_her_pc_preview_if_active();
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.request_projection_refresh();
        self.inspector_open = true;
        self.focus_inspector = true;
        self.modal_mode = ModalMode::MindInspector;
    }

    pub fn request_her_pc(
        &mut self,
        role: &str,
        until: std::time::Instant,
    ) -> Result<std::sync::mpsc::Receiver<bool>> {
        if role != self.character.id
            || !self.awake
            || !self.policy.her_life_enabled
            || !self.policy.her_pc_enabled
        {
            bail!("{}", his().error(ErrKey::ErrorPreviewBlocked));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.preview_request = Some((until, tx));
        Ok(rx)
    }

    pub fn open_her_pc(&mut self) {
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.her_pc_preview.focus = true;
        self.her_pc_preview.open = true;
        self.her_pc_preview.allowed = self.policy.her_life_enabled && self.policy.her_pc_enabled;
        self.modal_mode = ModalMode::HerPc;
        if !self.her_pc_preview.polling {
            self.her_pc_preview.polling = true;
            self.send_command(RuntimeCommand::OpenHerPc);
        }
        self.status_message = self.her_pc_preview.status_summary();
    }

    pub fn open_clip(&mut self, path: &Path, media_type: &str) {
        self.send_command(RuntimeCommand::OpenClip {
            path: path.to_path_buf(),
            media_type: media_type.to_string(),
        });
        let p = path.display().to_string();
        self.status_message = if media_type == "audio" {
            his().fmt_main_opening_audio(&p)
        } else {
            his().fmt_main_opening_image(&p)
        }
        .into_string();
    }

    pub fn desktop_send_failed(&mut self, message: DesktopMessage, notice: UiKey) {
        if self.character.id == message.recipient && self.spotlight.latest_msg_id == message.msg_id {
            self.spotlight.send_failed(message, notice);
            self.status_message = his().text(notice).into_string();
        }
    }

    pub fn handle_spotlight_action(&mut self, action: SpotlightAction) {
        match action {
            SpotlightAction::SubmitText(text) => {
                let message = self.spotlight.prepare_message(&self.character.id, text);
                self.send_command(RuntimeCommand::SendText(message));
            }
            SpotlightAction::InterruptSpeaking => {
                self.send_command(RuntimeCommand::Interrupt);
            }
            SpotlightAction::ConfirmVoice(edited) => {
                self.send_command(RuntimeCommand::ConfirmVoice(edited));
            }
            SpotlightAction::CancelVoice => {
                self.send_command(RuntimeCommand::CancelVoice);
            }
            SpotlightAction::CloseRequested => {}
            SpotlightAction::OpenSettingsRequested => {
                self.active_tab = MainTab::Settings;
                self.open_settings_modal("character");
            }
        }
    }

    /// Persists the current floating core anchor position via `LifecycleActor`.
    pub fn save_capsule_anchor(&mut self) {
        let mut patch = Map::new();
        patch.insert(
            "capsule_anchor_x".into(),
            json!(self.spotlight.anchor_pos.x),
        );
        patch.insert(
            "capsule_anchor_y".into(),
            json!(self.spotlight.anchor_pos.y),
        );
        self.emit_config_patch(patch, false);
    }

    /// Handles a system tray command; returns `true` if the main window should be brought to the foreground.
    pub fn handle_tray_command(
        &mut self,
        cmd: TrayCommand,
        _autostart_backend: Option<&dyn AutoStartBackend>,
    ) -> bool {
        match cmd {
            TrayCommand::WakeHer => {
                self.wake_her();
                false
            }
            TrayCommand::RestHer => {
                self.rest_her();
                false
            }
            TrayCommand::ChatWithHer => {
                if self.spotlight.typing_open {
                    self.spotlight.close_typing();
                } else {
                    self.spotlight.open_typing(std::time::Instant::now());
                }
                false
            }
            TrayCommand::ToggleRecap => {
                self.spotlight.toggle_recap(std::time::Instant::now());
                false
            }
            TrayCommand::ViewWhatSheThinks => {
                self.open_mind_inspector();
                true
            }
            TrayCommand::ViewHerPc => {
                self.open_her_pc();
                true
            }
            TrayCommand::OpenMainWindow => {
                self.open_settings_modal("character");
                true
            }
            TrayCommand::ToggleMouseInvisible(enable) => {
                self.spotlight.appearance.mouse_invisible = enable;
                if self.spotlight.reposition_mode {
                    self.spotlight.set_reposition_mode(false);
                    self.save_capsule_anchor();
                }
                self.emit_config_key("mouse_invisible", json!(enable), false);
                false
            }
            TrayCommand::ToggleRepositionMode => {
                let next = !self.spotlight.reposition_mode;
                self.spotlight.set_reposition_mode(next);
                if !next {
                    self.save_capsule_anchor();
                }
                false
            }
            TrayCommand::ToggleAutoStart(enable) => {
                self.devices.auto_start = enable;
                self.send_command(RuntimeCommand::SetAutoStart {
                    enabled: enable,
                    exe_path: self.exe_path.clone(),
                });
                false
            }
            TrayCommand::ToggleAutoWake(enable) => {
                self.devices.auto_wake = enable;
                self.emit_config_key("auto_wake", json!(enable), false);
                false
            }
            TrayCommand::Quit => {
                self.send_command(RuntimeCommand::Quit);
                false
            }
        }
    }
}

// -- Pure formatting helpers shared with LifecycleActor projection builder --

pub fn humanize_thought_trigger(trigger: &str) -> String {
    let his = his();
    let t = trigger.trim().to_ascii_lowercase();
    if t.is_empty() {
        return his.text(UiKey::InspectorLabelsTrigDefault).into_string();
    }
    match t.as_str() {
        "user" | "voice" | "chat" | "desktop" => {
            his.text(UiKey::InspectorLabelsTrigUser).into_string()
        }
        "going_on" | "idle" | "proactive" | "tick" => {
            his.text(UiKey::InspectorLabelsTrigIdle).into_string()
        }
        "screen" | "vision" | "screenshot" => {
            his.text(UiKey::InspectorLabelsTrigScreen).into_string()
        }
        "audio" | "ambient" | "sound" => his.text(UiKey::InspectorLabelsTrigAudio).into_string(),
        "cold_start" | "first_meet" | "wake" => {
            his.text(UiKey::InspectorLabelsTrigFirstMeet).into_string()
        }
        "phone" | "mobile" => his.text(UiKey::InspectorLabelsTrigPhone).into_string(),
        _ if trigger.chars().any(|c| !c.is_ascii()) => trigger.trim().to_string(),
        _ => his.text(UiKey::InspectorLabelsTrigDefault).into_string(),
    }
}

pub fn humanize_speak_strategy(spoke: bool, strategy: &str) -> String {
    let his = his();
    let s = strategy.trim();
    let s_low = s.to_ascii_lowercase();
    let mapped = match s_low.as_str() {
        "" => String::new(),
        "say" | "speak" | "reply" => his.text(UiKey::InspectorLabelsStratSay).into_string(),
        "quiet" | "silent" | "hold" | "wait" => {
            his.text(UiKey::InspectorLabelsStratQuiet).into_string()
        }
        "gentle" | "soft" => his.text(UiKey::InspectorLabelsStratGentle).into_string(),
        "care" | "warm" => his.text(UiKey::InspectorLabelsStratCare).into_string(),
        "act" | "hands" => his.text(UiKey::InspectorLabelsStratAct).into_string(),
        _ if s.chars().any(|c| !c.is_ascii()) => s.to_string(),
        _ => String::new(),
    };
    match (spoke, mapped.is_empty()) {
        (true, true) => his.text(UiKey::InspectorLabelsSpokePlain).into_string(),
        (true, false) => his.fmt_inspector_labels_spoke_with(&mapped).into_string(),
        (false, true) => his.text(UiKey::InspectorLabelsSilentPlain).into_string(),
        (false, false) => his.fmt_inspector_labels_silent_with(&mapped).into_string(),
    }
}

pub fn humanize_unsaid_reason(reason: &str) -> String {
    let his = his();
    let r = reason.trim();
    match r.to_ascii_lowercase().as_str() {
        "" => his.text(UiKey::InspectorLabelsUnsaidDefault).into_string(),
        "dnd" | "quiet_hours" => his.text(UiKey::InspectorLabelsUnsaidDnd).into_string(),
        "busy" | "focus" | "coding" => his.text(UiKey::InspectorLabelsUnsaidBusy).into_string(),
        "gaming" => his.text(UiKey::InspectorLabelsUnsaidGaming).into_string(),
        "video" | "watching_video" => his.text(UiKey::InspectorLabelsUnsaidVideo).into_string(),
        "interrupted" | "user_speaking" => {
            his.text(UiKey::InspectorLabelsUnsaidInterrupted).into_string()
        }
        _ if r.chars().any(|c| !c.is_ascii()) => r.to_string(),
        _ => his.text(UiKey::InspectorLabelsUnsaidLater).into_string(),
    }
}

fn load_or_default_character(config: &WifeConfig) -> Character {
    if let Ok(ch) = load_character(config) {
        return ch;
    }
    let dir = config.data_dir.join("characters").join("Wife");
    Character {
        id: "Wife".into(),
        name: "Wife".into(),
        address: his().text(UiKey::ProfileDefaultAddress).into_string(),
        initial_address: his().text(UiKey::ProfileDefaultAddress).into_string(),
        intimate_address: his().text(UiKey::ProfileDefaultAddress).into_string(),
        profile: json!({}),
        profile_path: dir.join("character_profile.json"),
        state_dir: dir.join("state"),
        voice_dir: dir.join("voice"),
        primary_language: "ja".into(),
    }
}

fn infer_media_type(explicit: &str, path: &Path) -> String {
    let e = explicit.trim().to_ascii_lowercase();
    if !e.is_empty() {
        return e;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "wav" | "mp3" | "ogg" | "flac" | "m4a" | "aac" | "opus" => "audio".to_string(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" => "image".to_string(),
        _ => String::new(),
    }
}

fn resolve_media_path(raw: &str, base_dir: &Path) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    if p.is_absolute() {
        Some(p)
    } else {
        Some(base_dir.join(p))
    }
}

pub fn extract_event_media(meta: &serde_json::Value, base_dir: &Path) -> (String, Option<PathBuf>) {
    let path_str = [
        "media_path",
        "audio_path",
        "clip_path",
        "screenshot_path",
        "image_path",
    ]
    .iter()
    .find_map(|k| {
        meta.get(*k)
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
    });
    let Some(raw) = path_str else {
        return (String::new(), None);
    };
    let explicit_type = meta
        .get("media_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let resolved = resolve_media_path(raw, base_dir);
    let mtype = resolved
        .as_deref()
        .map(|p| infer_media_type(explicit_type, p))
        .unwrap_or_else(|| explicit_type.trim().to_string());
    (mtype, resolved)
}

pub fn format_timestamp(ts: f64) -> String {
    DateTime::from_timestamp(ts as i64, 0)
        .map(|u| u.with_timezone(&Local).format("%m-%d %H:%M").to_string())
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;
