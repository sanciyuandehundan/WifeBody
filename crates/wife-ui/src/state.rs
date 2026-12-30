//! Headless state and interaction controller for the Wife desktop UI.

use crate::onboarding_modal::{FirstLaunchModalState, FirstLaunchStep, ModelCatalogUiState};
use crate::spotlight::{DesktopMessage, GlassAppearanceSettings, SpotlightAction, SpotlightState};
use crate::theme::ThemePreference;
use crate::tray::{TrayCommand, TrayMenuModel};
use wife_core::home::AppHome;
use wife_services::asr_native::VoiceprintCondition;
use anyhow::{bail, Result};
use chrono::{DateTime, Local};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use wife_core::autostart::{is_enabled_with, set_enabled_with, AutoStartBackend, Win32RunRegistry};
use wife_core::bus::{Bus, Topic};
use wife_core::character::{load_character, Character, CHARACTER_SCHEMA_VERSION};
use wife_core::config::WifeConfig;
use wife_i18n::{his, ErrKey, UiKey};
use wife_mind::db::{now_secs, Database, PreferenceRow};
use wife_mind::emotions::{leaning, Emotions, Leanings, FEELINGS};
use wife_mind::preference_policy::{NudgeLevel, PreferencePolicy};
use wife_mind::threads::{ThreadRecord, Threads};
use wife_services::addon_api::{AddonManifest};
use wife_services::characters::{
    apply_imported_card_to_dir, clear_compile_failure, create_character, default_backchannels,
    import_character_card, load_profile, save_profile, scan_characters, scan_voice_samples,
    switch_character as service_switch_character, CharacterSummary, CreateCharacterRequest,
    VoiceEmotionAsset,
};
use wife_services::her_pc::{HerPcActionRecord, HerPcStatus};
use wife_services::voice_in::{enumerate_wasapi_input_devices, AudioInputDevice};
use wife_services::wasapi_endpoint::{
    enumerate_endpoints, same_bluetooth_headset, AudioEndpointInfo, EndpointDirection,
};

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
        if !p.process_blacklist.is_empty() {
            privacy_owned.push(his.fmt_policy_blocked_apps(&p.process_blacklist.join(", ")).into_string());
        }
        if !p.screen_private_names.is_empty() {
            privacy_owned.push(his.fmt_policy_masked_words(&p.screen_private_names.join(", ")).into_string());
        }
        if p.window_title_redacted {
            privacy_owned.push(his.text(UiKey::PolicyHideTitles).into_string());
        }
        privacy_owned.push(
            his.text(if p.cloud_allowed {
                UiKey::PolicyCloudOn
            } else {
                UiKey::PolicyLocalOn
            })
            .into_string(),
        );
        if p.mic_recordings_enabled {
            privacy_owned.push(his.text(UiKey::PolicyMicRecOn).into_string());
        }
        if !p.location_enabled {
            privacy_owned.push(his.text(UiKey::PolicyLocOff).into_string());
        }
        let privacy_custom = !p.sees_screen
            || !p.screen_text_enabled
            || !p.process_blacklist.is_empty()
            || !p.screen_private_names.is_empty()
            || p.window_title_redacted
            || p.cloud_allowed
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
    pub brains: Vec<wife_services::models_shelf::BrainShelfItem>,
    pub world: Option<(String,String)>,
    pub igpu_snapshot: wife_services::gpu_mem::LiveGpuProcessSnapshot,
    pub gpu_status: BTreeMap<String,bool>,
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
            world:None,
            igpu_snapshot: wife_services::gpu_mem::LiveGpuProcessSnapshot::default(),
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

/// Optional runtime callbacks injected by the host (empty by default for headless unit tests).
#[derive(Default, Clone)]
pub struct UiCallbacks {
    pub on_policy_changed: Option<Arc<dyn Fn(&PreferencePolicy) + Send + Sync>>,
    pub on_ui_language_changed: Option<Arc<dyn Fn(wife_i18n::Lang) + Send + Sync>>,
    pub on_character_switched: Option<Arc<dyn Fn(String) + Send + Sync>>,
    pub on_wake: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_first_meet_greet: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_rest: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_send_text: Option<Arc<dyn Fn(DesktopMessage) + Send + Sync>>,
    pub on_interrupt: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_confirm_voice: Option<Arc<dyn Fn(Option<String>) + Send + Sync>>,
    pub on_cancel_voice: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_push_to_talk: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    pub on_open_her_pc: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_open_clip: Option<Arc<dyn Fn(&Path, &str) + Send + Sync>>,
    pub on_preview_voice: Option<Arc<dyn Fn(&Path) + Send + Sync>>,
    pub on_preview_reference_voice: Option<Arc<dyn Fn(&str, &Path) + Send + Sync>>,
    pub on_preview_draft_clip: Option<Arc<dyn Fn(usize, &Path) + Send + Sync>>,
    pub on_start_voice_analysis: Option<Arc<dyn Fn(&Path) + Send + Sync>>,
    pub on_commit_voice_extraction: Option<Arc<dyn Fn(&Path) + Send + Sync>>,
    pub on_enroll_voiceprint: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_enroll_voiceprint_slot: Option<Arc<dyn Fn(usize, VoiceprintCondition) + Send + Sync>>,
    pub on_clear_voiceprint: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_download_model_slot: Option<Arc<dyn Fn(String, Arc<AtomicBool>) + Send + Sync>>,
    pub on_bluetooth_keepalive_changed: Option<Arc<dyn Fn(bool, &str) + Send + Sync>>,
    pub on_hotkeys_changed: Option<Arc<dyn Fn(&str, &str, &str) + Send + Sync>>,
    pub on_quit: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Deferred host callback actions dispatched after releasing the `WifeUiState` mutex.
/// Never invoke `UiCallbacks` while holding `Mutex<WifeUiState>` to avoid non-reentrant self-deadlock.
#[derive(Debug, Clone)]
pub enum PendingHostAction {
    PolicyChanged(PreferencePolicy),
    UiLanguageChanged(wife_i18n::Lang),
    CharacterSwitched(String),
    Wake,
    FirstMeetGreet,
    Rest,
    SendText(DesktopMessage),
    Interrupt,
    ConfirmVoice(Option<String>),
    CancelVoice,
    OpenHerPc,
    OpenClip {
        path: PathBuf,
        media_type: String,
    },
    PreviewVoice(PathBuf),
    PreviewReferenceVoice {
        emotion: String,
        path: PathBuf,
    },
    PreviewDraftClip {
        index: usize,
        path: PathBuf,
    },
    StartVoiceAnalysis(PathBuf),
    CommitVoiceExtraction(PathBuf),
    EnrollVoiceprint,
    EnrollVoiceprintSlot {
        slot_index: usize,
        condition: VoiceprintCondition,
    },
    ClearVoiceprint,
    DownloadModelSlot {
        slot_id: String,
        cancel: Arc<AtomicBool>,
    },
    BluetoothKeepaliveChanged {
        enabled: bool,
        device: String,
    },
    HotkeysChanged {
        toggle_window: String,
        toggle_mic: String,
        push_to_talk: String,
    },
    Quit,
}

/// Complete headless state machine for the Wife desktop UI.
pub struct WifeUiState {
    pub project_root: PathBuf,
    pub exe_path: PathBuf,
    pub config: WifeConfig,
    pub bus: Bus,
    pub callbacks: UiCallbacks,
    pending_host_actions: Vec<PendingHostAction>,
    pub db_dirty: Arc<AtomicBool>,

    // Navigation state
    pub active_tab: MainTab,
    pub who_is_she_tab: WhoIsSheSubTab,
    pub memory_tab: MemorySubTab,

    // Active companion character and memory store
    pub character: Character,
    pub db: Arc<Database>,
    pub characters: Vec<CharacterSummary>,
    pub voice_assets: Vec<VoiceEmotionAsset>,
    pub editor: CharacterEditorState,
    pub voiceprint: VoiceprintStatus,
    pub cold_start: ColdStartOnboardingState,

    // Live companionship tab state
    pub awake: bool,
    pub days_together: u64,
    pub status_message: String,

    // Memories / dialogue / mood / human-readable thought inspector
    pub dialogue: Vec<DialogueItem>,
    pub dialogue_filter: String,
    pub mood_items: Vec<(String, String)>,
    pub emotion_values: Vec<(String, f64)>,
    pub leanings: Leanings,
    pub memories: Vec<MemoryItem>,
    pub open_threads: Vec<ThreadRecord>,
    pub recent_thoughts: Vec<HumanThoughtEntry>,
    pub recent_unsaid: Vec<UnsaidEntry>,

    // User requirements (SQLite preferences -> live PreferencePolicy)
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
    pub addon_processes: wife_services::addon_api::AddonProcessManager,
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

impl WifeUiState {
    /// Headless initializer that skips probing audio devices or registry (for offline use and unit tests).
    pub fn open_headless(
        project_root: PathBuf,
        exe_path: PathBuf,
        config_override: Option<&Path>,
        bus: Bus,
        autostart_backend: Option<&dyn AutoStartBackend>,
    ) -> Result<Self> {
        let config = WifeConfig::load(&project_root, config_override)?;
        wife_i18n::global().set_his_lang(config.ui_language());
        let character = load_or_create_default_character(&config)?;
        let db = Arc::new(Database::open(character.db_path())?);
        let mut state = Self::from_parts(WifeUiStateParts {
            project_root,
            exe_path,
            config,
            character,
            db,
            bus,
        });
        state.load_device_settings_from_config(autostart_backend);
        state.refresh_all();
        state.refresh_model_catalog_status();
        if state.model_catalog.has_missing_models() {
            state.first_launch.open = true;
            state.first_launch.step = FirstLaunchStep::Models;
            state.first_launch.auto_opened_for_missing_models = true;
            state.modal_mode = ModalMode::FirstLaunch;
        } else {
            state.modal_mode = ModalMode::Closed;
        }
        Ok(state)
    }

    /// Production desktop startup initializer (enumerates live WASAPI audio devices and installed addons).
    pub fn open_desktop(
        project_root: PathBuf,
        exe_path: PathBuf,
        config_override: Option<&Path>,
        bus: Bus,
    ) -> Result<Self> {
        let mut state =
            Self::open_headless(project_root, exe_path, config_override, bus, Some(&Win32RunRegistry))?;
        state.refresh_hardware_devices();
        state.refresh_discovered_addons();
        Ok(state)
    }

    fn from_parts(parts: WifeUiStateParts) -> Self {
        let WifeUiStateParts {
            project_root,
            exe_path,
            config,
            character,
            db,
            bus,
        } = parts;
        Self {
            project_root,
            exe_path,
            config,
            bus,
            callbacks: UiCallbacks::default(),
            pending_host_actions: Vec::new(),
            db_dirty: Arc::new(AtomicBool::new(false)),
            active_tab: MainTab::Companionship,
            who_is_she_tab: WhoIsSheSubTab::Profile,
            memory_tab: MemorySubTab::Dialogue,
            character,
            db,
            characters: Vec::new(),
            voice_assets: Vec::new(),
            editor: CharacterEditorState::default(),
            voiceprint: VoiceprintStatus::default(),
            cold_start: ColdStartOnboardingState::default(),
            awake: false,
            days_together: 1,
            status_message: String::new(),
            dialogue: Vec::new(),
            dialogue_filter: String::new(),
            mood_items: Vec::new(),
            emotion_values: Vec::new(),
            leanings: Leanings::default(),
            memories: Vec::new(),
            open_threads: Vec::new(),
            recent_thoughts: Vec::new(),
            recent_unsaid: Vec::new(),
            requirements: Vec::new(),
            new_requirement_input: String::new(),
            editing_requirement_id: None,
            editing_requirement_buf: String::new(),
            policy: PreferencePolicy::default(),
            policy_summary: PolicySummary::from_policy(&PreferencePolicy::default()),
            inspector_open: false,
            focus_inspector: false,
            voice_work: Default::default(),
            mobile: Default::default(),
            addon_processes: Default::default(),
            devices: DeviceSettings::default(),
            hotkeys_version: 0,
            her_pc_preview: HerPcPreviewState::default(),
            preview_request: None,
            spotlight: SpotlightState::default(),
            theme_pref: ThemePreference::System,
            model_catalog: ModelCatalogUiState::default(),
            first_launch: FirstLaunchModalState::default(),
            wizard_session_id: 0,
            modal_mode: ModalMode::Closed,
            avatar_revision: 0,
            hide_desktop_captions: false,
            hide_desktop_transcripts: false,
        }
    }

    pub fn set_callbacks(&mut self, callbacks: UiCallbacks) {
        self.callbacks = callbacks;
    }

    /// Marks underlying database/runtime state dirty so the desktop UI refreshes on the next safe tick.
    pub fn mark_db_dirty(&self) {
        self.db_dirty.store(true, Ordering::Release);
    }

    /// Reads and clears the database dirty flag.
    pub fn take_db_dirty(&self) -> bool {
        self.db_dirty.swap(false, Ordering::AcqRel)
    }

    /// Queues a host callback action to be dispatched after releasing `Mutex<WifeUiState>`.
    pub fn enqueue_host_action(&mut self, action: PendingHostAction) {
        self.pending_host_actions.push(action);
    }

    pub fn pending_host_action_count(&self) -> usize {
        self.pending_host_actions.len()
    }

    /// Takes all pending host actions and a callback snapshot (release lock before calling `dispatch_host_actions`).
    pub fn take_pending_host_actions(&mut self) -> (UiCallbacks, Vec<PendingHostAction>) {
        (
            self.callbacks.clone(),
            std::mem::take(&mut self.pending_host_actions),
        )
    }

    /// Executes queued host callback actions without holding any `WifeUiState` lock.
    pub fn dispatch_host_actions(callbacks: &UiCallbacks, actions: Vec<PendingHostAction>) {
        for action in actions {
            match action {
                PendingHostAction::PolicyChanged(policy) => {
                    if let Some(ref cb) = callbacks.on_policy_changed {
                        cb(&policy);
                    }
                }
                PendingHostAction::UiLanguageChanged(lang) => {
                    if let Some(ref cb) = callbacks.on_ui_language_changed {
                        cb(lang);
                    }
                }
                PendingHostAction::CharacterSwitched(char_id) => {
                    if let Some(ref cb) = callbacks.on_character_switched {
                        cb(char_id);
                    }
                }
                PendingHostAction::Wake => {
                    if let Some(ref cb) = callbacks.on_wake {
                        cb();
                    }
                }
                PendingHostAction::FirstMeetGreet => {
                    if let Some(ref cb) = callbacks.on_first_meet_greet {
                        cb();
                    }
                }
                PendingHostAction::Rest => {
                    if let Some(ref cb) = callbacks.on_rest {
                        cb();
                    }
                }
                PendingHostAction::SendText(message) => {
                    if let Some(ref cb) = callbacks.on_send_text {
                        cb(message);
                    }
                }
                PendingHostAction::Interrupt => {
                    if let Some(ref cb) = callbacks.on_interrupt {
                        cb();
                    }
                }
                PendingHostAction::ConfirmVoice(edited) => {
                    if let Some(ref cb) = callbacks.on_confirm_voice {
                        cb(edited);
                    }
                }
                PendingHostAction::CancelVoice => {
                    if let Some(ref cb) = callbacks.on_cancel_voice {
                        cb();
                    }
                }
                PendingHostAction::OpenHerPc => {
                    if let Some(ref cb) = callbacks.on_open_her_pc {
                        cb();
                    }
                }
                PendingHostAction::OpenClip { path, media_type } => {
                    if let Some(ref cb) = callbacks.on_open_clip {
                        cb(&path, &media_type);
                    }
                }
                PendingHostAction::PreviewVoice(path) => {
                    if let Some(ref cb) = callbacks.on_preview_voice {
                        cb(&path);
                    }
                }
                PendingHostAction::PreviewReferenceVoice { emotion, path } => {
                    if let Some(ref cb) = callbacks.on_preview_reference_voice {
                        cb(&emotion, &path);
                    }
                }
                PendingHostAction::PreviewDraftClip { index, path } => {
                    if let Some(ref cb) = callbacks.on_preview_draft_clip {
                        cb(index, &path);
                    }
                }
                PendingHostAction::StartVoiceAnalysis(dir) => {
                    if let Some(ref cb) = callbacks.on_start_voice_analysis {
                        cb(&dir);
                    }
                }
                PendingHostAction::CommitVoiceExtraction(dir) => {
                    if let Some(ref cb) = callbacks.on_commit_voice_extraction {
                        cb(&dir);
                    }
                }
                PendingHostAction::EnrollVoiceprint => {
                    if let Some(ref cb) = callbacks.on_enroll_voiceprint {
                        cb();
                    }
                }
                PendingHostAction::EnrollVoiceprintSlot {
                    slot_index,
                    condition,
                } => {
                    if let Some(ref cb) = callbacks.on_enroll_voiceprint_slot {
                        cb(slot_index, condition);
                    } else if let Some(ref cb) = callbacks.on_enroll_voiceprint {
                        cb();
                    }
                }
                PendingHostAction::ClearVoiceprint => {
                    if let Some(ref cb) = callbacks.on_clear_voiceprint {
                        cb();
                    }
                }
                PendingHostAction::DownloadModelSlot { slot_id, cancel } => {
                    if let Some(ref cb) = callbacks.on_download_model_slot {
                        cb(slot_id, cancel);
                    }
                }
                PendingHostAction::BluetoothKeepaliveChanged { enabled, device } => {
                    if let Some(ref cb) = callbacks.on_bluetooth_keepalive_changed {
                        cb(enabled, &device);
                    }
                }
                PendingHostAction::HotkeysChanged {
                    toggle_window,
                    toggle_mic,
                    push_to_talk,
                } => {
                    if let Some(ref cb) = callbacks.on_hotkeys_changed {
                        cb(&toggle_window, &toggle_mic, &push_to_talk);
                    }
                }
                PendingHostAction::Quit => {
                    if let Some(ref cb) = callbacks.on_quit {
                        cb();
                    }
                }
            }
        }
    }

    /// Convenience helper for headless tests holding exclusive `&mut WifeUiState` without a mutex.
    pub fn drain_and_dispatch_host_actions(&mut self) {
        let (callbacks, actions) = self.take_pending_host_actions();
        if !actions.is_empty() {
            Self::dispatch_host_actions(&callbacks, actions);
        }
    }

    pub fn start_voice_analysis(&mut self) {
        let dir = self.active_voice_dir();
        self.enqueue_host_action(PendingHostAction::StartVoiceAnalysis(dir));
    }

    pub fn commit_voice_extraction(&mut self) {
        let dir = self.active_voice_dir();
        self.enqueue_host_action(PendingHostAction::CommitVoiceExtraction(dir));
    }

    pub fn preview_voice(&mut self, path: &Path) {
        self.enqueue_host_action(PendingHostAction::PreviewVoice(path.to_path_buf()));
    }

    pub fn preview_reference_voice(&mut self, emotion: &str, path: &Path) {
        self.enqueue_host_action(PendingHostAction::PreviewReferenceVoice {
            emotion: emotion.to_string(),
            path: path.to_path_buf(),
        });
    }

    pub fn preview_draft_clip(&mut self, index: usize, path: &Path) {
        self.enqueue_host_action(PendingHostAction::PreviewDraftClip {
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
        let mut config = self.config.clone();
        config.set_ui_language(lang);
        config.save()?;
        self.config = config;
        wife_i18n::global().set_his_lang(lang);
        self.enqueue_host_action(PendingHostAction::UiLanguageChanged(lang));
        self.policy_summary = PolicySummary::from_policy(&self.policy);
        self.refresh_characters_list();
        self.refresh_memories_and_dialogue();
        self.refresh_voice_assets();
        self.refresh_mind_inspector();
        Ok(())
    }

    // -- Sync data from disk and SQLite --

    pub fn refresh_all(&mut self) {
        self.refresh_characters_list();
        self.sync_editor_from_character();
        self.refresh_voice_assets();
        self.refresh_voiceprint_status();
        self.refresh_memories_and_dialogue();
        self.refresh_mind_inspector();
        self.refresh_requirements();
        self.sync_cold_start_state();
    }

    pub fn refresh_characters_list(&mut self) {
        let chars_dir = self.config.data_dir.join("characters");
        self.characters = scan_characters(&chars_dir, &self.project_root).unwrap_or_default();
    }

    pub fn active_voice_dir(&self)->PathBuf{
        wife_services::runtime::resolve_active_voice_dir(&self.character.voice_dir,&self.character.id)
    }
    pub fn refresh_voice_assets(&mut self) {
        self.voice_assets = scan_voice_samples(&self.active_voice_dir());
    }

    /// Desktop counts and clears only its own templates; phone samples are managed by the paired phone.
    fn desktop_voiceprints(&self) -> Result<Vec<PathBuf>> {
        let mut paths = Vec::new();
        let native = wife_services::asr_native::NativeAsrPaths::from_base_dir(&self.project_root);
        for dir in [self.voiceprint_dir(), native.speaker_dir] {
            if !dir.is_dir() {
                continue;
            }
            for entry in std::fs::read_dir(dir)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_file()
                    && path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("npy"))
                {
                    paths.push(path);
                }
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

    pub fn voiceprint_dir(&self) -> PathBuf {
        self.config.data_dir.join("voiceprint")
    }

    /// Syncs cold-start onboarding progress: whether this is the first meeting and how many voiceprint utterances are collected.
    pub fn sync_cold_start_state(&mut self) {
        let has_first_met_kv = self.db.get_kv("first_met_at").is_some();
        let has_greeted_kv = self
            .db
            .get_kv("cold_start_first_greeted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let persisted_vp_count = self
            .db
            .get_kv("auto_voiceprint_collected")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let had_any_talk = !self.dialogue.is_empty() || has_first_met_kv || has_greeted_kv;
        self.cold_start.is_first_meet = !had_any_talk;
        if has_greeted_kv || !self.dialogue.is_empty() {
            self.cold_start.first_meet_greet_triggered = true;
        }
        self.cold_start.auto_voiceprint_collected = self
            .cold_start
            .auto_voiceprint_collected
            .max(persisted_vp_count)
            .max(self.voiceprint.sample_count)
            .min(self.cold_start.auto_voiceprint_target);
    }

    pub fn sync_editor_from_character(&mut self) {
        let p = &self.character.profile;
        let notes = p.get("user_notes");
        self.editor.name = self.character.name.clone();
        self.editor.address = self.character.address.clone();
        self.editor.primary_language = crate::profile::language(&self.character.primary_language).into();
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

    pub fn refresh_memories_and_dialogue(&mut self) {
        let base_dir = self.character.state_dir.clone();
        let evs = self.db.events(Some(&["user", "self"]), 0, 0.0, 200, None);
        self.dialogue = evs
            .into_iter()
            .map(|e| {
                let (media_type, media_path) = extract_event_media(&e.meta, &base_dir);
                let display_text = if e.kind == "self" {
                    e.meta
                        .get("subtitle")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_string)
                        .unwrap_or(e.text)
                } else {
                    e.text
                };
                DialogueItem {
                    id: e.id,
                    at: e.at,
                    time_label: format_timestamp(e.at),
                    is_user: e.kind == "user",
                    speaker: if e.kind == "user" {
                        his().text(UiKey::MainMe).into_string()
                    } else if !e.speaker.trim().is_empty() && e.speaker != self.character.name {
                        e.speaker
                    } else {
                        self.display_character_name().to_string()
                    },
                    text: display_text,
                    media_type,
                    media_path,
                }
            })
            .collect();

        self.days_together = compute_days_together(&self.db);

        let lean = leaning(&self.character.profile["runtime_persona"]);
        self.leanings = lean.clone();
        let emotions = Emotions::new(
            Arc::clone(&self.db),
            Arc::new(|| true),
            Arc::new(move || lean.clone()),
        );
        self.mood_items = emotions.mood(None);
        let vals = emotions.values(None);
        let mut sorted: Vec<(String, f64)> = FEELINGS
            .iter()
            .map(|&f| (f.to_string(), *vals.get(f).unwrap_or(&0.0)))
            .collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.emotion_values = sorted;

        self.memories = load_active_memories(&self.db, &base_dir, 120);

        let tz_secs = Local::now().offset().local_minus_utc();
        let threads = Threads::new(Arc::clone(&self.db), tz_secs);
        self.open_threads = threads.open_threads(30);
    }

    /// Refreshes the human-readable thought inspector view (newest first, triggers and strategies localized).
    pub fn refresh_mind_inspector(&mut self) {
        let rows = self.db.thoughts(12);
        self.recent_thoughts = rows
            .into_iter()
            .rev()
            .map(|r| HumanThoughtEntry {
                id: r.id,
                time_label: format_timestamp(r.at),
                trigger_label: humanize_thought_trigger(&r.trigger),
                spoke_label: humanize_speak_strategy(r.speak != 0, &r.strategy),
                inner_thought: r.inner_thought.trim().to_string(),
                interpretation: r.interpretation.trim().to_string(),
                reply_summary: r.reply.trim().to_string(),
                next_seed: r.next_seed.trim().to_string(),
                raw: r.raw,
            })
            .collect();

        self.recent_unsaid = load_recent_unsaid(&self.db, 8);
    }

    /// Shows only thoughts from the current turn; database history stays separate in the inspector.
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

    // -- User requirements loop (SQLite preferences -> PreferencePolicy -> Bus/Callback) --

    pub fn refresh_requirements(&mut self) {
        self.requirements = self.db.active_preferences();
        self.db.configure_desktop(&self.config);
        self.policy = PreferencePolicy::from_db(&self.db);
        self.policy_summary = PolicySummary::from_policy(&self.policy);
        self.her_pc_preview.allowed = self.policy.her_life_enabled && self.policy.her_pc_enabled;
    }

    pub(crate) fn notify_policy_updated(&mut self) {
        self.enqueue_host_action(PendingHostAction::PolicyChanged(self.policy.clone()));
        if let Ok(val) = serde_json::to_value(&self.policy) {
            self.bus.post(
                Topic::Notify,
                json!({
                    "kind": "policy_updated",
                    "policy": val,
                }),
            );
        }
    }

    pub fn add_requirement(&mut self, text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let ok = self.db.add_preference(trimmed, None, None, None);
        if ok {
            self.refresh_requirements();
            self.notify_policy_updated();
            self.status_message = his().text(UiKey::MainRuleSavedWait).into_string();
        }
        ok
    }

    pub fn update_requirement(&mut self, id: i64, new_text: &str) -> bool {
        let ok = self.db.update_preference(id, new_text);
        if ok {
            self.editing_requirement_id = None;
            self.editing_requirement_buf.clear();
            self.refresh_requirements();
            self.notify_policy_updated();
            self.status_message = his().text(UiKey::MainRuleUpdatedWait).into_string();
        }
        ok
    }

    pub fn decide_requirement(&mut self,row:&PreferenceRow,accept:bool){
        let changed=self.db.decide_settings(row,accept);
        self.refresh_requirements();
        if changed{
            self.notify_policy_updated();
        }
        self.status_message=his().text(match (changed,accept){
            (false,_)=>UiKey::MainRuleChangedNotice,
            (true,true)=>UiKey::MainRuleConfirmedNotice,
            (true,false)=>UiKey::MainRuleKeptNotice,
        }).into_string();
    }

    pub fn retry_requirement(&mut self, id: i64) {
        if self.db.retry_requirement(id) {
            self.refresh_requirements();
            self.notify_policy_updated();
            self.status_message = his().text(UiKey::MainRuleRetrySent).into_string();
        }
    }

    pub fn remove_requirement(&mut self, id: i64) -> bool {
        let ok = self.db.deactivate_preference(id);
        if ok {
            if self.editing_requirement_id == Some(id) {
                self.editing_requirement_id = None;
                self.editing_requirement_buf.clear();
            }
            self.refresh_requirements();
            self.notify_policy_updated();
            self.status_message = his().text(UiKey::MainRuleRemoved).into_string();
        }
        ok
    }

    // -- Character switching, profile persistence, and voiceprints --

    pub fn switch_character(&mut self, char_dir: &Path) -> Result<()> {
        let switched = service_switch_character(&mut self.config, char_dir)?;
        let db = Arc::new(Database::open(switched.db_path())?);
        self.voice_work.stop();
        self.voice_work.clear_draft();
        self.voice_work.preview_text.clear();
        self.spotlight.reset_for_character();
        self.dialogue_filter.clear();
        self.new_requirement_input.clear();
        self.editing_requirement_buf.clear();
        self.her_pc_preview = HerPcPreviewState::default();
        self.preview_request = None;
        self.pending_host_actions.retain(|action| !matches!(action,
            PendingHostAction::SendText(_) | PendingHostAction::ConfirmVoice(_) | PendingHostAction::CancelVoice |
            PendingHostAction::Interrupt | PendingHostAction::FirstMeetGreet |
            PendingHostAction::OpenHerPc | PendingHostAction::OpenClip { .. } |
            PendingHostAction::PreviewVoice(_) | PendingHostAction::PreviewReferenceVoice { .. } |
            PendingHostAction::PreviewDraftClip { .. } | PendingHostAction::StartVoiceAnalysis(_) |
            PendingHostAction::CommitVoiceExtraction(_)
        ));
        self.character = switched;
        self.db = db;
        self.reset_first_launch_draft();
        self.editing_requirement_id = None;
        self.cold_start = ColdStartOnboardingState::default();
        self.refresh_all();
        let new_id = self.character.id.clone();
        self.enqueue_host_action(PendingHostAction::CharacterSwitched(new_id));
        self.notify_policy_updated();
        self.status_message = his()
            .fmt_main_switched_to(self.display_character_name())
            .into_string();
        Ok(())
    }

    pub fn create_and_switch_character(
        &mut self,
        name: &str,
        husband_address: &str,
        primary_language: &str,
        profile_text: &str,
        scenario: &str,
    ) -> Result<CharacterSummary> {
        if name.trim().is_empty() {
            bail!("{}", his().text(UiKey::ProfileNeedName));
        }
        let chars_dir = self.config.data_dir.join("characters");
        let summary = create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &self.project_root,
            name,
            husband_address,
            primary_language,
            character_profile: profile_text,
            scenario,
        })?;
        self.switch_character(&summary.dir)?;
        self.editor.creating_new = false;
        self.editor.new_name.clear();
        self.editor.new_profile.clear();
        self.editor.new_scenario.clear();
        Ok(summary)
    }

    /// Saves the unified 4-field character profile from UI Settings (`Name`, `How she calls you`,
    /// `Personality & Speech`, `Relationship & Vibe`) without ever calling `PersonaDraft::merge`
    /// or overwriting compiled pure-Japanese `runtime_persona` fields on disk.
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
        self.save_character_edits_inner(false)
    }

    pub fn save_character_edits(&mut self) -> Result<()> {
        let persona_modified =
            self.editor.persona != crate::profile::PersonaDraft::load(&self.character.profile);
        self.save_character_edits_inner(persona_modified)
    }

    fn save_character_edits_inner(&mut self, merge_explicit_persona: bool) -> Result<()> {
        let char_dir = self
            .character
            .profile_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.config.data_dir.join("characters").join(&self.character.id));
        let mut profile = load_profile(&char_dir)?;
        let Some(obj) = profile.as_object_mut() else {
            bail!("{}", his().text(UiKey::ProfileCardFormatError));
        };
        let prev_personality = obj
            .get("user_notes")
            .and_then(|n| n.get("personality"))
            .and_then(|v| v.as_str())
            .or_else(|| obj.get("character_profile").and_then(|v| v.as_str()))
            .unwrap_or("")
            .trim()
            .to_string();
        let prev_scenario = obj
            .get("user_notes")
            .and_then(|n| n.get("scenario"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let had_user_notes = !prev_personality.is_empty() || !prev_scenario.is_empty();
        let already_needs_compile = obj
            .get("needs_card_compile")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let name = self.editor.name.trim();
        let addr = self.editor.address.trim();
        let notes_personality = self.editor.profile_summary.trim();
        let notes_scenario = self.editor.scenario.trim();
        let lang = crate::profile::language(&self.editor.primary_language);

        obj.insert("schema_version".into(), json!(CHARACTER_SCHEMA_VERSION));
        obj.insert("her_lang".into(), json!(lang));
        if lang != self.character.primary_language
            && obj.get("backchannel_lines") == Some(&json!(default_backchannels(&self.character.primary_language)))
        {
            obj.insert("backchannel_lines".into(), json!(default_backchannels(lang)));
        }

        // Persist user's original editable notes in user_notes only when present or newly written
        // (preserving handcrafted/imported Schema v6 cards that intentionally have no user_notes).
        obj.remove("character_profile");
        let notes_changed = notes_personality != prev_personality || notes_scenario != prev_scenario;
        if had_user_notes || !notes_personality.is_empty() || !notes_scenario.is_empty() {
            obj.insert(
                "user_notes".into(),
                json!({
                    "personality": notes_personality,
                    "scenario": notes_scenario,
                }),
            );
        }

        let identity_changed = (!name.is_empty() && name != self.character.name)
            || (!addr.is_empty() && addr != self.character.address);
        // Only trigger LLM card compilation when user notes changed, OR when name/address changed
        // on a note-driven / not-yet-compiled card (never wiping handcrafted cards on rename-only).
        if notes_changed || ((had_user_notes || already_needs_compile) && identity_changed) {
            obj.insert("needs_card_compile".into(), json!(true));
            clear_compile_failure(&char_dir);
        }

        if let Some(displays) = obj.get_mut("ui_display").and_then(|v| v.as_object_mut()) {
            for display in displays.values_mut() {
                if !name.is_empty() && display["name"] == self.character.name {
                    display["name"] = json!(name);
                }
                if !notes_personality.is_empty() && notes_changed {
                    display["summary"] = json!(notes_personality);
                } else if merge_explicit_persona
                    && display["summary"].is_string()
                    && display["summary"] == self.character.profile["runtime_persona"]["summary"]
                {
                    display["summary"] = json!(self.editor.persona.summary.trim());
                }
            }
        }

        let rp = obj
            .entry("runtime_persona".to_string())
            .or_insert_with(|| json!({}));
        if let Some(rp_obj) = rp.as_object_mut() {
            if !name.is_empty() {
                rp_obj.insert("character_name".into(), json!(name));
            }
            if !addr.is_empty() && addr != self.character.address {
                for key in ["initial_address", "intimate_address"] {
                    if rp_obj.get(key).and_then(|v| v.as_str()) == Some(self.character.address.as_str()) {
                        rp_obj.insert(key.into(), json!(addr));
                    }
                }
                rp_obj.insert("husband_address".into(), json!(addr));
            }
            if merge_explicit_persona {
                self.editor.persona.merge(rp_obj)?;
            }
        } else { bail!("{}", his().text(UiKey::ProfilePersonaFormatError)); }

        let avatar_src = self.editor.avatar_path_input.trim();
        if !avatar_src.is_empty() {
            let src_path = PathBuf::from(avatar_src);
            let dst_path = char_dir.join("state").join("avatar.png");
            if src_path.is_file() && src_path != dst_path {
                if let Some(parent) = dst_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                image::open(&src_path)?.save(&dst_path)?;
            }
        }

        save_profile(&char_dir, &profile)?;
        self.character = load_character(&self.config)?;
        self.refresh_all();
        if self.first_launch.draft.created {
            self.first_launch.draft.name = self.editor.name.clone();
            self.first_launch.draft.address = self.editor.address.clone();
            self.first_launch.draft.personality = self.editor.profile_summary.clone();
            self.first_launch.draft.scenario = self.editor.scenario.clone();
        }
        self.enqueue_host_action(PendingHostAction::CharacterSwitched(self.character.id.clone()));
        self.notify_policy_updated();
        self.status_message = his().text(UiKey::MainProfileSaved).into_string();
        Ok(())
    }

    /// Imports a Schema v6 JSON card directly (complete pure-JA sets `needs_card_compile = false`;
    /// incomplete or legacy non-JA stages `user_notes` with `needs_card_compile = true`).
    pub fn import_character_card_json(
        &mut self,
        raw_json: &str,
        replace_active: bool,
        avatar_data_url: Option<&str>,
    ) -> Result<()> {
        if replace_active {
            let char_dir = self
                .character
                .profile_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| self.config.data_dir.join("characters").join(&self.character.id));
            apply_imported_card_to_dir(&char_dir, raw_json)?;
            if let Some(url) = avatar_data_url.filter(|s| !s.trim().is_empty()) {
                let _ = self.save_uploaded_avatar_data_url(url, "active");
            }
            self.character = load_character(&self.config)?;
            self.refresh_all();
            self.enqueue_host_action(PendingHostAction::CharacterSwitched(self.character.id.clone()));
            self.notify_policy_updated();
            self.status_message = his().text(UiKey::MainProfileSaved).into_string();
            return Ok(());
        }
        let chars_dir = self.config.data_dir.join("characters");
        let summary = import_character_card(&chars_dir, &self.project_root, raw_json)?;
        let mut saved_avatar_path = String::new();
        if !self.first_launch.draft.created {
            let dst = summary.dir.join("state").join("avatar.png");
            if let Some(url) = avatar_data_url.filter(|s| !s.trim().is_empty()) {
                if Self::save_data_url_to_avatar_file(url, &dst).is_ok() {
                    saved_avatar_path = dst.display().to_string();
                    self.avatar_revision = self.avatar_revision.wrapping_add(1);
                }
            } else {
                let avatar_src = self.first_launch.draft.avatar_path.trim().to_string();
                if !avatar_src.is_empty() {
                    let src = PathBuf::from(&avatar_src);
                    if src.is_file() && src != dst {
                        if let Some(parent) = dst.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        image::open(&src)?.save(&dst)?;
                        saved_avatar_path = dst.display().to_string();
                        self.avatar_revision = self.avatar_revision.wrapping_add(1);
                    }
                }
            }
        }
        self.switch_character(&summary.dir)?;
        self.first_launch.draft.name = self.editor.name.clone();
        self.first_launch.draft.address = self.editor.address.clone();
        self.first_launch.draft.primary_language = "ja".to_string();
        self.first_launch.draft.personality = self.editor.profile_summary.clone();
        self.first_launch.draft.scenario = self.editor.scenario.clone();
        self.first_launch.draft.avatar_path = saved_avatar_path;
        self.first_launch.draft.created = true;
        self.refresh_characters_list();
        Ok(())
    }

    pub fn enroll_voiceprint(&mut self) {
        self.voiceprint.recording = true;
        self.enqueue_host_action(PendingHostAction::EnrollVoiceprint);
        self.status_message = his().text(UiKey::VoiceUiVoiceprintPrompt).into_string();
    }

    pub fn enroll_voiceprint_slot(&mut self, slot_index: usize, condition: VoiceprintCondition) {
        self.first_launch.vp.current_index = slot_index;
        self.first_launch.vp.start_recording_current();
        self.voiceprint.recording = true;
        self.enqueue_host_action(PendingHostAction::EnrollVoiceprintSlot {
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
            self.enqueue_host_action(PendingHostAction::DownloadModelSlot {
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

    fn save_data_url_to_avatar_file(data_url: &str, dst: &Path) -> Result<()> {
        use base64::Engine;
        let b64 = data_url
            .split_once(',')
            .map(|(_, rest)| rest)
            .unwrap_or(data_url)
            .trim();
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64)?;
        let img = image::load_from_memory(&bytes)?;
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        img.save(dst)?;
        Ok(())
    }

    pub fn reset_first_launch_draft(&mut self) {
        self.first_launch.draft = crate::onboarding_modal::BlankCanvasCharacterDraft::blank();
        self.wizard_session_id = self.wizard_session_id.wrapping_add(1);
    }

    /// Creates a new companion from the blank-canvas draft (including copying user-uploaded avatar if chosen).
    pub fn commit_blank_canvas_draft(&mut self) -> Result<()> {
        self.commit_blank_canvas_draft_with_avatar(None)
    }

    /// Creates a new companion from the blank-canvas draft and writes any inline uploaded
    /// avatar data URL strictly into the newly created character's `state/avatar.png` after
    /// creation succeeds (never mutating the previous active character's avatar).
    pub fn commit_blank_canvas_draft_with_avatar(
        &mut self,
        avatar_data_url: Option<&str>,
    ) -> Result<()> {
        let draft = self.first_launch.draft.clone();
        let summary = self.create_and_switch_character(
            &draft.name,
            &draft.address,
            &draft.primary_language,
            &draft.personality,
            &draft.scenario,
        )?;
        let mut final_avatar_path = String::new();
        let dst = summary.dir.join("state").join("avatar.png");
        if let Some(url) = avatar_data_url.filter(|s| !s.trim().is_empty()) {
            if Self::save_data_url_to_avatar_file(url, &dst).is_ok() {
                final_avatar_path = dst.display().to_string();
                self.avatar_revision = self.avatar_revision.wrapping_add(1);
            }
        } else if !draft.created {
            let avatar_src = draft.avatar_path.trim();
            if !avatar_src.is_empty() {
                let src = PathBuf::from(avatar_src);
                if src.is_file() && src != dst {
                    if let Some(parent) = dst.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    image::open(&src)?.save(&dst)?;
                    final_avatar_path = dst.display().to_string();
                    self.avatar_revision = self.avatar_revision.wrapping_add(1);
                } else if dst.is_file() {
                    final_avatar_path = dst.display().to_string();
                }
            }
        }
        self.first_launch.draft = draft;
        self.first_launch.draft.avatar_path = final_avatar_path;
        self.first_launch.draft.created = true;
        self.refresh_characters_list();
        Ok(())
    }

    pub(crate) fn save_config_logged(&mut self, context: &'static str) {
        if let Err(err) = self.config.save() {
            tracing::warn!(context, error = %err, "failed to persist wife config");
            self.status_message = his().fmt_error_config_save(&err.to_string()).into_string();
        }
    }

    /// Completes the First-Launch modal and reveals the warm liquid-glass floating avatar strip.
    pub fn complete_first_launch_and_reveal_avatar(&mut self) {
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.modal_mode = ModalMode::Closed;
        self.config
            .values
            .insert("first_launch_completed".into(), json!(true));
        self.save_config_logged("complete_first_launch");
        self.spotlight.visible = true;
        self.spotlight.close_typing();
    }

    pub fn open_settings_modal(&mut self, tab: &str) {
        let t = if tab.trim().is_empty() {
            "character".to_string()
        } else {
            tab.trim().to_string()
        };
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.modal_mode = ModalMode::Settings { tab: t };
        crate::settings::refresh(self);
    }

    pub fn open_first_launch_modal(&mut self, step: FirstLaunchStep) {
        self.first_launch.open_at(step);
        self.reset_first_launch_draft();
        self.modal_mode = ModalMode::FirstLaunch;
        self.refresh_model_catalog_status();
    }

    pub fn close_modal(&mut self) {
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.inspector_open = false;
        self.her_pc_preview.open = false;
        self.modal_mode = ModalMode::Closed;
        self.mobile.leave_settings();
    }

    pub fn is_modal_open(&self) -> bool {
        !matches!(self.modal_mode, ModalMode::Closed)
    }

    /// Saves a cropped avatar image from a data URL (`data:image/png;base64,...`) directly into
    /// either the active character's `state/avatar.png` or the blank-canvas wizard draft cache.
    pub fn save_uploaded_avatar_data_url(&mut self, data_url: &str, target: &str) -> Result<PathBuf> {
        use base64::Engine;
        let b64 = data_url
            .split_once(',')
            .map(|(_, rest)| rest)
            .unwrap_or(data_url)
            .trim();
        let bytes = base64::engine::general_purpose::STANDARD.decode(b64)?;
        let img = image::load_from_memory(&bytes)?;
        let dst = if target == "wizard" && !self.first_launch.draft.created {
            let cache_dir = AppHome::from_root(&self.project_root).cache_dir();
            std::fs::create_dir_all(&cache_dir)?;
            let path = cache_dir.join("wizard_avatar_draft.png");
            img.save(&path)?;
            self.first_launch.draft.avatar_path = path.display().to_string();
            path
        } else {
            let dst = self.character.state_dir.join("avatar.png");
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)?;
            }
            img.save(&dst)?;
            if target == "wizard" {
                self.first_launch.draft.avatar_path = dst.display().to_string();
            }
            self.refresh_characters_list();
            dst
        };
        self.avatar_revision = self.avatar_revision.wrapping_add(1);
        Ok(dst)
    }

    pub fn set_theme_preference(&mut self, pref: ThemePreference) {
        self.theme_pref = pref;
        self.config
            .values
            .insert("theme_mode".into(), json!(pref.as_config_str()));
        self.save_config_logged("set_theme_preference");
    }

    pub fn clear_voiceprint(&mut self) -> Result<()> {
        for path in self.desktop_voiceprints()? {
            std::fs::remove_file(path)?;
        }
        self.voiceprint.recording = false;
        self.voiceprint.sample_count = 0;
        self.first_launch.vp.reset();
        self.cold_start.auto_voiceprint_collected = 0;
        self.cold_start.counted_utterances.clear();
        self.db.set_kv("auto_voiceprint_collected", &json!(0));
        self.enqueue_host_action(PendingHostAction::ClearVoiceprint);
        self.status_message = his().text(UiKey::VoiceUiVoiceprintCleared).into_string();
        Ok(())
    }

    // -- Cold start: mandatory first-meet greeting + automatic early voiceprint capture --

    /// On first wake (`wake_her` or `Topic::Notify {"status": "awake"}`), records the first-met timestamp
    /// and emits the proactive first-meet greeting trigger if she has never spoken before.
    pub fn trigger_first_meet_greeting_if_needed(&mut self) -> bool {
        if !self.cold_start.is_first_meet || self.cold_start.first_meet_greet_triggered {
            return false;
        }
        self.cold_start.first_meet_greet_triggered = true;
        let now = now_secs();
        if self.db.get_kv("first_met_at").is_none() {
            self.db.set_kv("first_met_at", &json!(now));
        }
        self.db.set_kv("cold_start_first_greeted", &json!(true));

        self.enqueue_host_action(PendingHostAction::FirstMeetGreet);
        self.bus.post(
            Topic::Notify,
            json!({
                "kind": "cold_start_first_meet_wake",
                "character_id": self.character.id,
                "must_speak": true,
            }),
        );
        self.status_message = his()
            .fmt_main_first_meet_preparing(self.display_character_name())
            .into_string();
        true
    }

    /// Auto-enrolls voiceprint from the first 3 valid spoken utterances without entering Settings.
    /// Never reports completion until a real `.npy` voiceprint template exists on disk.
    pub fn record_user_voice_for_auto_voiceprint(&mut self, utterance: &str) -> bool {
        if !self.policy.voiceprint_check { return false; }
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
        self.db.set_kv("auto_voiceprint_collected", &json!(next));

        self.refresh_voiceprint_status();
        let real_templates = self.voiceprint.sample_count;
        // Avoid triggering a redundant 4th manual enroll when the runtime has already persisted `.npy` templates.
        let already_persisted_enough = real_templates >= self.cold_start.auto_voiceprint_target
            || (self.cold_start.voiceprint_ready() && real_templates > 0);
        if !already_persisted_enough {
            self.enqueue_host_action(PendingHostAction::EnrollVoiceprint);
        }
        self.bus.post(
            Topic::Notify,
            json!({
                "kind": "auto_voiceprint_capture",
                "sample_index": next,
                "target": self.cold_start.auto_voiceprint_target,
            }),
        );
        if self.cold_start.voiceprint_ready() && real_templates > 0 {
            self.status_message = his()
                .fmt_main_vp_auto_done(real_templates as u32)
                .into_string();
        } else if self.cold_start.voiceprint_ready() {
            self.status_message = his()
                .fmt_main_vp_auto_recognizing(&next.to_string(), &self.cold_start.auto_voiceprint_target.to_string())
                .into_string();
        } else {
            self.status_message = his()
                .fmt_main_vp_auto_progress(real_templates as u32, &next.to_string(), &self.cold_start.auto_voiceprint_target.to_string())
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
        if let Some(ep) = wife_services::wasapi_endpoint::unique_output(&outputs, &self.devices.selected_output_device) {
            self.devices.selected_output_device = ep.id.clone();
        }
        self.devices.output_devices = outputs;
        self.devices.input_devices = inputs;
    }

    pub fn refresh_discovered_addons(&mut self) {
        self.devices.discovered_addons = wife_services::addon_api::desktop_addons(&self.config);
        self.addon_processes.set_wife_root(self.project_root.clone());
    }

    /// Writes audio devices, volume, and hotkeys to config.
    pub fn save_device_settings(
        &mut self,
        autostart_backend: Option<&dyn AutoStartBackend>,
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

        let dp = &mut self.devices;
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

        let v = &mut self.config.values;
        v.insert("audio_output_device".into(), json!(dp.selected_output_device.trim()));
        v.insert("audio_input_device".into(), json!(dp.selected_input_device.trim()));
        v.insert("tts_output_volume_percent".into(), json!(dp.tts_output_volume_percent));
        v.insert("bluetooth_always_listen".into(), json!(dp.bluetooth_always_listen));
        v.insert("auto_wake".into(), json!(dp.auto_wake));
        v.insert("hotkey_toggle_window".into(), json!(new_toggle_win));
        v.insert("hotkey_type_focus".into(), json!(new_type_focus));
        v.insert("hotkey_toggle_recap".into(), json!(new_toggle_recap));
        v.insert("hotkey_toggle_mic".into(), json!(new_toggle_mic));
        v.insert("hotkey_push_to_talk".into(), json!(new_ptt));
        v.insert("spotlight_pinned".into(), json!(dp.spotlight_pinned));
        v.insert(
            "show_inner_thought".into(),
            json!(self.spotlight.show_inner_thought),
        );
        v.insert("theme_mode".into(), json!(self.theme_pref.as_config_str()));
        v.insert("glass_idle_opacity".into(), json!(self.spotlight.appearance.idle_opacity));
        v.insert("glass_active_opacity".into(), json!(self.spotlight.appearance.active_opacity));
        v.insert("her_text_opacity".into(), json!(self.spotlight.appearance.her_text_opacity));
        v.insert("glass_blur_px".into(), json!(self.spotlight.appearance.glass_blur));
        v.insert(
            "glass_collapse_delay_secs".into(),
            json!(self.spotlight.appearance.collapse_delay_secs),
        );
        v.insert("avatar_size_px".into(), json!(self.spotlight.appearance.avatar_size));
        v.insert(
            "mouse_invisible".into(),
            json!(self.spotlight.appearance.mouse_invisible),
        );
        v.insert(
            "capsule_anchor_x".into(),
            json!(self.spotlight.anchor_pos.x),
        );
        v.insert(
            "capsule_anchor_y".into(),
            json!(self.spotlight.anchor_pos.y),
        );

        self.config.save()?;
        self.spotlight.pinned = dp.spotlight_pinned;
        if hotkeys_changed {
            self.hotkeys_version = self.hotkeys_version.wrapping_add(1);
        }

        if let Some(backend) = autostart_backend {
            set_enabled_with(backend, &self.exe_path, dp.auto_start)?;
        }

        let bt_enabled = dp.bluetooth_always_listen;
        let bt_device = dp.selected_output_device.clone();
        let hk_win = dp.hotkey_toggle_window.clone();
        let hk_mic = dp.hotkey_toggle_mic.clone();
        let hk_ptt = dp.hotkey_push_to_talk.clone();

        self.enqueue_host_action(PendingHostAction::BluetoothKeepaliveChanged {
            enabled: bt_enabled,
            device: bt_device,
        });
        self.enqueue_host_action(PendingHostAction::HotkeysChanged {
            toggle_window: hk_win,
            toggle_mic: hk_mic,
            push_to_talk: hk_ptt,
        });
        self.refresh_requirements();
        self.notify_policy_updated();

        self.status_message = his().text(UiKey::SettingsSavedNeedRewake).into_string();
        Ok(())
    }

    // -- Companionship, inspector, Spotlight, and tray command dispatch --

    pub fn wake_her(&mut self) {
        self.awake = true;
        self.enqueue_host_action(PendingHostAction::Wake);
        if !self.trigger_first_meet_greeting_if_needed() {
            self.status_message = his().fmt_main_woke_up(self.display_character_name()).into_string();
        }
    }

    pub fn rest_her(&mut self) {
        self.awake = false;
        self.spotlight.is_speaking = false;
        self.spotlight.audio_playing = false;
        self.spotlight.subtitle_hold_until = None;
        self.enqueue_host_action(PendingHostAction::Rest);
        self.status_message = his().fmt_main_went_to_rest(self.display_character_name()).into_string();
    }

    pub fn open_chat(&mut self) {
        self.spotlight.show(true);
    }

    /// Opens the inspector view focused on the human-readable "What She Thinks" view.
    pub fn open_mind_inspector(&mut self) {
        self.first_launch.open = false;
        self.reset_first_launch_draft();
        self.refresh_mind_inspector();
        self.inspector_open = true;
        self.focus_inspector = true;
        self.modal_mode = ModalMode::MindInspector;
    }

    pub fn request_her_pc(&mut self, role: &str, until: std::time::Instant) -> Result<std::sync::mpsc::Receiver<bool>> {
        if role != self.character.id || !self.awake || !self.policy.her_life_enabled || !self.policy.her_pc_enabled {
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
        if !self.her_pc_preview.polling {self.her_pc_preview.polling=true;self.enqueue_host_action(PendingHostAction::OpenHerPc);}
        self.status_message = self.her_pc_preview.status_summary();
    }

    pub fn open_clip(&mut self, path: &Path, media_type: &str) {
        self.enqueue_host_action(PendingHostAction::OpenClip {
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
                self.enqueue_host_action(PendingHostAction::SendText(message));
            }
            SpotlightAction::InterruptSpeaking => {
                self.enqueue_host_action(PendingHostAction::Interrupt);
            }
            SpotlightAction::ConfirmVoice(edited) => {
                // Editing and confirming text does not create a new recording.
                self.enqueue_host_action(PendingHostAction::ConfirmVoice(edited));
            }
            SpotlightAction::CancelVoice => {
                self.enqueue_host_action(PendingHostAction::CancelVoice);
            }
            SpotlightAction::CloseRequested => {}
            SpotlightAction::OpenSettingsRequested => {
                self.active_tab = MainTab::Settings;
                self.open_settings_modal("character");
            }
        }
    }

    /// Persists the current floating core anchor position after dragging or locking position.
    pub fn save_capsule_anchor(&mut self) {
        self.config
            .values
            .insert("capsule_anchor_x".into(), json!(self.spotlight.anchor_pos.x));
        self.config
            .values
            .insert("capsule_anchor_y".into(), json!(self.spotlight.anchor_pos.y));
        self.save_config_logged("save_capsule_anchor");
    }

    /// Handles a system tray command; returns `true` if the main window should be brought to the foreground.
    pub fn handle_tray_command(
        &mut self,
        cmd: TrayCommand,
        autostart_backend: Option<&dyn AutoStartBackend>,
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
                self.config
                    .values
                    .insert("mouse_invisible".into(), json!(enable));
                self.save_config_logged("tray_toggle_mouse_invisible");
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
                if let Some(backend) = autostart_backend {
                    let _ = set_enabled_with(backend, &self.exe_path, enable);
                }
                false
            }
            TrayCommand::ToggleAutoWake(enable) => {
                self.devices.auto_wake = enable;
                self.config.values.insert("auto_wake".into(), json!(enable));
                self.save_config_logged("tray_toggle_auto_wake");
                false
            }
            TrayCommand::Quit => {
                self.enqueue_host_action(PendingHostAction::Quit);
                false
            }
        }
    }
}

// -- Internal helpers --

struct WifeUiStateParts {
    project_root: PathBuf,
    exe_path: PathBuf,
    config: WifeConfig,
    character: Character,
    db: Arc<Database>,
    bus: Bus,
}

fn humanize_thought_trigger(trigger: &str) -> String {
    let his = his();
    let t = trigger.trim().to_ascii_lowercase();
    if t.is_empty() {
        return his.text(UiKey::InspectorLabelsTrigDefault).into_string();
    }
    match t.as_str() {
        "user" | "voice" | "chat" | "desktop" => his.text(UiKey::InspectorLabelsTrigUser).into_string(),
        "going_on" | "idle" | "proactive" | "tick" => his.text(UiKey::InspectorLabelsTrigIdle).into_string(),
        "screen" | "vision" | "screenshot" => his.text(UiKey::InspectorLabelsTrigScreen).into_string(),
        "audio" | "ambient" | "sound" => his.text(UiKey::InspectorLabelsTrigAudio).into_string(),
        "cold_start" | "first_meet" | "wake" => his.text(UiKey::InspectorLabelsTrigFirstMeet).into_string(),
        "phone" | "mobile" => his.text(UiKey::InspectorLabelsTrigPhone).into_string(),
        _ if trigger.chars().any(|c| !c.is_ascii()) => trigger.trim().to_string(),
        _ => his.text(UiKey::InspectorLabelsTrigDefault).into_string(),
    }
}

fn humanize_speak_strategy(spoke: bool, strategy: &str) -> String {
    let his = his();
    let s = strategy.trim();
    let s_low = s.to_ascii_lowercase();
    let mapped = match s_low.as_str() {
        "" => String::new(),
        "say" | "speak" | "reply" => his.text(UiKey::InspectorLabelsStratSay).into_string(),
        "quiet" | "silent" | "hold" | "wait" => his.text(UiKey::InspectorLabelsStratQuiet).into_string(),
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

fn humanize_unsaid_reason(reason: &str) -> String {
    let his = his();
    let r = reason.trim();
    match r.to_ascii_lowercase().as_str() {
        "" => his.text(UiKey::InspectorLabelsUnsaidDefault).into_string(),
        "dnd" | "quiet_hours" => his.text(UiKey::InspectorLabelsUnsaidDnd).into_string(),
        "busy" | "focus" | "coding" => his.text(UiKey::InspectorLabelsUnsaidBusy).into_string(),
        "gaming" => his.text(UiKey::InspectorLabelsUnsaidGaming).into_string(),
        "video" | "watching_video" => his.text(UiKey::InspectorLabelsUnsaidVideo).into_string(),
        "interrupted" | "user_speaking" => his.text(UiKey::InspectorLabelsUnsaidInterrupted).into_string(),
        _ if r.chars().any(|c| !c.is_ascii()) => r.to_string(),
        _ => his.text(UiKey::InspectorLabelsUnsaidLater).into_string(),
    }
}

fn load_recent_unsaid(db: &Database, limit: usize) -> Vec<UnsaidEntry> {
    db.with_conn(|conn| {
        let sql = "SELECT id, at, reason, text, about FROM unsaid ORDER BY id DESC LIMIT ?";
        let Ok(mut stmt) = conn.prepare(sql) else {
            return Vec::new();
        };
        stmt.query_map([limit as i64], |r| {
            let at: f64 = r.get(1)?;
            let raw_reason: String = r.get(2)?;
            let text: String = r.get(3)?;
            let about: String = r.get(4)?;
            Ok(UnsaidEntry {
                id: r.get(0)?,
                time_label: format_timestamp(at),
                reason_label: humanize_unsaid_reason(&raw_reason),
                text: text.trim().to_string(),
                about: about.trim().to_string(),
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|u| !u.text.is_empty() || !u.about.is_empty())
        .collect()
    })
}

fn load_or_create_default_character(config: &WifeConfig) -> Result<Character> {
    if let Ok(ch) = load_character(config) {
        return Ok(ch);
    }
    let chars_dir = config.data_dir.join("characters");
    let default_dir = chars_dir.join("Wife");
    if !default_dir.join("character_profile.json").is_file() {
        let his = his();
        let addr = his.text(UiKey::ProfileDefaultAddress);
        let summary = his.text(UiKey::ProfileDefaultSummary);
        let scenario = his.text(UiKey::ProfileDefaultScenario);
        let _ = create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &config.project_root,
            name: "Wife",
            husband_address: addr.as_str(),
            primary_language: "ja",
            character_profile: summary.as_str(),
            scenario: scenario.as_str(),
        })?;
    }
    load_character(config)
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

fn extract_event_media(meta: &serde_json::Value, base_dir: &Path) -> (String, Option<PathBuf>) {
    let path_str = ["media_path", "audio_path", "clip_path", "screenshot_path", "image_path"]
        .iter()
        .find_map(|k| meta.get(*k).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()));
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

fn load_active_memories(db: &Database, base_dir: &Path, limit: usize) -> Vec<MemoryItem> {
    let now = now_secs();
    db.with_conn(|conn| {
        let sql = "SELECT id, kind, content, updated_at, source_channel, media_type, media_path \
                   FROM memories \
                   WHERE (valid_until IS NULL OR valid_until > ?) \
                   ORDER BY updated_at DESC, id DESC LIMIT ?";
        let Ok(mut stmt) = conn.prepare(sql) else {
            return Vec::new();
        };
        stmt.query_map(rusqlite::params![now, limit as i64], |r| {
            let raw_type: String = r.get(5)?;
            let raw_path: String = r.get(6)?;
            let resolved = resolve_media_path(&raw_path, base_dir);
            let media_type = resolved
                .as_deref()
                .map(|p| infer_media_type(&raw_type, p))
                .unwrap_or_else(|| raw_type.trim().to_string());
            Ok(MemoryItem {
                id: r.get(0)?,
                kind: r.get(1)?,
                content: r.get(2)?,
                updated_at: r.get(3)?,
                source_channel: r.get(4)?,
                media_type,
                media_path: resolved,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    })
}

fn compute_days_together(db: &Database) -> u64 {
    let first_ts: Option<f64> = db
        .get_kv("first_met_at")
        .and_then(|v| v.as_f64())
        .or_else(|| {
            db.with_conn(|conn| {
                conn.query_row("SELECT MIN(at) FROM events", [], |r| r.get::<_, Option<f64>>(0))
                    .ok()
                    .flatten()
            })
        });
    let Some(ts) = first_ts else {
        return 1;
    };
    let elapsed = (now_secs() - ts).max(0.0);
    ((elapsed / 86400.0).floor() as u64).saturating_add(1)
}

fn format_timestamp(ts: f64) -> String {
    DateTime::from_timestamp(ts as i64, 0)
        .map(|u| u.with_timezone(&Local).format("%m-%d %H:%M").to_string())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accept_settings(state:&mut WifeUiState, fields:serde_json::Value) {
        let row=state.db.active_preferences().into_iter()
            .find(|r| r.settings_state==wife_mind::db::SettingsState::Pending).unwrap();
        let patch=wife_mind::preference_policy::Settings::parse(fields).unwrap();
        assert!(state.db.finish_settings(&row,Some(&patch)));
        state.refresh_requirements();
        let updated=state.requirements.iter().find(|r|r.id==row.id).unwrap().clone();
        if updated.proposal.is_some(){
            state.decide_requirement(&updated,true);
        }
    }
    use parking_lot::Mutex;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wife_mind::memory::Memory;

    #[test]
    fn desktop_mobile_is_builtin_even_when_its_manifest_is_registered() {
        let workspace = wife_core::TestWorkspace::new("mobile");
        let root = workspace.path().join("WifeBody");
        let mut st = WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None).unwrap();
        let mobile = root.join("mobile/pc");
        let maid = root.join("addons/maid");
        for (dir, id) in [(&mobile, "wife-mobile"), (&maid, "touhou-little-maid")] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("wife-addon.json"), json!({
                "addon_id": id, "name": id, "background": {"entrypoint":"main.py"}
            }).to_string()).unwrap();
        }
        st.config.values.insert("registered_addons".into(), json!([mobile]));
        st.config.values.insert("disabled_addons".into(), json!(["wife-mobile"]));
        st.refresh_discovered_addons();
        assert!(st.config.get_bool("mobile_enabled", false));
        assert_eq!(st.devices.discovered_addons.len(), 1);
        assert_eq!(st.devices.discovered_addons[0].addon_id, "touhou-little-maid");
        st.config.values.insert("mobile_enabled".into(), json!(false));
        st.config.save().unwrap();
        assert!(!WifeConfig::load(&root, None).unwrap().get_bool("mobile_enabled", true));
    }

    fn fx(key: &str) -> &'static str {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        let val = FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/state.json"))
                .expect("valid state fixture json")
        });
        val[key].as_str().expect(key)
    }

    #[derive(Default)]
    struct MockAutoStart {
        entries: Mutex<HashMap<String, String>>,
    }

    impl AutoStartBackend for MockAutoStart {
        fn query(&self, name: &str) -> Result<Option<String>> {
            Ok(self.entries.lock().get(name).cloned())
        }
        fn set(&self, name: &str, value: &str) -> Result<()> {
            self.entries.lock().insert(name.to_string(), value.to_string());
            Ok(())
        }
        fn delete(&self, name: &str) -> Result<()> {
            self.entries.lock().remove(name);
            Ok(())
        }
    }

    #[test]
    fn test_requirements_crud_recompiles_policy_and_summary_in_realtime() {
        let workspace = wife_core::TestWorkspace::new("reqs");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let bus = Bus::new();
        let bus_hits = Arc::new(AtomicUsize::new(0));
        let bus_hits_cb = Arc::clone(&bus_hits);
        bus.on(
            Topic::Notify,
            Arc::new(move |val| {
                if val.get("kind").and_then(|v| v.as_str()) == Some("policy_updated") {
                    bus_hits_cb.fetch_add(1, Ordering::SeqCst);
                }
            }),
        );

        let mut state = WifeUiState::open_headless(root.clone(), exe, None, bus, None).unwrap();
        let cb_hits = Arc::new(AtomicUsize::new(0));
        let cb_hits_c = Arc::clone(&cb_hits);
        state.set_callbacks(UiCallbacks {
            on_policy_changed: Some(Arc::new(move |_| {
                cb_hits_c.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        });

        assert!(state.add_requirement(fx("req_dnd")));
        accept_settings(&mut state,serde_json::json!({"dnd_range":[23,8]}));
        assert!(state.add_requirement(fx("req_mute_typing")));
        accept_settings(&mut state,serde_json::json!({"text_input_voice_reply":false}));
        assert!(state.add_requirement(fx("req_block_apps")));
        accept_settings(&mut state,serde_json::json!({"block_processes":["Discord","Taskmgr"]}));
        assert!(state.add_requirement(fx("req_pc_ctrl")));
        accept_settings(&mut state,serde_json::json!({"his_pc_control_allowed":true}));

        assert_eq!(state.requirements.len(), 4);
        assert_eq!(state.policy.dnd_range, Some((23, 8)));
        assert!(!state.policy.text_input_voice_reply);
        assert!(state.policy.is_process_blocked("Discord.exe"));
        assert!(state.policy.is_process_blocked("Taskmgr.exe"));
        assert!(state.policy.his_pc_control_allowed);
        state.drain_and_dispatch_host_actions();
        // Four saves plus one explicit permission confirmation.
        assert_eq!(cb_hits.load(Ordering::SeqCst),5);
        assert_eq!(bus_hits.load(Ordering::SeqCst),5);

        let summary_joined: String = state
            .policy_summary
            .items
            .iter()
            .map(|i| i.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        let his = wife_i18n::his();
        assert!(summary_joined.contains(fx("summary_dnd_range")));
        assert!(summary_joined.contains(his.text(wife_i18n::UiKey::PolicyVoiceNoOnText).as_str()));
        assert!(summary_joined.contains(his.text(wife_i18n::UiKey::PolicyPcCtrlOn).as_str()));

        let dnd_id = state.requirements[0].id;
        assert!(state.update_requirement(dnd_id, fx("req_cancel_dnd")));
        accept_settings(&mut state,serde_json::json!({"dnd_range":null}));
        assert_eq!(state.policy.dnd_range, None);

        let pc_id = state
            .requirements
            .iter()
            .find(|r| r.content.contains(fx("find_pc_ctrl")))
            .expect("pc control requirement")
            .id;
        assert!(state.remove_requirement(pc_id));
        assert!(state.policy.his_pc_control_allowed);

        let reloaded =
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap();
        assert_eq!(reloaded.requirements.len(), 3);
        assert!(!reloaded.policy.text_input_voice_reply);
        assert!(reloaded.policy.is_process_blocked("Discord.exe"));
        assert!(reloaded.policy.his_pc_control_allowed);

    }

    #[test]
    fn test_character_switch_memories_dialogue_mood_and_persona() {
        let workspace = wife_core::TestWorkspace::new("chars");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let mut state = WifeUiState::open_headless(root.clone(), exe, None, Bus::new(), None).unwrap();

        state
            .db
            .add_event("user", fx("event_user_rust"), "master", None, Default::default())
            .unwrap();
        state
            .db
            .add_event("self", fx("event_self_rest"), "Wife", None, Default::default())
            .unwrap();
        let mem = Memory::new(Arc::clone(&state.db), None, true);
        mem.remember(fx("mem_oolong"), "user_statement", None, None, None);
        let threads = Threads::new(Arc::clone(&state.db), 8 * 3600);
        threads.apply(
            &[json!({
                "operation": "open",
                "subject_key": fx("thread_key_coffee"),
                "summary": fx("thread_summary_coffee"),
                "emotional_weight": 0.7
            })],
            None,
            None,
        );

        state.refresh_memories_and_dialogue();
        assert_eq!(state.dialogue.len(), 2);
        state.dialogue_filter = "Rust".to_string();
        assert_eq!(state.filtered_dialogue().len(), 1);
        state.dialogue_filter.clear();
        assert_eq!(state.memories.len(), 1);
        assert_eq!(state.open_threads.len(), 1);
        assert_eq!(state.emotion_values.len(), FEELINGS.len());

        let second = state
            .create_and_switch_character(
                fx("char_name_xiaoxue"),
                fx("char_addr_dear"),
                "ja",
                fx("profile_gentle_clingy"),
                fx("scenario_winter_study"),
            )
            .unwrap();
        assert_eq!(state.character.name, fx("char_name_xiaoxue"));
        assert_eq!(state.character.address, fx("char_addr_dear"));
        assert_eq!(state.dialogue.len(), 0);
        assert!(state.characters.len() >= 2);

        let dir = second.profile_path.parent().unwrap();
        let mut data = load_profile(dir).unwrap();
        data["bucket_stats"] = json!({"happy": 3});
        data["runtime_persona"]["tags"][fx("tag_ext_key")] = json!(fx("tag_ext_val"));
        save_profile(dir,&data).unwrap();
        state.editor.name = fx("char_name_xue").into();
        state.editor.address = fx("char_addr_qinqin").into();
        state.editor.primary_language = "ja".into();
        state.editor.persona.baseline_feeling = json!("happy");
        state.editor.persona.emotion_leanings = json!({"shy": 1.5, "angry": 0.5});
        state.editor.persona.summary = fx("summary_one_line").into();
        state.save_character_edits().unwrap();
        assert_eq!(state.leanings.carries, "happy");
        let saved = load_profile(dir).unwrap();
        assert_eq!(saved["bucket_stats"]["happy"],3);
        assert_eq!(saved["runtime_persona"]["tags"][fx("tag_ext_key")],fx("tag_ext_val"));
        assert_eq!(saved["runtime_persona"]["summary"],fx("summary_one_line"));
        assert_eq!(saved["her_lang"], "ja");
        assert!(saved.get("primary_language").is_none());
        assert_eq!(saved["ui_display"]["zh"]["name"], fx("char_name_xue"));
        assert_eq!(saved["runtime_persona"]["baseline_feeling"], "happy");
        assert_eq!(state.character.primary_language, "ja");
        assert_eq!(state.character.initial_address, fx("char_addr_qinqin"));
        assert_eq!(state.character.intimate_address, fx("char_addr_qinqin"));
        assert_eq!(saved["backchannel_lines"], json!(default_backchannels("ja")));
        assert_eq!(state.editor.persona.emotion_leanings["shy"], 1.5);
        assert_eq!(state.leanings.times["angry"], 0.5);

        let first_dir = root.join("data/characters/Wife");
        state.switch_character(&first_dir).unwrap();
        assert_eq!(state.memories.len(), 1);
        assert_eq!(second.name, fx("char_name_xiaoxue"));

    }

    #[test]
    fn gpu_and_desktop_permissions(){
        let workspace = wife_core::TestWorkspace::new("desktop_permissions");
        let root = workspace.path();
        let reg=MockAutoStart::default();
        let mut cfg=WifeConfig::load(&root,None).unwrap();
        let exe=r"D:\test\app.exe";
        crate::settings::gpu(&mut cfg,&reg,exe,true).unwrap();
        assert_eq!(reg.query(exe).unwrap().as_deref(),Some("GpuPreference=1;"));
        assert_eq!(WifeConfig::load(&root,None).unwrap().get_string_list("igpu_offload_programs"),[exe]);
        crate::settings::gpu(&mut cfg,&reg,exe,false).unwrap();
        assert!(reg.query(exe).unwrap().is_none());
        let db=Database::open(":memory:").unwrap();
        cfg.values.insert("camera".into(),json!(true));
        cfg.values.insert("microphone_enabled".into(),json!(false));
        cfg.values.insert("cloud_permissions".into(),json!({"audio":false,"redact":true}));
        db.configure_desktop(&cfg);
        let p=PreferencePolicy::from_db(&db);
        assert!(p.camera_enabled && !p.mic_enabled && !p.cloud_allowed);
        let words = vec!["password: abc12345".to_owned()];
        assert_eq!(wife_services::vision::redact_ocr_words(&words, &p), words[0]);
        assert!(wife_services::vision::ocr_policy_allowed(&p, "browser.exe", "Bank Sign In"));
        assert!(!p.system_audio_focus_only);
        cfg.values.insert("system_audio_focus_only".into(),json!(false));
        db.configure_desktop(&cfg);
        assert!(!PreferencePolicy::from_db(&db).system_audio_focus_only);
        cfg.values.insert("system_audio_focus_only".into(),json!(true));
        db.configure_desktop(&cfg);
        assert!(PreferencePolicy::from_db(&db).system_audio_focus_only);
        use wife_core::privacy::PrivacyMode;
        assert_eq!(cfg.privacy_mode(),PrivacyMode::NoPrivacy);
        cfg.values.insert("cognition_execution_mode".into(),json!("full_cloud"));
        cfg.save().unwrap();
        let cfg=WifeConfig::load(&root,None).unwrap();
        db.configure_desktop(&cfg);
        let remote=PreferencePolicy::from_db(&db);
        assert!(remote.cloud_allowed);
        assert!(!wife_services::vision::redact_ocr_words(&words,&remote).contains("abc12345"));
        assert_eq!(cfg.privacy_mode(),PrivacyMode::ConditionalPrivacy);
        assert_eq!(db.desktop.read().cloud.as_ref().unwrap()["audio"],false);
    }

    #[test]
    fn test_device_persistence_stores_only_environment_variable_name() {
        let workspace = wife_core::TestWorkspace::new("classb");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let reg = MockAutoStart::default();
        let mut state =
            WifeUiState::open_headless(root.clone(), exe.clone(), None, Bus::new(), Some(&reg))
                .unwrap();

        state.devices.selected_output_device = fx("device_headset").into();
        state.devices.selected_input_device = fx("device_desk_mic").into();
        state.devices.tts_output_volume_percent = 85;
        state.devices.bluetooth_always_listen = true;
        state.devices.auto_start = true;
        state.devices.auto_wake = true;
        state.devices.hotkey_toggle_window = "ctrl+shift+r".into();
        state.devices.spotlight_pinned = true;
        state.config.values.insert("cloud_key_env".into(),json!("OPENAI_API_KEY"));
        state.config.values.insert("openai_api_key".into(),json!("dummy-local-test-secret-999"));

        state.config.values.remove("asr_low_volume_max_gain_db");
        state.save_device_settings(Some(&reg)).unwrap();

        let cfg_raw = std::fs::read_to_string(&state.config.config_file).unwrap();
        assert!(!cfg_raw.contains("dummy-local-test-secret-999"));
        assert!(cfg_raw.contains("OPENAI_API_KEY"));
        assert!(cfg_raw.contains("AirPods Pro 3"));
        assert!(cfg_raw.contains("ctrl+shift+r"));

        assert!(is_enabled_with(&reg, &exe));

        state.handle_tray_command(TrayCommand::ToggleAutoStart(false), Some(&reg));
        assert!(!is_enabled_with(&reg, &exe));

        let saved: serde_json::Value = serde_json::from_str(&cfg_raw).unwrap();
        assert!(saved.get("proactive_enabled").is_none());
        assert_eq!(saved["cognition_execution_mode"], "local_first");
        assert!(saved.get("asr_low_volume_max_gain_db").is_none());
        assert_eq!(state.config.get_str("cognition_execution_mode"), "local_first");

    }

    #[test]
    fn test_switch_character_notifies_runtime_and_refreshes_policy() {
        let workspace = wife_core::TestWorkspace::new("switch_cb");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let bus = Bus::new();
        let bus_policy_hits = Arc::new(AtomicUsize::new(0));
        let bus_policy_hits_c = Arc::clone(&bus_policy_hits);
        bus.on(
            Topic::Notify,
            Arc::new(move |val| {
                if val.get("kind").and_then(|v| v.as_str()) == Some("policy_updated") {
                    bus_policy_hits_c.fetch_add(1, Ordering::SeqCst);
                }
            }),
        );

        let mut state = WifeUiState::open_headless(root.clone(), exe, None, bus, None).unwrap();
        assert!(state.add_requirement(fx("req_dnd")));
        accept_settings(&mut state,serde_json::json!({"dnd_range":[23,8]}));

        let second = state
            .create_and_switch_character(
                fx("char_name_xiaoxue"),
                fx("char_addr_dear"),
                "ja",
                fx("profile_gentle"),
                fx("scenario_study"),
            )
            .unwrap();
        assert!(state.add_requirement(fx("req_mute_typing")));
        accept_settings(&mut state,serde_json::json!({"text_input_voice_reply":false}));
        assert!(!state.policy.text_input_voice_reply);
        assert_eq!(state.policy.dnd_range, None);

        let switched_ids: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let policy_snapshots: Arc<Mutex<Vec<(Option<(u8, u8)>, bool)>>> =
            Arc::new(Mutex::new(Vec::new()));
        state.drain_and_dispatch_host_actions();
        let sw_c = Arc::clone(&switched_ids);
        let pol_c = Arc::clone(&policy_snapshots);
        state.set_callbacks(UiCallbacks {
            on_character_switched: Some(Arc::new(move |id| {
                sw_c.lock().push(id);
            })),
            on_policy_changed: Some(Arc::new(move |p| {
                pol_c.lock().push((p.dnd_range, p.text_input_voice_reply));
            })),
            ..Default::default()
        });
        let hits_before = bus_policy_hits.load(Ordering::SeqCst);

        let first_dir = root.join("data/characters/Wife");
        state.switch_character(&first_dir).unwrap();
        state.drain_and_dispatch_host_actions();
        assert_eq!(*switched_ids.lock(), vec![state.character.id.clone()]);
        assert_eq!(*policy_snapshots.lock(), vec![(Some((23, 8)), true)]);
        assert_eq!(bus_policy_hits.load(Ordering::SeqCst), hits_before + 1);

        state.switch_character(&second.dir).unwrap();
        state.drain_and_dispatch_host_actions();
        assert_eq!(switched_ids.lock().len(), 2);
        assert_eq!(switched_ids.lock()[1], second.id);
        assert_eq!(policy_snapshots.lock()[1], (None, false));
        assert_eq!(bus_policy_hits.load(Ordering::SeqCst), hits_before + 2);

    }

    #[test]
    fn test_confirm_voice_edited_passthrough_and_media_clips_and_her_pc_preview() {
        let workspace = wife_core::TestWorkspace::new("voice_clip_pc");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let mut state = WifeUiState::open_headless(root.clone(), exe, None, Bus::new(), None).unwrap();

        let confirmed: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let cancelled = Arc::new(AtomicUsize::new(0));
        let opened_clips: Arc<Mutex<Vec<(PathBuf, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let opened_her_pc = Arc::new(AtomicUsize::new(0));

        let conf_c = Arc::clone(&confirmed);
        let canc_c = Arc::clone(&cancelled);
        let clip_c = Arc::clone(&opened_clips);
        let pc_c = Arc::clone(&opened_her_pc);
        state.set_callbacks(UiCallbacks {
            on_confirm_voice: Some(Arc::new(move |edited| {
                conf_c.lock().push(edited);
            })),
            on_cancel_voice: Some(Arc::new(move || {
                canc_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_open_clip: Some(Arc::new(move |p, t| {
                clip_c.lock().push((p.to_path_buf(), t.to_string()));
            })),
            on_open_her_pc: Some(Arc::new(move || {
                pc_c.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        });

        state.handle_spotlight_action(SpotlightAction::ConfirmVoice(Some(fx("voice_edited").into())));
        state.handle_spotlight_action(SpotlightAction::ConfirmVoice(None));
        state.handle_spotlight_action(SpotlightAction::CancelVoice);
        state.drain_and_dispatch_host_actions();
        assert_eq!(
            *confirmed.lock(),
            vec![Some(fx("voice_edited").to_string()), None]
        );
        assert_eq!(cancelled.load(Ordering::SeqCst), 1);

        let mut ev_meta = serde_json::Map::new();
        ev_meta.insert("audio_path".into(), json!("clips/voice_01.wav"));
        state
            .db
            .add_event("user", fx("event_user_voice"), "master", None, ev_meta)
            .unwrap();
        let now = now_secs();
        state
            .db
            .execute(
                "INSERT INTO memories(kind, content, created_at, updated_at, source_channel, media_type, media_path) \
                 VALUES(?, ?, ?, ?, ?, ?, ?)",
                &[
                    &"visual",
                    &fx("mem_sunset"),
                    &now,
                    &now,
                    &"desktop",
                    &"image",
                    &"media/sunset.png",
                ],
            )
            .unwrap();
        state.refresh_memories_and_dialogue();
        assert_eq!(state.dialogue.len(), 1);
        assert_eq!(state.dialogue[0].media_type, "audio");
        let audio_p = state.dialogue[0].media_path.clone().expect("audio path");
        assert!(audio_p.ends_with(Path::new("clips").join("voice_01.wav")));

        assert_eq!(state.memories.len(), 1);
        assert_eq!(state.memories[0].media_type, "image");
        let img_p = state.memories[0].media_path.clone().expect("image path");
        assert!(img_p.ends_with(Path::new("media").join("sunset.png")));

        state.open_clip(&audio_p, "audio");
        state.open_clip(&img_p, "image");
        state.drain_and_dispatch_host_actions();
        assert_eq!(opened_clips.lock().len(), 2);
        assert_eq!(opened_clips.lock()[0].1, "audio");
        assert_eq!(opened_clips.lock()[1].1, "image");

        assert!(state.handle_tray_command(TrayCommand::ViewWhatSheThinks,None));
        assert!(state.inspector_open && !state.her_pc_preview.open);
        state.inspector_open = false;
        assert!(state.handle_tray_command(TrayCommand::ViewHerPc,None));
        state.drain_and_dispatch_host_actions();
        assert!(state.her_pc_preview.open);
        assert!(!state.inspector_open);
        assert_eq!(opened_her_pc.load(Ordering::SeqCst), 1);
        state.her_pc_preview.apply_status(&HerPcStatus {
            allowed: true,
            running: true,
            last_title: fx("pc_title_wiki").into(),
            last_url: "https://zh.wikipedia.org".into(),
            clickable_count: 5,
            recent_actions: vec![HerPcActionRecord {
                timestamp_ms: 1_770_000_000_000,
                action: "open".into(),
                detail: fx("pc_action_open_wiki").into(),
            }],
        });
        assert!(state.her_pc_preview.status_summary().contains(fx("pc_title_wiki")));
        state
            .her_pc_preview
            .set_screenshot_rgba(2, 2, vec![255; 16], fx("pc_caption_page"));
        assert_eq!(state.her_pc_preview.screenshot_version, 1);

    }

    #[test]
    fn test_chat_remembered_preference_sync_and_voice_confirm_policy() {
        let workspace = wife_core::TestWorkspace::new("chatpref");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let mut state = WifeUiState::open_headless(root.clone(), exe, None, Bus::new(), None).unwrap();

        let ev_id = state
            .db
            .add_event("user", fx("req_voice_confirm_event"), "master", None, Default::default())
            .unwrap();
        assert!(state
            .db
            .add_preference(fx("req_voice_confirm_pref"), Some(ev_id), None, None));
        accept_settings(&mut state,serde_json::json!({"voice_confirm_before_send":true}));

        state.refresh_requirements();
        assert_eq!(state.requirements.len(), 1);
        assert_eq!(state.requirements[0].source_event_id, Some(ev_id));
        assert!(state.policy.voice_confirm_before_send);
        assert!(state
            .policy_summary
            .items
            .iter()
            .any(|i| i.text.contains(wife_i18n::his().text(wife_i18n::UiKey::PolicyVoiceConfirm).as_str())));

        let labels = [
            MainTab::Companionship.label(),
            MainTab::WhoIsShe.label(),
            MainTab::Memories.label(), MainTab::Settings.label(),
        ];
        let his = wife_i18n::his();
        assert_eq!(
            labels,
            [
                his.text(UiKey::MainCompanion).as_str(),
                his.text(UiKey::MainWhoIsShe).as_str(),
                his.text(UiKey::MainMemories).as_str(),
                his.text(UiKey::MainSettings).as_str(),
            ]
        );

    }

    #[test]
    fn clearing_desktop_voiceprints_never_counts_or_deletes_phone_samples() {
        let ws = wife_core::TestWorkspace::new("desktop_voiceprints");
        let root = ws.path();
        let mut st = WifeUiState::open_headless(
            root.clone(), root.join("Wife.exe"), None, Bus::new(), None,
        ).unwrap();
        let native = wife_services::asr_native::NativeAsrPaths::from_base_dir(&root);
        let pc = native.speaker_dir.join("pc.npy");
        let meta = native.speaker_dir.join("settings.json");
        let phone = native.phone_speaker_dir.join("phone.npy");
        let legacy = st.voiceprint_dir().join("old.npy");
        for path in [&pc, &meta, &phone, &legacy] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"fixture").unwrap();
        }
        assert_eq!(st.real_voiceprint_template_count(), 2);
        st.clear_voiceprint().unwrap();
        assert!(!legacy.exists() && !pc.exists());
        assert_eq!(st.real_voiceprint_template_count(), 0);
        assert!(meta.is_file() && phone.is_file());
    }

    #[test]
    fn desktop_retry_keeps_the_recipient_and_never_overwrites_new_input() {
        fn send(st: &mut WifeUiState, text: &str) -> DesktopMessage {
            st.spotlight.input_text = text.into();
            let action = st.spotlight.submit_current_input().unwrap();
            st.handle_spotlight_action(action);
            let (_, mut work) = st.take_pending_host_actions();
            let PendingHostAction::SendText(message) = work.pop().unwrap() else {
                panic!("desktop message was not queued")
            };
            message
        }
        let ws = wife_core::TestWorkspace::new("desktop_retry");
        let root = ws.path();
        let mut st = WifeUiState::open_headless(
            root.clone(), root.join("Wife.exe"), None, Bus::new(), None,
        ).unwrap();
        let first = send(&mut st, "A1");
        assert_eq!(first.recipient, st.character.id);
        assert!(!first.msg_id.is_empty());
        st.desktop_send_failed(first.clone(), UiKey::MainStatusSendFailed);
        assert!(st.spotlight.visible);
        assert_eq!(st.spotlight.input_text, first.text);
        let retry = send(&mut st, "A1");
        assert_eq!(retry.msg_id, first.msg_id);
        st.spotlight.input_text = "NEW".into();
        st.desktop_send_failed(retry, UiKey::MainStatusSendFailed);
        assert_eq!(st.spotlight.input_text, "NEW");
        assert_eq!(st.spotlight.failed_send.as_ref().unwrap().message.text, "A1");
        let edited = send(&mut st, "NEW");
        assert_ne!(first.msg_id, edited.msg_id);
        st.desktop_send_failed(first.clone(), UiKey::MainStatusSendFailed);
        assert!(st.spotlight.input_text.is_empty() && st.spotlight.failed_send.is_none());
        let next = send(&mut st, "NEW");
        assert_ne!(edited.msg_id, next.msg_id);
        st.create_and_switch_character("SIMB", "B", "ja", "P2", "S2").unwrap();
        st.desktop_send_failed(next, UiKey::MainStatusSendFailed);
        assert_ne!(first.recipient, st.character.id);
        assert!(st.spotlight.failed_send.is_none() && st.spotlight.input_text.is_empty());
    }

    #[test]
    fn test_cold_start_first_meet_must_speak_and_auto_voiceprint_and_zero_english_leaks() {
        let workspace = wife_core::TestWorkspace::new("coldstart");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let bus = Bus::new();
        let greet_events = Arc::new(AtomicUsize::new(0));
        let vp_events = Arc::new(AtomicUsize::new(0));
        let ge = Arc::clone(&greet_events);
        let ve = Arc::clone(&vp_events);
        bus.on(
            Topic::Notify,
            Arc::new(move |val| {
                match val.get("kind").and_then(|v| v.as_str()) {
                    Some("cold_start_first_meet_wake") => {
                        ge.fetch_add(1, Ordering::SeqCst);
                    }
                    Some("auto_voiceprint_capture") => {
                        ve.fetch_add(1, Ordering::SeqCst);
                    }
                    _ => {}
                }
            }),
        );

        let mut state = WifeUiState::open_headless(root.clone(), exe, None, bus, None).unwrap();
        assert!(state.cold_start.is_first_meet);
        assert!(state.cold_start.should_show_card());

        let greet_cb = Arc::new(AtomicUsize::new(0));
        let enroll_cb = Arc::new(AtomicUsize::new(0));
        let g_c = Arc::clone(&greet_cb);
        let e_c = Arc::clone(&enroll_cb);
        state.set_callbacks(UiCallbacks {
            on_first_meet_greet: Some(Arc::new(move || {
                g_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_enroll_voiceprint: Some(Arc::new(move || {
                e_c.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        });

        // 1. First wake triggers a single proactive first-meet greeting.
        state.wake_her();
        state.drain_and_dispatch_host_actions();
        assert!(state.cold_start.first_meet_greet_triggered);
        assert_eq!(greet_cb.load(Ordering::SeqCst), 1);
        assert_eq!(greet_events.load(Ordering::SeqCst), 1);

        // Waking again does not repeat the first-meet greeting.
        state.wake_her();
        state.drain_and_dispatch_host_actions();
        assert_eq!(greet_cb.load(Ordering::SeqCst), 1);

        // 2. First 3 valid utterances auto-enroll voiceprint, then hide the onboarding card.
        state.policy.voiceprint_check=false;
        assert!(!state.record_user_voice_for_auto_voiceprint(fx("vp_disabled_utterance")));
        state.policy.voiceprint_check=true;
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_greet")));
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_weather")));
        assert!(!state.cold_start.voiceprint_ready());
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_nice_to_meet")));
        state.drain_and_dispatch_host_actions();
        assert!(state.cold_start.voiceprint_ready());
        assert!(!state.cold_start.should_show_card());
        assert_eq!(enroll_cb.load(Ordering::SeqCst), 3);
        assert_eq!(vp_events.load(Ordering::SeqCst), 3);

    }

    #[test]
    fn test_auto_voiceprint_does_not_claim_complete_without_npy_templates() {
        let workspace = wife_core::TestWorkspace::new("vp_honest");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let bus = Bus::new();
        let mut state = WifeUiState::open_headless(root.clone(), exe, None, bus, None).unwrap();

        state.policy.voiceprint_check=true;
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_test_1")));
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_test_2")));
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_test_3")));
        // No real .npy template on disk: must never falsely report completion.
        assert_eq!(state.voiceprint.sample_count, 0);
        assert!(!state.status_message.contains(fx("vp_status_done")));
        assert!(!state.status_message.contains(fx("vp_status_knows_voice")));

        // After writing a real .npy template, completing enrollment honestly reports done.
        state.clear_voiceprint().unwrap();
        let vp_dir = state.voiceprint_dir();
        std::fs::create_dir_all(&vp_dir).unwrap();
        std::fs::write(vp_dir.join("master_01.npy"), b"fake-npy").unwrap();

        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_real_1")));
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_real_2")));
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_real_3")));
        assert_eq!(state.voiceprint.sample_count, 1);
        assert_eq!(state.status_message, wife_i18n::his().fmt_main_vp_auto_done(1).as_str());

    }
    #[test]
    fn test_reentrant_mutex_host_callbacks_never_deadlock_and_trigger_policy_reload() {
        let workspace = wife_core::TestWorkspace::new("reentrant_mutex");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let ui_state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), exe, None, Bus::new(), None).unwrap(),
        ));

        let wake_hits = Arc::new(AtomicUsize::new(0));
        let greet_hits = Arc::new(AtomicUsize::new(0));
        let rest_hits = Arc::new(AtomicUsize::new(0));
        let her_pc_hits = Arc::new(AtomicUsize::new(0));
        let send_hits = Arc::new(AtomicUsize::new(0));
        let policy_hits = Arc::new(AtomicUsize::new(0));

        let st_w = Arc::clone(&ui_state);
        let st_g = Arc::clone(&ui_state);
        let st_r = Arc::clone(&ui_state);
        let st_h = Arc::clone(&ui_state);
        let st_s = Arc::clone(&ui_state);
        let st_p = Arc::clone(&ui_state);

        let w_c = Arc::clone(&wake_hits);
        let g_c = Arc::clone(&greet_hits);
        let r_c = Arc::clone(&rest_hits);
        let h_c = Arc::clone(&her_pc_hits);
        let s_c = Arc::clone(&send_hits);
        let p_c = Arc::clone(&policy_hits);

        ui_state.lock().set_callbacks(UiCallbacks {
            on_wake: Some(Arc::new(move || {
                // Simulates a host callback synchronously re-acquiring the non-reentrant parking_lot::Mutex.
                let mut st = st_w.lock();
                st.status_message = "callback:wake_reentered".to_string();
                w_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_first_meet_greet: Some(Arc::new(move || {
                let mut st = st_g.lock();
                st.status_message = "callback:greet_reentered".to_string();
                g_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_rest: Some(Arc::new(move || {
                let mut st = st_r.lock();
                st.awake = false;
                st.status_message = "callback:rest_reentered".to_string();
                r_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_open_her_pc: Some(Arc::new(move || {
                let mut st = st_h.lock();
                st.her_pc_preview.open = true;
                h_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_send_text: Some(Arc::new(move |msg| {
                let mut st = st_s.lock();
                st.status_message = format!("callback:send:{}", msg.text);
                s_c.fetch_add(1, Ordering::SeqCst);
            })),
            on_policy_changed: Some(Arc::new(move |_| {
                let mut st = st_p.lock();
                st.status_message = "callback:policy_reloaded".to_string();
                p_c.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        });

        let drain_unlocked = |state_arc: &Arc<Mutex<WifeUiState>>| {
            let (cbs, actions) = {
                let mut guard = state_arc.lock();
                guard.take_pending_host_actions()
            };
            WifeUiState::dispatch_host_actions(&cbs, actions);
        };

        // 1. Call wake_her under lock -> dispatch outside lock (must not deadlock).
        {
            let mut st = ui_state.lock();
            st.wake_her();
            assert!(st.pending_host_action_count() >= 1);
        }
        drain_unlocked(&ui_state);
        assert_eq!(wake_hits.load(Ordering::SeqCst), 1);
        assert_eq!(greet_hits.load(Ordering::SeqCst), 1);

        // 2. Call rest_her under lock -> dispatch outside lock.
        {
            ui_state.lock().rest_her();
        }
        drain_unlocked(&ui_state);
        assert_eq!(rest_hits.load(Ordering::SeqCst), 1);
        assert!(!ui_state.lock().awake);
        assert_eq!(ui_state.lock().status_message, "callback:rest_reentered");

        // 3. Call open_her_pc + handle_spotlight_action under lock -> dispatch outside lock.
        {
            let mut st = ui_state.lock();
            st.open_her_pc();
            st.handle_spotlight_action(SpotlightAction::SubmitText(fx("send_hello").to_string()));
        }
        drain_unlocked(&ui_state);
        assert_eq!(her_pc_hits.load(Ordering::SeqCst), 1);
        assert_eq!(send_hits.load(Ordering::SeqCst), 1);
        assert_eq!(ui_state.lock().status_message, fx("callback_send_hello"));

        // 4. Call save_device_settings + save_character_edits under lock -> must fire on_policy_changed.
        {
            let mut st = ui_state.lock();
            st.devices.tts_output_volume_percent = 90;
            st.save_device_settings(None).unwrap();
            st.editor.profile_summary = fx("profile_gentle_caring").to_string();
            st.save_character_edits().unwrap();
        }
        drain_unlocked(&ui_state);
        assert_eq!(policy_hits.load(Ordering::SeqCst), 2);
        assert_eq!(ui_state.lock().status_message, "callback:policy_reloaded");
        ui_state.lock().set_callbacks(UiCallbacks::default());
    }

    #[test]
    fn test_auto_voiceprint_skips_redundant_fourth_enroll_when_npy_already_persisted() {
        let workspace = wife_core::TestWorkspace::new("vp_no_4th");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let mut state =
            WifeUiState::open_headless(root.clone(), exe, None, Bus::new(), None).unwrap();

        let enroll_hits = Arc::new(AtomicUsize::new(0));
        let e_c = Arc::clone(&enroll_hits);
        state.set_callbacks(UiCallbacks {
            on_enroll_voiceprint: Some(Arc::new(move || {
                e_c.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        });

        // Simulate runtime having persisted 1 real .npy template during the first two utterances.
        let vp_dir = state.voiceprint_dir();
        std::fs::create_dir_all(&vp_dir).unwrap();
        std::fs::write(vp_dir.join("master_auto_01.npy"), b"npy-1").unwrap();

        state.policy.voiceprint_check=true;
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_no_4th_1")));
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_no_4th_2")));
        state.drain_and_dispatch_host_actions();
        let hits_before_third = enroll_hits.load(Ordering::SeqCst);
        assert_eq!(hits_before_third, 2);

        // On the 3rd utterance a real .npy template already exists on disk; never trigger a redundant 4th enroll.
        assert!(state.record_user_voice_for_auto_voiceprint(fx("vp_no_4th_3")));
        state.drain_and_dispatch_host_actions();
        assert!(state.cold_start.voiceprint_ready());
        assert_eq!(enroll_hits.load(Ordering::SeqCst), hits_before_third);
        assert_eq!(state.status_message, wife_i18n::his().fmt_main_vp_auto_done(1).as_str());

    }

    #[test]
    fn empty_folder_missing_models_auto_opens_first_launch_download_modal() {
        let workspace = wife_core::TestWorkspace::new("empty_first_launch");
        let root = workspace.path();
        let exe = root.join("Wife.exe");
        let state = WifeUiState::open_headless(root, exe, None, Bus::new(), None).unwrap();
        assert!(state.model_catalog.checked_once);
        assert!(state.model_catalog.has_missing_models());
        assert!(state.first_launch.open);
        assert!(state.first_launch.auto_opened_for_missing_models);
        assert_eq!(state.first_launch.step, FirstLaunchStep::Models);
    }

    #[test]
    fn mouse_invisible_config_persistence_roundtrip() {
        let workspace = wife_core::TestWorkspace::new("mouse_inv_persist");
        let root = workspace.path();
        let exe = root.join("Wife.exe");

        // Fresh workspace defaults mouse_invisible to true
        let mut st = WifeUiState::open_headless(root.clone(), exe.clone(), None, Bus::new(), None)
            .unwrap();
        assert!(st.spotlight.appearance.mouse_invisible);
        assert!(st.spotlight.effective_click_through());
        assert!(st.tray_menu_model().mouse_invisible);

        // Toggle OFF via tray command -> persists to wife_config.json
        assert!(!st.handle_tray_command(TrayCommand::ToggleMouseInvisible(false), None));
        assert!(!st.spotlight.appearance.mouse_invisible);
        assert!(!st.spotlight.effective_click_through());

        // Reload fresh WifeUiState from same workspace -> still false
        let mut reloaded =
            WifeUiState::open_headless(root.clone(), exe.clone(), None, Bus::new(), None).unwrap();
        assert!(!reloaded.spotlight.appearance.mouse_invisible);
        assert!(!reloaded.spotlight.effective_click_through());

        // Toggle back ON via save_device_settings -> reloads as true
        reloaded.spotlight.appearance.mouse_invisible = true;
        reloaded.spotlight.anchor_pos = crate::spotlight::Point2::new(260.0, 180.0);
        reloaded.save_device_settings(None).unwrap();

        let reloaded2 =
            WifeUiState::open_headless(root, exe, None, Bus::new(), None).unwrap();
        assert!(reloaded2.spotlight.appearance.mouse_invisible);
        assert!(reloaded2.spotlight.effective_click_through());
        assert_eq!(reloaded2.spotlight.anchor_pos.x, 260.0);
        assert_eq!(reloaded2.spotlight.anchor_pos.y, 180.0);
    }

    #[test]
    fn apply_ui_language_persists_and_notifies_host_callback() {
        let prev_lang = wife_i18n::global().his().lang();
        let workspace = wife_core::TestWorkspace::new("apply_ui_lang_cb");
        let root = workspace.path();
        let exe = root.join("Wife.exe");

        let mut st =
            WifeUiState::open_headless(root.clone(), exe, None, Bus::new(), None).unwrap();
        let seen = Arc::new(parking_lot::Mutex::new(Vec::<wife_i18n::Lang>::new()));
        let seen_cb = Arc::clone(&seen);
        st.set_callbacks(UiCallbacks {
            on_ui_language_changed: Some(Arc::new(move |lang| {
                seen_cb.lock().push(lang);
            })),
            ..Default::default()
        });

        st.apply_ui_language(wife_i18n::Lang::Ja).unwrap();
        st.drain_and_dispatch_host_actions();
        assert_eq!(st.config.ui_language(), wife_i18n::Lang::Ja);
        assert_eq!(wife_i18n::global().his().lang(), wife_i18n::Lang::Ja);
        assert_eq!(*seen.lock(), vec![wife_i18n::Lang::Ja]);

        let disk_cfg = WifeConfig::load(&root, None).unwrap();
        assert_eq!(disk_cfg.ui_language(), wife_i18n::Lang::Ja);

        wife_i18n::global().set_his_lang(prev_lang);
    }
}
