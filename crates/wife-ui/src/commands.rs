//! Typed unidirectional command & projection boundary between `wife-ui` and the host runtime
//! (`LifecycleActor` in `wife-app`).
//!
//! `wife-ui` holds ZERO `Arc<Database>`, ZERO direct `WifeConfig::save()` writes, ZERO local
//! `PreferencePolicy` compilation, ZERO `db_dirty` polling, and ZERO imperative `UiCallbacks`.
//! Every mutation flows out via `RuntimeCommandSender`; every state update flows back in via
//! `watch::Receiver<Arc<UiProjection>>`, `watch::Receiver<Arc<DesktopProjection>>`, and `OutputBus`.

use crate::spotlight::DesktopMessage;
use crate::state::{DialogueItem, HumanThoughtEntry, MemoryItem, UnsaidEntry};
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use wife_core::character::Character;
use wife_core::config::WifeConfig;
use wife_core::projection::UiProjection;
use wife_i18n::Lang;
use wife_mind::emotions::Leanings;
use wife_mind::policy::{PreferencePolicy, PreferenceRow};
use wife_mind::threads::ThreadRecord;
use wife_services::mind_loop::characters::{CharacterSummary, VoiceEmotionAsset};
use wife_services::models::speaker_campplus::VoiceprintCondition;

/// Typed payload for creating a new companion character via `LifecycleActor`.
#[derive(Debug, Clone)]
pub struct CreateCharacterCommand {
    pub name: String,
    pub husband_address: String,
    pub primary_language: String,
    pub profile_text: String,
    pub scenario: String,
    pub avatar_data_url: Option<String>,
}

/// Typed payload for editing the active character's profile via `LifecycleActor`.
#[derive(Debug, Clone)]
pub struct SaveCharacterProfileCommand {
    pub name: String,
    pub address: String,
    pub primary_language: String,
    pub personality: String,
    pub scenario: String,
    /// Optional structured persona draft update (only when editing advanced persona fields).
    pub persona_patch: Option<Value>,
}

/// Single unidirectional command channel sent from `wife-ui` into `LifecycleActor`.
#[derive(Debug, Clone)]
pub enum RuntimeCommand {
    // Lifecycle & dialogue
    Wake,
    Rest,
    FirstMeetGreet,
    Quit,
    SendText(DesktopMessage),
    Interrupt,
    ConfirmVoice(Option<String>),
    CancelVoice,
    PushToTalk(bool),

    // Config & policy mutations (host persists config, updates PolicyAuthority, and pushes UiProjection)
    SetUiLanguage(Lang),
    UpdateConfigPatch {
        patch: Map<String, Value>,
        reload_policy: bool,
    },
    SetAutoStart {
        enabled: bool,
        exe_path: PathBuf,
    },
    ToggleIgpuApp {
        path: String,
        enable: bool,
    },
    ToggleSandbox {
        enabled: bool,
    },
    EnableSandboxElevated,
    BluetoothKeepaliveChanged {
        enabled: bool,
        device: String,
    },
    HotkeysChanged {
        toggle_window: String,
        toggle_mic: String,
        push_to_talk: String,
    },

    // Requirements / preferences (mutated exclusively by host DB -> PolicyAuthority)
    AddRequirement {
        text: String,
    },
    UpdateRequirement {
        id: i64,
        text: String,
    },
    RemoveRequirement {
        id: i64,
    },
    DecideRequirement {
        id: i64,
        accept: bool,
    },
    RetryRequirement {
        id: i64,
    },

    // Character management (host writes profile/config & builds a fresh immutable CharacterSession)
    SwitchCharacter {
        char_dir: PathBuf,
    },
    CreateCharacter(CreateCharacterCommand),
    SaveCharacterProfile(SaveCharacterProfileCommand),
    ImportCharacterCard {
        card_json: String,
        replace_active: bool,
        avatar_data_url: Option<String>,
    },
    UploadAvatar {
        data_url: String,
        target: String,
    },

    // Onboarding & cold-start markers
    MarkFirstMeetGreeted,
    RecordAutoVoiceprintUtterance {
        count: usize,
    },

    // Voice studio, voiceprints & models
    OpenHerPc,
    CloseHerPc,
    OpenAddonSettings {
        addon_id: String,
    },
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

    // Request a fresh DesktopProjection snapshot from host state
    RefreshProjection,
}

/// Cloneable non-blocking command sender owned by `WifeUiState`.
#[derive(Clone, Debug)]
pub struct RuntimeCommandSender {
    tx: mpsc::UnboundedSender<RuntimeCommand>,
}

impl RuntimeCommandSender {
    pub fn new(tx: mpsc::UnboundedSender<RuntimeCommand>) -> Self {
        Self { tx }
    }

    /// Creates a disconnected sender/receiver pair (convenient for headless unit tests).
    pub fn channel() -> (Self, mpsc::UnboundedReceiver<RuntimeCommand>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { tx }, rx)
    }

    /// Dispatches a typed `RuntimeCommand` without blocking or holding UI mutexes.
    pub fn send(&self, cmd: RuntimeCommand) -> bool {
        self.tx.send(cmd).is_ok()
    }
}

/// Read-only rich desktop projection published by `LifecycleActor` on every state, DB, config,
/// character, or `PolicyAuthority` change.
#[derive(Debug, Clone)]
pub struct DesktopProjection {
    pub revision: u64,
    pub config: WifeConfig,
    pub character: Character,
    pub characters: Vec<CharacterSummary>,
    pub voice_assets: Vec<VoiceEmotionAsset>,
    pub voiceprint_sample_count: usize,
    pub awake: bool,
    pub days_together: u64,
    pub status_message: Option<String>,
    pub dialogue: Vec<DialogueItem>,
    pub mood_items: Vec<(String, String)>,
    pub emotion_values: Vec<(String, f64)>,
    pub leanings: Leanings,
    pub memories: Vec<MemoryItem>,
    pub open_threads: Vec<ThreadRecord>,
    pub recent_thoughts: Vec<HumanThoughtEntry>,
    pub recent_unsaid: Vec<UnsaidEntry>,
    pub requirements: Vec<PreferenceRow>,
    pub policy: PreferencePolicy,
    pub cold_start_has_first_met: bool,
    pub cold_start_has_greeted: bool,
    pub cold_start_voiceprint_collected: usize,
    pub avatar_revision: u64,
}

impl DesktopProjection {
    pub fn minimal(config: WifeConfig, character: Character) -> Self {
        Self {
            revision: 1,
            config,
            character,
            characters: Vec::new(),
            voice_assets: Vec::new(),
            voiceprint_sample_count: 0,
            awake: false,
            days_together: 1,
            status_message: None,
            dialogue: Vec::new(),
            mood_items: Vec::new(),
            emotion_values: Vec::new(),
            leanings: Leanings::default(),
            memories: Vec::new(),
            open_threads: Vec::new(),
            recent_thoughts: Vec::new(),
            recent_unsaid: Vec::new(),
            requirements: Vec::new(),
            policy: PreferencePolicy::default(),
            cold_start_has_first_met: false,
            cold_start_has_greeted: false,
            cold_start_voiceprint_collected: 0,
            avatar_revision: 0,
        }
    }
}

/// Complete unidirectional host handle passed into `WifeUiState`.
pub struct UiRuntimeChannels {
    pub cmd_tx: RuntimeCommandSender,
    pub ui_projection_rx: watch::Receiver<Arc<UiProjection>>,
    pub desktop_projection_rx: watch::Receiver<Arc<DesktopProjection>>,
}

impl UiRuntimeChannels {
    pub fn new(
        cmd_tx: RuntimeCommandSender,
        ui_projection_rx: watch::Receiver<Arc<UiProjection>>,
        desktop_projection_rx: watch::Receiver<Arc<DesktopProjection>>,
    ) -> Self {
        Self {
            cmd_tx,
            ui_projection_rx,
            desktop_projection_rx,
        }
    }
}
