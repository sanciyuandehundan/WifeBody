//! Wife desktop native Rust UI (`wife-ui`) built on `tao` + `wry` (Windows WebView2).
//! Zero legacy `egui` dependency or permanent dashboard window.

mod mobile_panel;
mod profile;
mod settings;
pub mod commands;
pub mod hotkeys;
pub mod ipc;
pub mod onboarding_modal;
pub mod spotlight;
pub mod state;
pub mod theme;
pub mod tray;
pub mod voice;
pub mod window;

pub use commands::{
    CreateCharacterCommand, DesktopProjection, RuntimeCommand, RuntimeCommandSender,
    SaveCharacterProfileCommand, UiRuntimeChannels,
};
pub use hotkeys::{is_tap, parse_hotkey, tap_vk, HotkeyManager, HotkeySpec, TapWatcher, VK_RCONTROL};
pub use ipc::{
    build_capsule_snapshot, build_i18n_bundle, build_modal_snapshot, handle_ui_command,
    CommandSideEffects, UiCommand,
};
pub use onboarding_modal::{
    BlankCanvasCharacterDraft, FirstLaunchModalState, FirstLaunchStep, ModelCatalogUiState,
    ModelSlotUiItem, MultiConditionVoiceprintState, SlotDownloadState, VoiceprintPromptSpec,
    VoiceprintSlotState, VOICEPRINT_PROMPT_SPECS,
};
pub use spotlight::{
    compute_capsule_window_bounds, CapsuleSpring, GlassAppearanceSettings, PendingVoiceConfirm,
    Point2, Rect2, SpotlightAction, SpotlightState, AVATAR_INSET, CAPSULE_MAX_WIDTH,
    CAPSULE_SHADOW_PAD, SPOTLIGHT_WINDOW_TITLE, SUBTITLE_HOLD_AFTER_AUDIO, TYPING_IDLE_TIMEOUT,
};
pub use state::{
    extract_event_media, format_timestamp, humanize_speak_strategy, humanize_thought_trigger,
    humanize_unsaid_reason, CharacterEditorState, ColdStartOnboardingState, DeviceSettings,
    DialogueItem, HerPcPreviewState, HumanThoughtEntry, MainTab, MemoryItem, MemorySubTab,
    ModalMode, PolicySummary, PolicySummaryItem, UnsaidEntry, VoiceprintStatus, WhoIsSheSubTab,
    WifeUiState, AUTO_VOICEPRINT_TARGET_UTTERANCES, REQUIREMENT_PRESETS,
};
pub use theme::{
    detect_system_dark_mode, load_app_icon_rgba, load_app_icon_rgba_for_theme,
    load_avatar_data_url, load_tao_icon_for_theme, make_circular_avatar_rgba,
    resolve_character_avatar_path, resolve_theme_dark, RgbaColor, ThemePreference, WifePalette,
    DESKTOP_LIQUID_GLASS_ENABLED,
};
pub use tray::{TrayCommand, TrayManager, TrayMenuItem, TrayMenuModel};
pub use window::{
    attach_bus_listeners, build_hotkey_bindings, extract_inner_thought, run_desktop_ui,
};
