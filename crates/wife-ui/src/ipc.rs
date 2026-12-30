//! Typed JSON IPC protocol and state snapshot serializers between Rust `WifeUiState`
//! and the native `tao` + `wry` WebView2 views (Floating Avatar Capsule & On-Demand Calm Modal).
//!
//! 100% pure ASCII English; all user-facing strings are dynamically exported from `wife-i18n`.

use crate::mobile_panel::MobileAction;
use crate::onboarding_modal::{FirstLaunchStep, VOICEPRINT_PROMPT_SPECS};
use crate::spotlight::{SpotlightAction, CAPSULE_SHADOW_PAD, CTX_MENU_SHADOW_PAD};
use crate::state::{ModalMode, WifeUiState, REQUIREMENT_PRESETS};
use crate::theme::{
    load_avatar_data_url, resolve_character_avatar_path, resolve_theme_dark, ThemePreference,
};
use base64::Engine;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use wife_core::autostart::Win32RunRegistry;
use wife_i18n::{his, Lang, UiKey};
use wife_services::addon_api::LaunchKind;

/// Native window side effects requested by handling a WebView IPC command.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct CommandSideEffects {
    pub drag_capsule: bool,
    pub drag_modal: bool,
    pub focus_capsule: bool,
    pub resize_capsule: Option<(f32, f32)>,
    pub toggle_ctx_menu: bool,
    pub close_ctx_menu: bool,
    pub ctx_menu_blur: bool,
    pub resize_ctx_menu: Option<(f32, f32)>,
    pub sync_capsule: bool,
    pub sync_ctx_menu: bool,
    pub sync_modal: bool,
    pub open_modal: bool,
    pub close_modal: bool,
    pub theme_changed: bool,
    pub hotkeys_changed: bool,
    pub click_through_changed: bool,
    pub copy_clipboard: Option<String>,
    pub toast: Option<String>,
}

/// Typed IPC messages sent from WebView JS via `window.ipc.postMessage(JSON.stringify(cmd))`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiCommand {
    Ready {
        view: String,
    },
    DragCapsule,
    DragModal,
    FocusCapsule,
    ResizeCapsule {
        width: f32,
        height: f32,
    },
    ToggleCtxMenu,
    CloseCtxMenu,
    CtxMenuBlur,
    ResizeCtxMenu {
        width: f32,
        height: f32,
    },
    SetCapsuleTyping {
        open: bool,
    },
    SetCapsuleRecap {
        open: bool,
    },
    TouchCapsuleRecap,
    SetRepositionMode {
        active: bool,
    },
    CollapseCapsule,
    SubmitText {
        text: String,
    },
    InterruptSpeaking,
    ConfirmVoice {
        text: Option<String>,
    },
    CancelVoice,
    ToggleThought,
    ToggleWake,
    OpenModal {
        mode: String,
        tab: Option<String>,
        step: Option<String>,
    },
    CloseModal,
    SetSettingsTab {
        tab: String,
    },
    SaveSettings,
    RedetectDevices,
    SetThemeMode {
        mode: String,
    },
    SetUiLanguage {
        lang: String,
    },
    SetGlassAppearance {
        idle_opacity: Option<f32>,
        active_opacity: Option<f32>,
        her_text_opacity: Option<f32>,
        glass_blur: Option<u32>,
        collapse_delay_secs: Option<u32>,
        avatar_size: Option<f32>,
        mouse_invisible: Option<bool>,
    },
    SetSubtitles {
        show_thought: Option<bool>,
        reply_subtitles: Option<bool>,
        voice_subtitles: Option<bool>,
    },
    SetHotkeys {
        type_focus: String,
        toggle_window: String,
        toggle_recap: Option<String>,
        toggle_mic: String,
        push_to_talk: String,
        spotlight_pinned: bool,
    },
    SetStartup {
        auto_start: bool,
        auto_wake: bool,
    },
    UploadAvatarDataUrl {
        data_url: String,
        target: String,
    },
    SwitchCharacter {
        char_id: String,
    },
    UpdateCharacterProfile {
        name: String,
        address: String,
        personality: String,
        scenario: String,
    },
    CreateCharacter {
        name: String,
        address: String,
        personality: String,
        scenario: String,
        avatar_data_url: Option<String>,
    },
    ImportCharacterCard {
        card_json: String,
        replace_active: bool,
        avatar_data_url: Option<String>,
    },
    AddRequirement {
        text: String,
    },
    RemoveRequirement {
        id: i64,
    },
    UpdateRequirement {
        id: i64,
        text: String,
    },
    DecideRequirement {
        id: i64,
        accept: bool,
    },
    RetryRequirement {
        id: i64,
    },
    SetAudioDevices {
        input_device: Option<String>,
        output_device: Option<String>,
        volume_percent: Option<u8>,
        bt_keep_alive: Option<bool>,
        voice_confirm: Option<bool>,
        backchannels: Option<bool>,
    },
    PreviewVoice {
        emotion: String,
    },
    PreviewReferenceVoice {
        emotion: String,
    },
    SetVoicePreviewText {
        text: String,
    },
    ImportVoiceFiles {
        emotion: Option<String>,
    },
    ImportVoiceFolder,
    CommitVoiceDraft,
    DiscardVoiceDraft,
    EnrollVoiceprintSlot {
        slot_index: usize,
    },
    SkipVoiceprintSlot,
    SetVoiceprintSlot {
        slot_index: usize,
    },
    ClearVoiceprint,
    SetBrainConfig {
        mode: Option<String>,
        manifest_path: Option<String>,
        vram_mode: Option<String>,
        cloud_provider: Option<String>,
        cloud_base_url: Option<String>,
        cloud_model: Option<String>,
        cloud_key_env: Option<String>,
        cloud_permissions: Option<Value>,
    },
    ToggleIgpuApp {
        path: String,
        enable: bool,
    },
    RefreshIgpuProcesses,
    PickIgpuApp,
    SetSenseToggle {
        key: String,
        value: bool,
    },
    SetPrivacyList {
        kind: String,
        items: Vec<String>,
    },
    MobileCmd {
        action: String,
        payload: Option<Value>,
    },
    ToggleSandbox {
        enabled: bool,
    },
    EnableSandboxElevated,
    ToggleAddon {
        addon_id: String,
        enabled: bool,
    },
    OpenAddonSettings {
        addon_id: String,
    },
    ModelDownloadSlot {
        slot_id: String,
    },
    ModelPauseSlot {
        slot_id: String,
    },
    ModelDownloadAll,
    RefreshModels,
    SetWizardStep {
        step: String,
    },
    CompleteWizard,
    OpenClip {
        path: String,
        media_type: String,
    },
    CopyText {
        text: String,
    },
}

/// Builds the full localized UI string table for the active `his_lang`.
pub fn build_i18n_bundle() -> Value {
    let map = his().export_ui_catalog();
    serde_json::to_value(map).unwrap_or_else(|_| json!({}))
}

fn active_avatar_url(st: &WifeUiState) -> Option<String> {
    let path = resolve_character_avatar_path(
        &st.character.profile_path,
        &st.character.state_dir,
        &st.project_root,
        false,
    );
    load_avatar_data_url(path.as_deref())
}

fn encode_her_pc_frame_data_url(st: &WifeUiState) -> Option<String> {
    if let Some((w, h, ref rgba)) = st.her_pc_preview.latest_screenshot_rgba {
        if let Some(img) = image::RgbaImage::from_raw(w as u32, h as u32, rgba.clone()) {
            let mut buf = std::io::Cursor::new(Vec::new());
            if image::DynamicImage::ImageRgba8(img)
                .write_to(&mut buf, image::ImageFormat::Png)
                .is_ok()
            {
                let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
                return Some(format!("data:image/png;base64,{b64}"));
            }
        }
    }
    if let Some(ref path) = st.her_pc_preview.latest_screenshot_path {
        return load_avatar_data_url(Some(path.as_path()));
    }
    None
}

/// Serializes the compact live snapshot pushed to the Floating Avatar Capsule WebView.
pub fn build_capsule_snapshot(st: &WifeUiState, dark: bool) -> Value {
    let sp = &st.spotlight;
    let ap = &sp.appearance;
    let disp_name = st.display_character_name();
    let failed_notice = sp
        .failed_send
        .as_ref()
        .map(|f| his().text(f.notice).into_string());
    let failed_text = sp.failed_send.as_ref().map(|f| f.message.text.clone());
    let hotkey_toggle_recap = match st
        .config
        .values
        .get("hotkey_toggle_recap")
        .and_then(|v| v.as_str())
    {
        Some(s) => s.trim(),
        None => crate::hotkeys::DEFAULT_HOTKEY_TOGGLE_RECAP,
    };

    json!({
        "i18n": build_i18n_bundle(),
        "theme": if dark { "dark" } else { "light" },
        "theme_mode": st.theme_pref.as_config_str(),
        "shadow_pad": CAPSULE_SHADOW_PAD,
        "awake": st.awake,
        "character_id": st.character.id,
        "character_name": disp_name,
        "avatar_url": active_avatar_url(st),
        "avatar_rev": st.avatar_revision,
        "appearance": {
            "idle_opacity": ap.idle_opacity,
            "active_opacity": ap.active_opacity,
            "her_text_opacity": ap.her_text_opacity,
            "glass_blur": ap.glass_blur,
            "collapse_delay_secs": ap.collapse_delay_secs,
            "avatar_size": ap.avatar_size,
            "mouse_invisible": ap.mouse_invisible,
        },
        "policy": {
            "reply_subtitles": st.policy.reply_subtitles,
            "voice_subtitles": st.policy.voice_subtitles,
        },
        "live": {
            "visible": sp.visible,
            "pinned": sp.pinned,
            "typing_open": sp.typing_open,
            "recap_open": sp.recap_open,
            "recent_turns": sp.recent_turns,
            "reposition_mode": sp.reposition_mode,
            "effective_click_through": sp.effective_click_through(),
            "focus_input": sp.focus_input_next_frame,
            "show_thought": sp.show_inner_thought,
            "is_speaking": sp.is_speaking || sp.audio_playing,
            "is_listening": sp.is_listening,
            "his_text": sp.voice_partial,
            "thought_text": sp.her_inner_thought,
            "her_text": sp.her_reply,
            "pending_voice": sp.pending_voice.as_ref().map(|p| json!({
                "text": p.text,
                "unsure": p.unsure,
            })),
            "failed_notice": failed_notice,
            "failed_text": failed_text,
            "input_text": sp.input_text,
            "hotkey_type_focus": st.devices.hotkey_type_focus,
            "hotkey_toggle_recap": hotkey_toggle_recap,
        },
        "status_message": st.status_message,
    })
}

/// Serializes the lightweight live snapshot pushed to the dedicated Right-Click Context Menu popup WebView.
pub fn build_ctx_menu_snapshot(st: &WifeUiState, dark: bool) -> Value {
    let sp = &st.spotlight;
    let hotkey_toggle_recap = match st
        .config
        .values
        .get("hotkey_toggle_recap")
        .and_then(|v| v.as_str())
    {
        Some(s) => s.trim(),
        None => crate::hotkeys::DEFAULT_HOTKEY_TOGGLE_RECAP,
    };

    json!({
        "i18n": build_i18n_bundle(),
        "theme": if dark { "dark" } else { "light" },
        "awake": st.awake,
        "shadow_pad": CTX_MENU_SHADOW_PAD,
        "live": {
            "typing_open": sp.typing_open,
            "recap_open": sp.recap_open,
            "show_thought": sp.show_inner_thought,
            "hotkey_type_focus": st.devices.hotkey_type_focus,
            "hotkey_toggle_recap": hotkey_toggle_recap,
        },
    })
}

/// Serializes the full state snapshot pushed to the On-Demand Calm Liquid-Glass Modal WebView.
pub fn build_modal_snapshot(st: &WifeUiState, dark: bool) -> Value {
    let his_loc = his();
    let (mode_str, settings_tab) = match &st.modal_mode {
        ModalMode::Closed => ("closed", "character"),
        ModalMode::Settings { tab } => ("settings", tab.as_str()),
        ModalMode::FirstLaunch => ("wizard", "character"),
        ModalMode::MindInspector => ("inspector", "character"),
        ModalMode::HerPc => ("her_pc", "character"),
    };

    let chars: Vec<Value> = st
        .characters
        .iter()
        .map(|c| {
            let av_url = load_avatar_data_url(c.avatar_path.as_deref());
            json!({
                "id": c.id,
                "name": c.name,
                "lang": c.primary_language,
                "active": c.id == st.character.id,
                "avatar_url": av_url,
            })
        })
        .collect();

    let presets: Vec<Value> = REQUIREMENT_PRESETS
        .iter()
        .map(|(lbl, txt)| {
            json!({
                "label": his_loc.text(*lbl).as_str(),
                "text": his_loc.text(*txt).as_str(),
            })
        })
        .collect();

    let requirements: Vec<Value> = st
        .requirements
        .iter()
        .map(|r| {
            json!({
                "id": r.id,
                "content": r.content,
                "from_chat": r.source_event_id.is_some(),
                "state": format!("{:?}", r.settings_state).to_ascii_lowercase(),
                "has_proposal": r.proposal.is_some(),
            })
        })
        .collect();

    let memories: Vec<Value> = st
        .memories
        .iter()
        .take(40)
        .map(|m| {
            json!({
                "id": m.id,
                "kind": m.kind,
                "content": m.content,
                "media_type": m.media_type,
                "media_path": m.media_path.as_ref().map(|p| p.display().to_string()),
            })
        })
        .collect();

    let threads: Vec<Value> = st
        .open_threads
        .iter()
        .take(20)
        .map(|t| {
            json!({
                "subject": t.subject,
                "summary": t.summary,
            })
        })
        .collect();

    let policy_items: Vec<Value> = st
        .policy_summary
        .items
        .iter()
        .map(|i| {
            json!({
                "category": i.category,
                "text": i.text,
                "is_custom": i.is_custom,
            })
        })
        .collect();

    let voice_moods: Vec<Value> = crate::voice::VOICES
        .iter()
        .map(|(key, lbl_key)| {
            let asset = st.voice_assets.iter().find(|a| a.emotion == *key);
            let status = match asset {
                Some(a) if a.preview_synth_wav.is_some() => "ready_cached",
                Some(a) if a.has_reference => "ready",
                Some(_) => "registered",
                None => "empty",
            };
            json!({
                "key": *key,
                "label": his_loc.text(*lbl_key).as_str(),
                "sample": crate::voice::default_preview_text(key, &st.character.primary_language),
                "status": status,
                "has_reference": asset.is_some_and(|a| a.has_reference),
                "playing_synth": st.voice_work.is_playing_synth(key),
                "playing_ref": st.voice_work.is_playing_ref(key),
            })
        })
        .collect();

    let input_devices: Vec<Value> = st
        .devices
        .input_devices
        .iter()
        .map(|d| json!({ "id": d.id, "name": d.name, "is_default": d.is_default }))
        .collect();
    let output_devices: Vec<Value> = st
        .devices
        .output_devices
        .iter()
        .map(|d| json!({ "id": d.id, "name": d.name, "is_default": d.is_default }))
        .collect();

    let brains: Vec<Value> = st
        .devices
        .brains
        .iter()
        .map(|b| {
            let folder_name = b
                .manifest_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or(&b.title)
                .to_string();
            json!({
                "folder": folder_name,
                "title": b.title,
                "manifest_path": b.manifest_path.display().to_string(),
            })
        })
        .collect();

    let assigned_items =
        crate::settings::build_igpu_assigned(&st.devices.gpu_status, &st.devices.igpu_snapshot);
    let assigned_paths: Vec<String> = assigned_items.iter().map(|a| a.path.clone()).collect();
    let igpu_assigned: Vec<Value> = assigned_items
        .into_iter()
        .map(|a| {
            json!({
                "path": a.path,
                "name": a.name,
                "assigned": a.assigned,
                "state": a.state.as_str(),
                "dgpu_mib": a.dgpu_mib,
            })
        })
        .collect();

    let self_exe = std::env::current_exe().ok();
    let igpu_candidates: Vec<Value> = crate::settings::build_igpu_candidates(
        &st.devices.igpu_snapshot,
        &assigned_paths,
        self_exe.as_deref(),
    )
    .into_iter()
    .map(|c| {
        json!({
            "name": c.name,
            "path": c.path,
            "dgpu_mib": c.dgpu_mib,
        })
    })
    .collect();

    let disabled_addons = st.config.get_string_list("disabled_addons");
    let addons: Vec<Value> = st
        .devices
        .discovered_addons
        .iter()
        .map(|a| {
            json!({
                "id": a.addon_id,
                "name": a.name,
                "enabled": !disabled_addons.contains(&a.addon_id),
                "has_settings": a.settings.is_some(),
            })
        })
        .collect();

    let cloud_providers: Vec<Value> = crate::settings::CLOUD_PROVIDERS
        .iter()
        .map(|(id, url, env, models)| {
            json!({
                "id": *id,
                "url": *url,
                "env": *env,
                "models": *models,
            })
        })
        .collect();

    let wizard_avatar_url = (!st.first_launch.draft.avatar_path.trim().is_empty())
        .then(|| load_avatar_data_url(Some(Path::new(&st.first_launch.draft.avatar_path))))
        .flatten();

    let thoughts: Vec<Value> = st
        .recent_thoughts
        .iter()
        .map(|t| {
            json!({
                "id": t.id,
                "time": t.time_label,
                "trigger": t.trigger_label,
                "spoke": t.spoke_label,
                "inner_thought": t.inner_thought,
                "interpretation": t.interpretation,
                "reply": t.reply_summary,
                "next_seed": t.next_seed,
            })
        })
        .collect();

    let unsaid: Vec<Value> = st
        .recent_unsaid
        .iter()
        .map(|u| {
            json!({
                "id": u.id,
                "time": u.time_label,
                "reason": u.reason_label,
                "text": u.text,
                "about": u.about,
            })
        })
        .collect();

    let moods: Vec<String> = st
        .mood_items
        .iter()
        .map(|(name, deg)| crate::profile::mood_label(name, deg))
        .collect();

    let her_pc_actions: Vec<Value> = st
        .her_pc_preview
        .recent_actions
        .iter()
        .rev()
        .take(25)
        .map(|a| {
            json!({
                "timestamp_ms": a.timestamp_ms,
                "action": a.action,
                "detail": a.detail,
            })
        })
        .collect();

    let cloud_perms = st
        .config
        .values
        .get("cloud_permissions")
        .cloned()
        .unwrap_or_else(|| json!({"redact": true}));

    let char_dir = st
        .character
        .profile_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| st.config.data_dir.join("characters").join(&st.character.id));
    let card_compile_status =
        wife_services::characters::live_card_compile_status(&char_dir, st.awake).as_str();

    json!({
        "i18n": build_i18n_bundle(),
        "mode": mode_str,
        "settings_tab": settings_tab,
        "theme": if dark { "dark" } else { "light" },
        "theme_mode": st.theme_pref.as_config_str(),
        "ui_language": st.config.ui_language().code(),
        "awake": st.awake,
        "days_together": st.days_together,
        "status_message": st.status_message,
        "project_root": crate::settings::display_path(&st.project_root),
        "character": {
            "id": st.character.id,
            "name": st.editor.name,
            "display_name": st.display_character_name(),
            "address": st.editor.address,
            "primary_language": st.editor.primary_language,
            "personality": st.editor.profile_summary,
            "scenario": st.editor.scenario,
            "avatar_url": active_avatar_url(st),
            "card_compile_status": card_compile_status,
        },
        "characters": chars,
        "memories": memories,
        "open_threads": threads,
        "moods": moods,
        "requirements": requirements,
        "requirement_presets": presets,
        "policy_summary": {
            "headline": st.policy_summary.headline,
            "items": policy_items,
        },
        "appearance": {
            "idle_opacity": st.spotlight.appearance.idle_opacity,
            "active_opacity": st.spotlight.appearance.active_opacity,
            "her_text_opacity": st.spotlight.appearance.her_text_opacity,
            "glass_blur": st.spotlight.appearance.glass_blur,
            "collapse_delay_secs": st.spotlight.appearance.collapse_delay_secs,
            "avatar_size": st.spotlight.appearance.avatar_size,
            "mouse_invisible": st.spotlight.appearance.mouse_invisible,
            "reposition_mode": st.spotlight.reposition_mode,
            "show_thought": st.spotlight.show_inner_thought,
            "reply_subtitles": st.policy.reply_subtitles,
            "voice_subtitles": st.policy.voice_subtitles,
        },
        "hotkeys": {
            "type_focus": st.devices.hotkey_type_focus,
            "toggle_window": st.devices.hotkey_toggle_window,
            "toggle_recap": st.devices.hotkey_toggle_recap,
            "toggle_mic": st.devices.hotkey_toggle_mic,
            "push_to_talk": st.devices.hotkey_push_to_talk,
            "spotlight_pinned": st.devices.spotlight_pinned,
            "auto_start": st.devices.auto_start,
            "auto_wake": st.devices.auto_wake,
        },
        "audio": {
            "input_devices": input_devices,
            "output_devices": output_devices,
            "selected_input": st.devices.selected_input_device,
            "selected_output": st.devices.selected_output_device,
            "volume_percent": st.devices.tts_output_volume_percent,
            "bt_keep_alive": st.devices.bluetooth_always_listen,
            "bt_hfp_warning": st.devices.bluetooth_hfp_warning,
            "voice_confirm": st.policy.voice_confirm_before_send,
            "backchannels": st.policy.backchannels_enabled,
            "voiceprint_count": st.voiceprint.sample_count,
            "voiceprint_recording": st.voiceprint.recording,
            "preview_text": st.voice_work.preview_text,
            "voice_message": st.voice_work.message,
            "voice_busy": st.voice_work.is_busy(),
            "voice_progress": st.voice_work.progress,
            "voice_draft_count": st.voice_work.candidates.len(),
            "moods": voice_moods,
        },
        "brain": {
            "execution_mode": st.config.get_str("cognition_execution_mode"),
            "active_brain": st.config.get_str("active_brain"),
            "selected_manifest": st.config.get_str("active_brain"),
            "vram_mode": st.config.vram_mode().unwrap_or("auto"),
            "brains": brains,
            "cloud_providers": cloud_providers,
            "cloud_provider": st.config.get_str("cloud_provider"),
            "cloud_base_url": st.config.get_str("cloud_base_url"),
            "cloud_model": st.config.get_str("cloud_model"),
            "cloud_key_env": st.config.get_str("cloud_key_env"),
            "cloud_key_present": !st.config.get_str("cloud_key_env").is_empty()
                && std::env::var(st.config.get_str("cloud_key_env")).is_ok(),
            "cloud_permissions": cloud_perms,
            "igpu_assigned": igpu_assigned,
            "igpu_candidates": igpu_candidates,
        },
        "senses": {
            "sees_screen": st.config.get_bool("sees_screen", st.policy.sees_screen),
            "screen_text_enabled": st.config.get_bool("screen_text_enabled", st.policy.screen_text_enabled),
            "microphone_enabled": st.config.get_bool("microphone_enabled", st.policy.mic_enabled),
            "system_audio_enabled": st.config.get_bool("system_audio_enabled", st.policy.ambient_audio_enabled),
            "voiceprint_check": st.config.get_bool("voiceprint_check", st.policy.voiceprint_check),
            "camera": st.config.get_bool("camera", st.policy.camera_enabled),
            "heart_rate": st.config.get_bool("heart_rate", st.policy.heart_rate_enabled),
            "health_sleep": st.config.get_bool("health_sleep", st.policy.health_sleep_enabled),
            "motion_activity": st.config.get_bool("motion_activity", st.policy.motion_activity_enabled),
            "device_state": st.config.get_bool("device_state", st.policy.device_state_enabled),
            "location_enabled": st.config.get_bool("location_enabled", st.policy.location_enabled),
            "window_title_redacted": st.config.get_bool("window_title_redacted", st.policy.window_title_redacted),
            "masked_words": st.policy.screen_private_names,
        },
        "mobile": st.mobile.to_json(&st.config),
        "space": {
            "her_life_enabled": st.config.get_bool("her_life_enabled", st.policy.her_life_enabled),
            "her_pc_enabled": st.config.get_bool("her_pc", st.policy.her_pc_enabled),
            "her_sandbox_enabled": st.config.get_bool("her_sandbox_enabled", false),
            "sandbox_available": st.devices.sandbox_available,
            "her_sandbox_install_allowed": st.config.get_bool("her_sandbox_install", st.policy.her_sandbox_install_allowed),
            "his_pc_control_allowed": st.config.get_bool("his_pc_control", st.policy.his_pc_control_allowed),
            "addons_acting_allowed": st.config.get_bool("addons_acting_allowed", st.policy.addons_acting_allowed),
            "addons": addons,
        },
        "models": st.model_catalog.to_json(),
        "wizard": {
            "session_id": st.wizard_session_id,
            "step": st.first_launch.step.as_str(),
            "auto_opened": st.first_launch.auto_opened_for_missing_models,
            "draft": {
                "name": st.first_launch.draft.name,
                "address": st.first_launch.draft.address,
                "primary_language": st.first_launch.draft.primary_language,
                "personality": st.first_launch.draft.personality,
                "scenario": st.first_launch.draft.scenario,
                "avatar_url": wizard_avatar_url,
                "created": st.first_launch.draft.created,
            },
            "voiceprint": st.first_launch.vp.to_json(),
        },
        "inspector": {
            "current_thought": st.spotlight.her_inner_thought,
            "interpretation": st.spotlight.her_interpretation,
            "next_seed": st.spotlight.her_next_seed,
            "thoughts": thoughts,
            "unsaid": unsaid,
        },
        "her_pc": {
            "allowed": st.her_pc_preview.allowed,
            "running": st.her_pc_preview.running,
            "summary": st.her_pc_preview.status_summary(),
            "last_url": st.her_pc_preview.last_url,
            "sandbox_status": st.her_pc_preview.sandbox_status,
            "screenshot_data_url": encode_her_pc_frame_data_url(st),
            "screenshot_caption": st.her_pc_preview.screenshot_caption,
            "recent_actions": her_pc_actions,
        },
    })
}

/// Applies a typed IPC command from either WebView to `WifeUiState`, dispatches host callbacks
/// safely outside the lock, and returns any native window side effects for the event loop.
pub fn handle_ui_command(
    state: &Arc<Mutex<WifeUiState>>,
    cmd: UiCommand,
    use_win32_autostart: bool,
) -> CommandSideEffects {
    let mut fx = CommandSideEffects::default();
    let autostart: Option<&dyn wife_core::autostart::AutoStartBackend> = if use_win32_autostart {
        Some(&Win32RunRegistry)
    } else {
        None
    };

    {
        let mut st = state.lock();
        match cmd {
            UiCommand::Ready { view } => {
                if view == "capsule" {
                    fx.sync_capsule = true;
                    fx.click_through_changed = true;
                } else if view == "ctx_menu" {
                    fx.sync_ctx_menu = true;
                } else {
                    fx.sync_modal = true;
                }
            }
            UiCommand::DragCapsule => {
                fx.drag_capsule = true;
                fx.close_ctx_menu = true;
            }
            UiCommand::DragModal => {
                fx.drag_modal = true;
            }
            UiCommand::FocusCapsule => {
                fx.focus_capsule = true;
            }
            UiCommand::ResizeCapsule { width, height } => {
                let w = width.clamp(56.0, 560.0);
                let h = height.clamp(56.0, 520.0);
                st.spotlight.last_viewport_width = w;
                st.spotlight.last_viewport_height = h;
                fx.resize_capsule = Some((w, h));
            }
            UiCommand::ToggleCtxMenu => {
                if st.spotlight.effective_click_through() {
                    fx.close_ctx_menu = true;
                } else if st.spotlight.reposition_mode {
                    st.spotlight.set_reposition_mode(false);
                    st.save_capsule_anchor();
                    fx.close_ctx_menu = true;
                    fx.click_through_changed = true;
                    fx.sync_capsule = true;
                    fx.sync_modal = true;
                } else {
                    fx.toggle_ctx_menu = true;
                    fx.sync_ctx_menu = true;
                }
            }
            UiCommand::CloseCtxMenu => {
                fx.close_ctx_menu = true;
            }
            UiCommand::CtxMenuBlur => {
                fx.ctx_menu_blur = true;
            }
            UiCommand::ResizeCtxMenu { width, height } => {
                let w = width.clamp(160.0, 420.0);
                let h = height.clamp(100.0, 420.0);
                fx.resize_ctx_menu = Some((w, h));
            }
            UiCommand::SetCapsuleTyping { open } => {
                if open {
                    st.spotlight.open_typing(Instant::now());
                    fx.focus_capsule = true;
                } else {
                    st.spotlight.close_typing();
                }
                fx.close_ctx_menu = true;
                fx.click_through_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
            }
            UiCommand::SetCapsuleRecap { open } => {
                if open {
                    st.spotlight.open_recap(Instant::now());
                    fx.focus_capsule = true;
                } else {
                    st.spotlight.close_recap();
                }
                fx.close_ctx_menu = true;
                fx.click_through_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
            }
            UiCommand::TouchCapsuleRecap => {
                st.spotlight.touch_recap_activity(Instant::now());
            }
            UiCommand::SetRepositionMode { active } => {
                st.spotlight.set_reposition_mode(active);
                if !active {
                    st.save_capsule_anchor();
                } else {
                    fx.focus_capsule = true;
                }
                fx.close_ctx_menu = true;
                fx.click_through_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::CollapseCapsule => {
                st.spotlight.collapse_to_avatar();
                fx.close_ctx_menu = true;
                fx.click_through_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
            }
            UiCommand::SubmitText { text } => {
                st.spotlight.input_text = text;
                if let Some(action) = st.spotlight.submit_current_input() {
                    st.handle_spotlight_action(action);
                }
                fx.click_through_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
            }
            UiCommand::InterruptSpeaking => {
                st.spotlight.is_speaking = false;
                st.spotlight.audio_playing = false;
                st.spotlight.subtitle_hold_until = None;
                st.handle_spotlight_action(SpotlightAction::InterruptSpeaking);
                fx.sync_capsule = true;
            }
            UiCommand::ConfirmVoice { text } => {
                if let Some(ref edited) = text {
                    if let Some(pending) = st.spotlight.pending_voice.as_mut() {
                        pending.text = edited.clone();
                    }
                }
                let action = st
                    .spotlight
                    .confirm_pending_voice()
                    .unwrap_or(SpotlightAction::ConfirmVoice(text));
                st.handle_spotlight_action(action);
                fx.click_through_changed = true;
                fx.sync_capsule = true;
            }
            UiCommand::CancelVoice => {
                let action = st
                    .spotlight
                    .cancel_pending_voice()
                    .unwrap_or(SpotlightAction::CancelVoice);
                st.handle_spotlight_action(action);
                fx.click_through_changed = true;
                fx.sync_capsule = true;
            }
            UiCommand::ToggleThought => {
                let show = !st.spotlight.show_inner_thought;
                st.spotlight.show_inner_thought = show;
                st.config
                    .values
                    .insert("show_inner_thought".into(), json!(show));
                st.save_config_logged("toggle_thought");
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::ToggleWake => {
                if st.awake {
                    st.rest_her();
                } else {
                    st.wake_her();
                }
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::OpenModal { mode, tab, step } => {
                match mode.as_str() {
                    "wizard" => {
                        let stp = step
                            .as_deref()
                            .map(FirstLaunchStep::from_str_code)
                            .unwrap_or(FirstLaunchStep::Models);
                        st.open_first_launch_modal(stp);
                    }
                    "inspector" => {
                        st.open_mind_inspector();
                    }
                    "her_pc" => {
                        st.open_her_pc();
                    }
                    _ => {
                        st.open_settings_modal(tab.as_deref().unwrap_or("character"));
                    }
                }
                fx.close_ctx_menu = true;
                fx.open_modal = true;
                fx.sync_modal = true;
            }
            UiCommand::CloseModal => {
                st.close_modal();
                fx.close_modal = true;
                fx.sync_capsule = true;
            }
            UiCommand::SetSettingsTab { tab } => {
                st.modal_mode = ModalMode::Settings { tab };
                fx.sync_modal = true;
            }
            UiCommand::SaveSettings => {
                if let Err(e) = st.save_device_settings(autostart) {
                    st.status_message = his().fmt_error_config_save(&e.to_string()).into_string();
                }
                fx.hotkeys_changed = true;
                fx.toast = Some(st.status_message.clone());
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::RedetectDevices => {
                crate::settings::refresh(&mut st);
                fx.sync_modal = true;
            }
            UiCommand::SetThemeMode { mode } => {
                let pref = ThemePreference::from_config_str(&mode);
                st.set_theme_preference(pref);
                fx.theme_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::SetUiLanguage { lang } => {
                match Lang::try_from_code(&lang) {
                    Some(parsed) => {
                        if let Err(e) = st.apply_ui_language(parsed) {
                            st.status_message =
                                his().fmt_error_config_save(&e.to_string()).into_string();
                        }
                    }
                    None => {
                        st.status_message = format!("unsupported UI language code: {lang}");
                    }
                }
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::SetGlassAppearance {
                idle_opacity,
                active_opacity,
                her_text_opacity,
                glass_blur,
                collapse_delay_secs,
                avatar_size,
                mouse_invisible,
            } => {
                if let Some(v) = idle_opacity {
                    let clamped = v.clamp(0.15, 1.0);
                    st.spotlight.appearance.idle_opacity = clamped;
                    st.config
                        .values
                        .insert("glass_idle_opacity".into(), json!(clamped));
                }
                if let Some(v) = active_opacity {
                    let clamped = v.clamp(0.50, 1.0);
                    st.spotlight.appearance.active_opacity = clamped;
                    st.config
                        .values
                        .insert("glass_active_opacity".into(), json!(clamped));
                }
                if let Some(v) = her_text_opacity {
                    let clamped = v.clamp(0.88, 1.0);
                    st.spotlight.appearance.her_text_opacity = clamped;
                    st.config
                        .values
                        .insert("her_text_opacity".into(), json!(clamped));
                }
                if let Some(v) = glass_blur {
                    let clamped = v.clamp(8, 36);
                    st.spotlight.appearance.glass_blur = clamped;
                    st.config
                        .values
                        .insert("glass_blur_px".into(), json!(clamped));
                }
                if let Some(v) = collapse_delay_secs {
                    let clamped = v.min(120);
                    st.spotlight.appearance.collapse_delay_secs = clamped;
                    st.config
                        .values
                        .insert("glass_collapse_delay_secs".into(), json!(clamped));
                }
                if let Some(v) = avatar_size {
                    let clamped = v.clamp(40.0, 84.0);
                    st.spotlight.appearance.avatar_size = clamped;
                    st.config
                        .values
                        .insert("avatar_size_px".into(), json!(clamped));
                }
                if let Some(v) = mouse_invisible {
                    st.spotlight.appearance.mouse_invisible = v;
                    if st.spotlight.reposition_mode {
                        st.spotlight.set_reposition_mode(false);
                        st.save_capsule_anchor();
                    }
                    st.config.values.insert("mouse_invisible".into(), json!(v));
                    fx.click_through_changed = true;
                    if v {
                        fx.close_ctx_menu = true;
                    }
                }
                st.save_config_logged("set_glass_appearance");
                fx.sync_capsule = true;
                fx.sync_modal = true;
            }
            UiCommand::SetSubtitles {
                show_thought,
                reply_subtitles,
                voice_subtitles,
            } => {
                if let Some(v) = show_thought {
                    st.spotlight.show_inner_thought = v;
                    st.config
                        .values
                        .insert("show_inner_thought".into(), json!(v));
                    st.save_config_logged("set_subtitles_thought");
                }
                let mut policy_dirty = false;
                if let Some(v) = reply_subtitles {
                    st.config.values.insert("reply_subtitles".into(), json!(v));
                    st.policy.reply_subtitles = v;
                    policy_dirty = true;
                }
                if let Some(v) = voice_subtitles {
                    st.config.values.insert("voice_subtitles".into(), json!(v));
                    st.policy.voice_subtitles = v;
                    policy_dirty = true;
                }
                if policy_dirty {
                    crate::settings::save_policy(&mut st);
                }
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::SetHotkeys {
                type_focus,
                toggle_window,
                toggle_recap,
                toggle_mic,
                push_to_talk,
                spotlight_pinned,
            } => {
                st.devices.hotkey_type_focus = type_focus;
                st.devices.hotkey_toggle_window = toggle_window;
                if let Some(recap) = toggle_recap {
                    st.devices.hotkey_toggle_recap = recap;
                }
                st.devices.hotkey_toggle_mic = toggle_mic;
                st.devices.hotkey_push_to_talk = push_to_talk;
                st.devices.spotlight_pinned = spotlight_pinned;
                let _ = st.save_device_settings(autostart);
                fx.hotkeys_changed = true;
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::SetStartup {
                auto_start,
                auto_wake,
            } => {
                st.devices.auto_start = auto_start;
                st.devices.auto_wake = auto_wake;
                let _ = st.save_device_settings(autostart);
                fx.sync_modal = true;
            }
            UiCommand::UploadAvatarDataUrl { data_url, target } => {
                match st.save_uploaded_avatar_data_url(&data_url, &target) {
                    Ok(_) => {
                        fx.toast = Some(his().text(UiKey::CommonSaved).into_string());
                    }
                    Err(e) => {
                        st.status_message = e.to_string();
                        fx.toast = Some(st.status_message.clone());
                    }
                }
                fx.sync_capsule = true;
                fx.sync_modal = true;
            }
            UiCommand::SwitchCharacter { char_id } => {
                if let Some(dir) = st
                    .characters
                    .iter()
                    .find(|c| c.id == char_id)
                    .map(|c| c.dir.clone())
                {
                    if let Err(e) = st.switch_character(&dir) {
                        st.status_message = e.to_string();
                    }
                }
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::UpdateCharacterProfile {
                name,
                address,
                personality,
                scenario,
            } => {
                match st.save_unified_character_profile(&name, &address, &personality, &scenario) {
                    Ok(()) => fx.toast = Some(st.status_message.clone()),
                    Err(e) => {
                        st.status_message = e.to_string();
                        fx.toast = Some(st.status_message.clone());
                    }
                }
                fx.sync_capsule = true;
                fx.sync_modal = true;
            }
            UiCommand::CreateCharacter {
                name,
                address,
                personality,
                scenario,
                avatar_data_url,
            } => {
                st.first_launch.draft.name = name;
                st.first_launch.draft.address = address;
                st.first_launch.draft.primary_language = "ja".to_string();
                st.first_launch.draft.personality = personality;
                st.first_launch.draft.scenario = scenario;
                match st.commit_blank_canvas_draft_with_avatar(avatar_data_url.as_deref()) {
                    Ok(()) => {
                        st.first_launch.step = FirstLaunchStep::HerVoice;
                        fx.toast = Some(st.status_message.clone());
                    }
                    Err(e) => {
                        st.status_message = e.to_string();
                        fx.toast = Some(st.status_message.clone());
                    }
                }
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::ImportCharacterCard {
                card_json,
                replace_active,
                avatar_data_url,
            } => {
                match st.import_character_card_json(
                    &card_json,
                    replace_active,
                    avatar_data_url.as_deref(),
                ) {
                    Ok(()) => {
                        if !replace_active {
                            st.first_launch.step = FirstLaunchStep::HerVoice;
                        }
                        fx.toast = Some(st.status_message.clone());
                    }
                    Err(e) => {
                        st.status_message = e.to_string();
                        fx.toast = Some(st.status_message.clone());
                    }
                }
                fx.sync_capsule = true;
                fx.sync_ctx_menu = true;
                fx.sync_modal = true;
            }
            UiCommand::AddRequirement { text } => {
                st.add_requirement(&text);
                fx.sync_modal = true;
            }
            UiCommand::RemoveRequirement { id } => {
                st.remove_requirement(id);
                fx.sync_modal = true;
            }
            UiCommand::UpdateRequirement { id, text } => {
                st.update_requirement(id, &text);
                fx.sync_modal = true;
            }
            UiCommand::DecideRequirement { id, accept } => {
                if let Some(row) = st.requirements.iter().find(|r| r.id == id).cloned() {
                    st.decide_requirement(&row, accept);
                }
                fx.sync_modal = true;
            }
            UiCommand::RetryRequirement { id } => {
                st.retry_requirement(id);
                fx.sync_modal = true;
            }
            UiCommand::SetAudioDevices {
                input_device,
                output_device,
                volume_percent,
                bt_keep_alive,
                voice_confirm,
                backchannels,
            } => {
                if let Some(v) = input_device {
                    st.devices.selected_input_device = v;
                }
                if let Some(v) = output_device {
                    st.devices.selected_output_device = v;
                }
                if let Some(v) = volume_percent {
                    st.devices.tts_output_volume_percent = v.min(100);
                }
                if let Some(v) = bt_keep_alive {
                    st.devices.bluetooth_always_listen = v;
                }
                if let Some(v) = voice_confirm {
                    st.config
                        .values
                        .insert("voice_confirm_before_send".into(), json!(v));
                }
                if let Some(v) = backchannels {
                    st.config
                        .values
                        .insert("backchannels_enabled".into(), json!(v));
                }
                let _ = st.save_device_settings(autostart);
                fx.sync_modal = true;
            }
            UiCommand::PreviewVoice { emotion } => {
                let path = st.active_voice_dir().join(&emotion);
                st.preview_voice(&path);
                fx.sync_modal = true;
            }
            UiCommand::PreviewReferenceVoice { emotion } => {
                let ref_wav = st.active_voice_dir().join(&emotion).join("reference.wav");
                st.preview_reference_voice(&emotion, &ref_wav);
                fx.sync_modal = true;
            }
            UiCommand::SetVoicePreviewText { text } => {
                st.voice_work.preview_text = text;
            }
            UiCommand::ImportVoiceFiles { emotion } => {
                if let Some(emo) = emotion {
                    crate::voice::select_for_emotion(&mut st, &emo);
                } else {
                    crate::voice::select_files(&mut st);
                }
                fx.sync_modal = true;
            }
            UiCommand::ImportVoiceFolder => {
                crate::voice::select_folder(&mut st);
                fx.sync_modal = true;
            }
            UiCommand::CommitVoiceDraft => {
                st.commit_voice_extraction();
                fx.sync_modal = true;
            }
            UiCommand::DiscardVoiceDraft => {
                st.voice_work.clear_draft();
                fx.sync_modal = true;
            }
            UiCommand::EnrollVoiceprintSlot { slot_index } => {
                let idx = slot_index.min(VOICEPRINT_PROMPT_SPECS.len() - 1);
                let spec = VOICEPRINT_PROMPT_SPECS[idx];
                if st.awake && st.policy.mic_enabled {
                    st.enroll_voiceprint_slot(idx, spec.condition);
                } else {
                    st.status_message = his().text(UiKey::VoiceUiVoiceprintNeedWake).into_string();
                    fx.toast = Some(st.status_message.clone());
                }
                fx.sync_modal = true;
            }
            UiCommand::SkipVoiceprintSlot => {
                st.first_launch.vp.skip_current();
                fx.sync_modal = true;
            }
            UiCommand::SetVoiceprintSlot { slot_index } => {
                st.first_launch.vp.current_index =
                    slot_index.min(VOICEPRINT_PROMPT_SPECS.len() - 1);
                fx.sync_modal = true;
            }
            UiCommand::ClearVoiceprint => {
                if let Err(e) = st.clear_voiceprint() {
                    st.status_message = e.to_string();
                }
                fx.toast = Some(st.status_message.clone());
                fx.sync_modal = true;
            }
            UiCommand::SetBrainConfig {
                mode,
                manifest_path,
                vram_mode,
                cloud_provider,
                cloud_base_url,
                cloud_model,
                cloud_key_env,
                cloud_permissions,
            } => {
                if let Some(m) = mode {
                    let norm = if m == "full_cloud" {
                        "full_cloud"
                    } else {
                        "local_first"
                    };
                    st.config
                        .values
                        .insert("cognition_execution_mode".into(), json!(norm));
                }
                if let Some(mp) = manifest_path {
                    let trimmed = mp.trim();
                    if trimmed.is_empty() {
                        st.config.values.insert("active_brain".into(), json!(""));
                    } else {
                        let p = std::path::Path::new(trimmed);
                        let invalid = p.is_absolute()
                            || trimmed.to_ascii_lowercase().ends_with(".managed.json")
                            || p.components().any(|c| {
                                !matches!(c, std::path::Component::Normal(_))
                            })
                            || p.components().count() != 1;
                        if invalid {
                            st.status_message = format!(
                                "invalid active_brain folder name (must be a single relative folder name): {trimmed}"
                            );
                        } else {
                            st.config
                                .values
                                .insert("active_brain".into(), json!(trimmed));
                        }
                    }
                }
                if let Some(vm) = vram_mode {
                    let norm = match vm.trim().to_ascii_lowercase().as_str() {
                        "full" => Some("full"),
                        "low" => Some("low"),
                        "auto" => Some("auto"),
                        _ => None,
                    };
                    if let Some(norm) = norm {
                        st.config.values.insert("vram_mode".into(), json!(norm));
                        st.config
                            .values
                            .insert("game_coexist_mode".into(), json!(norm == "low"));
                    } else {
                        st.status_message = format!("unsupported vram_mode: {vm}");
                    }
                }
                if let Some(prov) = cloud_provider {
                    if let Some(&(name, url, env, models)) = crate::settings::CLOUD_PROVIDERS
                        .iter()
                        .find(|p| p.0 == prov)
                    {
                        st.config
                            .values
                            .insert("cloud_provider".into(), json!(name));
                        if cloud_base_url.is_none() {
                            st.config
                                .values
                                .insert("cloud_base_url".into(), json!(url));
                        }
                        if cloud_key_env.is_none() {
                            st.config
                                .values
                                .insert("cloud_key_env".into(), json!(env));
                        }
                        if cloud_model.is_none() {
                            st.config.values.insert(
                                "cloud_model".into(),
                                json!(models.first().copied().unwrap_or("")),
                            );
                        }
                    } else {
                        st.config
                            .values
                            .insert("cloud_provider".into(), json!(prov));
                    }
                }
                if let Some(url) = cloud_base_url {
                    st.config
                        .values
                        .insert("cloud_base_url".into(), json!(url));
                }
                if let Some(model) = cloud_model {
                    st.config
                        .values
                        .insert("cloud_model".into(), json!(model));
                }
                if let Some(env_var) = cloud_key_env {
                    if env_var
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_')
                    {
                        st.config
                            .values
                            .insert("cloud_key_env".into(), json!(env_var));
                    }
                }
                if let Some(perms) = cloud_permissions {
                    st.config.values.insert("cloud_permissions".into(), perms);
                }
                crate::settings::save_policy(&mut st);
                fx.sync_modal = true;
            }
            UiCommand::ToggleIgpuApp { path, enable } => {
                crate::settings::toggle_igpu_app(&mut st, &path, enable);
                fx.sync_modal = true;
            }
            UiCommand::RefreshIgpuProcesses => {
                crate::settings::refresh_igpu_processes(&mut st);
                fx.sync_modal = true;
            }
            UiCommand::PickIgpuApp => {
                let filter = his().text(UiKey::SettingsIgpuFilter).into_string();
                if let Ok(paths) = crate::settings::pick_files(&filter, false) {
                    if let Some(first) = paths.first() {
                        let disp = crate::settings::display_path(first);
                        crate::settings::toggle_igpu_app(&mut st, &disp, true);
                    }
                }
                fx.sync_modal = true;
            }
            UiCommand::SetSenseToggle { key, value } => {
                let canonical = match key.as_str() {
                    "sees_screen" => Some("sees_screen"),
                    "screen_text_enabled" => Some("screen_text_enabled"),
                    "microphone_enabled" => Some("microphone_enabled"),
                    "system_audio_enabled" => Some("system_audio_enabled"),
                    "voiceprint_check" => Some("voiceprint_check"),
                    "camera" => Some("camera"),
                    "heart_rate" => Some("heart_rate"),
                    "health_sleep" => Some("health_sleep"),
                    "motion_activity" => Some("motion_activity"),
                    "device_state" => Some("device_state"),
                    "location_enabled" => Some("location_enabled"),
                    "window_title_redacted" => Some("window_title_redacted"),
                    "her_life_enabled" => Some("her_life_enabled"),
                    "her_pc_enabled" | "her_pc" => Some("her_pc"),
                    "her_sandbox_install_allowed" | "her_sandbox_install" => {
                        Some("her_sandbox_install")
                    }
                    "his_pc_control_allowed" | "his_pc_control" => Some("his_pc_control"),
                    "addons_acting_allowed" => Some("addons_acting_allowed"),
                    _ => None,
                };
                if let Some(cfg_key) = canonical {
                    st.config.values.insert(cfg_key.into(), json!(value));
                    crate::settings::save_policy(&mut st);
                }
                fx.sync_modal = true;
            }
            UiCommand::SetPrivacyList { kind, items } => {
                if kind == "masked_words" {
                    st.config
                        .values
                        .insert("screen_private_names".into(), json!(items));
                    crate::settings::save_policy(&mut st);
                }
                fx.sync_modal = true;
            }
            UiCommand::MobileCmd { action, payload } => {
                let p = payload.unwrap_or(Value::Null);
                match action.as_str() {
                    "set_enabled" => {
                        let en = p["enabled"].as_bool().unwrap_or(true);
                        let mut cfg = st.config.clone();
                        st.mobile.set_enabled(&mut cfg, en);
                        st.config = cfg;
                    }
                    "status" => st.mobile.send(MobileAction::Status),
                    "pair_begin" => st.mobile.send(MobileAction::Begin),
                    "pair_cancel" => st.mobile.send(MobileAction::Cancel),
                    "copy_uri" => {
                        if let Some(dev) = p["dev"].as_str() {
                            st.mobile.send(MobileAction::Copy(dev.to_string()));
                        }
                    }
                    "show_addr" => {
                        if let Some(dev) = p["dev"].as_str() {
                            st.mobile.send(MobileAction::Show(dev.to_string()));
                        }
                    }
                    "close_addr" => {
                        st.mobile.address = Value::Null;
                    }
                    "forget" => {
                        if let Some(dev) = p["dev"].as_str() {
                            st.mobile.send(MobileAction::Forget(dev.to_string()));
                        }
                    }
                    "settings" => st.mobile.send(MobileAction::Settings(p)),
                    "pan_guard" => {
                        let on = p["enabled"].as_bool().unwrap_or(false);
                        st.mobile.send(MobileAction::Guard(on));
                    }
                    "save_mail" => {
                        let user = p["user"].as_str().unwrap_or("").trim().to_string();
                        let inferred = crate::mobile_panel::infer_imap_from_email(&user);
                        let host = inferred
                            .map(|(h, _)| h.to_string())
                            .unwrap_or_else(|| p["host"].as_str().unwrap_or("").trim().to_string());
                        let port = inferred
                            .map(|(_, pt)| pt)
                            .or_else(|| p["port"].as_u64().map(|n| n as u16))
                            .unwrap_or(993);
                        st.mobile.user = user.clone();
                        st.mobile.host = host.clone();
                        st.mobile.port = port.to_string();
                        st.mobile.send(MobileAction::Mail(json!({
                            "host": host,
                            "port": port,
                            "user": user,
                            "password": p["password"].as_str().unwrap_or(""),
                            "test": true,
                        })));
                    }
                    "clear_mail" => st.mobile.send(MobileAction::Clear),
                    _ => {}
                }
                fx.sync_modal = true;
            }
            UiCommand::ToggleSandbox { enabled } => {
                crate::settings::toggle_sandbox(&mut st, enabled);
                fx.sync_modal = true;
            }
            UiCommand::EnableSandboxElevated => {
                crate::settings::launch_enable_sandbox(&mut st);
                fx.toast = Some(st.status_message.clone());
                fx.sync_modal = true;
            }
            UiCommand::ToggleAddon { addon_id, enabled } => {
                let mut disabled = st.config.get_string_list("disabled_addons");
                disabled.retain(|id| id != &addon_id);
                if !enabled {
                    disabled.push(addon_id);
                }
                st.config
                    .values
                    .insert("disabled_addons".into(), json!(disabled));
                crate::settings::save_policy(&mut st);
                fx.sync_modal = true;
            }
            UiCommand::OpenAddonSettings { addon_id } => {
                if let Some(addon) = st
                    .devices
                    .discovered_addons
                    .iter()
                    .find(|a| a.addon_id == addon_id)
                    .cloned()
                {
                    if let Err(err) = st.addon_processes.start_addon(&addon, LaunchKind::Settings) {
                        st.status_message = his()
                            .fmt_settings_addon_open_settings_fail(&err.to_string())
                            .into_string();
                        fx.toast = Some(st.status_message.clone());
                    }
                }
                fx.sync_modal = true;
            }
            UiCommand::ModelDownloadSlot { slot_id } => {
                st.request_model_download(&slot_id);
                fx.sync_modal = true;
            }
            UiCommand::ModelPauseSlot { slot_id } => {
                st.model_catalog.pause_slot(&slot_id);
                fx.sync_modal = true;
            }
            UiCommand::ModelDownloadAll => {
                st.download_all_missing_models();
                fx.sync_modal = true;
            }
            UiCommand::RefreshModels => {
                st.refresh_model_catalog_status();
                fx.sync_modal = true;
            }
            UiCommand::SetWizardStep { step } => {
                st.first_launch.step = FirstLaunchStep::from_str_code(&step);
                fx.sync_modal = true;
            }
            UiCommand::CompleteWizard => {
                st.complete_first_launch_and_reveal_avatar();
                fx.close_modal = true;
                fx.sync_capsule = true;
            }
            UiCommand::OpenClip { path, media_type } => {
                st.open_clip(Path::new(&path), &media_type);
            }
            UiCommand::CopyText { text } => {
                fx.copy_clipboard = Some(text);
                fx.toast = Some(his().text(UiKey::MobileCopiedPairCode).into_string());
            }
        }
    }

    crate::window::drain_and_dispatch_host_actions(state);
    fx
}

/// Evaluates a JSON payload push safely into a WebView via `window.__wifePush(payload)`.
pub fn push_json_to_webview(webview: &wry::WebView, payload: &Value) {
    if let Ok(serialized) = serde_json::to_string(payload) {
        let script = format!("window.__wifePush && window.__wifePush({serialized});");
        let _ = webview.evaluate_script(&script);
    }
}

/// Returns current resolved dark mode for a `WifeUiState`.
pub fn current_dark_mode(st: &WifeUiState) -> bool {
    resolve_theme_dark(st.theme_pref)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wife_core::bus::Bus;

    #[test]
    fn ipc_command_roundtrip_theme_appearance_modal_and_voiceprint() {
        let ws = wife_core::TestWorkspace::new("ipc_roundtrip");
        let root = ws.path();
        let state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap(),
        ));

        // 1. Empty folder boots straight into FirstLaunch modal (missing models)
        assert_eq!(state.lock().modal_mode, ModalMode::FirstLaunch);
        let modal_snap = build_modal_snapshot(&state.lock(), true);
        assert_eq!(modal_snap["mode"], "wizard");
        assert_eq!(modal_snap["wizard"]["step"], "models");
        assert_eq!(modal_snap["models"]["has_missing"], true);
        assert_eq!(modal_snap["wizard"]["voiceprint"]["total"], 10);
        assert!(modal_snap["i18n"]["onboarding.title"].is_string());

        // 2. Theme switch persists and flags theme_changed
        let fx_theme = handle_ui_command(
            &state,
            UiCommand::SetThemeMode {
                mode: "light".into(),
            },
            false,
        );
        assert!(fx_theme.theme_changed);
        assert_eq!(state.lock().theme_pref, ThemePreference::Light);

        // 3. Appearance sliders & mouse-invisible ghost mode update and persist cleanly
        assert!(state.lock().spotlight.appearance.mouse_invisible);
        assert!(state.lock().spotlight.effective_click_through());
        let fx_ap = handle_ui_command(
            &state,
            UiCommand::SetGlassAppearance {
                idle_opacity: Some(0.55),
                active_opacity: Some(0.92),
                her_text_opacity: Some(0.99),
                glass_blur: Some(28),
                collapse_delay_secs: Some(20),
                avatar_size: Some(64.0),
                mouse_invisible: Some(true),
            },
            false,
        );
        assert!(fx_ap.click_through_changed);
        {
            let st = state.lock();
            assert!((st.spotlight.appearance.idle_opacity - 0.55).abs() < 0.001);
            assert_eq!(st.spotlight.appearance.glass_blur, 28);
            assert_eq!(st.spotlight.appearance.collapse_delay_secs, 20);
            assert!(st.spotlight.appearance.mouse_invisible);
        }

        // 3b. Reposition mode temporarily unlocks click-through and restores it on lock
        let fx_repo_on = handle_ui_command(&state, UiCommand::SetRepositionMode { active: true }, false);
        assert!(fx_repo_on.click_through_changed);
        assert!(fx_repo_on.focus_capsule);
        assert!(!state.lock().spotlight.effective_click_through());
        let fx_repo_off = handle_ui_command(&state, UiCommand::SetRepositionMode { active: false }, false);
        assert!(fx_repo_off.click_through_changed);
        assert!(state.lock().spotlight.effective_click_through());

        // 4. Capsule typing submit routes to host on_send_text callback and auto-hides typing box
        let sent = Arc::new(AtomicUsize::new(0));
        let sent_c = Arc::clone(&sent);
        state.lock().set_callbacks(crate::UiCallbacks {
            on_send_text: Some(Arc::new(move |_| {
                sent_c.fetch_add(1, Ordering::SeqCst);
            })),
            ..Default::default()
        });
        handle_ui_command(
            &state,
            UiCommand::SetCapsuleTyping { open: true },
            false,
        );
        assert!(state.lock().spotlight.typing_open);
        handle_ui_command(
            &state,
            UiCommand::SubmitText {
                text: "hello from webview".into(),
            },
            false,
        );
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        assert!(!state.lock().spotlight.typing_open);

        // 5. Completing wizard closes modal back to pure Zero-UI
        let fx_done = handle_ui_command(&state, UiCommand::CompleteWizard, false);
        assert!(fx_done.close_modal);
        assert_eq!(state.lock().modal_mode, ModalMode::Closed);
        assert!(state.lock().spotlight.visible);

        // 6. Avatar PNG data URL upload writes real avatar.png and exposes data URL in capsule snapshot
        let mut tiny_png = std::io::Cursor::new(Vec::new());
        let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([235, 137, 173, 255]));
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut tiny_png, image::ImageFormat::Png)
            .unwrap();
        let data_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(tiny_png.into_inner())
        );
        handle_ui_command(
            &state,
            UiCommand::UploadAvatarDataUrl {
                data_url,
                target: "active".into(),
            },
            false,
        );
        let cap_snap = build_capsule_snapshot(&state.lock(), false);
        assert_eq!(cap_snap["appearance"]["mouse_invisible"], true);
        assert_eq!(cap_snap["live"]["effective_click_through"], true);
        assert_eq!(cap_snap["live"]["reposition_mode"], false);
        assert!(cap_snap["avatar_url"]
            .as_str()
            .is_some_and(|s| s.starts_with("data:image/png;base64,")));
        assert!(cap_snap.get("carrier").is_none());
        assert!(modal_snap["character"].get("carrier").is_none());
        assert!(modal_snap["i18n"]
            .as_object()
            .unwrap()
            .keys()
            .all(|k| !(k.starts_with("modal.") && k.contains("carrier"))));
    }

    #[test]
    fn ipc_unified_character_create_edit_and_import_card_lifecycle() {
        let ws = wife_core::TestWorkspace::new("ipc_card_lifecycle");
        let root = ws.path();
        let state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap(),
        ));

        // 1. Create character from unified 4-field form -> sets needs_card_compile=true & pending status while asleep
        handle_ui_command(
            &state,
            UiCommand::CreateCharacter {
                name: "Sora".into(),
                address: "partner".into(),
                personality: "Playful and affectionate".into(),
                scenario: "Warm everyday company".into(),
                avatar_data_url: None,
            },
            false,
        );
        let snap1 = build_modal_snapshot(&state.lock(), true);
        assert_eq!(snap1["character"]["name"], "Sora");
        assert_eq!(snap1["character"]["address"], "partner");
        assert_eq!(snap1["character"]["personality"], "Playful and affectionate");
        assert_eq!(snap1["character"]["scenario"], "Warm everyday company");
        assert_eq!(snap1["character"]["card_compile_status"], "pending");
        assert_eq!(snap1["wizard"]["step"], "her_voice");

        // Duplicate CreateCharacter on step create must stay on create (never advance on error)
        handle_ui_command(
            &state,
            UiCommand::SetWizardStep {
                step: "create".into(),
            },
            false,
        );
        handle_ui_command(
            &state,
            UiCommand::CreateCharacter {
                name: "Sora".into(),
                address: "partner".into(),
                personality: "Dup".into(),
                scenario: "Dup".into(),
                avatar_data_url: None,
            },
            false,
        );
        assert_eq!(build_modal_snapshot(&state.lock(), true)["wizard"]["step"], "create");

        // Uploading wizard avatar AFTER character is already created must update active avatar.png directly
        let mut tiny_png = std::io::Cursor::new(Vec::new());
        let img = image::RgbaImage::from_pixel(8, 8, image::Rgba([200, 120, 160, 255]));
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut tiny_png, image::ImageFormat::Png)
            .unwrap();
        let wizard_avatar_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(tiny_png.into_inner())
        );
        handle_ui_command(
            &state,
            UiCommand::UploadAvatarDataUrl {
                data_url: wizard_avatar_url,
                target: "wizard".into(),
            },
            false,
        );
        assert!(root.join("data/characters/Sora/state/avatar.png").is_file());

        let sora_dir = root.join("data").join("characters").join("Sora");
        let p1 = wife_services::characters::load_profile(&sora_dir).unwrap();
        assert_eq!(p1["needs_card_compile"], json!(true));
        assert_eq!(p1["user_notes"]["personality"], json!("Playful and affectionate"));
        assert_eq!(p1["user_notes"]["scenario"], json!("Warm everyday company"));
        assert_eq!(p1["scenario"], json!(""));
        assert_eq!(p1["runtime_persona"]["summary"], json!(""));

        // 2. Simulate compiled card on disk, then edit user_notes via Settings -> triggers recompile without clobbering compiled scenario
        let mut compiled = p1.clone();
        compiled["needs_card_compile"] = json!(false);
        compiled["scenario"] = json!("compiled_ja_scenario_token");
        compiled["runtime_persona"]["summary"] = json!("compiled_ja_summary_token");
        wife_services::characters::save_profile(&sora_dir, &compiled).unwrap();
        {
            let mut st = state.lock();
            st.character = wife_core::character::load_character(&st.config).unwrap();
            st.sync_editor_from_character();
        }
        let snap_ready = build_modal_snapshot(&state.lock(), true);
        assert_eq!(snap_ready["character"]["card_compile_status"], "ready");

        handle_ui_command(
            &state,
            UiCommand::UpdateCharacterProfile {
                name: "Sora".into(),
                address: "partner".into(),
                personality: "Playful, affectionate, slightly teasing".into(),
                scenario: "Warm everyday company".into(),
            },
            false,
        );
        let p2 = wife_services::characters::load_profile(&sora_dir).unwrap();
        assert_eq!(p2["needs_card_compile"], json!(true));
        assert_eq!(
            p2["user_notes"]["personality"],
            json!("Playful, affectionate, slightly teasing")
        );
        assert_eq!(p2["scenario"], json!("compiled_ja_scenario_token"));
        assert_eq!(
            p2["runtime_persona"]["summary"],
            json!("compiled_ja_summary_token")
        );

        // 3. Direct complete pure-JA Schema v6 JSON card import (even without ui_display) clears needs_card_compile
        //    and when first_launch.draft.created == true must NOT overwrite Sora's avatar or leak it into Mina.
        let sora_avatar_before = std::fs::read(sora_dir.join("state").join("avatar.png")).unwrap();
        let mut full_card: Value =
            serde_json::from_str(wife_core::embedded_assets::DEFAULT_WIFE_PROFILE_JSON).unwrap();
        full_card.as_object_mut().unwrap().remove("ui_display");
        full_card["runtime_persona"]["character_name"] = json!("Mina");
        handle_ui_command(
            &state,
            UiCommand::ImportCharacterCard {
                card_json: full_card.to_string(),
                replace_active: false,
                avatar_data_url: Some("data:image/png;base64,iVBORw0KGgo=".into()),
            },
            false,
        );
        let snap3 = build_modal_snapshot(&state.lock(), true);
        assert_eq!(snap3["character"]["name"], "Mina");
        assert_eq!(snap3["character"]["card_compile_status"], "ready");
        assert_eq!(snap3["wizard"]["draft"]["created"], true);
        assert_eq!(snap3["wizard"]["draft"]["name"], "Mina");
        assert_eq!(snap3["wizard"]["step"], "her_voice");
        assert!(snap3["wizard"]["draft"]["avatar_url"].is_null());
        assert_eq!(
            std::fs::read(sora_dir.join("state").join("avatar.png")).unwrap(),
            sora_avatar_before
        );
        let mina_dir = root.join("data").join("characters").join("Mina");
        assert!(!mina_dir.join("state").join("avatar.png").exists());

        // Reopening wizard at ANY step (including Walkthrough / Basics Guide) must reset first_launch.draft cleanly
        // and advance monotonic wizard.session_id across close/reopen & modal transitions.
        let sid_before_close = snap3["wizard"]["session_id"].as_u64().unwrap();
        handle_ui_command(&state, UiCommand::CloseModal, false);
        handle_ui_command(
            &state,
            UiCommand::OpenModal {
                mode: "wizard".into(),
                tab: None,
                step: Some("walkthrough".into()),
            },
            false,
        );
        let snap_reopen = build_modal_snapshot(&state.lock(), true);
        assert_eq!(snap_reopen["wizard"]["draft"]["created"], false);
        assert_eq!(snap_reopen["wizard"]["draft"]["name"], "");
        let sid_after_reopen = snap_reopen["wizard"]["session_id"].as_u64().unwrap();
        assert!(sid_after_reopen > sid_before_close);

        // Transitioning directly from wizard to Mind Inspector / Her PC clears first_launch.open and bumps session_id
        handle_ui_command(
            &state,
            UiCommand::OpenModal {
                mode: "inspector".into(),
                tab: None,
                step: None,
            },
            false,
        );
        assert!(!state.lock().first_launch.open);
        assert!(state.lock().wizard_session_id > sid_after_reopen);

        // Failed duplicate CreateCharacter with avatar_data_url while active character has an avatar must NOT mutate active avatar
        handle_ui_command(
            &state,
            UiCommand::SwitchCharacter {
                char_id: "Sora".into(),
            },
            false,
        );
        state.lock().first_launch.draft.created = true;
        handle_ui_command(
            &state,
            UiCommand::CreateCharacter {
                name: "Sora".into(),
                address: "partner".into(),
                personality: "Dup".into(),
                scenario: "Dup".into(),
                avatar_data_url: Some("data:image/png;base64,iVBORw0KGgo=".into()),
            },
            false,
        );
        assert_eq!(
            std::fs::read(sora_dir.join("state").join("avatar.png")).unwrap(),
            sora_avatar_before
        );
        handle_ui_command(
            &state,
            UiCommand::SwitchCharacter {
                char_id: "Mina".into(),
            },
            false,
        );

        // 4. Editing only name/address on a handcrafted card without user_notes must NOT trigger LLM recompile
        let mina_before = wife_services::characters::load_profile(&mina_dir).unwrap();
        handle_ui_command(
            &state,
            UiCommand::UpdateCharacterProfile {
                name: "MinaRenamed".into(),
                address: snap3["character"]["address"].as_str().unwrap().into(),
                personality: String::new(),
                scenario: String::new(),
            },
            false,
        );
        let mina_after = wife_services::characters::load_profile(&mina_dir).unwrap();
        assert_eq!(mina_after["needs_card_compile"], json!(false));
        assert_eq!(
            mina_after["runtime_persona"]["tags"],
            mina_before["runtime_persona"]["tags"]
        );
        assert_eq!(mina_after["scenario"], mina_before["scenario"]);
    }

    #[test]
    fn ipc_save_unchanged_after_out_of_band_compile_preserves_compiled_card_and_japanese_tags() {
        let ws = wife_core::TestWorkspace::new("ipc_preserve_compiled");
        let root = ws.path();
        let state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap(),
        ));

        // Create a character whose in-memory WifeUiState.editor.persona has empty tags/summary/expressions
        handle_ui_command(
            &state,
            UiCommand::CreateCharacter {
                name: "Hana".into(),
                address: "partner".into(),
                personality: "Warm and attentive".into(),
                scenario: "Quiet evenings together".into(),
                avatar_data_url: None,
            },
            false,
        );
        let hana_dir = root.join("data").join("characters").join("Hana");

        // Simulate out-of-band compilation on disk (WITHOUT updating WifeUiState.editor.persona!)
        // using the embedded pure-JA Schema v6 card whose personality tags contain Japanese commas.
        let mut compiled: Value =
            serde_json::from_str(wife_core::embedded_assets::DEFAULT_WIFE_PROFILE_JSON).unwrap();
        compiled["needs_card_compile"] = json!(false);
        compiled["runtime_persona"]["character_name"] = json!("Hana");
        compiled["runtime_persona"]["husband_address"] = json!("partner");
        compiled["user_notes"] = json!({
            "personality": "Warm and attentive",
            "scenario": "Quiet evenings together",
        });
        wife_services::characters::save_profile(&hana_dir, &compiled).unwrap();

        // User clicks Save Settings / Save Profile unchanged while WifeUiState still holds stale empty PersonaDraft
        handle_ui_command(
            &state,
            UiCommand::UpdateCharacterProfile {
                name: "Hana".into(),
                address: "partner".into(),
                personality: "Warm and attentive".into(),
                scenario: "Quiet evenings together".into(),
            },
            false,
        );

        let after = wife_services::characters::load_profile(&hana_dir).unwrap();
        assert_eq!(after["needs_card_compile"], json!(false));
        assert_eq!(after["scenario"], compiled["scenario"]);
        assert_eq!(
            after["runtime_persona"]["summary"],
            compiled["runtime_persona"]["summary"]
        );
        assert_eq!(
            after["runtime_persona"]["baseline_feeling"],
            compiled["runtime_persona"]["baseline_feeling"]
        );
        assert_eq!(
            after["runtime_persona"]["emotion_leanings"],
            compiled["runtime_persona"]["emotion_leanings"]
        );
        assert_eq!(
            after["runtime_persona"]["tags"],
            compiled["runtime_persona"]["tags"]
        );
        assert_eq!(
            after["runtime_persona"]["self"],
            compiled["runtime_persona"]["self"]
        );
    }

    #[test]
    fn ipc_wires_recap_snapshot_commands_and_live_igpu_status() {
        use std::collections::HashSet;
        use wife_services::gpu_mem::{normalize_exe_path, DgpuProcessUsage, LiveGpuProcessSnapshot};

        let ws = wife_core::TestWorkspace::new("ipc_recap_and_igpu");
        let root = ws.path();
        let state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap(),
        ));

        // 1. Capsule snapshot exposes character_id, recap_open, recent_turns, and hotkey_toggle_recap
        {
            let mut st = state.lock();
            st.spotlight.push_recap_turn(
                crate::spotlight::RecapSpeaker::User,
                "are you awake",
                None,
            );
            st.spotlight.push_recap_turn(
                crate::spotlight::RecapSpeaker::Companion,
                "always right here",
                Some(42),
            );
        }
        let cap0 = build_capsule_snapshot(&state.lock(), true);
        assert_eq!(cap0["character_id"], state.lock().character.id);
        assert_eq!(cap0["live"]["recap_open"], false);
        assert_eq!(cap0["live"]["hotkey_toggle_recap"], "alt+r");
        assert_eq!(cap0["live"]["recent_turns"].as_array().unwrap().len(), 2);
        assert_eq!(cap0["live"]["recent_turns"][0]["speaker"], "user");
        assert_eq!(cap0["live"]["recent_turns"][1]["speaker"], "companion");

        // 2. SetCapsuleRecap opens recap, disables click-through, and focuses capsule
        let fx_open = handle_ui_command(&state, UiCommand::SetCapsuleRecap { open: true }, false);
        assert!(fx_open.focus_capsule);
        assert!(fx_open.click_through_changed);
        assert!(fx_open.sync_capsule);
        assert!(state.lock().spotlight.recap_open);
        assert!(!state.lock().spotlight.effective_click_through());
        let cap1 = build_capsule_snapshot(&state.lock(), true);
        assert_eq!(cap1["live"]["recap_open"], true);
        assert_eq!(cap1["live"]["effective_click_through"], false);

        // 3. TouchCapsuleRecap updates activity cleanly without closing recap
        let before_touch = state.lock().spotlight.recap_last_activity;
        let fx_touch = handle_ui_command(&state, UiCommand::TouchCapsuleRecap, false);
        assert!(!fx_touch.sync_capsule);
        assert!(state.lock().spotlight.recap_open);
        assert!(state.lock().spotlight.recap_last_activity >= before_touch);

        // 4. Closing recap restores click-through
        let fx_close = handle_ui_command(&state, UiCommand::SetCapsuleRecap { open: false }, false);
        assert!(fx_close.click_through_changed);
        assert!(fx_close.sync_capsule);
        assert!(!state.lock().spotlight.recap_open);
        assert!(state.lock().spotlight.effective_click_through());

        // 5. Modal snapshot serializes live dGPU candidates and 4-state iGPU assigned statuses
        const MIB: u64 = 1024 * 1024;
        {
            let mut st = state.lock();
            let chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe";
            let discord = r"C:\Apps\Discord\Discord.exe";
            let edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";
            let mut running = HashSet::new();
            running.insert(normalize_exe_path(chrome));
            running.insert(normalize_exe_path(discord));
            running.insert(normalize_exe_path(edge));
            st.devices.igpu_snapshot = LiveGpuProcessSnapshot {
                dgpu_processes: vec![
                    DgpuProcessUsage {
                        name: "chrome.exe".into(),
                        path: chrome.into(),
                        dgpu_bytes: 412 * MIB,
                        dgpu_mib: 412,
                    },
                    DgpuProcessUsage {
                        name: "Discord.exe".into(),
                        path: discord.into(),
                        dgpu_bytes: 180 * MIB,
                        dgpu_mib: 180,
                    },
                ],
                running_exe_paths: running,
            };
            st.devices.gpu_status.clear();
            st.devices.gpu_status.insert(discord.into(), true);
            st.devices.gpu_status.insert(edge.into(), true);
        }
        let mod_snap = build_modal_snapshot(&state.lock(), true);
        let cands = mod_snap["brain"]["igpu_candidates"].as_array().unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0]["name"], "chrome.exe");
        assert_eq!(cands[0]["dgpu_mib"], 412);

        let assigned = mod_snap["brain"]["igpu_assigned"].as_array().unwrap();
        assert_eq!(assigned.len(), 2);
        let discord_row = assigned.iter().find(|r| r["name"] == "Discord.exe").unwrap();
        assert_eq!(discord_row["state"], "running_dgpu");
        assert_eq!(discord_row["dgpu_mib"], 180);
        let edge_row = assigned.iter().find(|r| r["name"] == "msedge.exe").unwrap();
        assert_eq!(edge_row["state"], "running_igpu");
        assert_eq!(edge_row["dgpu_mib"], 0);

        // 6. RefreshIgpuProcesses command succeeds natively and requests modal sync
        let fx_refresh = handle_ui_command(&state, UiCommand::RefreshIgpuProcesses, false);
        assert!(fx_refresh.sync_modal);
    }

    #[test]
    fn ipc_settings_toggles_tray_toggles_and_reposition_conflict_resolution_persist() {
        let ws = wife_core::TestWorkspace::new("ipc_ux_dedup_persist");
        let root = ws.path();
        let state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap(),
        ));

        // 1. Tray typing and recap items are genuine two-way toggles
        {
            let mut st = state.lock();
            assert!(!st.spotlight.typing_open);
            assert!(!st.spotlight.recap_open);
            st.handle_tray_command(crate::tray::TrayCommand::ChatWithHer, None);
            assert!(st.spotlight.typing_open);
            assert!(st.tray_menu_model().typing_open);
            st.handle_tray_command(crate::tray::TrayCommand::ChatWithHer, None);
            assert!(!st.spotlight.typing_open);
            assert!(!st.tray_menu_model().typing_open);

            st.handle_tray_command(crate::tray::TrayCommand::ToggleRecap, None);
            assert!(st.spotlight.recap_open);
            assert!(st.tray_menu_model().recap_open);
            st.handle_tray_command(crate::tray::TrayCommand::ToggleRecap, None);
            assert!(!st.spotlight.recap_open);
            assert!(!st.tray_menu_model().recap_open);

            // Toggling mouse_invisible exits active reposition_mode cleanly
            st.handle_tray_command(crate::tray::TrayCommand::ToggleRepositionMode, None);
            assert!(st.spotlight.reposition_mode);
            st.handle_tray_command(crate::tray::TrayCommand::ToggleMouseInvisible(true), None);
            assert!(!st.spotlight.reposition_mode);
            assert!(st.spotlight.effective_click_through());
        }

        // 2. Settings mouse_invisible toggle also exits active reposition_mode cleanly
        handle_ui_command(&state, UiCommand::SetRepositionMode { active: true }, false);
        assert!(state.lock().spotlight.reposition_mode);
        handle_ui_command(
            &state,
            UiCommand::SetGlassAppearance {
                idle_opacity: None,
                active_opacity: None,
                her_text_opacity: None,
                glass_blur: Some(30),
                collapse_delay_secs: None,
                avatar_size: None,
                mouse_invisible: Some(false),
            },
            false,
        );
        assert!(!state.lock().spotlight.reposition_mode);
        assert!(!state.lock().spotlight.appearance.mouse_invisible);

        // 3. Previously dead Settings toggles now update live PreferencePolicy and survive reload
        for (key, val) in [
            ("her_life_enabled", false),
            ("her_pc_enabled", false),
            ("his_pc_control_allowed", false),
            ("her_sandbox_install_allowed", false),
            ("addons_acting_allowed", false),
            ("window_title_redacted", true),
        ] {
            handle_ui_command(
                &state,
                UiCommand::SetSenseToggle {
                    key: key.into(),
                    value: val,
                },
                false,
            );
        }
        handle_ui_command(
            &state,
            UiCommand::SetSubtitles {
                show_thought: Some(false),
                reply_subtitles: Some(false),
                voice_subtitles: Some(false),
            },
            false,
        );
        handle_ui_command(
            &state,
            UiCommand::SetAudioDevices {
                input_device: None,
                output_device: None,
                volume_percent: None,
                bt_keep_alive: None,
                voice_confirm: Some(true),
                backchannels: Some(false),
            },
            false,
        );
        handle_ui_command(
            &state,
            UiCommand::SetHotkeys {
                type_focus: "alt+space".into(),
                toggle_window: "rctrl".into(),
                toggle_recap: Some("ctrl+alt+h".into()),
                toggle_mic: String::new(),
                push_to_talk: String::new(),
                spotlight_pinned: true,
            },
            false,
        );

        {
            let st = state.lock();
            assert!(!st.policy.her_life_enabled);
            assert!(!st.policy.her_pc_enabled);
            assert!(!st.policy.his_pc_control_allowed);
            assert!(!st.policy.her_sandbox_install_allowed);
            assert!(!st.policy.addons_acting_allowed);
            assert!(st.policy.window_title_redacted);
            assert!(!st.policy.reply_subtitles);
            assert!(!st.policy.voice_subtitles);
            assert!(st.policy.voice_confirm_before_send);
            assert!(!st.policy.backchannels_enabled);
            assert!(!st.spotlight.show_inner_thought);
            assert_eq!(st.spotlight.appearance.glass_blur, 30);
            assert_eq!(st.devices.hotkey_toggle_recap, "ctrl+alt+h");
        }

        // Reload fresh WifeUiState from disk and verify 100% persistence
        let reloaded = WifeUiState::open_headless(
            root.clone(),
            root.join("Wife.exe"),
            None,
            Bus::new(),
            None,
        )
        .unwrap();
        assert!(!reloaded.policy.her_life_enabled);
        assert!(!reloaded.policy.her_pc_enabled);
        assert!(!reloaded.policy.his_pc_control_allowed);
        assert!(!reloaded.policy.her_sandbox_install_allowed);
        assert!(!reloaded.policy.addons_acting_allowed);
        assert!(reloaded.policy.window_title_redacted);
        assert!(!reloaded.policy.reply_subtitles);
        assert!(!reloaded.policy.voice_subtitles);
        assert!(reloaded.policy.voice_confirm_before_send);
        assert!(!reloaded.policy.backchannels_enabled);
        assert!(!reloaded.spotlight.show_inner_thought);
        assert_eq!(reloaded.spotlight.appearance.glass_blur, 30);
        assert_eq!(reloaded.devices.hotkey_toggle_recap, "ctrl+alt+h");
    }

    #[test]
    fn ipc_dedicated_ctx_menu_commands_and_snapshot_never_resize_capsule() {
        let ws = wife_core::TestWorkspace::new("ipc_ctx_popup");
        let root = ws.path();
        let state = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, Bus::new(), None)
                .unwrap(),
        ));

        // 1. In ghost click-through mode (default), ToggleCtxMenu must refuse to open and request close.
        let fx_ghost = handle_ui_command(&state, UiCommand::ToggleCtxMenu, false);
        assert!(!fx_ghost.toggle_ctx_menu);
        assert!(fx_ghost.close_ctx_menu);
        assert!(fx_ghost.resize_capsule.is_none());

        // 2. Disable ghost click-through -> ToggleCtxMenu opens dedicated popup with ZERO capsule resize!
        handle_ui_command(
            &state,
            UiCommand::SetGlassAppearance {
                idle_opacity: None,
                active_opacity: None,
                her_text_opacity: None,
                glass_blur: None,
                collapse_delay_secs: None,
                avatar_size: None,
                mouse_invisible: Some(false),
            },
            false,
        );
        let fx_open = handle_ui_command(&state, UiCommand::ToggleCtxMenu, false);
        assert!(fx_open.toggle_ctx_menu);
        assert!(fx_open.sync_ctx_menu);
        assert!(fx_open.resize_capsule.is_none());

        // 3. ResizeCtxMenu clamps cleanly without touching capsule bounds
        let fx_sz = handle_ui_command(
            &state,
            UiCommand::ResizeCtxMenu {
                width: 248.0,
                height: 220.0,
            },
            false,
        );
        assert_eq!(fx_sz.resize_ctx_menu, Some((248.0, 220.0)));
        assert!(fx_sz.resize_capsule.is_none());

        // 4. Snapshot contains theme, i18n, awake, shadow_pad, and live toggle states
        let snap = build_ctx_menu_snapshot(&state.lock(), true);
        assert_eq!(snap["theme"], "dark");
        assert_eq!(snap["shadow_pad"], CTX_MENU_SHADOW_PAD);
        assert!(snap["i18n"].is_object());
        assert_eq!(snap["live"]["typing_open"], false);
        assert_eq!(snap["live"]["recap_open"], false);

        // 5. Ready for ctx_menu requests sync_ctx_menu
        let fx_ready = handle_ui_command(
            &state,
            UiCommand::Ready {
                view: "ctx_menu".into(),
            },
            false,
        );
        assert!(fx_ready.sync_ctx_menu);
        assert!(!fx_ready.sync_capsule);

        // 6. CloseCtxMenu, CtxMenuBlur & DragCapsule
        assert!(handle_ui_command(&state, UiCommand::CloseCtxMenu, false).close_ctx_menu);
        assert!(handle_ui_command(&state, UiCommand::CtxMenuBlur, false).ctx_menu_blur);
        assert!(handle_ui_command(&state, UiCommand::DragCapsule, false).close_ctx_menu);

        // 7. Label/badge/state mutations keep pre-warmed ctx_window snapshot synced
        let fx_sub = handle_ui_command(
            &state,
            UiCommand::SetSubtitles {
                show_thought: Some(true),
                reply_subtitles: None,
                voice_subtitles: None,
            },
            false,
        );
        assert!(fx_sub.sync_ctx_menu);
        let fx_hk = handle_ui_command(
            &state,
            UiCommand::SetHotkeys {
                type_focus: "ctrl+alt+t".into(),
                toggle_window: "rctrl".into(),
                toggle_recap: Some("alt+h".into()),
                toggle_mic: String::new(),
                push_to_talk: String::new(),
                spotlight_pinned: false,
            },
            false,
        );
        assert!(fx_hk.sync_ctx_menu);
        let fx_submit = handle_ui_command(
            &state,
            UiCommand::SubmitText {
                text: "hello".into(),
            },
            false,
        );
        assert!(fx_submit.sync_ctx_menu);
        let fx_repo = handle_ui_command(&state, UiCommand::SetRepositionMode { active: true }, false);
        assert!(fx_repo.sync_ctx_menu);
        assert!(fx_repo.close_ctx_menu);
        let fx_repo_off =
            handle_ui_command(&state, UiCommand::SetRepositionMode { active: false }, false);
        assert!(fx_repo_off.sync_ctx_menu);

        // 8. Re-enabling mouse_invisible closes popup cleanly
        let fx_reghost = handle_ui_command(
            &state,
            UiCommand::SetGlassAppearance {
                idle_opacity: None,
                active_opacity: None,
                her_text_opacity: None,
                glass_blur: None,
                collapse_delay_secs: None,
                avatar_size: None,
                mouse_invisible: Some(true),
            },
            false,
        );
        assert!(fx_reghost.close_ctx_menu);
    }
}
