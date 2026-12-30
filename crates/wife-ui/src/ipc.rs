//! Typed JSON IPC protocol and state snapshot serializers between Rust `WifeUiState`
//! and the native `tao` + `wry` WebView2 views (Floating Avatar Capsule & On-Demand Calm Modal).
//!
//! 100% pure ASCII English; all user-facing strings are dynamically exported from `wife-i18n`.

use crate::mobile_panel::MobileAction;
use crate::onboarding_modal::{FirstLaunchStep, VOICEPRINT_PROMPT_SPECS};
use crate::spotlight::{SpotlightAction, CAPSULE_SHADOW_PAD, CTX_MENU_SHADOW_PAD};
use crate::state::{ModalMode, WifeUiState};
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

/// Native window side effects requested by handling a WebView IPC command.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct CommandSideEffects {
    pub drag_capsule: bool,
    pub drag_modal: bool,
    pub focus_capsule: bool,
    pub restore_previous_focus: bool,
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

fn deserialize_nullable_field<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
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
        asr_language: Option<String>,
    },
    SetRhythmSettings {
        away_minutes: Option<u32>,
        nudge_level: Option<String>,
        #[serde(default, deserialize_with = "deserialize_nullable_field")]
        dnd_range: Option<Option<(u8, u8)>>,
    },
    RestoreVoiceVersion {
        version_id: String,
    },
    TerminateVramProcess {
        path: String,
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
        active_brain: Option<String>,
        vram_mode: Option<String>,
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

    let voice_versions = if !st.character.is_blank() {
        crate::voice::list_voice_versions(&st.character.voice_dir, &st.character.id)
            .ok()
            .map(|idx| {
                let active_id = idx.active_version_id.clone();
                let versions: Vec<Value> = idx
                    .versions
                    .into_iter()
                    .map(|v| {
                        let is_active = v.version_id == active_id;
                        json!({
                            "version_id": v.version_id,
                            "label": if v.label.trim().is_empty() { v.version_id.clone() } else { v.label },
                            "created_at": v.created_at,
                            "pinned": v.pinned,
                            "notes": v.notes,
                            "active": is_active,
                        })
                    })
                    .collect();
                json!({
                    "active_version_id": active_id,
                    "versions": versions,
                })
            })
            .unwrap_or_else(|| json!({ "active_version_id": "", "versions": [] }))
    } else {
        json!({ "active_version_id": "", "versions": [] })
    };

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

    let vram_processes: Vec<Value> = crate::settings::build_high_vram_processes(
        &st.devices.igpu_snapshot,
        self_exe.as_deref(),
    )
    .into_iter()
    .map(|p| {
        json!({
            "name": p.name,
            "path": p.path,
            "dgpu_mib": p.dgpu_mib,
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
                "reply_summary": t.reply_summary,
                "next_seed": t.next_seed,
                "raw": t.raw,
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

    let char_dir = st
        .character
        .profile_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| st.config.data_dir.join("characters").join(&st.character.id));
    let card_compile_status =
        wife_services::mind_loop::characters::live_card_compile_status(&char_dir, st.awake)
            .as_str();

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
            "asr_language": st.policy.asr_language,
            "voiceprint_count": st.voiceprint.sample_count,
            "voiceprint_recording": st.voiceprint.recording,
            "preview_text": st.voice_work.preview_text,
            "voice_message": st.voice_work.message,
            "voice_busy": st.voice_work.is_busy(),
            "voice_progress": st.voice_work.progress,
            "voice_draft_count": st.voice_work.candidates.len(),
            "moods": voice_moods,
            "voice_versions": voice_versions,
        },
        "brain": {
            "active_brain": st.config.get_str("active_brain"),
            "vram_mode": st.config.vram_mode().unwrap_or("auto"),
            "brains": brains,
            "igpu_assigned": igpu_assigned,
            "igpu_candidates": igpu_candidates,
            "vram_processes": vram_processes,
        },
        "senses": {
            "sees_screen": st.policy.sees_screen,
            "screen_text_enabled": st.policy.screen_text_enabled,
            "microphone_enabled": st.policy.mic_enabled,
            "system_audio_enabled": st.policy.ambient_audio_enabled,
            "system_audio_focus_only": st.policy.system_audio_focus_only,
            "voiceprint_check": st.policy.voiceprint_check,
            "camera": st.policy.camera_enabled,
            "heart_rate": st.policy.heart_rate_enabled,
            "health_sleep": st.policy.health_sleep_enabled,
            "motion_activity": st.policy.motion_activity_enabled,
            "device_state": st.policy.device_state_enabled,
            "location_enabled": st.policy.location_enabled,
            "blocked_processes": st.policy.blocked_processes,
        },
        "rhythm": {
            "away_minutes": st.policy.away_minutes,
            "nudge_level": match st.policy.nudge_level {
                wife_mind::policy::NudgeLevel::Quiet => "quiet",
                wife_mind::policy::NudgeLevel::Normal => "normal",
                wife_mind::policy::NudgeLevel::Frequent => "frequent",
            },
            "dnd_enabled": st.policy.dnd_range.is_some(),
            "dnd_start": st.policy.dnd_range.map(|(s, _)| s).unwrap_or(23),
            "dnd_end": st.policy.dnd_range.map(|(_, e)| e).unwrap_or(7),
        },
        "mobile": st.mobile.to_json(&st.config),
        "space": {
            "her_life_enabled": st.policy.her_life_enabled,
            "her_pc_enabled": st.policy.her_pc_enabled,
            "her_sandbox_enabled": st.policy.her_sandbox_enabled,
            "sandbox_available": st.devices.sandbox_available,
            "her_sandbox_install_allowed": st.policy.her_sandbox_install_allowed,
            "his_pc_control_allowed": st.policy.his_pc_control_allowed,
            "addons_acting_allowed": st.policy.addons_acting_allowed,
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
                    fx.restore_previous_focus = true;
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
                fx.restore_previous_focus = true;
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
                st.emit_config_key("show_inner_thought", json!(show), false);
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
                let mut patch = serde_json::Map::new();
                if let Some(v) = idle_opacity {
                    let clamped = v.clamp(0.15, 1.0);
                    st.spotlight.appearance.idle_opacity = clamped;
                    patch.insert("glass_idle_opacity".into(), json!(clamped));
                }
                if let Some(v) = active_opacity {
                    let clamped = v.clamp(0.50, 1.0);
                    st.spotlight.appearance.active_opacity = clamped;
                    patch.insert("glass_active_opacity".into(), json!(clamped));
                }
                if let Some(v) = her_text_opacity {
                    let clamped = v.clamp(0.88, 1.0);
                    st.spotlight.appearance.her_text_opacity = clamped;
                    patch.insert("her_text_opacity".into(), json!(clamped));
                }
                if let Some(v) = glass_blur {
                    let clamped = v.clamp(8, 36);
                    st.spotlight.appearance.glass_blur = clamped;
                    patch.insert("glass_blur_px".into(), json!(clamped));
                }
                if let Some(v) = collapse_delay_secs {
                    let clamped = v.min(120);
                    st.spotlight.appearance.collapse_delay_secs = clamped;
                    patch.insert("glass_collapse_delay_secs".into(), json!(clamped));
                }
                if let Some(v) = avatar_size {
                    let clamped = v.clamp(40.0, 84.0);
                    st.spotlight.appearance.avatar_size = clamped;
                    patch.insert("avatar_size_px".into(), json!(clamped));
                }
                if let Some(v) = mouse_invisible {
                    st.spotlight.appearance.mouse_invisible = v;
                    if st.spotlight.reposition_mode {
                        st.spotlight.set_reposition_mode(false);
                        st.save_capsule_anchor();
                    }
                    patch.insert("mouse_invisible".into(), json!(v));
                    fx.click_through_changed = true;
                    if v {
                        fx.close_ctx_menu = true;
                    }
                }
                st.emit_config_patch(patch, false);
                fx.sync_capsule = true;
                fx.sync_modal = true;
            }
            UiCommand::SetSubtitles {
                show_thought,
                reply_subtitles,
                voice_subtitles,
            } => {
                let mut patch = serde_json::Map::new();
                if let Some(v) = show_thought {
                    st.spotlight.show_inner_thought = v;
                    patch.insert("show_inner_thought".into(), json!(v));
                }
                let mut policy_dirty = false;
                if let Some(v) = reply_subtitles {
                    patch.insert("reply_subtitles".into(), json!(v));
                    policy_dirty = true;
                }
                if let Some(v) = voice_subtitles {
                    patch.insert("voice_subtitles".into(), json!(v));
                    policy_dirty = true;
                }
                st.emit_config_patch(patch, policy_dirty);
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
                asr_language,
            } => {
                let mut device_dirty = false;
                if let Some(v) = input_device {
                    st.devices.selected_input_device = v;
                    device_dirty = true;
                }
                if let Some(v) = output_device {
                    st.devices.selected_output_device = v;
                    device_dirty = true;
                }
                if let Some(v) = volume_percent {
                    st.devices.tts_output_volume_percent = v.min(100);
                    device_dirty = true;
                }
                if let Some(v) = bt_keep_alive {
                    st.devices.bluetooth_always_listen = v;
                    device_dirty = true;
                }
                let mut policy_patch = serde_json::Map::new();
                if let Some(v) = voice_confirm {
                    policy_patch.insert("voice_confirm_before_send".into(), json!(v));
                }
                if let Some(v) = backchannels {
                    policy_patch.insert("backchannels_enabled".into(), json!(v));
                }
                if let Some(raw_lang) = asr_language {
                    let norm = raw_lang.trim().to_ascii_lowercase();
                    if matches!(norm.as_str(), "auto" | "zh" | "ja" | "en") {
                        st.policy.asr_language = norm.clone();
                        policy_patch.insert("asr_language".into(), json!(norm));
                    }
                }
                if device_dirty {
                    let _ = st.save_device_settings(autostart);
                }
                st.emit_config_patch(policy_patch, true);
                fx.sync_modal = true;
            }
            UiCommand::SetRhythmSettings {
                away_minutes,
                nudge_level,
                dnd_range,
            } => {
                let mut patch = serde_json::Map::new();
                if let Some(mins) = away_minutes {
                    let clamped = mins.clamp(1, 240);
                    st.policy.away_minutes = clamped;
                    patch.insert("away_minutes".into(), json!(clamped));
                }
                if let Some(raw_level) = nudge_level {
                    let norm = raw_level.trim().to_ascii_lowercase();
                    let parsed = match norm.as_str() {
                        "quiet" => Some(wife_mind::policy::NudgeLevel::Quiet),
                        "normal" => Some(wife_mind::policy::NudgeLevel::Normal),
                        "frequent" => Some(wife_mind::policy::NudgeLevel::Frequent),
                        _ => None,
                    };
                    if let Some(level) = parsed {
                        st.policy.nudge_level = level;
                        patch.insert("nudge_level".into(), json!(norm));
                    }
                }
                if let Some(dnd) = dnd_range {
                    let normalized = dnd.filter(|(s, e)| *s < 24 && *e < 24);
                    st.policy.dnd_range = normalized;
                    match normalized {
                        Some((s, e)) => {
                            patch.insert("dnd_range".into(), json!([s, e]));
                        }
                        None => {
                            patch.insert("dnd_range".into(), Value::Null);
                        }
                    }
                }
                st.emit_config_patch(patch, true);
                fx.sync_modal = true;
            }
            UiCommand::RestoreVoiceVersion { version_id } => {
                st.voice_work.stop();
                match crate::voice::restore_voice_version(
                    &st.character.voice_dir,
                    &st.character.id,
                    &version_id,
                ) {
                    Ok((entry, _active_dir)) => {
                        st.refresh_voice_assets();
                        st.request_projection_refresh();
                        let label = if entry.label.trim().is_empty() {
                            entry.version_id.as_str()
                        } else {
                            entry.label.as_str()
                        };
                        let msg = his().fmt_voice_ui_version_restored(label).into_string();
                        st.status_message = msg.clone();
                        fx.toast = Some(msg);
                    }
                    Err(e) => {
                        let msg = his()
                            .fmt_voice_ui_version_restore_fail(&e.to_string())
                            .into_string();
                        st.status_message = msg.clone();
                        fx.toast = Some(msg);
                    }
                }
                fx.sync_modal = true;
            }
            UiCommand::TerminateVramProcess { path } => {
                match crate::settings::terminate_high_vram_process(&mut st, &path) {
                    Ok(_) => {
                        fx.toast = Some(st.status_message.clone());
                    }
                    Err(e) => {
                        let msg = his()
                            .fmt_settings_vram_end_fail(&e.to_string())
                            .into_string();
                        st.status_message = msg.clone();
                        fx.toast = Some(msg);
                    }
                }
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
                active_brain,
                vram_mode,
            } => {
                let mut patch = serde_json::Map::new();
                if let Some(folder) = active_brain {
                    let trimmed = folder.trim();
                    if trimmed.is_empty() {
                        patch.insert("active_brain".into(), json!(""));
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
                            patch.insert("active_brain".into(), json!(trimmed));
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
                        patch.insert("vram_mode".into(), json!(norm));
                    } else {
                        st.status_message = format!("unsupported vram_mode: {vm}");
                    }
                }
                st.emit_config_patch(patch, true);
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
                    "system_audio_focus_only" => Some("system_audio_focus_only"),
                    "voiceprint_check" => Some("voiceprint_check"),
                    "camera" => Some("camera"),
                    "heart_rate" => Some("heart_rate"),
                    "health_sleep" => Some("health_sleep"),
                    "motion_activity" => Some("motion_activity"),
                    "device_state" => Some("device_state"),
                    "location_enabled" => Some("location_enabled"),
                    "her_life_enabled" => Some("her_life_enabled"),
                    "her_pc_enabled" => Some("her_pc"),
                    "her_sandbox_install_allowed" => Some("her_sandbox_install"),
                    "his_pc_control_allowed" => Some("his_pc_control"),
                    "addons_acting_allowed" => Some("addons_acting_allowed"),
                    _ => None,
                };
                if let Some(cfg_key) = canonical {
                    st.emit_config_key(cfg_key, json!(value), true);
                }
                fx.sync_modal = true;
            }
            UiCommand::SetPrivacyList { kind, items } => {
                let cfg_key = match kind.as_str() {
                    "blocked_processes" => Some("blocked_processes"),
                    _ => None,
                };
                if let Some(key) = cfg_key {
                    st.emit_config_key(key, json!(items), true);
                }
                fx.sync_modal = true;
            }
            UiCommand::MobileCmd { action, payload } => {
                let p = payload.unwrap_or(Value::Null);
                match action.as_str() {
                    "set_enabled" => {
                        let en = p["enabled"].as_bool().unwrap_or(true);
                        st.mobile.set_enabled(en);
                        let mut patch = serde_json::Map::new();
                        patch.insert("mobile_enabled".into(), json!(en));
                        st.send_command(crate::RuntimeCommand::UpdateConfigPatch {
                            patch,
                            reload_policy: true,
                        });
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
                        let explicit_host = p["host"].as_str().unwrap_or("").trim().to_string();
                        let explicit_port = p["port"]
                            .as_u64()
                            .and_then(|n| u16::try_from(n).ok())
                            .filter(|&n| n > 0);
                        let inferred = if explicit_host.is_empty() {
                            crate::mobile_panel::infer_imap_from_email(&user)
                        } else {
                            None
                        };
                        let host = if !explicit_host.is_empty() {
                            explicit_host
                        } else {
                            inferred
                                .as_ref()
                                .map(|(h, _)| h.to_string())
                                .unwrap_or_default()
                        };
                        let port = explicit_port
                            .or_else(|| inferred.as_ref().map(|(_, pt)| *pt))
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
                st.emit_config_key("disabled_addons", json!(disabled), true);
                fx.sync_modal = true;
            }
            UiCommand::OpenAddonSettings { addon_id } => {
                st.send_command(crate::RuntimeCommand::OpenAddonSettings { addon_id });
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
#[path = "ipc_tests.rs"]
mod tests;
