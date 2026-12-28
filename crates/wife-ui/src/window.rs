//! Clean-room native Rust `tao` + `wry` (Windows WebView2) desktop shell.
//!
//! Zero legacy `egui` dashboard window:
//! - Window 1 (`WifeSpotlightBar`): Borderless, transparent, always-on-top, skip-taskbar
//!   Warm Dusk-Rose Liquid-Glass Floating Avatar Capsule (`WDA_EXCLUDEFROMCAPTURE`).
//!   Launches alone when models are ready (100% Zero-UI).
//! - Window 2 (`Wife`): On-demand borderless transparent Calm Liquid-Glass Modal window
//!   (7-tab Settings, 4-step First-Launch Wizard with live model downloader + blank-canvas
//!   character creator + 10-prompt voiceprint enrollment + walkthrough, Mind Inspector, Her PC).
//!   Hidden until needed (auto-opens ONLY when required models are missing on empty-folder launch
//!   or summoned explicitly from avatar / right-click / tray).

use crate::hotkeys::{resolve_recap_hotkey, HotkeyCallback, HotkeyManager, DEFAULT_HOTKEY_TOGGLE_RECAP};
use crate::ipc::{
    build_capsule_snapshot, build_modal_snapshot, current_dark_mode, handle_ui_command,
    push_json_to_webview, UiCommand,
};
use crate::spotlight::{
    clamp_capsule_to_work_area, compute_capsule_layout, rescale_capsule_for_dpi,
    CapsuleLayoutRequest, CapsuleWindowLayout, Point2, Rect2, Size2, SPOTLIGHT_WINDOW_TITLE,
};
use crate::state::WifeUiState;
use crate::theme::load_tao_icon_for_theme;
use crate::tray::{TrayCommand, TrayCommandHandler, TrayManager};
use parking_lot::{Condvar, Mutex};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tao::dpi::{LogicalPosition, LogicalSize};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tao::platform::run_return::EventLoopExtRunReturn;
use tao::window::{Window, WindowBuilder};
use wife_core::autostart::{AutoStartBackend, Win32RunRegistry};
use wife_core::bus::Topic;
use wife_core::home::AppHome;
use wife_i18n::{his, UiKey};
use wife_services::her_pc::HerPcActionRecord;
use wry::{WebContext, WebViewBuilder};

#[cfg(windows)]
use tao::platform::windows::{WindowBuilderExtWindows, WindowExtWindows};
#[cfg(windows)]
use wry::WebViewBuilderExtWindows;

const THEME_CSS: &str = include_str!("../assets/theme.css");
const CAPSULE_HTML_TPL: &str = include_str!("../assets/capsule.html");
const CAPSULE_JS: &str = include_str!("../assets/capsule.js");
const MODAL_HTML_TPL: &str = include_str!("../assets/modal.html");
const MODAL_JS: &str = include_str!("../assets/modal.js");

/// Custom event loop messages bridged safely from background threads (Bus, Hotkeys, Tray, IPC, Ticker).
#[derive(Debug)]
enum UiEvent {
    SyncAll,
    OpenTyping,
    ToggleCapsule,
    ToggleRecap,
    Tray(TrayCommand),
    Ipc {
        raw: String,
    },
    HitboxChanged(bool),
    DragFinished,
    Tick,
}

fn assemble_capsule_html() -> Vec<u8> {
    CAPSULE_HTML_TPL
        .replace("__WIFE_THEME_CSS__", THEME_CSS)
        .replace("__WIFE_CAPSULE_JS__", CAPSULE_JS)
        .into_bytes()
}

fn assemble_modal_html() -> Vec<u8> {
    MODAL_HTML_TPL
        .replace("__WIFE_THEME_CSS__", THEME_CSS)
        .replace("__WIFE_MODAL_JS__", MODAL_JS)
        .into_bytes()
}

/// Drains and dispatches all pending host callback actions outside the `WifeUiState` mutex lock.
/// Prevents self-deadlock when callbacks re-enter `ui_state.lock()` on non-reentrant `parking_lot::Mutex`.
pub fn drain_and_dispatch_host_actions(state: &Arc<Mutex<WifeUiState>>) {
    for _ in 0..16 {
        let (callbacks, actions) = {
            let mut st = state.lock();
            st.take_pending_host_actions()
        };
        if actions.is_empty() {
            break;
        }
        WifeUiState::dispatch_host_actions(&callbacks, actions);
    }
}

/// Builds global hotkey bindings (summon typing box, toggle floating strip, toggle microphone).
pub fn build_hotkey_bindings(
    state: &Arc<Mutex<WifeUiState>>,
    on_notify: Option<Arc<dyn Fn() + Send + Sync>>,
) -> Vec<(String, HotkeyCallback)> {
    build_hotkey_bindings_ex(state, on_notify.clone(), on_notify.clone(), on_notify)
}

fn build_hotkey_bindings_ex(
    state: &Arc<Mutex<WifeUiState>>,
    on_open_typing: Option<Arc<dyn Fn() + Send + Sync>>,
    on_toggle_window: Option<Arc<dyn Fn() + Send + Sync>>,
    on_sync: Option<Arc<dyn Fn() + Send + Sync>>,
) -> Vec<(String, HotkeyCallback)> {
    let (type_focus, toggle_win, toggle_mic) = {
        let st = state.lock();
        (
            st.devices.hotkey_type_focus.trim().to_string(),
            st.devices.hotkey_toggle_window.trim().to_string(),
            st.devices.hotkey_toggle_mic.trim().to_string(),
        )
    };

    let mut bindings: Vec<(String, HotkeyCallback)> = Vec::new();

    if !type_focus.is_empty() {
        let st_hk = Arc::clone(state);
        let notify = on_open_typing;
        bindings.push((
            type_focus,
            Arc::new(move || {
                let mut st = st_hk.lock();
                if st.spotlight.typing_open {
                    st.spotlight.close_typing();
                } else {
                    st.spotlight.open_typing(Instant::now());
                }
                drop(st);
                if let Some(ref r) = notify {
                    r();
                }
            }),
        ));
    }

    if !toggle_win.is_empty() {
        let st_hk = Arc::clone(state);
        let notify = on_toggle_window;
        bindings.push((
            toggle_win,
            Arc::new(move || {
                st_hk.lock().spotlight.toggle();
                if let Some(ref r) = notify {
                    r();
                }
            }),
        ));
    }

    if !toggle_mic.is_empty() {
        let st_hk = Arc::clone(state);
        let notify = on_sync;
        bindings.push((
            toggle_mic,
            Arc::new(move || {
                let mut st = st_hk.lock();
                let enabled = !st.config.get_bool("microphone_enabled", st.policy.mic_enabled);
                st.config
                    .values
                    .insert("microphone_enabled".into(), json!(enabled));
                crate::settings::save_policy(&mut st);
                drop(st);
                drain_and_dispatch_host_actions(&st_hk);
                if let Some(ref r) = notify {
                    r();
                }
            }),
        ));
    }

    bindings
}

fn build_recap_hotkey_binding(
    state: &Arc<Mutex<WifeUiState>>,
    on_sync: Option<Arc<dyn Fn() + Send + Sync>>,
) -> Option<(String, HotkeyCallback)> {
    let configured = {
        let st = state.lock();
        st.config
            .values
            .get("hotkey_toggle_recap")
            .and_then(|v| v.as_str())
            .map(str::to_string)
    };
    let _spec = resolve_recap_hotkey(configured.as_deref())?;
    let key_text = configured
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_HOTKEY_TOGGLE_RECAP)
        .to_string();
    let st_hk = Arc::clone(state);
    Some((
        key_text,
        Arc::new(move || {
            st_hk.lock().spotlight.toggle_recap(Instant::now());
            if let Some(ref notify) = on_sync {
                notify();
            }
        }),
    ))
}

fn spawn_hotkey_manager(
    state: &Arc<Mutex<WifeUiState>>,
    proxy: &EventLoopProxy<UiEvent>,
) -> HotkeyManager {
    let p_type = proxy.clone();
    let p_tog = proxy.clone();
    let p_sync = proxy.clone();
    let p_recap = proxy.clone();
    let p_ptt = proxy.clone();
    let mut bindings = build_hotkey_bindings_ex(
        state,
        Some(Arc::new(move || {
            let _ = p_type.send_event(UiEvent::OpenTyping);
        })),
        Some(Arc::new(move || {
            let _ = p_tog.send_event(UiEvent::ToggleCapsule);
        })),
        Some(Arc::new(move || {
            let _ = p_sync.send_event(UiEvent::SyncAll);
        })),
    );
    if let Some(recap_binding) = build_recap_hotkey_binding(
        state,
        Some(Arc::new(move || {
            let _ = p_recap.send_event(UiEvent::ToggleRecap);
        })),
    ) {
        bindings.push(recap_binding);
    }
    let mut manager = HotkeyManager::new(bindings);
    let st = state.lock();
    if let Some(cb) = st.callbacks.on_push_to_talk.clone() {
        manager.bind_hold(
            &st.devices.hotkey_push_to_talk,
            Arc::new(move |down| {
                cb(down);
                let _ = p_ptt.send_event(UiEvent::SyncAll);
            }),
        );
    }
    manager.start();
    manager
}

/// Extracts `inner_thought` from a `Topic::Thought` payload.
pub fn extract_inner_thought(val: &Value) -> Option<&str> {
    val.get("inner_thought")
        .and_then(|v| v.as_str())
        .or_else(|| {
            val.get("thought")
                .and_then(|t| t.get("inner_thought").or(Some(t)))
                .and_then(|v| v.as_str())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Attaches bus listeners to `WifeUiState` (used by both headless tests and desktop runtime).
pub fn attach_bus_listeners(state: &Arc<Mutex<WifeUiState>>) {
    attach_bus_listeners_with_notifier(state, None);
}

fn attach_bus_listeners_with_notifier(
    state: &Arc<Mutex<WifeUiState>>,
    notifier: Option<Arc<dyn Fn() + Send + Sync>>,
) {
    let bus = state.lock().bus.clone();

    let on = |topic, action: fn(&Arc<Mutex<WifeUiState>>, &Value)| {
        let view = Arc::downgrade(state);
        let notify = notifier.clone();
        bus.on(
            topic,
            Arc::new(move |value| {
                if let Some(state) = view.upgrade() {
                    action(&state, value);
                    if let Some(ref n) = notify {
                        n();
                    }
                }
            }),
        );
    };

    on(Topic::Presentation, |state, val| {
        let (Some(captions), Some(transcripts)) = (
            val["hide_desktop_captions"].as_bool(),
            val["hide_desktop_transcripts"].as_bool(),
        ) else {
            return;
        };
        let mut st = state.lock();
        st.hide_desktop_captions = captions;
        st.hide_desktop_transcripts = transcripts;
        if captions {
            st.spotlight.her_reply.clear();
        }
        if transcripts {
            st.spotlight.voice_partial.clear();
        }
    });

    on(Topic::Reply, |state, val| {
        let turn_id = val.get("turn_id").and_then(|v| v.as_i64()).unwrap_or(0);
        let text = val.get("text").and_then(|v| v.as_str()).unwrap_or("");
        let is_final = val.get("final").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut st = state.lock();
        if !st.spotlight.accept_turn(turn_id) {
            return;
        }
        let follow = val["follow_beat"] == true;
        if st.spotlight.showing_follow_beat && !follow {
            return;
        }
        st.spotlight.showing_follow_beat = follow;
        if is_final {
            st.mark_db_dirty();
        }
        let show_subtitle = val
            .get("show_subtitle")
            .and_then(|v| v.as_bool())
            .unwrap_or(st.policy.reply_subtitles);
        if !show_subtitle || !st.policy.reply_subtitles || st.hide_desktop_captions {
            return;
        }
        let expect_audio = val
            .get("voiced")
            .and_then(|v| v.as_bool())
            .unwrap_or(st.policy.voice_reply_enabled);
        st.spotlight.update_reply_with_voice_mode(
            turn_id,
            text,
            is_final,
            expect_audio,
            Instant::now(),
        );
    });

    on(Topic::ReplyAudioDone, |state, val| {
        if val.get("stream_id").is_some() || val["done"] == false {
            return;
        }
        let turn_id = val.get("turn_id").and_then(|v| v.as_i64()).unwrap_or(0);
        let mut st = state.lock();
        st.spotlight.on_reply_audio_done(turn_id, Instant::now());
        st.mark_db_dirty();
    });

    on(Topic::AiSpeaking, |state, val| {
        let speaking = val
            .get("speaking")
            .and_then(|v| v.as_bool())
            .or_else(|| val.as_bool())
            .unwrap_or(false);
        let mut st = state.lock();
        if let Some(turn_id) = val.get("turn_id").and_then(Value::as_i64) {
            if !st.spotlight.accept_turn(turn_id) || st.spotlight.audio_done {
                return;
            }
        }
        st.spotlight.set_audio_speaking(speaking, Instant::now());
    });

    on(Topic::Thought, |state, val| {
        let turn_id = val["turn_id"].as_i64().unwrap_or_default();
        let mut st = state.lock();
        if st.spotlight.latest_turn_id == turn_id
            && st.spotlight.cancelled
            && val["thought"].as_object().is_some_and(|t| t.is_empty())
            && val["inner_thought"] == ""
        {
            st.spotlight.cancelled = false;
            st.spotlight.audio_done = false;
            st.spotlight.showing_follow_beat = false;
        }
        if !st.spotlight.accept_turn(turn_id) {
            return;
        }
        let detail = |name: &str| {
            val["thought"][name]
                .as_str()
                .unwrap_or_default()
                .trim()
                .to_owned()
        };
        st.spotlight.her_inner_thought =
            extract_inner_thought(val).unwrap_or_default().to_owned();
        st.spotlight.her_interpretation = detail("interpretation");
        st.spotlight.her_next_seed = detail("next_thought_seed");
        st.mark_db_dirty();
    });

    on(Topic::VoicePartial, |state, val| {
        if let Some(t) = val.get("text").and_then(|v| v.as_str()) {
            let is_final = val
                .get("final")
                .or_else(|| val.get("is_final"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            {
                let mut st = state.lock();
                if val["character_id"]
                    .as_str()
                    .is_some_and(|id| id != st.character.id)
                {
                    return;
                }
                let show_voice_sub = val
                    .get("show_subtitle")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(st.policy.voice_subtitles);
                if show_voice_sub && st.policy.voice_subtitles && !st.hide_desktop_transcripts {
                    st.spotlight.set_voice_partial(t);
                }
                if is_final {
                    if st.policy.voiceprint_check
                        && st.cold_start.count_once(val["utterance_id"].as_i64())
                    {
                        st.record_user_voice_for_auto_voiceprint(t);
                    }
                    st.mark_db_dirty();
                }
            }
            if is_final {
                drain_and_dispatch_host_actions(state);
            }
        }
    });

    on(Topic::VoicePendingConfirm, |state, val| {
        let text = val.get("text").and_then(|v| v.as_str()).unwrap_or("");
        let unsure = val.get("unsure").and_then(|v| v.as_bool()).unwrap_or(false);
        let mut st = state.lock();
        if val["character_id"]
            .as_str()
            .is_some_and(|id| id != st.character.id)
        {
            return;
        }
        st.spotlight.set_voice_pending(text, unsure);
    });

    on(Topic::ShowSpotlight, |state, _| {
        state.lock().spotlight.show(true);
    });

    on(Topic::ReplyCancel, |state, val| {
        let turn_id = val.get("turn_id").and_then(|v| v.as_i64()).unwrap_or(0);
        let mut st = state.lock();
        st.spotlight.cancel_reply(turn_id);
        st.mark_db_dirty();
    });

    on(Topic::Notify, |state, val| {
        if val.get("kind").is_none()
            && matches!(
                val.get("status").and_then(|v| v.as_str()),
                Some("awake" | "ready")
            )
        {
            {
                let mut st = state.lock();
                st.awake = true;
                if let Ok(reloaded) = wife_core::character::load_character(&st.config) {
                    if reloaded.profile != st.character.profile {
                        st.character = reloaded;
                        st.sync_editor_from_character();
                        st.refresh_characters_list();
                    }
                }
                st.trigger_first_meet_greeting_if_needed();
                st.mark_db_dirty();
            }
            drain_and_dispatch_host_actions(state);
            return;
        }
        match val.get("kind").and_then(|v| v.as_str()) {
            Some("card_compile_status") => {
                let mut st = state.lock();
                if val["character_id"]
                    .as_str()
                    .is_some_and(|id| !id.is_empty() && id != st.character.id)
                {
                    return;
                }
                match val.get("status").and_then(|v| v.as_str()) {
                    Some("ready") => {
                        if let Ok(reloaded) = wife_core::character::load_character(&st.config) {
                            st.character = reloaded;
                            st.sync_editor_from_character();
                            st.refresh_characters_list();
                        }
                        st.status_message = his().text(UiKey::ProfileCardReady).into_string();
                    }
                    Some("compiling") => {
                        st.status_message = his().text(UiKey::ProfileCardCompiling).into_string();
                    }
                    Some("pending") => {
                        st.status_message = his().text(UiKey::ProfileCardPending).into_string();
                    }
                    Some("failed") => {
                        st.status_message = his().text(UiKey::ProfileCardCompileFailed).into_string();
                    }
                    _ => {}
                }
                return;
            }
            Some("requirement_resolved") => {
                let mut st = state.lock();
                st.refresh_requirements();
                st.status_message = his()
                    .text(if val["ok"] == true {
                        UiKey::MainRulesParsed
                    } else {
                        UiKey::MainRulesParseFailed
                    })
                    .into_string();
            }
            Some("audio_error" | "vram_switch_failed") => {
                if let Some(message) = val["message"].as_str() {
                    state.lock().status_message = message.to_owned();
                }
            }
            Some("voiceprint_enrolled") => {
                let mut st = state.lock();
                if val["character_id"]
                    .as_str()
                    .is_some_and(|id| id != st.character.id)
                {
                    return;
                }
                st.voiceprint.recording = false;
                if let Some(slot_idx) = val.get("slot_index").and_then(|v| v.as_u64()) {
                    st.first_launch.vp.mark_slot_recorded(slot_idx as usize);
                }
                st.cold_start.count_once(val["utterance_id"].as_i64());
                if let Some(n) = val.get("sample_count").and_then(|v| v.as_u64()) {
                    st.voiceprint.sample_count = n as usize;
                } else {
                    st.refresh_voiceprint_status();
                }
                st.cold_start.auto_voiceprint_collected = st
                    .cold_start
                    .auto_voiceprint_collected
                    .max(st.voiceprint.sample_count)
                    .min(st.cold_start.auto_voiceprint_target);
                return;
            }
            Some("model_download_progress") => {
                if let Some(slot_id) = val.get("slot").and_then(|v| v.as_str()) {
                    let downloaded = val
                        .get("downloaded_bytes")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let total = val
                        .get("total_bytes")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let speed = val.get("speed_bps").and_then(|v| v.as_u64()).unwrap_or(0);
                    state
                        .lock()
                        .model_catalog
                        .apply_progress(slot_id, downloaded, total, speed);
                }
                return;
            }
            Some("model_download_finished") => {
                if let Some(slot_id) = val.get("slot").and_then(|v| v.as_str()) {
                    let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                    let paused = val.get("paused").and_then(|v| v.as_bool()).unwrap_or(false);
                    let err = val
                        .get("error")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let mut st = state.lock();
                    st.model_catalog.apply_finished(slot_id, ok, paused, err);
                    if ok {
                        st.refresh_model_catalog_status();
                    }
                }
                return;
            }
            Some("voiceprint_cleared") => {
                let mut st = state.lock();
                st.voiceprint.recording = false;
                st.voiceprint.sample_count = 0;
                st.cold_start.auto_voiceprint_collected = 0;
                st.cold_start.counted_utterances.clear();
                st.db.set_kv("auto_voiceprint_collected", &json!(0));
                return;
            }
            Some("vram_mode_changed") => {
                let low = val
                    .get("low_vram")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let reason = val.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                let mut st = state.lock();
                st.status_message = his()
                    .text(match (low, reason) {
                        (true, "manual_low") => UiKey::SettingsGpuModeManualLow,
                        (false, "manual_full") => UiKey::SettingsGpuModeManualFull,
                        (true, _) => UiKey::SettingsGpuModeAutoLow,
                        (false, _) => UiKey::SettingsGpuModeAutoFull,
                    })
                    .into_string();
                return;
            }
            Some("her_pc_update") => {}
            _ => return,
        }
        let mut st = state.lock();
        let pc = &mut st.her_pc_preview;
        if let Some(allowed) = val.get("allowed").and_then(|v| v.as_bool()) {
            pc.allowed = allowed;
        }
        if let Some(running) = val.get("running").and_then(|v| v.as_bool()) {
            pc.running = running;
        }
        if let Some(title) = val.get("last_title").and_then(|v| v.as_str()) {
            pc.last_title = title.to_string();
        }
        if let Some(url) = val.get("last_url").and_then(|v| v.as_str()) {
            pc.last_url = url.to_string();
        }
        if let Some(doing) = val.get("doing").and_then(|v| v.as_str()) {
            pc.doing = doing.to_string();
        }
        if let Some(sb) = val.get("sandbox_status").and_then(|v| v.as_str()) {
            pc.sandbox_status = sb.to_string();
        }
        if let Some(path) = val.get("screenshot_path").and_then(|v| v.as_str()) {
            let caption = val.get("caption").and_then(|v| v.as_str()).unwrap_or("");
            let p = if path.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(path.trim()))
            };
            pc.set_screenshot_path(p, caption);
        }
        if let Some(actions) = val.get("recent_actions").and_then(|v| v.as_array()) {
            pc.recent_actions = actions
                .iter()
                .filter_map(|item| serde_json::from_value::<HerPcActionRecord>(item.clone()).ok())
                .collect();
        }
    });
}

#[cfg(windows)]
fn focus_native_window(window: &Window) {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{SetForegroundWindow, ShowWindow, SW_SHOW};
    let hwnd = window.hwnd() as HWND;
    if !hwnd.is_null() {
        unsafe {
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
        }
    }
    window.set_focus();
}

#[cfg(not(windows))]
fn focus_native_window(window: &Window) {
    window.set_focus();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClickThroughInputs {
    ghost: bool,
    cursor_in_hitbox: bool,
    force_interactive: bool,
}

#[cfg(windows)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CapsuleClickThroughMode {
    /// Cursor is inside the compact interactive hitbox (or focus is being acquired).
    Interactive,
    /// Interactive mode is enabled, but cursor is in the transparent feathering margin outside
    /// the compact hitbox: passes clicks through to underlying windows without disturbing focus.
    MarginPassthrough,
    /// Full Ghost Mode (`mouse_invisible`): OS-level click-through and never activates.
    Ghost,
}

#[cfg(windows)]
fn resolve_click_through_mode(inputs: ClickThroughInputs) -> CapsuleClickThroughMode {
    if inputs.ghost {
        CapsuleClickThroughMode::Ghost
    } else if inputs.force_interactive || inputs.cursor_in_hitbox {
        CapsuleClickThroughMode::Interactive
    } else {
        CapsuleClickThroughMode::MarginPassthrough
    }
}

/// Computes the next Win32 `GWL_EXSTYLE` for the transparent WebView2 floating companion window.
///
/// Invariant (verified empirically on Windows DWM + WebView2 DirectComposition):
/// - `WS_EX_LAYERED` is ALWAYS preserved once set (never stripped), paired with a one-time
///   `SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)`.
/// - Only `WS_EX_TRANSPARENT` and `WS_EX_NOACTIVATE` are toggled on the host top-level HWND.
/// - Child WebView2 HWNDs (`WRY_WEBVIEW`, `Chrome_WidgetWin_*`, `Chrome_RenderWidgetHostHWND`,
///   `Intermediate D3D Window`) are NEVER mutated, because clearing `WS_EX_TRANSPARENT` on
///   Chromium child HWNDs blanks the DirectComposition visual surface while setting
///   `WS_EX_LAYERED | WS_EX_TRANSPARENT` on the top-level host HWND already routes OS hit-testing
///   100% through the entire window tree.
#[cfg(windows)]
fn compute_capsule_ex_style_for_mode(current_ex: isize, mode: CapsuleClickThroughMode) -> isize {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TRANSPARENT,
    };
    let with_layered = current_ex | (WS_EX_LAYERED as isize);
    match mode {
        CapsuleClickThroughMode::Interactive => {
            with_layered & !((WS_EX_TRANSPARENT | WS_EX_NOACTIVATE) as isize)
        }
        CapsuleClickThroughMode::MarginPassthrough => {
            (with_layered | (WS_EX_TRANSPARENT as isize)) & !(WS_EX_NOACTIVATE as isize)
        }
        CapsuleClickThroughMode::Ghost => {
            with_layered | ((WS_EX_TRANSPARENT | WS_EX_NOACTIVATE) as isize)
        }
    }
}

#[cfg(windows)]
#[allow(dead_code)]
fn compute_capsule_ex_style(current_ex: isize, ignore: bool) -> isize {
    compute_capsule_ex_style_for_mode(
        current_ex,
        if ignore {
            CapsuleClickThroughMode::Ghost
        } else {
            CapsuleClickThroughMode::Interactive
        },
    )
}

/// Applies true OS-level click-through mode to the host floating companion HWND
/// without disturbing WebView2 DirectComposition transparency or child HWND surfaces.
#[cfg(windows)]
fn apply_capsule_click_through_mode(window: &Window, mode: CapsuleClickThroughMode) {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetWindowLongPtrW, SetLayeredWindowAttributes, SetWindowLongPtrW, SetWindowPos,
        GWL_EXSTYLE, LWA_ALPHA, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_NOZORDER, WS_EX_LAYERED,
    };

    let hwnd = window.hwnd() as HWND;
    if !hwnd.is_null() {
        unsafe {
            let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let had_layered = (ex & (WS_EX_LAYERED as isize)) != 0;
            let next = compute_capsule_ex_style_for_mode(ex, mode);
            if next != ex {
                SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
            }
            if !had_layered {
                SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA);
            }
            if next != ex {
                SetWindowPos(
                    hwnd,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOZORDER | SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                );
            }
        }
    }
}

#[cfg(not(windows))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CapsuleClickThroughMode {
    Interactive,
    MarginPassthrough,
    Ghost,
}

#[cfg(not(windows))]
fn resolve_click_through_mode(inputs: ClickThroughInputs) -> CapsuleClickThroughMode {
    if inputs.ghost {
        CapsuleClickThroughMode::Ghost
    } else if inputs.force_interactive || inputs.cursor_in_hitbox {
        CapsuleClickThroughMode::Interactive
    } else {
        CapsuleClickThroughMode::MarginPassthrough
    }
}

#[cfg(not(windows))]
fn apply_capsule_click_through_mode(window: &Window, mode: CapsuleClickThroughMode) {
    let ignore = !matches!(mode, CapsuleClickThroughMode::Interactive);
    let _ = window.set_ignore_cursor_events(ignore);
}

fn copy_text_to_clipboard(text: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let escaped = text.replace('\'', "''");
        let _ = std::process::Command::new("powershell.exe")
            .creation_flags(0x08000000)
            .args([
                "-NoProfile",
                "-STA",
                "-Command",
                &format!("Set-Clipboard -Value '{escaped}'"),
            ])
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = text;
    }
}

/// Windows DXGI adapter LUID (`HighPart` signed 32-bit, `LowPart` unsigned 32-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuAdapterLuid {
    pub high_part: i32,
    pub low_part: u32,
}

impl GpuAdapterLuid {
    pub const fn is_zero(self) -> bool {
        self.high_part == 0 && self.low_part == 0
    }
}

/// DXGI adapter metadata used for hardware iGPU vs discrete GPU routing decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxgiAdapterCandidate {
    pub luid: GpuAdapterLuid,
    pub flags: u32,
    pub dedicated_video_memory: u64,
    pub description: String,
}

pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
pub const WRY_DEFAULT_BROWSER_ARGS: &str =
    "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection";

/// Formats a Windows adapter LUID into Chromium / WebView2 `--use-adapter-luid=<HighPart>,<LowPart>`
/// using decimal integers (`base::StringToInt` + `base::StringToUint`).
pub fn format_adapter_luid_arg(luid: GpuAdapterLuid) -> String {
    format!("--use-adapter-luid={},{}", luid.high_part, luid.low_part)
}

/// Builds the full WebView2 `additional_browser_args` string when a distinct hardware iGPU is
/// selected, preserving `wry`'s default feature flags. Returns `None` on single-GPU machines.
pub fn build_webview2_browser_args(igpu_luid: Option<GpuAdapterLuid>) -> Option<String> {
    igpu_luid.map(|luid| format!("{WRY_DEFAULT_BROWSER_ARGS} {}", format_adapter_luid_arg(luid)))
}

/// Selects the minimum-power hardware adapter LUID strictly when a distinct hardware
/// high-performance (discrete) GPU also exists, skipping software/WARP adapters.
pub fn select_hardware_igpu_luid(
    min_power_adapters: &[DxgiAdapterCandidate],
    high_perf_adapters: &[DxgiAdapterCandidate],
) -> Option<GpuAdapterLuid> {
    let is_hw = |a: &&DxgiAdapterCandidate| {
        (a.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 && !a.luid.is_zero()
    };
    let min_hw = min_power_adapters.iter().find(is_hw)?;
    let high_hw = high_perf_adapters.iter().find(is_hw)?;
    if min_hw.luid != high_hw.luid {
        Some(min_hw.luid)
    } else {
        None
    }
}

#[cfg(windows)]
fn detect_hardware_igpu_luid() -> Option<GpuAdapterLuid> {
    use std::ffi::c_void;
    use std::ptr;
    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawLuid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawDxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: RawLuid,
        flags: u32,
    }

    const IID_IDXGIFACTORY6: Guid = Guid {
        data1: 0xc1b6_694f,
        data2: 0xff09,
        data3: 0x44a9,
        data4: [0xb0, 0x3c, 0x77, 0x90, 0x0a, 0x0a, 0x1d, 0x17],
    };
    const IID_IDXGIADAPTER1: Guid = Guid {
        data1: 0x2903_8f61,
        data2: 0x3839,
        data3: 0x4626,
        data4: [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
    };
    const DXGI_GPU_PREFERENCE_MINIMUM_POWER: i32 = 1;
    const DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE: i32 = 2;

    struct ComGuard(*mut c_void);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let vtbl = *(self.0 as *const *const *const c_void);
                    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*vtbl.add(2));
                    release(self.0);
                }
            }
        }
    }

    struct LibGuard(HMODULE);
    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }

    type CreateDxgiFactory1Fn =
        unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type EnumAdapterByGpuPrefFn =
        unsafe extern "system" fn(*mut c_void, u32, i32, *const Guid, *mut *mut c_void) -> i32;
    type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut RawDxgiAdapterDesc1) -> i32;

    let dll_name: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
    let hmod = unsafe { LoadLibraryW(dll_name.as_ptr()) };
    if hmod.is_null() {
        return None;
    }
    let _lib_guard = LibGuard(hmod);

    let sym = unsafe { GetProcAddress(hmod, b"CreateDXGIFactory1\0".as_ptr()) }?;
    let create_factory: CreateDxgiFactory1Fn = unsafe { std::mem::transmute(sym) };

    let mut factory_raw: *mut c_void = ptr::null_mut();
    let hr = unsafe { create_factory(&IID_IDXGIFACTORY6, &mut factory_raw) };
    if hr < 0 || factory_raw.is_null() {
        return None;
    }
    let factory = ComGuard(factory_raw);

    let enumerate = |pref: i32| -> Vec<DxgiAdapterCandidate> {
        let mut out = Vec::new();
        let factory_vtbl = unsafe { *(factory.0 as *const *const *const c_void) };
        let enum_fn: EnumAdapterByGpuPrefFn = unsafe { std::mem::transmute(*factory_vtbl.add(29)) };

        for idx in 0..16u32 {
            let mut adapter_raw: *mut c_void = ptr::null_mut();
            let ahr =
                unsafe { enum_fn(factory.0, idx, pref, &IID_IDXGIADAPTER1, &mut adapter_raw) };
            if ahr < 0 || adapter_raw.is_null() {
                break;
            }
            let adapter = ComGuard(adapter_raw);
            let adapter_vtbl = unsafe { *(adapter.0 as *const *const *const c_void) };
            let get_desc1: GetDesc1Fn = unsafe { std::mem::transmute(*adapter_vtbl.add(10)) };
            let mut desc: RawDxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
            if unsafe { get_desc1(adapter.0, &mut desc) } >= 0 {
                let end = desc
                    .description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.description.len());
                let name = String::from_utf16_lossy(&desc.description[..end]);
                out.push(DxgiAdapterCandidate {
                    luid: GpuAdapterLuid {
                        high_part: desc.adapter_luid.high_part,
                        low_part: desc.adapter_luid.low_part,
                    },
                    flags: desc.flags,
                    dedicated_video_memory: desc.dedicated_video_memory as u64,
                    description: name,
                });
            }
        }
        out
    };

    let min_power = enumerate(DXGI_GPU_PREFERENCE_MINIMUM_POWER);
    let high_perf = enumerate(DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE);
    let selected = select_hardware_igpu_luid(&min_power, &high_perf);
    if let Some(luid) = selected {
        if let Some(chosen) = min_power.iter().find(|a| a.luid == luid) {
            tracing::info!(
                "routing WebView2 UI to hardware iGPU: {} (LUID={},{})",
                chosen.description,
                luid.high_part,
                luid.low_part
            );
        }
    }
    selected
}

#[cfg(not(windows))]
fn detect_hardware_igpu_luid() -> Option<GpuAdapterLuid> {
    None
}

fn monitor_work_area_logical(mon: &tao::monitor::MonitorHandle) -> Rect2 {
    let scale = mon.scale_factor().max(0.5);
    #[cfg(windows)]
    {
        use tao::platform::windows::MonitorHandleExtWindows;
        use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, HMONITOR, MONITORINFO};
        let hmon = mon.hmonitor() as HMONITOR;
        if !hmon.is_null() {
            let mut info: MONITORINFO = unsafe { std::mem::zeroed() };
            info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
            if unsafe { GetMonitorInfoW(hmon, &mut info) } != 0 {
                let rc = info.rcWork;
                let w = (rc.right - rc.left).max(1) as f64;
                let h = (rc.bottom - rc.top).max(1) as f64;
                return Rect2::new(
                    (rc.left as f64 / scale) as f32,
                    (rc.top as f64 / scale) as f32,
                    (w / scale) as f32,
                    (h / scale) as f32,
                );
            }
        }
    }
    let pos = mon.position();
    let sz = mon.size();
    Rect2::new(
        (pos.x as f64 / scale) as f32,
        (pos.y as f64 / scale) as f32,
        (sz.width as f64 / scale) as f32,
        (sz.height as f64 / scale) as f32,
    )
}

fn available_monitor_work_areas(window: &Window) -> Vec<Rect2> {
    let mut areas: Vec<Rect2> = window
        .available_monitors()
        .map(|m| monitor_work_area_logical(&m))
        .collect();
    if areas.is_empty() {
        if let Some(m) = window.current_monitor().or_else(|| window.primary_monitor()) {
            areas.push(monitor_work_area_logical(&m));
        }
    }
    areas
}

fn monitor_logical_bounds(window: &Window) -> Option<Rect2> {
    let mon = window.current_monitor().or_else(|| window.primary_monitor())?;
    Some(monitor_work_area_logical(&mon))
}

/// Selects the monitor work-area rect in `monitors` containing `point` (or the nearest valid
/// monitor if `point` lies on a boundary), preventing stale `current_monitor()` pull-back during
/// monitor disconnect or cross-monitor jumps.
pub fn monitor_containing_point(point: Point2, monitors: &[Rect2]) -> Option<Rect2> {
    let valid: Vec<Rect2> = monitors
        .iter()
        .copied()
        .filter(|m| {
            m.x.is_finite()
                && m.y.is_finite()
                && m.w.is_finite()
                && m.h.is_finite()
                && m.w > 0.0
                && m.h > 0.0
        })
        .collect();
    if valid.is_empty() {
        return None;
    }
    if !point.x.is_finite() || !point.y.is_finite() {
        return Some(valid[0]);
    }
    if let Some(exact) = valid.iter().copied().find(|m| {
        point.x >= m.x && point.x < m.x + m.w && point.y >= m.y && point.y < m.y + m.h
    }) {
        return Some(exact);
    }
    let mut best = valid[0];
    let mut best_dist_sq = f32::INFINITY;
    for m in valid {
        let dx = if point.x < m.x {
            m.x - point.x
        } else if point.x > m.x + m.w {
            point.x - (m.x + m.w)
        } else {
            0.0
        };
        let dy = if point.y < m.y {
            m.y - point.y
        } else if point.y > m.y + m.h {
            point.y - (m.y + m.h)
        } else {
            0.0
        };
        let dist_sq = dx * dx + dy * dy;
        if dist_sq < best_dist_sq {
            best = m;
            best_dist_sq = dist_sq;
        }
    }
    Some(best)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CapsuleResizeMeta {
    expanded: Option<bool>,
    ctx_open: bool,
    ctx_size: Option<Size2>,
}

fn parse_capsule_resize_meta(raw: &str) -> CapsuleResizeMeta {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return CapsuleResizeMeta {
            expanded: None,
            ctx_open: false,
            ctx_size: None,
        };
    };
    let expanded = val.get("expanded").and_then(Value::as_bool);
    let ctx_open = val
        .get("ctx_open")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ctx_size = if ctx_open {
        let cw = val
            .get("ctx_w")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(220.0)
            .clamp(120.0, 420.0);
        let ch = val
            .get("ctx_h")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(216.0)
            .clamp(80.0, 420.0);
        Some(Size2::new(cw, ch))
    } else {
        None
    };
    CapsuleResizeMeta {
        expanded,
        ctx_open,
        ctx_size,
    }
}

fn capsule_layout_to_json(layout: &CapsuleWindowLayout) -> Value {
    let (ctx_open, ctx_x, ctx_y, ctx_w, ctx_h) = match layout.ctx_local {
        Some(c) => (true, c.x, c.y, c.w, c.h),
        None => (false, 0.0, 0.0, 0.0, 0.0),
    };
    json!({
        "expand_left": layout.direction.expand_left,
        "expand_up": layout.direction.expand_up,
        "core_x": layout.core_local.x,
        "core_y": layout.core_local.y,
        "core_size": layout.core_local.w,
        "capsule_x": layout.capsule_local.x,
        "capsule_y": layout.capsule_local.y,
        "capsule_w": layout.capsule_local.w,
        "capsule_h": layout.capsule_local.h,
        "ctx_open": ctx_open,
        "ctx_x": ctx_x,
        "ctx_y": ctx_y,
        "ctx_w": ctx_w,
        "ctx_h": ctx_h,
    })
}

fn push_capsule_layout(wv: &Option<wry::WebView>, layout: &CapsuleWindowLayout) {
    let Some(wv) = wv.as_ref() else {
        return;
    };
    let payload = capsule_layout_to_json(layout);
    let _ = wv.evaluate_script(&format!(
        "window.__wifeLayout && window.__wifeLayout({payload});"
    ));
}

fn set_capsule_window_bounds(window: &Window, next: Rect2, prev: &mut Rect2) -> bool {
    let size_changed = (next.w - prev.w).abs() >= 1.0 || (next.h - prev.h).abs() >= 1.0;
    let pos_changed = (next.x - prev.x).abs() >= 1.0 || (next.y - prev.y).abs() >= 1.0;
    if !size_changed && !pos_changed {
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SetWindowPos, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
        };
        let hwnd = window.hwnd() as HWND;
        if !hwnd.is_null() {
            let scale = window.scale_factor().max(0.5);
            let px = (next.x as f64 * scale).round() as i32;
            let py = (next.y as f64 * scale).round() as i32;
            let pw = (next.w as f64 * scale).round().max(1.0) as i32;
            let ph = (next.h as f64 * scale).round().max(1.0) as i32;
            let mut flags = SWP_NOZORDER | SWP_NOACTIVATE;
            if !pos_changed {
                flags |= SWP_NOMOVE;
            }
            if !size_changed {
                flags |= SWP_NOSIZE;
            }
            unsafe {
                SetWindowPos(hwnd, std::ptr::null_mut(), px, py, pw, ph, flags);
            }
        }
    }
    #[cfg(not(windows))]
    {
        if size_changed {
            window.set_inner_size(LogicalSize::new(next.w as f64, next.h as f64));
        }
        if pos_changed {
            window.set_outer_position(LogicalPosition::new(next.x as f64, next.y as f64));
        }
    }
    *prev = next;
    true
}

#[derive(Debug, Clone)]
struct CapsuleHitState {
    visible: bool,
    ghost_click_through: bool,
    drag_active: bool,
    scale_factor: f64,
    win_phys_origin: (i32, i32),
    layout: CapsuleWindowLayout,
    last_cursor_in_hitbox: bool,
}

struct CapsuleWindowController {
    bounds: Rect2,
    scale: f32,
    monitor_areas: Vec<Rect2>,
    layout: CapsuleWindowLayout,
    req: CapsuleLayoutRequest,
    drag_active: bool,
    cursor_in_hitbox: bool,
    hit_state: Arc<Mutex<CapsuleHitState>>,
}

fn sync_request_for_idle_side(req: &mut CapsuleLayoutRequest, next_idle_side: f32) {
    let prev_idle = req.idle_core_side;
    req.idle_core_side = next_idle_side;
    if !req.expanded {
        if (req.capsule_w - prev_idle).abs() < 1.0 && (req.capsule_h - prev_idle).abs() < 1.0 {
            req.capsule_w = next_idle_side;
            req.capsule_h = next_idle_side;
        } else {
            req.capsule_w = req.capsule_w.max(next_idle_side);
            req.capsule_h = req.capsule_h.max(next_idle_side);
        }
    } else {
        req.capsule_w = req.capsule_w.max(next_idle_side);
        req.capsule_h = req.capsule_h.max(next_idle_side);
    }
}

impl CapsuleWindowController {
    fn sync_hit_state(&self, state: &Arc<Mutex<WifeUiState>>, cw: &Window) {
        let (visible, ghost) = {
            let st = state.lock();
            (st.spotlight.visible, st.spotlight.effective_click_through())
        };
        let scale = cw.scale_factor().max(0.5);
        let origin = cw
            .outer_position()
            .map(|p| (p.x, p.y))
            .unwrap_or((
                (self.bounds.x as f64 * scale).round() as i32,
                (self.bounds.y as f64 * scale).round() as i32,
            ));
        let mut hs = self.hit_state.lock();
        hs.visible = visible;
        hs.ghost_click_through = ghost;
        hs.drag_active = self.drag_active;
        hs.scale_factor = scale;
        hs.win_phys_origin = origin;
        hs.layout = self.layout;
    }

    fn recompute_and_apply(
        &mut self,
        state: &Arc<Mutex<WifeUiState>>,
        cw: &Window,
        wv: &Option<wry::WebView>,
        dpi_transition: Option<(f32, f32)>,
    ) {
        let monitors = available_monitor_work_areas(cw);
        let (anchor, idle_side) = {
            let mut st = state.lock();
            let idle_sz = st.spotlight.idle_core_size();
            if !monitors.is_empty() {
                if let Some((old_s, new_s)) = dpi_transition {
                    st.spotlight.anchor_pos = rescale_capsule_for_dpi(
                        st.spotlight.anchor_pos,
                        old_s,
                        new_s,
                        idle_sz,
                        &monitors,
                    );
                }
                st.spotlight.clamp_anchor_to_monitors(&monitors);
            }
            (st.spotlight.anchor_pos, idle_sz.w)
        };
        sync_request_for_idle_side(&mut self.req, idle_side);
        let target_mon =
            monitor_containing_point(anchor, &monitors).or_else(|| monitor_logical_bounds(cw));
        let next_layout = compute_capsule_layout(anchor, self.req, target_mon);
        set_capsule_window_bounds(cw, next_layout.window_rect, &mut self.bounds);
        self.layout = next_layout;
        if !monitors.is_empty() {
            self.monitor_areas = monitors;
        }
        self.sync_hit_state(state, cw);
        push_capsule_layout(wv, &self.layout);
    }

    fn on_window_moved(
        &mut self,
        state: &Arc<Mutex<WifeUiState>>,
        cw: &Window,
        phys_x: i32,
        phys_y: i32,
    ) {
        let scale = cw.scale_factor().max(0.5);
        let lx = (phys_x as f64 / scale) as f32;
        let ly = (phys_y as f64 / scale) as f32;
        self.bounds.x = lx;
        self.bounds.y = ly;
        {
            let mut hs = self.hit_state.lock();
            hs.win_phys_origin = (phys_x, phys_y);
            hs.scale_factor = scale;
        }
        // Only genuine user drags may update the stationary docked corner anchor;
        // programmatic window moves from right-click or expansion NEVER overwrite `anchor_pos`.
        if self.drag_active {
            let monitors = available_monitor_work_areas(cw);
            let new_core = Point2::new(lx + self.layout.core_local.x, ly + self.layout.core_local.y);
            let mut st = state.lock();
            let idle_sz = st.spotlight.idle_core_size();
            st.spotlight.anchor_pos = if monitors.is_empty() {
                new_core
            } else {
                clamp_capsule_to_work_area(new_core, idle_sz, &monitors)
            };
        }
    }

    fn on_drag_finished(
        &mut self,
        state: &Arc<Mutex<WifeUiState>>,
        cw: &Window,
        wv: &Option<wry::WebView>,
    ) {
        if !self.drag_active {
            return;
        }
        self.drag_active = false;
        let monitors = available_monitor_work_areas(cw);
        {
            let mut st = state.lock();
            if !monitors.is_empty() {
                st.spotlight.clamp_anchor_to_monitors(&monitors);
            }
            st.save_capsule_anchor();
        }
        self.recompute_and_apply(state, cw, wv, None);
    }
}

fn center_modal_on_monitor(modal_window: &Window, modal_w: f64, modal_h: f64) {
    if let Some(m) = monitor_logical_bounds(modal_window) {
        let x = m.x as f64 + ((m.w as f64 - modal_w).max(0.0) * 0.5);
        let y = m.y as f64 + ((m.h as f64 - modal_h).max(0.0) * 0.5);
        modal_window.set_outer_position(LogicalPosition::new(x, y));
    }
}

fn apply_native_theme_icons(
    modal_window: &Window,
    tray: &TrayManager,
    project_root: &PathBuf,
    dark: bool,
) {
    tray.set_dark_theme(dark);
    if let Some(icon) = load_tao_icon_for_theme(Some(project_root), dark) {
        modal_window.set_window_icon(Some(icon.clone()));
        #[cfg(windows)]
        modal_window.set_taskbar_icon(Some(icon));
    }
}

/// Launches the clean-room native `tao` + `wry` (WebView2) Zero-UI desktop shell.
pub fn run_desktop_ui(state: Arc<Mutex<WifeUiState>>) -> anyhow::Result<()> {
    let (
        project_root,
        initial_dark,
        initial_modal_open,
        initial_anchor,
        initial_av_size,
        initial_hk_ver,
        initial_mouse_invisible,
        initial_click_through,
    ) = {
        let st = state.lock();
        (
            st.project_root.clone(),
            current_dark_mode(&st),
            st.is_modal_open(),
            st.spotlight.anchor_pos,
            st.spotlight.appearance.avatar_size,
            st.hotkeys_version,
            st.spotlight.appearance.mouse_invisible,
            st.spotlight.effective_click_through(),
        )
    };

    // Portable WebView2 cache directory strictly under <AppHome>/cache/webview2
    let webview_cache = AppHome::from_root(&project_root)
        .cache_dir()
        .join("webview2");
    std::fs::create_dir_all(&webview_cache)?;
    let mut web_context = WebContext::new(Some(webview_cache));

    let mut event_loop = EventLoopBuilder::<UiEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    // Wire Bus & MobilePanel notifications to wake the native event loop immediately
    {
        let p_bus = proxy.clone();
        attach_bus_listeners_with_notifier(
            &state,
            Some(Arc::new(move || {
                let _ = p_bus.send_event(UiEvent::SyncAll);
            })),
        );
        let p_mob = proxy.clone();
        state
            .lock()
            .mobile
            .set_wake_callback(Arc::new(move || {
                let _ = p_mob.send_event(UiEvent::SyncAll);
            }));
    }

    // Window 1: Borderless, transparent, always-on-top, skip-taskbar Floating Avatar Capsule
    let idle_cap_side = initial_av_size + crate::spotlight::AVATAR_INSET * 2.0;
    let init_req = CapsuleLayoutRequest {
        idle_core_side: idle_cap_side,
        capsule_w: idle_cap_side,
        capsule_h: idle_cap_side,
        expanded: false,
        ctx_menu_size: None,
    };
    let init_layout = compute_capsule_layout(initial_anchor, init_req, None);
    let init_bounds = init_layout.window_rect;

    let mut cap_builder = WindowBuilder::new()
        .with_title(SPOTLIGHT_WINDOW_TITLE)
        .with_decorations(false)
        .with_transparent(true)
        .with_always_on_top(true)
        .with_resizable(false)
        .with_position(LogicalPosition::new(
            init_bounds.x as f64,
            init_bounds.y as f64,
        ))
        .with_inner_size(LogicalSize::new(
            init_bounds.w as f64,
            init_bounds.h as f64,
        ))
        .with_visible(true);
    #[cfg(windows)]
    {
        cap_builder = cap_builder
            .with_skip_taskbar(true)
            .with_undecorated_shadow(false);
    }
    let capsule_window = cap_builder.build(&event_loop)?;
    #[cfg(windows)]
    {
        let hwnd = capsule_window.hwnd();
        state.lock().spotlight.apply_capture_exclusion(hwnd);
    }

    // Window 2: On-Demand Borderless Transparent Calm Liquid-Glass Modal (hidden when models ready!)
    let modal_w = 980.0;
    let modal_h = 710.0;
    let mut modal_builder = WindowBuilder::new()
        .with_title("Wife")
        .with_decorations(false)
        .with_transparent(true)
        .with_resizable(false)
        .with_inner_size(LogicalSize::new(modal_w, modal_h))
        .with_visible(initial_modal_open);
    #[cfg(windows)]
    {
        modal_builder = modal_builder.with_undecorated_shadow(false);
    }
    let modal_window = modal_builder.build(&event_loop)?;
    center_modal_on_monitor(&modal_window, modal_w, modal_h);

    let capsule_html = Arc::new(assemble_capsule_html());
    let modal_html = Arc::new(assemble_modal_html());

    // Query DXGI for hardware iGPU LUID once so both WebView2 instances share identical browser args.
    let igpu_luid = detect_hardware_igpu_luid();
    let webview2_browser_args = build_webview2_browser_args(igpu_luid);

    // Build Capsule WebView2
    let p_cap_ipc = proxy.clone();
    let cap_html_proto = Arc::clone(&capsule_html);
    let mut cap_wv_builder = WebViewBuilder::new_with_web_context(&mut web_context)
        .with_transparent(true)
        .with_background_color((0, 0, 0, 0))
        .with_clipboard(true)
        .with_custom_protocol("wife".into(), move |_id, _req| {
            wry::http::Response::builder()
                .status(200)
                .header("Content-Type", "text/html; charset=utf-8")
                .body(Cow::Owned((*cap_html_proto).clone()))
                .unwrap()
        })
        .with_url("wife://localhost/capsule.html")
        .with_ipc_handler(move |req| {
            let _ = p_cap_ipc.send_event(UiEvent::Ipc {
                raw: req.into_body(),
            });
        });
    #[cfg(windows)]
    {
        cap_wv_builder = cap_wv_builder
            .with_default_context_menus(false)
            .with_browser_accelerator_keys(false);
        if let Some(ref args) = webview2_browser_args {
            cap_wv_builder = cap_wv_builder.with_additional_browser_args(args.clone());
        }
    }
    let capsule_webview = cap_wv_builder.build(&capsule_window)?;
    let initial_ct_mode = if initial_click_through {
        CapsuleClickThroughMode::Ghost
    } else {
        CapsuleClickThroughMode::MarginPassthrough
    };
    apply_capsule_click_through_mode(&capsule_window, initial_ct_mode);

    // Build Modal WebView2
    let p_mod_ipc = proxy.clone();
    let mod_html_proto = Arc::clone(&modal_html);
    let mut mod_wv_builder = WebViewBuilder::new_with_web_context(&mut web_context)
        .with_transparent(true)
        .with_background_color((0, 0, 0, 0))
        .with_clipboard(true)
        .with_custom_protocol("wife".into(), move |_id, _req| {
            wry::http::Response::builder()
                .status(200)
                .header("Content-Type", "text/html; charset=utf-8")
                .body(Cow::Owned((*mod_html_proto).clone()))
                .unwrap()
        })
        .with_url("wife://localhost/modal.html")
        .with_ipc_handler(move |req| {
            let _ = p_mod_ipc.send_event(UiEvent::Ipc {
                raw: req.into_body(),
            });
        });
    #[cfg(windows)]
    {
        mod_wv_builder = mod_wv_builder
            .with_default_context_menus(false)
            .with_browser_accelerator_keys(false);
        if let Some(ref args) = webview2_browser_args {
            mod_wv_builder = mod_wv_builder.with_additional_browser_args(args.clone());
        }
    }
    let modal_webview = mod_wv_builder.build(&modal_window)?;

    {
        use std::io::Write;
        let log_dir = project_root.join("logs");
        let _ = std::fs::create_dir_all(&log_dir);
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_dir.join("wife_startup.log"))
        {
            let luid_desc = igpu_luid
                .map(|l| format!("{},{}", l.high_part, l.low_part))
                .unwrap_or_else(|| "default".to_string());
            let _ = writeln!(
                f,
                "[{}] WEBVIEW2_SHELL_READY: capsule_visible=true, modal_visible={}, mouse_invisible={}, effective_click_through={}, igpu_luid={}, legacy_sidebar=false, cache_dir={}",
                chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
                initial_modal_open,
                initial_mouse_invisible,
                initial_click_through,
                luid_desc,
                AppHome::from_root(&project_root).cache_dir().join("webview2").display()
            );
        }
    }

    // Native Windows System Tray with dynamic Light/Dark 2D icon
    let tray_model = state.lock().tray_menu_model();
    let ico_path = project_root.join("wife_icon.ico");
    let p_tray = proxy.clone();
    let tray_handler: TrayCommandHandler = Arc::new(move |cmd: &TrayCommand| -> bool {
        let _ = p_tray.send_event(UiEvent::Tray(cmd.clone()));
        true
    });
    let tray = TrayManager::with_icon_and_handler(tray_model, Some(ico_path), Some(tray_handler));
    tray.start();
    apply_native_theme_icons(&modal_window, &tray, &project_root, initial_dark);

    // Global Hotkeys (Alt+Space, RCtrl, Ctrl+Shift+M, Alt+R recap, PTT)
    let mut hotkeys = Some(spawn_hotkey_manager(&state, &proxy));
    let mut applied_hk_ver = initial_hk_ver;
    let mut applied_dark = initial_dark;
    let mut applied_ct_mode = initial_ct_mode;
    let mut capsule_was_focused = false;
    let mut last_db_sync = Instant::now();
    let initial_scale = capsule_window.scale_factor().max(0.5);
    let init_phys_origin = capsule_window
        .outer_position()
        .map(|p| (p.x, p.y))
        .unwrap_or((
            (init_bounds.x as f64 * initial_scale).round() as i32,
            (init_bounds.y as f64 * initial_scale).round() as i32,
        ));
    let hit_state = Arc::new(Mutex::new(CapsuleHitState {
        visible: true,
        ghost_click_through: initial_click_through,
        drag_active: false,
        scale_factor: initial_scale,
        win_phys_origin: init_phys_origin,
        layout: init_layout,
        last_cursor_in_hitbox: false,
    }));
    let mut cap_ctrl = CapsuleWindowController {
        bounds: init_bounds,
        scale: initial_scale as f32,
        monitor_areas: Vec::new(),
        layout: init_layout,
        req: init_req,
        drag_active: false,
        cursor_in_hitbox: false,
        hit_state: Arc::clone(&hit_state),
    };
    cap_ctrl.recompute_and_apply(&state, &capsule_window, &None, None);

    // Lightweight background ticker for subtitle collapse, OS theme sync, and precision hitbox polling
    let ticker_stop = Arc::new((Mutex::new(false), Condvar::new()));
    let ticker_stop_bg = Arc::clone(&ticker_stop);
    let hit_state_bg = Arc::clone(&hit_state);
    let p_tick = proxy.clone();
    let ticker_thread = std::thread::Builder::new()
        .name("wife-ui-ticker".into())
        .spawn(move || {
            let mut last_ui_tick = Instant::now();
            let mut stopped = ticker_stop_bg.0.lock();
            while !*stopped {
                let mut wait_dur = Duration::from_millis(250)
                    .saturating_sub(last_ui_tick.elapsed())
                    .max(Duration::from_millis(8));
                #[cfg(windows)]
                {
                    let (visible, ghost, drag_active, scale, origin, layout, prev_in) = {
                        let hs = hit_state_bg.lock();
                        (
                            hs.visible,
                            hs.ghost_click_through,
                            hs.drag_active,
                            hs.scale_factor,
                            hs.win_phys_origin,
                            hs.layout,
                            hs.last_cursor_in_hitbox,
                        )
                    };
                    if visible && !ghost {
                        use windows_sys::Win32::Foundation::POINT;
                        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
                            GetAsyncKeyState, VK_LBUTTON,
                        };
                        use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;
                        let mut pt = POINT { x: 0, y: 0 };
                        if unsafe { GetCursorPos(&mut pt) } != 0 {
                            let local_x = ((pt.x - origin.0) as f64 / scale) as f32;
                            let local_y = ((pt.y - origin.1) as f64 / scale) as f32;
                            let local_pt = Point2::new(local_x, local_y);
                            let lbtn_down =
                                (unsafe { GetAsyncKeyState(VK_LBUTTON as i32) } as u16 & 0x8000)
                                    != 0;
                            if drag_active && !lbtn_down {
                                drop(stopped);
                                if p_tick.send_event(UiEvent::DragFinished).is_err() {
                                    break;
                                }
                                stopped = ticker_stop_bg.0.lock();
                                if *stopped {
                                    break;
                                }
                            }
                            let in_hitbox = if drag_active || (prev_in && lbtn_down) {
                                true
                            } else {
                                layout.contains_local_hit_point(local_pt)
                            };
                            if in_hitbox != prev_in {
                                hit_state_bg.lock().last_cursor_in_hitbox = in_hitbox;
                                drop(stopped);
                                if p_tick.send_event(UiEvent::HitboxChanged(in_hitbox)).is_err() {
                                    break;
                                }
                                stopped = ticker_stop_bg.0.lock();
                                if *stopped {
                                    break;
                                }
                            }
                            let near_win = local_x >= -48.0
                                && local_x <= layout.window_rect.w + 48.0
                                && local_y >= -48.0
                                && local_y <= layout.window_rect.h + 48.0;
                            let poll_ms = if near_win || drag_active { 12 } else { 60 };
                            wait_dur = wait_dur.min(Duration::from_millis(poll_ms));
                        }
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = &hit_state_bg;
                }

                let _ = ticker_stop_bg.1.wait_for(&mut stopped, wait_dur);
                if *stopped {
                    break;
                }
                if last_ui_tick.elapsed() >= Duration::from_millis(250) {
                    last_ui_tick = Instant::now();
                    drop(stopped);
                    if p_tick.send_event(UiEvent::Tick).is_err() {
                        break;
                    }
                    stopped = ticker_stop_bg.0.lock();
                }
            }
        });

    let capsule_id = capsule_window.id();
    let modal_id = modal_window.id();
    let _keep_web_context = web_context;

    let mut capsule_window = Some(capsule_window);
    let mut modal_window = Some(modal_window);
    let mut capsule_webview = Some(capsule_webview);
    let mut modal_webview = Some(modal_webview);

    let _exit_code = event_loop.run_return(|event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        let sync_capsule = |st_arc: &Arc<Mutex<WifeUiState>>,
                            wv: &Option<wry::WebView>,
                            layout: &CapsuleWindowLayout,
                            dark: bool| {
            let Some(wv) = wv.as_ref() else {
                return;
            };
            let mut snap = {
                let mut st = st_arc.lock();
                let s = build_capsule_snapshot(&st, dark);
                st.spotlight.focus_input_next_frame = false;
                s
            };
            snap["layout"] = capsule_layout_to_json(layout);
            push_json_to_webview(wv, &snap);
        };
        let sync_modal =
            |st_arc: &Arc<Mutex<WifeUiState>>, wv: &Option<wry::WebView>, dark: bool| {
                let Some(wv) = wv.as_ref() else {
                    return;
                };
                let snap = build_modal_snapshot(&st_arc.lock(), dark);
                push_json_to_webview(wv, &snap);
            };
        let sync_tray = |st_arc: &Arc<Mutex<WifeUiState>>| {
            let tray_m = st_arc.lock().tray_menu_model();
            tray.update_model(tray_m);
        };
        let sync_click_through = |st_arc: &Arc<Mutex<WifeUiState>>,
                                  win: &Option<Window>,
                                  ctrl: &CapsuleWindowController,
                                  applied: &mut CapsuleClickThroughMode,
                                  force_interactive: bool| {
            let Some(win) = win.as_ref() else {
                return;
            };
            ctrl.sync_hit_state(st_arc, win);
            let ghost = st_arc.lock().spotlight.effective_click_through();
            let want = resolve_click_through_mode(ClickThroughInputs {
                ghost,
                cursor_in_hitbox: ctrl.cursor_in_hitbox || ctrl.drag_active,
                force_interactive,
            });
            if force_interactive || want != *applied {
                apply_capsule_click_through_mode(win, want);
                *applied = want;
            }
        };

        match event {
            Event::WindowEvent {
                window_id,
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if window_id == modal_id {
                    state.lock().close_modal();
                    if let Some(ref w) = modal_window {
                        w.set_visible(false);
                    }
                } else if window_id == capsule_id {
                    if let Some(ref w) = capsule_window {
                        w.set_visible(false);
                    }
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::Focused(focused),
                ..
            } => {
                if window_id == capsule_id {
                    if focused {
                        capsule_was_focused = true;
                    } else if capsule_was_focused {
                        capsule_was_focused = false;
                        let had_ctx = cap_ctrl.req.ctx_menu_size.take().is_some();
                        let closed_overlay = {
                            let mut st = state.lock();
                            let was_recap = st.spotlight.recap_open;
                            st.spotlight.on_window_blur();
                            let closed_typing =
                                if st.spotlight.typing_open && !st.spotlight.reposition_mode {
                                    st.spotlight.close_typing();
                                    true
                                } else {
                                    false
                                };
                            closed_typing || was_recap
                        };
                        if had_ctx {
                            if let Some(ref cw) = capsule_window {
                                cap_ctrl.recompute_and_apply(&state, cw, &capsule_webview, None);
                            }
                        }
                        if closed_overlay || had_ctx {
                            sync_click_through(
                                &state,
                                &capsule_window,
                                &cap_ctrl,
                                &mut applied_ct_mode,
                                false,
                            );
                            sync_tray(&state);
                            let dark = current_dark_mode(&state.lock());
                            sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                        }
                    }
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::ScaleFactorChanged { scale_factor, .. },
                ..
            } => {
                if window_id == capsule_id {
                    let next_scale = scale_factor.max(0.5) as f32;
                    let old_scale = cap_ctrl.scale;
                    cap_ctrl.scale = next_scale;
                    if let Some(ref cw) = capsule_window {
                        cap_ctrl.recompute_and_apply(
                            &state,
                            cw,
                            &capsule_webview,
                            Some((old_scale, next_scale)),
                        );
                    }
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::Resized(_),
                ..
            } => {
                if window_id == capsule_id {
                    if let Some(ref cw) = capsule_window {
                        cap_ctrl.sync_hit_state(&state, cw);
                    }
                }
            }
            Event::WindowEvent {
                window_id,
                event: WindowEvent::Moved(phys_pos),
                ..
            } => {
                if window_id == capsule_id && phys_pos.x > -10_000 && phys_pos.y > -10_000 {
                    if let Some(ref cw) = capsule_window {
                        cap_ctrl.on_window_moved(&state, cw, phys_pos.x, phys_pos.y);
                    }
                }
            }
            Event::UserEvent(ui_ev) => match ui_ev {
                UiEvent::HitboxChanged(in_hitbox) => {
                    cap_ctrl.cursor_in_hitbox = in_hitbox;
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        false,
                    );
                }
                UiEvent::DragFinished => {
                    if let Some(ref cw) = capsule_window {
                        cap_ctrl.on_drag_finished(&state, cw, &capsule_webview);
                    }
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        false,
                    );
                }
                UiEvent::SyncAll => {
                    let dark = current_dark_mode(&state.lock());
                    if dark != applied_dark {
                        applied_dark = dark;
                        if let Some(ref mw) = modal_window {
                            apply_native_theme_icons(mw, &tray, &project_root, dark);
                        }
                    }
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        false,
                    );
                    let (modal_open, recap_open) = {
                        let st = state.lock();
                        (st.is_modal_open(), st.spotlight.recap_open)
                    };
                    if recap_open {
                        if let Some(ref cw) = capsule_window {
                            cw.set_visible(true);
                        }
                    }
                    sync_tray(&state);
                    sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                    if modal_open {
                        sync_modal(&state, &modal_webview, dark);
                    }
                }
                UiEvent::OpenTyping => {
                    let typing_open = state.lock().spotlight.typing_open;
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        typing_open,
                    );
                    sync_tray(&state);
                    if typing_open {
                        if let Some(ref cw) = capsule_window {
                            cw.set_visible(true);
                            focus_native_window(cw);
                        }
                        if let Some(ref cwv) = capsule_webview {
                            let _ = cwv.focus();
                        }
                    }
                    let dark = current_dark_mode(&state.lock());
                    sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                }
                UiEvent::ToggleCapsule => {
                    let (visible, click_through) = {
                        let st = state.lock();
                        (st.spotlight.visible, st.spotlight.effective_click_through())
                    };
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        visible && !click_through,
                    );
                    sync_tray(&state);
                    if let Some(ref cw) = capsule_window {
                        cw.set_visible(visible);
                        if visible && !click_through {
                            focus_native_window(cw);
                        }
                    }
                    if visible {
                        if !click_through {
                            if let Some(ref cwv) = capsule_webview {
                                let _ = cwv.focus();
                            }
                        }
                        let dark = current_dark_mode(&state.lock());
                        sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                    }
                }
                UiEvent::ToggleRecap => {
                    let recap_open = state.lock().spotlight.recap_open;
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        recap_open,
                    );
                    sync_tray(&state);
                    if recap_open {
                        if let Some(ref cw) = capsule_window {
                            cw.set_visible(true);
                            focus_native_window(cw);
                        }
                        if let Some(ref cwv) = capsule_webview {
                            let _ = cwv.focus();
                        }
                    }
                    let dark = current_dark_mode(&state.lock());
                    sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                }
                UiEvent::Tray(cmd) => {
                    if cmd == TrayCommand::Quit {
                        // 1. Immediately arm quit flag/watchdog BEFORE any teardown.
                        let on_quit = state.lock().callbacks.on_quit.clone();
                        if let Some(cb) = on_quit {
                            cb();
                        }
                        // 2. Close modal state and cancel voice preview/commit work.
                        {
                            let mut st = state.lock();
                            st.close_modal();
                            st.voice_work.stop();
                        }
                        // 3. Hide and drop both WebView2 controllers before native HWNDs on the STA UI thread.
                        if let Some(ref mw) = modal_window {
                            mw.set_visible(false);
                        }
                        if let Some(ref cw) = capsule_window {
                            cw.set_visible(false);
                        }
                        drop(modal_webview.take());
                        drop(capsule_webview.take());
                        drop(modal_window.take());
                        drop(capsule_window.take());
                        // 4. Stop ticker, hotkeys, and tray icon without deadlocking UI thread.
                        {
                            *ticker_stop.0.lock() = true;
                            ticker_stop.1.notify_all();
                        }
                        if let Some(hm) = hotkeys.take() {
                            hm.stop();
                        }
                        tray.stop();
                        // 5. Exit tao event loop immediately without waiting for starved WM_PAINT.
                        *control_flow = ControlFlow::Exit;
                        #[cfg(windows)]
                        unsafe {
                            windows_sys::Win32::UI::WindowsAndMessaging::PostQuitMessage(0);
                        }
                        return;
                    }
                    let bring_modal = {
                        let mut st = state.lock();
                        let backend: Option<&dyn AutoStartBackend> = Some(&Win32RunRegistry);
                        st.handle_tray_command(cmd.clone(), backend)
                    };
                    drain_and_dispatch_host_actions(&state);
                    let (dark, now_typing, now_recap, now_reposition) = {
                        let st = state.lock();
                        (
                            current_dark_mode(&st),
                            st.spotlight.typing_open,
                            st.spotlight.recap_open,
                            st.spotlight.reposition_mode,
                        )
                    };
                    let want_focus_capsule = (matches!(cmd, TrayCommand::ChatWithHer) && now_typing)
                        || (matches!(cmd, TrayCommand::ToggleRecap) && now_recap)
                        || (matches!(cmd, TrayCommand::ToggleRepositionMode) && now_reposition);
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        want_focus_capsule,
                    );
                    sync_tray(&state);
                    if want_focus_capsule {
                        if let Some(ref cw) = capsule_window {
                            cw.set_visible(true);
                            focus_native_window(cw);
                        }
                        if let Some(ref cwv) = capsule_webview {
                            let _ = cwv.focus();
                        }
                        sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                        if state.lock().is_modal_open() {
                            sync_modal(&state, &modal_webview, dark);
                        }
                    } else if bring_modal {
                        if let Some(ref mw) = modal_window {
                            center_modal_on_monitor(mw, modal_w, modal_h);
                            mw.set_visible(true);
                            focus_native_window(mw);
                        }
                        if let Some(ref mwv) = modal_webview {
                            let _ = mwv.focus();
                        }
                        sync_modal(&state, &modal_webview, dark);
                    } else {
                        sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                        if state.lock().is_modal_open() {
                            sync_modal(&state, &modal_webview, dark);
                        }
                    }
                }
                UiEvent::Ipc { raw } => {
                    let resize_meta = parse_capsule_resize_meta(&raw);
                    let parsed: Result<UiCommand, _> = serde_json::from_str(&raw);
                    match parsed {
                        Ok(cmd) => {
                            let is_capsule_ready =
                                matches!(&cmd, UiCommand::Ready { view } if view == "capsule");
                            let is_appearance_change =
                                matches!(&cmd, UiCommand::SetGlassAppearance { .. });
                            let fx = handle_ui_command(&state, cmd, true);
                            if fx.drag_capsule {
                                cap_ctrl.drag_active = true;
                                cap_ctrl.cursor_in_hitbox = true;
                                if let Some(ref cw) = capsule_window {
                                    sync_click_through(
                                        &state,
                                        &capsule_window,
                                        &cap_ctrl,
                                        &mut applied_ct_mode,
                                        true,
                                    );
                                    let _ = cw.drag_window();
                                }
                            }
                            if fx.drag_modal {
                                if let Some(ref mw) = modal_window {
                                    let _ = mw.drag_window();
                                }
                            }
                            if let Some((w, h)) = fx.resize_capsule {
                                if let Some(ref cw) = capsule_window {
                                    let idle_side = state.lock().spotlight.idle_core_size().w;
                                    cap_ctrl.req = CapsuleLayoutRequest {
                                        idle_core_side: idle_side,
                                        capsule_w: w.max(idle_side),
                                        capsule_h: h.max(idle_side),
                                        expanded: resize_meta
                                            .expanded
                                            .unwrap_or(w > idle_side + 1.0 || h > idle_side + 1.0),
                                        ctx_menu_size: resize_meta.ctx_size,
                                    };
                                    cap_ctrl.recompute_and_apply(&state, cw, &capsule_webview, None);
                                }
                            } else if is_appearance_change || is_capsule_ready {
                                if let Some(ref cw) = capsule_window {
                                    cap_ctrl.recompute_and_apply(&state, cw, &capsule_webview, None);
                                }
                            }
                            if fx.click_through_changed || is_capsule_ready || fx.focus_capsule {
                                sync_click_through(
                                    &state,
                                    &capsule_window,
                                    &cap_ctrl,
                                    &mut applied_ct_mode,
                                    fx.focus_capsule,
                                );
                            }
                            if fx.click_through_changed
                                || is_capsule_ready
                                || fx.sync_capsule
                                || fx.sync_modal
                            {
                                sync_tray(&state);
                            }
                            if fx.focus_capsule {
                                if let Some(ref cw) = capsule_window {
                                    cw.set_visible(true);
                                    focus_native_window(cw);
                                }
                                if let Some(ref cwv) = capsule_webview {
                                    let _ = cwv.focus();
                                }
                            }
                            if fx.open_modal {
                                if let Some(ref mw) = modal_window {
                                    center_modal_on_monitor(mw, modal_w, modal_h);
                                    mw.set_visible(true);
                                    focus_native_window(mw);
                                }
                                if let Some(ref mwv) = modal_webview {
                                    let _ = mwv.focus();
                                }
                            }
                            if fx.close_modal {
                                if let Some(ref mw) = modal_window {
                                    mw.set_visible(false);
                                }
                            }
                            if let Some(clip) = fx.copy_clipboard {
                                copy_text_to_clipboard(&clip);
                            }
                            let dark = current_dark_mode(&state.lock());
                            if fx.theme_changed || dark != applied_dark {
                                applied_dark = dark;
                                if let Some(ref mw) = modal_window {
                                    apply_native_theme_icons(mw, &tray, &project_root, dark);
                                }
                            }
                            if fx.hotkeys_changed {
                                let cur_ver = state.lock().hotkeys_version;
                                if cur_ver != applied_hk_ver {
                                    if let Some(old) = hotkeys.take() {
                                        old.stop();
                                    }
                                    hotkeys = Some(spawn_hotkey_manager(&state, &proxy));
                                    applied_hk_ver = cur_ver;
                                }
                            }
                            if fx.sync_capsule {
                                sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                            }
                            if fx.sync_modal && state.lock().is_modal_open() {
                                sync_modal(&state, &modal_webview, dark);
                            }
                            if let Some(msg) = fx.toast {
                                if !msg.is_empty() && state.lock().is_modal_open() {
                                    if let (Some(ref mwv), Ok(arg)) =
                                        (&modal_webview, serde_json::to_string(&msg))
                                    {
                                        let _ = mwv.evaluate_script(&format!(
                                            "window.__wifeToast && window.__wifeToast({arg});"
                                        ));
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            tracing::warn!("invalid WebView IPC payload: {e}");
                        }
                    }
                }
                UiEvent::Tick => {
                    let mut need_cap_sync = false;
                    let mut need_mod_sync = false;

                    // 1. OS Light/Dark dynamic sync
                    let dark = current_dark_mode(&state.lock());
                    if dark != applied_dark {
                        applied_dark = dark;
                        if let Some(ref mw) = modal_window {
                            apply_native_theme_icons(mw, &tray, &project_root, dark);
                        }
                        need_cap_sync = true;
                        need_mod_sync = true;
                    }

                    // 2. Subtitle hold, light-recap inactivity, and typing state tick
                    {
                        let mut st = state.lock();
                        let was_exp = st.spotlight.is_expanded(
                            st.policy.reply_subtitles,
                            st.policy.voice_subtitles,
                        );
                        let was_typing = st.spotlight.typing_open;
                        let was_recap = st.spotlight.recap_open;
                        let _ = st.spotlight.tick(Instant::now());
                        let now_exp = st.spotlight.is_expanded(
                            st.policy.reply_subtitles,
                            st.policy.voice_subtitles,
                        );
                        if was_exp != now_exp
                            || was_typing != st.spotlight.typing_open
                            || was_recap != st.spotlight.recap_open
                        {
                            need_cap_sync = true;
                        }

                        // 3. Mobile service polling while perception tab is open
                        let in_perception = matches!(
                            &st.modal_mode,
                            crate::state::ModalMode::Settings { tab } if tab == "perception"
                        );
                        let mob_enabled = st.config.get_bool("mobile_enabled", true);
                        if st.mobile.tick(mob_enabled, in_perception) {
                            need_mod_sync = true;
                        }

                        // 4. Periodic DB refresh when dirty
                        let elapsed = last_db_sync.elapsed();
                        if elapsed >= Duration::from_secs(2) {
                            let dirty = st.take_db_dirty();
                            if dirty || elapsed >= Duration::from_secs(15) {
                                st.refresh_requirements();
                                st.refresh_memories_and_dialogue();
                                st.refresh_mind_inspector();
                                st.sync_cold_start_state();
                                last_db_sync = Instant::now();
                                if st.is_modal_open() {
                                    need_mod_sync = true;
                                }
                            }
                        }

                        // 5. Handle Her PC preview request from runtime tool
                        if let Some((until, tx)) = st.preview_request.take() {
                            if Instant::now() <= until {
                                st.open_her_pc();
                                let _ = tx.send(true);
                                need_mod_sync = true;
                            } else {
                                let _ = tx.send(false);
                            }
                        }
                    }

                    let modal_open = state.lock().is_modal_open();
                    // Re-clamp stationary dock anchor if active monitor topology or taskbar work areas changed
                    // (e.g. fullscreen game exit, monitor disconnect, display resolution change).
                    if let Some(ref cw) = capsule_window {
                        let cur_areas = available_monitor_work_areas(cw);
                        if !cur_areas.is_empty() && cur_areas != cap_ctrl.monitor_areas {
                            cap_ctrl.recompute_and_apply(&state, cw, &capsule_webview, None);
                        }
                    }
                    sync_click_through(
                        &state,
                        &capsule_window,
                        &cap_ctrl,
                        &mut applied_ct_mode,
                        false,
                    );
                    if let Some(ref mw) = modal_window {
                        if modal_open && !mw.is_visible() {
                            center_modal_on_monitor(mw, modal_w, modal_h);
                            mw.set_visible(true);
                            need_mod_sync = true;
                        }
                    }

                    if need_cap_sync {
                        sync_tray(&state);
                        sync_capsule(&state, &capsule_webview, &cap_ctrl.layout, dark);
                    }
                    if need_mod_sync && modal_open {
                        sync_modal(&state, &modal_webview, dark);
                    }
                }
            },
            _ => {}
        }
    });

    // Ensure WebView2 controllers and windows are dropped cleanly before web_context drops.
    drop(modal_webview.take());
    drop(capsule_webview.take());
    drop(modal_window.take());
    drop(capsule_window.take());
    {
        *ticker_stop.0.lock() = true;
        ticker_stop.1.notify_all();
    }
    if let Some(hm) = hotkeys.take() {
        hm.stop();
    }
    tray.stop();
    if let Ok(handle) = ticker_thread {
        let _ = handle.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::UiCallbacks;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wife_core::bus::Bus;

    fn fx(key: &str) -> &'static str {
        static FX: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
        let val = FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/window.json"))
                .expect("valid window fixture json")
        });
        val[key].as_str().expect(key)
    }

    #[test]
    fn embedded_webview_html_bundles_are_pure_ascii_and_non_empty() {
        let cap = String::from_utf8(assemble_capsule_html()).expect("utf8 capsule html");
        let modal = String::from_utf8(assemble_modal_html()).expect("utf8 modal html");
        assert!(cap.contains("nebulaCanvas"));
        assert!(cap.contains("ghostCapsule"));
        assert!(cap.contains("ellipse 48% 51% at 50% 47%"));
        assert!(cap.contains("transparent 97%"));
        assert!(cap.contains("powerPreference: \"low-power\""));
        assert!(cap.contains("lang=\"ja\""));
        assert!(cap.contains("Yu Gothic UI"));
        assert!(cap.contains("word-break: auto-phrase"));
        let nebula_block = CAPSULE_HTML_TPL
            .split(".nebula-canvas {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("nebula-canvas css block");
        assert!(
            !nebula_block.contains("filter:"),
            "CSS blur filter on .nebula-canvas must be removed"
        );
        let avatar_img_block = CAPSULE_HTML_TPL
            .split(".avatar-core-media img {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("avatar-core-media img css block");
        assert!(
            !avatar_img_block.contains("mask-image"),
            "double portrait mask on .avatar-core-media img must be removed"
        );
        assert!(!cap.contains("avatar-core-aura"), "CSS aura element/keyframes must be removed");
        assert!(!cap.contains("repoRing"), "pulsing reposition ring must be removed");
        assert!(
            !cap.contains("radial-gradient(circle, rgba(0, 0, 0, 1) 24%"),
            "legacy farthest-corner square-cutoff mask must be completely removed"
        );
        assert!(
            !modal.contains("radial-gradient(circle, rgba(0,0,0,1) 24%"),
            "legacy farthest-corner square-cutoff mask in modal walkthrough must be removed"
        );
        assert!(!cap.contains("avatar-ring"), "hard circular ring must be removed");
        assert!(!cap.contains("avatarGearBtn"), "duplicate capsule hover gear button must be removed");
        assert!(!cap.contains("avatar-hover-gear"), "hover gear css must be removed");
        assert!(!cap.contains("btnOpenSettingsMini"), "duplicate capsule mini settings button must be removed");
        assert!(!cap.contains("btnToggleThought"), "duplicate capsule thought toggle button must be removed");
        assert!(!cap.contains("upload-photo"), "misplaced capsule photo picker menu item must be removed");
        assert!(!cap.contains("ctxPhotoLbl"), "capsule photo label must be removed");
        assert!(!cap.contains("spotlight.waiting_type"), "redundant typing state tag must be removed");
        assert!(!cap.contains("modal.ctx_type"), "one-way typing label key must be removed");
        assert!(cap.contains("spotlight.open_typing") && cap.contains("spotlight.close_typing"));
        assert!(cap.contains("spotlight.open_recap") && cap.contains("spotlight.close_recap"));
        assert!(cap.contains("__wifePush"));
        assert!(modal.contains("settingsShell"));
        assert!(modal.contains("tgMouseInvisible"));
        assert!(modal.contains("btnToggleReposition"));
        assert!(modal.contains("hkRecap"));
        assert!(!modal.contains("btnSaveSettings"), "redundant header save button must be removed");
        assert!(!modal.contains("btnReopenChar"), "duplicate new character button in Resources must be removed");
        assert!(!modal.contains("data-picktheme"), "duplicate theme click handler on icon preview must be removed");
        assert!(!modal.contains("wPrevPick"), "duplicate avatar upload click target on preview card must be removed");
        assert!(!modal.contains("__wifeTriggerPhotoPicker"), "dead capsule photo picker bridge must be removed");
        assert!(modal.contains("cropCanvas"));
        assert!(cap.is_ascii(), "capsule html bundle must be pure ASCII");
        assert!(modal.is_ascii(), "modal html bundle must be pure ASCII");
    }

    #[test]
    fn dxgi_adapter_luid_formatting_and_igpu_selection() {
        let igpu = GpuAdapterLuid {
            high_part: 0,
            low_part: 72414,
        };
        let dgpu = GpuAdapterLuid {
            high_part: 0,
            low_part: 81920,
        };
        let neg = GpuAdapterLuid {
            high_part: -1,
            low_part: 4294967295,
        };
        assert_eq!(format_adapter_luid_arg(igpu), "--use-adapter-luid=0,72414");
        assert_eq!(
            format_adapter_luid_arg(neg),
            "--use-adapter-luid=-1,4294967295"
        );

        let args = build_webview2_browser_args(Some(igpu)).expect("dual gpu args");
        assert!(args.contains(WRY_DEFAULT_BROWSER_ARGS));
        assert!(args.contains("--use-adapter-luid=0,72414"));
        assert_eq!(build_webview2_browser_args(None), None);

        let warp = DxgiAdapterCandidate {
            luid: GpuAdapterLuid {
                high_part: 0,
                low_part: 99999,
            },
            flags: DXGI_ADAPTER_FLAG_SOFTWARE,
            dedicated_video_memory: 0,
            description: "Microsoft Basic Render Driver".into(),
        };
        let hw_igpu = DxgiAdapterCandidate {
            luid: igpu,
            flags: 0,
            dedicated_video_memory: 512 * 1024 * 1024,
            description: "Integrated GPU".into(),
        };
        let hw_dgpu = DxgiAdapterCandidate {
            luid: dgpu,
            flags: 0,
            dedicated_video_memory: 16 * 1024 * 1024 * 1024,
            description: "Discrete GPU".into(),
        };
        let zero_hw = DxgiAdapterCandidate {
            luid: GpuAdapterLuid {
                high_part: 0,
                low_part: 0,
            },
            flags: 0,
            dedicated_video_memory: 0,
            description: "Zero LUID".into(),
        };

        // Dual-GPU machine with WARP adapter: skips WARP & zero LUID, verifies distinct dGPU, picks iGPU.
        assert_eq!(
            select_hardware_igpu_luid(
                &[warp.clone(), zero_hw.clone(), hw_igpu.clone(), hw_dgpu.clone()],
                &[warp.clone(), hw_dgpu.clone(), hw_igpu.clone()],
            ),
            Some(igpu)
        );

        // Single-GPU machine: min_power == high_perf -> omits flag cleanly.
        assert_eq!(
            select_hardware_igpu_luid(&[hw_dgpu.clone(), warp.clone()], &[hw_dgpu.clone(), warp.clone()]),
            None
        );

        // Software-only or empty lists -> None.
        assert_eq!(select_hardware_igpu_luid(&[warp.clone()], &[warp]), None);
        assert_eq!(select_hardware_igpu_luid(&[], &[]), None);
    }

    #[cfg(windows)]
    #[test]
    fn live_dxgi_probe_returns_valid_non_zero_luid_or_none() {
        if let Some(luid) = detect_hardware_igpu_luid() {
            assert!(!luid.is_zero(), "detected iGPU LUID must be non-zero");
            let arg = format_adapter_luid_arg(luid);
            assert!(arg.starts_with("--use-adapter-luid="));
        }
    }

    #[test]
    fn recap_hotkey_binding_resolves_default_custom_disabled_and_toggles_recap() {
        let workspace = wife_core::TestWorkspace::new("recap_hotkey");
        let root = workspace.path();
        let bus = Bus::new();
        let st = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus, None)
                .unwrap(),
        ));
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_c = Arc::clone(&wakes);
        let notify: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            wakes_c.fetch_add(1, Ordering::SeqCst);
        });

        // Default None -> alt+r, toggles recap_open and wakes SyncAll
        let (key, cb) = build_recap_hotkey_binding(&st, Some(Arc::clone(&notify)))
            .expect("default recap binding");
        assert_eq!(key, DEFAULT_HOTKEY_TOGGLE_RECAP);
        assert!(!st.lock().spotlight.recap_open);
        cb();
        assert!(st.lock().spotlight.recap_open);
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        cb();
        assert!(!st.lock().spotlight.recap_open);
        assert_eq!(wakes.load(Ordering::SeqCst), 2);

        // Custom hotkey config
        st.lock()
            .config
            .values
            .insert("hotkey_toggle_recap".into(), json!("ctrl+alt+h"));
        let (custom_key, _) =
            build_recap_hotkey_binding(&st, Some(Arc::clone(&notify))).expect("custom binding");
        assert_eq!(custom_key, "ctrl+alt+h");

        // Explicitly disabled with empty string
        st.lock()
            .config
            .values
            .insert("hotkey_toggle_recap".into(), json!(""));
        assert!(build_recap_hotkey_binding(&st, Some(notify)).is_none());
    }

    #[test]
    fn monitor_containing_point_picks_target_monitor_without_stale_pullback() {
        let primary = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
        let right = Rect2::new(1920.0, 0.0, 2560.0, 1400.0);
        let left = Rect2::new(-1920.0, 40.0, 1920.0, 1040.0);

        // Point snapped onto primary after right monitor disconnected must select primary
        assert_eq!(
            monitor_containing_point(Point2::new(1850.0, 500.0), &[primary]),
            Some(primary)
        );
        // Point on right monitor selects right monitor cleanly
        assert_eq!(
            monitor_containing_point(Point2::new(2200.0, 400.0), &[primary, right, left]),
            Some(right)
        );
        // Point on negative-coordinate left monitor selects left monitor cleanly
        assert_eq!(
            monitor_containing_point(Point2::new(-300.0, 120.0), &[primary, right, left]),
            Some(left)
        );
        // Empty monitor list returns None
        assert_eq!(monitor_containing_point(Point2::new(100.0, 100.0), &[]), None);
    }

    #[cfg(windows)]
    #[test]
    fn capsule_ex_style_preserves_layered_and_toggles_only_transparent_and_noactivate() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
        };
        let base = WS_EX_TOPMOST as isize;
        let on = compute_capsule_ex_style(base, true);
        assert_ne!(on & (WS_EX_LAYERED as isize), 0);
        assert_ne!(on & (WS_EX_TRANSPARENT as isize), 0);
        assert_ne!(on & (WS_EX_NOACTIVATE as isize), 0);
        assert_ne!(on & (WS_EX_TOPMOST as isize), 0);

        let off = compute_capsule_ex_style(on, false);
        assert_ne!(
            off & (WS_EX_LAYERED as isize),
            0,
            "WS_EX_LAYERED must remain set when disabling click-through"
        );
        assert_eq!(off & (WS_EX_TRANSPARENT as isize), 0);
        assert_eq!(off & (WS_EX_NOACTIVATE as isize), 0);
        assert_ne!(off & (WS_EX_TOPMOST as isize), 0);

        let back_on = compute_capsule_ex_style(off, true);
        assert_eq!(back_on, on);
    }

    #[test]
    fn test_thought_payload_top_level_and_nested_via_bus() {
        assert_eq!(
            extract_inner_thought(&json!({"inner_thought": fx("thought_top")})),
            Some(fx("thought_top"))
        );
        assert_eq!(
            extract_inner_thought(
                &json!({"turn_id": 1, "thought": {"inner_thought": fx("thought_nested_obj")}})
            ),
            Some(fx("thought_nested_obj"))
        );
        assert_eq!(
            extract_inner_thought(&json!({"turn_id": 2, "thought": fx("thought_nested_str")})),
            Some(fx("thought_nested_str"))
        );
        assert_eq!(extract_inner_thought(&json!({"thought": {}})), None);

        let workspace = wife_core::TestWorkspace::new("thought");
        let root = workspace.path();
        let bus = Bus::new();
        let st = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        attach_bus_listeners(&st);

        bus.emit(Topic::Thought, json!({"inner_thought": fx("thought_coding")}));
        assert_eq!(st.lock().spotlight.her_inner_thought, fx("thought_coding"));

        bus.emit(
            Topic::Thought,
            json!({"turn_id": 7, "thought": {"inner_thought": fx("thought_water")}}),
        );
        assert_eq!(st.lock().spotlight.her_inner_thought, fx("thought_water"));

        bus.emit(Topic::Thought, json!({"turn_id": 8, "thought": fx("thought_plain")}));
        assert_eq!(st.lock().spotlight.her_inner_thought, fx("thought_plain"));
        let old = Arc::downgrade(&st);
        drop(st);
        assert!(old.upgrade().is_none());
        bus.emit(Topic::Thought, json!({"turn_id": 9}));
    }

    #[test]
    fn live_thought_follows_its_turn_even_when_subtitles_are_hidden() {
        let ws = wife_core::TestWorkspace::new("live_thought");
        let root = ws.path();
        let bus = Bus::new();
        let view = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        attach_bus_listeners(&view);
        let prior = json!({"inner_thought":"H1","interpretation":"I1","next_thought_seed":"N1"});
        view.lock()
            .db
            .add_thought(&wife_mind::db::NewThought {
                trigger: "user",
                event_id: None,
                speak: true,
                strategy: "reply",
                reply: "R1",
                thought: &prior,
                at: None,
            })
            .unwrap();
        bus.emit(Topic::Thought, json!({"turn_id":1, "thought":prior}));
        bus.emit(
            Topic::Reply,
            json!({"turn_id":1,"text":"R1","final":true,"voiced":false}),
        );
        assert_eq!(view.lock().latest_human_thought_summary().as_deref(), Some("H1"));

        bus.emit(
            Topic::Reply,
            json!({"turn_id":2,"text":"R2","final":true,"voiced":false}),
        );
        bus.emit(Topic::Thought, json!({"turn_id":1,"inner_thought":"LATE"}));
        {
            let mut st = view.lock();
            st.refresh_mind_inspector();
            assert_eq!(st.recent_thoughts[0].inner_thought, "H1");
            assert_eq!(st.latest_human_thought_summary(), None);
            assert_eq!(st.spotlight.her_reply, "R2");
            assert!(st.spotlight.her_interpretation.is_empty());
            assert!(st.spotlight.her_next_seed.is_empty());
        }

        bus.emit(Topic::Thought, json!({"turn_id":2,"inner_thought":"H2"}));
        bus.emit(
            Topic::Reply,
            json!({"turn_id":2,"text":"R2b","follow_beat":true}),
        );
        assert_eq!(view.lock().latest_human_thought_summary().as_deref(), Some("H2"));
        bus.emit(Topic::Thought, json!({"turn_id":3,"inner_thought":""}));
        assert_eq!(view.lock().latest_human_thought_summary(), None);
        bus.emit(Topic::Thought, json!({"turn_id":3,"inner_thought":"H3"}));
        bus.emit(
            Topic::Reply,
            json!({"turn_id":4,"text":"R4","show_subtitle":false}),
        );
        bus.emit(Topic::Thought, json!({"turn_id":3,"inner_thought":"LATE"}));
        assert_eq!(view.lock().latest_human_thought_summary(), None);
    }

    #[test]
    fn external_display_suppresses_captions_and_transcripts_until_release() {
        let ws = wife_core::TestWorkspace::new("external_display");
        let root = ws.path();
        let bus = Bus::new();
        let view = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        attach_bus_listeners(&view);
        for hidden in [false, true, false] {
            bus.emit(
                Topic::Presentation,
                json!({"hide_desktop_captions":hidden, "hide_desktop_transcripts":hidden}),
            );
            bus.emit(Topic::Reply, json!({"turn_id":11,"text":"A","voiced":true}));
            bus.emit(
                Topic::VoicePartial,
                json!({"text":"B","show_subtitle":true}),
            );
            let st = view.lock();
            assert_eq!(st.spotlight.her_reply.is_empty(), hidden);
            assert_eq!(st.spotlight.voice_partial.is_empty(), hidden);
        }
    }

    #[test]
    fn only_whole_current_turn_completes_subtitles_and_late_text_expires() {
        let ws = wife_core::TestWorkspace::new("subtitle_order");
        let root = ws.path();
        let bus = Bus::new();
        let view = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        attach_bus_listeners(&view);
        bus.emit(Topic::AiSpeaking, json!({"turn_id":11,"speaking":true}));
        bus.emit(Topic::Reply, json!({"turn_id":11,"text":"A","voiced":true}));
        bus.emit(
            Topic::ReplyAudioDone,
            json!({"turn_id":11,"stream_id":7,"done":true,"source":"wife-mobile"}),
        );
        bus.emit(Topic::ReplyAudioDone, json!({"turn_id":11,"done":false}));
        {
            let mut state = view.lock();
            let s = &mut state.spotlight;
            s.tick(Instant::now() + Duration::from_secs(3));
            assert!(s.visible && s.audio_playing && s.is_speaking);
            assert!(s.subtitle_hold_until.is_none());
        }
        bus.emit(
            Topic::Reply,
            json!({"turn_id":11,"text":"B","follow_beat":true,"voiced":true}),
        );
        bus.emit(
            Topic::Reply,
            json!({"turn_id":11,"text":"A","final":true,"voiced":true}),
        );
        assert_eq!(view.lock().spotlight.her_reply, "B");
        bus.emit(Topic::AiSpeaking, json!({"turn_id":12,"speaking":true}));
        bus.emit(Topic::AiSpeaking, json!({"turn_id":11,"speaking":false}));
        bus.emit(Topic::ReplyAudioDone, json!({"turn_id":11,"done":true}));
        bus.emit(Topic::ReplyCancel, json!({"turn_id":11}));
        assert!(view.lock().spotlight.audio_playing);
        bus.emit(Topic::ReplyAudioDone, json!({"turn_id":12,"done":true}));
        bus.emit(
            Topic::Reply,
            json!({"turn_id":12,"text":"LATE","final":true,"voiced":true}),
        );
        let mut state = view.lock();
        let s = &mut state.spotlight;
        let until = s.subtitle_hold_until.unwrap();
        assert!(s.visible && !s.is_speaking && !s.audio_playing);
        assert_eq!(s.her_reply, "LATE");
        s.tick(until);
        assert!(s.her_reply.is_empty());
        assert!(!s.is_expanded(true, true));
    }

    #[test]
    fn switching_role_clears_live_fields_and_rejects_old_bus_events() {
        let ws = wife_core::TestWorkspace::new("switch_live_ui");
        let root = ws.path();
        let bus = Bus::new();
        let view = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        attach_bus_listeners(&view);
        let old = view.lock().character.id.clone();
        let id = wife_mind::brain::Turn::new("user", "A").id;
        bus.emit(Topic::Thought, json!({"turn_id":id,"inner_thought":"H1"}));
        bus.emit(Topic::Reply, json!({"turn_id":id,"text":"R1","voiced":true}));
        bus.emit(
            Topic::VoicePendingConfirm,
            json!({"character_id":old,"text":"A"}),
        );
        let late = wife_mind::brain::Turn::new("user", "B").id;
        {
            let mut st = view.lock();
            st.spotlight.input_text = "D1".into();
            st.spotlight.last_user_text = "P1".into();
            st.spotlight.set_voice_partial("V1");
            st.spotlight.pinned = true;
            st.new_requirement_input = "Q1".into();
            st.create_and_switch_character("SIMB", "B", fx("lang_zh"), "P2", "S2")
                .unwrap();
            assert_ne!(st.character.id, old);
        }
        bus.emit(Topic::Thought, json!({"turn_id":late,"inner_thought":"OLD"}));
        bus.emit(
            Topic::Reply,
            json!({"turn_id":late,"text":"OLD","voiced":true}),
        );
        bus.emit(
            Topic::VoicePendingConfirm,
            json!({"character_id":old,"text":"OLD"}),
        );
        bus.emit(
            Topic::VoicePartial,
            json!({"character_id":old,"text":"OLD","final":true}),
        );
        let st = view.lock();
        assert!(st.new_requirement_input.is_empty());
        assert!(st.latest_human_thought_summary().is_none());
        let s = &st.spotlight;
        assert!(s.pinned && s.visible);
        assert!(s.pending_voice.is_none() && s.voice_partial.is_empty());
        assert!(s.her_reply.is_empty() && s.input_text.is_empty() && s.last_user_text.is_empty());
        assert!(!s.is_speaking && !s.audio_playing && s.subtitle_hold_until.is_none());
    }

    #[test]
    fn test_three_hotkey_bindings_and_version_bump_on_change() {
        let workspace = wife_core::TestWorkspace::new("hotkeys");
        let root = workspace.path();
        let bus = Bus::new();
        let st = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus, None)
                .unwrap(),
        ));

        let mic_hits = Arc::new(AtomicUsize::new(0));
        let repaint_hits = Arc::new(AtomicUsize::new(0));
        let mic_c = Arc::clone(&mic_hits);
        let rep_c = Arc::clone(&repaint_hits);

        {
            let mut guard = st.lock();
            guard.set_callbacks(UiCallbacks {
                on_policy_changed: Some(Arc::new(move |_| {
                    mic_c.fetch_add(1, Ordering::SeqCst);
                })),
                ..Default::default()
            });
            assert_eq!(guard.hotkeys_version, 0);

            guard.devices.hotkey_toggle_window = "rctrl".into();
            guard.devices.hotkey_toggle_mic = "ctrl+shift+m".into();
            guard.devices.hotkey_push_to_talk = "alt+space".into();
            guard.save_device_settings(None).unwrap();
            assert_eq!(guard.hotkeys_version, 1);

            guard.save_device_settings(None).unwrap();
            assert_eq!(guard.hotkeys_version, 1);

            guard.devices.hotkey_push_to_talk = "ctrl+space".into();
            guard.save_device_settings(None).unwrap();
            assert_eq!(guard.hotkeys_version, 2);
        }

        let bindings = build_hotkey_bindings(
            &st,
            Some(Arc::new(move || {
                rep_c.fetch_add(1, Ordering::SeqCst);
            })),
        );
        assert_eq!(bindings.len(), 3);
        assert_eq!(bindings[0].0, "alt+space");
        assert_eq!(bindings[1].0, "rctrl");
        assert_eq!(bindings[2].0, "ctrl+shift+m");

        assert!(!st.lock().spotlight.typing_open);
        (bindings[0].1)();
        assert!(st.lock().spotlight.visible);
        assert!(st.lock().spotlight.typing_open);
        assert!(st.lock().spotlight.focus_input_next_frame);
        // Second Alt+Space press toggles typing box closed cleanly
        (bindings[0].1)();
        assert!(!st.lock().spotlight.typing_open);
        (bindings[0].1)();
        assert!(st.lock().spotlight.typing_open);
        (bindings[1].1)();
        assert!(!st.lock().spotlight.visible);
        (bindings[1].1)();
        assert!(st.lock().spotlight.visible);
        drain_and_dispatch_host_actions(&st);
        let hits = mic_hits.load(Ordering::SeqCst);
        let mic = st.lock().policy.mic_enabled;
        (bindings[2].1)();
        assert_eq!(st.lock().policy.mic_enabled, !mic);
        assert_eq!(mic_hits.load(Ordering::SeqCst), hits + 1);
        assert_eq!(repaint_hits.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn test_zero_native_select_elements_and_all_six_glass_dropdowns_mounted() {
        for (name, src) in [
            ("modal.html", MODAL_HTML_TPL),
            ("modal.js", MODAL_JS),
            ("capsule.html", CAPSULE_HTML_TPL),
            ("capsule.js", CAPSULE_JS),
        ] {
            assert!(
                !src.to_ascii_lowercase().contains("<select"),
                "{name} must contain zero native <select> elements"
            );
        }
        for id in ["selMic", "selOut", "selBrain", "selCloudProv"] {
            assert!(
                MODAL_JS.contains("mountGlassSelect(") && MODAL_JS.contains(&format!("\"{id}\"")),
                "modal.js must mount custom wife-select for {id}"
            );
        }
        assert!(!MODAL_JS.contains("edHerLang"));
        assert!(!MODAL_JS.contains("wLang"));
        assert!(THEME_CSS.contains(".wife-select-menu"));
        assert!(!THEME_CSS.contains(".field-select"));
    }

    #[test]
    fn card_compile_status_bus_notify_reloads_character_and_updates_status() {
        let workspace = wife_core::TestWorkspace::new("win_card_compile_bus");
        let root = workspace.path();
        let bus = Bus::new();
        let st = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        let notifier_hits = Arc::new(AtomicUsize::new(0));
        let hits_c = Arc::clone(&notifier_hits);
        attach_bus_listeners_with_notifier(
            &st,
            Some(Arc::new(move || {
                hits_c.fetch_add(1, Ordering::SeqCst);
            })),
        );

        let created = st
            .lock()
            .create_and_switch_character("Kana", "dear", "ja", "Warm notes", "Quiet vibe")
            .unwrap();
        assert_eq!(st.lock().character.profile["needs_card_compile"], json!(true));

        // Simulate compiling event
        bus.emit(
            Topic::Notify,
            json!({ "kind": "card_compile_status", "character_id": "Kana", "status": "compiling" }),
        );
        assert_eq!(
            st.lock().status_message,
            his().text(UiKey::ProfileCardCompiling).as_str()
        );

        // Write compiled card to disk and emit ready event
        let mut compiled: Value =
            serde_json::from_str(wife_core::embedded_assets::DEFAULT_WIFE_PROFILE_JSON).unwrap();
        compiled["needs_card_compile"] = json!(false);
        compiled["runtime_persona"]["character_name"] = json!("Kana");
        compiled["runtime_persona"]["husband_address"] = json!("dear");
        compiled["user_notes"] = json!({ "personality": "Warm notes", "scenario": "Quiet vibe" });
        wife_services::characters::save_profile(&created.dir, &compiled).unwrap();

        bus.emit(
            Topic::Notify,
            json!({ "kind": "card_compile_status", "character_id": "Kana", "status": "ready" }),
        );
        {
            let guard = st.lock();
            assert_eq!(guard.character.profile["needs_card_compile"], json!(false));
            assert_eq!(guard.character.profile["scenario"], compiled["scenario"]);
            assert_eq!(
                guard.status_message,
                his().text(UiKey::ProfileCardReady).as_str()
            );
        }

        // Failed event updates status cleanly
        bus.emit(
            Topic::Notify,
            json!({ "kind": "card_compile_status", "character_id": "Kana", "status": "failed" }),
        );
        assert_eq!(
            st.lock().status_message,
            his().text(UiKey::ProfileCardCompileFailed).as_str()
        );
        assert!(notifier_hits.load(Ordering::SeqCst) >= 3);
    }

    #[test]
    fn capsule_resize_meta_and_layout_json_cover_all_quadrants() {
        let meta = parse_capsule_resize_meta(
            r#"{"type":"resize_capsule","width":70,"height":70,"expanded":false,"ctx_open":true,"ctx_w":230,"ctx_h":208}"#,
        );
        assert_eq!(meta.expanded, Some(false));
        assert!(meta.ctx_open);
        assert_eq!(meta.ctx_size, Some(Size2::new(230.0, 208.0)));

        let closed = parse_capsule_resize_meta(
            r#"{"type":"resize_capsule","width":380,"height":140,"expanded":true,"ctx_open":false}"#,
        );
        assert_eq!(closed.expanded, Some(true));
        assert!(!closed.ctx_open);
        assert_eq!(closed.ctx_size, None);

        let mon = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
        let br_layout = compute_capsule_layout(
            Point2::new(1846.0, 966.0),
            CapsuleLayoutRequest {
                idle_core_side: 70.0,
                capsule_w: 70.0,
                capsule_h: 70.0,
                expanded: false,
                ctx_menu_size: Some(Size2::new(220.0, 216.0)),
            },
            Some(mon),
        );
        let j = capsule_layout_to_json(&br_layout);
        assert_eq!(j["expand_left"], json!(true));
        assert_eq!(j["expand_up"], json!(true));
        assert_eq!(j["ctx_open"], json!(true));
        assert!(j["core_x"].as_f64().unwrap() > j["ctx_x"].as_f64().unwrap());
    }

    #[cfg(windows)]
    #[test]
    fn click_through_modes_separate_interactive_margin_passthrough_and_ghost() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
        };
        let base = WS_EX_TOPMOST as isize;
        let interactive =
            compute_capsule_ex_style_for_mode(base, CapsuleClickThroughMode::Interactive);
        assert_ne!(interactive & (WS_EX_LAYERED as isize), 0);
        assert_eq!(interactive & (WS_EX_TRANSPARENT as isize), 0);
        assert_eq!(interactive & (WS_EX_NOACTIVATE as isize), 0);

        let margin =
            compute_capsule_ex_style_for_mode(base, CapsuleClickThroughMode::MarginPassthrough);
        assert_ne!(margin & (WS_EX_LAYERED as isize), 0);
        assert_ne!(margin & (WS_EX_TRANSPARENT as isize), 0);
        assert_eq!(
            margin & (WS_EX_NOACTIVATE as isize),
            0,
            "margin passthrough must not toggle WS_EX_NOACTIVATE while typing/interacting"
        );

        let ghost = compute_capsule_ex_style_for_mode(base, CapsuleClickThroughMode::Ghost);
        assert_ne!(ghost & (WS_EX_LAYERED as isize), 0);
        assert_ne!(ghost & (WS_EX_TRANSPARENT as isize), 0);
        assert_ne!(ghost & (WS_EX_NOACTIVATE as isize), 0);

        assert_eq!(
            resolve_click_through_mode(ClickThroughInputs {
                ghost: true,
                cursor_in_hitbox: true,
                force_interactive: true,
            }),
            CapsuleClickThroughMode::Ghost
        );
        assert_eq!(
            resolve_click_through_mode(ClickThroughInputs {
                ghost: false,
                cursor_in_hitbox: false,
                force_interactive: false,
            }),
            CapsuleClickThroughMode::MarginPassthrough
        );
        assert_eq!(
            resolve_click_through_mode(ClickThroughInputs {
                ghost: false,
                cursor_in_hitbox: true,
                force_interactive: false,
            }),
            CapsuleClickThroughMode::Interactive
        );
        assert_eq!(
            resolve_click_through_mode(ClickThroughInputs {
                ghost: false,
                cursor_in_hitbox: false,
                force_interactive: true,
            }),
            CapsuleClickThroughMode::Interactive
        );
    }

    #[test]
    fn capsule_html_pointer_events_layering_keeps_background_passthrough_and_core_compact() {
        let cap = String::from_utf8(assemble_capsule_html()).expect("utf8 capsule html");
        let root_block = CAPSULE_HTML_TPL
            .split("html, body {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("html, body css block");
        assert!(
            root_block.contains("pointer-events: none"),
            "root html/body must keep pointer-events: none"
        );
        assert!(cap.contains(".ghost-anchor {"));
        assert!(cap.contains(".ghost-capsule.expand-left .ghost-inner"));
        assert!(cap.contains(".ghost-capsule.expand-up .ghost-inner"));
        assert!(cap.contains(".ctx-menu.ctx-left.open::before"));
        assert!(cap.contains("window.__wifeLayout"));
        let ghost_capsule_block = CAPSULE_HTML_TPL
            .split(".ghost-capsule {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("ghost-capsule css block");
        assert!(
            ghost_capsule_block.contains("pointer-events: none"),
            "outer .ghost-capsule wrapper must not intercept stray hits"
        );
        let avatar_wrap_block = CAPSULE_HTML_TPL
            .split(".avatar-wrap {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("avatar-wrap css block");
        assert!(
            avatar_wrap_block.contains("pointer-events: auto")
                && avatar_wrap_block.contains("border-radius: 50%"),
            "compact circular .avatar-wrap must be the core hit target"
        );
        let ghost_inner_block = CAPSULE_HTML_TPL
            .split(".ghost-inner {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("ghost-inner css block");
        assert!(
            ghost_inner_block.contains("height: 100%;")
                && !ghost_inner_block.contains("min-height: 100%"),
            ".ghost-inner must lock height: 100% so expand-up never shifts .avatar-wrap downward"
        );
        let ghost_body_block = CAPSULE_HTML_TPL
            .split(".ghost-body {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("ghost-body css block");
        assert!(
            ghost_body_block.contains("max-height: 100%")
                && ghost_body_block.contains("overflow-y: auto"),
            ".ghost-body must constrain height and scroll internally under expand-up"
        );
        assert!(
            cap.contains("expandedNeedsShrink")
                && cap.contains("recap-drawer open"),
            "capsule.js must measure real recap DOM and shrink expanded bounds when content shrinks"
        );
        assert!(
            !cap.contains("recapCount * 32"),
            "hardcoded recap height heuristic must be removed"
        );
    }

    #[test]
    fn idle_avatar_size_roundtrip_shrinks_request_without_stale_window_bloat() {
        let mon = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
        let dock = Point2::new(1846.0, 966.0);
        let mut req = CapsuleLayoutRequest {
            idle_core_side: 70.0,
            capsule_w: 70.0,
            capsule_h: 70.0,
            expanded: false,
            ctx_menu_size: None,
        };
        let initial = compute_capsule_layout(dock, req, Some(mon));

        // Grow idle avatar_size 56 -> 84 (idle side 70 -> 98)
        sync_request_for_idle_side(&mut req, 98.0);
        assert_eq!((req.idle_core_side, req.capsule_w, req.capsule_h), (98.0, 98.0, 98.0));
        let grown = compute_capsule_layout(dock, req, Some(mon));
        assert!(grown.window_rect.w > initial.window_rect.w);

        // Shrink idle avatar_size back 84 -> 56 (idle side 98 -> 70) -> must shrink back cleanly!
        sync_request_for_idle_side(&mut req, 70.0);
        assert_eq!((req.idle_core_side, req.capsule_w, req.capsule_h), (70.0, 70.0, 70.0));
        let restored = compute_capsule_layout(dock, req, Some(mon));
        assert_eq!(restored.window_rect, initial.window_rect);

        // Mid-collapse envelope (expanded=false, capsule_w=380 > prev_idle=70) must not clip early
        let mut collapsing = CapsuleLayoutRequest {
            idle_core_side: 70.0,
            capsule_w: 380.0,
            capsule_h: 160.0,
            expanded: false,
            ctx_menu_size: None,
        };
        sync_request_for_idle_side(&mut collapsing, 80.0);
        assert_eq!(collapsing.capsule_w, 380.0);
        assert_eq!(collapsing.capsule_h, 160.0);
    }
}
