//! Event Bus topic listeners, global hotkey bindings, and lock-safe host callback dispatch.

use super::UiEvent;
use crate::hotkeys::{resolve_recap_hotkey, HotkeyCallback, HotkeyManager, DEFAULT_HOTKEY_TOGGLE_RECAP};
use crate::state::WifeUiState;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tao::event_loop::EventLoopProxy;
use wife_core::bus::Topic;
use wife_i18n::{his, UiKey};
use wife_services::her_pc::HerPcActionRecord;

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

pub(super) fn build_recap_hotkey_binding(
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

pub(super) fn spawn_hotkey_manager(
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

pub(super) fn attach_bus_listeners_with_notifier(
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
            crate::spotlight::ReplyDelivery {
                is_final,
                expect_audio,
            },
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
                        st.status_message =
                            his().text(UiKey::ProfileCardCompileFailed).into_string();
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
                    let outcome = if ok {
                        crate::onboarding_modal::DownloadOutcome::Ready
                    } else if paused {
                        crate::onboarding_modal::DownloadOutcome::Paused
                    } else {
                        crate::onboarding_modal::DownloadOutcome::Failed(err.unwrap_or_default())
                    };
                    let mut st = state.lock();
                    st.model_catalog.apply_finished(slot_id, outcome);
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
