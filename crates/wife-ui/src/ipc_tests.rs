use super::*;
use crate::commands::{DesktopProjection, RuntimeCommand};
use std::collections::{BTreeMap, HashSet};
use tokio::sync::{mpsc, watch};
use wife_core::output_bus::OutputBus;
use wife_services::models::gpu_mem::{
    normalize_exe_path, DgpuProcessUsage, LiveGpuProcessSnapshot,
};
use wife_services::models::catalog::BrainShelfItem;

struct IpcHarness {
    state: Arc<Mutex<WifeUiState>>,
    cmd_rx: mpsc::UnboundedReceiver<RuntimeCommand>,
    desktop_tx: watch::Sender<Arc<DesktopProjection>>,
}

fn open_ipc_harness(root: &Path) -> IpcHarness {
    let (state, cmd_rx, desktop_tx) = WifeUiState::open_headless_with_channels(
        root.to_path_buf(),
        root.join("Wife.exe"),
        None,
        OutputBus::new(),
        None,
    )
    .unwrap();
    IpcHarness {
        state: Arc::new(Mutex::new(state)),
        cmd_rx,
        desktop_tx,
    }
}

fn drain_cmds(rx: &mut mpsc::UnboundedReceiver<RuntimeCommand>) -> Vec<RuntimeCommand> {
    let mut out = Vec::new();
    while let Ok(c) = rx.try_recv() {
        out.push(c);
    }
    out
}

#[test]
fn ipc_command_roundtrip_theme_appearance_modal_and_voiceprint() {
    let ws = wife_core::TestWorkspace::new("ipc_roundtrip");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);

    // 1. Empty folder boots straight into FirstLaunch modal (missing models)
    assert_eq!(h.state.lock().modal_mode, ModalMode::FirstLaunch);
    let modal_snap = build_modal_snapshot(&h.state.lock(), true);
    assert_eq!(modal_snap["mode"], "wizard");
    assert_eq!(modal_snap["wizard"]["step"], "models");
    assert_eq!(modal_snap["models"]["has_missing"], true);
    assert_eq!(modal_snap["wizard"]["voiceprint"]["total"], 10);
    assert!(modal_snap["i18n"]["onboarding.title"].is_string());

    // 2. Theme switch updates UI state and emits config patch
    let fx_theme = handle_ui_command(
        &h.state,
        UiCommand::SetThemeMode {
            mode: "light".into(),
        },
        false,
    );
    assert!(fx_theme.theme_changed);
    assert_eq!(h.state.lock().theme_pref, ThemePreference::Light);

    // 3. Appearance sliders & mouse-invisible ghost mode update and emit config patch
    assert!(h.state.lock().spotlight.appearance.mouse_invisible);
    assert!(h.state.lock().spotlight.effective_click_through());
    let fx_ap = handle_ui_command(
        &h.state,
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
        let st = h.state.lock();
        assert!((st.spotlight.appearance.idle_opacity - 0.55).abs() < 0.001);
        assert_eq!(st.spotlight.appearance.glass_blur, 28);
        assert_eq!(st.spotlight.appearance.collapse_delay_secs, 20);
        assert!(st.spotlight.appearance.mouse_invisible);
    }

    // 3b. Reposition mode temporarily unlocks click-through and restores it on lock
    let fx_repo_on = handle_ui_command(
        &h.state,
        UiCommand::SetRepositionMode { active: true },
        false,
    );
    assert!(fx_repo_on.click_through_changed);
    assert!(fx_repo_on.focus_capsule);
    assert!(!h.state.lock().spotlight.effective_click_through());
    let fx_repo_off = handle_ui_command(
        &h.state,
        UiCommand::SetRepositionMode { active: false },
        false,
    );
    assert!(fx_repo_off.click_through_changed);
    assert!(h.state.lock().spotlight.effective_click_through());

    // 4. Capsule typing submit routes SendText command and auto-hides typing box
    let _ = drain_cmds(&mut h.cmd_rx);
    handle_ui_command(&h.state, UiCommand::SetCapsuleTyping { open: true }, false);
    assert!(h.state.lock().spotlight.typing_open);
    handle_ui_command(
        &h.state,
        UiCommand::SubmitText {
            text: "hello from webview".into(),
        },
        false,
    );
    let sent_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(sent_cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::SendText(m) if m.text == "hello from webview"
    )));
    assert!(!h.state.lock().spotlight.typing_open);

    // 5. Completing wizard closes modal back to pure Zero-UI
    let fx_done = handle_ui_command(&h.state, UiCommand::CompleteWizard, false);
    assert!(fx_done.close_modal);
    assert_eq!(h.state.lock().modal_mode, ModalMode::Closed);
    assert!(h.state.lock().spotlight.visible);

    // 6. Avatar PNG data URL upload emits UploadAvatar command to host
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
        &h.state,
        UiCommand::UploadAvatarDataUrl {
            data_url: data_url.clone(),
            target: "active".into(),
        },
        false,
    );
    let av_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(av_cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::UploadAvatar { target, .. } if target == "active"
    )));

    let cap_snap = build_capsule_snapshot(&h.state.lock(), false);
    assert_eq!(cap_snap["appearance"]["mouse_invisible"], true);
    assert_eq!(cap_snap["live"]["effective_click_through"], true);
    assert_eq!(cap_snap["live"]["reposition_mode"], false);
    assert!(cap_snap.get("carrier").is_none());
    assert!(modal_snap["character"].get("carrier").is_none());
}

#[test]
fn ipc_character_create_edit_import_and_wizard_session_commands() {
    let ws = wife_core::TestWorkspace::new("ipc_card_lifecycle");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);

    handle_ui_command(
        &h.state,
        UiCommand::CreateCharacter {
            name: "Sora".into(),
            address: "partner".into(),
            personality: "Playful and affectionate".into(),
            scenario: "Warm everyday company".into(),
            avatar_data_url: None,
        },
        false,
    );
    handle_ui_command(
        &h.state,
        UiCommand::UpdateCharacterProfile {
            name: "Sora".into(),
            address: "partner".into(),
            personality: "Playful, affectionate, slightly teasing".into(),
            scenario: "Warm everyday company".into(),
        },
        false,
    );
    let full_card = serde_json::json!({
        "schema_version": wife_core::character::CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "runtime_persona": {
            "character_name": "ImportedChar",
            "husband_address": "partner",
            "personality": "Warm and playful"
        }
    })
    .to_string();
    handle_ui_command(
        &h.state,
        UiCommand::ImportCharacterCard {
            card_json: full_card.clone(),
            replace_active: false,
            avatar_data_url: None,
        },
        false,
    );
    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::CreateCharacter(req) if req.name == "Sora")));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::SaveCharacterProfile(req) if req.name == "Sora")));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::ImportCharacterCard { replace_active: false, .. })));

    // Wizard session_id advances monotonically across close/reopen & modal transitions.
    let sid0 = h.state.lock().wizard_session_id;
    handle_ui_command(&h.state, UiCommand::CloseModal, false);
    handle_ui_command(
        &h.state,
        UiCommand::OpenModal {
            mode: "wizard".into(),
            tab: None,
            step: Some("walkthrough".into()),
        },
        false,
    );
    let snap_reopen = build_modal_snapshot(&h.state.lock(), true);
    assert_eq!(snap_reopen["wizard"]["draft"]["created"], false);
    assert_eq!(snap_reopen["wizard"]["draft"]["name"], "");
    let sid1 = snap_reopen["wizard"]["session_id"].as_u64().unwrap();
    assert!(sid1 > sid0);

    handle_ui_command(
        &h.state,
        UiCommand::OpenModal {
            mode: "inspector".into(),
            tab: None,
            step: None,
        },
        false,
    );
    assert!(!h.state.lock().first_launch.open);
    assert!(h.state.lock().wizard_session_id > sid1);
}

#[test]
fn ipc_wires_recap_snapshot_commands_and_live_igpu_status() {
    let ws = wife_core::TestWorkspace::new("ipc_recap_and_igpu");
    let root = ws.path();
    let h = open_ipc_harness(&root);

    {
        let mut st = h.state.lock();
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
    let cap0 = build_capsule_snapshot(&h.state.lock(), true);
    assert_eq!(cap0["character_id"], h.state.lock().character.id);
    assert_eq!(cap0["live"]["recap_open"], false);
    assert_eq!(cap0["live"]["hotkey_toggle_recap"], "alt+r");
    assert_eq!(cap0["live"]["recent_turns"].as_array().unwrap().len(), 2);

    let fx_open = handle_ui_command(&h.state, UiCommand::SetCapsuleRecap { open: true }, false);
    assert!(fx_open.focus_capsule);
    assert!(fx_open.click_through_changed);
    assert!(fx_open.sync_capsule);
    assert!(h.state.lock().spotlight.recap_open);
    assert!(!h.state.lock().spotlight.effective_click_through());

    let before_touch = h.state.lock().spotlight.recap_last_activity;
    let fx_touch = handle_ui_command(&h.state, UiCommand::TouchCapsuleRecap, false);
    assert!(!fx_touch.sync_capsule);
    assert!(h.state.lock().spotlight.recap_last_activity >= before_touch);

    let fx_close = handle_ui_command(&h.state, UiCommand::SetCapsuleRecap { open: false }, false);
    assert!(fx_close.click_through_changed);
    assert!(!h.state.lock().spotlight.recap_open);
    assert!(h.state.lock().spotlight.effective_click_through());

    const MIB: u64 = 1024 * 1024;
    {
        let mut st = h.state.lock();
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
    let mod_snap = build_modal_snapshot(&h.state.lock(), true);
    let cands = mod_snap["brain"]["igpu_candidates"].as_array().unwrap();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0]["name"], "chrome.exe");
    assert_eq!(cands[0]["dgpu_mib"], 412);

    let assigned = mod_snap["brain"]["igpu_assigned"].as_array().unwrap();
    assert_eq!(assigned.len(), 2);
    let discord_row = assigned.iter().find(|r| r["name"] == "Discord.exe").unwrap();
    assert_eq!(discord_row["state"], "running_dgpu");
    let edge_row = assigned.iter().find(|r| r["name"] == "msedge.exe").unwrap();
    assert_eq!(edge_row["state"], "running_igpu");

    let fx_refresh = handle_ui_command(&h.state, UiCommand::RefreshIgpuProcesses, false);
    assert!(fx_refresh.sync_modal);
}

#[test]
fn ipc_settings_toggles_tray_toggles_and_reposition_emit_host_patches() {
    let ws = wife_core::TestWorkspace::new("ipc_ux_dedup_persist");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);

    {
        let mut st = h.state.lock();
        st.handle_tray_command(crate::tray::TrayCommand::ChatWithHer, None);
        assert!(st.spotlight.typing_open);
        st.handle_tray_command(crate::tray::TrayCommand::ChatWithHer, None);
        assert!(!st.spotlight.typing_open);
        st.handle_tray_command(crate::tray::TrayCommand::ToggleRecap, None);
        assert!(st.spotlight.recap_open);
        st.handle_tray_command(crate::tray::TrayCommand::ToggleRecap, None);
        assert!(!st.spotlight.recap_open);
        st.handle_tray_command(crate::tray::TrayCommand::ToggleRepositionMode, None);
        assert!(st.spotlight.reposition_mode);
        st.handle_tray_command(crate::tray::TrayCommand::ToggleMouseInvisible(true), None);
        assert!(!st.spotlight.reposition_mode);
        assert!(st.spotlight.effective_click_through());
    }

    let _ = drain_cmds(&mut h.cmd_rx);
    for (key, val) in [
        ("her_life_enabled", false),
        ("her_pc_enabled", false),
        ("his_pc_control_allowed", false),
        ("her_sandbox_install_allowed", false),
        ("addons_acting_allowed", false),
        ("system_audio_focus_only", false),
        ("window_title_redacted", true),
    ] {
        handle_ui_command(
            &h.state,
            UiCommand::SetSenseToggle {
                key: key.into(),
                value: val,
            },
            false,
        );
    }
    handle_ui_command(
        &h.state,
        UiCommand::SetSubtitles {
            show_thought: Some(false),
            reply_subtitles: Some(false),
            voice_subtitles: Some(false),
        },
        false,
    );
    handle_ui_command(
        &h.state,
        UiCommand::SetAudioDevices {
            input_device: None,
            output_device: None,
            volume_percent: None,
            bt_keep_alive: None,
            voice_confirm: Some(true),
            backchannels: Some(false),
            asr_language: None,
        },
        false,
    );
    handle_ui_command(
        &h.state,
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

    let cmds = drain_cmds(&mut h.cmd_rx);
    let merged: serde_json::Map<String, Value> = cmds
        .into_iter()
        .filter_map(|c| match c {
            RuntimeCommand::UpdateConfigPatch { patch, .. } => Some(patch),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(merged["her_life_enabled"], json!(false));
    assert_eq!(merged["her_pc"], json!(false));
    assert_eq!(merged["his_pc_control"], json!(false));
    assert_eq!(merged["addons_acting_allowed"], json!(false));
    assert_eq!(merged["system_audio_focus_only"], json!(false));
    assert!(!merged.contains_key("window_title_redacted"));
    assert_eq!(merged["reply_subtitles"], json!(false));
    assert_eq!(merged["voice_confirm_before_send"], json!(true));
    assert_eq!(merged["backchannels_enabled"], json!(false));
    assert_eq!(merged["hotkey_toggle_recap"], json!("ctrl+alt+h"));

    // Verify DesktopProjection applies updated policy cleanly into UI state.
    let mut proj = (*h.desktop_tx.borrow()).as_ref().clone();
    proj.revision += 1;
    proj.policy.her_life_enabled = false;
    proj.policy.reply_subtitles = false;
    let _ = h.desktop_tx.send(Arc::new(proj));
    assert!(h.state.lock().sync_from_projection());
    assert!(!h.state.lock().policy.her_life_enabled);
    assert!(!h.state.lock().policy.reply_subtitles);
}

#[test]
fn ipc_dedicated_ctx_menu_commands_and_snapshot_never_resize_capsule() {
    let ws = wife_core::TestWorkspace::new("ipc_ctx_popup");
    let root = ws.path();
    let h = open_ipc_harness(&root);

    let fx_ghost = handle_ui_command(&h.state, UiCommand::ToggleCtxMenu, false);
    assert!(!fx_ghost.toggle_ctx_menu);
    assert!(fx_ghost.close_ctx_menu);
    assert!(fx_ghost.resize_capsule.is_none());

    handle_ui_command(
        &h.state,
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
    let fx_open = handle_ui_command(&h.state, UiCommand::ToggleCtxMenu, false);
    assert!(fx_open.toggle_ctx_menu);
    assert!(fx_open.sync_ctx_menu);
    assert!(fx_open.resize_capsule.is_none());

    let fx_sz = handle_ui_command(
        &h.state,
        UiCommand::ResizeCtxMenu {
            width: 248.0,
            height: 220.0,
        },
        false,
    );
    assert_eq!(fx_sz.resize_ctx_menu, Some((248.0, 220.0)));
    assert!(fx_sz.resize_capsule.is_none());

    let snap = build_ctx_menu_snapshot(&h.state.lock(), true);
    assert_eq!(snap["theme"], "dark");
    assert_eq!(snap["shadow_pad"], CTX_MENU_SHADOW_PAD);
    assert!(snap["i18n"].is_object());

    let fx_ready = handle_ui_command(
        &h.state,
        UiCommand::Ready {
            view: "ctx_menu".into(),
        },
        false,
    );
    assert!(fx_ready.sync_ctx_menu);
    assert!(!fx_ready.sync_capsule);
}

#[test]
fn ipc_brain_config_is_strictly_local_only() {
    let ws = wife_core::TestWorkspace::new("ipc_local_brain_only");
    let root = ws.path();
    let h = open_ipc_harness(&root);

    let abs_manifest = root
        .join("models")
        .join("brains")
        .join("qwen4_brain")
        .join("manifest.json");
    {
        let mut st = h.state.lock();
        st.devices.brains.push(BrainShelfItem {
            manifest_path: abs_manifest,
            display_name: "Qwen4 Local".into(),
            model: "qwen4_brain".into(),
            title: "Qwen4 Local".into(),
            resource_profile: "daily".into(),
            input_layout: "w4m_v2".into(),
            startable: true,
            layout_error: None,
            capabilities: vec!["text".into()],
            control_vector_count: 0,
            registered_sha256: BTreeMap::new(),
        });
    }

    let snap0 = build_modal_snapshot(&h.state.lock(), true);
    let brain0 = snap0["brain"].as_object().expect("brain snapshot object");
    assert!(!brain0.contains_key("selected_manifest"));
    let brains = brain0["brains"].as_array().expect("brains array");
    assert_eq!(brains.len(), 1);
    let item = brains[0].as_object().expect("brain item object");
    let mut item_keys: Vec<&str> = item.keys().map(String::as_str).collect();
    item_keys.sort_unstable();
    assert_eq!(item_keys, vec!["folder", "title"]);
    let folder = item["folder"].as_str().expect("folder string").to_string();
    assert_eq!(folder, "qwen4_brain");

    let fx = handle_ui_command(
        &h.state,
        UiCommand::SetBrainConfig {
            active_brain: Some(folder.clone()),
            vram_mode: Some("low".into()),
        },
        false,
    );
    assert!(fx.sync_modal);

    let snap = build_modal_snapshot(&h.state.lock(), true);
    let brain = snap["brain"].as_object().expect("brain snapshot object");
    assert_eq!(brain["active_brain"], folder);
    assert_eq!(brain["vram_mode"], "low");
}

#[test]
fn ipc_mobile_set_enabled_and_blocked_processes_route_through_host_policy_patch() {
    let ws = wife_core::TestWorkspace::new("ipc_mobile_and_blocked_procs");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);
    let _ = drain_cmds(&mut h.cmd_rx);

    let cfg_path = root.join("wife_config.json");
    assert!(
        !cfg_path.exists(),
        "UI must never write wife_config.json directly"
    );

    handle_ui_command(
        &h.state,
        UiCommand::MobileCmd {
            action: "set_enabled".into(),
            payload: Some(json!({ "enabled": false })),
        },
        false,
    );
    assert!(
        !cfg_path.exists(),
        "MobileCmd set_enabled must route via RuntimeCommand, never WifeConfig::save()"
    );

    handle_ui_command(
        &h.state,
        UiCommand::SetPrivacyList {
            kind: "blocked_processes".into(),
            items: vec!["keepass.exe".into()],
        },
        false,
    );

    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::UpdateConfigPatch { patch, reload_policy: true }
            if patch.get("mobile_enabled") == Some(&json!(false))
    )));
    assert!(cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::UpdateConfigPatch { patch, reload_policy: true }
            if patch.get("blocked_processes") == Some(&json!(["keepass.exe"]))
                && patch.len() == 1
    )));
}

#[test]
fn settings_snapshot_projects_compiled_policy_and_edits_emit_minimal_delta_patches() {
    let ws = wife_core::TestWorkspace::new("ipc_policy_proj_delta");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);

    // Raw config says true, while compiled PreferencePolicy revokes permissions to false.
    {
        let mut st = h.state.lock();
        for key in [
            "sees_screen",
            "screen_text_enabled",
            "microphone_enabled",
            "camera",
            "her_life_enabled",
            "her_pc",
            "his_pc_control",
            "addons_acting_allowed",
        ] {
            st.config.values.insert(key.into(), json!(true));
        }
        st.policy.sees_screen = false;
        st.policy.screen_text_enabled = false;
        st.policy.mic_enabled = false;
        st.policy.camera_enabled = false;
        st.policy.her_life_enabled = false;
        st.policy.her_pc_enabled = false;
        st.policy.his_pc_control_allowed = false;
        st.policy.addons_acting_allowed = false;
    }

    let snap = {
        let st = h.state.lock();
        build_modal_snapshot(&st, false)
    };
    assert_eq!(snap["senses"]["sees_screen"], json!(false));
    assert_eq!(snap["senses"]["screen_text_enabled"], json!(false));
    assert_eq!(snap["senses"]["microphone_enabled"], json!(false));
    assert_eq!(snap["senses"]["camera"], json!(false));
    assert_eq!(snap["space"]["her_life_enabled"], json!(false));
    assert_eq!(snap["space"]["her_pc_enabled"], json!(false));
    assert_eq!(snap["space"]["his_pc_control_allowed"], json!(false));
    assert_eq!(snap["space"]["addons_acting_allowed"], json!(false));

    // Drain any initial commands and verify single-key edits emit ONLY changed keys (NEVER full map).
    let _ = drain_cmds(&mut h.cmd_rx);

    handle_ui_command(
        &h.state,
        UiCommand::SetSenseToggle {
            key: "camera".into(),
            value: true,
        },
        false,
    );
    handle_ui_command(
        &h.state,
        UiCommand::SetBrainConfig {
            active_brain: None,
            vram_mode: Some("low".into()),
        },
        false,
    );
    handle_ui_command(
        &h.state,
        UiCommand::SetAudioDevices {
            input_device: None,
            output_device: None,
            volume_percent: Some(77),
            bt_keep_alive: None,
            voice_confirm: None,
            backchannels: None,
            asr_language: None,
        },
        false,
    );
    handle_ui_command(
        &h.state,
        UiCommand::SetGlassAppearance {
            idle_opacity: None,
            active_opacity: None,
            her_text_opacity: None,
            glass_blur: Some(18),
            collapse_delay_secs: None,
            avatar_size: None,
            mouse_invisible: None,
        },
        false,
    );

    let patches: Vec<(serde_json::Map<String, Value>, bool)> = drain_cmds(&mut h.cmd_rx)
        .into_iter()
        .filter_map(|c| match c {
            RuntimeCommand::UpdateConfigPatch {
                patch,
                reload_policy,
            } => Some((patch, reload_policy)),
            _ => None,
        })
        .collect();

    assert_eq!(patches.len(), 4);
    assert_eq!(patches[0].0.len(), 1);
    assert_eq!(patches[0].0.get("camera"), Some(&json!(true)));
    assert!(patches[0].1);

    assert_eq!(patches[1].0.len(), 1);
    assert_eq!(patches[1].0.get("vram_mode"), Some(&json!("low")));
    assert!(patches[1].1);

    assert_eq!(patches[2].0.len(), 1);
    assert_eq!(patches[2].0.get("tts_output_volume_percent"), Some(&json!(77)));
    assert!(patches[2].1);

    assert_eq!(patches[3].0.len(), 1);
    assert_eq!(patches[3].0.get("glass_blur_px"), Some(&json!(18)));
    assert!(!patches[3].1);
}

#[test]
fn ipc_r9_projects_folded_her_sandbox_emits_open_addon_settings_and_close_her_pc() {
    let ws = wife_core::TestWorkspace::new("ipc_r9_unidirectional");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);
    let _ = drain_cmds(&mut h.cmd_rx);

    // 1. Folded her_sandbox_enabled comes from EffectivePolicy, NOT raw config.
    {
        let mut st = h.state.lock();
        st.config
            .values
            .insert("her_sandbox_enabled".into(), json!(true));
        st.policy.her_pc_enabled = false;
        st.policy.her_sandbox_enabled = false;
    }
    let snap_revoked = build_modal_snapshot(&h.state.lock(), false);
    assert_eq!(snap_revoked["space"]["her_sandbox_enabled"], json!(false));

    let mut proj = (*h.desktop_tx.borrow()).as_ref().clone();
    proj.revision += 1;
    proj.policy.her_pc_enabled = true;
    proj.policy.her_sandbox_enabled = true;
    let _ = h.desktop_tx.send(Arc::new(proj));
    assert!(h.state.lock().sync_from_projection());
    let snap_allowed = build_modal_snapshot(&h.state.lock(), false);
    assert_eq!(snap_allowed["space"]["her_sandbox_enabled"], json!(true));

    // 2. OpenAddonSettings delegates to LifecycleActor via RuntimeCommand (zero spawn in wife-ui).
    let fx_addon = handle_ui_command(
        &h.state,
        UiCommand::OpenAddonSettings {
            addon_id: "sample-addon".into(),
        },
        false,
    );
    assert!(fx_addon.sync_modal);
    let addon_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(addon_cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::OpenAddonSettings { addon_id } if addon_id == "sample-addon"
    )));

    // 3. Opening HerPc emits OpenHerPc and closing modal emits CloseHerPc.
    handle_ui_command(
        &h.state,
        UiCommand::OpenModal {
            mode: "her_pc".into(),
            tab: None,
            step: None,
        },
        false,
    );
    let open_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(open_cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::OpenHerPc)));
    assert!(h.state.lock().her_pc_preview.open);
    assert!(h.state.lock().her_pc_preview.polling);

    handle_ui_command(&h.state, UiCommand::CloseModal, false);
    let close_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(close_cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::CloseHerPc)));
    assert!(!h.state.lock().her_pc_preview.open);
    assert!(!h.state.lock().her_pc_preview.polling);
}

#[test]
fn ipc_slice_c_settings_inspector_versions_mail_priority_and_cleanups() {
    let ws = wife_core::TestWorkspace::new("ipc_slice_c");
    let root = ws.path();
    let mut h = open_ipc_harness(&root);
    let _ = drain_cmds(&mut h.cmd_rx);

    // 1. Blank canvas starts with empty character id/name (no fake "Wife" fallback).
    assert_eq!(h.state.lock().character.id, "");
    assert_eq!(h.state.lock().character.name, "");

    // 2. Expose asr_language, away_minutes, dnd_range, nudge_level, system_audio_focus_only.
    handle_ui_command(
        &h.state,
        UiCommand::SetAudioDevices {
            input_device: None,
            output_device: None,
            volume_percent: Some(150),
            bt_keep_alive: None,
            voice_confirm: None,
            backchannels: None,
            asr_language: Some("ja".into()),
        },
        false,
    );
    assert_eq!(
        h.state.lock().devices.tts_output_volume_percent,
        100,
        "volume must clamp strictly to 0..=100"
    );

    handle_ui_command(
        &h.state,
        UiCommand::SetRhythmSettings {
            away_minutes: Some(45),
            nudge_level: Some("quiet".into()),
            dnd_range: Some(Some((23, 7))),
        },
        false,
    );
    handle_ui_command(
        &h.state,
        UiCommand::SetSenseToggle {
            key: "system_audio_focus_only".into(),
            value: false,
        },
        false,
    );
    let cmds = drain_cmds(&mut h.cmd_rx);
    let merged: serde_json::Map<String, Value> = cmds
        .into_iter()
        .filter_map(|c| match c {
            RuntimeCommand::UpdateConfigPatch { patch, .. } => Some(patch),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(merged.get("asr_language"), Some(&json!("ja")));
    assert_eq!(merged.get("away_minutes"), Some(&json!(45)));
    assert_eq!(merged.get("nudge_level"), Some(&json!("quiet")));
    assert_eq!(merged.get("dnd_range"), Some(&json!([23, 7])));
    assert_eq!(merged.get("system_audio_focus_only"), Some(&json!(false)));

    // 3. SubmitText sets restore_previous_focus = true for Enter focus return.
    let fx_submit = handle_ui_command(
        &h.state,
        UiCommand::SubmitText {
            text: "hi".into(),
        },
        false,
    );
    assert!(fx_submit.restore_previous_focus);

    // 4. Mind Inspector snapshot includes reply_summary and raw; modal excludes presets & cloud redaction clutter.
    {
        let mut st = h.state.lock();
        st.recent_thoughts.push(crate::state::HumanThoughtEntry {
            id: 7,
            time_label: "12:00".into(),
            trigger_label: "You spoke".into(),
            spoke_label: "She spoke".into(),
            inner_thought: "feeling warm".into(),
            interpretation: "he is back".into(),
            reply_summary: "welcome home".into(),
            next_seed: "ask about dinner".into(),
            raw: "{\"reply\":\"welcome home\"}".into(),
        });
    }
    let snap = build_modal_snapshot(&h.state.lock(), true);
    assert!(snap.get("requirement_presets").is_none());
    assert!(snap["senses"].get("window_title_redacted").is_none());
    assert!(snap["senses"].get("masked_words").is_none());
    assert_eq!(snap["audio"]["asr_language"], json!("ja"));
    assert_eq!(snap["rhythm"]["away_minutes"], json!(45));
    assert_eq!(snap["rhythm"]["nudge_level"], json!("quiet"));
    assert_eq!(snap["rhythm"]["dnd_enabled"], json!(true));
    assert_eq!(snap["rhythm"]["dnd_start"], json!(23));
    assert_eq!(snap["rhythm"]["dnd_end"], json!(7));
    assert_eq!(snap["inspector"]["thoughts"][0]["reply_summary"], json!("welcome home"));
    assert_eq!(
        snap["inspector"]["thoughts"][0]["raw"],
        json!("{\"reply\":\"welcome home\"}")
    );
    assert!(snap["models"]["hardware_recommendation"].is_object());

    // 5. Explicit user-typed IMAP host takes priority over inferred gmail domain.
    handle_ui_command(
        &h.state,
        UiCommand::MobileCmd {
            action: "save_mail".into(),
            payload: Some(json!({
                "user": "alice@gmail.com",
                "host": "imap.custom-proxy.local",
                "port": 1993,
                "password": "secret"
            })),
        },
        false,
    );
    assert_eq!(h.state.lock().mobile.host, "imap.custom-proxy.local");
    assert_eq!(h.state.lock().mobile.port, "1993");

    // Empty host falls back to inferred domain.
    handle_ui_command(
        &h.state,
        UiCommand::MobileCmd {
            action: "save_mail".into(),
            payload: Some(json!({
                "user": "alice@gmail.com",
                "host": "",
                "password": "secret"
            })),
        },
        false,
    );
    assert_eq!(h.state.lock().mobile.host, "imap.gmail.com");
    assert_eq!(h.state.lock().mobile.port, "993");

    // 6. VoiceVersionIndex list & restore UI roundtrip.
    let vdir = root.join("data/characters/Hana/voice");
    std::fs::create_dir_all(&vdir).unwrap();
    {
        let mut idx = crate::voice::UiVoiceVersionIndex::new("Hana");
        idx.register_version(
            crate::voice::UiVoiceVersionEntry {
                version_id: "v1".into(),
                label: "Take 1".into(),
                engine: "zonos3".into(),
                snapshot_rel_dir: ".".into(),
                pace_scale: 1.0,
                preview_text: "hello".into(),
                preview_rel_wav: None,
                created_at: "2026-10-01".into(),
                pinned: false,
                notes: String::new(),
            },
            true,
        )
        .unwrap();
        idx.register_version(
            crate::voice::UiVoiceVersionEntry {
                version_id: "v2".into(),
                label: "Take 2".into(),
                engine: "zonos3".into(),
                snapshot_rel_dir: ".".into(),
                pace_scale: 1.0,
                preview_text: "hello 2".into(),
                preview_rel_wav: None,
                created_at: "2026-10-02".into(),
                pinned: false,
                notes: String::new(),
            },
            true,
        )
        .unwrap();
        idx.save(&vdir).unwrap();
        let mut st = h.state.lock();
        st.character.id = "Hana".into();
        st.character.voice_dir = vdir.clone();
    }
    let snap_v1 = build_modal_snapshot(&h.state.lock(), true);
    assert_eq!(snap_v1["audio"]["voice_versions"]["active_version_id"], json!("v2"));
    assert_eq!(snap_v1["audio"]["voice_versions"]["versions"].as_array().unwrap().len(), 2);

    let fx_restore = handle_ui_command(
        &h.state,
        UiCommand::RestoreVoiceVersion {
            version_id: "v1".into(),
        },
        false,
    );
    assert!(fx_restore.toast.is_some());
    let snap_v2 = build_modal_snapshot(&h.state.lock(), true);
    assert_eq!(snap_v2["audio"]["voice_versions"]["active_version_id"], json!("v1"));

    // 7. TerminateVramProcess rejects protected system executables cleanly.
    let fx_kill = handle_ui_command(
        &h.state,
        UiCommand::TerminateVramProcess {
            path: r"C:\Windows\System32\dwm.exe".into(),
        },
        false,
    );
    assert!(fx_kill.toast.is_some());

    // 8. JSON deserialization of SetRhythmSettings distinguishes [s, e], omitted, and explicit null.
    let _ = drain_cmds(&mut h.cmd_rx);
    let cmd_enable: UiCommand =
        serde_json::from_str(r#"{"type":"set_rhythm_settings","dnd_range":[22,6]}"#).unwrap();
    handle_ui_command(&h.state, cmd_enable, false);
    assert_eq!(h.state.lock().policy.dnd_range, Some((22, 6)));

    let cmd_omit: UiCommand =
        serde_json::from_str(r#"{"type":"set_rhythm_settings","away_minutes":20}"#).unwrap();
    handle_ui_command(&h.state, cmd_omit, false);
    assert_eq!(h.state.lock().policy.dnd_range, Some((22, 6)));
    assert_eq!(h.state.lock().policy.away_minutes, 20);

    let cmd_disable: UiCommand =
        serde_json::from_str(r#"{"type":"set_rhythm_settings","dnd_range":null}"#).unwrap();
    handle_ui_command(&h.state, cmd_disable, false);
    assert_eq!(h.state.lock().policy.dnd_range, None);

    let dnd_patches: Vec<serde_json::Map<String, Value>> = drain_cmds(&mut h.cmd_rx)
        .into_iter()
        .filter_map(|c| match c {
            RuntimeCommand::UpdateConfigPatch { patch, .. } => Some(patch),
            _ => None,
        })
        .collect();
    assert_eq!(dnd_patches[0].get("dnd_range"), Some(&json!([22, 6])));
    assert!(!dnd_patches[1].contains_key("dnd_range"));
    assert_eq!(dnd_patches[2].get("dnd_range"), Some(&Value::Null));

    // 9. save_device_settings clamps tts_output_volume_percent strictly to 0..=100.
    {
        let mut st = h.state.lock();
        st.config
            .values
            .insert("tts_output_volume_percent".into(), json!(80));
        st.devices.tts_output_volume_percent = 150;
        st.save_device_settings(None).unwrap();
        assert_eq!(st.devices.tts_output_volume_percent, 100);
    }
    let vol_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(vol_cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::UpdateConfigPatch { patch, .. }
            if patch.get("tts_output_volume_percent") == Some(&json!(100))
    )));
}
