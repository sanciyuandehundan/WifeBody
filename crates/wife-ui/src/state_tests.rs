use super::*;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::{mpsc, watch};
use wife_mind::policy::{PreferencePolicy, PreferenceRow};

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

struct TestHarness {
    state: WifeUiState,
    cmd_rx: mpsc::UnboundedReceiver<RuntimeCommand>,
    desktop_tx: watch::Sender<Arc<DesktopProjection>>,
}

fn open_harness(root: &Path, bus: OutputBus, reg: Option<&dyn AutoStartBackend>) -> TestHarness {
    let (state, cmd_rx, desktop_tx) = WifeUiState::open_headless_with_channels(
        root.to_path_buf(),
        root.join("Wife.exe"),
        None,
        bus,
        reg,
    )
    .unwrap();
    TestHarness {
        state,
        cmd_rx,
        desktop_tx,
    }
}

fn sample_pref_row(id: i64, content: &str) -> PreferenceRow {
    PreferenceRow {
        id,
        kind: "requirement".into(),
        content: content.into(),
        her_text: content.into(),
        settings: None,
        settings_state: wife_mind::policy::SettingsState::Ready,
        proposal: None,
        settings_at: None,
        source_ids: Vec::new(),
        active: true,
        created_at: 100.0,
        source_event_id: None,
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
fn desktop_mobile_is_builtin_even_when_its_manifest_is_registered() {
    let workspace = wife_core::TestWorkspace::new("mobile");
    let root = workspace.path().join("WifeBody");
    let mut h = open_harness(&root, OutputBus::new(), None);
    let mobile = root.join("data/mobile");
    let maid = root.join("addons/maid");
    for (dir, id) in [(&mobile, "wife-mobile"), (&maid, "touhou-little-maid")] {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("wife-addon.json"),
            json!({
                "addon_id": id,
                "name": id,
                "background": {"entrypoint": "main.py"}
            })
            .to_string(),
        )
        .unwrap();
    }
    h.state
        .config
        .values
        .insert("registered_addons".into(), json!([mobile]));
    h.state
        .config
        .values
        .insert("disabled_addons".into(), json!(["wife-mobile"]));
    h.state.refresh_discovered_addons();
    assert!(h.state.config.get_bool("mobile_enabled", false));
    assert_eq!(h.state.devices.discovered_addons.len(), 1);
    assert_eq!(
        h.state.devices.discovered_addons[0].addon_id,
        "touhou-little-maid"
    );
}

#[test]
fn requirements_commands_dispatch_to_host_and_projection_updates_policy_summary() {
    let workspace = wife_core::TestWorkspace::new("reqs");
    let root = workspace.path();
    let mut h = open_harness(&root, OutputBus::new(), None);

    assert!(h.state.add_requirement(fx("req_dnd")));
    assert!(h.state.update_requirement(7, fx("req_cancel_dnd")));
    assert!(h.state.remove_requirement(7));
    h.state
        .decide_requirement(&sample_pref_row(9, fx("req_pc_ctrl")), true);
    h.state.retry_requirement(11);

    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::AddRequirement { text } if text == fx("req_dnd"))));
    assert!(cmds.iter().any(
        |c| matches!(c, RuntimeCommand::UpdateRequirement { id: 7, text } if text == fx("req_cancel_dnd"))
    ));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::RemoveRequirement { id: 7 })));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::DecideRequirement { id: 9, accept: true })));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::RetryRequirement { id: 11 })));

    // Push a DesktopProjection carrying compiled PolicyAuthority state -> UI renders it directly.
    let mut proj = (*h.desktop_tx.borrow()).as_ref().clone();
    proj.revision += 1;
    proj.requirements = vec![sample_pref_row(1, fx("req_dnd"))];
    proj.policy = PreferencePolicy {
        dnd_range: Some((23, 8)),
        text_input_voice_reply: false,
        his_pc_control_allowed: true,
        voice_confirm_before_send: true,
        ..PreferencePolicy::default()
    };
    let _ = h.desktop_tx.send(Arc::new(proj));
    assert!(h.state.sync_from_projection());
    assert_eq!(h.state.requirements.len(), 1);
    assert_eq!(h.state.policy.dnd_range, Some((23, 8)));
    assert!(!h.state.policy.text_input_voice_reply);
    assert!(h.state.policy.his_pc_control_allowed);
    assert!(h.state.policy.voice_confirm_before_send);

    let summary_joined: String = h
        .state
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
    assert!(summary_joined.contains(his.text(wife_i18n::UiKey::PolicyVoiceConfirm).as_str()));

    let labels = [
        MainTab::Companionship.label(),
        MainTab::WhoIsShe.label(),
        MainTab::Memories.label(),
        MainTab::Settings.label(),
    ];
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
fn character_commands_and_desktop_projection_update_dialogue_memories_and_persona() {
    let workspace = wife_core::TestWorkspace::new("chars");
    let root = workspace.path();
    let mut h = open_harness(&root, OutputBus::new(), None);

    // Projection delivers dialogue, memories, open threads, and emotion values from host DB.
    let mut proj = (*h.desktop_tx.borrow()).as_ref().clone();
    proj.revision += 1;
    proj.dialogue = vec![
        DialogueItem {
            id: 1,
            at: 100.0,
            time_label: "00:01".into(),
            is_user: true,
            speaker: "master".into(),
            text: fx("event_user_rust").into(),
            media_type: String::new(),
            media_path: None,
        },
        DialogueItem {
            id: 2,
            at: 101.0,
            time_label: "00:02".into(),
            is_user: false,
            speaker: "Wife".into(),
            text: fx("event_self_rest").into(),
            media_type: String::new(),
            media_path: None,
        },
    ];
    proj.memories = vec![MemoryItem {
        id: 1,
        kind: "user_statement".into(),
        content: fx("mem_oolong").into(),
        updated_at: 100.0,
        source_channel: "desktop".into(),
        media_type: String::new(),
        media_path: None,
    }];
    proj.open_threads = vec![ThreadRecord {
        id: 1,
        subject: fx("thread_key_coffee").into(),
        owner: "user".into(),
        summary: fx("thread_summary_coffee").into(),
        status: "open".into(),
        weight: 0.7,
        follow_up_at: None,
        follow_up_until: None,
        due_at: None,
        created_at: 100.0,
        updated_at: 100.0,
        asked_at: None,
        source_event_id: None,
        wake: String::new(),
    }];
    let _ = h.desktop_tx.send(Arc::new(proj));
    assert!(h.state.sync_from_projection());
    assert_eq!(h.state.dialogue.len(), 2);
    h.state.dialogue_filter = "Rust".to_string();
    assert_eq!(h.state.filtered_dialogue().len(), 1);
    h.state.dialogue_filter.clear();
    assert_eq!(h.state.memories.len(), 1);
    assert_eq!(h.state.open_threads.len(), 1);

    // Create, edit, and switch emit typed RuntimeCommands without touching files directly.
    h.state
        .create_and_switch_character(
            fx("char_name_xiaoxue"),
            fx("char_addr_dear"),
            "ja",
            fx("profile_gentle_clingy"),
            fx("scenario_winter_study"),
        )
        .unwrap();
    h.state.editor.name = fx("char_name_xue").into();
    h.state.editor.address = fx("char_addr_qinqin").into();
    h.state.editor.primary_language = "ja".into();
    h.state.save_character_edits().unwrap();
    let first_dir = root.join("data/characters/Wife");
    h.state.switch_character(&first_dir).unwrap();

    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::CreateCharacter(req)
            if req.name == fx("char_name_xiaoxue") && req.husband_address == fx("char_addr_dear")
    )));
    assert!(cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::SaveCharacterProfile(req)
            if req.name == fx("char_name_xue") && req.address == fx("char_addr_qinqin")
    )));
    assert!(cmds.iter().any(
        |c| matches!(c, RuntimeCommand::SwitchCharacter { char_dir } if char_dir == &first_dir)
    ));
}

#[test]
fn device_settings_and_autostart_dispatch_config_patch_commands() {
    let workspace = wife_core::TestWorkspace::new("classb");
    let root = workspace.path();
    let reg = MockAutoStart::default();
    let mut h = open_harness(&root, OutputBus::new(), Some(&reg));

    h.state.devices.selected_output_device = fx("device_headset").into();
    h.state.devices.selected_input_device = fx("device_desk_mic").into();
    h.state.devices.tts_output_volume_percent = 85;
    h.state.devices.bluetooth_always_listen = true;
    h.state.devices.auto_start = true;
    h.state.devices.auto_wake = true;
    h.state.devices.hotkey_toggle_window = "ctrl+shift+r".into();
    h.state.devices.spotlight_pinned = true;

    h.state.save_device_settings(Some(&reg)).unwrap();
    let cmds = drain_cmds(&mut h.cmd_rx);
    let patch_cmd = cmds
        .iter()
        .find_map(|c| match c {
            RuntimeCommand::UpdateConfigPatch { patch, reload_policy } => {
                Some((patch, *reload_policy))
            }
            _ => None,
        })
        .expect("must emit UpdateConfigPatch");
    assert!(patch_cmd.1);
    assert_eq!(patch_cmd.0["tts_output_volume_percent"], json!(85));
    assert_eq!(patch_cmd.0["hotkey_toggle_window"], json!("ctrl+shift+r"));
    assert!(
        !patch_cmd.0.contains_key("ui_language")
            && !patch_cmd.0.contains_key("her_own_feelings")
            && !patch_cmd.0.contains_key("sees_screen"),
        "save_device_settings must emit minimal changed-keys delta, never full config.values: {:?}",
        patch_cmd.0.keys().collect::<Vec<_>>()
    );
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::SetAutoStart { enabled: true, .. })));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::BluetoothKeepaliveChanged { enabled: true, .. })));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::HotkeysChanged { toggle_window, .. } if toggle_window == "ctrl+shift+r")));

    h.state
        .handle_tray_command(TrayCommand::ToggleAutoStart(false), Some(&reg));
    let tray_cmds = drain_cmds(&mut h.cmd_rx);
    assert!(tray_cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::SetAutoStart { enabled: false, .. })));
}

#[test]
fn confirm_voice_edited_passthrough_and_media_clips_and_her_pc_preview() {
    let workspace = wife_core::TestWorkspace::new("voice_clip_pc");
    let root = workspace.path();
    let mut h = open_harness(&root, OutputBus::new(), None);

    h.state
        .handle_spotlight_action(SpotlightAction::ConfirmVoice(Some(
            fx("voice_edited").into(),
        )));
    h.state
        .handle_spotlight_action(SpotlightAction::ConfirmVoice(None));
    h.state
        .handle_spotlight_action(SpotlightAction::CancelVoice);

    let audio_p = root.join("clips").join("voice_01.wav");
    let img_p = root.join("media").join("sunset.png");
    h.state.open_clip(&audio_p, "audio");
    h.state.open_clip(&img_p, "image");

    assert!(h
        .state
        .handle_tray_command(TrayCommand::ViewWhatSheThinks, None));
    assert!(h.state.inspector_open && !h.state.her_pc_preview.open);
    h.state.inspector_open = false;
    assert!(h.state.handle_tray_command(TrayCommand::ViewHerPc, None));
    assert!(h.state.her_pc_preview.open);
    assert!(!h.state.inspector_open);

    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::ConfirmVoice(Some(t)) if t == fx("voice_edited"))));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::ConfirmVoice(None))));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::CancelVoice)));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::OpenClip { media_type, .. } if media_type == "audio")));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::OpenClip { media_type, .. } if media_type == "image")));
    assert!(cmds.iter().any(|c| matches!(c, RuntimeCommand::OpenHerPc)));

    h.state.her_pc_preview.apply_status(&HerPcStatus {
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
    assert!(h
        .state
        .her_pc_preview
        .status_summary()
        .contains(fx("pc_title_wiki")));
    h.state
        .her_pc_preview
        .set_screenshot_rgba(2, 2, vec![255; 16], fx("pc_caption_page"));
    assert_eq!(h.state.her_pc_preview.screenshot_version, 1);
}

#[test]
fn clearing_desktop_voiceprints_dispatches_clear_command_and_counts_only_pc_templates() {
    let ws = wife_core::TestWorkspace::new("desktop_voiceprints");
    let root = ws.path();
    let mut h = open_harness(&root, OutputBus::new(), None);
    let native = NativeAsrPaths::from_base_dir(&root);
    let pc = native.speaker_dir.join("pc.npy");
    let meta = native.speaker_dir.join("settings.json");
    let phone = native.phone_speaker_dir.join("phone.npy");
    let legacy = root.join("data").join("voiceprint").join("old.npy");
    for path in [&pc, &meta, &phone, &legacy] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"fixture").unwrap();
    }
    assert_eq!(h.state.real_voiceprint_template_count(), 1);
    h.state.clear_voiceprint().unwrap();
    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::ClearVoiceprint)));
    assert!(meta.is_file() && phone.is_file());
}

#[test]
fn desktop_retry_keeps_recipient_and_never_overwrites_new_input() {
    fn send(h: &mut TestHarness, text: &str) -> DesktopMessage {
        h.state.spotlight.input_text = text.into();
        let action = h.state.spotlight.submit_current_input().unwrap();
        h.state.handle_spotlight_action(action);
        let cmds = drain_cmds(&mut h.cmd_rx);
        cmds.into_iter()
            .find_map(|c| match c {
                RuntimeCommand::SendText(m) => Some(m),
                _ => None,
            })
            .expect("SendText command emitted")
    }
    let ws = wife_core::TestWorkspace::new("desktop_retry");
    let root = ws.path();
    let mut h = open_harness(&root, OutputBus::new(), None);
    let first = send(&mut h, "A1");
    assert_eq!(first.recipient, h.state.character.id);
    assert!(!first.msg_id.is_empty());
    h.state
        .desktop_send_failed(first.clone(), UiKey::MainStatusSendFailed);
    assert!(h.state.spotlight.visible);
    assert_eq!(h.state.spotlight.input_text, first.text);
    let retry = send(&mut h, "A1");
    assert_eq!(retry.msg_id, first.msg_id);
    h.state.spotlight.input_text = "NEW".into();
    h.state
        .desktop_send_failed(retry, UiKey::MainStatusSendFailed);
    assert_eq!(h.state.spotlight.input_text, "NEW");
    assert_eq!(
        h.state.spotlight.failed_send.as_ref().unwrap().message.text,
        "A1"
    );
    let edited = send(&mut h, "NEW");
    assert_ne!(first.msg_id, edited.msg_id);
    h.state
        .desktop_send_failed(first.clone(), UiKey::MainStatusSendFailed);
    assert!(h.state.spotlight.input_text.is_empty() && h.state.spotlight.failed_send.is_none());
    let next = send(&mut h, "NEW");
    assert_ne!(edited.msg_id, next.msg_id);

    // Host publishes a character switch projection -> stale failed_send for previous recipient is dropped.
    let mut proj = (*h.desktop_tx.borrow()).as_ref().clone();
    proj.revision += 1;
    proj.character.id = "SIMB".into();
    let _ = h.desktop_tx.send(Arc::new(proj));
    assert!(h.state.sync_from_projection());
    h.state
        .desktop_send_failed(next, UiKey::MainStatusSendFailed);
    assert_ne!(first.recipient, h.state.character.id);
    assert!(h.state.spotlight.failed_send.is_none() && h.state.spotlight.input_text.is_empty());
}

#[test]
fn cold_start_first_meet_and_auto_voiceprint_dispatch_clean_commands() {
    let workspace = wife_core::TestWorkspace::new("coldstart");
    let root = workspace.path();
    let bus = OutputBus::new();
    let greet_events = Arc::new(AtomicUsize::new(0));
    let vp_events = Arc::new(AtomicUsize::new(0));
    let ge = Arc::clone(&greet_events);
    let ve = Arc::clone(&vp_events);
    bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::Notify],
        Arc::new(move |ev| {
            if let OutputEvent::Notify { notice, payload } = ev {
                let kind = payload
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or(notice.as_str());
                match kind {
                    "cold_start_first_meet_wake" => {
                        ge.fetch_add(1, Ordering::SeqCst);
                    }
                    "auto_voiceprint_capture" => {
                        ve.fetch_add(1, Ordering::SeqCst);
                    }
                    _ => {}
                }
            }
        }),
    );

    let mut h = open_harness(&root, bus, None);
    assert!(h.state.cold_start.is_first_meet);
    assert!(h.state.cold_start.should_show_card());

    // First wake emits Wake + FirstMeetGreet + MarkFirstMeetGreeted once.
    h.state.wake_her();
    let cmds1 = drain_cmds(&mut h.cmd_rx);
    assert!(h.state.cold_start.first_meet_greet_triggered);
    assert!(cmds1.iter().any(|c| matches!(c, RuntimeCommand::Wake)));
    assert!(cmds1
        .iter()
        .any(|c| matches!(c, RuntimeCommand::FirstMeetGreet)));
    assert!(cmds1
        .iter()
        .any(|c| matches!(c, RuntimeCommand::MarkFirstMeetGreeted)));
    assert_eq!(greet_events.load(Ordering::SeqCst), 1);

    // Second wake does not repeat FirstMeetGreet.
    h.state.wake_her();
    let cmds2 = drain_cmds(&mut h.cmd_rx);
    assert!(!cmds2
        .iter()
        .any(|c| matches!(c, RuntimeCommand::FirstMeetGreet)));

    // First 3 utterances emit EnrollVoiceprint when voiceprint_check is enabled.
    h.state.policy.voiceprint_check = false;
    assert!(!h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_disabled_utterance")));
    h.state.policy.voiceprint_check = true;
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_greet")));
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_weather")));
    assert!(!h.state.cold_start.voiceprint_ready());
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_nice_to_meet")));
    let vp_cmds = drain_cmds(&mut h.cmd_rx);
    assert_eq!(
        vp_cmds
            .iter()
            .filter(|c| matches!(c, RuntimeCommand::EnrollVoiceprint))
            .count(),
        3
    );
    assert!(h.state.cold_start.voiceprint_ready());
    assert!(!h.state.cold_start.should_show_card());
    assert_eq!(vp_events.load(Ordering::SeqCst), 3);
}

#[test]
fn auto_voiceprint_honest_reporting_and_no_redundant_fourth_enroll() {
    let workspace = wife_core::TestWorkspace::new("vp_honest");
    let root = workspace.path();
    let mut h = open_harness(&root, OutputBus::new(), None);

    h.state.policy.voiceprint_check = true;
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_test_1")));
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_test_2")));
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_test_3")));
    assert_eq!(h.state.voiceprint.sample_count, 0);
    assert!(!h.state.status_message.contains(fx("vp_status_done")));

    // Once a real .npy template exists, the 3rd utterance completes honestly without a 4th enroll.
    h.state.clear_voiceprint().unwrap();
    let _ = drain_cmds(&mut h.cmd_rx);
    let vp_dir = NativeAsrPaths::from_base_dir(&root).speaker_dir;
    std::fs::create_dir_all(&vp_dir).unwrap();
    std::fs::write(vp_dir.join("master_01.npy"), b"fake-npy").unwrap();

    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_real_1")));
    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_real_2")));
    let cmds_before = drain_cmds(&mut h.cmd_rx)
        .into_iter()
        .filter(|c| matches!(c, RuntimeCommand::EnrollVoiceprint))
        .count();
    assert_eq!(cmds_before, 2);

    assert!(h
        .state
        .record_user_voice_for_auto_voiceprint(fx("vp_real_3")));
    let cmds_third = drain_cmds(&mut h.cmd_rx)
        .into_iter()
        .filter(|c| matches!(c, RuntimeCommand::EnrollVoiceprint))
        .count();
    assert_eq!(cmds_third, 0);
    assert_eq!(h.state.voiceprint.sample_count, 1);
    assert_eq!(
        h.state.status_message,
        wife_i18n::his().fmt_main_vp_auto_done(1).as_str()
    );
}

#[test]
fn empty_folder_missing_models_auto_opens_first_launch_download_modal() {
    let workspace = wife_core::TestWorkspace::new("empty_first_launch");
    let root = workspace.path();
    let h = open_harness(&root, OutputBus::new(), None);
    assert!(h.state.model_catalog.checked_once);
    assert!(h.state.model_catalog.has_missing_models());
    assert!(h.state.first_launch.open);
    assert!(h.state.first_launch.auto_opened_for_missing_models);
    assert_eq!(h.state.first_launch.step, FirstLaunchStep::Models);
}

#[test]
fn mouse_invisible_and_ui_language_dispatch_host_commands() {
    let prev_lang = wife_i18n::global().his().lang();
    let workspace = wife_core::TestWorkspace::new("mouse_inv_and_lang");
    let root = workspace.path();
    let mut h = open_harness(&root, OutputBus::new(), None);

    assert!(h.state.spotlight.appearance.mouse_invisible);
    assert!(h.state.spotlight.effective_click_through());
    assert!(h.state.tray_menu_model().mouse_invisible);

    assert!(!h
        .state
        .handle_tray_command(TrayCommand::ToggleMouseInvisible(false), None));
    assert!(!h.state.spotlight.appearance.mouse_invisible);
    assert!(!h.state.spotlight.effective_click_through());

    h.state.apply_ui_language(wife_i18n::Lang::Ja).unwrap();
    assert_eq!(h.state.config.ui_language(), wife_i18n::Lang::Ja);
    assert_eq!(wife_i18n::global().his().lang(), wife_i18n::Lang::Ja);

    let cmds = drain_cmds(&mut h.cmd_rx);
    assert!(cmds.iter().any(|c| matches!(
        c,
        RuntimeCommand::UpdateConfigPatch { patch, .. }
            if patch.get("mouse_invisible") == Some(&json!(false))
    )));
    assert!(cmds
        .iter()
        .any(|c| matches!(c, RuntimeCommand::SetUiLanguage(wife_i18n::Lang::Ja))));

    // DesktopProjection channel drives awake state cleanly.
    let mut proj = (*h.desktop_tx.borrow()).as_ref().clone();
    proj.revision += 1;
    proj.awake = true;
    let _ = h.desktop_tx.send(Arc::new(proj));
    assert!(h.state.sync_from_projection());
    assert!(h.state.awake);

    wife_i18n::global().set_his_lang(prev_lang);
}
