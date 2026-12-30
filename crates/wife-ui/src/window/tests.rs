use super::bus_bridge::{attach_bus_listeners_with_notifier, build_recap_hotkey_binding};
use super::controller::{
    capsule_layout_to_json, parse_capsule_resize_meta, sync_request_for_idle_side, CtxMenuState,
    PendingDpiReapply,
};
#[cfg(windows)]
use super::dxgi_igpu::detect_hardware_igpu_luid;
#[cfg(windows)]
use super::win32_host::{
    compute_capsule_ex_style_for_mode, resolve_click_through_mode, CapsuleClickThroughMode,
    ClickThroughInputs,
};
use super::win32_host::{
    compute_physical_window_bounds, encode_clipboard_utf16_nul, is_host_or_child_still_focused,
    PhysicalWindowBounds, WindowFocusSnapshot,
};
use super::*;
use crate::hotkeys::DEFAULT_HOTKEY_TOGGLE_RECAP;
use crate::spotlight::{
    compute_capsule_layout, compute_ctx_menu_popup_rect, CapsuleLayoutRequest, Point2, Rect2,
    Size2, CTX_MENU_SHADOW_PAD,
};
use crate::commands::RuntimeCommand;
use crate::state::WifeUiState;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wife_core::output_bus::{OutputBus, OutputEvent, TurnOutputControl};
use wife_i18n::{his, UiKey};

fn fx(key: &str) -> &'static str {
    static FX: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    let val = FX.get_or_init(|| {
        serde_json::from_str(include_str!("../../tests/fixtures/window.json"))
            .expect("valid window fixture json")
    });
    val[key].as_str().expect(key)
}

#[test]
fn embedded_webview_html_bundles_are_pure_ascii_and_non_empty() {
    let cap = String::from_utf8(assemble_capsule_html()).expect("utf8 capsule html");
    let ctx_menu = String::from_utf8(assemble_ctx_menu_html()).expect("utf8 ctx_menu html");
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
    assert!(
        !nebula_block.contains("width: 100%") && !nebula_block.contains("height: 100%"),
        ".nebula-canvas must NOT stretch 100%x100% via CSS during window resize"
    );
    assert!(
        !CAPSULE_HTML_TPL.contains(".ctx-menu") && !CAPSULE_HTML_TPL.contains("id=\"ctxMenu\""),
        "capsule.html must NOT embed .ctx-menu (moved to dedicated ctx_window popup)"
    );
    assert!(
        !CAPSULE_JS.contains("openCtxMenu") && CAPSULE_JS.contains("toggle_ctx_menu"),
        "capsule.js must delegate right-click context menu to Rust popup via toggle_ctx_menu"
    );
    assert!(
        CAPSULE_JS.contains("targetCanvas.style.width = cssWStr")
            && CAPSULE_JS.contains("targetCanvas.style.height = cssHStr")
            && CAPSULE_JS.contains("liveCoreOrigin")
            && CAPSULE_JS.contains("coreInsetRight")
            && CAPSULE_JS.contains("coreInsetBottom")
            && CAPSULE_JS.contains("renderCanvasSync"),
        "capsule.js must lock canvas CSS px to backing store, use invariant edge insets, and redraw synchronously on resize"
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
    assert!(cap.contains("__wifePush"));

    // Dedicated ctx_menu.html assertions: zero backdrop-filter, warm opaque var(--modal-bg),
    // zero flex-shrink clipping on wider locales/hotkeys, exact 5 items + i18n keys.
    assert!(
        !CTX_MENU_HTML_TPL.contains("backdrop-filter"),
        "ctx_menu.html must have zero backdrop-filter blur smear"
    );
    assert!(CTX_MENU_HTML_TPL.contains("var(--modal-bg)"));
    let ctx_body_block = CTX_MENU_HTML_TPL
        .split("\n  body {")
        .nth(1)
        .and_then(|s| s.split('}').next())
        .expect("ctx_menu body css block");
    assert!(
        ctx_body_block.contains("display: block;") && !ctx_body_block.contains("display: flex"),
        "ctx_menu body must use display: block so flex shrink never clips wider locales/hotkeys"
    );
    let ctx_card_block = CTX_MENU_HTML_TPL
        .split(".ctx-menu {")
        .nth(1)
        .and_then(|s| s.split('}').next())
        .expect("ctx-menu css block");
    assert!(
        ctx_card_block.contains("flex-shrink: 0;")
            && ctx_card_block.contains("width: max-content;"),
        ".ctx-menu must lock width: max-content and flex-shrink: 0"
    );
    for act in [
        "data-act=\"type\"",
        "data-act=\"recap\"",
        "data-act=\"thought\"",
        "data-act=\"wake\"",
        "data-act=\"settings\"",
    ] {
        assert!(ctx_menu.contains(act), "ctx_menu bundle missing {act}");
    }
    assert_eq!(
        CTX_MENU_HTML_TPL.matches("class=\"ctx-item\"").count(),
        5,
        "ctx_menu.html must expose exactly 5 single-entry items"
    );
    for key in [
        "spotlight.open_typing",
        "spotlight.close_typing",
        "spotlight.open_recap",
        "spotlight.close_recap",
        "spotlight.show_thought",
        "spotlight.hide_thought",
        "main.wake_her",
        "main.let_her_rest",
        "modal.ctx_all_settings",
    ] {
        assert!(ctx_menu.contains(key), "ctx_menu bundle missing i18n key {key}");
    }
    assert!(!ctx_menu.contains("modal.ctx_type"));
    assert!(!ctx_menu.contains("upload-photo"));
    assert!(ctx_menu.contains("__wifePush"));
    assert!(ctx_menu.is_ascii(), "ctx_menu html bundle must be pure ASCII");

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
        select_hardware_igpu_luid(
            &[hw_dgpu.clone(), warp.clone()],
            &[hw_dgpu.clone(), warp.clone()]
        ),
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
    let bus = OutputBus::new();
    let st = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus, None).unwrap(),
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
    let on = compute_capsule_ex_style_for_mode(base, CapsuleClickThroughMode::Ghost);
    assert_ne!(on & (WS_EX_LAYERED as isize), 0);
    assert_ne!(on & (WS_EX_TRANSPARENT as isize), 0);
    assert_ne!(on & (WS_EX_NOACTIVATE as isize), 0);
    assert_ne!(on & (WS_EX_TOPMOST as isize), 0);

    let off = compute_capsule_ex_style_for_mode(on, CapsuleClickThroughMode::Interactive);
    assert_ne!(
        off & (WS_EX_LAYERED as isize),
        0,
        "WS_EX_LAYERED must remain set when disabling click-through"
    );
    assert_eq!(off & (WS_EX_TRANSPARENT as isize), 0);
    assert_eq!(off & (WS_EX_NOACTIVATE as isize), 0);
    assert_ne!(off & (WS_EX_TOPMOST as isize), 0);

    let back_on = compute_capsule_ex_style_for_mode(off, CapsuleClickThroughMode::Ghost);
    assert_eq!(back_on, on);
}

#[test]
fn encode_clipboard_utf16_nul_preserves_quotes_newlines_and_unicode() {
    let sample = "line1 'single' \"double\"\nline2 \\path\\to\\file";
    let encoded = encode_clipboard_utf16_nul(sample);
    assert_eq!(*encoded.last().unwrap(), 0);
    let decoded = String::from_utf16(&encoded[..encoded.len() - 1]).unwrap();
    assert_eq!(decoded, sample);

    let empty = encode_clipboard_utf16_nul("");
    assert_eq!(empty, vec![0u16]);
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
    let bus = OutputBus::new();
    let st = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
            .unwrap(),
    ));
    attach_bus_listeners(&st);

    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 1,
        delta: fx("thought_coding").into(),
    });
    assert_eq!(st.lock().spotlight.her_inner_thought, fx("thought_coding"));

    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 7,
        delta: fx("thought_water").into(),
    });
    assert_eq!(st.lock().spotlight.her_inner_thought, fx("thought_water"));

    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 8,
        delta: fx("thought_plain").into(),
    });
    assert_eq!(st.lock().spotlight.her_inner_thought, fx("thought_plain"));
    let old = Arc::downgrade(&st);
    drop(st);
    assert!(old.upgrade().is_none());
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 9,
        delta: String::new(),
    });
}

#[test]
fn live_thought_follows_its_turn_even_when_subtitles_are_hidden() {
    let ws = wife_core::TestWorkspace::new("live_thought");
    let root = ws.path();
    let bus = OutputBus::new();
    let view = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
            .unwrap(),
    ));
    attach_bus_listeners(&view);
    view.lock().recent_thoughts.push(crate::state::HumanThoughtEntry {
        id: 1,
        time_label: "00:01".into(),
        trigger_label: "user".into(),
        spoke_label: "yes".into(),
        inner_thought: "H1".into(),
        interpretation: "I1".into(),
        reply_summary: "R1".into(),
        next_seed: "N1".into(),
        raw: "{}".into(),
    });
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 1,
        delta: "H1".into(),
    });
    bus.emit(&OutputEvent::TurnStreamEnded {
        turn_id: 1,
        full_text: "R1".into(),
        voiced: false,
        subtitle_pending: false,
    });
    assert_eq!(view.lock().latest_human_thought_summary().as_deref(), Some("H1"));

    bus.emit(&OutputEvent::TurnStreamEnded {
        turn_id: 2,
        full_text: "R2".into(),
        voiced: false,
        subtitle_pending: false,
    });
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 1,
        delta: "LATE".into(),
    });
    {
        let st = view.lock();
        assert_eq!(st.recent_thoughts[0].inner_thought, "H1");
        assert_eq!(st.latest_human_thought_summary(), None);
        assert_eq!(st.spotlight.her_reply, "R2");
        assert!(st.spotlight.her_interpretation.is_empty());
        assert!(st.spotlight.her_next_seed.is_empty());
    }

    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 2,
        delta: "H2".into(),
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 2,
        text: "R2b".into(),
        kana: None,
        follow_beat: true,
    });
    assert_eq!(view.lock().latest_human_thought_summary().as_deref(), Some("H2"));
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 3,
        delta: String::new(),
    });
    assert_eq!(view.lock().latest_human_thought_summary(), None);
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 3,
        delta: "H3".into(),
    });
    view.lock().policy.reply_subtitles = false;
    bus.emit(&OutputEvent::TurnStarted {
        turn_id: 4,
        control: TurnOutputControl::default(),
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 4,
        text: "R4".into(),
        kana: None,
        follow_beat: false,
    });
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: 3,
        delta: "LATE".into(),
    });
    assert_eq!(view.lock().latest_human_thought_summary(), None);
}

#[test]
fn external_display_suppresses_captions_and_transcripts_until_release() {
    let ws = wife_core::TestWorkspace::new("external_display");
    let root = ws.path();
    let bus = OutputBus::new();
    let view = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
            .unwrap(),
    ));
    attach_bus_listeners(&view);
    for (i, hidden) in [false, true, false].into_iter().enumerate() {
        bus.emit(&OutputEvent::PresentationState {
            payload: json!({"hide_desktop_captions":hidden, "hide_desktop_transcripts":hidden}),
        });
        bus.emit(&OutputEvent::VoiceDelta {
            turn_id: 11 + i as i64,
            text: "A".into(),
            kana: None,
            follow_beat: false,
        });
        bus.emit(&OutputEvent::VoicePartial {
            utterance_id: 1,
            text: "B".into(),
            is_final: false,
            character_id: String::new(),
        });
        let st = view.lock();
        assert_eq!(st.spotlight.her_reply.is_empty(), hidden);
        assert_eq!(st.spotlight.voice_partial.is_empty(), hidden);
    }
}

#[test]
fn only_whole_current_turn_completes_subtitles_and_late_text_expires() {
    let ws = wife_core::TestWorkspace::new("subtitle_order");
    let root = ws.path();
    let bus = OutputBus::new();
    let view = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
            .unwrap(),
    ));
    attach_bus_listeners(&view);
    bus.emit(&OutputEvent::AiSpeaking {
        speaking: true,
        turn_id: Some(11),
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 11,
        text: "A".into(),
        kana: None,
        follow_beat: false,
    });
    bus.emit(&OutputEvent::ReplyAudioDone {
        turn_id: 11,
        delivered_text: "A".into(),
        status: "forwarded".into(),
    });
    bus.emit(&OutputEvent::ReplyAudioDone {
        turn_id: 11,
        delivered_text: "A".into(),
        status: "pending".into(),
    });
    {
        let mut state = view.lock();
        let s = &mut state.spotlight;
        s.tick(Instant::now() + Duration::from_secs(3));
        assert!(s.visible && s.audio_playing && s.is_speaking);
        assert!(s.subtitle_hold_until.is_none());
    }
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 11,
        text: "B".into(),
        kana: None,
        follow_beat: true,
    });
    bus.emit(&OutputEvent::TurnStreamEnded {
        turn_id: 11,
        full_text: "A".into(),
        voiced: true,
        subtitle_pending: false,
    });
    assert_eq!(view.lock().spotlight.her_reply, "B");
    bus.emit(&OutputEvent::AiSpeaking {
        speaking: true,
        turn_id: Some(12),
    });
    bus.emit(&OutputEvent::AiSpeaking {
        speaking: false,
        turn_id: Some(11),
    });
    bus.emit(&OutputEvent::ReplyAudioDone {
        turn_id: 11,
        delivered_text: "B".into(),
        status: "full".into(),
    });
    bus.emit(&OutputEvent::TurnAborted {
        turn_id: 11,
        reason: "late".into(),
    });
    assert!(view.lock().spotlight.audio_playing);
    bus.emit(&OutputEvent::ReplyAudioDone {
        turn_id: 12,
        delivered_text: "LATE".into(),
        status: "full".into(),
    });
    bus.emit(&OutputEvent::TurnStreamEnded {
        turn_id: 12,
        full_text: "LATE".into(),
        voiced: true,
        subtitle_pending: false,
    });
    let mut state = view.lock();
    let s = &mut state.spotlight;
    let until = s.subtitle_hold_until.unwrap();
    assert!(s.visible && !s.is_speaking && !s.audio_playing);
    assert_eq!(s.her_reply, "LATE");
    s.tick(until);
    assert!(s.her_reply.is_empty());
    assert!(!s.is_expanded(crate::spotlight::SubtitleVisibility::ALL));
}

#[test]
fn switching_role_clears_live_fields_and_rejects_old_bus_events() {
    let ws = wife_core::TestWorkspace::new("switch_live_ui");
    let root = ws.path();
    let bus = OutputBus::new();
    let (st_init, _cmd_rx, desktop_tx) = WifeUiState::open_headless_with_channels(
        root.clone(),
        root.join("Wife.exe"),
        None,
        bus.clone(),
        None,
    )
    .unwrap();
    let view = Arc::new(Mutex::new(st_init));
    attach_bus_listeners(&view);
    let old = view.lock().character.id.clone();
    let id = wife_mind::brain::Turn::new("user", "A").id;
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: id,
        delta: "H1".into(),
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: id,
        text: "R1".into(),
        kana: None,
        follow_beat: false,
    });
    bus.emit(&OutputEvent::Notify {
        notice: "voice_pending_confirm".into(),
        payload: json!({"kind":"voice_pending_confirm","character_id":old,"text":"A"}),
    });
    let late = wife_mind::brain::Turn::new("user", "B").id;
    {
        let mut st = view.lock();
        st.spotlight.input_text = "D1".into();
        st.spotlight.last_user_text = "P1".into();
        st.spotlight.set_voice_partial("V1");
        st.spotlight.pinned = true;
        st.new_requirement_input = "Q1".into();
        let mut proj = (*desktop_tx.borrow()).as_ref().clone();
        proj.revision += 1;
        proj.character.id = "SIMB".into();
        let _ = desktop_tx.send(Arc::new(proj));
        assert!(st.sync_from_projection());
        assert_ne!(st.character.id, old);
    }
    bus.emit(&OutputEvent::ThoughtDelta {
        turn_id: late,
        delta: "OLD".into(),
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: late,
        text: "OLD".into(),
        kana: None,
        follow_beat: false,
    });
    bus.emit(&OutputEvent::Notify {
        notice: "voice_pending_confirm".into(),
        payload: json!({"kind":"voice_pending_confirm","character_id":old,"text":"OLD"}),
    });
    bus.emit(&OutputEvent::Notify {
        notice: "voice_partial".into(),
        payload: json!({"kind":"voice_partial","character_id":old,"text":"OLD","final":true}),
    });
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
    let bus = OutputBus::new();
    let (st_init, mut cmd_rx, _desktop_tx) = WifeUiState::open_headless_with_channels(
        root.clone(),
        root.join("Wife.exe"),
        None,
        bus,
        None,
    )
    .unwrap();
    let st = Arc::new(Mutex::new(st_init));

    let repaint_hits = Arc::new(AtomicUsize::new(0));
    let rep_c = Arc::clone(&repaint_hits);

    {
        let mut guard = st.lock();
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
    while cmd_rx.try_recv().is_ok() {}
    let mic = st.lock().policy.mic_enabled;
    (bindings[2].1)();
    assert_eq!(st.lock().config.get_bool("microphone_enabled", mic), !mic);
    let mut saw_mic_patch = false;
    while let Ok(cmd) = cmd_rx.try_recv() {
        if let RuntimeCommand::UpdateConfigPatch { patch, reload_policy: true } = cmd {
            if patch.get("microphone_enabled") == Some(&json!(!mic)) && patch.len() == 1 {
                saw_mic_patch = true;
            }
        }
    }
    assert!(saw_mic_patch, "mic toggle hotkey must emit UpdateConfigPatch");
    assert_eq!(repaint_hits.load(Ordering::SeqCst), 6);
}

#[test]
fn test_zero_native_select_elements_and_glass_dropdowns_mounted() {
    for (name, src) in [
        ("modal.html", MODAL_HTML_TPL),
        ("modal.js", MODAL_JS),
        ("capsule.html", CAPSULE_HTML_TPL),
        ("capsule.js", CAPSULE_JS),
        ("ctx_menu.html", CTX_MENU_HTML_TPL),
        ("ctx_menu.js", CTX_MENU_JS),
    ] {
        assert!(
            !src.to_ascii_lowercase().contains("<select"),
            "{name} must contain zero native <select> elements"
        );
    }
    let expected_ids = [
        "selMic",
        "selOut",
        "selAsrLang",
        "selBrain",
        "selNudgeLevel",
        "selDndStart",
        "selDndEnd",
    ];
    for id in expected_ids {
        assert!(
            MODAL_JS.contains("mountGlassSelect(") && MODAL_JS.contains(&format!("\"{id}\"")),
            "modal.js must mount custom wife-select for {id}"
        );
    }
    assert_eq!(
        MODAL_JS.matches("mountGlassSelect(pane,").count(),
        expected_ids.len(),
        "modal.js must mount only the expected local glass dropdowns"
    );
    assert!(!MODAL_JS.contains("runLocSeg"));
    assert!(!MODAL_JS.contains("data-cperm"));
    assert!(!MODAL_JS.contains("br.manifest_path"));
    assert!(!MODAL_JS.contains("selected_manifest"));
    assert!(!MODAL_JS.contains("manifest_path:"));
    assert!(!MODAL_JS.contains("edHerLang"));
    assert!(!MODAL_JS.contains("wLang"));
    assert!(!MODAL_JS.contains("requirement_presets"));
    assert!(!MODAL_JS.contains("window_title_redacted"));
    assert!(THEME_CSS.contains(".wife-select-menu"));
    assert!(!THEME_CSS.contains(".field-select"));
}

#[test]
fn card_compile_status_bus_notify_reloads_character_and_updates_status() {
    let workspace = wife_core::TestWorkspace::new("win_card_compile_bus");
    let root = workspace.path();
    let bus = OutputBus::new();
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

    let active_char_id = st.lock().character.id.clone();

    // Simulate compiling event
    bus.emit(&OutputEvent::Notify {
        notice: "card_compile_status".into(),
        payload: json!({ "kind": "card_compile_status", "character_id": active_char_id, "status": "compiling" }),
    });
    assert_eq!(
        st.lock().status_message,
        his().text(UiKey::ProfileCardCompiling).as_str()
    );

    // Emit ready event
    bus.emit(&OutputEvent::Notify {
        notice: "card_compile_status".into(),
        payload: json!({ "kind": "card_compile_status", "character_id": active_char_id, "status": "ready" }),
    });
    assert_eq!(
        st.lock().status_message,
        his().text(UiKey::ProfileCardReady).as_str()
    );

    // Failed event updates status cleanly
    bus.emit(&OutputEvent::Notify {
        notice: "card_compile_status".into(),
        payload: json!({ "kind": "card_compile_status", "character_id": active_char_id, "status": "failed" }),
    });
    assert_eq!(
        st.lock().status_message,
        his().text(UiKey::ProfileCardCompileFailed).as_str()
    );
    assert!(notifier_hits.load(Ordering::SeqCst) >= 3);
}

#[test]
fn capsule_resize_meta_and_layout_json_cover_all_quadrants() {
    let meta = parse_capsule_resize_meta(
        r#"{"type":"resize_capsule","width":70,"height":70,"expanded":false}"#,
    );
    assert_eq!(meta.expanded, Some(false));

    let exp = parse_capsule_resize_meta(
        r#"{"type":"resize_capsule","width":380,"height":140,"expanded":true}"#,
    );
    assert_eq!(exp.expanded, Some(true));

    let mon = Rect2::new(0.0, 0.0, 1920.0, 1040.0);
    let br_layout = compute_capsule_layout(
        Point2::new(1846.0, 966.0),
        CapsuleLayoutRequest {
            idle_core_side: 70.0,
            capsule_w: 380.0,
            capsule_h: 220.0,
            expanded: true,
        },
        Some(mon),
    );
    let j = capsule_layout_to_json(&br_layout);
    assert_eq!(j["expand_left"], json!(true));
    assert_eq!(j["expand_up"], json!(true));
    assert_eq!(j["win_w"], json!(br_layout.window_rect.w));
    assert_eq!(j["win_h"], json!(br_layout.window_rect.h));
    assert_eq!(j["core_inset_right"], json!(br_layout.core_inset_right()));
    assert_eq!(j["core_inset_bottom"], json!(br_layout.core_inset_bottom()));
    assert!(j.get("ctx_open").is_none());
    assert!(j.get("ctx_x").is_none());
}

#[test]
fn ctx_menu_state_handles_toggle_focus_loss_and_blur_reopen_debounce() {
    let mut st = CtxMenuState::new();
    let t0 = Instant::now();

    // First toggle opens popup
    assert!(st.toggle_requested(t0));
    assert!(st.open);

    // Premature focus-false before focus-true within grace period does not dismiss
    assert!(!st.on_focus_changed(false, t0 + Duration::from_millis(20)));
    assert!(st.open);

    // Once focused, focus loss immediately dismisses popup
    assert!(!st.on_focus_changed(true, t0 + Duration::from_millis(30)));
    assert!(st.on_focus_changed(false, t0 + Duration::from_millis(40)));
    assert!(!st.open);

    // Immediate right-click toggle within debounce window completes dismissal without bouncing open
    assert!(!st.toggle_requested(t0 + Duration::from_millis(90)));
    assert!(!st.open);

    // Subsequent right-click opens cleanly again
    assert!(st.toggle_requested(t0 + Duration::from_millis(120)));
    assert!(st.open);

    // Confirmed external blur (from WebView2 blur or Tick foreground guard) dismisses and arms debounce
    assert!(st.dismiss_on_external_blur(t0 + Duration::from_millis(140)));
    assert!(!st.open);
    assert!(!st.toggle_requested(t0 + Duration::from_millis(200)));
    assert!(st.toggle_requested(t0 + Duration::from_millis(220)));
    assert!(st.open);

    // Explicit close dismisses cleanly
    assert!(st.close_explicit());
    assert!(!st.open);
}

#[test]
fn mixed_dpi_physical_bounds_and_child_focus_guard_invariants() {
    let logical = Rect2::new(1280.0, 620.0, 256.0, 252.0);
    let phys_100 = compute_physical_window_bounds(logical, 1.0);
    let phys_150 = compute_physical_window_bounds(logical, 1.5);
    assert_eq!(
        phys_100,
        PhysicalWindowBounds {
            x: 1280,
            y: 620,
            w: 256,
            h: 252,
        }
    );
    assert_eq!(
        phys_150,
        PhysicalWindowBounds {
            x: 1920,
            y: 930,
            w: 384,
            h: 378,
        }
    );
    assert_ne!(
        phys_100, phys_150,
        "mixed-DPI scale change (1.0 -> 1.5) must always trigger physical bounds update"
    );

    // Invalidate bounds clears cached physical bounds on DPI transitions
    let mut st = CtxMenuState::new();
    st.applied_phys_bounds = Some(phys_100);
    st.invalidate_bounds();
    assert_eq!(st.applied_phys_bounds, None);

    // Child WebView2 WM_KILLFOCUS guard: stays focused if host is foreground OR child owns focus
    assert!(is_host_or_child_still_focused(WindowFocusSnapshot {
        host_is_foreground: true,
        focus_is_host_or_child: false,
    }));
    assert!(is_host_or_child_still_focused(WindowFocusSnapshot {
        host_is_foreground: false,
        focus_is_host_or_child: true,
    }));
    assert!(is_host_or_child_still_focused(WindowFocusSnapshot {
        host_is_foreground: true,
        focus_is_host_or_child: true,
    }));
    assert!(!is_host_or_child_still_focused(WindowFocusSnapshot {
        host_is_foreground: false,
        focus_is_host_or_child: false,
    }));

    // Structural verification: ctx_window uses direct exclude_window_from_capture (not capsule's memoized bool)
    let shell_src = include_str!("shell.rs");
    assert!(
        shell_src.contains("exclude_window_from_capture(ctx_hwnd)"),
        "ctx_window must call exclude_window_from_capture(ctx_hwnd) directly"
    );
    assert!(
        !shell_src.contains("apply_capture_exclusion(ctx_hwnd)"),
        "ctx_window must not reuse spotlight's single memoized capture_excluded bool"
    );
    assert!(
        CTX_MENU_JS.contains("ctx_menu_blur"),
        "ctx_menu.js must emit ctx_menu_blur on external WebView2 blur"
    );
}

#[test]
fn mixed_dpi_physical_monitor_resolution_prevents_logical_overlap_jump() {
    // Reproduces Primary 1920x1080 @ 1.0x + Right 4K 3840x2160 @ 1.5x:
    // In per-monitor logical space, Monitor 1 is [0, 1920) and Monitor 2 is [1280, 3840),
    // overlapping across logical x in [1280, 1920).
    let mon1 = MonitorWorkArea {
        phys: Rect2::new(0.0, 0.0, 1920.0, 1040.0),
        scale: 1.0,
    };
    let mon2 = MonitorWorkArea {
        phys: Rect2::new(1920.0, 0.0, 3840.0, 2100.0),
        scale: 1.5,
    };
    let monitors = [mon1, mon2];

    // Orb docked at Monitor 2 top-left: physical (1926, 6) -> logical @ 1.5x is (1284, 4, 70, 70).
    let core_logical = Rect2::new(1284.0, 4.0, 70.0, 70.0);
    let target_mon =
        resolve_monitor_logical_for_rect(core_logical, 1.5, &monitors).expect("matched mon2");
    assert_eq!(
        target_mon,
        Rect2::new(1280.0, 0.0, 2560.0, 1400.0),
        "must match Monitor 2 in physical virtual-screen space without falling back to Monitor 1"
    );

    let menu_sz = Size2::new(232.0, 228.0);
    let pad = CTX_MENU_SHADOW_PAD;
    let popup_logical = compute_ctx_menu_popup_rect(core_logical, menu_sz, pad, Some(target_mon));
    let popup_phys = compute_physical_window_bounds(popup_logical, 1.5);
    let vis_phys_x = popup_phys.x + (pad as f64 * 1.5).round() as i32;
    let vis_phys_right = vis_phys_x + (menu_sz.w as f64 * 1.5).round() as i32;

    // Visible menu MUST open rightward on Monitor 2 (strictly >= 1920 and <= 5760), NEVER jumping onto Monitor 1!
    assert!(
        vis_phys_x >= 1920 && vis_phys_right <= 5760,
        "popup jumped off Monitor 2: vis_phys_x={vis_phys_x}, vis_phys_right={vis_phys_right}"
    );
    assert!(
        vis_phys_x > 1926 + (70.0 * 1.5) as i32,
        "popup must open rightward of Monitor 2 top-left orb"
    );

    // Capsule layout on Monitor 2 top-left also stays strictly expand_left=false, expand_up=false.
    let cap_layout = compute_capsule_layout(
        Point2::new(1284.0, 4.0),
        CapsuleLayoutRequest {
            idle_core_side: 70.0,
            capsule_w: 380.0,
            capsule_h: 160.0,
            expanded: true,
        },
        Some(target_mon),
    );
    assert!(!cap_layout.direction.expand_left);
    assert!(!cap_layout.direction.expand_up);
    assert!((cap_layout.core_screen.x - 1284.0).abs() < 0.01);
}

#[test]
fn deferred_dpi_reapply_composes_transitions_and_skips_rescale_while_dragging() {
    let mut pending = PendingDpiReapply::default();

    // While drag_active is true, capsule scale change MUST NOT queue rescale_capsule_for_dpi
    assert!(!pending.is_pending());
    assert!(!pending.record_capsule_scale_change(1.0, 1.5, true));
    assert_eq!(pending.capsule_transition, None);
    assert!(!pending.is_pending());

    // When not dragging, consecutive DPI transitions compose preserving original old_scale
    assert!(pending.record_capsule_scale_change(1.0, 1.25, false));
    assert!(pending.is_pending());
    assert!(pending.record_capsule_scale_change(1.25, 1.5, false));
    assert_eq!(pending.capsule_transition, Some((1.0, 1.5)));

    // Hidden ctx_window does not queue ctx reposition; open ctx_window does
    assert!(!pending.record_ctx_scale_change(false));
    assert!(!pending.ctx_reposition);
    assert!(pending.record_ctx_scale_change(true));
    assert!(pending.ctx_reposition);
    assert!(pending.is_pending());

    // If an earlier IPC recompute drains capsule_transition ahead of ReapplyAfterDpiChange,
    // subsequent ReapplyAfterDpiChange sees None (zero double-shrink!) while preserving ctx_reposition.
    assert_eq!(pending.take_capsule_transition(), Some((1.0, 1.5)));
    assert_eq!(pending.take_capsule_transition(), None);
    assert!(pending.is_pending());

    // take() drains remaining ctx_reposition cleanly and resets state
    let drained = pending.take();
    assert_eq!(drained.capsule_transition, None);
    assert!(drained.ctx_reposition);
    assert!(!pending.is_pending());
    assert_eq!(pending, PendingDpiReapply::default());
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
    assert!(!cap.contains(".ctx-menu"));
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
        cap.contains("expandedNeedsShrink") && cap.contains("recap-drawer open"),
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
    };
    sync_request_for_idle_side(&mut collapsing, 80.0);
    assert_eq!(collapsing.capsule_w, 380.0);
    assert_eq!(collapsing.capsule_h, 160.0);
}

#[test]
fn desktop_shell_drops_webviews_before_windows_and_implements_drop() {
    let shell_src = include_str!("shell.rs");
    let struct_body = shell_src
        .split("struct DesktopShell {")
        .nth(1)
        .and_then(|s| s.split("\n}").next())
        .expect("DesktopShell struct definition");

    let field_pos = |name: &str| {
        struct_body
            .find(name)
            .unwrap_or_else(|| panic!("DesktopShell missing field {name}"))
    };
    let webviews = [
        field_pos("ctx_webview:"),
        field_pos("modal_webview:"),
        field_pos("capsule_webview:"),
    ];
    let windows = [
        field_pos("ctx_window:"),
        field_pos("modal_window:"),
        field_pos("capsule_window:"),
    ];
    let web_ctx = field_pos("_keep_web_context:");

    let last_webview = *webviews.iter().max().unwrap();
    let first_window = *windows.iter().min().unwrap();
    let last_window = *windows.iter().max().unwrap();
    assert!(
        last_webview < first_window,
        "RFC 1857 drop order: all WebView2 controllers must be declared before host HWNDs"
    );
    assert!(
        last_window < web_ctx,
        "RFC 1857 drop order: _keep_web_context must be declared after all WebView2s and host HWNDs"
    );
    assert!(
        shell_src.contains("impl Drop for DesktopShell")
            && shell_src.contains("self.teardown_windows_and_services();"),
        "DesktopShell must implement Drop calling idempotent teardown_windows_and_services()"
    );
}

#[test]
fn double_beat_turn_stream_ended_finalizes_spotlight_with_follow_beat_text() {
    let ws = wife_core::TestWorkspace::new("double_beat_finalize");
    let root = ws.path();
    let bus = OutputBus::new();
    let view = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
            .unwrap(),
    ));
    attach_bus_listeners(&view);

    bus.emit(&OutputEvent::TurnStarted {
        turn_id: 42,
        control: wife_core::output_bus::TurnOutputControl {
            emotion: "warm".into(),
            route: wife_core::output_bus::OutputRoute::new("desktop", "desktop"),
            voiced: false,
            proactive: false,
            input_is_text: true,
        },
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 42,
        text: "First beat.".into(),
        kana: None,
        follow_beat: false,
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 42,
        text: "Second beat.".into(),
        kana: None,
        follow_beat: true,
    });
    assert!(view.lock().spotlight.showing_follow_beat);
    assert!(view.lock().spotlight.subtitle_hold_until.is_none());

    bus.emit(&OutputEvent::TurnStreamEnded {
        turn_id: 42,
        full_text: "First beat. Second beat.".into(),
        voiced: false,
        subtitle_pending: false,
    });
    let st = view.lock();
    assert_eq!(st.spotlight.her_reply, "Second beat.");
    assert!(
        st.spotlight.subtitle_hold_until.is_some(),
        "BeatMode::Double TurnStreamEnded with subtitle_pending=false must finalize spotlight"
    );
}

#[test]
fn voice_final_and_pending_confirm_preserve_unsure_and_character_guard() {
    let ws = wife_core::TestWorkspace::new("voice_final_unsure_guard");
    let root = ws.path();
    let bus = OutputBus::new();
    let view = Arc::new(Mutex::new(
        WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
            .unwrap(),
    ));
    attach_bus_listeners(&view);
    let active_char = view.lock().character.id.clone();

    // Wrong character_id must be rejected by both VoicePendingConfirm and VoicePartial.
    bus.emit(&OutputEvent::VoicePendingConfirm {
        utterance_id: 7,
        text: "stale".into(),
        unsure: true,
        character_id: "other-character".into(),
    });
    assert!(view.lock().spotlight.pending_voice.is_none());

    bus.emit(&OutputEvent::VoicePendingConfirm {
        utterance_id: 8,
        text: "did you mean this?".into(),
        unsure: true,
        character_id: active_char.clone(),
    });
    {
        let st = view.lock();
        let pv = st.spotlight.pending_voice.as_ref().expect("pending_voice set");
        assert_eq!(pv.text, "did you mean this?");
        assert!(pv.unsure, "VoicePendingConfirm must preserve unsure=true");
    }

    // Both typed VoicePartial(is_final=true) and Notify("voice_final") must update spotlight
    // and enforce character_id guard.
    bus.emit(&OutputEvent::Notify {
        notice: "voice_final".into(),
        payload: json!({
            "text": "wrong char final",
            "utterance_id": 9,
            "final": true,
            "character_id": "other-character",
            "show_subtitle": true
        }),
    });
    assert!(view.lock().spotlight.voice_partial.is_empty());

    bus.emit(&OutputEvent::Notify {
        notice: "voice_final".into(),
        payload: json!({
            "text": "hello via notify voice_final",
            "utterance_id": 10,
            "final": true,
            "character_id": active_char.clone(),
            "show_subtitle": true
        }),
    });
    assert_eq!(
        view.lock().spotlight.voice_partial,
        "hello via notify voice_final"
    );

    bus.emit(&OutputEvent::VoicePartial {
        utterance_id: 11,
        text: "hello via typed final".into(),
        is_final: true,
        character_id: active_char,
    });
    assert_eq!(
        view.lock().spotlight.voice_partial,
        "hello via typed final"
    );
}

#[test]
fn foreground_restore_guard_and_tracker_protect_self_and_invalid_hwnds() {
    use super::controller::PreviousForegroundTracker;
    use super::win32_host::{should_restore_foreground_hwnd, ForegroundRestoreGuard};

    assert!(!should_restore_foreground_hwnd(ForegroundRestoreGuard {
        prev_hwnd: 0,
        self_hwnd: 100,
        is_valid_window: true,
        is_child_of_self: false,
    }));
    assert!(!should_restore_foreground_hwnd(ForegroundRestoreGuard {
        prev_hwnd: 100,
        self_hwnd: 100,
        is_valid_window: true,
        is_child_of_self: false,
    }));
    assert!(!should_restore_foreground_hwnd(ForegroundRestoreGuard {
        prev_hwnd: 200,
        self_hwnd: 100,
        is_valid_window: false,
        is_child_of_self: false,
    }));
    assert!(!should_restore_foreground_hwnd(ForegroundRestoreGuard {
        prev_hwnd: 200,
        self_hwnd: 100,
        is_valid_window: true,
        is_child_of_self: true,
    }));
    assert!(should_restore_foreground_hwnd(ForegroundRestoreGuard {
        prev_hwnd: 200,
        self_hwnd: 100,
        is_valid_window: true,
        is_child_of_self: false,
    }));

    let mut tracker = PreviousForegroundTracker::default();
    tracker.capture(Some(0));
    assert_eq!(tracker.take(), None);
    tracker.capture(Some(999));
    assert_eq!(tracker.take(), Some(999));
    assert_eq!(tracker.take(), None);
    tracker.capture(Some(777));
    tracker.clear();
    assert_eq!(tracker.take(), None);
}
