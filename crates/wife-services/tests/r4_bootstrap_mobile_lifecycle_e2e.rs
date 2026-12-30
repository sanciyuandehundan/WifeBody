//! End-to-end tests proving R4 #1-wiring, #5-wiring, #7, #9, #10, and #12 fixes:
//! - R4 #1 & #12: `PreferenceSettingsWorker` wired into `CharacterSession` startup sweep & live
//!   `db.set_requirement_changed` wakeups, and `CharacterSession::stop()` clears
//!   `db.set_requirement_changed(None)` so writes to `old_db` NEVER mutate `PolicyAuthority`.
//! - R4 #5: `ToolDispatcher` wired with live `PerceptionWatcher::game_target` provider AND
//!   `ToolContext::show_her_pc` posting `OutputEvent::Notify("open_her_pc")` (fail-closed on policy).
//! - R4 #7: `DirectMobileHostSink::on_telemetry` & `on_head_pose` enforce `PolicyAuthority`
//!   per domain fail-closed, AND canonical `"focus_mode"` passes cleanly through
//!   `wife_mobile::bridge::sanitize_life_state` into `MobileSense` (`PhoneStateKind::Focused`).
//! - R4 #9: `registered_addons` from `wife_config.json` are passed into `discover_addons` &
//!   `start_background_addons` at bootstrap.
//! - R4 #10: `audio_input_device` is wired at boot AND live-updated via `reload_policy()` ->
//!   `MicVoiceSense::set_input_device`, rebinding capture cleanly.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};
use wife_core::character::CHARACTER_SCHEMA_VERSION;
use wife_core::config::{SharedListenerHeadPose, WifeConfig};
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent, OutputEventKind};
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
use wife_mind::db::Database;
use wife_mind::policy::{
    CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority, Settings,
};
use wife_mind::slots::{PhoneStateKind, SenseSlotId, SlotValue};
use wife_mobile::bridge::{sanitize_life_state, MobileHostSink};
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::drivers::wasapi_in::AudioCaptureSource;
use wife_services::models::traits::AsrEngine;
use wife_services::outputs::addons::auth::AddonAuth;
use wife_services::outputs::tools::tool_dispatcher::ToolInvocation;
use wife_services::senses::mic_voice::{
    AsrBackend, MicVoiceConfig, MicVoiceEngines, MicVoicePaths, MicVoiceSense,
};
use wife_services::senses::mobile::{DirectMobileHostSink, MobileSense};
use wife_services::senses::world_state::LiveWorld;
use wife_services::senses::SenseSocket;

struct QueueBrain {
    aux_replies: Mutex<VecDeque<String>>,
    aux_calls: AtomicUsize,
}

impl QueueBrain {
    fn new(replies: Vec<&str>) -> Self {
        Self {
            aux_replies: Mutex::new(replies.into_iter().map(str::to_string).collect()),
            aux_calls: AtomicUsize::new(0),
        }
    }

    fn aux_calls(&self) -> usize {
        self.aux_calls.load(Ordering::Acquire)
    }
}

impl BrainClient for QueueBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_piece("ok");
        Ok(())
    }

    fn adapter_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.aux_calls.fetch_add(1, Ordering::AcqRel);
        if let Some(reply) = self.aux_replies.lock().pop_front() {
            Ok(reply)
        } else {
            Ok(json!({
                "settings": {},
                "her_text": "keep default behavior",
                "needs_review": false
            })
            .to_string())
        }
    }

    fn base_call(
        &self,
        req: &AuxRequest,
        cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.adapter_call(req, cancel)
    }
}

struct StubAsr;

impl AsrEngine for StubAsr {
    fn transcribe_pcm16k(&self, _pcm16k: &[f32]) -> Result<String> {
        Ok(String::new())
    }
}

struct RecordingCapture {
    name: String,
    stopped: Arc<AtomicUsize>,
}

impl AudioCaptureSource for RecordingCapture {
    fn sample_rate(&self) -> u32 {
        16_000
    }

    fn channels(&self) -> u16 {
        1
    }

    fn device_name(&self) -> &str {
        &self.name
    }

    fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
        std::thread::sleep(Duration::from_millis(10));
        Ok(None)
    }

    fn stop(&mut self) {
        self.stopped.fetch_add(1, Ordering::AcqRel);
    }
}

fn setup_workspace(tag: &str) -> (wife_core::TestWorkspace, AppHome, String) {
    let ws = wife_core::TestWorkspace::new(tag);
    let home = AppHome::from_root(&ws.path());
    home.bootstrap().expect("bootstrap home");
    let profile_path = write_test_character(&home, "Wife");
    let char_id = profile_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("Wife")
        .to_string();
    (ws, home, char_id)
}

fn write_test_character(home: &AppHome, name: &str) -> std::path::PathBuf {
    let dir = home.characters_dir().join(name);
    std::fs::create_dir_all(&dir).expect("create test char dir");
    let profile = json!({
        "schema_version": CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "runtime_persona": {
            "character_name": name,
            "husband_address": "you"
        }
    });
    let path = dir.join("character_profile.json");
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&profile).expect("serialize test profile"),
    )
    .expect("write test profile");
    path
}

fn write_alt_character(home: &AppHome, name: &str) {
    let _ = write_test_character(home, name);
}

#[test]
fn bootstrap_wires_preference_worker_stop_detach_tools_addons_and_input_device() {
    let (_ws, home, char_id) = setup_workspace("r4_e2e_bootstrap_spine");
    write_alt_character(&home, "Hana");

    // Pre-seed a Pending preference row in the initial character DB to prove startup sweep.
    let init_db_path = home
        .characters_dir()
        .join(&char_id)
        .join("state")
        .join("wife.db");
    {
        let db = Database::open(&init_db_path).expect("open preseed db");
        assert!(db.add_preference("Do not look at my screen", None, None, None));
    }

    // Create an external registered addon outside `addons/` and configure audio_input_device.
    let ext_addon_dir = home.root().join("external_addons").join("ext_demo");
    std::fs::create_dir_all(&ext_addon_dir).expect("create ext addon dir");
    std::fs::write(
        ext_addon_dir.join("wife-addon.json"),
        serde_json::to_string_pretty(&json!({
            "addon_id": "ext-demo-addon",
            "name": "External Demo Addon",
            "settings": { "entrypoint": "settings.exe" }
        }))
        .expect("serialize manifest"),
    )
    .expect("write manifest");

    let mut cfg = WifeConfig::load(home.root(), None).expect("load config");
    cfg.values.insert(
        "registered_addons".into(),
        json!(["external_addons/ext_demo"]),
    );
    cfg.values
        .insert("audio_input_device".into(), json!("Studio Mic A"));
    cfg.values.insert("mobile_enabled".into(), json!(false));
    cfg.save().expect("save config");

    let brain = Arc::new(QueueBrain::new(vec![
        // 1. Startup sweep disables sees_screen
        &json!({
            "settings": { "sees_screen": false },
            "her_text": "do not peek at his screen",
            "needs_review": false
        })
        .to_string(),
        // 2. Live requirement disables camera_enabled
        &json!({
            "settings": { "camera_enabled": false },
            "her_text": "keep camera turned off",
            "needs_review": false
        })
        .to_string(),
    ]));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("build tokio runtime");
    let bus = OutputBus::new();
    bus.start();

    let notices = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let notices_sub = Arc::clone(&notices);
    let sub_id = bus.subscribe_kinds(
        &[OutputEventKind::Notify],
        Arc::new(move |ev| {
            if let OutputEvent::Notify { notice, payload } = ev {
                notices_sub.lock().push((notice.clone(), payload.clone()));
            }
        }),
    );

    let runtime = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: home.root().to_path_buf(),
            character_id: Some(char_id.clone()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: rt.handle().clone(),
            output_bus: Some(bus.clone()),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap runtime");

    // R4 #9: external registered addon must have been discovered and token-provisioned.
    let addon_port = runtime.bound_addon_addr().port();
    let cred_path = AddonAuth::credential_path(home.root(), addon_port, "ext-demo-addon");
    assert!(
        cred_path.is_file(),
        "registered_addons must be discovered and provisioned at bootstrap: {}",
        cred_path.display()
    );
    let provisioned_token = std::fs::read_to_string(&cred_path)
        .expect("read provisioned token")
        .trim()
        .to_string();
    assert!(
        runtime
            .host
            .addon
            .auth()
            .authenticate("ext-demo-addon", &provisioned_token),
        "provisioned token for registered addon must authenticate cleanly"
    );

    // R4 #10 (boot): audio_input_device wired into MicVoiceSense at startup.
    let session = runtime.session();
    assert_eq!(
        session.mic_voice.input_device().as_deref(),
        Some("Studio Mic A")
    );

    // R4 #1 (startup sweep): Pending preference translates automatically to Ready and updates policy.
    let deadline = Instant::now() + Duration::from_secs(4);
    while runtime.host.policy.snapshot().preferences.sees_screen && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        !runtime.host.policy.snapshot().preferences.sees_screen,
        "startup sweep must translate Pending preference and update PolicyAuthority"
    );
    assert!(brain.aux_calls() >= 1);

    // R4 #1 (live wakeup): adding a new preference wakes PreferenceSettingsWorker immediately.
    assert!(session
        .db
        .add_preference("Turn off camera please", None, None, None));
    let deadline2 = Instant::now() + Duration::from_secs(4);
    while runtime.host.policy.snapshot().preferences.camera_enabled && Instant::now() < deadline2 {
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        !runtime.host.policy.snapshot().preferences.camera_enabled,
        "live requirement change must wake PreferenceSettingsWorker and update PolicyAuthority"
    );
    let deadline_notice = Instant::now() + Duration::from_secs(2);
    while !notices
        .lock()
        .iter()
        .any(|(n, _)| n == "requirement_resolved")
        && Instant::now() < deadline_notice
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        notices
            .lock()
            .iter()
            .any(|(n, p)| n == "requirement_resolved" && p["ok"] == true),
        "PreferenceSettingsWorker on_updated must emit requirement_resolved on OutputBus"
    );

    // R4 #5 (game_target_provider): wired from live PerceptionWatcher (fail-closed when no game).
    let eff_prefs = runtime.host.policy.snapshot().preferences.clone();
    let game_err = session
        .tool_registry
        .execute(&ToolInvocation {
            tool_name: "game_key".into(),
            args: json!({ "key": "space", "mode": "tap" }),
            turn_id: 1,
            policy: eff_prefs.clone(),
        })
        .expect_err("game_key must fail closed when no foreground game is active");
    assert!(
        game_err
            .to_string()
            .contains("foreground game target is not confirmed"),
        "expected live game target rejection, got: {game_err:#}"
    );

    // R4 #5 (show_her_pc): wired to emit open_her_pc Notify event on OutputBus.
    let show_res = session
        .tool_registry
        .execute(&ToolInvocation {
            tool_name: "show_her_window".into(),
            args: json!({ "window_id": "her_pc" }),
            turn_id: 2,
            policy: eff_prefs,
        })
        .expect("show_her_window(her_pc) must succeed when policy allows");
    assert!(show_res.ok);
    let deadline_her_pc = Instant::now() + Duration::from_secs(2);
    while !notices.lock().iter().any(|(n, _)| n == "open_her_pc")
        && Instant::now() < deadline_her_pc
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        notices
            .lock()
            .iter()
            .any(|(n, p)| n == "open_her_pc" && p["character_id"] == char_id),
        "show_her_pc must emit open_her_pc Notify for the active character"
    );

    // R4 #10 (reload_policy): updating audio_input_device in config rebinds MicVoiceSense.
    let mut cfg2 = WifeConfig::load(home.root(), None).expect("reload config");
    cfg2.values
        .insert("audio_input_device".into(), json!("USB Headset B"));
    cfg2.save().expect("save updated input device");
    runtime.reload_policy().expect("reload_policy succeeds");
    assert_eq!(
        session.mic_voice.input_device().as_deref(),
        Some("USB Headset B")
    );

    // R4 #12: CharacterSession::stop() clears old_db.set_requirement_changed(None) so late
    // writes on old_db NEVER mutate the newly active character's PolicyAuthority.
    let old_db = Arc::clone(&session.db);
    let switched = runtime
        .switch_character("Hana")
        .expect("switch_character to Hana");
    assert_eq!(switched.id, "Hana");
    assert!(
        runtime.host.policy.snapshot().preferences.sees_screen,
        "fresh character Hana must start with sees_screen=true"
    );
    assert!(
        runtime.host.policy.snapshot().preferences.camera_enabled,
        "fresh character Hana must start with camera_enabled=true"
    );

    // Mutate old_db directly after old session stopped: must NOT touch active PolicyAuthority!
    assert!(old_db.add_preference("Late rogue rule on old db", None, None, None));
    let late_rows = old_db.active_preferences();
    let late_row = late_rows
        .iter()
        .find(|r| r.content == "Late rogue rule on old db")
        .expect("late row present in old_db");
    let disable_proactive = Settings::parse(json!({ "proactive_enabled": false })).unwrap();
    assert!(old_db.finish_settings(late_row, Some(&disable_proactive)));
    old_db.request_settings();
    std::thread::sleep(Duration::from_millis(80));
    assert!(
        runtime.host.policy.snapshot().preferences.proactive_enabled,
        "writes on old_db after CharacterSession::stop() must NEVER mutate PolicyAuthority"
    );
    assert!(
        runtime.host.policy.snapshot().preferences.sees_screen,
        "old_db overrides must NEVER leak onto new character PolicyAuthority"
    );

    bus.unsubscribe(sub_id);
    runtime.stop();
    bus.stop();
    rt.shutdown_timeout(Duration::from_secs(2));
}

#[tokio::test]
async fn direct_mobile_host_sink_enforces_policy_domains_and_canonical_focus_mode() {
    let world = Arc::new(LiveWorld::new());
    let head_pose = Arc::new(SharedListenerHeadPose::new());
    let mobile_sense = Arc::new(MobileSense::new(
        Arc::clone(&world),
        Some(Arc::clone(&head_pose)),
    ));
    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy {
            heart_rate: false,
            health_sleep: false,
            motion_activity: false,
            device_state: false,
            location_enabled: false,
            ..Default::default()
        },
        CharacterPolicyOverrides::default(),
    ));
    let sink = DirectMobileHostSink::new();
    sink.bind_session(None, Some(Arc::clone(&mobile_sense)), Some(Arc::clone(&policy)));

    // 1. All domains revoked -> rejected with accepted == false and 0 mutation to MobileSense/HeadPose.
    let hr_res = sink
        .on_telemetry(
            "peer1".into(),
            "biometrics",
            json!({ "bpm": 112.0, "baseline_bpm": 68.0 }),
        )
        .await
        .expect("biometrics returns Ok");
    assert_eq!(hr_res["accepted"], json!(false));
    assert_eq!(world.snapshot_sense_slots().slot(SenseSlotId::Hr).revision, 0);

    let health_res = sink
        .on_telemetry(
            "peer1".into(),
            "health",
            json!({ "sleep": { "hours": 7.5, "night_key": "2026-12-30" } }),
        )
        .await
        .expect("health returns Ok");
    assert_eq!(health_res["accepted"], json!(false));
    assert_eq!(
        world
            .snapshot_sense_slots()
            .slot(SenseSlotId::SleepRest)
            .revision,
        0
    );

    let life_res = sink
        .on_telemetry(
            "peer1".into(),
            "life_state",
            json!({
                "motion": { "activity": "walking" },
                "device": { "focus_mode": true },
                "location": { "moving_away_m": 500.0 }
            }),
        )
        .await
        .expect("life_state returns Ok");
    assert_eq!(life_res["accepted"], json!(false));
    assert_eq!(
        world
            .snapshot_sense_slots()
            .slot(SenseSlotId::PhonePowerFocus)
            .revision,
        0
    );
    assert_eq!(
        world.snapshot_sense_slots().slot(SenseSlotId::Motion).revision,
        0
    );

    sink.on_head_pose("peer1".into(), 25.0, -5.0, 2.0, 1_700_000_000_000);
    assert!(
        head_pose.load_fresh(1_700_000_000_000, 10_000).is_none(),
        "revoked motion_activity must block on_head_pose mutations"
    );

    // 2. Enable device_state ONLY -> mixed life_state strips motion/location/device.head_pose
    //    while canonical `focus_mode` flows cleanly through bridge sanitize_life_state -> MobileSense!
    policy.update_hardware(HardwareMasterPolicy {
        heart_rate: false,
        health_sleep: false,
        motion_activity: false,
        device_state: true,
        location_enabled: false,
        ..Default::default()
    });
    let raw_life = json!({
        "ts": 1_770_000_123.0,
        "motion": { "activity": "running" },
        "device": {
            "focus_mode": true,
            "head_pose": { "yaw_deg": 40.0, "pitch_deg": 1.0, "roll_deg": 0.0, "at_ms": 1_770_000_123_000u64 }
        },
        "location": { "lat": 35.68, "lon": 139.76, "moving_away_m": 600.0 }
    });
    let cleaned = sanitize_life_state(&raw_life).expect("sanitize_life_state preserves focus_mode");
    assert_eq!(cleaned["device"]["focus_mode"], json!(true));

    let mixed_res = sink
        .on_telemetry("peer1".into(), "life_state", cleaned)
        .await
        .expect("mixed life_state returns Ok");
    assert_eq!(mixed_res["accepted"], json!(true));

    let slots = world.snapshot_sense_slots();
    assert_eq!(
        world.get_sense_value(SenseSlotId::PhonePowerFocus, 1_770_000_125.0),
        Some(SlotValue::PhonePowerFocus(PhoneStateKind::Focused)),
        "canonical focus_mode must populate PhonePowerFocus::Focused"
    );
    assert_eq!(
        slots.slot(SenseSlotId::Motion).revision,
        0,
        "revoked motion section must be stripped before ingest"
    );
    assert_eq!(
        slots.slot(SenseSlotId::MovingAway).revision,
        0,
        "revoked location section must be stripped before ingest"
    );
    assert!(
        head_pose.load_fresh(1_770_000_123_000, 10_000).is_none(),
        "revoked motion_activity must also strip nested device.head_pose"
    );

    // 3. Re-enabling motion_activity allows on_head_pose cleanly.
    policy.update_hardware(HardwareMasterPolicy {
        motion_activity: true,
        ..Default::default()
    });
    sink.on_head_pose("peer1".into(), 18.5, -2.0, 1.0, 1_770_000_200_000);
    let pose = head_pose
        .load_fresh(1_770_000_200_000, 10_000)
        .expect("enabled motion_activity must update SharedListenerHeadPose");
    assert!((pose.yaw_deg - 18.5).abs() < 1e-3);
}

#[test]
fn mic_voice_set_input_device_updates_active_device_and_rebinds_capture_loop() {
    let world = Arc::new(LiveWorld::new());
    let opened_devices = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let stop_count = Arc::new(AtomicUsize::new(0));
    let opened_c = Arc::clone(&opened_devices);
    let stopped_c = Arc::clone(&stop_count);

    let sense = MicVoiceSense::with_config(
        world,
        MicVoiceEngines {
            asr: Some(AsrBackend::Generic(Arc::new(StubAsr))),
            ..Default::default()
        },
        MicVoiceConfig {
            paths: MicVoicePaths {
                preferred_device: Some("Mic Alpha".into()),
                ..Default::default()
            },
            source_factory: Some(Arc::new(move |dev: Option<&str>| {
                opened_c.lock().push(dev.map(str::to_string));
                Ok(Box::new(RecordingCapture {
                    name: dev.unwrap_or("default").to_string(),
                    stopped: Arc::clone(&stopped_c),
                }))
            })),
            ..Default::default()
        },
    );

    assert_eq!(sense.input_device().as_deref(), Some("Mic Alpha"));
    sense.start().expect("start mic sense");

    let d1 = Instant::now() + Duration::from_secs(2);
    while opened_devices.lock().is_empty() && Instant::now() < d1 {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(opened_devices.lock().as_slice(), &[Some("Mic Alpha".into())]);

    sense.set_input_device(Some("Mic Beta".into()));
    assert_eq!(sense.input_device().as_deref(), Some("Mic Beta"));

    let d2 = Instant::now() + Duration::from_secs(2);
    while opened_devices.lock().len() < 2 && Instant::now() < d2 {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        opened_devices.lock().as_slice(),
        &[Some("Mic Alpha".into()), Some("Mic Beta".into())]
    );
    assert!(
        stop_count.load(Ordering::Acquire) >= 1,
        "previous capture source must be stopped before rebinding"
    );

    // Clearing device falls back to None (OS default) cleanly.
    sense.set_input_device(Some("   ".into()));
    assert_eq!(sense.input_device(), None);
    let d3 = Instant::now() + Duration::from_secs(2);
    while opened_devices.lock().len() < 3 && Instant::now() < d3 {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(opened_devices.lock().last(), Some(&None));

    sense.stop();
}
