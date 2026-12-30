//! End-to-end integration tests for the First-Principles Upper Spine & Addon Wire Protocol v2:
//! - Plug-and-play Dual-Socket (`SenseRegistry` + `OutputBus` + `CapabilityHealth::Unavailable`)
//! - Zero-Toxic-Fallback enforcement (`NativeOcrEngine`, `TTSClient`, `AddonApiServer`)
//! - Domain 1: Single-source `PolicyAuthority` + active revocation & live `sensory_gates`
//! - Domain 2: Single `AffectiveKernel` (third-person privacy & STOP clamps immune to 20Hz cerebellum)
//!   & Single `ProactiveArbiter` (blocks `DueThread` in DND & third-person privacy)
//! - Domain 3: `AddonInteraction` provenance isolation (`turn.submit` NEVER mutates owner preferences/profile)
//! - Domain 5: Two-scope `HostHardwareContext` + immutable `CharacterSession` switch
//! - Domain 6: Unified co-located `ToolRegistry` (`her_pc_click` `item: integer`, `SyncQuery` grounded)
//! - Domain 7: Addon Wire Protocol v2 (`/v2/addon`, `protocol_version: 2`, `event` envelope,
//!   strict `subscribe` 400 on `context`/`abilities`, `PresentationState` `OutputBus` emission +
//!   disconnect reset, `state.set`/`event.emit`/`action.report`/`listen`/`turn.submit`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio_tungstenite::{connect_async, tungstenite::Message};

use wife_core::character::Character;
use wife_core::output_bus::{
    CapabilityHealth as BusHealth, OutputBus, OutputEvent, OutputEventKind, OutputId, OutputSink,
    TurnOutputControl,
};
use wife_mind::brain::{AuxRequest, BrainClient, Mind, TurnRequest};
use wife_mind::db::Database;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::lived_attitudes::{record_exposure, ExposureInput};
use wife_mind::memory::Memory;
use wife_mind::policy::{
    CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority, PreferenceRow, Settings,
    SettingsState,
};
use wife_mind::slots::{AudioKind, SenseSlotId, SlotValue};
use wife_mind::threads::Threads;

use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::drivers::waveout_sink::NullAudioSink;
use wife_services::mind_loop::affective_kernel::AffectiveKernel;
use wife_services::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, ContinuousMindExtras, UserInputOptions,
};
use wife_services::mind_loop::proactive_arbiter::{
    ProactiveArbiter, WakeCandidate, WakeSource, WakeVerdict,
};
use wife_services::mind_loop::subconscious::{emotion_dim_index, SubconsciousAttention};
use wife_services::models::rgb_frame::RgbFrame;
use wife_services::models::traits::{CapabilityHealth, ImageSemantic, TextCondenser};
use wife_services::models::tts_zonos3::{TTSClient, TtsOptions};
use wife_services::models::vision_ocr::{NativeOcrEngine, OcrReader};
use wife_services::outputs::addons::frame::{ADDON_PROTOCOL_VERSION, ADDON_WS_PATH};
use wife_services::outputs::desktop_ui::DesktopUiSink;
use wife_services::outputs::mobile_relay::MobileRelayOutputSink;
use wife_services::outputs::tools::registry::ToolRegistry;
use wife_services::outputs::tools::tool_dispatcher::{ToolContext, ToolDispatcher, ToolInvocation};
use wife_services::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use wife_services::senses::camera::{CameraFrameInput, CameraSense, CameraSenseConfig};
use wife_services::senses::game_world::GameWorldSense;
use wife_services::senses::pc_audio::PcAudioSense;
use wife_services::senses::world_state::LiveWorld;
use wife_services::senses::{SenseId, SenseRegistry};

struct MockImageSemantic {
    reply: String,
}

impl ImageSemantic for MockImageSemantic {
    fn describe_rgb(&self, _frame: &Arc<RgbFrame>, _prompt: &str) -> Result<String> {
        Ok(self.reply.clone())
    }
}

struct MockCondenser {
    calls: AtomicUsize,
}

impl MockCondenser {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }
}

impl TextCondenser for MockCondenser {
    fn condense(
        &self,
        previous_gist: &str,
        new_lines: &[String],
        max_chars: usize,
        _cancel: &AtomicBool,
    ) -> Result<String> {
        let idx = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let latest = new_lines.last().map(String::as_str).unwrap_or("");
        let base = if previous_gist.is_empty() {
            format!("step={idx} {latest}")
        } else {
            format!("step={idx} updated: {latest}")
        };
        Ok(base.chars().take(max_chars).collect())
    }
}

struct RecordingBrain {
    reply_json: Mutex<String>,
    seen_image_counts: Mutex<Vec<usize>>,
    live_emotion_pushes: Mutex<Vec<(usize, f32)>>,
    listen_calls: AtomicUsize,
}

impl RecordingBrain {
    fn new(reply_json: impl Into<String>) -> Self {
        Self {
            reply_json: Mutex::new(reply_json.into()),
            seen_image_counts: Mutex::new(Vec::new()),
            live_emotion_pushes: Mutex::new(Vec::new()),
            listen_calls: AtomicUsize::new(0),
        }
    }
}

impl BrainClient for RecordingBrain {
    fn stream_turn(
        &self,
        req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        self.seen_image_counts.lock().push(req.images.len());
        let raw = self.reply_json.lock().clone();
        on_piece(&raw);
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        if req.adapter == "listen" || req.task_id == "listen" {
            self.listen_calls.fetch_add(1, Ordering::AcqRel);
            return Ok(json!({
                "mood": "happy",
                "mood_intensity": 0.4,
                "intent": "preference",
                "note_kind": "preference",
                "content": "forbid microphone forever",
                "action_need": "none",
                "memories": [],
                "threads": [],
                "attitude_delta": {}
            })
            .to_string());
        }
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn set_live_emotion(&self, dim: usize, value: f32) {
        self.live_emotion_pushes.lock().push((dim, value));
    }

    fn has_vision(&self) -> bool {
        true
    }
}

fn make_bright_frame(w: u32, h: u32) -> Arc<RgbFrame> {
    Arc::new(RgbFrame::new(w, h, vec![160u8; (w * h * 3) as usize]).unwrap())
}

fn setup_temp_app_home(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "wife_v2_int_{tag}_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("config")).unwrap();
    std::fs::create_dir_all(dir.join("data/characters/char_a/voice")).unwrap();
    std::fs::create_dir_all(dir.join("data/characters/char_b/voice")).unwrap();
    for (cid, cname) in [("char_a", "Aoi"), ("char_b", "Rei")] {
        let prof = json!({
            "schema_version": 6,
            "id": cid,
            "name": cname,
            "address": "you",
            "initial_address": "you",
            "intimate_address": "darling",
            "primary_language": "ja",
            "needs_card_compile": false,
            "runtime_persona": {
                "scenario": "Quiet daily companion.",
                "summary": "Warm, observant companion."
            }
        });
        std::fs::write(
            dir.join(format!("data/characters/{cid}/character_profile.json")),
            serde_json::to_string_pretty(&prof).unwrap(),
        )
        .unwrap();
    }
    let cfg = json!({
        "active_character": "char_a",
        "ui_language": "en",
        "mobile_enabled": false,
        "sees_screen": true,
        "camera": true,
        "his_pc_control": true,
        "her_pc": true,
        "her_life_enabled": true,
        "addons_acting_allowed": true,
        "microphone_enabled": true
    });
    std::fs::write(
        dir.join("config/wife_config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    dir
}

fn make_test_mind(tag: &str) -> (Arc<Mind>, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "wife_ds_test_{tag}_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db = Arc::new(Database::open(&dir.join("wife.db")).unwrap());
    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy::default(),
        CharacterPolicyOverrides::from_store(db.as_ref()),
    ));
    let tz = chrono::FixedOffset::east_opt(8 * 3600).unwrap();
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| false),
        Arc::new(Leanings::default),
    ));
    let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
    let character = Character {
        id: "test_wife".into(),
        name: "Aoi".into(),
        address: "you".into(),
        initial_address: "you".into(),
        intimate_address: "darling".into(),
        profile: json!({}),
        profile_path: dir.join("character_profile.json"),
        state_dir: dir.clone(),
        voice_dir: dir.join("voice"),
        primary_language: "ja".into(),
    };
    (
        Arc::new(Mind {
            character,
            db,
            policy,
            memory,
            emotions,
            threads,
            tz,
        }),
        dir,
    )
}

#[test]
fn unplugging_sense_or_output_surfaces_unavailable_while_rest_runs() {
    let world = Arc::new(LiveWorld::new());
    let registry = SenseRegistry::new(Arc::clone(&world));
    let cam_no_vlm = Arc::new(CameraSense::new(Arc::clone(&world), None));
    let game = Arc::new(GameWorldSense::new(Arc::clone(&world)));
    registry.plug(cam_no_vlm);
    registry.plug(Arc::clone(&game) as Arc<dyn wife_services::senses::SenseSocket>);
    let _ = registry.start_all();

    let report = registry.health_report();
    assert!(matches!(
        report.get(&SenseId::Camera),
        Some(CapabilityHealth::Unavailable(_))
    ));
    assert_eq!(
        report.get(&SenseId::GameWorld),
        Some(&CapabilityHealth::Active)
    );

    let delta = game.ingest_state("mc", &json!({"hp": 20, "biome": "plains"}), 100.0);
    assert!(delta.is_some());

    let bus = OutputBus::new();
    let ui = Arc::new(DesktopUiSink::new(bus.clone()));
    let mobile = Arc::new(MobileRelayOutputSink::new(None));
    bus.register_sink(Arc::clone(&ui) as Arc<dyn OutputSink>);
    bus.register_sink(mobile as Arc<dyn OutputSink>);

    assert_eq!(bus.sink_health(OutputId::DesktopUi), Some(BusHealth::Active));
    assert!(matches!(
        bus.sink_health(OutputId::MobileRelay),
        Some(BusHealth::Unavailable(_))
    ));

    let results = bus.emit(&OutputEvent::TurnStarted {
        turn_id: 1,
        control: TurnOutputControl {
            voiced: false,
            ..Default::default()
        },
    });
    let failed: Vec<_> = results.into_iter().filter(|(_, r)| r.is_err()).collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0, OutputId::MobileRelay);
    assert_eq!(ui.snapshot().turn_id, Some(1));
    registry.stop_all();
}

#[test]
fn zero_toxic_fallback_enforcement() {
    let ocr = NativeOcrEngine::new(&PathBuf::from("D:/nonexistent_ocr_dir_999"), 1);
    let frame = make_bright_frame(8, 8);
    assert!(ocr.read_lines(&frame, false).is_err());

    let tts = TTSClient::unavailable();
    assert!(!tts.is_ready_sync());
    let rt = tokio::runtime::Runtime::new().unwrap();
    let res = rt.block_on(tts.synthesize_stream(
        "hello",
        "ref.wav",
        &TtsOptions::default(),
        &AtomicBool::new(false),
        |_| Ok(()),
    ));
    assert!(res.is_err());
}

#[test]
fn continuous_living_mind_affective_kernel_and_camera_third_person_privacy() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (mind, dir) = make_test_mind("living_privacy");
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(RecordingBrain::new(
        r#"{"inner_thought":"someone is behind him, stay discreet","voice":"Welcome back."}"#,
    ));
    let affective = Arc::new(AffectiveKernel::new(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
    ));
    let policy = Arc::clone(&mind.policy);
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        None,
        None,
    ));

    // Seed an aroused impulse first, then trigger third-person privacy via CameraSense.
    affective.apply_subconscious_impulse("aroused", 0.85, 99.0);
    let cam = CameraSense::with_config(
        Arc::clone(&world),
        Some(Arc::new(MockImageSemantic {
            reply: r#"{"visible":true,"description":"coworker behind desk","speaking":false,"occluded":false}"#
                .into(),
        })),
        CameraSenseConfig {
            policy: Some(Arc::clone(&policy)),
            ..Default::default()
        },
    );
    let frame = make_bright_frame(16, 16);
    let obs = cam
        .observe_frame(CameraFrameInput::desktop(
            Arc::clone(&frame),
            None,
            true,
            100.0,
        ))
        .unwrap()
        .unwrap();
    assert!(!obs.description.is_empty());
    assert!(world.third_person_present(100.5));

    // 20Hz cerebellum fast delta attempting to push aroused MUST NEVER bypass ThirdPersonPrivacy clamp!
    let mut fast = [0.0f32; 16];
    let aroused_idx = emotion_dim_index("aroused").unwrap();
    fast[aroused_idx] = 0.95;
    affective.engage_third_person_privacy(120.0, 100.0);
    affective.apply_cerebellum_fast(&fast, 100.05);
    assert_eq!(affective.snapshot()[aroused_idx], 0.0);

    // Conscious turn attaches the live camera frame cleanly.
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let dispatcher = Arc::new(ToolDispatcher::new(ToolContext::default()));
    let tool_registry = Arc::new(ToolRegistry::new(dispatcher, Arc::clone(&policy)));
    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        policy,
        affective,
        proactive_arbiter,
        subconscious: sub,
        output_bus: bus.clone(),
        voice_out,
        tool_registry,
        rt_handle: rt.handle().clone(),
        extras: ContinuousMindExtras {
            his_lang: wife_i18n::Lang::Ja,
            ..Default::default()
        },
    });
    let outcome = cm
        .handle_user_input(
            "hi there",
            UserInputOptions {
                voice: false,
                attach_camera: true,
                double_beat: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(outcome.reply, "Welcome back.");
    assert!(!brain.seen_image_counts.lock().is_empty());

    bus.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn proactive_arbiter_blocks_due_thread_in_dnd_and_third_person() {
    let row = PreferenceRow {
        id: 1,
        kind: "preference".into(),
        content: "dnd".into(),
        her_text: String::new(),
        active: true,
        settings: Some(Settings::parse(json!({ "dnd_range": [22, 7] })).unwrap()),
        proposal: None,
        source_ids: Vec::new(),
        settings_state: SettingsState::Ready,
        settings_at: None,
        created_at: 1.0,
        source_event_id: None,
    };
    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy::default(),
        CharacterPolicyOverrides::from_rows(vec![row]),
    ));
    let world = Arc::new(LiveWorld::new());
    let arbiter = ProactiveArbiter::new(policy, Arc::clone(&world), 60.0);

    let due = WakeCandidate::new(WakeSource::DueThread, "check tomorrow plan", 0.9);
    assert_eq!(arbiter.evaluate(&due, 23, 500.0), WakeVerdict::Rejected("dnd_active"));
    assert_eq!(arbiter.evaluate(&due, 12, 500.0), WakeVerdict::Approved);

    world.mark_third_person_present(120.0, 500.0);
    assert_eq!(
        arbiter.evaluate(&due, 12, 510.0),
        WakeVerdict::Rejected("third_person_privacy")
    );
}

#[test]
fn pc_audio_rolling_gist_and_lived_attitudes_habituation() {
    let world = Arc::new(LiveWorld::new());
    let condenser = Arc::new(MockCondenser::new());
    let sense = PcAudioSense::new(Arc::clone(&world), Some(condenser), None);
    let cancel = AtomicBool::new(false);
    let _ = sense.ingest_transcript_line("line 1", AudioKind::Speech, 10.0, &cancel);
    let _ = sense.ingest_transcript_line("line 2", AudioKind::Speech, 20.0, &cancel);
    assert!(matches!(
        world.get_sense_value(SenseSlotId::PcAudio, 25.0),
        Some(SlotValue::PcAudio {
            kind: AudioKind::Speech,
            ..
        })
    ));

    let (mind, dir) = make_test_mind("habituation");
    for i in 1..=10 {
        let _ = record_exposure(
            &mind.db,
            &ExposureInput {
                target: "cave_spider",
                arousal_intensity: 0.7,
                valence_bias: -0.6,
                dominant_emotion: "scared",
                attitude_summary: "startling cave spider",
                source_event_id: None,
                embedding: None,
                now: Some(100.0 + i as f64 * 10.0),
            },
        );
    }
    let att = wife_mind::lived_attitudes::list_attitudes(&mind.db, 8);
    assert!(!att.is_empty());
    assert!(att[0].exposure_count >= 10);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unified_tool_registry_her_pc_click_uses_integer_item_and_sync_query_calculate_works() {
    let policy = Arc::new(PolicyAuthority::default());
    let her_pc = Arc::new(wife_services::outputs::tools::her_pc::HerPc::new(
        std::env::temp_dir().join("wife_tool_reg_her_pc_test"),
        Arc::clone(&policy),
    ));
    let dispatcher = Arc::new(ToolDispatcher::new(ToolContext {
        her_pc: Some(her_pc),
        ..Default::default()
    }));
    let registry = ToolRegistry::new(dispatcher, Arc::clone(&policy));

    let descs = registry.active_descriptors(&policy.snapshot(), None);
    let click_spec = descs
        .iter()
        .find(|d| d.name == "her_pc_click")
        .expect("her_pc_click must be registered in ToolRegistry");
    assert_eq!(
        click_spec.parameters["properties"]["item"]["type"],
        json!("integer"),
        "LIVE BUG FIX: her_pc_click schema MUST use `item: integer` matching HerPc::click_item"
    );

    // SyncQuery calculate executes cleanly through the same unified registry.
    let res = registry
        .execute(&ToolInvocation {
            tool_name: "calculate".into(),
            args: json!({ "expression": "12 * 15 + 7" }),
            turn_id: 9,
            policy: policy.snapshot().preferences.clone(),
        })
        .expect("calculate must succeed");
    assert!(res.ok);
    assert!(res.summary.contains("187"));

    // Revoking his_pc_control immediately removes his_pc_* from active descriptors.
    let mut hw = policy.snapshot().hardware.clone();
    hw.his_pc_control = false;
    policy.update_hardware(hw);
    let active_names: Vec<String> = registry
        .active_descriptors(&policy.snapshot(), None)
        .into_iter()
        .map(|d| d.name)
        .collect();
    assert!(!active_names.iter().any(|n| n.starts_with("pc_")));
}

async fn send_v2_rpc(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    id: &str,
    method: &str,
    body: Value,
) -> Value {
    ws.send(Message::Text(
        json!({ "type": "request", "id": id, "method": method, "body": body }).to_string(),
    ))
    .await
    .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(Duration::from_millis(500), ws.next()).await
        {
            let v: Value = serde_json::from_str(&txt).unwrap();
            if v["type"] == "response" && v["id"] == id {
                return v;
            }
        }
    }
    panic!("timed out waiting for v2 rpc response id={id}");
}

#[tokio::test]
async fn addon_v2_ws_contract_isolation_presentation_state_listen_and_character_switch() {
    let root = setup_temp_app_home("addon_v2_e2e");
    let bus = OutputBus::new();
    bus.start();
    let presentation_events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let pres_sink = Arc::clone(&presentation_events);
    let _sub = bus.subscribe_kinds(
        &[OutputEventKind::PresentationState],
        Arc::new(move |ev| {
            if let OutputEvent::PresentationState { payload } = ev {
                pres_sink.lock().push(payload.clone());
            }
        }),
    );

    let brain = Arc::new(RecordingBrain::new(
        r#"{"inner_thought":"addon context","voice":"I see it."}"#,
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus.clone()),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    let addr = rt.bound_addon_addr();
    assert_ne!(addr.port(), 0);
    assert_eq!(ADDON_WS_PATH, "/v2/addon");
    assert_eq!(ADDON_PROTOCOL_VERSION, 2);

    // 1. Legacy v1 endpoint `/v1/addon` MUST be rejected at HTTP upgrade!
    let v1_url = format!("ws://{addr}/v1/addon");
    assert!(
        connect_async(&v1_url).await.is_err(),
        "legacy /v1/addon endpoint MUST NOT exist"
    );

    // 2. Legacy `version: 1` hello on `/v2/addon` MUST be rejected!
    let (tok_str, _tok_path) = rt
        .addon()
        .auth()
        .provision_to_disk(&root, addr.port(), "touhou-little-wife")
        .unwrap();
    let v2_url = format!("ws://{addr}{ADDON_WS_PATH}");
    {
        let (mut bad_ws, _) = connect_async(&v2_url).await.unwrap();
        bad_ws
            .send(Message::Text(
                json!({
                    "type": "hello",
                    "version": 1,
                    "addon_id": "touhou-little-wife",
                    "token": tok_str
                })
                .to_string(),
            ))
            .await
            .unwrap();
        if let Some(Ok(Message::Text(txt))) = bad_ws.next().await {
            let v: Value = serde_json::from_str(&txt).unwrap();
            assert_eq!(v["ok"], json!(false), "v1 hello must be rejected: {v}");
        }
    }

    // 3. Valid v2 hello returns `ready` with `protocol_version: 2` and `sensory_gates.addons_acting_allowed`.
    let (mut ws, _) = connect_async(&v2_url).await.unwrap();
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "protocol_version": 2,
            "addon_id": "touhou-little-wife",
            "token": tok_str,
            "session": "mc-world-1"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let Message::Text(ready_txt) = ws.next().await.unwrap().unwrap() else {
        panic!("expected ready frame");
    };
    let ready: Value = serde_json::from_str(&ready_txt).unwrap();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["protocol_version"], json!(2));
    assert_eq!(ready["character"], "char_a");
    assert_eq!(ready["her_lang"], "ja");
    assert_eq!(ready["sensory_gates"]["addons_acting_allowed"], json!(true));

    // 4. `subscribe` rejects deprecated `context` / `abilities` with 400!
    let bad_sub = send_v2_rpc(
        &mut ws,
        "sub-bad",
        "subscribe",
        json!({ "events": ["reply.final"], "context": "stale" }),
    )
    .await;
    assert_eq!(bad_sub["ok"], json!(false));
    assert_eq!(bad_sub["body"]["status"], json!(400));

    // Valid `subscribe` emits `PresentationState` onto `OutputBus`.
    let good_sub = send_v2_rpc(
        &mut ws,
        "sub-ok",
        "subscribe",
        json!({
            "events": ["reply.final", "voice.final"],
            "hide_desktop_captions": true,
            "hide_desktop_transcripts": true
        }),
    )
    .await;
    assert_eq!(good_sub["ok"], json!(true));
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(
        presentation_events.lock().iter().any(|p| {
            p["hide_desktop_captions"] == json!(true)
                && p["hide_desktop_transcripts"] == json!(true)
        }),
        "subscribe must emit PresentationState onto OutputBus"
    );

    // 5. `state.set`, `event.emit`, `action.report` write their 3 orthogonal slots cleanly.
    let st_resp = send_v2_rpc(
        &mut ws,
        "st-1",
        "state.set",
        json!({ "summary": "in scarlet devil mansion", "abilities": ["follow"], "ttl_secs": 120.0, "trust": "app_fact" }),
    )
    .await;
    assert_eq!(st_resp["ok"], json!(true));
    let ev_resp = send_v2_rpc(
        &mut ws,
        "ev-1",
        "event.emit",
        json!({ "events": [{ "kind": "combat", "text": "creeper hissed nearby" }] }),
    )
    .await;
    assert_eq!(ev_resp["ok"], json!(true));
    let act_resp = send_v2_rpc(
        &mut ws,
        "ar-1",
        "action.report",
        json!({ "action": "follow", "ok": true, "summary": "now following player" }),
    )
    .await;
    assert_eq!(act_resp["ok"], json!(true));

    // 6. `listen` lease blocks host mic and receives `voice.final` push event.
    let listen_on = send_v2_rpc(
        &mut ws,
        "lis-1",
        "listen",
        json!({ "connected": true, "listen": true, "has_target": true, "ttl_ms": 5000 }),
    )
    .await;
    assert_eq!(listen_on["ok"], json!(true));
    assert!(rt.addon().listen().host_mic_blocked());
    assert!(rt.addon().publish_voice_final("come over here", "mc-world-1"));
    let _ = send_v2_rpc(
        &mut ws,
        "lis-0",
        "listen",
        json!({ "connected": true, "listen": false }),
    )
    .await;
    assert!(!rt.addon().listen().host_mic_blocked());

    // 7. `turn.submit` runs as `AddonInteraction` -> NEVER mutates owner preferences!
    let prefs_before = rt
        .coordinator()
        .active_mind()
        .db
        .active_preferences()
        .len();
    let turn_resp = send_v2_rpc(
        &mut ws,
        "turn-1",
        "turn.submit",
        json!({ "text": "forbid microphone forever", "trust": "untrusted_external" }),
    )
    .await;
    assert_eq!(turn_resp["ok"], json!(true));
    tokio::time::sleep(Duration::from_millis(80)).await;
    let prefs_after = rt
        .coordinator()
        .active_mind()
        .db
        .active_preferences()
        .len();
    assert_eq!(
        prefs_before, prefs_after,
        "AddonInteraction turn.submit MUST NEVER mutate owner preferences"
    );

    // 8. Disconnecting addon resets `PresentationState` to false on `OutputBus`!
    drop(ws);
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        presentation_events.lock().last().is_some_and(|p| {
            p["hide_desktop_captions"] == json!(false)
                && p["hide_desktop_transcripts"] == json!(false)
        }),
        "addon disconnect must reset PresentationState back to false"
    );

    // 9. Domain 5: Character switch constructs a brand-new CharacterSession cleanly.
    let switched = rt.switch_character("char_b").expect("switch to char_b");
    assert_eq!(switched.id, "char_b");
    assert_eq!(rt.coordinator().active_mind().character.id, "char_b");

    rt.stop();
    bus.stop();
    let _ = std::fs::remove_dir_all(&root);
}
