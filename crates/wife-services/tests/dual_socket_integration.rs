//! End-to-end integration tests for Clean-Room Stage 2:
//! - Plug-and-play Dual-Socket (`SenseRegistry` + `OutputBus` + `CapabilityHealth::Unavailable`),
//! - Zero-Toxic-Fallback enforcement (`NativeOcrEngine`, `TTSClient`, `AddonApiServer` 503, `ContinuousMind` decoder errors),
//! - Continuous Living-Mind (`CameraSense` person-behind-him -> `SubconsciousAttention` privacy + live emotion -> `ContinuousMind` `TurnRequest.images`),
//! - Generation-versioned rolling `PcAudioSense` semantic gist without flooding,
//! - `lived_attitudes` spider-ambush habituation (`count 1 -> 10`) feeding `SubconsciousAttention`,
//! - `GameWorldSense` change-only budgeted delta emission.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use serde_json::json;
use tokio::sync::mpsc;

use wife_core::character::Character;
use wife_core::output_bus::{
    CapabilityHealth as BusHealth, OutputBus, OutputEvent, OutputEventKind, OutputId, OutputRoute,
    OutputSink, TurnOutputControl,
};
use wife_mind::brain::{BrainClient, Mind, TurnRequest};
use wife_mind::db::Database;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::lived_attitudes::{record_exposure, ExposureInput};
use wife_mind::memory::Memory;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::slots::{AudioKind, SenseSlotId, SlotValue};
use wife_mind::threads::Threads;

use wife_services::drivers::waveout_sink::NullAudioSink;
use wife_services::models::vision_ocr::{NativeOcrEngine, OcrReader};
use wife_services::models::rgb_frame::RgbFrame;
use wife_services::models::traits::{CapabilityHealth, ImageSemantic, ServicesSpec, TextCondenser};
use wife_services::models::tts_zonos3::{TTSClient, TtsOptions};
use wife_services::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, UserInputOptions,
};
use wife_services::mind_loop::subconscious::{emotion_dim_index, SubconsciousAttention};
use wife_services::outputs::addons::AddonApiServer;
use wife_services::outputs::desktop_ui::DesktopUiSink;
use wife_services::outputs::mobile_relay::MobileRelayOutputSink;
use wife_services::outputs::tools::tool_dispatcher::{ToolContext, ToolDispatcher};
use wife_services::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use wife_services::senses::camera::{CameraFrameInput, CameraSense};
use wife_services::senses::game_world::GameWorldSense;
use wife_services::senses::mobile::{MobileSense, MobileTelemetryEvent};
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
    speculative_prefill_calls: Mutex<Vec<String>>,
}

impl RecordingBrain {
    fn new(reply_json: impl Into<String>) -> Self {
        Self {
            reply_json: Mutex::new(reply_json.into()),
            seen_image_counts: Mutex::new(Vec::new()),
            live_emotion_pushes: Mutex::new(Vec::new()),
            speculative_prefill_calls: Mutex::new(Vec::new()),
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
        _req: &TurnRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn set_live_emotion(&self, dim: usize, value: f32) {
        self.live_emotion_pushes.lock().push((dim, value));
    }

    fn speculative_prefill_asr(&self, partial: &str) {
        self.speculative_prefill_calls.lock().push(partial.to_string());
    }
}

fn make_bright_frame(w: u32, h: u32) -> Arc<RgbFrame> {
    let rgb = vec![180u8; (w * h * 3) as usize];
    Arc::new(RgbFrame::new(w, h, rgb).expect("valid rgb frame"))
}

fn make_test_mind(tag: &str) -> (Arc<Mind>, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "wife_stage2_e2e_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db = Arc::new(Database::open(dir.join("wife.db").to_str().unwrap()).unwrap());
    let character = Character {
        id: format!("char_{tag}"),
        name: "Mio".into(),
        address: "darling".into(),
        initial_address: "darling".into(),
        intimate_address: "darling".into(),
        profile: json!({ "name": "Mio", "her_lang": "ja" }),
        profile_path: dir.join("character.json"),
        state_dir: dir.clone(),
        voice_dir: dir.join("voice"),
        primary_language: "ja".into(),
    };
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| false),
        Arc::new(Leanings::default),
    ));
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let threads = Arc::new(Threads::new(Arc::clone(&db), 0));
    let mind = Arc::new(Mind {
        character,
        db,
        memory,
        emotions,
        threads,
        tz: chrono::FixedOffset::east_opt(0).unwrap(),
    });
    (mind, dir)
}

#[test]
fn unplugging_sense_or_output_surfaces_unavailable_while_rest_runs() {
    let world = Arc::new(LiveWorld::new());
    let senses = SenseRegistry::new(Arc::clone(&world));

    let cam_vlm = Arc::new(MockImageSemantic {
        reply: r#"{"visible":true,"description":"desk lamp on","speaking":false,"occluded":false,"expression":"none","confidence":0.1}"#.into(),
    });
    let camera = Arc::new(CameraSense::new(Arc::clone(&world), Some(cam_vlm)));
    let condenser = Arc::new(MockCondenser::new());
    let pc_audio = Arc::new(PcAudioSense::new(Arc::clone(&world), Some(condenser), None));
    let game_world = Arc::new(GameWorldSense::new(Arc::clone(&world)));
    let mobile = Arc::new(MobileSense::new(Arc::clone(&world), None));

    senses.plug(Arc::clone(&camera) as Arc<dyn wife_services::senses::SenseSocket>);
    senses.plug(Arc::clone(&pc_audio) as Arc<dyn wife_services::senses::SenseSocket>);
    senses.plug(Arc::clone(&game_world) as Arc<dyn wife_services::senses::SenseSocket>);
    senses.plug(Arc::clone(&mobile) as Arc<dyn wife_services::senses::SenseSocket>);

    // Unplug CameraSense: must surface CapabilityHealth::Unavailable while other senses stay healthy.
    assert!(senses.unplug(SenseId::Camera, "camera unplugged by test"));
    let snap = world.health_snapshot();
    assert!(
        matches!(snap.get("sense.camera"), Some(CapabilityHealth::Unavailable(_))),
        "unplugged camera must surface CapabilityHealth::Unavailable, got {:?}",
        snap.get("sense.camera")
    );
    assert_eq!(snap.get("sense.game_world"), Some(&CapabilityHealth::Active));

    // Remaining senses still operate cleanly after unplugging camera.
    let delta = game_world
        .ingest_state("minecraft", &json!({ "hp": 20, "biome": "plains" }), 10.0)
        .expect("game_world continues running");
    assert!(delta.contains("biome=plains"));
    mobile.ingest(MobileTelemetryEvent::Steps {
        steps: 4200,
        active: true,
        at: 11.0,
    });
    assert!(world.get_sense_value(SenseSlotId::Steps, 11.0).is_some());

    // OutputBus unregister_sink test.
    let output_bus = OutputBus::new();
    let seen_reply = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let seen_reply_cb = Arc::clone(&seen_reply);
    let _sub = output_bus.subscribe_kinds(
        &[OutputEventKind::VoiceDelta],
        Arc::new(move |ev| {
            seen_reply_cb.lock().push(ev.clone());
        }),
    );
    let desktop_sink = Arc::new(DesktopUiSink::new(output_bus.clone()));
    output_bus.register_sink(Arc::clone(&desktop_sink) as Arc<dyn OutputSink>);
    output_bus.register_sink(Arc::new(MobileRelayOutputSink::new(None)));

    assert!(output_bus.unregister_sink(OutputId::MobileRelay, "mobile relay unplugged by test"));
    assert!(
        matches!(
            output_bus.sink_health(OutputId::MobileRelay),
            Some(BusHealth::Unavailable(_))
        ),
        "unplugged mobile relay output must surface Unavailable health"
    );

    // Desktop UI sink still receives events cleanly.
    let results = output_bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 7,
        text: "hello".into(),
        kana: None,
        follow_beat: false,
    });
    assert!(results.iter().all(|(_, r)| r.is_ok()));
    let msgs = seen_reply.lock().clone();
    assert_eq!(msgs.len(), 1, "desktop_ui must receive voice delta");
    assert!(matches!(
        &msgs[0],
        OutputEvent::VoiceDelta { turn_id: 7, text, .. } if text == "hello"
    ));
    let ui_snap = desktop_sink.snapshot();
    assert_eq!(ui_snap.turn_id, Some(7));
    assert_eq!(ui_snap.reply, "hello");
}

#[test]
fn zero_toxic_fallback_enforcement() {
    // 1. NativeOcrEngine with missing model directory returns explicit Err (never Ok(vec![])).
    let missing = std::env::temp_dir().join("wife_nonexistent_ocr_dir_999");
    let ocr = NativeOcrEngine::new(&missing, 1);
    let frame = make_bright_frame(64, 64);
    assert!(
        ocr.read_lines(&frame, false).is_err(),
        "NativeOcrEngine must return explicit Err when OCR models are missing"
    );

    // 2. TTSClient::unavailable returns explicit Err (never falls back to stock voices.json).
    let rt = tokio::runtime::Runtime::new().unwrap();
    let tts = TTSClient::unavailable();
    let cancel = AtomicBool::new(false);
    let synth_res = rt.block_on(tts.synthesize_stream(
        "hello",
        "",
        &TtsOptions::default(),
        &cancel,
        |_chunk| Ok(()),
    ));
    assert!(
        synth_res.is_err(),
        "unavailable TTSClient must fail explicitly instead of falling back to stock voices"
    );

    // 3. AddonApiServer without InboundSenseSink returns explicit 503 (never fake accepted=true).
    let (tx, _rx) = mpsc::unbounded_channel();
    let server = AddonApiServer::with_policy(
        0,
        "",
        Arc::new(RwLock::new(PreferencePolicy::default())),
        tx,
    );
    for rpc in [
        "mobile.camera",
        "mobile.voice",
        "mobile.photo",
        "mobile.voiceprint",
        "user.message",
    ] {
        let res = server.handle_rpc_for_test("wife-mobile", rpc, &json!({ "text": "hi" }), Some(vec![1, 2, 3]));
        match res {
            Err((code, msg)) => {
                assert_eq!(code, 503, "rpc {rpc} must return 503 when sink unavailable, got {code}: {msg}");
            }
            Ok(val) => panic!("rpc {rpc} must NOT return fake success {val} when sink unavailable"),
        }
    }

    // 4. ContinuousMind surfaces malformed JSON / decoder.finish() failure as explicit Err.
    let (mind, dir) = make_test_mind("malformed_decoder");
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(RecordingBrain::new("{not valid json truncated"));
    let bus = OutputBus::new();
    bus.register_sink(Arc::new(DesktopUiSink::new(bus.clone())));
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    bus.register_sink(Arc::clone(&voice_out) as Arc<dyn OutputSink>);
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        None,
        None,
    ));
    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world,
        subconscious: sub,
        output_bus: bus,
        voice_out,
        tools: Arc::new(ToolDispatcher::new(ToolContext::default())),
        tool_ctx: ToolContext::default(),
        rt_handle: rt.handle().clone(),
    });
    let turn_res = cm.handle_user_input("are you there", UserInputOptions::default());
    assert!(
        turn_res.is_err(),
        "malformed model output must return explicit Err instead of swallowing into Ok(played=none)"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn continuous_living_mind_camera_third_person_privacy_and_images() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (mind, dir) = make_test_mind("camera_third_person");
    let world = Arc::new(LiveWorld::new());
    let mut pulse_rx = world.subscribe();

    let cam_vlm = Arc::new(MockImageSemantic {
        reply: r#"{"visible":true,"description":"someone walked behind his chair","speaking":false,"occluded":false,"expression":"none","confidence":0.2}"#.into(),
    });
    let camera = CameraSense::new(Arc::clone(&world), Some(cam_vlm));

    let valid_reply = json!({
        "inner_thought": "Someone stepped behind him, keep my tone casual.",
        "voice": "Oh, did you need anything else for that file?"
    })
    .to_string();
    let brain = Arc::new(RecordingBrain::new(valid_reply));
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        None,
        None,
    ));

    let bus = OutputBus::new();
    bus.register_sink(Arc::new(DesktopUiSink::new(bus.clone())));
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        subconscious: Arc::clone(&sub),
        output_bus: bus,
        voice_out,
        tools: Arc::new(ToolDispatcher::new(ToolContext::default())),
        tool_ctx: ToolContext::default(),
        rt_handle: rt.handle().clone(),
    });
    cm.set_his_lang(wife_i18n::Lang::En);

    // 1. Camera observes a third person behind him with a live timestamp.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let frame = make_bright_frame(96, 64);
    camera
        .observe_frame(CameraFrameInput {
            frame,
            raw_vlm_json: None,
            third_person_detected: true,
            at: now,
        })
        .expect("camera observation succeeds");

    // 2. Drain pulses into SubconsciousAttention.
    let mut last_snap = sub.snapshot();
    while let Ok(pulse) = pulse_rx.try_recv() {
        last_snap = sub.absorb_pulse(&pulse, Some(&mind.db), Some(&mind.memory), now);
    }
    assert!(last_snap.privacy_guarded, "subconscious must engage privacy guard");
    assert!(world.third_person_present(now), "LiveWorld must mark third-person presence");

    let aroused_idx = emotion_dim_index("aroused").unwrap();
    let shy_idx = emotion_dim_index("shy").unwrap();
    let pushes = brain.live_emotion_pushes.lock().clone();
    assert!(
        pushes.iter().any(|&(d, v)| d == aroused_idx && v <= 0.001),
        "subconscious must suppress aroused via lock-free set_live_emotion: {pushes:?}"
    );
    assert!(
        pushes.iter().any(|&(d, v)| d == shy_idx && v >= 0.70),
        "subconscious must raise shy via lock-free set_live_emotion: {pushes:?}"
    );

    // 3. Conscious turn with attach_camera receives the live zero-copy Arc<RgbFrame> in TurnRequest.images.
    let outcome = cm
        .handle_user_input(
            "hey",
            UserInputOptions {
                attach_camera: true,
                ..Default::default()
            },
        )
        .expect("conscious turn succeeds");
    assert!(!outcome.reply.is_empty());
    let seen_imgs = brain.seen_image_counts.lock().clone();
    assert_eq!(seen_imgs, vec![1], "TurnRequest.images must receive the live camera frame directly");
    assert!(world.get_sense_value(SenseSlotId::CameraScene, now).is_some());

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn pc_audio_rolling_gist_generation_versioned_no_flood() {
    let world = Arc::new(LiveWorld::new());
    let budget = ServicesSpec::global().pc_audio.gist_char_budget;

    // Without a TextCondenser, PcAudioSense must refuse to fall back to raw truncation scissor.
    let uncond = PcAudioSense::new(Arc::clone(&world), None, None);
    let cancel = AtomicBool::new(false);
    assert!(
        uncond
            .ingest_transcript_line("movie dialogue line 1", AudioKind::Speech, 1.0, &cancel)
            .is_err(),
        "missing TextCondenser must error explicitly"
    );

    // With TextCondenser, streaming 25 long movie lines maintains one bounded rolling gist.
    let condenser = Arc::new(MockCondenser::new());
    let pc_audio = PcAudioSense::new(Arc::clone(&world), Some(condenser), None);
    for i in 1..=25usize {
        let long_line = format!(
            "scene {i}: hero walks across the rainy neon street arguing about the missing blueprint {}",
            "detail ".repeat(30)
        );
        let gist = pc_audio
            .ingest_transcript_line(&long_line, AudioKind::Speech, i as f64, &cancel)
            .expect("condense ok")
            .expect("non-empty gist");
        assert!(
            gist.chars().count() <= budget,
            "rolling gist length {} exceeded budget {}",
            gist.chars().count(),
            budget
        );
    }
    assert_eq!(pc_audio.generation(), 25);
    match world.get_sense_value(SenseSlotId::PcAudio, 25.0) {
        Some(SlotValue::PcAudio { content, .. }) => {
            assert!(content.chars().count() <= budget);
            assert!(content.contains("step=25"));
        }
        other => panic!("expected bounded SlotValue::PcAudio, got {other:?}"),
    }

    // Stream reset advances generation cleanly and clears stale slot.
    pc_audio.reset_stream();
    assert_eq!(pc_audio.generation(), 26);
    assert!(world.get_sense_value(SenseSlotId::PcAudio, 26.0).is_none());
}

#[test]
fn lived_attitudes_spider_ambush_habituation_feeds_subconscious() {
    let (mind, dir) = make_test_mind("spider_habituation");
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(RecordingBrain::new("{}"));
    let sub = SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        None,
        None,
    );

    // Exposure 1: strong initial shock on "cave spider ambush".
    let att1 = record_exposure(
        &mind.db,
        &ExposureInput {
            target: "cave spider ambush",
            arousal_intensity: 0.92,
            valence_bias: -0.75,
            dominant_emotion: "scared",
            attitude_summary: "jumped out of my seat at the first cave spider ambush",
            source_event_id: None,
            embedding: None,
            now: Some(1000.0),
        },
    )
    .expect("exposure 1");
    assert_eq!(att1.exposure_count, 1);

    let pulse1 = wife_services::senses::world_state::SensoryPulse::GameWorldDelta {
        addon_id: "minecraft".into(),
        delta: "cave spider ambush near tunnel".into(),
        at: 1001.0,
    };
    let snap1 = sub.absorb_pulse(&pulse1, Some(&mind.db), Some(&mind.memory), 1001.0);
    let scared_idx = emotion_dim_index("scared").unwrap();
    let arousal_at_1 = snap1.live_emotions[scared_idx];
    assert!(
        arousal_at_1 >= 0.70,
        "exposure 1 must yield high scared arousal, got {arousal_at_1}"
    );

    // Repeat exposures 2..=10: biological habituation curve decays arousal smoothly.
    let mut last_att = att1;
    for step in 2..=10usize {
        last_att = record_exposure(
            &mind.db,
            &ExposureInput {
                target: "cave spider ambush",
                arousal_intensity: 0.92,
                valence_bias: -0.25,
                dominant_emotion: "scared",
                attitude_summary: "another cave spider ambush, totally used to it now",
                source_event_id: None,
                embedding: None,
                now: Some(1000.0 + (step as f64) * 60.0),
            },
        )
        .expect("subsequent exposure");
    }
    assert_eq!(last_att.exposure_count, 10);

    let pulse10 = wife_services::senses::world_state::SensoryPulse::GameWorldDelta {
        addon_id: "minecraft".into(),
        delta: "cave spider ambush near tunnel".into(),
        at: 2000.0,
    };
    let snap10 = sub.absorb_pulse(&pulse10, Some(&mind.db), Some(&mind.memory), 2000.0);
    let arousal_at_10 = snap10.live_emotions[scared_idx];
    assert!(
        arousal_at_10 < arousal_at_1,
        "habituation from count 1 -> 10 must strictly decay scared arousal: count1={arousal_at_1} vs count10={arousal_at_10}"
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn game_world_delta_tracker_change_only_budgeted() {
    let world = Arc::new(LiveWorld::new());
    let gw = GameWorldSense::new(Arc::clone(&world));
    let budget = ServicesSpec::global().game_world.delta_char_budget;

    let initial = json!({
        "player": { "hp": 20, "food": 20, "biome": "forest" },
        "inventory": ["torch", "pickaxe", "bread"]
    });
    let first = gw.ingest_state("minecraft", &initial, 10.0).expect("initial delta");
    assert!(first.contains("player.hp=20"));

    // Identical state produces None (no L4/L5 flood).
    assert!(gw.ingest_state("minecraft", &initial, 15.0).is_none());

    // Mutating only hp emits ONLY player.hp change, strictly within budget.
    let next = json!({
        "player": { "hp": 14, "food": 20, "biome": "forest" },
        "inventory": ["torch", "pickaxe", "bread"]
    });
    let second = gw.ingest_state("minecraft", &next, 20.0).expect("changed delta");
    assert!(second.contains("player.hp=14"));
    assert!(!second.contains("player.biome"), "unchanged fields must not be re-emitted: {second}");
    assert!(second.chars().count() <= budget + 16);
}

// -----------------------------------------------------------------------------
// Wave B Real Production End-to-End Integration Tests
// -----------------------------------------------------------------------------

fn setup_temp_app_home(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "wife_wave_b_e2e_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let char_a = root.join("data/characters/char_a");
    let char_b = root.join("data/characters/char_b");
    std::fs::create_dir_all(char_a.join("voice")).unwrap();
    std::fs::create_dir_all(char_b.join("voice")).unwrap();
    std::fs::create_dir_all(root.join("config")).unwrap();

    let card_a = json!({
        "schema_version": 6,
        "her_lang": "ja",
        "scenario": "Quiet sunlit apartment beside his desk",
        "runtime_persona": {
            "character_name": "Aoi",
            "husband_address": "sweetheart",
            "initial_address": "you",
            "intimate_address": "sweetheart",
            "summary": "Warm observant late-night companion",
            "baseline_feeling": "happy",
            "self": ["We stayed up watching summer rain against the window."],
            "tags": {
                "personality": ["devoted", "playful", "observant"],
                "speech": ["soft cadence", "short natural turns"],
                "fillers": ["mm", "hey"],
                "catchphrases": ["right here beside you"]
            }
        }
    });
    let card_b = json!({
        "schema_version": 6,
        "her_lang": "ja",
        "scenario": "Cozy attic studio",
        "runtime_persona": {
            "character_name": "Hana",
            "husband_address": "darling",
            "initial_address": "you",
            "intimate_address": "darling",
            "summary": "Gentle teasing companion",
            "tags": { "personality": ["gentle", "curious"] }
        }
    });
    std::fs::write(char_a.join("character_profile.json"), card_a.to_string()).unwrap();
    std::fs::write(char_b.join("character_profile.json"), card_b.to_string()).unwrap();
    std::fs::write(
        root.join("config/wife_config.json"),
        json!({
            "active_character": "char_a",
            "active_character_profile": "data/characters/char_a/character_profile.json",
            "ui_language": "en"
        })
        .to_string(),
    )
    .unwrap();
    root
}

struct FullTraceBrain {
    reply_json: Mutex<String>,
    listen_json: Mutex<String>,
    consolidation_json: Mutex<String>,
    subtitle_result: Mutex<std::result::Result<String, String>>,
    seen_requests: Mutex<Vec<TurnRequest>>,
    seen_adapter_tasks: Mutex<Vec<String>>,
    live_emotions: Mutex<Vec<(usize, f32)>>,
    delivered_commits: Mutex<Vec<(String, String)>>,
    on_stream_hook: Mutex<Option<Arc<dyn Fn(&TurnRequest, &AtomicBool) + Send + Sync>>>,
}

impl FullTraceBrain {
    fn new(reply_json: impl Into<String>) -> Self {
        Self {
            reply_json: Mutex::new(reply_json.into()),
            listen_json: Mutex::new(
                json!({
                    "intent": "other",
                    "note_kind": "fact",
                    "content": "He loves dark roast pour-over coffee on rainy mornings",
                    "action_need": "none",
                    "feeling_impact": "affection"
                })
                .to_string(),
            ),
            consolidation_json: Mutex::new(
                json!({
                    "themed_episodes": [],
                    "duplicate_merges": [],
                    "attitude_updates": []
                })
                .to_string(),
            ),
            subtitle_result: Mutex::new(Ok(
                json!({ "subtitle": "translated his_lang subtitle" }).to_string(),
            )),
            seen_requests: Mutex::new(Vec::new()),
            seen_adapter_tasks: Mutex::new(Vec::new()),
            live_emotions: Mutex::new(Vec::new()),
            delivered_commits: Mutex::new(Vec::new()),
            on_stream_hook: Mutex::new(None),
        }
    }
}

impl BrainClient for FullTraceBrain {
    fn stream_turn(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        self.seen_requests.lock().push(req.clone());
        let raw = self.reply_json.lock().clone();
        on_piece(&raw);
        if let Some(hook) = self.on_stream_hook.lock().clone() {
            hook(req, cancel);
        }
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &TurnRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.seen_adapter_tasks.lock().push(req.task_id.clone());
        if req.task_id == "listen" {
            return Ok(self.listen_json.lock().clone());
        }
        if req.task_id == "reflect" && req.schema.as_ref().is_some_and(|s| s["properties"].get("themed_episodes").is_some()) {
            return Ok(self.consolidation_json.lock().clone());
        }
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn subtitle_call(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.subtitle_result.lock().clone()
    }

    fn set_live_emotion(&self, dim: usize, value: f32) {
        self.live_emotions.lock().push((dim, value));
    }

    fn commit_delivered_text(&self, full_text: &str, delivered_prefix: &str) {
        self.delivered_commits
            .lock()
            .push((full_text.to_string(), delivered_prefix.to_string()));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrap_live_ws_multi_chunk_upload_telemetry_sleep_and_subconscious_pump() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::addons::frame::{
        encode_binary_frame, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };

    let root = setup_temp_app_home("bootstrap_ws");
    let bus = OutputBus::new();
    bus.start();
    let brain = Arc::new(FullTraceBrain::new(
        json!({
            "inner_thought": "He sent me a photo of his desk, looks warm and cozy.",
            "voice": "Got it, looks super cozy over there."
        })
        .to_string(),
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
    .expect("bootstrap_with_brain succeeds");
    rt.coordinator.set_sync_post_turn(true);

    // 1. Verify AddonApiServer actually bound a real TCP port and accepts WS hello.
    assert_ne!(rt.bound_addon_addr.port(), 0);
    let phone = rt
        .addon
        .auth()
        .pair_phone("phone-1", "TestPhone", Some("waveb-secret".into()));
    let url = format!("ws://{}{}", rt.bound_addon_addr, ADDON_WS_PATH);
    let (mut ws, _) = connect_async(&url).await.expect("connect bound AddonApiServer");

    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": phone.pair_token,
            "session": "mob-sess-1",
            "capabilities": ["audio", "camera"]
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let Message::Text(ready_txt) = ws.next().await.unwrap().unwrap() else {
        panic!("expected ready frame");
    };
    let ready: serde_json::Value = serde_json::from_str(&ready_txt).unwrap();
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["character"], "char_a");

    async fn send_rpc(
        ws: &mut tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        id: &str,
        method: &str,
        body: serde_json::Value,
    ) -> serde_json::Value {
        ws.send(Message::Text(
            json!({ "type": "request", "id": id, "method": method, "body": body }).to_string(),
        ))
        .await
        .unwrap();
        loop {
            if let Some(Ok(Message::Text(txt))) = ws.next().await {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "response" && v["id"] == id {
                    return v;
                }
            }
        }
    }

    // 2. Multi-chunk binary upload (`mobile.photo`) -> decoded into RgbFrame -> TurnRequest.images!
    let mut png_bytes = Vec::new();
    let img = image::RgbImage::from_pixel(32, 24, image::Rgb([180, 160, 140]));
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .expect("encode png");
    let mid = png_bytes.len() / 2;
    ws.send(Message::Text(
        json!({
            "type": "upload.start",
            "id": "up-photo-1",
            "method": "mobile.photo",
            "stream_id": 41,
            "body": { "text": "look at my desk", "session": "mob-sess-1" }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    ws.send(Message::Binary(encode_binary_frame(41, &png_bytes[..mid])))
        .await
        .unwrap();
    ws.send(Message::Binary(encode_binary_frame(41, &png_bytes[mid..])))
        .await
        .unwrap();
    ws.send(Message::Text(
        json!({ "type": "upload.end", "stream_id": 41 }).to_string(),
    ))
    .await
    .unwrap();
    let photo_resp = loop {
        if let Some(Ok(Message::Text(txt))) = ws.next().await {
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            if v["type"] == "response" && v["id"] == "up-photo-1" {
                break v;
            }
        }
    };
    assert_eq!(photo_resp["ok"], true, "mobile.photo failed: {photo_resp}");
    assert!(
        brain.seen_requests.lock().iter().any(|r| !r.images.is_empty()),
        "mobile.photo must decode bytes into RgbFrame and pass into TurnRequest.images"
    );

    // 3. mobile.relay + mobile.sleep
    let relay = send_rpc(
        &mut ws,
        "rel-1",
        "mobile.relay",
        json!({ "route": "usb", "phone": "mob-sess-1", "ready": true }),
    )
    .await;
    assert_eq!(relay["ok"], true);
    let slp_on = send_rpc(
        &mut ws,
        "slp-on",
        "mobile.sleep",
        json!({ "session": "mob-sess-1", "on": true }),
    )
    .await;
    assert_eq!(slp_on["ok"], true);
    assert!(rt.world.get_sense_value(SenseSlotId::SleepCompanion, 1e12).is_some());
    let slp_off = send_rpc(
        &mut ws,
        "slp-off",
        "mobile.sleep",
        json!({ "session": "mob-sess-1", "on": false }),
    )
    .await;
    assert_eq!(slp_off["ok"], true);

    // 4. Ingest ALL 15 mobile telemetry slots through live WS RPCs!
    // Enable mobile telemetry policy switches so AddonApiServer forwards them.
    {
        let mind = rt.coordinator.active_mind();
        let settings = wife_mind::preference_policy::Settings::parse(json!({
            "heart_rate_enabled": true,
            "health_sleep_enabled": true,
            "motion_activity_enabled": true,
            "device_state_enabled": true,
            "location_enabled": true
        }))
        .unwrap();
        mind.db.save_requirement("allow mobile sensors", None, Some(1.0), None, Some(&settings));
        rt.reload_policy().unwrap();
    }
    let bio = send_rpc(&mut ws, "tel-bio", "mobile.biometrics", json!({ "bpm": 78.0 })).await;
    assert_eq!(bio["ok"], true, "mobile.biometrics failed: {bio}");
    let health = send_rpc(
        &mut ws,
        "tel-health",
        "mobile.health",
        json!({
            "sleep": { "hours": 7.5 },
            "activity": { "steps": 6200, "active": true },
            "workout": { "mins": 35, "kind": "running" },
            "audio_exposure": { "loud": true, "db": 86.0 }
        }),
    )
    .await;
    assert_eq!(health["ok"], true, "mobile.health failed: {health}");
    let motion = send_rpc(
        &mut ws,
        "tel-motion",
        "mobile.motion",
        json!({ "activity": "walking", "stairs_climbed_floors": 4 }),
    )
    .await;
    assert_eq!(motion["ok"], true, "mobile.motion failed: {motion}");
    let dev = send_rpc(
        &mut ws,
        "tel-dev",
        "mobile.device",
        json!({
            "posture": "sitting",
            "posture_secs": 120,
            "gesture": "nod",
            "turn": "left",
            "micro_motion": "rhythmic_bob",
            "yaw_deg": 18.5,
            "pitch_deg": -2.0,
            "roll_deg": 0.5,
            "charging": true,
            "earbud_connected": true,
            "left_in_ear": true,
            "right_in_ear": true,
            "phone_night": "dark_room"
        }),
    )
    .await;
    assert_eq!(dev["ok"], true, "mobile.device failed: {dev}");
    let loc = send_rpc(
        &mut ws,
        "tel-loc",
        "mobile.life_state",
        json!({ "location": { "lat": 35.68, "lon": 139.76, "moving_away_m": 450.0 } }),
    )
    .await;
    assert_eq!(loc["ok"], true, "mobile.life_state failed: {loc}");
    let now_ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    for slot in [
        SenseSlotId::Hr,
        SenseSlotId::SleepRest,
        SenseSlotId::Steps,
        SenseSlotId::Workout,
        SenseSlotId::AudioExposureLoud,
        SenseSlotId::Motion,
        SenseSlotId::HeadPosture,
        SenseSlotId::HeadGesture,
        SenseSlotId::HeadTurn,
        SenseSlotId::HeadMicro,
        SenseSlotId::MovingAway,
        SenseSlotId::StairsClimbed,
        SenseSlotId::PhonePowerFocus,
        SenseSlotId::Earbud,
        SenseSlotId::PhoneNight,
    ] {
        assert!(
            rt.world.get_sense_value(slot, now_ts + 1.0).is_some(),
            "expected mobile telemetry slot {slot:?} populated in LiveWorld"
        );
    }

    // 5. Live SensoryPulse -> SubconsciousPump -> ContinuousMind::run_proactive_turn (ZERO empty user DB rows!)
    *brain.reply_json.lock() = json!({
        "interpretation": "Someone walked into the room behind him, stay discreet.",
        "inner_thought": "Better stay quiet while someone else is right behind him.",
        "voice": ""
    })
    .to_string();
    let user_rows_before = rt
        .coordinator
        .active_mind()
        .db
        .events(Some(&["user"]), 0, 0.0, 50, None)
        .len();
    let reqs_before = brain.seen_requests.lock().len();
    rt.world
        .emit_pulse(wife_services::senses::world_state::SensoryPulse::CameraFrame {
            frame: make_bright_frame(32, 24),
            description: "someone walked into the room behind him".into(),
            third_person_detected: true,
            at: now_ts,
        });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while brain.seen_requests.lock().len() <= reqs_before && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    }
    assert!(
        brain.seen_requests.lock().len() > reqs_before,
        "live SubconsciousPump must wake ContinuousMind::run_proactive_turn"
    );
    let user_rows_after = rt
        .coordinator
        .active_mind()
        .db
        .events(Some(&["user"]), 0, 0.0, 50, None)
        .len();
    assert_eq!(
        user_rows_after, user_rows_before,
        "proactive turn MUST NOT insert bogus empty user rows into SQLite"
    );
    assert!(
        !brain.live_emotions.lock().is_empty(),
        "live SubconsciousPump must push lock-free set_live_emotion"
    );

    rt.stop();
    bus.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_turn_preserves_persona_memory_policy_cvecs_listening_consolidation_and_single_ui_emitter() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};

    let root = setup_temp_app_home("full_turn");
    let bus = OutputBus::new();
    let ui_thoughts = Arc::new(Mutex::new(Vec::<String>::new()));
    let ui_finals = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let ui_cancels = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let t_c = Arc::clone(&ui_thoughts);
    let r_c = Arc::clone(&ui_finals);
    let c_c = Arc::clone(&ui_cancels);
    let _st = bus.subscribe_kinds(
        &[OutputEventKind::ThoughtDelta],
        Arc::new(move |ev| {
            if let OutputEvent::ThoughtDelta { delta, .. } = ev {
                t_c.lock().push(delta.clone());
            }
        }),
    );
    let _sr = bus.subscribe_kinds(
        &[OutputEventKind::TurnStreamEnded],
        Arc::new(move |ev| r_c.lock().push(ev.clone())),
    );
    let _sc = bus.subscribe_kinds(
        &[OutputEventKind::TurnAborted],
        Arc::new(move |ev| c_c.lock().push(ev.clone())),
    );

    let brain = Arc::new(FullTraceBrain::new(
        json!({
            "inner_thought": "He mentioned coffee, I remember our rainy morning together.",
            "voice": "Want me to keep you company while you brew a cup?"
        })
        .to_string(),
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
    rt.coordinator.set_sync_post_turn(true);

    // Seed WifeMemory v2 memory, lived_attitude, emotion impulse, and strict PreferencePolicy.
    let mind = rt.coordinator.active_mind();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let _ = mind.memory.remember(
        "Last Sunday we drank hand-pour coffee while listening to jazz",
        "experience",
        None,
        Some(now - 3600.0),
        None,
    );
    let _ = mind.memory.remember(
        "He went hiking along the mountain trail in autumn",
        "experience",
        None,
        Some(now - 7200.0),
        None,
    );
    let _ = mind.memory.remember(
        "We fixed a rusty bicycle chain in the garage",
        "experience",
        None,
        Some(now - 10800.0),
        None,
    );
    let _ = record_exposure(
        &mind.db,
        &ExposureInput {
            target: "rainy coffee morning",
            arousal_intensity: 0.72,
            valence_bias: 0.80,
            dominant_emotion: "happy",
            attitude_summary: "Warm cozy nostalgia for rainy coffee mornings",
            source_event_id: None,
            embedding: None,
            now: Some(now - 600.0),
        },
    );
    mind.emotions.heard("affection", None, false, Some(now));
    let strict_settings = wife_mind::preference_policy::Settings::parse(json!({
        "camera_enabled": false,
        "sees_screen": false
    }))
    .unwrap();
    mind.db
        .save_requirement("keep camera and screen off", None, Some(now), None, Some(&strict_settings));
    rt.reload_policy().unwrap();

    // Execute same-language user turn (her_lang=ja, his_lang=ja).
    rt.coordinator.set_his_lang(wife_i18n::Lang::Ja);
    let outcome = rt
        .coordinator
        .handle_user_input(
            "thinking about brewing hand-pour coffee with jazz",
            UserInputOptions::default(),
        )
        .expect("turn succeeds");
    assert_eq!(
        outcome.reply,
        "Want me to keep you company while you brew a cup?"
    );

    let reqs = brain.seen_requests.lock().clone();
    assert_eq!(reqs.len(), 1);
    let sys_prompt = &reqs[0].messages[0].1;
    let user_prompt = &reqs[0].messages.last().unwrap().1;
    // P0-3: Real CharacterCardV6View preserved (NOT wiped to Default!).
    assert!(sys_prompt.contains("devoted"), "personality must be preserved in L3");
    assert!(sys_prompt.contains("right here beside you"), "catchphrases must be preserved in L3");
    assert!(sys_prompt.contains("Warm observant late-night companion"), "summary must be preserved in L3");
    assert!(sys_prompt.contains("rainy coffee morning"), "localized lived_attitudes must be in L3");
    // P0-3: Real WifeMemory v2 recall + time anchor injected into L5.
    assert!(user_prompt.contains("hand-pour coffee"), "recalled memory must be injected into L5: {user_prompt}");
    // P0-3: Real control_vectors computed from DB Emotions (NOT empty Vec::new()!).
    assert!(
        !reqs[0].control_vectors.is_empty(),
        "control_vectors must be computed from DB Emotions"
    );
    // P0-3: ContextEpochState persisted to SQLite KV!
    assert!(
        mind.db.get_kv("context_epoch_state").is_some(),
        "ContextEpochState must be persisted via save_to_db"
    );

    // P0-5: listening::apply persisted new memory from listen output!
    let listen_recalled = mind.memory.recall_structured(&wife_mind::memory::RecallRequest {
        channels: wife_mind::memory::MemoryQueryChannels {
            primary: "dark roast pour-over coffee",
            recent_context: &[],
            ambient_cues: &[],
        },
        now: Some(now + 10.0),
        ..Default::default()
    });
    assert!(
        listen_recalled
            .iter()
            .any(|v| v["content"].as_str().unwrap_or("").contains("dark roast")),
        "listening::apply must persist facts into Memory: {listen_recalled:?}"
    );

    // P0-5: Offline CLS consolidation invokes brain with consolidation_schema() (NOT empty JSON!).
    let ev_ids: Vec<i64> = mind
        .db
        .events(Some(&["user"]), 0, 0.0, 10, None)
        .into_iter()
        .map(|e| e.id)
        .collect();
    let eid = ev_ids[0];
    *brain.consolidation_json.lock() = json!({
        "themed_episodes": [{
            "theme": "coffee_ritual",
            "summary": "Shared a quiet morning talking about brewing pour-over coffee",
            "evidence_ids": [format!("E{eid}")]
        }],
        "duplicate_merges": [],
        "attitude_updates": [{
            "target": "pour-over coffee",
            "arousal_intensity": 0.65,
            "valence_bias": 0.75,
            "dominant_emotion": "happy",
            "attitude_summary": "Fond of making coffee together",
            "evidence_ids": [format!("E{eid}")]
        }]
    })
    .to_string();
    let _ = mind
        .memory
        .remember("He also likes medium roast beans", "user_statement", Some(eid), Some(now + 1.0), None);
    let cons_report = rt
        .coordinator
        .run_consolidation_pass(now + 5.0, true)
        .expect("consolidation succeeds")
        .expect("consolidation produced report");
    assert_eq!(cons_report.themed_episodes_written, 1);
    assert_eq!(cons_report.attitudes_evolved, 1);
    assert!(
        brain.seen_adapter_tasks.lock().iter().any(|t| t == "reflect"),
        "consolidation must invoke brain adapter_call with reflect/consolidation_schema"
    );

    // P1-1: Single-emitter UI verification on typed OutputBus.
    let thoughts = ui_thoughts.lock().join("");
    assert!(
        thoughts.contains("rainy morning"),
        "OutputBus must emit ThoughtDelta with inner thought: {thoughts:?}"
    );
    let finals = ui_finals.lock().clone();
    assert_eq!(
        finals.len(),
        1,
        "OutputBus must emit exactly ONE TurnStreamEnded (zero double/triple posting): {finals:?}"
    );
    assert!(ui_cancels.lock().is_empty());

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn barge_in_kv_rollback_matches_spoken_prefix_and_records_unspoken_remainder() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};

    let root = setup_temp_app_home("barge_in");
    let bus = OutputBus::new();
    let cancels = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let c_c = Arc::clone(&cancels);
    let _sub = bus.subscribe_kinds(
        &[OutputEventKind::TurnAborted],
        Arc::new(move |ev| c_c.lock().push(ev.clone())),
    );

    let brain = Arc::new(FullTraceBrain::new(
        json!({
            "inner_thought": "He is right here",
            "voice": "Hello darling, I missed you so much today"
        })
        .to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Simulate physical barge-in mid-stream (voice=false -> nothing played to speakers yet,
    // so full_spoken is plain reply text, heard_prefix is "", and SenseSlotId::InterruptedUnsaid holds the unspoken remainder!).
    *brain.on_stream_hook.lock() = Some(Arc::new(move |_req, cancel| {
        cancel.store(true, Ordering::Release);
    }));

    let mut opts = UserInputOptions::default();
    opts.voice = false;
    let outcome = rt
        .coordinator
        .handle_user_input("hey", opts)
        .expect("barge-in turn returns Ok(interrupted)");
    assert!(outcome.interrupted);

    let commits = brain.delivered_commits.lock().clone();
    assert_eq!(commits.len(), 1);
    let (full_spoken, heard_prefix) = &commits[0];
    assert!(
        !full_spoken.starts_with('{'),
        "commit_delivered_text MUST receive plain spoken text, NEVER raw JSON: {full_spoken}"
    );
    assert!(
        full_spoken.starts_with(heard_prefix),
        "full_spoken ({full_spoken:?}) must start with heard_prefix ({heard_prefix:?})"
    );
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    match rt.world.get_sense_value(SenseSlotId::InterruptedUnsaid, now + 1.0) {
        Some(SlotValue::InterruptedUnsaid { words: unsaid }) => {
            assert!(
                unsaid.contains("missed you"),
                "SenseSlotId::InterruptedUnsaid must hold the UNSPOKEN remainder, got: {unsaid}"
            );
        }
        other => panic!("expected SlotValue::InterruptedUnsaid, got {other:?}"),
    }
    assert!(
        !cancels.lock().is_empty(),
        "OutputBus must emit TurnAborted on barge-in abort"
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn switch_character_updates_voice_dir_and_clears_character_scoped_slots() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};

    let root = setup_temp_app_home("switch_char");
    let brain = Arc::new(FullTraceBrain::new(
        json!({ "inner_thought": "ok", "voice": "hi" }).to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(brain as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    assert!(rt.active_voice_dir().contains("char_a"));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    rt.world.record_interrupted_unsaid("stale unsaid line", now);
    assert!(rt.world.get_sense_value(SenseSlotId::InterruptedUnsaid, now).is_some());

    let switched = rt.switch_character("char_b").expect("switch_character succeeds");
    assert_eq!(switched.id, "char_b");
    assert!(
        rt.active_voice_dir().contains("char_b"),
        "switch_character must update VoiceOutPipeline voice_dir, got {}",
        rt.active_voice_dir()
    );
    assert!(
        rt.world.get_sense_value(SenseSlotId::InterruptedUnsaid, now + 1.0).is_none(),
        "switch_character must clear stale character-scoped slots in LiveWorld"
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn subconscious_cross_modal_proust_recall_triggers_with_empty_text_via_query_vectors() {
    use wife_services::models::traits::MultimodalEmbedder;

    struct FixedMultimodalEmbedder {
        vec: Vec<f32>,
    }

    impl wife_mind::memory::EmbedClient for FixedMultimodalEmbedder {
        fn embed(&self, texts: &[String], _is_query: bool) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| self.vec.clone()).collect())
        }

        fn model_name(&self) -> &str {
            "fixed-test-embedder"
        }

        fn thresholds(&self) -> (f64, f64, f64) {
            (0.45, 0.50, 0.55)
        }
    }

    impl MultimodalEmbedder for FixedMultimodalEmbedder {
        fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| self.vec.clone()).collect())
        }

        fn embed_image_rgb(&self, _frame: &RgbFrame) -> Result<Vec<f32>> {
            Ok(self.vec.clone())
        }
    }

    let mut v = vec![0.0f32; wife_mind::memory::MEDIA_DIM];
    v[0] = 1.0;
    let emb = Arc::new(FixedMultimodalEmbedder { vec: v });
    let (mut mind_raw, dir) = make_test_mind("proust_cross_modal");
    let db = Arc::clone(&mind_raw.db);
    let mem = Arc::new(Memory::new(
        Arc::clone(&db),
        Some(Arc::clone(&emb) as Arc<dyn wife_mind::memory::EmbedClient>),
        true,
    ));
    let _ = mem.remember(
        "The blue ceramic mug from our trip to Kyoto",
        "experience",
        None,
        Some(1000.0),
        None,
    );
    let _ = &mut mind_raw;

    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(RecordingBrain::new("{}"));
    let sub = SubconsciousAttention::new(
        Arc::clone(&world),
        brain as Arc<dyn BrainClient>,
        Some(emb as Arc<dyn MultimodalEmbedder>),
        None,
    );

    // Only the visual embedding can trigger recall for this empty description.
    let snap = sub.absorb_pulse(
        &wife_services::senses::world_state::SensoryPulse::CameraFrame {
            frame: make_bright_frame(32, 32),
            description: String::new(),
            third_person_detected: false,
            at: 1050.0,
        },
        Some(&db),
        Some(&mem),
        1050.0,
    );
    assert!(
        snap.last_proust_hit
            .as_deref()
            .unwrap_or("")
            .contains("blue ceramic mug"),
        "visual probe_vec must trigger cross-modal Proust recall via RecallRequest.query_vectors even when description is empty: {snap:?}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_c_p0a_mid_turn_barge_in_unblocked_with_sustained_probe() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::senses::world_state::SensoryPulse;

    let root = setup_temp_app_home("wave_c_p0a_barge_in");
    let bus = OutputBus::new();
    let cancels = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let c_c = Arc::clone(&cancels);
    let _sub = bus.subscribe_kinds(
        &[OutputEventKind::TurnAborted],
        Arc::new(move |ev| c_c.lock().push(ev.clone())),
    );

    let brain = Arc::new(FullTraceBrain::new(
        json!({
            "inner_thought": "Answering slowly while he interrupts.",
            "voice": "Let me tell you a long story about what happened today"
        })
        .to_string(),
    ));
    let turn_started = Arc::new(AtomicBool::new(false));
    let started_c = Arc::clone(&turn_started);
    let was_cancelled_mid_flight = Arc::new(AtomicBool::new(false));
    let cancelled_c = Arc::clone(&was_cancelled_mid_flight);
    *brain.on_stream_hook.lock() = Some(Arc::new(move |_req, cancel| {
        started_c.store(true, Ordering::Release);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if cancel.load(Ordering::Acquire) {
                cancelled_c.store(true, Ordering::Release);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }));

    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Disable voiceprint_check in DB PreferencePolicy so SustainedBargeInProbe (verified: false) MUST interrupt!
    {
        let mind = rt.coordinator.active_mind();
        let settings =
            wife_mind::preference_policy::Settings::parse(json!({ "voiceprint_check": false }))
                .unwrap();
        mind.db.save_requirement(
            "disable voiceprint check",
            None,
            Some(1.0),
            None,
            Some(&settings),
        );
        rt.reload_policy().unwrap();
    }
    assert!(!wife_mind::preference_policy::PreferencePolicy::from_db(
        &rt.coordinator.active_mind().db
    )
    .voiceprint_check);

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    rt.world.emit_pulse(SensoryPulse::UserVoice {
        timing: None,
        text: "tell me about your day".into(),
        alt_hint: String::new(),
        prosody: String::new(),
        route: wife_mind::brain::TurnRoute::default(),
        at: now,
    });

    // Wait until the turn worker has entered stream_turn.
    let wait_start = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !turn_started.load(Ordering::Acquire) && std::time::Instant::now() < wait_start {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        turn_started.load(Ordering::Acquire),
        "SubconsciousPump must dispatch UserVoice to background turn worker"
    );

    // Fire unverified SustainedBargeInProbe BargeIn while the 5s turn is mid-flight!
    let t_barge = std::time::Instant::now();
    rt.world.emit_pulse(SensoryPulse::BargeIn {
        source: "desktop_mic".into(),
        verified: false,
        at: now + 0.2,
    });

    let wait_cancel = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !was_cancelled_mid_flight.load(Ordering::Acquire)
        && std::time::Instant::now() < wait_cancel
    {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        was_cancelled_mid_flight.load(Ordering::Acquire),
        "P0-A: BargeIn(verified=false, voiceprint_check=false) MUST interrupt active turn immediately"
    );
    assert!(
        t_barge.elapsed() < std::time::Duration::from_secs(2),
        "barge-in must not wait for 5s turn completion (took {:?})",
        t_barge.elapsed()
    );
    let wait_ui = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while cancels.lock().is_empty() && std::time::Instant::now() < wait_ui {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(!cancels.lock().is_empty(), "Topic::ReplyCancel must be emitted");

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_c_p0b_zero_empty_turns_on_telemetry_uplink_and_unknown_rpc() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::addons::frame::{
        encode_binary_frame, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };

    let root = setup_temp_app_home("wave_c_p0b_zero_empty");
    let brain = Arc::new(FullTraceBrain::new(
        json!({ "inner_thought": "ok", "voice": "hi" }).to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Enable mobile telemetry policy switches so mobile.life_state is accepted.
    {
        let mind = rt.coordinator.active_mind();
        let settings = wife_mind::preference_policy::Settings::parse(json!({
            "motion_activity_enabled": true,
            "device_state_enabled": true,
            "location_enabled": true
        }))
        .unwrap();
        mind.db.save_requirement("allow telemetry", None, Some(1.0), None, Some(&settings));
        rt.reload_policy().unwrap();
    }

    let phone = rt
        .addon
        .auth()
        .pair_phone("phone-b", "PhoneB", Some("tok-b".into()));
    let url = format!("ws://{}{}", rt.bound_addon_addr, ADDON_WS_PATH);
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": phone.pair_token,
            "session": "sess-b"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // Sample counts BEFORE sending telemetry, binary uplink, and unknown RPC!
    let user_rows_before = rt
        .coordinator
        .active_mind()
        .db
        .events(Some(&["user"]), 0, 0.0, 50, None)
        .len();
    let brain_reqs_before = brain.seen_requests.lock().len();

    // 1. mobile.life_state
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "ls-b",
            "method": "mobile.life_state",
            "body": {
                "session": "sess-b",
                "motion": { "walking": true },
                "device": { "charging": true },
                "location": { "lat": 35.68, "lon": 139.76 }
            }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let Message::Text(ls_txt) = ws.next().await.unwrap().unwrap() else {
        panic!("expected life_state response");
    };
    let ls_resp: serde_json::Value = serde_json::from_str(&ls_txt).unwrap();
    assert_eq!(ls_resp["ok"], true);

    // 2. Raw binary audio uplink chunks (non-upload stream ID)
    for _ in 0..5 {
        ws.send(Message::Binary(encode_binary_frame(777, &[0u8; 640])))
            .await
            .unwrap();
    }

    // 3. Unknown RPC method -> MUST return explicit 404 error (never spawn empty user turn!)
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "unk-1",
            "method": "nonexistent.bogus_method",
            "body": {}
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let Message::Text(unk_txt) = ws.next().await.unwrap().unwrap() else {
        panic!("expected unknown rpc error response");
    };
    let unk_resp: serde_json::Value = serde_json::from_str(&unk_txt).unwrap();
    assert_eq!(unk_resp["ok"], false);
    assert_eq!(unk_resp["body"]["status"], 404);

    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    let user_rows_after = rt
        .coordinator
        .active_mind()
        .db
        .events(Some(&["user"]), 0, 0.0, 50, None)
        .len();
    assert_eq!(
        user_rows_after, user_rows_before,
        "P0-B: telemetry/uplink/unknown RPC MUST create 0 empty kind='user' rows in SQLite"
    );
    assert_eq!(
        brain.seen_requests.lock().len(),
        brain_reqs_before,
        "P0-B: telemetry/uplink/unknown RPC MUST trigger 0 LLM turns"
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_c_p0c_real_addon_sdk_wire_tokens_binary_framing_voiceprint_and_nonblocking_cancel() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::addons::auth::AddonAuth;
    use wife_services::outputs::addons::frame::{
        split_binary_frame, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };
    use wife_services::outputs::DownlinkAudioPacket;

    let root = setup_temp_app_home("wave_c_p0c_wire");
    // Create real data/mobile/devices.json BEFORE bootstrap so is_auth_required() == true!
    let devices_dir = root.join("data/mobile");
    std::fs::create_dir_all(&devices_dir).unwrap();
    std::fs::write(
        devices_dir.join("devices.json"),
        json!([{ "dev": "dev-abc", "key": "paired-key-123", "name": "MyPhone" }]).to_string(),
    )
    .unwrap();

    let brain = Arc::new(FullTraceBrain::new(
        json!({ "inner_thought": "thinking", "voice": "hello from wire" }).to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    assert!(rt.addon.auth().is_auth_required());
    let actual_port = rt.bound_addon_addr.port();

    // 1. Disk-provisioned id-<addon_id>.token MUST exist and authenticate BOTH wife-mobile & touhou-little-maid!
    let mobile_tok_path = AddonAuth::credential_path(&root, actual_port, MOBILE_ADDON_ID);
    let maid_tok_path = AddonAuth::credential_path(&root, actual_port, "touhou-little-maid");
    assert!(mobile_tok_path.is_file(), "missing {}", mobile_tok_path.display());
    assert!(maid_tok_path.is_file(), "missing {}", maid_tok_path.display());
    let mobile_token = std::fs::read_to_string(&mobile_tok_path).unwrap().trim().to_string();
    let maid_token = std::fs::read_to_string(&maid_tok_path).unwrap().trim().to_string();

    let url = format!("ws://{}{}", rt.bound_addon_addr, ADDON_WS_PATH);
    let (mut ws_mob, _) = connect_async(&url).await.expect("mobile ws connect");
    ws_mob
        .send(Message::Text(
            json!({
                "type": "hello",
                "version": ADDON_PROTOCOL_VERSION,
                "addon_id": MOBILE_ADDON_ID,
                "token": mobile_token,
                "session": "mob-wire-1"
            })
            .to_string(),
        ))
        .await
        .unwrap();
    let Message::Text(mob_ready_txt) = ws_mob.next().await.unwrap().unwrap() else {
        panic!("expected ready frame for wife-mobile");
    };
    let mob_ready: serde_json::Value = serde_json::from_str(&mob_ready_txt).unwrap();
    assert_eq!(mob_ready["type"], "ready");
    assert_eq!(mob_ready["her_lang"], "ja");

    let (mut ws_maid, _) = connect_async(&url).await.expect("maid ws connect");
    ws_maid
        .send(Message::Text(
            json!({
                "type": "hello",
                "version": ADDON_PROTOCOL_VERSION,
                "addon_id": "touhou-little-maid",
                "token": maid_token,
                "session": "mc-world-1"
            })
            .to_string(),
        ))
        .await
        .unwrap();
    let Message::Text(maid_ready_txt) = ws_maid.next().await.unwrap().unwrap() else {
        panic!("expected ready frame for touhou-little-maid");
    };
    let maid_ready: serde_json::Value = serde_json::from_str(&maid_ready_txt).unwrap();
    assert_eq!(maid_ready["type"], "ready");

    async fn rpc(
        ws: &mut tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        id: &str,
        method: &str,
        body: serde_json::Value,
    ) -> serde_json::Value {
        ws.send(Message::Text(
            json!({ "type": "request", "id": id, "method": method, "body": body }).to_string(),
        ))
        .await
        .unwrap();
        loop {
            if let Some(Ok(Message::Text(txt))) = ws.next().await {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "response" && v["id"] == id {
                    return v;
                }
            }
        }
    }

    // 2. voiceprint { action: "count" | "clear" } with zero-byte upload -> returns {"count": 0}!
    let vp_cnt = rpc(&mut ws_mob, "vp-1", "voiceprint", json!({ "action": "count" })).await;
    assert_eq!(vp_cnt["ok"], true, "voiceprint count failed: {vp_cnt}");
    assert_eq!(vp_cnt["body"]["count"], 0);
    let vp_clr = rpc(&mut ws_mob, "vp-2", "voiceprint", json!({ "action": "clear" })).await;
    assert_eq!(vp_clr["ok"], true, "voiceprint clear failed: {vp_clr}");
    assert_eq!(vp_clr["body"]["count"], 0);

    // 3. v1 RPCs: context, avatar, events (with danger->protect), voice-bank, audio-result, action-result, offline
    let ctx_resp = rpc(&mut ws_mob, "ctx-1", "context", json!({ "limit": 5 })).await;
    assert_eq!(ctx_resp["ok"], true);
    assert_eq!(ctx_resp["body"]["available"], true);
    assert_eq!(ctx_resp["body"]["character"], "char_a");

    let av_resp = rpc(&mut ws_mob, "av-1", "avatar", json!({})).await;
    assert_eq!(av_resp["ok"], true);
    assert!(av_resp["body"].get("avatar_id").is_some());

    let vb_resp = rpc(&mut ws_maid, "vb-1", "voice-bank", json!({ "voice_bank": "voice_bank/minecraft" })).await;
    assert_eq!(vb_resp["ok"], true);
    assert_eq!(vb_resp["body"]["character"], "char_a");

    let ev_resp = rpc(
        &mut ws_maid,
        "ev-1",
        "events",
        json!({ "events": [{ "text": "zombie attacking player", "danger": true }] }),
    )
    .await;
    assert_eq!(ev_resp["ok"], true);
    assert_eq!(ev_resp["body"]["accepted"], 1);

    let ar_resp = rpc(&mut ws_mob, "ar-1", "audio-result", json!({ "id": 1, "played": true, "final": true })).await;
    assert_eq!(ar_resp["ok"], true);

    let act_resp = rpc(&mut ws_maid, "act-1", "action-result", json!({ "results": [{ "ok": true }] })).await;
    assert_eq!(act_resp["ok"], true);

    let off_mob = rpc(&mut ws_mob, "off-1", "offline", json!({})).await;
    assert_eq!(off_mob["ok"], false);
    assert_eq!(off_mob["body"]["status"], 501);
    let off_maid = rpc(&mut ws_maid, "off-2", "offline", json!({})).await;
    assert_eq!(off_maid["ok"], false);
    assert_eq!(off_maid["body"]["status"], 403);

    // 4. Downlink audio framing MUST emit `binary.start` -> binary PCM -> `binary.end` (+ audio.meta/expression.update)
    let sub_r = rpc(
        &mut ws_mob,
        "sub-audio",
        "subscribe",
        json!({ "topics": ["audio.meta", "expression.update", "reply.final"], "audio": true, "session": "mob-wire-1" }),
    )
    .await;
    assert_eq!(sub_r["ok"], true);

    let pcm_payload = vec![0x2Au8; 1024];
    let (sent, mute_local) = rt.addon.forward_downlink_audio_for_turn(&DownlinkAudioPacket {
        sample_rate: 32000,
        channels: 2,
        pcm: &pcm_payload,
        turn_id: Some(77),
        channel: MOBILE_ADDON_ID,
        session: "mob-wire-1",
    });
    assert_eq!(sent, 1);
    assert!(mute_local);

    let mut saw_start = false;
    let mut saw_pcm = false;
    let mut saw_end = false;
    let mut stream_id = 0u64;
    let dl_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !(saw_start && saw_pcm && saw_end) && std::time::Instant::now() < dl_deadline {
        let msg = tokio::time::timeout(std::time::Duration::from_millis(500), ws_mob.next())
            .await
            .expect("downlink frame timeout")
            .unwrap()
            .unwrap();
        match msg {
            Message::Text(txt) => {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                let ty = v["type"].as_str().unwrap_or("");
                assert_ne!(ty, "audio.downlink", "legacy audio.downlink framing is forbidden");
                if ty == "binary.start" {
                    saw_start = true;
                    stream_id = v["body"]["stream_id"].as_u64().unwrap();
                    assert_eq!(v["body"]["kind"], "tts");
                    assert_eq!(v["body"]["mime"], "audio/pcm");
                    assert_eq!(v["body"]["sample_rate"], 32000);
                    assert_eq!(v["body"]["channels"], 2);
                } else if ty == "binary.end" {
                    assert_eq!(v["body"]["stream_id"].as_u64().unwrap(), stream_id);
                    saw_end = true;
                }
            }
            Message::Binary(bin) => {
                let (sid, data) = split_binary_frame(&bin).expect("valid binary frame");
                assert_eq!(sid, stream_id);
                assert_eq!(data, pcm_payload.as_slice());
                saw_pcm = true;
            }
            _ => {}
        }
    }
    assert!(saw_start && saw_pcm && saw_end, "must receive binary.start -> PCM -> binary.end");

    // 5. Non-blocking WS receive loop: slow `input` runs in spawn_blocking so `Ping` and `cancel`
    //    on the SAME WebSocket are processed IMMEDIATELY!
    let input_started = Arc::new(AtomicBool::new(false));
    let input_started_c = Arc::clone(&input_started);
    *brain.on_stream_hook.lock() = Some(Arc::new(move |_req, cancel| {
        input_started_c.store(true, Ordering::Release);
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < dl {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }));

    ws_maid
        .send(Message::Text(
            json!({
                "type": "request",
                "id": "slow-in",
                "method": "input",
                "body": { "text": "slow turn test", "session": "mc-world-1", "wait": true }
            })
            .to_string(),
        ))
        .await
        .unwrap();
    let wait_in = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !input_started.load(Ordering::Acquire) && std::time::Instant::now() < wait_in {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(input_started.load(Ordering::Acquire));

    // Send Ping + cancel on the SAME WebSocket while slow-in is blocked!
    let t_ping = std::time::Instant::now();
    ws_maid.send(Message::Ping(b"alive".to_vec())).await.unwrap();
    let cancel_resp = rpc(&mut ws_maid, "can-1", "cancel", json!({ "turn_id": 0 })).await;
    assert_eq!(cancel_resp["ok"], true);
    assert!(
        t_ping.elapsed() < std::time::Duration::from_secs(2),
        "cancel on same WS must not block behind 5s slow input"
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_c_p0d_set_tool_context_preserves_wiring_and_declares_full_valid_catalog() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::addons::auth::AddonAuth;
    use wife_services::outputs::addons::frame::{ADDON_PROTOCOL_VERSION, ADDON_WS_PATH};
    use wife_services::outputs::tools::tool_dispatcher::{
        ToolDispatcher, ToolExecutorBackend, ToolInvocation,
    };

    let root = setup_temp_app_home("wave_c_p0d_tools");
    let brain = Arc::new(FullTraceBrain::new(
        json!({ "inner_thought": "ok", "voice": "done" }).to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(brain as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Enable all tool policies so full catalog is active.
    {
        let mind = rt.coordinator.active_mind();
        let settings = wife_mind::preference_policy::Settings::parse(json!({
            "her_life_enabled": true,
            "her_pc_enabled": true,
            "his_pc_control_allowed": true,
            "addons_acting_allowed": true
        }))
        .unwrap();
        mind.db.save_requirement("allow tools", None, Some(1.0), None, Some(&settings));
        rt.reload_policy().unwrap();
    }

    // Register a live addon tool over WS.
    let actual_port = rt.bound_addon_addr.port();
    let tok_path = AddonAuth::credential_path(&root, actual_port, "touhou-little-maid");
    let tok = std::fs::read_to_string(tok_path).unwrap().trim().to_string();
    let url = format!("ws://{}{}", rt.bound_addon_addr, ADDON_WS_PATH);
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": "touhou-little-maid",
            "token": tok,
            "session": "w1"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "reg-tool",
            "method": "tools.register",
            "body": {
                "session": "w1",
                "tools": [{
                    "name": "open_chest",
                    "description": "Open a chest",
                    "parameters": { "type": "object", "properties": {} }
                }]
            }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // Mimic desktop `main.rs:219-227`: update ToolContext to attach show_her_pc!
    let mut ctx = rt.coordinator.tool_context();
    ctx.show_her_pc = Some(Arc::new(|_| Ok(())));
    rt.coordinator.set_tool_context(ctx.clone());

    // Declared tools MUST include local tools AND the dynamically registered addon tool (proving addon_delegate was NOT wiped!).
    let catalog = rt.coordinator.declared_tools();
    let names: Vec<String> = catalog
        .iter()
        .filter_map(|v| v["name"].as_str().map(str::to_string))
        .collect();
    for expected in [
        "calculate",
        "weather",
        "look_up",
        "bilibili_search",
        "her_pc_open",
        "her_box_start",
        "pc_volume",
        "pc_media",
        "pc_focus_window",
        "pc_press_key",
        "touhou-little-maid/open_chest",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "P0-D: declared_tools must include {expected}, got: {names:?}"
        );
    }

    // Every single local tool name in catalog MUST be recognized by ToolDispatcher::execute (zero "unknown tool:" errors!).
    // Isolate all live OS/browser/network tool backends so cargo test NEVER mutates OS audio/media or launches Chrome.
    struct SharedMockInput(Arc<wife_services::drivers::pc_control::MockInputBackend>);
    impl wife_services::drivers::pc_control::InputBackend for SharedMockInput {
        fn foreground(&self) -> (isize, String, String) {
            self.0.foreground()
        }
        fn send_vk(&self, stroke: wife_services::drivers::pc_control::KeyStroke) -> anyhow::Result<()> {
            self.0.send_vk(stroke)
        }
        fn send_mouse(&self, event: wife_services::drivers::pc_control::MouseEvent) -> anyhow::Result<()> {
            self.0.send_mouse(event)
        }
        fn enum_windows(&self) -> Vec<wife_services::drivers::pc_control::WindowInfo> {
            self.0.enum_windows()
        }
        fn focus_window(&self, hwnd: isize) -> anyhow::Result<()> {
            self.0.focus_window(hwnd)
        }
        fn close_window(&self, hwnd: isize, expected_pid: u32) -> anyhow::Result<bool> {
            self.0.close_window(hwnd, expected_pid)
        }
        fn sleep(&self, dur: std::time::Duration) {
            self.0.sleep(dur)
        }
    }

    let policy = wife_mind::preference_policy::PreferencePolicy::from_db(
        &rt.coordinator.active_mind().db,
    );
    let mock_input = Arc::new(wife_services::drivers::pc_control::MockInputBackend::default());
    let mut safe_ctx = ctx;
    safe_ctx.pc_control = Some(Arc::new(
        wife_services::drivers::pc_control::PcController::with_policy(
            Box::new(SharedMockInput(Arc::clone(&mock_input))),
            policy.clone(),
        ),
    ));
    safe_ctx.her_pc = None;
    safe_ctx.her_sandbox = None;
    safe_ctx.bilibili = None;
    safe_ctx.chrome_search = None;

    let dispatcher = ToolDispatcher::new(safe_ctx);
    for name in &names {
        if name.contains('/') {
            continue;
        }
        let res = dispatcher.execute(&ToolInvocation {
            tool_name: name.clone(),
            args: json!({}),
            turn_id: 1,
            policy: policy.clone(),
        });
        if name == "pc_volume" || name == "pc_media" {
            assert!(
                res.is_err(),
                "{name} with empty args must fail validation instead of triggering default mute/play_pause"
            );
        }
        if let Err(e) = res {
            let msg = e.to_string();
            assert!(
                !msg.starts_with("unknown tool:"),
                "P0-D: declared tool {name:?} is NOT handled by ToolDispatcher::execute: {msg}"
            );
        }
    }
    assert!(
        mock_input.sent_events.lock().is_empty(),
        "empty-arg tool sweep must emit zero mock key/volume/media events"
    );
    assert!(
        mock_input.mouse_events.lock().is_empty(),
        "empty-arg tool sweep must emit zero mock mouse events"
    );

    let stop_started = std::time::Instant::now();
    rt.stop();
    assert!(
        stop_started.elapsed() < std::time::Duration::from_secs(3),
        "WifeRuntime::stop() must complete promptly within bounded time"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_c_p1_voiced_bilingual_single_broadcast_voiceprint_ui_and_single_capture_pulse() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::addons::auth::AddonAuth;
    use wife_services::outputs::addons::frame::{
        ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };
    use wife_services::senses::camera::{CameraFrameInput, CameraSense};
    use wife_services::senses::world_state::SensoryPulse;

    let root = setup_temp_app_home("wave_c_p1_all");
    let bus = OutputBus::new();
    let ui_events = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let ui_notifies = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let ui_voice_partials = Arc::new(Mutex::new(Vec::<String>::new()));
    let ui_voice_pending = Arc::new(Mutex::new(Vec::<String>::new()));
    let r_c = Arc::clone(&ui_events);
    let n_c = Arc::clone(&ui_notifies);
    let vp_c = Arc::clone(&ui_voice_partials);
    let p_c = Arc::clone(&ui_voice_pending);
    let _s1 = bus.subscribe_kinds(
        &[
            OutputEventKind::VoiceDelta,
            OutputEventKind::SubtitleDelta,
            OutputEventKind::TurnStreamEnded,
        ],
        Arc::new(move |ev| r_c.lock().push(ev.clone())),
    );
    let _s2 = bus.subscribe_kinds(
        &[OutputEventKind::Notify],
        Arc::new(move |ev| {
            if let OutputEvent::Notify { payload, .. } = ev {
                n_c.lock().push(payload.clone());
            }
        }),
    );
    let _s3 = bus.subscribe_kinds(
        &[OutputEventKind::VoicePartial],
        Arc::new(move |ev| {
            if let OutputEvent::VoicePartial { text, .. } = ev {
                vp_c.lock().push(text.clone());
            }
        }),
    );
    let _s4 = bus.subscribe_kinds(
        &[OutputEventKind::VoicePendingConfirm],
        Arc::new(move |ev| {
            if let OutputEvent::VoicePendingConfirm { text, .. } = ev {
                p_c.lock().push(text.clone());
            }
        }),
    );

    let brain = Arc::new(FullTraceBrain::new(
        r#"{"voice":"Wait.","follow_beat":{"pause_ms":800,"voice":"Second beat tail."},"inner_thought":"Two beats with a natural pause."}"#
            .to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Connect a WS client subscribed to reply.final and character.changed.
    let actual_port = rt.bound_addon_addr.port();
    let mob_tok = std::fs::read_to_string(AddonAuth::credential_path(
        &root,
        actual_port,
        MOBILE_ADDON_ID,
    ))
    .unwrap()
    .trim()
    .to_string();
    let url = format!("ws://{}{}", rt.bound_addon_addr, ADDON_WS_PATH);
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": mob_tok,
            "session": "p1-sess"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "sub-p1",
            "method": "subscribe",
            "body": { "topics": ["reply.final", "reply.delta", "character.changed", "expression.update"] }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // Execute a Double-beat turn (same-language ja->ja, TTS off -> voiced: false) and check single broadcast + DesktopUiSink "voiced"!
    rt.coordinator.set_his_lang(wife_i18n::Lang::Ja);
    let mut opts = UserInputOptions::default();
    opts.double_beat = Some(true);
    let outcome = rt
        .coordinator
        .handle_user_input("hi there", opts)
        .expect("turn succeeds");
    assert_eq!(outcome.follow_beat.as_deref(), Some("Second beat tail."));

    // P1-B: OutputBus MUST emit TurnStreamEnded { voiced: false } and follow_beat VoiceDelta when TTS is off!
    let evs = ui_events.lock().clone();
    assert!(!evs.is_empty());
    assert!(
        evs.iter().any(|ev| matches!(ev, OutputEvent::TurnStreamEnded { voiced: false, .. })),
        "P1-B: TurnStreamEnded must carry voiced: false when TTS is off: {evs:?}"
    );
    assert!(
        evs.iter().any(|ev| matches!(ev, OutputEvent::VoiceDelta { follow_beat: true, .. })),
        "P1-A/B: follow_beat delta must carry follow_beat: true"
    );

    // P1-B: Async bilingual SubtitleDelta emits is_final: true cleanly on OutputBus!
    let _ = rt.output_bus.emit(&OutputEvent::SubtitleDelta {
        turn_id: 999,
        text: "translated subtitle".into(),
        voiced: false,
        is_final: true,
    });
    assert!(
        ui_events.lock().iter().any(|ev| matches!(
            ev,
            OutputEvent::SubtitleDelta {
                turn_id: 999,
                is_final: true,
                voiced: false,
                ..
            }
        )),
        "P1-B: async bilingual SubtitleDelta completion must emit is_final: true and voiced: false"
    );

    // P1-C: Exactly ONE reply.final broadcast over WS (ZERO duplicate from MobileRelayOutputSink!)
    let mut reply_finals = 0usize;
    let collect_dl = std::time::Instant::now() + std::time::Duration::from_millis(250);
    while std::time::Instant::now() < collect_dl {
        match tokio::time::timeout(std::time::Duration::from_millis(60), ws.next()).await {
            Ok(Some(Ok(Message::Text(txt)))) => {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "reply.final" && v["body"]["turn_id"] == outcome.turn_id {
                    reply_finals += 1;
                }
            }
            _ => break,
        }
    }
    assert_eq!(
        reply_finals, 1,
        "P1-C: AddonOutputSink must be the SINGLE reply.final publisher (got {reply_finals})"
    );

    // P1-C: switch_character must emit character.changed over WS!
    let _ = rt.switch_character("char_b").expect("switch_character");
    let mut saw_char_changed = false;
    let cc_dl = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while !saw_char_changed && std::time::Instant::now() < cc_dl {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(std::time::Duration::from_millis(200), ws.next()).await
        {
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            if v["type"] == "character.changed" && v["body"]["character"] == "char_b" {
                saw_char_changed = true;
            }
        }
    }
    assert!(saw_char_changed, "P1-C: switch_character must publish character.changed");

    // P1-D: VoiceprintEnrolled -> Topic::Notify, PartialAsr -> Topic::VoicePartial, stage_pending_voice -> Topic::VoicePendingConfirm!
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    rt.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
        slot_index: Some(2),
        sample_count: 3,
        ok: true,
        at: now,
    });
    rt.world.emit_pulse(SensoryPulse::PartialAsr {
        utterance_id: 11,
        text: "partial caption".into(),
        at: now,
    });
    rt.coordinator
        .stage_pending_voice("confirm me".into(), UserInputOptions::default());

    let p1d_dl = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while std::time::Instant::now() < p1d_dl {
        let got_vp = ui_notifies
            .lock()
            .iter()
            .any(|v| v["kind"] == "voiceprint_enrolled" && v["sample_count"] == 3);
        let got_part = ui_voice_partials
            .lock()
            .iter()
            .any(|s| s == "partial caption");
        let got_pend = ui_voice_pending
            .lock()
            .iter()
            .any(|s| s == "confirm me");
        if got_vp && got_part && got_pend {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert!(
        ui_notifies
            .lock()
            .iter()
            .any(|v| v["kind"] == "voiceprint_enrolled" && v["slot_index"] == 2 && v["sample_count"] == 3),
        "P1-D: voiceprint_enrolled must reach OutputBus Notify"
    );
    assert!(
        ui_voice_partials.lock().iter().any(|s| s == "partial caption"),
        "P1-D: PartialAsr must publish OutputEvent::VoicePartial"
    );
    assert!(
        ui_voice_pending.lock().iter().any(|s| s == "confirm me"),
        "P1-D: stage_pending_voice must publish OutputEvent::VoicePendingConfirm"
    );

    // P1-F: Single CameraSense capture emits EXACTLY 1 SensoryPulse (no duplicate CameraGlance/ThirdPersonVisual)!
    let cam_world = Arc::new(LiveWorld::new());
    let mut cam_rx = cam_world.subscribe();
    let cam = CameraSense::new(Arc::clone(&cam_world), None);
    let _ = cam.observe_frame(CameraFrameInput {
        frame: make_bright_frame(32, 24),
        raw_vlm_json: Some(
            json!({
                "visible": true,
                "description": "someone behind him",
                "speaking": false,
                "occluded": false,
                "expression": "none",
                "confidence": 0.9
            })
            .to_string(),
        ),
        third_person_detected: true,
        at: now,
    });
    let mut cam_pulses = 0usize;
    while let Ok(p) = cam_rx.try_recv() {
        if !matches!(p, SensoryPulse::SlotUpdated { .. }) {
            cam_pulses += 1;
        }
    }
    assert_eq!(
        cam_pulses, 1,
        "P1-F: CameraSense::observe_frame must emit exactly 1 non-slot SensoryPulse per capture"
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

// =============================================================================
// Wave D Surgical Regression Tests (P0-1, P1-1, P1-3, P2 #2/#3/#4)
// =============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_d_p0_1_mobile_uplink_streaming_vad_orders_chunks_and_cleans_up_streams() {
    use futures_util::{SinkExt, StreamExt};
    use parking_lot::RwLock;
    use std::sync::atomic::AtomicUsize;
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::models::traits::{AsrEngine, VadEngine};
    use wife_services::outputs::addons::frame::{
        encode_binary_frame, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };
    use wife_services::outputs::addons::ws_server::AddonApiServer;
    use wife_services::outputs::addons::{
        ExpressionSnapshot, InboundSenseSink, MobileAudioUplinkChunk, SpatialAudioMeta,
    };
    use wife_services::senses::mic_voice::{
        MicVoiceConfig, MicVoiceEngines, MicVoiceSense, MobileUplinkStreamChunk,
    };
    use wife_services::senses::world_state::SensoryPulse;
    use wife_services::senses::SenseSocket;

    struct CountingAsr {
        calls: Arc<AtomicUsize>,
        seen_buffers: Arc<Mutex<Vec<Vec<f32>>>>,
    }
    impl AsrEngine for CountingAsr {
        fn transcribe_pcm16k(&self, samples: &[f32]) -> anyhow::Result<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen_buffers.lock().push(samples.to_vec());
            Ok("assembled mobile call utterance".into())
        }
    }

    struct EnergyVad;
    impl VadEngine for EnergyVad {
        fn speech_probability(&mut self, frame_512: &[f32]) -> anyhow::Result<f32> {
            let peak = frame_512.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            Ok(if peak >= 0.05 { 0.92 } else { 0.02 })
        }
        fn reset_state(&mut self) {}
        fn spawn_isolated(&self) -> Option<Box<dyn VadEngine>> {
            Some(Box::new(EnergyVad))
        }
    }

    struct MobileUplinkTestSink {
        mic_voice: Arc<MicVoiceSense>,
    }
    impl InboundSenseSink for MobileUplinkTestSink {
        fn active_character_id(&self) -> String {
            "char_a".into()
        }
        fn character_info_snapshot(&self) -> Option<serde_json::Value> {
            None
        }
        fn expression_snapshot(&self) -> ExpressionSnapshot {
            ExpressionSnapshot::default()
        }
        fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
            SpatialAudioMeta::from_context(channels, None)
        }
        fn on_user_message(&self, _: &str, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_photo(&self, _: &str, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_camera_frame(&self, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_voice(&self, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_voiceprint(&self, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_telemetry(&self, _: &str, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_addon_state(&self, _: &str, _: &serde_json::Value) {}
        fn cancel_turn(&self, _: i64) -> bool {
            false
        }
        fn record_mobile_activity(&self, _: &str) {}
        fn sync_mobile_sleep(&self, _: &str, _: bool) {}
        fn query_history(&self, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "messages": [] }))
        }
        fn on_mobile_audio_uplink(&self, chunk: MobileAudioUplinkChunk) {
            let pcm_16k: Vec<f32> = if chunk.pcm.is_empty() {
                Vec::new()
            } else {
                chunk
                    .pcm
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                    .collect()
            };
            self.mic_voice.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
                peer_id: chunk.peer_id,
                stream_id: chunk.stream_id,
                pcm_16k,
                route: wife_mind::brain::TurnRoute::new(&chunk.addon_id, &chunk.session),
                voiceprint_required: false,
                at: 100.0,
            });
        }
        fn on_mobile_peer_disconnected(&self, peer_id: u64) {
            self.mic_voice.clear_mobile_uplink_peer(peer_id);
        }
    }

    let world = Arc::new(LiveWorld::new());
    let mut pulse_rx = world.subscribe();
    let asr_calls = Arc::new(AtomicUsize::new(0));
    let seen_buffers = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
    let mic_voice = Arc::new(MicVoiceSense::with_config(
        Arc::clone(&world),
        MicVoiceEngines {
            vad: Some(Arc::new(Mutex::new(EnergyVad))),
            asr: Some(Arc::new(CountingAsr {
                calls: Arc::clone(&asr_calls),
                seen_buffers: Arc::clone(&seen_buffers),
            })),
            ..MicVoiceEngines::default()
        },
        MicVoiceConfig::default(),
    ));

    let (inbound_tx, _inbound_rx) = tokio::sync::mpsc::unbounded_channel();
    let server = Arc::new(
        AddonApiServer::with_policy(
            0,
            "p0-1-token",
            Arc::new(RwLock::new(wife_mind::preference_policy::PreferencePolicy::default())),
            inbound_tx,
        )
        .with_inbound_sink(
            Arc::new(MobileUplinkTestSink {
                mic_voice: Arc::clone(&mic_voice),
            }),
            None,
        ),
    );
    let addr = server
        .start()
        .await
        .expect("addon server starts");
    let url = format!("ws://{addr}{ADDON_WS_PATH}");
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": "p0-1-token",
            "session": "call-sess-1"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // Send 10 consecutive 20 ms raw PCM16LE frames (640 B = 320 samples each) with strictly
    // increasing per-chunk amplitudes so out-of-order execution would be caught immediately!
    let stream_id = 777u64;
    let mut expected_samples = Vec::with_capacity(3200);
    for chunk_idx in 0..10u16 {
        let amp: i16 = 4000 + (chunk_idx as i16) * 500;
        let mut raw = Vec::with_capacity(640);
        for _ in 0..320 {
            raw.extend_from_slice(&amp.to_le_bytes());
            expected_samples.push(amp as f32 / 32768.0);
        }
        ws.send(Message::Binary(encode_binary_frame(stream_id, &raw)))
            .await
            .unwrap();
    }
    // Brief wait before EOF: ASR must NOT have fired 10 concurrent times mid-stream!
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    assert_eq!(
        asr_calls.load(Ordering::SeqCst),
        0,
        "P0-1: 20 ms chunks must buffer in VAD/TurnTracker instead of firing ASR per chunk"
    );
    assert_eq!(mic_voice.active_mobile_uplink_streams(), 1);

    // Send 0-byte EOF frame to finalize and flush the complete utterance.
    ws.send(Message::Binary(encode_binary_frame(stream_id, &[])))
        .await
        .unwrap();

    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while asr_calls.load(Ordering::SeqCst) < 1 && std::time::Instant::now() < dl {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    // Wait briefly to confirm no trailing duplicate ASR calls fire.
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    assert_eq!(
        asr_calls.load(Ordering::SeqCst),
        1,
        "P0-1: ASR must be invoked EXACTLY ONCE on the assembled utterance"
    );
    let bufs = seen_buffers.lock().clone();
    assert_eq!(bufs.len(), 1);
    assert_eq!(bufs[0].len(), 3200, "P0-1: all 10x320 samples must be assembled intact");
    assert_eq!(
        bufs[0], expected_samples,
        "P0-1: assembled utterance must preserve exact FIFO sample order across chunks"
    );
    assert_eq!(
        mic_voice.active_mobile_uplink_streams(),
        0,
        "P0-1: 0-byte EOF must clean up per-stream state"
    );

    let mut saw_user_voice = false;
    while let Ok(p) = pulse_rx.try_recv() {
        if let SensoryPulse::UserVoice { text, .. } = p {
            if text == "assembled mobile call utterance" {
                saw_user_voice = true;
            }
        }
    }
    assert!(saw_user_voice, "P0-1: completed mobile utterance must publish UserVoice pulse");

    // Verify peer disconnect cleans up open buffered stream without triggering spurious ASR!
    let raw_half: Vec<u8> = (0..320).flat_map(|_| 6000i16.to_le_bytes()).collect();
    ws.send(Message::Binary(encode_binary_frame(888, &raw_half)))
        .await
        .unwrap();
    let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while mic_voice.active_mobile_uplink_streams() == 0 && std::time::Instant::now() < dl2 {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(mic_voice.active_mobile_uplink_streams(), 1);
    let _ = ws.close(None).await;
    drop(ws);
    let dl3 = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while mic_voice.active_mobile_uplink_streams() > 0 && std::time::Instant::now() < dl3 {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert_eq!(
        mic_voice.active_mobile_uplink_streams(),
        0,
        "P0-1: peer disconnect must clean up partial mobile uplink stream buffers"
    );
    assert_eq!(asr_calls.load(Ordering::SeqCst), 1);

    server.stop();
    mic_voice.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_d_p1_1_default_policy_un_enrolled_barge_in_interrupts_immediately() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::senses::world_state::SensoryPulse;

    let root = setup_temp_app_home("wave_d_p1_1_default_barge_in");
    let bus = OutputBus::new();
    let brain = Arc::new(FullTraceBrain::new(
        json!({
            "inner_thought": "Talking while un-enrolled default user interrupts.",
            "voice": "A long reply that should be interrupted right away."
        })
        .to_string(),
    ));
    let turn_started = Arc::new(AtomicBool::new(false));
    let started_c = Arc::clone(&turn_started);
    let cancelled_mid_flight = Arc::new(AtomicBool::new(false));
    let cancelled_c = Arc::clone(&cancelled_mid_flight);
    *brain.on_stream_hook.lock() = Some(Arc::new(move |_req, cancel| {
        started_c.store(true, Ordering::Release);
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < dl {
            if cancel.load(Ordering::Acquire) {
                cancelled_c.store(true, Ordering::Release);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }));

    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Keep PreferencePolicy::default() (voiceprint_check == true) with ZERO enrolled voiceprints!
    assert!(
        wife_mind::preference_policy::PreferencePolicy::from_db(
            &rt.coordinator.active_mind().db
        )
        .voiceprint_check,
        "P1-1 setup: default policy must have voiceprint_check == true"
    );

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    rt.world.emit_pulse(SensoryPulse::UserVoice {
        timing: None,
        text: "tell me a story".into(),
        alt_hint: String::new(),
        prosody: String::new(),
        route: wife_mind::brain::TurnRoute::default(),
        at: now,
    });

    let wait_start = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !turn_started.load(Ordering::Acquire) && std::time::Instant::now() < wait_start {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(turn_started.load(Ordering::Acquire));

    let t_barge = std::time::Instant::now();
    rt.world.emit_pulse(SensoryPulse::BargeIn {
        source: "desktop_mic".into(),
        verified: false,
        at: now + 0.2,
    });

    let wait_cancel = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !cancelled_mid_flight.load(Ordering::Acquire) && std::time::Instant::now() < wait_cancel {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        cancelled_mid_flight.load(Ordering::Acquire),
        "P1-1: SustainedBargeInProbe (verified: false) MUST interrupt active turn under default policy"
    );
    assert!(
        t_barge.elapsed() < std::time::Duration::from_secs(1),
        "P1-1: barge-in interruption must be immediate (took {:?})",
        t_barge.elapsed()
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_d_p1_3_desktop_follow_beat_turn_ended_and_bilingual_single_reply_final() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::addons::auth::AddonAuth;
    use wife_services::outputs::addons::frame::{
        ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };

    let root = setup_temp_app_home("wave_d_p1_3_follow_and_bilingual");
    let bus = OutputBus::new();
    let ui_events = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
    let r_c = Arc::clone(&ui_events);
    let _sub = bus.subscribe_kinds(
        &[OutputEventKind::VoiceDelta, OutputEventKind::TurnStreamEnded],
        Arc::new(move |ev| r_c.lock().push(ev.clone())),
    );

    let brain = Arc::new(FullTraceBrain::new(
        r#"{"voice":"Hold on.","follow_beat":{"pause_ms":800,"voice":"Here is the second beat."},"inner_thought":"Monolingual double beat."}"#
            .to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap succeeds");

    // Part (a): Desktop same-language (ja->ja) follow_beat turn emits follow_beat VoiceDelta + TurnStreamEnded!
    rt.coordinator.set_his_lang(wife_i18n::Lang::Ja);
    let mut opts = UserInputOptions::default();
    opts.double_beat = Some(true);
    let mono_out = rt
        .coordinator
        .handle_user_input("two beats please", opts)
        .expect("monolingual follow_beat turn succeeds");
    assert_eq!(mono_out.follow_beat.as_deref(), Some("Here is the second beat."));

    let mono_events = ui_events.lock().clone();
    assert!(
        mono_events.iter().any(|ev| matches!(
            ev,
            OutputEvent::VoiceDelta { turn_id, follow_beat: true, .. } if *turn_id == mono_out.turn_id
        )),
        "P1-3a: follow_beat turn must emit VoiceDelta(follow_beat=true): {mono_events:?}"
    );
    assert!(
        mono_events.iter().any(|ev| matches!(
            ev,
            OutputEvent::TurnStreamEnded { turn_id, .. } if *turn_id == mono_out.turn_id
        )),
        "P1-3a: follow_beat turn must emit TurnStreamEnded: {mono_events:?}"
    );

    // Part (b): Real live async bilingual (her_lang=ja, his_lang=zh) turn emits EXACTLY ONE reply.final
    // carrying the translated his_lang subtitle (never untranslated her_lang first + discarded translation!).
    rt.switch_character("char_b").expect("switch to ja char_b");
    rt.coordinator.set_his_lang(wife_i18n::Lang::Zh);
    *brain.reply_json.lock() = json!({
        "inner_thought": "Bilingual Japanese voice reply.",
        "voice": "ohayou gozaimasu"
    })
    .to_string();
    *brain.subtitle_result.lock() =
        Ok(json!({ "subtitle": "good morning translated subtitle" }).to_string());

    let actual_port = rt.bound_addon_addr.port();
    let mob_tok = std::fs::read_to_string(AddonAuth::credential_path(
        &root,
        actual_port,
        MOBILE_ADDON_ID,
    ))
    .unwrap()
    .trim()
    .to_string();
    let url = format!("ws://{}{}", rt.bound_addon_addr, ADDON_WS_PATH);
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": mob_tok,
            "session": "p1-3b-sess"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "sub-p1-3b",
            "method": "subscribe",
            "body": { "topics": ["reply.final", "reply.delta"] }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    let bi_out = rt
        .coordinator
        .handle_user_input("morning", UserInputOptions::default())
        .expect("bilingual turn succeeds");

    let mut finals_for_turn = Vec::new();
    let collect_dl = std::time::Instant::now() + std::time::Duration::from_millis(600);
    while std::time::Instant::now() < collect_dl {
        match tokio::time::timeout(std::time::Duration::from_millis(100), ws.next()).await {
            Ok(Some(Ok(Message::Text(txt)))) => {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "reply.final" && v["body"]["turn_id"] == bi_out.turn_id {
                    finals_for_turn.push(v["body"].clone());
                }
            }
            _ => {
                if !finals_for_turn.is_empty() {
                    break;
                }
            }
        }
    }
    assert_eq!(
        finals_for_turn.len(),
        1,
        "P1-3b: live bilingual turn must emit EXACTLY ONE reply.final (got {finals_for_turn:?})"
    );
    assert_eq!(
        finals_for_turn[0]["text"], "good morning translated subtitle",
        "P1-3b: the single reply.final must carry the translated his_lang subtitle"
    );
    assert_eq!(finals_for_turn[0]["voice_allowed"], true);

    // Fallback check: if subtitle_call fails, AddonOutputSink STILL emits exactly ONE fallback reply.final!
    *brain.subtitle_result.lock() = Err("simulated subtitle timeout".into());
    let fb_out = rt
        .coordinator
        .handle_user_input("morning again", UserInputOptions::default())
        .expect("fallback bilingual turn succeeds");
    let mut fb_finals = Vec::new();
    let fb_dl = std::time::Instant::now() + std::time::Duration::from_millis(600);
    while std::time::Instant::now() < fb_dl {
        match tokio::time::timeout(std::time::Duration::from_millis(100), ws.next()).await {
            Ok(Some(Ok(Message::Text(txt)))) => {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                if v["type"] == "reply.final" && v["body"]["turn_id"] == fb_out.turn_id {
                    fb_finals.push(v["body"].clone());
                }
            }
            _ => {
                if !fb_finals.is_empty() {
                    break;
                }
            }
        }
    }
    assert_eq!(
        fb_finals.len(),
        1,
        "P1-3b fallback: failed subtitle_call must still emit exactly ONE fallback reply.final"
    );
    assert_eq!(fb_finals[0]["text"], "ohayou gozaimasu");

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wave_d_p2_tts_cancel_camera_third_person_fastpath_and_e4b_contract_prompt() {
    use futures_util::{SinkExt, StreamExt};
    use parking_lot::RwLock;
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::models::audio_gemma4_e4b::audio_classification_prompt;
    use wife_services::models::traits::AudioUnderstander;
    use wife_services::outputs::addons::frame::{
        ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };
    use wife_services::outputs::addons::ws_server::AddonApiServer;
    use wife_services::outputs::addons::{
        ExpressionSnapshot, InboundSenseSink, SpatialAudioMeta,
    };
    use wife_services::senses::ambient::AmbientSense;
    use wife_services::senses::world_state::SensoryPulse;

    // P2 #2: tts.cancel emits binary.cancel + 499 JSON-RPC error response for req_id immediately!
    struct SlowTtsSink {
        release: Arc<AtomicBool>,
    }
    impl InboundSenseSink for SlowTtsSink {
        fn active_character_id(&self) -> String { "char_a".into() }
        fn character_info_snapshot(&self) -> Option<serde_json::Value> { None }
        fn expression_snapshot(&self) -> ExpressionSnapshot { ExpressionSnapshot::default() }
        fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
            SpatialAudioMeta::from_context(channels, None)
        }
        fn on_user_message(&self, _: &str, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_photo(&self, _: &str, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_camera_frame(&self, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_voice(&self, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_voiceprint(&self, _: Vec<u8>, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_telemetry(&self, _: &str, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_addon_state(&self, _: &str, _: &serde_json::Value) {}
        fn cancel_turn(&self, _: i64) -> bool { false }
        fn record_mobile_activity(&self, _: &str) {}
        fn sync_mobile_sleep(&self, _: &str, _: bool) {}
        fn query_history(&self, _: &serde_json::Value) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "messages": [] }))
        }
        fn on_tts(&self, _: &str, _: &serde_json::Value) -> Result<Vec<u8>, (u16, String)> {
            let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !self.release.load(Ordering::Acquire) && std::time::Instant::now() < dl {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Ok(vec![0u8; 64])
        }
    }

    let release_slow_tts = Arc::new(AtomicBool::new(false));
    let (inbound_tx, _inbound_rx) = tokio::sync::mpsc::unbounded_channel();
    let server = Arc::new(
        AddonApiServer::with_policy(
            0,
            "p2-tts-token",
            Arc::new(RwLock::new(wife_mind::preference_policy::PreferencePolicy::default())),
            inbound_tx,
        )
        .with_inbound_sink(
            Arc::new(SlowTtsSink {
                release: Arc::clone(&release_slow_tts),
            }),
            None,
        ),
    );
    let addr = server.start().await.unwrap();
    let url = format!("ws://{addr}{ADDON_WS_PATH}");
    let (mut ws, _) = connect_async(&url).await.unwrap();
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": "p2-tts-token",
            "session": "p2-tts-sess"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "tts-req-499",
            "method": "tts",
            "body": { "text": "slow audio to cancel" }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "cancel-req-1",
            "method": "tts.cancel",
            "body": { "request_id": "tts-req-499" }
        })
        .to_string(),
    ))
    .await
    .unwrap();

    let mut saw_binary_cancel = false;
    let mut saw_499_response = false;
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while (!saw_binary_cancel || !saw_499_response) && std::time::Instant::now() < dl {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(std::time::Duration::from_millis(250), ws.next()).await
        {
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            if v["type"] == "binary.cancel" && v["body"]["request_id"] == "tts-req-499" {
                saw_binary_cancel = true;
            }
            if v["type"] == "response"
                && v["id"] == "tts-req-499"
                && v["ok"] == false
                && v["body"]["status"] == 499
            {
                saw_499_response = true;
            }
        }
    }
    assert!(saw_binary_cancel, "P2 #2: tts.cancel must emit binary.cancel");
    assert!(saw_499_response, "P2 #2: tts.cancel must send 499 error response for req_id");
    release_slow_tts.store(true, Ordering::Release);
    server.stop();

    // P2 #3: CameraFrame { third_person_detected: true } fast-paths privacy guard & set_live_emotion!
    let root = setup_temp_app_home("wave_d_p2_camera_fastpath");
    let brain = Arc::new(FullTraceBrain::new(r#"{"inner_thought":"ok","voice":"ok"}"#));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(OutputBus::new()),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    rt.world.emit_pulse(SensoryPulse::CameraFrame {
        frame: make_bright_frame(16, 16),
        description: "stranger entered room".into(),
        third_person_detected: true,
        at: now,
    });
    let cam_dl = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while brain.live_emotions.lock().is_empty() && std::time::Instant::now() < cam_dl {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        !brain.live_emotions.lock().is_empty(),
        "P2 #3: CameraFrame third_person_detected must fast-path set_live_emotion"
    );
    assert!(
        rt.world.third_person_present(now + 1.0),
        "P2 #3: CameraFrame third_person_detected must mark LiveWorld third_person_present"
    );
    rt.stop();
    let _ = std::fs::remove_dir_all(root);

    // P2 #4: AmbientSense passes E4B contract audio_classification_prompt (NOT literal "mic_non_speech")!
    struct CapturePromptE4b {
        seen_prompts: Arc<Mutex<Vec<String>>>,
    }
    impl AudioUnderstander for CapturePromptE4b {
        fn understand_audio_pcm16k(&self, _samples: &[f32], prompt: &str) -> anyhow::Result<String> {
            self.seen_prompts.lock().push(prompt.to_string());
            Ok("rain".into())
        }
    }
    let seen_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
    let amb_world = Arc::new(LiveWorld::new());
    let amb = AmbientSense::with_ced_and_e4b(
        Arc::clone(&amb_world),
        None,
        Some(Arc::new(CapturePromptE4b {
            seen_prompts: Arc::clone(&seen_prompts),
        })),
    );
    let _ = amb.observe_ced_pcm16k(&vec![0.1f32; 1600], now);
    let prompts = seen_prompts.lock().clone();
    assert_eq!(prompts.len(), 1);
    assert_ne!(
        prompts[0], "mic_non_speech",
        "P2 #4: AmbientSense must NOT pass hardcoded 'mic_non_speech'"
    );
    assert_eq!(
        prompts[0],
        audio_classification_prompt(),
        "P2 #4: AmbientSense must pass E4B contract audio_classification_prompt()"
    );
}

// =============================================================================
// Wave E Surgical Regression Tests (P1-NEW-1, P2-NEW-1, P2-NEW-2)
// =============================================================================

#[test]
fn wave_e_p1_new_1_concurrent_stateful_vad_isolation_and_p2_new_2_non_lossy_control() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc as std_mpsc;
    use wife_services::drivers::wasapi_in::MockAudioSource;
    use wife_services::models::traits::{AsrEngine, VadEngine};
    use wife_services::senses::mic_voice::{
        MicVoiceConfig, MicVoiceEngines, MicVoiceSense, MobileUplinkStreamChunk,
    };
    use wife_services::senses::SenseSocket;

    // --- Part A (P1-NEW-1): Concurrent stateful desktop + mobile VAD isolation ---
    struct StatefulVadShared {
        desktop_frames_seen: AtomicUsize,
        desktop_reset_count: AtomicUsize,
        desktop_saw_mobile_marker: AtomicBool,
        desktop_state_trace: Mutex<Vec<u64>>,
        isolated_spawn_count: AtomicUsize,
        isolated_frames_seen: AtomicUsize,
        isolated_saw_desktop_marker: AtomicBool,
    }

    struct StatefulMockVad {
        is_desktop: bool,
        lstm_acc: u64,
        step: u64,
        shared: Arc<StatefulVadShared>,
    }

    impl VadEngine for StatefulMockVad {
        fn speech_probability(&mut self, frame_512: &[f32]) -> anyhow::Result<f32> {
            // Mobile frames use constant amplitude >= 0.80; desktop frames stay <= 0.45.
            let peak = frame_512.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
            let is_mobile_marker = peak >= 0.75;
            self.step += 1;
            self.lstm_acc = self
                .lstm_acc
                .wrapping_mul(31)
                .wrapping_add(self.step)
                .wrapping_add(if is_mobile_marker { 999_983 } else { 17 });
            if self.is_desktop {
                if is_mobile_marker {
                    self.shared
                        .desktop_saw_mobile_marker
                        .store(true, Ordering::SeqCst);
                }
                self.shared
                    .desktop_frames_seen
                    .fetch_add(1, Ordering::SeqCst);
                self.shared.desktop_state_trace.lock().push(self.lstm_acc);
            } else {
                if !is_mobile_marker && peak > 0.01 {
                    self.shared
                        .isolated_saw_desktop_marker
                        .store(true, Ordering::SeqCst);
                }
                self.shared
                    .isolated_frames_seen
                    .fetch_add(1, Ordering::SeqCst);
            }
            Ok(if peak >= 0.05 { 0.90 } else { 0.02 })
        }

        fn reset_state(&mut self) {
            self.lstm_acc = 0;
            self.step = 0;
            if self.is_desktop {
                self.shared
                    .desktop_reset_count
                    .fetch_add(1, Ordering::SeqCst);
            }
        }

        fn spawn_isolated(&self) -> Option<Box<dyn VadEngine>> {
            self.shared
                .isolated_spawn_count
                .fetch_add(1, Ordering::SeqCst);
            Some(Box::new(StatefulMockVad {
                is_desktop: false,
                lstm_acc: 0,
                step: 0,
                shared: Arc::clone(&self.shared),
            }))
        }
    }

    struct StubAsr(Arc<AtomicUsize>);
    impl AsrEngine for StubAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> anyhow::Result<String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok("ok".into())
        }
    }

    let shared = Arc::new(StatefulVadShared {
        desktop_frames_seen: AtomicUsize::new(0),
        desktop_reset_count: AtomicUsize::new(0),
        desktop_saw_mobile_marker: AtomicBool::new(false),
        desktop_state_trace: Mutex::new(Vec::new()),
        isolated_spawn_count: AtomicUsize::new(0),
        isolated_frames_seen: AtomicUsize::new(0),
        isolated_saw_desktop_marker: AtomicBool::new(false),
    });

    let desktop_vad = StatefulMockVad {
        is_desktop: true,
        lstm_acc: 0,
        step: 0,
        shared: Arc::clone(&shared),
    };
    let asr_calls = Arc::new(AtomicUsize::new(0));
    let world = Arc::new(LiveWorld::new());

    // Desktop mock continuously supplies bounded low-amplitude (<= 0.30) frames.
    let desktop_frame_i16: Vec<i16> = vec![4000i16; 1024];
    let delivered_batches = Arc::new(AtomicUsize::new(0));
    let del_c = Arc::clone(&delivered_batches);
    let sense = MicVoiceSense::with_config(
        Arc::clone(&world),
        MicVoiceEngines {
            vad: Some(Arc::new(Mutex::new(desktop_vad))),
            asr: Some(Arc::new(StubAsr(Arc::clone(&asr_calls)))),
            ..MicVoiceEngines::default()
        },
        MicVoiceConfig {
            source_factory: Some(Arc::new(move |_| {
                let mut mock = MockAudioSource::new(16_000, 1, "StatefulDesktopMic");
                if del_c.fetch_add(1, Ordering::SeqCst) == 0 {
                    for _ in 0..24 {
                        mock.push_frame(desktop_frame_i16.clone());
                    }
                }
                Ok(Box::new(mock))
            })),
            ..MicVoiceConfig::default()
        },
    );
    sense.start().expect("desktop mic_voice worker starts");

    // Wait until desktop VAD has processed initial frames.
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while shared.desktop_frames_seen.load(Ordering::SeqCst) < 4
        && std::time::Instant::now() < dl
    {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    // Concurrently push two mobile streams + EOF + ClearPeer (including ClearPeer with 0 streams!).
    let mobile_frame_a = vec![0.85f32; 1024];
    let mobile_frame_b = vec![-0.88f32; 1024];
    for _ in 0..4 {
        sense.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 1,
            stream_id: 10,
            pcm_16k: mobile_frame_a.clone(),
            route: wife_mind::brain::TurnRoute::new("wife-mobile", "s1"),
            voiceprint_required: false,
            at: 10.0,
        });
        sense.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 2,
            stream_id: 20,
            pcm_16k: mobile_frame_b.clone(),
            route: wife_mind::brain::TurnRoute::new("wife-mobile", "s2"),
            voiceprint_required: false,
            at: 10.1,
        });
    }
    // Wait until BOTH mobile streams are live and have processed frames in their own isolated VADs!
    let dl_live = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while (sense.active_mobile_uplink_streams() < 2
        || shared.isolated_frames_seen.load(Ordering::SeqCst) < 8)
        && std::time::Instant::now() < dl_live
    {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(
        sense.active_mobile_uplink_streams(),
        2,
        "P1-NEW-1 setup: both mobile streams must be concurrently active before EOF & ClearPeer"
    );

    // 0-byte EOF on peer 1, ClearPeer on peer 2, and ClearPeer on an empty peer 999!
    sense.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 1,
        stream_id: 10,
        pcm_16k: Vec::new(),
        route: wife_mind::brain::TurnRoute::new("wife-mobile", "s1"),
        voiceprint_required: false,
        at: 10.2,
    });
    sense.clear_mobile_uplink_peer(2);
    sense.clear_mobile_uplink_peer(999);

    let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while (shared.isolated_frames_seen.load(Ordering::SeqCst) < 4
        || sense.active_mobile_uplink_streams() > 0)
        && std::time::Instant::now() < dl2
    {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    sense.stop();

    assert!(
        shared.isolated_spawn_count.load(Ordering::SeqCst) >= 2,
        "P1-NEW-1: each mobile stream must spawn its own isolated VadEngine (got {})",
        shared.isolated_spawn_count.load(Ordering::SeqCst)
    );
    assert!(
        shared.isolated_frames_seen.load(Ordering::SeqCst) >= 4,
        "P1-NEW-1: mobile streams must execute their own isolated VadEngine"
    );
    assert_eq!(
        shared.desktop_reset_count.load(Ordering::SeqCst),
        0,
        "P1-NEW-1: mobile EOF / ClearPeer must NEVER call desktop VAD reset_state()"
    );
    assert!(
        !shared.desktop_saw_mobile_marker.load(Ordering::SeqCst),
        "P1-NEW-1: mobile frames must NEVER enter desktop VAD state"
    );
    assert!(
        !shared.isolated_saw_desktop_marker.load(Ordering::SeqCst),
        "P1-NEW-1: desktop frames must NEVER enter mobile isolated VAD state"
    );
    // Verify desktop LSTM trace matches a pure uncontaminated desktop sequence!
    let trace = shared.desktop_state_trace.lock().clone();
    assert!(!trace.is_empty());
    let mut expected_acc = 0u64;
    for (idx, actual) in trace.iter().enumerate() {
        let step = (idx + 1) as u64;
        expected_acc = expected_acc
            .wrapping_mul(31)
            .wrapping_add(step)
            .wrapping_add(17);
        assert_eq!(
            *actual, expected_acc,
            "P1-NEW-1: desktop VAD LSTM state diverged at frame {step}"
        );
    }

    // --- Part B (P2-NEW-2): Non-lossy ClearPeer & 0-byte EOF under >512 full audio queue ---
    struct BlockingAsr {
        entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
        calls: Arc<AtomicUsize>,
    }
    impl AsrEngine for BlockingAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> anyhow::Result<String> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().take() {
                    let _ = rx.recv_timeout(std::time::Duration::from_secs(3));
                }
            }
            Ok("transcribed".into())
        }
    }

    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let block_calls = Arc::new(AtomicUsize::new(0));
    let world_b = Arc::new(LiveWorld::new());
    let sense_b = MicVoiceSense::with_config(
        Arc::clone(&world_b),
        MicVoiceEngines {
            asr: Some(Arc::new(BlockingAsr {
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
                calls: Arc::clone(&block_calls),
            })),
            ..MicVoiceEngines::default()
        },
        MicVoiceConfig::default(),
    );

    // Trigger stall inside BlockingAsr via peer 1 stream 1.
    sense_b.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 1,
        stream_id: 1,
        pcm_16k: vec![0.4f32; 512],
        route: wife_mind::brain::TurnRoute::new("wife-mobile", "stall"),
        voiceprint_required: false,
        at: 1.0,
    });
    sense_b.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 1,
        stream_id: 1,
        pcm_16k: Vec::new(),
        route: wife_mind::brain::TurnRoute::new("wife-mobile", "stall"),
        voiceprint_required: false,
        at: 1.1,
    });
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("worker must stall inside BlockingAsr");

    // Saturate the bounded 512-slot audio queue completely (> 512 frames) with peer 2 & peer 3.
    for _ in 0..300 {
        sense_b.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 2,
            stream_id: 200,
            pcm_16k: vec![0.3f32; 320],
            route: wife_mind::brain::TurnRoute::new("wife-mobile", "p2"),
            voiceprint_required: false,
            at: 2.0,
        });
        sense_b.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: 3,
            stream_id: 300,
            pcm_16k: vec![0.3f32; 320],
            route: wife_mind::brain::TurnRoute::new("wife-mobile", "p3"),
            voiceprint_required: false,
            at: 2.0,
        });
    }
    // Now queue is 100% full: send 0-byte EOF for peer 2 and ClearPeer for peer 3!
    sense_b.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 2,
        stream_id: 200,
        pcm_16k: Vec::new(),
        route: wife_mind::brain::TurnRoute::new("wife-mobile", "p2"),
        voiceprint_required: false,
        at: 2.5,
    });
    sense_b.clear_mobile_uplink_peer(3);

    // Release the stalled ASR call and verify BOTH control events were preserved!
    release_tx.send(()).unwrap();
    let dl3 = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while (block_calls.load(Ordering::SeqCst) < 2 || sense_b.active_mobile_uplink_streams() > 0)
        && std::time::Instant::now() < dl3
    {
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    assert_eq!(
        block_calls.load(Ordering::SeqCst),
        2,
        "P2-NEW-2: non-lossy EOF for peer 2 must trigger ASR after saturation, and ClearPeer for peer 3 must discard peer 3 without ASR"
    );
    assert_eq!(
        sense_b.active_mobile_uplink_streams(),
        0,
        "P2-NEW-2: neither peer 2 nor peer 3 stream may leak after queue saturation"
    );
    sense_b.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wave_e_p2_new_1_bilingual_deferred_audio_done_strictly_follows_reply_final() {
    use futures_util::{SinkExt, StreamExt};
    use parking_lot::RwLock;
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::outputs::addons::frame::{
        ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, MOBILE_ADDON_ID,
    };
    use wife_services::outputs::addons::ws_server::{AddonApiServer, AddonOutputSink};

    let (inbound_tx, _inbound_rx) = tokio::sync::mpsc::unbounded_channel();
    let server = Arc::new(AddonApiServer::with_policy(
        0,
        "p2-new-1-token",
        Arc::new(RwLock::new(
            wife_mind::preference_policy::PreferencePolicy::default(),
        )),
        inbound_tx,
    ));
    let addr = server.start().await.expect("addon server starts");
    let sink = AddonOutputSink::new(Arc::clone(&server));

    let url = format!("ws://{addr}{ADDON_WS_PATH}");
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": MOBILE_ADDON_ID,
            "token": "p2-new-1-token",
            "session": "bilingual-order-sess"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "sub-order",
            "method": "subscribe",
            "body": { "topics": ["reply.final", "reply.audio_done", "reply.cancel"] }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // 1. Live bilingual voiced TurnStreamEnded + early real ReplyAudioDone defers BOTH reply.final and reply.audio_done!
    sink.on_event(&OutputEvent::TurnStarted {
        turn_id: 42,
        control: TurnOutputControl {
            voiced: true,
            emotion: "warm".into(),
            route: OutputRoute::new("wife-mobile", "bilingual-order-sess"),
            proactive: false,
            input_is_text: false,
        },
    })
    .unwrap();
    sink.on_event(&OutputEvent::TurnStreamEnded {
        turn_id: 42,
        full_text: "ohayou".into(),
        voiced: true,
        subtitle_pending: true,
    })
    .unwrap();
    sink.on_event(&OutputEvent::ReplyAudioDone {
        turn_id: 42,
        delivered_text: "ohayou".into(),
        status: "full".into(),
    })
    .unwrap();

    // Confirm NOTHING arrives before async SubtitleDelta { is_final: true }!
    let premature = tokio::time::timeout(std::time::Duration::from_millis(80), ws.next()).await;
    assert!(
        premature.is_err(),
        "P2-NEW-1: neither reply.final nor reply.audio_done may be emitted before deferred bilingual SubtitleDelta(is_final=true), got {premature:?}"
    );

    // 2. Async bilingual subtitle arrives -> MUST emit reply.final STRICTLY BEFORE reply.audio_done!
    sink.on_event(&OutputEvent::SubtitleDelta {
        turn_id: 42,
        text: "Good morning".into(),
        voiced: true,
        is_final: true,
    })
    .unwrap();

    let mut received: Vec<(String, serde_json::Value)> = Vec::new();
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while received.len() < 2 && std::time::Instant::now() < dl {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(std::time::Duration::from_millis(200), ws.next()).await
        {
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let ty = v["type"].as_str().unwrap_or("").to_string();
            if ty == "reply.final" || ty == "reply.audio_done" {
                received.push((ty, v["body"].clone()));
            }
        }
    }
    assert_eq!(
        received.len(),
        2,
        "P2-NEW-1: expected both reply.final and reply.audio_done, got {received:?}"
    );
    assert_eq!(
        received[0].0, "reply.final",
        "P2-NEW-1: reply.final MUST be emitted strictly BEFORE reply.audio_done (got {received:?})"
    );
    assert_eq!(received[0].1["turn_id"], 42);
    assert_eq!(received[0].1["text"], "Good morning");
    assert_eq!(received[0].1["voiced"], true);
    assert_eq!(
        received[1].0, "reply.audio_done",
        "P2-NEW-1: reply.audio_done MUST be emitted strictly AFTER reply.final (got {received:?})"
    );
    assert_eq!(received[1].1["turn_id"], 42);
    assert_eq!(received[1].1["played"], true);
    assert_eq!(received[1].1["status"], "full");

    // 2b. Non-deferred TurnStreamEnded MUST NOT fabricate premature reply.audio_done before real ReplyAudioDone.
    sink.on_event(&OutputEvent::TurnStarted {
        turn_id: 44,
        control: TurnOutputControl {
            voiced: true,
            emotion: "warm".into(),
            route: OutputRoute::new("wife-mobile", "bilingual-order-sess"),
            proactive: false,
            input_is_text: false,
        },
    })
    .unwrap();
    sink.on_event(&OutputEvent::TurnStreamEnded {
        turn_id: 44,
        full_text: "done".into(),
        voiced: true,
        subtitle_pending: false,
    })
    .unwrap();
    let mut got_final_44 = false;
    let dl_44 = std::time::Instant::now() + std::time::Duration::from_millis(200);
    while std::time::Instant::now() < dl_44 {
        match tokio::time::timeout(std::time::Duration::from_millis(60), ws.next()).await {
            Ok(Some(Ok(Message::Text(txt)))) => {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                let ty = v["type"].as_str().unwrap_or("");
                assert_ne!(ty, "reply.audio_done", "TurnStreamEnded must NEVER fabricate reply.audio_done");
                if ty == "reply.final" && v["body"]["turn_id"] == 44 {
                    got_final_44 = true;
                }
            }
            _ => break,
        }
    }
    assert!(got_final_44, "non-deferred TurnStreamEnded must emit reply.final");
    sink.on_event(&OutputEvent::ReplyAudioDone {
        turn_id: 44,
        delivered_text: "done".into(),
        status: "failed".into(),
    })
    .unwrap();
    let mut got_failed_done = false;
    let dl_44b = std::time::Instant::now() + std::time::Duration::from_millis(300);
    while std::time::Instant::now() < dl_44b {
        if let Ok(Some(Ok(Message::Text(txt)))) =
            tokio::time::timeout(std::time::Duration::from_millis(80), ws.next()).await
        {
            let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
            if v["type"].as_str() == Some("reply.audio_done") && v["body"]["turn_id"] == 44 {
                assert_eq!(v["body"]["played"], false);
                assert_eq!(v["body"]["status"], "failed");
                got_failed_done = true;
                break;
            }
        }
    }
    assert!(got_failed_done, "real ReplyAudioDone must propagate truthful played/status");

    // 3. Aborting a deferred bilingual turn suppresses BOTH deferred reply.final and reply.audio_done.
    sink.on_event(&OutputEvent::TurnStarted {
        turn_id: 43,
        control: TurnOutputControl {
            voiced: true,
            emotion: "calm".into(),
            route: OutputRoute::new("wife-mobile", "bilingual-order-sess"),
            proactive: false,
            input_is_text: false,
        },
    })
    .unwrap();
    sink.on_event(&OutputEvent::TurnStreamEnded {
        turn_id: 43,
        full_text: "konbanwa".into(),
        voiced: true,
        subtitle_pending: true,
    })
    .unwrap();
    sink.on_event(&OutputEvent::TurnAborted {
        turn_id: 43,
        reason: "interrupted".into(),
    })
    .unwrap();
    let mut saw_cancel = false;
    let dl2 = std::time::Instant::now() + std::time::Duration::from_millis(300);
    while std::time::Instant::now() < dl2 {
        match tokio::time::timeout(std::time::Duration::from_millis(60), ws.next()).await {
            Ok(Some(Ok(Message::Text(txt)))) => {
                let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                let ty = v["type"].as_str().unwrap_or("");
                assert_ne!(ty, "reply.audio_done", "aborted turn must not emit reply.audio_done");
                assert_ne!(ty, "reply.final", "aborted turn must not emit reply.final");
                if ty == "reply.cancel" && v["body"]["turn_id"] == 43 {
                    saw_cancel = true;
                }
            }
            _ => break,
        }
    }
    assert!(saw_cancel, "aborted deferred turn must emit reply.cancel");

    server.stop();
}

#[tokio::test]
async fn runtime_high_accuracy_asr_refine_and_switch_character_refreshes_hotwords() {
    use parking_lot::RwLock as PLRwLock;
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::models::asr_qwen3::{HighAccuracyAsrEngine, Qwen3AsrResult};
    use wife_services::models::traits::ASR_SAMPLE_RATE;

    struct MockRuntimeQwen3 {
        hotwords: PLRwLock<String>,
    }
    impl HighAccuracyAsrEngine for MockRuntimeQwen3 {
        fn transcribe_high_accuracy_cancellable(
            &self,
            _pcm_16k: &[f32],
            lang: &str,
            _hotwords: &str,
            cancelled: &dyn Fn() -> bool,
        ) -> anyhow::Result<Qwen3AsrResult> {
            anyhow::ensure!(!cancelled(), "cancelled");
            Ok(Qwen3AsrResult {
                language: Some(lang.to_string()),
                text: format!("refined with {}", self.hotwords.read()),
                tokens_generated: 5,
            })
        }
        fn set_hotwords(&self, context: &str) {
            *self.hotwords.write() = context.trim().to_string();
        }
        fn hotwords(&self) -> String {
            self.hotwords.read().clone()
        }
    }

    let root = setup_temp_app_home("r2_p1_qwen3_hotwords");
    // Create an empty OCR directory to verify P1-3: empty/incomplete OCR dir must NOT report Active.
    std::fs::create_dir_all(root.join("models/ocr/pp-ocrv6-small")).unwrap();
    let brain = Arc::new(FullTraceBrain::new(r#"{"inner_thought":"ok","voice":"ok"}"#));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(OutputBus::new()),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .unwrap();
    assert!(
        !matches!(
            rt.world.health_of("engine.ocr"),
            Some(wife_services::models::traits::CapabilityHealth::Active)
        ),
        "empty OCR directory must report Unavailable, not Active"
    );

    let mock = Arc::new(MockRuntimeQwen3 {
        hotwords: PLRwLock::new(String::new()),
    });
    rt.set_high_accuracy_asr(Some(Arc::clone(&mock) as Arc<dyn HighAccuracyAsrEngine>));
    let hw_a = rt.high_accuracy_hotwords();
    assert!(
        hw_a.contains("Aoi"),
        "initial hotwords must contain char_a name 'Aoi', got {hw_a:?}"
    );

    let pcm = vec![0.1f32; ASR_SAMPLE_RATE / 2];
    let out_a = rt
        .refine_utterance_high_accuracy(&pcm)
        .expect("refine succeeds")
        .expect("Some refined transcript");
    assert!(out_a.text.contains("Aoi"), "expected Aoi hotword in {out_a:?}");

    // End-to-end RefinedAsr consumer: repairs the latest matching user turn in DB
    // WITHOUT triggering a duplicate brain reply.
    let active_db = rt.coordinator.active_mind().db.clone();
    active_db
        .add_event("user", "draft homophone text", "master", Some(100.0), Default::default())
        .unwrap();
    let calls_before = brain.seen_requests.lock().len();
    rt.world.record_refined_asr(wife_services::senses::world_state::RefinedUserTranscript {
        generation: 1,
        draft_text: "draft homophone text".into(),
        refined_text: "Aoi refined accurate text".into(),
        language: Some("Chinese".into()),
        at: 100.5,
    });
    let repair_dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut repaired = false;
    while std::time::Instant::now() < repair_dl {
        let evs = active_db.events(Some(&["user"]), 0, 0.0, 10, None);
        if evs.iter().any(|e| e.text == "Aoi refined accurate text") {
            repaired = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert!(repaired, "RefinedAsr must repair the stored user event transcript in DB");
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    assert_eq!(
        brain.seen_requests.lock().len(),
        calls_before,
        "RefinedAsr transcript repair must NOT trigger a duplicate brain reply"
    );

    // Switching character MUST refresh Qwen3-ASR hotwords to char_b and clear stale refined ASR.
    let char_b = rt.switch_character("char_b").expect("switch to char_b");
    assert!(rt.world.latest_refined_asr().is_none());
    let hw_b = rt.high_accuracy_hotwords();
    assert!(
        hw_b.contains(&char_b.name),
        "hotwords must refresh to char_b name {:?}, got {hw_b:?}",
        char_b.name
    );
    assert_ne!(hw_a, hw_b, "hotwords must change on character switch");

    let out_b = rt
        .refine_utterance_high_accuracy(&pcm)
        .expect("refine after switch succeeds")
        .expect("Some refined transcript");
    assert!(
        out_b.text.contains(&char_b.name),
        "expected char_b hotword {:?} in {out_b:?}",
        char_b.name
    );

    rt.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn spatiotemporal_external_attention_and_dynamic_l5_end_to_end() {
    use wife_i18n::{Lang, LocaleContext};
    use wife_mind::slots::{
        render_spatiotemporal_cue, EarbudStateKind, PhoneStateKind, SpatiotemporalCue,
        StepsActivity,
    };
    use wife_services::senses::spatiotemporal::{CameraPhysicalInput, SenseDomain};

    struct PromptCaptureBrain {
        single_reply_json: String,
        proactive_reply_json: String,
        fail_next: AtomicBool,
        captured_messages: Mutex<Vec<Vec<(String, String)>>>,
    }
    impl BrainClient for PromptCaptureBrain {
        fn stream_turn(
            &self,
            req: &TurnRequest,
            _cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            self.captured_messages.lock().push(req.messages.clone());
            if self.fail_next.swap(false, Ordering::AcqRel) {
                return Err("simulated inference failure".into());
            }
            let is_proactive = req
                .messages
                .last()
                .is_some_and(|(_, content)| content.contains("\"interpretation\""));
            if is_proactive {
                on_piece(&self.proactive_reply_json);
            } else {
                on_piece(&self.single_reply_json);
            }
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let (mind_en, dir) = make_test_mind("spatiotemporal_e2e_ja");
    // Camera is physically active in this test (feeding live camera frames for AmbientDarkening trend).
    let cam_settings = wife_mind::preference_policy::Settings::parse(json!({
        "camera_enabled": true
    }))
    .unwrap();
    mind_en.db.save_requirement("enable camera for test", None, Some(1.0), None, Some(&cam_settings));
    // Exercise the production pure-Japanese companion track (`her_lang = "ja"`).
    let mut ja_char = mind_en.character.clone();
    ja_char.primary_language = "ja".to_string();
    let mind = Arc::new(Mind {
        character: ja_char,
        db: Arc::clone(&mind_en.db),
        memory: Arc::clone(&mind_en.memory),
        emotions: Arc::clone(&mind_en.emotions),
        threads: Arc::clone(&mind_en.threads),
        tz: mind_en.tz,
    });
    let world = Arc::new(LiveWorld::new());
    world.set_health("sense.camera", CapabilityHealth::Active);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();

    // Populate old unchanged low-salience background slots (should be pruned from L5).
    let old_t = now - 3600.0;
    world.set_sense_value(
        SenseSlotId::Steps,
        SlotValue::Steps {
            steps: 2500,
            activity: StepsActivity::Sedentary,
        },
        old_t,
    );
    world.set_sense_value(
        SenseSlotId::Earbud,
        SlotValue::Earbud(EarbudStateKind::Connected),
        old_t,
    );
    world.set_sense_value(
        SenseSlotId::PhonePowerFocus,
        SlotValue::PhonePowerFocus(PhoneStateKind::Charging),
        old_t,
    );

    // Feed bright -> dim camera frames over 25 minutes to trigger AmbientDarkening.
    let bright = Arc::new(RgbFrame::from_solid(64, 36, [135, 130, 120]));
    let dim = Arc::new(RgbFrame::from_solid(64, 36, [34, 38, 46]));
    let _ = world.spatiotemporal().observe_camera_frame(&CameraPhysicalInput {
        frame: &bright,
        person_visible: true,
        user_active: true,
        posture_hint: None,
        at: now - 1600.0,
    });
    let _ = world.spatiotemporal().observe_camera_frame(&CameraPhysicalInput {
        frame: &dim,
        person_visible: true,
        user_active: true,
        posture_hint: None,
        at: now - 1500.0,
    });
    let fired = world.spatiotemporal().observe_camera_frame(&CameraPhysicalInput {
        frame: &dim,
        person_visible: true,
        user_active: true,
        posture_hint: None,
        at: now,
    });
    assert_eq!(fired.len(), 1);

    let brain = Arc::new(PromptCaptureBrain {
        single_reply_json: r#"{"inner_thought":"ok","voice":"hi"}"#.into(),
        proactive_reply_json: r#"{"interpretation":"dim","inner_thought":"dim","voice":"hi"}"#.into(),
        fail_next: AtomicBool::new(true),
        captured_messages: Mutex::new(Vec::new()),
    });
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: tokio::runtime::Handle::current(),
    }));
    bus.register_sink(Arc::new(DesktopUiSink::new(bus.clone())));
    let subconscious = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        None,
        None,
    ));
    let tool_ctx = ToolContext::default();
    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        subconscious,
        output_bus: bus,
        voice_out,
        tools: Arc::new(ToolDispatcher::new(tool_ctx.clone())),
        tool_ctx,
        rt_handle: tokio::runtime::Handle::current(),
    });

    // Failed proactive turn MUST NOT consume spatiotemporal cooldown OR global proactive cooldown!
    let sel_before = cm.evaluate_proactive_attention(now);
    assert!(sel_before.proactive_wake.should_wake);
    assert!(cm
        .run_proactive_turn(wife_services::mind_loop::continuous_mind::ProactiveTurnRequest {
            beat_mode: sel_before.proactive_wake.beat_mode,
            trigger_note: sel_before.proactive_wake.trigger_note.clone(),
            reason: sel_before.proactive_wake.reason,
            attach_camera: sel_before.proactive_wake.attach_camera,
            attach_screen: sel_before.proactive_wake.attach_screen,
            route: None,
            voice: false,
            ..Default::default()
        })
        .is_err());
    assert!(
        !world
            .spatiotemporal()
            .is_in_cooldown(SenseDomain::Camera, "room_lighting", now + 10.0),
        "failed proactive inference must never consume multi-hour spatiotemporal cooldown"
    );

    // Retry immediately after failed proactive turn: global 900s cooldown must NOT have been burned!
    let sel = cm.evaluate_proactive_attention(now + 5.0);
    assert!(
        sel.proactive_wake.should_wake,
        "failed proactive turn must never consume global ExternalAttention proactive cooldown"
    );
    let _ = cm
        .run_proactive_turn(wife_services::mind_loop::continuous_mind::ProactiveTurnRequest {
            beat_mode: sel.proactive_wake.beat_mode,
            trigger_note: sel.proactive_wake.trigger_note,
            reason: sel.proactive_wake.reason,
            attach_camera: sel.proactive_wake.attach_camera,
            attach_screen: sel.proactive_wake.attach_screen,
            route: None,
            voice: false,
            ..Default::default()
        })
        .expect("proactive turn succeeds");

    // Next turn: cooldown suppresses repeat delivery of the same cue.
    let _ = cm
        .handle_user_input(
            "still working",
            UserInputOptions {
                voice: false,
                ..Default::default()
            },
        )
        .expect("turn 2 succeeds");

    // Even if a brand-new non-urgent cue (AmbientVocalFatigue) appears 15s later,
    // the 900s global proactive cooldown consumed post-delivery MUST suppress waking!
    world.set_sense_value(
        SenseSlotId::VocalEvent,
        SlotValue::VocalEvent(wife_mind::slots::VocalKind::LongSigh),
        now + 10.0,
    );
    world.set_sense_value(
        SenseSlotId::VocalEvent,
        SlotValue::VocalEvent(wife_mind::slots::VocalKind::LongSigh),
        now + 12.0,
    );
    world.set_sense_value(
        SenseSlotId::VocalEvent,
        SlotValue::VocalEvent(wife_mind::slots::VocalKind::LongSigh),
        now + 14.0,
    );
    let after_delivery_sel = cm.evaluate_proactive_attention(now + 15.0);
    assert!(
        !after_delivery_sel.spatiotemporal_focus.is_empty(),
        "new non-urgent vocal fatigue cue must be active in focus"
    );
    assert!(
        !after_delivery_sel.proactive_wake.should_wake,
        "delivered non-Silent proactive turn must consume global proactive cooldown post-delivery"
    );

    let ctx_ja = LocaleContext::new(Lang::Zh);
    let expected_ja_cue = render_spatiotemporal_cue(
        &ctx_ja.her(),
        &SpatiotemporalCue::AmbientDarkening { mins: 25 },
    );

    let captured = brain.captured_messages.lock();
    assert_eq!(captured.len(), 3);
    // L1 + system prompt byte-stable across turns.
    assert_eq!(captured[1][0].1, captured[2][0].1);
    let proactive_l5 = &captured[1].last().unwrap().1;
    let followup_l5 = &captured[2].last().unwrap().1;

    assert_eq!(
        proactive_l5.matches(&expected_ja_cue).count(),
        1,
        "pure-ja spatiotemporal cue must render exactly once in proactive L5: {proactive_l5}"
    );
    assert!(
        !proactive_l5.contains("room dim"),
        "hardcoded English must never leak into ja L5: {proactive_l5}"
    );
    assert!(
        !proactive_l5.contains("2500"),
        "stale Steps background slot must be pruned from L5: {proactive_l5}"
    );
    assert!(
        !followup_l5.contains(&expected_ja_cue),
        "delivered spatiotemporal cue must enter cooldown on follow-up turn: {followup_l5}"
    );
    assert!(world
        .spatiotemporal()
        .is_in_cooldown(SenseDomain::Camera, "room_lighting", now + 60.0));

    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn silent_beat_does_not_consume_spatiotemporal_topic_cooldown() {
    use wife_i18n::{Lang, LocaleContext};
    use wife_mind::protocol::BeatMode;
    use wife_services::senses::spatiotemporal::{CameraPhysicalInput, SenseDomain};

    let (mind, dir) = make_test_mind("silent_cooldown_preserve");
    let world = Arc::new(LiveWorld::new());
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();

    let bright = Arc::new(RgbFrame::from_solid(64, 36, [135, 130, 120]));
    let dim = Arc::new(RgbFrame::from_solid(64, 36, [34, 38, 46]));
    let _ = world.spatiotemporal().observe_camera_frame(&CameraPhysicalInput {
        frame: &bright,
        person_visible: true,
        user_active: true,
        posture_hint: None,
        at: now - 1600.0,
    });
    let _ = world.spatiotemporal().observe_camera_frame(&CameraPhysicalInput {
        frame: &dim,
        person_visible: true,
        user_active: true,
        posture_hint: None,
        at: now - 1500.0,
    });
    assert_eq!(
        world
            .spatiotemporal()
            .observe_camera_frame(&CameraPhysicalInput {
                frame: &dim,
                person_visible: true,
                user_active: true,
                posture_hint: None,
                at: now,
            })
            .len(),
        1
    );

    let brain = Arc::new(RecordingBrain::new(
        r#"{"interpretation":"someone walked by","inner_thought":"stay quiet","body":{"head":"leaning"}}"#,
    ));
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: tokio::runtime::Handle::current(),
    }));
    bus.register_sink(Arc::new(DesktopUiSink::new(bus.clone())));
    let subconscious = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        None,
        None,
    ));
    let tool_ctx = ToolContext::default();
    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        subconscious,
        output_bus: bus,
        voice_out,
        tools: Arc::new(ToolDispatcher::new(tool_ctx.clone())),
        tool_ctx,
        rt_handle: tokio::runtime::Handle::current(),
    });
    let _ = LocaleContext::new(Lang::Zh);

    // Run a BeatMode::Silent proactive turn (e.g. third-person privacy guard):
    // must NOT consume the 2h room_lighting cooldown OR global proactive cooldown!
    let _ = cm
        .run_proactive_turn(wife_services::mind_loop::continuous_mind::ProactiveTurnRequest {
            beat_mode: BeatMode::Silent,
            trigger_note: String::new(),
            reason: "privacy_silent".to_string(),
            attach_camera: false,
            attach_screen: false,
            route: None,
            voice: false,
            ..Default::default()
        })
        .expect("silent turn succeeds");

    assert!(
        !world
            .spatiotemporal()
            .is_in_cooldown(SenseDomain::Camera, "room_lighting", now + 10.0),
        "BeatMode::Silent must never consume multi-hour spatiotemporal topic cooldown"
    );
    assert!(
        !world.spatiotemporal().active_observations(now + 10.0).is_empty(),
        "room_lighting observation must remain active after Silent turn"
    );
    let after_silent = cm.evaluate_proactive_attention(now + 10.0);
    assert!(
        after_silent.proactive_wake.should_wake,
        "BeatMode::Silent must not consume global proactive wake cooldown"
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn addon_ws_disconnect_fires_on_addon_disconnected_and_clears_game_world() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::outputs::addons::{
        AddonApiServer, ExpressionSnapshot, InboundSenseSink, SpatialAudioMeta,
        ADDON_PROTOCOL_VERSION, ADDON_WS_PATH,
    };

    struct GameDisconnectSink {
        game_world: Arc<GameWorldSense>,
        disconnected_addons: Arc<Mutex<Vec<String>>>,
    }
    impl InboundSenseSink for GameDisconnectSink {
        fn active_character_id(&self) -> String {
            "char_a".into()
        }
        fn character_info_snapshot(&self) -> Option<serde_json::Value> {
            None
        }
        fn expression_snapshot(&self) -> ExpressionSnapshot {
            ExpressionSnapshot::default()
        }
        fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
            SpatialAudioMeta::from_context(channels, None)
        }
        fn on_user_message(
            &self,
            _: &str,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_photo(
            &self,
            _: &str,
            _: Vec<u8>,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_camera_frame(
            &self,
            _: Vec<u8>,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_voice(
            &self,
            _: Vec<u8>,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_voiceprint(
            &self,
            _: Vec<u8>,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_mobile_telemetry(
            &self,
            _: &str,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "ok": true }))
        }
        fn on_addon_state(&self, addon_id: &str, state: &serde_json::Value) {
            let _ = self.game_world.ingest_state(addon_id, state, 100.0);
        }
        fn cancel_turn(&self, _: i64) -> bool {
            false
        }
        fn record_mobile_activity(&self, _: &str) {}
        fn sync_mobile_sleep(&self, _: &str, _: bool) {}
        fn query_history(
            &self,
            _: &serde_json::Value,
        ) -> Result<serde_json::Value, (u16, String)> {
            Ok(json!({ "messages": [] }))
        }
        fn on_addon_disconnected(&self, addon_id: &str) {
            self.disconnected_addons.lock().push(addon_id.to_string());
            self.game_world.disconnect_addon(addon_id);
        }
    }

    let world = Arc::new(LiveWorld::new());
    let game_world = Arc::new(GameWorldSense::new(Arc::clone(&world)));
    let disconnected_addons = Arc::new(Mutex::new(Vec::<String>::new()));

    let (inbound_tx, _inbound_rx) = tokio::sync::mpsc::unbounded_channel();
    let server = Arc::new(
        AddonApiServer::with_policy(
            0,
            "addon-disc-tok",
            Arc::new(RwLock::new(wife_mind::preference_policy::PreferencePolicy::default())),
            inbound_tx,
        )
        .with_inbound_sink(
            Arc::new(GameDisconnectSink {
                game_world: Arc::clone(&game_world),
                disconnected_addons: Arc::clone(&disconnected_addons),
            }),
            None,
        ),
    );
    let addr = server.start().await.expect("addon server starts");
    let url = format!("ws://{addr}{ADDON_WS_PATH}");
    let (mut ws, _) = connect_async(&url).await.expect("ws connect");
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": "touhou-little-maid",
            "token": "addon-disc-tok",
            "session": "mc-1"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // Push game state via v1 RPC `state.update` -> populates SlotId::ExternalContext.
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "state-1",
            "method": "state.update",
            "body": { "biome": "nether", "hp": 18 }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while world.get_sense_value(SenseSlotId::ExternalContext, 105.0).is_none()
        && std::time::Instant::now() < dl
    {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert!(world.get_sense_value(SenseSlotId::ExternalContext, 105.0).is_some());

    // Close the last WebSocket peer for "touhou-little-maid" -> clears GameWorld immediately!
    ws.close(None).await.unwrap();
    let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while world.get_sense_value(SenseSlotId::ExternalContext, 110.0).is_some()
        && std::time::Instant::now() < dl2
    {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert!(
        world.get_sense_value(SenseSlotId::ExternalContext, 110.0).is_none(),
        "closing last addon WS peer must immediately clear ExternalContext"
    );
    assert_eq!(
        disconnected_addons.lock().as_slice(),
        &["touhou-little-maid".to_string()]
    );
    server.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p0_1_character_store_shared_across_desktop_and_runtime() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};

    let root = setup_temp_app_home("p0_1_store");
    let brain = Arc::new(FullTraceBrain::new(
        r#"{"inner_thought":"ok","voice":"hi"}"#.to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(brain as Arc<dyn BrainClient>),
    )
    .unwrap();

    for name in ["char_a", "char_b"] {
        if name == "char_b" {
            rt.switch_character(name).unwrap();
        }
        let active = rt.coordinator.active_mind();
        let desktop = Database::open(active.character.db_path()).unwrap();
        desktop.set_kv("desktop_marker", &json!(name));
        active.db.set_kv("host_marker", &json!(name));
        assert_eq!(active.db.get_kv("desktop_marker"), Some(json!(name)));
        assert_eq!(desktop.get_kv("host_marker"), Some(json!(name)));
    }
    // Verify strict isolation between char_a and char_b after restart.
    rt.switch_character("char_a").unwrap();
    assert_eq!(
        rt.coordinator.active_mind().db.get_kv("desktop_marker"),
        Some(json!("char_a"))
    );
    rt.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p0_2_and_p1_1_input_dedup_epoch_and_visual_routing() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};

    let root = setup_temp_app_home("p0_2_input");
    let brain = Arc::new(FullTraceBrain::new(
        r#"{"inner_thought":"ok","voice":"hi"}"#.to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root,
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(brain.clone() as Arc<dyn BrainClient>),
    )
    .unwrap();
    rt.coordinator.set_sync_post_turn(true);

    let epoch_a1 = rt.coordinator.activation().character_activation_epoch;
    let packet = json!({
        "text": "review-input",
        "msg_id": "abc123",
        "session": "test",
        "input_type": "photo",
        "character": "char_a",
        "character_activation_epoch": epoch_a1,
        "voice": false,
        "seen": ["SEEN_SENTINEL_3741"]
    });
    let one = rt
        .addon
        .handle_rpc_for_test("wife-mobile", "input", &packet, None)
        .unwrap();
    let two = rt
        .addon
        .handle_rpc_for_test("wife-mobile", "input", &packet, None)
        .unwrap();
    assert_eq!(one["turn_id"], two["turn_id"], "retried msg_id must replay original outcome");
    let requests_after_dedup = brain.seen_requests.lock().len();
    assert!(
        brain.seen_requests.lock()[0]
            .messages
            .iter()
            .any(|(_, msg)| msg.contains("SEEN_SENTINEL_3741")),
        "seen observation must reach model prompt"
    );
    assert_eq!(
        brain.seen_requests.lock()[0].task_id,
        "blind_ja",
        "photo request without pixels must route to blind_ja"
    );
    assert_eq!(
        rt.coordinator
            .active_mind()
            .db
            .events(Some(&["user"]), 0, 0.0, 10, None)
            .len(),
        1
    );

    // Same msg_id with different content must error explicitly.
    let conflict = json!({
        "text": "different-content",
        "msg_id": "abc123",
        "session": "test",
        "input_type": "text",
        "character": "char_a",
        "voice": false,
    });
    assert!(
        rt.addon
            .handle_rpc_for_test("wife-mobile", "input", &conflict, None)
            .is_err(),
        "reusing msg_id with different content must return an error"
    );
    assert_eq!(brain.seen_requests.lock().len(), requests_after_dedup);

    // Direct image request routes to vision_ja.
    let opts = UserInputOptions {
        extra_images: vec![make_bright_frame(128, 128)],
        voice: false,
        ..Default::default()
    };
    rt.coordinator.handle_user_input("look at this", opts).unwrap();
    let image_req = brain.seen_requests.lock().last().unwrap().clone();
    assert_eq!(image_req.task_id, "vision_ja");
    assert_eq!(image_req.images.len(), 1);

    // Plain text request without image routes to speech_ja.
    rt.coordinator
        .handle_user_input("just chatting", UserInputOptions { voice: false, ..Default::default() })
        .unwrap();
    let speech_req = brain.seen_requests.lock().last().unwrap().clone();
    assert_eq!(speech_req.task_id, "speech_ja");
    assert!(speech_req.images.is_empty());

    // Direct mobile.photo upload carries raw pixels into vision_ja without a secondary see call.
    let mut png_bytes = Vec::new();
    let img = image::RgbImage::from_pixel(16, 16, image::Rgb([180, 160, 140]));
    img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
        .unwrap();
    let photo_res = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "mobile.photo",
            &json!({
                "text": "dinner photo",
                "msg_id": "photo-1",
                "session": "test",
                "character": "char_a",
                "voice": false,
            }),
            Some(png_bytes),
        )
        .unwrap();
    assert_eq!(photo_res["accepted"], json!(true));
    let mobile_photo_req = brain.seen_requests.lock().last().unwrap().clone();
    assert_eq!(mobile_photo_req.task_id, "vision_ja");
    assert_eq!(mobile_photo_req.images.len(), 1);

    // Switching to char_b rejects char_a packets; switching back to char_a rejects old epoch_a1.
    rt.switch_character("char_b").unwrap();
    let stale_b = rt
        .addon
        .handle_rpc_for_test("wife-mobile", "input", &packet, None);
    assert!(stale_b.is_err());
    assert_eq!(
        rt.coordinator
            .active_mind()
            .db
            .events(Some(&["user"]), 0, 0.0, 10, None)
            .len(),
        0
    );
    rt.switch_character("char_a").unwrap();
    let epoch_a2 = rt.coordinator.activation().character_activation_epoch;
    assert!(epoch_a2 > epoch_a1);
    let stale_epoch_a1 = rt
        .addon
        .handle_rpc_for_test("wife-mobile", "input", &packet, None);
    assert!(
        stale_epoch_a1.is_err(),
        "packet pinned to pre-switch A epoch must expire after A -> B -> A"
    );
    rt.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p0_2_stale_visual_frame_invalidated_and_user_photo_exempt() {
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::senses::world_state::{FrameSource, SensoryPulse};

    let root = setup_temp_app_home("p0_2_stale_frame");
    let brain = Arc::new(FullTraceBrain::new(
        r#"{"inner_thought":"ok","voice":"hi"}"#.to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root,
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(brain.clone() as Arc<dyn BrainClient>),
    )
    .unwrap();
    rt.coordinator.set_sync_post_turn(true);

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let old_frame = make_bright_frame(123, 101);
    rt.coordinator.subconscious().absorb_pulse(
        &SensoryPulse::CameraFrame {
            frame: old_frame.clone(),
            description: String::new(),
            third_person_detected: false,
            at: now - 3600.0,
        },
        None,
        None,
        now - 3600.0,
    );
    rt.world.clear_latest_camera_frame();
    rt.switch_character("char_b").unwrap();
    rt.coordinator
        .handle_user_input(
            "test",
            UserInputOptions {
                voice: false,
                attach_camera: true,
                ..Default::default()
            },
        )
        .unwrap();
    let req = brain.seen_requests.lock().last().unwrap().clone();
    assert!(!req.images.iter().any(|im| Arc::ptr_eq(&im.rgb, &old_frame.rgb)));

    // 2s freshness rule on live frames + permission revocation invalidation.
    let fresh = make_bright_frame(64, 64);
    rt.world.set_latest_camera_frame(fresh.clone(), now - 3.0);
    assert!(rt.world.live_frame(FrameSource::Camera, now).is_none());
    rt.world.set_latest_camera_frame(fresh.clone(), now - 0.5);
    assert!(rt.world.live_frame(FrameSource::Camera, now).is_some());
    rt.world.set_source_enabled(FrameSource::Camera, false);
    assert!(rt.world.live_frame(FrameSource::Camera, now).is_none());

    // User-attached photo bound to message is exempt from live-frame 2s expiry and camera permission.
    let user_photo = make_bright_frame(96, 96);
    rt.coordinator
        .handle_user_input(
            "attached photo",
            UserInputOptions {
                voice: false,
                extra_images: vec![user_photo.clone()],
                ..Default::default()
            },
        )
        .unwrap();
    let photo_req = brain.seen_requests.lock().last().unwrap().clone();
    assert_eq!(photo_req.task_id, "vision_ja");
    assert!(photo_req.images.iter().any(|im| Arc::ptr_eq(&im.rgb, &user_photo.rgb)));

    rt.stop();
}

#[test]
fn p1_2_vram_auto_switcher_downshifts_under_driver_free_deficit() {
    use wife_services::drivers::vram_nvml::{VramAutoSwitcher, VramModeSetting, VramSample};

    let sample = VramSample {
        total_mib: Some(16_376),
        free_mib: Some(512),
        own_mib: Some(15_000),
        in_game: false,
    };
    let mut sw = VramAutoSwitcher::new(VramModeSetting::Auto, false);
    assert!(sw.evaluate(sample, 1.0).is_none());
    let next = sw.evaluate(sample, 65.0);
    assert!(next.is_some_and(|d| d.low_vram));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p0_3_mobile_relay_audio_result_releases_stream_and_never_regresses() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
    use wife_services::outputs::{DownlinkAudioPacket, DownlinkAudioTransport};
    use wife_services::outputs::addons::{ADDON_PROTOCOL_VERSION, ADDON_WS_PATH};

    let root = setup_temp_app_home("p0_3_relay_receipt");
    let brain = Arc::new(FullTraceBrain::new(
        r#"{"inner_thought":"ok","voice":"hi"}"#.to_string(),
    ));
    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root,
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: None,
        },
        Some(brain as Arc<dyn BrainClient>),
    )
    .unwrap();
    let phone = rt
        .addon
        .auth()
        .pair_phone("phone-relay", "RelayPhone", Some("relay-secret".into()));
    let url = format!("ws://{}{ADDON_WS_PATH}", rt.bound_addon_addr);
    let (mut ws, _) = connect_async(&url).await.unwrap();
    ws.send(Message::Text(
        json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": "wife-mobile",
            "token": phone.pair_token,
            "session": "phone-relay-1"
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();
    ws.send(Message::Text(
        json!({
            "type": "request",
            "id": "sub-1",
            "method": "subscribe",
            "body": { "topics": ["audio.downlink"], "audio": true, "audio_owner": true, "session": "phone-relay-1" }
        })
        .to_string(),
    ))
    .await
    .unwrap();
    let _ = ws.next().await.unwrap().unwrap();

    // Multi-stream turn 777: forward 2 chunks (stream 1 & stream 2).
    let (sent1, mute_local) = rt.addon.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 24000,
        channels: 1,
        pcm: &[1u8; 64],
        turn_id: Some(777),
        channel: "wife-mobile",
        session: "phone-relay-1",
    });
    let (sent2, _) = rt.addon.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 24000,
        channels: 1,
        pcm: &[2u8; 64],
        turn_id: Some(777),
        channel: "wife-mobile",
        session: "phone-relay-1",
    });
    assert_eq!(sent1, 1);
    assert_eq!(sent2, 1);
    assert!(mute_local);
    assert_eq!(rt.addon.active_stream_count(), 2);
    assert_eq!(rt.addon.turn_id_for_stream(1), Some(777));
    assert_eq!(rt.addon.turn_id_for_stream(2), Some(777));

    // Confirming only stream 1 while stream 2 is still pending must NEVER mark turn played=true!
    let part_res = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "audio-result",
            &json!({ "id": 1, "played": true, "samples": 32, "final": true }),
            None,
        )
        .unwrap();
    assert_eq!(part_res["turn_id"], json!(777));
    assert_eq!(part_res["played"], json!(false));
    assert_eq!(rt.addon.active_stream_count(), 1);

    // Confirming stream 2 before host finishes sending still waits for host_finished.
    let pre_end_res = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "audio-result",
            &json!({ "id": 2, "played": true, "samples": 64, "final": true }),
            None,
        )
        .unwrap();
    assert_eq!(pre_end_res["played"], json!(false));
    assert_eq!(rt.addon.active_stream_count(), 0);

    // Host signals all streams for turn 777 are sent -> turn resolves as played=true.
    rt.addon.finish_relay_turn(Some(777), true);

    // Late duplicate failure receipt for turn 777 must never regress played=true.
    let late_res = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "audio-result",
            &json!({ "turn_id": 777, "played": false, "samples": 0, "final": true }),
            None,
        )
        .unwrap();
    assert_eq!(late_res["played"], json!(true));

    // Multi-stream turn 778: stream 3 plays, stream 4 fails/disconnects -> NEVER marks played=true.
    let (s3, _) = rt.addon.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 24000,
        channels: 1,
        pcm: &[3u8; 64],
        turn_id: Some(778),
        channel: "wife-mobile",
        session: "phone-relay-1",
    });
    let (s4, _) = rt.addon.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 24000,
        channels: 1,
        pcm: &[4u8; 64],
        turn_id: Some(778),
        channel: "wife-mobile",
        session: "phone-relay-1",
    });
    assert_eq!(s3, 1);
    assert_eq!(s4, 1);
    rt.addon.finish_relay_turn(Some(778), true);
    let r3 = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "audio-result",
            &json!({ "id": 3, "played": true, "samples": 32, "final": true }),
            None,
        )
        .unwrap();
    assert_eq!(r3["played"], json!(false), "stream 3 alone cannot finalize turn 778 as full");
    let r4 = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "audio-result",
            &json!({ "id": 4, "played": false, "samples": 0, "final": true }),
            None,
        )
        .unwrap();
    assert_eq!(
        r4["played"],
        json!(false),
        "failed stream 4 after played stream 3 must remain partial/not-full"
    );
    assert_eq!(rt.addon.active_stream_count(), 0);

    // Multi-stream turn 779: stream 5 plays, then peer disconnects while stream 6 is still in flight.
    let (s5, _) = rt.addon.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 24000,
        channels: 1,
        pcm: &[5u8; 64],
        turn_id: Some(779),
        channel: "wife-mobile",
        session: "phone-relay-1",
    });
    let (s6, _) = rt.addon.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 24000,
        channels: 1,
        pcm: &[6u8; 64],
        turn_id: Some(779),
        channel: "wife-mobile",
        session: "phone-relay-1",
    });
    assert_eq!(s5, 1);
    assert_eq!(s6, 1);
    rt.addon.finish_relay_turn(Some(779), true);
    let r5 = rt
        .addon
        .handle_rpc_for_test(
            "wife-mobile",
            "audio-result",
            &json!({ "id": 5, "played": true, "samples": 32, "final": true }),
            None,
        )
        .unwrap();
    assert_eq!(r5["played"], json!(false));
    assert_eq!(rt.addon.active_stream_count(), 1);
    let _ = ws.close(None).await;
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while rt.addon.active_stream_count() > 0 && std::time::Instant::now() < dl {
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
    assert_eq!(
        rt.addon.active_stream_count(),
        0,
        "peer disconnect must release remaining in-flight stream_turns"
    );
    assert_ne!(
        rt.addon.drain_relay_turn(779, &AtomicBool::new(false)),
        wife_services::models::traits::Delivery::Played,
        "mid-turn peer disconnect must never resolve turn 779 as Played"
    );

    rt.stop();
}

#[test]
fn arch8a_speculative_prefill_reuses_on_eou_and_rolls_back_atomically_on_change() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (mind, dir) = make_test_mind("arch8a_spec");
    let bus = OutputBus::new();
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(RecordingBrain::new(
        r#"{"voice":"Yes, dinner is ready!","follow_beat":{"pause_ms":900,"voice":"Come sit down."},"inner_thought":"glad to hear him"}"#,
    ));
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        brain.clone(),
        None,
        None,
    ));
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let tool_ctx = ToolContext::default();
    let tools = Arc::new(ToolDispatcher::new(tool_ctx.clone()));

    let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
        mind: Arc::clone(&mind),
        brain: brain.clone(),
        world: Arc::clone(&world),
        subconscious: sub,
        output_bus: bus.clone(),
        voice_out,
        tools,
        tool_ctx,
        rt_handle: rt.handle().clone(),
    }));
    cm.set_sync_post_turn(true);

    // 1. Stage-1 speculative prefill at 96 ms silence: ZERO DB rows, ZERO epoch_mutation_seq bump.
    let seq0 = cm.epoch_mutation_seq();
    cm.speculative_prefill_asr_for(Some(101), "did you eat dinner");
    std::thread::sleep(std::time::Duration::from_millis(80));
    assert_eq!(cm.epoch_mutation_seq(), seq0, "speculative prefill must never mutate epoch_mutation_seq");
    assert!(
        mind.db.events(Some(&["user"]), 0, 0.0, 10, None).is_empty(),
        "speculative prefill must never write user rows to DB"
    );
    assert_eq!(cm.speculative_prefill_metrics().started, 1);

    // 2. Matching EoU finalization reuses speculative prefill with zero duplicate replies.
    let outcome = cm
        .handle_user_input(
            "did you eat dinner",
            UserInputOptions {
                input_kind: wife_services::mind_loop::continuous_mind::InputKind::Voice,
                voice: false,
                ..Default::default()
            },
        )
        .expect("matching speculative voice turn succeeds");
    assert_eq!(outcome.reply, "Yes, dinner is ready!\nCome sit down.");
    assert_eq!(cm.speculative_prefill_metrics().reused, 1);
    assert!(cm.epoch_mutation_seq() > seq0);
    assert_eq!(mind.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 1);

    // 3. Rollback on speech resumption / changed transcript: zero dirty state or seq corruption,
    //    AND clears underlying engine speculative KV prefix (`speculative_prefill_asr("")`).
    let seq_before_rollback = cm.epoch_mutation_seq();
    cm.speculative_prefill_asr_for(Some(102), "I was thinking");
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(cm.cancel_speculative_prefill(Some(102)));
    assert_eq!(
        brain.speculative_prefill_calls.lock().last().map(String::as_str),
        Some(""),
        "rollback must clear underlying engine speculative KV prefix via empty string"
    );
    assert_eq!(cm.epoch_mutation_seq(), seq_before_rollback);
    assert_eq!(mind.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 1);

    // Text change without explicit cancel also rolls back cleanly instead of reusing stale context.
    cm.speculative_prefill_asr_for(Some(103), "maybe we should");
    std::thread::sleep(std::time::Duration::from_millis(60));
    let outcome2 = cm
        .handle_user_input(
            "maybe we should watch a movie tonight",
            UserInputOptions {
                input_kind: wife_services::mind_loop::continuous_mind::InputKind::Voice,
                voice: false,
                ..Default::default()
            },
        )
        .expect("changed text turn succeeds after rollback");
    assert_eq!(outcome2.reply, "Yes, dinner is ready!\nCome sit down.");
    let metrics = cm.speculative_prefill_metrics();
    assert_eq!(metrics.reused, 1, "mismatched text must never reuse stale prefill");
    assert!(metrics.rolled_back >= 2, "expected rollback count >= 2, got {metrics:?}");
    assert_eq!(mind.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 2);

    // 4. Busy early-return guard: must NOT touch underlying brain speculative KV prefix when busy.
    brain.speculative_prefill_calls.lock().clear();
    cm.busy_flag().store(true, Ordering::Release);
    cm.speculative_prefill_asr_for(Some(199), "busy draft should not warm kv");
    assert!(
        brain.speculative_prefill_calls.lock().is_empty(),
        "busy speculative_prefill_asr_for must return before touching brain KV prefix"
    );
    cm.busy_flag().store(false, Ordering::Release);

    bus.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arch8b_backchannel_soft_duck_and_interrupted_thought_continuation() {
    use wife_services::outputs::voice::voice_out::{BackchannelDuckEnvelope, VoiceDuplexSpec};
    use wife_services::senses::mic_voice::{
        BackchannelDecision, BackchannelDuckConfig, BackchannelDuckGate, BackchannelFrameInput,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (mind, dir) = make_test_mind("arch8b_duck");
    let bus = OutputBus::new();
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(RecordingBrain::new(
        r#"{"inner_thought":"continuing gently","voice":"Here is the rest of what I wanted to share."}"#,
    ));
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        brain.clone(),
        None,
        None,
    ));
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));

    // 1. Short low-energy backchannel (< 350 ms) engages -10 dB soft ducking and smoothly recovers
    //    without triggering a hard barge-in interrupt.
    let bc_cfg = BackchannelDuckConfig::default();
    let mut gate = BackchannelDuckGate::default();
    let mut env = BackchannelDuckEnvelope::new(16_000, VoiceDuplexSpec::global());
    for _ in 0..6 {
        let dec = gate.on_frame(
            BackchannelFrameInput {
                tts_active: true,
                is_speaking: true,
                speech_ended: false,
                frame_ms: 32.0,
                vad_prob: 0.80,
                rms: 0.024,
            },
            &bc_cfg,
        );
        assert_eq!(dec, BackchannelDecision::SoftDuck);
        voice_out.set_backchannel_duck(true);
        let mut blk = vec![[1.0f32, 1.0f32]; 512];
        env.apply_stereo(&mut blk, voice_out.is_backchannel_ducked());
    }
    assert!(
        env.current_gain() < 0.36,
        "backchannel soft ducking must reach ~-10 dB (~0.316), got {}",
        env.current_gain()
    );
    let end_dec = gate.on_frame(
        BackchannelFrameInput {
            tts_active: true,
            is_speaking: false,
            speech_ended: true,
            frame_ms: 32.0,
            vad_prob: 0.04,
            rms: 0.002,
        },
        &bc_cfg,
    );
    assert_eq!(end_dec, BackchannelDecision::FinishBackchannelReleaseDuck);
    voice_out.set_backchannel_duck(false);
    let mut recover = vec![[1.0f32, 1.0f32]; 16_000];
    env.apply_stereo(&mut recover, voice_out.is_backchannel_ducked());
    assert!(env.current_gain() > 0.98, "duck envelope must smoothly recover");

    // 2. Genuine barge-in records interrupted thought cleanly and supports BeatMode::Continue.
    let tool_ctx = ToolContext::default();
    let tools = Arc::new(ToolDispatcher::new(tool_ctx.clone()));
    let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
        mind: Arc::clone(&mind),
        brain: brain.clone(),
        world: Arc::clone(&world),
        subconscious: sub,
        output_bus: bus.clone(),
        voice_out: Arc::clone(&voice_out),
        tools,
        tool_ctx,
        rt_handle: rt.handle().clone(),
    }));
    cm.set_sync_post_turn(true);

    let mut turn2 = wife_mind::brain::Turn::new("user", "what next");
    turn2.input_is_text = false;
    turn2.voice = true;
    assert!(voice_out.begin_turn(&turn2, &wife_mind::protocol::Control::default()));
    voice_out.text_turn(&turn2, "First clause heard.");
    voice_out.set_follow_beat(turn2.id, 900, "Second clause held back!", None);
    voice_out.set_backchannel_duck(true);
    let _ = cm.interrupt_active_turn(None);
    assert!(!voice_out.is_backchannel_ducked(), "true barge-in clears duck flag");

    let pending = cm
        .pending_interrupted_thought()
        .expect("true barge-in must preserve unspoken continuation thought");
    assert!(pending.unspoken_remainder.contains("Second clause held back"));
    assert!(matches!(
        world.get_sense_value(SenseSlotId::InterruptedUnsaid, pending.recorded_at + 1.0),
        Some(SlotValue::InterruptedUnsaid { words }) if words.contains("Second clause held back")
    ));

    let cont = cm
        .continue_interrupted_thought(None)
        .expect("continue_interrupted_thought succeeds")
        .expect("continuation outcome returned");
    assert_eq!(cont.reply, "Here is the rest of what I wanted to share.");
    assert!(
        cm.pending_interrupted_thought().is_none(),
        "completed continuation clears pending interrupted thought"
    );

    // 3. [B4] Verify 2-turn TTL expires and explicitly clears SenseSlotId::InterruptedUnsaid
    //    instead of letting it linger for 90s on turn 3.
    let mut turn3 = wife_mind::brain::Turn::new("user", "another story");
    turn3.input_is_text = false;
    turn3.voice = true;
    assert!(voice_out.begin_turn(&turn3, &wife_mind::protocol::Control::default()));
    voice_out.text_turn(&turn3, "Part one.");
    voice_out.set_follow_beat(turn3.id, 900, "Part two unsaid.", None);
    let _ = cm.interrupt_active_turn(None);
    assert!(cm.pending_interrupted_thought().is_some());

    // Turn 1 & Turn 2 keep SlotId::InterruptedUnsaid alive; after Turn 2 settles, it clears.
    let _ = cm
        .handle_user_input(
            "hold on a sec",
            UserInputOptions {
                input_kind: wife_services::mind_loop::continuous_mind::InputKind::Text,
                voice: false,
                ..Default::default()
            },
        )
        .expect("ttl turn 1");
    assert!(
        cm.pending_interrupted_thought()
            .is_some_and(|t| t.remaining_turns == 1),
        "turn 1 should decrement remaining_turns from 2 to 1"
    );
    let _ = cm
        .handle_user_input(
            "okay back now",
            UserInputOptions {
                input_kind: wife_services::mind_loop::continuous_mind::InputKind::Text,
                voice: false,
                ..Default::default()
            },
        )
        .expect("ttl turn 2");
    let after_t2 = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    assert!(
        world.get_sense_value(SenseSlotId::InterruptedUnsaid, after_t2).is_none(),
        "SlotId::InterruptedUnsaid must be cleared once 2-turn TTL completes, never linger 90s"
    );
    assert!(cm.pending_interrupted_thought().is_none());

    bus.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arch8c_short_first_packet_window_and_zonos3_cross_clause_bridge() {
    use wife_infer::zonos3_tts::{
        voice_identity_fingerprint, Zonos3VoiceAssets, ZONOS3_BRIDGE_MAX_FRAMES,
        ZONOS3_BRIDGE_MIN_FRAMES,
    };
    use wife_services::models::tts_zonos3::{TtsRequestPlanner, VoiceAssetMeta, ZonosRequestPlanInput};
    use wife_services::outputs::voice::binaural_physics::{
        ContinuousStreamStitcher, HeadsetSplLock,
    };
    use wife_services::outputs::voice::vocal_presets::ZonosPresetPlanner;
    use wife_services::outputs::voice::voice_out::{StreamingSplitter, VoiceDuplexSpec};

    // 1. Short 10-16 char first-packet window on long unpunctuated opening; subsequent clauses stay long.
    let mut sp = StreamingSplitter::for_lang("ja");
    let text = "0123456789abcdefghijklmno_next_clause_continues_naturally_here.";
    let first = sp.feed(text);
    assert!(!first.is_empty());
    let first_len = first[0].chars().count();
    assert!(
        (10..=16).contains(&first_len),
        "first packet must tighten to 10..=16 chars, got {first_len} ({:?})",
        first[0]
    );
    let mut all = first;
    all.extend(sp.flush());
    assert_eq!(all.concat(), text);

    // 2. ZonosPresetPlanner configures cross-clause decode_context (12..=20 frames) & bridge session id,
    //    and distinct voices produce distinct identity fingerprints preventing cross-speaker bleed.
    let mut opts = TtsOptions::for_lang("ja", "general");
    opts.utterance = Some(888);
    let voice_a = Zonos3VoiceAssets {
        speaker_mode: Some("reference".into()),
        reference_codes: Some((vec![1i32; 24 * 10], 24)),
        ..Default::default()
    };
    let voice_b = Zonos3VoiceAssets {
        speaker_mode: Some("reference".into()),
        reference_codes: Some((vec![9i32; 24 * 10], 24)),
        ..Default::default()
    };
    assert_ne!(
        voice_identity_fingerprint(&voice_a),
        voice_identity_fingerprint(&voice_b)
    );
    let req = ZonosPresetPlanner.build_request(ZonosRequestPlanInput {
        text: "clause one",
        opts: &opts,
        seed: Some(11),
        voice: voice_a,
        voice_revision: Some(Arc::new(())),
        meta: &VoiceAssetMeta::default(),
    });
    assert!(req.decode_context);
    let ctx_f = req.decode_context_frames.expect("decode_context_frames set");
    assert!(
        (ZONOS3_BRIDGE_MIN_FRAMES..=ZONOS3_BRIDGE_MAX_FRAMES).contains(&ctx_f),
        "decode_context_frames must be in 12..=20, got {ctx_f}"
    );
    assert_eq!(req.bridge_session_id, Some(888));
    assert_eq!(req.first_chunk_frames, Some(1));

    // 3. Downstream ContinuousStreamStitcher stitches two non-constant 440 Hz sine clauses
    //    with held-back 14 ms overlap-add crossfade (zero replay, zero seam click).
    let sr = 16_000u32;
    let sine = |start: usize, len: usize| -> Vec<[f32; 2]> {
        (0..len)
            .map(|i| {
                let s = 0.4 * (2.0 * std::f32::consts::PI * 440.0 * (start + i) as f32 / sr as f32).sin();
                [s, s]
            })
            .collect()
    };
    let mut stitcher = ContinuousStreamStitcher::new(
        sr,
        VoiceDuplexSpec::global().cross_clause_crossfade_ms,
        HeadsetSplLock {
            limit_spl_db: 0.0,
            ..HeadsetSplLock::default()
        },
    );
    let c1 = sine(0, 1_200);
    let c2 = sine(1_200, 1_200);
    let mut stitched = stitcher.push_chunk(&c1, true);
    stitched.extend(stitcher.push_chunk(&c2, true));
    stitched.extend(stitcher.flush());
    assert!(stitched.len() < c1.len() + c2.len());
    let max_jump = stitched
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs())
        .fold(0.0f32, f32::max);
    assert!(max_jump < 0.12, "non-constant sine seam must stay smooth, got {max_jump}");
}
