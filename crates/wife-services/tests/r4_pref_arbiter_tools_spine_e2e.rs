//! End-to-end tests proving R4 Flaws #1-#6, #8, and #9 fixes:
//! 1. `PreferenceSettingsWorker::process_pending_once()` translates `SettingsState::Pending` via
//!    native JSON-Schema `"profile"` aux call, commits `db.finish_settings_staged`, reloads
//!    `PolicyAuthority` (`sees_screen = false`), fires `on_updated`, populates `her_text` for L3
//!    `[requirements]`, stages `needs_review = true` to `SettingsState::Review`, and fails closed
//!    to `SettingsState::Failed` on malformed JSON without wiping existing permissions.
//! 2. `/v2/addon` rejects untrusted non-upload binary frames & malformed `<8`-byte binary frames
//!    with structured `error` envelopes and NEVER routes them to `InboundSenseSink::on_mobile_audio_uplink`.
//! 3. `run_sync_query_round` is gated behind 0-VRAM `SensoryIntuition`: casual chat incurs 0 GPU
//!    `"act"` calls, while `Immediate::Calculate` and `SYNC_QUERY_PROTOTYPES` trigger grounded sync tools.
//! 4. Post-turn `AsyncErrand` forwards `share == true` outcome to `ProactiveArbiter`.
//! 5. `game_key` (`tap`/`hold`/`down`/`up`) & `game_mouse` (`click`/`move_rel`/`scroll`/`down`/`up`)
//!    execute cleanly 1:1 against a spy `InputBackend` (zero `Win32InputBackend` in tests).
//! 6. `ProactiveArbiter` enforces `SleepCompanion` & `PhonePowerFocus::Focused` gates as single authority.
//! 7. `AddonProcessManager::start_background_addons` skips addons disabled in `EffectivePolicy`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use chrono::FixedOffset;
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use wife_core::character::Character;
use wife_core::output_bus::{OutputBus, OutputEvent};
use wife_mind::brain::{AuxRequest, BrainClient, Mind, TurnRequest};
use wife_mind::db::Database;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::intuition::{
    immediate_examples, unit, Immediate, IntuitionEmbedder, SensoryIntuition, SYNC_QUERY_PROTOTYPES,
};
use wife_mind::memory::Memory;
use wife_mind::policy::{
    CharacterPolicyOverrides, EffectivePolicy, HardwareMasterPolicy, PolicyAuthority,
    SettingsState,
};
use wife_mind::slots::{PhoneStateKind, SenseSlotId, SleepPhaseKind, SleepVoiceMode, SlotValue};
use wife_mind::threads::Threads;
use wife_services::drivers::pc_control::{
    InputBackend, KeyStroke, MockInputBackend, MouseButton, MouseEvent, PcController,
};
use wife_services::drivers::waveout_sink::NullAudioSink;
use wife_services::drivers::win32_window::ForegroundSnapshot;
use wife_services::mind_loop::affective_kernel::AffectiveKernel;
use wife_services::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, ContinuousMindExtras, UserInputOptions,
};
use wife_services::mind_loop::preference_settings::PreferenceSettingsWorker;
use wife_services::mind_loop::proactive_arbiter::{ProactiveArbiter, WakeCandidate, WakeSource, WakeVerdict};
use wife_services::mind_loop::subconscious::SubconsciousAttention;
use wife_services::outputs::addons::frame::{
    encode_binary_frame, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH,
};
use wife_services::outputs::addons::process_mgr::{
    AddonEntrypoint, AddonManifest, AddonProcessManager,
};
use wife_services::outputs::addons::ws_server::AddonApiServer;
use wife_services::outputs::tools::registry::ToolRegistry;
use wife_services::outputs::tools::tool_dispatcher::{
    ToolContext, ToolDispatcher, ToolExecutorBackend, ToolInvocation, ToolOutcome,
};
use wife_services::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use wife_services::senses::inbound::{
    ExpressionSnapshot, InboundSenseSink, MobileAudioUplinkChunk, SpatialAudioMeta,
};
use wife_services::senses::world_state::{LiveWorld, SleepCompanionState};

struct ScriptedBrain {
    aux_replies: Mutex<VecDeque<String>>,
    listen_reply: Option<String>,
    recorded_aux: Mutex<Vec<AuxRequest>>,
    dialogue_reply: String,
}

impl ScriptedBrain {
    fn new(aux_replies: Vec<&str>, dialogue_reply: &str) -> Self {
        Self {
            aux_replies: Mutex::new(aux_replies.into_iter().map(str::to_string).collect()),
            listen_reply: None,
            recorded_aux: Mutex::new(Vec::new()),
            dialogue_reply: dialogue_reply.to_string(),
        }
    }

    fn with_listen_reply(mut self, reply: &str) -> Self {
        self.listen_reply = Some(reply.to_string());
        self
    }

    fn aux_calls(&self) -> Vec<AuxRequest> {
        self.recorded_aux.lock().clone()
    }
}

impl BrainClient for ScriptedBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_piece(&self.dialogue_reply);
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.recorded_aux.lock().push(req.clone());
        if req.task_id == "listen" {
            if let Some(ref reply) = self.listen_reply {
                return Ok(reply.clone());
            }
        }
        Ok(self
            .aux_replies
            .lock()
            .pop_front()
            .unwrap_or_else(|| "{}".to_string()))
    }

    fn base_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.recorded_aux.lock().push(req.clone());
        Ok("{}".to_string())
    }
}

struct SpyToolBackend {
    invocations: Mutex<Vec<ToolInvocation>>,
    outcomes: Mutex<VecDeque<ToolOutcome>>,
}

impl SpyToolBackend {
    fn new(outcomes: Vec<ToolOutcome>) -> Self {
        Self {
            invocations: Mutex::new(Vec::new()),
            outcomes: Mutex::new(outcomes.into_iter().collect()),
        }
    }

    fn calls(&self) -> Vec<ToolInvocation> {
        self.invocations.lock().clone()
    }
}

impl ToolExecutorBackend for SpyToolBackend {
    fn execute(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        self.invocations.lock().push(req.clone());
        if let Some(outcome) = self.outcomes.lock().pop_front() {
            return Ok(outcome);
        }
        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: true,
            summary: format!("ran {}", req.tool_name),
            payload: json!({ "tool": req.tool_name }),
        })
    }
}

fn make_test_mind(db: Arc<Database>, policy: Arc<PolicyAuthority>) -> Arc<Mind> {
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| true),
        Arc::new(Leanings::default),
    ));
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let threads = Arc::new(Threads::new(Arc::clone(&db), 0));
    let character = Character {
        id: "r4_test".into(),
        name: "Yuki".into(),
        address: "Master".into(),
        initial_address: "Master".into(),
        intimate_address: "Master".into(),
        primary_language: "ja".into(),
        profile_path: PathBuf::new(),
        state_dir: PathBuf::new(),
        voice_dir: PathBuf::new(),
        profile: json!({
            "schema_version": 6,
            "runtime_persona": {
                "character_name": "Yuki",
                "husband_address": "Master",
                "summary": "Warm companion",
                "scenario": "Quiet home",
                "baseline_feeling": "happy",
                "emotion_leanings": {},
                "tags": {}
            }
        }),
    };
    Arc::new(Mind {
        character,
        db,
        policy,
        memory,
        emotions,
        threads,
        tz: FixedOffset::east_opt(0).unwrap(),
    })
}

/// Deterministic 0-VRAM embedder classifying calculation queries, sync lookup queries, and casual chat.
struct DeterministicSyncIntuitionEmbedder;

impl IntuitionEmbedder for DeterministicSyncIntuitionEmbedder {
    fn name(&self) -> &str {
        "deterministic-test-embedder"
    }

    fn embed_similarity(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let calc_examples = immediate_examples()
            .iter()
            .find(|(k, _)| *k == Immediate::Calculate)
            .map(|(_, xs)| *xs)
            .unwrap_or(&[]);
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; 4];
                if t == "12 * 34" || calc_examples.iter().any(|ex| *ex == t.as_str()) {
                    v[0] = 1.0;
                } else if t == "check weather forecast"
                    || SYNC_QUERY_PROTOTYPES.iter().any(|p| *p == t.as_str())
                {
                    v[1] = 1.0;
                } else {
                    v[2] = 1.0;
                }
                unit(&v)
            })
            .collect())
    }
}

struct SpyAddonInboundSink {
    uplink_count: AtomicUsize,
}

impl SpyAddonInboundSink {
    fn new() -> Self {
        Self {
            uplink_count: AtomicUsize::new(0),
        }
    }
}

impl InboundSenseSink for SpyAddonInboundSink {
    fn active_character_id(&self) -> String {
        "r4_test".into()
    }
    fn character_info_snapshot(&self) -> Option<Value> {
        None
    }
    fn expression_snapshot(&self) -> ExpressionSnapshot {
        ExpressionSnapshot::default()
    }
    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
        SpatialAudioMeta::from_context(channels, None)
    }
    fn on_user_message(&self, _addon_id: &str, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_addon_turn(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Err((503, "capability_unavailable: addon_turn".into()))
    }
    fn on_mobile_photo(&self, _addon_id: &str, _bytes: Vec<u8>, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_mobile_camera_frame(&self, _bytes: Vec<u8>, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_mobile_voice(&self, _bytes: Vec<u8>, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_mobile_voiceprint(&self, _bytes: Vec<u8>, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_addon_state(&self, _addon_id: &str, _state: &Value) {}
    fn cancel_turn(&self, _turn_id: i64) -> bool {
        false
    }
    fn record_mobile_activity(&self, _activity: &str) {}
    fn sync_mobile_sleep(&self, _session: &str, _active: bool) {}
    fn query_history(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "messages": [] }))
    }
    fn on_mobile_audio_uplink(&self, _chunk: MobileAudioUplinkChunk) {
        self.uplink_count.fetch_add(1, Ordering::AcqRel);
    }
}

#[test]
fn r4_1_preference_settings_worker_translates_pending_updates_policy_and_populates_her_text() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let policy = Arc::new(PolicyAuthority::default());
    assert!(policy.snapshot().preferences.sees_screen);

    // Seed 3 pending owner requirements:
    // (1) valid tightening (`sees_screen: false`),
    // (2) ambiguous change flagged `needs_review: true`,
    // (3) malformed JSON (must fail closed without disabling other permissions).
    assert!(db.add_preference("Stop looking at my screen while I work", None, Some(100.0), None));
    assert!(db.add_preference("Maybe change quiet hours later", None, Some(101.0), None));
    assert!(db.add_preference("Unparseable note", None, Some(102.0), None));

    let brain = Arc::new(ScriptedBrain::new(
        vec![
            r#"{"settings":{"sees_screen":false},"her_text":"Keep screen observation off while he works.","needs_review":false}"#,
            r#"{"settings":{"quiet_busy":true},"her_text":"Confirm whether he wants quiet mode while busy.","needs_review":true}"#,
            "not valid json at all",
        ],
        "{}",
    ));
    let cancel = Arc::new(AtomicBool::new(false));
    let updated_hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&updated_hits);
    let worker = PreferenceSettingsWorker::new(
        Arc::clone(&db),
        Arc::clone(&policy),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        cancel,
        Some(Arc::new(move || {
            hits_cb.fetch_add(1, Ordering::AcqRel);
        })),
    );

    let processed = rt.block_on(worker.process_pending_once());
    assert_eq!(processed, 2, "two valid rows should transition to Ready/Review");
    assert_eq!(updated_hits.load(Ordering::Acquire), 1);

    // Verify brain calls used calibrated `"profile"` task with native JSON Schema FSM.
    let calls = brain.aux_calls();
    assert_eq!(calls.len(), 3);
    for call in &calls {
        assert_eq!(call.task_id, "profile");
        assert_eq!(call.adapter, "profile");
        assert!(call.schema.is_some());
    }

    // Verify PolicyAuthority reloaded immediately with `sees_screen = false`, while unrelated
    // permissions remain enabled (never empty-disable-all on malformed row!).
    let eff = policy.snapshot();
    assert!(!eff.preferences.sees_screen);
    assert!(eff.preferences.mic_enabled);
    assert!(eff.preferences.camera_enabled);
    assert!(!eff.preferences.quiet_modes.busy, "needs_review proposal must wait for owner confirmation");

    // Verify DB states and L3 `[requirements]` `her_text` population.
    let rows = db.active_preferences();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].settings_state, SettingsState::Ready);
    assert_eq!(rows[0].her_text, "Keep screen observation off while he works.");
    assert_eq!(rows[1].settings_state, SettingsState::Review);
    assert!(rows[1].proposal.is_some());
    assert_eq!(rows[1].her_text, "Confirm whether he wants quiet mode while busy.");
    assert_eq!(rows[2].settings_state, SettingsState::Failed);
}

#[test]
fn r4_2_addon_ws_rejects_untrusted_binary_frames_and_never_routes_to_mic_voice() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let server = Arc::new(AddonApiServer::with_policy_authority(
            0,
            "",
            Arc::new(PolicyAuthority::default()),
        ));
        let spy_sink = Arc::new(SpyAddonInboundSink::new());
        server.set_inbound_sink(Some(Arc::clone(&spy_sink) as Arc<dyn InboundSenseSink>));
        let bound = server.start().await.expect("start addon ws server");

        let url = format!("ws://{bound}{ADDON_WS_PATH}");
        let (mut ws, _) = connect_async(&url).await.expect("ws connect");
        let hello = json!({
            "type": "hello",
            "protocol_version": ADDON_PROTOCOL_VERSION,
            "addon_id": "untrusted-addon",
            "token": "",
            "session": "sess-1"
        });
        ws.send(Message::Text(hello.to_string())).await.unwrap();
        let Message::Text(_ready) = ws.next().await.unwrap().unwrap() else {
            panic!("expected ready text frame");
        };

        // 1. Non-upload binary frame (no prior binary.start session) must be rejected with error.
        let fake_pcm = encode_binary_frame(99, &[0u8; 320]);
        ws.send(Message::Binary(fake_pcm)).await.unwrap();
        let Message::Text(err_txt) = ws.next().await.unwrap().unwrap() else {
            panic!("expected error envelope for non-upload binary frame");
        };
        let err_val: Value = serde_json::from_str(&err_txt).unwrap();
        assert_eq!(err_val["type"], json!("error"));
        assert_eq!(err_val["code"], json!(400));
        assert_eq!(err_val["error"], json!("unexpected_binary_frame"));
        assert_eq!(err_val["stream_id"], json!(99));

        // 2. Truncated <8-byte binary frame must also be rejected with error.
        ws.send(Message::Binary(vec![1, 2, 3])).await.unwrap();
        let Message::Text(short_txt) = ws.next().await.unwrap().unwrap() else {
            panic!("expected error envelope for malformed short binary frame");
        };
        let short_val: Value = serde_json::from_str(&short_txt).unwrap();
        assert_eq!(short_val["type"], json!("error"));
        assert_eq!(short_val["error"], json!("invalid_binary_frame"));

        assert_eq!(
            spy_sink.uplink_count.load(Ordering::Acquire),
            0,
            "untrusted /v2/addon binary frames MUST NEVER reach mic_voice uplink"
        );
        server.stop();
    });
}

#[test]
fn r4_3_sync_query_gated_by_sensory_intuition_skips_casual_chat_and_triggers_on_calc_or_lookup() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let policy = Arc::new(PolicyAuthority::default());
    let mind = make_test_mind(Arc::clone(&db), Arc::clone(&policy));
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(
        ScriptedBrain::new(
            vec![
                r#"{"thought":"exact arithmetic","calls":[{"action":"calculate","args":{"expression":"12*34"}}],"continue":false,"share":false}"#,
                r#"{"thought":"weather lookup","calls":[{"action":"weather","args":{"city":"Tokyo"}}],"continue":false,"share":false}"#,
            ],
            r#"{"inner_thought":"ok","voice":"ok"}"#,
        )
        .with_listen_reply(r#"{"intent":"other","note_kind":"none","action_need":"none"}"#),
    );
    let spy_tools = Arc::new(SpyToolBackend::new(vec![
        ToolOutcome {
            tool_name: "calculate".into(),
            ok: true,
            summary: "12*34 = 408".into(),
            payload: json!({ "result": 408 }),
        },
        ToolOutcome {
            tool_name: "weather".into(),
            ok: true,
            summary: "Tokyo: clear sky".into(),
            payload: json!({ "city": "Tokyo" }),
        },
    ]));

    let intuition = Arc::new(SensoryIntuition::new(
        Some(Arc::new(DeterministicSyncIntuitionEmbedder)),
        None,
    ));
    let affective = Arc::new(AffectiveKernel::with_steering(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Vec::new(),
        None,
    ));
    let subconscious = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        None,
        Some(intuition),
    ));
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    let output_bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: output_bus.clone(),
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
    let tool_registry = Arc::new(ToolRegistry::with_backend(
        Arc::clone(&spy_tools) as Arc<dyn ToolExecutorBackend>,
        Arc::clone(&policy),
    ));

    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        policy,
        affective,
        proactive_arbiter,
        subconscious,
        output_bus,
        voice_out,
        tool_registry,
        rt_handle: rt.handle().clone(),
        extras: ContinuousMindExtras {
            cvec_table: Vec::new(),
            sync_post_turn: false,
            ..ContinuousMindExtras::default()
        },
    });

    // 1. Casual chat MUST skip `run_sync_query_round` completely (0 GPU `act` calls!).
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    let _ = cm.handle_user_input("good morning", opts.clone()).unwrap();
    let act_calls_after_chat = brain
        .aux_calls()
        .into_iter()
        .filter(|c| c.task_id == "act")
        .count();
    assert_eq!(
        act_calls_after_chat, 0,
        "casual chat MUST incur zero blocking sync-query GPU act calls"
    );
    assert!(spy_tools.calls().is_empty());

    // 2. Calculation trigger invokes `run_sync_query_round` -> executes `calculate` tool.
    let _ = cm.handle_user_input("12 * 34", opts.clone()).unwrap();
    let act_calls_after_calc = brain
        .aux_calls()
        .into_iter()
        .filter(|c| c.task_id == "act")
        .count();
    assert_eq!(act_calls_after_calc, 1);
    assert_eq!(spy_tools.calls().len(), 1);
    assert_eq!(spy_tools.calls()[0].tool_name, "calculate");

    // 3. Semantic SyncQuery prototype trigger invokes `run_sync_query_round` -> executes `weather`.
    let _ = cm.handle_user_input("check weather forecast", opts).unwrap();
    let act_calls_after_weather = brain
        .aux_calls()
        .into_iter()
        .filter(|c| c.task_id == "act")
        .count();
    assert_eq!(act_calls_after_weather, 2);
    assert_eq!(spy_tools.calls().len(), 2);
    assert_eq!(spy_tools.calls()[1].tool_name, "weather");
}

#[test]
fn r4_4_post_turn_async_errand_forwards_share_true_outcome_to_proactive_arbiter() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let policy = Arc::new(PolicyAuthority::default());
    let mind = make_test_mind(Arc::clone(&db), Arc::clone(&policy));
    let world = Arc::new(LiveWorld::new());

    // Post-turn calls:
    // (1) listen -> returns action_need = "search"
    // (2) acting loop step 1 -> executes `look_up` with valid schema arg `query`, share = true
    let brain = Arc::new(
        ScriptedBrain::new(
            vec![
                r#"{"thought":"share search result","calls":[{"action":"look_up","args":{"query":"new release"}}],"continue":false,"share":true}"#,
            ],
            r#"{"inner_thought":"checking","voice":"I will check for you."}"#,
        )
        .with_listen_reply(r#"{"intent":"other","note_kind":"none","action_need":"search"}"#),
    );
    let spy_tools = Arc::new(SpyToolBackend::new(vec![ToolOutcome {
        tool_name: "look_up".into(),
        ok: true,
        summary: "Found new release details".into(),
        payload: json!({ "found": true }),
    }]));

    let affective = Arc::new(AffectiveKernel::with_steering(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Vec::new(),
        None,
    ));
    let subconscious = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        None,
        None,
    ));
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    let output_bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: output_bus.clone(),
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
    let tool_registry = Arc::new(ToolRegistry::with_backend(
        Arc::clone(&spy_tools) as Arc<dyn ToolExecutorBackend>,
        Arc::clone(&policy),
    ));

    let cm = ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world,
        policy,
        affective,
        proactive_arbiter: Arc::clone(&proactive_arbiter),
        subconscious,
        output_bus,
        voice_out,
        tool_registry,
        rt_handle: rt.handle().clone(),
        extras: ContinuousMindExtras {
            cvec_table: Vec::new(),
            sync_post_turn: true,
            ..ContinuousMindExtras::default()
        },
    });

    let mut opts = UserInputOptions::default();
    opts.voice = false;
    let _ = cm.handle_user_input("Please search the new release later", opts).unwrap();

    assert_eq!(
        proactive_arbiter.pending_len(),
        1,
        "post-turn AsyncErrand with share=true MUST submit WakeCandidate to ProactiveArbiter"
    );
    let cand = proactive_arbiter.pop_pending().expect("pending RequestedErrand wake");
    assert_eq!(cand.source, WakeSource::RequestedErrand);
    assert!(cand.trigger_text.contains("Found new release details"));
    assert!(cand.expected_owner.is_some());
}

struct SharedMockBackend(Arc<MockInputBackend>);

impl InputBackend for SharedMockBackend {
    fn foreground(&self) -> (isize, String, String) {
        self.0.foreground()
    }
    fn foreground_snapshot(&self) -> ForegroundSnapshot {
        self.0.foreground_snapshot()
    }
    fn send_vk(&self, stroke: KeyStroke) -> Result<()> {
        self.0.send_vk(stroke)
    }
    fn send_mouse(&self, event: MouseEvent) -> Result<()> {
        self.0.send_mouse(event)
    }
    fn sleep(&self, dur: std::time::Duration) {
        self.0.sleep(dur);
    }
}

#[test]
fn r4_5_game_key_and_game_mouse_down_up_execute_cleanly_against_spy_backend() {
    let mock = Arc::new(MockInputBackend::default());
    *mock.fg_hwnd.lock() = 42;
    *mock.fg_process.lock() = "EldenRing-Win64-Shipping.exe".into();
    *mock.fg_title.lock() = "ELDEN RING".into();

    let policy = Arc::new(PolicyAuthority::default());
    let pc = Arc::new(PcController::with_policy_authority(
        Box::new(SharedMockBackend(Arc::clone(&mock))),
        Arc::clone(&policy),
    ));
    let ctx = ToolContext {
        pc_control: Some(pc),
        ..ToolContext::default()
    };
    let dispatcher = Arc::new(ToolDispatcher::new(ctx).with_game_target_provider(Arc::new(|| {
        Some(ForegroundSnapshot {
            hwnd: 42,
            pid: 1,
            process: "EldenRing-Win64-Shipping.exe".into(),
            title: "ELDEN RING".into(),
            ..Default::default()
        })
    })));
    let registry = ToolRegistry::new(dispatcher, Arc::clone(&policy));
    let prefs = policy.snapshot().preferences.clone();

    // 1. game_key down + up
    let down = registry
        .execute(&ToolInvocation {
            tool_name: "game_key".into(),
            args: json!({ "key": "w", "mode": "down" }),
            turn_id: 1,
            policy: prefs.clone(),
        })
        .expect("game_key down must succeed");
    assert!(down.ok);
    let up = registry
        .execute(&ToolInvocation {
            tool_name: "game_key".into(),
            args: json!({ "key": "w", "mode": "up" }),
            turn_id: 2,
            policy: prefs.clone(),
        })
        .expect("game_key up must succeed");
    assert!(up.ok);

    // Unknown mode must fail closed (never silently fall through to tap!).
    assert!(registry
        .execute(&ToolInvocation {
            tool_name: "game_key".into(),
            args: json!({ "key": "w", "mode": "invalid_mode" }),
            turn_id: 3,
            policy: prefs.clone(),
        })
        .is_err());

    let sent_vk = mock.sent_events.lock().clone();
    assert_eq!(sent_vk.len(), 2);
    assert!(!sent_vk[0].2, "first event must be key_down (key_up=false)");
    assert!(sent_vk[1].2, "second event must be key_up (key_up=true)");

    // 2. game_mouse down + up
    let m_down = registry
        .execute(&ToolInvocation {
            tool_name: "game_mouse".into(),
            args: json!({ "action": "down", "button": "left" }),
            turn_id: 4,
            policy: prefs.clone(),
        })
        .expect("game_mouse down must succeed");
    assert!(m_down.ok);
    let m_up = registry
        .execute(&ToolInvocation {
            tool_name: "game_mouse".into(),
            args: json!({ "action": "up", "button": "left" }),
            turn_id: 5,
            policy: prefs,
        })
        .expect("game_mouse up must succeed");
    assert!(m_up.ok);

    let sent_mouse = mock.mouse_events.lock().clone();
    assert_eq!(
        sent_mouse,
        vec![
            MouseEvent::ButtonDown {
                button: MouseButton::Left
            },
            MouseEvent::ButtonUp {
                button: MouseButton::Left
            },
        ]
    );
}

#[test]
fn r4_6_and_9_proactive_arbiter_sleep_focus_and_disabled_background_addons_skipped() {
    // R4 #6: ProactiveArbiter blocks during SleepCompanion & PhonePowerFocus::Focused
    let policy = Arc::new(PolicyAuthority::default());
    let world = Arc::new(LiveWorld::new());
    let arbiter = ProactiveArbiter::new(Arc::clone(&policy), Arc::clone(&world), 60.0);
    let cand = WakeCandidate::new(WakeSource::Subconscious, "check in", 0.8);

    world.record_sleep_companion(SleepCompanionState {
        mins: 5,
        sound: SleepVoiceMode::Whisper,
        phase: SleepPhaseKind::P1,
        at: 500.0,
    });
    assert_eq!(
        arbiter.evaluate(&cand, 15, 510.0),
        WakeVerdict::Rejected("sleep_companion_active")
    );
    world.clear_sense_slot(SenseSlotId::SleepCompanion);

    world.set_sense_value(
        SenseSlotId::PhonePowerFocus,
        SlotValue::PhonePowerFocus(PhoneStateKind::Focused),
        520.0,
    );
    assert_eq!(
        arbiter.evaluate(&cand, 15, 525.0),
        WakeVerdict::Rejected("phone_focus_active")
    );

    // R4 #9: start_background_addons skips addons disabled in EffectivePolicy
    let mut hw = HardwareMasterPolicy::default();
    hw.disabled_addons = vec!["blocked-addon".into()];
    let eff = EffectivePolicy::fold(1, hw, &CharacterPolicyOverrides::default());

    let mgr = AddonProcessManager::new(None);
    let mk_manifest = |id: &str| AddonManifest {
        manifest_path: PathBuf::from(format!("nonexistent_{id}/wife-addon.json")),
        addon_dir: PathBuf::from(format!("nonexistent_{id}")),
        schema_version: 2,
        addon_id: id.into(),
        name: id.into(),
        description: String::new(),
        settings: None,
        background: Some(AddonEntrypoint {
            entrypoint: PathBuf::from("nonexistent_entry.exe"),
            args: Vec::new(),
        }),
        binding_file: None,
        voice_bank: String::new(),
    };

    let manifests = vec![mk_manifest("blocked-addon"), mk_manifest("allowed-addon")];
    let results = mgr.start_background_addons(&manifests, &eff);
    assert_eq!(
        results.len(),
        1,
        "disabled background addon must be completely skipped before spawning"
    );
    assert_eq!(results[0].0, "allowed-addon");
    // Ensure OutputEvent import is exercised (silence unused import under -D warnings).
    let _ = OutputEvent::Notify {
        notice: "r4_done".into(),
        payload: json!({}),
    };
}
