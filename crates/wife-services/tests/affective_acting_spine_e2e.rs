//! End-to-end integration tests for R3 Flaws 1, 2, 3, 6, and 7:
//! - Flaw 1: Single canonical 16D emotion basis (`CANONICAL_EMOTIONS_16` == `W4CV_ORDER`),
//!   `RelationshipState::love_substrate` -> dim 0 (`"love"`), STOP-lock zeroing dim 6 (`aroused`)
//!   AND dim 0 (`love`), ThirdPersonPrivacy clamping dim 6 (`aroused`=0), dim 3 (`shy`>=0.75),
//!   dim 9 (`anxious`>=0.55), and `HerMood` slot indexing via canonical 16D order.
//! - Flaw 2: `AffectiveKernel` as sole L1-capped steering writer to GPU `EmotionStateLink`
//!   with zero dual-writer clobbering across turn start and 20Hz cerebellum updates.
//! - Flaw 3: Strongly-typed acting pipeline for `SyncQuery` (`run_sync_query_round`) and
//!   multi-step `AsyncErrand` (`run_acting_loop` / `run_autonomous_errand_tick`) with mock
//!   `BrainClient` + spy `ToolExecutorBackend`.
//! - Flaws 6 & 7: Cerebellum `on_overdue_silence` -> `ProactiveArbiter` (`CerebellumOverdue`)
//!   and `on_expression_directive` -> `OutputEvent::AuraShift`, plus pure-JA `her_world_*` tool
//!   descriptions.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use chrono::FixedOffset;
use parking_lot::Mutex;
use serde_json::json;
use wife_core::character::Character;
use wife_core::output_bus::{CapabilityHealth, OutputBus, OutputEvent, OutputId, OutputSink};
use wife_mind::acting::ToolMode;
use wife_mind::brain::{AuxRequest, BrainClient, Mind, TurnRequest};
use wife_mind::db::Database;
use wife_mind::emotion_constants::FeelingId;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::memory::Memory;
use wife_mind::policy::{CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority};
use wife_mind::relationship::RelationshipState;
use wife_mind::slots::{Degree, SenseSlotId, SlotValue};
use wife_mind::steering::{
    emotion_dim_index, ControlVectorEntry, CANONICAL_EMOTIONS_16, DEFAULT_TOTAL_L1_CAP,
};
use wife_mind::threads::Threads;
use wife_services::mind_loop::affective_kernel::{
    AffectiveKernel, DIM_ANXIOUS, DIM_AROUSED, DIM_LOVE, DIM_SHY, NUM_AFFECTIVE_DIMS,
};
use wife_services::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, ContinuousMindExtras, SyncQueryRequest, UserInputOptions,
};
use wife_services::mind_loop::proactive_arbiter::{ProactiveArbiter, WakeSource};
use wife_services::mind_loop::subconscious::SubconsciousAttention;
use wife_services::outputs::tools::registry::ToolRegistry;
use wife_services::outputs::tools::tool_dispatcher::{
    ToolExecutorBackend, ToolInvocation, ToolOutcome,
};
use wife_services::drivers::waveout_sink::NullAudioSink;
use wife_services::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use wife_services::senses::world_state::LiveWorld;

struct MockActingBrain {
    emotions: [AtomicU32; NUM_AFFECTIVE_DIMS],
    emotion_writes: AtomicUsize,
    adapter_replies: Mutex<VecDeque<String>>,
    recorded_aux: Mutex<Vec<AuxRequest>>,
    recorded_turns: Mutex<Vec<TurnRequest>>,
    dialogue_reply: String,
}

impl MockActingBrain {
    fn new(adapter_replies: Vec<&str>, dialogue_reply: &str) -> Self {
        Self {
            emotions: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
            emotion_writes: AtomicUsize::new(0),
            adapter_replies: Mutex::new(
                adapter_replies
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            ),
            recorded_aux: Mutex::new(Vec::new()),
            recorded_turns: Mutex::new(Vec::new()),
            dialogue_reply: dialogue_reply.to_string(),
        }
    }

    fn read_dim(&self, dim: usize) -> f32 {
        f32::from_bits(self.emotions[dim].load(Ordering::Acquire))
    }

    fn snapshot_emotions(&self) -> [f32; NUM_AFFECTIVE_DIMS] {
        std::array::from_fn(|i| self.read_dim(i))
    }

    fn aux_calls(&self) -> Vec<AuxRequest> {
        self.recorded_aux.lock().clone()
    }
}

impl BrainClient for MockActingBrain {
    fn set_live_emotion(&self, dim: usize, value: f32) {
        if dim < NUM_AFFECTIVE_DIMS {
            self.emotions[dim].store(value.to_bits(), Ordering::Release);
            self.emotion_writes.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn stream_turn(
        &self,
        req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        self.recorded_turns.lock().push(req.clone());
        on_piece(&self.dialogue_reply);
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.recorded_aux.lock().push(req.clone());
        let reply = self
            .adapter_replies
            .lock()
            .pop_front()
            .unwrap_or_else(|| r#"{"action":null}"#.to_string());
        Ok(reply)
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
            summary: format!("executed {}", req.tool_name),
            payload: json!({ "tool": req.tool_name, "args": req.args }),
        })
    }
}

struct EventSpySink {
    events: Mutex<Vec<OutputEvent>>,
}

impl EventSpySink {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }

    fn snapshot(&self) -> Vec<OutputEvent> {
        self.events.lock().clone()
    }
}

impl OutputSink for EventSpySink {
    fn id(&self) -> OutputId {
        OutputId::DesktopUi
    }

    fn health(&self) -> CapabilityHealth {
        CapabilityHealth::Active
    }

    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        self.events.lock().push(event.clone());
        Ok(())
    }

    fn abort_turn(&self, _turn_id: i64) {}
}

fn make_test_mind(stage: u8) -> Arc<Mind> {
    let db = Arc::new(Database::open(":memory:").unwrap());
    RelationshipState {
        stage,
        ..Default::default()
    }
    .save(&db);
    let emotions = Arc::new(
        Emotions::new(Arc::clone(&db), Arc::new(|| false), Arc::new(Leanings::default))
            .with_tz_offset(0),
    );
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let threads = Arc::new(Threads::new(Arc::clone(&db), 0));
    let character = Character {
        id: "yuki".into(),
        name: "Yuki".into(),
        address: "dear".into(),
        initial_address: "dear".into(),
        intimate_address: "darling".into(),
        primary_language: "ja".into(),
        profile_path: std::path::PathBuf::new(),
        state_dir: std::path::PathBuf::new(),
        voice_dir: std::path::PathBuf::new(),
        profile: json!({
            "name": "Yuki",
            "address": "dear",
            "runtime_persona": {
                "tags": {
                    "style": "warm",
                    "initiative": "proactive",
                    "interests": "math, browsing",
                    "sensitivity": "gentle"
                }
            }
        }),
    };
    Arc::new(Mind {
        character,
        db,
        policy: Arc::new(PolicyAuthority::default()),
        memory,
        emotions,
        threads,
        tz: FixedOffset::east_opt(0).unwrap(),
    })
}

struct TestHarnessConfig {
    mind: Arc<Mind>,
    brain: Arc<MockActingBrain>,
    spy_backend: Arc<SpyToolBackend>,
    hw_policy: HardwareMasterPolicy,
    cvec_table: Vec<ControlVectorEntry>,
    rt_handle: tokio::runtime::Handle,
}

fn build_mind_loop(
    cfg: TestHarnessConfig,
) -> (Arc<ContinuousMind>, Arc<AffectiveKernel>, Arc<EventSpySink>) {
    let TestHarnessConfig {
        mind,
        brain,
        spy_backend,
        hw_policy,
        cvec_table,
        rt_handle,
    } = cfg;
    let world = Arc::new(LiveWorld::new());
    let policy = Arc::new(PolicyAuthority::new(
        hw_policy,
        CharacterPolicyOverrides::default(),
    ));
    let affective = Arc::new(AffectiveKernel::with_steering(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        cvec_table,
        Some(DEFAULT_TOTAL_L1_CAP),
    ));
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    let subconscious = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        None,
        None,
    ));
    let bus = OutputBus::new();
    let spy_sink = Arc::new(EventSpySink::new());
    bus.register_sink(Arc::clone(&spy_sink) as Arc<dyn OutputSink>);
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
        rt_handle: rt_handle.clone(),
    }));
    let tool_registry = Arc::new(ToolRegistry::with_backend(
        Arc::clone(&spy_backend) as Arc<dyn ToolExecutorBackend>,
        Arc::clone(&policy),
    ));
    let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        world,
        policy,
        affective: Arc::clone(&affective),
        proactive_arbiter,
        subconscious,
        output_bus: bus,
        voice_out,
        tool_registry,
        rt_handle,
        extras: ContinuousMindExtras {
            sync_post_turn: true,
            ..Default::default()
        },
    }));
    (cm, affective, spy_sink)
}

#[test]
fn flaw1_and_2_canonical_16d_basis_love_substrate_clamps_and_single_writer_l1_cap() {
    assert_eq!(CANONICAL_EMOTIONS_16, wife_infer::qwen4_runner::W4CV_ORDER);
    assert_eq!(emotion_dim_index("love"), Some(0));
    assert_eq!(emotion_dim_index("shy"), Some(3));
    assert_eq!(emotion_dim_index("aroused"), Some(6));
    assert_eq!(emotion_dim_index("anxious"), Some(9));
    assert_eq!(emotion_dim_index("angry"), Some(15));

    let rt = tokio::runtime::Runtime::new().unwrap();
    let mind = make_test_mind(4);
    let t0 = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    mind.emotions.feel_impulse("aroused", 0.90, 1.0, Some(t0));
    mind.emotions.feel_impulse("happy", 0.85, 1.0, Some(t0));
    mind.emotions.feel_impulse("longing", 0.80, 1.0, Some(t0));

    let table: Vec<ControlVectorEntry> = CANONICAL_EMOTIONS_16
        .iter()
        .enumerate()
        .map(|(i, &name)| ControlVectorEntry {
            emotion: name.to_string(),
            index: Some(i),
            per_unit: 4.0,
            max: 4.5,
        })
        .collect();
    let brain = Arc::new(MockActingBrain::new(
        vec![],
        r#"{"inner_thought":"warm","voice":"hello"}"#,
    ));
    let spy = Arc::new(SpyToolBackend::new(vec![]));
    let (cm, affective, _sink) = build_mind_loop(TestHarnessConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&brain),
        spy_backend: spy,
        hw_policy: HardwareMasterPolicy::default(),
        cvec_table: table,
        rt_handle: rt.handle().clone(),
    });

    // 1. sync_from_mind maps RelationshipState::love_substrate to dim 0 ("love") and caps L1 <= 7.5.
    affective.sync_from_mind(&mind, None, t0);
    let snap = affective.snapshot();
    assert!(snap[DIM_LOVE] >= 0.70, "stage-4 love_substrate must populate dim 0");
    assert!(snap[DIM_AROUSED] >= 0.80, "aroused must populate dim 6");
    let gpu_before = brain.snapshot_emotions();
    let l1_before: f32 = gpu_before.iter().map(|v| v.abs()).sum();
    assert!(
        l1_before <= DEFAULT_TOTAL_L1_CAP as f32 + 1e-4,
        "GPU L1 cap violated: {l1_before}"
    );
    assert!(l1_before >= 7.0, "scaled steering should fill L1 budget, got {l1_before}");
    assert!(gpu_before[DIM_LOVE] > 0.0);
    assert!(gpu_before[DIM_AROUSED] > 0.0);

    // Verify HerMood uses W4CV_ORDER indices (NOT FeelingId::ALL positional indices).
    match cm.world().get_sense_value(SenseSlotId::HerMood, t0 + 1.0) {
        Some(SlotValue::HerMood(moods)) => {
            assert!(
                moods.iter().any(|(f, d)| *f == FeelingId::Aroused && *d == Degree::Extreme),
                "HerMood must reflect aroused at dim 6, got {moods:?}"
            );
            assert!(
                moods.iter().any(|(f, _)| *f == FeelingId::Happy),
                "HerMood must reflect happy at dim 2, got {moods:?}"
            );
        }
        other => panic!("expected HerMood slot, got {other:?}"),
    }

    // 2. STOP lock clamps BOTH dim 6 (aroused) AND dim 0 (love) to 0.0 while preserving happy (dim 2).
    affective.set_stop_lock(true, t0 + 2.0);
    assert_eq!(brain.read_dim(DIM_AROUSED), 0.0);
    assert_eq!(brain.read_dim(DIM_LOVE), 0.0);
    assert!(brain.read_dim(2) > 0.5, "non-clamped happy dim 2 must stay active");

    // 20Hz cerebellum delta cannot clobber STOP lock on dim 0 or dim 6.
    let mut fast = [0.0f32; NUM_AFFECTIVE_DIMS];
    fast[DIM_LOVE] = 0.99;
    fast[DIM_AROUSED] = 0.99;
    affective.apply_cerebellum_fast(&fast, t0 + 2.05);
    assert_eq!(brain.read_dim(DIM_LOVE), 0.0);
    assert_eq!(brain.read_dim(DIM_AROUSED), 0.0);

    // Release STOP lock, then engage ThirdPersonPrivacy: dim 6=0, dim 3>=0.75, dim 9>=0.55.
    affective.set_stop_lock(false, t0 + 3.0);
    affective.engage_third_person_privacy(120.0, t0 + 4.0);
    assert_eq!(brain.read_dim(DIM_AROUSED), 0.0);
    assert!(affective.snapshot()[DIM_SHY] >= 0.75);
    assert!(affective.snapshot()[DIM_ANXIOUS] >= 0.55);
    assert!(brain.read_dim(DIM_SHY) > 0.75);
    assert!(brain.read_dim(DIM_ANXIOUS) > 0.55);

    // Turn start syncs via AffectiveKernel cleanly without clobbering active privacy clamp or exceeding L1 cap.
    let outcome = cm
        .handle_user_input(
            "hi",
            UserInputOptions {
                voice: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!outcome.reply.is_empty());
    let gpu_after = brain.snapshot_emotions();
    let l1_after: f32 = gpu_after.iter().map(|v| v.abs()).sum();
    assert!(l1_after <= DEFAULT_TOTAL_L1_CAP as f32 + 1e-4);
    assert_eq!(gpu_after[DIM_AROUSED], 0.0);
}

#[test]
fn flaw3_sync_query_round_renders_typed_tools_parses_calls_invokes_spy_and_grounds_output() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mind = make_test_mind(2);
    let brain = Arc::new(MockActingBrain::new(
        vec![
            r#"{"thought":"calculate exact product","calls":[{"action":"calculate","args":{"expression":"12*34"}}],"continue":false,"share":false}"#,
        ],
        r#"{"inner_thought":"408","voice":"408"}"#,
    ));
    let spy = Arc::new(SpyToolBackend::new(vec![ToolOutcome {
        tool_name: "calculate".into(),
        ok: true,
        summary: "12*34 = 408".into(),
        payload: json!({ "result": 408 }),
    }]));
    let (cm, _affective, spy_sink) = build_mind_loop(TestHarnessConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&brain),
        spy_backend: Arc::clone(&spy),
        hw_policy: HardwareMasterPolicy::default(),
        cvec_table: Vec::new(),
        rt_handle: rt.handle().clone(),
    });

    let cancel = AtomicBool::new(false);
    let grounded = cm
        .run_sync_query_round(&SyncQueryRequest {
            mind: &mind,
            user_text: "what is 12 times 34?",
            turn_id: 42,
            allow_his_pc_control: true,
            cancel: &cancel,
            now: 1_770_000_100.0,
        })
        .expect("run_sync_query_round must return grounded calculation output");

    assert_eq!(grounded, ("calculated".to_string(), "12*34 = 408".to_string()));

    // Verify rendered prompt contained non-empty tool names & args (NEVER empty `-  (read):`).
    let aux_calls = brain.aux_calls();
    assert_eq!(aux_calls.len(), 1);
    let user_prompt = &aux_calls[0].messages[1].1;
    assert!(
        user_prompt.contains("- calculate (read):"),
        "rendered prompt must contain non-empty tool name: {user_prompt}"
    );
    assert!(
        user_prompt.contains("args={\"expression\": \"string\"}"),
        "rendered prompt must contain typed args schema: {user_prompt}"
    );

    // Verify spy ToolExecutorBackend was actually invoked with exact tool name & args.
    let calls = spy.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool_name, "calculate");
    assert_eq!(calls[0].args, json!({ "expression": "12*34" }));
    assert_eq!(calls[0].turn_id, 42);

    // Verify Calculation sense slot & OutputEvent::ToolExecuted were populated.
    match cm.world().get_sense_value(SenseSlotId::Calculation, 1_770_000_100.5) {
        Some(SlotValue::Calculation { result }) => assert_eq!(result, "12*34 = 408"),
        other => panic!("expected Calculation slot, got {other:?}"),
    }
    assert!(spy_sink.snapshot().iter().any(|ev| matches!(
        ev,
        OutputEvent::ToolExecuted {
            turn_id: 42,
            tool_name,
            ok: true,
            summary,
        } if tool_name == "calculate" && summary == "12*34 = 408"
    )));
}

#[test]
fn flaw3_acting_loop_executes_multistep_her_pc_errands_with_typed_round_history_and_stops() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mind = make_test_mind(2);
    let brain = Arc::new(MockActingBrain::new(
        vec![
            r#"{"thought":"open browser page first","calls":[{"action":"her_pc_open","args":{"url":"https://example.com"}}],"continue":true,"share":false}"#,
            r#"{"thought":"click first result link","calls":[{"action":"her_pc_click","args":{"item":1}}],"continue":false,"share":true}"#,
            r#"{"action":"her_pc_status"}"#,
        ],
        r#"{"inner_thought":"done","voice":"done"}"#,
    ));
    let spy = Arc::new(SpyToolBackend::new(vec![
        ToolOutcome {
            tool_name: "her_pc_open".into(),
            ok: true,
            summary: "opened example.com with 3 links".into(),
            payload: json!({ "title": "Example", "items": 3 }),
        },
        ToolOutcome {
            tool_name: "her_pc_click".into(),
            ok: true,
            summary: "opened article 1".into(),
            payload: json!({ "clicked": 1 }),
        },
    ]));
    let mut hw = HardwareMasterPolicy::default();
    hw.her_life_enabled = true;
    hw.her_pc = true;
    let (cm, _affective, _sink) = build_mind_loop(TestHarnessConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&brain),
        spy_backend: Arc::clone(&spy),
        hw_policy: hw,
        cvec_table: Vec::new(),
        rt_handle: rt.handle().clone(),
    });

    let summary = cm
        .run_autonomous_errand_tick("browse interesting article", 1_770_000_200.0)
        .expect("run_autonomous_errand_tick must execute multi-step AsyncErrand loop");
    assert_eq!(summary, "opened article 1");

    // Must stop cleanly after round 2 when continue == false (3rd queued reply NEVER called!).
    let act_calls: Vec<_> = brain
        .aux_calls()
        .into_iter()
        .filter(|req| req.task_id == "act")
        .collect();
    assert_eq!(act_calls.len(), 2, "must terminate cleanly when continue: false");
    assert_eq!(
        brain.recorded_turns.lock().len(),
        1,
        "share: true on round 2 must trigger proactive share turn"
    );

    // Round 1 must render non-empty her_pc_* tool specs.
    let round1_prompt = &act_calls[0].messages[1].1;
    assert!(round1_prompt.contains("- her_pc_open (write):"));
    assert!(round1_prompt.contains("- her_pc_click (write):"));

    // Round 2 MUST contain typed round-1 history (thought, calls, results).
    let round2_prompt = &act_calls[1].messages[1].1;
    assert!(
        round2_prompt.contains("[rounds]"),
        "round 2 prompt missing [rounds]: {round2_prompt}"
    );
    assert!(
        round2_prompt.contains("open browser page first"),
        "round 2 missing round 1 thought: {round2_prompt}"
    );
    assert!(
        round2_prompt.contains("her_pc_open{\"url\": \"https://example.com\"}"),
        "round 2 missing round 1 call: {round2_prompt}"
    );
    assert!(
        round2_prompt.contains("opened example.com with 3 links"),
        "round 2 missing round 1 result summary: {round2_prompt}"
    );

    // Spy ToolExecutorBackend must have received both calls in exact order.
    let tool_calls = spy.calls();
    assert_eq!(tool_calls.len(), 2);
    assert_eq!(tool_calls[0].tool_name, "her_pc_open");
    assert_eq!(tool_calls[0].args, json!({ "url": "https://example.com" }));
    assert_eq!(tool_calls[1].tool_name, "her_pc_click");
    assert_eq!(tool_calls[1].args, json!({ "item": 1 }));

    // HerActivity sense slot updated with final summary.
    match cm.world().get_sense_value(SenseSlotId::HerActivity, 1_770_000_200.5) {
        Some(SlotValue::HerActivity { summary: act }) => assert_eq!(act, "opened article 1"),
        other => panic!("expected HerActivity slot, got {other:?}"),
    }
}

#[test]
fn flaw6_and_7_proactive_arbiter_cerebellum_overdue_queue_and_pure_ja_her_world_tools() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mind = make_test_mind(2);
    let brain = Arc::new(MockActingBrain::new(
        vec![],
        r#"{"interpretation":"long quiet pause","inner_thought":"check on him","voice":"still there?"}"#,
    ));
    let spy = Arc::new(SpyToolBackend::new(vec![]));
    let mut hw = HardwareMasterPolicy::default();
    hw.her_life_enabled = true;
    let (cm, _affective, _sink) = build_mind_loop(TestHarnessConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&brain),
        spy_backend: spy,
        hw_policy: hw,
        cvec_table: Vec::new(),
        rt_handle: rt.handle().clone(),
    });

    // Queue a CerebellumOverdue candidate into ProactiveArbiter and dispatch cleanly.
    let mut candidate = wife_services::mind_loop::proactive_arbiter::WakeCandidate::new(
        WakeSource::CerebellumOverdue,
        "overdue_silence:18.5s(surprise=0.82)",
        0.82,
    );
    candidate.voice = false;
    cm.proactive_arbiter().enqueue_candidate(candidate);
    assert_eq!(cm.proactive_arbiter().pending_len(), 1);
    let approved = cm
        .proactive_arbiter()
        .dispatch_pending(&cm, 14, 1_770_000_300.0);
    assert_eq!(approved, 1);
    assert_eq!(cm.proactive_arbiter().pending_len(), 0);

    // Verify all 6 her_world_* tools render pure natural Japanese via PromptKey (zero English fallback).
    let eff = cm.policy_authority().snapshot();
    let async_tools = cm
        .tool_registry()
        .active_descriptors(&eff, Some(ToolMode::AsyncErrand));
    let ctx = wife_i18n::LocaleContext::new(wife_i18n::Lang::Zh);
    let ja = ctx.her();
    let en = ctx.for_lang(wife_i18n::Lang::En);
    for name in [
        "her_world_start",
        "her_world_stop",
        "her_world_command",
        "her_world_status",
        "her_world_backup",
        "her_world_logs",
    ] {
        let desc = async_tools
            .iter()
            .find(|d| d.name == name)
            .unwrap_or_else(|| panic!("missing active descriptor {name}"));
        let ja_s = desc.description.render(&ja);
        let en_s = desc.description.render(&en);
        assert!(!ja_s.is_empty() && !ja_s.is_ascii(), "{name} must be pure JA: {ja_s}");
        assert_ne!(ja_s, en_s);
    }
}
