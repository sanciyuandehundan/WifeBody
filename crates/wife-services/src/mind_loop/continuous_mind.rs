//! Layer 3 (`mind_loop/continuous_mind`): Single-owner serialized Continuous Living-Mind loop.
//!
//! Full production orchestration:
//! - Owns the continuous `LivingStream` KV (`Arc<dyn BrainClient>`) & persisted `ContextEpochState`
//! - Uses full `CharacterCardV6View::from_character(&mind.character)` (all persona tags & memories intact)
//! - Derives dynamic `CapabilitySet::from_policy(&policy, &hw)` from `PreferencePolicy` + `LiveWorld` health
//! - Injects full `WifeMemory v2` recall (`recalled_memories` with timestamps & `felt_note`,
//!   `user_understanding`, `requirements_her_text`, `self_narrative`, `today_slices`, `open_threads`,
//!   `superseded_facts`, `time_anchor`, and localized `lived_attitudes`)
//! - Records `emitted_revisions` & `emitted_memory_ids` onto `ContextEpochState`, persists via
//!   `load_from_db`/`save_to_db`, and triggers real `episodic_bridge` compaction at soft/hard watermarks
//! - Computes real DB emotion `control_vectors` via `wife_mind::steering::vectors_with_cap`
//! - Zero-copy `Arc::clone(&f.rgb)` into `BrainImageRef`
//! - Full streaming `DecoderEvent::{InnerThought, Body, Reply, Voice, FollowBegin}` handling,
//!   bilingual Route-B async subtitle translation (`brain.subtitle_call`), and single-emitter UI flow
//! - Exact barge-in KV rollback (`VoiceOutPipeline::heard_and_unspoken` -> `commit_delivered_text`
//!   + `SlotId::InterruptedUnsaid`)
//! - Dedicated `run_proactive_turn` (`BeatMode::Proactive`/`Silent`, zero bogus empty `"user"` rows)
//! - Real post-turn `listening::apply`, `acting` tool loop, `reflection`, `profile`, offline CLS
//!   `consolidation` (calling brain with `consolidation_schema()`), `lived_attitudes`, and `bedtime_tick`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar as StdCondvar, Mutex as StdMutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Result};
use chrono::{FixedOffset, TimeZone, Timelike};
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Map, Value};
use tokio::sync::Semaphore;
use wife_core::bus::Bus;
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_i18n::{Lang, LocaleContext};
use wife_mind::acting::{self, ActRenderRequest};
use wife_mind::brain::{
    default_control, BrainClient, BrainImageRef, CloudScope, Mind, ReplySink, SamplingParams,
    Turn, TurnRequest, TurnRoute,
};
use wife_mind::capability::{CapabilitySet, RuntimeHardwareState, TurnInputPresence};
use wife_mind::consolidation::{
    apply_consolidation_output, apply_deterministic_maintenance, build_consolidation_plan,
    consolidation_schema, parse_consolidation_output, ConsolidationApplyRequest,
    ConsolidationReport,
};
use wife_mind::context_epoch::{
    ContextEpochState, ContextTier, HistoryTurn, HistoryTurnInput, StageArchiveInput,
};
use wife_mind::core_types::spec::MindSpec;
use wife_mind::daily_slices;
use wife_mind::life;
use wife_mind::listening::{self, ListenApplyRequest};
use wife_mind::lived_attitudes::{
    record_exposure, render_active_attitudes_for_locale, ExposureInput,
};
use wife_mind::memory::{
    MemoryQueryChannels, RecallRequest, SpeculativeHotRecallRequest, SpeculativeHotRecallResult,
};
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::protocol::{Control, DecoderEvent};
use wife_mind::reflection::{
    self, ApplyReflectionRequest, ProfileApplyRequest, ProfilePromptRequest,
};
use wife_mind::relationship::RelationshipState;
use wife_mind::slots::{
    InputKind as SlotInputKind, PostureKind, SleepPhaseKind, SleepVoiceMode, SlotId, SlotValue,
};
use wife_mind::snapshot::{
    assemble_5layer_messages, render_system_message, Assemble5LayerRequest, BeatMode, CharacterCardV6View,
    CurrentTurnInput, SystemPromptInput,
};
use wife_mind::steering::{self, ControlVectorEntry, CANONICAL_EMOTIONS_16};

use crate::engines::livekit_turn::LiveKitTurnOrt;
use crate::engines::rgb_frame::RgbFrame;
use crate::engines::traits::{CapabilityHealth, ServicesSpec};
use crate::mind_loop::continuous_bridge::{
    AtomicMindPhase, ContinuousEventDirective, ContinuousMindBridge, MindPhase,
};
use crate::mind_loop::continuous_runtime::{
    ContinuousRuntimeConfig, ContinuousTickerSlot, TickerLiveHandles,
};
use crate::mind_loop::continuous_ticker::{ContinuousTelemetrySnapshot, ContinuousTickerMode};
use crate::mind_loop::external_attention::{
    AttentionSelectRequest, AttentionSelection, ExternalAttention,
};
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::senses::mic_voice::DuplexVoiceSpec;
use crate::senses::spatiotemporal::SenseDomain;
use crate::outputs::tools::tool_dispatcher::{
    ToolContext, ToolDispatcher, ToolExecutorBackend, ToolInvocation,
};
use crate::outputs::voice::companionship_beds::{
    ClingingBreathContext, ClingingBreathPlayer, SleepAmbienceRunner,
};
use crate::outputs::voice::sleep_ambience_dsp::{
    BedtimePhase, BedtimeSignals, BedtimeStateMachine,
};
use crate::outputs::voice::spatial_presence::{BodyPlanInput, Presence};
use crate::outputs::voice::voice_out::{
    PlaybackSettlement, RemotePlaybackReceipt, TranslationCommit, VoiceOutPipeline,
};
use crate::outputs::{ExpressionEvent, OutputRegistry};
use crate::senses::world_state::{Activation, FrameSource, HerBodyStateInput, LiveWorld, SleepCompanionState};
use crate::mind_loop::inbox::Inbox;
use wife_infer::w4m::{DialogueVisual, TaskId};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Default host ability list derived strictly from `PreferencePolicy`.
pub fn default_abilities_for(policy: &PreferencePolicy) -> Vec<String> {
    let mut list = Vec::new();
    if policy.her_life_enabled {
        list.push(life::OWN_TIME_ABILITY.to_string());
    }
    list
}

/// Default canonical 16D steering control-vector table when a brain manifest does not override it.
pub fn default_control_vector_table() -> Vec<ControlVectorEntry> {
    CANONICAL_EMOTIONS_16
        .iter()
        .enumerate()
        .map(|(i, name)| ControlVectorEntry {
            emotion: (*name).to_string(),
            index: Some(i),
            per_unit: 1.5,
            max: 3.0,
        })
        .collect()
}

/// Input medium classification for an incoming user turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputKind {
    #[default]
    Text,
    Voice,
    Photo,
}

impl InputKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Voice => "voice",
            Self::Photo => "photo",
        }
    }

    pub fn to_slot_kind(self) -> SlotInputKind {
        match self {
            Self::Text => SlotInputKind::Text,
            Self::Voice => SlotInputKind::Voice,
            Self::Photo => SlotInputKind::Photo,
        }
    }
}

/// Typed options accompanying a user turn submission.
#[derive(Debug, Clone)]
pub struct UserInputOptions {
    pub route: TurnRoute,
    pub voice: bool,
    pub input_kind: InputKind,
    pub voice_timing: Option<crate::engines::timing::VoiceTiming>,
    pub about: Option<String>,
    pub alt_hint: String,
    pub prosody: String,
    pub attach_camera: bool,
    pub attach_screen: bool,
    pub extra_images: Vec<Arc<RgbFrame>>,
    pub double_beat: Option<bool>,
    pub recipient: Option<String>,
    pub msg_id: Option<String>,
    pub character_activation_epoch: Option<u64>,
    pub visual_requested: bool,
    pub seen: Vec<String>,
}

impl Default for UserInputOptions {
    fn default() -> Self {
        Self {
            route: TurnRoute::default(),
            voice: true,
            input_kind: InputKind::Text,
            voice_timing: None,
            about: None,
            alt_hint: String::new(),
            prosody: String::new(),
            attach_camera: false,
            attach_screen: false,
            extra_images: Vec::new(),
            double_beat: None,
            recipient: None,
            msg_id: None,
            character_activation_epoch: None,
            visual_requested: false,
            seen: Vec::new(),
        }
    }
}

impl UserInputOptions {
    pub fn from_packet(addon_id: &str, body: &Value) -> Self {
        let session = body
            .get("session")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let voice = body
            .get("voice")
            .and_then(Value::as_bool)
            .unwrap_or(addon_id != "wife-mobile");
        let kind_str = body
            .get("input_type")
            .and_then(Value::as_str)
            .unwrap_or("text");
        let input_kind = match kind_str {
            "voice" => InputKind::Voice,
            "photo" => InputKind::Photo,
            _ => InputKind::Text,
        };
        let about = body
            .get("about")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string);
        let double_beat = body.get("double_beat").and_then(Value::as_bool);
        Self {
            route: TurnRoute::new(addon_id, &session),
            voice,
            input_kind,
            about,
            double_beat,
            recipient: body.get("character").and_then(Value::as_str).map(str::to_owned),
            msg_id: body.get("msg_id").and_then(Value::as_str).map(str::to_owned),
            character_activation_epoch: body.get("character_activation_epoch").and_then(Value::as_u64),
            attach_camera: body.get("attach_camera").and_then(Value::as_bool).unwrap_or(false),
            attach_screen: body.get("attach_screen").and_then(Value::as_bool).unwrap_or(false),
            visual_requested: input_kind == InputKind::Photo
                || body.get("visual_requested").and_then(Value::as_bool).unwrap_or(false),
            seen: body.get("seen").and_then(Value::as_array).into_iter().flatten()
                .filter_map(Value::as_str).map(str::to_owned).collect(),
            ..Default::default()
        }
    }
}

/// Typed proactive / autonomous turn request (zero bogus empty `"user"` DB rows).
#[derive(Debug, Clone)]
pub struct ProactiveTurnRequest {
    pub beat_mode: BeatMode,
    pub trigger_note: String,
    pub reason: String,
    pub attach_camera: bool,
    pub attach_screen: bool,
    pub route: Option<TurnRoute>,
    pub voice: bool,
    pub pending_care: Option<daily_slices::PendingCareFollowup>,
    pub due_thread_id: Option<i64>,
    pub expected_owner: Option<Arc<Activation>>,
}

impl Default for ProactiveTurnRequest {
    fn default() -> Self {
        Self {
            beat_mode: BeatMode::Proactive,
            trigger_note: String::new(),
            reason: "proactive".into(),
            attach_camera: false,
            attach_screen: false,
            route: None,
            voice: true,
            pending_care: None,
            due_thread_id: None,
            expected_owner: None,
        }
    }
}

/// Terminal outcome of one conscious turn.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TurnOutcome {
    pub route: TurnRoute,
    pub turn_id: i64,
    pub kind: String,
    pub reason: String,
    pub reply: String,
    pub follow_beat: Option<String>,
    pub played: String,
    pub emotion: String,
    pub voice_allowed: bool,
    pub interrupted: bool,
    pub has_addon: bool,
    pub listen_result: Option<Value>,
    pub act_result: Option<Value>,
}

/// Typed input for `build_subtitle_request_with_locale` (<= 5 params; preserves exact v58 prompt & schema).
pub struct SubtitleRequestInput<'a> {
    pub locale_ctx: &'a LocaleContext,
    pub her_lang: Lang,
    pub his_lang: Lang,
    pub role_name: &'a str,
    pub role_address: &'a str,
    pub recent_ctx: &'a [String],
    pub voice_text: &'a str,
    pub cloud_scope: Option<CloudScope>,
}

/// Aligned blocking helper executing a mind-scoped brain call without stale-character leakage.
pub fn aligned_mind_call(
    brain: &dyn BrainClient,
    req: &TurnRequest,
    cancel: &AtomicBool,
) -> Result<String> {
    if cancel.load(Ordering::Acquire) {
        bail!("aligned_mind_call cancelled");
    }
    let mut aligned = req.clone();
    aligned.control_vectors.clear();
    let res = if brain.serves("speech") {
        aligned.adapter = "speech".to_string();
        brain.adapter_call(&aligned, cancel)
    } else {
        aligned.adapter = "base".to_string();
        brain.base_call(&aligned, cancel)
    };
    res.map_err(|e| anyhow!("brain call failed: {e}"))
}

/// Bounded asynchronous post-turn executor for `listen`, `act`, `reflect`, `profile`, `consolidation`, and `archive`.
#[derive(Clone)]
pub struct PostTurnExecutor {
    rt: tokio::runtime::Handle,
    permits: Arc<Semaphore>,
    sync_mode: Arc<AtomicBool>,
}

impl PostTurnExecutor {
    pub fn new(rt: tokio::runtime::Handle) -> Self {
        let cap = ServicesSpec::global()
            .mind_loop
            .post_turn_max_concurrency
            .max(1);
        Self {
            rt,
            permits: Arc::new(Semaphore::new(cap)),
            sync_mode: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn set_sync_mode(&self, sync_mode: bool) {
        self.sync_mode.store(sync_mode, Ordering::Release);
    }

    pub fn is_sync_mode(&self) -> bool {
        self.sync_mode.load(Ordering::Acquire)
    }

    pub fn submit<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        if self.sync_mode.load(Ordering::Acquire) {
            task();
            return;
        }
        let permits = Arc::clone(&self.permits);
        self.rt.spawn(async move {
            let Ok(_permit) = permits.acquire_owned().await else {
                return;
            };
            let _ = tokio::task::spawn_blocking(task).await;
        });
    }
}

/// Observable counters for Voice-Light speculative prefill reuse & atomic rollback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativePrefillMetrics {
    pub started: u64,
    pub reused: u64,
    pub rolled_back: u64,
    pub expired: u64,
    pub hot_recall_hits: u64,
}

/// Structured continuation context captured when a genuine barge-in interrupts her mid-utterance.
#[derive(Debug, Clone, PartialEq)]
pub struct InterruptedThoughtContext {
    pub turn_id: i64,
    pub spoken_prefix: String,
    pub unspoken_remainder: String,
    pub recorded_at: f64,
    pub remaining_turns: u8,
}

struct SpeculativeAssembled {
    assembled: AssembledTurnRequest,
    epoch_after: ContextEpochState,
}

enum SpeculativePrefillState {
    Pending,
    Ready(Box<SpeculativeAssembled>),
    Cancelled,
}

struct SpeculativePrefillHandle {
    utterance_id: Option<u64>,
    owner_epoch: u64,
    character_id: String,
    normalized_text: String,
    base_epoch_mutation_seq: u64,
    beat_mode: BeatMode,
    route: TurnRoute,
    created_at: f64,
    cancel: Arc<AtomicBool>,
    state: Arc<(StdMutex<SpeculativePrefillState>, StdCondvar)>,
}

impl SpeculativePrefillHandle {
    fn mark_cancelled(&self) {
        self.cancel.store(true, Ordering::Release);
        let (lock, cv) = &*self.state;
        if let Ok(mut guard) = lock.lock() {
            *guard = SpeculativePrefillState::Cancelled;
            cv.notify_all();
        }
    }
}

#[derive(Default)]
struct SpeculativeMetricsCounters {
    started: AtomicU64,
    reused: AtomicU64,
    rolled_back: AtomicU64,
    expired: AtomicU64,
    hot_recall_hits: AtomicU64,
}

impl SpeculativeMetricsCounters {
    fn snapshot(&self) -> SpeculativePrefillMetrics {
        SpeculativePrefillMetrics {
            started: self.started.load(Ordering::Acquire),
            reused: self.reused.load(Ordering::Acquire),
            rolled_back: self.rolled_back.load(Ordering::Acquire),
            expired: self.expired.load(Ordering::Acquire),
            hot_recall_hits: self.hot_recall_hits.load(Ordering::Acquire),
        }
    }
}

fn normalize_speculative_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

struct SpeculativeConsumeInput<'a> {
    owner: &'a Activation,
    text: &'a str,
    beat_mode: BeatMode,
    route: &'a TurnRoute,
    now: f64,
}

/// Single-owner serialized inner state for `ContinuousMind` (eliminating the legacy 25-lock god-struct).
struct MindLoopState {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    epoch: ContextEpochState,
    epoch_mutation_seq: u64,
    route: TurnRoute,
    pending_voice: Option<(String, UserInputOptions)>,
    interrupted_thought: Option<InterruptedThoughtContext>,
    bedtime: BedtimeStateMachine,
    presence: Presence,
    last_turn_at: f64,
    active_cancel: Option<Arc<AtomicBool>>,
    active_turn_id: Option<i64>,
    archiving: bool,
}

impl MindLoopState {
    fn new(mind: Arc<Mind>, n_ctx: usize, owner: Arc<Activation>) -> Self {
        let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let day_key = local_day_key_for(unix_now(), mind.tz);
        let tier = ContextTier::from_n_ctx(n_ctx);
        let epoch = ContextEpochState::load_from_db(&mind.db, tier, her_lang, day_key);
        Self {
            owner,
            mind,
            epoch,
            epoch_mutation_seq: 0,
            route: TurnRoute::default(),
            pending_voice: None,
            interrupted_thought: None,
            bedtime: BedtimeStateMachine::new(),
            presence: Presence::new(20261228),
            last_turn_at: 0.0,
            active_cancel: None,
            active_turn_id: None,
            archiving: false,
        }
    }
}

/// Configuration bundle for constructing `ContinuousMind` cleanly in Layer 4 (`bootstrap.rs`).
pub struct ContinuousMindConfig {
    pub mind: Arc<Mind>,
    pub brain: Arc<dyn BrainClient>,
    pub world: Arc<LiveWorld>,
    pub subconscious: Arc<SubconsciousAttention>,
    pub outputs: Arc<OutputRegistry>,
    pub voice_out: Arc<VoiceOutPipeline>,
    pub bus: Bus,
    pub tools: Arc<dyn ToolExecutorBackend>,
    pub tool_ctx: ToolContext,
    pub rt_handle: tokio::runtime::Handle,
}

struct AssembleTurnInput<'a> {
    turn: &'a Turn,
    beat_mode: BeatMode,
    trigger_note: Option<&'a str>,
    visual: &'a VisualInput,
    images: Vec<BrainImageRef>,
    read_only_speculative: bool,
}

struct AssembledTurnRequest {
    req: TurnRequest,
    her_lang: Lang,
    his_lang: Lang,
    body_limits: wife_mind::protocol::BodyLimits,
    emitted_revisions: Vec<(SlotId, u64)>,
    emitted_memory_ids: Vec<i64>,
    surfaced_spatiotemporal: Vec<(SenseDomain, String)>,
    current_user_content: String,
    approx_total_tokens: usize,
}

struct BodyDirectiveInput<'a> {
    mind: &'a Arc<Mind>,
    turn: &'a Turn,
    body: &'a Map<String, Value>,
    body_limits: wife_mind::protocol::BodyLimits,
    first_body: bool,
}

struct PreparedTurn {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    req: TurnRequest,
    turn: Turn,
    control: Control,
    beat_mode: BeatMode,
    her_lang: Lang,
    his_lang: Lang,
    body_limits: wife_mind::protocol::BodyLimits,
    user_event_id: Option<i64>,
    current_user_content: String,
    emitted_revisions: Vec<(SlotId, u64)>,
    emitted_memory_ids: Vec<i64>,
    surfaced_spatiotemporal: Vec<(SenseDomain, String)>,
    pending_care: Option<daily_slices::PendingCareFollowup>,
    due_thread_id: Option<i64>,
    approx_total_tokens: usize,
    is_proactive: bool,
}

enum PrepareUserResult {
    Replayed(TurnOutcome),
    Ready(PreparedTurn),
}

struct ActiveTurnGuard<'a> {
    state: &'a Mutex<MindLoopState>,
    turn_id: i64,
}

impl ActiveTurnGuard<'_> {
    fn clear(self) {
        drop(self);
    }
}

impl Drop for ActiveTurnGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        if st.active_turn_id == Some(self.turn_id) {
            st.active_cancel = None;
            st.active_turn_id = None;
        }
    }
}

struct InterruptedTurnInput<'a> {
    owner: &'a Arc<Activation>,
    mind: &'a Arc<Mind>,
    brain: &'a Arc<dyn BrainClient>,
    turn: &'a Turn,
    sink_started: bool,
    planned_spoken: &'a str,
    is_proactive: bool,
}

struct TurnSnapshot {
    mind: Arc<Mind>,
    owner_epoch: u64,
    epoch: ContextEpochState,
    base_epoch_mutation_seq: u64,
    route: TurnRoute,
}

#[derive(Default)]
struct VisualInput {
    photos: Vec<Arc<RgbFrame>>,
    camera: bool,
    screen: bool,
    requested: bool,
    seen: Vec<String>,
}

impl VisualInput {
    fn images(&self, world: &LiveWorld, now: f64) -> Vec<BrainImageRef> {
        let mut frames = self.photos.clone();
        if frames.is_empty() {
            for (enabled, source) in [(self.camera, FrameSource::Camera), (self.screen, FrameSource::Screen)] {
                if enabled {
                    if let Some(frame) = world.live_frame(source, now) {
                        frames.push(frame);
                    }
                }
            }
        }
        frames.iter().map(|f| BrainImageRef::from_rgb(f.width, f.height, f.rgb.clone())).collect()
    }

    fn route(&self, language: Lang, images: &[BrainImageRef]) -> String {
        TaskId::dialogue(language.code(), DialogueVisual {
            requested: self.requested || !self.photos.is_empty(),
            seen: !images.is_empty(),
        }).0
    }
}

struct BilingualSubtitleJob<'a> {
    owner: &'a Arc<Activation>,
    mind: &'a Arc<Mind>,
    brain: &'a Arc<dyn BrainClient>,
    turn: &'a Turn,
    her_lang: Lang,
    his_lang: Lang,
    voice_text: &'a str,
    voiced: bool,
}

struct ActingLoopInput<'a> {
    mind: &'a Arc<Mind>,
    brain: &'a Arc<dyn BrainClient>,
    tools: &'a Arc<dyn ToolExecutorBackend>,
    tool_ctx: &'a ToolContext,
    outputs: &'a Arc<OutputRegistry>,
    her: &'a wife_i18n::HerLocale<'a>,
    policy: &'a PreferencePolicy,
    turn_id: i64,
    user_text: &'a str,
    action_need: &'a str,
    now: f64,
    cancel: &'a AtomicBool,
}

struct ConsolidationRunInput<'a> {
    mind: &'a Arc<Mind>,
    brain: &'a Arc<dyn BrainClient>,
    tz: FixedOffset,
    now: f64,
    force: bool,
    cancel: &'a AtomicBool,
}

struct PostTurnPayload {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    turn_id: i64,
    user_event_id: Option<i64>,
    user_text: String,
    her_reply: String,
    now: f64,
}

struct DeliveryCommitState {
    committed_epoch: bool,
    consumed_cooldowns: bool,
    scheduled_post_turn: bool,
    rolled_back_zero_heard: bool,
    committed_len: usize,
}

struct PendingDeliveryCommit {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    brain: Arc<dyn BrainClient>,
    state: Arc<Mutex<MindLoopState>>,
    world: Arc<LiveWorld>,
    external_attention: Arc<ExternalAttention>,
    livekit_turn: Option<Arc<LiveKitTurnOrt>>,
    epoch_counter: Arc<AtomicU64>,
    post_turn: PostTurnExecutor,
    tools: Arc<dyn ToolExecutorBackend>,
    tool_ctx: ToolContext,
    outputs: Arc<OutputRegistry>,
    his_lang: Lang,
    turn_id: i64,
    user_event_id: Option<i64>,
    user_text: String,
    full_spoken: String,
    raw_stream: String,
    current_user_content: String,
    emitted_revisions: Vec<(SlotId, u64)>,
    emitted_memory_ids: Vec<i64>,
    surfaced_spatiotemporal: Vec<(SenseDomain, String)>,
    pending_care: Option<daily_slices::PendingCareFollowup>,
    due_thread_id: Option<i64>,
    approx_total_tokens: usize,
    is_proactive: bool,
    first_event_id: Option<i64>,
    now: f64,
    progress: Mutex<DeliveryCommitState>,
}

struct EpochCompactionJob<'a> {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    brain: Arc<dyn BrainClient>,
    state_arc: Arc<Mutex<MindLoopState>>,
    epoch_counter: Arc<AtomicU64>,
    post_turn: &'a PostTurnExecutor,
    his_lang: Lang,
    now: f64,
}

struct PostTurnJob<'a> {
    post_turn: &'a PostTurnExecutor,
    brain: Arc<dyn BrainClient>,
    tools: Arc<dyn ToolExecutorBackend>,
    tool_ctx: ToolContext,
    outputs: Arc<OutputRegistry>,
    world: Arc<LiveWorld>,
    his_lang: Lang,
    payload: PostTurnPayload,
}

impl PendingDeliveryCommit {
    fn apply(&self, settlement: PlaybackSettlement) {
        let Ok(_commit_permit) = self.owner.commit() else {
            return;
        };
        let confirmed = settlement.confirmed_text.trim();
        let full_delivery = matches!(settlement.status, "full" | "text");
        if confirmed.is_empty() {
            // When async TTS is cancelled/interrupted before clause 1 completes (`confirmed == ""`),
            // roll back GPU KV exactly once idempotently and record the unspoken remainder without
            // committing unspoken output into epoch history.
            if !full_delivery {
                let should_rollback = {
                    let mut p = self.progress.lock();
                    if p.rolled_back_zero_heard || p.committed_epoch || p.committed_len > 0 {
                        false
                    } else {
                        p.rolled_back_zero_heard = true;
                        true
                    }
                };
                if should_rollback {
                    self.brain.commit_delivered_text(&self.full_spoken, "");
                    let unspoken = self.full_spoken.trim().to_string();
                    if !unspoken.is_empty() {
                        self.world.record_interrupted_unsaid(unspoken.clone(), self.now);
                        let mut st = self.state.lock();
                        if Arc::ptr_eq(&st.owner, &self.owner) {
                            st.interrupted_thought = Some(InterruptedThoughtContext {
                                turn_id: self.turn_id,
                                spoken_prefix: String::new(),
                                unspoken_remainder: unspoken,
                                recorded_at: self.now,
                                remaining_turns: DuplexVoiceSpec::global().interrupted_thought_ttl_turns,
                            });
                        }
                    }
                }
            }
            return;
        }
        let (should_commit_epoch, should_consume_cooldowns, should_schedule_post_turn, is_partial_now) = {
            let mut p = self.progress.lock();
            if confirmed.len() < p.committed_len {
                return;
            }
            if confirmed.len() > p.committed_len {
                p.committed_len = confirmed.len();
            }
            let commit_epoch = !p.committed_epoch;
            if commit_epoch {
                p.committed_epoch = true;
            }
            let consume_cooldowns = full_delivery && !p.consumed_cooldowns;
            if consume_cooldowns {
                p.consumed_cooldowns = true;
            }
            let schedule_post = !self.is_proactive && !p.scheduled_post_turn;
            if schedule_post {
                p.scheduled_post_turn = true;
            }
            (commit_epoch, consume_cooldowns, schedule_post, !full_delivery)
        };

        if let Some(ref lk) = self.livekit_turn {
            lk.set_last_assistant_utterance(Some(confirmed));
        }

        if is_partial_now {
            self.brain.commit_delivered_text(&self.full_spoken, confirmed);
            let unspoken = self
                .full_spoken
                .strip_prefix(confirmed)
                .unwrap_or("")
                .trim()
                .to_string();
            if !unspoken.is_empty() {
                self.world.record_interrupted_unsaid(unspoken.clone(), self.now);
                let mut st = self.state.lock();
                if Arc::ptr_eq(&st.owner, &self.owner) {
                    st.interrupted_thought = Some(InterruptedThoughtContext {
                        turn_id: 0,
                        spoken_prefix: confirmed.to_string(),
                        unspoken_remainder: unspoken,
                        recorded_at: self.now,
                        remaining_turns: DuplexVoiceSpec::global().interrupted_thought_ttl_turns,
                    });
                }
            }
        }

        if should_consume_cooldowns {
            // If an interrupted thought just completed its final (2nd) TTL turn, clear the slot
            // immediately instead of letting SlotId::InterruptedUnsaid linger for 90s.
            let expired_thought = {
                let mut st = self.state.lock();
                if Arc::ptr_eq(&st.owner, &self.owner)
                    && st
                        .interrupted_thought
                        .as_ref()
                        .is_some_and(|t| t.remaining_turns == 0)
                {
                    st.interrupted_thought = None;
                    true
                } else {
                    false
                }
            };
            if expired_thought {
                self.world.clear_slot(SlotId::InterruptedUnsaid);
            }
            for (domain, key) in &self.surfaced_spatiotemporal {
                self.world.spatiotemporal().mark_delivered(*domain, key, self.now);
            }
            if self.is_proactive {
                self.external_attention.record_proactive_wake(self.now);
            }
            if let Some(ref care) = self.pending_care {
                let tz_offset = self.mind.tz.local_minus_utc();
                daily_slices::mark_care_followed_up(&self.mind.db, care, self.now, tz_offset);
            }
            if let Some(tid) = self.due_thread_id {
                self.mind.threads.mark_asked(&[tid], Some(self.now));
            }
        }

        if should_commit_epoch {
            let assistant_wire = if full_delivery {
                self.raw_stream.clone()
            } else {
                serde_json::json!({ "voice": confirmed, "interrupted": true }).to_string()
            };
            let need_archive_prep = {
                let mut st = self.state.lock();
                if !Arc::ptr_eq(&st.owner, &self.owner) {
                    false
                } else {
                    for &(slot_id, rev) in &self.emitted_revisions {
                        st.epoch.record_emitted_rev(slot_id, rev);
                    }
                    st.epoch.mark_memories_injected(&self.emitted_memory_ids);
                    let is_epoch_head = st.epoch.turns.is_empty();
                    st.epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
                        event_id: self.first_event_id,
                        ts: self.now,
                        user_msg_content: self.current_user_content.clone(),
                        assistant_raw_json: assistant_wire,
                        memory_ids: self.emitted_memory_ids.clone(),
                        approx_tokens: (self.user_text.len() + self.raw_stream.len()) / 4 + 16,
                        is_topic_boundary: false,
                        is_epoch_head,
                    }));
                    if st
                        .epoch
                        .try_commit_pending_to_db(&self.mind.db, false, self.approx_total_tokens)
                        .is_some()
                    {
                        self.epoch_counter
                            .store(st.epoch.epoch_id.max(1), Ordering::Release);
                    }
                    st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
                    st.epoch.save_to_db(&self.mind.db);
                    let prep =
                        !st.archiving && st.epoch.should_prepare_archive(self.approx_total_tokens);
                    if prep {
                        st.archiving = true;
                    }
                    prep
                }
            };
            if need_archive_prep {
                schedule_epoch_compaction_with(EpochCompactionJob {
                    owner: Arc::clone(&self.owner),
                    mind: Arc::clone(&self.mind),
                    brain: Arc::clone(&self.brain),
                    state_arc: Arc::clone(&self.state),
                    epoch_counter: Arc::clone(&self.epoch_counter),
                    post_turn: &self.post_turn,
                    his_lang: self.his_lang,
                    now: self.now,
                });
            }
        }

        if should_schedule_post_turn {
            submit_post_turn_job(PostTurnJob {
                post_turn: &self.post_turn,
                brain: Arc::clone(&self.brain),
                tools: Arc::clone(&self.tools),
                tool_ctx: self.tool_ctx.clone(),
                outputs: Arc::clone(&self.outputs),
                world: Arc::clone(&self.world),
                his_lang: self.his_lang,
                payload: PostTurnPayload {
                    owner: Arc::clone(&self.owner),
                    mind: Arc::clone(&self.mind),
                    turn_id: self.turn_id,
                    user_event_id: self.user_event_id,
                    user_text: self.user_text.clone(),
                    her_reply: confirmed.to_string(),
                    now: self.now,
                },
            });
        }
    }
}

struct SpeechBackground {
    card: CharacterCardV6View,
    stage: u8,
    user_understanding: Vec<String>,
    requirements_her_text: Vec<String>,
    self_narrative: Vec<String>,
    lived_attitudes: Vec<String>,
}

impl SpeechBackground {
    fn read(mind: &Mind, policy: &PreferencePolicy, her: &wife_i18n::HerLocale<'_>) -> Self {
        let stage = RelationshipState::load(&mind.db)
            .effective_stage(policy.relationship_stage_override);

        // Full persona card (all personality/speech/fillers/catchphrases/expressions/self_memories/summary/scenario!).
        let card = CharacterCardV6View::from_character(&mind.character);

        // L3 background layers from WifeMemory v2.
        let user_understanding: Vec<String> = mind
            .db
            .list_user_understanding(Some(&["confirmed", "tentative"]))
            .into_iter()
            .take(16)
            .map(|row| {
                if row.facet.trim().is_empty() {
                    row.content
                } else {
                    format!("[{}] {}", row.facet, row.content)
                }
            })
            .collect();
        let requirements_her_text: Vec<String> = mind
            .db
            .active_preferences()
            .into_iter()
            .take(16)
            .map(|p| p.content)
            .collect();
        let self_narrative = load_self_narrative(&mind.db, 8);
        let lived_attitudes = render_active_attitudes_for_locale(
            &mind.db,
            her,
            ServicesSpec::global().mind_loop.post_turn_queue_cap.min(6),
        );
        Self { card, stage, user_understanding, requirements_her_text, self_narrative, lived_attitudes }
    }
}

/// Single-owner Continuous Living-Mind orchestrator.
pub struct ContinuousMind {
    /// Serialized conscious turn mutex (single owner of KV stream & epoch state).
    turn_lock: Mutex<()>,
    switch_lock: Mutex<()>,
    inbox: Inbox,
    /// Serializes automatic Schema v6 card compilation against foreground turns & background compiles.
    card_compile_lock: Mutex<()>,
    state: Arc<Mutex<MindLoopState>>,
    brain: RwLock<Arc<dyn BrainClient>>,
    world: Arc<LiveWorld>,
    subconscious: Arc<SubconsciousAttention>,
    external_attention: Arc<ExternalAttention>,
    outputs: Arc<OutputRegistry>,
    voice_out: Arc<VoiceOutPipeline>,
    bus: Bus,
    tools: RwLock<Arc<dyn ToolExecutorBackend>>,
    tool_ctx: RwLock<ToolContext>,
    post_turn: PostTurnExecutor,
    preparing_voice: AtomicBool,
    speculative_prefill: Mutex<Option<Arc<SpeculativePrefillHandle>>>,
    speculative_metrics: SpeculativeMetricsCounters,
    epoch_counter: Arc<AtomicU64>,
    busy: Arc<AtomicBool>,
    mind_phase: Arc<AtomicMindPhase>,
    continuous_bridge: Arc<ContinuousMindBridge>,
    continuous_ticker: ContinuousTickerSlot,
    cvec_table: RwLock<Vec<ControlVectorEntry>>,
    total_l1_cap: RwLock<Option<f64>>,
    sleep_runner: RwLock<Option<Arc<SleepAmbienceRunner>>>,
    clinging_breath: RwLock<Option<Arc<ClingingBreathPlayer>>>,
    livekit_turn: RwLock<Option<Arc<LiveKitTurnOrt>>>,
    his_lang: RwLock<Lang>,
}

/// Public alias preserving ergonomic external naming (`wife_services::conversation::ConversationCoordinator`).
pub type ConversationCoordinator = ContinuousMind;

impl ContinuousMind {
    pub fn new(cfg: ContinuousMindConfig) -> Self {
        let n_ctx = cfg.brain.slot_context().unwrap_or(131_072);
        let owner = cfg.world.activate(&cfg.mind.character.id);
        let state = MindLoopState::new(cfg.mind, n_ctx, owner);
        let init_epoch = state.epoch.epoch_id.max(1);
        let external_attention = Arc::new(ExternalAttention::new(
            Arc::clone(&cfg.world),
            cfg.subconscious.embedder(),
            cfg.subconscious.intuition(),
        ));
        Self {
            turn_lock: Mutex::new(()),
            switch_lock: Mutex::new(()),
            inbox: Inbox::default(),
            card_compile_lock: Mutex::new(()),
            state: Arc::new(Mutex::new(state)),
            brain: RwLock::new(cfg.brain),
            world: cfg.world,
            subconscious: cfg.subconscious,
            external_attention,
            outputs: cfg.outputs,
            voice_out: cfg.voice_out,
            bus: cfg.bus,
            tools: RwLock::new(cfg.tools),
            tool_ctx: RwLock::new(cfg.tool_ctx),
            post_turn: PostTurnExecutor::new(cfg.rt_handle),
            preparing_voice: AtomicBool::new(false),
            speculative_prefill: Mutex::new(None),
            speculative_metrics: SpeculativeMetricsCounters::default(),
            epoch_counter: Arc::new(AtomicU64::new(init_epoch)),
            busy: Arc::new(AtomicBool::new(false)),
            mind_phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
            continuous_bridge: Arc::new(ContinuousMindBridge::new_default(init_epoch)),
            continuous_ticker: ContinuousTickerSlot::new(),
            cvec_table: RwLock::new(default_control_vector_table()),
            total_l1_cap: RwLock::new(Some(steering::default_total_l1_cap())),
            sleep_runner: RwLock::new(None),
            clinging_breath: RwLock::new(None),
            livekit_turn: RwLock::new(None),
            his_lang: RwLock::new(wife_i18n::global().his().lang()),
        }
    }

    pub fn set_his_lang(&self, lang: Lang) {
        *self.his_lang.write() = lang;
    }

    pub fn his_lang(&self) -> Lang {
        *self.his_lang.read()
    }

    /// Minimal constructor used by standalone CLI / unit tests (`wife-app` tests, etc.).
    pub fn with_client(
        mind: Arc<Mind>,
        brain: Arc<dyn BrainClient>,
        voice_out: Arc<VoiceOutPipeline>,
        bus: Bus,
        rt_handle: tokio::runtime::Handle,
    ) -> Self {
        let world = Arc::new(LiveWorld::new());
        let subconscious = Arc::new(SubconsciousAttention::new(
            Arc::clone(&world),
            Arc::clone(&brain),
            None,
            None,
        ));
        let outputs = Arc::new(OutputRegistry::new(Arc::clone(&world)));
        let tool_ctx = ToolContext::default();
        let tools = Arc::new(ToolDispatcher::new(tool_ctx.clone()));
        Self::new(ContinuousMindConfig {
            mind,
            brain,
            world,
            subconscious,
            outputs,
            voice_out,
            bus,
            tools,
            tool_ctx,
            rt_handle,
        })
    }

    pub fn set_control_vectors(&self, table: Vec<ControlVectorEntry>, total_l1_cap: Option<f64>) {
        if !table.is_empty() {
            *self.cvec_table.write() = table;
        }
        *self.total_l1_cap.write() = total_l1_cap.or_else(|| Some(steering::default_total_l1_cap()));
    }

    pub fn attach_sleep_runner(&self, runner: Arc<SleepAmbienceRunner>) {
        *self.sleep_runner.write() = Some(runner);
    }

    pub fn attach_clinging_breath(&self, player: Arc<ClingingBreathPlayer>) {
        *self.clinging_breath.write() = Some(player);
    }

    /// Attach `LiveKitTurnOrt` so her delivered utterances continuously condition end-of-turn
    /// semantic prediction (LiveKit Turn v1.1 assistant-to-user context).
    pub fn attach_livekit_turn(&self, lk: Arc<LiveKitTurnOrt>) {
        *self.livekit_turn.write() = Some(lk);
    }

    pub fn busy_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.busy)
    }

    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// Lock-free explicit consciousness phase that closes the async TTS "false-idle" gap.
    pub fn mind_phase(&self) -> MindPhase {
        let phase = self.mind_phase.load();
        if phase == MindPhase::Idle && self.voice_out.is_speaking() {
            MindPhase::Speaking
        } else {
            phase
        }
    }

    pub fn continuous_bridge(&self) -> &Arc<ContinuousMindBridge> {
        &self.continuous_bridge
    }

    fn ticker_live_handles(&self) -> TickerLiveHandles {
        TickerLiveHandles {
            world: Arc::clone(self.world.spatiotemporal()),
            brain: self.brain(),
            phase: Arc::clone(&self.mind_phase),
            bus: self.bus.clone(),
            initial_speaking: self.voice_out.is_speaking(),
            initial_epoch: self.activation().character_activation_epoch.max(1),
        }
    }

    pub fn start_continuous_ticker_for_home(
        &self,
        home: &AppHome,
        wife_cfg: &WifeConfig,
    ) -> Result<bool> {
        self.continuous_ticker
            .start_for_home(home, wife_cfg, self.ticker_live_handles())
    }

    pub fn reconfigure_continuous_ticker_for_home(
        &self,
        home: &AppHome,
        wife_cfg: &WifeConfig,
    ) -> Result<bool> {
        self.continuous_ticker
            .reconfigure_for_home(home, wife_cfg, self.ticker_live_handles())
    }

    pub fn start_continuous_ticker_with_config(
        &self,
        runtime_cfg: ContinuousRuntimeConfig,
    ) -> Result<bool> {
        self.continuous_ticker
            .start_with_config(runtime_cfg, self.ticker_live_handles())
    }

    pub fn stop_continuous_ticker(&self) {
        self.continuous_ticker.stop();
    }

    /// Permanently close the continuous ticker slot during runtime teardown so no concurrent
    /// callback can resurrect threads or bus subscriptions.
    pub fn close_continuous_ticker(&self) {
        self.continuous_ticker.close();
    }

    pub fn is_continuous_ticker_closed(&self) -> bool {
        self.continuous_ticker.is_closed()
    }

    pub fn flush_continuous_timeline(&self, timeout: Duration) -> bool {
        self.continuous_ticker.flush(timeout)
    }

    pub fn is_continuous_ticker_running(&self) -> bool {
        self.continuous_ticker.is_running()
    }

    pub fn has_continuous_timeline_recorder(&self) -> bool {
        self.continuous_ticker.has_recorder()
    }

    pub fn continuous_ticker_mode(&self) -> Option<ContinuousTickerMode> {
        self.continuous_ticker.mode()
    }

    pub fn continuous_ticker_telemetry(&self) -> Option<ContinuousTelemetrySnapshot> {
        self.continuous_ticker.telemetry()
    }

    /// Apply a P4 continuous expression directive (`Slow / Pause / Revise / Stop / Replan`)
    /// during active generation, beat gap, or async TTS playback without leaking `backchannel_duck`
    /// and while preserving exact `commit_delivered_text` rollback semantics.
    pub fn apply_continuous_directive(
        &self,
        directive: ContinuousEventDirective,
        reason: &str,
    ) -> bool {
        if directive.should_slow_tts {
            if let Some(tid) = self.state.lock().active_turn_id {
                self.voice_out.update_tts_options(tid, |opts| {
                    if let Some(serde_json::Value::Object(ref mut m)) = opts.motion {
                        m.insert("pace".into(), json!("slow"));
                    }
                });
            }
        }
        if directive.should_interrupt_audio {
            // Never store `MindPhase::Replanning` unguarded across async boundaries;
            // `run_proactive_turn` scopes `MindPhaseGuard` over the entire replan lifecycle.
            let _ = self.interrupt_active_turn(None);
            tracing::debug!(
                action = directive.action.as_str(),
                privacy_guarded = directive.privacy_guarded,
                reason,
                "applied continuous mid-utterance interrupt directive"
            );
        }
        directive.should_replan
    }

    pub fn last_turn_at(&self) -> f64 {
        self.state.lock().last_turn_at
    }

    pub fn world(&self) -> &Arc<LiveWorld> {
        &self.world
    }

    pub fn subconscious(&self) -> &Arc<SubconsciousAttention> {
        &self.subconscious
    }

    pub fn external_attention(&self) -> &Arc<ExternalAttention> {
        &self.external_attention
    }

    /// Local hour (`0..=23`) in the active character's timezone at Unix timestamp `now`.
    pub fn local_hour_at(&self, now: f64) -> u8 {
        let tz = self.active_mind().tz;
        local_hour_for(now, tz)
    }

    /// Derives the live `CapabilitySet` from `policy` and current `LiveWorld` hardware/slot state.
    pub fn derive_live_capabilities(&self, policy: &PreferencePolicy, now: f64) -> CapabilitySet {
        let active = self.active_mind();
        let inputs = TurnInputPresence {
            photo_now: false,
            screen_now: self.world.live_frame(FrameSource::Screen, now).is_some(),
        };
        self.derive_capability_set(&active, policy, inputs, now, false)
    }

    /// Evaluates cross-modal external attention for proactive ticks without mutating epoch state.
    pub fn evaluate_proactive_attention(&self, now: f64) -> AttentionSelection {
        let active = self.active_mind();
        let policy = PreferencePolicy::from_db(&active.db);
        let local_hour = local_hour_for(now, active.tz);
        let her_lang = wife_core::character::parse_her_lang(&active.character.primary_language);
        let his_lang = *self.his_lang.read();
        let locale_ctx = LocaleContext::new(her_lang, his_lang);
        let her = locale_ctx.for_lang(her_lang);
        let slots = self.world.snapshot_slots();
        let sub_snap = self.subconscious.snapshot();
        self.external_attention.select(&AttentionSelectRequest {
            her: &her,
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub_snap,
            policy: Some(&policy),
            local_hour,
            db: Some(&active.db),
            now,
        })
    }

    pub fn outputs(&self) -> &Arc<OutputRegistry> {
        &self.outputs
    }

    pub fn voice_out(&self) -> &Arc<VoiceOutPipeline> {
        &self.voice_out
    }

    pub fn bus(&self) -> &Bus {
        &self.bus
    }

    pub fn brain(&self) -> Arc<dyn BrainClient> {
        Arc::clone(&self.brain.read())
    }

    pub fn set_brain(&self, brain: Arc<dyn BrainClient>) {
        self.subconscious.set_brain(Arc::clone(&brain));
        *self.brain.write() = brain;
    }

    pub fn active_mind(&self) -> Arc<Mind> {
        Arc::clone(&self.state.lock().mind)
    }

    pub fn context_tier(&self) -> ContextTier {
        self.state.lock().epoch.tier
    }

    pub fn epoch_mutation_seq(&self) -> u64 {
        self.state.lock().epoch_mutation_seq
    }

    pub fn speculative_prefill_metrics(&self) -> SpeculativePrefillMetrics {
        self.speculative_metrics.snapshot()
    }

    /// Inspect currently preserved interrupted-thought continuation context (if any).
    pub fn pending_interrupted_thought(&self) -> Option<InterruptedThoughtContext> {
        self.state.lock().interrupted_thought.clone()
    }

    /// Update `ContextEpochState::tier` cleanly on VRAM mode switches (`VramModeWatcher::on_tier_changed`).
    pub fn set_context_tier(&self, low_vram: bool) {
        self.cancel_speculative_prefill(None);
        let mut st = self.state.lock();
        let next = if low_vram {
            ContextTier::Game32K
        } else {
            ContextTier::Daily131K
        };
        if st.epoch.tier != next {
            st.epoch.tier = next;
            st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
            st.epoch.save_to_db(&st.mind.db);
        }
    }

    /// Snapshot live posture/proximity state for `ClingingBreathPlayer`.
    pub fn clinging_breath_context(&self) -> ClingingBreathContext {
        let st = self.state.lock();
        let policy = PreferencePolicy::from_db(&st.mind.db);
        let (closeness, _) = st.mind.emotions.spatial_proximity(Some(unix_now()));
        let voice_dir = {
            let v = self.voice_out.voice_dir();
            if v.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(v))
            }
        };
        ClingingBreathContext {
            pose: st.presence.pose.clone(),
            side: st.presence.side.clone(),
            spot: st.presence.spot.clone(),
            hand: st.presence.hand.clone(),
            hand_action: st.presence.hand_action.clone(),
            oral: "none".into(),
            contact: st.presence.contact.clone(),
            voice_dir,
            closeness,
            speaking: self.voice_out.is_speaking(),
            enabled: policy.voice_reply_enabled,
            action_enabled: policy.voice_reply_enabled,
            doll_carrier: policy.doll_carrier,
            route: st.route.clone(),
        }
    }

    pub fn activation(&self) -> Arc<Activation> {
        self.state.lock().owner.clone()
    }

    pub fn active_snapshot(&self) -> (Arc<Activation>, Arc<Mind>) {
        let st = self.state.lock();
        (st.owner.clone(), st.mind.clone())
    }

    pub fn set_mind(&self, new_mind: Arc<Mind>) {
        self.replace_mind(new_mind, || {});
    }

    pub(crate) fn replace_mind(&self, new_mind: Arc<Mind>, switch_outputs: impl FnOnce()) {
        let _switch = self.switch_lock.lock();
        self.activation().retire();
        self.interrupt_active_turn(None);
        self.world.clear_slot(SlotId::InterruptedUnsaid);
        if let Some(ref lk) = *self.livekit_turn.read() {
            lk.set_last_assistant_utterance(None);
        }
        self.external_attention.reset_proactive_cooldown();
        self.subconscious.reset();
        self.mind_phase.store(MindPhase::Idle);
        switch_outputs();
        let tier = self.context_tier();
        let n_ctx = match tier {
            ContextTier::Game32K => wife_infer::vram_guard::GAME_SLOT_CTX,
            ContextTier::Daily131K => wife_infer::vram_guard::DAILY_SLOT_CTX,
        };
        let owner = self.world.activate(&new_mind.character.id);
        let next_epoch = owner.character_activation_epoch;
        self.continuous_bridge.reset_for_epoch(next_epoch);
        self.continuous_ticker.reset_for_epoch(next_epoch);
        let next = MindLoopState::new(new_mind, n_ctx, owner);
        let prev_mind = {
            let mut st = self.state.lock();
            let prev = Arc::clone(&st.mind);
            *st = next;
            prev
        };
        prev_mind.memory.invalidate_hot_index(next_epoch);
        self.epoch_counter.fetch_add(1, Ordering::AcqRel);
    }

    fn reload_active_character_from_disk(&self) -> Result<bool> {
        let cur = self.active_mind();
        let Some(char_dir) = cur.character.profile_path.parent() else {
            return Ok(false);
        };
        if !cur.character.profile_path.is_file() {
            return Ok(false);
        }
        let profile = crate::mind_loop::characters::load_profile(char_dir)?;
        let rp = profile.get("runtime_persona");
        let name = rp
            .and_then(|r| r.get("character_name"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cur.character.name.clone());
        let address = rp
            .and_then(|r| r.get("husband_address"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| cur.character.address.clone());
        let initial_address = rp
            .and_then(|r| r.get("initial_address"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| address.clone());
        let intimate_address = rp
            .and_then(|r| r.get("intimate_address"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| address.clone());

        let mut updated_char = cur.character.clone();
        updated_char.name = name;
        updated_char.address = address;
        updated_char.initial_address = initial_address;
        updated_char.intimate_address = intimate_address;
        updated_char.primary_language = "ja".to_string();
        updated_char.profile = profile;

        let leanings = wife_mind::emotions::leaning(&updated_char.profile["runtime_persona"]);
        let emotions = Arc::new(wife_mind::emotions::Emotions::new(
            Arc::clone(&cur.db),
            Arc::new(|| false),
            Arc::new(move || leanings.clone()),
        ));
        let updated_mind = Arc::new(Mind {
            character: updated_char,
            db: Arc::clone(&cur.db),
            memory: Arc::clone(&cur.memory),
            emotions,
            threads: Arc::clone(&cur.threads),
            tz: cur.tz,
        });
        let mut st = self.state.lock();
        if Arc::ptr_eq(&st.mind, &cur) {
            st.mind = updated_mind;
            return Ok(true);
        }
        Ok(false)
    }

    /// Ensures the active character's `user_notes` have been compiled into a pure-Japanese
    /// Schema v6 card before any greeting or turn runs. Serialized via `card_compile_lock`
    /// so background compilation and foreground turns never duplicate LLM work.
    pub fn ensure_active_card_compiled(&self) -> Result<bool> {
        self.compile_card_for(&self.activation())
    }

    fn compile_card_for(&self, owner: &Activation) -> Result<bool> {
        let _compile_guard = self.card_compile_lock.lock();
        let active = self.active_mind();
        owner.check()?;
        let Some(char_dir) = active.character.profile_path.parent() else {
            return Ok(false);
        };
        if !active.character.profile_path.is_file() {
            return Ok(false);
        }
        let disk_profile = crate::mind_loop::characters::load_profile(char_dir)?;
        if !crate::mind_loop::characters::profile_needs_card_compile(&disk_profile) {
            if crate::mind_loop::characters::profile_needs_card_compile(&active.character.profile) {
                let _ = self.reload_active_character_from_disk();
            }
            return Ok(false);
        }
        let char_id = active.character.id.clone();
        self.bus.post(
            wife_core::bus::Topic::Notify,
            json!({
                "kind": "card_compile_status",
                "character_id": char_id,
                "status": "compiling",
            }),
        );
        let brain = self.brain();
        let compiled = crate::mind_loop::characters::compile_character_card(&*brain, char_dir, &owner.cancelled);
        owner.check()?;
        match compiled {
            Ok(true) => {
                let _ = self.reload_active_character_from_disk();
                self.bus.post(
                    wife_core::bus::Topic::Notify,
                    json!({
                        "kind": "card_compile_status",
                        "character_id": char_id,
                        "status": "ready",
                    }),
                );
                Ok(true)
            }
            Ok(false) => {
                match crate::mind_loop::characters::load_profile(char_dir) {
                    Ok(latest)
                        if !crate::mind_loop::characters::profile_needs_card_compile(&latest) =>
                    {
                        let _ = self.reload_active_character_from_disk();
                        self.bus.post(
                            wife_core::bus::Topic::Notify,
                            json!({
                                "kind": "card_compile_status",
                                "character_id": char_id,
                                "status": "ready",
                            }),
                        );
                    }
                    Ok(_) => {
                        self.bus.post(
                            wife_core::bus::Topic::Notify,
                            json!({
                                "kind": "card_compile_status",
                                "character_id": char_id,
                                "status": "pending",
                            }),
                        );
                    }
                    Err(err) => {
                        self.bus.post(
                            wife_core::bus::Topic::Notify,
                            json!({
                                "kind": "card_compile_status",
                                "character_id": char_id,
                                "status": "failed",
                                "error": err.to_string(),
                            }),
                        );
                    }
                }
                Ok(false)
            }
            Err(err) => {
                self.bus.post(
                    wife_core::bus::Topic::Notify,
                    json!({
                        "kind": "card_compile_status",
                        "character_id": char_id,
                        "status": "failed",
                        "error": err.to_string(),
                    }),
                );
                Err(err)
            }
        }
    }

    /// Triggers asynchronous background compilation of the active character's pure-Japanese
    /// Schema v6 card when `needs_card_compile == true` (used on hot create/edit while awake).
    pub fn spawn_card_compile_if_needed(self: &Arc<Self>) {
        let (owner, active) = self.active_snapshot();
        let needs = crate::mind_loop::characters::profile_needs_card_compile(&active.character.profile)
            || active
                .character
                .profile_path
                .parent()
                .and_then(|d| crate::mind_loop::characters::load_profile(d).ok())
                .is_some_and(|p| crate::mind_loop::characters::profile_needs_card_compile(&p));
        if !needs {
            return;
        }
        let cm = Arc::clone(self);
        self.post_turn.rt.spawn_blocking(move || {
            for _ in 0..3 {
                match cm.compile_card_for(&owner) {
                    Ok(true) => break,
                    Ok(false) => {
                        let active = cm.active_mind();
                        let still_needs = active
                            .character
                            .profile_path
                            .parent()
                            .and_then(|d| crate::mind_loop::characters::load_profile(d).ok())
                            .is_some_and(|p| {
                                crate::mind_loop::characters::profile_needs_card_compile(&p)
                            });
                        if !still_needs {
                            break;
                        }
                    }
                    Err(err) => {
                        tracing::warn!("background character card compilation failed: {err}");
                        break;
                    }
                }
            }
        });
    }

    pub fn current_route(&self) -> TurnRoute {
        self.state.lock().route.clone()
    }

    pub fn tool_context(&self) -> ToolContext {
        self.tool_ctx.read().clone()
    }

    /// Updates `ToolContext` in place on the active `ToolExecutorBackend` so bootstrap wiring
    /// (`rt_handle`, `user_location`, `addon_delegate`, `game_target`) is NEVER destroyed!
    pub fn set_tool_context(&self, ctx: ToolContext) {
        self.tools.read().update_context(ctx.clone());
        *self.tool_ctx.write() = ctx;
    }

    pub fn set_tool_backend(&self, backend: Arc<dyn ToolExecutorBackend>) {
        *self.tools.write() = backend;
    }

    pub fn declared_tools(&self) -> Vec<Value> {
        let mind = self.active_mind();
        let policy = PreferencePolicy::from_db(&mind.db);
        let ctx = self.tool_ctx.read().clone();
        let addon_tools = self.tools.read().declared_addon_tools();
        build_declared_tools(&ctx, &policy, &addon_tools)
    }

    pub fn set_sync_post_turn(&self, sync_mode: bool) {
        self.post_turn.set_sync_mode(sync_mode);
    }

    pub fn speculative_prefill_asr(self: &Arc<Self>, partial: &str) {
        self.speculative_prefill_asr_for(None, partial);
    }

    /// Voice-Light Stage-1 cancellable speculative prefill triggered at 80-100 ms silence:
    /// pre-fetches read-only memory recall + `ExternalAttention` + 5-layer prompt assembly +
    /// engine prompt prefix WITHOUT writing DB, mutating `epoch`, bumping `epoch_mutation_seq`,
    /// or emitting any visible output.
    pub fn speculative_prefill_asr_for(
        self: &Arc<Self>,
        utterance_id: Option<u64>,
        partial: &str,
    ) {
        let normalized = normalize_speculative_text(partial);
        if normalized.is_empty() {
            self.cancel_speculative_prefill(utterance_id);
            return;
        }
        if self.is_busy() {
            return;
        }

        let Some((owner, base_seq, route)) = ({
            let st = self.state.try_lock();
            st.and_then(|g| {
                if g.active_turn_id.is_some() || g.archiving || !g.owner.is_current() {
                    None
                } else {
                    Some((Arc::clone(&g.owner), g.epoch_mutation_seq, g.route.clone()))
                }
            })
        }) else {
            return;
        };

        let brain = self.brain();
        let beat_mode = BeatMode::Double;
        let now = unix_now();
        let handle = {
            let mut slot = self.speculative_prefill.lock();
            if let Some(existing) = slot.as_ref() {
                if !existing.cancel.load(Ordering::Acquire)
                    && existing.owner_epoch == owner.character_activation_epoch
                    && existing.character_id == owner.character_id
                    && existing.normalized_text == normalized
                    && existing.base_epoch_mutation_seq == base_seq
                    && existing.beat_mode == beat_mode
                    && existing.route == route
                {
                    return;
                }
                existing.mark_cancelled();
                self.speculative_metrics
                    .rolled_back
                    .fetch_add(1, Ordering::AcqRel);
            }
            let h = Arc::new(SpeculativePrefillHandle {
                utterance_id,
                owner_epoch: owner.character_activation_epoch,
                character_id: owner.character_id.clone(),
                normalized_text: normalized.clone(),
                base_epoch_mutation_seq: base_seq,
                beat_mode,
                route: route.clone(),
                created_at: now,
                cancel: Arc::new(AtomicBool::new(false)),
                state: Arc::new((StdMutex::new(SpeculativePrefillState::Pending), StdCondvar::new())),
            });
            *slot = Some(Arc::clone(&h));
            self.speculative_metrics
                .started
                .fetch_add(1, Ordering::AcqRel);
            h
        };
        // Only warm the underlying engine KV speculative prefix after all busy/lock/active-turn
        // early-return checks pass and a tracked rollback handle is installed.
        brain.speculative_prefill_asr(&normalized);

        // Also stage engine KV speech prefix cache if needed (read-only).
        if brain.speech_prefix_cache().is_some_and(|cache| cache.needs_prefix())
            && !self.preparing_voice.swap(true, Ordering::AcqRel)
        {
            let cm_prefix = Arc::clone(self);
            let owner_prefix = Arc::clone(&owner);
            let brain_prefix = Arc::clone(&brain);
            self.post_turn.rt.spawn_blocking(move || {
                struct Done<'a>(&'a AtomicBool);
                impl Drop for Done<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _done = Done(&cm_prefix.preparing_voice);
                if !owner_prefix.is_current()
                    || !Arc::ptr_eq(&cm_prefix.brain(), &brain_prefix)
                    || cm_prefix.is_busy()
                {
                    return;
                }
                let Some(cache) = brain_prefix.speech_prefix_cache() else {
                    return;
                };
                let Some(request) = cm_prefix.voice_prefix() else {
                    return;
                };
                if !owner_prefix.is_current() {
                    return;
                }
                if let Err(err) = cache.prepare(request) {
                    tracing::debug!(%err, "initial speech context not staged");
                }
            });
        }

        let cm = Arc::clone(self);
        let owner_bg = Arc::clone(&owner);
        self.post_turn.rt.spawn_blocking(move || {
            let abort_handle = || {
                handle.mark_cancelled();
            };
            if handle.cancel.load(Ordering::Acquire) || !owner_bg.is_current() || cm.is_busy() {
                abort_handle();
                return;
            }
            let Ok(mut snap) = cm.take_turn_snapshot(&owner_bg) else {
                abort_handle();
                return;
            };
            if snap.base_epoch_mutation_seq != handle.base_epoch_mutation_seq
                || handle.cancel.load(Ordering::Acquire)
            {
                abort_handle();
                return;
            }
            let mut turn = Turn::new("user", &handle.normalized_text);
            turn.input_is_text = false;
            turn.voice = true;
            turn.set_route(&handle.route);
            let visual = VisualInput {
                photos: Vec::new(),
                camera: false,
                screen: false,
                requested: false,
                seen: Vec::new(),
            };
            let assembled = cm.assemble_turn_request(
                &mut snap,
                AssembleTurnInput {
                    turn: &turn,
                    beat_mode: handle.beat_mode,
                    trigger_note: None,
                    visual: &visual,
                    images: Vec::new(),
                    read_only_speculative: true,
                },
            );
            if handle.cancel.load(Ordering::Acquire)
                || !owner_bg.is_current()
                || cm.epoch_mutation_seq() != handle.base_epoch_mutation_seq
            {
                abort_handle();
                return;
            }
            let (lock, cv) = &*handle.state;
            if let Ok(mut guard) = lock.lock() {
                if !handle.cancel.load(Ordering::Acquire) {
                    *guard = SpeculativePrefillState::Ready(Box::new(SpeculativeAssembled {
                        assembled,
                        epoch_after: snap.epoch,
                    }));
                } else {
                    *guard = SpeculativePrefillState::Cancelled;
                }
                cv.notify_all();
            }
        });
    }

    /// Atomically cancel and discard any pending/ready speculative prefill handle without
    /// mutating DB, epoch state, or `epoch_mutation_seq`, and clear the engine's speculative KV prefix.
    pub fn cancel_speculative_prefill(&self, utterance_id: Option<u64>) -> bool {
        let taken = {
            let mut slot = self.speculative_prefill.lock();
            match slot.as_ref() {
                Some(h) if utterance_id.is_none() || h.utterance_id == utterance_id => slot.take(),
                _ => None,
            }
        };
        if let Some(handle) = taken {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .rolled_back
                .fetch_add(1, Ordering::AcqRel);
            true
        } else {
            if utterance_id.is_none() {
                self.brain().speculative_prefill_asr("");
            }
            false
        }
    }

    fn try_consume_speculative_prefill(
        &self,
        input: SpeculativeConsumeInput<'_>,
        base_epoch_mutation_seq: u64,
    ) -> Option<SpeculativeAssembled> {
        let handle = self.speculative_prefill.lock().take()?;
        let normalized = normalize_speculative_text(input.text);
        let ttl_secs = DuplexVoiceSpec::global().speculative_ttl_ms as f64 * 0.001;
        if input.now - handle.created_at > ttl_secs {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .expired
                .fetch_add(1, Ordering::AcqRel);
            return None;
        }
        let matches = !handle.cancel.load(Ordering::Acquire)
            && handle.owner_epoch == input.owner.character_activation_epoch
            && handle.character_id == input.owner.character_id
            && handle.normalized_text == normalized
            && handle.beat_mode == input.beat_mode
            && handle.route == *input.route
            && handle.base_epoch_mutation_seq == base_epoch_mutation_seq;
        if !matches {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .rolled_back
                .fetch_add(1, Ordering::AcqRel);
            return None;
        }

        let (lock, cv) = &*handle.state;
        let Ok(mut guard) = lock.lock() else {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .rolled_back
                .fetch_add(1, Ordering::AcqRel);
            return None;
        };
        if matches!(*guard, SpeculativePrefillState::Pending) {
            let wait_res = cv.wait_timeout_while(
                guard,
                Duration::from_millis(120),
                |st| matches!(*st, SpeculativePrefillState::Pending) && !handle.cancel.load(Ordering::Acquire),
            );
            guard = match wait_res {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        let state = std::mem::replace(&mut *guard, SpeculativePrefillState::Cancelled);
        drop(guard);
        match state {
            SpeculativePrefillState::Ready(payload)
                if !handle.cancel.load(Ordering::Acquire)
                    && self.epoch_mutation_seq() == base_epoch_mutation_seq =>
            {
                self.speculative_metrics
                    .reused
                    .fetch_add(1, Ordering::AcqRel);
                Some(*payload)
            }
            _ => {
                handle.mark_cancelled();
                self.brain().speculative_prefill_asr("");
                self.speculative_metrics
                    .rolled_back
                    .fetch_add(1, Ordering::AcqRel);
                None
            }
        }
    }

    fn record_interrupted_thought(
        &self,
        owner: &Arc<Activation>,
        turn_id: i64,
        spoken: String,
        unspoken: String,
        now: f64,
    ) {
        let trimmed = unspoken.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.world.record_interrupted_unsaid(trimmed.clone(), now);
        let mut st = self.state.lock();
        if Arc::ptr_eq(&st.owner, owner) {
            st.interrupted_thought = Some(InterruptedThoughtContext {
                turn_id,
                spoken_prefix: spoken.trim().to_string(),
                unspoken_remainder: trimmed,
                recorded_at: now,
                remaining_turns: DuplexVoiceSpec::global().interrupted_thought_ttl_turns,
            });
        }
    }

    /// Continue an interrupted utterance cleanly via `BeatMode::Continue` (`user_text == ""`,
    /// preserving the unsaid remainder as continuable context without forced verbatim repetition).
    pub fn continue_interrupted_thought(
        &self,
        route: Option<TurnRoute>,
    ) -> Result<Option<TurnOutcome>> {
        let pending = self.state.lock().interrupted_thought.clone();
        let Some(ctx) = pending else {
            return Ok(None);
        };
        let now = unix_now();
        self.world
            .record_interrupted_unsaid(ctx.unspoken_remainder.clone(), now);
        let outcome = self.run_proactive_turn(ProactiveTurnRequest {
            beat_mode: BeatMode::Continue,
            trigger_note: String::new(),
            reason: "continue_interrupted".into(),
            attach_camera: false,
            attach_screen: false,
            route,
            voice: true,
            ..Default::default()
        })?;
        if !outcome.interrupted {
            self.state.lock().interrupted_thought = None;
            self.world.clear_slot(SlotId::InterruptedUnsaid);
        }
        Ok(Some(outcome))
    }

    fn voice_prefix(&self) -> Option<wife_mind::brain::SpeechPrefix> {
        let (mind, epoch, bridge, previous_reply) = {
            let st = self.state.try_lock()?;
            if st.active_turn_id.is_some() || st.archiving { return None; }
            let prior = st.epoch.turns.last().map(|turn| turn.assistant_raw_json.clone());
            (Arc::clone(&st.mind), self.epoch_counter.load(Ordering::Acquire), st.epoch.episodic_bridge.clone(), prior)
        };
        let now = unix_now();
        let lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let locale = LocaleContext::new(lang, *self.his_lang.read());
        let her = locale.for_lang(lang);
        let policy = PreferencePolicy::from_db(&mind.db);
        let inputs = TurnInputPresence {
            photo_now: false, screen_now: self.world.live_frame(FrameSource::Screen, now).is_some(),
        };
        let caps = self.derive_capability_set(&mind, &policy, inputs, now, true);
        let bg = SpeechBackground::read(&mind, &policy, &her);
        let system = render_system_message(&SystemPromptInput {
            her: &her, caps: &caps, episodic_bridge: &bridge, card: &bg.card,
            user_understanding: &bg.user_understanding,
            requirements_her_text: &bg.requirements_her_text,
            relationship_stage: bg.stage, lived_attitudes: &bg.lived_attitudes,
            self_narrative: &bg.self_narrative,
        });
        let control_vectors = self.compute_control_vectors(&mind, bg.stage, now);
        if self.is_busy() || !Arc::ptr_eq(&mind, &self.active_mind()) { return None; }
        Some(wife_mind::brain::SpeechPrefix {
            system: system.message,
            previous_reply,
            task: format!("speech_{}", lang.code()),
            control_vectors,
            epoch,
        })
    }

    /// Stage a voice transcript awaiting user edit/confirmation (when push-to-confirm is active).
    pub fn stage_pending_voice(&self, text: String, mut opts: UserInputOptions) {
        let unsure = !opts.alt_hint.trim().is_empty();
        let owner = self.activation();
        if !owner.is_current() || opts.character_activation_epoch.is_some_and(|e| e != owner.character_activation_epoch) {
            return;
        }
        opts.character_activation_epoch = Some(owner.character_activation_epoch);
        let mut st = self.state.lock();
        if !owner.is_current() { return; }
        st.pending_voice = Some((text.clone(), opts));
        drop(st);
        self.voice_out.post_pending_confirm(&text, None, unsure, &owner.character_id);
    }

    pub fn confirm_pending_voice(&self, edited: Option<&str>) -> Result<Option<TurnOutcome>> {
        let staged = self.state.lock().pending_voice.take();
        let Some((orig, opts)) = staged else {
            return Ok(None);
        };
        let final_text = edited.unwrap_or(&orig);
        let outcome = self.handle_user_input(final_text, opts)?;
        Ok(Some(outcome))
    }

    pub fn discard_pending_voice(&self) {
        self.state.lock().pending_voice = None;
    }

    /// Genuine physical barge-in cancellation: cancels active generation, stops active TTS with
    /// 12ms anti-click fade-out, preserves any unspoken tail for clean continuation, and notifies sinks.
    pub fn interrupt_active_turn(&self, turn_id: Option<i64>) -> bool {
        self.cancel_speculative_prefill(None);
        let (owner, cancelled, active_id) = {
            let mut st = self.state.lock();
            if let Some(target) = turn_id {
                if st.active_turn_id != Some(target) {
                    return false;
                }
            }
            let cancelled = if let Some(cancel) = st.active_cancel.take() {
                cancel.store(true, Ordering::Release);
                true
            } else {
                false
            };
            let active_id = st.active_turn_id.take();
            (Arc::clone(&st.owner), cancelled, active_id)
        };
        if let Some(tid) = active_id {
            self.outputs.abort_all(tid);
        }
        if let Some(cb) = self.clinging_breath.read().as_ref() {
            cb.cancel_body_sfx();
        }
        if let Some(held) = self.voice_out.interrupt_with_held_back() {
            self.record_interrupted_thought(
                &owner,
                held.turn_id,
                held.spoken,
                held.unspoken,
                unix_now(),
            );
        }
        cancelled
    }

    /// General `her_lang -> his_lang` subtitle translation request via `wife-i18n` using an explicit
    /// `LocaleContext` so `wife-render --locales-dir` and live runtime share the exact same v58 contract.
    pub fn build_subtitle_request_with_locale(req: &SubtitleRequestInput<'_>) -> TurnRequest {
        let her = req.locale_ctx.for_lang(req.her_lang);
        let system = her
            .fmt_aux_subtitle(req.her_lang, req.his_lang)
            .into_string();
        let mut user = if req.cloud_scope.is_none() {
            format!("character: {}\naddress: {}\n", req.role_name, req.role_address)
        } else {
            String::new()
        };
        if req.cloud_scope.is_none() && !req.recent_ctx.is_empty() {
            user.push_str("[context]\n");
            for line in req.recent_ctx {
                user.push_str(line);
                user.push('\n');
            }
            user.push_str("[/context]\n");
        }
        user.push_str("[target]\n");
        user.push_str(req.voice_text.trim());
        user.push_str("\n[/target]");
        TurnRequest {
            cloud_scope: req.cloud_scope.clone(),
            messages: vec![("system".to_string(), system), ("user".to_string(), user)],
            schema: Some(json!({
                "type": "object",
                "required": ["subtitle"],
                "additionalProperties": false,
                "properties": {
                    "subtitle": {
                        "type": "string",
                        "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS
                    }
                }
            })),
            max_tokens: wife_mind::brain::production_max_tokens("subtitle"),
            think: false,
            think_budget: None,
            sampling: SamplingParams::for_task("subtitle"),
            adapter: "subtitle".to_string(),
            control_vectors: Vec::new(),
            task_id: "subtitle".to_string(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        }
    }

    /// Record a monotonic remote playback receipt (from mobile bridge `audio-result`) for `turn_id`.
    pub fn record_remote_playback_receipt(
        &self,
        receipt: RemotePlaybackReceipt,
    ) -> Option<&'static str> {
        self.voice_out.record_remote_receipt(receipt)
    }

    pub fn handle_user_input(
        &self,
        text: &str,
        opts: UserInputOptions,
    ) -> Result<TurnOutcome> {
        self.handle_input_for(text, opts, None)
    }

    /// Execute one serialized conscious user turn against the live `LivingStream` KV & 38-slot `LiveWorld`.
    pub fn handle_input_for(
        &self,
        text: &str,
        opts: UserInputOptions,
        expected_owner: Option<&Arc<Mind>>,
    ) -> Result<TurnOutcome> {
        let (owner, active_mind) = self.active_snapshot();
        if let Some(expected) = expected_owner {
            let same_owner = Arc::ptr_eq(expected, &active_mind)
                || (expected.character.id == active_mind.character.id
                    && Arc::ptr_eq(&expected.db, &active_mind.db));
            if !same_owner {
                bail!("stale turn owner: character switched before turn started");
            }
        }
        if let Some(ref target_id) = opts.recipient {
            if !target_id.is_empty() && target_id != &owner.character_id {
                bail!(
                    "recipient mismatch: expected {:?}, active {:?}",
                    target_id,
                    owner.character_id
                );
            }
        }
        if let Some(expected_epoch) = opts.character_activation_epoch {
            if expected_epoch != owner.character_activation_epoch {
                bail!(
                    "stale character activation epoch: expected {}, active {}",
                    expected_epoch,
                    owner.character_activation_epoch
                );
            }
        }
        self.inbox.submit(&owner, text, &opts, |content_id| {
            let _serial_guard = self.turn_lock.lock();
            let _busy_guard = BusyFlagGuard::enter(&self.busy);
            let _phase_guard = MindPhaseGuard::enter(&self.mind_phase, MindPhase::Thinking);
            owner.check()?;
            if let Err(err) = self.compile_card_for(&owner) {
                tracing::warn!("character card compilation before user turn failed: {err}");
            }
            let now = unix_now();
            self.continuous_ticker
                .notify_user_event(self.world.spatiotemporal(), now);
            match self.prepare_user_turn(&owner, text, opts.clone(), content_id, now)? {
                PrepareUserResult::Replayed(outcome) => Ok(outcome),
                PrepareUserResult::Ready(prepared) => self.execute_turn_stream(prepared),
            }
        })
    }

    /// Execute a dedicated proactive/silent conscious turn WITHOUT inserting any bogus empty `"user"` row
    /// into SQLite `events` or `daily_slices`.
    pub fn run_proactive_turn(&self, mut req: ProactiveTurnRequest) -> Result<TurnOutcome> {
        self.cancel_speculative_prefill(None);
        let _serial_guard = self.turn_lock.lock();
        let _busy_guard = BusyFlagGuard::enter(&self.busy);
        let initial_phase = if req.beat_mode == BeatMode::Continue {
            MindPhase::Replanning
        } else {
            MindPhase::Thinking
        };
        let _phase_guard = MindPhaseGuard::enter(&self.mind_phase, initial_phase);
        let (active_owner, active) = self.active_snapshot();
        let owner = match req.expected_owner.take() {
            Some(expected) => {
                expected.check()?;
                if !Arc::ptr_eq(&expected, &active_owner) {
                    bail!("stale character activation for proactive turn");
                }
                expected
            }
            None => active_owner,
        };
        if let Err(err) = self.compile_card_for(&owner) {
            tracing::warn!("character card compilation before proactive turn failed: {err}");
        }
        let now = unix_now();
        let privacy_guarded =
            self.world.third_person_present(now) || self.subconscious.snapshot().privacy_guarded;
        if privacy_guarded {
            req.beat_mode = BeatMode::Silent;
            req.voice = false;
        }
        if req.beat_mode != BeatMode::Silent
            && req.reason != "first_meet"
            && req.reason != "due_thread"
        {
            let policy = PreferencePolicy::from_db(&active.db);
            let local_hour = local_hour_for(now, active.tz);
            let user_state = self.world.active_user_state();
            if !policy.allows_proactive(&user_state, local_hour) {
                return Ok(TurnOutcome {
                    route: req.route.unwrap_or_default(),
                    turn_id: 0,
                    kind: "auto".into(),
                    reason: "suppressed_by_policy".into(),
                    reply: String::new(),
                    follow_beat: None,
                    played: String::new(),
                    emotion: String::new(),
                    voice_allowed: false,
                    interrupted: false,
                    has_addon: false,
                    listen_result: None,
                    act_result: None,
                });
            }
        }

        let prepared = self.prepare_proactive_turn(&owner, req, now)?;
        self.execute_turn_stream(prepared)
    }

    /// Execute a proactive conscious turn woken organically by `SubconsciousAttention` (attaching
    /// zero-copy visual frames directly into `TurnRequest.images`).
    pub fn handle_subconscious_wake(&self, reason: &str) -> Result<Option<TurnOutcome>> {
        let snap = self.subconscious.snapshot();
        if !snap.should_wake_conscious() {
            return Ok(None);
        }
        let outcome = self.run_proactive_turn(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: reason.to_string(),
            reason: reason.to_string(),
            attach_camera: true,
            attach_screen: true,
            route: None,
            voice: true,
            ..Default::default()
        })?;
        self.subconscious.relax_tension(0.25);
        Ok(Some(outcome))
    }

    fn derive_capability_set(
        &self,
        mind: &Mind,
        policy: &PreferencePolicy,
        inputs: TurnInputPresence,
        now: f64,
        anticipating_user: bool,
    ) -> CapabilitySet {
        let health = self.world.health_snapshot();
        let is_active = |key: &str| matches!(health.get(key), Some(CapabilityHealth::Active));
        // A user turn records the incoming message before rendering its
        // system message. A preview does not write anything to the ledger.
        let first_meeting = !anticipating_user && mind.db
            .events(Some(&["user", "self"]), 0, 0.0, 1, None)
            .is_empty();
        let camera_connected = is_active("sense.camera")
            || self.world.get_slot(SlotId::CameraScene, now).is_some()
            || self.world.live_frame(FrameSource::Camera, now).is_some();
        let mobile_active = is_active("sense.mobile");
        let heart_rate_connected =
            self.world.get_slot(SlotId::Hr, now).is_some() || (mobile_active && policy.heart_rate_enabled);
        let health_sleep_available = self.world.get_slot(SlotId::SleepRest, now).is_some()
            || (mobile_active && policy.health_sleep_enabled);
        let motion_head_available = self.world.get_slot(SlotId::Motion, now).is_some()
            || self.world.get_slot(SlotId::HeadPosture, now).is_some()
            || (mobile_active && policy.motion_activity_enabled);
        let device_state_available = self.world.get_slot(SlotId::PhonePowerFocus, now).is_some()
            || self.world.get_slot(SlotId::Earbud, now).is_some()
            || (mobile_active && policy.device_state_enabled);
        let audio_intimate_active = self.world.get_slot(SlotId::IntimatePhase, now).is_some();
        let game_addon_active = self.world.get_slot(SlotId::ExternalContext, now).is_some();

        let hw = RuntimeHardwareState {
            camera_connected,
            heart_rate_connected,
            health_sleep_available,
            motion_head_available,
            device_state_available,
            audio_intimate_active,
            doll_carrier_connected: policy.doll_carrier,
            doll_height_restricted: false,
            game_addon_active,
            first_meeting,
        };
        let mut caps = CapabilitySet::from_policy(policy, &hw).with_turn_inputs(inputs);
        if matches!(health.get("sense.screen"), Some(CapabilityHealth::Unavailable(_))) {
            caps.set_enabled(wife_mind::capability::CapabilityId::ScreenVision, false);
        }
        if matches!(health.get("engine.ocr"), Some(CapabilityHealth::Unavailable(_))) {
            caps.set_enabled(wife_mind::capability::CapabilityId::ScreenText, false);
        }
        if matches!(health.get("sense.ambient"), Some(CapabilityHealth::Unavailable(_))) {
            caps.set_enabled(wife_mind::capability::CapabilityId::AmbientAudio, false);
        }
        caps
    }

    fn compute_control_vectors(
        &self,
        mind: &Mind,
        stage: u8,
        now: f64,
    ) -> Vec<wife_mind::steering::ControlVectorScale> {
        let tz_offset = mind.tz.local_minus_utc();
        let feelings = mind
            .emotions
            .values_for_stage_with_tz(stage, Some(now), tz_offset);
        let table = self.cvec_table.read();
        let cap = *self.total_l1_cap.read();
        steering::vectors_with_cap(&feelings, &table, cap)
    }

    fn assemble_turn_request(
        &self,
        snap: &mut TurnSnapshot,
        input: AssembleTurnInput<'_>,
    ) -> AssembledTurnRequest {
        let AssembleTurnInput {
            turn,
            beat_mode,
            trigger_note,
            visual,
            images,
            read_only_speculative,
        } = input;
        let now = unix_now();
        let mind = Arc::clone(&snap.mind);
        let policy = PreferencePolicy::from_db(&mind.db);
        let tz_offset = mind.tz.local_minus_utc();
        let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let his_lang = *self.his_lang.read();
        let locale_ctx = LocaleContext::new(her_lang, his_lang);
        let her = locale_ctx.for_lang(her_lang);

        let inputs = TurnInputPresence {
            photo_now: turn.kind == "user" && !images.is_empty(),
            screen_now: self.world.live_frame(FrameSource::Screen, now).is_some(),
        };
        let caps = self.derive_capability_set(&mind, &policy, inputs, now, read_only_speculative);
        let slots = self.world.snapshot_slots();
        let SpeechBackground {
            card, stage, user_understanding, requirements_her_text, self_narrative, lived_attitudes,
        } = SpeechBackground::read(&mind, &policy, &her);

        // Full WifeMemory v2 structured recall (with timestamps & felt_note!).
        let recent_ctx: Vec<String> = snap
            .epoch
            .turns
            .iter()
            .rev()
            .take(4)
            .map(|t| t.user_msg_content.clone())
            .collect();
        let recent_refs: Vec<&str> = recent_ctx.iter().map(String::as_str).collect();
        let query_primary = if !turn.text.trim().is_empty() {
            turn.text.as_str()
        } else {
            trigger_note.unwrap_or("")
        };
        // Stage-1 96ms speculative prefill uses sub-ms strictly read-only hot recall
        // (zero DB write locks, zero side effects, character-epoch & DB-revision gated).
        let (recalled_memories, mut transient_events) = if read_only_speculative {
            let recall_cap = MindSpec::global().recall.max_recall_items;
            let hot = mind.memory.speculative_hot_recall(&SpeculativeHotRecallRequest {
                character_epoch: snap.owner_epoch,
                query_text: query_primary,
                max_episodes: recall_cap,
                max_threads: 6,
                max_anchors: recall_cap,
                ..Default::default()
            });
            if hot.epoch_matched {
                self.speculative_metrics
                    .hot_recall_hits
                    .fetch_add(1, Ordering::AcqRel);
                let mems = format_speculative_hot_memories(&hot, mind.tz, recall_cap);
                let events = collect_speculative_hot_transient_events(&mind, &hot, now, tz_offset);
                (mems, events)
            } else {
                let recalled_raw = if !query_primary.trim().is_empty() || !recent_refs.is_empty() {
                    mind.memory.recall_structured(&RecallRequest {
                        channels: MemoryQueryChannels {
                            primary: query_primary,
                            recent_context: &recent_refs,
                            ambient_cues: &[],
                        },
                        now: Some(now),
                        ..Default::default()
                    })
                } else {
                    Vec::new()
                };
                (
                    format_recalled_memories(&recalled_raw, mind.tz),
                    collect_transient_events(&mind, now, tz_offset),
                )
            }
        } else {
            let recalled_raw = if !query_primary.trim().is_empty() || !recent_refs.is_empty() {
                mind.memory.recall_structured(&RecallRequest {
                    channels: MemoryQueryChannels {
                        primary: query_primary,
                        recent_context: &recent_refs,
                        ambient_cues: &[],
                    },
                    now: Some(now),
                    ..Default::default()
                })
            } else {
                Vec::new()
            };
            (
                format_recalled_memories(&recalled_raw, mind.tz),
                collect_transient_events(&mind, now, tz_offset),
            )
        };
        for item in &visual.seen {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                transient_events.push(format!("visual_observation: {trimmed}"));
            }
        }
        let time_anchor = format_time_anchor(now, mind.tz);

        // Check if session/capability/L3/day changed and needs an epoch bump before assembling.
        let day_key = local_day_key_for(now, mind.tz);
        if !read_only_speculative && !turn.route().session.is_empty() {
            let n_ctx = self.brain.read().slot_context().unwrap_or(131_072);
            snap.epoch
                .handoff_session_with_db(&mind.db, &turn.route().session, n_ctx);
        }

        let sub_snap = self.subconscious.snapshot();
        let local_hour = local_hour_for(now, mind.tz);
        let select_attention = |epoch: &ContextEpochState| {
            self.external_attention.select(&AttentionSelectRequest {
                her: &her,
                slots: &slots,
                epoch: Some(epoch),
                query_text: &turn.text,
                trigger_note,
                recalled_memories: &recalled_memories,
                subconscious: &sub_snap,
                policy: Some(&policy),
                local_hour,
                db: Some(&mind.db),
                now,
            })
        };
        let mut attention = select_attention(&snap.epoch);
        let focus_slots = attention.focused_slot_ids();
        let st_cues = attention.spatiotemporal_cues();

        let assembled = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang,
            caps: &caps,
            slots: &slots,
            epoch: &snap.epoch,
            card: &card,
            user_understanding: &user_understanding,
            requirements_her_text: &requirements_her_text,
            relationship_stage: stage,
            lived_attitudes: &lived_attitudes,
            self_narrative: &self_narrative,
            turn: &CurrentTurnInput {
                user_text: &turn.text,
                recalled_memories: &recalled_memories,
                transient_events: &transient_events,
                time_anchor: Some(&time_anchor),
                beat_mode,
                trigger_note,
                intimacy_mutual: self.world.get_slot(SlotId::IntimatePhase, now).is_some(),
                now,
            },
            attention_focus_slots: Some(focus_slots),
            spatiotemporal_cues: st_cues,
        });

        let final_assembled = if snap
            .epoch
            .check_external_bump(
                assembled.capabilities_hash,
                assembled.l3_hash,
                her_lang,
                &day_key,
            )
            .is_some()
        {
            if !read_only_speculative {
                self.epoch_counter
                    .store(snap.epoch.epoch_id.max(1), Ordering::Release);
            }
            // Re-evaluate external attention against the bumped epoch (`needs_full_snapshot = true`).
            attention = select_attention(&snap.epoch);
            let bumped_focus = attention.focused_slot_ids();
            let bumped_cues = attention.spatiotemporal_cues();
            assemble_5layer_messages(&Assemble5LayerRequest {
                her: &her,
                his_lang,
                caps: &caps,
                slots: &slots,
                epoch: &snap.epoch,
                card: &card,
                user_understanding: &user_understanding,
                requirements_her_text: &requirements_her_text,
                relationship_stage: stage,
                lived_attitudes: &lived_attitudes,
                self_narrative: &self_narrative,
                turn: &CurrentTurnInput {
                    user_text: &turn.text,
                    recalled_memories: &recalled_memories,
                    transient_events: &transient_events,
                    time_anchor: Some(&time_anchor),
                    beat_mode,
                    trigger_note,
                    intimacy_mutual: self.world.get_slot(SlotId::IntimatePhase, now).is_some(),
                    now,
                },
                attention_focus_slots: Some(bumped_focus),
                spatiotemporal_cues: bumped_cues,
            })
        } else {
            assembled
        };
        let surfaced_spatiotemporal = attention.surfaced_spatiotemporal_keys();

        let control_vectors = self.compute_control_vectors(&mind, stage, now);
        let epoch_id = snap.epoch.epoch_id.max(1);
        if !read_only_speculative {
            self.epoch_counter.store(epoch_id, Ordering::Release);
        }
        let task_id = visual.route(her_lang, &images);
        let turn_req = TurnRequest {
            cloud_scope: None,
            messages: final_assembled.messages,
            schema: None,
            max_tokens: wife_mind::brain::production_max_tokens(&task_id),
            think: true,
            think_budget: None,
            sampling: SamplingParams::for_task(&task_id),
            adapter: "speech".to_string(),
            control_vectors,
            task_id,
            images,
            epoch_checkpoint_id: Some(epoch_id),
            assistant_prefill: Some(beat_mode.assistant_prefill().to_string()),
        };

        let gate = caps.body_gate();
        let body_limits = wife_mind::protocol::BodyLimits {
            doll_carrier: gate.doll_carrier(),
            audio_intimate: gate.audio_intimate(),
            doll_height_restricted: gate.doll_height_restricted,
            first_meeting: gate.first_meeting,
        };
        AssembledTurnRequest {
            req: turn_req,
            her_lang,
            his_lang,
            body_limits,
            emitted_revisions: final_assembled.emitted_revisions,
            emitted_memory_ids: final_assembled.emitted_memory_ids,
            surfaced_spatiotemporal,
            current_user_content: final_assembled.current_user_content,
            approx_total_tokens: final_assembled.approx_total_tokens,
        }
    }

    fn take_turn_snapshot(&self, owner: &Arc<Activation>) -> Result<TurnSnapshot> {
        let st = self.state.lock();
        owner.check()?;
        if !Arc::ptr_eq(&st.owner, owner) {
            bail!("stale character activation");
        }
        Ok(TurnSnapshot {
            mind: Arc::clone(&st.mind),
            owner_epoch: st.owner.character_activation_epoch,
            epoch: st.epoch.clone(),
            base_epoch_mutation_seq: st.epoch_mutation_seq,
            route: st.route.clone(),
        })
    }

    fn prepare_user_turn(
        &self,
        owner: &Arc<Activation>,
        text: &str,
        opts: UserInputOptions,
        content_id: Option<&str>,
        now: f64,
    ) -> Result<PrepareUserResult> {
        // Take an initial snapshot to identify active mind and record the deduplicated user event once.
        let initial_snap = self.take_turn_snapshot(owner)?;
        let mind = Arc::clone(&initial_snap.mind);

        self.world
            .record_input_mode(opts.input_kind.to_slot_kind(), now);

        let mut turn = Turn::new("user", text);
        crate::engines::timing::mark(turn.id, "input", opts.input_kind.as_str());
        if let Some(timing) = opts.voice_timing {
            timing.record(turn.id);
        }
        turn.input_is_text = opts.input_kind != InputKind::Voice;
        turn.voice = opts.voice;
        turn.about = opts.about.clone();
        turn.set_route(&opts.route);
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("character_id".into(), json!(mind.character.id));
        }
        let control = default_control(&mind, &[]);

        // Record lossless user event into SQLite event ledger (strict dedup by msg_id + content_id).
        let mut meta = serde_json::Map::new();
        meta.insert("channel".into(), json!(opts.route.channel));
        if !opts.route.session.is_empty() {
            meta.insert("session".into(), json!(opts.route.session));
        }
        meta.insert("input_type".into(), json!(opts.input_kind.as_str()));
        if let Some(cid) = content_id {
            meta.insert("content_id".into(), json!(cid));
        }
        let msg_id = opts.msg_id.as_deref().unwrap_or("");
        let event_id = {
            let _commit = owner.commit()?;
            let (eid, created) = mind.db.add_message_once(msg_id, text, now, meta)?;
            if !created {
                if let Some(stored) = mind.db.message_reply(eid)? {
                    if let Ok(replayed) = serde_json::from_str::<TurnOutcome>(&stored) {
                        return Ok(PrepareUserResult::Replayed(replayed));
                    }
                }
            }
            if created {
                let tz = mind.tz.local_minus_utc();
                daily_slices::record_user(&mind.db, Some(&mind.memory), eid, "", tz);
            }
            Some(eid)
        };
        turn.event_id = event_id;

        let beat_mode = match opts.double_beat {
            Some(true) => BeatMode::Double,
            Some(false) => BeatMode::Single,
            None if opts.input_kind == InputKind::Voice => BeatMode::Double,
            None => BeatMode::Single,
        };
        let visual = VisualInput {
            photos: opts.extra_images,
            camera: opts.attach_camera,
            screen: opts.attach_screen,
            requested: opts.visual_requested,
            seen: opts.seen,
        };
        let images = visual.images(&self.world, now);
        // Refresh or expire any preserved interrupted-thought slot before assembling context.
        // Visible for `interrupted_thought_ttl_turns` (default 2) turns, then explicitly cleared
        // from `SlotId::InterruptedUnsaid` so it never lingers for 90s.
        {
            let mut st = self.state.lock();
            let mut clear_slot = false;
            if let Some(ref mut thought) = st.interrupted_thought {
                if thought.remaining_turns > 0 {
                    self.world
                        .record_interrupted_unsaid(thought.unspoken_remainder.clone(), now);
                    thought.remaining_turns -= 1;
                } else {
                    clear_slot = true;
                }
            }
            if clear_slot {
                st.interrupted_thought = None;
                self.world.clear_slot(SlotId::InterruptedUnsaid);
            }
        }

        // Zero-wait speculative prefill reuse when voice input matches an in-flight/ready
        // Stage-1 speculative handle with matching `(owner, text, beat_mode, route, epoch_mutation_seq)`.
        let can_reuse_speculative = opts.input_kind == InputKind::Voice
            && images.is_empty()
            && visual.seen.is_empty()
            && !visual.requested;
        let speculative_hit = if can_reuse_speculative {
            self.try_consume_speculative_prefill(
                SpeculativeConsumeInput {
                    owner,
                    text,
                    beat_mode,
                    route: &opts.route,
                    now,
                },
                initial_snap.base_epoch_mutation_seq,
            )
        } else {
            let _ = self.cancel_speculative_prefill(None);
            None
        };

        // Lock-free slow assembly with optimistic epoch_mutation_seq validation so concurrent
        // async delivery commits (PendingDeliveryCommit::apply) are NEVER silently overwritten.
        let mut snap = initial_snap;
        let mut pending_spec = speculative_hit;
        let assembled = loop {
            let candidate = if let Some(spec_payload) = pending_spec.take() {
                snap.epoch = spec_payload.epoch_after;
                let epoch_id = snap.epoch.epoch_id.max(1);
                self.epoch_counter.store(epoch_id, Ordering::Release);
                spec_payload.assembled
            } else {
                self.assemble_turn_request(
                    &mut snap,
                    AssembleTurnInput {
                        turn: &turn,
                        beat_mode,
                        trigger_note: None,
                        visual: &visual,
                        images: images.clone(),
                        read_only_speculative: false,
                    },
                )
            };
            let mut st = self.state.lock();
            owner.check()?;
            if !Arc::ptr_eq(&st.owner, owner) {
                bail!("stale character activation during turn preparation");
            }
            if st.epoch_mutation_seq == snap.base_epoch_mutation_seq {
                st.epoch = snap.epoch;
                st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
                st.route = opts.route;
                st.active_cancel = Some(Arc::clone(&turn.cancel));
                st.active_turn_id = Some(turn.id);
                st.last_turn_at = now;
                break candidate;
            }
            // Concurrent async commit mutated st.epoch while assembling; rebase onto fresh state.
            snap = TurnSnapshot {
                mind: Arc::clone(&st.mind),
                epoch: st.epoch.clone(),
                base_epoch_mutation_seq: st.epoch_mutation_seq,
                owner_epoch: owner.character_activation_epoch,
                route: st.route.clone(),
            };
        };
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("her_lang".into(), json!(assembled.her_lang.code()));
        }

        Ok(PrepareUserResult::Ready(PreparedTurn {
            owner: Arc::clone(owner),
            mind,
            req: assembled.req,
            turn,
            control,
            beat_mode,
            her_lang: assembled.her_lang,
            his_lang: assembled.his_lang,
            body_limits: assembled.body_limits,
            user_event_id: event_id,
            current_user_content: assembled.current_user_content,
            emitted_revisions: assembled.emitted_revisions,
            emitted_memory_ids: assembled.emitted_memory_ids,
            surfaced_spatiotemporal: assembled.surfaced_spatiotemporal,
            pending_care: None,
            due_thread_id: None,
            approx_total_tokens: assembled.approx_total_tokens,
            is_proactive: false,
        }))
    }

    fn prepare_proactive_turn(
        &self,
        owner: &Arc<Activation>,
        req_in: ProactiveTurnRequest,
        now: f64,
    ) -> Result<PreparedTurn> {
        let mut snap = self.take_turn_snapshot(owner)?;
        let mind = Arc::clone(&snap.mind);
        let route = req_in.route.unwrap_or_else(|| snap.route.clone());

        let mut turn = Turn::new("auto", "");
        turn.reason = req_in.reason.clone();
        turn.input_is_text = false;
        turn.voice = req_in.voice;
        turn.about = (!req_in.trigger_note.is_empty()).then(|| req_in.trigger_note.clone());
        turn.set_route(&route);
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("character_id".into(), json!(mind.character.id));
        }
        let control = default_control(&mind, &[]);

        let beat_mode = match req_in.beat_mode {
            BeatMode::Silent => BeatMode::Silent,
            BeatMode::Continue => BeatMode::Continue,
            _ => BeatMode::Proactive,
        };
        let visual = VisualInput {
            photos: Vec::new(),
            camera: req_in.attach_camera,
            screen: req_in.attach_screen,
            requested: false,
            seen: Vec::new(),
        };
        let images = visual.images(&self.world, now);
        let trigger_note =
            (!req_in.trigger_note.trim().is_empty()).then_some(req_in.trigger_note.as_str());

        let assembled = loop {
            let candidate = self.assemble_turn_request(
                &mut snap,
                AssembleTurnInput {
                    turn: &turn,
                    beat_mode,
                    trigger_note,
                    visual: &visual,
                    images: images.clone(),
                    read_only_speculative: false,
                },
            );
            let mut st = self.state.lock();
            owner.check()?;
            if !Arc::ptr_eq(&st.owner, owner) {
                bail!("stale character activation during proactive preparation");
            }
            if st.epoch_mutation_seq == snap.base_epoch_mutation_seq {
                st.epoch = snap.epoch;
                st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
                st.route = route;
                st.active_cancel = Some(Arc::clone(&turn.cancel));
                st.active_turn_id = Some(turn.id);
                st.last_turn_at = now;
                break candidate;
            }
            snap = TurnSnapshot {
                mind: Arc::clone(&st.mind),
                epoch: st.epoch.clone(),
                base_epoch_mutation_seq: st.epoch_mutation_seq,
                owner_epoch: owner.character_activation_epoch,
                route: st.route.clone(),
            };
        };
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("her_lang".into(), json!(assembled.her_lang.code()));
        }

        Ok(PreparedTurn {
            owner: Arc::clone(owner),
            mind,
            req: assembled.req,
            turn,
            control,
            beat_mode,
            her_lang: assembled.her_lang,
            his_lang: assembled.his_lang,
            body_limits: assembled.body_limits,
            user_event_id: None,
            current_user_content: assembled.current_user_content,
            emitted_revisions: assembled.emitted_revisions,
            emitted_memory_ids: assembled.emitted_memory_ids,
            surfaced_spatiotemporal: assembled.surfaced_spatiotemporal,
            pending_care: req_in.pending_care,
            due_thread_id: req_in.due_thread_id,
            approx_total_tokens: assembled.approx_total_tokens,
            is_proactive: true,
        })
    }

    fn cancel_pending_body_sfx(&self) {
        if let Some(cb) = self.clinging_breath.read().as_ref() {
            cb.cancel_body_sfx();
        }
    }

    fn apply_body_directive(&self, input: BodyDirectiveInput<'_>) {
        let BodyDirectiveInput {
            mind,
            turn,
            body,
            body_limits,
            first_body,
        } = input;
        let policy = PreferencePolicy::from_db(&mind.db);
        let str_field = |k: &str| {
            body.get(k)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let tone = str_field("tone").unwrap_or_default();
        let mood = str_field("mood").unwrap_or_default();
        let pace = str_field("pace");
        let whisper_tail = body.get("whisper_tail").and_then(Value::as_bool);
        let daily_no_body = body_limits.first_meeting
            || (!body_limits.doll_carrier && !body_limits.audio_intimate);
        let plan_in = BodyPlanInput {
            head: str_field("head"),
            lr: str_field("lr"),
            sector: str_field("sector"),
            hand: str_field("hand"),
            hand_act: str_field("hand_act"),
            oral: str_field("oral"),
            contact: str_field("contact"),
            tone: (!tone.is_empty()).then(|| tone.clone()),
            pace: pace.clone(),
            whisper_tail,
            pursue: str_field("pursue"),
            emotion: (!mood.is_empty()).then(|| mood.clone()),
            heartbeat_intensity: None,
            heartbeat_bpm: None,
            heartbeat_seconds: None,
            hold: body.get("hold").and_then(Value::as_bool).unwrap_or(false),
            adjusted: false,
            daily_no_body,
            doll_carrier: body_limits.doll_carrier,
            user_height_cm: 170.0,
            ..BodyPlanInput::default()
        };
        let motion = {
            let mut st = self.state.lock();
            st.presence.doll_carrier = body_limits.doll_carrier;
            st.presence.apply_plan(&plan_in, first_body)
        };
        let has_sfx = motion.oral != "none"
            || motion.hand_action != "none"
            || motion.contact != "none"
            || motion.head != motion.from
            || motion.pursue.as_deref() == Some("chase");
        let dispatched_pre_utterance_sfx = if has_sfx {
            if let Some(cb) = self.clinging_breath.read().as_ref() {
                let vdir = {
                    let v = self.voice_out.voice_dir();
                    (!v.trim().is_empty()).then(|| PathBuf::from(v))
                };
                cb.enqueue_body_sfx(motion.clone(), vdir, turn.route());
                true
            } else {
                false
            }
        } else {
            false
        };
        let now = unix_now();
        let stage = RelationshipState::load(&mind.db)
            .effective_stage(policy.relationship_stage_override);
        let sustained_emotions = mind
            .emotions
            .values_for_stage_with_tz(stage, Some(now), mind.tz.local_minus_utc());
        let mut motion_json = serde_json::to_value(&motion).ok();
        if let Some(Value::Object(ref mut obj)) = motion_json {
            if !mood.is_empty() {
                obj.insert("mood".into(), json!(mood));
            }
            if let Some(ref p) = pace {
                obj.insert("pace".into(), json!(p));
            }
            if let Some(wt) = whisper_tail {
                obj.insert("whisper_tail".into(), json!(wt));
            }
            if !sustained_emotions.is_empty() {
                obj.insert("sustained_emotions".into(), json!(sustained_emotions));
            }
            // Single owner per foley action: when `ClingingBreathPlayer` already owns pre-utterance
            // body SFX for this turn, strip one-shot `actions` so `VoiceRenderer` never replays them.
            if dispatched_pre_utterance_sfx {
                obj.insert("actions".into(), json!([]));
            }
        }
        let sleep_mode = body
            .get("sleep_mode")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_asmr = matches!(motion.voice.as_str(), "whisper" | "aroused")
            || motion.head == "ear"
            || sleep_mode;

        self.voice_out.update_tts_options(turn.id, |opts| {
            opts.motion = motion_json.clone();
            opts.side = motion.side.clone();
            opts.asmr_mode = opts.asmr_mode || is_asmr;
            // Keep `opts.emotion` as the sustained turn emotion (`control.tts_emotion`) so
            // `motion["mood"]` + `motion["sustained_emotions"]` drive the 0.75/0.25 blend cleanly.
            if motion.voice == "aroused" {
                opts.emotion = "aroused".into();
            } else if motion.voice == "whisper" || sleep_mode {
                opts.emotion = "gentle".into();
            }
            if is_asmr {
                opts.closeness = Some(opts.closeness.unwrap_or(0.92).max(0.88));
            }
        });

        if sleep_mode {
            if let Some(runner) = self.sleep_runner.read().as_ref() {
                runner.ambience.set_playing(true);
                runner.ensure_playing();
            }
        }

        let posture = match motion.head.as_str() {
            "lie_beside" | "far_lie" => PostureKind::Lying,
            "kneel" | "above" => PostureKind::Standing,
            _ => PostureKind::Sitting,
        };
        self.world.record_her_body(HerBodyStateInput {
            posture,
            pose: motion.head.clone(),
            at: unix_now(),
        });
    }

    fn finalize_interrupted_turn(&self, input: InterruptedTurnInput<'_>) -> TurnOutcome {
        self.cancel_pending_body_sfx();
        if input.sink_started {
            self.voice_out.abort(input.turn);
        }
        let (heard_from_voice, unspoken_from_voice) =
            self.voice_out.heard_and_unspoken(input.turn.id);
        let actually_heard = if !heard_from_voice.is_empty()
            && (input.planned_spoken.starts_with(&heard_from_voice)
                || input.planned_spoken.contains(&heard_from_voice))
        {
            heard_from_voice
        } else {
            String::new()
        };
        let unspoken_remainder = if !unspoken_from_voice.is_empty() {
            unspoken_from_voice
        } else {
            input
                .planned_spoken
                .strip_prefix(&actually_heard)
                .unwrap_or(input.planned_spoken)
                .trim()
                .to_string()
        };

        let now = unix_now();
        // Only commit interrupted delivery if the character activation is still current.
        if let Ok(_commit_permit) = input.owner.commit() {
            input
                .brain
                .commit_delivered_text(input.planned_spoken, &actually_heard);
            self.record_interrupted_thought(
                input.owner,
                input.turn.id,
                actually_heard.clone(),
                unspoken_remainder,
                now,
            );
            let already_linked = self
                .voice_out
                .playback(input.turn.id)
                .is_some_and(|pb| !pb.lock().confirmed_text().is_empty());
            if !actually_heard.trim().is_empty() && !already_linked {
                let mut self_meta = serde_json::Map::new();
                self_meta.insert("turn_id".into(), json!(input.turn.id));
                self_meta.insert("interrupted".into(), json!(true));
                self_meta.insert("played".into(), json!("interrupted"));
                self_meta.insert("audio_status".into(), json!("partial"));
                if input.is_proactive {
                    self_meta.insert("proactive".into(), json!(true));
                }
                let _ = input.mind.db.add_event(
                    "self",
                    &actually_heard,
                    "self",
                    Some(now),
                    self_meta,
                );
            }
        }
        self.outputs.abort_all(input.turn.id);
        let _ = self.outputs.emit_all(&ExpressionEvent::TurnAborted {
            turn_id: input.turn.id,
            reason: "interrupted".into(),
        });
        TurnOutcome {
            route: input.turn.route(),
            turn_id: input.turn.id,
            kind: input.turn.kind.clone(),
            reason: input.turn.reason.clone(),
            reply: actually_heard,
            follow_beat: None,
            played: "interrupted".into(),
            emotion: String::new(),
            voice_allowed: false,
            interrupted: true,
            has_addon: input.turn.route().channel == "addon",
            listen_result: None,
            act_result: None,
        }
    }

    fn execute_turn_stream(&self, prep: PreparedTurn) -> Result<TurnOutcome> {
        let PreparedTurn {
            owner,
            mind,
            req,
            turn,
            control,
            beat_mode,
            her_lang,
            his_lang,
            body_limits,
            user_event_id,
            current_user_content,
            emitted_revisions,
            emitted_memory_ids,
            surfaced_spatiotemporal,
            pending_care,
            due_thread_id,
            approx_total_tokens,
            is_proactive,
        } = prep;

        // Keep st.active_cancel & st.active_turn_id alive across stream_turn AND follow_beat
        // (Beat-1 drain + pause_ms sleep + beat-2 delivery), clearing via RAII on early exit or
        // right before voice_out.end(&turn).
        let active_turn_guard = ActiveTurnGuard {
            state: &self.state,
            turn_id: turn.id,
        };
        let _phase_guard = MindPhaseGuard::enter(&self.mind_phase, MindPhase::Thinking);

        let brain = self.brain();
        let _fg_guard = brain.register_foreground_guard();
        let needs_subtitle_translation = his_lang != Lang::Ja;

        let destination = if turn.route().is_mobile() { "mobile" } else { "desktop" };
        crate::engines::timing::mark(turn.id, "route", destination);
        crate::engines::timing::mark(turn.id, "speech", "");
        let sink_started = turn.voice && self.voice_out.begin(&turn, &control);
        let is_voiced = sink_started && self.voice_out.is_turn_voiced(turn.id);

        let _ = self.outputs.emit_all(&ExpressionEvent::TurnStarted {
            turn_id: turn.id,
            emotion: control.tts_emotion.clone(),
            route_channel: turn.route().channel,
            route_session: turn.route().session,
            voiced: is_voiced,
        });

        let mut decoder = wife_mind::protocol::SpeechContract::from_beat_mode(
            beat_mode,
            wife_mind::protocol::SpeechContractOptions {
                mobile: turn.route().is_mobile(),
                allow_body: true,
                body_limits,
            },
        )
        .decoder(control.clone());

        let mut raw_stream = String::new();
        let mut streamed_voice = String::new();
        let mut emitted_thought = false;
        let mut first_body = true;
        let mut voice_kana_committed = false;

        let mut receive = |piece: &str| {
            if raw_stream.is_empty() && !piece.is_empty() {
                crate::engines::timing::mark(turn.id, "model_piece", "");
            }
            raw_stream.push_str(piece);
            if let Ok(events) = decoder.feed(piece) {
                for ev in events {
                    if streamed_voice.is_empty()
                        && matches!(&ev, DecoderEvent::Voice(s) if !s.is_empty())
                    {
                        crate::engines::timing::mark(turn.id, "content", "");
                    }
                    match ev {
                        DecoderEvent::InnerThought(thought_text) => {
                            if !thought_text.trim().is_empty() {
                                emitted_thought = true;
                                let _ = self.outputs.emit_all(&ExpressionEvent::ThoughtDelta {
                                    turn_id: turn.id,
                                    text: thought_text,
                                });
                            }
                        }
                        DecoderEvent::Body(body_map) => {
                            self.apply_body_directive(BodyDirectiveInput {
                                mind: &mind,
                                turn: &turn,
                                body: &body_map,
                                body_limits,
                                first_body,
                            });
                            first_body = false;
                        }
                        DecoderEvent::Voice(delta) => {
                            streamed_voice.push_str(&delta);
                            if sink_started {
                                self.voice_out.stage_voice_for_kana(&turn, &delta);
                            }
                            if !needs_subtitle_translation {
                                let _ = self.outputs.emit_all(&ExpressionEvent::ReplyDelta {
                                    turn_id: turn.id,
                                    text: delta,
                                    voiced: is_voiced,
                                    follow_beat: false,
                                });
                            }
                        }
                        DecoderEvent::VoiceKana(kana) => {
                            if sink_started && !voice_kana_committed {
                                voice_kana_committed = true;
                                self.voice_out.commit_voice_with_kana(
                                    &turn,
                                    &streamed_voice,
                                    Some(&kana),
                                );
                            }
                        }
                        DecoderEvent::VoiceKanaAbsent | DecoderEvent::FollowBegin => {
                            if sink_started
                                && !voice_kana_committed
                                && !streamed_voice.trim().is_empty()
                            {
                                voice_kana_committed = true;
                                self.voice_out.commit_voice_with_kana(&turn, &streamed_voice, None);
                            }
                        }
                        DecoderEvent::Control(_) | DecoderEvent::VoiceEnd => {}
                    }
                }
            }
        };
        let stream_res = crate::engines::timing::with_model_turn(turn.id, || {
            brain.stream_turn(&req, &turn.cancel, &mut receive)
        });

        if turn.cancel.load(Ordering::Acquire) || !owner.is_current() {
            return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                owner: &owner,
                mind: &mind,
                brain: &brain,
                turn: &turn,
                sink_started,
                planned_spoken: &streamed_voice,
                is_proactive,
            }));
        }

        if let Err(err) = stream_res {
            self.cancel_pending_body_sfx();
            if sink_started {
                self.voice_out.abort(&turn);
            }
            let _ = self.outputs.emit_all(&ExpressionEvent::TurnAborted {
                turn_id: turn.id,
                reason: err.clone(),
            });
            bail!("brain stream_turn failed: {err}");
        }

        // ZERO silent swallowing of decoder.finish() errors: malformed protocol output MUST return Err!
        let decoded = match decoder.finish() {
            Ok(d) => d,
            Err(e) => {
                self.cancel_pending_body_sfx();
                if sink_started {
                    self.voice_out.abort(&turn);
                }
                let _ = self.outputs.emit_all(&ExpressionEvent::TurnAborted {
                    turn_id: turn.id,
                    reason: format!("protocol_decode_failed: {e}"),
                });
                bail!("protocol decode failed ({e})");
            }
        };

        if !emitted_thought {
            if let Some(th) = decoded
                .thought
                .get("inner_thought")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let _ = self.outputs.emit_all(&ExpressionEvent::ThoughtDelta {
                    turn_id: turn.id,
                    text: th.to_string(),
                });
            }
        }

        let main_spoken = {
            let u = decoded.utterance().trim();
            if !u.is_empty() {
                u.to_string()
            } else {
                streamed_voice
            }
        };

        if sink_started && !voice_kana_committed && !main_spoken.trim().is_empty() {
            self.voice_out.commit_voice_with_kana(
                &turn,
                &main_spoken,
                decoded.voice_kana.as_deref(),
            );
        }

        // Handle optional follow_beat when BeatMode::Double is active:
        // set_follow_beat -> open_beat_gap (drains beat 1 + pre-synthesizes beat 2) ->
        // interruptible pause_ms sleep -> begin_follow_beat -> deliver_follow_beat!
        // `active_turn_guard` keeps `st.active_cancel` & `st.active_turn_id` alive throughout!
        let mut follow_beat_text: Option<String> = None;
        if let Some(fb) = decoded.follow_beat.as_ref() {
            let pause_ms = fb.get("pause_ms").and_then(Value::as_u64).unwrap_or(650);
            if let Some(tail) = fb
                .get("voice")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            {
                let planned_with_follow = if !main_spoken.is_empty() {
                    format!("{main_spoken}\n{tail}")
                } else {
                    tail.clone()
                };
                if sink_started {
                    self.mind_phase.store(MindPhase::BeatGap);
                    self.voice_out
                        .set_follow_beat(turn.id, pause_ms, &tail, Some(tail.as_str()));
                    self.voice_out
                        .set_follow_beat_kana(turn.id, decoded.follow_voice_kana());
                    if !self.voice_out.open_beat_gap(turn.id)
                        || turn.cancel.load(Ordering::Acquire)
                        || !owner.is_current()
                    {
                        turn.cancel.store(true, Ordering::Release);
                        return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                            owner: &owner,
                            mind: &mind,
                            brain: &brain,
                            turn: &turn,
                            sink_started,
                            planned_spoken: &planned_with_follow,
                            is_proactive,
                        }));
                    }
                    let deadline = std::time::Instant::now()
                        + std::time::Duration::from_millis(pause_ms.min(5000));
                    while std::time::Instant::now() < deadline {
                        if turn.cancel.load(Ordering::Acquire) || !owner.is_current() {
                            return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                                owner: &owner,
                                mind: &mind,
                                brain: &brain,
                                turn: &turn,
                                sink_started,
                                planned_spoken: &planned_with_follow,
                                is_proactive,
                            }));
                        }
                        let rem = deadline.saturating_duration_since(std::time::Instant::now());
                        std::thread::sleep(rem.min(std::time::Duration::from_millis(15)));
                    }
                    if turn.cancel.load(Ordering::Acquire) || !owner.is_current() {
                        return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                            owner: &owner,
                            mind: &mind,
                            brain: &brain,
                            turn: &turn,
                            sink_started,
                            planned_spoken: &planned_with_follow,
                            is_proactive,
                        }));
                    }
                    self.voice_out.begin_follow_beat(turn.id, pause_ms);
                    self.voice_out.deliver_follow_beat(&turn, &tail);
                    self.mind_phase.store(MindPhase::Speaking);
                } else if turn.cancel.load(Ordering::Acquire) || !owner.is_current() {
                    return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                        owner: &owner,
                        mind: &mind,
                        brain: &brain,
                        turn: &turn,
                        sink_started,
                        planned_spoken: &planned_with_follow,
                        is_proactive,
                    }));
                }
                if turn.cancel.load(Ordering::Acquire) || !owner.is_current() {
                    return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                        owner: &owner,
                        mind: &mind,
                        brain: &brain,
                        turn: &turn,
                        sink_started,
                        planned_spoken: &planned_with_follow,
                        is_proactive,
                    }));
                }
                if !needs_subtitle_translation {
                    let _ = self.outputs.emit_all(&ExpressionEvent::ReplyDelta {
                        turn_id: turn.id,
                        text: format!("\n{tail}"),
                        voiced: is_voiced,
                        follow_beat: true,
                    });
                }
                follow_beat_text = Some(tail);
            }
        }

        let full_spoken = match follow_beat_text.as_deref() {
            Some(fb) if !fb.is_empty() && !main_spoken.is_empty() => format!("{main_spoken}\n{fb}"),
            Some(fb) if !fb.is_empty() => fb.to_string(),
            _ => main_spoken.clone(),
        };

        if turn.cancel.load(Ordering::Acquire) || !owner.is_current() {
            return Ok(self.finalize_interrupted_turn(InterruptedTurnInput {
                owner: &owner,
                mind: &mind,
                brain: &brain,
                turn: &turn,
                sink_started,
                planned_spoken: &full_spoken,
                is_proactive,
            }));
        }

        active_turn_guard.clear();

        // Bilingual Route-B subtitle translation (`her_lang != his_lang`).
        let mut delivered_display = full_spoken.clone();
        let async_bilingual_pending =
            needs_subtitle_translation && !full_spoken.trim().is_empty() && !self.post_turn.is_sync_mode();
        if needs_subtitle_translation && !full_spoken.trim().is_empty() && self.post_turn.is_sync_mode() {
            let translated = self.run_bilingual_subtitle_translation(&BilingualSubtitleJob {
                owner: &owner,
                mind: &mind,
                brain: &brain,
                turn: &turn,
                her_lang,
                his_lang,
                voice_text: &full_spoken,
                voiced: is_voiced,
            });
            if let Some(sub) = translated {
                delivered_display = sub;
            }
        }

        let now = unix_now();
        let has_spoken_output = beat_mode != BeatMode::Silent && !delivered_display.trim().is_empty();
        let playback_handle = is_voiced
            .then(|| self.voice_out.playback(turn.id))
            .flatten();

        let played_status = if is_voiced && has_spoken_output && playback_handle.is_some() {
            let pb = playback_handle.unwrap();
            let _commit_permit = owner.commit()?;
            let mut first_meta = serde_json::Map::new();
            first_meta.insert("turn_id".into(), json!(turn.id));
            first_meta.insert("played".into(), json!("queued"));
            first_meta.insert("audio_status".into(), json!("queued"));
            if is_proactive {
                first_meta.insert("proactive".into(), json!(true));
            }
            if delivered_display != full_spoken {
                first_meta.insert("her_text".into(), json!(main_spoken));
            }
            let first_text = if follow_beat_text.is_some() && delivered_display == full_spoken {
                main_spoken.as_str()
            } else {
                delivered_display.as_str()
            };
            let first_eid = mind
                .db
                .add_event("output", first_text, "self", Some(now), first_meta)
                .ok();
            let tail_eid = if let Some(ref tail) = follow_beat_text {
                let mut tail_meta = serde_json::Map::new();
                tail_meta.insert("turn_id".into(), json!(turn.id));
                tail_meta.insert("played".into(), json!("queued"));
                tail_meta.insert("audio_status".into(), json!("queued"));
                tail_meta.insert("follow_beat".into(), json!(true));
                if is_proactive {
                    tail_meta.insert("proactive".into(), json!(true));
                }
                mind.db
                    .add_event("output", tail, "self", Some(now), tail_meta)
                    .ok()
            } else {
                None
            };

            let commit = Arc::new(PendingDeliveryCommit {
                owner: Arc::clone(&owner),
                mind: Arc::clone(&mind),
                brain: Arc::clone(&brain),
                state: Arc::clone(&self.state),
                world: Arc::clone(&self.world),
                external_attention: Arc::clone(&self.external_attention),
                livekit_turn: self.livekit_turn.read().clone(),
                epoch_counter: Arc::clone(&self.epoch_counter),
                post_turn: self.post_turn.clone(),
                tools: Arc::clone(&self.tools.read()),
                tool_ctx: self.tool_ctx.read().clone(),
                outputs: Arc::clone(&self.outputs),
                his_lang,
                turn_id: turn.id,
                user_event_id,
                user_text: turn.text.clone(),
                full_spoken: full_spoken.clone(),
                raw_stream: raw_stream.clone(),
                current_user_content: current_user_content.clone(),
                emitted_revisions: emitted_revisions.clone(),
                emitted_memory_ids: emitted_memory_ids.clone(),
                surfaced_spatiotemporal: surfaced_spatiotemporal.clone(),
                pending_care: pending_care.clone(),
                due_thread_id,
                approx_total_tokens,
                is_proactive,
                first_event_id: first_eid,
                now,
                progress: Mutex::new(DeliveryCommitState {
                    committed_epoch: false,
                    consumed_cooldowns: false,
                    scheduled_post_turn: false,
                    rolled_back_zero_heard: false,
                    committed_len: 0,
                }),
            });
            let commit_cb = Arc::clone(&commit);
            let immediate_settlement = {
                let mut guard = pb.lock();
                if let Some(eid) = first_eid {
                    guard.link(Arc::clone(&mind.db), eid, false);
                }
                if let Some(eid) = tail_eid {
                    guard.link(Arc::clone(&mind.db), eid, true);
                }
                guard.on_settle(Arc::new(move |s| commit_cb.apply(s)))
            };
            drop(_commit_permit);
            if let Some(s) = immediate_settlement {
                commit.apply(s);
            }
            if sink_started {
                self.voice_out.end(&turn);
            }
            self.voice_out.playback_state(turn.id).to_string()
        } else {
            if sink_started {
                self.voice_out.end(&turn);
            }
            if has_spoken_output {
                let _commit_permit = owner.commit()?;
                let mut self_meta = serde_json::Map::new();
                self_meta.insert("turn_id".into(), json!(turn.id));
                self_meta.insert("played".into(), json!("text"));
                self_meta.insert("text_delivered".into(), json!(true));
                if delivered_display != full_spoken {
                    self_meta.insert("her_text".into(), json!(full_spoken));
                }
                if is_proactive {
                    self_meta.insert("proactive".into(), json!(true));
                }
                let self_event_id = mind
                    .db
                    .add_event("self", &delivered_display, "self", Some(now), self_meta)
                    .ok();
                if let Some(ref lk) = *self.livekit_turn.read() {
                    lk.set_last_assistant_utterance(Some(&full_spoken));
                }
                let expired_thought = {
                    let mut st = self.state.lock();
                    if Arc::ptr_eq(&st.owner, &owner)
                        && st
                            .interrupted_thought
                            .as_ref()
                            .is_some_and(|t| t.remaining_turns == 0)
                    {
                        st.interrupted_thought = None;
                        true
                    } else {
                        false
                    }
                };
                if expired_thought {
                    self.world.clear_slot(SlotId::InterruptedUnsaid);
                }
                for (domain, key) in surfaced_spatiotemporal {
                    self.world.spatiotemporal().mark_delivered(domain, &key, now);
                }
                if is_proactive {
                    self.external_attention.record_proactive_wake(now);
                }
                if let Some(ref care) = pending_care {
                    let tz_offset = mind.tz.local_minus_utc();
                    daily_slices::mark_care_followed_up(&mind.db, care, now, tz_offset);
                }
                if let Some(tid) = due_thread_id {
                    mind.threads.mark_asked(&[tid], Some(now));
                }
                let need_archive_prep = {
                    let mut st = self.state.lock();
                    if !Arc::ptr_eq(&st.owner, &owner) {
                        false
                    } else {
                        for (slot_id, rev) in emitted_revisions {
                            st.epoch.record_emitted_rev(slot_id, rev);
                        }
                        st.epoch.mark_memories_injected(&emitted_memory_ids);
                        let is_epoch_head = st.epoch.turns.is_empty();
                        st.epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
                            event_id: self_event_id,
                            ts: now,
                            user_msg_content: current_user_content,
                            assistant_raw_json: raw_stream.clone(),
                            memory_ids: emitted_memory_ids,
                            approx_tokens: (turn.text.len() + raw_stream.len()) / 4 + 16,
                            is_topic_boundary: false,
                            is_epoch_head,
                        }));
                        if st
                            .epoch
                            .try_commit_pending_to_db(&mind.db, false, approx_total_tokens)
                            .is_some()
                        {
                            self.epoch_counter
                                .store(st.epoch.epoch_id.max(1), Ordering::Release);
                        }
                        st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
                        st.epoch.save_to_db(&mind.db);
                        let prep =
                            !st.archiving && st.epoch.should_prepare_archive(approx_total_tokens);
                        if prep {
                            st.archiving = true;
                        }
                        prep
                    }
                };
                if need_archive_prep {
                    self.schedule_epoch_compaction(Arc::clone(&owner), Arc::clone(&mind), now);
                }
                if !is_proactive {
                    self.schedule_post_turn(PostTurnPayload {
                        owner: Arc::clone(&owner),
                        mind: Arc::clone(&mind),
                        turn_id: turn.id,
                        user_event_id,
                        user_text: turn.text.clone(),
                        her_reply: delivered_display.clone(),
                        now,
                    });
                }
                "text".to_string()
            } else if beat_mode == BeatMode::Silent {
                "silent".to_string()
            } else {
                String::new()
            }
        };

        // Emit TurnEnded BEFORE async bilingual subtitle so AddonOutputSink can coalesce cleanly.
        let route_snap = turn.route();
        let _ = self.outputs.emit_all(&ExpressionEvent::TurnEnded {
            turn_id: turn.id,
            delivered_text: delivered_display.clone(),
            voiced: is_voiced,
            emotion: control.tts_emotion.clone(),
            proactive: is_proactive,
            route_channel: route_snap.channel,
            route_session: route_snap.session,
            subtitle_pending: async_bilingual_pending,
        });

        if async_bilingual_pending {
            let _ = self.run_bilingual_subtitle_translation(&BilingualSubtitleJob {
                owner: &owner,
                mind: &mind,
                brain: &brain,
                turn: &turn,
                her_lang,
                his_lang,
                voice_text: &full_spoken,
                voiced: is_voiced,
            });
        }

        let outcome = TurnOutcome {
            route: turn.route(),
            turn_id: turn.id,
            kind: turn.kind.clone(),
            reason: turn.reason.clone(),
            reply: delivered_display,
            follow_beat: follow_beat_text,
            played: played_status,
            emotion: control.tts_emotion.clone(),
            voice_allowed: self.voice_out.may_synthesize(Some(turn.id)),
            interrupted: false,
            has_addon: turn.route().channel == "addon",
            listen_result: None,
            act_result: None,
        };
        if !is_proactive {
            if let Some(eid) = user_event_id {
                if let Ok(_commit_permit) = owner.commit() {
                    if let Ok(encoded) = serde_json::to_string(&outcome) {
                        let _ = mind.db.complete_message(eid, &encoded);
                    }
                }
            }
        }

        Ok(outcome)
    }

    fn run_bilingual_subtitle_translation(
        &self,
        job: &BilingualSubtitleJob<'_>,
    ) -> Option<String> {
        let BilingualSubtitleJob {
            owner,
            mind,
            brain,
            turn,
            her_lang,
            his_lang,
            voice_text,
            voiced,
        } = *job;
        let locale_ctx = LocaleContext::new(her_lang, his_lang);
        let sub_req = Self::build_subtitle_request_with_locale(&SubtitleRequestInput {
            locale_ctx: &locale_ctx,
            her_lang,
            his_lang,
            role_name: &mind.character.name,
            role_address: &mind.character.address,
            recent_ctx: &[],
            voice_text,
            cloud_scope: None,
        });
        let owner_c = Arc::clone(owner);
        let brain_c = Arc::clone(brain);
        let outputs_c = Arc::clone(&self.outputs);
        let voice_out_c = Arc::clone(&self.voice_out);
        let cancel_c = Arc::clone(&turn.cancel);
        let turn_id = turn.id;
        let orig = voice_text.to_string();

        if self.post_turn.is_sync_mode() {
            if !owner_c.is_current() {
                return None;
            }
            let raw = brain_c.subtitle_call(&sub_req, &cancel_c).ok()?;
            if !owner_c.is_current() {
                return None;
            }
            let sub = wife_mind::protocol::task_object(&raw)
                .and_then(|v| v.get("subtitle").and_then(Value::as_str).map(str::to_string))?;
            if !sub.trim().is_empty() {
                let _ = outputs_c.emit_all(&ExpressionEvent::SubtitleDelta {
                    turn_id,
                    text: sub.clone(),
                    voiced,
                    is_final: false,
                });
                voice_out_c.complete_translation(
                    TranslationCommit {
                        turn_id,
                        follow_beat: false,
                        pause_ms: 0,
                        original: &orig,
                        subtitle: Some(&sub),
                    },
                    &cancel_c,
                );
                return Some(sub);
            }
            return None;
        }

        // Non-blocking async bilingual subtitle translation in live mode.
        self.post_turn.submit(move || {
            if !owner_c.is_current() {
                return;
            }
            let translated = brain_c
                .subtitle_call(&sub_req, &cancel_c)
                .ok()
                .and_then(|raw| {
                    wife_mind::protocol::task_object(&raw).and_then(|v| {
                        v.get("subtitle")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                    })
                });
            if cancel_c.load(Ordering::Acquire) || !owner_c.is_current() {
                return;
            }
            let final_text = translated.clone().unwrap_or_else(|| orig.clone());
            let _ = outputs_c.emit_all(&ExpressionEvent::SubtitleDelta {
                turn_id,
                text: final_text,
                voiced,
                is_final: true,
            });
            voice_out_c.complete_translation(
                TranslationCommit {
                    turn_id,
                    follow_beat: false,
                    pause_ms: 0,
                    original: &orig,
                    subtitle: translated.as_deref(),
                },
                &cancel_c,
            );
        });
        None
    }

    fn schedule_epoch_compaction(&self, owner: Arc<Activation>, mind: Arc<Mind>, now: f64) {
        schedule_epoch_compaction_with(EpochCompactionJob {
            owner,
            mind,
            brain: self.brain(),
            state_arc: Arc::clone(&self.state),
            epoch_counter: Arc::clone(&self.epoch_counter),
            post_turn: &self.post_turn,
            his_lang: *self.his_lang.read(),
            now,
        });
    }

    fn schedule_post_turn(&self, payload: PostTurnPayload) {
        submit_post_turn_job(PostTurnJob {
            post_turn: &self.post_turn,
            brain: self.brain(),
            tools: Arc::clone(&self.tools.read()),
            tool_ctx: self.tool_ctx.read().clone(),
            outputs: Arc::clone(&self.outputs),
            world: Arc::clone(&self.world),
            his_lang: *self.his_lang.read(),
            payload,
        });
    }

    /// Execute one real `reflection` pass over unreflected dialogue (`reflection::talks` -> brain
    /// with `reflection::answer_schema()` -> `reflection::apply_output`).
    pub fn run_reflection_pass(&self, now: f64) -> Result<usize> {
        let (owner, mind) = self.active_snapshot();
        let brain = self.brain();
        let tz = mind.tz;
        let last_id = mind
            .db
            .get_kv("last_reflected_event_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let talk_groups = reflection::talks(&mind.db, last_id, now);
        if talk_groups.is_empty() {
            return Ok(0);
        }
        let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let locale_ctx = LocaleContext::new(her_lang, wife_i18n::global().his().lang());
        let her = locale_ctx.for_lang(her_lang);
        let now_anchor = format_time_anchor(now, tz);
        let mut total_kept = 0usize;
        let mut max_seen = last_id;

        for talk in talk_groups {
            if !owner.is_current() {
                return Ok(total_kept);
            }
            let talk_max = talk.iter().map(|e| e.id).max().unwrap_or(max_seen);
            if talk.len() < reflection::LEAST {
                max_seen = max_seen.max(talk_max);
                continue;
            }
            let known = reflection::known_summary(&mind.db, now);
            for (lines, his_map) in reflection::parts(&talk, tz) {
                if !owner.is_current() {
                    return Ok(total_kept);
                }
                let prompt = reflection::build_reflection_prompt(
                    &mind.character.name,
                    &mind.character.address,
                    &now_anchor,
                    &known,
                    &lines,
                );
                let req = TurnRequest {
                    cloud_scope: None,
                    messages: vec![
                        ("system".into(), reflection::system_prompt(&her)),
                        ("user".into(), prompt),
                    ],
                    schema: Some(reflection::answer_schema()),
                    max_tokens: wife_mind::brain::production_max_tokens("reflect"),
                    think: false,
                    think_budget: None,
                    sampling: SamplingParams::for_task("reflect"),
                    adapter: "reflect".into(),
                    control_vectors: Vec::new(),
                    task_id: "reflect".into(),
                    images: Vec::new(),
                    epoch_checkpoint_id: None,
                    assistant_prefill: None,
                };
                if let Ok(raw) = brain.adapter_call(&req, &owner.cancelled) {
                    let Ok(_commit) = owner.commit() else {
                        return Ok(total_kept);
                    };
                    if let Some(parsed) = wife_mind::protocol::task_object(&raw) {
                        if let Some(kept) = reflection::apply_output(&ApplyReflectionRequest {
                            db: &mind.db,
                            memory: &mind.memory,
                            threads: &mind.threads,
                            tz_offset_secs: tz.local_minus_utc(),
                            parsed: &parsed,
                            his: &his_map,
                            fallback_emotion_name: mind.emotions.voice(Some(now)),
                        }) {
                            total_kept += kept;
                        }
                    }
                }
            }
            max_seen = max_seen.max(talk_max);
        }
        if max_seen > last_id {
            if let Ok(_commit) = owner.commit() {
                mind.db.set_kv("last_reflected_event_id", &json!(max_seen));
            }
        }
        Ok(total_kept)
    }

    /// Execute one real `profile` understanding pass (`build_profile_pass1_prompt_with_limits` ->
    /// brain with `profile_ops_schema()` -> `ProfilePass1Batch::apply_with_locale`).
    pub fn run_profile_pass(&self, now: f64) -> Result<usize> {
        let (owner, mind) = self.active_snapshot();
        let brain = self.brain();
        let tz = mind.tz;
        let since_event_id = mind
            .db
            .get_kv("profile_last_event_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let since_mem_at = mind
            .db
            .get_kv("profile_last_mem_at")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let since_mem_id = mind
            .db
            .get_kv("profile_last_mem_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);

        let Some(batch) = reflection::build_profile_pass1_prompt_with_limits(&ProfilePromptRequest {
            db: &mind.db,
            tz,
            char_name: &mind.character.name,
            char_address: &mind.character.address,
            since_event_id,
            since_mem_at,
            since_mem_id,
            now,
            events_limit: 40,
            memories_limit: 24,
            char_budget: 6000,
        }) else {
            return Ok(0);
        };
        if batch.events_count == 0 && batch.memories_count == 0 {
            return Ok(0);
        }

        let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let locale_ctx = LocaleContext::new(her_lang, wife_i18n::global().his().lang());
        let her = locale_ctx.for_lang(her_lang);
        let policy = PreferencePolicy::from_db(&mind.db);
        let stage = RelationshipState::load(&mind.db)
            .effective_stage(policy.relationship_stage_override);

        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![
                ("system".into(), reflection::profile_single_pass_prompt(&her)),
                ("user".into(), batch.prompt.clone()),
            ],
            schema: Some(reflection::profile_ops_schema()),
            max_tokens: wife_mind::brain::production_max_tokens("profile"),
            think: false,
            think_budget: None,
            sampling: SamplingParams::for_task("profile"),
            adapter: "profile".into(),
            control_vectors: Vec::new(),
            task_id: "profile".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = brain
            .adapter_call(&req, &owner.cancelled)
            .map_err(|e| anyhow!("profile call failed: {e}"))?;
        let Ok(_commit) = owner.commit() else {
            return Ok(0);
        };
        let Some(parsed) = wife_mind::protocol::task_object(&raw) else {
            return Ok(0);
        };
        let applied = batch
            .apply_with_locale(&ProfileApplyRequest {
                db: &mind.db,
                memory: &mind.memory,
                her: &her,
                stage,
                parsed: &parsed,
                now,
            })
            .unwrap_or(0);
        mind.db
            .set_kv("profile_last_event_id", &json!(batch.max_event_id));
        mind.db
            .set_kv("profile_last_mem_at", &json!(batch.max_memory_at));
        mind.db
            .set_kv("profile_last_mem_id", &json!(batch.max_memory_id));
        Ok(applied)
    }

    /// Execute one real offline CLS `consolidation` pass invoking the brain with `consolidation_schema()`.
    pub fn run_consolidation_pass(
        &self,
        now: f64,
        force: bool,
    ) -> Result<Option<ConsolidationReport>> {
        let (owner, mind) = self.active_snapshot();
        let brain = self.brain();
        let Ok(_commit) = owner.commit() else {
            return Ok(None);
        };
        let report = execute_consolidation_with_brain(&ConsolidationRunInput {
            mind: &mind,
            brain: &brain,
            tz: mind.tz,
            now,
            force,
            cancel: &owner.cancelled,
        })?;
        if report.is_some() && owner.is_current() {
            let _ = mind
                .memory
                .rebuild_hot_index(owner.character_activation_epoch, Some(now));
        }
        Ok(report)
    }

    /// Real bedtime readiness evaluation stepping `BedtimeStateMachine`, updating `SlotId::SleepCompanion`,
    /// and coordinating `SleepAmbienceRunner`.
    pub fn bedtime_tick(&self, at: f64) -> BedtimePhase {
        let (mind, prev_phase, in_cooldown) = {
            let st = self.state.lock();
            (
                Arc::clone(&st.mind),
                st.bedtime.phase(),
                st.bedtime.in_cooldown(at),
            )
        };
        let local_dt = mind
            .tz
            .timestamp_opt(at as i64, 0)
            .single()
            .unwrap_or_else(|| FixedOffset::east_opt(0).unwrap().timestamp_opt(0, 0).unwrap());
        let hour = local_dt.hour() as u8;

        let charging = matches!(
            self.world.get_slot(SlotId::PhonePowerFocus, at),
            Some(SlotValue::PhonePowerFocus(
                wife_mind::slots::PhoneStateKind::Charging
            ))
        );
        let low_screen_activity = self.world.get_slot(SlotId::PhoneNight, at).is_some()
            || self.world.get_slot(SlotId::PcRhythm, at).is_none();
        let hr_calming = match self.world.get_slot(SlotId::Hr, at) {
            Some(SlotValue::Hr(wife_mind::slots::HrLevel::Calm)) => Some(true),
            Some(SlotValue::Hr(_)) => Some(false),
            _ => None,
        };
        let current_activity = match self.world.get_slot(SlotId::FgWindow, at) {
            Some(SlotValue::FgWindow { app, .. }) => app,
            _ => "idle".into(),
        };
        let signals = BedtimeSignals {
            current_phase: prev_phase,
            in_cooldown,
            hour,
            lying_still_secs: if low_screen_activity && (hour >= 22 || hour <= 5) {
                600.0
            } else {
                0.0
            },
            dark_room: hour >= 22 || hour <= 5,
            charging,
            low_screen_activity,
            hr_calming,
            user_intent: wife_mind::intuition::Immediate::Other,
            current_activity,
            user_cancelled: false,
        };

        let readiness = {
            let st = self.state.lock();
            st.bedtime.evaluate_and_step(&signals, at)
        };

        if readiness.should_start_accompanying || readiness.next_phase == BedtimePhase::Accompanying {
            self.world.record_sleep_companion(SleepCompanionState {
                mins: 0,
                sound: SleepVoiceMode::Whisper,
                phase: SleepPhaseKind::P1,
                at,
            });
            if let Some(runner) = self.sleep_runner.read().as_ref() {
                runner.ambience.set_playing(true);
                runner.ensure_playing();
            }
        } else if readiness.next_phase == BedtimePhase::AsleepQuiet {
            self.world.record_sleep_companion(SleepCompanionState {
                mins: 30,
                sound: SleepVoiceMode::Whisper,
                phase: SleepPhaseKind::P3,
                at,
            });
            if let Some(runner) = self.sleep_runner.read().as_ref() {
                runner.ambience.fade_out_over(20.0);
            }
        } else if readiness.should_cancel_with_cooldown {
            self.world.clear_slot(SlotId::SleepCompanion);
            if let Some(runner) = self.sleep_runner.read().as_ref() {
                runner.ambience.set_playing(false);
            }
        }
        readiness.next_phase
    }

    /// Synchronize explicit mobile sleep start/stop into `BedtimeStateMachine`, `LiveWorld`, and `SleepAmbienceRunner`.
    pub fn sync_mobile_sleep(&self, session: &str, active: bool, at: f64) {
        {
            let st = self.state.lock();
            if active {
                st.bedtime.enter_accompanying(at);
            } else {
                st.bedtime.cancel(at);
            }
        }
        if active {
            self.world.record_sleep_companion(SleepCompanionState {
                mins: 0,
                sound: SleepVoiceMode::Whisper,
                phase: SleepPhaseKind::P1,
                at,
            });
            if let Some(runner) = self.sleep_runner.read().as_ref() {
                runner.ambience.set_playing(true);
                runner.ensure_playing();
            }
            tracing::debug!(session, "mobile sleep companion activated");
        } else {
            self.world.clear_slot(SlotId::SleepCompanion);
            if let Some(runner) = self.sleep_runner.read().as_ref() {
                runner.ambience.set_playing(false);
            }
            tracing::debug!(session, "mobile sleep companion stopped");
        }
    }

    pub fn tz(&self) -> FixedOffset {
        self.state.lock().mind.tz
    }
}

impl Drop for ContinuousMind {
    fn drop(&mut self) {
        self.close_continuous_ticker();
    }
}

struct BusyFlagGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> BusyFlagGuard<'a> {
    fn enter(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self { flag }
    }
}

impl Drop for BusyFlagGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

struct MindPhaseGuard<'a> {
    phase: &'a AtomicMindPhase,
}

impl<'a> MindPhaseGuard<'a> {
    fn enter(phase: &'a AtomicMindPhase, initial: MindPhase) -> Self {
        phase.store(initial);
        Self { phase }
    }
}

impl Drop for MindPhaseGuard<'_> {
    fn drop(&mut self) {
        self.phase.store(MindPhase::Idle);
    }
}

fn local_day_key_for(now: f64, tz: FixedOffset) -> String {
    tz.timestamp_opt(now as i64, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| chrono::Local::now().format("%Y-%m-%d").to_string())
}

fn local_hour_for(now: f64, tz: FixedOffset) -> u8 {
    tz.timestamp_opt(now as i64, 0)
        .single()
        .map(|dt| dt.hour() as u8)
        .unwrap_or_else(|| chrono::Local::now().hour() as u8)
}

fn format_time_anchor(now: f64, tz: FixedOffset) -> String {
    tz.timestamp_opt(now as i64, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_default()
}

fn load_self_narrative(db: &wife_mind::db::Database, limit: usize) -> Vec<String> {
    let lim = limit.max(1) as i64;
    db.with_conn(|conn| {
        let Ok(mut stmt) =
            conn.prepare("SELECT text FROM narrative ORDER BY at DESC, id DESC LIMIT ?")
        else {
            return Vec::new();
        };
        let mut rows: Vec<String> = stmt
            .query_map([lim], |r| r.get::<_, String>(0))
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        rows.reverse();
        rows
    })
}

fn format_speculative_hot_memories(
    hot: &SpeculativeHotRecallResult,
    tz: FixedOffset,
    max_items: usize,
) -> Vec<(i64, String)> {
    let mut out = Vec::with_capacity(max_items);
    let mut seen = std::collections::HashSet::with_capacity(max_items);
    for ep in &hot.episodes {
        if out.len() >= max_items {
            break;
        }
        let content = ep.content.trim();
        if content.is_empty() || !seen.insert(ep.id) {
            continue;
        }
        let date_tag = tz
            .timestamp_opt(ep.updated_at as i64, 0)
            .single()
            .map(|dt| dt.format("%Y-%m-%d").to_string());
        let line = match date_tag {
            Some(d) => format!("[{d}] {content}"),
            None => content.to_string(),
        };
        out.push((ep.id, line));
    }
    for anc in &hot.anchors {
        if out.len() >= max_items {
            break;
        }
        let content = anc.content.trim();
        if content.is_empty() || !seen.insert(anc.memory_id) {
            continue;
        }
        out.push((anc.memory_id, content.to_string()));
    }
    out
}

fn collect_speculative_hot_transient_events(
    mind: &Mind,
    hot: &SpeculativeHotRecallResult,
    now: f64,
    tz_offset: i32,
) -> Vec<String> {
    let mut out = Vec::new();
    for line in daily_slices::load_today_lines(&mind.db, now, tz_offset)
        .into_iter()
        .take(6)
    {
        if !line.trim().is_empty() {
            out.push(line);
        }
    }
    for th in hot.threads.iter().take(6) {
        let summary = th.summary.trim();
        if !summary.is_empty() {
            out.push(format!("[T{}] {summary}", th.id));
        }
    }
    out
}

fn format_recalled_memories(recalled: &[Value], tz: FixedOffset) -> Vec<(i64, String)> {
    recalled
        .iter()
        .filter_map(|item| {
            let id = item.get("id").and_then(Value::as_i64).unwrap_or(0);
            let content = item
                .get("content")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())?;
            let date_tag = item
                .get("created_at")
                .or_else(|| item.get("updated_at"))
                .and_then(Value::as_f64)
                .and_then(|ts| tz.timestamp_opt(ts as i64, 0).single())
                .map(|dt| dt.format("%Y-%m-%d").to_string());
            let felt_note = item
                .get("felt_note")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let mut line = match date_tag {
                Some(d) => format!("[{d}] {content}"),
                None => content.to_string(),
            };
            if let Some(felt) = felt_note {
                line.push_str(" (");
                line.push_str(felt);
                line.push(')');
            }
            Some((id, line))
        })
        .collect()
}

fn collect_transient_events(mind: &Mind, now: f64, tz_offset: i32) -> Vec<String> {
    let mut out = Vec::new();
    for line in daily_slices::load_today_lines(&mind.db, now, tz_offset)
        .into_iter()
        .take(6)
    {
        if !line.trim().is_empty() {
            out.push(line);
        }
    }
    for th in mind.threads.open_threads_at(6, Some(now)) {
        if !th.summary.trim().is_empty() {
            out.push(format!("[T{}] {}", th.id, th.summary.trim()));
        }
    }
    if let Some(repls) = mind.db.get_kv("recent_replacements").and_then(|v| v.as_array().cloned()) {
        for item in repls.iter().rev().take(3) {
            if let (Some(prev), Some(curr)) = (
                item.get("previous").and_then(Value::as_str),
                item.get("current").and_then(Value::as_str),
            ) {
                if !prev.trim().is_empty() && !curr.trim().is_empty() {
                    out.push(format!("corrected: {} -> {}", prev.trim(), curr.trim()));
                }
            }
        }
    }
    out
}

pub fn build_declared_tools(
    tool_ctx: &ToolContext,
    policy: &PreferencePolicy,
    addon_tools: &[Value],
) -> Vec<Value> {
    let mut list = vec![
        json!({
            "name": "calculate",
            "description": "evaluate arithmetic expression",
            "parameters": {
                "type": "object",
                "required": ["expression"],
                "properties": { "expression": { "type": "string" } }
            }
        }),
        json!({
            "name": "weather",
            "description": "query local or city weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" }, "day": { "type": "string" } }
            }
        }),
    ];
    if tool_ctx.chrome_search.is_some() {
        list.push(json!({
            "name": "look_up",
            "description": "web search lookup",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": { "query": { "type": "string" } }
            }
        }));
    }
    if tool_ctx.bilibili.is_some() && policy.her_life_enabled {
        list.extend([
            json!({
                "name": "bilibili_search",
                "description": "search videos on Bilibili",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": { "query": { "type": "string" } }
                }
            }),
            json!({
                "name": "bilibili_feed",
                "description": "browse Bilibili feed",
                "parameters": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "bilibili_watch",
                "description": "inspect a Bilibili video by bvid",
                "parameters": {
                    "type": "object",
                    "required": ["bvid"],
                    "properties": { "bvid": { "type": "string" } }
                }
            }),
        ]);
    }
    if tool_ctx.her_pc.is_some() && policy.her_life_enabled && policy.her_pc_enabled {
        list.extend([
            json!({ "name": "her_pc_start", "description": "start her virtual desktop", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_stop", "description": "stop her virtual desktop", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_open", "description": "open url in her browser", "parameters": { "type": "object", "required": ["url"], "properties": { "url": { "type": "string" } } } }),
            json!({ "name": "her_pc_click", "description": "click in her browser", "parameters": { "type": "object", "required": ["x", "y"], "properties": { "x": { "type": "number" }, "y": { "type": "number" } } } }),
            json!({ "name": "her_pc_type", "description": "type text in her browser", "parameters": { "type": "object", "required": ["text"], "properties": { "text": { "type": "string" } } } }),
            json!({ "name": "her_pc_key", "description": "press key in her browser", "parameters": { "type": "object", "required": ["key"], "properties": { "key": { "type": "string" } } } }),
            json!({ "name": "her_pc_describe", "description": "describe her browser view", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_view", "description": "view her browser page", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_screenshot", "description": "capture her browser screenshot", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_status", "description": "check her browser status", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "show_her_window", "description": "show her window preview", "parameters": { "type": "object", "properties": { "window_id": { "type": "string" } } } }),
        ]);
    }
    if tool_ctx.her_sandbox.is_some() && policy.her_life_enabled && policy.her_pc_enabled {
        list.extend([
            json!({ "name": "her_box_start", "description": "start her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_stop", "description": "stop her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_park", "description": "park her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_show", "description": "show her sandbox window", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_describe", "description": "describe her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_screenshot", "description": "screenshot her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_status", "description": "check her sandbox status", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_open", "description": "open app in her sandbox", "parameters": { "type": "object", "properties": { "app": { "type": "string" } } } }),
            json!({ "name": "her_box_install", "description": "install package in her sandbox", "parameters": { "type": "object", "properties": { "package": { "type": "string" } } } }),
            json!({ "name": "her_box_key", "description": "send key to her sandbox", "parameters": { "type": "object", "required": ["key"], "properties": { "key": { "type": "string" } } } }),
        ]);
    }
    if tool_ctx.her_world.is_some() && policy.her_life_enabled && policy.her_pc_enabled {
        list.extend([
            json!({ "name": "her_world_start", "description": "start her world server", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_stop", "description": "stop her world server", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_command", "description": "run command in her world", "parameters": { "type": "object", "required": ["command"], "properties": { "command": { "type": "string" } } } }),
            json!({ "name": "her_world_status", "description": "check her world status", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_backup", "description": "backup her world", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_logs", "description": "read her world logs", "parameters": { "type": "object", "properties": {} } }),
        ]);
    }
    if tool_ctx.pc_control.is_some() && policy.his_pc_control_allowed {
        list.extend([
            json!({
                "name": "pc_volume",
                "description": "adjust system volume",
                "parameters": {
                    "type": "object",
                    "required": ["volume_action"],
                    "properties": { "volume_action": { "type": "string" }, "steps": { "type": "integer" } }
                }
            }),
            json!({
                "name": "pc_media",
                "description": "control media playback",
                "parameters": {
                    "type": "object",
                    "required": ["media_action"],
                    "properties": { "media_action": { "type": "string" } }
                }
            }),
            json!({
                "name": "pc_list_windows",
                "description": "list open desktop windows",
                "parameters": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "pc_focus_window",
                "description": "focus desktop window by title or process",
                "parameters": {
                    "type": "object",
                    "required": ["target"],
                    "properties": { "target": { "type": "string" } }
                }
            }),
            json!({
                "name": "pc_press_key",
                "description": "press keyboard key",
                "parameters": {
                    "type": "object",
                    "required": ["key"],
                    "properties": { "key": { "type": "string" } }
                }
            }),
            json!({
                "name": "game_key",
                "description": "press or hold key in confirmed foreground game",
                "parameters": {
                    "type": "object",
                    "required": ["key"],
                    "properties": { "key": { "type": "string" }, "mode": { "type": "string" }, "duration_ms": { "type": "integer" } }
                }
            }),
            json!({
                "name": "game_mouse",
                "description": "click or move mouse in confirmed foreground game",
                "parameters": {
                    "type": "object",
                    "properties": { "action": { "type": "string" }, "button": { "type": "string" } }
                }
            }),
            json!({
                "name": "game_stop_input",
                "description": "release all held keys",
                "parameters": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "game_exit",
                "description": "close foreground game",
                "parameters": { "type": "object", "properties": { "reason": { "type": "string" } } }
            }),
        ]);
    }
    if policy.addons_acting_allowed {
        for tool in addon_tools {
            if tool.get("name").and_then(Value::as_str).is_some_and(|n| !n.is_empty()) {
                list.push(tool.clone());
            }
        }
    }
    list
}

fn schedule_epoch_compaction_with(job: EpochCompactionJob<'_>) {
    let EpochCompactionJob {
        owner,
        mind,
        brain,
        state_arc,
        epoch_counter,
        post_turn,
        his_lang,
        now,
    } = job;
    let state_snapshot = {
        let st = state_arc.lock();
        if !Arc::ptr_eq(&st.owner, &owner) {
            return;
        }
        let expected_epoch_id = st.epoch.epoch_id;
        let cut = st.epoch.select_natural_cut_index(300.0);
        cut.map(|idx| {
            (
                idx,
                expected_epoch_id,
                st.epoch.slice_for_archive(idx).to_vec(),
            )
        })
    };
    let Some((cut_index, expected_epoch_id, slice)) = state_snapshot else {
        let mut st = state_arc.lock();
        if Arc::ptr_eq(&st.owner, &owner) {
            st.archiving = false;
        }
        return;
    };
    if slice.is_empty() {
        let mut st = state_arc.lock();
        if Arc::ptr_eq(&st.owner, &owner) {
            st.archiving = false;
        }
        return;
    }
    post_turn.submit(move || {
        if !owner.is_current() {
            return;
        }
        let transcript: String = slice
            .iter()
            .map(|t| format!("U: {}\nA: {}", t.user_msg_content, t.assistant_raw_json))
            .collect::<Vec<_>>()
            .join("\n---\n");
        let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let locale_ctx = LocaleContext::new(her_lang, his_lang);
        let sys_prompt = reflection::system_prompt(&locale_ctx.her());
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("system".into(), sys_prompt), ("user".into(), transcript)],
            schema: Some(ContextEpochState::bridge_json_schema()),
            max_tokens: wife_mind::brain::production_max_tokens("reflect"),
            think: false,
            think_budget: None,
            sampling: SamplingParams::for_task("reflect"),
            adapter: "reflect".into(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw_res = brain.adapter_call(&req, &owner.cancelled);
        let Ok(_commit) = owner.commit() else {
            return;
        };
        let mut st = state_arc.lock();
        if !Arc::ptr_eq(&st.owner, &owner) || st.epoch.epoch_id != expected_epoch_id {
            return;
        }
        st.archiving = false;
        if let Ok(raw) = raw_res {
            if let Some((bridge_text, entities, open_threads)) =
                ContextEpochState::parse_bridge_response(&raw)
            {
                let staged = st.epoch.stage_archive_ready(StageArchiveInput {
                    cut_index,
                    bridge_text,
                    entities,
                    open_threads,
                    embedded_ok: true,
                    now,
                });
                if staged {
                    let _ = st.epoch.try_commit_pending_to_db(&mind.db, true, 0);
                    st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
                    st.epoch.save_to_db(&mind.db);
                    epoch_counter.store(st.epoch.epoch_id.max(1), Ordering::Release);
                }
            }
        }
    });
}

fn submit_post_turn_job(job: PostTurnJob<'_>) {
    let PostTurnJob {
        post_turn,
        brain,
        tools,
        tool_ctx,
        outputs,
        world,
        his_lang,
        payload,
    } = job;
    post_turn.submit(move || {
        let PostTurnPayload {
            owner,
            mind,
            turn_id,
            user_event_id,
            user_text,
            her_reply,
            now,
        } = payload;
        if !owner.is_current() {
            return;
        }
        let tz = mind.tz;
        let tz_offset = tz.local_minus_utc();
        let policy = PreferencePolicy::from_db(&mind.db);
        let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
        let locale_ctx = LocaleContext::new(her_lang, his_lang);
        let her = locale_ctx.for_lang(her_lang);

        let mut action_need = String::from("none");
        if !user_text.trim().is_empty() {
            let prefs: Vec<String> = mind
                .db
                .active_preferences()
                .into_iter()
                .map(|p| format!("[P{}] {}", p.id, p.content))
                .collect();
            let open_threads = mind.threads.view(Some(now));
            let src = json!({
                "his_utterance": user_text,
                "preferences": prefs,
                "open_threads": open_threads,
            });
            let rendered = listening::render(&src, &her_reply);
            let listen_msgs = listening::feedback_messages_with_locale(
                &locale_ctx,
                his_lang,
                rendered,
                world.get_slot(SlotId::IntimatePhase, now).is_some(),
            );
            let req = TurnRequest {
                cloud_scope: None,
                messages: listen_msgs,
                schema: Some(listening::schema()),
                max_tokens: wife_mind::brain::production_max_tokens("listen"),
                think: false,
                think_budget: None,
                sampling: SamplingParams::for_task("listen"),
                adapter: "listen".into(),
                control_vectors: Vec::new(),
                task_id: "listen".into(),
                images: Vec::new(),
                epoch_checkpoint_id: None,
                assistant_prefill: None,
            };
            if let Ok(raw) = brain.adapter_call(&req, &owner.cancelled) {
                let Ok(_commit) = owner.commit() else {
                    return;
                };
                if let Some(obj) = listening::parse(&raw)
                    .or_else(|| listening::read_signals(&raw))
                    .or_else(|| wife_mind::protocol::task_object(&raw))
                {
                    if let Some(eid) = user_event_id {
                        let _ = listening::record_turn_signals(&mind.db, eid, &obj);
                    }
                    let hands = policy.his_pc_control_allowed || policy.her_pc_enabled;
                    listening::apply(&ListenApplyRequest {
                        db: &mind.db,
                        memory: &mind.memory,
                        emotions: &mind.emotions,
                        threads: &mind.threads,
                        tz_offset_secs: tz_offset,
                        got: &obj,
                        text: &user_text,
                        event_id: user_event_id,
                        now: Some(now),
                        hands,
                    });
                    if let Some(need) = obj.get("action_need").and_then(Value::as_str) {
                        action_need = need.to_string();
                    }
                    if let Some(impact) = obj
                        .get("feeling_impact")
                        .and_then(Value::as_str)
                        .filter(|s| *s != "none" && !s.is_empty())
                    {
                        let target = obj
                            .get("content")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(&user_text);
                        let dom = match impact {
                            "affection" | "intimate" | "praise" | "spoil" => "happy",
                            "scold" => "sad",
                            "unwell" => "worried",
                            _ => "gentle",
                        };
                        let _ = record_exposure(
                            &mind.db,
                            &ExposureInput {
                                target,
                                arousal_intensity: 0.65,
                                valence_bias: if impact == "scold" { -0.45 } else { 0.55 },
                                dominant_emotion: dom,
                                attitude_summary: target,
                                source_event_id: user_event_id,
                                embedding: None,
                                now: Some(now),
                            },
                        );
                    }
                }
            }
        }

        if owner.is_current() && action_need != "none" && !action_need.trim().is_empty() {
            run_acting_loop(&ActingLoopInput {
                mind: &mind,
                brain: &brain,
                tools: &tools,
                tool_ctx: &tool_ctx,
                outputs: &outputs,
                her: &her,
                policy: &policy,
                turn_id,
                user_text: &user_text,
                action_need: &action_need,
                now,
                cancel: &owner.cancelled,
            });
        }

        if let Ok(_commit) = owner.commit() {
            let _ = execute_consolidation_with_brain(&ConsolidationRunInput {
                mind: &mind,
                brain: &brain,
                tz,
                now,
                force: false,
                cancel: &owner.cancelled,
            });
        };
    });
}

fn run_acting_loop(input: &ActingLoopInput<'_>) {
    let ActingLoopInput {
        mind,
        brain,
        tools,
        tool_ctx,
        outputs,
        her,
        policy,
        turn_id,
        user_text,
        action_need,
        now,
        cancel,
    } = *input;
    let addon_tools = tools.declared_addon_tools();
    let declared = build_declared_tools(tool_ctx, policy, &addon_tools);
    if declared.is_empty() {
        return;
    }
    let catalog = acting::format_tool_catalog(her, &acting::tools_from_locale(her, &declared));
    let sys_base = acting::system_prompt(her, &catalog);
    let sys_prompt = acting::who_she_is_with_locale(&sys_base, &mind.character, her);
    let schema = acting::schema(&declared);
    let mut rounds: Vec<Value> = Vec::new();
    let trigger = format!("{action_need}: {user_text}");
    let state_val = json!({ "at": now, "action_need": action_need });

    for _step in 0..acting::STEPS {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let rendered = acting::render(&ActRenderRequest {
            name: &mind.character.name,
            address: &mind.character.address,
            identity: &mind.character.id,
            tools: &declared,
            state: &state_val,
            wishes: &[],
            recent_lines: &[],
            trigger: &trigger,
            rounds: &rounds,
            notes_map: None,
            state_label: "live",
        });
        let act_req = TurnRequest {
            cloud_scope: None,
            messages: acting::messages(sys_prompt.clone(), rendered),
            schema: Some(schema.clone()),
            max_tokens: wife_mind::brain::production_max_tokens("act"),
            think: false,
            think_budget: None,
            sampling: SamplingParams::for_task("act"),
            adapter: "act".into(),
            control_vectors: Vec::new(),
            task_id: "act".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let Ok(raw) = brain.adapter_call(&act_req, cancel) else {
            break;
        };
        let Some(plan) = acting::parse_plan(&raw, &declared) else {
            break;
        };
        let Some(action) = plan.get("action").and_then(Value::as_str) else {
            break;
        };
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let args = plan.get("args").cloned().unwrap_or_else(|| json!({}));
        match tools.execute(&ToolInvocation {
            tool_name: action.to_string(),
            args: args.clone(),
            turn_id,
            policy: policy.clone(),
        }) {
            Ok(out) => {
                rounds.push(json!({
                    "action": out.tool_name,
                    "ok": out.ok,
                    "summary": out.summary,
                }));
                let _ = outputs.emit_all(&ExpressionEvent::ToolExecuted {
                    turn_id,
                    tool_name: out.tool_name,
                    ok: out.ok,
                    summary: out.summary,
                });
            }
            Err(e) => {
                tracing::warn!(turn_id, tool = action, "acting tool execution failed: {e}");
                break;
            }
        }
        if !plan.get("continue").and_then(Value::as_bool).unwrap_or(false) {
            break;
        }
    }
}

fn execute_consolidation_with_brain(
    input: &ConsolidationRunInput<'_>,
) -> Result<Option<ConsolidationReport>> {
    let ConsolidationRunInput {
        mind,
        brain,
        tz,
        now,
        force,
        cancel,
    } = *input;
    let spec = &MindSpec::global().consolidation;
    let Some(plan) = build_consolidation_plan(&mind.db, tz, now) else {
        if force {
            let maint = apply_deterministic_maintenance(&mind.db, now);
            return Ok(Some(maint));
        }
        return Ok(None);
    };
    let ready = force
        || plan.slice_count >= spec.min_slices_for_theme
        || plan.duplicate_candidate_ids.len() >= 2;
    if !ready {
        return Ok(None);
    }

    let her_lang = wife_core::character::parse_her_lang(&mind.character.primary_language);
    let locale_ctx = LocaleContext::new(her_lang, wife_i18n::global().his().lang());
    let sys_prompt = reflection::system_prompt(&locale_ctx.her());
    let req = TurnRequest {
        cloud_scope: None,
        messages: vec![
            ("system".into(), sys_prompt),
            ("user".into(), plan.prompt.clone()),
        ],
        schema: Some(consolidation_schema()),
        max_tokens: wife_mind::brain::production_max_tokens("reflect"),
        think: false,
        think_budget: None,
        sampling: SamplingParams::for_task("reflect"),
        adapter: "reflect".into(),
        control_vectors: Vec::new(),
        task_id: "reflect".into(),
        images: Vec::new(),
        epoch_checkpoint_id: None,
        assistant_prefill: None,
    };
    let raw = brain
        .adapter_call(&req, cancel)
        .map_err(|e| anyhow!("consolidation brain call failed: {e}"))?;
    let Some(parsed) = parse_consolidation_output(&raw) else {
        let maint = apply_deterministic_maintenance(&mind.db, now);
        return Ok(Some(maint));
    };
    let report = apply_consolidation_output(&ConsolidationApplyRequest {
        db: &mind.db,
        memory: &mind.memory,
        plan: &plan,
        parsed_output: &parsed,
        now,
    });
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::waveout_sink::NullAudioSink;
    use crate::engines::tts_zonos::{AudioChunk, TTSClient};
    use crate::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
    use std::sync::mpsc as std_mpsc;
    use wife_core::bus::Topic;
    use wife_core::character::Character;
    use wife_mind::db::Database;
    use wife_mind::emotions::{Emotions, Leanings};
    use wife_mind::memory::Memory;
    use wife_mind::threads::Threads;

    fn make_test_mind(dir: &std::path::Path, id: &str, name: &str) -> Arc<Mind> {
        std::fs::create_dir_all(dir).unwrap();
        let db = Arc::new(Database::open(&dir.join("mind.db")).unwrap());
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
        let emotions = Arc::new(Emotions::new(
            Arc::clone(&db),
            Arc::new(|| false),
            Arc::new(Leanings::default),
        ));
        let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
        let character = Character {
            id: id.into(),
            name: name.into(),
            address: "sweetheart".into(),
            initial_address: "you".into(),
            intimate_address: "sweetheart".into(),
            profile: json!({}),
            profile_path: dir.join("character_profile.json"),
            state_dir: dir.to_path_buf(),
            voice_dir: dir.join("voice"),
            primary_language: "en".into(),
        };
        Arc::new(Mind {
            character,
            db,
            memory,
            emotions,
            threads,
            tz,
        })
    }

    struct FollowBeatBrain {
        reply_json: String,
    }

    impl BrainClient for FollowBeatBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_chunk(&self.reply_json);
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

    struct BlockingCompactionBrain {
        entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
        finished_tx: Mutex<Option<std_mpsc::Sender<()>>>,
    }

    impl BrainClient for BlockingCompactionBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_chunk(r#"{"reply":"ok","inner_thought":"ok"}"#);
            Ok(())
        }

        fn adapter_call(
            &self,
            req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "reflect" {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().take() {
                    let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
                }
                if let Some(tx) = self.finished_tx.lock().take() {
                    let _ = tx.send(());
                }
                return Ok(json!({
                    "bridge_text": "Character A archived summary must never pollute Character B",
                    "entities": ["char_a_entity"],
                    "open_threads": ["char_a_thread"]
                })
                .to_string());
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
    }

    #[test]
    fn wave_d_p1_2_follow_beat_calls_begin_follow_beat_and_preserves_echo_suppression() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_wave_d_p1_2_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");

        let bus = Bus::new();
        let ai_speaking_events = Arc::new(Mutex::new(Vec::<bool>::new()));
        let ai_c = Arc::clone(&ai_speaking_events);
        let _sub = bus.subscribe(
            Topic::AiSpeaking,
            Arc::new(move |v| {
                if let Some(flag) = v.get("speaking").and_then(Value::as_bool) {
                    ai_c.lock().push(flag);
                }
            }),
        );

        let mock_tts = TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
            on_chunk(AudioChunk {
                pcm: vec![1u8; 256],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let brain: Arc<dyn BrainClient> = Arc::new(FollowBeatBrain {
            reply_json: r#"{"voice":"Wait.","follow_beat":{"pause_ms":800,"voice":"Beat two second."},"inner_thought":"Two voiced beats with a brief natural pause."}"#
                .to_string(),
        });
        let cm = ContinuousMind::with_client(
            Arc::clone(&mind),
            brain,
            Arc::clone(&voice_out),
            bus.clone(),
            rt.handle().clone(),
        );
        cm.set_his_lang(Lang::En);
        cm.post_turn.set_sync_mode(true);

        let mut opts = UserInputOptions::default();
        opts.voice = true;
        opts.double_beat = Some(true);
        let outcome = cm.handle_user_input("say two beats", opts).unwrap();
        assert_eq!(outcome.follow_beat.as_deref(), Some("Beat two second."));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            let evs = ai_speaking_events.lock().clone();
            if evs.iter().filter(|&&b| b).count() >= 2 && evs.last() == Some(&false) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }

        let evs = ai_speaking_events.lock().clone();
        // Verify exact open_beat_gap (false) -> begin_follow_beat (true) -> end (false) cycle!
        let mut transitions: Vec<bool> = Vec::new();
        for flag in evs {
            if transitions.last().copied() != Some(flag) {
                transitions.push(flag);
            }
        }
        assert!(
            transitions.windows(4).any(|w| w == [true, false, true, false]),
            "P1-2: expected Topic::AiSpeaking [true, false, true, false] (beat1 -> open_beat_gap -> begin_follow_beat -> end), got {transitions:?}"
        );

        let (heard, unspoken) = voice_out.heard_and_unspoken(outcome.turn_id);
        let combined = format!("{heard} {unspoken}");
        assert!(
            combined.contains("Wait."),
            "P1-2: begin_follow_beat must preserve beat 1 in full_planned_text (got heard={heard:?}, unspoken={unspoken:?})"
        );
        assert!(
            combined.contains("Beat two second."),
            "P1-2: deliver_follow_beat must preserve beat 2 in full_planned_text (got heard={heard:?}, unspoken={unspoken:?})"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave_d_p1_4_async_epoch_compaction_guarded_against_switch_character_race() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_wave_d_p1_4_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind_a = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");
        let mind_b = make_test_mind(&tmp.join("char_b"), "char_b", "Hana");

        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        let (finished_tx, finished_rx) = std_mpsc::channel();
        let brain: Arc<dyn BrainClient> = Arc::new(BlockingCompactionBrain {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            finished_tx: Mutex::new(Some(finished_tx)),
        });
        let bus = Bus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let cm = ContinuousMind::with_client(
            Arc::clone(&mind_a),
            brain,
            voice_out,
            bus.clone(),
            rt.handle().clone(),
        );

        let now = 1_750_000_000.0;
        let char_a_initial_epoch_id = {
            let mut st = cm.state.lock();
            let keep = st.epoch.tier.keep_recent_budget();
            for i in 0..4usize {
                st.epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
                    event_id: Some(i as i64 + 1),
                    ts: now + (i as f64) * 600.0,
                    user_msg_content: format!("char_a turn {i}"),
                    assistant_raw_json: format!(r#"{{"reply":"char_a reply {i}"}}"#),
                    memory_ids: Vec::new(),
                    approx_tokens: keep / 2 + 512,
                    is_topic_boundary: i == 2,
                    is_epoch_head: i == 0,
                }));
            }
            st.epoch.save_to_db(&mind_a.db);
            st.archiving = true;
            assert!(
                st.epoch.select_natural_cut_index(300.0).is_some(),
                "test setup must produce a valid archival cut index for Character A"
            );
            st.epoch.epoch_id
        };

        // Start Character A's async compaction on the background post_turn pool.
        cm.schedule_epoch_compaction(cm.activation(), Arc::clone(&mind_a), now + 2400.0);

        // Wait until Character A's compaction is guaranteed in-flight inside adapter_call.
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("Character A compaction must enter adapter_call");

        // Switch active character to Character B BEFORE Character A's compaction finishes!
        cm.set_mind(Arc::clone(&mind_b));
        {
            let st = cm.state.lock();
            assert_eq!(st.mind.character.id, "char_b");
            assert!(
                !st.archiving,
                "P1-4: set_mind must reset st.archiving = false for the newly active character"
            );
            assert_eq!(st.epoch.epoch_id, 1);
            assert!(st.epoch.episodic_bridge.is_empty());
        }

        // Release Character A's in-flight compaction and wait for it to finish cleanly.
        release_tx.send(()).unwrap();
        finished_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("Character A adapter_call must complete");
        // Give the background thread a brief moment to execute its post-call lock guard.
        std::thread::sleep(std::time::Duration::from_millis(80));

        // Character B's live epoch and archiving flag must remain 100% untouched!
        {
            let st = cm.state.lock();
            assert_eq!(st.mind.character.id, "char_b");
            assert!(!st.archiving);
            assert_eq!(
                st.epoch.epoch_id, 1,
                "P1-4: Character A compaction must NOT bump Character B's epoch_id"
            );
            assert!(
                st.epoch.episodic_bridge.is_empty(),
                "P1-4: Character A compaction must NOT write episodic_bridge into Character B's epoch"
            );
            assert!(
                st.epoch.pending_archive.is_none(),
                "P1-4: Character A compaction must NOT stage pending_archive on Character B"
            );
        }

        // Character A's persisted DB must NOT be overwritten with Character B's empty epoch!
        let reloaded_a = ContextEpochState::load_from_db(
            &mind_a.db,
            ContextTier::Daily131K,
            Lang::En,
            "2026-12-28".into(),
        );
        assert_eq!(reloaded_a.epoch_id, char_a_initial_epoch_id);
        assert_eq!(
            reloaded_a.turns.len(),
            4,
            "P1-4: Character A's DB must retain its 4 original turns (never overwritten with Character B's 0 turns)"
        );
        assert!(
            reloaded_a.episodic_bridge.is_empty(),
            "P1-4: stale aborted compaction must not mutate Character A's DB after character switch"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct RecordingFollowBeatBrain {
        reply_json: String,
        delivered_commits: Mutex<Vec<(String, String)>>,
    }

    impl BrainClient for RecordingFollowBeatBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_piece(&self.reply_json);
            Ok(())
        }

        fn adapter_call(
            &self,
            req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.adapter == "listen" {
                return Ok(json!({
                    "mood": "calm",
                    "mood_intensity": 0.3,
                    "intent": "chat",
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
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }

        fn commit_delivered_text(&self, full_generated: &str, delivered_prefix: &str) {
            self.delivered_commits
                .lock()
                .push((full_generated.to_string(), delivered_prefix.to_string()));
        }
    }

    struct EventRecorderSink {
        events: Arc<Mutex<Vec<ExpressionEvent>>>,
        aborted_turns: Arc<Mutex<Vec<i64>>>,
    }

    impl crate::outputs::OutputSink for EventRecorderSink {
        fn id(&self) -> crate::outputs::OutputId {
            crate::outputs::OutputId::DesktopUi
        }
        fn name(&self) -> &'static str {
            "output.test_recorder"
        }
        fn health(&self) -> crate::engines::traits::CapabilityHealth {
            crate::engines::traits::CapabilityHealth::Active
        }
        fn emit(&self, event: &ExpressionEvent) -> Result<()> {
            self.events.lock().push(event.clone());
            Ok(())
        }
        fn abort_turn(&self, turn_id: i64) {
            self.aborted_turns.lock().push(turn_id);
        }
    }

    #[test]
    fn wave_e_p1_new_2_barge_in_during_follow_beat_pause_ms_and_beat1_drain() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_wave_e_p1_new_2_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        // --- Sub-case A: Barge-in during follow_beat `pause_ms` sleep (4000 ms) ---
        {
            let mind = make_test_mind(&tmp.join("char_gap"), "char_gap", "Aoi");
            let bus = Bus::new();
            let mock_tts = TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
                on_chunk(AudioChunk {
                    pcm: vec![1u8; 256],
                    sample_rate: 24000,
                    channels: 1,
                    spatial: None,
                    scene: None,
                })
            }));
            let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
                bus: bus.clone(),
                tts: Some(mock_tts),
                sink: Arc::new(NullAudioSink::new()),
                ref_audio_path: "ref.wav".into(),
                speak_enabled: Arc::new(AtomicBool::new(true)),
                rt_handle: rt.handle().clone(),
            }));
            let brain_rec = Arc::new(RecordingFollowBeatBrain {
                reply_json: r#"{"voice":"Wait.","follow_beat":{"pause_ms":1600,"voice":"Beat two should never play."},"inner_thought":"Two beats with a long pause."}"#
                    .to_string(),
                delivered_commits: Mutex::new(Vec::new()),
            });
            let brain: Arc<dyn BrainClient> = Arc::clone(&brain_rec) as Arc<dyn BrainClient>;
            let cm = Arc::new(ContinuousMind::with_client(
                Arc::clone(&mind),
                brain,
                Arc::clone(&voice_out),
                bus.clone(),
                rt.handle().clone(),
            ));
            cm.set_his_lang(Lang::En);
            cm.post_turn.set_sync_mode(true);

            let recorded_events = Arc::new(Mutex::new(Vec::<ExpressionEvent>::new()));
            let aborted_turns = Arc::new(Mutex::new(Vec::<i64>::new()));
            cm.outputs.plug(Arc::new(EventRecorderSink {
                events: Arc::clone(&recorded_events),
                aborted_turns: Arc::clone(&aborted_turns),
            }));

            let (gap_tx, gap_rx) = std_mpsc::channel::<()>();
            let gap_tx_m = Mutex::new(Some(gap_tx));
            let saw_speaking = Arc::new(AtomicBool::new(false));
            let saw_sp_c = Arc::clone(&saw_speaking);
            let _sub = bus.subscribe(
                Topic::AiSpeaking,
                Arc::new(move |v| {
                    if let Some(sp) = v.get("speaking").and_then(Value::as_bool) {
                        if sp {
                            saw_sp_c.store(true, Ordering::Release);
                        } else if saw_sp_c.load(Ordering::Acquire) {
                            if let Some(tx) = gap_tx_m.lock().take() {
                                let _ = tx.send(());
                            }
                        }
                    }
                }),
            );

            let cm_c = Arc::clone(&cm);
            let barge_t = std::thread::spawn(move || {
                gap_rx
                    .recv_timeout(std::time::Duration::from_secs(3))
                    .expect("must enter follow_beat pause_ms gap");
                std::thread::sleep(std::time::Duration::from_millis(40));
                let t0 = std::time::Instant::now();
                let interrupted = cm_c.interrupt_active_turn(None);
                (t0, interrupted)
            });

            let mut opts = UserInputOptions::default();
            opts.voice = true;
            opts.double_beat = Some(true);
            let outcome = cm.handle_user_input("say two beats", opts).unwrap();
            let (barge_at, interrupted_flag) = barge_t.join().unwrap();
            let elapsed_after_barge = barge_at.elapsed();

            assert!(
                interrupted_flag,
                "P1-NEW-2: interrupt_active_turn MUST return true during follow_beat pause_ms sleep (st.active_cancel must stay alive)"
            );
            assert!(
                elapsed_after_barge < std::time::Duration::from_millis(600),
                "P1-NEW-2: pause_ms sleep must abort immediately on barge-in (took {elapsed_after_barge:?} instead of <600ms vs 1600ms pause)"
            );
            assert!(outcome.interrupted, "P1-NEW-2: TurnOutcome.interrupted must be true");
            assert!(
                outcome.follow_beat.is_none(),
                "P1-NEW-2: interrupted follow_beat must NOT return follow_beat text"
            );

            let evs = recorded_events.lock().clone();
            assert!(
                evs.iter().any(|e| matches!(e, ExpressionEvent::TurnAborted { turn_id, .. } if *turn_id == outcome.turn_id)),
                "P1-NEW-2: outputs must receive TurnAborted on follow_beat gap barge-in (got {evs:?})"
            );
            assert!(
                !evs.iter().any(|e| matches!(e, ExpressionEvent::ReplyDelta { follow_beat: true, .. })),
                "P1-NEW-2: must NEVER emit ReplyDelta {{ follow_beat: true }} after barge-in (got {evs:?})"
            );
            assert!(
                !evs.iter().any(|e| matches!(e, ExpressionEvent::TurnEnded { .. })),
                "P1-NEW-2: must NEVER emit TurnEnded after barge-in (got {evs:?})"
            );
            assert!(
                aborted_turns.lock().contains(&outcome.turn_id),
                "P1-NEW-2: outputs.abort_all must run for the interrupted turn"
            );

            let commits = brain_rec.delivered_commits.lock().clone();
            assert_eq!(
                commits.len(),
                1,
                "P1-NEW-2: brain.commit_delivered_text must be called exactly once"
            );
            assert!(
                commits[0].0.contains("Wait.") && commits[0].0.contains("Beat two should never play."),
                "P1-NEW-2: commit_delivered_text full_spoken must include both beats (got {:?})",
                commits[0]
            );
            assert_eq!(
                commits[0].1, "Wait.",
                "P1-NEW-2: commit_delivered_text heard prefix must be Beat 1 only (got {:?})",
                commits[0]
            );

            match cm
                .world
                .snapshot_slots()
                .get(SlotId::InterruptedUnsaid, unix_now() + 1.0)
            {
                Some(SlotValue::InterruptedUnsaid { words }) => {
                    assert!(
                        words.contains("Beat two should never play."),
                        "P1-NEW-2: SlotId::InterruptedUnsaid must hold Beat 2, got {words:?}"
                    );
                }
                other => panic!("P1-NEW-2: expected SlotValue::InterruptedUnsaid, got {other:?}"),
            }

            let self_rows = mind.db.events(Some(&["self"]), 0, 0.0, 10, None);
            assert_eq!(self_rows.len(), 1, "expected 1 interrupted self row in DB");
            assert_eq!(self_rows[0].text, "Wait.");
            assert_eq!(
                self_rows[0].meta.get("interrupted").and_then(Value::as_bool),
                Some(true),
                "P1-NEW-2: interrupted self row must persist interrupted: true metadata"
            );
            assert_eq!(
                self_rows[0].meta.get("played").and_then(Value::as_str),
                Some("interrupted"),
                "P1-NEW-2: interrupted self row must persist played: interrupted metadata"
            );

            bus.stop();
        }

        // --- Sub-case B: Barge-in during Beat-1 playback drain (`open_beat_gap`) ---
        {
            let mind = make_test_mind(&tmp.join("char_drain"), "char_drain", "Hana");
            let bus = Bus::new();
            let (synth_started_tx, synth_started_rx) = std_mpsc::channel::<()>();
            let started_tx_m = Mutex::new(Some(synth_started_tx));
            let mock_tts = TTSClient::with_mock(Arc::new(move |_payload, cancel, _on_chunk| {
                if let Some(tx) = started_tx_m.lock().take() {
                    let _ = tx.send(());
                }
                let dl = std::time::Instant::now() + std::time::Duration::from_secs(4);
                while std::time::Instant::now() < dl && !cancel.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(())
            }));
            let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
                bus: bus.clone(),
                tts: Some(mock_tts),
                sink: Arc::new(NullAudioSink::new()),
                ref_audio_path: "ref.wav".into(),
                speak_enabled: Arc::new(AtomicBool::new(true)),
                rt_handle: rt.handle().clone(),
            }));
            let brain_rec = Arc::new(RecordingFollowBeatBrain {
                reply_json: r#"{"voice":"First beat draining.","follow_beat":{"pause_ms":1600,"voice":"Second beat never reached."},"inner_thought":"Draining beat one."}"#
                    .to_string(),
                delivered_commits: Mutex::new(Vec::new()),
            });
            let brain: Arc<dyn BrainClient> = Arc::clone(&brain_rec) as Arc<dyn BrainClient>;
            let cm = Arc::new(ContinuousMind::with_client(
                Arc::clone(&mind),
                brain,
                Arc::clone(&voice_out),
                bus.clone(),
                rt.handle().clone(),
            ));
            cm.set_his_lang(Lang::En);
            cm.post_turn.set_sync_mode(true);

            let recorded_events = Arc::new(Mutex::new(Vec::<ExpressionEvent>::new()));
            let aborted_turns = Arc::new(Mutex::new(Vec::<i64>::new()));
            cm.outputs.plug(Arc::new(EventRecorderSink {
                events: Arc::clone(&recorded_events),
                aborted_turns: Arc::clone(&aborted_turns),
            }));

            let cm_c = Arc::clone(&cm);
            let barge_t = std::thread::spawn(move || {
                synth_started_rx
                    .recv_timeout(std::time::Duration::from_secs(3))
                    .expect("Beat-1 synthesis must start");
                std::thread::sleep(std::time::Duration::from_millis(40));
                let t0 = std::time::Instant::now();
                let interrupted = cm_c.interrupt_active_turn(None);
                (t0, interrupted)
            });

            let mut opts = UserInputOptions::default();
            opts.voice = true;
            opts.double_beat = Some(true);
            let outcome = cm.handle_user_input("drain test", opts).unwrap();
            let (barge_at, interrupted_flag) = barge_t.join().unwrap();

            assert!(
                interrupted_flag,
                "P1-NEW-2: interrupt_active_turn MUST return true during Beat-1 open_beat_gap drain"
            );
            assert!(
                barge_at.elapsed() < std::time::Duration::from_millis(1200),
                "P1-NEW-2: Beat-1 drain must abort immediately on barge-in"
            );
            assert!(outcome.interrupted);
            assert!(outcome.follow_beat.is_none());

            let evs = recorded_events.lock().clone();
            assert!(
                evs.iter().any(|e| matches!(e, ExpressionEvent::TurnAborted { turn_id, .. } if *turn_id == outcome.turn_id)),
                "P1-NEW-2: Beat-1 drain barge-in must emit TurnAborted"
            );
            assert!(
                !evs.iter().any(|e| matches!(e, ExpressionEvent::ReplyDelta { follow_beat: true, .. })),
                "P1-NEW-2: Beat-1 drain barge-in must NEVER emit follow_beat ReplyDelta"
            );
            assert!(
                !evs.iter().any(|e| matches!(e, ExpressionEvent::TurnEnded { .. })),
                "P1-NEW-2: Beat-1 drain barge-in must NEVER emit TurnEnded"
            );
            assert_eq!(brain_rec.delivered_commits.lock().len(), 1);
            assert!(
                cm.world
                    .snapshot_slots()
                    .get(SlotId::InterruptedUnsaid, unix_now() + 1.0)
                    .is_some(),
                "P1-NEW-2: Beat-1 drain barge-in must record SlotId::InterruptedUnsaid"
            );

            bus.stop();
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v59_pre_utterance_body_applies_before_first_tts_clause_and_ja_voice_kana_overrides_tts_only() {
        struct V59ScriptedBrain {
            stream_chunks: Vec<String>,
            seen_subtitles: Mutex<Vec<String>>,
        }
        impl BrainClient for V59ScriptedBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_piece: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                for ch in &self.stream_chunks {
                    on_piece(ch);
                }
                Ok(())
            }
            fn adapter_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
            fn base_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
            fn subtitle_call(&self, req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                let user_msg = req.messages.last().map(|(_, c)| c.clone()).unwrap_or_default();
                self.seen_subtitles.lock().push(user_msg);
                Ok(r#"{"subtitle":"translated subtitle"}"#.into())
            }
        }

        let render_fx: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();
        let target_raw = render_fx["v59_ja_single_kana_req"]["validate_target"]
            .as_str()
            .unwrap()
            .to_string();
        let parsed_target: Value = serde_json::from_str(&target_raw).unwrap();
        let kanji_voice = parsed_target["voice"].as_str().unwrap().to_string();
        let kana_voice = parsed_target["voice_kana"].as_str().unwrap().to_string();

        let rt = tokio::runtime::Runtime::new().unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_cm_v59_vocal_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        {
            let db = Arc::new(wife_mind::db::Database::open(tmp.join("mind.db").to_str().unwrap()).unwrap());
            let ch = wife_core::character::Character {
                id: "hana_v59".into(),
                name: "Hana".into(),
                address: "you".into(),
                initial_address: "you".into(),
                intimate_address: "you".into(),
                profile: json!({"name": "Hana", "her_lang": "ja"}),
                profile_path: tmp.join("character.json"),
                state_dir: tmp.clone(),
                voice_dir: tmp.join("voice"),
                primary_language: "ja".into(),
            };
            let emotions = Arc::new(wife_mind::emotions::Emotions::new(
                Arc::clone(&db),
                Arc::new(|| false),
                Arc::new(wife_mind::emotions::Leanings::default),
            ));
            emotions.feel_impulse("sleepy", 0.5, 1.0, Some(unix_now()));
            let mind = Arc::new(Mind {
                character: ch,
                db: Arc::clone(&db),
                memory: Arc::new(wife_mind::memory::Memory::new(Arc::clone(&db), None, true)),
                emotions,
                threads: Arc::new(wife_mind::threads::Threads::new(Arc::clone(&db), 0)),
                tz: FixedOffset::east_opt(0).unwrap(),
            });

            let bus = Bus::new();
            let tts_captured = Arc::new(Mutex::new(Vec::<Value>::new()));
            let tts_cb = Arc::clone(&tts_captured);
            let mock_tts = crate::engines::tts_zonos::TTSClient::with_mock(Arc::new(
                move |payload, _cancel, emit| {
                    tts_cb.lock().push(payload.clone());
                    emit(crate::engines::traits::AudioChunk {
                        pcm: vec![2u8; 4410 * 4],
                        sample_rate: 44_100,
                        channels: 2,
                        spatial: None,
                        scene: None,
                    })
                },
            ));
            let voice_out = Arc::new(VoiceOutPipeline::from_config(
                crate::outputs::voice::voice_out::VoiceOutConfig {
                    bus: bus.clone(),
                    tts: Some(mock_tts),
                    sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                    ref_audio_path: "ref.wav".into(),
                    speak_enabled: Arc::new(AtomicBool::new(true)),
                    rt_handle: rt.handle().clone(),
                },
            ));
            // Stream chunk-by-chunk across the body -> voice -> voice_kana boundary.
            let split1 = target_raw.find(r#","voice":"#).unwrap();
            let split2 = target_raw.find(r#","voice_kana":"#).unwrap();
            let brain_rec = Arc::new(V59ScriptedBrain {
                stream_chunks: vec![
                    target_raw[..split1].to_string(),
                    target_raw[split1..split2].to_string(),
                    target_raw[split2..].to_string(),
                ],
                seen_subtitles: Mutex::new(Vec::new()),
            });
            let brain: Arc<dyn BrainClient> = Arc::clone(&brain_rec) as Arc<dyn BrainClient>;
            let cm = Arc::new(ContinuousMind::with_client(
                Arc::clone(&mind),
                brain,
                Arc::clone(&voice_out),
                bus.clone(),
                rt.handle().clone(),
            ));
            cm.set_his_lang(Lang::Zh);
            cm.post_turn.set_sync_mode(true);

            let mut opts = UserInputOptions::default();
            opts.voice = true;
            opts.input_kind = InputKind::Voice;
            opts.double_beat = Some(false);
            let outcome = cm.handle_user_input("when?", opts).unwrap();
            assert!(!outcome.interrupted);

            let dl = std::time::Instant::now() + std::time::Duration::from_secs(3);
            while voice_out.is_speaking() && std::time::Instant::now() < dl {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }

            let calls = tts_captured.lock().clone();
            assert_eq!(calls.len(), 1, "expected 1 TTS call: {calls:?}");
            assert_eq!(calls[0]["text"], json!(kana_voice), "TTS must synthesize voice_kana");
            assert_eq!(calls[0]["motion"]["tone"], json!("breathy"), "pre-utterance body.tone must be applied before first TTS clause");
            assert_eq!(calls[0]["motion"]["mood"], json!("warm"), "pre-utterance body.mood must be applied");
            assert_eq!(calls[0]["motion"]["pace"], json!("slow"), "pre-utterance body.pace must be applied");
            assert_eq!(calls[0]["motion"]["whisper_tail"], json!(true), "pre-utterance body.whisper_tail must be applied");
            assert!(calls[0]["motion"]["sustained_emotions"].is_object(), "sustained DB emotion map must be attached");
            assert_eq!(calls[0]["motion"]["text_normalization"], json!(false), "voice_kana must disable text_normalization");
            // P1-2: body.mood ("warm") must NOT overwrite opts.emotion (sustained control.tts_emotion).
            assert_ne!(calls[0]["emotion"], json!("warm"), "body.mood must not overwrite opts.emotion");
            // P1-4: turn.context["her_lang"] must propagate text_lang="ja" to TTS.
            assert_eq!(calls[0]["text_lang"], json!("ja"), "her_lang must propagate to TTS text_lang");

            let sub_inputs = brain_rec.seen_subtitles.lock().clone();
            assert_eq!(sub_inputs.len(), 1);
            assert!(
                sub_inputs[0].contains(&kanji_voice),
                "subtitle_call must receive original kanji voice verbatim: {}",
                sub_inputs[0]
            );
            assert!(
                !sub_inputs[0].contains(&kana_voice),
                "subtitle_call must NOT receive kana override"
            );

            // P1-3: JA-her / JA-his uses `voice` + optional `voice_kana` with ZERO subtitle_call!
            cm.set_his_lang(Lang::Ja);
            let mut opts_ja_ja = UserInputOptions::default();
            opts_ja_ja.voice = true;
            opts_ja_ja.input_kind = InputKind::Voice;
            opts_ja_ja.double_beat = Some(false);
            let outcome_ja = cm.handle_user_input("when?", opts_ja_ja).unwrap();
            assert!(!outcome_ja.interrupted);
            assert_eq!(outcome_ja.reply, kanji_voice);
            assert_eq!(
                brain_rec.seen_subtitles.lock().len(),
                1,
                "P1-3: JA-her / JA-his must NOT invoke subtitle_call"
            );

            bus.stop();
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn v59_p1_2_p1_4_p1_5_contract_redlines_single_foley_owner_and_error_sfx_cancel() {
        struct RawJsonBrain {
            raw: Mutex<String>,
        }
        impl BrainClient for RawJsonBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_piece: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                on_piece(&self.raw.lock().clone());
                Ok(())
            }
            fn adapter_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
            fn base_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
        }

        let rt = tokio::runtime::Runtime::new().unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_cm_v59_redline_foley_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        {
            let mind = make_test_mind(&tmp, "char_v59_rl", "Aoi");
            // Seed one prior event so first_meeting == false (testing SpatialCompanion daily redlines).
            let _ = mind.db.add_event("user", "hi", "user", Some(unix_now() - 10.0), serde_json::Map::new());
            let bus = Bus::new();
            let tts_captured = Arc::new(Mutex::new(Vec::<Value>::new()));
            let tts_cb = Arc::clone(&tts_captured);
            let mock_tts = crate::engines::tts_zonos::TTSClient::with_mock(Arc::new(
                move |payload, _cancel, emit| {
                    tts_cb.lock().push(payload.clone());
                    emit(crate::engines::traits::AudioChunk {
                        pcm: vec![2u8; 1024],
                        sample_rate: 44_100,
                        channels: 2,
                        spatial: None,
                        scene: None,
                    })
                },
            ));
            let voice_out = Arc::new(VoiceOutPipeline::from_config(
                crate::outputs::voice::voice_out::VoiceOutConfig {
                    bus: bus.clone(),
                    tts: Some(mock_tts),
                    sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                    ref_audio_path: "ref.wav".into(),
                    speak_enabled: Arc::new(AtomicBool::new(true)),
                    rt_handle: rt.handle().clone(),
                },
            ));
            let brain_rec = Arc::new(RawJsonBrain {
                raw: Mutex::new(
                    r#"{"inner_thought":"daily check","body":{"mood":"aroused"},"voice":"hi"}"#.into(),
                ),
            });
            let cm = ContinuousMind::with_client(
                Arc::clone(&mind),
                Arc::clone(&brain_rec) as Arc<dyn BrainClient>,
                Arc::clone(&voice_out),
                bus.clone(),
                rt.handle().clone(),
            );
            cm.set_his_lang(Lang::En);
            cm.post_turn.set_sync_mode(true);

            // Attach ClingingBreathPlayer (not started, so pending_sfx queue is directly observable via enqueue/cancel).
            let cb = Arc::new(ClingingBreathPlayer::new(
                Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                crate::outputs::voice::FoleyAssetPool::empty(),
                Arc::new(crate::outputs::voice::companionship_beds::ClingingBreathContext::default),
            ));
            cm.attach_clinging_breath(Arc::clone(&cb));

            // 1. P1-4 + P1-2: Live SpeechContract rejects daily mood="aroused" AND legacy post-utterance body!
            let mut opts = UserInputOptions::default();
            opts.voice = true;
            opts.double_beat = Some(false);
            assert!(
                cm.handle_user_input("hello", opts.clone()).is_err(),
                "daily SpatialCompanion must reject body.mood=aroused at live decode"
            );
            *brain_rec.raw.lock() =
                r#"{"inner_thought":"legacy","voice":"hi","body":{"head":"leaning"}}"#.into();
            assert!(
                cm.handle_user_input("hello", opts.clone()).is_err(),
                "P1-4: live SpeechContract must reject legacy post-utterance body on Single beat"
            );

            // 2. P1-5: When audio_intimate is active and ClingingBreathPlayer owns pre-utterance body SFX,
            //    `opts.motion["actions"]` MUST be stripped to `[]` so VoiceRenderer never double-plays foley!
            cm.world.set_slot(
                SlotId::IntimatePhase,
                wife_mind::slots::SlotValue::IntimatePhase {
                    phase: wife_mind::slots::IntimacyPhaseKind::Mutual,
                    experience: wife_mind::slots::ExperienceLevel::L2,
                },
                unix_now(),
            );
            *brain_rec.raw.lock() =
                r#"{"inner_thought":"close","body":{"head":"ear","oral":"kiss_ear","tone":"breathy"},"voice":"stay close."}"#.into();
            let ok = cm.handle_user_input("come closer", opts.clone()).expect("audio_intimate turn succeeds");
            assert!(!ok.interrupted);
            let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while voice_out.is_speaking() && std::time::Instant::now() < dl {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            let calls = tts_captured.lock().clone();
            assert_eq!(calls.len(), 1);
            assert_eq!(
                calls[0]["motion"]["actions"],
                json!([]),
                "P1-5: one-shot actions must be stripped from opts.motion once ClingingBreathPlayer owns pre-utterance SFX"
            );

            // 3. P1-5: When decode fails AFTER DecoderEvent::Body enqueued SFX, cancel_body_sfx MUST clear pending SFX!
            cb.cancel_body_sfx();
            let dummy_plan = cm.state.lock().presence.apply_plan(&BodyPlanInput::default(), true);
            let gen_before = cb.enqueue_body_sfx(dummy_plan.clone(), None, TurnRoute::default());
            *brain_rec.raw.lock() =
                r#"{"inner_thought":"broken","body":{"head":"ear","oral":"kiss_ear"},"voice":"unclosed"#.into();
            assert!(cm.handle_user_input("broken", opts).is_err());
            let gen_after = cb.enqueue_body_sfx(dummy_plan, None, TurnRoute::default());
            assert!(
                gen_after >= gen_before + 3,
                "P1-5: body enqueue + error cancel_body_sfx must advance sfx_generation fence (before={gen_before}, after={gen_after})"
            );

            bus.stop();
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn card_compile_reload_preserves_expected_owner_in_handle_input_for() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let ws = wife_core::TestWorkspace::new("cm_card_compile_owner");
        let root = ws.path();
        let chars_dir = root.join("data").join("characters");
        let created = crate::mind_loop::characters::create_character(
            crate::mind_loop::characters::CreateCharacterRequest {
                characters_dir: &chars_dir,
                project_root: &root,
                name: "Aoi",
                husband_address: "you",
                primary_language: "ja",
                character_profile: "Calm and warm",
                scenario: "Quiet chats together",
            },
        )
        .unwrap();
        let mut cfg = wife_core::config::WifeConfig::load(&root, None);
        let character =
            crate::mind_loop::characters::switch_character(&mut cfg, &created.dir).unwrap();
        let db = Arc::new(Database::open(character.db_path()).unwrap());
        let tz = FixedOffset::east_opt(0).unwrap();
        let emotions = Arc::new(Emotions::new(
            Arc::clone(&db),
            Arc::new(|| false),
            Arc::new(wife_mind::emotions::Leanings::default),
        ));
        let memory = Arc::new(wife_mind::memory::Memory::new(Arc::clone(&db), None, false));
        let threads = Arc::new(wife_mind::threads::Threads::new(Arc::clone(&db), 0));
        let mind = Arc::new(Mind {
            character,
            db: Arc::clone(&db),
            memory,
            emotions,
            threads,
            tz,
        });

        struct CompileAndSpeakBrain;
        impl BrainClient for CompileAndSpeakBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_piece: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                on_piece(r#"{"inner_thought":"warm","voice":"hello there."}"#);
                Ok(())
            }
            fn adapter_call(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok(r#"{"intent":"other","note_kind":"none","action_need":"none"}"#.into())
            }
            fn base_call(
                &self,
                req: &TurnRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                if req.task_id == "onboarding" {
                    let mut exprs = serde_json::Map::new();
                    for f in wife_mind::emotions::FeelingId::ALL {
                        exprs.insert(
                            f.as_str().to_string(),
                            json!(format!("natural {} reaction", f.as_str())),
                        );
                    }
                    return Ok(json!({
                        "scenario": "Quiet daily talks together.",
                        "summary": "Calm, warm companion.",
                        "initial_address": "you",
                        "intimate_address": "darling",
                        "baseline_feeling": "relaxed",
                        "emotion_leanings": { "relaxed": 1.2, "aroused": 1.1 },
                        "tags": {
                            "personality": ["calm", "attentive"],
                            "speech": ["short", "natural"],
                            "fillers": ["mm", "hey"],
                            "catchphrases": ["right here"],
                            "expressions": Value::Object(exprs)
                        },
                        "self": ["enjoys quiet evenings", "remembers small details"],
                        "backchannel_lines": ["mm", "yeah", "listening"]
                    })
                    .to_string());
                }
                Ok(r#"{"subtitle":"hello there."}"#.into())
            }
        }

        let bus = Bus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(
            crate::outputs::voice::voice_out::VoiceOutConfig {
                bus: bus.clone(),
                tts: None,
                sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                ref_audio_path: String::new(),
                speak_enabled: Arc::new(AtomicBool::new(false)),
                rt_handle: rt.handle().clone(),
            },
        ));
        let cm = ContinuousMind::with_client(
            Arc::clone(&mind),
            Arc::new(CompileAndSpeakBrain),
            voice_out,
            bus.clone(),
            rt.handle().clone(),
        );
        cm.set_his_lang(Lang::En);
        cm.post_turn.set_sync_mode(true);

        // Snapshot owner BEFORE handle_input_for (matching wife-app main.rs on_send_text).
        let owner_before_compile = cm.active_mind();
        assert_eq!(owner_before_compile.character.profile["needs_card_compile"], json!(true));

        let mut opts = UserInputOptions::default();
        opts.voice = false;
        opts.double_beat = Some(false);
        let outcome = cm
            .handle_input_for("hi", opts.clone(), Some(&owner_before_compile))
            .expect("in-place card compile reload must not invalidate same-character owner");
        assert!(!outcome.reply.is_empty());

        // Verify card compiled & reloaded in place into a new Arc<Mind> sharing the same DB.
        let active_after = cm.active_mind();
        assert!(!Arc::ptr_eq(&owner_before_compile, &active_after));
        assert!(Arc::ptr_eq(&owner_before_compile.db, &active_after.db));
        assert_eq!(active_after.character.profile["needs_card_compile"], json!(false));

        // A genuine character switch (fresh Database instance even with same character id) MUST still be rejected.
        let fresh_db = Arc::new(Database::open(active_after.character.db_path()).unwrap());
        let switched_owner = Arc::new(Mind {
            character: active_after.character.clone(),
            db: fresh_db,
            memory: Arc::clone(&active_after.memory),
            emotions: Arc::clone(&active_after.emotions),
            threads: Arc::clone(&active_after.threads),
            tz,
        });
        assert!(
            cm.handle_input_for("stale", opts, Some(&switched_owner)).is_err(),
            "different Database instance must still be rejected as stale owner"
        );

        bus.stop();
    }

    #[test]
    fn p0_3_rejected_playback_does_not_commit_shared_experience_or_care() {
        struct RejectSink;
        impl crate::drivers::waveout_sink::AudioSink for RejectSink {
            fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
                Ok(false)
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_p0_3_reject_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp, "char_voice", "Aoi");
        let bus = Bus::new();
        let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
            send(AudioChunk {
                pcm: vec![1u8; 4096],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock),
            sink: Arc::new(RejectSink),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        struct DualModeMockBrain(std::sync::atomic::AtomicUsize);
        impl BrainClient for DualModeMockBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_piece: &mut dyn FnMut(&str),
            ) -> Result<(), String> {
                let idx = self.0.fetch_add(1, Ordering::AcqRel);
                if idx == 0 {
                    on_piece(r#"{"inner_thought":"ok","voice":"Hello."}"#);
                } else {
                    on_piece(r#"{"interpretation":"ok","inner_thought":"care","voice":"Take care."}"#);
                }
                Ok(())
            }
            fn adapter_call(&self, _: &TurnRequest, _: &AtomicBool) -> Result<String, String> {
                Ok("{}".into())
            }
            fn base_call(&self, _: &TurnRequest, _: &AtomicBool) -> Result<String, String> {
                Ok("{}".into())
            }
        }
        let brain = Arc::new(DualModeMockBrain(std::sync::atomic::AtomicUsize::new(0)));
        let cm = ContinuousMind::with_client(
            mind.clone(),
            brain,
            voice.clone(),
            bus.clone(),
            rt.handle().clone(),
        );
        cm.set_his_lang(Lang::Ja);

        // Seed a pinned daily care item that must remain unconsumed if playback fails.
        let now = unix_now();
        let tz_offset = mind.tz.local_minus_utc();
        let care_eid = mind
            .db
            .add_event("user", "My head hurts today.", "master", Some(now), serde_json::Map::new())
            .unwrap();
        daily_slices::record_user(&mind.db, Some(&mind.memory), care_eid, "Headache", tz_offset);
        daily_slices::apply_attention(&mind.db, care_eid, true, &[], tz_offset);
        let care = daily_slices::peek_pending_care_followup(&mind.db, now, tz_offset, 0)
            .expect("pinned care should be pending before playback");

        // 1. User voiced turn with rejected sink: never reports "played", never writes self or epoch.
        let opts = UserInputOptions {
            voice: true,
            input_kind: InputKind::Voice,
            double_beat: Some(false),
            ..Default::default()
        };
        let outcome = cm.handle_user_input("test", opts).unwrap();
        let channel = voice.playback(outcome.turn_id).expect("voiced").lock().completion();
        let status = channel.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        let self_count = mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len();
        let epoch_count = cm.state.lock().epoch.turns.len();
        assert_ne!(status, "full");
        assert_ne!(outcome.played, "played");
        assert_eq!(self_count, 0, "rejected audio must not create a self event");
        assert_eq!(epoch_count, 0, "rejected audio must not append to context epoch");

        // 2. Proactive care turn with rejected sink: pinned_care must remain unconsumed for retry.
        let care_out = cm
            .run_proactive_turn(ProactiveTurnRequest {
                beat_mode: BeatMode::Proactive,
                trigger_note: care.text.clone(),
                reason: "pinned_care".into(),
                voice: true,
                pending_care: Some(care),
                ..Default::default()
            })
            .unwrap();
        let care_ch = voice
            .playback(care_out.turn_id)
            .expect("care voiced")
            .lock()
            .completion();
        let care_status = care_ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert_ne!(care_status, "full");
        assert!(
            daily_slices::peek_pending_care_followup(&mind.db, now + 10.0, tz_offset, 0).is_some(),
            "failed care playback must NOT consume pinned_care follow-up"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn p0_3_remote_receipt_promotes_once_and_never_regresses() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_p0_3_remote_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp, "char_remote", "Aoi");
        let bus = Bus::new();
        struct ForwardOnlySink;
        impl crate::drivers::waveout_sink::AudioSink for ForwardOnlySink {
            fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
                Ok(true)
            }
            fn play_for(
                &self,
                _: &AudioChunk,
                _: &AtomicBool,
                _: i64,
                _: &TurnRoute,
            ) -> anyhow::Result<crate::engines::traits::Delivery> {
                Ok(crate::engines::traits::Delivery::Forwarded)
            }
            fn drain(&self, _: i64, _: &AtomicBool) -> crate::engines::traits::Delivery {
                crate::engines::traits::Delivery::Forwarded
            }
            fn stop(&self) {}
        }
        let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
            send(AudioChunk {
                pcm: vec![1u8; 4096],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock),
            sink: Arc::new(ForwardOnlySink),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let brain = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"inner_thought":"ok","voice":"Forwarded line."}"#.to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let cm = ContinuousMind::with_client(
            mind.clone(),
            brain,
            voice.clone(),
            bus.clone(),
            rt.handle().clone(),
        );
        cm.set_his_lang(Lang::Ja);

        let opts = UserInputOptions {
            voice: true,
            input_kind: InputKind::Voice,
            double_beat: Some(false),
            route: TurnRoute::new("wife-mobile", "phone-1"),
            ..Default::default()
        };
        let outcome = cm.handle_user_input("hello", opts).unwrap();
        let ch = voice.playback(outcome.turn_id).expect("voiced").lock().completion();
        let status = ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert_eq!(status, "forwarded");
        assert_eq!(
            mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(),
            0,
            "unconfirmed forwarded audio must stay pending"
        );
        assert_eq!(cm.state.lock().epoch.turns.len(), 0);

        // Mobile confirms playback -> promotes to self and commits epoch once.
        let upgraded = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
            turn_id: outcome.turn_id,
            played: true,
            samples: 2048,
            is_final: true,
        });
        assert_eq!(upgraded, Some("full"));
        assert_eq!(mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(), 1);
        assert_eq!(cm.state.lock().epoch.turns.len(), 1);

        // Late/duplicate failure receipt must NOT regress confirmed playback or duplicate epoch.
        let late = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
            turn_id: outcome.turn_id,
            played: false,
            samples: 0,
            is_final: true,
        });
        assert_eq!(late, Some("full"));
        assert_eq!(mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(), 1);
        assert_eq!(cm.state.lock().epoch.turns.len(), 1);

        // Non-final partial receipt on another turn must never prematurely upgrade to full.
        let opts2 = UserInputOptions {
            voice: true,
            input_kind: InputKind::Voice,
            double_beat: Some(false),
            route: TurnRoute::new("wife-mobile", "phone-1"),
            ..Default::default()
        };
        let out2 = cm.handle_user_input("second", opts2).unwrap();
        let ch2 = voice.playback(out2.turn_id).expect("voiced").lock().completion();
        assert_eq!(ch2.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "forwarded");
        let mid = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
            turn_id: out2.turn_id,
            played: true,
            samples: 512,
            is_final: false,
        });
        assert_eq!(mid, None, "non-final mobile receipt must never upgrade turn to full");
        assert_eq!(mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(), 1);

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn p0_3_due_thread_marked_asked_only_after_confirmed_delivery() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_p0_3_due_thread_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp, "char_due", "Aoi");
        let bus = Bus::new();

        struct SwitchableSink(AtomicBool);
        impl crate::drivers::waveout_sink::AudioSink for SwitchableSink {
            fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
                Ok(self.0.load(Ordering::Acquire))
            }
            fn play_for(
                &self,
                _: &AudioChunk,
                _: &AtomicBool,
                _: i64,
                _: &TurnRoute,
            ) -> anyhow::Result<crate::engines::traits::Delivery> {
                if self.0.load(Ordering::Acquire) {
                    Ok(crate::engines::traits::Delivery::Forwarded)
                } else {
                    Ok(crate::engines::traits::Delivery::Failed)
                }
            }
            fn drain(&self, _: i64, _: &AtomicBool) -> crate::engines::traits::Delivery {
                if self.0.load(Ordering::Acquire) {
                    crate::engines::traits::Delivery::Forwarded
                } else {
                    crate::engines::traits::Delivery::Failed
                }
            }
            fn stop(&self) {}
        }

        let sink = Arc::new(SwitchableSink(AtomicBool::new(false)));
        let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
            send(AudioChunk {
                pcm: vec![1u8; 4096],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock),
            sink: sink.clone(),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let brain = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"interpretation":"due","inner_thought":"ask","voice":"How did the meeting go?"}"#.to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let cm = ContinuousMind::with_client(
            mind.clone(),
            brain,
            voice.clone(),
            bus.clone(),
            rt.handle().clone(),
        );
        cm.set_his_lang(Lang::Ja);

        let now = unix_now();
        mind.threads.apply(
            &[json!({
                "operation": "open",
                "owner": "her",
                "summary": "job interview",
                "follow_up_at": now - 600.0
            })],
            None,
            Some(now - 3600.0),
        );
        let due_initial = mind.threads.due(Some(now), true);
        assert_eq!(due_initial.len(), 1);
        let tid = due_initial[0].id;

        // 1. Rejected playback must NOT mark the thread as asked.
        let fail_out = cm
            .run_proactive_turn(ProactiveTurnRequest {
                beat_mode: BeatMode::Proactive,
                trigger_note: "due interview".into(),
                reason: "due_thread".into(),
                voice: true,
                due_thread_id: Some(tid),
                ..Default::default()
            })
            .unwrap();
        let fail_ch = voice.playback(fail_out.turn_id).expect("voiced").lock().completion();
        assert_eq!(fail_ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "failed");
        assert_eq!(
            mind.threads.due(Some(now + 10.0), true).len(),
            1,
            "failed due_thread audio must not mark_asked"
        );

        // 2. Forwarded audio stays un-asked until remote confirmation arrives.
        sink.0.store(true, Ordering::Release);
        let fwd_out = cm
            .run_proactive_turn(ProactiveTurnRequest {
                beat_mode: BeatMode::Proactive,
                trigger_note: "due interview".into(),
                reason: "due_thread".into(),
                voice: true,
                due_thread_id: Some(tid),
                route: TurnRoute::new("wife-mobile", "phone-1").into(),
                ..Default::default()
            })
            .unwrap();
        let fwd_ch = voice.playback(fwd_out.turn_id).expect("voiced").lock().completion();
        assert_eq!(fwd_ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "forwarded");
        assert_eq!(
            mind.threads.due(Some(now + 10.0), true).len(),
            1,
            "unconfirmed forwarded due_thread must not mark_asked yet"
        );

        // 3. Final remote playback confirmation marks the thread as asked.
        let status = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
            turn_id: fwd_out.turn_id,
            played: true,
            samples: 2048,
            is_final: true,
        });
        assert_eq!(status, Some("full"));
        assert!(
            mind.threads.due(Some(now + 10.0), true).is_empty(),
            "confirmed due_thread playback must call mark_asked"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn p1_2_async_delivery_commit_during_turn2_prep_never_loses_turn1_epoch() {
        struct BarrierEmbedder {
            armed: AtomicBool,
            entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
            release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
        }
        impl crate::engines::traits::MultimodalEmbedder for BarrierEmbedder {
            fn embed_texts(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                if self.armed.swap(false, Ordering::AcqRel) {
                    if let Some(tx) = self.entered_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.release_rx.lock().take() {
                        let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
                    }
                }
                Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
            }
            fn embed_image_rgb(&self, _: &RgbFrame) -> anyhow::Result<Vec<f32>> {
                Ok(vec![1.0, 0.0])
            }
        }
        struct ForwardOnlySink;
        impl crate::drivers::waveout_sink::AudioSink for ForwardOnlySink {
            fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
                Ok(true)
            }
            fn play_for(
                &self,
                _: &AudioChunk,
                _: &AtomicBool,
                _: i64,
                _: &TurnRoute,
            ) -> anyhow::Result<crate::engines::traits::Delivery> {
                Ok(crate::engines::traits::Delivery::Forwarded)
            }
            fn drain(&self, _: i64, _: &AtomicBool) -> crate::engines::traits::Delivery {
                crate::engines::traits::Delivery::Forwarded
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_p1_2_epoch_race_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp, "char_race", "Aoi");
        let bus = Bus::new();
        let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
            send(AudioChunk {
                pcm: vec![1u8; 4096],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock),
            sink: Arc::new(ForwardOnlySink),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let brain = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"inner_thought":"ok","voice":"Reply line."}"#.to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        let embedder = Arc::new(BarrierEmbedder {
            armed: AtomicBool::new(false),
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
        });
        let world = Arc::new(LiveWorld::new());
        let sub = Arc::new(SubconsciousAttention::new(
            Arc::clone(&world),
            brain.clone() as Arc<dyn BrainClient>,
            Some(embedder.clone() as Arc<dyn crate::engines::traits::MultimodalEmbedder>),
            None,
        ));
        let outputs = Arc::new(OutputRegistry::new(Arc::clone(&world)));
        let tool_ctx = ToolContext::default();
        let tools = Arc::new(ToolDispatcher::new(tool_ctx.clone()));
        let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
            mind: mind.clone(),
            brain: brain.clone() as Arc<dyn BrainClient>,
            world: Arc::clone(&world),
            subconscious: sub,
            outputs,
            voice_out: voice.clone(),
            bus: bus.clone(),
            tools,
            tool_ctx,
            rt_handle: rt.handle().clone(),
        }));
        cm.set_his_lang(Lang::Ja);

        // Turn 1: voiced forwarded turn (pending remote receipt, epoch still empty).
        let out1 = cm
            .handle_user_input(
                "turn one",
                UserInputOptions {
                    voice: true,
                    input_kind: InputKind::Voice,
                    double_beat: Some(false),
                    route: TurnRoute::new("wife-mobile", "phone-1"),
                    ..Default::default()
                },
            )
            .unwrap();
        let ch1 = voice.playback(out1.turn_id).expect("voiced").lock().completion();
        assert_eq!(ch1.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "forwarded");
        assert_eq!(cm.state.lock().epoch.turns.len(), 0);

        // Arm barrier inside ExternalAttention::select during Turn 2's off-lock preparation.
        embedder.armed.store(true, Ordering::Release);
        let cm_t2 = Arc::clone(&cm);
        let t2 = std::thread::spawn(move || {
            cm_t2
                .handle_user_input(
                    "turn two",
                    UserInputOptions {
                        voice: false,
                        double_beat: Some(false),
                        route: TurnRoute::new("wife-mobile", "phone-1"),
                        ..Default::default()
                    },
                )
                .unwrap()
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("Turn 2 must enter off-lock ExternalAttention preparation");

        // While Turn 2 is paused outside self.state.lock(), settle Turn 1 asynchronously!
        let status1 = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
            turn_id: out1.turn_id,
            played: true,
            samples: 2048,
            is_final: true,
        });
        assert_eq!(status1, Some("full"));
        assert_eq!(cm.state.lock().epoch.turns.len(), 1);

        // Release Turn 2 to finish preparing and commit: Turn 1 must NOT be overwritten!
        let _ = release_tx.send(());
        let _out2 = t2.join().unwrap();
        let turns = &cm.state.lock().epoch.turns;
        assert_eq!(
            turns.len(),
            2,
            "Turn 2 off-lock preparation must preserve Turn 1's concurrent async epoch commit"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn p1_2_set_context_tier_during_offlock_prep_is_never_overwritten() {
        struct TierBarrierEmbedder {
            armed: AtomicBool,
            entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
            release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
        }
        impl crate::engines::traits::MultimodalEmbedder for TierBarrierEmbedder {
            fn embed_texts(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                if self.armed.swap(false, Ordering::AcqRel) {
                    if let Some(tx) = self.entered_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.release_rx.lock().take() {
                        let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
                    }
                }
                Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
            }
            fn embed_image_rgb(&self, _: &RgbFrame) -> anyhow::Result<Vec<f32>> {
                Ok(vec![1.0, 0.0])
            }
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_p1_2_tier_race_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp, "char_tier", "Aoi");
        let bus = Bus::new();
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let brain = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"inner_thought":"ok","voice":"Tier safe."}"#.to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        let embedder = Arc::new(TierBarrierEmbedder {
            armed: AtomicBool::new(true),
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
        });
        let world = Arc::new(LiveWorld::new());
        let sub = Arc::new(SubconsciousAttention::new(
            Arc::clone(&world),
            brain.clone() as Arc<dyn BrainClient>,
            Some(embedder.clone() as Arc<dyn crate::engines::traits::MultimodalEmbedder>),
            None,
        ));
        let outputs = Arc::new(OutputRegistry::new(Arc::clone(&world)));
        let tool_ctx = ToolContext::default();
        let tools = Arc::new(ToolDispatcher::new(tool_ctx.clone()));
        let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
            mind: mind.clone(),
            brain: brain.clone() as Arc<dyn BrainClient>,
            world: Arc::clone(&world),
            subconscious: sub,
            outputs,
            voice_out: voice,
            bus: bus.clone(),
            tools,
            tool_ctx,
            rt_handle: rt.handle().clone(),
        }));
        cm.set_his_lang(Lang::Ja);
        assert_eq!(cm.context_tier(), ContextTier::Daily131K);

        let cm_turn = Arc::clone(&cm);
        let worker = std::thread::spawn(move || {
            cm_turn
                .handle_user_input(
                    "tier switch check",
                    UserInputOptions {
                        voice: false,
                        double_beat: Some(false),
                        ..Default::default()
                    },
                )
                .unwrap()
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("turn must enter off-lock ExternalAttention preparation");

        // Trigger async VRAM tier switch while turn is preparing outside self.state.lock().
        cm.set_context_tier(true);
        assert_eq!(cm.context_tier(), ContextTier::Game32K);

        let _ = release_tx.send(());
        let _outcome = worker.join().unwrap();
        assert_eq!(
            cm.context_tier(),
            ContextTier::Game32K,
            "off-lock turn preparation must not overwrite concurrent set_context_tier update"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn p1_2_final_voice_queue_delivers_reliably_and_drops_stale_epoch() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_p1_2_voice_q_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind_a = make_test_mind(&tmp.join("a"), "char_a", "Aoi");
        let mind_b = make_test_mind(&tmp.join("b"), "char_b", "Rei");
        let bus = Bus::new();
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let brain = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"inner_thought":"ok","voice":"Heard you."}"#.to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let cm = Arc::new(ContinuousMind::with_client(
            mind_a.clone(),
            brain,
            voice,
            bus.clone(),
            rt.handle().clone(),
        ));
        cm.set_his_lang(Lang::Ja);
        let world = cm.world();
        let sub = cm.subconscious();
        let pump = crate::mind_loop::schedulers::SubconsciousPump::start(
            Arc::clone(&world),
            Arc::clone(sub),
            Arc::clone(&cm),
            rt.handle(),
        );

        let owner_a = cm.activation();
        world.emit_owned(
            Arc::clone(&owner_a),
            crate::senses::world_state::SensoryPulse::UserVoice {
                timing: None,
                text: "first voice line".into(),
                alt_hint: String::new(),
                prosody: String::new(),
                route: TurnRoute::default(),
                at: unix_now(),
            },
        );
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while mind_a.db.events(Some(&["user"]), 0, 0.0, 10, None).is_empty()
            && std::time::Instant::now() < dl
        {
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        assert_eq!(mind_a.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 1);

        // Switch A -> B -> A: epoch advances monotonically; pulses bound to old owner_a are dropped.
        let epoch_a1 = owner_a.character_activation_epoch;
        cm.set_mind(mind_b.clone());
        let epoch_b = cm.activation().character_activation_epoch;
        cm.set_mind(mind_a.clone());
        let epoch_a2 = cm.activation().character_activation_epoch;
        assert!(epoch_a1 < epoch_b && epoch_b < epoch_a2);

        world.emit_owned(
            owner_a,
            crate::senses::world_state::SensoryPulse::UserVoice {
                timing: None,
                text: "stale voice from old A".into(),
                alt_hint: String::new(),
                prosody: String::new(),
                route: TurnRoute::default(),
                at: unix_now(),
            },
        );
        std::thread::sleep(std::time::Duration::from_millis(120));
        assert_eq!(
            mind_a.db.events(Some(&["user"]), 0, 0.0, 10, None).len(),
            1,
            "stale activation voice pulse must be dropped after A -> B -> A"
        );

        pump.stop();
        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn arch7_stage1_speculative_prefill_uses_hot_recall_without_db_mutation() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_arch7_hot_recall_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp.join("a"), "char_hot", "Aoi");
        let now = unix_now();
        let mem_id = mind
            .memory
            .remember(
                "He loves drinking matcha latte on rainy evenings.",
                "user_statement",
                None,
                Some(now - 600.0),
                Some(0.85),
            )
            .unwrap();
        assert!(mem_id > 0);

        let bus = Bus::new();
        let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let brain = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"inner_thought":"ok","voice":"Warm matcha sounds nice."}"#.to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let cm = Arc::new(ContinuousMind::with_client(
            mind.clone(),
            brain,
            voice,
            bus.clone(),
            rt.handle().clone(),
        ));
        cm.set_his_lang(Lang::Ja);

        let epoch = cm.activation().character_activation_epoch;
        mind.memory.rebuild_hot_index(epoch, Some(now)).unwrap();
        let rev_before = mind.db.hot_index_revision();
        let events_before = mind.db.events(None, 0, 0.0, 50, None).len();

        cm.speculative_prefill_asr_for(Some(42), "Want some matcha latte tonight?");
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cm.speculative_prefill_metrics().hot_recall_hits == 0
            && std::time::Instant::now() < dl
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            cm.speculative_prefill_metrics().hot_recall_hits,
            1,
            "Stage-1 speculative prefill must hit read-only speculative_hot_recall"
        );
        assert_eq!(
            mind.db.hot_index_revision(),
            rev_before,
            "speculative prefill must perform zero DB mutations"
        );
        assert_eq!(
            mind.db.events(None, 0, 0.0, 50, None).len(),
            events_before,
            "speculative prefill must not insert DB events"
        );

        // Atomic rollback cancels speculative state cleanly with zero side effects.
        assert!(cm.cancel_speculative_prefill(Some(42)));
        assert_eq!(cm.speculative_prefill_metrics().rolled_back, 1);
        assert_eq!(mind.db.hot_index_revision(), rev_before);

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn arch8_policy_suppressed_vocal_replan_never_sticks_mind_phase_in_replanning() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_arch8_phase_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");

        // Disable proactive speech so `run_proactive_turn` exits early via `suppressed_by_policy`.
        let settings = wife_mind::preference_policy::Settings::parse(
            serde_json::json!({ "proactive_enabled": false }),
        )
        .unwrap();
        assert!(mind.db.save_requirement(
            "disable proactive",
            None,
            Some(99.0),
            None,
            Some(&settings),
        ));
        assert!(!PreferencePolicy::from_db(&mind.db).proactive_enabled);

        let bus = Bus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let brain: Arc<dyn BrainClient> = Arc::new(FollowBeatBrain {
            reply_json: r#"{"reply":"ok","inner_thought":"ok"}"#.to_string(),
        });
        let cm = ContinuousMind::with_client(
            Arc::clone(&mind),
            brain,
            voice_out,
            bus.clone(),
            rt.handle().clone(),
        );

        let dir = cm.continuous_bridge().evaluate_vocal_burst(
            crate::mind_loop::continuous_bridge::VocalBurstEvalInput {
                channel: wife_continuous::ChannelId::AmbientCough,
                intensity: 1.0,
                phase: MindPhase::Speaking,
                tts_speaking: true,
                should_wake_conscious: true,
                now: 100.0,
            },
        );
        assert!(dir.should_replan);
        assert!(cm.apply_continuous_directive(dir, "vocal: cough"));
        assert_eq!(
            cm.mind_phase(),
            MindPhase::Idle,
            "apply_continuous_directive must never leave an unguarded Replanning state"
        );

        let outcome = cm
            .run_proactive_turn(ProactiveTurnRequest {
                beat_mode: BeatMode::Continue,
                trigger_note: "vocal: cough".into(),
                reason: "vocal: cough".into(),
                voice: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(outcome.reason, "suppressed_by_policy");
        assert_eq!(
            cm.mind_phase(),
            MindPhase::Idle,
            "policy-suppressed replan must always return MindPhase to Idle"
        );

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn arch8_zero_heard_cancelled_async_tts_rolls_back_kv_once_without_committing_epoch() {
        struct RecordingDeliveryBrain {
            commits: Mutex<Vec<(String, String)>>,
        }
        impl BrainClient for RecordingDeliveryBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_chunk: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                on_chunk(r#"{"reply":"ok","inner_thought":"ok"}"#);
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
            fn commit_delivered_text(&self, full: &str, heard: &str) {
                self.commits.lock().push((full.to_string(), heard.to_string()));
            }
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_arch8_zero_heard_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");
        let rec_brain = Arc::new(RecordingDeliveryBrain {
            commits: Mutex::new(Vec::new()),
        });
        let brain_dyn: Arc<dyn BrainClient> = rec_brain.clone();
        let bus = Bus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let cm = ContinuousMind::with_client(
            Arc::clone(&mind),
            Arc::clone(&brain_dyn),
            voice_out,
            bus.clone(),
            rt.handle().clone(),
        );
        let owner = cm.activation();
        let commit = PendingDeliveryCommit {
            owner: Arc::clone(&owner),
            mind: Arc::clone(&mind),
            brain: brain_dyn,
            state: Arc::clone(&cm.state),
            world: Arc::clone(&cm.world),
            external_attention: Arc::clone(&cm.external_attention),
            livekit_turn: None,
            epoch_counter: Arc::clone(&cm.epoch_counter),
            post_turn: cm.post_turn.clone(),
            tools: Arc::clone(&cm.tools.read()),
            tool_ctx: cm.tool_ctx.read().clone(),
            outputs: Arc::clone(&cm.outputs),
            his_lang: Lang::En,
            turn_id: 77,
            user_event_id: None,
            user_text: "tell me a story".into(),
            full_spoken: "Long unspoken sentence that never played.".into(),
            raw_stream: r#"{"voice":"Long unspoken sentence that never played."}"#.into(),
            current_user_content: "tell me a story".into(),
            emitted_revisions: Vec::new(),
            emitted_memory_ids: Vec::new(),
            surfaced_spatiotemporal: Vec::new(),
            pending_care: None,
            due_thread_id: None,
            approx_total_tokens: 64,
            is_proactive: false,
            first_event_id: None,
            now: 1_770_000_000.0,
            progress: Mutex::new(DeliveryCommitState {
                committed_epoch: false,
                consumed_cooldowns: false,
                scheduled_post_turn: false,
                rolled_back_zero_heard: false,
                committed_len: 0,
            }),
        };

        // Call twice with empty confirmed_text + cancelled status -> idempotent single KV rollback.
        for _ in 0..2 {
            commit.apply(PlaybackSettlement {
                status: "cancelled",
                first: None,
                tail: None,
                confirmed_text: String::new(),
                chat_text: false,
            });
        }
        let calls = rec_brain.commits.lock().clone();
        assert_eq!(
            calls,
            vec![("Long unspoken sentence that never played.".to_string(), String::new())],
            "zero-heard cancelled async TTS must invoke commit_delivered_text(full, \"\") once"
        );
        assert!(
            cm.state.lock().epoch.turns.is_empty(),
            "zero-heard cancelled utterance must not commit unspoken text into epoch history"
        );
        assert!(cm.pending_interrupted_thought().is_some());

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
