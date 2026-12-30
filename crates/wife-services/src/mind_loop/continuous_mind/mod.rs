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

mod post_turn;
mod speculative;
mod turn_prepare;
mod turn_stream;
#[cfg(test)]
mod tests;

pub use post_turn::{aligned_mind_call, PostTurnExecutor};
pub use speculative::{InterruptedThoughtContext, SpeculativePrefillMetrics};
pub use turn_stream::SubtitleRequestInput;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use chrono::{FixedOffset, TimeZone, Timelike};
use parking_lot::Mutex;
use serde_json::{json, Value};
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent, OutputId};
use wife_i18n::{Lang, LocaleContext};
use wife_mind::acting::ToolDescriptor;
use wife_mind::brain::{BrainClient, Mind, TurnRoute};
use wife_mind::capability::{CapabilitySet, TurnInputPresence};
use wife_mind::context_epoch::{ContextEpochState, ContextTier};
use wife_mind::daily_slices;
use wife_mind::life;
use wife_mind::policy::{
    CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority, PreferencePolicy,
};
use wife_mind::provenance::{
    AddonInteraction, DesktopOwnerChannel, MobileOwnerChannel, VerifiedOwnerUtterance,
};
use wife_mind::slots::{
    ExperienceLevel, HrLevel, InputKind as SlotInputKind, IntimacyPhaseKind, PhoneStateKind,
    PostureKind, SensePayload, SenseSlotId, SleepPhaseKind, SleepVoiceMode, SlotValue, SomaticKind,
    SpatiotemporalCue,
};
use wife_mind::snapshot::BeatMode;
use wife_mind::steering::{self, ControlVectorEntry, CANONICAL_EMOTIONS_16};

use crate::mind_loop::affective_kernel::{default_steering_table, AffectiveKernel};
use crate::mind_loop::external_attention::{
    AttentionSelectRequest, AttentionSelection, ExternalAttention,
};
use crate::mind_loop::inbox::Inbox;
use crate::mind_loop::proactive_arbiter::{ProactiveArbiter, WakeCandidate, WakeSource};
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::models::rgb_frame::RgbFrame;
use crate::models::turn_livekit::LiveKitTurnOrt;
use crate::outputs::tools::registry::ToolRegistry;
use crate::outputs::tools::tool_dispatcher::{ToolContext, ToolDispatcher};
use crate::outputs::voice::companionship_beds::{
    ClingingBreathContext, ClingingBreathPlayer, SleepAmbienceRunner,
};
use crate::outputs::voice::sleep_ambience_dsp::{
    BedtimePhase, BedtimeSignals, BedtimeStateMachine, SleepCompanionLoop, SleepCompanionPhase,
    SleepSignals, BEDTIME_FADE_IN_SECS,
};
use crate::outputs::voice::spatial_presence::Presence;
use crate::outputs::voice::voice_out::{RemotePlaybackReceipt, VoiceOutPipeline};
use crate::senses::cerebellum::{
    AtomicMindPhase, CerebellumRuntime, ContinuousEventDirective, ContinuousRuntimeConfig,
    ContinuousTelemetrySnapshot, ContinuousTickerCallbacks, ContinuousTickerMode,
    ExpressionDirectiveEvent, MindPhase, OverdueSilenceEvent, TickerLiveHandles,
};
use crate::senses::world_state::{Activation, FrameSource, LiveWorld, SleepCompanionState};

use speculative::{SpeculativeMetricsCounters, SpeculativePrefillHandle};
pub use turn_prepare::SyncQueryRequest;
use turn_prepare::{PrepareUserResult, PrepareUserTurnRequest};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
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
    let her = wife_i18n::global().her();
    tz.timestamp_opt(now as i64, 0)
        .single()
        .map(|dt| wife_mind::clock::format_clock_anchor(&her, &dt))
        .unwrap_or_default()
}

struct CompanionSlotSync<'a> {
    world: &'a LiveWorld,
    rel: &'a wife_mind::relationship::RelationshipState,
    somatic: &'a wife_mind::emotions::SomaticState,
    aroused: f64,
    now: f64,
}

struct ProactiveCompanionCommit<'a> {
    mind: &'a Mind,
    world: &'a LiveWorld,
    policy: &'a PolicyAuthority,
    event_id: Option<i64>,
    now: f64,
}

fn project_somatic_kind(
    somatic: &wife_mind::emotions::SomaticState,
    aroused: f64,
) -> Option<SomaticKind> {
    use wife_mind::emotion_constants::{
        FeelingId, AFTERGLOW_RENDER_MIN, AROUSED_USER, SLEEPINESS_RENDER_MIN,
    };
    if somatic.afterglow >= AFTERGLOW_RENDER_MIN {
        Some(SomaticKind::Afterglow)
    } else if aroused >= AROUSED_USER {
        Some(SomaticKind::Arousal)
    } else if somatic.sleepiness >= SLEEPINESS_RENDER_MIN {
        Some(SomaticKind::Sleepiness)
    } else if let Some((ref name, _, _)) = somatic.mood_inertia {
        FeelingId::from_ascii_id(name).map(SomaticKind::Inertia)
    } else {
        None
    }
}

fn experience_level_from_sex_count(sex_count: u32) -> ExperienceLevel {
    match sex_count {
        0 => ExperienceLevel::L0,
        1..=2 => ExperienceLevel::L1,
        3..=7 => ExperienceLevel::L2,
        _ => ExperienceLevel::L3,
    }
}

fn shared_phase_to_slot(
    phase: wife_mind::relationship::SharedPhase,
) -> IntimacyPhaseKind {
    use wife_mind::relationship::SharedPhase;
    match phase {
        SharedPhase::Approach => IntimacyPhaseKind::Approach,
        SharedPhase::Mutual => IntimacyPhaseKind::Mutual,
        SharedPhase::Slower => IntimacyPhaseKind::Slower,
        SharedPhase::Aftercare => IntimacyPhaseKind::Aftercare,
    }
}

fn sync_somatic_and_warm_slots(ctx: &CompanionSlotSync<'_>) {
    if let Some(kind) = project_somatic_kind(ctx.somatic, ctx.aroused) {
        ctx.world.record_her_somatic(kind, ctx.now);
    } else {
        ctx.world.clear_sense_slot(SenseSlotId::HerSomatic);
    }
    if ctx.rel.is_climate_warm(ctx.now) {
        ctx.world.record_climate_warm(ctx.now);
    } else {
        ctx.world.clear_sense_slot(SenseSlotId::ClimateWarm);
    }
}

fn record_proactive_turn_companion_state(ctx: &ProactiveCompanionCommit<'_>) {
    use wife_mind::emotion_constants::FeelingId;
    use wife_mind::emotions::EmotionEvent;
    let stage_override = ctx
        .policy
        .snapshot()
        .preferences
        .relationship_stage_override;
    ctx.mind.emotions.on_event(&EmotionEvent {
        kind: "proactive_output",
        event_id: ctx.event_id,
        now: Some(ctx.now),
        stage_override,
        allows: None,
    });
    let tz = ctx.mind.tz.local_minus_utc();
    let rel = wife_mind::relationship::RelationshipState::load(&ctx.mind.db);
    let stage = rel.effective_stage(stage_override);
    let emo_vals = ctx
        .mind
        .emotions
        .values_for_stage_with_tz(stage, Some(ctx.now), tz);
    let aroused = emo_vals
        .get(FeelingId::Aroused.as_str())
        .copied()
        .unwrap_or(0.0);
    let mut somatic = wife_mind::emotions::SomaticState::load(&ctx.mind.db);
    somatic.decay_with_tz(ctx.now, tz);
    somatic.save(&ctx.mind.db);
    sync_somatic_and_warm_slots(&CompanionSlotSync {
        world: ctx.world,
        rel: &rel,
        somatic: &somatic,
        aroused,
        now: ctx.now,
    });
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
    default_steering_table()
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
    pub voice_timing: Option<crate::models::timing::VoiceTiming>,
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
            recipient: body
                .get("character")
                .and_then(Value::as_str)
                .map(str::to_owned),
            msg_id: body
                .get("msg_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            character_activation_epoch: body
                .get("character_activation_epoch")
                .and_then(Value::as_u64),
            attach_camera: body
                .get("attach_camera")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            attach_screen: body
                .get("attach_screen")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            visual_requested: input_kind == InputKind::Photo
                || body
                    .get("visual_requested")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            seen: body
                .get("seen")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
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

struct PrethoughtTurn {
    assembled: turn_prepare::AssembledTurnRequest,
    epoch_after: ContextEpochState,
    raw_stream: String,
}

enum PendingVoicePrethinkState {
    Pending,
    Ready(Box<PrethoughtTurn>),
    Cancelled,
}

struct PendingVoicePrethink {
    owner_epoch: u64,
    character_id: String,
    normalized_text: String,
    base_epoch_mutation_seq: u64,
    route: TurnRoute,
    cancel: Arc<AtomicBool>,
    state: Arc<(std::sync::Mutex<PendingVoicePrethinkState>, std::sync::Condvar)>,
}

impl PendingVoicePrethink {
    fn mark_cancelled(&self) {
        self.cancel.store(true, Ordering::Release);
        let (lock, cv) = &*self.state;
        if let Ok(mut guard) = lock.lock() {
            *guard = PendingVoicePrethinkState::Cancelled;
            cv.notify_all();
        }
    }
}

struct PendingVoiceEntry {
    text: String,
    opts: UserInputOptions,
    prethink: Option<Arc<PendingVoicePrethink>>,
}

/// Single-owner serialized inner state for `ContinuousMind` (eliminating the legacy 25-lock god-struct).
struct MindLoopState {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    epoch: ContextEpochState,
    last_sense_revisions: HashMap<SenseSlotId, u64>,
    epoch_mutation_seq: u64,
    route: TurnRoute,
    pending_voice: Option<PendingVoiceEntry>,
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
        let day_key = local_day_key_for(unix_now(), mind.tz);
        let tier = ContextTier::from_n_ctx(n_ctx);
        let epoch = ContextEpochState::load_from_db(&mind.db, tier, day_key.clone())
            .unwrap_or_else(|err| {
                tracing::error!(%err, "failed to load context epoch from db; initializing fresh epoch");
                ContextEpochState::new(tier, day_key)
            });
        Self {
            owner,
            mind,
            epoch,
            last_sense_revisions: HashMap::new(),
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

/// Optional immutable runtime extras passed in ONE single pass into `ContinuousMind::new`
/// (ZERO post-init `.set_*()` / `.attach_*()` patches!).
pub struct ContinuousMindExtras {
    pub cvec_table: Vec<ControlVectorEntry>,
    pub total_l1_cap: Option<f64>,
    pub sleep_runner: Option<Arc<SleepAmbienceRunner>>,
    pub clinging_breath: Option<Arc<ClingingBreathPlayer>>,
    pub livekit_turn: Option<Arc<LiveKitTurnOrt>>,
    pub user_height_cm: Option<f64>,
    pub doll_height_cm: Option<f64>,
    pub his_lang: Lang,
    pub sync_post_turn: bool,
}

impl Default for ContinuousMindExtras {
    fn default() -> Self {
        Self {
            cvec_table: default_control_vector_table(),
            total_l1_cap: Some(steering::default_total_l1_cap()),
            sleep_runner: None,
            clinging_breath: None,
            livekit_turn: None,
            user_height_cm: None,
            doll_height_cm: None,
            his_lang: wife_i18n::global().his().lang(),
            sync_post_turn: false,
        }
    }
}

/// Typed bundle for `ContinuousMind::with_client_and_extras` (<= 5 params).
pub struct ContinuousMindClientConfig {
    pub mind: Arc<Mind>,
    pub brain: Arc<dyn BrainClient>,
    pub voice_out: Arc<VoiceOutPipeline>,
    pub output_bus: OutputBus,
    pub rt_handle: tokio::runtime::Handle,
    pub extras: ContinuousMindExtras,
}

/// Configuration bundle for immutable single-pass construction of `ContinuousMind` (Layer 4 `bootstrap.rs`).
pub struct ContinuousMindConfig {
    pub mind: Arc<Mind>,
    pub brain: Arc<dyn BrainClient>,
    pub world: Arc<LiveWorld>,
    pub policy: Arc<PolicyAuthority>,
    pub affective: Arc<AffectiveKernel>,
    pub proactive_arbiter: Arc<ProactiveArbiter>,
    pub subconscious: Arc<SubconsciousAttention>,
    pub output_bus: OutputBus,
    pub voice_out: Arc<VoiceOutPipeline>,
    pub tool_registry: Arc<ToolRegistry>,
    pub rt_handle: tokio::runtime::Handle,
    pub extras: ContinuousMindExtras,
}

/// Single-owner Continuous Living-Mind orchestrator (immutable per `CharacterSession`,
/// ZERO post-init `.set_*()` / `.attach_*()` patches!).
pub struct ContinuousMind {
    /// Serialized conscious turn mutex (single owner of KV stream & epoch state).
    turn_lock: Mutex<()>,
    inbox: Inbox,
    /// Serializes automatic Schema v6 card compilation against foreground turns & background compiles.
    card_compile_lock: Mutex<()>,
    /// Non-reentrant gate preventing overlapping offline `reflection`/`profile`/`consolidation` cycles.
    offline_pass_lock: Mutex<()>,
    state: Arc<Mutex<MindLoopState>>,
    brain: Arc<dyn BrainClient>,
    world: Arc<LiveWorld>,
    policy: Arc<PolicyAuthority>,
    affective: Arc<AffectiveKernel>,
    proactive_arbiter: Arc<ProactiveArbiter>,
    subconscious: Arc<SubconsciousAttention>,
    external_attention: Arc<ExternalAttention>,
    output_bus: OutputBus,
    voice_out: Arc<VoiceOutPipeline>,
    tool_registry: Arc<ToolRegistry>,
    post_turn: PostTurnExecutor,
    preparing_voice: AtomicBool,
    speculative_prefill: Mutex<Option<Arc<SpeculativePrefillHandle>>>,
    speculative_metrics: SpeculativeMetricsCounters,
    epoch_counter: Arc<AtomicU64>,
    busy: Arc<AtomicBool>,
    mind_phase: Arc<AtomicMindPhase>,
    cerebellum: Arc<CerebellumRuntime>,
    sleep_companion: SleepCompanionLoop,
    sleep_runner: Option<Arc<SleepAmbienceRunner>>,
    clinging_breath: Option<Arc<ClingingBreathPlayer>>,
    livekit_turn: Option<Arc<LiveKitTurnOrt>>,
    user_height_cm: AtomicU64,
    doll_height_cm: AtomicU64,
}

/// Public alias preserving ergonomic external naming (`wife_services::conversation::ConversationCoordinator`).
pub type ConversationCoordinator = ContinuousMind;

impl ContinuousMind {
    pub fn new(cfg: ContinuousMindConfig) -> Self {
        let n_ctx = cfg.brain.slot_context().unwrap_or(131_072);
        let user_height_cm = cfg
            .extras
            .user_height_cm
            .filter(|h| h.is_finite() && *h > 0.0)
            .unwrap_or(wife_core::config::DEFAULT_USER_HEIGHT_CM);
        let doll_height_cm = cfg
            .extras
            .doll_height_cm
            .filter(|h| h.is_finite() && *h > 0.0)
            .or_else(|| {
                cfg.mind
                    .character
                    .profile
                    .get("doll_height_cm")
                    .and_then(Value::as_f64)
                    .filter(|h| h.is_finite() && *h > 0.0)
            })
            .unwrap_or(wife_core::config::DEFAULT_DOLL_HEIGHT_CM);
        let owner = cfg.world.activate(&cfg.mind.character.id);
        let state = MindLoopState::new(cfg.mind, n_ctx, owner);
        let init_epoch = state.epoch.epoch_id.max(1);
        let external_attention = Arc::new(ExternalAttention::new(
            Arc::clone(&cfg.world),
            cfg.subconscious.embedder(),
            cfg.subconscious.intuition(),
        ));
        if !cfg.output_bus.registered_sinks().contains(&OutputId::Voice) {
            cfg.output_bus.register_sink(
                Arc::clone(&cfg.voice_out) as Arc<dyn wife_core::output_bus::OutputSink>,
            );
        }
        let post_turn = PostTurnExecutor::new_with_mode(cfg.rt_handle, cfg.extras.sync_post_turn);
        Self {
            turn_lock: Mutex::new(()),
            inbox: Inbox::default(),
            card_compile_lock: Mutex::new(()),
            offline_pass_lock: Mutex::new(()),
            state: Arc::new(Mutex::new(state)),
            brain: cfg.brain,
            world: cfg.world,
            policy: cfg.policy,
            affective: cfg.affective,
            proactive_arbiter: cfg.proactive_arbiter,
            subconscious: cfg.subconscious,
            external_attention,
            output_bus: cfg.output_bus,
            voice_out: cfg.voice_out,
            tool_registry: cfg.tool_registry,
            post_turn,
            preparing_voice: AtomicBool::new(false),
            speculative_prefill: Mutex::new(None),
            speculative_metrics: SpeculativeMetricsCounters::default(),
            epoch_counter: Arc::new(AtomicU64::new(init_epoch)),
            busy: Arc::new(AtomicBool::new(false)),
            mind_phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
            cerebellum: Arc::new(CerebellumRuntime::new_default(init_epoch)),
            sleep_companion: SleepCompanionLoop::new(),
            sleep_runner: cfg.extras.sleep_runner,
            clinging_breath: cfg.extras.clinging_breath,
            livekit_turn: cfg.extras.livekit_turn,
            user_height_cm: AtomicU64::new(user_height_cm.to_bits()),
            doll_height_cm: AtomicU64::new(doll_height_cm.to_bits()),
        }
    }

    pub fn user_height_cm(&self) -> f64 {
        f64::from_bits(self.user_height_cm.load(Ordering::Acquire))
    }

    pub fn doll_height_cm(&self) -> f64 {
        f64::from_bits(self.doll_height_cm.load(Ordering::Acquire))
    }

    pub fn set_heights_cm(&self, user_height_cm: f64, doll_height_cm: f64) {
        if user_height_cm.is_finite() && user_height_cm > 0.0 {
            self.user_height_cm
                .store(user_height_cm.to_bits(), Ordering::Release);
        }
        if doll_height_cm.is_finite() && doll_height_cm > 0.0 {
            self.doll_height_cm
                .store(doll_height_cm.to_bits(), Ordering::Release);
        }
    }

    pub fn his_lang(&self) -> Lang {
        self.policy.snapshot().hardware.ui_language
    }

    pub fn policy_authority(&self) -> &Arc<PolicyAuthority> {
        &self.policy
    }

    pub fn affective(&self) -> &Arc<AffectiveKernel> {
        &self.affective
    }

    pub(super) fn record_user_turn_companion_state(
        &self,
        mind: &Mind,
        _user_text: &str,
        user_event_id: Option<i64>,
        now: f64,
    ) {
        use wife_mind::emotion_constants::FeelingId;
        use wife_mind::emotions::EmotionEvent;
        let stage_override = self.policy.snapshot().preferences.relationship_stage_override;
        mind.emotions.on_event(&EmotionEvent {
            kind: "user",
            event_id: user_event_id,
            now: Some(now),
            stage_override,
            allows: None,
        });
        let tz = mind.tz.local_minus_utc();
        let rel_before = wife_mind::relationship::RelationshipState::load(&mind.db);
        let stage = rel_before.effective_stage(stage_override);
        let emo_vals = mind.emotions.values_for_stage_with_tz(stage, Some(now), tz);
        let aroused = emo_vals
            .get(FeelingId::Aroused.as_str())
            .copied()
            .unwrap_or(0.0);
        let _milestone = wife_mind::relationship::RelationshipState::record_turn(
            &mind.db,
            &emo_vals,
            aroused,
            now,
            tz,
        );
        let mut somatic = wife_mind::emotions::SomaticState::load(&mind.db);
        let pose = self.state.lock().presence.pose.clone();
        somatic.record_turn_with_tz(&emo_vals, aroused, Some(pose.as_str()), now, tz);
        somatic.save(&mind.db);
        let rel_after = wife_mind::relationship::RelationshipState::load(&mind.db);
        sync_somatic_and_warm_slots(&CompanionSlotSync {
            world: &self.world,
            rel: &rel_after,
            somatic: &somatic,
            aroused,
            now,
        });
    }

    pub fn proactive_arbiter(&self) -> &Arc<ProactiveArbiter> {
        &self.proactive_arbiter
    }

    pub fn tool_registry(&self) -> &Arc<ToolRegistry> {
        &self.tool_registry
    }

    /// Minimal single-pass constructor used by standalone CLI / unit tests.
    pub fn with_client(
        mind: Arc<Mind>,
        brain: Arc<dyn BrainClient>,
        voice_out: Arc<VoiceOutPipeline>,
        output_bus: OutputBus,
        rt_handle: tokio::runtime::Handle,
    ) -> Self {
        Self::with_client_and_extras(ContinuousMindClientConfig {
            mind,
            brain,
            voice_out,
            output_bus,
            rt_handle,
            extras: ContinuousMindExtras::default(),
        })
    }

    /// Single-pass constructor with explicit `ContinuousMindExtras` (for tests & CLI tools).
    pub fn with_client_and_extras(cfg: ContinuousMindClientConfig) -> Self {
        let ContinuousMindClientConfig {
            mind,
            brain,
            voice_out,
            output_bus,
            rt_handle,
            extras,
        } = cfg;
        let world = Arc::new(LiveWorld::new());
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            CharacterPolicyOverrides::from_store(&mind.db),
        ));
        let affective = Arc::new(AffectiveKernel::with_steering(
            Arc::clone(&world),
            Arc::clone(&brain),
            extras.cvec_table.clone(),
            extras.total_l1_cap,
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
        let tool_ctx = ToolContext::default();
        let dispatcher = Arc::new(ToolDispatcher::new(tool_ctx));
        let tool_registry = Arc::new(ToolRegistry::new(
            Arc::clone(&dispatcher),
            Arc::clone(&policy),
        ));
        output_bus
            .register_sink(Arc::clone(&voice_out) as Arc<dyn wife_core::output_bus::OutputSink>);
        output_bus
            .register_sink(Arc::clone(&dispatcher) as Arc<dyn wife_core::output_bus::OutputSink>);
        Self::new(ContinuousMindConfig {
            mind,
            brain,
            world,
            policy,
            affective,
            proactive_arbiter,
            subconscious,
            output_bus,
            voice_out,
            tool_registry,
            rt_handle,
            extras,
        })
    }

    pub fn busy_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.busy)
    }

    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// Returns the currently executing conscious turn ID, if any.
    pub fn active_turn_id(&self) -> Option<i64> {
        self.state.lock().active_turn_id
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

    pub fn cerebellum(&self) -> &Arc<CerebellumRuntime> {
        &self.cerebellum
    }

    pub(crate) fn ticker_live_handles(&self) -> TickerLiveHandles {
        let affective_emo = Arc::clone(&self.affective);
        let affective_axes = Arc::clone(&self.affective);
        let affective_dir = Arc::clone(&self.affective);
        let arbiter_overdue = Arc::clone(&self.proactive_arbiter);
        let owner_overdue = self.activation();
        let output_bus_dir = self.output_bus.clone();
        TickerLiveHandles {
            world: Arc::clone(self.world.spatiotemporal()),
            brain: self.brain(),
            phase: Arc::clone(&self.mind_phase),
            output_bus: self.output_bus.clone(),
            initial_speaking: self.voice_out.is_speaking(),
            initial_epoch: self.activation().character_activation_epoch.max(1),
            callbacks: ContinuousTickerCallbacks {
                on_overdue_silence: Some(Arc::new(move |ev: OverdueSilenceEvent| {
                    let telemetry_reason = format!(
                        "overdue_silence:{:.1}s(surprise={:.2})",
                        ev.wait_elapsed_secs, ev.overdue_surprise
                    );
                    let secs = ev.wait_elapsed_secs.max(0.0).round() as u32;
                    let trigger = wife_i18n::global()
                        .her()
                        .fmt_proactive_trigger_kind_overdue_silence(secs)
                        .into_string();
                    let mut candidate = WakeCandidate::new(
                        WakeSource::CerebellumOverdue,
                        trigger,
                        ev.overdue_surprise.clamp(0.0, 1.0),
                    );
                    candidate.reason = telemetry_reason;
                    candidate.expected_owner = Some(Arc::clone(&owner_overdue));
                    arbiter_overdue.enqueue_candidate(candidate);
                })),
                on_expression_directive: Some(Arc::new(move |ev: ExpressionDirectiveEvent| {
                    let snap = affective_dir.snapshot();
                    let (dom_idx, dom_val) = snap
                        .iter()
                        .copied()
                        .enumerate()
                        .fold((5usize, 0.0f32), |best, (i, v)| {
                            if v > best.1 { (i, v) } else { best }
                        });
                    let emotion = if dom_val >= 0.15 {
                        CANONICAL_EMOTIONS_16[dom_idx].to_string()
                    } else {
                        match ev.action {
                            wife_continuous::ExpressionAction::Stop => "anxious",
                            wife_continuous::ExpressionAction::Pause
                            | wife_continuous::ExpressionAction::Slow => "shy",
                            wife_continuous::ExpressionAction::Revise
                            | wife_continuous::ExpressionAction::Replan => "puzzled",
                            wife_continuous::ExpressionAction::Wait => "longing",
                            wife_continuous::ExpressionAction::Continue => "relaxed",
                        }
                        .to_string()
                    };
                    let surprise = ev
                        .surprise_scalar
                        .max(ev.gdn_surprise_drift)
                        .max(ev.overdue_surprise);
                    let intensity = dom_val.max(surprise).clamp(0.0, 1.0);
                    let _ = output_bus_dir.emit(&OutputEvent::AuraShift { emotion, intensity });
                })),
                on_emotion_delta: Some(Arc::new(move |fast_16| {
                    affective_emo.apply_cerebellum_fast(fast_16, unix_now());
                })),
                on_cvec_v2_axes: Some(Arc::new(move |axes| {
                    affective_axes.apply_cerebellum_cvec_v2_axes(axes);
                })),
            },
        }
    }

    pub fn start_continuous_ticker_for_home(
        &self,
        home: &AppHome,
        wife_cfg: &WifeConfig,
    ) -> Result<bool> {
        self.cerebellum
            .start_for_home(home, wife_cfg, self.ticker_live_handles())
    }

    pub fn reconfigure_continuous_ticker_for_home(
        &self,
        home: &AppHome,
        wife_cfg: &WifeConfig,
    ) -> Result<bool> {
        self.cerebellum
            .reconfigure_for_home(home, wife_cfg, self.ticker_live_handles())
    }

    pub fn start_continuous_ticker_with_config(
        &self,
        runtime_cfg: ContinuousRuntimeConfig,
    ) -> Result<bool> {
        self.cerebellum
            .start_with_config(runtime_cfg, self.ticker_live_handles())
    }

    pub fn stop_continuous_ticker(&self) {
        self.cerebellum.stop();
    }

    /// Permanently close the cerebellum ticker during runtime teardown so no concurrent
    /// callback can resurrect threads or output bus subscriptions.
    pub fn close_continuous_ticker(&self) {
        self.cerebellum.close();
    }

    pub fn is_continuous_ticker_closed(&self) -> bool {
        self.cerebellum.is_closed()
    }

    pub fn flush_continuous_timeline(&self, timeout: Duration) -> bool {
        self.cerebellum.flush(timeout)
    }

    pub fn is_continuous_ticker_running(&self) -> bool {
        self.cerebellum.is_running()
    }

    pub fn has_continuous_timeline_recorder(&self) -> bool {
        self.cerebellum.has_recorder()
    }

    pub fn continuous_ticker_mode(&self) -> Option<ContinuousTickerMode> {
        self.cerebellum.mode()
    }

    pub fn continuous_ticker_telemetry(&self) -> Option<ContinuousTelemetrySnapshot> {
        self.cerebellum.telemetry()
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
        self.derive_capability_set(&active, policy, inputs, now)
    }

    /// Evaluates cross-modal external attention for proactive ticks without mutating epoch state.
    pub fn evaluate_proactive_attention(&self, now: f64) -> AttentionSelection {
        let active = self.active_mind();
        let eff = self.policy.snapshot();
        let local_hour = local_hour_for(now, active.tz);
        let locale_ctx = LocaleContext::new(self.his_lang());
        let her = locale_ctx.her();
        let slots = self.world.snapshot_sense_slots();
        let sub_snap = self.subconscious.snapshot();
        self.external_attention.select(&AttentionSelectRequest {
            her: &her,
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub_snap,
            policy: Some(&eff.preferences),
            local_hour,
            db: Some(&active.db),
            now,
        })
    }

    pub fn output_bus(&self) -> &OutputBus {
        &self.output_bus
    }

    pub fn voice_out(&self) -> &Arc<VoiceOutPipeline> {
        &self.voice_out
    }

    pub fn brain(&self) -> Arc<dyn BrainClient> {
        Arc::clone(&self.brain)
    }

    pub fn active_mind(&self) -> Arc<Mind> {
        Arc::clone(&self.state.lock().mind)
    }

    pub fn context_tier(&self) -> ContextTier {
        self.state.lock().epoch.tier
    }

    /// Apply a dynamic Daily131K <-> Game32K VRAM tier transition triggered by GPU headroom.
    pub fn apply_context_tier(&self, low_vram: bool) {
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

    /// Snapshot live posture/proximity state for `ClingingBreathPlayer`.
    pub fn clinging_breath_context(&self) -> ClingingBreathContext {
        let st = self.state.lock();
        let now = unix_now();
        let policy = &self.policy.snapshot().preferences;
        let (closeness, _) = st.mind.emotions.spatial_proximity(Some(now));
        let rel = wife_mind::relationship::RelationshipState::load(&st.mind.db);
        let stage = rel.effective_stage(policy.relationship_stage_override);
        let tz_offset = st.mind.tz.local_minus_utc();
        let mind_aroused = st
            .mind
            .emotions
            .values_for_stage_with_tz(stage, Some(now), tz_offset)
            .get(wife_mind::emotion_constants::FeelingId::Aroused.as_str())
            .copied()
            .unwrap_or(0.0);
        let live_aroused = f64::from(
            self.affective.snapshot()[crate::mind_loop::affective_kernel::DIM_AROUSED],
        );
        let aroused_level = mind_aroused.max(live_aroused);
        let (emotion, voice) = if aroused_level >= 0.35
            || crate::outputs::voice::spatial_presence::AROUSED_ORAL
                .contains(&st.presence.oral.as_str())
        {
            ("aroused".to_string(), "aroused".to_string())
        } else {
            let dom = st.mind.emotions.voice(Some(now));
            let e = if dom.trim().is_empty() {
                "general".to_string()
            } else {
                dom.to_string()
            };
            (e, "normal".to_string())
        };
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
            oral: st.presence.oral.clone(),
            contact: st.presence.contact.clone(),
            emotion,
            voice,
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
        let emotions = Arc::new(
            wife_mind::emotions::Emotions::new(
                Arc::clone(&cur.db),
                Arc::clone(&cur.emotions.own),
                Arc::new(move || leanings.clone()),
            )
            .with_tz_offset(cur.tz.local_minus_utc()),
        );
        let updated_mind = Arc::new(Mind {
            character: updated_char,
            db: Arc::clone(&cur.db),
            policy: Arc::clone(&cur.policy),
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
        self.output_bus.post(OutputEvent::Notify {
            notice: "card_compile_status".into(),
            payload: json!({
                "kind": "card_compile_status",
                "character_id": char_id,
                "status": "compiling",
            }),
        });
        let brain = self.brain();
        let compiled =
            crate::mind_loop::characters::compile_character_card(&*brain, char_dir, &owner.cancelled);
        owner.check()?;
        match compiled {
            Ok(true) => {
                let _ = self.reload_active_character_from_disk();
                self.output_bus.post(OutputEvent::Notify {
                    notice: "card_compile_status".into(),
                    payload: json!({
                        "kind": "card_compile_status",
                        "character_id": char_id,
                        "status": "ready",
                    }),
                });
                Ok(true)
            }
            Ok(false) => {
                match crate::mind_loop::characters::load_profile(char_dir) {
                    Ok(latest)
                        if !crate::mind_loop::characters::profile_needs_card_compile(&latest) =>
                    {
                        let _ = self.reload_active_character_from_disk();
                        self.output_bus.post(OutputEvent::Notify {
                            notice: "card_compile_status".into(),
                            payload: json!({
                                "kind": "card_compile_status",
                                "character_id": char_id,
                                "status": "ready",
                            }),
                        });
                    }
                    Ok(_) => {
                        self.output_bus.post(OutputEvent::Notify {
                            notice: "card_compile_status".into(),
                            payload: json!({
                                "kind": "card_compile_status",
                                "character_id": char_id,
                                "status": "pending",
                            }),
                        });
                    }
                    Err(err) => {
                        self.output_bus.post(OutputEvent::Notify {
                            notice: "card_compile_status".into(),
                            payload: json!({
                                "kind": "card_compile_status",
                                "character_id": char_id,
                                "status": "failed",
                                "error": err.to_string(),
                            }),
                        });
                    }
                }
                Ok(false)
            }
            Err(err) => {
                self.output_bus.post(OutputEvent::Notify {
                    notice: "card_compile_status".into(),
                    payload: json!({
                        "kind": "card_compile_status",
                        "character_id": char_id,
                        "status": "failed",
                        "error": err.to_string(),
                    }),
                });
                Err(err)
            }
        }
    }

    /// Triggers asynchronous background compilation of the active character's pure-Japanese
    /// Schema v6 card when `needs_card_compile == true` (used on hot create/edit while awake).
    pub fn spawn_card_compile_if_needed(self: &Arc<Self>) {
        let (owner, active) = self.active_snapshot();
        let needs =
            crate::mind_loop::characters::profile_needs_card_compile(&active.character.profile)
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
        self.post_turn.spawn_blocking(move || {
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
        self.tool_registry.context()
    }

    pub fn active_tool_descriptors(&self) -> Vec<ToolDescriptor> {
        let eff = self.policy.snapshot();
        self.tool_registry.active_descriptors(&eff, None)
    }

    pub fn declared_tools(&self) -> Vec<Value> {
        let locale_ctx = LocaleContext::new(self.his_lang());
        let her = locale_ctx.her();
        self.active_tool_descriptors()
            .into_iter()
            .map(|d| d.to_declared_json(&her))
            .collect()
    }

    /// Stage a voice transcript awaiting user edit/confirmation (when push-to-confirm is active),
    /// and kick off cancellable background speculative turn assembly + reply synthesis held strictly
    /// behind the confirm gate (zero DB writes, zero epoch mutation, zero OutputBus/TTS emissions
    /// until `confirm_pending_voice` releases it).
    pub fn stage_pending_voice(self: &Arc<Self>, text: String, mut opts: UserInputOptions) {
        let unsure = !opts.alt_hint.trim().is_empty();
        let owner = self.activation();
        if !owner.is_current()
            || opts
                .character_activation_epoch
                .is_some_and(|e| e != owner.character_activation_epoch)
        {
            return;
        }
        opts.character_activation_epoch = Some(owner.character_activation_epoch);
        let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let (prev_prethink, prethink_opt) = {
            let mut st = self.state.lock();
            if !owner.is_current() {
                return;
            }
            let prev = st.pending_voice.take().and_then(|e| e.prethink);
            let prethink = (!normalized.is_empty() && st.active_turn_id.is_none() && !st.archiving)
                .then(|| {
                    Arc::new(PendingVoicePrethink {
                        owner_epoch: owner.character_activation_epoch,
                        character_id: owner.character_id.clone(),
                        normalized_text: normalized.clone(),
                        base_epoch_mutation_seq: st.epoch_mutation_seq,
                        route: opts.route.clone(),
                        cancel: Arc::new(AtomicBool::new(false)),
                        state: Arc::new((
                            std::sync::Mutex::new(PendingVoicePrethinkState::Pending),
                            std::sync::Condvar::new(),
                        )),
                    })
                });
            st.pending_voice = Some(PendingVoiceEntry {
                text: text.clone(),
                opts: opts.clone(),
                prethink: prethink.clone(),
            });
            (prev, prethink)
        };
        if let Some(prev) = prev_prethink {
            prev.mark_cancelled();
        }
        self.voice_out
            .post_pending_confirm(&text, None, unsure, &owner.character_id);

        if let Some(handle) = prethink_opt {
            let cm = Arc::clone(self);
            let owner_bg = Arc::clone(&owner);
            let beat_mode = match opts.double_beat {
                Some(true) => BeatMode::Double,
                Some(false) => BeatMode::Single,
                None if opts.input_kind == InputKind::Voice => BeatMode::Double,
                None => BeatMode::Single,
            };
            self.post_turn.spawn_blocking(move || {
                if handle.cancel.load(Ordering::Acquire) || !owner_bg.is_current() || cm.is_busy() {
                    handle.mark_cancelled();
                    return;
                }
                let Ok(mut snap) = cm.take_turn_snapshot(&owner_bg) else {
                    handle.mark_cancelled();
                    return;
                };
                if snap.base_epoch_mutation_seq != handle.base_epoch_mutation_seq
                    || handle.cancel.load(Ordering::Acquire)
                {
                    handle.mark_cancelled();
                    return;
                }
                let mut turn = wife_mind::brain::Turn::new("user", &handle.normalized_text);
                turn.input_is_text = false;
                turn.voice = true;
                turn.set_route(&handle.route);
                let visual = turn_prepare::VisualInput::default();
                let assembled = cm.assemble_turn_request(
                    &mut snap,
                    turn_prepare::AssembleTurnInput {
                        turn: &turn,
                        beat_mode,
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
                    handle.mark_cancelled();
                    return;
                }
                let brain = cm.brain();
                let mut raw_stream = String::new();
                let stream_res =
                    brain.stream_turn(&assembled.req, &handle.cancel, &mut |piece: &str| {
                        raw_stream.push_str(piece);
                    });
                if stream_res.is_err()
                    || raw_stream.trim().is_empty()
                    || handle.cancel.load(Ordering::Acquire)
                    || !owner_bg.is_current()
                    || cm.epoch_mutation_seq() != handle.base_epoch_mutation_seq
                {
                    handle.mark_cancelled();
                    return;
                }
                let (lock, cv) = &*handle.state;
                if let Ok(mut guard) = lock.lock() {
                    if !handle.cancel.load(Ordering::Acquire) {
                        *guard = PendingVoicePrethinkState::Ready(Box::new(PrethoughtTurn {
                            assembled,
                            epoch_after: snap.epoch,
                            raw_stream,
                        }));
                    } else {
                        *guard = PendingVoicePrethinkState::Cancelled;
                    }
                    cv.notify_all();
                }
            });
        }
    }

    /// Returns true once a staged `voice_confirm_before_send` speculative reply is ready behind the gate.
    pub fn pending_voice_prethink_ready(&self) -> bool {
        let prethink = {
            let st = self.state.lock();
            st.pending_voice.as_ref().and_then(|e| e.prethink.clone())
        };
        let Some(handle) = prethink else {
            return false;
        };
        let (lock, _) = &*handle.state;
        lock.lock()
            .map(|g| matches!(*g, PendingVoicePrethinkState::Ready(_)))
            .unwrap_or(false)
    }

    pub fn confirm_pending_voice(&self, edited: Option<&str>) -> Result<Option<TurnOutcome>> {
        let staged = self.state.lock().pending_voice.take();
        let Some(PendingVoiceEntry {
            text: orig,
            opts,
            prethink,
        }) = staged
        else {
            return Ok(None);
        };
        let final_text = edited.unwrap_or(&orig);
        let normalized_final = final_text.split_whitespace().collect::<Vec<_>>().join(" ");
        let prethought = prethink.and_then(|handle| {
            let owner = self.activation();
            let same_text = handle.normalized_text == normalized_final
                && handle.owner_epoch == owner.character_activation_epoch
                && handle.character_id == owner.character_id
                && handle.route == opts.route
                && !handle.cancel.load(Ordering::Acquire);
            if !same_text {
                handle.mark_cancelled();
                return None;
            }
            let (lock, cv) = &*handle.state;
            let Ok(mut guard) = lock.lock() else {
                handle.mark_cancelled();
                return None;
            };
            if matches!(*guard, PendingVoicePrethinkState::Pending) {
                let waited = cv.wait_timeout_while(
                    guard,
                    std::time::Duration::from_millis(250),
                    |st| {
                        matches!(*st, PendingVoicePrethinkState::Pending)
                            && !handle.cancel.load(Ordering::Acquire)
                    },
                );
                guard = match waited {
                    Ok((g, _)) => g,
                    Err(e) => e.into_inner().0,
                };
            }
            match std::mem::replace(&mut *guard, PendingVoicePrethinkState::Cancelled) {
                PendingVoicePrethinkState::Ready(payload)
                    if !handle.cancel.load(Ordering::Acquire)
                        && self.epoch_mutation_seq() == handle.base_epoch_mutation_seq =>
                {
                    Some(*payload)
                }
                _ => {
                    handle.mark_cancelled();
                    None
                }
            }
        });
        let outcome = if let Some(prethought) = prethought {
            self.handle_input_inner_with_prethought(final_text, opts, None, None, Some(prethought))?
        } else {
            self.handle_user_input(final_text, opts)?
        };
        Ok(Some(outcome))
    }

    pub fn discard_pending_voice(&self) {
        if let Some(entry) = self.state.lock().pending_voice.take() {
            if let Some(prethink) = entry.prethink {
                prethink.mark_cancelled();
            }
        }
        let _ = self.cancel_speculative_prefill(None);
    }

    /// Record a monotonic remote playback receipt (from mobile bridge `audio-result`) for `turn_id`.
    pub fn record_remote_playback_receipt(
        &self,
        receipt: RemotePlaybackReceipt,
    ) -> Option<&'static str> {
        self.voice_out.record_remote_receipt(receipt)
    }

    /// Handle a verified owner utterance (`VerifiedOwnerUtterance`, desktop or paired/voiceprint mobile).
    pub fn handle_verified_owner_turn(
        &self,
        utterance: VerifiedOwnerUtterance,
        opts: UserInputOptions,
    ) -> Result<TurnOutcome> {
        self.handle_input_inner(utterance.text(), opts, None, None)
    }

    /// Handle an isolated third-party Addon v2 `turn.submit` (`AddonInteraction`):
    /// NEVER mutates `user_profile`, `preferences`, owner-fact `memories`, or invokes `his_pc_control`.
    pub fn handle_addon_interaction(
        &self,
        interaction: AddonInteraction,
        opts: UserInputOptions,
    ) -> Result<TurnOutcome> {
        self.handle_input_inner(interaction.text(), opts, None, Some(&interaction))
    }

    pub fn handle_user_input(&self, text: &str, opts: UserInputOptions) -> Result<TurnOutcome> {
        let now = unix_now();
        let utterance = if opts.route.is_mobile() {
            let channel = match opts.input_kind {
                InputKind::Voice => MobileOwnerChannel::VoiceprintVerified,
                InputKind::Photo => MobileOwnerChannel::PairedPhoto,
                InputKind::Text => MobileOwnerChannel::PairedText,
            };
            VerifiedOwnerUtterance::from_verified_mobile(channel, &opts.route.session, text, now)?
        } else {
            let channel = match opts.input_kind {
                InputKind::Voice => DesktopOwnerChannel::Voice,
                InputKind::Photo => DesktopOwnerChannel::Photo,
                InputKind::Text => DesktopOwnerChannel::Text,
            };
            VerifiedOwnerUtterance::from_desktop(channel, &opts.route.session, text, now)?
        };
        self.handle_verified_owner_turn(utterance, opts)
    }

    /// Execute one serialized conscious user turn against the live `LivingStream` KV & 56-slot `LiveWorld`.
    pub fn handle_input_for(
        &self,
        text: &str,
        opts: UserInputOptions,
        expected_owner: Option<&Arc<Mind>>,
    ) -> Result<TurnOutcome> {
        self.handle_input_inner(text, opts, expected_owner, None)
    }

    fn handle_input_inner(
        &self,
        text: &str,
        opts: UserInputOptions,
        expected_owner: Option<&Arc<Mind>>,
        addon_interaction: Option<&AddonInteraction>,
    ) -> Result<TurnOutcome> {
        self.handle_input_inner_with_prethought(text, opts, expected_owner, addon_interaction, None)
    }

    fn handle_input_inner_with_prethought(
        &self,
        text: &str,
        opts: UserInputOptions,
        expected_owner: Option<&Arc<Mind>>,
        addon_interaction: Option<&AddonInteraction>,
        mut prethought: Option<PrethoughtTurn>,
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
            self.cerebellum
                .notify_user_event(self.world.spatiotemporal(), now);
            let taken_prethought = prethought.take();
            match self.prepare_user_turn(PrepareUserTurnRequest {
                owner: &owner,
                text,
                opts: opts.clone(),
                content_id,
                addon_interaction,
                prethought: taken_prethought,
                now,
            })? {
                PrepareUserResult::Replayed(outcome) => Ok(outcome),
                PrepareUserResult::Ready(prepared) => self.execute_turn_stream(prepared),
            }
        })
    }

    /// Execute a dedicated proactive/silent conscious turn strictly invoked by `ProactiveArbiter`
    /// WITHOUT inserting any bogus empty `"user"` row into SQLite `events` or `daily_slices`.
    pub(crate) fn run_proactive_turn_internal(
        &self,
        mut req: ProactiveTurnRequest,
    ) -> Result<TurnOutcome> {
        self.cancel_speculative_prefill(None);
        let _serial_guard = self.turn_lock.lock();
        let _busy_guard = BusyFlagGuard::enter(&self.busy);
        let initial_phase = if req.beat_mode == BeatMode::Continue {
            MindPhase::Replanning
        } else {
            MindPhase::Thinking
        };
        let _phase_guard = MindPhaseGuard::enter(&self.mind_phase, initial_phase);
        let (active_owner, _active) = self.active_snapshot();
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
        let eff_policy = self.policy.snapshot();
        let is_due_thread = req.reason == "due_thread" || req.due_thread_id.is_some();
        let is_requested_errand = req.reason == "requested_errand";
        if req.beat_mode != BeatMode::Silent
            && req.reason != "first_meet"
            && req.reason != "sleep_companion"
            && !is_due_thread
            && !is_requested_errand
            && !eff_policy.preferences.proactive_enabled
        {
            return Ok(TurnOutcome {
                route: req.route.unwrap_or_else(|| self.current_route()),
                turn_id: 0,
                kind: "proactive".into(),
                reason: "suppressed_by_policy".into(),
                reply: String::new(),
                follow_beat: None,
                played: "none".into(),
                emotion: String::new(),
                voice_allowed: false,
                interrupted: false,
                has_addon: false,
                listen_result: None,
                act_result: None,
            });
        }
        let private_headphone_active = matches!(
            self.world.get_sense_value(SenseSlotId::Earbud, now),
            Some(SlotValue::Earbud(
                wife_mind::slots::EarbudStateKind::Connected
                    | wife_mind::slots::EarbudStateKind::JustConnected
            ))
        );
        let allow_secret_headphone_tease =
            req.reason == "spontaneous_tease" && private_headphone_active;
        let privacy_guarded = (self.world.third_person_present(now)
            || self.subconscious.snapshot().privacy_guarded)
            && !allow_secret_headphone_tease;
        if privacy_guarded {
            req.beat_mode = BeatMode::Silent;
            req.voice = false;
        }
        let is_sleep_turn = req.reason == "sleep_companion";
        let prepared = self.prepare_proactive_turn(&owner, req, now)?;
        let outcome = self.execute_turn_stream(prepared)?;
        if is_sleep_turn && !outcome.reply.trim().is_empty() && self.sleep_companion.is_active() {
            self.sleep_companion.record_segment(&outcome.reply, unix_now());
        }
        Ok(outcome)
    }

    /// Submit a subconscious wake candidate strictly through `ProactiveArbiter`.
    pub fn handle_subconscious_wake(&self, reason: &str) -> Result<Option<TurnOutcome>> {
        let snap = self.subconscious.snapshot();
        if !snap.should_wake_conscious() {
            return Ok(None);
        }
        let now = unix_now();
        let local_hour = self.local_hour_at(now);
        let trigger = if snap.privacy_guarded {
            snap.third_person_trigger_note()
        } else {
            let trimmed = reason.trim();
            if !trimmed.is_empty() && !trimmed.chars().any(|c| c.is_ascii_alphabetic()) {
                trimmed.to_string()
            } else {
                wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::ProactiveTriggerKindSensorySalience)
                    .into_string()
            }
        };
        let mut candidate =
            WakeCandidate::new(WakeSource::Subconscious, trigger, snap.attention_tension);
        candidate.reason = reason.to_string();
        if snap.privacy_guarded {
            candidate.beat_mode = BeatMode::Silent;
            candidate.voice = false;
        } else {
            candidate.attach_camera = true;
            candidate.attach_screen = true;
        }
        let out = self
            .proactive_arbiter
            .dispatch_with_outcome(self, candidate, local_hour, now)?;
        if out.is_some() {
            self.subconscious.relax_tension(0.25);
        }
        Ok(out)
    }

    pub fn sleep_companion(&self) -> &SleepCompanionLoop {
        &self.sleep_companion
    }

    fn sync_sleep_companion_slot(&self, at: f64) {
        let snap = self.sleep_companion.snapshot_at(at);
        if !snap.active && !self.sleep_companion.is_expired() {
            return;
        }
        let (phase, sound) = match snap.phase {
            SleepCompanionPhase::Phase1 => (SleepPhaseKind::P1, SleepVoiceMode::Story),
            SleepCompanionPhase::Phase2 => (SleepPhaseKind::P2, SleepVoiceMode::Whisper),
            SleepCompanionPhase::Phase3 => (SleepPhaseKind::P3, SleepVoiceMode::Breath),
        };
        let (phase, sound) = if snap.voice_silenced || self.sleep_companion.is_expired() {
            (SleepPhaseKind::P3, SleepVoiceMode::Breath)
        } else {
            (phase, sound)
        };
        self.world.record_sleep_companion(SleepCompanionState {
            mins: snap.elapsed_mins,
            sound,
            phase,
            at,
        });
    }

    /// Handle structured sleep/bedtime cues detected from a user utterance (`Immediate::*`),
    /// allowing natural organic start, continuation, or immediate soft interruption at any phase.
    pub fn on_user_sleep_intent(
        &self,
        user_text: &str,
        cue: wife_mind::intuition::Immediate,
        at: f64,
    ) {
        use wife_mind::intuition::Immediate;
        let ambience = self.sleep_runner.as_ref().map(|r| r.ambience.as_ref());
        if cue == Immediate::CancelBedtime {
            self.state.lock().bedtime.cancel(at);
            self.sleep_companion.on_user_interrupt(user_text, cue, at, ambience);
            self.world.clear_sense_slot(SenseSlotId::SleepCompanion);
            return;
        }
        if self.sleep_companion.is_active() || self.sleep_companion.is_expired() {
            self.sleep_companion.on_user_interrupt(user_text, cue, at, ambience);
            if self.sleep_companion.is_active() {
                self.state.lock().bedtime.enter_accompanying(at);
                self.sync_sleep_companion_slot(at);
                if let Some(runner) = self.sleep_runner.as_ref() {
                    runner.ensure_playing();
                }
            }
            return;
        }
        if matches!(
            cue,
            Immediate::Bedtime
                | Immediate::ContinueBedtime
                | Immediate::Sleepy
                | Immediate::Settled
                | Immediate::Acknowledge
        ) {
            let _ = self.bedtime_tick_with_intent(at, cue);
        }
    }

    /// Real 1-2h 3-phase bedtime readiness & sleep-companion tick stepping `BedtimeStateMachine`
    /// and `SleepCompanionLoop` strictly from live Sense Slots (posture / HR / ambient light / time).
    pub fn bedtime_tick(&self, at: f64) -> BedtimePhase {
        self.bedtime_tick_with_intent(at, wife_mind::intuition::Immediate::Other)
    }

    fn bedtime_tick_with_intent(
        &self,
        at: f64,
        user_intent: wife_mind::intuition::Immediate,
    ) -> BedtimePhase {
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
            .unwrap_or_else(|| {
                FixedOffset::east_opt(0)
                    .unwrap()
                    .timestamp_opt(0, 0)
                    .unwrap()
            });
        let hour = local_dt.hour() as u8;

        let phone_power = self.world.get_sense_value(SenseSlotId::PhonePowerFocus, at);
        let phone_night = self.world.get_sense_value(SenseSlotId::PhoneNight, at);
        let charging = matches!(
            phone_power,
            Some(SlotValue::PhonePowerFocus(
                PhoneStateKind::Charging | PhoneStateKind::PluggedIn
            ))
        ) || matches!(
            phone_night,
            Some(SlotValue::PhoneNight(PhoneStateKind::PluggedIn))
        );
        let phone_settled_or_dark = matches!(
            phone_night,
            Some(SlotValue::PhoneNight(
                PhoneStateKind::Settled | PhoneStateKind::DarkRoom | PhoneStateKind::PluggedIn
            ))
        );
        let desktop_active = self.world.get_sense_value(SenseSlotId::PcRhythm, at).is_some()
            || self.world.is_user_active(at);
        let low_screen_activity = phone_settled_or_dark || !desktop_active;

        let lying_still_secs = match self.world.get_sense_value(SenseSlotId::HeadPosture, at) {
            Some(SlotValue::HeadPosture {
                posture: PostureKind::Lying | PostureKind::LyingSide | PostureKind::LyingBack,
                secs,
            }) => f64::from(secs),
            _ => match self.world.get_sense_payload(SenseSlotId::MobileTrend, at) {
                Some(SensePayload::Trend(SpatiotemporalCue::MobileProlongedPosture { mins })) => {
                    f64::from(mins) * 60.0
                }
                _ => match self.world.get_sense_payload(SenseSlotId::CameraTrend, at) {
                    Some(SensePayload::Trend(SpatiotemporalCue::ProlongedStillPosture { mins })) => {
                        f64::from(mins) * 60.0
                    }
                    _ => 0.0,
                },
            },
        };

        let dark_room = matches!(
            phone_night,
            Some(SlotValue::PhoneNight(PhoneStateKind::DarkRoom))
        ) || matches!(
            self.world.get_sense_payload(SenseSlotId::CameraTrend, at),
            Some(SensePayload::Trend(SpatiotemporalCue::AmbientDarkening { .. }))
        ) || matches!(
            self.world.get_sense_payload(SenseSlotId::MobileTrend, at),
            Some(SensePayload::Trend(SpatiotemporalCue::MobileDarkRoom { .. }))
        ) || self
            .world
            .live_frame(FrameSource::Camera, at)
            .is_some_and(|frame| crate::senses::camera::CameraSense::is_dark_rgb_frame(&frame));

        let (hr_calming, resting_hr_bpm) = match self.world.get_sense_value(SenseSlotId::Hr, at) {
            Some(SlotValue::Hr(HrLevel::Calm)) => (Some(true), Some(58.0)),
            Some(SlotValue::Hr(HrLevel::Steady)) => (Some(false), Some(72.0)),
            Some(SlotValue::Hr(HrLevel::Elevated)) => (Some(false), Some(92.0)),
            Some(SlotValue::Hr(HrLevel::Spike)) => (Some(false), Some(115.0)),
            _ => (None, None),
        };
        let current_activity = match self.world.get_sense_value(SenseSlotId::FgWindow, at) {
            Some(SlotValue::FgWindow { app, .. }) if !app.trim().is_empty() => app,
            _ => self.world.active_user_state(),
        };

        let signals = BedtimeSignals {
            current_phase: prev_phase,
            in_cooldown,
            hour,
            lying_still_secs,
            dark_room,
            charging,
            low_screen_activity,
            hr_calming,
            user_intent,
            current_activity,
            user_cancelled: false,
        };

        let readiness = {
            let st = self.state.lock();
            st.bedtime.evaluate_and_step(&signals, at)
        };

        if readiness.should_cancel_with_cooldown {
            self.sleep_companion.stop();
            self.world.clear_sense_slot(SenseSlotId::SleepCompanion);
            if let Some(runner) = self.sleep_runner.as_ref() {
                runner.ambience.set_playing(false);
            }
            return readiness.next_phase;
        }

        let mut just_started = false;
        if readiness.should_start_accompanying
            || (readiness.next_phase == BedtimePhase::Accompanying
                && !self.sleep_companion.is_active()
                && !self.sleep_companion.is_expired())
        {
            self.sleep_companion.start(at);
            just_started = true;
            if let Some(runner) = self.sleep_runner.as_ref() {
                runner.ambience.fade_in_over(BEDTIME_FADE_IN_SECS);
                runner.ensure_playing();
            }
        }

        if self.sleep_companion.is_active() {
            let user_just_interacted =
                just_started || user_intent != wife_mind::intuition::Immediate::Other;
            if !user_just_interacted {
                let phone_locked = if phone_settled_or_dark && !desktop_active {
                    Some(true)
                } else if matches!(
                    phone_night,
                    Some(SlotValue::PhoneNight(
                        PhoneStateKind::LateWake | PhoneStateKind::AboveFace
                    ))
                ) || desktop_active
                {
                    Some(false)
                } else {
                    None
                };
                let sleep_signals = SleepSignals {
                    headset_still_secs: (lying_still_secs > 0.0).then_some(lying_still_secs),
                    phone_locked,
                    resting_hr_bpm,
                    hr_baseline_bpm: None,
                };
                let ambience = self.sleep_runner.as_ref().map(|r| r.ambience.as_ref());
                let entered_asleep =
                    self.sleep_companion
                        .evaluate_sleep_signals(&sleep_signals, at, ambience);
                if entered_asleep
                    || self.sleep_companion.is_voice_silenced()
                    || self.sleep_companion.is_expired()
                {
                    self.state.lock().bedtime.mark_asleep(at);
                }
            }
            self.sync_sleep_companion_slot(at);

            let snap = self.sleep_companion.snapshot_at(at);
            if snap.active
                && !snap.voice_silenced
                && matches!(
                    snap.phase,
                    SleepCompanionPhase::Phase1 | SleepCompanionPhase::Phase2
                )
                && self.sleep_companion.should_speak_next(at)
            {
                let mut candidate = WakeCandidate::new(
                    WakeSource::SleepCompanion,
                    snap.format_snapshot_line(),
                    0.72,
                );
                candidate.reason = "sleep_companion".into();
                candidate.expected_owner = Some(self.activation());
                self.proactive_arbiter.enqueue_candidate(candidate);
            }
            return self.state.lock().bedtime.phase();
        }

        if readiness.next_phase == BedtimePhase::AsleepQuiet {
            self.sync_sleep_companion_slot(at);
        }
        readiness.next_phase
    }

    /// Synchronize explicit mobile sleep start/stop into `BedtimeStateMachine`, `SleepCompanionLoop`,
    /// `LiveWorld`, and `SleepAmbienceRunner`.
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
            self.sleep_companion.start(at);
            self.sync_sleep_companion_slot(at);
            if let Some(runner) = self.sleep_runner.as_ref() {
                runner.ambience.fade_in_over(BEDTIME_FADE_IN_SECS);
                runner.ensure_playing();
            }
            tracing::debug!(session, "mobile sleep companion activated");
        } else {
            self.sleep_companion.stop();
            self.world.clear_sense_slot(SenseSlotId::SleepCompanion);
            if let Some(runner) = self.sleep_runner.as_ref() {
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

#[cfg(test)]
mod reload_tests {
    use super::*;
    use crate::drivers::waveout_sink::NullAudioSink;
    use crate::outputs::voice::voice_out::VoiceOutConfig;
    use std::sync::atomic::AtomicUsize;

    struct DummyBrain;
    impl BrainClient for DummyBrain {
        fn stream_turn(
            &self,
            _req: &wife_mind::brain::TurnRequest,
            _cancel: &AtomicBool,
            _on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &wife_mind::brain::AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &wife_mind::brain::AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    #[test]
    fn reload_active_character_from_disk_preserves_her_own_feelings_flag() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_reload_own_feelings_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let profile_path = tmp.join("character_profile.json");
        let profile = json!({
            "schema_version": 6,
            "runtime_persona": {
                "character_name": "YukiUpdated",
                "husband_address": "Master",
                "initial_address": "Master",
                "intimate_address": "Master",
                "summary": "warm",
                "scenario": "home",
                "baseline_feeling": "happy",
                "emotion_leanings": {},
                "tags": {}
            }
        });
        std::fs::write(&profile_path, serde_json::to_string_pretty(&profile).unwrap()).unwrap();

        let db = Arc::new(wife_mind::db::Database::open(":memory:").unwrap());
        let policy = Arc::new(PolicyAuthority::default());
        let own_calls = Arc::new(AtomicUsize::new(0));
        let own_counter = Arc::clone(&own_calls);
        let emotions = Arc::new(wife_mind::emotions::Emotions::new(
            Arc::clone(&db),
            Arc::new(move || {
                own_counter.fetch_add(1, Ordering::Relaxed);
                true
            }),
            Arc::new(wife_mind::emotions::Leanings::default),
        ));
        let memory = Arc::new(wife_mind::memory::Memory::new(Arc::clone(&db), None, true));
        let threads = Arc::new(wife_mind::threads::Threads::new(Arc::clone(&db), 0));
        let character = wife_core::character::Character {
            id: "yuki".into(),
            name: "Yuki".into(),
            address: "Master".into(),
            initial_address: "Master".into(),
            intimate_address: "Master".into(),
            primary_language: "ja".into(),
            profile_path: profile_path.clone(),
            state_dir: tmp.clone(),
            voice_dir: tmp.clone(),
            profile: json!({"runtime_persona": {"character_name": "Yuki"}}),
        };
        let mind = Arc::new(Mind {
            character,
            db,
            policy: Arc::clone(&policy),
            memory,
            emotions,
            threads,
            tz: FixedOffset::east_opt(0).unwrap(),
        });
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
        let cm = ContinuousMind::with_client(
            mind,
            Arc::new(DummyBrain),
            voice_out,
            output_bus,
            rt.handle().clone(),
        );

        assert!(cm.reload_active_character_from_disk().unwrap());
        let reloaded = cm.active_mind();
        assert_eq!(reloaded.character.name, "YukiUpdated");
        assert!(
            (reloaded.emotions.own)(),
            "reload_active_character_from_disk MUST preserve her_own_feelings callback"
        );
        assert!(own_calls.load(Ordering::Relaxed) >= 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bedtime_tick_uses_live_sense_slots_all_three_phases_and_10min_rain_fade() {
        use crate::outputs::voice::sleep_ambience_dsp::{
            SleepAmbience, ASLEEP_RAIN_FADE_OUT_SECS, SLEEP_STORY_MEMO_MAX_CHARS,
        };
        let rt = tokio::runtime::Runtime::new().unwrap();
        let db = Arc::new(wife_mind::db::Database::open(":memory:").unwrap());
        let policy = Arc::new(PolicyAuthority::default());
        let emotions = Arc::new(wife_mind::emotions::Emotions::new(
            Arc::clone(&db),
            Arc::new(|| true),
            Arc::new(wife_mind::emotions::Leanings::default),
        ));
        let memory = Arc::new(wife_mind::memory::Memory::new(Arc::clone(&db), None, true));
        let threads = Arc::new(wife_mind::threads::Threads::new(Arc::clone(&db), 0));
        let character = wife_core::character::Character {
            id: "sleep_test".into(),
            name: "SleepTest".into(),
            address: "Master".into(),
            initial_address: "Master".into(),
            intimate_address: "Master".into(),
            primary_language: "ja".into(),
            profile_path: PathBuf::from("nonexistent"),
            state_dir: PathBuf::from("."),
            voice_dir: PathBuf::from("."),
            profile: json!({}),
        };
        let mind = Arc::new(Mind {
            character,
            db,
            policy,
            memory,
            emotions,
            threads,
            tz: FixedOffset::east_opt(0).unwrap(),
        });
        let output_bus = OutputBus::new();
        let sleep_amb = Arc::new(SleepAmbience::new(true));
        let sleep_runner = Arc::new(SleepAmbienceRunner::new(
            Arc::clone(&sleep_amb),
            Arc::new(NullAudioSink::new()),
        ));
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            output_bus: output_bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: Some(Arc::clone(&sleep_amb)),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let cm = ContinuousMind::with_client_and_extras(ContinuousMindClientConfig {
            mind,
            brain: Arc::new(DummyBrain),
            voice_out,
            output_bus,
            rt_handle: rt.handle().clone(),
            extras: ContinuousMindExtras {
                sleep_runner: Some(Arc::clone(&sleep_runner)),
                ..Default::default()
            },
        });

        // 1. Late-night timestamp (23:00 UTC) WITHOUT lying/darkroom/HR slots must stay Awake
        //    (no hardcoded fake lying_still_secs=600 or dark_room=hour>=22!).
        let t0 = 1_767_222_000.0; // 2025-12-31 23:00:00 UTC
        cm.world().set_active_user_state("idle");
        cm.world().record_user_activity(false, t0);
        assert_eq!(cm.bedtime_tick(t0), BedtimePhase::Awake);

        // 2. Real live Sense Slots (lying still + dark room + charging + calm HR) trigger PreludeOffer.
        cm.world().set_sense_value(
            SenseSlotId::HeadPosture,
            SlotValue::HeadPosture {
                posture: PostureKind::Lying,
                secs: 360,
            },
            t0 + 10.0,
        );
        cm.world().set_sense_value(
            SenseSlotId::PhoneNight,
            SlotValue::PhoneNight(PhoneStateKind::DarkRoom),
            t0 + 10.0,
        );
        cm.world().set_sense_value(
            SenseSlotId::PhonePowerFocus,
            SlotValue::PhonePowerFocus(PhoneStateKind::Charging),
            t0 + 10.0,
        );
        cm.world().set_sense_value(
            SenseSlotId::Hr,
            SlotValue::Hr(HrLevel::Calm),
            t0 + 10.0,
        );
        assert_eq!(cm.bedtime_tick(t0 + 10.0), BedtimePhase::PreludeOffer);

        // 3. User settles in -> enters Accompanying (P1) and starts SleepCompanionLoop.
        cm.on_user_sleep_intent("settled in", wife_mind::intuition::Immediate::Settled, t0 + 20.0);
        assert!(cm.sleep_companion().is_active());
        assert_eq!(
            cm.world().get_sense_value(SenseSlotId::SleepCompanion, t0 + 20.0),
            Some(SlotValue::SleepCompanion {
                mins: 0,
                sound: SleepVoiceMode::Story,
                phase: SleepPhaseKind::P1,
            })
        );

        // Record story segments -> memo stays <= 150 chars.
        for i in 0..6 {
            cm.sleep_companion().record_segment(
                &format!("soft bedtime story chapter {i} under warm starlight beside the quiet sea"),
                t0 + 25.0 + (i as f64) * 10.0,
            );
        }
        assert!(cm.sleep_companion().sleep_story_memo().chars().count() <= SLEEP_STORY_MEMO_MAX_CHARS);

        // 4. Advance 30 min -> P2 (25-60m) with active PhoneNight::AboveFace (still awake) -> enqueues SleepCompanion wake!
        let t_p2 = t0 + 20.0 + 30.0 * 60.0;
        cm.world().set_sense_value(
            SenseSlotId::PhoneNight,
            SlotValue::PhoneNight(PhoneStateKind::AboveFace),
            t_p2,
        );
        assert_eq!(cm.bedtime_tick(t_p2), BedtimePhase::Accompanying);
        assert_eq!(
            cm.world().get_sense_value(SenseSlotId::SleepCompanion, t_p2),
            Some(SlotValue::SleepCompanion {
                mins: 30,
                sound: SleepVoiceMode::Whisper,
                phase: SleepPhaseKind::P2,
            })
        );
        let queued = cm.proactive_arbiter().pop_pending().expect("expected P2 SleepCompanion wake");
        assert_eq!(queued.source, WakeSource::SleepCompanion);

        // 5. Advance 65 min -> P3 (60-120m) stays quiet (does NOT enqueue voiced SleepCompanion wake).
        let t_p3 = t0 + 20.0 + 65.0 * 60.0;
        cm.world().set_sense_value(
            SenseSlotId::PhoneNight,
            SlotValue::PhoneNight(PhoneStateKind::AboveFace),
            t_p3,
        );
        assert_eq!(cm.bedtime_tick(t_p3), BedtimePhase::Accompanying);
        assert_eq!(
            cm.world().get_sense_value(SenseSlotId::SleepCompanion, t_p3),
            Some(SlotValue::SleepCompanion {
                mins: 65,
                sound: SleepVoiceMode::Breath,
                phase: SleepPhaseKind::P3,
            })
        );
        assert!(cm.proactive_arbiter().pop_pending().is_none(), "P3 must remain silent");

        // 6. Sleep detected (lying >= 600s + dark room + calm HR + inactive) -> silences voice & fades rain over 600s (10 min)!
        let t_asleep = t_p3 + 60.0;
        cm.world().record_user_activity(false, t_asleep);
        cm.world().set_sense_value(
            SenseSlotId::HeadPosture,
            SlotValue::HeadPosture {
                posture: PostureKind::Lying,
                secs: 720,
            },
            t_asleep,
        );
        cm.world().set_sense_value(
            SenseSlotId::PhoneNight,
            SlotValue::PhoneNight(PhoneStateKind::DarkRoom),
            t_asleep,
        );
        cm.world().set_sense_value(
            SenseSlotId::Hr,
            SlotValue::Hr(HrLevel::Calm),
            t_asleep,
        );
        assert_eq!(cm.bedtime_tick(t_asleep), BedtimePhase::AsleepQuiet);
        assert!(cm.sleep_companion().is_voice_silenced());
        assert!(
            (sleep_amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3,
            "rain fade after sleep detection must be 600s (10 min), got {}",
            sleep_amb.fade_out_secs()
        );

        // 7. Interruptible anytime: user wakes & speaks -> immediately un-silences!
        cm.on_user_sleep_intent("still awake", wife_mind::intuition::Immediate::ContinueBedtime, t_asleep + 30.0);
        assert!(!cm.sleep_companion().is_voice_silenced());
    }
}
