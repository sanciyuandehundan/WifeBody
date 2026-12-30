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
mod tools_schema;
mod turn_prepare;
mod turn_stream;
#[cfg(test)]
mod tests;

pub use post_turn::{aligned_mind_call, PostTurnExecutor};
pub use speculative::{InterruptedThoughtContext, SpeculativePrefillMetrics};
pub use tools_schema::build_declared_tools;
pub use turn_stream::SubtitleRequestInput;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use chrono::{FixedOffset, TimeZone, Timelike};
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent, OutputId};
use wife_i18n::{Lang, LocaleContext};
use wife_mind::brain::{BrainClient, Mind, TurnRoute};
use wife_mind::capability::{CapabilitySet, TurnInputPresence};
use wife_mind::context_epoch::{ContextEpochState, ContextTier};
use wife_mind::daily_slices;
use wife_mind::life;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::slots::{
    InputKind as SlotInputKind, SenseSlotId, SleepPhaseKind, SleepVoiceMode, SlotValue,
};
use wife_mind::snapshot::BeatMode;
use wife_mind::steering::{self, ControlVectorEntry, CANONICAL_EMOTIONS_16};

use crate::models::turn_livekit::LiveKitTurnOrt;
use crate::models::rgb_frame::RgbFrame;
use crate::mind_loop::external_attention::{
    AttentionSelectRequest, AttentionSelection, ExternalAttention,
};
use crate::mind_loop::inbox::Inbox;
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::outputs::tools::tool_dispatcher::{ToolContext, ToolDispatcher, ToolExecutorBackend};
use crate::outputs::voice::companionship_beds::{
    ClingingBreathContext, ClingingBreathPlayer, SleepAmbienceRunner,
};
use crate::outputs::voice::sleep_ambience_dsp::{
    BedtimePhase, BedtimeSignals, BedtimeStateMachine,
};
use crate::outputs::voice::spatial_presence::Presence;
use crate::outputs::voice::voice_out::{RemotePlaybackReceipt, VoiceOutPipeline};
use crate::senses::cerebellum::{
    AtomicMindPhase, CerebellumRuntime, ContinuousEventDirective, ContinuousRuntimeConfig,
    ContinuousTelemetrySnapshot, ContinuousTickerMode, MindPhase, TickerLiveHandles,
};
use crate::senses::world_state::{Activation, FrameSource, LiveWorld, SleepCompanionState};

use speculative::{SpeculativeMetricsCounters, SpeculativePrefillHandle};
use turn_prepare::PrepareUserResult;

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
    tz.timestamp_opt(now as i64, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_default()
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

/// Single-owner serialized inner state for `ContinuousMind` (eliminating the legacy 25-lock god-struct).
struct MindLoopState {
    owner: Arc<Activation>,
    mind: Arc<Mind>,
    epoch: ContextEpochState,
    last_sense_revisions: HashMap<SenseSlotId, u64>,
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

/// Configuration bundle for constructing `ContinuousMind` cleanly in Layer 4 (`bootstrap.rs`).
pub struct ContinuousMindConfig {
    pub mind: Arc<Mind>,
    pub brain: Arc<dyn BrainClient>,
    pub world: Arc<LiveWorld>,
    pub subconscious: Arc<SubconsciousAttention>,
    pub output_bus: OutputBus,
    pub voice_out: Arc<VoiceOutPipeline>,
    pub tools: Arc<dyn ToolExecutorBackend>,
    pub tool_ctx: ToolContext,
    pub rt_handle: tokio::runtime::Handle,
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
    output_bus: OutputBus,
    voice_out: Arc<VoiceOutPipeline>,
    tools: RwLock<Arc<dyn ToolExecutorBackend>>,
    tool_ctx: RwLock<ToolContext>,
    post_turn: PostTurnExecutor,
    preparing_voice: AtomicBool,
    speculative_prefill: Mutex<Option<Arc<SpeculativePrefillHandle>>>,
    speculative_metrics: SpeculativeMetricsCounters,
    epoch_counter: Arc<AtomicU64>,
    busy: Arc<AtomicBool>,
    mind_phase: Arc<AtomicMindPhase>,
    cerebellum: Arc<CerebellumRuntime>,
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
        cfg.voice_out.set_emit_bus_replies(false);
        if !cfg.output_bus.registered_sinks().contains(&OutputId::Voice) {
            cfg.output_bus.register_sink(
                Arc::clone(&cfg.voice_out) as Arc<dyn wife_core::output_bus::OutputSink>,
            );
        }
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
            output_bus: cfg.output_bus,
            voice_out: cfg.voice_out,
            tools: RwLock::new(cfg.tools),
            tool_ctx: RwLock::new(cfg.tool_ctx),
            post_turn: PostTurnExecutor::new(cfg.rt_handle),
            preparing_voice: AtomicBool::new(false),
            speculative_prefill: Mutex::new(None),
            speculative_metrics: SpeculativeMetricsCounters::default(),
            epoch_counter: Arc::new(AtomicU64::new(init_epoch)),
            busy: Arc::new(AtomicBool::new(false)),
            mind_phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
            cerebellum: Arc::new(CerebellumRuntime::new_default(init_epoch)),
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
        output_bus: OutputBus,
        rt_handle: tokio::runtime::Handle,
    ) -> Self {
        let world = Arc::new(LiveWorld::new());
        let subconscious = Arc::new(SubconsciousAttention::new(
            Arc::clone(&world),
            Arc::clone(&brain),
            None,
            None,
        ));
        let tool_ctx = ToolContext::default();
        let tools = Arc::new(ToolDispatcher::new(tool_ctx.clone()));
        output_bus
            .register_sink(Arc::clone(&voice_out) as Arc<dyn wife_core::output_bus::OutputSink>);
        output_bus.register_sink(Arc::clone(&tools) as Arc<dyn wife_core::output_bus::OutputSink>);
        Self::new(ContinuousMindConfig {
            mind,
            brain,
            world,
            subconscious,
            output_bus,
            voice_out,
            tools,
            tool_ctx,
            rt_handle,
        })
    }

    pub fn set_control_vectors(&self, table: Vec<ControlVectorEntry>, total_l1_cap: Option<f64>) {
        if !table.is_empty() {
            *self.cvec_table.write() = table;
        }
        *self.total_l1_cap.write() =
            total_l1_cap.or_else(|| Some(steering::default_total_l1_cap()));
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

    pub fn cerebellum(&self) -> &Arc<CerebellumRuntime> {
        &self.cerebellum
    }

    fn ticker_live_handles(&self) -> TickerLiveHandles {
        TickerLiveHandles {
            world: Arc::clone(self.world.spatiotemporal()),
            brain: self.brain(),
            phase: Arc::clone(&self.mind_phase),
            output_bus: self.output_bus.clone(),
            initial_speaking: self.voice_out.is_speaking(),
            initial_epoch: self.activation().character_activation_epoch.max(1),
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
        self.derive_capability_set(&active, policy, inputs, now, false)
    }

    /// Evaluates cross-modal external attention for proactive ticks without mutating epoch state.
    pub fn evaluate_proactive_attention(&self, now: f64) -> AttentionSelection {
        let active = self.active_mind();
        let policy = PreferencePolicy::from_db(&active.db);
        let local_hour = local_hour_for(now, active.tz);
        let his_lang = *self.his_lang.read();
        let locale_ctx = LocaleContext::new(his_lang);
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
            policy: Some(&policy),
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
        self.world.clear_sense_slot(SenseSlotId::InterruptedUnsaid);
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
        self.cerebellum.reset_for_epoch(next_epoch);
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

    /// Stage a voice transcript awaiting user edit/confirmation (when push-to-confirm is active).
    pub fn stage_pending_voice(&self, text: String, mut opts: UserInputOptions) {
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
        let mut st = self.state.lock();
        if !owner.is_current() {
            return;
        }
        st.pending_voice = Some((text.clone(), opts));
        drop(st);
        self.voice_out
            .post_pending_confirm(&text, None, unsure, &owner.character_id);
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

    /// Record a monotonic remote playback receipt (from mobile bridge `audio-result`) for `turn_id`.
    pub fn record_remote_playback_receipt(
        &self,
        receipt: RemotePlaybackReceipt,
    ) -> Option<&'static str> {
        self.voice_out.record_remote_receipt(receipt)
    }

    pub fn handle_user_input(&self, text: &str, opts: UserInputOptions) -> Result<TurnOutcome> {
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
            self.cerebellum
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
            .unwrap_or_else(|| {
                FixedOffset::east_opt(0)
                    .unwrap()
                    .timestamp_opt(0, 0)
                    .unwrap()
            });
        let hour = local_dt.hour() as u8;

        let charging = matches!(
            self.world.get_sense_value(SenseSlotId::PhonePowerFocus, at),
            Some(SlotValue::PhonePowerFocus(
                wife_mind::slots::PhoneStateKind::Charging
            ))
        );
        let low_screen_activity = self.world.get_sense_value(SenseSlotId::PhoneNight, at).is_some()
            || self.world.get_sense_value(SenseSlotId::PcRhythm, at).is_none();
        let hr_calming = match self.world.get_sense_value(SenseSlotId::Hr, at) {
            Some(SlotValue::Hr(wife_mind::slots::HrLevel::Calm)) => Some(true),
            Some(SlotValue::Hr(_)) => Some(false),
            _ => None,
        };
        let current_activity = match self.world.get_sense_value(SenseSlotId::FgWindow, at) {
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

        if readiness.should_start_accompanying || readiness.next_phase == BedtimePhase::Accompanying
        {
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
            self.world.clear_sense_slot(SenseSlotId::SleepCompanion);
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
            self.world.clear_sense_slot(SenseSlotId::SleepCompanion);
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
