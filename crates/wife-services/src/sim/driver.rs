//! Real production-pipeline step-by-step Sense-layer simulator (`SenseSimDriver`).
//!
//! Swaps ONLY OS hardware drivers for deterministic simulated inputs (`SimClock`,
//! in-memory sense injection, `SimOutputSink` on `OutputBus`, isolated temporary
//! `wife.db`) while running the exact production `SenseSlotStore` (47 slots) ->
//! `SenseAssembler` -> `InputAssembler` -> `BrainClient` -> `OutputBus` pipeline
//! and single-owner `CerebellumRuntime`.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use parking_lot::Mutex;
use serde_json::{json, Value};
use wife_core::character::Character;
use wife_core::output_bus::{
    CapabilityHealth as BusHealth, OutputBus, OutputEvent, OutputId, OutputSink, TurnOutputControl,
};
use wife_i18n::{HerLocale, Lang};
use wife_infer::qwen4_runner::{ContrastTokenPair, WhiteboxSpanContext};
use wife_infer::w4m::{DialogueVisual, RouterStatsDumpBuilder, TaskId};
use wife_mind::acting::{self, ActRenderTypedRequest, ActingRoundHistory, ToolDescriptor};
use wife_mind::brain::{
    production_max_tokens, AuxRequest, BrainClient, BrainImageRef, Mind, SamplingParams,
    TurnRequest,
};
use wife_mind::capability::{BodyCapabilityGate, BodyGateFlags, CapabilityId, CapabilitySet};
use wife_mind::cognition::input_assembler::{InputAssembleRequest, InputAssembler};
use wife_mind::cognition::sense_assembler::{SenseAssembleRequest, SenseAssembler};
use wife_mind::cognition::snapshot::{BeatMode, CharacterCardV6View, CurrentTurnInput};
use wife_mind::context_epoch::{ContextEpochState, ContextTier, HistoryTurn, HistoryTurnInput};
use wife_mind::db::Database;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::listening;
use wife_mind::memory::{Memory, MemoryQueryChannels, RecallRequest};
use wife_mind::protocol::{
    self, BodyLimits, Control, DecoderEvent, SpeechContract, SpeechContractOptions,
};
use wife_mind::reflection;
use wife_mind::sanitize::approx_token_count;
use wife_mind::slots::{
    AmbientSoundKind, AudioKind, ExpressionKind, FrameChangeKind, HrLevel,
    InputKind as SlotInputKind, OffReason, ProsodyKind, SenseSlotId, SlotPowerState,
    SlotValue, VocalKind, SENSE_LIST,
};
use wife_mind::threads::Threads;

use crate::mind_loop::continuous_mind::{ContinuousMind, SubtitleRequestInput};
use crate::models::catalog;
use crate::models::native::{self, NativeKernel};
use crate::models::rgb_frame::RgbFrame;
use crate::outputs::tools::registry::ToolRegistry;
use crate::senses::cerebellum::{
    CerebellumRuntime, DeterministicStepInput, MindPhase, VocalBurstEvalInput,
};
use crate::senses::spatiotemporal::CameraPhysicalInput;
use crate::senses::world_state::LiveWorld;
use crate::sim::protocol::{
    encode_response_line, parse_command_line, RouterStatsGroupSpec, SimAssembledSnapshot,
    SimBrainOutcome, SimCharacterSpec, SimClock, SimCommand, SimDriverOptions, SimMode,
    SimResponse, SimSlotPowerPatch, SimStateSnapshot, SimTimingMs, SimValidationOutcome,
};

/// Capturing `OutputSink` registered on `OutputBus` during simulation steps.
pub struct SimOutputSink {
    events: Mutex<Vec<OutputEvent>>,
    aborted_turns: Mutex<Vec<i64>>,
}

impl Default for SimOutputSink {
    fn default() -> Self {
        Self::new()
    }
}

impl SimOutputSink {
    pub fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
            aborted_turns: Mutex::new(Vec::new()),
        }
    }

    pub fn take_events(&self) -> Vec<OutputEvent> {
        std::mem::take(&mut *self.events.lock())
    }

    pub fn take_aborted_turns(&self) -> Vec<i64> {
        std::mem::take(&mut *self.aborted_turns.lock())
    }

    pub fn clear(&self) {
        self.events.lock().clear();
        self.aborted_turns.lock().clear();
    }
}

impl OutputSink for SimOutputSink {
    fn id(&self) -> OutputId {
        OutputId::DesktopUi
    }

    fn health(&self) -> BusHealth {
        BusHealth::Active
    }

    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        self.events.lock().push(event.clone());
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        self.aborted_turns.lock().push(turn_id);
        self.events.lock().push(OutputEvent::TurnAborted {
            turn_id,
            reason: "barge_in".into(),
        });
    }
}

/// Deterministic Sense-layer simulator executing the exact production cognitive pipeline.
pub struct SenseSimDriver {
    options: SimDriverOptions,
    clock: SimClock,
    workspace_dir: PathBuf,
    cleanup_workspace_on_drop: bool,
    mind: Arc<Mind>,
    world: Arc<LiveWorld>,
    cerebellum: Arc<CerebellumRuntime>,
    output_bus: OutputBus,
    sim_sink: Arc<SimOutputSink>,
    caps: CapabilitySet,
    body_gate_flags: BodyGateFlags,
    allow_body: bool,
    epoch: ContextEpochState,
    last_sense_revisions: HashMap<SenseSlotId, u64>,
    relationship_stage: u8,
    user_understanding: Vec<String>,
    requirements_her_text: Vec<String>,
    lived_attitudes: Vec<String>,
    self_narrative: Vec<String>,
    next_turn_id: AtomicI64,
    last_turn_full_spoken: Option<(i64, String)>,
    last_turn_beat_mode: BeatMode,
    last_cerebellum_action: String,
    brain_kernel: Option<Arc<dyn NativeKernel>>,
    brain_client: Option<Arc<dyn BrainClient>>,
    router_stats: RouterStatsDumpBuilder,
}

impl Drop for SenseSimDriver {
    fn drop(&mut self) {
        self.cerebellum.close();
        self.output_bus.stop();
        if self.cleanup_workspace_on_drop {
            let _ = std::fs::remove_dir_all(&self.workspace_dir);
        }
    }
}

impl SenseSimDriver {
    /// Construct a new simulator driver, loading the native brain when `render_only == false`.
    pub fn new(options: SimDriverOptions) -> Result<Self> {
        wife_i18n::global().set_his_lang(options.his_lang);
        let brain_kernel = if options.render_only {
            None
        } else {
            let raw_path = options
                .manifest_path
                .clone()
                .ok_or_else(|| anyhow!("--manifest is required unless --render-only is set"))?;
            let manifest_path = if raw_path.is_dir() {
                raw_path.join(catalog::BRAIN_MANIFEST_FILENAME)
            } else {
                raw_path
            };
            let mut manifest = catalog::read_manifest(&manifest_path)?;
            manifest.game_coexist_mode = Some(options.mode.is_game());
            let kernel = if options.unmasked {
                native::open_unmasked(
                    &manifest_path,
                    manifest,
                    Lang::Ja,
                    options.mode.is_game(),
                )?
            } else {
                native::open(
                    &manifest_path,
                    manifest,
                    Lang::Ja,
                    options.mode.is_game(),
                )?
            };
            if options.dump_router_stats.is_some() {
                kernel.set_router_stats_enabled(true);
            }
            if let Some(ref trace_cfg) = options.trace_internal {
                trace_cfg.validate()?;
                kernel
                    .set_whitebox_trace(Some(trace_cfg.clone()))
                    .map_err(|e| anyhow!("failed to arm whitebox trace: {e}"))?;
            }
            Some(kernel)
        };
        if let Some(ref trace_cfg) = options.trace_internal {
            trace_cfg.validate()?;
        }
        let brain_client = brain_kernel
            .as_ref()
            .map(|k| Arc::clone(k) as Arc<dyn BrainClient>);
        Self::build_internal(options, brain_kernel, brain_client)
    }

    /// Construct a simulator driver with an injected mock/test `BrainClient` (fast CPU tests).
    pub fn with_brain_override(
        options: SimDriverOptions,
        brain: Arc<dyn BrainClient>,
    ) -> Result<Self> {
        if let Some(ref trace_cfg) = options.trace_internal {
            trace_cfg.validate()?;
        }
        Self::build_internal(options, None, Some(brain))
    }

    /// Construct a simulator driver with an injected `NativeKernel` (deterministic telemetry tests).
    pub fn with_native_kernel_override(
        options: SimDriverOptions,
        kernel: Arc<dyn NativeKernel>,
    ) -> Result<Self> {
        if options.dump_router_stats.is_some() {
            kernel.set_router_stats_enabled(true);
        }
        if let Some(ref trace_cfg) = options.trace_internal {
            trace_cfg.validate()?;
            kernel
                .set_whitebox_trace(Some(trace_cfg.clone()))
                .map_err(|e| anyhow!("failed to arm whitebox trace: {e}"))?;
        }
        let brain_client = Arc::clone(&kernel) as Arc<dyn BrainClient>;
        Self::build_internal(options, Some(kernel), Some(brain_client))
    }

    fn build_internal(
        options: SimDriverOptions,
        brain_kernel: Option<Arc<dyn NativeKernel>>,
        brain_client: Option<Arc<dyn BrainClient>>,
    ) -> Result<Self> {
        if let Some(ref dir) = options.locales_dir {
            wife_i18n::global()
                .reload_from_dir(dir)
                .map_err(|e| anyhow!("failed to load locales_dir {}: {e}", dir.display()))?;
        }
        wife_i18n::global().set_his_lang(options.his_lang);

        let (workspace_dir, cleanup_workspace_on_drop) = match options.home_dir.clone() {
            Some(dir) => {
                std::fs::create_dir_all(&dir)?;
                (dir, false)
            }
            None => {
                let dir = std::env::temp_dir().join(format!(
                    "wife_sim_{}_{}",
                    std::process::id(),
                    rand::random::<u64>()
                ));
                std::fs::create_dir_all(&dir)?;
                (dir, true)
            }
        };

        let clock = SimClock::default();
        let mind = build_sim_mind(&workspace_dir, None, clock.fixed_offset())?;
        let world = Arc::new(LiveWorld::new());
        let output_bus = OutputBus::new();
        let sim_sink = Arc::new(SimOutputSink::new());
        output_bus.register_sink(Arc::clone(&sim_sink) as Arc<dyn OutputSink>);

        let cerebellum = Arc::new(CerebellumRuntime::new_default(1));

        let body_gate_flags = BodyGateFlags::default();
        let caps = default_sim_capabilities(body_gate_flags);
        world.apply_capabilities(&caps);

        let tier = match options.mode {
            SimMode::Daily => ContextTier::Daily131K,
            SimMode::Game => ContextTier::Game32K,
        };
        let date_str = date_str_at(&clock);
        let epoch = ContextEpochState::new(tier, date_str);

        let mut router_stats = RouterStatsDumpBuilder::new(0, 0);
        if let Some(ref k) = brain_kernel {
            if let Some((blake3, hidden, moe_inter)) = k.model_metadata() {
                router_stats.set_model_metadata(blake3, hidden, moe_inter);
            }
        }

        Ok(Self {
            options,
            clock,
            workspace_dir,
            cleanup_workspace_on_drop,
            mind,
            world,
            cerebellum,
            output_bus,
            sim_sink,
            caps,
            body_gate_flags,
            allow_body: false,
            epoch,
            last_sense_revisions: HashMap::new(),
            relationship_stage: 2,
            user_understanding: Vec::new(),
            requirements_her_text: Vec::new(),
            lived_attitudes: Vec::new(),
            self_narrative: Vec::new(),
            next_turn_id: AtomicI64::new(1),
            last_turn_full_spoken: None,
            last_turn_beat_mode: BeatMode::Single,
            last_cerebellum_action: "continue".to_string(),
            brain_kernel,
            brain_client,
            router_stats,
        })
    }

    pub fn clock(&self) -> &SimClock {
        &self.clock
    }

    pub fn world(&self) -> &Arc<LiveWorld> {
        &self.world
    }

    pub fn cerebellum(&self) -> &Arc<CerebellumRuntime> {
        &self.cerebellum
    }

    pub fn output_bus(&self) -> &OutputBus {
        &self.output_bus
    }

    pub fn capabilities(&self) -> &CapabilitySet {
        &self.caps
    }

    pub fn locales_hash(&self) -> String {
        wife_i18n::global().prompt_locales_hash()
    }

    /// Run an NDJSON stream line-by-line, flushing 1 response JSON line per non-empty input line.
    pub fn run_ndjson<R: BufRead, W: Write>(&mut self, reader: R, mut writer: W) -> Result<usize> {
        let mut count = 0usize;
        for line_res in reader.lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let resp = match parse_command_line(trimmed) {
                Ok(cmd) => self.step(cmd),
                Err(err) => SimResponse::err("", self.locales_hash(), err.to_string()),
            };
            let encoded = encode_response_line(&resp)?;
            writeln!(writer, "{encoded}")?;
            writer.flush()?;
            count += 1;
        }
        let _ = self.flush_router_stats()?;
        let _ = self.flush_whitebox_trace()?;
        Ok(count)
    }

    /// Flush white-box internal-state NDJSON records if `--trace-internal <path>` was configured.
    pub fn flush_whitebox_trace(&self) -> Result<Option<(PathBuf, usize)>> {
        let Some(ref cfg) = self.options.trace_internal else {
            return Ok(None);
        };
        let count = match self.brain_kernel.as_ref() {
            Some(kernel) => kernel
                .flush_whitebox_trace()
                .map_err(|e| anyhow!("failed to flush whitebox trace: {e}"))?,
            None => 0,
        };
        Ok(Some((cfg.output_path.clone(), count)))
    }

    /// Flush collected router stats JSON if `--dump-router-stats <path>` was configured.
    pub fn flush_router_stats(&self) -> Result<Option<PathBuf>> {
        let Some(ref path) = self.options.dump_router_stats else {
            return Ok(None);
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let dump = self.router_stats.finish();
        let text = serde_json::to_string_pretty(&dump)?;
        std::fs::write(path, text)?;
        Ok(Some(path.clone()))
    }

    /// Execute one deterministic simulator step and return the structured response.
    pub fn step(&mut self, cmd: SimCommand) -> SimResponse {
        let step_id = cmd.step_id().to_string();
        let hash = self.locales_hash();
        self.sim_sink.clear();

        let outcome = match cmd {
            SimCommand::SessionInit {
                now_iso,
                tz_offset_secs,
                character,
                relationship_stage,
                carrier,
                doll_height_restricted,
                capabilities,
                user_understanding,
                requirements,
                lived_attitudes,
                episodic_bridge,
                memories,
                ..
            } => self.handle_session_init(SessionInitParams {
                step_id: step_id.clone(),
                now_iso,
                tz_offset_secs,
                character,
                relationship_stage,
                carrier,
                doll_height_restricted,
                capabilities,
                user_understanding,
                requirements,
                lived_attitudes,
                episodic_bridge,
                memories,
            }),
            SimCommand::CapabilitySet {
                capabilities,
                slot_powers,
                carrier,
                doll_height_restricted,
                ..
            } => self.handle_capability_set(
                &step_id,
                &capabilities,
                &slot_powers,
                carrier.as_deref(),
                doll_height_restricted,
            ),
            SimCommand::SenseEvent {
                sense, at, payload, ..
            } => self.handle_sense_event(&step_id, &sense, at, &payload),
            SimCommand::ClockAdvance {
                delta_secs,
                tick_cerebellum_hz,
                ..
            } => self.handle_clock_advance(&step_id, delta_secs, tick_cerebellum_hz),
            SimCommand::UserTurn {
                text,
                input_kind,
                prosody,
                photo_rgb_path,
                screen_rgb_path,
                beat_mode,
                router_stats_group,
                ..
            } => self.handle_user_turn(UserTurnParams {
                step_id: step_id.clone(),
                text,
                input_kind,
                prosody,
                photo_rgb_path,
                screen_rgb_path,
                beat_mode,
                router_stats_group,
            }),
            SimCommand::ProactiveTick {
                force_beat_mode,
                trigger_note,
                router_stats_group,
                ..
            } => self.handle_proactive_tick(
                &step_id,
                force_beat_mode.as_deref(),
                trigger_note.as_deref(),
                router_stats_group.as_ref(),
            ),
            SimCommand::BargeIn {
                turn_id,
                heard_chars,
                verified_master,
                ..
            } => self.handle_barge_in(&step_id, turn_id, heard_chars, verified_master),
            SimCommand::AuxCall {
                aux_kind,
                payload,
                router_stats_group,
                ..
            } => self.handle_aux_call(&step_id, &aux_kind, &payload, router_stats_group.as_ref()),
            SimCommand::ContractQuery { .. } => self.handle_contract_query(&step_id),
            SimCommand::ProtocolValidate {
                beat_mode,
                raw_output,
                ..
            } => self.handle_protocol_validate(&step_id, &beat_mode, &raw_output),
            SimCommand::TraceConfigure {
                contrast_pairs,
                layers,
                logit_lens_top_k,
                step_stride,
                ..
            } => self.handle_trace_configure(TraceConfigurePatch {
                step_id: step_id.clone(),
                contrast_pairs,
                layers,
                logit_lens_top_k,
                step_stride,
            }),
            SimCommand::SessionEnd { .. } => self.handle_session_end(&step_id),
        };

        match outcome {
            Ok(resp) => resp,
            Err(err) => SimResponse::err(step_id, hash, err.to_string()),
        }
    }

    fn handle_session_init(&mut self, p: SessionInitParams) -> Result<SimResponse> {
        if let Some(iso) = p.now_iso.as_deref() {
            self.clock.set_from_iso(iso)?;
        }
        if let Some(tz) = p.tz_offset_secs {
            self.clock.set_tz_offset(tz)?;
        }
        let now = self.clock.now();

        let char_dir = self
            .workspace_dir
            .join(format!("session_{}", rand::random::<u32>()));
        std::fs::create_dir_all(&char_dir)?;
        self.mind = build_sim_mind(&char_dir, p.character.as_ref(), self.clock.fixed_offset())?;

        // Reset world slots, spatiotemporal trends, epoch, and cerebellum cleanly.
        self.world.clear_all_sense_payloads();
        self.world.spatiotemporal().reset_observations_and_cooldowns();
        self.last_sense_revisions.clear();
        self.last_turn_full_spoken = None;

        let tier = match self.options.mode {
            SimMode::Daily => ContextTier::Daily131K,
            SimMode::Game => ContextTier::Game32K,
        };
        self.epoch = ContextEpochState::new(tier, date_str_at(&self.clock));
        if let Some(bridge) = p.episodic_bridge {
            self.epoch.episodic_bridge = bridge;
        }
        if let Some(stage) = p.relationship_stage {
            self.relationship_stage = stage.clamp(0, 4);
        }
        self.user_understanding = p.user_understanding;
        self.requirements_her_text = p.requirements;
        self.lived_attitudes = p.lived_attitudes;
        self.self_narrative.clear();

        for mem in &p.memories {
            if !mem.trim().is_empty() {
                self.mind
                    .memory
                    .remember(mem.trim(), "sim_seed", None, None, Some(now));
            }
        }

        self.body_gate_flags = BodyGateFlags::default();
        self.allow_body = false;
        if let Some(carrier) = p.carrier.as_deref() {
            apply_carrier_mode(&mut self.body_gate_flags, &mut self.allow_body, carrier)?;
        }
        if let Some(restricted) = p.doll_height_restricted {
            self.body_gate_flags.doll_height_restricted = restricted;
        }
        self.caps = default_sim_capabilities(self.body_gate_flags);
        apply_capability_map(
            &mut self.caps,
            &mut self.body_gate_flags,
            &mut self.allow_body,
            &p.capabilities,
        )?;
        self.rebuild_body_gate();
        self.world.apply_capabilities(&self.caps);

        Ok(SimResponse {
            step_id: p.step_id,
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "character_id": self.mind.character.id,
                "relationship_stage": self.relationship_stage,
                "body_gate": format!("{:?}", self.caps.body_gate()),
                "memories_seeded": p.memories.len(),
            })))),
        })
    }

    fn handle_capability_set(
        &mut self,
        step_id: &str,
        capabilities: &BTreeMap<String, bool>,
        slot_powers: &BTreeMap<String, SimSlotPowerPatch>,
        carrier: Option<&str>,
        doll_height_restricted: Option<bool>,
    ) -> Result<SimResponse> {
        if let Some(c) = carrier {
            apply_carrier_mode(&mut self.body_gate_flags, &mut self.allow_body, c)?;
        }
        if let Some(restricted) = doll_height_restricted {
            self.body_gate_flags.doll_height_restricted = restricted;
        }
        apply_capability_map(
            &mut self.caps,
            &mut self.body_gate_flags,
            &mut self.allow_body,
            capabilities,
        )?;
        self.rebuild_body_gate();
        self.world.apply_capabilities(&self.caps);

        for (slot_key, patch) in slot_powers {
            let slot_id = parse_sense_slot_id(slot_key)?;
            let power = match patch {
                SimSlotPowerPatch::On => SlotPowerState::On,
                SimSlotPowerPatch::Off { reason } => SlotPowerState::Off {
                    reason: parse_off_reason(reason.as_deref()),
                },
                SimSlotPowerPatch::TurnScopedOn { turn_id } => SlotPowerState::TurnScopedOn {
                    turn_id: *turn_id,
                },
            };
            self.world.set_sense_power(slot_id, power);
        }

        let her = wife_i18n::global().her();
        let store = self.world.snapshot_sense_slots();
        let l2_off: Vec<String> = SenseAssembler::assemble_l2_off_block(&store, &her)
            .into_iter()
            .map(|t| t.into_string())
            .collect();

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "body_gate": format!("{:?}", self.caps.body_gate()),
                "l2_off_lines": l2_off,
            })))),
        })
    }

    fn handle_sense_event(
        &mut self,
        step_id: &str,
        sense: &str,
        at: Option<f64>,
        payload: &Value,
    ) -> Result<SimResponse> {
        let ts = match at {
            Some(explicit) => {
                if explicit > self.clock.now() {
                    let _ = self.clock.set(explicit);
                }
                explicit
            }
            None => self.clock.now(),
        };

        let kind = payload
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let mut updated_slots: Vec<String> = Vec::new();
        let mut cerebellum_directive: Option<Value> = None;

        match sense.trim().to_ascii_lowercase().as_str() {
            "camera" => {
                let desc = payload
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let third_person = payload
                    .get("third_person_detected")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !desc.is_empty()
                    && self.world.set_sense_value(
                        SenseSlotId::CameraScene,
                        SlotValue::CameraScene {
                            description: desc.to_string(),
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("camera_scene".into());
                }
                if third_person {
                    self.world.mark_third_person_present(120.0, ts);
                }
                if let Some(luma) = payload.get("mean_luma").and_then(Value::as_f64) {
                    let byte = (luma.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let synth = RgbFrame::from_solid(32, 24, [byte, byte, byte]);
                    let obs = self.world.spatiotemporal().observe_camera_frame(
                        &CameraPhysicalInput {
                            frame: &synth,
                            person_visible: true,
                            user_active: true,
                            posture_hint: None,
                            at: ts,
                        },
                    );
                    if !obs.is_empty() {
                        self.world.emit_spatiotemporal_observations(obs);
                    }
                }
                if let Some(expr) = payload.get("micro_expr").and_then(Value::as_str) {
                    let ek = parse_expression_kind(expr);
                    if self
                        .world
                        .set_sense_value(SenseSlotId::MicroExpr, SlotValue::MicroExpr(ek), ts)
                        > 0
                    {
                        updated_slots.push("micro_expr".into());
                    }
                }
                if let Some(path) = payload.get("rgb_path").and_then(Value::as_str) {
                    let frame = load_rgb_frame_from_path(Path::new(path))?;
                    self.world.set_latest_camera_frame(Arc::new(frame), ts);
                }
            }
            "screen" => {
                let app = payload
                    .get("app")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let title = payload
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let ocr = payload
                    .get("ocr")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let desc = payload
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if (!app.is_empty() || !title.is_empty())
                    && self.world.set_sense_value(
                        SenseSlotId::FgWindow,
                        SlotValue::FgWindow {
                            app: app.to_string(),
                            title: title.to_string(),
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("fg_window".into());
                }
                if !desc.is_empty()
                    && self.world.set_sense_value(
                        SenseSlotId::ScreenVision,
                        SlotValue::ScreenVision {
                            description: desc.to_string(),
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("screen_vision".into());
                }
                if !ocr.is_empty()
                    && self.world.set_sense_value(
                        SenseSlotId::ScreenOcr,
                        SlotValue::ScreenOcr {
                            text: ocr.to_string(),
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("screen_ocr".into());
                }
                if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                    let change = parse_frame_change_kind(delta);
                    if self.world.set_sense_value(
                        SenseSlotId::ScreenDelta,
                        SlotValue::ScreenDelta { change },
                        ts,
                    ) > 0
                    {
                        updated_slots.push("screen_delta".into());
                    }
                }
                if let Some(path) = payload.get("rgb_path").and_then(Value::as_str) {
                    let frame = load_rgb_frame_from_path(Path::new(path))?;
                    self.world.set_latest_screen_frame(Arc::new(frame), ts);
                }
            }
            "desktop_os" => {
                let app = payload
                    .get("app")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let title = payload
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if (!app.is_empty() || !title.is_empty())
                    && self.world.set_sense_value(
                        SenseSlotId::FgWindow,
                        SlotValue::FgWindow {
                            app: app.to_string(),
                            title: title.to_string(),
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("fg_window".into());
                }
                if let Some(active) = payload.get("active").and_then(Value::as_bool) {
                    self.world.record_user_activity(active, ts);
                }
                if let Some(watching) = payload.get("watching_video").and_then(Value::as_bool) {
                    self.world.set_watching_video(watching);
                }
                if let Some(span) = payload.get("back_after_secs").and_then(Value::as_u64) {
                    if self.world.set_sense_value(
                        SenseSlotId::BackAfter,
                        SlotValue::BackAfter { secs: span as u32 },
                        ts,
                    ) > 0
                    {
                        updated_slots.push("back_after".into());
                    }
                }
                if payload.get("watching_video").and_then(Value::as_bool) == Some(true)
                    && !title.is_empty()
                    && self.world.set_sense_value(
                        SenseSlotId::MediaPlaying,
                        SlotValue::MediaPlaying {
                            app: app.to_string(),
                            title: title.to_string(),
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("media_playing".into());
                }
            }
            "ambient" => {
                if kind == "vocal_burst" || payload.get("vocal").is_some() {
                    let vocal = payload
                        .get("vocal")
                        .and_then(Value::as_str)
                        .unwrap_or("cough")
                        .trim();
                    let (vkind, channel) = match vocal.to_ascii_lowercase().as_str() {
                        "sigh" => (VocalKind::Sigh, wife_continuous::ChannelId::AmbientSigh),
                        "long_sigh" => {
                            (VocalKind::LongSigh, wife_continuous::ChannelId::AmbientSigh)
                        }
                        "chuckle" | "laugh" => (
                            VocalKind::Chuckle,
                            wife_continuous::ChannelId::AmbientSigh,
                        ),
                        "sneeze" => (
                            VocalKind::Sneeze,
                            wife_continuous::ChannelId::AmbientCough,
                        ),
                        "yawn" => (VocalKind::Yawn, wife_continuous::ChannelId::AmbientSigh),
                        _ => (VocalKind::Cough, wife_continuous::ChannelId::AmbientCough),
                    };
                    if self.world.set_sense_value(
                        SenseSlotId::VocalEvent,
                        SlotValue::VocalEvent(vkind),
                        ts,
                    ) > 0
                    {
                        updated_slots.push("vocal_event".into());
                    }
                    let dir = self.cerebellum.evaluate_vocal_burst(VocalBurstEvalInput {
                        channel,
                        intensity: payload
                            .get("intensity")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.85) as f32,
                        phase: MindPhase::Idle,
                        tts_speaking: false,
                        should_wake_conscious: true,
                        now: ts,
                    });
                    self.last_cerebellum_action = format!("{:?}", dir.action).to_ascii_lowercase();
                    cerebellum_directive = Some(json!({
                        "action": self.last_cerebellum_action,
                        "surprise_scalar": dir.surprise_scalar,
                        "should_replan": dir.should_replan,
                        "should_interrupt_audio": dir.should_interrupt_audio,
                    }));
                } else if let Some(desc) = payload
                    .get("tag")
                    .or_else(|| payload.get("description"))
                    .and_then(Value::as_str)
                {
                    let sound = parse_ambient_sound_kind(desc);
                    if self.world.set_sense_value(
                        SenseSlotId::AmbientSound,
                        SlotValue::AmbientSounds(vec![sound]),
                        ts,
                    ) > 0
                    {
                        updated_slots.push("ambient_sound".into());
                    }
                }
            }
            "pc_audio" => {
                if let Some(summary) = payload
                    .get("content")
                    .or_else(|| payload.get("summary"))
                    .and_then(Value::as_str)
                {
                    if self.world.set_sense_value(
                        SenseSlotId::PcAudio,
                        SlotValue::PcAudio {
                            kind: AudioKind::Speech,
                            content: summary.trim().to_string(),
                        },
                        ts,
                    ) > 0
                    {
                        updated_slots.push("pc_audio".into());
                    }
                }
                if let Some(title) = payload.get("title").and_then(Value::as_str) {
                    let app = payload
                        .get("app")
                        .and_then(Value::as_str)
                        .unwrap_or("media");
                    if self.world.set_sense_value(
                        SenseSlotId::MediaPlaying,
                        SlotValue::MediaPlaying {
                            app: app.to_string(),
                            title: title.trim().to_string(),
                        },
                        ts,
                    ) > 0
                    {
                        updated_slots.push("media_playing".into());
                    }
                }
            }
            "mic_voice" => {
                if let Some(prosody) = payload.get("prosody").and_then(Value::as_str) {
                    let pk = parse_prosody_kind(prosody);
                    if self.world.set_sense_value(
                        SenseSlotId::VoiceProsody,
                        SlotValue::VoiceProsody(pk),
                        ts,
                    ) > 0
                    {
                        updated_slots.push("voice_prosody".into());
                    }
                }
                if payload.get("asr_unsure").and_then(Value::as_bool) == Some(true)
                    && self
                        .world
                        .set_sense_value(SenseSlotId::AsrUnsure, SlotValue::AsrUnsure, ts)
                        > 0
                {
                    updated_slots.push("asr_unsure".into());
                }
            }
            "game_world" => {
                let delta = payload
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if !delta.is_empty()
                    && self.world.push_addon_event(
                        wife_mind::slots::AddonEventItem {
                            addon_id: "sim_game".to_string(),
                            kind: "delta".to_string(),
                            text: delta.to_string(),
                            at: ts,
                            ttl_secs: wife_mind::slots::DEFAULT_ADDON_EVENT_TTL_SECS,
                            trust: wife_mind::provenance::TrustLevel::AppFact,
                        },
                        ts,
                    ) > 0
                {
                    updated_slots.push("addon_events".into());
                }
            }
            "mobile" | "slot" => {
                let slot_name = payload
                    .get("slot")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("mobile/slot sense.event requires payload.slot"))?;
                let slot_id = parse_sense_slot_id(slot_name)?;
                let val_json = payload.get("value").unwrap_or(&Value::Null);
                let slot_val = parse_slot_value(slot_id, val_json)?;
                if self.world.set_sense_value(slot_id, slot_val, ts) > 0 {
                    updated_slots.push(slot_name.to_string());
                }
            }
            other => {
                return Err(anyhow!("unknown sense.event target: {other}"));
            }
        }

        self.world.tick_spatiotemporal(ts);
        let scalars = self.world.spatiotemporal().take_continuous_scalars();
        let snap = self.cerebellum.step_deterministic(DeterministicStepInput {
            x_obs: scalars.x_obs,
            obs_mask: scalars.obs_mask,
            dt_secs: 0.05,
            phase: MindPhase::Idle,
            tts_speaking: false,
            event_reset: None,
            mono_secs: ts,
            wall_unix_secs: ts,
        });
        if cerebellum_directive.is_none() {
            self.last_cerebellum_action = format!("{:?}", snap.action).to_ascii_lowercase();
        }

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "sense": sense,
                "updated_slots": updated_slots,
                "cerebellum_directive": cerebellum_directive,
            })))),
        })
    }

    fn handle_clock_advance(
        &mut self,
        step_id: &str,
        delta_secs: f64,
        tick_cerebellum_hz: u32,
    ) -> Result<SimResponse> {
        let start_ts = self.clock.now();
        let end_ts = self.clock.advance(delta_secs)?;

        let checkpoints = if delta_secs > 600.0 {
            ((delta_secs / 600.0).ceil() as usize).clamp(1, 48)
        } else {
            1
        };
        for i in 1..=checkpoints {
            let frac = (i as f64) / (checkpoints as f64);
            let t = start_ts + delta_secs * frac;
            self.world.tick_spatiotemporal(t);
        }

        let last_snap = self.cerebellum.advance_clock_steps(
            self.world.spatiotemporal(),
            delta_secs,
            tick_cerebellum_hz,
            start_ts,
        );
        self.last_cerebellum_action = format!("{:?}", last_snap.action).to_ascii_lowercase();

        let store = self.world.snapshot_sense_slots();
        let active_trends: Vec<String> = SENSE_LIST
            .iter()
            .filter(|spec| {
                matches!(
                    spec.id,
                    SenseSlotId::ScreenTrend
                        | SenseSlotId::CameraTrend
                        | SenseSlotId::MicVoiceTrend
                        | SenseSlotId::PcAudioTrend
                        | SenseSlotId::AmbientTrend
                        | SenseSlotId::DesktopTrend
                        | SenseSlotId::MobileTrend
                        | SenseSlotId::GameWorldTrend
                ) && store.slot(spec.id).is_payload_valid(end_ts)
            })
            .map(|spec| format!("{:?}", spec.id))
            .collect();

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "start_ts": start_ts,
                "end_ts": end_ts,
                "active_trends": active_trends,
            })))),
        })
    }

    fn handle_user_turn(&mut self, p: UserTurnParams) -> Result<SimResponse> {
        let now = self.clock.now();
        let turn_id = self.next_turn_id.fetch_add(1, Ordering::Relaxed);
        let beat_mode = match p.beat_mode.as_deref() {
            Some(raw) => parse_beat_mode(raw)?,
            None => BeatMode::Single,
        };

        // Fail-closed: load & validate all visual files BEFORE turning any slot TurnScopedOn!
        let mut extra_images: Vec<Arc<RgbFrame>> = Vec::new();
        let mut scoped_slots: Vec<SenseSlotId> = Vec::new();
        if let Some(ref photo_path) = p.photo_rgb_path {
            let frame = load_rgb_frame_from_path(Path::new(photo_path))?;
            extra_images.push(Arc::new(frame));
            scoped_slots.push(SenseSlotId::CameraScene);
        }
        if let Some(ref screen_path) = p.screen_rgb_path {
            let frame = load_rgb_frame_from_path(Path::new(screen_path))?;
            extra_images.push(Arc::new(frame));
            scoped_slots.push(SenseSlotId::ScreenVision);
        }
        for slot_id in scoped_slots {
            self.world.set_turn_scoped_on(slot_id, turn_id as u64);
        }
        if let Some(ref prosody) = p.prosody {
            if !prosody.trim().is_empty() {
                let pk = parse_prosody_kind(prosody);
                self.world
                    .set_sense_value(SenseSlotId::VoiceProsody, SlotValue::VoiceProsody(pk), now);
            }
        }
        let is_voice = p.input_kind.eq_ignore_ascii_case("voice");
        let slot_input_kind = match p.input_kind.trim().to_ascii_lowercase().as_str() {
            "photo" => SlotInputKind::Photo,
            "text" => SlotInputKind::Text,
            _ => SlotInputKind::Voice,
        };
        self.world.record_input_mode(slot_input_kind, now);

        let res = self.execute_dialogue_turn(DialogueTurnExec {
            step_id: p.step_id,
            turn_id,
            user_text: p.text,
            beat_mode,
            trigger_note: None,
            is_voice,
            extra_images,
            router_stats_group: p.router_stats_group,
            now,
        });

        // Always restore any TurnScopedOn slots after turn settlement!
        self.world.end_turn_scoped(turn_id as u64);
        res
    }

    fn handle_proactive_tick(
        &mut self,
        step_id: &str,
        force_beat_mode: Option<&str>,
        trigger_note: Option<&str>,
        router_stats_group: Option<&RouterStatsGroupSpec>,
    ) -> Result<SimResponse> {
        let now = self.clock.now();
        self.world.tick_spatiotemporal(now);
        let scalars = self.world.spatiotemporal().take_continuous_scalars();
        let step_out = self.cerebellum.step_deterministic(DeterministicStepInput {
            x_obs: scalars.x_obs,
            obs_mask: scalars.obs_mask,
            dt_secs: 0.05,
            phase: MindPhase::Idle,
            tts_speaking: false,
            event_reset: None,
            mono_secs: now,
            wall_unix_secs: now,
        });
        self.last_cerebellum_action = format!("{:?}", step_out.action).to_ascii_lowercase();

        let beat_mode = match force_beat_mode {
            Some(raw) => parse_beat_mode(raw)?,
            None => BeatMode::Proactive,
        };
        let turn_id = self.next_turn_id.fetch_add(1, Ordering::Relaxed);
        let note = trigger_note
            .map(str::to_string)
            .or_else(|| Some("proactive_tick".to_string()));

        self.execute_dialogue_turn(DialogueTurnExec {
            step_id: step_id.to_string(),
            turn_id,
            user_text: String::new(),
            beat_mode,
            trigger_note: note,
            is_voice: true,
            extra_images: Vec::new(),
            router_stats_group: router_stats_group.cloned(),
            now,
        })
    }

    fn execute_dialogue_turn(&mut self, exec: DialogueTurnExec) -> Result<SimResponse> {
        let her = wife_i18n::global().her();
        let mut store = self.world.snapshot_sense_slots();
        let card = CharacterCardV6View::from_character(&self.mind.character);
        let time_anchor = format_sim_time_anchor(exec.now, self.clock.fixed_offset());
        let recalled_memories: Vec<(i64, String)> = if exec.user_text.trim().is_empty() {
            Vec::new()
        } else {
            self.mind
                .memory
                .recall_structured(&RecallRequest {
                    channels: MemoryQueryChannels {
                        primary: &exec.user_text,
                        recent_context: &[],
                        ambient_cues: &[],
                    },
                    now: Some(exec.now),
                    ..Default::default()
                })
                .into_iter()
                .filter_map(|v| {
                    let id = v.get("id").and_then(Value::as_i64)?;
                    let content = v.get("content").and_then(Value::as_str)?.to_string();
                    Some((id, content))
                })
                .take(4)
                .collect()
        };

        if !time_anchor.is_empty() {
            store.set_payload(
                SenseSlotId::TimeAnchor,
                wife_mind::slots::SensePayload::Value(SlotValue::TimeAnchor {
                    anchor: time_anchor.clone(),
                }),
                exec.now,
            );
        }
        if let Some(note) = exec.trigger_note.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            store.set_payload(
                SenseSlotId::ProactiveTrigger,
                wife_mind::slots::SensePayload::Value(SlotValue::ProactiveTrigger {
                    reason: note.to_string(),
                }),
                exec.now,
            );
        }
        let turn_input = CurrentTurnInput {
            user_text: &exec.user_text,
            recalled_memories: &recalled_memories,
            beat_mode: exec.beat_mode,
            now: exec.now,
        };
        let assemble_once = |epoch: &ContextEpochState, last_revs: &HashMap<SenseSlotId, u64>| {
            InputAssembler::assemble(&InputAssembleRequest {
                her: &her,
                his_lang: self.options.his_lang,
                caps: &self.caps,
                slots: &store,
                epoch,
                card: &card,
                user_understanding: &self.user_understanding,
                requirements_her_text: &self.requirements_her_text,
                relationship_stage: self.relationship_stage,
                lived_attitudes: &self.lived_attitudes,
                self_narrative: &self.self_narrative,
                turn: &turn_input,
                last_sense_revisions: last_revs,
                foreground_allowlist: None,
            })
        };
        let initial_assembled = assemble_once(&self.epoch, &self.last_sense_revisions);
        let day_key = date_str_at(&self.clock);
        let assembled = if self
            .epoch
            .check_external_bump(
                initial_assembled.capabilities_hash(),
                initial_assembled.l3_hash(),
                &day_key,
            )
            .is_some()
        {
            self.last_sense_revisions.clear();
            assemble_once(&self.epoch, &self.last_sense_revisions)
        } else {
            initial_assembled
        };

        let task_id = TaskId::dialogue(
            "ja",
            DialogueVisual {
                requested: false,
                seen: !exec.extra_images.is_empty(),
            },
        )
        .0;

        let l2_off_lines: Vec<String> = SenseAssembler::assemble_l2_off_block(&store, &her)
            .into_iter()
            .map(|t| t.into_string())
            .collect();
        let emitted_revisions = assembled.emitted_revisions().to_vec();
        let emitted_memory_ids = assembled.emitted_memory_ids().to_vec();
        let current_user_content = assembled.current_user_content().to_string();
        let is_epoch_head = assembled.is_epoch_head();
        let assembled_snap = SimAssembledSnapshot {
            messages: assembled.messages().to_vec(),
            sense_block: assembled.sense_block().joined_lines(),
            state_anchor: assembled.state_anchor().to_string(),
            emitted_revisions: emitted_revisions
                .iter()
                .map(|(id, rev)| (format!("{id:?}"), *rev))
                .collect(),
            approx_total_tokens: assembled.approx_total_tokens(),
            l1_tokens: approx_token_count(assembled.system_l1()),
            l2_off_lines,
            is_epoch_head,
        };

        self.output_bus.emit(&OutputEvent::TurnStarted {
            turn_id: exec.turn_id,
            control: TurnOutputControl {
                voiced: exec.is_voice,
                proactive: matches!(exec.beat_mode, BeatMode::Proactive | BeatMode::Silent),
                input_is_text: !exec.is_voice,
                ..Default::default()
            },
        });

        let contract = self.speech_contract(exec.beat_mode);
        let beat_label = beat_mode_str(exec.beat_mode).to_string();

        if self.options.render_only {
            for (slot_id, rev) in &emitted_revisions {
                self.last_sense_revisions.insert(*slot_id, *rev);
                self.epoch.record_emitted_sense_rev(*slot_id, *rev);
            }
            return Ok(SimResponse {
                step_id: exec.step_id,
                ok: true,
                error: None,
                prompt_locales_hash: self.locales_hash(),
                assembled: Some(assembled_snap),
                brain: Some(SimBrainOutcome {
                    skipped_render_only: true,
                    task_id,
                    beat_mode: beat_label,
                    raw_output: String::new(),
                    decoded: None,
                    validation: SimValidationOutcome {
                        valid: true,
                        error: None,
                    },
                    subtitle: None,
                    timing_ms: SimTimingMs::default(),
                }),
                state: Some(self.build_state_snapshot(Some(json!({
                    "turn_id": exec.turn_id,
                    "epoch_id": self.epoch.epoch_id,
                })))),
            });
        }

        let Some(brain) = self.brain_client.as_ref().cloned() else {
            return Err(anyhow!(
                "no BrainClient configured; pass --manifest or --render-only"
            ));
        };

        if let Some(ref k) = self.brain_kernel {
            k.reset_router_stats();
            if self.options.trace_internal.is_some() {
                let l1_toks = k.count_messages_tokens(&[(
                    "system".to_string(),
                    assembled.system_l1().to_string(),
                )]);
                let prompt_toks = k.count_messages_tokens(assembled.messages());
                k.set_whitebox_span_context(WhiteboxSpanContext {
                    turn_id: exec.turn_id.max(0) as u64,
                    step_id: exec.step_id.clone(),
                    task_id: task_id.clone(),
                    l1_token_end: l1_toks,
                    prompt_token_end: prompt_toks.max(l1_toks),
                });
            }
        }

        let brain_images: Vec<BrainImageRef> = exec
            .extra_images
            .iter()
            .map(|f| BrainImageRef::from_rgb(f.width, f.height, Arc::clone(&f.rgb)))
            .collect();
        let mut sampling = SamplingParams::for_task(&task_id);
        sampling.seed = Some(self.options.seed);
        let req = TurnRequest {
            input: assembled,
            max_tokens: production_max_tokens(&task_id),
            think: self.options.think,
            think_budget: None,
            sampling,
            adapter: "speech".to_string(),
            control_vectors: Vec::new(),
            task_id: task_id.clone(),
            images: brain_images,
            epoch_checkpoint_id: Some(self.epoch.epoch_id),
            assistant_prefill: None,
        };

        let cancel = AtomicBool::new(false);
        let mut raw_output = String::new();
        let mut decoder = contract.decoder(Control::default());
        let mut decode_err: Option<String> = None;
        let t_start = Instant::now();
        let mut ttft_ms: Option<f64> = None;

        let stream_res = brain.stream_turn(&req, &cancel, &mut |piece| {
            if ttft_ms.is_none() {
                ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
            }
            raw_output.push_str(piece);
            if decode_err.is_none() {
                match decoder.feed(piece) {
                    Ok(events) => {
                        for ev in events {
                            match ev {
                                DecoderEvent::InnerThought(delta) => {
                                    self.output_bus.emit(&OutputEvent::ThoughtDelta {
                                        turn_id: exec.turn_id,
                                        delta,
                                    });
                                }
                                DecoderEvent::Voice(delta) => {
                                    self.output_bus.emit(&OutputEvent::VoiceDelta {
                                        turn_id: exec.turn_id,
                                        text: delta,
                                        kana: None,
                                        follow_beat: false,
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                    Err(e) => {
                        decode_err = Some(e.to_string());
                    }
                }
            }
        });
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        stream_res.map_err(|e| anyhow!("brain stream_turn failed: {e}"))?;

        let decoded_res = match decode_err {
            Some(e) => Err(e),
            None => decoder.finish().map_err(|e| e.to_string()),
        };

        let (validation, decoded_json, full_spoken) = match decoded_res {
            Ok(dec) => {
                let spoken = dec.utterance().to_string();
                let follow = dec.follow_utterance().map(str::to_string);
                if let Some(ref fb) = follow {
                    let pause_ms = dec
                        .follow_beat
                        .as_ref()
                        .and_then(|v| v.get("pause_ms"))
                        .and_then(Value::as_u64)
                        .unwrap_or(800) as u32;
                    self.output_bus.emit(&OutputEvent::FollowBeatPause {
                        turn_id: exec.turn_id,
                        pause_ms,
                    });
                    self.output_bus.emit(&OutputEvent::VoiceDelta {
                        turn_id: exec.turn_id,
                        text: fb.clone(),
                        kana: None,
                        follow_beat: true,
                    });
                }
                let combined_spoken = match &follow {
                    Some(fb) if !fb.is_empty() => format!("{spoken} {fb}"),
                    _ => spoken.clone(),
                };
                let body_val = dec.thought.get("body").cloned();
                let val = json!({
                    "inner_thought": dec.thought.get("inner_thought").cloned().unwrap_or(Value::Null),
                    "interpretation": dec.thought.get("interpretation").cloned().unwrap_or(Value::Null),
                    "voice": spoken,
                    "voice_kana": dec.voice_kana,
                    "follow_beat": follow,
                    "body": body_val,
                });
                (
                    SimValidationOutcome {
                        valid: true,
                        error: None,
                    },
                    Some(val),
                    combined_spoken,
                )
            }
            Err(err) => (
                SimValidationOutcome {
                    valid: false,
                    error: Some(err),
                },
                None,
                String::new(),
            ),
        };

        self.output_bus.emit(&OutputEvent::TurnStreamEnded {
            turn_id: exec.turn_id,
            full_text: full_spoken.clone(),
            voiced: exec.is_voice && !full_spoken.is_empty(),
            subtitle_pending: false,
        });

        for (slot_id, rev) in &emitted_revisions {
            self.last_sense_revisions.insert(*slot_id, *rev);
            self.epoch.record_emitted_sense_rev(*slot_id, *rev);
        }
        if !exec.user_text.is_empty() {
            let _ = self.mind.db.add_event(
                "user",
                &exec.user_text,
                "user",
                Some(exec.now),
                serde_json::Map::new(),
            );
        }
        let self_event_id = self
            .mind
            .db
            .add_event(
                "self",
                &full_spoken,
                &self.mind.character.name,
                Some(exec.now),
                serde_json::Map::new(),
            )
            .ok();
        let approx_turn_toks = approx_token_count(&current_user_content)
            + approx_token_count(&raw_output);
        self.epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: self_event_id,
            ts: exec.now,
            user_msg_content: current_user_content,
            assistant_raw_json: raw_output.clone(),
            memory_ids: emitted_memory_ids,
            approx_tokens: approx_turn_toks,
            is_topic_boundary: false,
            is_epoch_head,
        }));
        self.last_turn_full_spoken = Some((exec.turn_id, full_spoken));
        self.last_turn_beat_mode = exec.beat_mode;

        self.record_router_stats(&task_id, exec.router_stats_group.as_ref());

        let out_tokens = brain
            .last_turn_decode_tokens()
            .or_else(|| {
                self.brain_kernel
                    .as_ref()
                    .and_then(|k| k.count_text_tokens(&raw_output))
            })
            .unwrap_or_else(|| approx_token_count(&raw_output));
        let decode_ms = (total_ms - ttft_ms.unwrap_or(0.0)).max(0.001);
        let tok_s = if out_tokens > 0 {
            (out_tokens as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(SimResponse {
            step_id: exec.step_id,
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: Some(assembled_snap),
            brain: Some(SimBrainOutcome {
                skipped_render_only: false,
                task_id,
                beat_mode: beat_label,
                raw_output,
                decoded: decoded_json,
                validation,
                subtitle: None,
                timing_ms: SimTimingMs {
                    prefill: ttft_ms.unwrap_or(0.0),
                    ttft: ttft_ms.unwrap_or(0.0),
                    decode: decode_ms,
                    tokens: out_tokens,
                    tok_s,
                },
            }),
            state: Some(self.build_state_snapshot(Some(json!({
                "turn_id": exec.turn_id,
                "epoch_id": self.epoch.epoch_id,
                "epoch_turns": self.epoch.turns.len(),
            })))),
        })
    }

    fn handle_barge_in(
        &mut self,
        step_id: &str,
        turn_id: Option<i64>,
        heard_chars: usize,
        verified_master: bool,
    ) -> Result<SimResponse> {
        let now = self.clock.now();
        let (target_tid, full_spoken) = match &self.last_turn_full_spoken {
            Some((tid, full)) => (turn_id.unwrap_or(*tid), full.clone()),
            None => (turn_id.unwrap_or(0), String::new()),
        };

        if !verified_master {
            return Ok(SimResponse {
                step_id: step_id.to_string(),
                ok: true,
                error: None,
                prompt_locales_hash: self.locales_hash(),
                assembled: None,
                brain: None,
                state: Some(self.build_state_snapshot(Some(json!({
                    "ignored": true,
                    "reason": "unverified_speaker",
                    "turn_id": target_tid,
                })))),
            });
        }

        let heard_prefix: String = full_spoken.chars().take(heard_chars).collect();
        let unspoken_tail: String = full_spoken.chars().skip(heard_chars).collect();

        if let Some(ref brain) = self.brain_client {
            brain.commit_delivered_text(&full_spoken, &heard_prefix);
        }
        self.output_bus.abort_turn(target_tid, "barge_in");
        if !unspoken_tail.trim().is_empty() {
            self.world
                .record_interrupted_unsaid(unspoken_tail.trim(), now);
        }

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "turn_id": target_tid,
                "heard_prefix": heard_prefix,
                "unspoken_tail": unspoken_tail,
            })))),
        })
    }

    fn handle_aux_call(
        &mut self,
        step_id: &str,
        aux_kind: &str,
        payload: &Value,
        router_stats_group: Option<&RouterStatsGroupSpec>,
    ) -> Result<SimResponse> {
        let kind_lower = aux_kind.trim().to_ascii_lowercase();
        let locale_ctx = wife_i18n::global();
        let her = locale_ctx.for_lang(Lang::Ja);
        let her_name = self.mind.character.name.as_str();
        let his_addr = self.mind.character.address.as_str();
        let make_aux_req = |task: &str, messages: Vec<(String, String)>, schema: Value| {
            let mut sampling = SamplingParams::for_task(task);
            sampling.seed = Some(self.options.seed);
            AuxRequest {
                messages,
                schema: Some(schema),
                max_tokens: production_max_tokens(task),
                think: false,
                think_budget: None,
                sampling,
                adapter: task.to_string(),
                control_vectors: Vec::new(),
                task_id: task.to_string(),
                images: Vec::new(),
            }
        };

        let mut req = match kind_lower.as_str() {
            "subtitle" => {
                let voice_text = payload
                    .get("voice_text")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let recent_ctx: Vec<String> = payload
                    .get("recent_ctx")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let mut r = ContinuousMind::build_subtitle_request_with_locale(&SubtitleRequestInput {
                    locale_ctx,
                    her_lang: Lang::Ja,
                    his_lang: self.options.his_lang,
                    role_name: her_name,
                    role_address: his_addr,
                    recent_ctx: &recent_ctx,
                    voice_text,
                });
                r.sampling = SamplingParams::for_task("subtitle");
                r.sampling.seed = Some(self.options.seed);
                r.max_tokens = production_max_tokens("subtitle");
                r
            }
            "listen" => {
                let intimate_active = payload
                    .get("intimate_active")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let prompt = if let Some(p) = payload.get("prompt").and_then(Value::as_str) {
                    p.to_string()
                } else if let Some(scene) = payload.get("scene") {
                    let reply = payload.get("reply").and_then(Value::as_str).unwrap_or("");
                    listening::render(scene, reply)
                } else {
                    let utt = payload
                        .get("his_utterance")
                        .or_else(|| payload.get("user"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    listening::render(&json!({ "his_utterance": utt }), "")
                };
                make_aux_req(
                    "listen",
                    listening::feedback_messages_with_locale(
                        locale_ctx,
                        self.options.his_lang,
                        prompt,
                        intimate_active,
                    ),
                    listening::schema(),
                )
            }
            "act" => {
                let descriptors: Vec<ToolDescriptor> = payload
                    .get("tools")
                    .and_then(Value::as_array)
                    .map(|tools| {
                        tools
                            .iter()
                            .filter_map(|t| {
                                t.get("name")
                                    .and_then(Value::as_str)
                                    .and_then(ToolRegistry::builtin_descriptor)
                                    .or_else(|| ToolDescriptor::from_declared_json(t))
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| {
                        ToolRegistry::builtin_descriptor("calculate")
                            .into_iter()
                            .collect()
                    });
                let tools = acting::tool_specs_from_descriptors(&her, &descriptors);
                let catalog = acting::format_tool_catalog_typed(&her, &tools);
                let sys = acting::who_she_is_for_profile(
                    &acting::system_prompt(&her, &catalog),
                    &self.mind.character.profile,
                    &her,
                );
                let user_prompt = if let Some(prompt) = payload.get("prompt").and_then(Value::as_str)
                {
                    prompt.to_string()
                } else {
                    let strings = |key: &str| -> Vec<String> {
                        payload
                            .get(key)
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(Value::as_str)
                                    .map(str::to_string)
                                    .collect()
                            })
                            .unwrap_or_default()
                    };
                    let trigger = payload
                        .get("request")
                        .or_else(|| payload.get("trigger"))
                        .or_else(|| payload.get("user"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let rounds: Vec<ActingRoundHistory> = payload
                        .get("rounds")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| {
                                    serde_json::from_value::<ActingRoundHistory>(v.clone()).ok()
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let wishes = strings("wishes");
                    let recent_lines = strings("recent_lines");
                    acting::render_typed(&ActRenderTypedRequest {
                        name: her_name,
                        address: his_addr,
                        identity: "companion",
                        tools: &tools,
                        state: payload.get("state").unwrap_or(&Value::Null),
                        wishes: &wishes,
                        recent_lines: &recent_lines,
                        trigger,
                        rounds: &rounds,
                        notes_map: None,
                        state_label: "state",
                    })
                };
                make_aux_req(
                    "act",
                    acting::messages(sys, user_prompt),
                    acting::schema_for_descriptors(&descriptors),
                )
            }
            "calculator" => {
                let trigger = payload
                    .get("trigger")
                    .or_else(|| payload.get("expression"))
                    .or_else(|| payload.get("user"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let second = payload
                    .get("second")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let calc_descriptors: Vec<ToolDescriptor> =
                    ToolRegistry::builtin_descriptor("calculate")
                        .into_iter()
                        .collect();
                make_aux_req(
                    "calculator",
                    acting::calculator_messages_with_locale(
                        locale_ctx,
                        self.options.his_lang,
                        trigger,
                        second,
                    ),
                    acting::schema_for_descriptors(&calc_descriptors),
                )
            }
            "profile" | "profile_single_pass" => {
                let sys = reflection::profile_single_pass_prompt(&her);
                let user_prompt = payload
                    .get("prompt")
                    .or_else(|| payload.get("transcript"))
                    .or_else(|| payload.get("user"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                make_aux_req(
                    "profile",
                    vec![("system".into(), sys), ("user".into(), user_prompt)],
                    reflection::profile_ops_schema(),
                )
            }
            "reflect" => {
                let sys = reflection::system_prompt(&her);
                let body = payload
                    .get("prompt")
                    .or_else(|| payload.get("transcript"))
                    .or_else(|| payload.get("user"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let user_prompt = if body.starts_with("[now] ") || body.contains("\n[now] ") {
                    body.to_string()
                } else {
                    let anchor = format_sim_time_anchor(self.clock.now(), self.clock.fixed_offset());
                    format!("[now] {anchor}\n\n{body}")
                };
                make_aux_req(
                    "reflect",
                    vec![("system".into(), sys), ("user".into(), user_prompt)],
                    reflection::answer_schema(),
                )
            }
            "episodic_bridge" => {
                let sys = her
                    .text(wife_i18n::PromptKey::AuxEpisodicBridge)
                    .into_string();
                let user_prompt = payload
                    .get("slice_text")
                    .or_else(|| payload.get("prompt"))
                    .or_else(|| payload.get("user"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                make_aux_req(
                    "episodic_bridge",
                    vec![("system".into(), sys), ("user".into(), user_prompt)],
                    ContextEpochState::bridge_json_schema(),
                )
            }
            "raw_probe" => {
                let messages: Vec<(String, String)> = payload
                    .get("prompt_messages")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| {
                                let pair = item.as_array()?;
                                Some((
                                    pair.first()?.as_str()?.to_string(),
                                    pair.get(1)?.as_str()?.to_string(),
                                ))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let task_id = payload
                    .get("task_id")
                    .and_then(Value::as_str)
                    .unwrap_or("raw_probe");
                let mut sampling = SamplingParams::for_task(task_id);
                sampling.seed = Some(self.options.seed);
                AuxRequest {
                    messages,
                    schema: None,
                    max_tokens: payload
                        .get("max_tokens")
                        .and_then(Value::as_u64)
                        .map(|v| v as usize)
                        .unwrap_or_else(|| production_max_tokens(task_id)),
                    think: false,
                    think_budget: None,
                    sampling,
                    adapter: "base".to_string(),
                    control_vectors: Vec::new(),
                    task_id: task_id.to_string(),
                    images: Vec::new(),
                }
            }
            other => anyhow::bail!("unsupported aux_kind: {other}"),
        };

        let expected_schema = req.schema.clone();
        if !self.options.use_schema_for_aux {
            req.schema = None;
        }

        let assembled_snap = SimAssembledSnapshot {
            messages: req.messages.clone(),
            sense_block: String::new(),
            state_anchor: String::new(),
            emitted_revisions: Vec::new(),
            approx_total_tokens: req
                .messages
                .iter()
                .map(|(_, c)| approx_token_count(c))
                .sum(),
            l1_tokens: 0,
            l2_off_lines: Vec::new(),
            is_epoch_head: false,
        };

        if self.options.render_only {
            return Ok(SimResponse {
                step_id: step_id.to_string(),
                ok: true,
                error: None,
                prompt_locales_hash: self.locales_hash(),
                assembled: Some(assembled_snap),
                brain: Some(SimBrainOutcome {
                    skipped_render_only: true,
                    task_id: req.task_id,
                    beat_mode: kind_lower,
                    raw_output: String::new(),
                    decoded: None,
                    validation: SimValidationOutcome {
                        valid: true,
                        error: None,
                    },
                    subtitle: None,
                    timing_ms: SimTimingMs::default(),
                }),
                state: Some(self.build_state_snapshot(Some(json!({
                    "has_schema": expected_schema.is_some(),
                    "max_tokens": req.max_tokens,
                    "seed": req.sampling.seed,
                })))),
            });
        }

        let Some(brain) = self.brain_client.as_ref().cloned() else {
            return Err(anyhow!(
                "no BrainClient configured; pass --manifest or --render-only"
            ));
        };
        if let Some(ref k) = self.brain_kernel {
            k.reset_router_stats();
            if self.options.trace_internal.is_some() {
                let l1_toks = req
                    .messages
                    .first()
                    .map(|m| k.count_messages_tokens(std::slice::from_ref(m)))
                    .unwrap_or(0);
                let prompt_toks = k.count_messages_tokens(&req.messages);
                k.set_whitebox_span_context(WhiteboxSpanContext {
                    turn_id: self.next_turn_id.load(Ordering::Relaxed).max(0) as u64,
                    step_id: step_id.to_string(),
                    task_id: req.task_id.clone(),
                    l1_token_end: l1_toks,
                    prompt_token_end: prompt_toks.max(l1_toks),
                });
            }
        }
        let cancel = AtomicBool::new(false);
        let t0 = Instant::now();
        let raw_output = match kind_lower.as_str() {
            "subtitle" => brain
                .subtitle_call(&req, &cancel)
                .map_err(|e| anyhow!("subtitle_call failed: {e}"))?,
            "raw_probe" => brain
                .base_call(&req, &cancel)
                .map_err(|e| anyhow!("base_call failed: {e}"))?,
            _ => brain
                .adapter_call(&req, &cancel)
                .map_err(|e| anyhow!("adapter_call failed: {e}"))?,
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let parsed = protocol::task_object(&raw_output)
            .or_else(|| serde_json::from_str::<Value>(&raw_output).ok());
        let (valid_json, validation_err) = if kind_lower == "raw_probe" {
            (true, None)
        } else if let Some(ref val) = parsed {
            if let Some(ref schema) = expected_schema {
                if wife_infer::grammar::validate_against_schema(val, schema) {
                    (true, None)
                } else {
                    (
                        false,
                        Some(format!("aux_kind={kind_lower} output failed JSON schema validation")),
                    )
                }
            } else {
                (true, None)
            }
        } else {
            (false, Some("aux output is not valid JSON".into()))
        };
        let subtitle = parsed
            .as_ref()
            .and_then(|v| v.get("subtitle"))
            .and_then(Value::as_str)
            .map(str::to_string);

        self.record_router_stats(&req.task_id, router_stats_group);

        let toks = self
            .brain_kernel
            .as_ref()
            .and_then(|k| k.count_text_tokens(&raw_output))
            .unwrap_or_else(|| approx_token_count(&raw_output));
        let tok_s = if toks > 0 && elapsed_ms > 0.0 {
            (toks as f64) / (elapsed_ms / 1000.0)
        } else {
            0.0
        };

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: Some(assembled_snap),
            brain: Some(SimBrainOutcome {
                skipped_render_only: false,
                task_id: req.task_id,
                beat_mode: kind_lower,
                raw_output,
                decoded: parsed,
                validation: SimValidationOutcome {
                    valid: valid_json,
                    error: validation_err,
                },
                subtitle,
                timing_ms: SimTimingMs {
                    prefill: 0.0,
                    ttft: elapsed_ms,
                    decode: elapsed_ms,
                    tokens: toks,
                    tok_s,
                },
            }),
            state: Some(self.build_state_snapshot(None)),
        })
    }

    fn handle_contract_query(&self, step_id: &str) -> Result<SimResponse> {
        let now = self.clock.now();
        let her = wife_i18n::global().her();
        let store = self.world.snapshot_sense_slots();
        let l2_off: Vec<String> = SenseAssembler::assemble_l2_off_block(&store, &her)
            .into_iter()
            .map(|t| t.into_string())
            .collect();
        let req = SenseAssembleRequest::full_epoch_head(now, &self.last_sense_revisions);
        let block = SenseAssembler::assemble_l5_sense_block(&store, &her, &req);
        let anchor = block.render_state_anchor(&her, self.caps.body_gate());

        let slot_states: Vec<Value> = SENSE_LIST
            .iter()
            .map(|spec| {
                let slot = store.slot(spec.id);
                json!({
                    "id": format!("{:?}", spec.id),
                    "domain": format!("{:?}", spec.domain),
                    "power": format!("{:?}", slot.power),
                    "off_policy": format!("{:?}", spec.off_policy),
                    "revision": slot.revision,
                    "valid": slot.is_payload_valid(now),
                })
            })
            .collect();

        let cap_states: BTreeMap<String, bool> = CapabilityId::ALL
            .iter()
            .map(|&id| (format!("{id:?}"), self.caps.is_enabled(id)))
            .collect();

        let contract_summary = json!({
            "slot_count": SENSE_LIST.len(),
            "l2_off_lines": l2_off,
            "sense_block": block.joined_lines(),
            "state_anchor": anchor.as_str(),
            "body_gate": format!("{:?}", self.caps.body_gate()),
            "body_schema": self.caps.body_gate().body_json_schema(),
            "capabilities": cap_states,
            "slots": slot_states,
            "epoch_turns": self.epoch.turns.len(),
            "memories_count": self.mind.db.events(None, 0, 0.0, 200, None).len(),
        });

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(contract_summary))),
        })
    }

    fn handle_protocol_validate(
        &self,
        step_id: &str,
        beat_mode_raw: &str,
        raw_output: &str,
    ) -> Result<SimResponse> {
        let beat_mode = parse_beat_mode(beat_mode_raw)?;
        let contract = self.speech_contract(beat_mode);
        let (validation, decoded) = match contract.decode(raw_output) {
            Ok(dec) => (
                SimValidationOutcome {
                    valid: true,
                    error: None,
                },
                Some(json!({
                    "inner_thought": dec.thought.get("inner_thought").cloned().unwrap_or(Value::Null),
                    "interpretation": dec.thought.get("interpretation").cloned().unwrap_or(Value::Null),
                    "voice": dec.utterance(),
                    "voice_kana": dec.voice_kana,
                    "follow_beat": dec.follow_utterance(),
                    "body": dec.thought.get("body").cloned(),
                })),
            ),
            Err(err) => (
                SimValidationOutcome {
                    valid: false,
                    error: Some(err.to_string()),
                },
                None,
            ),
        };

        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: Some(SimBrainOutcome {
                skipped_render_only: true,
                task_id: "protocol_validate".to_string(),
                beat_mode: beat_mode_str(beat_mode).to_string(),
                raw_output: raw_output.to_string(),
                decoded,
                validation,
                subtitle: None,
                timing_ms: SimTimingMs::default(),
            }),
            state: Some(self.build_state_snapshot(None)),
        })
    }

    fn handle_trace_configure(&mut self, patch: TraceConfigurePatch) -> Result<SimResponse> {
        let Some(ref mut cfg) = self.options.trace_internal else {
            return Err(anyhow!(
                "trace.configure requires --trace-internal <PATH> to be enabled"
            ));
        };
        if let Some(pairs) = patch.contrast_pairs {
            cfg.contrast_pairs = pairs;
        }
        if let Some(layers) = patch.layers {
            cfg.layers = layers;
        }
        if let Some(top_k) = patch.logit_lens_top_k {
            cfg.logit_lens_top_k = top_k;
        }
        if let Some(stride) = patch.step_stride {
            cfg.step_stride = stride;
        }
        cfg.validate()?;
        let updated = cfg.clone();
        if let Some(ref k) = self.brain_kernel {
            k.set_whitebox_trace(Some(updated.clone()))
                .map_err(|e| anyhow!("failed to reconfigure whitebox trace: {e}"))?;
        }
        Ok(SimResponse {
            step_id: patch.step_id,
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "trace_output_path": updated.output_path.to_string_lossy().to_string(),
                "trace_layers": updated.layers,
                "trace_top_k": updated.logit_lens_top_k,
                "trace_step_stride": updated.step_stride,
                "trace_contrast_pairs": updated.contrast_pairs.len(),
            })))),
        })
    }

    fn handle_session_end(&mut self, step_id: &str) -> Result<SimResponse> {
        let flushed_path = self.flush_router_stats()?;
        let flushed_trace = self.flush_whitebox_trace()?;
        self.cerebellum.stop();
        Ok(SimResponse {
            step_id: step_id.to_string(),
            ok: true,
            error: None,
            prompt_locales_hash: self.locales_hash(),
            assembled: None,
            brain: None,
            state: Some(self.build_state_snapshot(Some(json!({
                "router_stats_written": flushed_path.map(|p| p.to_string_lossy().to_string()),
                "whitebox_trace_written": flushed_trace.as_ref().map(|(p, _)| p.to_string_lossy().to_string()),
                "whitebox_trace_records": flushed_trace.as_ref().map(|(_, n)| *n),
            })))),
        })
    }

    fn speech_contract(&self, beat_mode: BeatMode) -> SpeechContract {
        let gate = self.caps.body_gate();
        SpeechContract::from_beat_mode(
            beat_mode,
            SpeechContractOptions {
                mobile: false,
                allow_body: self.allow_body,
                body_limits: BodyLimits {
                    audio_intimate: gate.audio_intimate(),
                    doll_carrier: gate.doll_carrier(),
                    doll_height_restricted: gate.doll_height_restricted,
                },
            },
        )
    }

    fn rebuild_body_gate(&mut self) {
        let mut flags = [false; 19];
        for id in CapabilityId::ALL {
            flags[id as usize] = self.caps.is_enabled(id);
        }
        self.caps = CapabilitySet::new(flags, BodyCapabilityGate::from_flags(self.body_gate_flags));
    }

    fn record_router_stats(&mut self, fallback_task: &str, group: Option<&RouterStatsGroupSpec>) {
        let Some(ref k) = self.brain_kernel else {
            return;
        };
        if self.options.dump_router_stats.is_none() {
            return;
        }
        if let Some(acc) = k.take_router_stats() {
            let (key, role) = match group {
                Some(spec) => (
                    spec.resolved_group_key(fallback_task),
                    spec.resolved_role().to_string(),
                ),
                None => (fallback_task.to_string(), "positive".to_string()),
            };
            self.router_stats.add_probe_with_role(&key, &role, &acc);
        }
    }

    fn build_state_snapshot(&self, extra: Option<Value>) -> SimStateSnapshot {
        let cuda_free_mib = self.brain_kernel.as_ref().and_then(|k| {
            k.vram_telemetry()
                .ok()
                .flatten()
                .map(|t| (t.cuda_free_bytes as f64) / (1024.0 * 1024.0))
        });
        let snap = self.cerebellum.last_snapshot();
        SimStateSnapshot {
            sim_now: self.clock.now(),
            cerebellum_action: self.last_cerebellum_action.clone(),
            subconscious_tension: snap.surprise_scalar,
            privacy_guarded: self.world.third_person_present(self.clock.now()),
            output_events: self.sim_sink.take_events(),
            vram_mode: self.options.mode.as_str().to_string(),
            cuda_free_mib,
            extra,
        }
    }
}

struct TraceConfigurePatch {
    step_id: String,
    contrast_pairs: Option<Vec<ContrastTokenPair>>,
    layers: Option<Vec<usize>>,
    logit_lens_top_k: Option<usize>,
    step_stride: Option<usize>,
}

struct SessionInitParams {
    step_id: String,
    now_iso: Option<String>,
    tz_offset_secs: Option<i32>,
    character: Option<SimCharacterSpec>,
    relationship_stage: Option<u8>,
    carrier: Option<String>,
    doll_height_restricted: Option<bool>,
    capabilities: BTreeMap<String, bool>,
    user_understanding: Vec<String>,
    requirements: Vec<String>,
    lived_attitudes: Vec<String>,
    episodic_bridge: Option<String>,
    memories: Vec<String>,
}

struct UserTurnParams {
    step_id: String,
    text: String,
    input_kind: String,
    prosody: Option<String>,
    photo_rgb_path: Option<String>,
    screen_rgb_path: Option<String>,
    beat_mode: Option<String>,
    router_stats_group: Option<RouterStatsGroupSpec>,
}

struct DialogueTurnExec {
    step_id: String,
    turn_id: i64,
    user_text: String,
    beat_mode: BeatMode,
    trigger_note: Option<String>,
    is_voice: bool,
    extra_images: Vec<Arc<RgbFrame>>,
    router_stats_group: Option<RouterStatsGroupSpec>,
    now: f64,
}

fn format_sim_time_anchor(unix_secs: f64, tz: chrono::FixedOffset) -> String {
    let dt = chrono::DateTime::from_timestamp(unix_secs as i64, 0)
        .unwrap_or_else(chrono::Utc::now)
        .with_timezone(&tz);
    dt.format("%Y-%m-%d %H:%M").to_string()
}

fn date_str_at(clock: &SimClock) -> String {
    let secs = clock.now() as i64;
    chrono::DateTime::from_timestamp(secs, 0)
        .map(|dt| {
            dt.with_timezone(&clock.fixed_offset())
                .format("%Y-%m-%d")
                .to_string()
        })
        .unwrap_or_else(|| "2026-12-30".to_string())
}

fn build_sim_mind(
    dir: &Path,
    spec: Option<&SimCharacterSpec>,
    tz: chrono::FixedOffset,
) -> Result<Arc<Mind>> {
    std::fs::create_dir_all(dir)?;
    let db = Arc::new(Database::open(&dir.join("wife.db"))?);
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| false),
        Arc::new(Leanings::default),
    ));
    let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
    let default_profile: Value = json!({
        "schema_version": wife_core::character::CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "runtime_persona": {
            "character_name": "SimPartner",
            "husband_address": "you"
        }
    });

    let character = match spec {
        Some(s) => {
            let profile = if s.profile.is_object() && !s.profile.as_object().unwrap().is_empty() {
                s.profile.clone()
            } else {
                default_profile
            };
            let id = if s.id.trim().is_empty() {
                "sim_wife".to_string()
            } else {
                s.id.trim().to_string()
            };
            let name = if s.name.trim().is_empty() {
                "Wife".to_string()
            } else {
                s.name.trim().to_string()
            };
            let address = if s.address.trim().is_empty() {
                "you".to_string()
            } else {
                s.address.trim().to_string()
            };
            let initial_address = if s.initial_address.trim().is_empty() {
                address.clone()
            } else {
                s.initial_address.trim().to_string()
            };
            let intimate_address = if s.intimate_address.trim().is_empty() {
                address.clone()
            } else {
                s.intimate_address.trim().to_string()
            };
            Character {
                id,
                name,
                address,
                initial_address,
                intimate_address,
                profile,
                profile_path: dir.join("character_profile.json"),
                state_dir: dir.to_path_buf(),
                voice_dir: dir.join("voice"),
                primary_language: "ja".to_string(),
            }
        }
        None => Character {
            id: "sim_wife".into(),
            name: "Wife".into(),
            address: "you".into(),
            initial_address: "you".into(),
            intimate_address: "you".into(),
            profile: default_profile,
            profile_path: dir.join("character_profile.json"),
            state_dir: dir.to_path_buf(),
            voice_dir: dir.join("voice"),
            primary_language: "ja".into(),
        },
    };
    let policy = Arc::new(wife_mind::policy::PolicyAuthority::new(
        Default::default(),
        wife_mind::policy::CharacterPolicyOverrides::from_store(db.as_ref()),
    ));
    Ok(Arc::new(Mind {
        character,
        db,
        policy,
        memory,
        emotions,
        threads,
        tz,
    }))
}

fn default_sim_capabilities(flags: BodyGateFlags) -> CapabilitySet {
    let mut cap_flags = [false; 19];
    cap_flags[CapabilityId::ScreenVision as usize] = true;
    cap_flags[CapabilityId::ScreenText as usize] = true;
    cap_flags[CapabilityId::AmbientAudio as usize] = true;
    cap_flags[CapabilityId::SpatialCompanion as usize] = true;
    CapabilitySet::new(cap_flags, BodyCapabilityGate::from_flags(flags))
}

fn apply_carrier_mode(flags: &mut BodyGateFlags, allow_body: &mut bool, raw: &str) -> Result<()> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "daily_no_body" | "none" | "disabled" => {
            flags.doll_carrier = false;
            flags.audio_intimate = false;
            *allow_body = false;
        }
        "spatial_companion" | "binaural" | "audio" => {
            flags.doll_carrier = false;
            flags.audio_intimate = false;
            *allow_body = true;
        }
        "audio_intimate" => {
            flags.doll_carrier = false;
            flags.audio_intimate = true;
            *allow_body = true;
        }
        "doll_body" | "doll_carrier" | "doll" => {
            flags.doll_carrier = true;
            flags.audio_intimate = false;
            *allow_body = true;
        }
        other => return Err(anyhow!("unknown carrier mode: {other}")),
    }
    Ok(())
}

fn apply_capability_map(
    caps: &mut CapabilitySet,
    body_flags: &mut BodyGateFlags,
    allow_body: &mut bool,
    map: &BTreeMap<String, bool>,
) -> Result<()> {
    for (k, &enabled) in map {
        match k.trim().to_ascii_lowercase().as_str() {
            "screen_vision" => caps.set_enabled(CapabilityId::ScreenVision, enabled),
            "screen_text" => caps.set_enabled(CapabilityId::ScreenText, enabled),
            "camera" => caps.set_enabled(CapabilityId::Camera, enabled),
            "heart_rate" | "hr" => caps.set_enabled(CapabilityId::HeartRate, enabled),
            "ambient_audio" => caps.set_enabled(CapabilityId::AmbientAudio, enabled),
            "his_pc_control" | "pc_control" => {
                caps.set_enabled(CapabilityId::HisPcControl, enabled)
            }
            "spatial_companion" => caps.set_enabled(CapabilityId::SpatialCompanion, enabled),
            "health_sleep" => caps.set_enabled(CapabilityId::HealthSleep, enabled),
            "motion_head" => caps.set_enabled(CapabilityId::MotionHead, enabled),
            "device_state" => caps.set_enabled(CapabilityId::DeviceState, enabled),
            "audio_intimate" => {
                caps.set_enabled(CapabilityId::AudioIntimate, enabled);
                body_flags.audio_intimate = enabled;
                if enabled {
                    *allow_body = true;
                }
            }
            "doll_carrier" => {
                caps.set_enabled(CapabilityId::DollCarrier, enabled);
                body_flags.doll_carrier = enabled;
                if enabled {
                    *allow_body = true;
                }
            }
            "doll_carrier_height_limited" => {
                caps.set_enabled(CapabilityId::DollCarrierHeightLimited, enabled);
                body_flags.doll_height_restricted = enabled;
            }
            "body_channel" => {
                *allow_body = enabled;
            }
            "her_pc" => caps.set_enabled(CapabilityId::HerPc, enabled),
            "her_sandbox" => caps.set_enabled(CapabilityId::HerSandbox, enabled),
            "her_life_web" | "her_world" | "web_search" | "bilibili" => {
                caps.set_enabled(CapabilityId::HerLifeWeb, enabled)
            }
            "notebook_plans" => caps.set_enabled(CapabilityId::NotebookPlans, enabled),
            "phone_messages" => caps.set_enabled(CapabilityId::PhoneMessages, enabled),
            "game_addon" | "addon_actions" => caps.set_enabled(CapabilityId::GameAddon, enabled),
            other => return Err(anyhow!("unknown capability key: {other}")),
        }
    }
    Ok(())
}

fn parse_beat_mode(raw: &str) -> Result<BeatMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "single" => Ok(BeatMode::Single),
        "double" => Ok(BeatMode::Double),
        "proactive" => Ok(BeatMode::Proactive),
        "silent" => Ok(BeatMode::Silent),
        "continue" => Ok(BeatMode::Continue),
        other => Err(anyhow!("unknown beat_mode: {other}")),
    }
}

fn beat_mode_str(mode: BeatMode) -> &'static str {
    match mode {
        BeatMode::Single => "single",
        BeatMode::Double => "double",
        BeatMode::Proactive => "proactive",
        BeatMode::Silent => "silent",
        BeatMode::Continue => "continue",
    }
}

fn parse_off_reason(raw: Option<&str>) -> OffReason {
    match raw
        .unwrap_or("disabled_by_user")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "no_hardware" | "hardware_unavailable" => OffReason::HardwareUnavailable,
        "privacy_blocked" | "privacy_guard" => OffReason::PrivacyGuard,
        "turn_input_ended" | "paused" => OffReason::TurnInputEnded,
        _ => OffReason::DisabledByUser,
    }
}

fn parse_sense_slot_id(raw: &str) -> Result<SenseSlotId> {
    let quoted = format!("\"{}\"", raw.trim().to_ascii_lowercase());
    serde_json::from_str::<SenseSlotId>(&quoted)
        .with_context(|| format!("unknown SenseSlotId: {raw}"))
}

fn parse_prosody_kind(raw: &str) -> ProsodyKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "smiling" => ProsodyKind::Smiling,
        "tired" => ProsodyKind::Tired,
        "tired_sigh" => ProsodyKind::TiredSigh,
        "hurried" => ProsodyKind::Hurried,
        "choked" => ProsodyKind::Choked,
        "hurt" => ProsodyKind::Hurt,
        "happy" => ProsodyKind::Happy,
        "irritated" => ProsodyKind::Irritated,
        "low" => ProsodyKind::Low,
        _ => ProsodyKind::Calm,
    }
}

fn parse_expression_kind(raw: &str) -> ExpressionKind {
    let quoted = format!("\"{}\"", raw.trim().to_ascii_lowercase());
    serde_json::from_str::<ExpressionKind>(&quoted).unwrap_or(ExpressionKind::SilentSmile)
}

fn parse_frame_change_kind(raw: &str) -> FrameChangeKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "window" => FrameChangeKind::Window,
        "scroll" => FrameChangeKind::Scroll,
        _ => FrameChangeKind::Scene,
    }
}

fn parse_ambient_sound_kind(raw: &str) -> AmbientSoundKind {
    match raw.trim().to_ascii_lowercase().as_str() {
        "rain" => AmbientSoundKind::Rain,
        "wind" => AmbientSoundKind::Wind,
        "waves" => AmbientSoundKind::Waves,
        "water" => AmbientSoundKind::Water,
        "birds" => AmbientSoundKind::Birds,
        "insects" => AmbientSoundKind::Insects,
        "thunder" => AmbientSoundKind::Thunder,
        "fire" => AmbientSoundKind::Fire,
        "voices" => AmbientSoundKind::Voices,
        _ => AmbientSoundKind::LightMusic,
    }
}

fn parse_slot_value(slot_id: SenseSlotId, val: &Value) -> Result<SlotValue> {
    if let Ok(direct) = serde_json::from_value::<SlotValue>(val.clone()) {
        return Ok(direct);
    }
    match slot_id {
        SenseSlotId::Hr => {
            let state = val
                .get("hr")
                .or_else(|| val.get("state"))
                .and_then(Value::as_str)
                .unwrap_or("elevated");
            let hr = match state.trim().to_ascii_lowercase().as_str() {
                "calm" | "low" | "resting" => HrLevel::Calm,
                "steady" | "normal" => HrLevel::Steady,
                "spike" | "high" | "fast" => HrLevel::Spike,
                _ => HrLevel::Elevated,
            };
            Ok(SlotValue::Hr(hr))
        }
        SenseSlotId::ScreenVision => Ok(SlotValue::ScreenVision {
            description: val
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        }),
        SenseSlotId::CameraScene => Ok(SlotValue::CameraScene {
            description: val
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        }),
        SenseSlotId::AmbientSound => Ok(SlotValue::AmbientSounds(vec![parse_ambient_sound_kind(
            val.get("tag")
                .or_else(|| val.get("description"))
                .and_then(Value::as_str)
                .unwrap_or("light_music"),
        )])),
        SenseSlotId::VocalEvent => {
            let kind = match val
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("cough")
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "sigh" => VocalKind::Sigh,
                "long_sigh" => VocalKind::LongSigh,
                "chuckle" => VocalKind::Chuckle,
                "sneeze" => VocalKind::Sneeze,
                "yawn" => VocalKind::Yawn,
                _ => VocalKind::Cough,
            };
            Ok(SlotValue::VocalEvent(kind))
        }
        SenseSlotId::VoiceProsody => Ok(SlotValue::VoiceProsody(parse_prosody_kind(
            val.get("tag")
                .or_else(|| val.get("prosody"))
                .and_then(Value::as_str)
                .unwrap_or("calm"),
        ))),
        SenseSlotId::FgWindow => Ok(SlotValue::FgWindow {
            app: val
                .get("app")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            title: val
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        }),
        SenseSlotId::AddonEvents => Ok(SlotValue::AddonEvents(vec![
            wife_mind::slots::AddonEventItem {
                addon_id: "sim".to_string(),
                kind: "event".to_string(),
                text: val
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                at: 0.0,
                ttl_secs: wife_mind::slots::DEFAULT_ADDON_EVENT_TTL_SECS,
                trust: wife_mind::provenance::TrustLevel::AppFact,
            },
        ])),
        _ => Err(anyhow!(
            "unsupported shorthand value for slot {slot_id:?}: {val}"
        )),
    }
}

fn load_rgb_frame_from_path(path: &Path) -> Result<RgbFrame> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read image file {}", path.display()))?;
    let img = image::load_from_memory(&bytes)?.to_rgb8();
    RgbFrame::new(img.width(), img.height(), img.into_raw())
}

/// Helper for inspecting the L2 OFF anti-hallucination lines directly on a driver.
pub fn render_driver_l2_off(driver: &SenseSimDriver, her: &HerLocale<'_>) -> Vec<String> {
    let store = driver.world().snapshot_sense_slots();
    SenseAssembler::assemble_l2_off_block(&store, her)
        .into_iter()
        .map(|t| t.into_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct ScriptedSimBrain {
        responses: Mutex<Vec<String>>,
        delivered_commits: Mutex<Vec<(String, String)>>,
    }

    impl ScriptedSimBrain {
        fn new(responses: Vec<&str>) -> Self {
            Self {
                responses: Mutex::new(responses.into_iter().rev().map(str::to_string).collect()),
                delivered_commits: Mutex::new(Vec::new()),
            }
        }
    }

    impl BrainClient for ScriptedSimBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            let reply = self
                .responses
                .lock()
                .pop()
                .unwrap_or_else(|| r#"{"inner_thought":"ok","voice":"hello"}"#.to_string());
            on_chunk(&reply);
            Ok(())
        }

        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok(json!({"ok": true}).to_string())
        }

        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("base_probe_output".to_string())
        }

        fn subtitle_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok(json!({"subtitle": "translated"}).to_string())
        }

        fn commit_delivered_text(&self, full_generated: &str, delivered_prefix: &str) {
            self.delivered_commits
                .lock()
                .push((full_generated.to_string(), delivered_prefix.to_string()));
        }
    }

    #[test]
    fn sim_render_only_verifies_hallucination_off_vs_low_hallucination_off() {
        let opts = SimDriverOptions {
            render_only: true,
            mode: SimMode::Daily,
            ..Default::default()
        };
        let mut driver = SenseSimDriver::new(opts).unwrap();

        let init = driver.step(SimCommand::SessionInit {
            step_id: "s0".into(),
            now_iso: Some("2026-12-30T22:15:00+08:00".into()),
            tz_offset_secs: Some(28800),
            character: None,
            relationship_stage: Some(3),
            carrier: Some("daily_no_body".into()),
            doll_height_restricted: Some(false),
            capabilities: BTreeMap::from([
                ("screen_vision".into(), true),
                ("screen_text".into(), true),
                ("camera".into(), false),
                ("heart_rate".into(), false),
                ("ambient_audio".into(), true),
                ("his_pc_control".into(), false),
                ("health_sleep".into(), false),
                ("motion_head".into(), false),
            ]),
            user_understanding: vec![],
            requirements: vec![],
            lived_attitudes: vec![],
            episodic_bridge: None,
            memories: vec![],
        });
        assert!(init.ok, "session.init failed: {:?}", init.error);

        let her = wife_i18n::global().her();
        let l2_off = render_driver_l2_off(&driver, &her);
        assert_eq!(
            l2_off.len(),
            3,
            "expected exactly 3 anti-hallucination L2 OFF lines, got: {l2_off:?}"
        );

        let turn = driver.step(SimCommand::UserTurn {
            step_id: "t1".into(),
            text: "hi there".into(),
            input_kind: "voice".into(),
            prosody: Some("tired".into()),
            photo_rgb_path: None,
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        assert!(turn.ok);
        let assembled = turn.assembled.expect("assembled snapshot");
        assert!(assembled.is_epoch_head);
        assert!(assembled.l1_tokens <= 1500, "L1 must stay <= 1500 tok");
        assert_eq!(assembled.l2_off_lines.len(), 3);
        assert!(!assembled.state_anchor.is_empty());
        assert!(turn.brain.expect("brain").skipped_render_only);

        let cap_set = driver.step(SimCommand::CapabilitySet {
            step_id: "s1".into(),
            capabilities: BTreeMap::from([("camera".into(), true)]),
            slot_powers: BTreeMap::new(),
            carrier: None,
            doll_height_restricted: None,
        });
        assert!(cap_set.ok);
        let l2_after = render_driver_l2_off(&driver, &her);
        assert_eq!(l2_after.len(), 2);
    }

    #[test]
    fn sim_clock_advance_emits_spatiotemporal_trends_and_steps_cerebellum() {
        let mut driver = SenseSimDriver::new(SimDriverOptions {
            render_only: true,
            ..Default::default()
        })
        .unwrap();
        let init = driver.step(SimCommand::SessionInit {
            step_id: "s0".into(),
            now_iso: Some("2026-12-30T20:00:00+08:00".into()),
            tz_offset_secs: Some(28800),
            character: None,
            relationship_stage: Some(2),
            carrier: None,
            doll_height_restricted: None,
            capabilities: BTreeMap::from([
                ("screen_vision".into(), true),
                ("screen_text".into(), true),
                ("camera".into(), true),
                ("ambient_audio".into(), true),
            ]),
            user_understanding: vec![],
            requirements: vec![],
            lived_attitudes: vec![],
            episodic_bridge: None,
            memories: vec![],
        });
        assert!(init.ok);

        let s1 = driver.step(SimCommand::SenseEvent {
            step_id: "s1".into(),
            sense: "screen".into(),
            at: None,
            payload: json!({
                "kind": "glance",
                "app": "code.exe",
                "title": "driver.rs",
                "description": "writing Rust simulator"
            }),
        });
        assert!(s1.ok);
        let s2 = driver.step(SimCommand::SenseEvent {
            step_id: "s2".into(),
            sense: "camera".into(),
            at: None,
            payload: json!({
                "kind": "frame",
                "description": "dim desk lamp",
                "mean_luma": 0.12,
                "third_person_detected": false
            }),
        });
        assert!(s2.ok);

        let before = driver.clock().now();
        let adv = driver.step(SimCommand::ClockAdvance {
            step_id: "c1".into(),
            delta_secs: 9000.0,
            tick_cerebellum_hz: 20,
        });
        assert!(adv.ok);
        assert!((driver.clock().now() - (before + 9000.0)).abs() < 1e-6);

        let cq = driver.step(SimCommand::ContractQuery {
            step_id: "q1".into(),
        });
        assert!(cq.ok);
        let extra = cq.state.unwrap().extra.unwrap();
        assert_eq!(extra["slot_count"], json!(56));
    }

    #[test]
    fn sim_multiturn_barge_in_proactive_aux_and_ndjson_roundtrip() {
        let brain = Arc::new(ScriptedSimBrain::new(vec![
            r#"{"inner_thought":"greet him","voice":"Good evening, welcome back home."}"#,
            r#"{"interpretation":"he has been quiet","inner_thought":"check on him","voice":"Are you still awake?"}"#,
        ]));
        let mut driver = SenseSimDriver::with_brain_override(
            SimDriverOptions {
                render_only: false,
                mode: SimMode::Daily,
                ..Default::default()
            },
            Arc::clone(&brain) as Arc<dyn BrainClient>,
        )
        .unwrap();

        let ndjson_input = [
            json!({"op":"session.init","step_id":"init","now_iso":"2026-12-30T22:00:00+08:00","capabilities":{"screen_vision":true,"camera":false,"ambient_audio":true}}),
            json!({"op":"user.turn","step_id":"t1","text":"I am home","input_kind":"voice"}),
            json!({"op":"barge_in","step_id":"b1","heard_chars":12,"verified_master":true}),
            json!({"op":"proactive.tick","step_id":"p1","force_beat_mode":"proactive","trigger_note":"quiet check"}),
            json!({"op":"aux.call","step_id":"a1","aux_kind":"subtitle","payload":{"voice_text":"Good evening"}}),
            json!({"op":"protocol.validate","step_id":"v1","beat_mode":"single","raw_output":"{\"inner_thought\":\"ok\",\"voice\":\"hi\"}"}),
            json!({"op":"session.end","step_id":"end"}),
        ]
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n");

        let mut out_buf = Vec::<u8>::new();
        let processed = driver
            .run_ndjson(Cursor::new(ndjson_input.as_bytes()), &mut out_buf)
            .unwrap();
        assert_eq!(processed, 7);

        let lines: Vec<SimResponse> = String::from_utf8(out_buf)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 7);
        assert!(lines.iter().all(|r| r.ok), "all 7 steps must succeed: {lines:?}");

        let t1_events = &lines[1].state.as_ref().unwrap().output_events;
        assert!(t1_events
            .iter()
            .any(|e| matches!(e, OutputEvent::TurnStarted { .. })));
        assert!(t1_events
            .iter()
            .any(|e| matches!(e, OutputEvent::VoiceDelta { .. })));
        assert!(t1_events
            .iter()
            .any(|e| matches!(e, OutputEvent::TurnStreamEnded { .. })));

        let commits = brain.delivered_commits.lock().clone();
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].1, "Good evening");
        assert!(
            driver
                .world()
                .get_sense_value(SenseSlotId::InterruptedUnsaid, driver.clock().now() + 1.0)
                .is_some(),
            "barge_in must record InterruptedUnsaid in LiveWorld"
        );

        assert_eq!(
            lines[4].brain.as_ref().unwrap().subtitle.as_deref(),
            Some("translated")
        );
        assert!(lines[5].brain.as_ref().unwrap().validation.valid);
    }

    #[test]
    fn sim_turn_scoped_photo_auto_restores_off_and_validate_rejects_invalid() {
        let mut driver = SenseSimDriver::new(SimDriverOptions {
            render_only: true,
            mode: SimMode::Game,
            ..Default::default()
        })
        .unwrap();
        let init = driver.step(SimCommand::SessionInit {
            step_id: "init".into(),
            now_iso: Some("2026-12-30T23:00:00+08:00".into()),
            tz_offset_secs: Some(28800),
            character: None,
            relationship_stage: Some(2),
            carrier: Some("daily_no_body".into()),
            doll_height_restricted: Some(false),
            capabilities: BTreeMap::from([
                ("screen_vision".into(), true),
                ("camera".into(), false),
                ("heart_rate".into(), false),
                ("ambient_audio".into(), true),
                ("his_pc_control".into(), false),
            ]),
            user_understanding: vec![],
            requirements: vec![],
            lived_attitudes: vec![],
            episodic_bridge: None,
            memories: vec![],
        });
        assert!(init.ok);
        let her = wife_i18n::global().her();
        assert_eq!(render_driver_l2_off(&driver, &her).len(), 3);

        // 1. Nonexistent photo_rgb_path MUST fail closed and MUST NOT flip CameraScene ON!
        let missing = driver.step(SimCommand::UserTurn {
            step_id: "t_photo_missing".into(),
            text: "look at missing photo".into(),
            input_kind: "photo".into(),
            prosody: None,
            photo_rgb_path: Some("nonexistent_test_photo.png".into()),
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        assert!(!missing.ok, "missing photo_rgb_path must fail closed");
        assert_eq!(render_driver_l2_off(&driver, &her).len(), 3);

        // 2. Real PNG photo opens CameraScene via TurnScopedOn, routes vision_ja, and auto-restores Off!
        let tmp_photo = std::env::temp_dir().join(format!(
            "wife_sim_test_photo_{}_{}.png",
            std::process::id(),
            rand::random::<u32>()
        ));
        image::RgbImage::from_pixel(4, 4, image::Rgb([120, 140, 160]))
            .save(&tmp_photo)
            .expect("write temp png");
        let turn = driver.step(SimCommand::UserTurn {
            step_id: "t_photo".into(),
            text: "look at this photo".into(),
            input_kind: "photo".into(),
            prosody: None,
            photo_rgb_path: Some(tmp_photo.to_string_lossy().into_owned()),
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        let _ = std::fs::remove_file(&tmp_photo);
        assert!(turn.ok, "valid photo turn failed: {:?}", turn.error);
        assert_eq!(turn.brain.as_ref().unwrap().task_id, "vision_ja");
        // During the photo turn, CameraScene was TurnScopedOn so L2 OFF had only 2 lines (Hr + PcControlGate).
        assert_eq!(turn.assembled.as_ref().unwrap().l2_off_lines.len(), 2);
        // After turn settlement, CameraScene auto-restored to Off -> back to 3 L2 OFF lines!
        assert_eq!(render_driver_l2_off(&driver, &her).len(), 3);

        // Protocol validator must reject malformed JSON and invalid beat fields.
        let bad = driver.step(SimCommand::ProtocolValidate {
            step_id: "v_bad".into(),
            beat_mode: "single".into(),
            raw_output: "{unclosed json".into(),
        });
        assert!(bad.ok);
        assert!(!bad.brain.as_ref().unwrap().validation.valid);
        assert!(bad.brain.as_ref().unwrap().validation.error.is_some());

        // Silent proactive tick in render-only mode produces valid 5-layer prompt.
        let silent = driver.step(SimCommand::ProactiveTick {
            step_id: "p_silent".into(),
            force_beat_mode: Some("silent".into()),
            trigger_note: Some("someone nearby".into()),
            router_stats_group: None,
        });
        assert!(silent.ok);
        assert_eq!(silent.brain.as_ref().unwrap().beat_mode, "silent");
        assert_eq!(silent.state.as_ref().unwrap().vram_mode, "game");
    }

    #[test]
    fn sim_parity_all_seven_aux_tasks_stage_zero_epoch_bump_and_desktop_activity() {
        let mut driver = SenseSimDriver::new(SimDriverOptions {
            render_only: true,
            seed: 4242,
            ..Default::default()
        })
        .unwrap();

        // Stage 0 must be preserved (never clamped to 1).
        let init = driver.step(SimCommand::SessionInit {
            step_id: "init0".into(),
            now_iso: Some("2026-12-30T18:00:00+08:00".into()),
            tz_offset_secs: Some(28800),
            character: None,
            relationship_stage: Some(0),
            carrier: None,
            doll_height_restricted: None,
            capabilities: BTreeMap::from([("camera".into(), false), ("screen_vision".into(), true)]),
            user_understanding: vec![],
            requirements: vec![],
            lived_attitudes: vec![],
            episodic_bridge: None,
            memories: vec![],
        });
        assert!(init.ok);
        assert_eq!(
            init.state.as_ref().unwrap().extra.as_ref().unwrap()["relationship_stage"],
            json!(0)
        );

        // desktop_os sense.event wires active + watching_video directly into LiveWorld.
        let desk = driver.step(SimCommand::SenseEvent {
            step_id: "desk1".into(),
            sense: "desktop_os".into(),
            at: None,
            payload: json!({
                "app": "mpv.exe",
                "title": "episode 01",
                "active": true,
                "watching_video": true
            }),
        });
        assert!(desk.ok);
        assert!(driver.world().is_watching_video());

        // Turn 1 initializes epoch hashes; capability.set + Turn 2 triggers external epoch bump.
        let t1 = driver.step(SimCommand::UserTurn {
            step_id: "t1".into(),
            text: "hello".into(),
            input_kind: "text".into(),
            prosody: None,
            photo_rgb_path: None,
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        assert!(t1.ok);
        let ep1 = t1.state.as_ref().unwrap().extra.as_ref().unwrap()["epoch_id"]
            .as_u64()
            .unwrap();
        let cap = driver.step(SimCommand::CapabilitySet {
            step_id: "cap1".into(),
            capabilities: BTreeMap::from([("camera".into(), true)]),
            slot_powers: BTreeMap::new(),
            carrier: None,
            doll_height_restricted: None,
        });
        assert!(cap.ok);
        let t2 = driver.step(SimCommand::UserTurn {
            step_id: "t2".into(),
            text: "camera is on now".into(),
            input_kind: "text".into(),
            prosody: None,
            photo_rgb_path: None,
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        assert!(t2.ok);
        let ep2 = t2.state.as_ref().unwrap().extra.as_ref().unwrap()["epoch_id"]
            .as_u64()
            .unwrap();
        assert!(ep2 > ep1, "mid-session capability.set must bump ContextEpochState");

        // All 7 production Aux tasks produce real prompts + mandatory 1:1 schemas + seed.
        for (kind, payload) in [
            ("subtitle", json!({"voice_text": "ohayou"})),
            ("listen", json!({"his_utterance": "i am tired"})),
            ("act", json!({"request": "calculate 19 * 23"})),
            ("calculator", json!({"trigger": "19 * 23"})),
            ("profile", json!({"prompt": "he likes black coffee"})),
            ("reflect", json!({"transcript": "user: rough day"})),
            ("episodic_bridge", json!({"slice_text": "we talked about music"})),
        ] {
            let resp = driver.step(SimCommand::AuxCall {
                step_id: format!("aux_{kind}"),
                aux_kind: kind.into(),
                payload,
                router_stats_group: None,
            });
            assert!(resp.ok, "aux_kind={kind} failed: {:?}", resp.error);
            let asm = resp.assembled.as_ref().unwrap();
            assert!(asm.messages.len() >= 2, "aux_kind={kind} must have system+user prompt");
            let extra = resp.state.as_ref().unwrap().extra.as_ref().unwrap();
            assert_eq!(extra["has_schema"], json!(true), "aux_kind={kind} must attach mandatory schema");
            assert_eq!(extra["seed"], json!(4242), "aux_kind={kind} must apply driver seed");
        }

        // Unknown aux_kind must fail closed (zero generic stub fallback).
        let unknown = driver.step(SimCommand::AuxCall {
            step_id: "aux_bad".into(),
            aux_kind: "nonexistent_aux_task".into(),
            payload: json!({}),
            router_stats_group: None,
        });
        assert!(!unknown.ok, "unknown aux_kind must fail closed");
    }

    struct RecordingNativeKernel {
        trace_configs: Mutex<Vec<Option<wife_infer::qwen4_runner::WhiteboxTraceConfig>>>,
        span_contexts: Mutex<Vec<WhiteboxSpanContext>>,
        flush_calls: Mutex<usize>,
        writer: Mutex<Option<wife_infer::qwen4_runner::WhiteboxTraceWriter>>,
    }

    impl RecordingNativeKernel {
        fn new() -> Self {
            Self {
                trace_configs: Mutex::new(Vec::new()),
                span_contexts: Mutex::new(Vec::new()),
                flush_calls: Mutex::new(0),
                writer: Mutex::new(None),
            }
        }
    }

    impl crate::models::traits::TextCondenser for RecordingNativeKernel {
        fn condense(
            &self,
            _existing_gist: &str,
            _new_lines: &[String],
            _char_budget: usize,
            _cancel: &AtomicBool,
        ) -> Result<String> {
            Ok(String::new())
        }
    }

    impl crate::models::traits::ImageSemantic for RecordingNativeKernel {
        fn describe_rgb(&self, _frame: &Arc<RgbFrame>, _prompt: &str) -> Result<String> {
            Ok(String::new())
        }
    }

    impl BrainClient for RecordingNativeKernel {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            if let Some(ctx) = self.span_contexts.lock().last().cloned() {
                if let Some(ref mut w) = *self.writer.lock() {
                    let rec = wife_infer::qwen4_runner::WhiteboxStepRecord {
                        schema_version: wife_infer::qwen4_runner::WHITEBOX_SCHEMA_VERSION,
                        turn_id: ctx.turn_id,
                        step_id: ctx.step_id,
                        task_id: ctx.task_id,
                        decode_step: 0,
                        seq_pos: ctx.prompt_token_end,
                        sampled_token_id: 77,
                        sampled_token_text: None,
                        l1_token_end: ctx.l1_token_end,
                        prompt_token_end: ctx.prompt_token_end,
                        logit_lens: vec![],
                        moe_dla: vec![],
                        concept_projections: vec![],
                        qsa_layers: vec![],
                        gdn_layers: vec![],
                    };
                    w.write_record(&rec).map_err(|e| e.to_string())?;
                }
            }
            on_chunk(r#"{"inner_thought":"ok","voice":"hello"}"#);
            Ok(())
        }

        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok(json!({"ok": true}).to_string())
        }

        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("base_ok".to_string())
        }

        fn subtitle_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok(json!({"subtitle": "ok"}).to_string())
        }

        fn commit_delivered_text(&self, _full_generated: &str, _delivered_prefix: &str) {}

        fn last_turn_decode_tokens(&self) -> Option<usize> {
            Some(17)
        }
    }

    impl NativeKernel for RecordingNativeKernel {
        fn his_language(&self) -> Lang {
            Lang::Zh
        }

        fn set_his_language(&self, _his: Lang) -> std::result::Result<(), String> {
            Ok(())
        }

        fn reset_character_session(&self) -> std::result::Result<(), String> {
            Ok(())
        }

        fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize {
            messages.iter().map(|(_, c)| approx_token_count(c)).sum()
        }

        fn vram_telemetry(
            &self,
        ) -> std::result::Result<Option<wife_infer::qwen4_runner::RunnerVramTelemetry>, String> {
            Ok(None)
        }

        fn set_whitebox_trace(
            &self,
            cfg: Option<wife_infer::qwen4_runner::WhiteboxTraceConfig>,
        ) -> std::result::Result<(), String> {
            self.trace_configs.lock().push(cfg.clone());
            *self.writer.lock() = match cfg {
                Some(c) => Some(
                    wife_infer::qwen4_runner::WhiteboxTraceWriter::create(&c.output_path)
                        .map_err(|e| e.to_string())?,
                ),
                None => None,
            };
            Ok(())
        }

        fn set_whitebox_span_context(&self, ctx: WhiteboxSpanContext) {
            self.span_contexts.lock().push(ctx);
        }

        fn flush_whitebox_trace(&self) -> std::result::Result<usize, String> {
            *self.flush_calls.lock() += 1;
            match self.writer.lock().as_mut() {
                Some(w) => w.flush().map_err(|e| e.to_string()),
                None => Ok(0),
            }
        }
    }

    #[test]
    fn sim_whitebox_trace_disabled_takes_zero_calls_and_enabled_emits_ndjson() {
        // 1. Disabled (`trace_internal: None`) must NOT touch kernel whitebox hooks at all.
        let kernel_off = Arc::new(RecordingNativeKernel::new());
        let mut driver_off = SenseSimDriver::with_native_kernel_override(
            SimDriverOptions {
                render_only: false,
                trace_internal: None,
                ..Default::default()
            },
            Arc::clone(&kernel_off) as Arc<dyn NativeKernel>,
        )
        .unwrap();
        let t_off = driver_off.step(SimCommand::UserTurn {
            step_id: "off_t1".into(),
            text: "hello".into(),
            input_kind: "text".into(),
            prosody: None,
            photo_rgb_path: None,
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        assert!(t_off.ok);
        let cfg_err = driver_off.step(SimCommand::TraceConfigure {
            step_id: "cfg_fail".into(),
            contrast_pairs: Some(vec![]),
            layers: None,
            logit_lens_top_k: None,
            step_stride: None,
        });
        assert!(!cfg_err.ok, "trace.configure must fail closed when trace is disabled");
        let end_off = driver_off.step(SimCommand::SessionEnd {
            step_id: "off_end".into(),
        });
        assert!(end_off.ok);
        assert!(kernel_off.trace_configs.lock().is_empty());
        assert!(kernel_off.span_contexts.lock().is_empty());
        assert_eq!(*kernel_off.flush_calls.lock(), 0);

        // 2. Enabled (`trace_internal: Some(cfg)`) wires config, L1/prompt spans, reconfigure, and NDJSON flush.
        let tmp_trace = std::env::temp_dir().join(format!(
            "wife_sim_whitebox_wire_{}_{}.ndjson",
            std::process::id(),
            rand::random::<u32>()
        ));
        let trace_cfg = wife_infer::qwen4_runner::WhiteboxTraceConfig::new(&tmp_trace);
        let kernel_on = Arc::new(RecordingNativeKernel::new());
        let mut driver_on = SenseSimDriver::with_native_kernel_override(
            SimDriverOptions {
                render_only: false,
                trace_internal: Some(trace_cfg),
                ..Default::default()
            },
            Arc::clone(&kernel_on) as Arc<dyn NativeKernel>,
        )
        .unwrap();
        assert_eq!(kernel_on.trace_configs.lock().len(), 1);

        let reconf = driver_on.step(SimCommand::TraceConfigure {
            step_id: "cfg_1".into(),
            contrast_pairs: Some(vec![ContrastTokenPair {
                label: "ja_vs_refusal".into(),
                positive_token_id: 11,
                negative_token_id: 22,
            }]),
            layers: Some(vec![0, 24, 39]),
            logit_lens_top_k: Some(6),
            step_stride: Some(1),
        });
        assert!(reconf.ok, "trace.configure failed: {:?}", reconf.error);
        assert_eq!(kernel_on.trace_configs.lock().len(), 2);

        let t_on = driver_on.step(SimCommand::UserTurn {
            step_id: "on_t1".into(),
            text: "good evening".into(),
            input_kind: "voice".into(),
            prosody: None,
            photo_rgb_path: None,
            screen_rgb_path: None,
            beat_mode: Some("single".into()),
            router_stats_group: None,
        });
        assert!(t_on.ok, "traced turn failed: {:?}", t_on.error);
        let ctxs = kernel_on.span_contexts.lock().clone();
        assert_eq!(ctxs.len(), 1);
        assert_eq!(ctxs[0].step_id, "on_t1");
        assert!(ctxs[0].l1_token_end > 0);
        assert!(ctxs[0].prompt_token_end >= ctxs[0].l1_token_end);

        let end_on = driver_on.step(SimCommand::SessionEnd {
            step_id: "on_end".into(),
        });
        assert!(end_on.ok);
        let extra = end_on.state.unwrap().extra.unwrap();
        assert_eq!(extra["whitebox_trace_records"], json!(1));
        assert_eq!(*kernel_on.flush_calls.lock(), 1);

        let raw = std::fs::read_to_string(&tmp_trace).expect("read NDJSON trace");
        let _ = std::fs::remove_file(&tmp_trace);
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);
        let rec = wife_infer::qwen4_runner::telemetry::decode_whitebox_record_ndjson(lines[0])
            .expect("decode NDJSON record");
        assert_eq!(rec.step_id, "on_t1");
        assert_eq!(rec.l1_token_end, ctxs[0].l1_token_end);
        assert_eq!(rec.prompt_token_end, ctxs[0].prompt_token_end);
        // Exact real decode token count from BrainClient::last_turn_decode_tokens() is used
        // instead of approx_token_count(&raw_output).
        let brain_out = t_on.brain.expect("brain outcome");
        assert_eq!(brain_out.timing_ms.tokens, 17);
        assert!(brain_out.timing_ms.tok_s > 0.0);
    }
}
