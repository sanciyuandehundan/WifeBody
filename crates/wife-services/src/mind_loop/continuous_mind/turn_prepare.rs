//! 5-layer prompt assembly, capability derivation, control-vector computation,
//! memory/world snapshot, and conscious turn preparation (`user` and `proactive`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use chrono::{FixedOffset, TimeZone};
use serde_json::{json, Value};
use wife_i18n::{Lang, LocaleContext};
use wife_infer::w4m::{DialogueVisual, TaskId};
use wife_mind::acting::{self, ActRenderTypedRequest, ToolMode};
use wife_mind::brain::{
    default_control, AuxRequest, BrainImageRef, Mind, SamplingParams, Turn, TurnRequest, TurnRoute,
};
use wife_mind::capability::{CapabilitySet, RuntimeHardwareState, TurnInputPresence};
use wife_mind::cognition::input_assembler::{InputAssembleRequest, InputAssembler};
use wife_mind::context_epoch::ContextEpochState;
use wife_mind::core_types::spec::MindSpec;
use wife_mind::daily_slices;
use wife_mind::lived_attitudes::render_active_attitudes_for_locale;
use wife_mind::memory::{
    MemoryQueryChannels, RecallRequest, SpeculativeHotRecallRequest, SpeculativeHotRecallResult,
};
use wife_mind::policy::PreferencePolicy;
use wife_mind::protocol::Control;
use wife_mind::provenance::AddonInteraction;
use wife_mind::relationship::RelationshipState;
use wife_mind::slots::{OffReason, PostureKind, SenseSlotId, SenseSlotStore, SlotPowerState, SlotValue};
use wife_mind::snapshot::{BeatMode, CharacterCardV6View, CurrentTurnInput};

use crate::mind_loop::external_attention::AttentionSelectRequest;
use crate::models::rgb_frame::RgbFrame;
use crate::models::traits::{CapabilityHealth, ServicesSpec};
use crate::outputs::tools::tool_dispatcher::ToolInvocation;
use crate::outputs::OutputEvent;
use crate::senses::screen::ScreenMark;
use crate::senses::spatiotemporal::SenseDomain;
use crate::senses::world_state::{Activation, FrameSource, LiveWorld};

use super::speculative::SpeculativeConsumeInput;
use super::{
    format_time_anchor, local_day_key_for, local_hour_for, unix_now, ContinuousMind, InputKind,
    PrethoughtTurn, ProactiveTurnRequest, TurnOutcome, UserInputOptions,
};

pub(super) struct AssembleTurnInput<'a> {
    pub(super) turn: &'a Turn,
    pub(super) beat_mode: BeatMode,
    pub(super) trigger_note: Option<&'a str>,
    pub(super) visual: &'a VisualInput,
    pub(super) images: Vec<BrainImageRef>,
    pub(super) read_only_speculative: bool,
}

pub(super) struct AssembledTurnRequest {
    pub(super) req: TurnRequest,
    pub(super) her_lang: Lang,
    pub(super) his_lang: Lang,
    pub(super) body_limits: wife_mind::protocol::BodyLimits,
    pub(super) emitted_revisions: Vec<(SenseSlotId, u64)>,
    pub(super) emitted_memory_ids: Vec<i64>,
    pub(super) surfaced_spatiotemporal: Vec<(SenseDomain, String)>,
    pub(super) current_user_content: String,
    pub(super) approx_total_tokens: usize,
}

pub(super) struct PreparedTurn {
    pub(super) owner: Arc<Activation>,
    pub(super) mind: Arc<Mind>,
    pub(super) req: TurnRequest,
    pub(super) turn: Turn,
    pub(super) control: Control,
    pub(super) beat_mode: BeatMode,
    pub(super) her_lang: Lang,
    pub(super) his_lang: Lang,
    pub(super) body_limits: wife_mind::protocol::BodyLimits,
    pub(super) user_event_id: Option<i64>,
    pub(super) current_user_content: String,
    pub(super) emitted_revisions: Vec<(SenseSlotId, u64)>,
    pub(super) emitted_memory_ids: Vec<i64>,
    pub(super) surfaced_spatiotemporal: Vec<(SenseDomain, String)>,
    pub(super) pending_care: Option<daily_slices::PendingCareFollowup>,
    pub(super) due_thread_id: Option<i64>,
    pub(super) approx_total_tokens: usize,
    pub(super) is_proactive: bool,
    pub(super) is_addon_interaction: bool,
    pub(super) screen_drift_mark: Option<ScreenMark>,
    pub(super) prefetched_raw_stream: Option<String>,
}

pub(super) enum PrepareUserResult {
    Replayed(TurnOutcome),
    Ready(PreparedTurn),
}

pub(super) struct PrepareUserTurnRequest<'a> {
    pub(super) owner: &'a Arc<Activation>,
    pub(super) text: &'a str,
    pub(super) opts: UserInputOptions,
    pub(super) content_id: Option<&'a str>,
    pub(super) addon_interaction: Option<&'a AddonInteraction>,
    pub(super) prethought: Option<PrethoughtTurn>,
    pub(super) now: f64,
}

/// Typed request bundle for `ContinuousMind::run_sync_query_round` (<= 5 params).
pub struct SyncQueryRequest<'a> {
    pub mind: &'a Mind,
    pub user_text: &'a str,
    pub turn_id: i64,
    pub allow_his_pc_control: bool,
    pub cancel: &'a AtomicBool,
    pub now: f64,
}

pub(super) struct TurnSnapshot {
    pub(super) mind: Arc<Mind>,
    pub(super) owner_epoch: u64,
    pub(super) epoch: ContextEpochState,
    pub(super) last_sense_revisions: HashMap<SenseSlotId, u64>,
    pub(super) base_epoch_mutation_seq: u64,
    pub(super) route: TurnRoute,
}

#[derive(Default)]
pub(super) struct VisualInput {
    pub(super) photos: Vec<Arc<RgbFrame>>,
    pub(super) camera: bool,
    pub(super) screen: bool,
    pub(super) requested: bool,
    pub(super) seen: Vec<String>,
}

impl VisualInput {
    fn images(&self, world: &LiveWorld, now: f64) -> Vec<BrainImageRef> {
        let mut frames = self.photos.clone();
        if frames.is_empty() {
            for (enabled, source) in [
                (self.camera, FrameSource::Camera),
                (self.screen, FrameSource::Screen),
            ] {
                if enabled {
                    if let Some(frame) = world.live_frame(source, now) {
                        frames.push(frame);
                    }
                }
            }
        }
        frames
            .iter()
            .map(|f| BrainImageRef::from_rgb(f.width, f.height, f.rgb.clone()))
            .collect()
    }

    fn route(&self, language: Lang, images: &[BrainImageRef]) -> String {
        TaskId::dialogue(
            language.code(),
            DialogueVisual {
                requested: self.requested || !self.photos.is_empty(),
                seen: !images.is_empty(),
            },
        )
        .0
    }
}

pub(super) struct SpeechBackground {
    pub(super) card: CharacterCardV6View,
    pub(super) stage: u8,
    pub(super) user_understanding: Vec<String>,
    pub(super) requirements_her_text: Vec<String>,
    pub(super) self_narrative: Vec<String>,
    pub(super) lived_attitudes: Vec<String>,
}

impl SpeechBackground {
    pub(super) fn read(
        mind: &Mind,
        policy: &PreferencePolicy,
        her: &wife_i18n::HerLocale<'_>,
    ) -> Self {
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
            .filter_map(|p| {
                let her_text = p.her_text.trim();
                (!her_text.is_empty()).then(|| her_text.to_string())
            })
            .take(16)
            .collect();
        let self_narrative = load_self_narrative(&mind.db, 8);
        let lived_attitudes = render_active_attitudes_for_locale(
            &mind.db,
            her,
            ServicesSpec::global().mind_loop.post_turn_queue_cap.min(6),
        );
        Self {
            card,
            stage,
            user_understanding,
            requirements_her_text,
            self_narrative,
            lived_attitudes,
        }
    }
}

impl ContinuousMind {
    pub(super) fn derive_capability_set(
        &self,
        mind: &Mind,
        policy: &PreferencePolicy,
        inputs: TurnInputPresence,
        now: f64,
    ) -> CapabilitySet {
        let health = self.world.health_snapshot();
        let is_active = |key: &str| matches!(health.get(key), Some(CapabilityHealth::Active));
        let camera_connected = is_active("sense.camera")
            || self.world.get_sense_value(SenseSlotId::CameraScene, now).is_some()
            || self.world.live_frame(FrameSource::Camera, now).is_some();
        let heart_rate_connected = policy.heart_rate_enabled
            && self.world.get_sense_value(SenseSlotId::Hr, now).is_some();
        let health_sleep_available = policy.health_sleep_enabled
            && (self.world.get_sense_value(SenseSlotId::SleepRest, now).is_some()
                || self.world.get_sense_value(SenseSlotId::Steps, now).is_some()
                || self.world.get_sense_value(SenseSlotId::Workout, now).is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::AudioExposureLoud, now)
                    .is_some());
        let motion_head_available = policy.motion_activity_enabled
            && (self.world.get_sense_value(SenseSlotId::Motion, now).is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::HeadPosture, now)
                    .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::HeadGesture, now)
                    .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::HeadTurn, now)
                    .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::HeadMicro, now)
                    .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::MovingAway, now)
                    .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::StairsClimbed, now)
                    .is_some());
        let device_state_available = policy.device_state_enabled
            && (self
                .world
                .get_sense_value(SenseSlotId::PhonePowerFocus, now)
                .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::Earbud, now)
                    .is_some()
                || self
                    .world
                    .get_sense_value(SenseSlotId::PhoneNight, now)
                    .is_some());
        let rel = RelationshipState::load(&mind.db);
        let stage = rel.effective_stage(policy.relationship_stage_override);
        let tz_offset = mind.tz.local_minus_utc();
        let mind_aroused = mind
            .emotions
            .values_for_stage_with_tz(stage, Some(now), tz_offset)
            .get(wife_mind::emotion_constants::FeelingId::Aroused.as_str())
            .copied()
            .unwrap_or(0.0);
        let live_aroused = f64::from(
            self.affective.snapshot()[crate::mind_loop::affective_kernel::DIM_AROUSED],
        );
        let aroused = mind_aroused.max(live_aroused);
        let intimate_phase_active = self
            .world
            .get_sense_payload(SenseSlotId::IntimatePhase, now)
            .is_some();
        let doll_carrier_connected = policy.doll_carrier;
        let audio_intimate_active = !doll_carrier_connected
            && (intimate_phase_active || aroused >= 0.35 || stage >= 2);
        let game_addon_active = self
            .world
            .get_sense_value(SenseSlotId::AddonState, now)
            .is_some()
            || self
                .world
                .get_sense_value(SenseSlotId::AddonEvents, now)
                .is_some();

        let is_lying = matches!(
            self.world.get_sense_value(SenseSlotId::HeadPosture, now),
            Some(SlotValue::HeadPosture {
                posture: PostureKind::Lying,
                ..
            })
        );
        let doll_height_restricted = wife_mind::capability::is_doll_height_restricted(
            doll_carrier_connected,
            self.user_height_cm() as f32,
            self.doll_height_cm() as f32,
            is_lying,
        );

        let hw = RuntimeHardwareState {
            camera_connected,
            heart_rate_connected,
            health_sleep_available,
            motion_head_available,
            device_state_available,
            audio_intimate_active,
            doll_carrier_connected,
            doll_height_restricted,
            game_addon_active,
        };
        let mut caps = CapabilitySet::from_policy(policy, &hw).with_turn_inputs(inputs);
        if matches!(
            health.get("sense.screen"),
            Some(CapabilityHealth::Unavailable(_))
        ) {
            caps.set_enabled(wife_mind::capability::CapabilityId::ScreenVision, false);
        }
        if matches!(
            health.get("engine.ocr"),
            Some(CapabilityHealth::Unavailable(_))
        ) {
            caps.set_enabled(wife_mind::capability::CapabilityId::ScreenText, false);
        }
        if matches!(
            health.get("sense.ambient"),
            Some(CapabilityHealth::Unavailable(_))
        ) {
            caps.set_enabled(wife_mind::capability::CapabilityId::AmbientAudio, false);
        }
        caps
    }

    /// Runs a grounded synchronous `SyncQuery` tool round (`calculate`, `weather`, `look_up`,
    /// `pc_list_windows`) before assembling the live reply, writing results directly into
    /// `SenseSlotId::Calculation` or `SenseSlotId::HerActivity` so her live reply contains the
    /// actual answer (NEVER discarded!).
    pub fn run_sync_query_round(&self, req: &SyncQueryRequest<'_>) -> Option<(String, String)> {
        let SyncQueryRequest {
            mind,
            user_text,
            turn_id,
            allow_his_pc_control,
            cancel,
            now,
        } = *req;
        if cancel.load(Ordering::Acquire) {
            return None;
        }
        let eff = self.policy.snapshot();
        let mut descriptors = self
            .tool_registry
            .active_descriptors(&eff, Some(ToolMode::SyncQuery));
        if !allow_his_pc_control {
            descriptors.retain(|d| !d.requires_his_pc_control());
        }
        if descriptors.is_empty() {
            return None;
        }
        let locale_ctx = LocaleContext::new(self.his_lang());
        let her = locale_ctx.her();
        let tool_specs = acting::tool_specs_from_descriptors(&her, &descriptors);
        let catalog = acting::format_tool_catalog_typed(&her, &tool_specs);
        let sys_base = acting::system_prompt(&her, &catalog);
        let sys_prompt = acting::who_she_is_with_locale(&sys_base, &mind.character, &her);
        let schema = acting::schema_for_descriptors(&descriptors);
        let rendered = acting::render_typed(&ActRenderTypedRequest {
            name: &mind.character.name,
            address: &mind.character.address,
            identity: &mind.character.id,
            tools: &tool_specs,
            state: &json!({ "at": now, "mode": "sync_query" }),
            wishes: &[],
            recent_lines: &[],
            trigger: user_text,
            rounds: &[],
            notes_map: None,
            state_label: "live",
        });
        let act_req = AuxRequest {
            messages: acting::messages(sys_prompt, rendered),
            schema: Some(schema),
            max_tokens: wife_mind::brain::production_max_tokens("act"),
            think: false,
            think_budget: None,
            sampling: SamplingParams::for_task("act"),
            adapter: "act".into(),
            control_vectors: Vec::new(),
            task_id: "act".into(),
            images: Vec::new(),
        };
        let raw = self.brain.adapter_call(&act_req, cancel).ok()?;
        if cancel.load(Ordering::Acquire) {
            return None;
        }
        let plan = acting::parse_plan_typed(&raw, &descriptors)?;
        if plan.calls.is_empty() {
            return None;
        }
        let mut last_grounded: Option<(String, String)> = None;
        for call in plan.calls {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            if !allow_his_pc_control
                && wife_mind::acting::ToolDescriptor::name_requires_his_pc_control(&call.action)
            {
                tracing::warn!(
                    turn_id,
                    tool = call.action.as_str(),
                    "blocked his_pc_control SyncQuery tool for AddonInteraction"
                );
                continue;
            }
            let Ok(out) = self.tool_registry.execute(&ToolInvocation {
                tool_name: call.action,
                args: Value::Object(call.args),
                turn_id,
                policy: eff.preferences.clone(),
            }) else {
                continue;
            };
            let _ = self.output_bus.emit(&OutputEvent::ToolExecuted {
                turn_id,
                tool_name: out.tool_name.clone(),
                ok: out.ok,
                summary: out.summary.clone(),
            });
            if out.ok && !out.summary.trim().is_empty() {
                let tag = if out.tool_name == "calculate" {
                    "calculated"
                } else {
                    "searched"
                };
                if out.tool_name == "calculate" {
                    self.world.record_calculation(out.summary.clone(), now);
                } else {
                    self.world
                        .record_her_activity(format!("{tag}: {}", out.summary), now);
                }
                last_grounded = Some((tag.to_string(), out.summary));
            }
        }
        last_grounded
    }

    pub(super) fn assemble_turn_request(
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
        let eff_policy = self.policy.snapshot();
        let policy = &eff_policy.preferences;
        let tz_offset = mind.tz.local_minus_utc();
        let her_lang = Lang::Ja;
        let his_lang = self.his_lang();
        let locale_ctx = LocaleContext::new(his_lang);
        let her = locale_ctx.her();

        let is_mobile = turn.route().is_mobile();
        let inputs = TurnInputPresence {
            photo_now: turn.kind == "user"
                && (!visual.photos.is_empty()
                    || (visual.camera
                        && self.world.live_frame(FrameSource::Camera, now).is_some())),
            screen_now: !is_mobile && self.world.live_frame(FrameSource::Screen, now).is_some(),
        };
        let persistent_caps = self.derive_capability_set(
            &mind,
            policy,
            TurnInputPresence::default(),
            now,
        );
        let caps = persistent_caps.with_turn_inputs(inputs);
        self.world.sync_active_spatiotemporal_trends(now);
        let time_anchor = format_time_anchor(now, mind.tz);
        let mut slots = if read_only_speculative {
            let mut s = self.world.snapshot_sense_slots();
            if !self.world.has_applied_capabilities() {
                s.apply_capabilities(&persistent_caps);
            }
            if inputs.photo_now {
                s.set_turn_scoped_on(SenseSlotId::CameraScene, 0);
            }
            if inputs.screen_now {
                s.set_turn_scoped_on(SenseSlotId::ScreenVision, 0);
            }
            if !time_anchor.is_empty() {
                s.set_payload(
                    SenseSlotId::TimeAnchor,
                    wife_mind::slots::SensePayload::Value(SlotValue::TimeAnchor {
                        anchor: time_anchor.clone(),
                    }),
                    now,
                );
            }
            s
        } else {
            // Sync persistent hardware/policy connectivity directly onto `self.world` BEFORE
            // snapshotting so unchanged OFF anti-hallucination slots keep stable `power_revision`.
            self.world.apply_capabilities(&persistent_caps);
            if !time_anchor.is_empty() {
                self.world.record_time_anchor(time_anchor.clone(), now);
            }
            let turn_scope_id = turn.id.max(1) as u64;
            let opened_turn_scope = inputs.photo_now || inputs.screen_now;
            if inputs.photo_now {
                self.world
                    .set_turn_scoped_on(SenseSlotId::CameraScene, turn_scope_id);
            }
            if inputs.screen_now {
                self.world
                    .set_turn_scoped_on(SenseSlotId::ScreenVision, turn_scope_id);
            }
            let s = self.world.snapshot_sense_slots();
            if opened_turn_scope {
                let _ = self.world.end_turn_scoped(turn_scope_id);
            }
            s
        };
        if is_mobile {
            isolate_mobile_sense_slots(&mut slots);
        }
        let SpeechBackground {
            card,
            stage,
            user_understanding,
            requirements_her_text,
            self_narrative,
            lived_attitudes,
        } = SpeechBackground::read(&mind, policy, &her);

        // Full WifeMemory v2 structured recall (with timestamps, felt_note, and live ambient cues!).
        let recent_ctx: Vec<String> = snap
            .epoch
            .turns
            .iter()
            .rev()
            .take(4)
            .map(|t| t.user_msg_content.clone())
            .collect();
        let recent_refs: Vec<&str> = recent_ctx.iter().map(String::as_str).collect();
        let ambient_cues = collect_ambient_cues(&slots, now, is_mobile);
        let ambient_refs: Vec<&str> = ambient_cues.iter().map(String::as_str).collect();
        let query_primary = if !turn.text.trim().is_empty() {
            turn.text.as_str()
        } else {
            trigger_note.unwrap_or("")
        };
        // Stage-1 96ms speculative prefill uses sub-ms strictly read-only hot recall
        // (zero DB write locks, zero side effects, character-epoch & DB-revision gated).
        let (mut recalled_memories, transient_events) = if read_only_speculative {
            let recall_cap = MindSpec::global().recall.max_recall_items;
            let hot = mind
                .memory
                .speculative_hot_recall(&SpeculativeHotRecallRequest {
                    character_epoch: snap.owner_epoch,
                    query_text: query_primary,
                    ambient_cues: &ambient_refs,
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
                recall_full_context(RecallContextInput {
                    mind: &mind,
                    query_primary,
                    recent_refs: &recent_refs,
                    ambient_refs: &ambient_refs,
                    now,
                    tz_offset,
                })
            }
        } else {
            recall_full_context(RecallContextInput {
                mind: &mind,
                query_primary,
                recent_refs: &recent_refs,
                ambient_refs: &ambient_refs,
                now,
                tz_offset,
            })
        };
        for line in transient_events {
            if !line.trim().is_empty() {
                recalled_memories.push((0, line));
            }
        }

        // Write structured turn-local context into their canonical SenseSlotIds (ZERO ad-hoc injection).
        let seen_joined: String = visual
            .seen
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("; ");
        if !seen_joined.is_empty() {
            slots.set_payload(
                SenseSlotId::VisualObservation,
                wife_mind::slots::SensePayload::Value(SlotValue::VisualObservation {
                    description: seen_joined,
                }),
                now,
            );
        }
        if let Some(note) = trigger_note.map(str::trim).filter(|s| !s.is_empty()) {
            let has_trigger = slots
                .slot(SenseSlotId::ProactiveTrigger)
                .is_payload_valid(now);
            let has_due = slots.slot(SenseSlotId::DueThread).is_payload_valid(now);
            if !has_trigger && !has_due {
                slots.set_payload(
                    SenseSlotId::ProactiveTrigger,
                    wife_mind::slots::SensePayload::Value(SlotValue::ProactiveTrigger {
                        reason: note.to_string(),
                    }),
                    now,
                );
            }
        }

        // Check if session/capability/L3/day changed and needs an epoch bump before assembling.
        let day_key = local_day_key_for(now, mind.tz);
        if !read_only_speculative && !turn.route().session.is_empty() {
            let n_ctx = self.brain.slot_context().unwrap_or(131_072);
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
                policy: Some(policy),
                local_hour,
                db: Some(&mind.db),
                now,
            })
        };
        let mut attention = select_attention(&snap.epoch);
        let focus_slots = attention.focused_sense_slot_ids();

        let assembled = InputAssembler::assemble(&InputAssembleRequest {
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
                beat_mode,
                now,
            },
            last_sense_revisions: &snap.last_sense_revisions,
            foreground_allowlist: Some(&focus_slots),
        });

        let final_assembled = if snap
            .epoch
            .check_external_bump(
                assembled.capabilities_hash(),
                assembled.l3_hash(),
                &day_key,
            )
            .is_some()
        {
            snap.last_sense_revisions.clear();
            if !read_only_speculative {
                self.epoch_counter
                    .store(snap.epoch.epoch_id.max(1), Ordering::Release);
            }
            // Re-evaluate external attention against the bumped epoch (`needs_full_snapshot = true`).
            attention = select_attention(&snap.epoch);
            let bumped_focus = attention.focused_sense_slot_ids();
            InputAssembler::assemble(&InputAssembleRequest {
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
                    beat_mode,
                    now,
                },
                last_sense_revisions: &snap.last_sense_revisions,
                foreground_allowlist: Some(&bumped_focus),
            })
        } else {
            assembled
        };
        let surfaced_spatiotemporal = attention.surfaced_spatiotemporal_keys();

        let emitted_revisions = final_assembled.emitted_revisions().to_vec();
        let emitted_memory_ids = final_assembled.emitted_memory_ids().to_vec();
        let current_user_content = final_assembled.current_user_content().to_string();
        let approx_total_tokens = final_assembled.approx_total_tokens();

        let epoch_id = snap.epoch.epoch_id.max(1);
        if !read_only_speculative {
            self.epoch_counter.store(epoch_id, Ordering::Release);
            // Single steering writer: commit live baseline + love_substrate + clamps + L1-capped
            // scaling directly to GPU EmotionStateLink via AffectiveKernel before decode starts.
            self.affective
                .sync_from_mind(&mind, policy.relationship_stage_override, now);
        }
        let control_vectors = self.affective.published_control_vectors();
        let task_id = visual.route(her_lang, &images);
        let turn_req = TurnRequest {
            input: final_assembled,
            max_tokens: wife_mind::brain::production_max_tokens(&task_id),
            think: true,
            think_budget: None,
            sampling: SamplingParams::for_task(&task_id),
            adapter: "speech".to_string(),
            control_vectors,
            task_id,
            images,
            epoch_checkpoint_id: Some(epoch_id),
            assistant_prefill: None,
        };

        let gate = caps.body_gate();
        let body_limits = wife_mind::protocol::BodyLimits {
            doll_carrier: gate.doll_carrier(),
            audio_intimate: gate.audio_intimate(),
            doll_height_restricted: gate.doll_height_restricted,
        };
        AssembledTurnRequest {
            req: turn_req,
            her_lang,
            his_lang,
            body_limits,
            emitted_revisions,
            emitted_memory_ids,
            surfaced_spatiotemporal,
            current_user_content,
            approx_total_tokens,
        }
    }

    pub(super) fn take_turn_snapshot(&self, owner: &Arc<Activation>) -> Result<TurnSnapshot> {
        let st = self.state.lock();
        owner.check()?;
        if !Arc::ptr_eq(&st.owner, owner) {
            bail!("stale character activation");
        }
        Ok(TurnSnapshot {
            mind: Arc::clone(&st.mind),
            owner_epoch: st.owner.character_activation_epoch,
            epoch: st.epoch.clone(),
            last_sense_revisions: st.last_sense_revisions.clone(),
            base_epoch_mutation_seq: st.epoch_mutation_seq,
            route: st.route.clone(),
        })
    }

    pub(super) fn prepare_user_turn(
        &self,
        req: PrepareUserTurnRequest<'_>,
    ) -> Result<PrepareUserResult> {
        let PrepareUserTurnRequest {
            owner,
            text,
            opts,
            content_id,
            addon_interaction,
            mut prethought,
            now,
        } = req;
        let is_addon_interaction = addon_interaction.is_some();
        // Take an initial snapshot to identify active mind and record the deduplicated user event once.
        let initial_snap = self.take_turn_snapshot(owner)?;
        let mind = Arc::clone(&initial_snap.mind);

        self.world
            .record_input_mode(opts.input_kind.to_slot_kind(), now);

        let mut turn = Turn::new("user", text);
        crate::models::timing::mark(turn.id, "input", opts.input_kind.as_str());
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

        // Record lossless turn event into SQLite event ledger (strict dedup by msg_id + content_id).
        // Addon interactions MUST strictly use `record_addon_interaction_once` (`kind = 'addon_turn'`,
        // `speaker = addon_id`, NEVER `add_message_once` / `kind = 'user'`).
        let mut meta = serde_json::Map::new();
        meta.insert("channel".into(), json!(opts.route.channel));
        if !opts.route.session.is_empty() {
            meta.insert("session".into(), json!(opts.route.session));
        }
        meta.insert("input_type".into(), json!(opts.input_kind.as_str()));
        if is_addon_interaction {
            meta.insert("addon_interaction".into(), json!(true));
        }
        if let Some(cid) = content_id {
            meta.insert("content_id".into(), json!(cid));
        }
        let msg_id = opts.msg_id.as_deref().unwrap_or("");
        let (event_id, created) = {
            let _commit = owner.commit()?;
            let (eid, created) = if let Some(interaction) = addon_interaction {
                mind.db
                    .record_addon_interaction_once(msg_id, interaction, now, meta)?
            } else {
                mind.db.add_message_once(msg_id, text, now, meta)?
            };
            if !created {
                if let Some(stored) = mind.db.message_reply(eid)? {
                    if let Ok(replayed) = serde_json::from_str::<TurnOutcome>(&stored) {
                        return Ok(PrepareUserResult::Replayed(replayed));
                    }
                }
            }
            (Some(eid), created)
        };
        turn.event_id = event_id;

        if created && !is_addon_interaction {
            if let Some(eid) = event_id {
                let _commit = owner.commit()?;
                let tz = mind.tz.local_minus_utc();
                daily_slices::record_user(&mind.db, Some(&mind.memory), eid, "", tz);
                self.record_user_turn_companion_state(&mind, text, Some(eid), now);
            }
        }

        // Single 0-VRAM `SensoryIntuition` forward pass per user turn:
        // (1) previews immediate vector feeling onto `Emotions` + `AffectiveKernel` (`apply_input_feeling`),
        // (2) routes structured bedtime/sleep cues into `SleepCompanionLoop` / `BedtimeStateMachine`,
        // (3) gates synchronous `SyncQuery` tool grounding (`Immediate::Calculate` or `sync_query`).
        let input_reading = if !text.trim().is_empty() && !turn.cancel.load(Ordering::Acquire) {
            let eid = event_id.unwrap_or(0);
            let reading = self
                .subconscious
                .absorb_user_input(text, Some(&mind.emotions), eid, now);
            if !is_addon_interaction {
                self.on_user_sleep_intent(text, reading.action, now);
            }
            reading
        } else {
            Default::default()
        };
        let should_run_sync_query =
            !text.trim().is_empty() && !turn.cancel.load(Ordering::Acquire) && input_reading.needs_sync_query();
        let sync_query_populated = if should_run_sync_query {
            self.run_sync_query_round(&SyncQueryRequest {
                mind: &mind,
                user_text: text,
                turn_id: turn.id,
                allow_his_pc_control: !is_addon_interaction,
                cancel: &turn.cancel,
                now,
            })
            .is_some()
        } else {
            false
        };

        let beat_mode = match opts.double_beat {
            Some(true) => BeatMode::Double,
            Some(false) => BeatMode::Single,
            None if opts.input_kind == InputKind::Voice => BeatMode::Double,
            None => BeatMode::Single,
        };
        let is_mobile = opts.route.is_mobile();
        let visual = VisualInput {
            photos: opts.extra_images,
            camera: opts.attach_camera,
            screen: opts.attach_screen && !is_mobile,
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
                self.world.clear_sense_slot(SenseSlotId::InterruptedUnsaid);
            }
        }

        // Zero-wait speculative prefill reuse when voice input matches an in-flight/ready
        // Stage-1 speculative handle with matching `(owner, text, beat_mode, route, epoch_mutation_seq)`.
        let can_reuse_speculative = prethought.is_none()
            && opts.input_kind == InputKind::Voice
            && images.is_empty()
            && visual.seen.is_empty()
            && !visual.requested
            && !sync_query_populated;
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
        let mut prefetched_raw_stream: Option<String> = None;
        let assembled = loop {
            let candidate = if let Some(pre) = prethought.take() {
                snap.epoch = pre.epoch_after;
                let epoch_id = snap.epoch.epoch_id.max(1);
                self.epoch_counter.store(epoch_id, Ordering::Release);
                let eff = self.policy.snapshot();
                self.affective
                    .sync_from_mind(&mind, eff.preferences.relationship_stage_override, now);
                let mut assembled = pre.assembled;
                assembled.req.control_vectors = self.affective.published_control_vectors();
                prefetched_raw_stream = Some(pre.raw_stream);
                assembled
            } else if let Some(spec_payload) = pending_spec.take() {
                snap.epoch = spec_payload.epoch_after;
                let epoch_id = snap.epoch.epoch_id.max(1);
                self.epoch_counter.store(epoch_id, Ordering::Release);
                let eff = self.policy.snapshot();
                self.affective
                    .sync_from_mind(&mind, eff.preferences.relationship_stage_override, now);
                let mut assembled = spec_payload.assembled;
                assembled.req.control_vectors = self.affective.published_control_vectors();
                assembled
            } else {
                prefetched_raw_stream = None;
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
                st.last_sense_revisions = snap.last_sense_revisions;
                st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
                st.route = opts.route;
                st.active_cancel = Some(Arc::clone(&turn.cancel));
                st.active_turn_id = Some(turn.id);
                st.last_turn_at = now;
                break candidate;
            }
            // Concurrent async commit mutated st.epoch while assembling; rebase onto fresh state.
            prefetched_raw_stream = None;
            snap = TurnSnapshot {
                mind: Arc::clone(&st.mind),
                epoch: st.epoch.clone(),
                last_sense_revisions: st.last_sense_revisions.clone(),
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
            is_addon_interaction,
            screen_drift_mark: None,
            prefetched_raw_stream,
        }))
    }

    pub(super) fn prepare_proactive_turn(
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
        let is_mobile = route.is_mobile();
        let screen_triggered = !is_mobile
            && (req_in.attach_screen
                || req_in.reason.contains("screen")
                || req_in.trigger_note.contains("screen"));
        let screen_drift_mark = if screen_triggered {
            self.world.mark_screen_drift(now)
        } else {
            None
        };
        let visual = VisualInput {
            photos: Vec::new(),
            camera: req_in.attach_camera,
            screen: req_in.attach_screen && !is_mobile,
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
                st.last_sense_revisions = snap.last_sense_revisions;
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
                last_sense_revisions: st.last_sense_revisions.clone(),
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
            is_addon_interaction: false,
            screen_drift_mark,
            prefetched_raw_stream: None,
        })
    }
}

/// Masks desktop-only sensory slots on a per-turn mobile `SenseSlotStore` snapshot so phone turns
/// never see background PC screens, OCR, foreground windows, or PC audio autoplay.
fn isolate_mobile_sense_slots(slots: &mut SenseSlotStore) {
    for id in [
        SenseSlotId::ScreenVision,
        SenseSlotId::ScreenOcr,
        SenseSlotId::ScreenDelta,
        SenseSlotId::ScreenTrend,
        SenseSlotId::FgWindow,
        SenseSlotId::PcAudio,
        SenseSlotId::PcAudioTrend,
        SenseSlotId::MediaPlaying,
        SenseSlotId::PcRhythm,
    ] {
        slots.set_power(id, SlotPowerState::off(OffReason::HardwareUnavailable));
    }
}

/// Collects live ambient cues (window title, playing media, screen summary, camera/ambient context)
/// from the current turn's `SenseSlotStore`, strictly respecting mobile desktop-sense isolation.
fn collect_ambient_cues(slots: &SenseSlotStore, now: f64, is_mobile: bool) -> Vec<String> {
    let mut cues = Vec::new();
    let mut push_trimmed = |s: &str| {
        let t = s.trim();
        if !t.is_empty() && cues.len() < 8 {
            cues.push(t.chars().take(120).collect());
        }
    };
    let read_val = |id: SenseSlotId| -> Option<&SlotValue> {
        let slot = slots.slot(id);
        if !slot.is_payload_valid(now) {
            return None;
        }
        match slot.payload.as_ref()? {
            wife_mind::slots::SensePayload::Value(v) => Some(v),
            _ => None,
        }
    };

    if !is_mobile {
        if let Some(SlotValue::FgWindow { app, title }) = read_val(SenseSlotId::FgWindow) {
            let line = if title.trim().is_empty() {
                app.clone()
            } else {
                format!("{app} {title}")
            };
            push_trimmed(&line);
        }
        if let Some(SlotValue::MediaPlaying { app, title }) = read_val(SenseSlotId::MediaPlaying) {
            let line = if title.trim().is_empty() {
                app.clone()
            } else {
                format!("{app} {title}")
            };
            push_trimmed(&line);
        }
        if let Some(SlotValue::ScreenVision { description }) = read_val(SenseSlotId::ScreenVision) {
            push_trimmed(description);
        }
        if let Some(SlotValue::ScreenOcr { text }) = read_val(SenseSlotId::ScreenOcr) {
            push_trimmed(text);
        }
        if let Some(SlotValue::PcAudio { content, .. }) = read_val(SenseSlotId::PcAudio) {
            push_trimmed(content);
        }
    }
    if let Some(SlotValue::CameraScene { description }) = read_val(SenseSlotId::CameraScene) {
        push_trimmed(description);
    }
    if let Some(SlotValue::HerActivity { summary }) = read_val(SenseSlotId::HerActivity) {
        push_trimmed(summary);
    }
    if let Some(SlotValue::VisualObservation { description }) =
        read_val(SenseSlotId::VisualObservation)
    {
        push_trimmed(description);
    }
    cues
}

struct RecallContextInput<'a> {
    mind: &'a Mind,
    query_primary: &'a str,
    recent_refs: &'a [&'a str],
    ambient_refs: &'a [&'a str],
    now: f64,
    tz_offset: i32,
}

fn recall_full_context(input: RecallContextInput<'_>) -> (Vec<(i64, String)>, Vec<String>) {
    let RecallContextInput {
        mind,
        query_primary,
        recent_refs,
        ambient_refs,
        now,
        tz_offset,
    } = input;
    let recalled_raw =
        if !query_primary.trim().is_empty() || !recent_refs.is_empty() || !ambient_refs.is_empty() {
            mind.memory.recall_structured(&RecallRequest {
                channels: MemoryQueryChannels {
                    primary: query_primary,
                    recent_context: recent_refs,
                    ambient_cues: ambient_refs,
                },
                now: Some(now),
                ..Default::default()
            })
        } else {
            Vec::new()
        };
    (
        format_recalled_memories(&recalled_raw, mind.tz),
        collect_transient_events(mind, now, tz_offset),
    )
}

fn load_self_narrative(db: &wife_mind::db::Database, limit: usize) -> Vec<String> {
    db.recent_narrative_texts(limit.max(1))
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
    out
}
