//! Live streaming turn execution, body directive application, barge-in interruption,
//! `PendingDeliveryCommit` settlement, and bilingual subtitle translation.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use wife_core::output_bus::{
    OutputBus, OutputEvent, OutputRoute, ResolvedBodyDirective, TurnOutputControl,
};
use wife_i18n::{Lang, LocaleContext};
use wife_mind::brain::{AuxRequest, BrainClient, Mind, SamplingParams, Turn};
use wife_mind::context_epoch::{HistoryTurn, HistoryTurnInput};
use wife_mind::daily_slices;
use wife_mind::policy::PolicyAuthority;
use wife_mind::protocol::DecoderEvent;
use wife_mind::relationship::RelationshipState;
use wife_mind::slots::{PostureKind, SenseSlotId};
use wife_mind::snapshot::BeatMode;

use crate::mind_loop::affective_kernel::AffectiveKernel;
use crate::mind_loop::proactive_arbiter::ProactiveArbiter;
use crate::models::turn_livekit::LiveKitTurnOrt;
use crate::outputs::tools::registry::ToolRegistry;
use crate::outputs::voice::companionship_beds::ClingingBreathPlayer;
use crate::outputs::voice::spatial_presence::BodyPlanInput;
use crate::outputs::voice::voice_out::{PlaybackSettlement, TranslationCommit};
use crate::senses::cerebellum::MindPhase;
use crate::senses::mic_voice::DuplexVoiceSpec;
use crate::senses::spatiotemporal::SenseDomain;
use crate::senses::world_state::{Activation, HerBodyStateInput, LiveWorld};

use super::post_turn::{
    schedule_epoch_compaction_with, submit_post_turn_job, EpochCompactionJob, PostTurnExecutor,
    PostTurnJob, PostTurnPayload, PrecomputedListenResult,
};
use super::speculative::InterruptedThoughtContext;
use super::turn_prepare::PreparedTurn;
use super::{
    record_proactive_turn_companion_state, unix_now, ContinuousMind, MindLoopState, MindPhaseGuard,
    ProactiveCompanionCommit, TurnOutcome,
};

/// Typed input for `build_subtitle_request_with_locale` (<= 5 params; preserves exact prompt & schema).
pub struct SubtitleRequestInput<'a> {
    pub locale_ctx: &'a LocaleContext,
    pub her_lang: Lang,
    pub his_lang: Lang,
    pub role_name: &'a str,
    pub role_address: &'a str,
    pub recent_ctx: &'a [String],
    pub voice_text: &'a str,
}

pub(super) struct BodyDirectiveInput<'a> {
    pub(super) mind: &'a Arc<Mind>,
    pub(super) turn: &'a Turn,
    pub(super) body: &'a Map<String, Value>,
    pub(super) body_limits: wife_mind::protocol::BodyLimits,
    pub(super) first_body: bool,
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

pub(super) struct DeliveryCommitState {
    pub(super) committed_epoch: bool,
    pub(super) consumed_cooldowns: bool,
    pub(super) scheduled_post_turn: bool,
    pub(super) rolled_back_zero_heard: bool,
    pub(super) committed_len: usize,
}

pub(super) struct PendingDeliveryCommit {
    pub(super) owner: Arc<Activation>,
    pub(super) mind: Arc<Mind>,
    pub(super) brain: Arc<dyn BrainClient>,
    pub(super) state: Arc<Mutex<MindLoopState>>,
    pub(super) world: Arc<LiveWorld>,
    pub(super) policy: Arc<PolicyAuthority>,
    pub(super) affective: Arc<AffectiveKernel>,
    pub(super) proactive_arbiter: Arc<ProactiveArbiter>,
    pub(super) livekit_turn: Option<Arc<LiveKitTurnOrt>>,
    pub(super) epoch_counter: Arc<AtomicU64>,
    pub(super) post_turn: PostTurnExecutor,
    pub(super) tool_registry: Arc<ToolRegistry>,
    pub(super) output_bus: OutputBus,
    pub(super) clinging_breath: Option<Arc<ClingingBreathPlayer>>,
    pub(super) his_lang: Lang,
    pub(super) turn_id: i64,
    pub(super) user_event_id: Option<i64>,
    pub(super) user_text: String,
    pub(super) full_spoken: String,
    pub(super) raw_stream: String,
    pub(super) current_user_content: String,
    pub(super) emitted_revisions: Vec<(SenseSlotId, u64)>,
    pub(super) emitted_memory_ids: Vec<i64>,
    pub(super) surfaced_spatiotemporal: Vec<(SenseDomain, String)>,
    pub(super) pending_care: Option<daily_slices::PendingCareFollowup>,
    pub(super) due_thread_id: Option<i64>,
    pub(super) approx_total_tokens: usize,
    pub(super) is_proactive: bool,
    pub(super) is_addon_interaction: bool,
    pub(super) precomputed_listen: Mutex<Option<PrecomputedListenResult>>,
    pub(super) first_event_id: Option<i64>,
    pub(super) now: f64,
    pub(super) progress: Mutex<DeliveryCommitState>,
}

struct DeliveryCooldowns<'a> {
    state: &'a Mutex<MindLoopState>,
    owner: &'a Arc<Activation>,
    world: &'a LiveWorld,
    mind: &'a Mind,
    surfaced_spatiotemporal: &'a [(SenseDomain, String)],
    pending_care: Option<&'a daily_slices::PendingCareFollowup>,
    due_thread_id: Option<i64>,
    now: f64,
}

struct EpochTurnCommit<'a> {
    state: &'a Mutex<MindLoopState>,
    owner: &'a Arc<Activation>,
    mind: &'a Mind,
    epoch_counter: &'a AtomicU64,
    event_id: Option<i64>,
    now: f64,
    current_user_content: String,
    assistant_wire: String,
    emitted_revisions: &'a [(SenseSlotId, u64)],
    emitted_memory_ids: Vec<i64>,
    approx_turn_tokens: usize,
    approx_total_tokens: usize,
}

fn consume_delivery_cooldowns(ctx: &DeliveryCooldowns<'_>) {
    // If an interrupted thought just completed its final (2nd) TTL turn, clear the slot
    // immediately instead of letting SenseSlotId::InterruptedUnsaid linger for 90s.
    let expired_thought = {
        let mut st = ctx.state.lock();
        if Arc::ptr_eq(&st.owner, ctx.owner)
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
        ctx.world.clear_sense_slot(SenseSlotId::InterruptedUnsaid);
    }
    for (domain, key) in ctx.surfaced_spatiotemporal {
        ctx.world
            .spatiotemporal()
            .mark_delivered(*domain, key, ctx.now);
    }
    if let Some(care) = ctx.pending_care {
        let tz_offset = ctx.mind.tz.local_minus_utc();
        daily_slices::mark_care_followed_up(&ctx.mind.db, care, ctx.now, tz_offset);
    }
    if let Some(tid) = ctx.due_thread_id {
        ctx.mind.threads.mark_asked(&[tid], Some(ctx.now));
    }
}

fn commit_turn_epoch(commit: EpochTurnCommit<'_>) -> bool {
    let mut st = commit.state.lock();
    if !Arc::ptr_eq(&st.owner, commit.owner) {
        return false;
    }
    for &(slot_id, rev) in commit.emitted_revisions {
        let entry = st.last_sense_revisions.entry(slot_id).or_insert(0);
        if rev > *entry {
            *entry = rev;
        }
        st.epoch.record_emitted_sense_rev(slot_id, rev);
    }
    st.epoch.mark_memories_injected(&commit.emitted_memory_ids);
    let is_epoch_head = st.epoch.turns.is_empty();
    st.epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
        event_id: commit.event_id,
        ts: commit.now,
        user_msg_content: commit.current_user_content,
        assistant_raw_json: commit.assistant_wire,
        memory_ids: commit.emitted_memory_ids,
        approx_tokens: commit.approx_turn_tokens,
        is_topic_boundary: false,
        is_epoch_head,
    }));
    if st
        .epoch
        .try_commit_pending_to_db(&commit.mind.db, false, commit.approx_total_tokens)
        .is_some()
    {
        commit
            .epoch_counter
            .store(st.epoch.epoch_id.max(1), Ordering::Release);
    }
    st.epoch_mutation_seq = st.epoch_mutation_seq.wrapping_add(1);
    st.epoch.save_to_db(&commit.mind.db);
    let prep = !st.archiving && st.epoch.should_prepare_archive(commit.approx_total_tokens);
    if prep {
        st.archiving = true;
    }
    prep
}

impl PendingDeliveryCommit {
    pub(super) fn apply(&self, settlement: PlaybackSettlement) {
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
                        self.world
                            .record_interrupted_unsaid(unspoken.clone(), self.now);
                        let mut st = self.state.lock();
                        if Arc::ptr_eq(&st.owner, &self.owner) {
                            st.interrupted_thought = Some(InterruptedThoughtContext {
                                turn_id: self.turn_id,
                                spoken_prefix: String::new(),
                                unspoken_remainder: unspoken,
                                recorded_at: self.now,
                                remaining_turns: DuplexVoiceSpec::global()
                                    .interrupted_thought_ttl_turns,
                            });
                        }
                    }
                }
            }
            return;
        }
        let (
            should_commit_epoch,
            should_consume_cooldowns,
            should_schedule_post_turn,
            is_partial_now,
        ) = {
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
            (
                commit_epoch,
                consume_cooldowns,
                schedule_post,
                !full_delivery,
            )
        };

        if let Some(ref lk) = self.livekit_turn {
            lk.set_last_assistant_utterance(Some(confirmed));
        }

        if is_partial_now {
            self.brain
                .commit_delivered_text(&self.full_spoken, confirmed);
            let unspoken = self
                .full_spoken
                .strip_prefix(confirmed)
                .unwrap_or("")
                .trim()
                .to_string();
            if !unspoken.is_empty() {
                self.world
                    .record_interrupted_unsaid(unspoken.clone(), self.now);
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
            consume_delivery_cooldowns(&DeliveryCooldowns {
                state: &self.state,
                owner: &self.owner,
                world: &self.world,
                mind: &self.mind,
                surfaced_spatiotemporal: &self.surfaced_spatiotemporal,
                pending_care: self.pending_care.as_ref(),
                due_thread_id: self.due_thread_id,
                now: self.now,
            });
        }

        if should_commit_epoch {
            let assistant_wire = if full_delivery {
                self.raw_stream.clone()
            } else {
                json!({ "voice": confirmed, "interrupted": true }).to_string()
            };
            let need_archive_prep = commit_turn_epoch(EpochTurnCommit {
                state: &self.state,
                owner: &self.owner,
                mind: &self.mind,
                epoch_counter: &self.epoch_counter,
                event_id: self.first_event_id,
                now: self.now,
                current_user_content: self.current_user_content.clone(),
                assistant_wire,
                emitted_revisions: &self.emitted_revisions,
                emitted_memory_ids: self.emitted_memory_ids.clone(),
                approx_turn_tokens: (self.user_text.len() + self.raw_stream.len()) / 4 + 16,
                approx_total_tokens: self.approx_total_tokens,
            });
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
            if self.is_proactive {
                record_proactive_turn_companion_state(&ProactiveCompanionCommit {
                    mind: &self.mind,
                    world: &self.world,
                    affective: &self.affective,
                    policy: &self.policy,
                    event_id: self.first_event_id,
                    now: self.now,
                });
            }
        }

        if should_schedule_post_turn {
            submit_post_turn_job(PostTurnJob {
                post_turn: &self.post_turn,
                brain: Arc::clone(&self.brain),
                policy: Arc::clone(&self.policy),
                affective: Arc::clone(&self.affective),
                proactive_arbiter: Arc::clone(&self.proactive_arbiter),
                tool_registry: Arc::clone(&self.tool_registry),
                output_bus: self.output_bus.clone(),
                world: Arc::clone(&self.world),
                state: Arc::clone(&self.state),
                clinging_breath: self.clinging_breath.clone(),
                his_lang: self.his_lang,
                payload: PostTurnPayload {
                    owner: Arc::clone(&self.owner),
                    mind: Arc::clone(&self.mind),
                    turn_id: self.turn_id,
                    user_event_id: self.user_event_id,
                    user_text: self.user_text.clone(),
                    her_reply: confirmed.to_string(),
                    is_addon_interaction: self.is_addon_interaction,
                    precomputed_listen: self.precomputed_listen.lock().take(),
                    now: self.now,
                },
            });
        }
    }
}

impl ContinuousMind {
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
            self.output_bus.abort_turn(tid, "interrupted");
        }
        if let Some(cb) = self.clinging_breath.as_ref() {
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
    /// `LocaleContext` so `wife-render --locales-dir` and live runtime share the exact same contract.
    pub fn build_subtitle_request_with_locale(req: &SubtitleRequestInput<'_>) -> AuxRequest {
        let her = req.locale_ctx.for_lang(req.her_lang);
        let system = her
            .fmt_aux_subtitle(req.her_lang, req.his_lang)
            .into_string();
        let mut user = format!("character: {}\naddress: {}\n", req.role_name, req.role_address);
        if !req.recent_ctx.is_empty() {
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
        AuxRequest {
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
        }
    }

    fn cancel_pending_body_sfx(&self) {
        if let Some(cb) = self.clinging_breath.as_ref() {
            cb.cancel_body_sfx();
        }
    }

    pub(super) fn apply_body_directive(&self, input: BodyDirectiveInput<'_>) {
        let BodyDirectiveInput {
            mind,
            turn,
            body,
            body_limits,
            first_body,
        } = input;
        let eff = self.policy.snapshot();
        let policy = &eff.preferences;
        let str_field = |k: &str| {
            body.get(k)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let stop_locked = self.affective.is_stop_locked();
        let raw_tone = str_field("tone").unwrap_or_default();
        let tone = if stop_locked && raw_tone == "aroused" {
            String::new()
        } else {
            raw_tone
        };
        let raw_mood = str_field("mood").unwrap_or_default();
        let mood = if stop_locked && raw_mood == "aroused" {
            String::new()
        } else {
            raw_mood
        };
        let pace = str_field("pace");
        let whisper_tail = body.get("whisper_tail").and_then(Value::as_bool);
        let daily_no_body = stop_locked
            || body_limits.first_meeting
            || (!body_limits.doll_carrier && !body_limits.audio_intimate);
        let raw_head = str_field("head");
        let head = if stop_locked
            && raw_head
                .as_deref()
                .is_some_and(|h| crate::outputs::voice::spatial_presence::INTIMATE_HEADS.contains(&h))
        {
            Some("beside".to_string())
        } else {
            raw_head
        };
        let plan_in = BodyPlanInput {
            head,
            lr: str_field("lr"),
            sector: str_field("sector"),
            hand: if stop_locked {
                Some("none".to_string())
            } else {
                str_field("hand")
            },
            hand_act: if stop_locked {
                Some("none".to_string())
            } else {
                str_field("hand_act")
            },
            oral: if stop_locked {
                Some("none".to_string())
            } else {
                str_field("oral")
            },
            contact: if stop_locked {
                Some("none".to_string())
            } else {
                str_field("contact")
            },
            tone: (!tone.is_empty()).then(|| tone.clone()),
            pace: pace.clone(),
            whisper_tail,
            pursue: str_field("pursue"),
            emotion: (!mood.is_empty()).then(|| mood.clone()),
            heartbeat_intensity: None,
            heartbeat_bpm: None,
            heartbeat_seconds: None,
            hold: !stop_locked && body.get("hold").and_then(Value::as_bool).unwrap_or(false),
            adjusted: false,
            daily_no_body,
            doll_carrier: !stop_locked && body_limits.doll_carrier,
            user_height_cm: self.user_height_cm(),
            doll_height_cm: self.doll_height_cm(),
            ..BodyPlanInput::default()
        };
        let motion = {
            let mut st = self.state.lock();
            st.presence.doll_carrier = !stop_locked && body_limits.doll_carrier;
            match st.presence.apply_plan(&plan_in, first_body) {
                Ok(m) => {
                    if stop_locked {
                        st.presence.hand = "none".into();
                        st.presence.hand_action = "none".into();
                        st.presence.contact = "none".into();
                    }
                    m
                }
                Err(err) => {
                    tracing::error!(error = %err, "rejected invalid body plan enum");
                    return;
                }
            }
        };
        if stop_locked {
            self.cancel_pending_body_sfx();
        }
        let has_sfx = !stop_locked
            && (motion.oral != "none"
                || motion.hand_action != "none"
                || motion.contact != "none"
                || motion.head != motion.from
                || motion.pursue.as_deref() == Some("chase"));
        let dispatched_pre_utterance_sfx = if has_sfx {
            if let Some(cb) = self.clinging_breath.as_ref() {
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
            // body SFX for this turn (or while STOP-locked), strip one-shot `actions` so
            // `VoiceRenderer` never replays or leaks intimate foley.
            if dispatched_pre_utterance_sfx || stop_locked {
                obj.insert("actions".into(), json!([]));
            }
        }
        let sleep_mode = body
            .get("sleep_mode")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_asmr = (!stop_locked && (matches!(motion.voice.as_str(), "whisper" | "aroused")
            || motion.head == "ear"))
            || (stop_locked && motion.voice == "whisper")
            || sleep_mode;

        self.voice_out.update_tts_options(turn.id, |opts| {
            opts.motion = motion_json.clone();
            opts.side = motion.side.clone();
            opts.asmr_mode = opts.asmr_mode || is_asmr;
            // Keep `opts.emotion` as the sustained turn emotion (`control.tts_emotion`) so
            // `motion["mood"]` + `motion["sustained_emotions"]` drive the 0.75/0.25 blend cleanly.
            if !stop_locked && motion.voice == "aroused" {
                opts.emotion = "aroused".into();
            } else if motion.voice == "whisper" || sleep_mode {
                opts.emotion = "gentle".into();
            }
            if is_asmr {
                opts.closeness = Some(opts.closeness.unwrap_or(0.92).max(0.88));
            }
        });

        if sleep_mode {
            if let Some(runner) = self.sleep_runner.as_ref() {
                runner.ambience.set_playing(true);
                runner.ensure_playing();
            }
        }

        let resolved = ResolvedBodyDirective {
            head: plan_in.head.clone(),
            lr: plan_in.lr.clone(),
            sector: plan_in.sector.clone(),
            tone: plan_in.tone.clone(),
            mood: plan_in.emotion.clone(),
            pace: plan_in.pace.clone(),
            whisper_tail: plan_in.whisper_tail,
            pursue: plan_in.pursue.clone(),
            hand: plan_in.hand.clone(),
            hand_act: plan_in.hand_act.clone(),
            oral: plan_in.oral.clone(),
            contact: plan_in.contact.clone(),
        };
        self.output_bus.emit(&OutputEvent::BodyPlan {
            turn_id: turn.id,
            body: resolved,
        });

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
        self.output_bus.abort_turn(input.turn.id, "interrupted");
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
        let _ = input.sink_started;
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

    pub(super) fn execute_turn_stream(&self, prep: PreparedTurn) -> Result<TurnOutcome> {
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
            is_addon_interaction,
            precomputed_listen,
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

        let destination = if turn.route().is_mobile() {
            "mobile"
        } else {
            "desktop"
        };
        crate::models::timing::mark(turn.id, "route", destination);
        crate::models::timing::mark(turn.id, "speech", "");
        let should_voice = self.voice_out.should_voice(&turn, &control);
        let route_start = turn.route();
        let _ = self.output_bus.emit(&OutputEvent::TurnStarted {
            turn_id: turn.id,
            control: TurnOutputControl {
                emotion: control.tts_emotion.clone(),
                route: OutputRoute::new(route_start.channel, route_start.session),
                voiced: should_voice,
                proactive: is_proactive,
                input_is_text: turn.input_is_text,
            },
        });
        let is_voiced = should_voice && self.voice_out.is_turn_voiced(turn.id);
        let sink_started = is_voiced;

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
                crate::models::timing::mark(turn.id, "model_piece", "");
            }
            raw_stream.push_str(piece);
            if let Ok(events) = decoder.feed(piece) {
                for ev in events {
                    if streamed_voice.is_empty()
                        && matches!(&ev, DecoderEvent::Voice(s) if !s.is_empty())
                    {
                        crate::models::timing::mark(turn.id, "content", "");
                    }
                    match ev {
                        DecoderEvent::InnerThought(thought_text) => {
                            if !thought_text.trim().is_empty() {
                                emitted_thought = true;
                                let _ = self.output_bus.emit(&OutputEvent::ThoughtDelta {
                                    turn_id: turn.id,
                                    delta: thought_text,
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
                            let _ = self.output_bus.emit(&OutputEvent::VoiceDelta {
                                turn_id: turn.id,
                                text: delta,
                                kana: None,
                                follow_beat: false,
                            });
                        }
                        DecoderEvent::VoiceKana(kana) => {
                            if sink_started && !voice_kana_committed {
                                voice_kana_committed = true;
                                let _ = self.output_bus.emit(&OutputEvent::VoiceDelta {
                                    turn_id: turn.id,
                                    text: streamed_voice.clone(),
                                    kana: Some(kana),
                                    follow_beat: false,
                                });
                            }
                        }
                        DecoderEvent::VoiceKanaAbsent | DecoderEvent::FollowBegin => {
                            if sink_started
                                && !voice_kana_committed
                                && !streamed_voice.trim().is_empty()
                            {
                                voice_kana_committed = true;
                                let _ = self.output_bus.emit(&OutputEvent::VoiceDelta {
                                    turn_id: turn.id,
                                    text: streamed_voice.clone(),
                                    kana: Some(String::new()),
                                    follow_beat: false,
                                });
                            }
                        }
                        DecoderEvent::Control(_) | DecoderEvent::VoiceEnd => {}
                    }
                }
            }
        };
        let stream_res = crate::models::timing::with_model_turn(turn.id, || {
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
            self.output_bus.abort_turn(turn.id, err.clone());
            bail!("brain stream_turn failed: {err}");
        }

        // ZERO silent swallowing of decoder.finish() errors: malformed protocol output MUST return Err!
        let decoded = match decoder.finish() {
            Ok(d) => d,
            Err(e) => {
                self.cancel_pending_body_sfx();
                self.output_bus
                    .abort_turn(turn.id, format!("protocol_decode_failed: {e}"));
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
                let _ = self.output_bus.emit(&OutputEvent::ThoughtDelta {
                    turn_id: turn.id,
                    delta: th.to_string(),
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
            let _ = self.output_bus.emit(&OutputEvent::VoiceDelta {
                turn_id: turn.id,
                text: main_spoken.clone(),
                kana: Some(decoded.voice_kana.clone().unwrap_or_default()),
                follow_beat: false,
            });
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
                    self.voice_out.set_follow_beat(
                        turn.id,
                        pause_ms,
                        &tail,
                        Some(tail.as_str()),
                    );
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
                    let _ = self.output_bus.emit(&OutputEvent::FollowBeatPause {
                        turn_id: turn.id,
                        pause_ms: pause_ms.min(u32::MAX as u64) as u32,
                    });
                    let _ = self.output_bus.emit(&OutputEvent::VoiceDelta {
                        turn_id: turn.id,
                        text: tail.clone(),
                        kana: None,
                        follow_beat: true,
                    });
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
                if !sink_started && !needs_subtitle_translation {
                    let _ = self.output_bus.emit(&OutputEvent::VoiceDelta {
                        turn_id: turn.id,
                        text: format!("\n{tail}"),
                        kana: None,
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
        let async_bilingual_pending = needs_subtitle_translation
            && !full_spoken.trim().is_empty()
            && !self.post_turn.is_sync_mode();
        if needs_subtitle_translation
            && !full_spoken.trim().is_empty()
            && self.post_turn.is_sync_mode()
        {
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
        let has_spoken_output =
            beat_mode != BeatMode::Silent && !delivered_display.trim().is_empty();
        let playback_handle = is_voiced
            .then(|| self.voice_out.playback(turn.id))
            .flatten();

        let is_voiced_playback = is_voiced && has_spoken_output && playback_handle.is_some();
        let played_status = if is_voiced_playback {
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
                policy: Arc::clone(&self.policy),
                affective: Arc::clone(&self.affective),
                proactive_arbiter: Arc::clone(&self.proactive_arbiter),
                livekit_turn: self.livekit_turn.clone(),
                epoch_counter: Arc::clone(&self.epoch_counter),
                post_turn: self.post_turn.clone(),
                tool_registry: Arc::clone(&self.tool_registry),
                output_bus: self.output_bus.clone(),
                clinging_breath: self.clinging_breath.clone(),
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
                is_addon_interaction,
                precomputed_listen: Mutex::new(precomputed_listen),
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
            String::new()
        } else {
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
                if let Some(ref lk) = self.livekit_turn {
                    lk.set_last_assistant_utterance(Some(&full_spoken));
                }
                consume_delivery_cooldowns(&DeliveryCooldowns {
                    state: &self.state,
                    owner: &owner,
                    world: &self.world,
                    mind: &mind,
                    surfaced_spatiotemporal: &surfaced_spatiotemporal,
                    pending_care: pending_care.as_ref(),
                    due_thread_id,
                    now,
                });
                let need_archive_prep = commit_turn_epoch(EpochTurnCommit {
                    state: &self.state,
                    owner: &owner,
                    mind: &mind,
                    epoch_counter: &self.epoch_counter,
                    event_id: self_event_id,
                    now,
                    current_user_content,
                    assistant_wire: raw_stream.clone(),
                    emitted_revisions: &emitted_revisions,
                    emitted_memory_ids,
                    approx_turn_tokens: (turn.text.len() + raw_stream.len()) / 4 + 16,
                    approx_total_tokens,
                });
                if need_archive_prep {
                    self.schedule_epoch_compaction(Arc::clone(&owner), Arc::clone(&mind), now);
                }
                if is_proactive {
                    record_proactive_turn_companion_state(&ProactiveCompanionCommit {
                        mind: &mind,
                        world: &self.world,
                        affective: &self.affective,
                        policy: &self.policy,
                        event_id: self_event_id,
                        now,
                    });
                } else {
                    self.schedule_post_turn(PostTurnPayload {
                        owner: Arc::clone(&owner),
                        mind: Arc::clone(&mind),
                        turn_id: turn.id,
                        user_event_id,
                        user_text: turn.text.clone(),
                        her_reply: delivered_display.clone(),
                        is_addon_interaction,
                        precomputed_listen,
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

        // Emit TurnStreamEnded BEFORE async bilingual subtitle so VoiceOutPipeline ends
        // cleanly via OutputBus and AddonOutputSink can coalesce cleanly.
        let _ = self.output_bus.emit(&OutputEvent::TurnStreamEnded {
            turn_id: turn.id,
            full_text: delivered_display.clone(),
            voiced: is_voiced,
            subtitle_pending: async_bilingual_pending,
        });
        let played_status = if is_voiced_playback {
            self.voice_out.playback_state(turn.id).to_string()
        } else {
            played_status
        };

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

    fn run_bilingual_subtitle_translation(&self, job: &BilingualSubtitleJob<'_>) -> Option<String> {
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
        let locale_ctx = LocaleContext::new(his_lang);
        let sub_req = Self::build_subtitle_request_with_locale(&SubtitleRequestInput {
            locale_ctx: &locale_ctx,
            her_lang,
            his_lang,
            role_name: &mind.character.name,
            role_address: &mind.character.address,
            recent_ctx: &[],
            voice_text,
        });
        let owner_c = Arc::clone(owner);
        let brain_c = Arc::clone(brain);
        let output_bus_c = self.output_bus.clone();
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
            let sub = wife_mind::protocol::task_object(&raw).and_then(|v| {
                v.get("subtitle")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })?;
            if !sub.trim().is_empty() {
                let _ = output_bus_c.emit(&OutputEvent::SubtitleDelta {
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
            let _ = output_bus_c.emit(&OutputEvent::SubtitleDelta {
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
}
