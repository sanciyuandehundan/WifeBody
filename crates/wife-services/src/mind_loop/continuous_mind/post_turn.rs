//! Bounded post-turn executor, epoch compaction, listening/acting loops, and offline passes
//! (`reflection`, `profile`, `consolidation`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use chrono::FixedOffset;
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::Semaphore;
use wife_i18n::{Lang, LocaleContext};
use wife_mind::acting::{
    self, ActRenderTypedRequest, ActingCall, ActingRoundHistory, ActingRoundResult, ToolMode,
};
use wife_mind::brain::{AuxRequest, BrainClient, Mind, SamplingParams};
use wife_mind::clock::{ago, dt_of, instant_rank, TimelineItem};
use wife_mind::consolidation::{
    apply_deterministic_maintenance, consolidation_aux_request, episodic_bridge_aux_request,
    parse_consolidation_output, run_idle_sleep_compute_with_fast_weights,
    ConsolidationApplyRequest, ConsolidationReport, SleepConsolidator,
};
use wife_mind::context_epoch::{ContextEpochState, StageArchiveInput};
use wife_mind::core_types::spec::MindSpec;
use wife_mind::emotion_constants::{canonical_emotion_name, FeelingId};
use wife_mind::emotions::SomaticState;
use wife_mind::listening::{self, ListenApplyRequest, ListenSceneInput};
use wife_mind::lived_attitudes::{
    consolidate_fast_weight_summaries, record_exposure, ExposureInput,
};
use wife_mind::memory::{MemoryQueryChannels, RecallRequest};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority};
use wife_mind::provenance::{DesktopOwnerChannel, MobileOwnerChannel, VerifiedOwnerUtterance};
use wife_mind::reflection::{
    self, ApplyReflectionRequest, ProfileApplyRequest, ProfilePromptRequest,
};
use wife_mind::relationship::{RelationshipState, SharedMoment};
use wife_mind::slots::SenseSlotId;

use crate::mind_loop::affective_kernel::AffectiveKernel;
use crate::mind_loop::proactive_arbiter::{ProactiveArbiter, WakeCandidate, WakeSource};
use crate::models::traits::ServicesSpec;
use crate::outputs::tools::registry::ToolRegistry;
use crate::outputs::tools::tool_dispatcher::ToolInvocation;
use crate::outputs::{OutputBus, OutputEvent};
use crate::senses::world_state::{Activation, LiveWorld};

use super::{
    experience_level_from_sex_count, format_time_anchor, shared_phase_to_slot,
    sync_somatic_and_warm_slots, CompanionSlotSync, ContinuousMind, MindLoopState,
};

/// Persisted `wife.db` kv timestamp of the most recent deterministic maintenance + hot-index pass.
pub const LAST_DETERMINISTIC_MAINT_KV: &str = "consolidation_last_maint_at";
/// Bounded cadence (6 hours) for quiet-day deterministic maintenance & hot-index rebuild.
pub const DETERMINISTIC_MAINT_CADENCE_SECS: f64 = 6.0 * 3600.0;

pub(crate) struct PostTurnListenSceneInput<'a> {
    pub(crate) mind: &'a Mind,
    pub(crate) world: &'a LiveWorld,
    pub(crate) her: &'a wife_i18n::HerLocale<'a>,
    pub(crate) user_event_id: Option<i64>,
    pub(crate) user_text: &'a str,
    pub(crate) now: f64,
}

/// Builds the full canonical `listening::build_scene` payload for post-turn listening analysis:
/// live `YYYY-MM-DDTHH:MM` clock, `E<id>` event id, recent verified timeline, recalled `[M<id>]`
/// memories, active preferences, open threads (+ scheduled wakes), live `SenseSlotStore`, and
/// verified owner utterance.
pub(crate) fn build_post_turn_listen_scene(input: &PostTurnListenSceneInput<'_>) -> Option<Value> {
    let PostTurnListenSceneInput {
        mind,
        world,
        her,
        user_event_id,
        user_text,
        now,
    } = *input;
    let tz_offset = mind.tz.local_minus_utc();
    let owner_ev = user_event_id.and_then(|eid| mind.db.verified_owner_event(eid));
    let session = owner_ev
        .as_ref()
        .and_then(|ev| ev.meta.get("session").and_then(Value::as_str))
        .unwrap_or("");
    let channel_raw = owner_ev
        .as_ref()
        .and_then(|ev| ev.meta.get("channel").and_then(Value::as_str))
        .unwrap_or("");
    let input_raw = owner_ev
        .as_ref()
        .and_then(|ev| ev.meta.get("input_type").and_then(Value::as_str))
        .unwrap_or("");
    let utterance = if matches!(channel_raw, "wife-mobile" | "mobile") {
        let mch = match input_raw {
            "voice" => MobileOwnerChannel::VoiceprintVerified,
            "photo" => MobileOwnerChannel::PairedPhoto,
            _ => MobileOwnerChannel::PairedText,
        };
        VerifiedOwnerUtterance::from_verified_mobile(mch, session, user_text, now).ok()?
    } else {
        let dch = match input_raw {
            "voice" => DesktopOwnerChannel::Voice,
            "photo" => DesktopOwnerChannel::Photo,
            _ => DesktopOwnerChannel::Text,
        };
        VerifiedOwnerUtterance::from_desktop(dch, session, user_text, now).ok()?
    };

    let now_label = dt_of(now, tz_offset).format("%Y-%m-%dT%H:%M").to_string();
    let timeline: Vec<TimelineItem> = mind
        .db
        .events(Some(&["user", "self"]), 0, 0.0, listening::TIMELINE_LINES, None)
        .into_iter()
        .filter(|ev| ev.at <= now && (ev.kind != "user" || ev.speaker == "master"))
        .map(|ev| TimelineItem {
            sources: 1,
            ts: ev.at,
            rank: instant_rank(&ev.kind),
            event_id: ev.id,
            source_id: format!("E{}", ev.id),
            at: dt_of(ev.at, tz_offset).format("%Y-%m-%dT%H:%M").to_string(),
            kind: ev.kind,
            content: ev.text,
            disputed: ev.meta["disputed"] == true,
            misheard: ev.meta["misheard"].as_i64().is_some_and(|v| v > 0)
                || ev.meta["misheard"] == true,
            unsure: ev.meta["unsure"] == true,
            channel: ev
                .meta
                .get("channel")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            named: String::new(),
            perception_kind: String::new(),
            modality: ev
                .meta
                .get("input_type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            source: ev.speaker,
            interpretation: String::new(),
            inner_thought: String::new(),
            next_thought_seed: String::new(),
            fresh: false,
            since: (now - ev.at).max(0.0),
            then: String::new(),
            gap: 0,
        })
        .collect();

    let recalled_raw = mind.memory.recall_structured(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: user_text,
            recent_context: &[],
            ambient_cues: &[],
        },
        now: Some(now),
        ..Default::default()
    });
    let memories: Vec<Value> = recalled_raw
        .into_iter()
        .filter_map(|mut item| {
            let obj = item.as_object_mut()?;
            let id = obj.get("id").and_then(Value::as_i64)?;
            let created_at = obj.get("created_at").and_then(Value::as_f64).unwrap_or(now);
            obj.insert("source_id".into(), json!(format!("M{id}")));
            obj.insert("at".into(), json!(ago(created_at, now, tz_offset)));
            if let Some(ch) = obj
                .get("source_channel")
                .and_then(Value::as_str)
                .map(str::to_string)
                .filter(|s| !s.is_empty())
            {
                obj.insert("where".into(), json!(ch));
            }
            if let Some(mt) = obj
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::to_string)
                .filter(|s| !s.is_empty())
            {
                obj.insert("media".into(), json!(mt));
            }
            Some(item)
        })
        .collect();

    let preferences: Vec<String> = mind
        .db
        .active_preferences()
        .into_iter()
        .map(|p| format!("[P{}] {}", p.id, p.content))
        .collect();
    let open_threads = mind.threads.view(Some(now));
    let slots = world.snapshot_sense_slots();
    let unsure = world.get_sense_value(SenseSlotId::AsrUnsure, now).is_some()
        || owner_ev.as_ref().is_some_and(|ev| ev.meta["unsure"] == true);

    Some(listening::build_scene(&ListenSceneInput {
        utterance: &utterance,
        event_id: user_event_id,
        slots: &slots,
        her,
        now_label: &now_label,
        now,
        timeline: &timeline,
        memories: &memories,
        preferences: &preferences,
        open_threads: &open_threads,
        unsure,
    }))
}

/// Aligned blocking helper executing a mind-scoped auxiliary brain call without stale-character leakage.
pub fn aligned_mind_call(
    brain: &dyn BrainClient,
    req: &AuxRequest,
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
        Self::new_with_mode(rt, false)
    }

    pub fn new_with_mode(rt: tokio::runtime::Handle, sync_mode: bool) -> Self {
        let cap = ServicesSpec::global()
            .mind_loop
            .post_turn_max_concurrency
            .max(1);
        Self {
            rt,
            permits: Arc::new(Semaphore::new(cap)),
            sync_mode: Arc::new(AtomicBool::new(sync_mode)),
        }
    }

    pub fn is_sync_mode(&self) -> bool {
        self.sync_mode.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_sync_mode(&self, sync: bool) {
        self.sync_mode.store(sync, Ordering::Release);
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

    pub(super) fn spawn_blocking<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let _ = self.rt.spawn_blocking(task);
    }
}

pub(super) struct PostTurnPayload {
    pub(super) owner: Arc<Activation>,
    pub(super) mind: Arc<Mind>,
    pub(super) turn_id: i64,
    pub(super) user_event_id: Option<i64>,
    pub(super) user_text: String,
    pub(super) her_reply: String,
    pub(super) is_addon_interaction: bool,
    pub(super) now: f64,
}

pub(super) struct EpochCompactionJob<'a> {
    pub(super) owner: Arc<Activation>,
    pub(super) mind: Arc<Mind>,
    pub(super) brain: Arc<dyn BrainClient>,
    pub(super) state_arc: Arc<Mutex<MindLoopState>>,
    pub(super) epoch_counter: Arc<AtomicU64>,
    pub(super) post_turn: &'a PostTurnExecutor,
    pub(super) his_lang: Lang,
    pub(super) now: f64,
}

pub(super) struct PostTurnJob<'a> {
    pub(super) post_turn: &'a PostTurnExecutor,
    pub(super) brain: Arc<dyn BrainClient>,
    pub(super) policy: Arc<PolicyAuthority>,
    pub(super) affective: Arc<AffectiveKernel>,
    pub(super) proactive_arbiter: Arc<ProactiveArbiter>,
    pub(super) tool_registry: Arc<ToolRegistry>,
    pub(super) output_bus: OutputBus,
    pub(super) world: Arc<LiveWorld>,
    pub(super) his_lang: Lang,
    pub(super) payload: PostTurnPayload,
}

struct ActingLoopInput<'a> {
    mind: &'a Arc<Mind>,
    brain: &'a Arc<dyn BrainClient>,
    tool_registry: &'a Arc<ToolRegistry>,
    output_bus: &'a OutputBus,
    world: &'a Arc<LiveWorld>,
    her: &'a wife_i18n::HerLocale<'a>,
    effective: &'a EffectivePolicy,
    turn_id: i64,
    user_text: &'a str,
    action_need: &'a str,
    allow_his_pc_control: bool,
    mode_filter: Option<ToolMode>,
    now: f64,
    cancel: &'a AtomicBool,
}

struct ActingLoopOutcome {
    share: bool,
    summary: String,
}

struct ConsolidationRunInput<'a> {
    mind: &'a Arc<Mind>,
    brain: &'a Arc<dyn BrainClient>,
    tz: FixedOffset,
    now: f64,
    force: bool,
    cancel: &'a AtomicBool,
}

impl ContinuousMind {
    pub(super) fn schedule_epoch_compaction(
        &self,
        owner: Arc<Activation>,
        mind: Arc<Mind>,
        now: f64,
    ) {
        schedule_epoch_compaction_with(EpochCompactionJob {
            owner,
            mind,
            brain: self.brain(),
            state_arc: Arc::clone(&self.state),
            epoch_counter: Arc::clone(&self.epoch_counter),
            post_turn: &self.post_turn,
            his_lang: self.his_lang(),
            now,
        });
    }

    pub(super) fn schedule_post_turn(&self, payload: PostTurnPayload) {
        submit_post_turn_job(PostTurnJob {
            post_turn: &self.post_turn,
            brain: self.brain(),
            policy: Arc::clone(&self.policy),
            affective: Arc::clone(&self.affective),
            proactive_arbiter: Arc::clone(&self.proactive_arbiter),
            tool_registry: Arc::clone(&self.tool_registry),
            output_bus: self.output_bus.clone(),
            world: Arc::clone(&self.world),
            his_lang: self.his_lang(),
            payload,
        });
    }

    /// Execute an autonomous `AsyncErrand` pass during `her_life` idle ticks, writing live
    /// activity into `SenseSlotId::HerActivity` and submitting a `WakeCandidate` to
    /// `ProactiveArbiter` when `share == true`.
    pub fn run_autonomous_errand_tick(&self, trigger: &str, now: f64) -> Option<String> {
        let (owner, mind) = self.active_snapshot();
        if !owner.is_current() {
            return None;
        }
        let eff = self.policy.snapshot();
        let locale_ctx = LocaleContext::new(self.his_lang());
        let her = locale_ctx.her();
        let outcome = run_acting_loop(&ActingLoopInput {
            mind: &mind,
            brain: &self.brain,
            tool_registry: &self.tool_registry,
            output_bus: &self.output_bus,
            world: &self.world,
            her: &her,
            effective: &eff,
            turn_id: 0,
            user_text: "",
            action_need: trigger,
            allow_his_pc_control: false,
            mode_filter: Some(ToolMode::AsyncErrand),
            now,
            cancel: &owner.cancelled,
        })?;
        if outcome.share && !outcome.summary.is_empty() && owner.is_current() {
            let local_hour = self.local_hour_at(now);
            let mut candidate =
                WakeCandidate::new(WakeSource::AutonomousLife, outcome.summary.clone(), 0.70);
            candidate.expected_owner = Some(owner);
            let _ = self
                .proactive_arbiter
                .try_dispatch(self, candidate, local_hour, now);
        }
        Some(outcome.summary)
    }

    /// Unified non-overlapping offline memory cycle (`reflection` -> `profile` -> CLS `consolidation`)
    /// serialized by `offline_pass_lock` so scheduler ticks and manual triggers never run redundantly.
    pub fn run_offline_memory_cycle(&self, now: f64) -> Result<bool> {
        let Some(_guard) = self.offline_pass_lock.try_lock() else {
            return Ok(false);
        };
        if self.is_busy() {
            return Ok(false);
        }
        let _ = self.run_reflection_pass_locked(now);
        if self.is_busy() {
            return Ok(true);
        }
        let _ = self.run_profile_pass_locked(now);
        if self.is_busy() {
            return Ok(true);
        }
        let _ = self.run_consolidation_pass_locked(now, false);
        Ok(true)
    }

    /// Execute one real `reflection` pass over unreflected dialogue (`reflection::talks` -> brain
    /// with `reflection::answer_schema()` -> `reflection::apply_output`).
    pub fn run_reflection_pass(&self, now: f64) -> Result<usize> {
        let Some(_guard) = self.offline_pass_lock.try_lock() else {
            return Ok(0);
        };
        self.run_reflection_pass_locked(now)
    }

    fn run_reflection_pass_locked(&self, now: f64) -> Result<usize> {
        let (owner, mind) = self.active_snapshot();
        let brain = self.brain();
        let tz = mind.tz;
        let last_id = mind
            .db
            .get_kv("last_reflected_event_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let talk_groups = reflection::talks(&mind.db, &self.policy.snapshot(), last_id, now);
        if talk_groups.is_empty() {
            return Ok(0);
        }
        let locale_ctx = LocaleContext::new(wife_i18n::global().his().lang());
        let her = locale_ctx.her();
        let now_anchor = format_time_anchor(now, tz);
        let mut total_kept = 0usize;
        let mut max_seen = last_id;

        for talk in talk_groups {
            if !owner.is_current() {
                break;
            }
            let talk_max = talk.iter().map(|e| e.id).max().unwrap_or(max_seen);
            if talk.len() < reflection::LEAST {
                max_seen = max_seen.max(talk_max);
                continue;
            }
            let known = reflection::known_summary(&mind.db, now);
            let mut talk_ok = true;
            for (lines, his_map) in reflection::parts(&talk, tz) {
                if !owner.is_current() {
                    talk_ok = false;
                    break;
                }
                let prompt = reflection::build_reflection_prompt(
                    &mind.character.name,
                    &mind.character.address,
                    &now_anchor,
                    &known,
                    &lines,
                );
                let req = AuxRequest {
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
                };
                let Ok(raw) = brain.adapter_call(&req, &owner.cancelled) else {
                    talk_ok = false;
                    break;
                };
                let Ok(_commit) = owner.commit() else {
                    talk_ok = false;
                    break;
                };
                let Some(parsed) = wife_mind::protocol::task_object(&raw) else {
                    talk_ok = false;
                    break;
                };
                let Some(kept) = reflection::apply_output(&ApplyReflectionRequest {
                    db: &mind.db,
                    memory: &mind.memory,
                    threads: &mind.threads,
                    tz_offset_secs: tz.local_minus_utc(),
                    parsed: &parsed,
                    his: &his_map,
                    fallback_emotion_name: mind.emotions.voice(Some(now)),
                }) else {
                    talk_ok = false;
                    break;
                };
                total_kept += kept;
            }
            if !talk_ok {
                // Break early without advancing cursor past failed talk so it retries next cycle.
                break;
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
        let Some(_guard) = self.offline_pass_lock.try_lock() else {
            return Ok(0);
        };
        self.run_profile_pass_locked(now)
    }

    fn run_profile_pass_locked(&self, now: f64) -> Result<usize> {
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

        let locale_ctx = LocaleContext::new(self.his_lang());
        let her = locale_ctx.her();
        let eff = self.policy.snapshot();
        let stage = RelationshipState::load(&mind.db)
            .effective_stage(eff.preferences.relationship_stage_override);

        let req = AuxRequest {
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
        // Advance cursors STRICTLY when `apply_with_locale` succeeds (`Some(applied)`).
        let Some(applied) = batch.apply_with_locale(&ProfileApplyRequest {
            db: &mind.db,
            memory: &mind.memory,
            her: &her,
            stage,
            parsed: &parsed,
            now,
        }) else {
            return Ok(0);
        };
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
        let Some(_guard) = self.offline_pass_lock.try_lock() else {
            return Ok(None);
        };
        self.run_consolidation_pass_locked(now, force)
    }

    fn run_consolidation_pass_locked(
        &self,
        now: f64,
        force: bool,
    ) -> Result<Option<ConsolidationReport>> {
        let (owner, mind) = self.active_snapshot();
        let brain = self.brain();
        let Ok(_commit) = owner.commit() else {
            return Ok(None);
        };
        let scope = format!("hour_{:02}", self.local_hour_at(now));
        let dom_emo = {
            let v = mind.emotions.voice(Some(now));
            if v.trim().is_empty() {
                "relaxed".to_string()
            } else {
                v.to_string()
            }
        };
        let fast_summary = self.cerebellum.build_sleep_consolidation_summary(
            &scope,
            "cerebellum_fast_weights",
            "waking cerebellar sensory-affective fast-weight adaptation",
            &dom_emo,
            now,
        );
        let fast_summaries = if fast_summary.peak_surprise > 0.0 || fast_summary.frobenius_norm > 0.0
        {
            vec![fast_summary]
        } else {
            Vec::new()
        };

        if let Some(mut report) = execute_consolidation_with_brain(&ConsolidationRunInput {
            mind: &mind,
            brain: &brain,
            tz: mind.tz,
            now,
            force,
            cancel: &owner.cancelled,
        })? {
            if !fast_summaries.is_empty() && owner.is_current() {
                if let Ok(fw) =
                    consolidate_fast_weight_summaries(&mind.db, &fast_summaries, now)
                {
                    report.attitudes_evolved += fw.attitudes_updated;
                }
            }
            if owner.is_current() {
                mind.db.set_kv(LAST_DETERMINISTIC_MAINT_KV, &json!(now));
                let _ = mind
                    .memory
                    .rebuild_hot_index(owner.character_activation_epoch, Some(now));
            }
            return Ok(Some(report));
        }

        // Quiet day (LLM theme consolidation skipped): still run deterministic maintenance,
        // fast-weight summary consolidation, and hot-index rebuild on a bounded 6h cadence!
        let last_maint_at = mind
            .db
            .get_kv(LAST_DETERMINISTIC_MAINT_KV)
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NEG_INFINITY);
        let maint_due = force || (now - last_maint_at) >= DETERMINISTIC_MAINT_CADENCE_SECS;
        if maint_due && owner.is_current() {
            let idle = run_idle_sleep_compute_with_fast_weights(
                &mind.memory,
                owner.character_activation_epoch,
                &fast_summaries,
                now,
            )?;
            mind.db.set_kv(LAST_DETERMINISTIC_MAINT_KV, &json!(now));
            return Ok(Some(idle.maintenance));
        }
        if !fast_summaries.is_empty() && owner.is_current() {
            let fw = consolidate_fast_weight_summaries(&mind.db, &fast_summaries, now)?;
            if fw.attitudes_updated > 0 {
                let _ = mind
                    .memory
                    .rebuild_hot_index(owner.character_activation_epoch, Some(now));
                return Ok(Some(ConsolidationReport {
                    attitudes_evolved: fw.attitudes_updated,
                    ..Default::default()
                }));
            }
        }
        Ok(None)
    }
}

pub(super) fn schedule_epoch_compaction_with(job: EpochCompactionJob<'_>) {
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
        let locale_ctx = LocaleContext::new(his_lang);
        let req = episodic_bridge_aux_request(&locale_ctx.her(), &transcript);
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

pub(super) fn submit_post_turn_job(job: PostTurnJob<'_>) {
    let PostTurnJob {
        post_turn,
        brain,
        policy,
        affective,
        proactive_arbiter,
        tool_registry,
        output_bus,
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
            is_addon_interaction,
            now,
        } = payload;
        if !owner.is_current() {
            return;
        }
        let tz = mind.tz;
        let tz_offset = tz.local_minus_utc();
        let eff = policy.snapshot();
        let locale_ctx = LocaleContext::new(his_lang);
        let her = locale_ctx.her();

        let mut action_need = String::from("none");
        // Provenance isolation seal: third-party AddonInteraction NEVER runs owner listening
        // mutations (`user_profile`, `preferences`, owner-fact `memories`, or `lived_attitudes`)!
        if !is_addon_interaction && !user_text.trim().is_empty() {
            let Some(src) = build_post_turn_listen_scene(&PostTurnListenSceneInput {
                mind: &mind,
                world: &world,
                her: &her,
                user_event_id,
                user_text: &user_text,
                now,
            }) else {
                return;
            };
            let rendered = listening::render(&src, &her_reply);
            let intimate_active = world
                .get_sense_value(SenseSlotId::IntimatePhase, now)
                .is_some();
            let listen_msgs = listening::feedback_messages_with_locale(
                &locale_ctx,
                his_lang,
                rendered,
                intimate_active,
            );
            let req = AuxRequest {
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
            };
            let parsed_listen = match brain.adapter_call(&req, &owner.cancelled) {
                Ok(raw) => {
                    let Ok(_commit) = owner.commit() else {
                        return;
                    };
                    listening::parse(&raw)
                        .or_else(|| listening::read_signals(&raw))
                        .or_else(|| wife_mind::protocol::task_object(&raw))
                }
                Err(_) => None,
            };
            if let Some(obj) = parsed_listen {
                if let Some(eid) = user_event_id {
                    let _ = listening::record_turn_signals(&mind.db, eid, &obj);
                }
                let intimate_fb = obj
                    .get("intimate_feedback")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let feeling_impact = obj
                    .get("feeling_impact")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let hands = eff.preferences.his_pc_control_allowed || eff.preferences.her_pc_enabled;
                let applied = listening::apply(&ListenApplyRequest {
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
                if applied.quiet {
                    proactive_arbiter
                        .set_hushed_until(now + wife_mind::thinking::HUSH_SECONDS);
                } else if applied.resume_voice {
                    proactive_arbiter.clear_hush();
                }
                // Immediately push any newly saved owner preferences through PolicyAuthority
                // so UI, Addons (`sensory_gates`), Mobile (`HostStateSnapshot`), and active
                // revocation hooks converge without waiting for a restart!
                policy.reload_overrides_from_store(mind.db.as_ref());
                let synced_eff = policy.snapshot();

                let intimate_expression = feeling_impact == "intimate"
                    || matches!(intimate_fb, "mutual" | "slower" | "finished");
                let observed_intimate = !intimate_fb.is_empty() || intimate_expression;
                if observed_intimate {
                    if let Some(eid) = user_event_id {
                        let _ = SharedMoment::observe(
                            &mind.db,
                            eid,
                            intimate_fb,
                            intimate_expression,
                        );
                    }
                }
                let rel = RelationshipState::load(&mind.db);
                if let Some(moment) = SharedMoment::recent(&mind.db, now) {
                    let exp = experience_level_from_sex_count(
                        rel.effective_sex_count(synced_eff.preferences.sex_experience_override),
                    );
                    world.record_intimate_phase(shared_phase_to_slot(moment.phase), exp, now);
                } else if observed_intimate {
                    world.clear_sense_slot(SenseSlotId::IntimatePhase);
                }
                let stage =
                    rel.effective_stage(synced_eff.preferences.relationship_stage_override);
                let emo_vals =
                    mind.emotions
                        .values_for_stage_with_tz(stage, Some(now), tz_offset);
                let aroused = emo_vals
                    .get(FeelingId::Aroused.as_str())
                    .copied()
                    .unwrap_or(0.0);
                let intimate_peak = if feeling_impact == "intimate"
                    || matches!(intimate_fb, "mutual" | "finished")
                {
                    aroused.max(0.65)
                } else {
                    aroused
                };
                let mut somatic = SomaticState::load(&mind.db);
                if intimate_peak >= 0.45 {
                    somatic.record_turn_with_tz(
                        &emo_vals,
                        intimate_peak,
                        None,
                        now,
                        tz_offset,
                    );
                    somatic.save(&mind.db);
                } else {
                    somatic.decay_with_tz(now, tz_offset);
                }
                sync_somatic_and_warm_slots(&CompanionSlotSync {
                    world: &world,
                    rel: &rel,
                    somatic: &somatic,
                    aroused,
                    now,
                });

                // Sync updated baseline emotions + love_substrate strictly through AffectiveKernel.
                affective.sync_post_turn_from_mind(
                    &mind,
                    synced_eff.preferences.relationship_stage_override,
                    now,
                );

                if let Some(need) = obj.get("action_need").and_then(Value::as_str) {
                    action_need = need.to_string();
                }
                if let Some(impact) = obj
                    .get("feeling_impact")
                    .and_then(Value::as_str)
                    .filter(|s| *s != "none" && !s.is_empty())
                {
                    let bounded_content = obj
                        .get("content")
                        .and_then(Value::as_str)
                        .map(wife_mind::sanitize::sanitize_untrusted_external_text)
                        .filter(|s| !s.is_empty());
                    let target_key: String = match bounded_content.as_deref() {
                        Some(c) => c.chars().take(64).collect(),
                        None => format!("feeling_{impact}"),
                    };
                    let summary_text: String = match bounded_content.as_deref() {
                        Some(c) => c.chars().take(160).collect(),
                        None => impact.to_string(),
                    };
                    let raw_dom = match impact {
                        "affection" | "praise" => FeelingId::Happy.as_str(),
                        "intimate" => FeelingId::Aroused.as_str(),
                        "scold" | "spoil" => FeelingId::Sad.as_str(),
                        "unwell" => FeelingId::Worried.as_str(),
                        _ => FeelingId::Relaxed.as_str(),
                    };
                    let dom = canonical_emotion_name(raw_dom);
                    let dom_str = if dom.is_empty() {
                        FeelingId::Relaxed.as_str()
                    } else {
                        dom.as_str()
                    };
                    let _ = record_exposure(
                        &mind.db,
                        &ExposureInput {
                            target: &target_key,
                            arousal_intensity: 0.65,
                            valence_bias: if matches!(impact, "scold" | "spoil") {
                                -0.45
                            } else {
                                0.55
                            },
                            dominant_emotion: dom_str,
                            attitude_summary: &summary_text,
                            source_event_id: user_event_id,
                            embedding: None,
                            now: Some(now),
                        },
                    );
                }
            }
        }

        if owner.is_current() && action_need != "none" && !action_need.trim().is_empty() {
            let latest_eff = policy.snapshot();
            if let Some(outcome) = run_acting_loop(&ActingLoopInput {
                mind: &mind,
                brain: &brain,
                tool_registry: &tool_registry,
                output_bus: &output_bus,
                world: &world,
                her: &her,
                effective: &latest_eff,
                turn_id,
                user_text: &user_text,
                action_need: &action_need,
                allow_his_pc_control: !is_addon_interaction,
                mode_filter: None,
                now,
                cancel: &owner.cancelled,
            }) {
                let summary = outcome.summary.trim();
                if outcome.share && !summary.is_empty() && owner.is_current() {
                    let mut candidate =
                        WakeCandidate::new(WakeSource::RequestedErrand, summary.to_string(), 0.85);
                    candidate.expected_owner = Some(Arc::clone(&owner));
                    proactive_arbiter.enqueue_candidate(candidate);
                }
            }
        }
        // NOTE: Offline SleepConsolidator runs strictly on OfflineMemoryScheduler (NEVER
        // duplicated inline at the end of every post-turn job!).
    });
}

fn run_acting_loop(input: &ActingLoopInput<'_>) -> Option<ActingLoopOutcome> {
    let ActingLoopInput {
        mind,
        brain,
        tool_registry,
        output_bus,
        world,
        her,
        effective,
        turn_id,
        user_text,
        action_need,
        allow_his_pc_control,
        mode_filter,
        now,
        cancel,
    } = *input;
    let mut descriptors = tool_registry.active_descriptors(effective, mode_filter);
    if !allow_his_pc_control {
        descriptors.retain(|d| !d.requires_his_pc_control());
    }
    if descriptors.is_empty() {
        return None;
    }
    let tool_specs = acting::tool_specs_from_descriptors(her, &descriptors);
    let catalog = acting::format_tool_catalog_typed(her, &tool_specs);
    let sys_base = acting::system_prompt(her, &catalog);
    let sys_prompt = acting::who_she_is_with_locale(&sys_base, &mind.character, her);
    let schema = acting::schema_for_descriptors(&descriptors);
    let mut rounds: Vec<ActingRoundHistory> = Vec::new();
    let trigger = if user_text.trim().is_empty() {
        action_need.to_string()
    } else {
        format!("{action_need}: {user_text}")
    };
    let state_val = json!({ "at": now, "action_need": action_need });
    let mut last_summary = String::new();
    let mut share = false;
    let mut executed_any = false;

    for _step in 0..acting::STEPS {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let rendered = acting::render_typed(&ActRenderTypedRequest {
            name: &mind.character.name,
            address: &mind.character.address,
            identity: &mind.character.id,
            tools: &tool_specs,
            state: &state_val,
            wishes: &[],
            recent_lines: &[],
            trigger: &trigger,
            rounds: &rounds,
            notes_map: None,
            state_label: "live",
        });
        let act_req = AuxRequest {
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
        };
        let Ok(raw) = brain.adapter_call(&act_req, cancel) else {
            break;
        };
        let Some(plan) = acting::parse_plan_typed(&raw, &descriptors) else {
            break;
        };
        if plan.share {
            share = true;
        }
        if plan.calls.is_empty() {
            break;
        }
        let mut executed_calls: Vec<ActingCall> = Vec::with_capacity(plan.calls.len());
        let mut round_results: Vec<ActingRoundResult> = Vec::with_capacity(plan.calls.len());
        let mut blocked = false;
        for call in plan.calls {
            if cancel.load(Ordering::Acquire) {
                blocked = true;
                break;
            }
            if !allow_his_pc_control
                && wife_mind::acting::ToolDescriptor::name_requires_his_pc_control(&call.action)
            {
                tracing::warn!(
                    turn_id,
                    tool = call.action.as_str(),
                    "blocked his_pc_control tool for AddonInteraction"
                );
                blocked = true;
                break;
            }
            let invocation = ToolInvocation {
                tool_name: call.action.clone(),
                args: Value::Object(call.args.clone()),
                turn_id,
                policy: effective.preferences.clone(),
            };
            match tool_registry.execute(&invocation) {
                Ok(out) => {
                    executed_any = true;
                    let _ = output_bus.emit(&OutputEvent::ToolExecuted {
                        turn_id,
                        tool_name: out.tool_name.clone(),
                        ok: out.ok,
                        summary: out.summary.clone(),
                    });
                    if out.ok && !out.summary.trim().is_empty() {
                        last_summary = out.summary.clone();
                        if out.tool_name == "calculate" {
                            world.record_calculation(out.summary.clone(), now);
                        } else {
                            world.record_her_activity(out.summary.clone(), now);
                        }
                    }
                    round_results.push(ActingRoundResult {
                        action: out.tool_name,
                        ok: out.ok,
                        summary: out.summary,
                    });
                    executed_calls.push(call);
                }
                Err(err) => {
                    round_results.push(ActingRoundResult {
                        action: call.action.clone(),
                        ok: false,
                        summary: err.to_string(),
                    });
                    executed_calls.push(call);
                }
            }
        }
        if blocked {
            break;
        }
        let thought = if !plan.thought.trim().is_empty() {
            plan.thought
        } else {
            executed_calls
                .iter()
                .map(|c| c.action.as_str())
                .collect::<Vec<_>>()
                .join("+")
        };
        rounds.push(ActingRoundHistory {
            thought,
            calls: executed_calls,
            results: round_results,
        });
        if !plan.should_continue {
            break;
        }
    }

    if executed_any || !last_summary.is_empty() {
        Some(ActingLoopOutcome {
            share,
            summary: last_summary,
        })
    } else {
        None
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
    let Some(plan) = SleepConsolidator::build_plan(&mind.db, tz, now) else {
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

    let locale_ctx = LocaleContext::new(wife_i18n::global().his().lang());
    let req = consolidation_aux_request(&locale_ctx.her(), &plan);
    let raw = brain
        .adapter_call(&req, cancel)
        .map_err(|e| anyhow!("consolidation brain call failed: {e}"))?;
    let Some(parsed) = parse_consolidation_output(&raw) else {
        let maint = apply_deterministic_maintenance(&mind.db, now);
        return Ok(Some(maint));
    };
    let report = SleepConsolidator::apply(&ConsolidationApplyRequest {
        db: &mind.db,
        memory: &mind.memory,
        plan: &plan,
        parsed_output: &parsed,
        now,
    });
    Ok(report)
}
