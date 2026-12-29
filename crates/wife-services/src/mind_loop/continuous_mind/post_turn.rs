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
use wife_mind::acting::{self, ActRenderRequest};
use wife_mind::brain::{BrainClient, Mind, SamplingParams, TurnRequest};
use wife_mind::consolidation::{
    apply_consolidation_output, apply_deterministic_maintenance, build_consolidation_plan,
    consolidation_schema, parse_consolidation_output, ConsolidationApplyRequest,
    ConsolidationReport,
};
use wife_mind::context_epoch::{ContextEpochState, StageArchiveInput};
use wife_mind::core_types::spec::MindSpec;
use wife_mind::listening::{self, ListenApplyRequest};
use wife_mind::lived_attitudes::{record_exposure, ExposureInput};
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::reflection::{
    self, ApplyReflectionRequest, ProfileApplyRequest, ProfilePromptRequest,
};
use wife_mind::relationship::RelationshipState;
use wife_mind::slots::SlotId;

use crate::engines::traits::ServicesSpec;
use crate::outputs::tools::tool_dispatcher::{
    ToolContext, ToolExecutorBackend, ToolInvocation,
};
use crate::outputs::{ExpressionEvent, OutputRegistry};
use crate::senses::world_state::{Activation, LiveWorld};

use super::tools_schema::build_declared_tools;
use super::{format_time_anchor, ContinuousMind, MindLoopState};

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
    pub(super) tools: Arc<dyn ToolExecutorBackend>,
    pub(super) tool_ctx: ToolContext,
    pub(super) outputs: Arc<OutputRegistry>,
    pub(super) world: Arc<LiveWorld>,
    pub(super) his_lang: Lang,
    pub(super) payload: PostTurnPayload,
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
            his_lang: *self.his_lang.read(),
            now,
        });
    }

    pub(super) fn schedule_post_turn(&self, payload: PostTurnPayload) {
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

pub(super) fn submit_post_turn_job(job: PostTurnJob<'_>) {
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
        if !plan
            .get("continue")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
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
