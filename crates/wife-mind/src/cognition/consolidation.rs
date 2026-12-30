//! Layer 3 Offline CLS (Complementary Learning Systems) Sleep/Idle Consolidation (`WifeMemory v2`).
//!
//! Evidence-locked (`E<id>` JSON schema) offline consolidation planner and applier for idle/sleep cycles:
//! 1. Unified `SleepConsolidator` over ONE monotonic `consolidated_turn_id` watermark with its OWN
//!    dedicated `PromptKey::AuxConsolidation` system prompt matching `consolidation_schema()`,
//! 2. Dedicated `episodic_bridge` builder strictly using `PromptKey::AuxEpisodicBridge`,
//! 3. Groups same-day `daily_slices` into coherent themed episodic memories,
//! 4. Merges duplicate/paraphrase `user_statement` rows via bi-temporal `supersede_memory`,
//! 5. Evolves `lived_attitudes` from recent lived experiences via biological habituation,
//! 6. Applies unified `emotion_peak` + native `memories.strength` reconsolidation decay & prunes expired rows.

use crate::cognition::brain::{production_max_tokens, AuxRequest, SamplingParams};
use crate::core_types::clock::now_secs;
use crate::core_types::continuous::{
    FastWeightConsolidationReport, FastWeightConsolidationSummary,
};
use crate::core_types::emotion_constants::canonical_emotion_name;
use crate::core_types::protocol::{task_object, RUNAWAY_MAX_CHARS};
use crate::core_types::sanitize::sanitize_untrusted_external_text;
use crate::core_types::spec::MindSpec;
use crate::domain::context_epoch::ContextEpochState;
use crate::domain::daily_slices::{load_state, DailySlice};
use crate::domain::lived_attitudes::{
    consolidate_fast_weight_summaries, evolve_attitude, ExposureInput,
};
use crate::domain::memory::{
    HippocampalHints, HotIndexSnapshot, Memory, MemoryExtra, RememberRequest, SupersedeRequest,
    WEB_SEARCH,
};
use crate::storage::db::{Database, EmotionPeakDecayParams};
use chrono::{FixedOffset, TimeZone};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use wife_i18n::{HerLocale, PromptKey};

/// Single monotonic turn watermark persisted in `kv` for unified `SleepConsolidator` passes.
pub const CONSOLIDATED_TURN_ID_KV_KEY: &str = "consolidated_turn_id";

/// Dedicated system prompt for offline CLS consolidation matching `consolidation_schema()`.
pub fn system_prompt(her: &HerLocale<'_>) -> String {
    her.text(PromptKey::AuxConsolidation).into_string()
}

/// Builds `[system, user]` messages for offline consolidation using `PromptKey::AuxConsolidation`.
pub fn consolidation_messages(
    her: &HerLocale<'_>,
    plan: &ConsolidationPlan,
) -> Vec<(String, String)> {
    vec![
        ("system".to_string(), system_prompt(her)),
        ("user".to_string(), plan.prompt.clone()),
    ]
}

/// Builds a schema-constrained `AuxRequest` for offline CLS consolidation strictly paired with
/// `PromptKey::AuxConsolidation` and `consolidation_schema()`.
pub fn consolidation_aux_request(her: &HerLocale<'_>, plan: &ConsolidationPlan) -> AuxRequest {
    AuxRequest {
        messages: consolidation_messages(her, plan),
        schema: Some(consolidation_schema()),
        max_tokens: production_max_tokens("reflect"),
        think: false,
        think_budget: None,
        sampling: SamplingParams::greedy(),
        adapter: String::new(),
        control_vectors: Vec::new(),
        task_id: "reflect".to_string(),
        images: Vec::new(),
    }
}

/// Builds `[system, user]` messages for `episodic_bridge` strictly using `PromptKey::AuxEpisodicBridge`.
pub fn episodic_bridge_messages(her: &HerLocale<'_>, turns_text: &str) -> Vec<(String, String)> {
    vec![
        (
            "system".to_string(),
            her.text(PromptKey::AuxEpisodicBridge).into_string(),
        ),
        ("user".to_string(), turns_text.to_string()),
    ]
}

/// Builds a schema-constrained `AuxRequest` for `episodic_bridge` strictly paired with
/// `PromptKey::AuxEpisodicBridge` and `ContextEpochState::bridge_json_schema()`.
pub fn episodic_bridge_aux_request(her: &HerLocale<'_>, turns_text: &str) -> AuxRequest {
    AuxRequest {
        messages: episodic_bridge_messages(her, turns_text),
        schema: Some(ContextEpochState::bridge_json_schema()),
        max_tokens: production_max_tokens("episodic_bridge"),
        think: false,
        think_budget: None,
        sampling: SamplingParams::greedy(),
        adapter: String::new(),
        control_vectors: Vec::new(),
        task_id: "episodic_bridge".to_string(),
        images: Vec::new(),
    }
}

/// Unified idle/sleep consolidator advancing ONE monotonic `consolidated_turn_id` watermark
/// strictly after validated JSON consolidation succeeds.
pub struct SleepConsolidator;

impl SleepConsolidator {
    pub fn watermark(db: &Database) -> i64 {
        db.get_kv(CONSOLIDATED_TURN_ID_KV_KEY)
            .and_then(|v| v.as_i64())
            .filter(|&id| id > 0)
            .unwrap_or(0)
    }

    pub fn advance_watermark(db: &Database, candidate_turn_id: i64) -> i64 {
        let current = Self::watermark(db);
        if candidate_turn_id > current {
            db.set_kv(CONSOLIDATED_TURN_ID_KV_KEY, &json!(candidate_turn_id));
            candidate_turn_id
        } else {
            current
        }
    }

    pub fn build_plan(db: &Database, tz: FixedOffset, now: f64) -> Option<ConsolidationPlan> {
        build_consolidation_plan(db, tz, now)
    }

    pub fn apply(req: &ConsolidationApplyRequest<'_>) -> Option<ConsolidationReport> {
        let report = apply_consolidation_output(req)?;
        if req.plan.to_turn_id > req.plan.from_turn_id {
            Self::advance_watermark(req.db, req.plan.to_turn_id);
        }
        Some(report)
    }
}

#[derive(Debug, Clone)]
pub struct ConsolidationPlan {
    pub day_key: String,
    pub prompt: String,
    pub slice_count: usize,
    pub duplicate_candidate_ids: Vec<i64>,
    pub visible_event_ids: BTreeSet<i64>,
    pub from_turn_id: i64,
    pub to_turn_id: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsolidationReport {
    pub themed_episodes_written: usize,
    pub duplicates_merged: usize,
    pub attitudes_evolved: usize,
    pub memories_decayed: usize,
    pub web_search_pruned: usize,
    pub tentative_profiles_pruned: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IdleSleepComputeReport {
    pub maintenance: ConsolidationReport,
    pub associations_decayed: usize,
    pub fast_weight_consolidation: FastWeightConsolidationReport,
    pub hot_index: HotIndexSnapshot,
}

pub struct ConsolidationApplyRequest<'a> {
    pub db: &'a Database,
    pub memory: &'a Memory,
    pub plan: &'a ConsolidationPlan,
    pub parsed_output: &'a Value,
    pub now: f64,
}

fn parse_event_eid(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let rest = s.strip_prefix('E').or_else(|| s.strip_prefix('e'))?;
    let id = rest.trim().parse::<i64>().ok()?;
    (id > 0).then_some(id)
}

fn parse_memory_mid(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let rest = s.strip_prefix('M').or_else(|| s.strip_prefix('m'))?;
    let id = rest.trim().parse::<i64>().ok()?;
    (id > 0).then_some(id)
}

/// Strict evidence-locked (`E<id>`) JSON Schema for offline CLS sleep/idle consolidation.
pub fn consolidation_schema() -> Value {
    let eid = json!({"type": "string", "x-wire-format": "event-id"});
    let mid = json!({"type": "string", "minLength": 2, "maxLength": 24});
    json!({
        "type": "object",
        "required": ["themed_episodes", "duplicate_merges", "attitude_updates"],
        "additionalProperties": false,
        "properties": {
            "themed_episodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["theme", "summary", "evidence_ids"],
                    "additionalProperties": false,
                    "properties": {
                        "theme": {"type": "string", "minLength": 1, "maxLength": 120},
                        "summary": {"type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS},
                        "evidence_ids": {"type": "array", "minItems": 1, "items": eid},
                        "entities": {"type": "array", "items": {"type": "string"}},
                        "trigger_cues": {"type": "string"}
                    }
                }
            },
            "duplicate_merges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["keep_id", "drop_ids", "merged_content", "evidence_ids"],
                    "additionalProperties": false,
                    "properties": {
                        "keep_id": mid,
                        "drop_ids": {"type": "array", "minItems": 1, "items": mid},
                        "merged_content": {"type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS},
                        "evidence_ids": {"type": "array", "items": eid},
                        "entities": {"type": "array", "items": {"type": "string"}},
                        "trigger_cues": {"type": "string"}
                    }
                }
            },
            "attitude_updates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["target", "arousal_intensity", "valence_bias", "dominant_emotion", "attitude_summary", "evidence_ids"],
                    "additionalProperties": false,
                    "properties": {
                        "target": {"type": "string", "minLength": 1, "maxLength": 120},
                        "arousal_intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "valence_bias": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                        "dominant_emotion": {"type": "string"},
                        "attitude_summary": {"type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS},
                        "evidence_ids": {"type": "array", "minItems": 1, "items": eid}
                    }
                }
            }
        }
    })
}

/// Parses and validates raw model output against `consolidation_schema()`.
pub fn parse_consolidation_output(raw: &str) -> Option<Value> {
    let val = task_object(raw)?;
    wife_infer::grammar::validate_against_schema(&val, &consolidation_schema()).then_some(val)
}

/// Builds an evidence-locked offline CLS consolidation plan from same-day `daily_slices`
/// and recent valid `user_statement` rows.
pub fn build_consolidation_plan(
    db: &Database,
    tz: FixedOffset,
    now: f64,
) -> Option<ConsolidationPlan> {
    let spec = &MindSpec::global().consolidation;
    let slices_state = load_state(db);
    let slices: Vec<DailySlice> = slices_state
        .slices
        .into_iter()
        .filter(|s| !s.text.trim().is_empty())
        .collect();

    let user_statements = db.list_valid_user_statements(now, spec.max_duplicate_candidates);

    let from_turn_id = SleepConsolidator::watermark(db);
    let new_turns = db.list_talk_events_after(from_turn_id, now);
    let to_turn_id = new_turns
        .iter()
        .map(|e| e.id)
        .max()
        .unwrap_or(from_turn_id);

    if slices.len() < spec.min_slices_for_theme
        && user_statements.len() < 2
        && new_turns.is_empty()
    {
        return None;
    }

    let mut visible_event_ids = BTreeSet::new();
    let mut parts = Vec::new();
    let day_key = if slices_state.day_key.is_empty() {
        tz.timestamp_opt(now as i64, 0)
            .single()
            .map(|dt| dt.format("%Y-%m-%d").to_string())
            .unwrap_or_default()
    } else {
        slices_state.day_key
    };
    parts.push(format!("[day] {day_key}"));

    if !new_turns.is_empty() {
        parts.push(String::new());
        parts.push("[dialogue_turns]".to_string());
        for ev in &new_turns {
            if ev.kind == "user" && db.verified_owner_event(ev.id).is_some() {
                visible_event_ids.insert(ev.id);
                parts.push(format!("[E{}] him: {}", ev.id, ev.text));
            } else if ev.kind == "self" {
                parts.push(format!("her: {}", ev.text));
            }
        }
    }

    if !slices.is_empty() {
        parts.push(String::new());
        parts.push("[daily_slices]".to_string());
        for s in slices.iter().take(spec.max_slices_per_theme * 3) {
            if let Some(eid) = s.source_event_id {
                if db.verified_owner_event(eid).is_some() {
                    visible_event_ids.insert(eid);
                    parts.push(format!("[E{eid}] [{}] {}", s.period, s.text));
                }
            } else {
                parts.push(format!("[{}] {}", s.period, s.text));
            }
        }
    }

    let mut duplicate_candidate_ids = Vec::new();
    if !user_statements.is_empty() {
        parts.push(String::new());
        parts.push("[user_statements]".to_string());
        for (mid, content, src_eid) in &user_statements {
            duplicate_candidate_ids.push(*mid);
            if let Some(eid) = src_eid {
                if db.verified_owner_event(*eid).is_some() {
                    visible_event_ids.insert(*eid);
                }
            }
            let ev_tag = src_eid
                .map(|e| format!(" (E{e})"))
                .unwrap_or_default();
            parts.push(format!("[M{mid}]{ev_tag} {content}"));
        }
    }

    Some(ConsolidationPlan {
        day_key,
        prompt: parts.join("\n"),
        slice_count: slices.len(),
        duplicate_candidate_ids,
        visible_event_ids,
        from_turn_id,
        to_turn_id,
    })
}

/// Pure deterministic offline maintenance (runs on every idle/sleep consolidation cycle):
/// 1. Applies unified reconsolidation decay to `memory_strength` and unreinforced `emotion_peak`
///    across all non-`self` memory kinds (protecting high-surprise/high-retention inflection rows).
/// 2. Decays and prunes stale `memory_associations` edges past half-life.
/// 3. Prunes expired `web_search` rows (`age > web_search_days`).
/// 4. Prunes stale unconfirmed `tentative` `user_understanding` rows (`locked = 0`, `age > tentative_prune_days`).
pub fn apply_deterministic_maintenance(db: &Database, now: f64) -> ConsolidationReport {
    apply_deterministic_maintenance_inner(db, now).0
}

fn apply_deterministic_maintenance_inner(db: &Database, now: f64) -> (ConsolidationReport, usize) {
    let eff_now = if now.is_finite() && now > 0.0 {
        now
    } else {
        now_secs()
    };
    let spec = MindSpec::global();
    let mut report = ConsolidationReport::default();

    // 1. Unified native memories.strength & emotion_peak reconsolidation decay (zero kv blob).
    let decay_s = spec.memory_decay.reconsolidation_decay_rate.clamp(0.0, 0.5);
    let _strength_decayed = db.decay_memory_strengths(decay_s);

    let base_rate = spec.memory_decay.emotion_peak_decay_rate.clamp(0.0, 0.5);
    let emo_decay_normal = (1.0 - base_rate).clamp(0.5, 1.0);
    let emo_decay_protected = (1.0 - base_rate * 0.25).clamp(0.85, 1.0);
    let emo_decay_habituated = (1.0 - (base_rate * 1.5).min(0.5)).clamp(0.5, 1.0);
    let high_surprise_floor = spec.living_memory.surprise_high_threshold;
    let protected_ret_min = spec.living_memory.surprise_protected_retention_min;
    let cutoff_stale_emo = eff_now - 86400.0;
    let decayed = db.decay_memory_emotion_peaks(&EmotionPeakDecayParams {
        normal_factor: emo_decay_normal,
        protected_factor: emo_decay_protected,
        habituated_factor: emo_decay_habituated,
        protected_retention_min: protected_ret_min,
        high_surprise_floor,
        stale_before_updated_at: cutoff_stale_emo,
    });
    report.memories_decayed = decayed;

    let living = &spec.living_memory;
    let decayed_assocs = db.decay_and_prune_memory_associations(
        eff_now,
        living.assoc_half_life_secs,
        living.assoc_prune_min_weight,
    );

    // 2. Prune expired web_search memories.
    let web_cutoff = eff_now - spec.memory_decay.web_search_days * 86400.0;
    let pruned_web = db.prune_memories_by_kind_before(WEB_SEARCH, web_cutoff);
    report.web_search_pruned = pruned_web;

    // 3. Prune stale unconfirmed tentative user_understanding rows.
    let tentative_cutoff = eff_now - spec.consolidation.tentative_prune_days * 86400.0;
    let pruned_tentative = db.retire_stale_tentative_understanding(eff_now, tentative_cutoff);
    report.tentative_profiles_pruned = pruned_tentative;

    if decayed > 0 || decayed_assocs > 0 || pruned_web > 0 || pruned_tentative > 0 {
        db.notify_changed();
    }
    (report, decayed_assocs)
}

/// Deterministic idle sleep-time compute channel (Letta):
/// Executes offline maintenance once (including association decay) and precomputes the
/// compact hot index (active threads, high-salience episodes, strong associative emotional anchors,
/// core attitudes, and confirmed profiles) into both RAM cache and `wife.db`.
pub fn run_idle_sleep_compute(
    memory: &Memory,
    character_epoch: u64,
    now: f64,
) -> anyhow::Result<IdleSleepComputeReport> {
    run_idle_sleep_compute_with_fast_weights(memory, character_epoch, &[], now)
}

/// Extended deterministic idle sleep-time compute channel (P5):
/// Consolidates waking fast-weight behavioral summaries into scoped `lived_attitudes` before
/// running offline maintenance and rebuilding the sub-ms read-only hot index.
pub fn run_idle_sleep_compute_with_fast_weights(
    memory: &Memory,
    character_epoch: u64,
    fast_weight_summaries: &[FastWeightConsolidationSummary],
    now: f64,
) -> anyhow::Result<IdleSleepComputeReport> {
    let eff_now = if now.is_finite() && now > 0.0 {
        now
    } else {
        now_secs()
    };
    let fast_weight_consolidation =
        consolidate_fast_weight_summaries(&memory.db, fast_weight_summaries, eff_now)?;
    let (mut maintenance, associations_decayed) =
        apply_deterministic_maintenance_inner(&memory.db, eff_now);
    maintenance.attitudes_evolved += fast_weight_consolidation.attitudes_updated;
    let hot_index = memory.rebuild_hot_index(character_epoch, Some(eff_now))?;
    Ok(IdleSleepComputeReport {
        maintenance,
        associations_decayed,
        fast_weight_consolidation,
        hot_index,
    })
}

/// Applies a validated offline CLS consolidation JSON output against `db`, `memory`, and
/// `lived_attitudes`, followed by deterministic maintenance.
pub fn apply_consolidation_output(req: &ConsolidationApplyRequest<'_>) -> Option<ConsolidationReport> {
    if !wife_infer::grammar::validate_against_schema(req.parsed_output, &consolidation_schema()) {
        return None;
    }
    let now = if req.now.is_finite() && req.now > 0.0 {
        req.now
    } else {
        now_secs()
    };
    let mut report = ConsolidationReport::default();

    let verify_eids = |arr: Option<&Vec<Value>>| -> Vec<i64> {
        let mut out = Vec::new();
        for v in arr.into_iter().flatten() {
            let Some(eid) = v.as_str().and_then(parse_event_eid) else {
                continue;
            };
            if req.plan.visible_event_ids.contains(&eid)
                && req.db.verified_owner_event(eid).is_some()
                && !out.contains(&eid)
            {
                out.push(eid);
            }
        }
        out
    };

    // 1. Group same-day daily_slices into themed episodic memories with lossless source_event_ids.
    if let Some(episodes) = req.parsed_output["themed_episodes"].as_array() {
        for ep in episodes {
            let eids = verify_eids(ep.get("evidence_ids").and_then(Value::as_array));
            if eids.is_empty() {
                continue;
            }
            let theme = sanitize_untrusted_external_text(
                ep["theme"].as_str().unwrap_or("").trim(),
            );
            let summary = sanitize_untrusted_external_text(
                ep["summary"].as_str().unwrap_or("").trim(),
            );
            if theme.is_empty() || summary.is_empty() {
                continue;
            }
            let entities: Vec<String> = ep
                .get("entities")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let trigger_cues = ep
                .get("trigger_cues")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let content = format!("[{} | {}] {}", req.plan.day_key, theme, summary);
            let primary_eid = eids.last().copied();
            if req
                .memory
                .remember_hippocampal(&RememberRequest {
                    content: &content,
                    kind: "experience",
                    source_event_id: primary_eid,
                    source_event_ids: &eids,
                    at: Some(now),
                    extra: MemoryExtra {
                        scene_context: &theme,
                        ..Default::default()
                    },
                    hints: HippocampalHints {
                        entities: &entities,
                        trigger_cues,
                    },
                    ..Default::default()
                })
                .is_some()
            {
                report.themed_episodes_written += 1;
            }
        }
    }

    // 2. Merge duplicate/paraphrase user_statements via bi-temporal supersede_memory.
    if let Some(merges) = req.parsed_output["duplicate_merges"].as_array() {
        for m in merges {
            let Some(keep_id) = m.get("keep_id").and_then(Value::as_str).and_then(parse_memory_mid) else {
                continue;
            };
            if !req.plan.duplicate_candidate_ids.contains(&keep_id) {
                continue;
            }
            let drop_ids: Vec<i64> = m
                .get("drop_ids")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .filter_map(parse_memory_mid)
                        .filter(|id| *id != keep_id && req.plan.duplicate_candidate_ids.contains(id))
                        .collect()
                })
                .unwrap_or_default();
            if drop_ids.is_empty() {
                continue;
            }
            let merged_content = sanitize_untrusted_external_text(
                m["merged_content"].as_str().unwrap_or("").trim(),
            );
            if merged_content.is_empty() {
                continue;
            }
            let eids = verify_eids(m.get("evidence_ids").and_then(Value::as_array));
            let entities: Vec<String> = m
                .get("entities")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let trigger_cues = m
                .get("trigger_cues")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if let Some(new_id) = req.memory.supersede_memory(&SupersedeRequest {
                old_id: keep_id,
                new_content: &merged_content,
                source_event_id: eids.last().copied(),
                source_event_ids: &eids,
                hints: HippocampalHints {
                    entities: &entities,
                    trigger_cues,
                },
                now: Some(now),
                user_only: true,
            }) {
                for did in drop_ids {
                    let _ = req.db.expire_memory_at(did, now);
                    let _ = req.db.upsert_directed_memory_link(&crate::storage::db::MemoryLinkWrite {
                        src_id: new_id,
                        dst_id: did,
                        weight: 0.90,
                        rel_type: "supersedes",
                        now,
                    });
                }
                report.duplicates_merged += 1;
            }
        }
    }

    // 3. Evolve lived_attitudes from verified recent lived experiences.
    if let Some(updates) = req.parsed_output["attitude_updates"].as_array() {
        for upd in updates {
            let eids = verify_eids(upd.get("evidence_ids").and_then(Value::as_array));
            if eids.is_empty() {
                continue;
            }
            let target = upd["target"].as_str().unwrap_or("");
            let arousal = upd["arousal_intensity"].as_f64().unwrap_or(0.5);
            let valence = upd["valence_bias"].as_f64().unwrap_or(0.0);
            let emo = canonical_emotion_name(upd["dominant_emotion"].as_str().unwrap_or(""));
            let summary = upd["attitude_summary"].as_str().unwrap_or("");
            if evolve_attitude(
                req.db,
                &ExposureInput {
                    target,
                    arousal_intensity: arousal,
                    valence_bias: valence,
                    dominant_emotion: &emo,
                    attitude_summary: summary,
                    source_event_id: eids.last().copied(),
                    embedding: None,
                    now: Some(now),
                },
            )
            .is_ok()
            {
                report.attitudes_evolved += 1;
            }
        }
    }

    // 4. Deterministic maintenance (unified decay + expired web_search + stale tentative profile pruning).
    let maint = apply_deterministic_maintenance(req.db, now);
    report.memories_decayed = maint.memories_decayed;
    report.web_search_pruned = maint.web_search_pruned;
    report.tentative_profiles_pruned = maint.tentative_profiles_pruned;

    Some(report)
}

#[cfg(test)]
mod fast_weight_consolidation_tests {
    use super::*;
    use crate::domain::lived_attitudes::list_scoped_attitudes;
    use std::sync::Arc;

    #[test]
    fn sleep_compute_consolidates_high_surprise_fast_weights_and_skips_low_surprise() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let now = 1_770_000_000.0;
        let summaries = vec![
            FastWeightConsolidationSummary {
                scope: "late_night".into(),
                target: "sudden_cough_during_story".into(),
                summary: "He coughed sharply mid-sentence; pausing gently helped.".into(),
                dominant_emotion: "worried".into(),
                peak_surprise: 0.85,
                mean_arousal: 0.72,
                valence_bias: -0.25,
                frobenius_norm: 1.4,
                active_head_count: 4,
                source_event_id: None,
                observed_at: now - 30.0,
            },
            FastWeightConsolidationSummary {
                scope: "daily".into(),
                target: "routine_typing_hum".into(),
                summary: "Routine quiet typing.".into(),
                dominant_emotion: "relaxed".into(),
                peak_surprise: 0.05,
                mean_arousal: 0.10,
                valence_bias: 0.10,
                frobenius_norm: 0.2,
                active_head_count: 1,
                source_event_id: None,
                observed_at: now - 15.0,
            },
        ];

        let report = run_idle_sleep_compute_with_fast_weights(&mem, 3, &summaries, now).unwrap();
        assert_eq!(report.fast_weight_consolidation.summaries_considered, 2);
        assert_eq!(report.fast_weight_consolidation.attitudes_updated, 1);
        assert_eq!(report.fast_weight_consolidation.skipped_low_surprise, 1);
        assert_eq!(report.maintenance.attitudes_evolved, 1);

        let scoped = list_scoped_attitudes(&db, Some("late_night"), 8);
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].attitude.target, "sudden_cough_during_story");
        assert!(list_scoped_attitudes(&db, Some("daily"), 8).is_empty());
    }

    #[test]
    fn sleep_consolidator_uses_dedicated_prompts_and_advances_watermark_only_on_valid_json() {
        use wife_i18n::{Lang, LocaleContext};
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let now = 1_770_000_000.0;

        let e1 = db
            .add_event("user", "started brewing matcha every morning", "master", Some(now), Default::default())
            .unwrap();
        let plan = SleepConsolidator::build_plan(&db, tz, now + 10.0).unwrap();
        assert_eq!(plan.from_turn_id, 0);
        assert_eq!(plan.to_turn_id, e1);

        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let req = consolidation_aux_request(&her, &plan);
        assert_eq!(req.messages[0].1, her.text(PromptKey::AuxConsolidation).as_str());
        assert_ne!(req.messages[0].1, her.text(PromptKey::AuxReflection).as_str());

        let bridge_req = episodic_bridge_aux_request(&her, "turn log");
        assert_eq!(
            bridge_req.messages[0].1,
            her.text(PromptKey::AuxEpisodicBridge).as_str()
        );
        assert_ne!(
            bridge_req.messages[0].1,
            her.text(PromptKey::AuxReflection).as_str()
        );

        // Invalid JSON MUST NOT advance consolidated_turn_id watermark!
        let bad = json!({"wrong_key": []});
        assert!(SleepConsolidator::apply(&ConsolidationApplyRequest {
            db: &db,
            memory: &mem,
            plan: &plan,
            parsed_output: &bad,
            now: now + 20.0,
        })
        .is_none());
        assert_eq!(SleepConsolidator::watermark(&db), 0);

        // Valid JSON advances watermark monotonically!
        let good = json!({
            "themed_episodes": [{
                "theme": "Morning matcha",
                "summary": "He started brewing matcha every morning",
                "evidence_ids": [format!("E{e1}")]
            }],
            "duplicate_merges": [],
            "attitude_updates": []
        });
        let report = SleepConsolidator::apply(&ConsolidationApplyRequest {
            db: &db,
            memory: &mem,
            plan: &plan,
            parsed_output: &good,
            now: now + 30.0,
        })
        .unwrap();
        assert_eq!(report.themed_episodes_written, 1);
        assert_eq!(SleepConsolidator::watermark(&db), e1);
    }
}
