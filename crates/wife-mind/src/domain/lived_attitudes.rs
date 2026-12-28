//! Layer 2 Experiential & Habituation Layer (`WifeMemory v2`).
//! Models lived attitudes with biological habituation curves: acute first exposure spikes
//! `arousal_intensity`, repeated exposures smoothly habituate downward (`1 / (1 + k * repeats)`
//! modulated by recency/novelty recovery), while preserving earliest & peak `source_event_ids`
//! and evolving `attitude_summary`.
//!
//! Imports ONLY Layers 0-1 (zero sibling cycles, zero upper-layer imports).

use crate::core_types::clock::now_secs;
use crate::core_types::emotion_constants::{canonical_emotion_name, FeelingId};
use crate::core_types::sanitize::sanitize_untrusted_external_text;
use crate::core_types::spec::MindSpec;
use crate::storage::db::Database;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use wife_i18n::HerLocale;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LivedAttitude {
    pub id: i64,
    pub target: String,
    pub target_key: String,
    pub exposure_count: i64,
    pub arousal_intensity: f64,
    pub valence_bias: f64,
    pub dominant_emotion: String,
    pub attitude_summary: String,
    pub source_event_ids: Vec<i64>,
    #[serde(skip)]
    pub embedding: Option<Vec<u8>>,
    pub created_at: f64,
    pub updated_at: f64,
}

#[derive(Debug, Clone)]
pub struct ExposureInput<'a> {
    pub target: &'a str,
    pub arousal_intensity: f64,
    pub valence_bias: f64,
    pub dominant_emotion: &'a str,
    pub attitude_summary: &'a str,
    pub source_event_id: Option<i64>,
    pub embedding: Option<&'a [f32]>,
    pub now: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttitudeMatch {
    pub attitude: LivedAttitude,
    pub match_score: f64,
    pub emotion_delta_hint: f64,
}

pub fn normalize_target_key(target: &str) -> String {
    sanitize_untrusted_external_text(target)
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_")
}

fn f32_to_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn row_to_attitude(r: &rusqlite::Row<'_>) -> rusqlite::Result<LivedAttitude> {
    let ev_raw: String = r.get(8)?;
    let source_event_ids: Vec<i64> = serde_json::from_str(&ev_raw).unwrap_or_default();
    let emb: Option<Vec<u8>> = r.get(9)?;
    Ok(LivedAttitude {
        id: r.get(0)?,
        target: r.get(1)?,
        target_key: r.get(2)?,
        exposure_count: r.get(3)?,
        arousal_intensity: r.get(4)?,
        valence_bias: r.get(5)?,
        dominant_emotion: r.get(6)?,
        attitude_summary: r.get(7)?,
        source_event_ids,
        embedding: emb,
        created_at: r.get(10)?,
        updated_at: r.get(11)?,
    })
}

/// Computes biological habituation arousal for the `next_count`-th exposure (`>= 2`).
/// Repeated rapid exposures smoothly decay via `1 / (1 + k * repeats)` down toward
/// `min_arousal_floor`, with mild recency/novelty recovery after long absences.
pub fn habituated_arousal(
    prev_arousal: f64,
    incoming_arousal: f64,
    next_count: i64,
    elapsed_secs: f64,
) -> f64 {
    let spec = &MindSpec::global().habituation;
    let repeats = (next_count - 1).max(1) as f64;
    let base = prev_arousal.max(incoming_arousal).clamp(0.0, 1.0);
    let decay_factor = 1.0 / (1.0 + spec.decay_k * repeats);
    let elapsed = elapsed_secs.max(0.0);
    let recovery = if spec.recovery_half_life_secs > 0.0 && elapsed > 0.0 {
        let half = spec.recovery_half_life_secs;
        1.0 + spec.novelty_recovery * (1.0 - (-elapsed / half).exp())
    } else {
        1.0
    };
    let next = (base * decay_factor * recovery).clamp(spec.min_arousal_floor, 1.0);
    // Guarantee monotonic habituation when exposures occur rapidly without long absence recovery.
    if elapsed < spec.recovery_half_life_secs * 0.25 {
        next.min((prev_arousal * 0.96).max(spec.min_arousal_floor))
    } else {
        next
    }
}

fn merge_source_event_ids(existing: &[i64], incoming: Option<i64>, max_keep: usize) -> Vec<i64> {
    let mut out = existing.to_vec();
    if let Some(id) = incoming.filter(|&id| id > 0) {
        if !out.contains(&id) {
            out.push(id);
        }
    }
    // Preserve earliest anchor(s) plus latest exposures when bounding length.
    if out.len() > max_keep && max_keep >= 2 {
        let earliest = out[0];
        let tail_start = out.len() - (max_keep - 1);
        let mut compacted = Vec::with_capacity(max_keep);
        compacted.push(earliest);
        compacted.extend_from_slice(&out[tail_start..]);
        out = compacted;
    }
    out
}

/// Records an exposure to `input.target`, creating an acute attitude on first encounter or
/// smoothly habituating `arousal_intensity` and evolving `attitude_summary` on repeated encounters.
pub fn record_exposure(db: &Database, input: &ExposureInput<'_>) -> anyhow::Result<LivedAttitude> {
    let clean_target = sanitize_untrusted_external_text(input.target);
    let target_key = normalize_target_key(&clean_target);
    anyhow::ensure!(!target_key.is_empty(), "lived_attitude target must not be empty");
    let summary = sanitize_untrusted_external_text(input.attitude_summary);
    anyhow::ensure!(!summary.is_empty(), "lived_attitude summary must not be empty");

    let now = input.now.unwrap_or_else(now_secs);
    let incoming_arousal = input.arousal_intensity.clamp(0.0, 1.0);
    let incoming_valence = input.valence_bias.clamp(-1.0, 1.0);
    let emo = canonical_emotion_name(input.dominant_emotion);
    let emb_blob = input.embedding.filter(|v| !v.is_empty()).map(f32_to_blob);
    let spec = &MindSpec::global().habituation;

    let existing: Option<LivedAttitude> = db.with_conn(|conn| {
        conn.query_row(
            "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
             dominant_emotion, attitude_summary, source_event_ids, embedding, created_at, updated_at \
             FROM lived_attitudes WHERE target_key=?",
            [&target_key],
            row_to_attitude,
        )
        .optional()
        .ok()
        .flatten()
    });

    if let Some(prev) = existing {
        let next_count = prev.exposure_count.saturating_add(1);
        let elapsed = (now - prev.updated_at).max(0.0);
        let next_arousal =
            habituated_arousal(prev.arousal_intensity, incoming_arousal, next_count, elapsed);
        let alpha = spec.valence_ema_alpha.clamp(0.05, 0.95);
        let next_valence =
            ((1.0 - alpha) * prev.valence_bias + alpha * incoming_valence).clamp(-1.0, 1.0);
        let next_emo = if !emo.is_empty() {
            emo
        } else {
            prev.dominant_emotion.clone()
        };
        let next_events =
            merge_source_event_ids(&prev.source_event_ids, input.source_event_id, spec.max_source_event_ids);
        let events_json = serde_json::to_string(&next_events).unwrap_or_else(|_| "[]".to_string());
        let next_emb = emb_blob.or(prev.embedding.clone());

        db.with_conn(|conn| {
            conn.execute(
                "UPDATE lived_attitudes \
                 SET target=?, exposure_count=?, arousal_intensity=?, valence_bias=?, \
                     dominant_emotion=?, attitude_summary=?, source_event_ids=?, \
                     embedding=COALESCE(?, embedding), updated_at=? \
                 WHERE id=?",
                params![
                    &clean_target,
                    next_count,
                    next_arousal,
                    next_valence,
                    &next_emo,
                    &summary,
                    &events_json,
                    &next_emb,
                    now,
                    prev.id
                ],
            )
        })?;
        db.notify_changed();
        return Ok(LivedAttitude {
            id: prev.id,
            target: clean_target,
            target_key,
            exposure_count: next_count,
            arousal_intensity: next_arousal,
            valence_bias: next_valence,
            dominant_emotion: next_emo,
            attitude_summary: summary,
            source_event_ids: next_events,
            embedding: next_emb,
            created_at: prev.created_at,
            updated_at: now,
        });
    }

    let events: Vec<i64> = input.source_event_id.filter(|&id| id > 0).into_iter().collect();
    let events_json = serde_json::to_string(&events).unwrap_or_else(|_| "[]".to_string());
    let id = db.execute(
        "INSERT INTO lived_attitudes(target, target_key, exposure_count, arousal_intensity, \
         valence_bias, dominant_emotion, attitude_summary, source_event_ids, embedding, created_at, updated_at) \
         VALUES(?,?,1,?,?,?,?,?,?,?,?)",
        &[
            &clean_target,
            &target_key,
            &incoming_arousal,
            &incoming_valence,
            &emo,
            &summary,
            &events_json,
            &emb_blob,
            &now,
            &now,
        ],
    )?;
    Ok(LivedAttitude {
        id,
        target: clean_target,
        target_key,
        exposure_count: 1,
        arousal_intensity: incoming_arousal,
        valence_bias: incoming_valence,
        dominant_emotion: emo,
        attitude_summary: summary,
        source_event_ids: events,
        embedding: emb_blob,
        created_at: now,
        updated_at: now,
    })
}

/// Alias for evolving an attitude from new lived experience or offline CLS consolidation.
pub fn evolve_attitude(db: &Database, input: &ExposureInput<'_>) -> anyhow::Result<LivedAttitude> {
    record_exposure(db, input)
}

pub fn list_attitudes(db: &Database, limit: usize) -> Vec<LivedAttitude> {
    let cap = limit.max(1) as i64;
    db.with_conn(|conn| {
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
             dominant_emotion, attitude_summary, source_event_ids, embedding, created_at, updated_at \
             FROM lived_attitudes \
             ORDER BY updated_at DESC, id DESC LIMIT ?",
        ) else {
            return Vec::new();
        };
        stmt.query_map([cap], row_to_attitude)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    })
}

/// Fast 0-VRAM matcher returning active evolved attitudes + live emotional delta hints
/// for Subconscious Attention and L5/L3 prompt injection.
pub fn match_attitudes(
    db: &Database,
    targets: &[&str],
    query_vec: Option<&[f32]>,
    limit: usize,
) -> Vec<AttitudeMatch> {
    let all = list_attitudes(db, 128);
    if all.is_empty() {
        return Vec::new();
    }
    let spec = &MindSpec::global().habituation;
    let norm_targets: Vec<String> = targets
        .iter()
        .map(|t| normalize_target_key(t))
        .filter(|k| !k.is_empty())
        .collect();
    let raw_lower: Vec<String> = targets
        .iter()
        .map(|t| sanitize_untrusted_external_text(t).to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut matches = Vec::new();
    for att in all {
        let mut score = 0.0f64;
        for nt in &norm_targets {
            if att.target_key == *nt {
                score = score.max(1.0);
            } else if nt.contains(&att.target_key) || att.target_key.contains(nt.as_str()) {
                score = score.max(0.82);
            }
        }
        let att_low = att.target.to_lowercase();
        if !att_low.is_empty() {
            for rt in &raw_lower {
                if rt.contains(&att_low) {
                    score = score.max(0.86);
                }
            }
        }
        if let (Some(qv), Some(ref emb)) = (query_vec, &att.embedding) {
            let dim = qv.len();
            if dim > 0 && emb.len() == dim * 4 {
                let hits = wife_infer::embed_cpu::simd_batch_cosine_top_k(qv, emb, dim, 1);
                if let Some(&(_, cos)) = hits.first() {
                    let cos_f = cos as f64;
                    if cos_f >= spec.match_cosine_threshold {
                        score = score.max(cos_f);
                    }
                }
            }
        }
        if score > 0.0 {
            let delta = (att.valence_bias * att.arousal_intensity).clamp(-1.0, 1.0);
            matches.push(AttitudeMatch {
                attitude: att,
                match_score: score,
                emotion_delta_hint: delta,
            });
        }
    }
    matches.sort_by(|a, b| {
        b.match_score
            .total_cmp(&a.match_score)
            .then_with(|| b.attitude.updated_at.total_cmp(&a.attitude.updated_at))
            .then_with(|| a.attitude.id.cmp(&b.attitude.id))
    });
    matches.truncate(limit.max(1));
    matches
}

/// Formats a single `LivedAttitude` in `her_lang` via `wife-i18n` (zero raw English labels).
pub fn format_lived_attitude(her: &HerLocale<'_>, att: &LivedAttitude) -> String {
    let count = att.exposure_count.clamp(1, u32::MAX as i64) as u32;
    let intensity = format!("{:.2}", att.arousal_intensity.clamp(0.0, 1.0));
    let emo_raw = att.dominant_emotion.trim();
    if emo_raw.is_empty() {
        her.fmt_lived_attitude_item(count, &intensity, &att.attitude_summary, &att.target)
            .into_string()
    } else {
        let localized_emo = FeelingId::from_card_or_ascii(emo_raw)
            .map(|id| her.text(id.prompt_key()).into_string())
            .unwrap_or_else(|| emo_raw.to_string());
        her.fmt_lived_attitude_item_with_emotion(
            count,
            &localized_emo,
            &intensity,
            &att.attitude_summary,
            &att.target,
        )
        .into_string()
    }
}

/// Formats active lived attitudes for concise L3/L5 context injection in the given `HerLocale`.
pub fn render_active_attitudes_for_locale(
    db: &Database,
    her: &HerLocale<'_>,
    limit: usize,
) -> Vec<String> {
    let cap = if limit == 0 {
        MindSpec::global().habituation.max_active_attitudes
    } else {
        limit
    };
    list_attitudes(db, cap)
        .iter()
        .map(|a| format_lived_attitude(her, a))
        .collect()
}

/// Formats active lived attitudes for concise L3/L5 context injection using the global `her_lang`.
pub fn render_active_attitudes(db: &Database, limit: usize) -> Vec<String> {
    render_active_attitudes_for_locale(db, &wife_i18n::her(), limit)
}
