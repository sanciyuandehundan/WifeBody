//! Layer 2 Experiential & Habituation Layer (`WifeMemory v2`).
//! Models lived attitudes with biological habituation curves: acute first exposure spikes
//! `arousal_intensity`, repeated exposures smoothly habituate downward (`1 / (1 + k * repeats)`
//! modulated by recency/novelty recovery), while preserving earliest & peak `source_event_ids`
//! and evolving `attitude_summary`.
//!
//! Imports ONLY Layers 0-1 (zero sibling cycles, zero upper-layer imports).

use crate::core_types::clock::now_secs;
use crate::core_types::continuous::{
    FastWeightConsolidationReport, FastWeightConsolidationSummary,
};
use crate::core_types::emotion_constants::{canonical_emotion_name, FeelingId};
use crate::core_types::sanitize::sanitize_untrusted_external_text;
use crate::core_types::spec::MindSpec;
use crate::storage::db::{Database, SurpriseStateRow};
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

#[derive(Debug, Clone, Default)]
pub struct SurpriseObservation<'a> {
    pub scope: &'a str,
    pub embedding: Option<&'a [f32]>,
    pub emotion_peak: f64,
    pub valence: f64,
    pub state_shift: f64,
    pub now: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurpriseUpdate {
    pub scope_key: String,
    pub novelty: f64,
    pub vector_novelty: f64,
    pub state_novelty: f64,
    pub previous_momentum: f64,
    pub surprise_momentum: f64,
    pub effective_surprise: f64,
    pub sample_count: i64,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct HabituationCurveInput {
    pub prev_arousal: f64,
    pub incoming_arousal: f64,
    pub next_count: i64,
    pub elapsed_secs: f64,
    pub surprise_momentum: f64,
}

#[derive(Debug, Clone)]
pub struct ScopedExposureInput<'a> {
    pub exposure: ExposureInput<'a>,
    pub scope: &'a str,
    pub state_shift: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopedLivedAttitude {
    pub attitude: LivedAttitude,
    pub scope: String,
    pub surprise_momentum: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScopedAttitudeUpdate {
    pub attitude: LivedAttitude,
    pub scope: String,
    pub surprise: SurpriseUpdate,
}

fn fnv1a64_hex(input: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in input.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

pub fn normalize_scope_key(scope: &str) -> String {
    let canonical = scope
        .trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_");
    if canonical.is_empty() {
        return "daily".to_string();
    }
    let mut ascii_slug = String::new();
    let mut prev_sep = false;
    let mut has_non_ascii = false;
    for ch in canonical.chars() {
        if ch.is_ascii_alphanumeric() {
            ascii_slug.push(ch);
            prev_sep = false;
        } else if matches!(ch, '_' | '-' | ':') {
            if !ascii_slug.is_empty() && !prev_sep {
                ascii_slug.push('_');
                prev_sep = true;
            }
        } else if !ch.is_ascii() {
            has_non_ascii = true;
        }
    }
    let trimmed = ascii_slug.trim_matches('_');
    if !has_non_ascii && !trimmed.is_empty() && trimmed.len() <= 48 && trimmed.len() == canonical.len() {
        return trimmed.to_string();
    }
    if !has_non_ascii && !trimmed.is_empty() && trimmed.len() <= 48 {
        // Pure ASCII with punctuation/colon normalization only: keep deterministic hash if punctuation differed
        // except simple '-'/' ' separators.
        let simple_sep_only = canonical
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ' '));
        if simple_sep_only {
            return trimmed.to_string();
        }
    }
    let digest = fnv1a64_hex(&canonical);
    let raw_prefix: String = trimmed.chars().take(31).collect();
    let prefix = raw_prefix.trim_end_matches('_');
    if prefix.is_empty() {
        format!("u_{digest}")
    } else {
        format!("{prefix}_{digest}")
    }
}

fn unit_normalize_f32(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() {
        return None;
    }
    let norm = vec
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(vec.iter().map(|&x| ((x as f64) / norm) as f32).collect())
}

fn blob_to_f32(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.is_empty() || blob.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(blob.len() / 4);
    for ch in blob.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Some(out)
}

fn scoped_target_key(scope_key: &str, clean_target: &str) -> String {
    let base = normalize_target_key(clean_target);
    if base.is_empty() || scope_key == "daily" {
        base
    } else {
        format!("{scope_key}::{base}")
    }
}

/// Pure numerical Titans/MIRAS recursive surprise-momentum update:
/// `surprise_momentum = eta_eff * prev + (1 - eta_eff) * novelty`,
/// driven strictly by embedding cosine novelty and emotion/state shift scalars (zero regex, zero wordlists).
pub fn update_surprise_momentum(
    db: &Database,
    obs: &SurpriseObservation<'_>,
) -> anyhow::Result<SurpriseUpdate> {
    let spec = &MindSpec::global().living_memory;
    let scope_key = if obs.scope.trim().is_empty() {
        "global".to_string()
    } else {
        normalize_scope_key(obs.scope)
    };
    let now = obs
        .now
        .filter(|v| v.is_finite())
        .unwrap_or_else(now_secs);
    let peak = if obs.emotion_peak.is_finite() {
        obs.emotion_peak.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let valence = if obs.valence.is_finite() {
        obs.valence.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let state_shift = if obs.state_shift.is_finite() {
        obs.state_shift.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let prev = db.load_surprise_state(&scope_key);
    let prev_momentum = prev.as_ref().map(|p| p.momentum.clamp(0.0, 1.0)).unwrap_or(0.0);
    let prev_emo = prev.as_ref().map(|p| p.ema_emotion_peak.clamp(0.0, 1.0)).unwrap_or(0.0);
    let prev_val = prev.as_ref().map(|p| p.ema_valence.clamp(-1.0, 1.0)).unwrap_or(0.0);
    let prev_count = prev.as_ref().map(|p| p.sample_count.max(0)).unwrap_or(0);
    let dt = prev
        .as_ref()
        .map(|p| (now - p.updated_at).max(0.0))
        .unwrap_or(0.0);

    let incoming_unit = obs.embedding.and_then(unit_normalize_f32);
    let prev_unit = prev
        .as_ref()
        .and_then(|p| p.ema_embedding.as_deref())
        .and_then(blob_to_f32)
        .and_then(|v| unit_normalize_f32(&v));

    let vector_novelty = match (&incoming_unit, &prev_unit) {
        (Some(cur), Some(ema)) if cur.len() == ema.len() => {
            let cos = (wife_infer::cpu_simd::dot_f32_simd(cur, ema) as f64).clamp(-1.0, 1.0);
            (1.0 - cos.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        }
        (Some(_), _) => 1.0,
        (None, _) => 0.0,
    };

    let emo_delta = (peak - prev_emo).abs().clamp(0.0, 1.0);
    let val_delta = ((valence - prev_val).abs() * 0.5).clamp(0.0, 1.0);
    let emo_inflection = if peak >= spec.surprise_inflection_emotion_floor {
        peak
    } else {
        0.0
    };
    let state_novelty = (0.45 * emo_delta + 0.30 * val_delta + 0.25 * state_shift)
        .max(0.80 * emo_inflection)
        .clamp(0.0, 1.0);

    let novelty = if incoming_unit.is_some() {
        (0.60 * vector_novelty + 0.40 * state_novelty)
            .max(0.85 * state_novelty)
            .clamp(0.0, 1.0)
    } else {
        state_novelty
    };

    let eta = spec.surprise_eta.clamp(0.05, 0.95);
    let hl = spec.surprise_momentum_half_life_secs.max(60.0);
    let eta_eff = (eta * 2.0f64.powf(-dt / hl)).clamp(0.0, 0.95);
    let surprise_momentum = (eta_eff * prev_momentum + (1.0 - eta_eff) * novelty).clamp(0.0, 1.0);
    let effective_surprise = surprise_momentum.max(novelty * 0.85).clamp(0.0, 1.0);

    let beta = spec.surprise_ema_beta.clamp(0.05, 0.95);
    let next_ema_embedding = match (&incoming_unit, &prev_unit) {
        (Some(cur), Some(ema)) if cur.len() == ema.len() => {
            let blended: Vec<f32> = ema
                .iter()
                .zip(cur.iter())
                .map(|(&e, &c)| ((1.0 - beta) as f32) * e + (beta as f32) * c)
                .collect();
            unit_normalize_f32(&blended).map(|u| f32_to_blob(&u))
        }
        (Some(cur), _) => Some(f32_to_blob(cur)),
        (None, Some(ema)) => Some(f32_to_blob(ema)),
        (None, None) => None,
    };
    let next_emo = if prev_count == 0 {
        peak
    } else {
        ((1.0 - beta) * prev_emo + beta * peak).clamp(0.0, 1.0)
    };
    let next_val = if prev_count == 0 {
        valence
    } else {
        ((1.0 - beta) * prev_val + beta * valence).clamp(-1.0, 1.0)
    };
    let next_count = prev_count.saturating_add(1);

    db.save_surprise_state(&SurpriseStateRow {
        scope_key: scope_key.clone(),
        momentum: surprise_momentum,
        ema_embedding: next_ema_embedding,
        ema_emotion_peak: next_emo,
        ema_valence: next_val,
        sample_count: next_count,
        updated_at: now,
    })?;

    Ok(SurpriseUpdate {
        scope_key,
        novelty,
        vector_novelty,
        state_novelty,
        previous_momentum: prev_momentum,
        surprise_momentum,
        effective_surprise,
        sample_count: next_count,
        updated_at: now,
    })
}

pub fn current_surprise_momentum(db: &Database, scope: &str) -> f64 {
    let key = if scope.trim().is_empty() {
        "global".to_string()
    } else {
        normalize_scope_key(scope)
    };
    db.load_surprise_state(&key)
        .map(|s| s.momentum.clamp(0.0, 1.0))
        .unwrap_or(0.0)
}

/// Surprise-modulated biological habituation curve:
/// Routine low-surprise exposures monotonically habituate via `1 / (1 + k * repeats)`,
/// while high surprise momentum provides bounded dishabituation so sudden emotional/contextual
/// inflection points break through routine numbness.
pub fn habituated_arousal_with_surprise(input: &HabituationCurveInput) -> f64 {
    let prev = if input.prev_arousal.is_finite() {
        input.prev_arousal.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let incoming = if input.incoming_arousal.is_finite() {
        input.incoming_arousal.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let elapsed = if input.elapsed_secs.is_finite() {
        input.elapsed_secs.max(0.0)
    } else {
        0.0
    };
    let base = habituated_arousal(prev, incoming, input.next_count, elapsed);
    let living = &MindSpec::global().living_memory;
    let hab = &MindSpec::global().habituation;
    let momentum = if input.surprise_momentum.is_finite() {
        input.surprise_momentum.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if momentum <= living.surprise_habituation_threshold {
        return base;
    }
    let denom = (1.0 - living.surprise_habituation_threshold).max(0.05);
    let excess = ((momentum - living.surprise_habituation_threshold) / denom).clamp(0.0, 1.0);
    let lift = living.surprise_dishabituation_gain * excess * incoming;
    (base + lift).clamp(hab.min_arousal_floor, 1.0)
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

/// HabitusMem + Titans scoped exposure recorder:
/// Updates per-scope surprise momentum and records/evolves the attitude isolated by situational `scope`
/// (`daily`, `late_night`, `intimate`, `gaming`, etc.) so contexts never cross-habituate.
pub fn record_scoped_exposure(
    db: &Database,
    input: &ScopedExposureInput<'_>,
) -> anyhow::Result<ScopedAttitudeUpdate> {
    let clean_target = sanitize_untrusted_external_text(input.exposure.target);
    let scope_key = normalize_scope_key(input.scope);
    let target_key = scoped_target_key(&scope_key, &clean_target);
    anyhow::ensure!(!target_key.is_empty(), "lived_attitude target must not be empty");
    let summary = sanitize_untrusted_external_text(input.exposure.attitude_summary);
    anyhow::ensure!(!summary.is_empty(), "lived_attitude summary must not be empty");

    let now = input
        .exposure
        .now
        .filter(|v| v.is_finite())
        .unwrap_or_else(now_secs);
    let incoming_arousal = if input.exposure.arousal_intensity.is_finite() {
        input.exposure.arousal_intensity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let incoming_valence = if input.exposure.valence_bias.is_finite() {
        input.exposure.valence_bias.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let emo = canonical_emotion_name(input.exposure.dominant_emotion);
    let emb_blob = input.exposure.embedding.filter(|v| !v.is_empty()).map(f32_to_blob);
    let spec = &MindSpec::global().habituation;

    let surprise_scope = format!("attitude_{target_key}");
    let surprise = update_surprise_momentum(
        db,
        &SurpriseObservation {
            scope: &surprise_scope,
            embedding: input.exposure.embedding,
            emotion_peak: incoming_arousal,
            valence: incoming_valence,
            state_shift: input.state_shift,
            now: Some(now),
        },
    )?;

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
        let next_arousal = habituated_arousal_with_surprise(&HabituationCurveInput {
            prev_arousal: prev.arousal_intensity,
            incoming_arousal,
            next_count,
            elapsed_secs: elapsed,
            surprise_momentum: surprise.effective_surprise,
        });
        let alpha = spec.valence_ema_alpha.clamp(0.05, 0.95);
        let next_valence =
            ((1.0 - alpha) * prev.valence_bias + alpha * incoming_valence).clamp(-1.0, 1.0);
        let next_emo = if !emo.is_empty() {
            emo
        } else {
            prev.dominant_emotion.clone()
        };
        let next_events = merge_source_event_ids(
            &prev.source_event_ids,
            input.exposure.source_event_id,
            spec.max_source_event_ids,
        );
        let events_json = serde_json::to_string(&next_events).unwrap_or_else(|_| "[]".to_string());
        let next_emb = emb_blob.or(prev.embedding.clone());

        db.with_conn(|conn| {
            conn.execute(
                "UPDATE lived_attitudes \
                 SET target=?, exposure_count=?, arousal_intensity=?, valence_bias=?, \
                     dominant_emotion=?, attitude_summary=?, source_event_ids=?, \
                     embedding=COALESCE(?, embedding), scope=?, surprise_momentum=?, updated_at=? \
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
                    &scope_key,
                    surprise.surprise_momentum,
                    now,
                    prev.id
                ],
            )
        })?;
        db.notify_changed();
        return Ok(ScopedAttitudeUpdate {
            attitude: LivedAttitude {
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
            },
            scope: scope_key,
            surprise,
        });
    }

    let events: Vec<i64> = input
        .exposure
        .source_event_id
        .filter(|&id| id > 0)
        .into_iter()
        .collect();
    let events_json = serde_json::to_string(&events).unwrap_or_else(|_| "[]".to_string());
    let id = db.execute(
        "INSERT INTO lived_attitudes(target, target_key, exposure_count, arousal_intensity, \
         valence_bias, dominant_emotion, attitude_summary, source_event_ids, embedding, scope, surprise_momentum, created_at, updated_at) \
         VALUES(?,?,1,?,?,?,?,?,?,?,?,?,?)",
        &[
            &clean_target,
            &target_key,
            &incoming_arousal,
            &incoming_valence,
            &emo,
            &summary,
            &events_json,
            &emb_blob,
            &scope_key,
            &surprise.surprise_momentum,
            &now,
            &now,
        ],
    )?;
    Ok(ScopedAttitudeUpdate {
        attitude: LivedAttitude {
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
        },
        scope: scope_key,
        surprise,
    })
}

pub fn list_scoped_attitudes(db: &Database, scope: Option<&str>, limit: usize) -> Vec<ScopedLivedAttitude> {
    let cap = limit.max(1) as i64;
    let scope_filter = scope.map(normalize_scope_key);
    db.with_conn(|conn| {
        let decode = |r: &rusqlite::Row<'_>| -> rusqlite::Result<ScopedLivedAttitude> {
            let attitude = row_to_attitude(r)?;
            let scope: String = r.get(12)?;
            let surprise_momentum: f64 = r.get(13)?;
            Ok(ScopedLivedAttitude {
                attitude,
                scope,
                surprise_momentum,
            })
        };
        if let Some(ref sc) = scope_filter {
            let Ok(mut stmt) = conn.prepare(
                "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
                 dominant_emotion, attitude_summary, source_event_ids, embedding, created_at, updated_at, \
                 scope, surprise_momentum \
                 FROM lived_attitudes WHERE scope=?1 \
                 ORDER BY updated_at DESC, id DESC LIMIT ?2",
            ) else {
                return Vec::new();
            };
            stmt.query_map(params![sc, cap], decode)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .collect()
        } else {
            let Ok(mut stmt) = conn.prepare(
                "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
                 dominant_emotion, attitude_summary, source_event_ids, embedding, created_at, updated_at, \
                 scope, surprise_momentum \
                 FROM lived_attitudes \
                 ORDER BY updated_at DESC, id DESC LIMIT ?1",
            ) else {
                return Vec::new();
            };
            stmt.query_map([cap], decode)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .collect()
        }
    })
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

/// Pure Layer-2 sleep-time behavioral consolidation mapping high-surprise waking fast-weight
/// summaries into scoped `lived_attitudes` updates without cross-habituating distinct scopes.
pub fn consolidate_fast_weight_summaries(
    db: &Database,
    summaries: &[FastWeightConsolidationSummary],
    now: f64,
) -> FastWeightConsolidationReport {
    let eff_now = if now.is_finite() && now > 0.0 {
        now
    } else {
        now_secs()
    };
    let surprise_floor = MindSpec::global()
        .living_memory
        .surprise_habituation_threshold
        .clamp(0.0, 1.0);
    let mut report = FastWeightConsolidationReport::default();

    for item in summaries {
        report.summaries_considered += 1;
        let surprise = if item.peak_surprise.is_finite() {
            item.peak_surprise.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let f_norm = if item.frobenius_norm.is_finite() {
            item.frobenius_norm.max(0.0)
        } else {
            0.0
        };
        if surprise < surprise_floor || f_norm <= 1e-6 || item.active_head_count == 0 {
            report.skipped_low_surprise += 1;
            continue;
        }
        let target = item.target.trim();
        let summary = item.summary.trim();
        if target.is_empty() || summary.is_empty() {
            report.skipped_low_surprise += 1;
            continue;
        }
        let scope = if item.scope.trim().is_empty() {
            "daily"
        } else {
            item.scope.trim()
        };
        let arousal = if item.mean_arousal.is_finite() {
            item.mean_arousal.clamp(0.0, 1.0)
        } else {
            surprise
        };
        let valence = if item.valence_bias.is_finite() {
            item.valence_bias.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let ts = if item.observed_at.is_finite() && item.observed_at > 0.0 {
            item.observed_at
        } else {
            eff_now
        };
        let updated = record_scoped_exposure(
            db,
            &ScopedExposureInput {
                exposure: ExposureInput {
                    target,
                    arousal_intensity: arousal,
                    valence_bias: valence,
                    dominant_emotion: item.dominant_emotion.trim(),
                    attitude_summary: summary,
                    source_event_id: item.source_event_id,
                    embedding: None,
                    now: Some(ts),
                },
                scope,
                state_shift: surprise,
            },
        );
        if updated.is_ok() {
            report.attitudes_updated += 1;
        }
    }

    report
}
