//! Typed memories, unified `memory_edges` (structural links + REALM 1-hop associations),
//! and episodic bridge repository methods on `Database`.

use super::{normalize_rel_type, now_secs, Database, OWNER_WORDS, VALID_MEMORY_AT};
use rusqlite::{params, OptionalExtension};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct CommitEpisodicArchiveRow<'a> {
    pub epoch_state_json: &'a str,
    pub epoch_id: u64,
    pub her_lang: &'a str,
    pub bridge_text: &'a str,
    pub entities: &'a [String],
    pub open_threads: &'a [String],
    pub cut_event_id: Option<i64>,
    pub now: f64,
}

#[derive(Debug, Clone)]
pub struct MemoryLinkWrite<'a> {
    pub src_id: i64,
    pub dst_id: i64,
    pub weight: f64,
    pub rel_type: &'a str,
    pub now: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryAssociationRow {
    pub src_id: i64,
    pub dst_id: i64,
    pub weight: f64,
    pub co_recall_count: i64,
    pub updated_at: f64,
}

#[derive(Debug, Clone)]
pub struct ReconsolidationDbUpdate<'a> {
    pub memory_ids: &'a [i64],
    pub assoc_step: f64,
    pub assoc_max_weight: f64,
    pub assoc_half_life_secs: f64,
    pub salience_step: f64,
    pub salience_max_boost: f64,
    pub salience_half_life_secs: f64,
    pub strength_step: f64,
    pub strength_max: f64,
    pub feedback_gain: f64,
    pub max_co_recall_ids: usize,
    pub now: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReconsolidationDbStats {
    pub memories_boosted: usize,
    pub association_pairs_updated: usize,
    pub max_salience_after: f64,
    pub max_edge_weight_after: f64,
}

/// Active memory summary used by UI inspector (`wife-ui/src/state.rs`) without raw SQL.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveMemorySummary {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub updated_at: f64,
    pub source_channel: String,
    pub media_type: String,
    pub media_path: String,
}

/// Memory row used for event-linked backfill in prompt snapshots.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryBackfillRow {
    pub id: i64,
    pub content: String,
    pub kind: String,
    pub created_at: f64,
    pub source_channel: String,
    pub scene_context: String,
    pub media_type: String,
    pub media_path: String,
    pub emotion_name: String,
    pub felt_note: String,
}

/// Typed parameters for offline emotion peak decay during idle consolidation.
#[derive(Debug, Clone, Copy)]
pub struct EmotionPeakDecayParams {
    pub normal_factor: f64,
    pub protected_factor: f64,
    pub habituated_factor: f64,
    pub protected_retention_min: f64,
    pub high_surprise_floor: f64,
    pub stale_before_updated_at: f64,
}

/// Cursor describing the last processed portrait/reflection memory boundary.
#[derive(Debug, Clone, Copy)]
pub struct ProfileMemoryCursor {
    pub since_event_id: i64,
    pub since_mem_at: f64,
    pub since_mem_id: i64,
    pub now: f64,
}

/// Typed parameters for Titans/MIRAS surprise-momentum & retention-factor update on a memory row.
#[derive(Debug, Clone, Copy)]
pub struct SurpriseRetentionUpdate {
    pub memory_id: i64,
    pub surprise_score: f64,
    pub salience_boost: f64,
    pub retention_factor: f64,
    pub high_surprise_threshold: f64,
    pub inflection_emotion_floor: f64,
}

/// Typed parameters for inserting a new row into `memories`.
#[derive(Debug, Clone)]
pub struct MemoryInsertRow<'a> {
    pub kind: &'a str,
    pub content: &'a str,
    pub created_at: f64,
    pub updated_at: f64,
    pub source_event_id: Option<i64>,
    pub source_event_ids_json: &'a str,
    pub embedding: Option<&'a [u8]>,
    pub source_channel: &'a str,
    pub scene_context: &'a str,
    pub media_type: &'a str,
    pub media_path: &'a str,
    pub media_meta_json: &'a str,
    pub media_embedding: Option<&'a [u8]>,
    pub emotion_peak: f64,
    pub emotion_name: &'a str,
    pub felt_note: &'a str,
    pub valid_from: f64,
    pub entities_json: &'a str,
    pub trigger_cues: &'a str,
}

/// Typed parameters for deduplicated merge update of an existing memory row.
#[derive(Debug, Clone)]
pub struct MemoryMergeUpdate<'a> {
    pub id: i64,
    pub now: f64,
    pub peak: f64,
    pub next_scene: &'a str,
    pub scene_ctx: &'a str,
    pub embedding: Option<&'a [u8]>,
    pub emotion_name: &'a str,
    pub felt_note: &'a str,
    pub entities_json: &'a str,
    pub trigger_cues: &'a str,
    pub source_event_ids_json: &'a str,
    pub media_path: &'a str,
    pub media_meta_json: &'a str,
    pub media_embedding: Option<&'a [u8]>,
}

/// Typed parameters for CAS edit of a valid memory row.
#[derive(Debug, Clone)]
pub struct MemoryEditUpdate<'a> {
    pub id: i64,
    pub new_content: &'a str,
    pub now: f64,
    pub source_event_id: Option<i64>,
    pub embedding: Option<&'a [u8]>,
    pub entities_json: &'a str,
    pub trigger_cues: &'a str,
    pub expected_content: &'a str,
    pub expected_scene_context: &'a str,
}

/// Typed parameters for updating a habituated routine memory row.
#[derive(Debug, Clone)]
pub struct MemoryHabituatedUpdate<'a> {
    pub id: i64,
    pub now: f64,
    pub source_event_id: Option<i64>,
    pub source_event_ids_json: &'a str,
    pub entities_json: &'a str,
    pub trigger_cues: &'a str,
}

/// Typed query parameters for looking up a deduplication candidate in `memories`.
#[derive(Debug, Clone, Copy)]
pub struct ExistingMemoryQuery<'a> {
    pub kind: &'a str,
    pub content: &'a str,
    pub media_type: &'a str,
    pub media_sha256: &'a str,
    pub at: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExistingMemorySnapshot {
    pub id: i64,
    pub emotion_peak: f64,
    pub scene_context: String,
    pub emotion_name: String,
    pub felt_note: String,
    pub entities_json: String,
    pub trigger_cues: String,
    pub source_event_ids_json: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryEditSnapshot {
    pub kind: String,
    pub content: String,
    pub scene_context: String,
    pub entities_json: String,
    pub trigger_cues: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemorySupersedeSnapshot {
    pub kind: String,
    pub content: String,
    pub source_event_id: Option<i64>,
    pub source_event_ids_json: String,
    pub source_channel: String,
    pub scene_context: String,
    pub emotion_peak: f64,
    pub emotion_name: String,
    pub felt_note: String,
    pub entities_json: String,
    pub trigger_cues: String,
}

/// Typed parameters for atomic bi-temporal memory revision (`old.valid_until = now`, insert revised).
#[derive(Debug, Clone)]
pub struct MemoryReviseTx<'a> {
    pub old_id: i64,
    pub kind: &'a str,
    pub new_content: &'a str,
    pub now: f64,
    pub source_event_id: Option<i64>,
    pub source_event_ids_json: &'a str,
    pub embedding: Option<&'a [u8]>,
    pub source_channel: &'a str,
    pub scene_context: &'a str,
    pub emotion_peak: f64,
    pub emotion_name: &'a str,
    pub felt_note: &'a str,
    pub entities_json: &'a str,
    pub trigger_cues: &'a str,
}

/// Typed query parameters for habituated routine duplicate lookup.
#[derive(Debug, Clone, Copy)]
pub struct HabituatedDupQuery<'a> {
    pub kind: &'a str,
    pub now: f64,
    pub high_surprise_threshold: f64,
    pub protected_retention_min: f64,
    pub limit: usize,
}

/// Raw row returned for graph link scoring in `memory/recall_graph.rs`.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryLinkCandidateRow {
    pub id: i64,
    pub content: String,
    pub created_at: f64,
    pub entities_json: String,
    pub trigger_cues: String,
    pub embedding: Option<Vec<u8>>,
    pub media_type: String,
    pub media_embedding: Option<Vec<u8>>,
}

/// Typed query parameters for eligible recall scans in `memory/recall_graph.rs`.
#[derive(Debug, Clone, Copy)]
pub struct EligibleRecallQuery<'a> {
    pub felt_kind: &'a str,
    pub include_felt: bool,
    pub felt_cutoff_at: f64,
    pub when: f64,
}

/// Result of `Database::read_consistent_recall_rows`, separating committed cacheable snapshots
/// from uncommitted in-transaction reads (which must never pollute the committed row cache).
#[derive(Debug, Clone)]
pub enum ConsistentRecallRead {
    CacheHit,
    Committed {
        revision: (i64, i64),
        rows: Vec<RecallDbRow>,
    },
    Uncommitted(Vec<RecallDbRow>),
}

/// Typed inspection snapshot for one memory row (replaces raw SQL inspection in tests/diagnostics).
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryMetricsRow {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub updated_at: f64,
    pub valid_until: Option<f64>,
    pub revision_of: Option<i64>,
    pub salience_boost: f64,
    pub recall_count: i64,
    pub surprise_score: f64,
    pub retention_factor: f64,
    pub emotion_peak: f64,
    pub strength: f64,
    pub source_event_ids_json: String,
    pub entities_json: String,
    pub trigger_cues: String,
}

/// Full recall row decoded directly inside `storage::db::memory_repo` (zero `rusqlite` in `domain/`).
#[derive(Debug, Clone, PartialEq)]
pub struct RecallDbRow {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub created_at: f64,
    pub updated_at: f64,
    pub source_event_id: Option<i64>,
    pub source_event_ids_json: String,
    pub embedding_blob: Option<Arc<[u8]>>,
    pub source_channel: String,
    pub scene_context: String,
    pub media_type: String,
    pub media_path: String,
    pub media_embedding_blob: Option<Arc<[u8]>>,
    pub emotion_peak: f64,
    pub emotion_name: String,
    pub felt_note: String,
    pub valid_from: Option<f64>,
    pub valid_until: Option<f64>,
    pub entities_json: String,
    pub trigger_cues: String,
    pub salience_boost: f64,
    pub recall_count: i64,
    pub last_recalled_at: Option<f64>,
    pub surprise_score: f64,
    pub retention_factor: f64,
    pub strength: f64,
}

fn profile_memory_condition_sql() -> String {
    format!(
        "kind NOT IN ('self','lived','felt','portrait_history','web_search','perception','external','screen','vision','audio','media','addon') \
         AND coalesce(source_channel,'') NOT IN ('web_search','perception','vision','audio','media','addon') \
         AND (source_event_id IS NULL OR EXISTS(SELECT 1 FROM events WHERE id=memories.source_event_id AND {OWNER_WORDS})) \
         AND {VALID_MEMORY_AT}"
    )
}

fn decode_recall_db_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<RecallDbRow> {
    let raw_blob = |col: usize| -> Option<Arc<[u8]>> {
        let bytes = r.get_ref(col).ok()?.as_blob().ok()?;
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return None;
        }
        Some(Arc::from(bytes))
    };
    Ok(RecallDbRow {
        id: r.get(0)?,
        kind: r.get(1)?,
        content: r.get(2)?,
        created_at: r.get(3)?,
        updated_at: r.get(4)?,
        source_event_id: r.get(5)?,
        embedding_blob: raw_blob(6),
        source_channel: r.get(7)?,
        scene_context: r.get(8)?,
        media_type: r.get(9)?,
        media_path: r.get(10)?,
        media_embedding_blob: raw_blob(11),
        emotion_peak: r.get(12)?,
        emotion_name: r.get(13)?,
        felt_note: r.get(14)?,
        valid_from: r.get(15)?,
        valid_until: r.get(16)?,
        entities_json: r.get(17)?,
        trigger_cues: r.get(18)?,
        source_event_ids_json: r.get(19)?,
        salience_boost: r.get(20)?,
        recall_count: r.get(21)?,
        last_recalled_at: r.get(22)?,
        surprise_score: r.get(23)?,
        retention_factor: r.get(24)?,
        strength: r.get(25)?,
    })
}

impl Database {
    /// Lists currently valid memories ordered by `updated_at DESC, id DESC` (replaces UI raw SQL).
    pub fn list_active_memories(&self, now: f64, limit: usize) -> Vec<ActiveMemorySummary> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, kind, content, updated_at, source_channel, media_type, media_path \
             FROM memories \
             WHERE (valid_until IS NULL OR valid_until > ?) \
             ORDER BY updated_at DESC, id DESC LIMIT ?",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![now, limit as i64], |r| {
            Ok(ActiveMemorySummary {
                id: r.get(0)?,
                kind: r.get(1)?,
                content: r.get(2)?,
                updated_at: r.get(3)?,
                source_channel: r.get(4)?,
                media_type: r.get(5)?,
                media_path: r.get(6)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn memory_count(&self) -> i64 {
        self.conn
            .lock()
            .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
            .unwrap_or(0)
    }

    pub fn list_valid_user_statements(
        &self,
        now: f64,
        limit: usize,
    ) -> Vec<(i64, String, Option<i64>)> {
        let sql = format!(
            "SELECT id, content, source_event_id FROM memories \
             WHERE kind='user_statement' AND {VALID_MEMORY_AT} \
             ORDER BY updated_at DESC, id DESC LIMIT ?"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(params![now, now, limit as i64], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn list_recent_valid_memories(&self, now: f64, limit: usize) -> Vec<(i64, String)> {
        let sql = format!(
            "SELECT id, content FROM memories \
             WHERE kind NOT IN ('self', 'lived', 'felt') AND {VALID_MEMORY_AT} \
             ORDER BY updated_at DESC LIMIT ?"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(params![now, now, limit as i64], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn find_existing_memory_for_events(&self, event_ids: &[i64]) -> Option<i64> {
        if event_ids.is_empty() {
            return None;
        }
        let marks = vec!["?"; event_ids.len()].join(",");
        let sql = format!(
            "SELECT id FROM memories WHERE source_event_id IN ({marks}) \
             AND kind NOT IN ('felt','experience') ORDER BY id DESC LIMIT 1"
        );
        let guard = self.conn.lock();
        guard
            .query_row(&sql, rusqlite::params_from_iter(event_ids.iter()), |r| {
                r.get::<_, i64>(0)
            })
            .optional()
            .ok()
            .flatten()
    }

    pub fn list_memories_for_source_events(
        &self,
        event_ids: &[i64],
        now: f64,
        limit: usize,
    ) -> Vec<MemoryBackfillRow> {
        if event_ids.is_empty() || limit == 0 {
            return Vec::new();
        }
        let marks = vec!["?"; event_ids.len()].join(",");
        let sql = format!(
            "SELECT id, content, kind, created_at, source_channel, scene_context, \
             media_type, media_path, emotion_name, felt_note \
             FROM memories WHERE kind NOT IN ('self', 'felt') \
             AND source_event_id IN ({marks}) AND {VALID_MEMORY_AT} \
             ORDER BY id DESC LIMIT ?"
        );
        let remaining = limit as i64;
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(event_ids.len() + 3);
        for eid in event_ids {
            param_refs.push(eid);
        }
        param_refs.push(&now);
        param_refs.push(&now);
        param_refs.push(&remaining);
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok(MemoryBackfillRow {
                id: r.get(0)?,
                content: r.get(1)?,
                kind: r.get(2)?,
                created_at: r.get(3)?,
                source_channel: r.get(4)?,
                scene_context: r.get(5)?,
                media_type: r.get(6)?,
                media_path: r.get(7)?,
                emotion_name: r.get(8)?,
                felt_note: r.get(9)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn expire_memory_at(&self, memory_id: i64, valid_until: f64) -> usize {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE memories SET valid_until=?1 \
                 WHERE id=?2 AND (valid_until IS NULL OR valid_until>?1)",
                params![valid_until, memory_id],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.notify_changed();
        }
        changed
    }

    pub fn decay_memory_emotion_peaks(&self, p: &EmotionPeakDecayParams) -> usize {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE memories \
                 SET emotion_peak = ROUND(MAX(0.0, emotion_peak * CASE \
                     WHEN retention_factor >= ?4 OR surprise_score >= ?5 THEN ?2 \
                     WHEN retention_factor < 0.7 AND recall_count = 0 THEN ?3 \
                     ELSE ?1 END), 4) \
                 WHERE kind NOT IN ('self', 'felt') AND valid_until IS NULL \
                   AND emotion_peak > 0.05 AND updated_at < ?6",
                params![
                    p.normal_factor,
                    p.protected_factor,
                    p.habituated_factor,
                    p.protected_retention_min,
                    p.high_surprise_floor,
                    p.stale_before_updated_at
                ],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.bump_hot_generation();
        }
        changed
    }

    /// Decays native `memories.strength` back toward 1.0 during offline CLS maintenance.
    pub fn decay_memory_strengths(&self, decay_rate: f64) -> usize {
        let rate = decay_rate.clamp(0.0, 0.5);
        if rate <= 0.0 {
            return 0;
        }
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE memories \
                 SET strength = ROUND(MAX(1.0, strength - (strength - 1.0) * ?1), 3) \
                 WHERE strength > 1.0",
                [rate],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.bump_hot_generation();
        }
        changed
    }

    pub fn get_memory_metrics(&self, memory_id: i64) -> Option<MemoryMetricsRow> {
        self.conn
            .lock()
            .query_row(
                "SELECT id, kind, content, updated_at, valid_until, revision_of, \
                 salience_boost, recall_count, surprise_score, retention_factor, \
                 emotion_peak, strength, source_event_ids, entities, trigger_cues \
                 FROM memories WHERE id=?1",
                [memory_id],
                |r| {
                    Ok(MemoryMetricsRow {
                        id: r.get(0)?,
                        kind: r.get(1)?,
                        content: r.get(2)?,
                        updated_at: r.get(3)?,
                        valid_until: r.get(4)?,
                        revision_of: r.get(5)?,
                        salience_boost: r.get(6)?,
                        recall_count: r.get(7)?,
                        surprise_score: r.get(8)?,
                        retention_factor: r.get(9)?,
                        emotion_peak: r.get(10)?,
                        strength: r.get(11)?,
                        source_event_ids_json: r.get(12)?,
                        entities_json: r.get(13)?,
                        trigger_cues: r.get(14)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn memory_edge_count(&self, edge_kind: Option<&str>) -> i64 {
        let guard = self.conn.lock();
        if let Some(kind) = edge_kind {
            guard
                .query_row(
                    "SELECT COUNT(*) FROM memory_edges WHERE edge_kind=?1",
                    [kind],
                    |r| r.get(0),
                )
                .unwrap_or(0)
        } else {
            guard
                .query_row("SELECT COUNT(*) FROM memory_edges", [], |r| r.get(0))
                .unwrap_or(0)
        }
    }

    pub fn memory_edge_rel_type(
        &self,
        src_id: i64,
        dst_id: i64,
        edge_kind: &str,
    ) -> Option<String> {
        self.conn
            .lock()
            .query_row(
                "SELECT rel_type FROM memory_edges WHERE src_id=?1 AND dst_id=?2 AND edge_kind=?3",
                params![src_id, dst_id, edge_kind],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn set_memory_updated_at(&self, memory_id: i64, updated_at: f64) -> bool {
        let ok = self
            .conn
            .lock()
            .execute(
                "UPDATE memories SET updated_at=?1 WHERE id=?2",
                params![updated_at, memory_id],
            )
            .is_ok_and(|n| n == 1);
        if ok {
            self.bump_hot_generation();
        }
        ok
    }

    pub fn prune_memories_by_kind_before(&self, kind: &str, before_updated_at: f64) -> usize {
        let changed = self
            .conn
            .lock()
            .execute(
                "DELETE FROM memories WHERE kind=?1 AND updated_at < ?2",
                params![kind, before_updated_at],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.bump_hot_generation();
        }
        changed
    }

    pub fn has_new_profile_memories(&self, cursor: &ProfileMemoryCursor) -> bool {
        let cond = profile_memory_condition_sql();
        let sql = format!(
            "SELECT 1 FROM memories \
             WHERE {cond} AND created_at<=? \
             AND (updated_at > ? OR (updated_at = ? AND id > ?) OR COALESCE(source_event_id, 0) > ?) \
             LIMIT 1"
        );
        self.conn
            .lock()
            .query_row(
                &sql,
                params![
                    cursor.now,
                    cursor.now,
                    cursor.now,
                    cursor.since_mem_at,
                    cursor.since_mem_at,
                    cursor.since_mem_id,
                    cursor.since_event_id
                ],
                |r| r.get::<_, i64>(0),
            )
            .is_ok()
    }

    pub fn list_new_profile_memories(
        &self,
        cursor: &ProfileMemoryCursor,
        limit: usize,
    ) -> Vec<(i64, String, f64)> {
        let cond = profile_memory_condition_sql();
        let sql = format!(
            "SELECT id, content, updated_at FROM memories \
             WHERE {cond} AND created_at<=? \
             AND (updated_at > ? OR (updated_at = ? AND id > ?) OR COALESCE(source_event_id, 0) > ?) \
             ORDER BY updated_at ASC, id ASC LIMIT ?"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(
            params![
                cursor.now,
                cursor.now,
                cursor.now,
                cursor.since_mem_at,
                cursor.since_mem_at,
                cursor.since_mem_id,
                cursor.since_event_id,
                limit as i64
            ],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)),
        )
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn is_valid_profile_memory(&self, memory_id: i64, now: f64) -> bool {
        let cond = profile_memory_condition_sql();
        let sql = format!("SELECT 1 FROM memories WHERE id=?1 AND {cond} LIMIT 1");
        self.conn
            .lock()
            .query_row(&sql, params![memory_id, now, now], |_| Ok(()))
            .is_ok()
    }

    /// Monotonically raises `memories.emotion_peak` (and optional `emotion_name`) for rows linked
    /// to `source_event_id` (replaces raw SQL in `emotions.rs:695-707`).
    pub fn update_memory_emotion_peak_max(
        &self,
        source_event_id: i64,
        peak: f64,
        emo_name: &str,
    ) -> usize {
        if !peak.is_finite() {
            return 0;
        }
        let changed = {
            let guard = self.conn.lock();
            if !emo_name.is_empty() {
                guard
                    .execute(
                        "UPDATE memories SET emotion_peak=?1, emotion_name=?2 \
                         WHERE source_event_id=?3 AND emotion_peak<?1",
                        params![peak, emo_name, source_event_id],
                    )
                    .unwrap_or(0)
            } else {
                guard
                    .execute(
                        "UPDATE memories SET emotion_peak=?1 \
                         WHERE source_event_id=?2 AND emotion_peak<?1",
                        params![peak, source_event_id],
                    )
                    .unwrap_or(0)
            }
        };
        if changed > 0 {
            self.notify_changed();
        }
        changed
    }

    /// Persists an archived daily-slice experience row directly into `memories`
    /// (replaces raw SQL in `daily_slices.rs:333-344`).
    pub fn insert_daily_slice_memory(
        &self,
        kind: &str,
        text: &str,
        now: f64,
        source_event_id: Option<i64>,
    ) -> anyhow::Result<i64> {
        self.execute(
            "INSERT INTO memories(kind, content, created_at, updated_at, source_channel, source_event_id) \
             VALUES(?, ?, ?, ?, 'daily_slices', ?)",
            &[&kind, &text, &now, &now, &source_event_id],
        )
    }

    pub fn insert_memory(&self, row: &MemoryInsertRow<'_>) -> anyhow::Result<i64> {
        let id = {
            let guard = self.conn.lock();
            guard.execute(
                "INSERT INTO memories(kind, content, created_at, updated_at, source_event_id, \
                 source_event_ids, embedding, source_channel, scene_context, media_type, \
                 media_path, media_meta, media_embedding, emotion_peak, emotion_name, felt_note, \
                 valid_from, valid_until, entities, trigger_cues) \
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?)",
                params![
                    row.kind,
                    row.content,
                    row.created_at,
                    row.updated_at,
                    row.source_event_id,
                    row.source_event_ids_json,
                    row.embedding,
                    row.source_channel,
                    row.scene_context,
                    row.media_type,
                    row.media_path,
                    row.media_meta_json,
                    row.media_embedding,
                    row.emotion_peak,
                    row.emotion_name,
                    row.felt_note,
                    row.valid_from,
                    row.entities_json,
                    row.trigger_cues,
                ],
            )?;
            guard.last_insert_rowid()
        };
        self.notify_changed();
        Ok(id)
    }

    pub fn update_memory_merge(&self, upd: &MemoryMergeUpdate<'_>) -> anyhow::Result<usize> {
        let changed = {
            let guard = self.conn.lock();
            guard.execute(
                "UPDATE memories SET updated_at=?1, emotion_peak=max(emotion_peak,?2), \
                 embedding=CASE WHEN scene_context<>?3 THEN ?4 WHEN scene_context=?5 THEN coalesce(embedding,?4) ELSE embedding END, \
                 scene_context=?3, emotion_name=?6, felt_note=?7, entities=?8, trigger_cues=?9, \
                 source_event_ids=?10, media_path=?11, media_meta=?12, \
                 media_embedding=COALESCE(?13, media_embedding) WHERE id=?14",
                params![
                    upd.now,
                    upd.peak,
                    upd.next_scene,
                    upd.embedding,
                    upd.scene_ctx,
                    upd.emotion_name,
                    upd.felt_note,
                    upd.entities_json,
                    upd.trigger_cues,
                    upd.source_event_ids_json,
                    upd.media_path,
                    upd.media_meta_json,
                    upd.media_embedding,
                    upd.id,
                ],
            )?
        };
        if changed > 0 {
            self.notify_changed();
        }
        Ok(changed)
    }

    pub fn update_memory_edit_cas(&self, upd: &MemoryEditUpdate<'_>) -> anyhow::Result<bool> {
        let sql = format!(
            "UPDATE memories SET content=?1, updated_at=?2, source_event_id=COALESCE(?3, source_event_id), \
             embedding=?4, entities=?5, trigger_cues=?6 \
             WHERE id=?7 AND content=?8 AND scene_context=?9 AND {VALID_MEMORY_AT}"
        );
        let changed = {
            let guard = self.conn.lock();
            guard.execute(
                &sql,
                params![
                    upd.new_content,
                    upd.now,
                    upd.source_event_id,
                    upd.embedding,
                    upd.entities_json,
                    upd.trigger_cues,
                    upd.id,
                    upd.expected_content,
                    upd.expected_scene_context,
                    upd.now,
                    upd.now,
                ],
            )?
        };
        if changed == 1 {
            self.notify_changed();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn update_memory_habituated(&self, upd: &MemoryHabituatedUpdate<'_>) -> anyhow::Result<bool> {
        let changed = {
            let guard = self.conn.lock();
            guard.execute(
                "UPDATE memories \
                 SET updated_at=?1, source_event_id=?2, source_event_ids=?3, \
                     entities=?4, trigger_cues=?5 \
                 WHERE id=?6",
                params![
                    upd.now,
                    upd.source_event_id,
                    upd.source_event_ids_json,
                    upd.entities_json,
                    upd.trigger_cues,
                    upd.id,
                ],
            )?
        };
        if changed > 0 {
            self.notify_changed();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn update_memory_hints(
        &self,
        memory_id: i64,
        entities_json: &str,
        trigger_cues: &str,
        now: f64,
    ) -> bool {
        let ok = self
            .conn
            .lock()
            .execute(
                "UPDATE memories SET entities=?1, trigger_cues=?2, updated_at=?3 WHERE id=?4",
                params![entities_json, trigger_cues, now, memory_id],
            )
            .is_ok_and(|n| n > 0);
        if ok {
            self.notify_changed();
        }
        ok
    }

    pub fn update_memory_felt_note(
        &self,
        source_event_id: i64,
        emotion_name: &str,
        felt_note: &str,
        peak: f64,
    ) -> bool {
        if !peak.is_finite() {
            return false;
        }
        let clamped = peak.clamp(0.0, 1.0);
        let ok = self
            .conn
            .lock()
            .execute(
                "UPDATE memories SET \
                 emotion_name=CASE WHEN ?1!='' AND (emotion_name='' OR ?3>emotion_peak) THEN ?1 ELSE emotion_name END, \
                 felt_note=CASE WHEN ?2!='' AND (felt_note='' OR ?3>emotion_peak) THEN ?2 ELSE felt_note END, \
                 emotion_peak=max(?3, emotion_peak) \
                 WHERE source_event_id=?4 AND (?3>emotion_peak OR (?1!='' AND emotion_name='') OR (?2!='' AND felt_note=''))",
                params![emotion_name, felt_note, clamped, source_event_id],
            )
            .is_ok_and(|n| n > 0);
        if ok {
            self.notify_changed();
        }
        ok
    }

    /// Applies Titans/MIRAS surprise-momentum & retention-factor update matching `store_ops.rs:1001-1019`:
    /// - Protects already-elevated (`retention_factor > 1.0`), high-surprise, or high-emotion rows
    ///   from ever shrinking when a lower `retention_factor` arrives.
    /// - Allows routine low-surprise rows to shrink toward habituated retention (`< 1.0`).
    pub fn update_memory_surprise_retention(&self, upd: &SurpriseRetentionUpdate) -> bool {
        let ok = self
            .conn
            .lock()
            .execute(
                "UPDATE memories \
                 SET surprise_score = MAX(surprise_score, ?1), \
                     salience_boost = MAX(salience_boost, ?2), \
                     retention_factor = CASE \
                         WHEN retention_factor > 1.0 OR surprise_score >= ?5 OR emotion_peak >= ?6 \
                             THEN MAX(retention_factor, ?3) \
                         WHEN ?3 > 1.0 \
                             THEN MAX(retention_factor, ?3) \
                         ELSE MIN(retention_factor, ?3) \
                     END \
                 WHERE id = ?4",
                params![
                    upd.surprise_score,
                    upd.salience_boost,
                    upd.retention_factor,
                    upd.memory_id,
                    upd.high_surprise_threshold,
                    upd.inflection_emotion_floor,
                ],
            )
            .is_ok_and(|n| n > 0);
        if ok {
            self.notify_changed();
        }
        ok
    }

    pub fn get_memory_hints(&self, memory_id: i64) -> Option<(String, String)> {
        self.conn
            .lock()
            .query_row(
                "SELECT entities, trigger_cues FROM memories WHERE id=?1",
                [memory_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn get_memory_media_info(&self, memory_id: i64) -> Option<(String, String, String)> {
        self.conn
            .lock()
            .query_row(
                "SELECT media_type, media_path, media_meta FROM memories WHERE id=?1",
                [memory_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn find_media_embedding_by_sha256(
        &self,
        media_type: &str,
        sha256: &str,
    ) -> Option<Vec<u8>> {
        self.conn
            .lock()
            .query_row(
                "SELECT media_embedding FROM memories \
                 WHERE media_type=?1 AND json_extract(media_meta,'$.sha256')=?2 \
                   AND media_embedding IS NOT NULL LIMIT 1",
                params![media_type, sha256],
                |r| r.get::<_, Vec<u8>>(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn find_existing_valid_memory(
        &self,
        query: &ExistingMemoryQuery<'_>,
    ) -> Option<ExistingMemorySnapshot> {
        let sql = format!(
            "SELECT id, emotion_peak, scene_context, emotion_name, felt_note, \
             entities, trigger_cues, source_event_ids \
             FROM memories WHERE kind=?1 AND content=?2 AND media_type=?3 \
             AND (media_type='' OR json_extract(media_meta,'$.sha256')=?4) AND {VALID_MEMORY_AT}"
        );
        self.conn
            .lock()
            .query_row(
                &sql,
                params![
                    query.kind,
                    query.content,
                    query.media_type,
                    query.media_sha256,
                    query.at,
                    query.at
                ],
                |r| {
                    Ok(ExistingMemorySnapshot {
                        id: r.get(0)?,
                        emotion_peak: r.get(1)?,
                        scene_context: r.get(2)?,
                        emotion_name: r.get(3)?,
                        felt_note: r.get(4)?,
                        entities_json: r.get(5)?,
                        trigger_cues: r.get(6)?,
                        source_event_ids_json: r.get(7)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn get_memory_for_edit(&self, memory_id: i64, now: f64) -> Option<MemoryEditSnapshot> {
        let sql = format!(
            "SELECT kind, content, scene_context, entities, trigger_cues \
             FROM memories WHERE id=?1 AND {VALID_MEMORY_AT}"
        );
        self.conn
            .lock()
            .query_row(&sql, params![memory_id, now, now], |r| {
                Ok(MemoryEditSnapshot {
                    kind: r.get(0)?,
                    content: r.get(1)?,
                    scene_context: r.get(2)?,
                    entities_json: r.get(3)?,
                    trigger_cues: r.get(4)?,
                })
            })
            .optional()
            .ok()
            .flatten()
    }

    pub fn get_memory_for_supersede(
        &self,
        memory_id: i64,
        now: f64,
    ) -> Option<MemorySupersedeSnapshot> {
        let sql = format!(
            "SELECT kind, content, source_event_id, source_event_ids, source_channel, \
             scene_context, emotion_peak, emotion_name, felt_note, entities, trigger_cues \
             FROM memories WHERE id=?1 AND {VALID_MEMORY_AT}"
        );
        self.conn
            .lock()
            .query_row(&sql, params![memory_id, now, now], |r| {
                Ok(MemorySupersedeSnapshot {
                    kind: r.get(0)?,
                    content: r.get(1)?,
                    source_event_id: r.get(2)?,
                    source_event_ids_json: r.get(3)?,
                    source_channel: r.get(4)?,
                    scene_context: r.get(5)?,
                    emotion_peak: r.get(6)?,
                    emotion_name: r.get(7)?,
                    felt_note: r.get(8)?,
                    entities_json: r.get(9)?,
                    trigger_cues: r.get(10)?,
                })
            })
            .optional()
            .ok()
            .flatten()
    }

    pub fn get_memory_provenance(
        &self,
        memory_id: i64,
    ) -> Option<(Option<i64>, String, String, String)> {
        self.conn
            .lock()
            .query_row(
                "SELECT source_event_id, source_event_ids, entities, trigger_cues \
                 FROM memories WHERE id=?1",
                [memory_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn list_memory_source_event_pairs(&self, memory_ids: &[i64]) -> Vec<(Option<i64>, String)> {
        let guard = self.conn.lock();
        let mut out = Vec::with_capacity(memory_ids.len());
        for &mid in memory_ids {
            if let Ok(pair) = guard.query_row(
                "SELECT source_event_id, source_event_ids FROM memories WHERE id=?1",
                [mid],
                |r| Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, String>(1)?)),
            ) {
                out.push(pair);
            }
        }
        out
    }

    pub fn list_habituated_duplicate_candidates(
        &self,
        query: &HabituatedDupQuery<'_>,
    ) -> Vec<(i64, String, Option<Vec<u8>>)> {
        let sql = format!(
            "SELECT id, content, embedding FROM memories \
             WHERE kind=?1 AND {VALID_MEMORY_AT} \
               AND emotion_peak < 0.35 \
               AND surprise_score < ?4 \
               AND retention_factor < ?5 \
             ORDER BY updated_at DESC, id DESC LIMIT ?6"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(
            params![
                query.kind,
                query.now,
                query.now,
                query.high_surprise_threshold,
                query.protected_retention_min,
                query.limit as i64
            ],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn list_own_self_memories(&self) -> Vec<(i64, String)> {
        let guard = self.conn.lock();
        let Ok(mut stmt) =
            guard.prepare("SELECT id, content FROM memories WHERE kind='self' AND revision_of IS NULL")
        else {
            return Vec::new();
        };
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    /// Deletes a memory row, prunes dangling `M<id>` citations from `user_understanding`,
    /// notifies listeners, and returns `Some((media_path, still_used_elsewhere))`.
    pub fn delete_memory_and_check_media(&self, memory_id: i64) -> Option<(String, bool)> {
        let (media_path, still_used) = {
            let guard = self.conn.lock();
            let media_path: String = guard
                .query_row(
                    "SELECT media_path FROM memories WHERE id=?1",
                    [memory_id],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()?;
            let deleted = guard
                .execute("DELETE FROM memories WHERE id=?1", [memory_id])
                .unwrap_or(0);
            if deleted == 0 {
                return None;
            }
            let used = if media_path.is_empty() {
                false
            } else {
                guard
                    .query_row(
                        "SELECT 1 FROM memories WHERE media_path=?1 LIMIT 1",
                        [media_path.as_str()],
                        |r| r.get::<_, i64>(0),
                    )
                    .is_ok()
            };
            (media_path, used)
        };
        self.notify_changed();
        self.prune_evidence_id_from_user_understanding(&format!("M{memory_id}"));
        Some((media_path, still_used))
    }

    pub fn clear_media_path(&self, media_path: &str) -> usize {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE memories SET media_path='' WHERE media_path=?1",
                [media_path],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.notify_changed();
        }
        changed
    }

    /// Atomic bi-temporal revision: expires `old_id` at `req.now` and inserts a successor row
    /// with `revision_of = old_id`.
    pub fn revise_memory_tx(&self, req: &MemoryReviseTx<'_>) -> anyhow::Result<Option<i64>> {
        self.in_transaction(|tx_db| {
            let inserted = tx_db.with_conn(|conn| -> rusqlite::Result<Option<i64>> {
                let closed = conn.execute(
                    "UPDATE memories SET valid_until=?1 \
                     WHERE id=?2 AND (valid_until IS NULL OR valid_until>?1)",
                    params![req.now, req.old_id],
                )?;
                if closed != 1 {
                    return Ok(None);
                }
                conn.execute(
                    "INSERT INTO memories(kind, content, created_at, updated_at, source_event_id, \
                     source_event_ids, embedding, source_channel, scene_context, emotion_peak, \
                     emotion_name, felt_note, valid_from, valid_until, revision_of, entities, trigger_cues) \
                     VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?)",
                    params![
                        req.kind,
                        req.new_content,
                        req.now,
                        req.now,
                        req.source_event_id,
                        req.source_event_ids_json,
                        req.embedding,
                        req.source_channel,
                        req.scene_context,
                        req.emotion_peak,
                        req.emotion_name,
                        req.felt_note,
                        req.now,
                        req.old_id,
                        req.entities_json,
                        req.trigger_cues,
                    ],
                )?;
                Ok(Some(conn.last_insert_rowid()))
            })?;
            if inserted.is_some() {
                tx_db.notify_changed();
            }
            Ok(inserted)
        })
    }

    pub fn get_memory_link_target(&self, target_id: i64) -> Option<MemoryLinkCandidateRow> {
        self.conn
            .lock()
            .query_row(
                "SELECT id, content, created_at, entities, trigger_cues, embedding, media_type, media_embedding \
                 FROM memories WHERE id=?1",
                [target_id],
                |r| {
                    Ok(MemoryLinkCandidateRow {
                        id: r.get(0)?,
                        content: r.get(1)?,
                        created_at: r.get(2)?,
                        entities_json: r.get(3)?,
                        trigger_cues: r.get(4)?,
                        embedding: r.get(5)?,
                        media_type: r.get(6)?,
                        media_embedding: r.get(7)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn select_link_candidates(
        &self,
        exclude_id: i64,
        exclude_kind: &str,
        now: f64,
    ) -> Vec<MemoryLinkCandidateRow> {
        let sql = format!(
            "SELECT id, content, created_at, entities, trigger_cues, embedding, media_type, media_embedding \
             FROM memories WHERE id<>?1 AND kind<>?2 AND {VALID_MEMORY_AT}"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(params![exclude_id, exclude_kind, now, now], |r| {
            Ok(MemoryLinkCandidateRow {
                id: r.get(0)?,
                content: r.get(1)?,
                created_at: r.get(2)?,
                entities_json: r.get(3)?,
                trigger_cues: r.get(4)?,
                embedding: r.get(5)?,
                media_type: r.get(6)?,
                media_embedding: r.get(7)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn recall_revision(&self) -> (i64, i64) {
        let guard = self.conn.lock();
        let external: i64 = guard
            .query_row("PRAGMA main.data_version", [], |r| r.get(0))
            .unwrap_or(0);
        let local: i64 = guard
            .query_row("SELECT value FROM temp.recall_revision", [], |r| r.get(0))
            .unwrap_or(0);
        (external, local)
    }

    pub fn select_eligible_recall_ids(
        &self,
        query: &EligibleRecallQuery<'_>,
    ) -> rusqlite::Result<Vec<i64>> {
        let sql = format!(
            "SELECT id FROM memories WHERE (kind<>?1 OR (?2 AND created_at<?3)) \
             AND {VALID_MEMORY_AT} ORDER BY id"
        );
        let guard = self.conn.lock();
        let mut stmt = guard.prepare_cached(&sql)?;
        let rows = stmt
            .query_map(
                params![
                    query.felt_kind,
                    query.include_felt,
                    query.felt_cutoff_at,
                    query.when,
                    query.when
                ],
                |r| r.get::<_, i64>(0),
            )?
            .filter_map(Result::ok)
            .collect();
        Ok(rows)
    }

    pub fn select_eligible_recall_rows(
        &self,
        query: &EligibleRecallQuery<'_>,
    ) -> rusqlite::Result<Vec<RecallDbRow>> {
        let sql = format!(
            "SELECT id, kind, content, created_at, updated_at, source_event_id, embedding, \
             source_channel, scene_context, media_type, media_path, media_embedding, \
             emotion_peak, emotion_name, felt_note, valid_from, valid_until, entities, \
             trigger_cues, source_event_ids, salience_boost, recall_count, last_recalled_at, \
             surprise_score, retention_factor, strength \
             FROM memories WHERE (kind<>?1 OR (?2 AND created_at<?3)) \
             AND {VALID_MEMORY_AT} ORDER BY id"
        );
        let guard = self.conn.lock();
        let mut stmt = guard.prepare_cached(&sql)?;
        let rows = stmt
            .query_map(
                params![
                    query.felt_kind,
                    query.include_felt,
                    query.felt_cutoff_at,
                    query.when,
                    query.when
                ],
                decode_recall_db_row,
            )?
            .filter_map(Result::ok)
            .collect();
        Ok(rows)
    }

    /// Reads eligible recall rows under a read-only consistent snapshot without taking `memory_write`.
    /// Returns `ConsistentRecallRead::CacheHit` when `cached` matches both DB revision and eligible ID order,
    /// and `ConsistentRecallRead::Uncommitted` when called inside an open outer transaction so callers
    /// never pollute committed row caches with uncommitted writes.
    pub fn read_consistent_recall_rows(
        &self,
        query: &EligibleRecallQuery<'_>,
        cached: Option<((i64, i64), &[i64])>,
    ) -> anyhow::Result<ConsistentRecallRead> {
        struct ReadTxGuard<'a> {
            conn: &'a rusqlite::Connection,
            active: bool,
        }
        impl Drop for ReadTxGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                }
            }
        }

        let conn = self.conn.lock();
        if !conn.is_autocommit() {
            let rows = self.select_eligible_recall_rows(query)?;
            return Ok(ConsistentRecallRead::Uncommitted(rows));
        }

        conn.execute_batch("BEGIN DEFERRED;")?;
        let mut guard = ReadTxGuard {
            conn: &conn,
            active: true,
        };
        let revision = self.recall_revision();
        if let Some((cached_rev, cached_ids)) = cached {
            if cached_rev == revision {
                let ids = self.select_eligible_recall_ids(query)?;
                if ids.as_slice() == cached_ids {
                    conn.execute_batch("COMMIT;")?;
                    guard.active = false;
                    return Ok(ConsistentRecallRead::CacheHit);
                }
            }
        }
        let rows = self.select_eligible_recall_rows(query)?;
        conn.execute_batch("COMMIT;")?;
        guard.active = false;
        Ok(ConsistentRecallRead::Committed { revision, rows })
    }

    pub fn list_affected_evidence_ids_for_event(&self, source_event_id: i64) -> Vec<String> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT 'M'||id FROM memories WHERE source_event_id=?1 \
             UNION ALL SELECT 'P'||id FROM preferences WHERE source_event_id=?1 OR EXISTS ( \
                SELECT 1 FROM json_each(CASE WHEN json_valid(source_ids) THEN source_ids ELSE '[]' END) \
                WHERE value=?1)",
        ) else {
            return Vec::new();
        };
        stmt.query_map([source_event_id], |r| r.get::<_, String>(0))
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    /// Commit the episodic bridge and its exact history revision as a single atomic unit.
    pub fn commit_episodic_archive(&self, req: &CommitEpisodicArchiveRow<'_>) -> anyhow::Result<()> {
        let entities_json = serde_json::to_string(req.entities)?;
        let threads_json = serde_json::to_string(req.open_threads)?;
        self.in_transaction(|tx_db| {
            tx_db.with_conn(|conn| -> rusqlite::Result<()> {
                conn.execute(
                    "INSERT INTO episodic_bridges(epoch_id, her_lang, bridge_text, entities, open_threads, cut_event_id, created_at) \
                     VALUES(?,?,?,?,?,?,?)",
                    params![
                        req.epoch_id,
                        req.her_lang,
                        req.bridge_text,
                        entities_json,
                        threads_json,
                        req.cut_event_id,
                        req.now
                    ],
                )?;
                conn.execute(
                    "INSERT INTO kv(key, value) VALUES('context_epoch_state', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    params![req.epoch_state_json],
                )?;
                Ok(())
            })?;
            Ok(())
        })
    }

    pub fn latest_episodic_bridge(&self, her_lang: &str) -> Option<String> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT bridge_text FROM episodic_bridges WHERE her_lang=? ORDER BY id DESC LIMIT 1",
                [her_lang],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .filter(|s| !s.trim().is_empty())
    }

    /// Bidirectional typed upsert into `memory_edges` (`edge_kind='link'`), keeping `max(weight, new_weight)`.
    pub fn upsert_memory_link_typed(&self, edge: &MemoryLinkWrite<'_>) -> rusqlite::Result<()> {
        if edge.src_id == edge.dst_id || !edge.weight.is_finite() || edge.weight <= 0.0 {
            return Ok(());
        }
        let w = edge.weight.clamp(0.0, 1.0);
        let rel = normalize_rel_type(edge.rel_type);
        let res = self.in_rusqlite_tx(|tx_db| {
            tx_db.with_conn(|conn| {
                let sql = "INSERT INTO memory_edges(src_id, dst_id, edge_kind, rel_type, weight, co_recall_count, updated_at) \
                           VALUES(?, ?, 'link', ?, ?, 1, ?) \
                           ON CONFLICT(src_id, dst_id, edge_kind) DO UPDATE SET \
                           weight = max(weight, excluded.weight), \
                           rel_type = CASE WHEN excluded.weight >= weight THEN excluded.rel_type ELSE rel_type END, \
                           updated_at = excluded.updated_at";
                conn.execute(sql, params![edge.src_id, edge.dst_id, rel, w, edge.now])?;
                conn.execute(sql, params![edge.dst_id, edge.src_id, rel, w, edge.now])?;
                Ok(())
            })
        });
        if res.is_ok() {
            self.bump_hot_generation();
        }
        res
    }

    /// Directed typed upsert into `memory_edges` (`edge_kind='link'`, used for directed `"supersedes"` revisions).
    pub fn upsert_directed_memory_link(&self, edge: &MemoryLinkWrite<'_>) -> rusqlite::Result<()> {
        if edge.src_id == edge.dst_id || !edge.weight.is_finite() || edge.weight <= 0.0 {
            return Ok(());
        }
        let w = edge.weight.clamp(0.0, 1.0);
        let rel = normalize_rel_type(edge.rel_type);
        {
            let conn = self.conn.lock();
            conn.execute(
                "INSERT INTO memory_edges(src_id, dst_id, edge_kind, rel_type, weight, co_recall_count, updated_at) \
                 VALUES(?, ?, 'link', ?, ?, 1, ?) \
                 ON CONFLICT(src_id, dst_id, edge_kind) DO UPDATE SET \
                 weight = max(weight, excluded.weight), \
                 rel_type = excluded.rel_type, \
                 updated_at = excluded.updated_at",
                params![edge.src_id, edge.dst_id, rel, w, edge.now],
            )?;
        }
        self.bump_hot_generation();
        Ok(())
    }

    /// Bidirectional upsert into `memory_edges` (`edge_kind='link'`), keeping `max(weight, new_weight)`.
    pub fn upsert_memory_link(
        &self,
        src_id: i64,
        dst_id: i64,
        weight: f64,
        now: f64,
    ) -> rusqlite::Result<()> {
        self.upsert_memory_link_typed(&MemoryLinkWrite {
            src_id,
            dst_id,
            weight,
            rel_type: "related",
            now,
        })
    }

    /// Replaces all outgoing/incoming non-`supersedes` link edges in `memory_edges` for `memory_id`.
    pub fn replace_memory_links_typed(
        &self,
        memory_id: i64,
        links: &[(i64, f64, &str)],
        now: f64,
    ) -> rusqlite::Result<()> {
        let res = self.in_rusqlite_tx(|tx_db| {
            tx_db.with_conn(|conn| {
                conn.execute(
                    "DELETE FROM memory_edges WHERE edge_kind='link' AND (src_id=? OR dst_id=?) AND rel_type<>'supersedes'",
                    params![memory_id, memory_id],
                )?;
                let sql = "INSERT INTO memory_edges(src_id, dst_id, edge_kind, rel_type, weight, co_recall_count, updated_at) \
                           VALUES(?, ?, 'link', ?, ?, 1, ?) \
                           ON CONFLICT(src_id, dst_id, edge_kind) DO UPDATE SET \
                           weight = max(weight, excluded.weight), \
                           rel_type = CASE WHEN rel_type='supersedes' THEN rel_type WHEN excluded.weight >= weight THEN excluded.rel_type ELSE rel_type END, \
                           updated_at = excluded.updated_at";
                for &(other_id, weight, raw_rel) in links {
                    if other_id == memory_id || !weight.is_finite() || weight <= 0.0 {
                        continue;
                    }
                    let w = weight.clamp(0.0, 1.0);
                    let rel = normalize_rel_type(raw_rel);
                    conn.execute(sql, params![memory_id, other_id, rel, w, now])?;
                    conn.execute(sql, params![other_id, memory_id, rel, w, now])?;
                }
                Ok(())
            })
        });
        if res.is_ok() {
            self.bump_hot_generation();
        }
        res
    }

    /// Replaces all outgoing/incoming link edges for `memory_id`.
    pub fn replace_memory_links_for(
        &self,
        memory_id: i64,
        links: &[(i64, f64)],
        now: f64,
    ) -> rusqlite::Result<()> {
        let typed: Vec<(i64, f64, &str)> = links.iter().map(|&(id, w)| (id, w, "related")).collect();
        self.replace_memory_links_typed(memory_id, &typed, now)
    }

    /// Batch-loads adjacent typed link edges `(src_id, dst_id, weight, rel_type)` from `memory_edges`.
    pub fn memory_links_typed_for_seeds(&self, seed_ids: &[i64]) -> Vec<(i64, i64, f64, String)> {
        if seed_ids.is_empty() {
            return Vec::new();
        }
        let mut uniq: Vec<i64> = Vec::with_capacity(seed_ids.len());
        for &id in seed_ids {
            if !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        let marks = vec!["?"; uniq.len()].join(",");
        let sql = format!(
            "SELECT src_id, dst_id, weight, rel_type FROM memory_edges \
             WHERE edge_kind='link' AND (src_id IN ({marks}) OR dst_id IN ({marks}))"
        );
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(uniq.len() * 2);
        for id in &uniq {
            param_refs.push(id);
        }
        for id in &uniq {
            param_refs.push(id);
        }
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, String>(3)?,
            ))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Batch-loads adjacent `memory_links` edges `(src_id, dst_id, weight)` for a set of seed IDs.
    pub fn memory_links_for_seeds(&self, seed_ids: &[i64]) -> Vec<(i64, i64, f64)> {
        self.memory_links_typed_for_seeds(seed_ids)
            .into_iter()
            .map(|(s, d, w, _)| (s, d, w))
            .collect()
    }

    /// Atomic REALM 1-hop associative reconsolidation transaction (canonical repository method).
    pub fn reinforce_associations_tx(
        &self,
        req: &ReconsolidationDbUpdate<'_>,
    ) -> anyhow::Result<ReconsolidationDbStats> {
        self.apply_reconsolidation_tx(req)
    }

    /// Atomically applies post-retrieval reconsolidation (REALM):
    /// 1. Refreshes bounded time-decayed `salience_boost`, `recall_count`, and `last_recalled_at` on recalled memories.
    /// 2. Strengthens symmetric co-retrieval edges in `memory_associations` along a bounded asymptotic curve.
    /// 3. Updates `kv["memory_strength"]` inside the exact same SQLite transaction under `memory_write` lock.
    pub fn apply_reconsolidation_tx(
        &self,
        req: &ReconsolidationDbUpdate<'_>,
    ) -> anyhow::Result<ReconsolidationDbStats> {
        let mut uniq: Vec<i64> = Vec::with_capacity(req.memory_ids.len());
        for &id in req.memory_ids {
            if id > 0 && !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return Ok(ReconsolidationDbStats::default());
        }
        let eff_gain = if req.feedback_gain.is_finite() {
            req.feedback_gain.clamp(0.0, 2.0)
        } else {
            1.0
        };
        let max_sal = if req.salience_max_boost.is_finite() {
            req.salience_max_boost.clamp(0.01, 2.0)
        } else {
            0.60
        };
        let sal_step = if req.salience_step.is_finite() {
            req.salience_step.clamp(0.0, max_sal)
        } else {
            0.12
        };
        let sal_hl = if req.salience_half_life_secs.is_finite() {
            req.salience_half_life_secs.max(60.0)
        } else {
            7.0 * 86400.0
        };
        let max_w = if req.assoc_max_weight.is_finite() {
            req.assoc_max_weight.clamp(0.01, 1.0)
        } else {
            1.0
        };
        let assoc_step = if req.assoc_step.is_finite() {
            req.assoc_step.clamp(0.0, max_w)
        } else {
            0.22
        };
        let assoc_hl = if req.assoc_half_life_secs.is_finite() {
            req.assoc_half_life_secs.max(60.0)
        } else {
            14.0 * 86400.0
        };
        let str_step = if req.strength_step.is_finite() {
            (req.strength_step * eff_gain).clamp(0.0, 4.0)
        } else {
            0.25
        };
        let str_max = if req.strength_max.is_finite() {
            req.strength_max.clamp(1.0, 16.0)
        } else {
            4.0
        };
        let now = if req.now.is_finite() {
            req.now
        } else {
            now_secs()
        };

        let stats = self.in_transaction(|tx_db| {
            let out = tx_db.with_conn(|conn| -> anyhow::Result<ReconsolidationDbStats> {
                let mut valid_ids = Vec::with_capacity(uniq.len());
                let mut out = ReconsolidationDbStats::default();

                for &id in &uniq {
                    let row: Option<(f64, Option<f64>, f64, f64)> = conn
                        .query_row(
                            "SELECT salience_boost, last_recalled_at, updated_at, strength FROM memories WHERE id=?1",
                            [id],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                        )
                        .optional()?;
                    let Some((prev_sal, last_at, updated_at, prev_str)) = row else {
                        continue;
                    };
                    valid_ids.push(id);
                    let dt = (now - last_at.unwrap_or(updated_at)).max(0.0);
                    let prev_clean = if prev_sal.is_finite() {
                        prev_sal.clamp(0.0, max_sal)
                    } else {
                        0.0
                    };
                    let decayed = prev_clean * 2.0f64.powf(-dt / sal_hl);
                    let delta = sal_step * eff_gain * (1.0 - decayed / max_sal).max(0.0);
                    let next_sal =
                        (((decayed + delta).clamp(0.0, max_sal)) * 10000.0).round() / 10000.0;
                    let base_str = if prev_str.is_finite() {
                        prev_str.max(1.0)
                    } else {
                        1.0
                    };
                    let next_str = (((base_str + str_step).min(str_max)) * 1000.0).round() / 1000.0;
                    conn.execute(
                        "UPDATE memories SET salience_boost=?1, recall_count=recall_count+1, \
                         last_recalled_at=?2, strength=?3 WHERE id=?4",
                        params![next_sal, now, next_str, id],
                    )?;
                    out.memories_boosted += 1;
                    if next_sal > out.max_salience_after {
                        out.max_salience_after = next_sal;
                    }
                }

                let pair_cap = req.max_co_recall_ids.max(2).min(valid_ids.len());
                let co_ids = &valid_ids[..pair_cap];
                for i in 0..co_ids.len() {
                    for j in (i + 1)..co_ids.len() {
                        let a = co_ids[i];
                        let b = co_ids[j];
                        let prev: Option<(f64, i64, f64)> = conn
                            .query_row(
                                "SELECT weight, co_recall_count, updated_at FROM memory_edges \
                                 WHERE src_id=?1 AND dst_id=?2 AND edge_kind='assoc'",
                                params![a, b],
                                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                            )
                            .optional()?;
                        let (decayed_w, next_count) = match prev {
                            Some((w, cnt, prev_at)) => {
                                let dt = (now - prev_at).max(0.0);
                                let w_clean = if w.is_finite() {
                                    w.clamp(0.0, max_w)
                                } else {
                                    0.0
                                };
                                (w_clean * 2.0f64.powf(-dt / assoc_hl), cnt.saturating_add(1))
                            }
                            None => (0.0, 1),
                        };
                        let delta = assoc_step * eff_gain * (1.0 - decayed_w / max_w).max(0.0);
                        let next_w =
                            (((decayed_w + delta).clamp(0.0, max_w)) * 10000.0).round() / 10000.0;
                        let upsert_sql =
                            "INSERT INTO memory_edges(src_id, dst_id, edge_kind, rel_type, weight, co_recall_count, updated_at) \
                             VALUES(?1, ?2, 'assoc', 'co_recall', ?3, ?4, ?5) \
                             ON CONFLICT(src_id, dst_id, edge_kind) DO UPDATE SET \
                             weight=excluded.weight, co_recall_count=excluded.co_recall_count, updated_at=excluded.updated_at";
                        conn.execute(upsert_sql, params![a, b, next_w, next_count, now])?;
                        conn.execute(upsert_sql, params![b, a, next_w, next_count, now])?;
                        out.association_pairs_updated += 1;
                        if next_w > out.max_edge_weight_after {
                            out.max_edge_weight_after = next_w;
                        }
                    }
                }
                Ok(out)
            })?;
            if out.memories_boosted > 0 {
                tx_db.notify_changed();
            }
            Ok(out)
        })?;
        Ok(stats)
    }

    /// Batch-loads 1-hop co-retrieval edges from `memory_edges` (`edge_kind='assoc'`) originating at `seed_ids`.
    pub fn memory_associations_for_seeds(&self, seed_ids: &[i64]) -> Vec<MemoryAssociationRow> {
        if seed_ids.is_empty() {
            return Vec::new();
        }
        let mut uniq: Vec<i64> = Vec::with_capacity(seed_ids.len());
        for &id in seed_ids {
            if id > 0 && !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return Vec::new();
        }
        let marks = vec!["?"; uniq.len()].join(",");
        let sql = format!(
            "SELECT src_id, dst_id, weight, co_recall_count, updated_at \
             FROM memory_edges WHERE edge_kind='assoc' AND src_id IN ({marks}) \
             ORDER BY weight DESC, updated_at DESC, dst_id ASC"
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            uniq.iter().map(|id| id as &dyn rusqlite::ToSql).collect();
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok(MemoryAssociationRow {
                src_id: r.get(0)?,
                dst_id: r.get(1)?,
                weight: r.get(2)?,
                co_recall_count: r.get(3)?,
                updated_at: r.get(4)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Loads strongest co-retrieval association edges across currently valid, reliable, non-`self`/`felt`
    /// memories for hot-index anchor synthesis.
    pub fn top_memory_associations(&self, now: f64, limit: usize) -> Vec<MemoryAssociationRow> {
        let when = if now.is_finite() { now } else { now_secs() };
        let cap = limit.max(1) as i64;
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT a.src_id, a.dst_id, a.weight, a.co_recall_count, a.updated_at \
             FROM memory_edges a \
             JOIN memories s ON s.id = a.src_id \
               AND a.edge_kind = 'assoc' \
               AND s.kind NOT IN ('self', 'felt') \
               AND (s.valid_from IS NULL OR s.valid_from <= ?1) \
               AND (s.valid_until IS NULL OR s.valid_until > ?1) \
               AND (s.source_event_id IS NULL OR NOT EXISTS ( \
                    SELECT 1 FROM events e WHERE e.id = s.source_event_id AND e.kind IN ('user', 'self') \
                    AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0))) \
             JOIN memories d ON d.id = a.dst_id \
               AND d.kind NOT IN ('self', 'felt') \
               AND (d.valid_from IS NULL OR d.valid_from <= ?1) \
               AND (d.valid_until IS NULL OR d.valid_until > ?1) \
               AND (d.source_event_id IS NULL OR NOT EXISTS ( \
                    SELECT 1 FROM events e WHERE e.id = d.source_event_id AND e.kind IN ('user', 'self') \
                    AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0))) \
             ORDER BY a.weight DESC, a.updated_at DESC, a.src_id ASC, a.dst_id ASC \
             LIMIT ?2",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![when, cap], |r| {
            Ok(MemoryAssociationRow {
                src_id: r.get(0)?,
                dst_id: r.get(1)?,
                weight: r.get(2)?,
                co_recall_count: r.get(3)?,
                updated_at: r.get(4)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Decays stale `memory_edges` (`edge_kind='assoc'`) weights using half-life and prunes edges below `min_weight`.
    pub fn decay_and_prune_memory_associations(
        &self,
        now: f64,
        half_life_secs: f64,
        min_weight: f64,
    ) -> usize {
        let eff_now = if now.is_finite() { now } else { now_secs() };
        let hl = if half_life_secs.is_finite() {
            half_life_secs.max(60.0)
        } else {
            14.0 * 86400.0
        };
        let floor = if min_weight.is_finite() {
            min_weight.clamp(0.0, 0.5)
        } else {
            0.02
        };
        self.in_transaction(|tx_db| {
            let touched = tx_db.with_conn(|conn| -> rusqlite::Result<usize> {
                let rows: Vec<(i64, i64, f64, f64)> = {
                    let mut stmt = conn.prepare(
                        "SELECT src_id, dst_id, weight, updated_at FROM memory_edges \
                         WHERE edge_kind='assoc' AND updated_at < ?1",
                    )?;
                    let collected = stmt
                        .query_map([eff_now], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                        .filter_map(Result::ok)
                        .collect();
                    collected
                };
                let mut touched = 0usize;
                for (src_id, dst_id, weight, updated_at) in rows {
                    let dt = (eff_now - updated_at).max(0.0);
                    if dt < 3600.0 {
                        continue;
                    }
                    let w_clean = if weight.is_finite() {
                        weight.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let next_w = ((w_clean * 2.0f64.powf(-dt / hl)) * 10000.0).round() / 10000.0;
                    if next_w < floor {
                        touched += conn.execute(
                            "DELETE FROM memory_edges WHERE src_id=?1 AND dst_id=?2 AND edge_kind='assoc'",
                            params![src_id, dst_id],
                        )?;
                    } else if (next_w - weight).abs() >= 1e-4 {
                        touched += conn.execute(
                            "UPDATE memory_edges SET weight=?1, updated_at=?2 \
                             WHERE src_id=?3 AND dst_id=?4 AND edge_kind='assoc'",
                            params![next_w, eff_now, src_id, dst_id],
                        )?;
                    }
                }
                Ok(touched)
            })?;
            if touched > 0 {
                tx_db.notify_changed();
            }
            Ok(touched)
        })
        .unwrap_or(0)
    }

    pub fn load_memory_embeddings_by_ids(&self, ids: &[i64]) -> HashMap<i64, Vec<u8>> {
        let mut uniq: Vec<i64> = Vec::with_capacity(ids.len());
        for &id in ids {
            if id > 0 && !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return HashMap::new();
        }
        let marks = vec!["?"; uniq.len()].join(",");
        let sql = format!(
            "SELECT id, embedding FROM memories WHERE id IN ({marks}) AND embedding IS NOT NULL"
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            uniq.iter().map(|id| id as &dyn rusqlite::ToSql).collect();
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return HashMap::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_repo_active_list_expiration_and_reinforce_associations_tx() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let m1 = db
            .execute(
                "INSERT INTO memories(kind, content, created_at, updated_at, source_channel) \
                 VALUES('user_statement', 'likes green tea', ?, ?, 'voice')",
                &[&now, &now],
            )
            .unwrap();
        let m2 = db
            .execute(
                "INSERT INTO memories(kind, content, created_at, updated_at, source_channel) \
                 VALUES('reflected', 'prefers quiet nights', ?, ?, 'desktop')",
                &[&(now + 1.0), &(now + 1.0)],
            )
            .unwrap();

        let active = db.list_active_memories(now + 10.0, 10);
        assert_eq!(active.len(), 2);
        assert_eq!(active[0].id, m2);
        assert_eq!(active[1].id, m1);

        let stats = db
            .reinforce_associations_tx(&ReconsolidationDbUpdate {
                memory_ids: &[m1, m2],
                assoc_step: 0.25,
                assoc_max_weight: 1.0,
                assoc_half_life_secs: 14.0 * 86400.0,
                salience_step: 0.12,
                salience_max_boost: 0.60,
                salience_half_life_secs: 7.0 * 86400.0,
                strength_step: 0.25,
                strength_max: 4.0,
                feedback_gain: 1.0,
                max_co_recall_ids: 6,
                now: now + 20.0,
            })
            .unwrap();
        assert_eq!(stats.memories_boosted, 2);
        assert_eq!(stats.association_pairs_updated, 1);
        assert_eq!(db.memory_associations_for_seeds(&[m1]).len(), 1);

        assert_eq!(db.expire_memory_at(m1, now + 30.0), 1);
        let active_after = db.list_active_memories(now + 35.0, 10);
        assert_eq!(active_after.len(), 1);
        assert_eq!(active_after[0].id, m2);
    }

    #[test]
    fn profile_memory_condition_rejects_untrusted_kinds_channels_and_non_master_events() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let master_ev = db
            .add_event("user", "i love oolong tea", "master", Some(now), Default::default())
            .unwrap();
        let stranger_ev = db
            .add_event("user", "stranger talking", "other", Some(now), Default::default())
            .unwrap();
        let mut misheard_meta = serde_json::Map::new();
        misheard_meta.insert("misheard".into(), serde_json::json!(1));
        let misheard_ev = db
            .add_event("user", "misheard words", "master", Some(now), misheard_meta)
            .unwrap();

        let good_id = db
            .insert_memory(&MemoryInsertRow {
                kind: "user_statement",
                content: "loves oolong tea",
                created_at: now,
                updated_at: now,
                source_event_id: Some(master_ev),
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "voice",
                scene_context: "",
                media_type: "",
                media_path: "",
                media_meta_json: "{}",
                media_embedding: None,
                emotion_peak: 0.2,
                emotion_name: "",
                felt_note: "",
                valid_from: now,
                entities_json: "[]",
                trigger_cues: "",
            })
            .unwrap();
        let web_id = db
            .insert_memory(&MemoryInsertRow {
                kind: "web_search",
                content: "search snippet",
                created_at: now,
                updated_at: now,
                source_event_id: None,
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "web_search",
                scene_context: "",
                media_type: "",
                media_path: "",
                media_meta_json: "{}",
                media_embedding: None,
                emotion_peak: 0.0,
                emotion_name: "",
                felt_note: "",
                valid_from: now,
                entities_json: "[]",
                trigger_cues: "",
            })
            .unwrap();
        let perc_ch_id = db
            .insert_memory(&MemoryInsertRow {
                kind: "user_statement",
                content: "screen capture line",
                created_at: now,
                updated_at: now,
                source_event_id: None,
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "perception",
                scene_context: "",
                media_type: "",
                media_path: "",
                media_meta_json: "{}",
                media_embedding: None,
                emotion_peak: 0.0,
                emotion_name: "",
                felt_note: "",
                valid_from: now,
                entities_json: "[]",
                trigger_cues: "",
            })
            .unwrap();
        let stranger_id = db
            .insert_memory(&MemoryInsertRow {
                kind: "user_statement",
                content: "from stranger",
                created_at: now,
                updated_at: now,
                source_event_id: Some(stranger_ev),
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "voice",
                scene_context: "",
                media_type: "",
                media_path: "",
                media_meta_json: "{}",
                media_embedding: None,
                emotion_peak: 0.0,
                emotion_name: "",
                felt_note: "",
                valid_from: now,
                entities_json: "[]",
                trigger_cues: "",
            })
            .unwrap();
        let misheard_id = db
            .insert_memory(&MemoryInsertRow {
                kind: "user_statement",
                content: "from misheard",
                created_at: now,
                updated_at: now,
                source_event_id: Some(misheard_ev),
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "voice",
                scene_context: "",
                media_type: "",
                media_path: "",
                media_meta_json: "{}",
                media_embedding: None,
                emotion_peak: 0.0,
                emotion_name: "",
                felt_note: "",
                valid_from: now,
                entities_json: "[]",
                trigger_cues: "",
            })
            .unwrap();

        assert!(db.is_valid_profile_memory(good_id, now + 1.0));
        assert!(!db.is_valid_profile_memory(web_id, now + 1.0));
        assert!(!db.is_valid_profile_memory(perc_ch_id, now + 1.0));
        assert!(!db.is_valid_profile_memory(stranger_id, now + 1.0));
        assert!(!db.is_valid_profile_memory(misheard_id, now + 1.0));

        let cursor = ProfileMemoryCursor {
            since_event_id: 0,
            since_mem_at: 0.0,
            since_mem_id: 0,
            now: now + 1.0,
        };
        assert!(db.has_new_profile_memories(&cursor));
        let listed = db.list_new_profile_memories(&cursor, 20);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].0, good_id);
    }

    #[test]
    fn memory_repo_crud_revise_delete_media_and_recall_queries() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let e1 = db
            .add_event("user", "took a walk", "master", Some(now), Default::default())
            .unwrap();
        let slice_id = db
            .insert_daily_slice_memory("experience", "evening walk", now, Some(e1))
            .unwrap();
        assert_eq!(db.update_memory_emotion_peak_max(e1, 0.80, "warm"), 1);
        assert_eq!(db.update_memory_emotion_peak_max(e1, 0.40, "calm"), 0);

        let rev_before = db.recall_revision();
        let revised = db
            .revise_memory_tx(&MemoryReviseTx {
                old_id: slice_id,
                kind: "experience",
                new_content: "long evening walk",
                now: now + 5.0,
                source_event_id: Some(e1),
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "daily_slices",
                scene_context: "",
                emotion_peak: 0.80,
                emotion_name: "warm",
                felt_note: "",
                entities_json: "[\"park\"]",
                trigger_cues: "walk",
            })
            .unwrap()
            .unwrap();
        assert_ne!(db.recall_revision(), rev_before);

        let q = EligibleRecallQuery {
            felt_kind: "felt",
            include_felt: false,
            felt_cutoff_at: now,
            when: now + 10.0,
        };
        let ids = db.select_eligible_recall_ids(&q).unwrap();
        assert_eq!(ids, vec![revised]);
        let rows = db.select_eligible_recall_rows(&q).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].content, "long evening walk");
        assert!(db.get_memory_link_target(revised).is_some());

        let deleted = db.delete_memory_and_check_media(revised);
        assert_eq!(deleted, Some((String::new(), false)));
    }

    #[test]
    fn surprise_retention_shrinks_routine_rows_and_never_shrinks_protected_rows() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let make_row = |content: &str, peak: f64| {
            db.insert_memory(&MemoryInsertRow {
                kind: "user_statement",
                content,
                created_at: now,
                updated_at: now,
                source_event_id: None,
                source_event_ids_json: "[]",
                embedding: None,
                source_channel: "voice",
                scene_context: "",
                media_type: "",
                media_path: "",
                media_meta_json: "{}",
                media_embedding: None,
                emotion_peak: peak,
                emotion_name: "",
                felt_note: "",
                valid_from: now,
                entities_json: "[]",
                trigger_cues: "",
            })
            .unwrap()
        };
        let retention_of = |id: i64| -> f64 {
            db.select_eligible_recall_rows(&EligibleRecallQuery {
                felt_kind: "felt",
                include_felt: false,
                felt_cutoff_at: now,
                when: now + 1.0,
            })
            .unwrap()
            .into_iter()
            .find(|r| r.id == id)
            .unwrap()
            .retention_factor
        };

        // (a) Low-surprise routine row drops retention_factor from 1.0 to 0.75
        let routine_id = make_row("had water", 0.10);
        assert!((retention_of(routine_id) - 1.0).abs() < 1e-6);
        assert!(db.update_memory_surprise_retention(&SurpriseRetentionUpdate {
            memory_id: routine_id,
            surprise_score: 0.15,
            salience_boost: 0.05,
            retention_factor: 0.75,
            high_surprise_threshold: 0.65,
            inflection_emotion_floor: 0.70,
        }));
        assert!((retention_of(routine_id) - 0.75).abs() < 1e-6);

        // (b1) Protected (>1.0) row never shrinks when a lower retention_factor arrives
        let protected_id = make_row("big life milestone", 0.20);
        assert!(db.update_memory_surprise_retention(&SurpriseRetentionUpdate {
            memory_id: protected_id,
            surprise_score: 0.80,
            salience_boost: 0.30,
            retention_factor: 1.80,
            high_surprise_threshold: 0.65,
            inflection_emotion_floor: 0.70,
        }));
        assert!((retention_of(protected_id) - 1.80).abs() < 1e-6);
        assert!(db.update_memory_surprise_retention(&SurpriseRetentionUpdate {
            memory_id: protected_id,
            surprise_score: 0.10,
            salience_boost: 0.02,
            retention_factor: 0.60,
            high_surprise_threshold: 0.65,
            inflection_emotion_floor: 0.70,
        }));
        assert!((retention_of(protected_id) - 1.80).abs() < 1e-6);

        // (b2) High-emotion row (>= inflection_emotion_floor) never shrinks below 1.0
        let emo_id = make_row("heartfelt confession", 0.85);
        assert!(db.update_memory_surprise_retention(&SurpriseRetentionUpdate {
            memory_id: emo_id,
            surprise_score: 0.10,
            salience_boost: 0.05,
            retention_factor: 0.65,
            high_surprise_threshold: 0.65,
            inflection_emotion_floor: 0.70,
        }));
        assert!((retention_of(emo_id) - 1.0).abs() < 1e-6);
    }
}
