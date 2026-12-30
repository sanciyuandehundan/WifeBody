//! Typed memories, graph links, REALM 1-hop associations, hot index, and episodic bridge
//! repository methods on `Database`.

use super::{normalize_rel_type, now_secs, Database, VALID_MEMORY_AT};
use rusqlite::{params, OptionalExtension};
use std::collections::HashMap;
use std::sync::atomic::Ordering;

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

#[derive(Debug, Clone, PartialEq)]
pub struct HotIndexRow {
    pub character_epoch: u64,
    pub built_at: f64,
    pub payload_json: String,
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

const PROFILE_MEMORY_CONDITION: &str = "kind NOT IN ('self', 'lived', 'felt') \
    AND (valid_from IS NULL OR valid_from <= ?) \
    AND (valid_until IS NULL OR valid_until > ?) \
    AND (source_event_id IS NULL OR NOT EXISTS ( \
        SELECT 1 FROM events e WHERE e.id = memories.source_event_id AND e.kind IN ('user', 'self') \
        AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
          OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
          OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)))";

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
        self.conn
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
            .unwrap_or(0)
    }

    pub fn prune_memories_by_kind_before(&self, kind: &str, before_updated_at: f64) -> usize {
        self.conn
            .lock()
            .execute(
                "DELETE FROM memories WHERE kind=?1 AND updated_at < ?2",
                params![kind, before_updated_at],
            )
            .unwrap_or(0)
    }

    pub fn has_new_profile_memories(&self, cursor: &ProfileMemoryCursor) -> bool {
        let sql = format!(
            "SELECT 1 FROM memories \
             WHERE {PROFILE_MEMORY_CONDITION} AND created_at<=? \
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
        let sql = format!(
            "SELECT id, content, updated_at FROM memories \
             WHERE {PROFILE_MEMORY_CONDITION} AND created_at<=? \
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
        let sql = format!(
            "SELECT 1 FROM memories WHERE id=?1 AND {PROFILE_MEMORY_CONDITION} LIMIT 1"
        );
        self.conn
            .lock()
            .query_row(&sql, params![memory_id, now, now], |_| Ok(()))
            .is_ok()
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
        let conn = self.conn.lock();
        let tx = conn.unchecked_transaction()?;
        tx.execute(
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
        tx.execute(
            "INSERT INTO kv(key, value) VALUES('context_epoch_state', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            params![req.epoch_state_json],
        )?;
        tx.commit()?;
        Ok(())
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

    /// Bidirectional typed upsert into `memory_links`, keeping `max(weight, new_weight)`.
    pub fn upsert_memory_link_typed(&self, edge: &MemoryLinkWrite<'_>) -> rusqlite::Result<()> {
        if edge.src_id == edge.dst_id || !edge.weight.is_finite() || edge.weight <= 0.0 {
            return Ok(());
        }
        let w = edge.weight.clamp(0.0, 1.0);
        let rel = normalize_rel_type(edge.rel_type);
        let conn = self.conn.lock();
        let guard = conn.unchecked_transaction()?;
        let sql = "INSERT INTO memory_links(src_id, dst_id, weight, rel_type, created_at) \
                   VALUES(?, ?, ?, ?, ?) \
                   ON CONFLICT(src_id, dst_id) DO UPDATE SET \
                   weight = max(weight, excluded.weight), \
                   rel_type = CASE WHEN excluded.weight >= weight THEN excluded.rel_type ELSE rel_type END, \
                   created_at = excluded.created_at";
        guard.execute(sql, params![edge.src_id, edge.dst_id, w, rel, edge.now])?;
        guard.execute(sql, params![edge.dst_id, edge.src_id, w, rel, edge.now])?;
        guard.commit()
    }

    /// Directed typed upsert into `memory_links` (used for directed `"supersedes"` revisions).
    pub fn upsert_directed_memory_link(&self, edge: &MemoryLinkWrite<'_>) -> rusqlite::Result<()> {
        if edge.src_id == edge.dst_id || !edge.weight.is_finite() || edge.weight <= 0.0 {
            return Ok(());
        }
        let w = edge.weight.clamp(0.0, 1.0);
        let rel = normalize_rel_type(edge.rel_type);
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO memory_links(src_id, dst_id, weight, rel_type, created_at) \
             VALUES(?, ?, ?, ?, ?) \
             ON CONFLICT(src_id, dst_id) DO UPDATE SET \
             weight = max(weight, excluded.weight), \
             rel_type = excluded.rel_type, \
             created_at = excluded.created_at",
            params![edge.src_id, edge.dst_id, w, rel, edge.now],
        )?;
        Ok(())
    }

    /// Bidirectional upsert into `memory_links`, keeping `max(weight, new_weight)`.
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

    /// Replaces all outgoing/incoming non-`supersedes` `memory_links` for `memory_id` with typed bidirectional edges.
    pub fn replace_memory_links_typed(
        &self,
        memory_id: i64,
        links: &[(i64, f64, &str)],
        now: f64,
    ) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        let guard = conn.unchecked_transaction()?;
        guard.execute(
            "DELETE FROM memory_links WHERE (src_id=? OR dst_id=?) AND rel_type<>'supersedes'",
            params![memory_id, memory_id],
        )?;
        let sql = "INSERT INTO memory_links(src_id, dst_id, weight, rel_type, created_at) \
                   VALUES(?, ?, ?, ?, ?) \
                   ON CONFLICT(src_id, dst_id) DO UPDATE SET \
                   weight = max(weight, excluded.weight), \
                   rel_type = CASE WHEN rel_type='supersedes' THEN rel_type WHEN excluded.weight >= weight THEN excluded.rel_type ELSE rel_type END, \
                   created_at = excluded.created_at";
        for &(other_id, weight, raw_rel) in links {
            if other_id == memory_id || !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            let w = weight.clamp(0.0, 1.0);
            let rel = normalize_rel_type(raw_rel);
            guard.execute(sql, params![memory_id, other_id, w, rel, now])?;
            guard.execute(sql, params![other_id, memory_id, w, rel, now])?;
        }
        guard.commit()
    }

    /// Replaces all outgoing/incoming `memory_links` for `memory_id` with bidirectional edges.
    pub fn replace_memory_links_for(
        &self,
        memory_id: i64,
        links: &[(i64, f64)],
        now: f64,
    ) -> rusqlite::Result<()> {
        let typed: Vec<(i64, f64, &str)> = links.iter().map(|&(id, w)| (id, w, "related")).collect();
        self.replace_memory_links_typed(memory_id, &typed, now)
    }

    /// Batch-loads adjacent typed `memory_links` edges `(src_id, dst_id, weight, rel_type)` for a set of seed IDs.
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
            "SELECT src_id, dst_id, weight, rel_type FROM memory_links WHERE src_id IN ({marks}) OR dst_id IN ({marks})"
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

        let _write = self.memory_write.lock();
        let stats = {
            let conn = self.conn.lock();
            let tx = conn.unchecked_transaction()?;

            let prev_kv: Option<String> = tx
                .query_row(
                    "SELECT value FROM kv WHERE key='memory_strength'",
                    [],
                    |r| r.get(0),
                )
                .optional()?;
            let mut strength: HashMap<String, f64> = prev_kv
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_default();
            for &id in &uniq {
                let entry = strength.entry(id.to_string()).or_insert(1.0);
                *entry = ((*entry + str_step).min(str_max) * 1000.0).round() / 1000.0;
            }
            let encoded_strength = serde_json::to_string(&strength)?;
            tx.execute(
                "INSERT INTO kv(key, value) VALUES('memory_strength', ?1) \
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                params![encoded_strength],
            )?;

            let mut valid_ids = Vec::with_capacity(uniq.len());
            let mut out = ReconsolidationDbStats::default();

            for &id in &uniq {
                let row: Option<(f64, Option<f64>, f64)> = tx
                    .query_row(
                        "SELECT salience_boost, last_recalled_at, updated_at FROM memories WHERE id=?1",
                        [id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()?;
                let Some((prev_sal, last_at, updated_at)) = row else {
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
                let next_sal = (((decayed + delta).clamp(0.0, max_sal)) * 10000.0).round() / 10000.0;
                tx.execute(
                    "UPDATE memories SET salience_boost=?1, recall_count=recall_count+1, last_recalled_at=?2 WHERE id=?3",
                    params![next_sal, now, id],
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
                    let prev: Option<(f64, i64, f64)> = tx
                        .query_row(
                            "SELECT weight, co_recall_count, updated_at FROM memory_associations WHERE src_id=?1 AND dst_id=?2",
                            params![a, b],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                        )
                        .optional()?;
                    let (decayed_w, next_count) = match prev {
                        Some((w, cnt, prev_at)) => {
                            let dt = (now - prev_at).max(0.0);
                            let w_clean = if w.is_finite() { w.clamp(0.0, max_w) } else { 0.0 };
                            (w_clean * 2.0f64.powf(-dt / assoc_hl), cnt.saturating_add(1))
                        }
                        None => (0.0, 1),
                    };
                    let delta = assoc_step * eff_gain * (1.0 - decayed_w / max_w).max(0.0);
                    let next_w = (((decayed_w + delta).clamp(0.0, max_w)) * 10000.0).round() / 10000.0;
                    let upsert_sql = "INSERT INTO memory_associations(src_id, dst_id, weight, co_recall_count, updated_at) \
                                      VALUES(?1, ?2, ?3, ?4, ?5) \
                                      ON CONFLICT(src_id, dst_id) DO UPDATE SET \
                                      weight=excluded.weight, co_recall_count=excluded.co_recall_count, updated_at=excluded.updated_at";
                    tx.execute(upsert_sql, params![a, b, next_w, next_count, now])?;
                    tx.execute(upsert_sql, params![b, a, next_w, next_count, now])?;
                    out.association_pairs_updated += 1;
                    if next_w > out.max_edge_weight_after {
                        out.max_edge_weight_after = next_w;
                    }
                }
            }

            tx.commit()?;
            out
        };
        drop(_write);
        if stats.memories_boosted > 0 {
            self.hot_index_gen.fetch_add(1, Ordering::Release);
            self.notify_changed();
        }
        Ok(stats)
    }

    /// Batch-loads 1-hop co-retrieval edges from `memory_associations` originating at `seed_ids`.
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
             FROM memory_associations WHERE src_id IN ({marks}) \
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
             FROM memory_associations a \
             JOIN memories s ON s.id = a.src_id \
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

    /// Decays stale `memory_associations` weights using half-life and prunes edges below `min_weight`.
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
        let _write = self.memory_write.lock();
        let changed = self
            .with_conn(|conn| -> rusqlite::Result<usize> {
                let tx = conn.unchecked_transaction()?;
                let rows: Vec<(i64, i64, f64, f64)> = {
                    let mut stmt = tx.prepare(
                        "SELECT src_id, dst_id, weight, updated_at FROM memory_associations WHERE updated_at < ?1",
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
                        touched += tx.execute(
                            "DELETE FROM memory_associations WHERE src_id=?1 AND dst_id=?2",
                            params![src_id, dst_id],
                        )?;
                    } else if (next_w - weight).abs() >= 1e-4 {
                        touched += tx.execute(
                            "UPDATE memory_associations SET weight=?1, updated_at=?2 WHERE src_id=?3 AND dst_id=?4",
                            params![next_w, eff_now, src_id, dst_id],
                        )?;
                    }
                }
                tx.commit()?;
                Ok(touched)
            })
            .unwrap_or(0);
        drop(_write);
        if changed > 0 {
            self.hot_index_gen.fetch_add(1, Ordering::Release);
            self.notify_changed();
        }
        changed
    }

    pub fn hot_index_revision(&self) -> (i64, i64, u64) {
        let guard = self.conn.lock();
        let gen = self.hot_index_gen.load(Ordering::Acquire);
        let external: i64 = guard
            .query_row("PRAGMA main.data_version", [], |r| r.get(0))
            .unwrap_or(0);
        let local: i64 = guard
            .query_row("SELECT value FROM temp.hot_revision", [], |r| r.get(0))
            .unwrap_or(0);
        (external, local, gen)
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

    pub fn save_hot_index(
        &self,
        character_epoch: u64,
        built_at: f64,
        payload_json: &str,
    ) -> anyhow::Result<()> {
        let epoch_i = character_epoch as i64;
        let when = if built_at.is_finite() {
            built_at
        } else {
            now_secs()
        };
        let guard = self.conn.lock();
        guard.execute(
            "INSERT INTO memory_hot_index(id, character_epoch, built_at, payload_json) \
             VALUES(1, ?1, ?2, ?3) \
             ON CONFLICT(id) DO UPDATE SET \
             character_epoch=excluded.character_epoch, built_at=excluded.built_at, payload_json=excluded.payload_json",
            params![epoch_i, when, payload_json],
        )?;
        Ok(())
    }

    pub fn load_hot_index(&self) -> Option<HotIndexRow> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT character_epoch, built_at, payload_json FROM memory_hot_index WHERE id=1",
                [],
                |r| {
                    Ok(HotIndexRow {
                        character_epoch: r.get::<_, i64>(0)?.max(0) as u64,
                        built_at: r.get(1)?,
                        payload_json: r.get(2)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn clear_hot_index(&self) -> anyhow::Result<()> {
        let guard = self.conn.lock();
        guard.execute("DELETE FROM memory_hot_index WHERE id=1", [])?;
        self.hot_index_gen.fetch_add(1, Ordering::Release);
        Ok(())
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
}
