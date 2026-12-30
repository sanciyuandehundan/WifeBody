use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::Result;
use rusqlite::params;

use crate::core_types::clock::now_secs;
use crate::core_types::spec::MindSpec;
use crate::domain::lived_attitudes::list_scoped_attitudes;

use super::types::{
    blob_to_f32, dot_f32, normalize_unit_vec, terms, HotAnchorEntry, HotAnchorNeighbor,
    HotAttitudeEntry, HotEpisodeEntry, HotIndexSnapshot, HotProfileEntry, HotThreadEntry,
    MemoryRow, SpeculativeHotRecallRequest, SpeculativeHotRecallResult, WEB_SEARCH,
};
use super::Memory;

pub(super) struct CompiledHotIndex {
    snapshot: HotIndexSnapshot,
    db_revision: (i64, i64, u64),
    episode_tokens: Vec<HashSet<String>>,
    episode_vecs: Vec<Option<Vec<f32>>>,
    thread_tokens: Vec<HashSet<String>>,
    anchor_tokens: Vec<HashSet<String>>,
    anchor_vecs: Vec<Option<Vec<f32>>>,
    attitude_tokens: Vec<HashSet<String>>,
    attitude_vecs: Vec<Option<Vec<f32>>>,
}

impl CompiledHotIndex {
    fn compile(
        snapshot: HotIndexSnapshot,
        db_revision: (i64, i64, u64),
        episode_vecs: Vec<Option<Vec<f32>>>,
        anchor_vecs: Vec<Option<Vec<f32>>>,
        attitude_vecs: Vec<Option<Vec<f32>>>,
    ) -> Self {
        let episode_tokens = snapshot
            .salient_episodes
            .iter()
            .map(|e| {
                let mut set = terms(&e.content);
                if !e.scene_context.is_empty() {
                    set.extend(terms(&e.scene_context));
                }
                for ent in &e.entities {
                    set.extend(terms(ent));
                }
                if !e.trigger_cues.is_empty() {
                    set.extend(terms(&e.trigger_cues));
                }
                set
            })
            .collect();
        let thread_tokens = snapshot
            .active_threads
            .iter()
            .map(|t| {
                let mut set = terms(&t.subject);
                set.extend(terms(&t.summary));
                set
            })
            .collect();
        let anchor_tokens = snapshot
            .emotional_anchors
            .iter()
            .map(|a| terms(&a.content))
            .collect();
        let attitude_tokens = snapshot
            .core_attitudes
            .iter()
            .map(|a| {
                let mut set = terms(&a.target);
                set.extend(terms(&a.attitude_summary));
                set
            })
            .collect();
        Self {
            snapshot,
            db_revision,
            episode_tokens,
            episode_vecs,
            thread_tokens,
            anchor_tokens,
            anchor_vecs,
            attitude_tokens,
            attitude_vecs,
        }
    }
}

fn token_overlap_ratio(query_tokens: &HashSet<String>, doc_tokens: &HashSet<String>) -> f64 {
    if query_tokens.is_empty() || doc_tokens.is_empty() {
        return 0.0;
    }
    let hits = query_tokens.intersection(doc_tokens).count() as f64;
    if hits <= 0.0 {
        return 0.0;
    }
    let denom = (query_tokens.len().min(doc_tokens.len()).max(1) as f64).sqrt();
    (hits / denom).clamp(0.0, 2.0)
}

impl Memory {
    /// Deterministic Sleep-time Compute Hot Index builder (Letta):
    /// Precomputes active threads, high-salience recent episodes, strong associative emotional anchors,
    /// core attitudes, and confirmed profiles into a compact snapshot persisted in `wife.db` and
    /// compiled into the lock-free-read in-memory cache stamped with `character_epoch` and DB revision.
    /// Serialized under `memory_write` + a single SQLite transaction so concurrent deletes/edits
    /// can never be resurrected by an in-flight rebuild.
    pub fn rebuild_hot_index(
        &self,
        character_epoch: u64,
        now: Option<f64>,
    ) -> Result<HotIndexSnapshot> {
        let when = now.filter(|v| v.is_finite()).unwrap_or_else(now_secs);
        let spec = MindSpec::global();
        let living = &spec.living_memory;

        let _write = self.db.memory_write.lock();
        self.db.with_conn(|conn| -> Result<HotIndexSnapshot> {
            let tx = conn.unchecked_transaction()?;

            // 1. Active threads prioritized by wake flag, due_at, weight, and recency.
            let active_threads: Vec<HotThreadEntry> = {
                let mut stmt = tx.prepare(
                    "SELECT id, subject, summary, owner, wake, weight, due_at, follow_up_at \
                     FROM threads WHERE status='open' \
                     AND NOT EXISTS (SELECT 1 FROM events e WHERE e.id=threads.source_event_id AND e.kind='user' \
                        AND (coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                            OR coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                            OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)) \
                     ORDER BY (wake<>'') DESC, (due_at IS NOT NULL) DESC, weight DESC, updated_at DESC, id DESC \
                     LIMIT ?1",
                )?;
                let collected = stmt
                    .query_map([living.hot_index_max_threads as i64], |r| {
                        Ok(HotThreadEntry {
                            id: r.get(0)?,
                            subject: r.get(1)?,
                            summary: r.get(2)?,
                            owner: r.get(3)?,
                            wake: r.get(4)?,
                            weight: r.get(5)?,
                            due_at: r.get(6)?,
                            follow_up_at: r.get(7)?,
                        })
                    })?
                    .filter_map(Result::ok)
                    .collect();
                collected
            };

            // 2. High-salience recent episodes + embedding lookup map for pre-compiled RAM cache.
            let rows = self.eligible_rows(when, false)?;
            let mut row_by_id: HashMap<i64, &MemoryRow> = HashMap::with_capacity(rows.len());
            let mut scored_episodes: Vec<(f64, &MemoryRow)> = Vec::new();
            for row in rows.iter() {
                if matches!(row.kind.as_str(), "self" | "felt") {
                    continue;
                }
                if row.kind == WEB_SEARCH
                    && (when - row.updated_at) > spec.memory_decay.web_search_days * 86400.0
                {
                    continue;
                }
                row_by_id.insert(row.id, row);
                let age = (when - row.updated_at).max(0.0);
                let retention = row.retention_factor.clamp(0.25, 4.0);
                let eff_hl = self.half_life * (1.0 + 2.5 * row.emotion_peak) * retention;
                let recency = 0.5 + 0.5 * 2.0f64.powf(-age / eff_hl.max(60.0));
                let sal_dt = (when - row.last_recalled_at.unwrap_or(row.updated_at)).max(0.0);
                let eff_salience = row.salience_boost.clamp(0.0, living.salience_max_boost)
                    * 2.0f64.powf(-sal_dt / living.salience_half_life_secs.max(60.0));
                let salience_score = recency
                    * (1.0 + eff_salience)
                    * (1.0 + 0.35 * row.surprise_score.clamp(0.0, 1.0))
                    * (1.0 + 0.30 * row.emotion_peak.clamp(0.0, 1.0))
                    * retention.sqrt();
                scored_episodes.push((salience_score, row));
            }
            scored_episodes.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.updated_at.total_cmp(&a.1.updated_at))
                    .then_with(|| a.1.id.cmp(&b.1.id))
            });
            scored_episodes.truncate(living.hot_index_max_episodes);

            let mut salient_episodes = Vec::with_capacity(scored_episodes.len());
            let mut episode_vecs = Vec::with_capacity(scored_episodes.len());
            for (salience_score, row) in scored_episodes {
                salient_episodes.push(HotEpisodeEntry {
                    id: row.id,
                    kind: row.kind.clone(),
                    content: row.content.clone(),
                    scene_context: row.scene_context.clone(),
                    emotion_name: row.emotion_name.clone(),
                    emotion_peak: row.emotion_peak,
                    felt_note: row.felt_note.clone(),
                    salience_score: (salience_score * 10000.0).round() / 10000.0,
                    surprise_score: row.surprise_score,
                    updated_at: row.updated_at,
                    entities: row.entities.clone(),
                    trigger_cues: row.trigger_cues.clone(),
                });
                episode_vecs.push(row.embedding_vec().and_then(|v| normalize_unit_vec(&v)));
            }

            // 3. Strong associative emotional anchors from `memory_associations` + high-emotion memories.
            let top_assocs = self
                .db
                .top_memory_associations(when, living.hot_index_max_anchors * 8);
            let mut assoc_neighbors: HashMap<i64, Vec<HotAnchorNeighbor>> = HashMap::new();
            let mut assoc_sum: HashMap<i64, f64> = HashMap::new();
            for edge in top_assocs {
                let Some(&src_row) = row_by_id.get(&edge.src_id) else {
                    continue;
                };
                let Some(&dst_row) = row_by_id.get(&edge.dst_id) else {
                    continue;
                };
                if matches!(src_row.kind.as_str(), "self" | "felt")
                    || matches!(dst_row.kind.as_str(), "self" | "felt")
                {
                    continue;
                }
                let dt = (when - edge.updated_at).max(0.0);
                let eff_w = edge.weight.clamp(0.0, living.assoc_max_weight)
                    * 2.0f64.powf(-dt / living.assoc_half_life_secs.max(60.0));
                if eff_w < living.assoc_prune_min_weight {
                    continue;
                }
                *assoc_sum.entry(edge.src_id).or_insert(0.0) += eff_w;
                let list = assoc_neighbors.entry(edge.src_id).or_default();
                if list.len() < living.hot_index_max_anchor_neighbors
                    && !list.iter().any(|n| n.memory_id == edge.dst_id)
                {
                    list.push(HotAnchorNeighbor {
                        memory_id: edge.dst_id,
                        weight: (eff_w * 10000.0).round() / 10000.0,
                    });
                }
            }
            let mut anchor_cands: Vec<(f64, i64)> = Vec::new();
            for (&mid, &row) in &row_by_id {
                let a_w = assoc_sum.get(&mid).copied().unwrap_or(0.0);
                if a_w <= 0.0 && row.emotion_peak < 0.45 {
                    continue;
                }
                let sal_dt = (when - row.last_recalled_at.unwrap_or(row.updated_at)).max(0.0);
                let eff_sal = row.salience_boost.clamp(0.0, living.salience_max_boost)
                    * 2.0f64.powf(-sal_dt / living.salience_half_life_secs.max(60.0));
                let score = a_w.min(2.5) + 0.85 * row.emotion_peak.clamp(0.0, 1.0) + eff_sal;
                anchor_cands.push((score, mid));
            }
            anchor_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            anchor_cands.truncate(living.hot_index_max_anchors);

            let mut emotional_anchors = Vec::with_capacity(anchor_cands.len());
            let mut anchor_vecs = Vec::with_capacity(anchor_cands.len());
            for (anchor_score, mid) in anchor_cands {
                if let Some(&row) = row_by_id.get(&mid) {
                    emotional_anchors.push(HotAnchorEntry {
                        memory_id: mid,
                        content: row.content.clone(),
                        emotion_name: row.emotion_name.clone(),
                        emotion_peak: row.emotion_peak,
                        anchor_score: (anchor_score * 10000.0).round() / 10000.0,
                        neighbors: assoc_neighbors.remove(&mid).unwrap_or_default(),
                    });
                    anchor_vecs.push(row.embedding_vec().and_then(|v| normalize_unit_vec(&v)));
                }
            }

            // 4. Core attitudes (scoped lived_attitudes).
            let mut scoped_atts =
                list_scoped_attitudes(&self.db, None, living.hot_index_max_attitudes * 2);
            scoped_atts.sort_by(|a, b| {
                let sa = a.attitude.arousal_intensity * (1.0 + a.surprise_momentum);
                let sb = b.attitude.arousal_intensity * (1.0 + b.surprise_momentum);
                sb.total_cmp(&sa)
                    .then_with(|| b.attitude.updated_at.total_cmp(&a.attitude.updated_at))
                    .then_with(|| a.attitude.id.cmp(&b.attitude.id))
            });
            scoped_atts.truncate(living.hot_index_max_attitudes);
            let mut core_attitudes = Vec::with_capacity(scoped_atts.len());
            let mut attitude_vecs = Vec::with_capacity(scoped_atts.len());
            for item in scoped_atts {
                attitude_vecs.push(
                    item.attitude
                        .embedding
                        .as_deref()
                        .and_then(blob_to_f32)
                        .and_then(|v| normalize_unit_vec(&v)),
                );
                core_attitudes.push(HotAttitudeEntry {
                    id: item.attitude.id,
                    target: item.attitude.target,
                    scope: item.scope,
                    arousal_intensity: item.attitude.arousal_intensity,
                    valence_bias: item.attitude.valence_bias,
                    dominant_emotion: item.attitude.dominant_emotion,
                    attitude_summary: item.attitude.attitude_summary,
                });
            }

            // 5. Core confirmed user understanding profiles.
            let mut profiles = self.db.list_user_understanding(Some(&["confirmed"]));
            profiles.sort_by(|a, b| {
                b.seen_count
                    .cmp(&a.seen_count)
                    .then_with(|| b.updated_at.total_cmp(&a.updated_at))
                    .then_with(|| a.id.cmp(&b.id))
            });
            profiles.truncate(living.hot_index_max_profiles);
            let core_profiles: Vec<HotProfileEntry> = profiles
                .into_iter()
                .map(|p| HotProfileEntry {
                    id: p.id,
                    facet: p.facet,
                    content: p.content,
                })
                .collect();

            let snapshot = HotIndexSnapshot {
                character_epoch,
                built_at: when,
                active_threads,
                salient_episodes,
                emotional_anchors,
                core_attitudes,
                core_profiles,
            };
            let payload = serde_json::to_string(&snapshot)?;
            let epoch_i = character_epoch as i64;
            tx.execute(
                "INSERT INTO memory_hot_index(id, character_epoch, built_at, payload_json) \
                 VALUES(1, ?1, ?2, ?3) \
                 ON CONFLICT(id) DO UPDATE SET \
                 character_epoch=excluded.character_epoch, built_at=excluded.built_at, payload_json=excluded.payload_json",
                params![epoch_i, when, payload],
            )?;
            tx.commit()?;

            let db_revision = self.db.hot_index_revision();
            let compiled = Arc::new(CompiledHotIndex::compile(
                snapshot.clone(),
                db_revision,
                episode_vecs,
                anchor_vecs,
                attitude_vecs,
            ));
            *self.hot_index.write() = Some(compiled);
            Ok(snapshot)
        })
    }

    /// Strict hot-index invalidation: serialized under `db.conn` (clearing persisted DB FIRST,
    /// then clearing RAM cache) so a concurrent cold loader can never resurrect a pre-invalidation snapshot.
    pub fn invalidate_hot_index(&self, _next_character_epoch: u64) {
        self.db.with_conn(|_| {
            let _ = self.db.clear_hot_index();
            *self.hot_index.write() = None;
        });
    }

    /// Read-only cold warm-up from persisted `memory_hot_index` when `character_epoch` matches.
    /// Executes within a single `db.conn` acquisition, sampling `pre_rev` before reading and
    /// verifying `pre_rev == post_rev` before installing into RAM to eliminate TOCTOU races.
    pub fn load_persisted_hot_index(&self, character_epoch: u64) -> Result<Option<HotIndexSnapshot>> {
        self.db.with_conn(|_| -> Result<Option<HotIndexSnapshot>> {
            let pre_rev = self.db.hot_index_revision();
            let Some(row) = self.db.load_hot_index() else {
                return Ok(None);
            };
            if row.character_epoch != character_epoch {
                return Ok(None);
            }
            let snapshot: HotIndexSnapshot = serde_json::from_str(&row.payload_json)
                .map_err(|e| anyhow::anyhow!("corrupt memory_hot_index payload_json: {e}"))?;
            if snapshot.character_epoch != character_epoch {
                return Ok(None);
            }

            let mut mem_ids: Vec<i64> = Vec::with_capacity(
                snapshot.salient_episodes.len() + snapshot.emotional_anchors.len(),
            );
            for ep in &snapshot.salient_episodes {
                mem_ids.push(ep.id);
            }
            for anc in &snapshot.emotional_anchors {
                mem_ids.push(anc.memory_id);
            }
            let mem_blobs = self.db.load_memory_embeddings_by_ids(&mem_ids);
            let mem_vecs: HashMap<i64, Vec<f32>> = mem_blobs
                .into_iter()
                .filter_map(|(id, blob)| {
                    let v = blob_to_f32(&blob).and_then(|raw| normalize_unit_vec(&raw))?;
                    Some((id, v))
                })
                .collect();

            let att_ids: Vec<i64> = snapshot.core_attitudes.iter().map(|a| a.id).collect();
            let att_blobs = self.db.load_attitude_embeddings_by_ids(&att_ids);
            let att_map: HashMap<i64, Vec<f32>> = att_blobs
                .into_iter()
                .filter_map(|(id, blob)| {
                    let v = blob_to_f32(&blob).and_then(|raw| normalize_unit_vec(&raw))?;
                    Some((id, v))
                })
                .collect();

            let ep_vecs: Vec<Option<Vec<f32>>> = snapshot
                .salient_episodes
                .iter()
                .map(|e| mem_vecs.get(&e.id).cloned())
                .collect();
            let anc_vecs: Vec<Option<Vec<f32>>> = snapshot
                .emotional_anchors
                .iter()
                .map(|a| mem_vecs.get(&a.memory_id).cloned())
                .collect();
            let att_vecs: Vec<Option<Vec<f32>>> = snapshot
                .core_attitudes
                .iter()
                .map(|a| att_map.get(&a.id).cloned())
                .collect();

            let post_rev = self.db.hot_index_revision();
            if pre_rev != post_rev {
                return Ok(None);
            }
            let compiled = Arc::new(CompiledHotIndex::compile(
                snapshot.clone(),
                pre_rev,
                ep_vecs,
                anc_vecs,
                att_vecs,
            ));
            *self.hot_index.write() = Some(compiled);
            Ok(Some(snapshot))
        })
    }

    /// Deterministic, strictly read-only, sub-millisecond speculative hot recall for `arch8a`
    /// speculative prefill:
    /// - Zero DB write locks and zero side effects.
    /// - Verifies both `character_epoch` AND live DB mutation revision `(data_version, hot_revision, gen)`.
    /// - Returns `epoch_matched = false` with empty results on any character epoch or DB mutation invalidation.
    pub fn speculative_hot_recall(
        &self,
        req: &SpeculativeHotRecallRequest<'_>,
    ) -> SpeculativeHotRecallResult {
        if !self.enabled {
            return SpeculativeHotRecallResult {
                character_epoch: req.character_epoch,
                epoch_matched: false,
                cache_hit: false,
                ..Default::default()
            };
        }

        let live_rev = self.db.hot_index_revision();
        let (compiled_opt, cache_hit) = {
            let guard = self.hot_index.read();
            match guard.as_ref() {
                Some(c)
                    if c.snapshot.character_epoch == req.character_epoch
                        && c.db_revision == live_rev =>
                {
                    (Some(Arc::clone(c)), true)
                }
                _ => (None, false),
            }
        };

        let compiled = match compiled_opt {
            Some(c) => c,
            None => {
                match self.load_persisted_hot_index(req.character_epoch) {
                    Ok(Some(_)) => {}
                    Ok(None) => {
                        return SpeculativeHotRecallResult {
                            character_epoch: req.character_epoch,
                            epoch_matched: false,
                            cache_hit: false,
                            ..Default::default()
                        };
                    }
                    Err(err) => {
                        tracing::error!(error = %err, "corrupt persisted memory_hot_index");
                        return SpeculativeHotRecallResult {
                            character_epoch: req.character_epoch,
                            epoch_matched: false,
                            cache_hit: false,
                            ..Default::default()
                        };
                    }
                }
                let post_rev = self.db.hot_index_revision();
                let guard = self.hot_index.read();
                match guard.as_ref() {
                    Some(c)
                        if c.snapshot.character_epoch == req.character_epoch
                            && c.db_revision == post_rev =>
                    {
                        Arc::clone(c)
                    }
                    _ => {
                        return SpeculativeHotRecallResult {
                            character_epoch: req.character_epoch,
                            epoch_matched: false,
                            cache_hit: false,
                            ..Default::default()
                        };
                    }
                }
            }
        };

        let q_trimmed = req.query_text.trim();
        let q_tokens = if q_trimmed.is_empty() {
            HashSet::new()
        } else {
            terms(q_trimmed)
        };
        let q_vec = req.query_vector.and_then(normalize_unit_vec);

        let score_vec = |doc_vec: &Option<Vec<f32>>| -> f64 {
            match (&q_vec, doc_vec) {
                (Some(qv), Some(dv)) if qv.len() == dv.len() => {
                    (dot_f32(qv, dv) as f64).clamp(0.0, 1.0)
                }
                _ => 0.0,
            }
        };

        // Rank episodes purely in-RAM.
        let episodes = if req.max_episodes == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .salient_episodes
                .iter()
                .enumerate()
                .map(|(i, ep)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.episode_tokens[i]);
                    let vec_s = score_vec(&compiled.episode_vecs[i]);
                    let s = ep.salience_score + 1.4 * lex + 1.8 * vec_s;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_episodes)
                .map(|(_, i)| compiled.snapshot.salient_episodes[i].clone())
                .collect()
        };

        // Rank active threads purely in-RAM.
        let threads = if req.max_threads == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .active_threads
                .iter()
                .enumerate()
                .map(|(i, th)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.thread_tokens[i]);
                    let wake_bonus = if !th.wake.is_empty() { 0.4 } else { 0.0 };
                    let s = th.weight + wake_bonus + 1.2 * lex;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_threads)
                .map(|(_, i)| compiled.snapshot.active_threads[i].clone())
                .collect()
        };

        // Rank emotional anchors purely in-RAM.
        let anchors = if req.max_anchors == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .emotional_anchors
                .iter()
                .enumerate()
                .map(|(i, anc)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.anchor_tokens[i]);
                    let vec_s = score_vec(&compiled.anchor_vecs[i]);
                    let s = anc.anchor_score + 1.3 * lex + 1.6 * vec_s;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_anchors)
                .map(|(_, i)| compiled.snapshot.emotional_anchors[i].clone())
                .collect()
        };

        // Rank core attitudes purely in-RAM.
        let attitudes = if req.max_attitudes == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .core_attitudes
                .iter()
                .enumerate()
                .map(|(i, att)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.attitude_tokens[i]);
                    let vec_s = score_vec(&compiled.attitude_vecs[i]);
                    let s = att.arousal_intensity + 1.2 * lex + 1.5 * vec_s;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_attitudes)
                .map(|(_, i)| compiled.snapshot.core_attitudes[i].clone())
                .collect()
        };

        let profiles: Vec<HotProfileEntry> = compiled
            .snapshot
            .core_profiles
            .iter()
            .take(req.max_profiles)
            .cloned()
            .collect();

        SpeculativeHotRecallResult {
            character_epoch: req.character_epoch,
            epoch_matched: true,
            cache_hit,
            built_at: compiled.snapshot.built_at,
            episodes,
            threads,
            anchors,
            attitudes,
            profiles,
        }
    }
}
