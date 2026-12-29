use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};

use crate::core_types::clock::now_secs;
use crate::core_types::emotion_constants::FeelingId;
use crate::core_types::spec::MindSpec;
use crate::storage::db::{Database, ReconsolidationDbUpdate, VerbatimWindow};

use super::types::{
    blob_to_f32, bm25_tokens, dominant_emotion, dot_f32, is_own_kind, media_unit, merge_event_ids,
    parse_entities_json, parse_event_ids_json, terms, MemoryQueryChannels, MemoryRow,
    RecallRequest, ReconsolidationRequest, ReconsolidationResult, FELT, REFLECTED, VALID_AT,
    WEB_SEARCH,
};
use super::Memory;

fn media_blob_cosine_score(query_vec: &[f32], target_blob: &[u8], bar: f64) -> f64 {
    let dim = query_vec.len();
    if dim == 0 || target_blob.len() != dim * 4 {
        return 0.0;
    }
    let hits = wife_infer::embed_cpu::simd_batch_cosine_top_k(query_vec, target_blob, dim, 1);
    let Some((_, cos)) = hits.first() else {
        return 0.0;
    };
    let cosine = *cos as f64;
    if cosine > bar {
        0.8 * cosine
    } else {
        0.0
    }
}

fn text_to_media_bar(media_type: &str) -> Option<f64> {
    let spec = &MindSpec::global().recall;
    match media_type {
        "image" => Some(spec.cross_modal_text_to_image),
        "audio" => Some(spec.cross_modal_text_to_audio),
        _ => None,
    }
}

fn media_to_media_bar(media_type: &str) -> Option<f64> {
    let spec = &MindSpec::global().recall;
    match media_type {
        "image" => Some(spec.cross_modal_image_to_image),
        "audio" => Some(spec.cross_modal_audio_to_audio),
        _ => None,
    }
}

fn linked_tags(entities: &[String], tags: &str) -> bool {
    let set: HashSet<_> = tags.split_whitespace().collect();
    entities.iter().any(|e| !e.is_empty() && set.contains(e.as_str()))
}

pub(super) struct IndexedText {
    content: String,
    scene: String,
    entities: Vec<String>,
    cues: String,
    tf: HashMap<String, f64>,
    len: f64,
    terms: std::sync::OnceLock<HashSet<String>>,
}

impl IndexedText {
    fn matches(&self, row: &MemoryRow) -> bool {
        self.content == row.content && self.scene == row.scene_context
            && self.entities == row.entities && self.cues == row.trigger_cues
    }

    fn build(row: &MemoryRow) -> Self {
        let mut wtf: HashMap<String, f64> = HashMap::new();
        let ent_joined = row.entities.join(" ");
        for tok in bm25_tokens(&ent_joined) {
            *wtf.entry(tok).or_insert(0.0) += 2.2;
        }
        for tok in bm25_tokens(&row.trigger_cues) {
            *wtf.entry(tok).or_insert(0.0) += 1.7;
        }
        let body = if row.scene_context.is_empty() {
            row.content.clone()
        } else {
            format!("{} {}", row.content, row.scene_context)
        };
        for tok in bm25_tokens(&body) {
            *wtf.entry(tok).or_insert(0.0) += 1.0;
        }
        let dl: f64 = wtf.values().sum::<f64>().max(1.0);
        Self {
            content: row.content.clone(), scene: row.scene_context.clone(),
            entities: row.entities.clone(), cues: row.trigger_cues.clone(),
            tf: wtf, len: dl, terms: Default::default(),
        }
    }
}

#[derive(Default)]
pub(super) struct LexicalIndex {
    pub(super) docs: HashMap<i64, Arc<IndexedText>>,
    df: HashMap<String, usize>,
}

impl LexicalIndex {
    fn sync(&mut self, rows: &[(&MemoryRow, f64)], active: &HashMap<i64, usize>) {
        self.docs.retain(|id, doc| {
            if active.get(id).is_some_and(|&i| doc.matches(rows[i].0)) {
                return true;
            }
            for token in doc.tf.keys() {
                let count = self.df.get_mut(token).unwrap();
                *count -= 1;
                if *count == 0 { self.df.remove(token); }
            }
            false
        });
        for (row, _) in rows {
            self.docs.entry(row.id).or_insert_with(|| {
                let doc = IndexedText::build(row);
                for token in doc.tf.keys() {
                    *self.df.entry(token.clone()).or_default() += 1;
                }
                Arc::new(doc)
            });
        }
    }
}

pub(super) struct RecallRows {
    owner: std::sync::Weak<Database>,
    revision: (i64, i64),
    rows: Arc<Vec<MemoryRow>>,
}

fn decode_recall_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryRow> {
    let raw_blob = |col: usize| -> Option<Arc<[u8]>> {
        let bytes = r.get_ref(col).ok()?.as_blob().ok()?;
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return None;
        }
        Some(Arc::from(bytes))
    };
    let source_event_id: Option<i64> = r.get(5)?;
    let source_ids_raw: String = r.get(19)?;
    let source_event_ids = merge_event_ids(&parse_event_ids_json(&source_ids_raw), source_event_id, &[]);
    let entities: String = r.get(17)?;
    Ok(MemoryRow {
        id: r.get(0)?,
        kind: r.get(1)?,
        content: r.get(2)?,
        created_at: r.get(3)?,
        updated_at: r.get(4)?,
        source_event_id,
        source_event_ids,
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
        entities: parse_entities_json(&entities),
        trigger_cues: r.get(18)?,
        salience_boost: r.get(20)?,
        recall_count: r.get(21)?,
        last_recalled_at: r.get(22)?,
        surprise_score: r.get(23)?,
        retention_factor: r.get(24)?,
    })
}

impl Memory {
    fn embed_queries(&self, queries: &[(&str, f64)]) -> Vec<(Vec<f32>, f64)> {
        let Some(emb) = &self.embedder else { return Vec::new() };
        let mut hits = Vec::new();
        let mut missing = Vec::new();
        let mut weights = Vec::new();
        let cache = self.query_cache.lock();
        for &(text, weight) in queries {
            if let Some((_, v)) = cache.iter().find(|(k, _)| k == text) {
                hits.push((v.clone(), weight));
            } else {
                missing.push(text.to_owned());
                weights.push(weight);
            }
        }
        drop(cache);
        if !missing.is_empty() {
            let fetched = emb.embed(&missing, true).unwrap_or_default();
            let mut cache = self.query_cache.lock();
            if self.keep_queries.load(std::sync::atomic::Ordering::Relaxed) {
                cache.extend(missing.into_iter().zip(fetched.iter().cloned()));
                let excess = cache.len().saturating_sub(256);
                cache.drain(..excess);
            }
            hits.extend(fetched.into_iter().zip(weights));
        }
        hits
    }

    /// Scans valid memories for the target entry and writes typed bidirectional links by shared entities,
    /// prospective cues, temporal proximity, or cosine similarity.
    pub fn link_memory_in_graph(&self, target_id: i64, now: f64) {
        type LinkRow = (i64, String, f64, Vec<String>, String, Option<Vec<f32>>, String, Option<Vec<f32>>);

        let spec = &MindSpec::global().recall;
        let target: Option<LinkRow> = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT id, content, created_at, entities, trigger_cues, embedding, media_type, media_embedding FROM memories WHERE id=?",
                [target_id],
                |r| {
                    let ent_raw: String = r.get(3)?;
                    let blob: Option<Vec<u8>> = r.get(5)?;
                    let mblob: Option<Vec<u8>> = r.get(7)?;
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        parse_entities_json(&ent_raw),
                        r.get(4)?,
                        blob.as_deref().and_then(blob_to_f32),
                        r.get(6)?,
                        mblob.as_deref().and_then(blob_to_f32),
                    ))
                },
            )
            .optional()
            .ok()
            .flatten()
        });
        let Some((_, _t_content, t_created, t_entities, t_cues, t_emb, t_mtype, t_memb)) = target else {
            return;
        };

        let others: Vec<LinkRow> = self.db.with_conn(|conn| {
            let sql = format!(
                "SELECT id, content, created_at, entities, trigger_cues, embedding, media_type, media_embedding \
                 FROM memories WHERE id<>? AND kind<>? AND {VALID_AT}"
            );
            let Ok(mut stmt) = conn.prepare(&sql) else {
                return Vec::new();
            };
            stmt.query_map(params![target_id, FELT, now, now], |r| {
                let ent_raw: String = r.get(3)?;
                let blob: Option<Vec<u8>> = r.get(5)?;
                let mblob: Option<Vec<u8>> = r.get(7)?;
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    parse_entities_json(&ent_raw),
                    r.get(4)?,
                    blob.as_deref().and_then(blob_to_f32),
                    r.get(6)?,
                    mblob.as_deref().and_then(blob_to_f32),
                ))
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
        });

        let t_ent_set: HashSet<String> = t_entities
            .iter()
            .map(|s| s.to_lowercase())
            .filter(|s| s.chars().count() >= 2)
            .collect();

        let mut scored_edges: Vec<(i64, f64, &'static str, f64)> = Vec::new();
        for (oid, _o_content, o_created, o_entities, o_cues, o_emb, o_mtype, o_memb) in others {
            let mut best_w = 0.0f64;
            let mut rel_type: &'static str = "related";

            // 1. Shared entity anchors (0.72 ~ 0.92) -> `about_same`.
            if !t_ent_set.is_empty() && !o_entities.is_empty() {
                let o_ent_set: HashSet<String> = o_entities
                    .iter()
                    .map(|s| s.to_lowercase())
                    .filter(|s| s.chars().count() >= 2)
                    .collect();
                let shared = t_ent_set.intersection(&o_ent_set).count();
                if shared >= 1 {
                    let w_ent = (0.72 + 0.08 * (shared.min(4) - 1) as f64).min(0.92);
                    if w_ent > best_w {
                        best_w = w_ent;
                        rel_type = "about_same";
                    }
                }
            }

            // 2. Explicit entity/cue causal link -> `causes`.
            if linked_tags(&t_entities, &o_cues) || linked_tags(&o_entities, &t_cues) {
                if 0.62 > best_w {
                    best_w = 0.62;
                    rel_type = "causes";
                }
            }

            let media_orthogonal = !t_mtype.is_empty()
                && !o_mtype.is_empty()
                && (t_mtype != o_mtype
                    || match (&t_memb, &o_memb) {
                        (Some(tm), Some(om)) if tm.len() == om.len() && !tm.is_empty() => {
                            (dot_f32(tm, om) as f64) < 0.25
                        }
                        _ => false,
                    });

            // 3. Same-window temporal proximity -> `follows` (skip orthogonal media pairs).
            let dt = (t_created - o_created).abs();
            if !media_orthogonal && dt <= spec.temporal_link_window_secs && 0.55 > best_w {
                best_w = 0.55;
                rel_type = "follows";
            }

            // 4. Cosine similarity >= spec.link_threshold (0.55) -> `related`.
            if !media_orthogonal {
                if let (Some(ref tv), Some(ref ov)) = (&t_emb, &o_emb) {
                    if tv.len() == ov.len() && !tv.is_empty() {
                        let cos = dot_f32(tv, ov) as f64;
                        if cos >= spec.link_threshold && cos.min(0.95) > best_w {
                            best_w = cos.min(0.95);
                            rel_type = "related";
                        }
                    }
                }
            }

            if best_w >= spec.link_threshold {
                scored_edges.push((oid, best_w, rel_type, dt));
            }
        }

        scored_edges.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        let top_edges: Vec<(i64, f64, &str)> = scored_edges
            .into_iter()
            .take(spec.links_at_most)
            .map(|(oid, w, rel, _)| (oid, w, rel))
            .collect();
        if let Err(err) = self.db.replace_memory_links_typed(target_id, &top_edges, now) {
            tracing::warn!("memory links update rolled back: {err}");
        }
    }

    pub fn reinforce_recalled(&self, ids: &[i64]) {
        if !self.enabled || ids.is_empty() {
            return;
        }
        let _ = self.reconsolidate_recalled(&ReconsolidationRequest {
            memory_ids: ids,
            feedback_gain: 1.0,
            now: None,
        });
    }

    /// Post-Retrieval Reconsolidation (REALM):
    /// Atomically strengthens co-retrieval edges in `memory_associations`, refreshes bounded
    /// salience boosts (with half-life decay), and updates `kv["memory_strength"]` in one transaction.
    pub fn reconsolidate_recalled(&self, req: &ReconsolidationRequest<'_>) -> ReconsolidationResult {
        if !self.enabled || req.memory_ids.is_empty() {
            return ReconsolidationResult::default();
        }
        let living = &MindSpec::global().living_memory;
        let decay_spec = &MindSpec::global().memory_decay;
        let now = req.now.filter(|v| v.is_finite()).unwrap_or_else(now_secs);
        let gain = if req.feedback_gain.is_finite() {
            req.feedback_gain.clamp(0.0, 2.0)
        } else {
            1.0
        };

        let db_stats = self
            .db
            .apply_reconsolidation_tx(&ReconsolidationDbUpdate {
                memory_ids: req.memory_ids,
                assoc_step: living.assoc_step,
                assoc_max_weight: living.assoc_max_weight,
                assoc_half_life_secs: living.assoc_half_life_secs,
                salience_step: living.salience_step,
                salience_max_boost: living.salience_max_boost,
                salience_half_life_secs: living.salience_half_life_secs,
                strength_step: decay_spec.reinforcement_step,
                strength_max: decay_spec.reinforcement_max,
                feedback_gain: gain,
                max_co_recall_ids: living.assoc_max_co_recall_ids,
                now,
            })
            .unwrap_or_default();

        ReconsolidationResult {
            memories_boosted: db_stats.memories_boosted,
            association_pairs_updated: db_stats.association_pairs_updated,
            max_salience_after: db_stats.max_salience_after,
            max_edge_weight_after: db_stats.max_edge_weight_after,
        }
    }

    /// Lossless drill-down from recalled memory IDs into the append-only `events` ledger.
    pub fn expand_memory_windows(&self, memory_ids: &[i64], radius: usize) -> Vec<VerbatimWindow> {
        if memory_ids.is_empty() {
            return Vec::new();
        }
        let mut anchor_ids = Vec::new();
        self.db.with_conn(|conn| {
            for &mid in memory_ids {
                if let Ok((src_id, src_ids_raw)) = conn.query_row(
                    "SELECT source_event_id, source_event_ids FROM memories WHERE id=?",
                    [mid],
                    |r| Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, String>(1)?)),
                ) {
                    for id in merge_event_ids(&parse_event_ids_json(&src_ids_raw), src_id, &[]) {
                        if !anchor_ids.contains(&id) {
                            anchor_ids.push(id);
                        }
                    }
                }
            }
        });
        let eff_radius = if radius == 0 {
            MindSpec::global().recall.event_drilldown_default_radius
        } else {
            radius
        };
        self.db.expand_event_window(&anchor_ids, eff_radius)
    }

    /// Entity + vector candidate lookup across the FULL valid memory store for reflection
    /// (eliminating the fixed `KNOWN = 64` visibility blind spot).
    pub fn lookup_candidates_for_reflection(
        &self,
        query_text: &str,
        entities: &[String],
        limit: usize,
        now: f64,
    ) -> Vec<(i64, String)> {
        let cap = limit.max(1);
        let Ok(rows) = self.eligible_rows(now, false) else {
            return Vec::new();
        };
        let valid: Vec<&MemoryRow> = rows
            .iter()
            .filter(|r| !matches!(r.kind.as_str(), "self" | "lived" | "felt"))
            .collect();
        if valid.is_empty() {
            return Vec::new();
        }
        let q_terms = terms(query_text);
        let ent_set: HashSet<String> = entities
            .iter()
            .map(|e| e.trim().to_lowercase())
            .filter(|e| e.chars().count() >= 2)
            .collect();
        let qvec = if !query_text.trim().is_empty() {
            self.embed_queries(&[(query_text.trim(), 1.0)])
                .into_iter()
                .next()
                .map(|(v, _)| v)
        } else {
            None
        };

        let mut scored: Vec<(f64, f64, i64, String)> = Vec::with_capacity(valid.len());
        let empty_blob: &[u8] = &[];
        let vec_scores: HashMap<usize, f64> = if let Some(ref qv) = qvec {
            let slices: Vec<&[u8]> = valid
                .iter()
                .map(|r| r.embedding_blob.as_deref().unwrap_or(empty_blob))
                .collect();
            wife_infer::embed_cpu::simd_batch_cosine_top_k_slices(qv, &slices, qv.len(), valid.len())
                .into_iter()
                .map(|(idx, s)| (idx, s as f64))
                .collect()
        } else {
            HashMap::new()
        };

        for (idx, row) in valid.iter().enumerate() {
            let mut score = 0.0f64;
            if !ent_set.is_empty() {
                let overlap = row
                    .entities
                    .iter()
                    .filter(|e| ent_set.contains(&e.to_lowercase()))
                    .count();
                if overlap > 0 {
                    score += 1.5 * overlap as f64;
                }
            }
            if !q_terms.is_empty() {
                let row_terms = terms(&row.content);
                let overlap = q_terms.intersection(&row_terms).count();
                if overlap > 0 {
                    score += (overlap as f64) / (row_terms.len().max(1) as f64).sqrt();
                }
            }
            if let Some(&cos) = vec_scores.get(&idx) {
                if cos > 0.40 {
                    score += 2.0 * cos;
                }
            }
            scored.push((score, row.updated_at, row.id, row.content.clone()));
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        let mut out: Vec<(i64, String)> = scored
            .into_iter()
            .take(cap)
            .map(|(_, _, id, c)| (id, c))
            .collect();
        out.reverse();
        out
    }

    pub fn recall(&self, req: &RecallRequest<'_>) -> Vec<Value> {
        self.recall_structured(req)
    }

    pub fn recall_text(&self, queries: &[&str], k: usize, now: Option<f64>) -> Vec<Value> {
        let mut uniq_queries: Vec<&str> = Vec::new();
        for &q in queries {
            let trimmed = q.trim();
            if !trimmed.is_empty() && !uniq_queries.contains(&trimmed) {
                uniq_queries.push(trimmed);
            }
        }
        let channels = if uniq_queries.is_empty() {
            MemoryQueryChannels::default()
        } else {
            MemoryQueryChannels {
                primary: uniq_queries[0],
                recent_context: &uniq_queries[1..],
                ambient_cues: &[],
            }
        };
        self.recall_structured(&RecallRequest {
            channels,
            k,
            own: 0,
            web: 0,
            now,
            ..Default::default()
        })
    }

    /// Hippocampal memory 2.0 structured multi-channel 3-way heterogeneous retrieval:
    /// Way 1: in-DB IDF-BM25 (entities 2.2x / trigger_cues 1.7x / content+scene 1.0x).
    /// Way 2: dense soft-semantic similarity + cross-modal media matching.
    /// Way 3: 2-hop Personalized PageRank graph diffusion over typed `memory_links` + shared-entity bipartite edges.
    /// Fusion: 3-way weighted RRF + unified emotional/temporal reconsolidation freshness + MMR + 0-recall quiet silence gate.
    pub fn recall_structured(&self, req: &RecallRequest<'_>) -> Vec<Value> {
        self.recall_candidates(req)
    }

    // Re-evaluate membership on every request. Time windows and source
    // event reliability can change without touching a memory row. A hot
    // query scans only IDs and retains the exact order used by the ranker.
    pub(super) fn eligible_rows(&self, when: f64, felt: bool) -> rusqlite::Result<Arc<Vec<MemoryRow>>> {
        let filter = format!(" FROM memories WHERE (kind<>? OR (? AND created_at<?)) AND {VALID_AT} ORDER BY id");
        let felt_after = MindSpec::global().memory_decay.felt_after_secs;
        let bind = params![FELT, felt, when - felt_after, when, when];
        let read = |conn: &rusqlite::Connection| -> rusqlite::Result<Arc<Vec<MemoryRow>>> {
            let sql = format!("SELECT id, kind, content, created_at, updated_at, source_event_id, embedding, source_channel, scene_context, media_type, media_path, media_embedding, emotion_peak, emotion_name, felt_note, valid_from, valid_until, entities, trigger_cues, source_event_ids, salience_boost, recall_count, last_recalled_at, surprise_score, retention_factor{filter}");
            let mut stmt = conn.prepare_cached(&sql)?;
            let rows = stmt.query_map(bind, decode_recall_row)?.filter_map(Result::ok).collect();
            Ok(Arc::new(rows))
        };
        self.db.with_conn(|conn| {
            if !conn.is_autocommit() { return read(conn); }
            let tx = conn.unchecked_transaction()?;
            let external: i64 = tx.query_row("PRAGMA main.data_version", [], |r| r.get(0))?;
            let local: i64 = tx.query_row("SELECT value FROM temp.recall_revision", [], |r| r.get(0))?;
            let revision = (external, local);
            let mut snapshot = self.recall_rows.lock();
            if let Some(cached) = snapshot.as_ref().filter(|s| {
                s.revision == revision && s.owner.ptr_eq(&Arc::downgrade(&self.db))
            }) {
                let matches = {
                    let mut stmt = tx.prepare_cached(&format!("SELECT id{filter}"))?;
                    let mut ids = stmt.query(bind)?;
                    let mut order = cached.rows.iter();
                    let mut matching = true;
                    while let Some(row) = ids.next()? {
                        if Some(row.get::<_, i64>(0)?) != order.next().map(|r| r.id) {
                            matching = false;
                            break;
                        }
                    }
                    matching && order.next().is_none()
                };
                if matches {
                    tx.commit()?;
                    return Ok(cached.rows.clone());
                }
            }
            let rows = read(&tx)?;
            tx.commit()?;
            *snapshot = Some(RecallRows {
                owner: Arc::downgrade(&self.db), revision, rows: rows.clone(),
            });
            Ok(rows)
        })
    }

    pub(crate) fn recall_candidates(&self, req: &RecallRequest<'_>) -> Vec<Value> {
        let spec = MindSpec::global();
        let channels = &req.channels;
        let query_vectors = req.query_vectors;
        let k = req.k;
        let own = req.own;
        let web = req.web;
        let now = req.now;
        let felt = req.felt;
        let include_self = req.include_self;

        let when = now.unwrap_or_else(now_secs);
        let primary = channels.primary.trim();
        let recent: Vec<&str> = channels
            .recent_context
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != primary)
            .collect();
        let ambient: Vec<&str> = channels
            .ambient_cues
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != primary)
            .collect();
        let sensory_vecs: Vec<Vec<f32>> = query_vectors
            .iter()
            .filter_map(|v| media_unit(v).ok())
            .collect();

        if !self.enabled
            || (primary.is_empty() && recent.is_empty() && ambient.is_empty() && sensory_vecs.is_empty())
        {
            return Vec::new();
        }

        let Ok(rows) = self.eligible_rows(when, felt) else { return Vec::new(); };
        if rows.is_empty() {
            return Vec::new();
        }

        let strength: HashMap<String, f64> = self
            .db
            .get_kv("memory_strength")
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let current_dom: Option<String> = dominant_emotion(&(self.emotion_values)())
            .filter(|(_, v)| *v >= 0.15)
            .map(|(k, _)| k);

        // Filter expired web_search, faded reflected entries, and card self_memories (unless explicitly requested).
        let mut active_rows: Vec<(&MemoryRow, f64)> = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            if !include_self && row.kind == "self" {
                continue;
            }
            if row.kind == WEB_SEARCH && (when - row.updated_at) > spec.memory_decay.web_search_days * 86400.0 {
                continue;
            }
            let age = (when - row.updated_at).max(0.0);
            let initial = 1.0 + 2.5 * row.emotion_peak;
            let reinforced = (strength.get(&row.id.to_string()).copied().unwrap_or(1.0) - 1.0).max(0.0);
            let retention = row.retention_factor.clamp(0.25, 4.0);
            let mut freshness = if row.kind == REFLECTED {
                let r = (-age / 86400.0 / ((initial + reinforced) * retention * spec.memory_decay.fade_days)).exp();
                if r < spec.memory_decay.faded_threshold {
                    continue;
                }
                r
            } else if row.kind == "self" {
                1.0
            } else {
                // Unified emotion_peak + memory_strength + surprise retention decay across user_statement, experience, lived.
                0.5 + 0.5 * 2.0f64.powf(-age / (self.half_life * (initial + reinforced) * retention))
            };
            freshness *= 1.0 + 0.15 * row.emotion_peak;
            let sal_dt = (when - row.last_recalled_at.unwrap_or(row.updated_at)).max(0.0);
            let eff_salience = row.salience_boost.clamp(0.0, spec.living_memory.salience_max_boost)
                * 2.0f64.powf(-sal_dt / spec.living_memory.salience_half_life_secs.max(60.0));
            freshness *= 1.0 + eff_salience;
            if let Some(ref dom) = current_dom {
                let row_key = FeelingId::from_card_or_ascii(&row.emotion_name)
                    .map(|id| id.as_str())
                    .unwrap_or(row.emotion_name.as_str());
                let dom_key = FeelingId::from_card_or_ascii(dom)
                    .map(|id| id.as_str())
                    .unwrap_or(dom.as_str());
                if !row_key.is_empty() && row_key.eq_ignore_ascii_case(dom_key) {
                    freshness *= 1.12;
                }
            }
            active_rows.push((row, freshness));
        }
        if active_rows.is_empty() {
            return Vec::new();
        }

        let n_docs = active_rows.len();
        let mut id_to_idx: HashMap<i64, usize> = HashMap::with_capacity(n_docs);
        for (idx, (row, _)) in active_rows.iter().enumerate() {
            id_to_idx.insert(row.id, idx);
        }

        // -- Way 1: field-weighted in-DB IDF-BM25 --
        let mut index = self.lexical.lock();
        index.sync(&active_rows, &id_to_idx);
        let docs: Vec<_> = active_rows.iter().map(|(row, _)| index.docs[&row.id].clone()).collect();
        let avgdl = (docs.iter().map(|d| d.len).sum::<f64>() / n_docs as f64).max(1.0);

        let mut query_channels: Vec<(&str, f64)> = Vec::new();
        if !primary.is_empty() {
            query_channels.push((primary, 1.0));
        }
        for &rc in recent.iter().take(12) {
            query_channels.push((rc, 0.55));
        }
        for &ac in ambient.iter().take(24) {
            query_channels.push((ac, 0.25));
        }

        let k1 = 1.2f64;
        let b_param = 0.75f64;
        let mut bm25_scores = vec![0.0f64; n_docs];

        for &(qtext, ch_weight) in &query_channels {
            let q_tokens: Vec<String> = {
                let mut seen = HashSet::new();
                bm25_tokens(qtext)
                    .into_iter()
                    .filter(|t| seen.insert(t.clone()))
                    .collect()
            };
            if q_tokens.is_empty() {
                continue;
            }
            let mut hits = Vec::new();
            let mut has_overlap = false;
            for (idx, doc) in docs.iter().enumerate() {
                let mut coverage = 0;
                let dl = doc.len;
                let wtf = &doc.tf;
                let norm_denom = k1 * (1.0 - b_param + b_param * dl / avgdl);
                let mut s = 0.0f64;
                for qt in &q_tokens {
                    if let Some(&tf) = wtf.get(qt) {
                        let doc_freq = *index.df.get(qt).unwrap_or(&1) as f64;
                        let idf = (((n_docs as f64 - doc_freq + 0.5) / (doc_freq + 0.5)) + 1.0).ln();
                        let len_bonus = match qt.chars().count() {
                            1 if n_docs > 4 && doc_freq > n_docs as f64 * 0.25 => continue,
                            1 => 0.38,
                            _ => 1.45,
                        };
                        coverage += qt.chars().count().min(2);
                        s += idf * len_bonus * (tf * (k1 + 1.0)) / (tf + norm_denom);
                    }
                }
                if s > 0. {
                    has_overlap |= coverage >= 2;
                    hits.push((idx, s, coverage));
                }
            }
            for (idx, score, coverage) in hits {
                let factor = if has_overlap && coverage == 1 { 0.12 } else { 1.0 };
                bm25_scores[idx] += ch_weight * score * factor;
            }
        }
        drop(index);

        // -- Way 2: dense soft-semantic similarity + cross-modal media matching --
        let gemma_multimodal = !sensory_vecs.is_empty()
            || self
                .embedder
                .as_ref()
                .map(|e| {
                    e.supports_multimodal()
                        || e.model_name().to_ascii_lowercase().contains("gemma")
                })
                .unwrap_or(false);

        let queries: Vec<_> = std::iter::once((primary, 1.0))
            .filter(|(s, _)| !s.is_empty())
            .chain(recent.iter().take(8).map(|&s| (s, 0.55)))
            .chain(ambient.iter().take(4).map(|&s| (s, 0.25)))
            .collect();
        let text_qvecs = self.embed_queries(&queries);

        let empty_blob: &[u8] = &[];
        let emb_slices: Vec<&[u8]> = active_rows
            .iter()
            .map(|(row, _)| row.embedding_blob.as_deref().unwrap_or(empty_blob))
            .collect();
        let mut evidence = vec![[0f64; 3]; n_docs];
        let floor = self
            .embedder
            .as_ref()
            .map_or(MindSpec::global().recall.about_him_floor, |e| e.thresholds().0)
            .clamp(0., 0.95);
        for (qv, weight) in &text_qvecs {
            let dim = qv.len();
            let ranked = wife_infer::embed_cpu::simd_batch_cosine_top_k_slices(
                qv,
                &emb_slices,
                dim,
                n_docs,
            );
            let mut sum = 0.0f64;
            let mut count = 0usize;
            for &(_, s) in &ranked {
                let sf = s as f64;
                if sf.is_finite() {
                    count += 1;
                    sum += sf;
                }
            }
            let center = if count >= 4 { (sum / count as f64).clamp(floor, 0.94) } else { floor };
            let lane = if *weight == 1. {
                0
            } else if *weight >= 0.5 {
                1
            } else {
                2
            };
            for &(idx, s) in &ranked {
                let sf = s as f64;
                if !sf.is_finite() {
                    continue;
                }
                let lift = ((sf - center) / (1. - center)).clamp(0., 1.);
                evidence[idx][lane] = evidence[idx][lane].max(weight.sqrt() * lift * sf.max(0.));
            }
        }

        let mut dense_scores = vec![0f64; n_docs];
        let mut sensory_only_flags = vec![false; n_docs];
        for (idx, (row, _)) in active_rows.iter().enumerate() {
            let [primary_e, recent_e, ambient_e] = evidence[idx];
            let mut best_sem = 1. - (1. - primary_e) * (1. - recent_e) * (1. - ambient_e);

            if gemma_multimodal {
                if let (Some(ref mb), Some(bar)) =
                    (&row.media_embedding_blob, text_to_media_bar(&row.media_type))
                {
                    for (qv, cw) in &text_qvecs {
                        best_sem = best_sem.max(cw * media_blob_cosine_score(qv, mb, bar));
                    }
                }
            }

            let is_sensory_only = best_sem == 0.0 && bm25_scores[idx] == 0.0;
            if !sensory_vecs.is_empty() {
                let mut sensory_rel = 0.0f64;
                for svec in &sensory_vecs {
                    if gemma_multimodal {
                        if let Some(ref rb) = row.embedding_blob {
                            sensory_rel = sensory_rel.max(media_blob_cosine_score(
                                svec,
                                rb,
                                MindSpec::global().recall.cross_modal_media_to_text,
                            ));
                        }
                    }
                    if let (Some(ref mb), Some(bar)) =
                        (&row.media_embedding_blob, media_to_media_bar(&row.media_type))
                    {
                        sensory_rel = sensory_rel.max(media_blob_cosine_score(svec, mb, bar));
                    }
                }
                if sensory_rel > 0.0 {
                    best_sem = 1. - (1. - best_sem) * (1. - sensory_rel.clamp(0., 1.));
                    sensory_only_flags[idx] = is_sensory_only;
                }
            }

            dense_scores[idx] = best_sem;
        }

        // -- Quiet noise gate: allow 0-recall silence on casual short chitchat --
        let max_bm25 = bm25_scores.iter().copied().fold(0.0f64, f64::max);
        let max_dense = dense_scores.iter().copied().fold(0.0f64, f64::max);
        if sensory_vecs.is_empty()
            && max_bm25 < spec.recall.silence_bm25_floor
            && max_dense < spec.recall.silence_dense_floor
        {
            return Vec::new();
        }

        // -- Way 3: hippocampal 2-hop Personalized PageRank over typed memory_links + shared entities --
        let edge_floor = spec.recall.link_threshold;
        let mut seed_candidates: Vec<(usize, f64)> = Vec::new();
        for idx in 0..n_docs {
            let b_norm = if max_bm25 > 1e-9 {
                bm25_scores[idx] / max_bm25
            } else {
                0.0
            };
            let d_norm = if max_dense > 1e-9 {
                dense_scores[idx] / max_dense
            } else {
                0.0
            };
            let seed_act = 0.55 * b_norm + 0.55 * d_norm;
            if seed_act > 0.12 {
                seed_candidates.push((idx, seed_act));
            }
        }
        let order = |a: &(usize, f64), b: &(usize, f64)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if seed_candidates.len() > 48 {
            seed_candidates.select_nth_unstable_by(48, order);
            seed_candidates.truncate(48);
        }
        seed_candidates.sort_unstable_by(order);

        let mut ppr_scores = vec![0.0f64; n_docs];
        let mut strong_graph_reached = vec![false; n_docs];
        let mut assoc_hop_boost = vec![0.0f64; n_docs];

        if !seed_candidates.is_empty() {
            let seed_sum: f64 = seed_candidates.iter().map(|(_, s)| *s).sum();
            let mut restart = vec![0.0f64; n_docs];
            let mut seed_ids: Vec<i64> = Vec::with_capacity(seed_candidates.len());
            let mut seed_act_by_idx: HashMap<usize, f64> = HashMap::with_capacity(seed_candidates.len());
            for &(idx, s) in &seed_candidates {
                restart[idx] = s / seed_sum.max(1e-9);
                seed_ids.push(active_rows[idx].0.id);
                seed_act_by_idx.insert(idx, s);
                strong_graph_reached[idx] = true;
            }

            // Aligned typed-edge admission: semantic edges (`about_same`, `causes`, `related`,
            // `supersedes`) >= `edge_floor` (0.55) enter `strong_graph_reached` with full weight;
            // pure temporal `follows` edges keep full PPR weight without pulling unrelated nodes
            // past `strong_graph_reached`.
            let mut adj: Vec<HashMap<usize, (f64, bool)>> = vec![HashMap::new(); n_docs];
            let merge_edge = |adj: &mut Vec<HashMap<usize, (f64, bool)>>,
                              u: usize,
                              v: usize,
                              w: f64,
                              sem: bool| {
                let e1 = adj[u].entry(v).or_insert((0.0, false));
                if w > e1.0 {
                    e1.0 = w;
                }
                e1.1 |= sem;
                let e2 = adj[v].entry(u).or_insert((0.0, false));
                if w > e2.0 {
                    e2.0 = w;
                }
                e2.1 |= sem;
            };
            let hop1_edges = self.db.memory_links_typed_for_seeds(&seed_ids);
            let mut hop1_neighbor_ids: Vec<i64> = Vec::new();
            for (s_id, d_id, w, rel_type) in &hop1_edges {
                if let (Some(&si), Some(&di)) = (id_to_idx.get(s_id), id_to_idx.get(d_id)) {
                    if si != di {
                        let w = *w;
                        let eff_w = if w >= edge_floor { w } else { 0.08 };
                        let sem_strong = w >= edge_floor && rel_type != "follows";
                        merge_edge(&mut adj, si, di, eff_w, sem_strong);
                        if sem_strong {
                            if !seed_ids.contains(d_id) && !hop1_neighbor_ids.contains(d_id) {
                                hop1_neighbor_ids.push(*d_id);
                            }
                            if !seed_ids.contains(s_id) && !hop1_neighbor_ids.contains(s_id) {
                                hop1_neighbor_ids.push(*s_id);
                            }
                        }
                    }
                }
            }
            // REALM strictly 1-hop co-retrieval associative spread from `memory_associations`.
            // Kept separate from the 2-hop PPR adjacency graph so weak co-recalls never inflate
            // to `edge_floor` or cascade across 2 hops into unrelated noise loops.
            let assoc_edges = self.db.memory_associations_for_seeds(&seed_ids);
            let living = &spec.living_memory;
            let assoc_hl = living.assoc_half_life_secs.max(60.0);
            for edge in &assoc_edges {
                if let (Some(&si), Some(&di)) = (id_to_idx.get(&edge.src_id), id_to_idx.get(&edge.dst_id)) {
                    if si != di {
                        let dt = (when - edge.updated_at).max(0.0);
                        let eff_w = edge.weight.clamp(0.0, living.assoc_max_weight)
                            * 2.0f64.powf(-dt / assoc_hl);
                        if eff_w >= living.assoc_ppr_floor {
                            let seed_strength = seed_act_by_idx.get(&si).copied().unwrap_or(0.0);
                            if seed_strength > 0.0 {
                                assoc_hop_boost[di] = (assoc_hop_boost[di] + seed_strength * eff_w)
                                    .min(living.assoc_hop_boost_max);
                            }
                        }
                    }
                }
            }
            if !hop1_neighbor_ids.is_empty() {
                let hop2_edges = self.db.memory_links_typed_for_seeds(&hop1_neighbor_ids);
                for (s_id, d_id, w, rel_type) in &hop2_edges {
                    if let (Some(&si), Some(&di)) = (id_to_idx.get(s_id), id_to_idx.get(d_id)) {
                        if si != di {
                            let w = *w;
                            let eff_w = if w >= edge_floor { w } else { 0.08 };
                            let sem_strong = w >= edge_floor && rel_type != "follows";
                            merge_edge(&mut adj, si, di, eff_w, sem_strong);
                        }
                    }
                }
            }

            let mut entity_postings: HashMap<String, Vec<usize>> = HashMap::new();
            for (idx, (row, _)) in active_rows.iter().enumerate() {
                for ent in &row.entities {
                    let key = ent.to_lowercase();
                    if key.chars().count() >= 2 {
                        entity_postings.entry(key).or_default().push(idx);
                    }
                }
            }
            for posting in entity_postings.values() {
                if posting.len() < 2 || posting.len() > 96 {
                    continue;
                }
                let idf = ((n_docs + 1) as f64 / posting.len() as f64).ln();
                let weight = 0.72 * (idf / 2.0).min(1.0);
                for i in 0..posting.len() {
                    for j in (i + 1)..posting.len() {
                        merge_edge(&mut adj, posting[i], posting[j], weight, weight >= edge_floor);
                    }
                }
            }

            // Mark nodes reachable in 2 hops through semantic edges >= edge_floor (0.55).
            let mut hop1_strong = Vec::new();
            for &(si, _) in &seed_candidates {
                for (&nb, &(w, sem)) in &adj[si] {
                    if sem && w >= edge_floor {
                        strong_graph_reached[nb] = true;
                        hop1_strong.push(nb);
                    }
                }
            }
            for u in hop1_strong {
                for (&nb, &(w, sem)) in &adj[u] {
                    if sem && w >= edge_floor {
                        strong_graph_reached[nb] = true;
                    }
                }
            }

            let alpha = spec.recall.ppr_alpha;
            let mut p = restart.clone();
            for _step in 0..2 {
                let mut next_p: Vec<f64> = restart.iter().map(|&r| (1.0 - alpha) * r).collect();
                for u in 0..n_docs {
                    if p[u] <= 1e-9 || adj[u].is_empty() {
                        continue;
                    }
                    let deg_sum: f64 = adj[u].values().map(|&(w, _)| w).sum();
                    if deg_sum <= 1e-9 {
                        continue;
                    }
                    let mass = alpha * p[u];
                    for (&v, &(w, _)) in &adj[u] {
                        next_p[v] += mass * (w / deg_sum);
                    }
                }
                p = next_p;
            }
            ppr_scores = p;
        }

        // -- 3-way weighted RRF (Reciprocal Rank Fusion) + freshness --
        let bm25_floor = 0.35f64.max(max_bm25 * 0.22);
        let mut r1_list: Vec<(usize, f64)> = bm25_scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > bm25_floor)
            .map(|(i, &s)| (i, s))
            .collect();
        r1_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let min_dense = (max_dense * 0.20).min(0.08);
        let mut r2_list: Vec<(usize, f64)> = dense_scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > min_dense)
            .map(|(i, &s)| (i, s))
            .collect();
        r2_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut r3_list: Vec<(usize, f64)> = ppr_scores
            .iter()
            .enumerate()
            .filter(|&(i, &s)| s >= 0.015 && strong_graph_reached[i])
            .map(|(i, &s)| (i, s))
            .collect();
        r3_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut ranks = vec![[None; 3]; n_docs];
        for (channel, list) in [&r1_list, &r2_list, &r3_list].into_iter().enumerate() {
            for (pos, &(idx, _)) in list.iter().enumerate() {
                ranks[idx][channel] = Some(pos + 1);
            }
        }

        let k_rrf = spec.recall.rrf_k;
        struct ScoredCand<'a> {
            idx: usize,
            score: f64,
            row: &'a MemoryRow,
            sensory_only: bool,
            ppr_only: bool,
            compared: usize,
            max_sim: f64,
        }

        let assoc_cap = spec.living_memory.assoc_hop_boost_max.max(1e-6);
        let assoc_admit_floor = spec.living_memory.assoc_ppr_floor * 0.5;
        let mut cands: Vec<ScoredCand<'_>> = Vec::new();
        for (idx, [in1, in2, in3]) in ranks.into_iter().enumerate() {
            let assoc_only = in1.is_none() && in2.is_none() && in3.is_none();
            if assoc_only && assoc_hop_boost[idx] < assoc_admit_floor {
                continue;
            }
            let mut rrf = 0.0f64;
            if let Some(r) = in1 {
                rrf += 1.0 / (k_rrf + r as f64);
            }
            if let Some(r) = in2 {
                rrf += 1.1 / (k_rrf + r as f64);
            }
            if let Some(r) = in3 {
                rrf += 1.05 / (k_rrf + r as f64);
            }
            let raw_bonus = 0.012
                * ((if max_bm25 > 1e-9 { bm25_scores[idx] / max_bm25 } else { 0.0 })
                    + (if max_dense > 1e-9 { dense_scores[idx] / max_dense } else { 0.0 })
                    + ppr_scores[idx].min(1.0));
            let assoc_norm = (assoc_hop_boost[idx] / assoc_cap).clamp(0.0, 1.0);
            let assoc_bonus = if assoc_only {
                0.035 * assoc_norm
            } else {
                0.025 * assoc_norm
            };
            let (row, freshness) = active_rows[idx];
            let final_score = (rrf + raw_bonus + assoc_bonus) * freshness;
            cands.push(ScoredCand {
                idx,
                score: final_score,
                row,
                sensory_only: sensory_only_flags[idx] || (query_channels.is_empty() && !sensory_vecs.is_empty()),
                compared: 0,
                max_sim: 0.0,
                ppr_only: in1.is_none() && in2.is_none() && in3.is_some(),
            });
        }

        let doc_terms = |i: usize| docs[i].terms.get_or_init(|| terms(&docs[i].content));
        let jaccard = |a: usize, b: usize| -> f64 {
            let (sa, sb) = (doc_terms(a), doc_terms(b));
            if sa.is_empty() || sb.is_empty() {
                return 0.0;
            }
            let inter = sa.intersection(sb).count() as f64;
            let union = (sa.len() + sb.len()) as f64 - inter;
            if union <= 0.0 {
                0.0
            } else {
                inter / union
            }
        };

        let mut pool_b0: Vec<ScoredCand<'_>> = Vec::new();
        let mut pool_b1: Vec<ScoredCand<'_>> = Vec::new();
        let mut pool_b2: Vec<ScoredCand<'_>> = Vec::new();
        for c in cands {
            if is_own_kind(&c.row.kind) {
                pool_b1.push(c);
            } else if c.row.kind == WEB_SEARCH {
                pool_b2.push(c);
            } else {
                pool_b0.push(c);
            }
        }

        let mut sensory_left = spec.recall.sensory_at_most;
        let mut select_bucket = |mut pool: Vec<ScoredCand<'_>>, cap: usize| -> Vec<(f64, usize)> {
            let upper = |c: &ScoredCand<'_>| c.score * if c.ppr_only { 1.08 } else { 1.0 };
            pool.sort_by(|a, b| upper(b).total_cmp(&upper(a)));
            let mut chosen: Vec<(usize, f64)> = Vec::new();
            while chosen.len() < cap && !pool.is_empty() {
                let mut best_pos: Option<usize> = None;
                let mut best_adj = f64::NEG_INFINITY;
                let mut best_id = i64::MAX;
                for (pos, cand) in pool.iter_mut().enumerate() {
                    if upper(cand) < best_adj - 1e-12 {
                        break;
                    }
                    if cand.sensory_only && sensory_left == 0 {
                        continue;
                    }
                    for &(idx, _) in &chosen[cand.compared..] {
                        cand.max_sim = cand.max_sim.max(jaccard(cand.idx, idx));
                    }
                    cand.compared = chosen.len();
                    let max_sim = cand.max_sim;
                    let mut adj_score = cand.score;
                    if max_sim > 0.65 {
                        adj_score *= 1.0 - 0.35 * ((max_sim - 0.65) / 0.35).clamp(0.0, 1.0);
                    } else if cand.ppr_only && max_sim < 0.25 {
                        adj_score *= 1.08;
                    }
                    if adj_score > best_adj
                        || ((adj_score - best_adj).abs() < 1e-12 && cand.row.id < best_id)
                    {
                        best_id = cand.row.id;
                        best_adj = adj_score;
                        best_pos = Some(pos);
                    }
                }
                let Some(pos) = best_pos else {
                    break;
                };
                let picked = pool.remove(pos);
                if picked.sensory_only {
                    sensory_left = sensory_left.saturating_sub(1);
                }
                chosen.push((picked.idx, best_adj));
            }
            chosen.into_iter().map(|(idx, s)| (s, idx)).collect()
        };

        let b0 = select_bucket(pool_b0, k);
        let b1 = select_bucket(pool_b1, own);
        let b2 = select_bucket(pool_b2, web);
        let picked: Vec<(f64, &MemoryRow)> = b0
            .into_iter()
            .chain(b1)
            .chain(b2)
            .map(|(s, idx)| (s, active_rows[idx].0))
            .collect();

        picked
            .into_iter()
            .map(|(s, r)| {
                let mut m = serde_json::Map::new();
                m.insert("id".into(), json!(r.id));
                m.insert("content".into(), json!(r.content));
                m.insert("kind".into(), json!(r.kind));
                m.insert("created_at".into(), json!(r.created_at));
                m.insert("source_channel".into(), json!(r.source_channel));
                m.insert("scene_context".into(), json!(r.scene_context));
                m.insert("emotion_peak".into(), json!(r.emotion_peak));
                m.insert("emotion_name".into(), json!(r.emotion_name));
                m.insert("felt_note".into(), json!(r.felt_note));
                if !r.source_event_ids.is_empty() {
                    m.insert("source_event_ids".into(), json!(r.source_event_ids));
                }
                if !r.media_type.is_empty() {
                    m.insert("media_type".into(), json!(r.media_type));
                    m.insert("media_path".into(), json!(r.media_path));
                }
                m.insert("score".into(), json!((s * 1000.0).round() / 1000.0));
                Value::Object(m)
            })
            .collect()
    }
}
