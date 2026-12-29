//! Bi-temporal hippocampal memory store (`Memory`).
//!
//! Cohesive domain layout:
//! - `types`: DTOs, request/result structs, constants, embedding/token helpers, `EmbedClient`
//! - `hot_index`: `CompiledHotIndex` & deterministic read-only speculative hot recall
//! - `recall_graph`: HippoRAG / REALM graph recall, BM25 + dense + 2-hop PPR, reconsolidation
//! - `store_ops`: CRUD operations, atomic delete, media quota/normalization, surprise-momentum & bi-temporal versioning

mod hot_index;
mod recall_graph;
mod store_ops;
mod types;

#[cfg(test)]
mod tests;

pub use store_ops::sha256_hex;
pub use types::{
    dot_f32, feeling_excerpt, gemma_thresholds, is_own_kind, media_unit, terms, EmbedClient,
    HippocampalHints, HotAnchorEntry, HotAnchorNeighbor, HotAttitudeEntry, HotEpisodeEntry,
    HotIndexSnapshot, HotProfileEntry, HotThreadEntry, MemoryExtra, MemoryQueryChannels,
    MemoryRow, RecallRequest, ReconsolidationRequest, ReconsolidationResult, RememberMediaInput,
    RememberRequest, SpeculativeHotRecallRequest, SpeculativeHotRecallResult, SupersedeRequest,
    SurpriseEncodingAction, SurpriseRememberOutcome, FELT, GEMMA_CLASSIFY, GEMMA_DOC,
    GEMMA_QUERY, GEMMA_SIM, MAX_AUDIO_BYTES, MAX_AUDIO_SECONDS, MAX_IMAGE_BYTES, MEDIA_DIM,
    MEDIA_QUOTA_BYTES, MEDIA_QUOTA_FILES, REFLECTED, VALID_AT, WEB_SEARCH,
};

use std::collections::HashMap;
use std::sync::Arc;

use crate::storage::db::Database;
use hot_index::CompiledHotIndex;
use recall_graph::{LexicalIndex, RecallRows};

pub struct Memory {
    recall_rows: parking_lot::Mutex<Option<RecallRows>>,
    pub db: Arc<Database>,
    pub enabled: bool,
    pub half_life: f64,
    pub embedder: Option<Arc<dyn EmbedClient>>,
    pub emotion_values: Arc<dyn Fn() -> HashMap<String, f64> + Send + Sync>,
    keep_queries: std::sync::atomic::AtomicBool,
    pub media_quota_bytes: u64,
    pub media_quota_files: usize,
    lexical: parking_lot::Mutex<LexicalIndex>,
    query_cache: parking_lot::Mutex<Vec<(String, Vec<f32>)>>,
    hot_index: parking_lot::RwLock<Option<Arc<CompiledHotIndex>>>,
}

impl Memory {
    pub fn new(db: Arc<Database>, embedder: Option<Arc<dyn EmbedClient>>, enabled: bool) -> Self {
        Self {
            db,
            enabled,
            half_life: 30.0 * 86400.0,
            embedder,
            emotion_values: Arc::new(HashMap::new),
            keep_queries: true.into(),
            media_quota_bytes: MEDIA_QUOTA_BYTES,
            media_quota_files: MEDIA_QUOTA_FILES,
            lexical: Default::default(),
            recall_rows: Default::default(),
            query_cache: parking_lot::Mutex::new(Vec::new()),
            hot_index: parking_lot::RwLock::new(None),
        }
    }

    pub fn clone_for_db(&self, db: Arc<Database>) -> Self {
        let cached = self.query_cache.lock().clone();
        Self {
            db,
            enabled: self.enabled,
            half_life: self.half_life,
            embedder: self.embedder.clone(),
            emotion_values: self.emotion_values.clone(),
            keep_queries: self.keep_queries.load(std::sync::atomic::Ordering::Relaxed).into(),
            media_quota_bytes: self.media_quota_bytes,
            media_quota_files: self.media_quota_files,
            lexical: Default::default(),
            recall_rows: Default::default(),
            query_cache: parking_lot::Mutex::new(cached),
            hot_index: parking_lot::RwLock::new(None),
        }
    }

    pub fn set_query_cache(&self, enabled: bool) {
        self.keep_queries.store(enabled, std::sync::atomic::Ordering::Relaxed);
        if !enabled {
            self.query_cache.lock().clear();
        }
    }
}
