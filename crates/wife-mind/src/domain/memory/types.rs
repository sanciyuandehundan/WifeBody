use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::core_types::emotion_constants::canonical_emotion_name;
use crate::core_types::sanitize::sanitize_untrusted_external_text;
use crate::core_types::spec::MindSpec;
use crate::domain::lived_attitudes::SurpriseUpdate;

pub fn gemma_thresholds() -> (f64, f64, f64) {
    let r = &MindSpec::global().recall;
    (
        r.gemma_threshold_low,
        r.gemma_threshold_mid,
        r.gemma_threshold_high,
    )
}

pub const GEMMA_QUERY: &str = "task: search result | query: ";
pub const GEMMA_DOC: &str = "title: none | text: ";
pub const GEMMA_SIM: &str = "task: semantic similarity | query: ";
pub const GEMMA_CLASSIFY: &str = "task: classification | query: ";

pub const MEDIA_DIM: usize = 768;
pub const MEDIA_QUOTA_BYTES: u64 = 200 * 1024 * 1024;
pub const MEDIA_QUOTA_FILES: usize = 500;
pub const MAX_IMAGE_BYTES: usize = 12 * 1024 * 1024;
pub const MAX_AUDIO_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_AUDIO_SECONDS: u64 = 15;

pub const WEB_SEARCH: &str = "web_search";
pub const FELT: &str = "felt";
pub const REFLECTED: &str = "reflected";
/// Excludes expired memories and those derived from unreliable (unsure/misheard/disputed) source events.
pub const VALID_AT: &str = "(valid_from IS NULL OR valid_from<=?) AND (valid_until IS NULL OR valid_until>?)
    AND (source_event_id IS NULL OR NOT EXISTS (
        SELECT 1 FROM events e WHERE e.id=memories.source_event_id AND e.kind IN ('user','self')
          AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0
            OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0
            OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)))";

pub fn is_own_kind(kind: &str) -> bool {
    matches!(kind, "self" | "lived" | "felt")
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
    )
}

/// Pure Unicode statistical tokenizer (zero regexes, zero manual dictionaries).
pub(super) fn bm25_tokens(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut tokens = Vec::new();
    let mut cjk_run: Vec<char> = Vec::new();
    let mut word_run = String::new();

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        for width in 1..=3 {
            out.extend(run.windows(width).map(|w| w.iter().collect::<String>()));
        }
        run.clear();
    };
    let flush_word = |run: &mut String, out: &mut Vec<String>| {
        if run.chars().count() >= 2 {
            out.push(std::mem::take(run));
        } else {
            run.clear();
        }
    };

    for ch in lower.chars() {
        if is_cjk_char(ch) {
            flush_word(&mut word_run, &mut tokens);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() {
            flush_cjk(&mut cjk_run, &mut tokens);
            word_run.push(ch);
        } else {
            flush_cjk(&mut cjk_run, &mut tokens);
            flush_word(&mut word_run, &mut tokens);
        }
    }
    flush_cjk(&mut cjk_run, &mut tokens);
    flush_word(&mut word_run, &mut tokens);
    tokens
}

pub fn terms(text: &str) -> HashSet<String> {
    bm25_tokens(text).into_iter().collect()
}

/// Validates and normalizes a 768-dim multimodal media embedding.
pub fn media_unit(vec: &[f32]) -> Result<Vec<f32>> {
    let his = wife_i18n::his();
    let dim_s = MEDIA_DIM.to_string();
    if vec.len() != MEDIA_DIM {
        let actual_s = vec.len().to_string();
        bail!("{}", his.fmt_error_mind_media_vec_dim(&actual_s, &dim_s));
    }
    let norm = vec
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        bail!("{}", his.fmt_error_mind_media_vec_nonfinite(&dim_s));
    }
    Ok(vec.iter().map(|&x| ((x as f64) / norm) as f32).collect())
}

pub(super) fn f32_to_blob(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &f in vec {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

pub(super) fn blob_to_f32(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.len() % 4 != 0 || blob.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(blob.len() / 4);
    for ch in blob.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Some(out)
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() == b.len() {
        wife_infer::cpu_simd::dot_f32_simd(a, b)
    } else {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

pub(super) fn normalize_unit_vec(vec: &[f32]) -> Option<Vec<f32>> {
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

// -- Hippocampal memory 2.0: pure-Rust entity/trigger-cue graph + BM25 + 2-hop PPR + 3-way RRF --

#[derive(Debug, Clone, Default)]
pub struct HippocampalHints<'a> {
    pub entities: &'a [String],
    pub trigger_cues: &'a str,
}

#[derive(Debug, Clone, Default)]
pub struct MemoryQueryChannels<'a> {
    pub primary: &'a str,
    pub recent_context: &'a [&'a str],
    pub ambient_cues: &'a [&'a str],
}

/// Explicit links come from reflection or scene inputs. Never infer experiences, causes, medications, or prospective cues from raw memory text.
impl HippocampalHints<'_> {
    pub fn fields(&self) -> (Vec<String>, String) {
        merge_entities_and_cues(vec![], String::new(), self)
    }
}

pub(super) fn merge_entities_and_cues(
    existing_entities: Vec<String>,
    existing_cues: String,
    hints: &HippocampalHints<'_>,
) -> (Vec<String>, String) {
    let mut entities = Vec::new();
    let mut ent_seen = HashSet::new();
    for raw in hints.entities.iter().chain(existing_entities.iter()) {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        let low = s.to_lowercase();
        if ent_seen.insert(low) && entities.len() < 48 {
            entities.push(s.to_string());
        }
    }

    let mut cues = Vec::new();
    let mut cue_seen = HashSet::new();
    for raw in [hints.trigger_cues, existing_cues.as_str()] {
        for tok in raw.split(|c: char| {
            c.is_whitespace()
            || wife_core::text::is_memory_punct_sep(c)
            || matches!(c, ',' | ';' | '/')
        }) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let low = t.to_lowercase();
            if cue_seen.insert(low) {
                cues.push(t.to_string());
            }
        }
    }
    let cues_joined: String = cues.join(" ").chars().take(800).collect();
    (entities, cues_joined)
}

pub(super) fn parse_entities_json(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw)
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[derive(Debug, Clone)]
pub struct MemoryRow {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub created_at: f64,
    pub updated_at: f64,
    pub source_event_id: Option<i64>,
    pub source_event_ids: Vec<i64>,
    /// Raw little-endian f32 SQLite BLOB for zero-copy AVX2 SIMD batch cosine search.
    pub embedding_blob: Option<Arc<[u8]>>,
    pub source_channel: String,
    pub scene_context: String,
    pub media_type: String,
    pub media_path: String,
    /// Raw little-endian f32 SQLite BLOB for cross-modal media recall.
    pub media_embedding_blob: Option<Arc<[u8]>>,
    pub emotion_peak: f64,
    pub emotion_name: String,
    pub felt_note: String,
    pub valid_from: Option<f64>,
    pub valid_until: Option<f64>,
    pub entities: Vec<String>,
    pub trigger_cues: String,
    pub salience_boost: f64,
    pub recall_count: i64,
    pub last_recalled_at: Option<f64>,
    pub surprise_score: f64,
    pub retention_factor: f64,
}

#[derive(Debug, Clone)]
pub struct ReconsolidationRequest<'a> {
    pub memory_ids: &'a [i64],
    pub feedback_gain: f64,
    pub now: Option<f64>,
}

impl<'a> Default for ReconsolidationRequest<'a> {
    fn default() -> Self {
        Self {
            memory_ids: &[],
            feedback_gain: 1.0,
            now: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReconsolidationResult {
    pub memories_boosted: usize,
    pub association_pairs_updated: usize,
    pub max_salience_after: f64,
    pub max_edge_weight_after: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurpriseEncodingAction {
    EncodedProtected { memory_id: i64 },
    EncodedNormal { memory_id: i64 },
    HabituatedMerged { existing_id: i64 },
    Skipped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurpriseRememberOutcome {
    pub action: SurpriseEncodingAction,
    pub surprise: SurpriseUpdate,
    pub salience_boost: f64,
    pub retention_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotThreadEntry {
    pub id: i64,
    pub subject: String,
    pub summary: String,
    pub owner: String,
    pub wake: String,
    pub weight: f64,
    pub due_at: Option<f64>,
    pub follow_up_at: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotEpisodeEntry {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub scene_context: String,
    pub emotion_name: String,
    pub emotion_peak: f64,
    pub felt_note: String,
    pub salience_score: f64,
    pub surprise_score: f64,
    pub updated_at: f64,
    pub entities: Vec<String>,
    pub trigger_cues: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotAnchorNeighbor {
    pub memory_id: i64,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotAnchorEntry {
    pub memory_id: i64,
    pub content: String,
    pub emotion_name: String,
    pub emotion_peak: f64,
    pub anchor_score: f64,
    pub neighbors: Vec<HotAnchorNeighbor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotAttitudeEntry {
    pub id: i64,
    pub target: String,
    pub scope: String,
    pub arousal_intensity: f64,
    pub valence_bias: f64,
    pub dominant_emotion: String,
    pub attitude_summary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotProfileEntry {
    pub id: i64,
    pub facet: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotIndexSnapshot {
    pub character_epoch: u64,
    pub built_at: f64,
    pub active_threads: Vec<HotThreadEntry>,
    pub salient_episodes: Vec<HotEpisodeEntry>,
    pub emotional_anchors: Vec<HotAnchorEntry>,
    pub core_attitudes: Vec<HotAttitudeEntry>,
    pub core_profiles: Vec<HotProfileEntry>,
}

#[derive(Debug, Clone)]
pub struct SpeculativeHotRecallRequest<'a> {
    pub character_epoch: u64,
    pub query_text: &'a str,
    pub query_vector: Option<&'a [f32]>,
    pub max_episodes: usize,
    pub max_threads: usize,
    pub max_anchors: usize,
    pub max_attitudes: usize,
    pub max_profiles: usize,
}

impl<'a> Default for SpeculativeHotRecallRequest<'a> {
    fn default() -> Self {
        let cap = MindSpec::global().living_memory.hot_index_default_limit;
        Self {
            character_epoch: 0,
            query_text: "",
            query_vector: None,
            max_episodes: cap,
            max_threads: 4,
            max_anchors: 4,
            max_attitudes: 4,
            max_profiles: cap,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeHotRecallResult {
    pub character_epoch: u64,
    pub epoch_matched: bool,
    pub cache_hit: bool,
    pub built_at: f64,
    pub episodes: Vec<HotEpisodeEntry>,
    pub threads: Vec<HotThreadEntry>,
    pub anchors: Vec<HotAnchorEntry>,
    pub attitudes: Vec<HotAttitudeEntry>,
    pub profiles: Vec<HotProfileEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct RememberMediaInput<'a> {
    pub kind: &'a str,
    pub bytes: &'a [u8],
    pub ext: &'a str,
    pub vector: Option<&'a [f32]>,
}

#[derive(Debug, Clone)]
pub struct RememberRequest<'a> {
    pub content: &'a str,
    pub kind: &'a str,
    pub source_event_id: Option<i64>,
    pub source_event_ids: &'a [i64],
    pub at: Option<f64>,
    pub emotion_peak: Option<f64>,
    pub extra: MemoryExtra<'a>,
    pub hints: HippocampalHints<'a>,
    pub media: Option<RememberMediaInput<'a>>,
}

impl<'a> Default for RememberRequest<'a> {
    fn default() -> Self {
        Self {
            content: "",
            kind: "user_statement",
            source_event_id: None,
            source_event_ids: &[],
            at: None,
            emotion_peak: None,
            extra: MemoryExtra::default(),
            hints: HippocampalHints::default(),
            media: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SupersedeRequest<'a> {
    pub old_id: i64,
    pub new_content: &'a str,
    pub source_event_id: Option<i64>,
    pub source_event_ids: &'a [i64],
    pub hints: HippocampalHints<'a>,
    pub now: Option<f64>,
    pub user_only: bool,
}

#[derive(Debug, Clone)]
pub struct RecallRequest<'a> {
    pub channels: MemoryQueryChannels<'a>,
    pub query_vectors: &'a [Vec<f32>],
    pub k: usize,
    pub own: usize,
    pub web: usize,
    pub now: Option<f64>,
    pub felt: bool,
    pub include_self: bool,
}

impl<'a> Default for RecallRequest<'a> {
    fn default() -> Self {
        let spec = &MindSpec::global().recall;
        Self {
            channels: MemoryQueryChannels::default(),
            query_vectors: &[],
            k: spec.max_recall_items,
            own: spec.max_lived_recall,
            web: spec.max_web_recall,
            now: None,
            felt: false,
            include_self: false,
        }
    }
}

pub(super) fn parse_event_ids_json(raw: &str) -> Vec<i64> {
    serde_json::from_str::<Vec<i64>>(raw)
        .unwrap_or_default()
        .into_iter()
        .filter(|&id| id > 0)
        .collect()
}

pub(super) fn merge_event_ids(existing: &[i64], primary: Option<i64>, extra: &[i64]) -> Vec<i64> {
    let mut out = Vec::new();
    for &id in existing
        .iter()
        .chain(primary.iter())
        .chain(extra.iter())
    {
        if id > 0 && !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

impl MemoryRow {
    /// Decode `embedding_blob` into an `f32` vector on demand (test / inspection helper).
    pub fn embedding_vec(&self) -> Option<Vec<f32>> {
        self.embedding_blob.as_deref().and_then(blob_to_f32)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MemoryExtra<'a> {
    pub scene_context: &'a str,
    pub emotion_name: &'a str,
    pub felt_note: &'a str,
}

/// Preserves full personal feeling note without arbitrary 95-char truncation drops.
pub fn feeling_excerpt(text: &str) -> String {
    sanitize_untrusted_external_text(text)
}

pub(super) fn dominant_emotion(vals: &HashMap<String, f64>) -> Option<(String, f64)> {
    vals.iter()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(b.0)))
        .map(|(k, &v)| (k.clone(), v))
}

/// Canonical ASCII FeelingId stored in DB so Proust mood-congruent recall matches across locales.
pub(super) fn format_emotion_label(name: &str, val: f64) -> String {
    if name.is_empty() || val < 0.35 {
        return String::new();
    }
    canonical_emotion_name(name)
}

pub trait EmbedClient: Send + Sync {
    fn model_name(&self) -> &str;
    fn thresholds(&self) -> (f64, f64, f64);
    fn embed(&self, texts: &[String], is_query: bool) -> anyhow::Result<Vec<Vec<f32>>>;

    fn supports_multimodal(&self) -> bool {
        false
    }

    fn supports_audio_embedding(&self) -> bool {
        false
    }

    fn embed_image(&self, _image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!(
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindEmbedNoImage)
        )
    }

    fn embed_audio(&self, _audio_bytes: &[u8], _fmt: &str) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!(
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindEmbedNoAudio)
        )
    }
}
