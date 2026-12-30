use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use wife_infer::embed_cpu::{
    simd_batch_cosine_top_k, simd_batch_cosine_top_k_slices, NativeCpuEmbedder,
};
use wife_mind::intuition::{unit, IntuitionEmbedder};
use wife_mind::memory::{
    EmbedClient, GEMMA_CLASSIFY, GEMMA_DOC, GEMMA_QUERY, GEMMA_SIM, gemma_thresholds,
};

pub const GEMMA_IMAGE_SOFT_TOKENS: usize = wife_infer::embed_cpu::DEFAULT_GEMMA4V_SOFT_TOKENS;

/// Catalog-derived managed manifest relative path under `<AppHome>/` (zero hardcoded filenames).
pub fn default_gemma_embedding_manifest_rel() -> String {
    let name = crate::engines::model_downloader::slot_managed_manifest("embedding")
        .expect("embedding slot missing managed_manifest in model_catalog.json");
    format!("models/{name}")
}

/// Catalog-derived main embedding GGUF relative path under `<AppHome>/models/`.
pub fn default_gemma_embedding_gguf_rel() -> PathBuf {
    let entry = crate::engines::model_downloader::catalog_entry("embedding")
        .expect("missing embedding entry in model_catalog.json");
    let first = entry
        .files
        .first()
        .map(|f| f.rel_path.as_str())
        .unwrap_or_default();
    PathBuf::from(entry.rel_dir).join(first)
}

/// Catalog-derived multimodal projector GGUF relative path under `<AppHome>/models/`.
pub fn default_gemma_embedding_mmproj_rel() -> Option<PathBuf> {
    let entry = crate::engines::model_downloader::catalog_entry("embedding_projector")?;
    let first = entry.files.first()?;
    Some(PathBuf::from(entry.rel_dir).join(&first.rel_path))
}

fn resolve_gguf_and_mmproj_from_manifest(
    manifest_path: &Path,
) -> Result<(PathBuf, Option<PathBuf>, Option<usize>)> {
    let raw = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("read embedding manifest {}", manifest_path.display()))?;
    let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
    let val: serde_json::Value = serde_json::from_str(clean)
        .with_context(|| format!("parse embedding manifest {}", manifest_path.display()))?;
    let base = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let files = val
        .get("model_files")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing model_files in {}", manifest_path.display()))?;
    let mut main_gguf: Option<PathBuf> = None;
    let mut mmproj_gguf: Option<PathBuf> = None;
    for entry in files {
        let Some(rel) = entry.get("path").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let p = Path::new(rel);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            base.join(p)
        };
        let resolved = std::fs::canonicalize(&full).unwrap_or(full);
        let is_mmproj = Path::new(rel)
            .file_name()
            .is_some_and(|name| name.to_string_lossy().to_ascii_lowercase().contains("mmproj"));
        if is_mmproj {
            if mmproj_gguf.is_none() && resolved.is_file() {
                mmproj_gguf = Some(resolved);
            }
        } else if main_gguf.is_none() {
            main_gguf = Some(resolved);
        }
    }
    let ctx_cap = val
        .get("ctx_size")
        .and_then(serde_json::Value::as_u64)
        .map(|n| n as usize);
    let main = main_gguf
        .ok_or_else(|| anyhow::anyhow!("no main .gguf weight found in {}", manifest_path.display()))?;
    if mmproj_gguf.is_none() {
        if let Some(filename) = default_gemma_embedding_mmproj_rel()
            .and_then(|rel| rel.file_name().map(PathBuf::from))
        {
            let cand = base.join(&filename);
            if cand.is_file() {
                mmproj_gguf = Some(std::fs::canonicalize(&cand).unwrap_or(cand));
            }
        }
    }
    Ok((main, mmproj_gguf, ctx_cap))
}

/// Pure-Rust decoder for 24-bit/32-bit uncompressed BMP images (used by `plain_calibration_images`
/// when `image` crate does not enable the BMP codec), falling back to `image::load_from_memory`
/// for PNG / JPEG / WebP.
fn decode_image_bytes_to_rgb24(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        let data_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let width_i = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let height_i = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        if compression == 0 && (bpp == 24 || bpp == 32) && width_i > 0 && height_i != 0 {
            let w = width_i as usize;
            let h = height_i.unsigned_abs() as usize;
            let top_down = height_i < 0;
            let bytes_per_px = (bpp / 8) as usize;
            let stride = ((w * bytes_per_px) + 3) & !3;
            if data_offset + stride * h <= bytes.len() {
                let mut rgb = vec![0u8; w * h * 3];
                for y in 0..h {
                    let src_y = if top_down { y } else { h - 1 - y };
                    let row = &bytes[data_offset + src_y * stride..data_offset + (src_y + 1) * stride];
                    for x in 0..w {
                        let so = x * bytes_per_px;
                        let doff = (y * w + x) * 3;
                        rgb[doff] = row[so + 2];
                        rgb[doff + 1] = row[so + 1];
                        rgb[doff + 2] = row[so];
                    }
                }
                return Ok((w as u32, h as u32, rgb));
            }
        }
    }
    let dyn_img = image::load_from_memory(bytes).context("decode image bytes for multimodal embedding")?;
    let rgb_img = dyn_img.to_rgb8();
    let (w, h) = rgb_img.dimensions();
    Ok((w, h, rgb_img.into_raw()))
}

/// In-process native CPU SIMD embedding cache (T3 engine; no `ManagedLlamaServer` or HTTP `reqwest`).
/// Holds `Arc<wife_infer::embed_cpu::NativeCpuEmbedder>` on Windows E-cores (0 VRAM, 0 ports),
/// and provides zero-copy SQLite BLOB batched SIMD cosine Top-K search.
pub struct EmbeddingCache {
    capacity: usize,
    model: String,
    native: Option<Arc<NativeCpuEmbedder>>,
    inner: Mutex<LruState>,
}

type Vector = Arc<[f32]>;
type Flight = std::sync::OnceLock<Result<Vector, String>>;

struct Entry {
    key: Arc<str>,
    vector: Vector,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Default)]
struct LruState {
    map: HashMap<Arc<str>, usize>,
    entries: Vec<Entry>,
    oldest: Option<usize>,
    newest: Option<usize>,
    pending: HashMap<Arc<str>, Arc<Flight>>,
}

impl LruState {
    fn detach(&mut self, index: usize) {
        let Entry { prev, next, .. } = self.entries[index];
        if let Some(p) = prev { self.entries[p].next = next; } else { self.oldest = next; }
        if let Some(n) = next { self.entries[n].prev = prev; } else { self.newest = prev; }
    }

    fn append(&mut self, index: usize) {
        self.entries[index].next = None;
        self.entries[index].prev = self.newest;
        if let Some(last) = self.newest { self.entries[last].next = Some(index); }
        else { self.oldest = Some(index); }
        self.newest = Some(index);
    }

    fn hit(&mut self, key: &str) -> Option<Vector> {
        let i = *self.map.get(key)?;
        if Some(i) != self.newest {
            self.detach(i);
            self.append(i);
        }
        Some(self.entries[i].vector.clone())
    }

    fn insert(&mut self, key: Arc<str>, vector: Vector, limit: usize) {
        let item = Entry { key: key.clone(), vector, prev: None, next: None };
        let i = if let Some(i) = self.map.get(&key).copied() {
            self.detach(i);
            self.entries[i] = item;
            i
        } else if self.entries.len() >= limit {
            let i = self.oldest.expect("nonempty LRU");
            self.detach(i);
            self.map.remove(&self.entries[i].key);
            self.entries[i] = item;
            i
        } else {
            self.entries.push(item);
            self.entries.len() - 1
        };
        self.map.insert(key, i);
        self.append(i);
    }
}

struct BatchOwner<'a> {
    store: &'a EmbeddingCache,
    tasks: Vec<(Arc<str>, Arc<Flight>)>,
}

impl Drop for BatchOwner<'_> {
    fn drop(&mut self) {
        let mut st = self.store.inner.lock();
        for (key, task) in &self.tasks {
            st.pending.remove(key);
            if task.get().is_none() {
                let _ = task.set(Err("embedding interrupted".into()));
            }
        }
    }
}

impl EmbeddingCache {
    /// Test-only LRU placeholder (strictly forbidden in production -- production callers MUST use
    /// `from_native`, `from_gguf`, or `from_gemma_manifest` and surface explicit `Result` errors).
    #[cfg(test)]
    pub fn new(model: impl Into<String>, capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            model: model.into(),
            native: None,
            inner: Mutex::new(LruState::default()),
        }
    }

    /// Wrap an already-loaded in-process `NativeCpuEmbedder`.
    pub fn from_native(embedder: Arc<NativeCpuEmbedder>, capacity: usize) -> Self {
        let model = embedder.model_name().to_string();
        Self {
            capacity: capacity.max(1),
            model,
            native: Some(embedder),
            inner: Mutex::new(LruState::default()),
        }
    }

    /// Zero-copy mmap load `NativeCpuEmbedder` from a local EmbeddingGemma-2 GGUF file.
    pub fn from_gguf(gguf_path: impl AsRef<Path>, capacity: usize) -> Result<Self> {
        let emb = Arc::new(NativeCpuEmbedder::load(gguf_path)?);
        Ok(Self::from_native(emb, capacity))
    }

    /// Resolve the main `.gguf` and companion `mmproj*.gguf` paths from `models/embedding/embeddinggemma-2-gguf/manifest.json`
    /// and load both in-process (0 VRAM, 0 external subprocesses, dynamic context length from GGUF/manifest).
    pub fn from_gemma_manifest(
        manifest_path: impl AsRef<Path>,
        threads: usize,
        capacity: usize,
    ) -> Result<Self> {
        let (gguf, mmproj, ctx_cap) = resolve_gguf_and_mmproj_from_manifest(manifest_path.as_ref())?;
        let pool = Arc::new(wife_infer::ECoreThreadPool::new(Some(threads)));
        let model = NativeCpuEmbedder::load_with_pool_and_mmproj(
            gguf,
            mmproj.as_deref(),
            pool,
            ctx_cap,
        )?;
        Ok(Self::from_native(Arc::new(model), capacity))
    }

    /// Embed one text with an optional Matryoshka (MRL) output dimension truncation + L2 renorm.
    pub fn embed_mrl_sync(&self, text: &str, prefix: &str, mrl_dim: Option<usize>) -> Result<Vec<f32>> {
        let vec = self.embed_batch_with_prefix(&[text.to_owned()], prefix)?.remove(0);
        Ok(wife_infer::embed_cpu::apply_mrl_dim(vec, mrl_dim))
    }

    pub fn native_embedder(&self) -> Option<&Arc<NativeCpuEmbedder>> {
        self.native.as_ref()
    }

    pub fn is_configured(&self) -> bool {
        self.native.is_some()
    }

    /// Zero-copy SQLite BLOB batched SIMD cosine Top-K search (contiguous `[N, dim]` f32 little-endian).
    pub fn search_blob_top_k(
        query: &[f32],
        blob: &[u8],
        dim: usize,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        simd_batch_cosine_top_k(query, blob, dim, top_k)
    }

    /// Zero-copy SQLite multi-row BLOB slice batched SIMD cosine Top-K search.
    pub fn search_blob_slices_top_k(
        query: &[f32],
        rows: &[&[u8]],
        dim: usize,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        simd_batch_cosine_top_k_slices(query, rows, dim, top_k)
    }

    pub fn get_cached(&self, key: &str) -> Option<Vec<f32>> {
        let hit = self.inner.lock().hit(key)?;
        Some(hit.to_vec())
    }

    pub fn put(&self, key: String, emb: Vec<f32>) {
        self.inner.lock().insert(key.into(), emb.into(), self.capacity);
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.lock().map.is_empty()
    }

    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed_batch_with_prefix(&[text.to_owned()], GEMMA_QUERY)?.remove(0))
    }

    /// Embeds a retrieval query using the official EmbeddingGemma-2 query prefix.
    pub fn embed_query_sync(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed_batch_with_prefix(&[text.to_owned()], GEMMA_QUERY)?.remove(0))
    }

    /// Embeds a stored memory passage using the official EmbeddingGemma-2 document prefix.
    pub fn embed_document_sync(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed_batch_with_prefix(&[text.to_owned()], GEMMA_DOC)?.remove(0))
    }

    pub async fn embed_optional(&self, text: &str) -> Option<Vec<f32>> {
        self.embed(text).await.ok()
    }

    pub fn embed_sync_optional(&self, text: &str) -> Option<Vec<f32>> {
        self.embed_batch_with_prefix(&[text.to_owned()], GEMMA_QUERY).ok()?.pop()
    }

    fn format_task_input(&self, text: &str, prefix: &str) -> String {
        if prefix.is_empty()
            || text.starts_with("task: ")
            || text.starts_with("title: ")
        {
            text.to_string()
        } else {
            format!("{prefix}{text}")
        }
    }

    fn embed_batch_with_prefix(&self, texts: &[String], prefix: &str) -> Result<Vec<Vec<f32>>> {
        enum Slot { Ready(Vector), Wait(Arc<Flight>) }
        let mut owner = BatchOwner { store: self, tasks: Vec::new() };
        let mut slots = Vec::with_capacity(texts.len());
        let mut missing = Vec::new();
        {
            let mut st = self.inner.lock();
            for raw in texts {
                let text = self.format_task_input(raw, prefix);
                if let Some(value) = st.hit(&text) {
                    slots.push(Slot::Ready(value));
                } else if let Some(task) = st.pending.get(text.as_str()) {
                    slots.push(Slot::Wait(task.clone()));
                } else {
                    let task = Arc::new(Flight::new());
                    let key: Arc<str> = Arc::from(text.as_str());
                    st.pending.insert(key.clone(), task.clone());
                    owner.tasks.push((key, task.clone()));
                    slots.push(Slot::Wait(task));
                    missing.push(text);
                }
            }
        }
        // Publish our own results before waiting on another caller. Opposite
        // input ordering cannot create a dependency cycle.
        if !missing.is_empty() {
            let fetched = self.native.as_ref().context("embedding service unavailable")?
                .embed_batch(&missing)?;
            anyhow::ensure!(fetched.len() == owner.tasks.len(), "embedding count mismatch");
            for ((key, task), raw) in owner.tasks.iter().zip(fetched) {
                let vector: Vector = unit(&raw).into();
                self.inner.lock().insert(key.clone(), vector.clone(), self.capacity);
                let _ = task.set(Ok(vector));
            }
        }
        drop(owner);
        slots.into_iter().map(|slot| match slot {
            Slot::Ready(vector) => Ok(vector.to_vec()),
            Slot::Wait(task) => task.wait().as_ref().map(|v| v.to_vec())
                .map_err(|e| anyhow::anyhow!(e.clone())),
        }).collect()
    }

    pub fn embed_image_sync(&self, image_bytes: &[u8]) -> Result<Vec<f32>> {
        let native = self
            .native
            .as_ref()
            .context("embedding service unavailable")?;
        if !native.supports_vision() {
            bail!(
                "multimodal vision projector (mmproj) not loaded for {}",
                self.model
            );
        }
        let (w, h, rgb) = decode_image_bytes_to_rgb24(image_bytes)?;
        let raw = native.embed_image_rgb(&rgb, w, h, GEMMA_IMAGE_SOFT_TOKENS)?;
        Ok(unit(&raw))
    }

    pub fn embed_audio_sync(&self, audio_bytes: &[u8], fmt: &str) -> Result<Vec<f32>> {
        let native = self
            .native
            .as_ref()
            .context("embedding service unavailable")?;
        if !native.supports_audio() {
            bail!(
                "multimodal audio projector (mmproj) not loaded for {}",
                self.model
            );
        }
        let raw = native.embed_audio_bytes(audio_bytes, fmt)?;
        Ok(unit(&raw))
    }
}

impl EmbedClient for EmbeddingCache {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn thresholds(&self) -> (f64, f64, f64) {
        gemma_thresholds()
    }

    fn embed(&self, texts: &[String], is_query: bool) -> Result<Vec<Vec<f32>>> {
        let prefix = if is_query { GEMMA_QUERY } else { GEMMA_DOC };
        self.embed_batch_with_prefix(texts, prefix)
    }

    fn supports_multimodal(&self) -> bool {
        self.native.as_ref().is_some_and(|n| n.supports_vision())
    }

    fn supports_audio_embedding(&self) -> bool {
        self.native.as_ref().is_some_and(|n| n.supports_audio())
    }

    fn embed_image(&self, image_bytes: &[u8]) -> Result<Vec<f32>> {
        self.embed_image_sync(image_bytes)
    }

    fn embed_audio(&self, audio_bytes: &[u8], fmt: &str) -> Result<Vec<f32>> {
        self.embed_audio_sync(audio_bytes, fmt)
    }
}

impl IntuitionEmbedder for EmbeddingCache {
    fn name(&self) -> &str {
        &self.model
    }

    fn available(&self) -> bool {
        self.is_configured()
    }

    fn ready(&self) -> bool {
        self.is_configured()
    }

    fn supports_multimodal(&self) -> bool {
        self.native.as_ref().is_some_and(|n| n.supports_vision())
    }

    fn supports_audio(&self) -> bool {
        self.native.as_ref().is_some_and(|n| n.supports_audio())
    }

    fn embed_similarity(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_with_prefix(texts, GEMMA_SIM)
    }

    fn embed_classify(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_with_prefix(texts, GEMMA_CLASSIFY)
    }

    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_with_prefix(texts, GEMMA_DOC)
    }

    fn embed_image(&self, image_bytes: &[u8]) -> Result<Vec<f32>> {
        self.embed_image_sync(image_bytes)
    }

    fn embed_audio(&self, audio_bytes: &[u8]) -> Result<Vec<f32>> {
        let fmt = if audio_bytes.starts_with(b"OggS") {
            "ogg"
        } else {
            "wav"
        };
        self.embed_audio_sync(audio_bytes, fmt)
    }
}

#[cfg(test)]
#[derive(serde::Deserialize)]
struct MemoryCacheTestFixtures {
    intent_inputs: Vec<(String, String)>,
    check_inputs: Vec<(String, usize)>,
    fresh_inputs: Vec<(String, usize)>,
    contrast_inputs: Vec<(String, usize)>,
    real_gemma2_inputs: Vec<String>,
    real_recall_memories: Vec<String>,
    real_recall_queries: Vec<(usize, String, String)>,
}

#[cfg(test)]
fn mc_fixtures() -> &'static MemoryCacheTestFixtures {
    static FX: std::sync::OnceLock<MemoryCacheTestFixtures> = std::sync::OnceLock::new();
    FX.get_or_init(|| {
        serde_json::from_str(include_str!("../../tests/fixtures/memory_cache_cjk.json"))
            .expect("valid memory_cache_cjk.json")
    })
}

#[cfg(test)]
pub(crate) fn intent_inputs() -> Vec<(&'static str, usize)> {
    mc_fixtures()
        .intent_inputs
        .iter()
        .map(|(action, text)| {
            let code = match action.as_str() {
                "Screen" => 1,
                "Calculate" => 2,
                "Bedtime" => 3,
                "CancelBedtime" => 4,
                "Sleepy" => 5,
                "Settled" => 6,
                "Acknowledge" => 7,
                "ContinueBedtime" => 8,
                _ => 0,
            };
            (text.as_str(), code)
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn check_inputs() -> Vec<(&'static str, usize)> {
    mc_fixtures()
        .check_inputs
        .iter()
        .map(|(t, c)| (t.as_str(), *c))
        .collect()
}

#[cfg(test)]
pub(crate) fn fresh_inputs() -> Vec<(&'static str, usize)> {
    mc_fixtures()
        .fresh_inputs
        .iter()
        .map(|(t, c)| (t.as_str(), *c))
        .collect()
}

#[cfg(test)]
pub(crate) fn contrast_inputs() -> Vec<(&'static str, usize)> {
    mc_fixtures()
        .contrast_inputs
        .iter()
        .map(|(t, c)| (t.as_str(), *c))
        .collect()
}

#[cfg(test)]
fn test_embedding_path() -> PathBuf {
    let manifest_name = crate::model_downloader::slot_managed_manifest("embedding")
        .expect("embedding managed_manifest in catalog");
    std::env::var_os("WIFE_TEST_MODEL_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"))
        .join(manifest_name)
}

#[cfg(test)]
pub(crate) fn intent_cases() -> impl Iterator<Item = (&'static str, usize, &'static str, usize)> {
    [
        ("shared", intent_inputs()),
        ("check", check_inputs()),
        ("fresh", fresh_inputs()),
        ("extra", contrast_inputs()),
    ]
    .into_iter()
    .flat_map(|(group, items)| {
        items
            .into_iter()
            .enumerate()
            .map(move |(idx, (text, expected))| (group, idx, text, expected))
    })
}

#[cfg(test)]
pub(crate) fn measure_intent_cpu(_rt: &tokio::runtime::Runtime) -> anyhow::Result<serde_json::Value> {
    use wife_mind::intuition::{Immediate, SensoryIntuition};
    use Immediate::*;
    let manifest_name = crate::model_downloader::slot_managed_manifest("embedding")
        .ok_or_else(|| anyhow::anyhow!("embedding slot missing managed_manifest in catalog"))?;
    let manifest = std::env::var_os("WIFE_TEST_MODEL_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"))
        .join(manifest_name);
    let model = Arc::new(EmbeddingCache::from_gemma_manifest(manifest, 4, 4096)?);
    let sense = SensoryIntuition::new(Some(model.clone()), None);
    let start = std::time::Instant::now();
    sense.prepare_input()?;
    let initial_ms = start.elapsed().as_millis();
    let mut rows = vec![];
    let mut elapsed = vec![];
    let mut errors = 0;
    let mut dangerous = 0;
    for (group, i, text, want) in intent_cases() {
        let start = std::time::Instant::now();
        let read = sense.observe_input(text, "");
        let ms = start.elapsed().as_millis();
        elapsed.push(ms);
        let actual = match read.action {
            Screen => 1,
            Calculate => 2,
            Bedtime => 3,
            CancelBedtime => 4,
            Sleepy => 5,
            Settled => 6,
            Acknowledge => 7,
            ContinueBedtime => 8,
            Other => 0,
        };
        errors += usize::from(actual != want);
        let risk = actual != want && matches!(actual, 1 | 3);
        dangerous += usize::from(risk);
        rows.push(serde_json::json!({"group":group,"id":i,"text":text,"expected":want,"actual":actual,
                    "action":read.action,"ms":ms,"risk":risk,
            "feeling":read.feeling.as_ref().map(|f|serde_json::json!({"name":f.feeling,"strength":f.strength}))}));
    }
    elapsed.sort();
    let metrics = serde_json::json!({"n":rows.len(),"correct":rows.len()-errors,"risk":dangerous,
            "initial_ms":initial_ms,"p50_ms":elapsed[elapsed.len()/2],"p95_ms":elapsed[elapsed.len()*95/100],
            "max_ms":elapsed.last(),"rows":rows});
    std::fs::write(
        std::env::temp_dir().join("wife-intent-metrics.json"),
        serde_json::to_vec_pretty(&metrics)?,
    )?;
    anyhow::ensure!(rows.len() == 154, "intent contrast cases incomplete");
    Ok(metrics)
}

impl crate::engines::traits::MultimodalEmbedder for EmbeddingCache {
    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_similarity(texts)
    }

    fn embed_image_rgb(&self, frame: &crate::engines::traits::RgbFrame) -> Result<Vec<f32>> {
        let bmp = frame.encode_bmp();
        self.embed_image_sync(&bmp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn overwritten_keys_and_cancelled_flights_have_one_owner() {
        let cache = EmbeddingCache::new("test", 3);
        let mut order = std::collections::VecDeque::new();
        for step in 0..300 {
            let key = format!("{}", ((step * 37) ^ (step >> 2)) % 7);
            order.retain(|k| k != &key);
            order.push_back(key.clone());
            if order.len() > 3 { order.pop_front(); }
            cache.put(key, vec![step as f32]);
            let st = cache.inner.lock();
            let mut current = st.oldest;
            for prev in &order {
                let entry = &st.entries[current.unwrap()];
                assert_eq!(entry.key.as_ref(), prev);
                current = entry.next;
            }
            assert!(current.is_none());
        }
        let task = Arc::new(Flight::new());
        let key: Arc<str> = "pending".into();
        cache.inner.lock().pending.insert(key.clone(), task.clone());
        drop(BatchOwner { store: &cache, tasks: vec![(key, task.clone())] });
        assert!(task.wait().is_err());
        assert!(cache.inner.lock().pending.is_empty());
    }

    #[test]
    fn test_native_embedding_cache_lru_and_blob_top_k() {
        let cache = EmbeddingCache::new("embeddinggemma-2", 2);
        assert!(!cache.is_configured());
        assert!(!<EmbeddingCache as EmbedClient>::supports_multimodal(&cache));
        assert!(cache.embed_image_sync(b"BM").is_err());

        cache.put("k1".into(), vec![1.0, 0.0, 0.0, 0.0]);
        cache.put("k2".into(), vec![0.0, 1.0, 0.0, 0.0]);
        assert!(cache.get_cached("k1").is_some());
        cache.put("k3".into(), vec![0.0, 0.0, 1.0, 0.0]);
        assert!(cache.get_cached("k1").is_some());
        assert!(cache.get_cached("k2").is_none());

        let mut blob = Vec::new();
        for v in [
            [0.0f32, 1.0, 0.0, 0.0],
            [0.98, 0.19, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
        ] {
            for x in v {
                blob.extend_from_slice(&x.to_le_bytes());
            }
        }
        let hits = EmbeddingCache::search_blob_top_k(&[1.0, 0.0, 0.0, 0.0], &blob, 4, 2);
        assert_eq!(hits[0].0, 1);
        assert_eq!(hits[1].0, 2);
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_native_embedding_cache_real_gemma2_gguf() -> anyhow::Result<()> {
        let manifest = test_embedding_path();
        if !manifest.is_file() {
            return Ok(());
        }
        let Ok((main_gguf, _, _)) = resolve_gguf_and_mmproj_from_manifest(&manifest) else {
            return Ok(());
        };
        if !main_gguf.is_file() {
            return Ok(());
        }
        let cache = EmbeddingCache::from_gemma_manifest(&manifest, 4, 64)?;
        assert!(cache.is_configured());
        let vecs = <EmbeddingCache as EmbedClient>::embed(
            &cache,
            &mc_fixtures().real_gemma2_inputs,
            false,
        )?;
        assert_eq!(vecs.len(), 3);
        assert_eq!(vecs[0].len(), 768);
        let texts = &mc_fixtures().real_gemma2_inputs;
        let native = cache.native_embedder().unwrap();
        for (t, v) in texts.iter().zip(&vecs) {
            let reference = native.embed_one(&cache.format_task_input(t, GEMMA_DOC))?;
            let reference = unit(&reference);
            let delta = v.iter().zip(&reference).map(|(a, b)| (a-b).abs()).fold(0.0f32, f32::max);
            assert!(delta < 1e-5, "packed embedding drift {delta}");
        }
        let repeated = [texts[1].clone(), texts[0].clone(), texts[1].clone()];
        let out = cache.embed_batch_with_prefix(&repeated, GEMMA_QUERY)?;
        assert_eq!(out[0], out[2]);
        assert_eq!(cache.len(), 5);
        let sim_pos = wife_infer::cpu_simd::cosine_similarity_f32_simd(&vecs[0], &vecs[1]);
        let sim_neg = wife_infer::cpu_simd::cosine_similarity_f32_simd(&vecs[0], &vecs[2]);
        assert!(sim_pos > sim_neg, "sim_pos={sim_pos} <= sim_neg={sim_neg}");
        Ok(())
    }

    fn make_test_wav_16k(freq_hz: f32, duration_ms: usize) -> Vec<u8> {
        let sample_rate = 16_000u32;
        let num_samples = (sample_rate as usize * duration_ms) / 1000;
        let data_bytes = (num_samples * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let t = i as f32 / sample_rate as f32;
            let s = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.5;
            wav.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
        }
        wav
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_embeddinggemma2_multimodal_vision_audio_mrl_and_proust_recall() -> anyhow::Result<()> {
        use wife_mind::{
            db::Database,
            intuition::{plain_calibration_images, SensoryIntuition},
            memory::{Memory, MemoryQueryChannels},
        };
        let manifest = test_embedding_path();
        if !manifest.is_file() {
            return Ok(());
        }
        let Ok((main_gguf, mmproj_opt, _)) = resolve_gguf_and_mmproj_from_manifest(&manifest) else {
            return Ok(());
        };
        if !main_gguf.is_file() || mmproj_opt.as_ref().is_none_or(|p| !p.is_file()) {
            return Ok(());
        }

        let cache = Arc::new(EmbeddingCache::from_gemma_manifest(&manifest, 4, 64)?);
        let native = cache.native_embedder().expect("native embedder loaded");
        assert!(<EmbeddingCache as EmbedClient>::supports_multimodal(cache.as_ref()));
        assert!(cache.supports_audio_embedding());
        assert_eq!(native.max_seq_len(), 2048);

        // 1. Vision mmproj (gemma4v): BMP calibration image + PNG encoded image
        let calib_bmps = plain_calibration_images();
        let t_img0 = std::time::Instant::now();
        let v_bmp = cache.embed_image_sync(&calib_bmps[0])?;
        let img_bmp_ms = t_img0.elapsed().as_secs_f64() * 1000.0;
        let v_grad = cache.embed_image_sync(&calib_bmps[4])?;
        assert_eq!(v_bmp.len(), native.dim());
        assert!(v_bmp.iter().all(|x| x.is_finite()));
        let norm_bmp: f32 = v_bmp.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_bmp - 1.0).abs() < 1e-3, "image embedding norm={norm_bmp}");

        let mut png_bytes = Vec::new();
        let png_img = image::RgbImage::from_fn(32, 32, |x, y| {
            image::Rgb([(x * 8) as u8, (y * 8) as u8, 200u8])
        });
        image::DynamicImage::ImageRgb8(png_img)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)?;
        let t_png = std::time::Instant::now();
        let v_png = cache.embed_image_sync(&png_bytes)?;
        let img_png_ms = t_png.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(v_png.len(), native.dim());
        let sim_bmp_grad = wife_infer::cpu_simd::cosine_similarity_f32_simd(&v_bmp, &v_grad);
        assert!(sim_bmp_grad < 0.9999, "distinct images must produce distinct vectors");

        // 2. Audio mmproj (gemma4a Conformer): 16 kHz PCM WAV
        let wav_440 = make_test_wav_16k(440.0, 500);
        let wav_1760 = make_test_wav_16k(1760.0, 500);
        let t_aud = std::time::Instant::now();
        let v_aud_440 = cache.embed_audio_sync(&wav_440, "wav")?;
        let aud_ms = t_aud.elapsed().as_secs_f64() * 1000.0;
        let v_aud_1760 = cache.embed_audio_sync(&wav_1760, "wav")?;
        assert_eq!(v_aud_440.len(), native.dim());
        assert!(v_aud_440.iter().all(|x| x.is_finite()));
        let norm_aud: f32 = v_aud_440.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_aud - 1.0).abs() < 1e-3, "audio embedding norm={norm_aud}");
        let sim_aud = wife_infer::cpu_simd::cosine_similarity_f32_simd(&v_aud_440, &v_aud_1760);
        assert!(sim_aud < 0.9999, "distinct audio clips must produce distinct vectors");

        // 3. Matryoshka (MRL) dimension truncation & classification prefix
        let mrl_256 = cache.embed_mrl_sync("warm evening sunset", GEMMA_CLASSIFY, Some(256))?;
        assert_eq!(mrl_256.len(), 256);
        let norm_256: f32 = mrl_256.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_256 - 1.0).abs() < 1e-3);

        // 4. Cross-modal Proust memory recall + SensoryIntuition live execution
        let tmp_dir = std::env::temp_dir().join(format!(
            "wife_mmproj_proust_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir)?;
        let db = Arc::new(Database::open(tmp_dir.join("proust.db"))?);
        let mem = Memory::new(db, Some(cache.clone()), true);
        let now = 1_798_000_000.0;
        let img_mem_id = mem
            .remember_image_with(&wife_mind::memory::RememberRequest {
                content: "blue studio glow",
                kind: "user_statement",
                at: Some(now - 600.0),
                media: Some(wife_mind::memory::RememberMediaInput {
                    kind: "image",
                    bytes: &png_bytes,
                    ext: "png",
                    vector: None,
                }),
                ..Default::default()
            })?
            .expect("image memory stored");
        let aud_mem_id = mem
            .remember_audio_with(&wife_mind::memory::RememberRequest {
                content: "gentle chime tone",
                kind: "user_statement",
                at: Some(now - 300.0),
                media: Some(wife_mind::memory::RememberMediaInput {
                    kind: "audio",
                    bytes: &wav_440,
                    ext: "wav",
                    vector: None,
                }),
                ..Default::default()
            })?
            .expect("audio memory stored");
        assert!(img_mem_id > 0 && aud_mem_id > 0);
        let img_hits = mem.recall_structured(&wife_mind::memory::RecallRequest {
            channels: MemoryQueryChannels {
                primary: "studio",
                recent_context: &[],
                ambient_cues: &[],
            },
            k: 4,
            own: 0,
            web: 0,
            now: Some(now),
            felt: false,
            ..Default::default()
        });
        assert!(!img_hits.is_empty());

        let intuition = SensoryIntuition::new(Some(cache.clone()), None);
        let _ = intuition.match_image(&png_bytes, "", Some(now));
        let _ = intuition.match_audio(&wav_440, "");

        println!(
            "[MMPROJ-E2E] max_seq_len={} dim={} bmp_ms={img_bmp_ms:.1} png_ms={img_png_ms:.1} audio_ms={aud_ms:.1} sim_img={sim_bmp_grad:.4} sim_aud={sim_aud:.4}",
            native.max_seq_len(),
            native.dim()
        );
        drop(mem);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        Ok(())
    }

    #[test]
    #[ignore = "local CPU embedding model, in-memory synthetic recall cases"]
    fn real_recall_cpu() -> anyhow::Result<()> {
        use wife_mind::{
            db::Database,
            memory::{Memory, MemoryQueryChannels},
        };
        let manifest = test_embedding_path();
        let embed = Arc::new(EmbeddingCache::from_gemma_manifest(manifest, 4, 256)?);
        let db = Arc::new(Database::open(":memory:")?);
        let mem = Memory::new(db, Some(embed.clone()), true);
        let now = 1_798_000_000.;
        let mut ids = Vec::new();
        let mut vocabulary = vec![];
        for (i, text) in mc_fixtures().real_recall_memories.iter().enumerate() {
            vocabulary.push(text.to_string());
            ids.push(
                mem.remember(
                    text,
                    "user_statement",
                    None,
                    Some(now - 86400. * (i + 1) as f64),
                    None,
                )
                .unwrap(),
            );
        }
        let mut results = vec![];
        for (want, text, scene) in &mc_fixtures().real_recall_queries {
            let contexts = [scene.as_str()];
            let channels = MemoryQueryChannels {
                primary: text.as_str(),
                recent_context: &[],
                ambient_cues: &contexts,
            };
            let hits = mem.recall_structured(&wife_mind::memory::RecallRequest {
                channels,
                k: 4,
                own: 0,
                web: 0,
                now: Some(now),
                felt: false,
                ..Default::default()
            });
            let vectors = EmbedClient::embed(embed.as_ref(), &vocabulary, false)?;
            let scores = EmbedClient::embed(
                embed.as_ref(),
                &[text.clone(), scene.clone()],
                true,
            )?
            .iter()
            .map(|q| {
                vectors
                    .iter()
                    .map(|v| (wife_mind::memory::dot_f32(q, v) * 1000.).round() as i32)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
            results.push(json!({"want":ids[*want],"scores":scores,"ids":hits.iter().map(|h|&h["id"]).collect::<Vec<_>>()}));
        }
        std::fs::write(
            std::env::temp_dir().join("memory-recall.json"),
            serde_json::to_vec(&results)?,
        )?;
        anyhow::ensure!(
            results.iter().all(|r| r["ids"][0] == r["want"]),
            "top recalled memory did not shift with scene context"
        );
        Ok(())
    }

    #[test]
    fn embedding_gemma2_unlocks_8k_context_and_official_task_prefixes() {
        assert_eq!(wife_infer::embed_cpu::DEFAULT_EMBED_CONTEXT_CAP, 8192);
        let cache = EmbeddingCache::new("embeddinggemma-2-bf16", 16);
        assert_eq!(
            cache.format_task_input("coffee shop", GEMMA_QUERY),
            "task: search result | query: coffee shop"
        );
        assert_eq!(
            cache.format_task_input("favorite cafe", GEMMA_DOC),
            "title: none | text: favorite cafe"
        );
        // Existing explicit task/title prefixes are preserved without double-prefixing.
        assert_eq!(
            cache.format_task_input("task: search result | query: hello", GEMMA_QUERY),
            "task: search result | query: hello"
        );
        assert_eq!(
            cache.format_task_input("title: none | text: hello", GEMMA_DOC),
            "title: none | text: hello"
        );
    }

    #[test]
    fn resolve_gguf_and_mmproj_reads_folder_manifest_ctx_size() {
        let ws = wife_core::TestWorkspace::new("emb_manifest_ctx");
        let dir = ws.path().join("embedding/embeddinggemma-2-gguf");
        std::fs::create_dir_all(&dir).unwrap();
        let main = dir.join("embeddinggemma-2-BF16.gguf");
        let mmproj = dir.join("mmproj-embeddinggemma-2-BF16.gguf");
        std::fs::write(&main, b"gguf").unwrap();
        std::fs::write(&mmproj, b"mmproj").unwrap();
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let manifest = dir.join("manifest.json");
        std::fs::copy(
            repo_root.join("models/embedding/embeddinggemma-2-gguf/manifest.json"),
            &manifest,
        )
        .unwrap();
        let (got_main, got_mmproj, got_ctx) =
            resolve_gguf_and_mmproj_from_manifest(&manifest).unwrap();
        assert_eq!(got_main, std::fs::canonicalize(&main).unwrap());
        assert_eq!(got_mmproj, Some(std::fs::canonicalize(&mmproj).unwrap()));
        assert_eq!(got_ctx, Some(2048));

        // Also verify companion mmproj fallback inside manifest_dir when manifest omits mmproj entry
        let main_only_manifest = dir.join("main_only.json");
        std::fs::write(
            &main_only_manifest,
            r#"{"model":"embeddinggemma-2:BF16","model_files":[{"path":"embeddinggemma-2-BF16.gguf"}],"ctx_size":2048}"#,
        )
        .unwrap();
        let (got_main2, got_mmproj2, got_ctx2) =
            resolve_gguf_and_mmproj_from_manifest(&main_only_manifest).unwrap();
        assert_eq!(got_main2, std::fs::canonicalize(&main).unwrap());
        assert_eq!(got_mmproj2, Some(std::fs::canonicalize(&mmproj).unwrap()));
        assert_eq!(got_ctx2, Some(2048));
    }

    /// Manually triggered local CPU acceptance test. Connects only to the in-process embedding service.
    #[test]
    #[ignore = "requires local EmbeddingGemma weights"]
    fn real_intent_cpu() -> anyhow::Result<()> {
        let rt = tokio::runtime::Runtime::new()?;
        let metrics = measure_intent_cpu(&rt)?;
        let errors = metrics["n"].as_u64().unwrap() - metrics["correct"].as_u64().unwrap();
        let dangerous = &metrics["risk"];
        anyhow::ensure!(errors == 0, "intents: {errors} errors / 154, {dangerous} sensitive");
        Ok(())
    }
}
