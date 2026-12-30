//! Sensory feeling intuition backed by a shared text/image/audio embedder.
//!
//! Matches incoming text, screen frames, or sound/ambient inputs against 12 compact sensory
//! prototypes across 10 companion feelings, protected by five anti-false-trigger guards:
//!   1. Absolute similarity floor calibrated per embedder family;
//!   2. Top-1 minus Top-2 prototype margin;
//!   3. Contrastive margin over neutral desktop/coding anchors;
//!   4. Coding/office foreground suppression for sensitive feelings (scared/anxious/aroused);
//!   5. Per-(background, feeling) edge cooldown so a static scene never keeps piling up emotion.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::domain::emotions::Emotions;
use crate::domain::memory::EmbedClient;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioVectorFilter {
    pub mic: bool,
    pub system: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhoneVectorFilter {
    pub mic: bool,
    pub camera: bool,
}

struct RankVectorQuery<'a> {
    names: &'a [&'static str],
    protos: &'a [Vec<f32>],
    neutral: &'a [Vec<f32>],
    vec: &'a [f32],
    min_score: f64,
    min_margin: f64,
    neutral_margin: f64,
    foreground: &'a str,
    text: &'a str,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeelingMatch {
    pub prototype: String,
    pub feeling: String,
    pub strength: f64,
    pub score: f64,
    pub margin: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct PrototypeSpec {
    pub name: &'static str,
    pub feeling: &'static str,
    pub strength: f64,
    pub phrases: &'static [&'static str],
}

#[derive(Deserialize)]
struct RawPrototype {
    name: String,
    feeling: String,
    strength: f64,
    phrases: Vec<String>,
}

#[derive(Deserialize)]
struct RawAnchors {
    prototypes: Vec<RawPrototype>,
    immediate_examples: HashMap<String, Vec<String>>,
    neutral_anchors: Vec<String>,
    screen_anchors: Vec<String>,
    sensitive_feelings: Vec<String>,
    background_feelings: Vec<String>,
}

struct Anchors {
    prototypes: &'static [PrototypeSpec],
    immediate_examples: &'static [(Immediate, &'static [&'static str])],
    neutral_anchors: &'static [&'static str],
    screen_anchors: &'static [&'static str],
    sensitive_feelings: &'static [&'static str],
    background_feelings: &'static [&'static str],
}

fn leak_str(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn leak_strs(v: Vec<String>) -> &'static [&'static str] {
    let leaked: Vec<&'static str> = v.into_iter().map(leak_str).collect();
    Box::leak(leaked.into_boxed_slice())
}

fn anchors() -> &'static Anchors {
    static DATA: OnceLock<Anchors> = OnceLock::new();
    DATA.get_or_init(|| {
        let raw: RawAnchors =
            serde_json::from_str(wife_core::embedded_assets::INTUITION_ANCHORS_JSON)
                .expect("valid embedded intuition_anchors.json");
        let prototypes: Vec<PrototypeSpec> = raw
            .prototypes
            .into_iter()
            .map(|p| PrototypeSpec {
                name: leak_str(p.name),
                feeling: leak_str(p.feeling),
                strength: p.strength,
                phrases: leak_strs(p.phrases),
            })
            .collect();
        let order = [
            ("Screen", Immediate::Screen),
            ("Calculate", Immediate::Calculate),
            ("Bedtime", Immediate::Bedtime),
            ("CancelBedtime", Immediate::CancelBedtime),
            ("ContinueBedtime", Immediate::ContinueBedtime),
            ("Sleepy", Immediate::Sleepy),
            ("Settled", Immediate::Settled),
            ("Acknowledge", Immediate::Acknowledge),
            ("Other", Immediate::Other),
        ];
        let mut imm_map = raw.immediate_examples;
        let immediate_examples: Vec<(Immediate, &'static [&'static str])> = order
            .into_iter()
            .map(|(k, v)| (v, leak_strs(imm_map.remove(k).unwrap_or_default())))
            .collect();
        Anchors {
            prototypes: Box::leak(prototypes.into_boxed_slice()),
            immediate_examples: Box::leak(immediate_examples.into_boxed_slice()),
            neutral_anchors: leak_strs(raw.neutral_anchors),
            screen_anchors: leak_strs(raw.screen_anchors),
            sensitive_feelings: leak_strs(raw.sensitive_feelings),
            background_feelings: leak_strs(raw.background_feelings),
        }
    })
}

pub fn prototypes() -> &'static [PrototypeSpec] {
    anchors().prototypes
}

pub fn immediate_examples() -> &'static [(Immediate, &'static [&'static str])] {
    anchors().immediate_examples
}

pub fn neutral_anchors() -> &'static [&'static str] {
    anchors().neutral_anchors
}

pub fn screen_anchors() -> &'static [&'static str] {
    anchors().screen_anchors
}

pub fn sensitive_feelings() -> &'static [&'static str] {
    anchors().sensitive_feelings
}

pub fn background_feelings() -> &'static [&'static str] {
    anchors().background_feelings
}

/// Result of one local embedding forward pass. Permissions, user confirmation, and device state are checked separately by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Immediate {
    #[default]
    Other,
    Screen,
    Calculate,
    Bedtime,
    CancelBedtime,
    Sleepy,
    Settled,
    Acknowledge,
    ContinueBedtime,
}

impl Immediate {
    pub fn bedtime(self) -> bool {
        matches!(self,Self::Bedtime|Self::ContinueBedtime)
    }
}

/// Semantic prototype utterances for grounded real-time `SyncQuery` lookup requests
/// (weather forecast, factual web lookup, open desktop windows) evaluated in the same
/// 0-VRAM embedding forward pass alongside `Immediate::Calculate` (zero regex/wordlists).
pub const SYNC_QUERY_PROTOTYPES: &[&str] = &[
    "Check the weather forecast or rain probability for a city or right here.",
    "Look up this topic, encyclopedia entry, or factual question online.",
    "Search the web for the latest news or real-time information.",
    "Check which desktop windows or applications are currently open on my computer.",
];

#[derive(Debug, Default)]
pub struct InputReading {
    pub action:Immediate,
    pub sync_query:bool,
    pub feeling:Option<FeelingMatch>,
    vector:Vec<f32>,
    context:String,
    original:Immediate,
}

impl InputReading {
    /// Returns true when 0-VRAM semantic intuition detected a grounded synchronous query
    /// (`Immediate::Calculate` or `SYNC_QUERY_PROTOTYPES`) requiring pre-reply tool grounding.
    pub fn needs_sync_query(&self) -> bool {
        self.action == Immediate::Calculate || self.sync_query
    }
}

struct InputFeedback {
    event: i64,
    vector: Vec<f32>,
    context: String,
    original: Immediate,
    confirmed: u8,
}

impl InputFeedback {
    fn same(&self, vector: &[f32], context: &str, original: Immediate) -> bool {
        self.vector == vector && self.context == context && self.original == original
    }
}

pub const SEEING_MIN_SCORE: f64 = 0.17;
pub const SEEING_MIN_MARGIN: f64 = 0.02;
pub const SEEING_NEUTRAL_MARGIN: f64 = 0.05;
pub const SEE_EVERY: f64 = 8.0;
pub const SCREEN_VECTOR_TTL: f64 = 30.0;
pub const BACKGROUND_COOLDOWN: f64 = 180.0;

const WORK_FOREGROUND_TOKENS: &[&str] = &["work", "coding", "office"];

pub fn is_work_foreground(foreground: &str) -> bool {
    let fg = foreground.trim().to_ascii_lowercase();
    if fg.is_empty() {
        return false;
    }
    WORK_FOREGROUND_TOKENS
        .iter()
        .any(|tok| fg == *tok || fg.ends_with(tok))
}

/// Pure structural guard (zero natural-language regexes): returns `false` when a sensitive feeling
/// fires during structured work/coding foreground so `rank_vector` enforces a stricter vector margin.
pub fn permits_feeling(feeling: &str, foreground: &str, _text: &str) -> bool {
    !(is_work_foreground(foreground) && sensitive_feelings().contains(&feeling))
}

/// L2-normalize a vector (clamping norm floor at 1e-12 to avoid NaN).
pub fn unit(v: &[f32]) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    v.iter().map(|&x| ((x as f64) / norm) as f32).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let na = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let nb = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    dot(a, b) / (na * nb)
}

fn valid_embedding(v: &[f32], dim: usize) -> bool {
    v.len() == dim && v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.0)
}

fn mean_vec(vecs: &[Vec<f32>]) -> Vec<f32> {
    if vecs.is_empty() {
        return Vec::new();
    }
    let dim = vecs[0].len();
    let mut sum = vec![0.0f64; dim];
    for v in vecs {
        for (acc, &x) in sum.iter_mut().zip(v.iter()) {
            *acc += x as f64;
        }
    }
    let n = vecs.len() as f64;
    sum.into_iter().map(|s| (s / n) as f32).collect()
}

fn sub_vec(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

/// Encode a minimal 24-bit uncompressed BMP image (zero external deps, readable by any decoder).
fn encode_bmp_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let row_bytes = w * 3;
    let pad = (4 - (row_bytes % 4)) % 4;
    let stride = row_bytes + pad;
    let pixel_bytes = stride * h;
    let file_size = 54 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..h).rev() {
        for x in 0..w {
            let idx = ((y * w + x) * 3) as usize;
            out.push(rgb[idx + 2]);
            out.push(rgb[idx + 1]);
            out.push(rgb[idx]);
        }
        for _ in 0..pad {
            out.push(0);
        }
    }
    out
}

/// Five plain calibration frames (grey, white, black, deterministic noise, gradient) for
/// subtracting the picture modality mean (Liang et al., NeurIPS 2022).
pub fn plain_calibration_images() -> Vec<Vec<u8>> {
    let (w, h) = (16u32, 16u32);
    let n = (w * h * 3) as usize;
    let mut images = Vec::with_capacity(5);
    for v in [128u8, 255u8, 0u8] {
        images.push(encode_bmp_rgb(w, h, &vec![v; n]));
    }
    // Deterministic LCG noise
    let mut seed: u64 = 0x5EED_CAFE_1128;
    let mut noise = vec![0u8; n];
    for b in &mut noise {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (seed >> 56) as u8;
    }
    images.push(encode_bmp_rgb(w, h, &noise));
    // Colour gradient
    let mut grad = vec![0u8; n];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 3) as usize;
            grad[idx] = ((x * 255) / (w - 1)) as u8;
            grad[idx + 1] = ((y * 255) / (h - 1)) as u8;
            grad[idx + 2] = 128;
        }
    }
    images.push(encode_bmp_rgb(w, h, &grad));
    images
}

/// Embedder interface for text, image, and audio/sound intuition matching.
pub trait IntuitionEmbedder: Send + Sync {
    fn name(&self) -> &str;
    fn available(&self) -> bool {
        true
    }
    fn ready(&self) -> bool {
        true
    }
    fn supports_multimodal(&self) -> bool {
        false
    }
    fn supports_audio(&self) -> bool {
        false
    }
    fn embed_similarity(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>>;
    fn embed_classify(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.embed_similarity(texts)
    }
    fn embed_documents(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.embed_similarity(texts)
    }
    fn embed_image(&self, _image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("multimodal image embedding not supported")
    }
    fn embed_audio(&self, _audio_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("audio embedding not supported")
    }
    /// Optional precomputed plain-image mean vector; if `None`, computed from `plain_calibration_images()`.
    fn plain_image_mean(&self) -> Option<anyhow::Result<Vec<f32>>> {
        None
    }
}

/// Adapter letting any `wife_mind::memory::EmbedClient` drive text intuition directly.
pub struct TextEmbedderAdapter(pub Arc<dyn EmbedClient>);

impl IntuitionEmbedder for TextEmbedderAdapter {
    fn name(&self) -> &str {
        self.0.model_name()
    }

    fn embed_similarity(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.0.embed(texts, true)
    }

    fn embed_documents(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.0.embed(texts, false)
    }
}

struct SeeingCache {
    plain: Vec<f32>,
    protos: Vec<Vec<f32>>,
    neutral: Vec<Vec<f32>>,
}

struct IntuitionState {
    proto_names: Vec<&'static str>,
    proto_mat: Option<Vec<Vec<f32>>>,
    neutral_mat: Option<Vec<Vec<f32>>>,
    input_groups: Vec<TemplateGroup>,
    sync_query_group: Option<TemplateGroup>,

    feedback: std::collections::VecDeque<InputFeedback>,
    seeing: Option<SeeingCache>,
    seen_at: f64,
    screen_vector: Option<(f64, Vec<f32>)>,
    phone_vectors: [Option<(String, f64, Vec<f32>)>; 2],
    audio_vectors: [Option<(f64, Vec<f32>)>; 2],
    last_fired: HashMap<(bool, String), f64>,
}

impl Default for IntuitionState {
    fn default() -> Self {
        Self {
            proto_names: Vec::new(),
            proto_mat: None,
            neutral_mat: None,
            input_groups:Vec::new(),
            sync_query_group: None,

            feedback: Default::default(),
            seeing: None,
            seen_at: -1e9,
            screen_vector: None,
            phone_vectors: [None, None],
            audio_vectors: [None, None],
            last_fired: HashMap::new(),
        }
    }
}

struct TemplateGroup {
    kind: Immediate,
    center: Vec<f32>,
    examples: Vec<Vec<f32>>,
}

impl TemplateGroup {
    fn new(kind:Immediate, values:&[Vec<f32>])->Self {
        let examples:Vec<_>=values.iter().map(|v|unit(v)).collect();
        let center=unit(&mean_vec(&examples));
        Self{kind,center,examples}
    }

    fn score(&self, query:&[f32])->f64 {
        // A single nearest neighbor easily mistakes questions or quotes for actions. Vote across the top three neighbors and class centroids.
        let mut scores=self.examples.iter().map(|e|dot(e,query)).collect::<Vec<_>>();
        scores.sort_unstable_by(|a,b|b.total_cmp(a));
        let n=scores.len().min(3);
        let nearby=scores[..n].iter().sum::<f64>()/(n as f64);
        (nearby*3.0 + dot(&self.center,query))/4.0
    }
}

pub struct SensoryIntuition {
    embedder: Option<Arc<dyn IntuitionEmbedder>>,
    emotions: Option<Arc<Emotions>>,
    cooldown_seconds: f64,
    explicit_min_score: Option<f64>,
    min_margin: f64,
    neutral_margin: f64,
    origin: Instant,
    state: Mutex<IntuitionState>,
    looking: Mutex<()>,
}

impl SensoryIntuition {
    pub fn new(
        embedder: Option<Arc<dyn IntuitionEmbedder>>,
        emotions: Option<Arc<Emotions>>,
    ) -> Self {
        Self {
            embedder,
            emotions,
            cooldown_seconds: 90.0,
            explicit_min_score: None,
            min_margin: 0.04,
            neutral_margin: 0.04,
            origin: Instant::now(),
            state: Mutex::new(IntuitionState::default()),
            looking: Mutex::new(()),
        }
    }

    pub fn with_cooldown(mut self, secs: f64) -> Self {
        self.cooldown_seconds = secs;
        self
    }

    pub fn with_thresholds(
        mut self,
        min_score: Option<f64>,
        min_margin: f64,
        neutral_margin: f64,
    ) -> Self {
        self.explicit_min_score = min_score;
        self.min_margin = min_margin;
        self.neutral_margin = neutral_margin;
        self
    }

    pub fn min_score(&self) -> f64 {
        if let Some(s) = self.explicit_min_score {
            return s;
        }
        let name = self
            .embedder
            .as_ref()
            .map(|e| e.name().to_lowercase())
            .unwrap_or_default();
        if name.contains("embeddinggemma") {
            0.83
        } else {
            0.55
        }
    }

    fn mono_now(&self, override_now: Option<f64>) -> f64 {
        override_now.unwrap_or_else(|| self.origin.elapsed().as_secs_f64())
    }

    fn ready_embedder(&self) -> Option<&Arc<dyn IntuitionEmbedder>> {
        self.embedder.as_ref().filter(|e| e.available() && e.ready())
    }

    pub fn prepare_input(&self) -> anyhow::Result<()> {
        let embedder = self.ready_embedder().ok_or_else(|| {
            anyhow::anyhow!(
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindEmbedNotReady)
            )
        })?;
        Self::ensure_prototypes(&mut self.state.lock(), embedder.as_ref())
    }

    fn ensure_prototypes(st: &mut IntuitionState, emb: &dyn IntuitionEmbedder) -> anyhow::Result<()> {
        if st.proto_mat.is_some() {
            return Ok(());
        }
        let mut texts = Vec::new();
        let protos_spec = prototypes();
        let mut edges = Vec::with_capacity(protos_spec.len() + 1);
        edges.push(0usize);
        for spec in protos_spec {
            for &p in spec.phrases {
                texts.push(p.to_string());
            }
            edges.push(texts.len());
        }
        let neutral_start = texts.len();
        for &n in neutral_anchors() {
            texts.push(n.to_string());
        }
        let action_start=texts.len();
        for (_,examples) in immediate_examples() {
            texts.extend(examples.iter().map(|s|s.to_string()));
        }
        let sync_query_start = texts.len();
        texts.extend(SYNC_QUERY_PROTOTYPES.iter().map(|s| (*s).to_string()));
        let vecs = emb.embed_classify(&texts)?;
        if vecs.len() != texts.len() || vecs.iter().any(|v| !valid_embedding(v, vecs[0].len())) {
            anyhow::bail!("invalid intuition prototype embeddings");
        }
        let mut protos = Vec::with_capacity(protos_spec.len());
        for w in edges.windows(2) {
            protos.push(unit(&mean_vec(&vecs[w[0]..w[1]])));
        }
        let neutral: Vec<Vec<f32>> = vecs[neutral_start..action_start].iter().map(|v| unit(v)).collect();
        let mut ordinary=vecs[neutral_start..action_start].to_vec();
        let mut groups=Vec::new();
        let mut index=action_start;
        for &(label,examples) in immediate_examples() {
            let end=index+examples.len();
            if label==Immediate::Other{
                ordinary.extend_from_slice(&vecs[index..end]);
            }else{
                groups.push(TemplateGroup::new(label,&vecs[index..end]));
            }
            index=end;
        }
        groups.push(TemplateGroup::new(Immediate::Other,&ordinary));
        st.input_groups=groups;
        st.sync_query_group = Some(TemplateGroup::new(
            Immediate::Other,
            &vecs[sync_query_start..],
        ));

        st.proto_names = protos_spec.iter().map(|p| p.name).collect();
        st.proto_mat = Some(protos);
        st.neutral_mat = Some(neutral);

        Ok(())
    }

    fn ensure_seeing(st: &mut IntuitionState, emb: &dyn IntuitionEmbedder) -> anyhow::Result<()> {
        if st.seeing.is_some() {
            return Ok(());
        }
        let mut sentences = Vec::new();
        let protos_spec = prototypes();
        let mut edges = Vec::with_capacity(protos_spec.len() + 1);
        edges.push(0usize);
        for spec in protos_spec {
            for &p in spec.phrases {
                sentences.push(p.to_string());
            }
            edges.push(sentences.len());
        }
        let anchor_start = sentences.len();
        for &n in neutral_anchors() {
            sentences.push(n.to_string());
        }
        for &s in screen_anchors() {
            sentences.push(s.to_string());
        }
        let vecs = emb.embed_documents(&sentences)?;
        if vecs.len() < sentences.len() {
            anyhow::bail!("embedder returned fewer document vectors than requested");
        }
        let mut raw_protos = Vec::with_capacity(protos_spec.len());
        for w in edges.windows(2) {
            raw_protos.push(mean_vec(&vecs[w[0]..w[1]]));
        }
        let middle = mean_vec(&raw_protos);
        let protos: Vec<Vec<f32>> = raw_protos.iter().map(|p| unit(&sub_vec(p, &middle))).collect();
        let neutral: Vec<Vec<f32>> = vecs[anchor_start..]
            .iter()
            .map(|n| unit(&sub_vec(n, &middle)))
            .collect();

        let plain = match emb.plain_image_mean() {
            Some(res) => res?,
            None => {
                let mut plain_vecs = Vec::new();
                for img in plain_calibration_images() {
                    plain_vecs.push(emb.embed_image(&img)?);
                }
                mean_vec(&plain_vecs)
            }
        };

        st.seeing = Some(SeeingCache {
            plain,
            protos,
            neutral,
        });
        Ok(())
    }

    fn rank_vector(q: &RankVectorQuery<'_>) -> Option<FeelingMatch> {
        if q.protos.is_empty() || q.names.len() != q.protos.len() {
            return None;
        }
        let u = unit(q.vec);
        let mut ranked: Vec<(usize, f64)> = q
            .protos
            .iter()
            .enumerate()
            .map(|(i, p)| (i, dot(p, &u)))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (top_idx, top_score) = ranked[0];
        let second_score = ranked.get(1).map(|x| x.1).unwrap_or(0.0);
        let gap = top_score - second_score;
        let neutral_max = q
            .neutral
            .iter()
            .map(|n| dot(n, &u))
            .fold(f64::NEG_INFINITY, f64::max);
        let neutral_max = if neutral_max.is_finite() {
            neutral_max
        } else {
            0.0
        };

        if top_score < q.min_score || gap < q.min_margin || top_score - neutral_max < q.neutral_margin {
            return None;
        }
        let spec = &prototypes()[top_idx];
        if !permits_feeling(spec.feeling, q.foreground, q.text) {
            if gap < q.min_margin + 0.06 || top_score - neutral_max < q.neutral_margin + 0.07 {
                return None;
            }
        }
        Some(FeelingMatch {
            prototype: spec.name.to_string(),
            feeling: spec.feeling.to_string(),
            strength: spec.strength,
            score: (top_score * 10000.0).round() / 10000.0,
            margin: (gap * 10000.0).round() / 10000.0,
        })
    }

    pub fn observe_input(&self, text:&str, foreground:&str) -> InputReading {
        self.observe_in(text,foreground,"")
    }

    pub fn needs_sync_query(&self, text: &str, foreground: &str) -> bool {
        self.observe_input(text, foreground).needs_sync_query()
    }

    pub fn observe_in(&self, text: &str, foreground: &str, context: &str) -> InputReading {
        self.read_input(text, foreground, context).unwrap_or_default()
    }

    fn read_input(&self, text:&str, foreground:&str,context:&str) -> Option<InputReading> {
        if !text.chars().any(char::is_alphanumeric) {return None;}
        let emb=self.ready_embedder()?;
        let mut st=self.state.lock();
        Self::ensure_prototypes(&mut st,emb.as_ref()).ok()?;
        let vecs=emb.embed_classify(&[text.to_string()]).ok()?;
        let [vec]=vecs.as_slice()else{return None};
        if !valid_embedding(vec,st.input_groups.first()?.center.len()){return None;}
        let u=unit(vec);
        let mut ranked:Vec<_>=st.input_groups.iter().map(|group|(group.kind,group.score(&u))).collect();
        ranked.sort_by(|a,b|b.1.total_cmp(&a.1));
        let original=self.decide(&ranked);
        let invalidate=st.feedback.iter().any(|f|f.confirmed>=2 && f.same(&u,context,original));
        let action=if invalidate{Immediate::Other}else{original};
        let sync_query = action == Immediate::Calculate
            || st.sync_query_group.as_ref().is_some_and(|grp| {
                let score = grp.score(&u);
                let best_other = ranked
                    .iter()
                    .filter(|(k, _)| *k != Immediate::Calculate)
                    .map(|(_, s)| *s)
                    .fold(f64::NEG_INFINITY, f64::max);
                let margin = (0.12 * (1.0 - score)).max(0.01);
                score >= self.min_score() && (score - best_other) >= margin
            });

        let feeling = Self::rank_vector(&RankVectorQuery {
            names: &st.proto_names,
            protos: st.proto_mat.as_deref()?,
            neutral: st.neutral_mat.as_deref()?,
            vec,
            min_score: self.min_score(),
            min_margin: self.min_margin,
            neutral_margin: self.neutral_margin,
            foreground,
            text,
        });
        Some(InputReading{action,sync_query,feeling,vector:u,context:context.into(),original})
    }

    /// A task label must beat quotes, hypotheticals, and other tasks by the required margin before being accepted.
    fn decide(&self, ranked: &[(Immediate, f64)]) -> Immediate {
        let margin = |score: f64| (0.12 * (1. - score)).max(0.01);
        let (task, best) = ranked[0];
        let gap = best - ranked[1].1;
        if best >= self.min_score() && gap >= margin(best) { task } else { Immediate::Other }
    }

    pub fn apply_input_feeling(&self, reading: &InputReading, emotions: &Emotions, event: i64, now: f64) {
        if let Some(hit) = &reading.feeling {
            emotions.preview_input(event, &hit.feeling, hit.strength, now);
        }
    }

    /// Two independent negative confirmations for the same situation and input may suppress ordinary tasks. Never adds actions or changes protection signals.
    pub fn calibrate(&self,id:i64,reading:&InputReading,actual:Immediate){
        if reading.vector.is_empty() || matches!(reading.original,Immediate::Other|Immediate::CancelBedtime){return;}
        let mut st=self.state.lock();
        let existing=st.feedback.iter().position(|f|f.same(&reading.vector,&reading.context,reading.original));
        let count=if let Some(index)=existing{
            if st.feedback[index].event>=id{return;}
            st.feedback.remove(index).unwrap().confirmed
        }else{0};
        let confirmed=if actual==reading.original {0}else{count.saturating_add(1)};
        if st.feedback.len()>=32{st.feedback.pop_front();}
        st.feedback.push_back(InputFeedback{event:id,vector:reading.vector.clone(),context:reading.context.clone(),original:reading.original,confirmed});
    }

    pub fn match_text(&self, text: &str, foreground: &str) -> Option<FeelingMatch> {
        self.match_texts(&[text], foreground).ok()?.pop()?
    }

    /// Score a window without firing impulses again when the same scene is re-ranked.
    pub fn match_texts(&self, texts: &[&str], foreground: &str) -> anyhow::Result<Vec<Option<FeelingMatch>>> {
        let mut out = (0..texts.len()).map(|_| None).collect::<Vec<_>>();
        let Some(emb) = self.ready_embedder() else { return Ok(out) };
        let mut indices = Vec::new();
        let mut batch = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let clean = text.trim();
            if clean.chars().any(|c| c.is_alphanumeric()) {
                indices.push(i);
                batch.push(clean.chars().take(300).collect::<String>());
            }
        }
        if batch.is_empty() {
            return Ok(out);
        }
        let vectors = emb.embed_classify(&batch)?;
        anyhow::ensure!(vectors.len() == batch.len(), "Incomplete intuition embedding batch");
        let mut st = self.state.lock();
        Self::ensure_prototypes(&mut st, emb.as_ref())?;
        let Some(protos) = st.proto_mat.as_deref() else { return Ok(out) };
        let neutral = st.neutral_mat.as_deref().unwrap_or(&[]);
        for (i, vec) in indices.into_iter().zip(vectors) {
            out[i] = Self::rank_vector(&RankVectorQuery {
                names: &st.proto_names,
                protos,
                neutral,
                vec: &vec,
                min_score: self.min_score(),
                min_margin: self.min_margin,
                neutral_margin: self.neutral_margin,
                foreground,
                text: texts[i].trim(),
            });
        }
        Ok(out)
    }

    pub fn match_sound_vector(&self, vec: &[f32], foreground: &str) -> Option<FeelingMatch> {
        if vec.is_empty() {
            return None;
        }
        let emb = self.ready_embedder()?;
        let mut st = self.state.lock();
        Self::ensure_prototypes(&mut st, emb.as_ref()).ok()?;
        let protos = st.proto_mat.as_deref()?;
        let neutral = st.neutral_mat.as_deref().unwrap_or(&[]);
        Self::rank_vector(&RankVectorQuery {
            names: &st.proto_names,
            protos,
            neutral,
            vec,
            min_score: self.min_score(),
            min_margin: self.min_margin,
            neutral_margin: self.neutral_margin,
            foreground,
            text: "",
        })
    }

    pub fn match_audio(&self, audio_bytes: &[u8], foreground: &str) -> Option<FeelingMatch> {
        if audio_bytes.is_empty() {
            return None;
        }
        let emb = self.ready_embedder()?;
        if !emb.supports_audio() {
            return None;
        }
        let vec = emb.embed_audio(audio_bytes).ok()?;
        self.match_sound_vector(&vec, foreground)
    }

    pub fn match_image(
        &self,
        image_bytes: &[u8],
        foreground: &str,
        screen_at: Option<f64>,
    ) -> Option<FeelingMatch> {
        if image_bytes.is_empty() {
            return None;
        }
        let emb = self.ready_embedder()?;
        if !emb.supports_multimodal() {
            return None;
        }
        let vec = emb.embed_image(image_bytes).ok()?;
        if let Some(ts) = screen_at {
            let mut st = self.state.lock();
            if st.screen_vector.as_ref().is_some_and(|(at, _)| *at > ts) {
                return None;
            }
            st.screen_vector = Some((ts, vec.clone()));
        }
        self.match_image_vector(&vec, foreground)
    }

    pub fn match_image_vector(&self, vec: &[f32], foreground: &str) -> Option<FeelingMatch> {
        let emb = self.ready_embedder()?;
        let mut st = self.state.lock();
        Self::ensure_prototypes(&mut st, emb.as_ref()).ok()?;
        Self::ensure_seeing(&mut st, emb.as_ref()).ok()?;
        let seeing = st.seeing.as_ref()?;
        let centered = unit(&sub_vec(vec, &seeing.plain));
        Self::rank_vector(&RankVectorQuery {
            names: &st.proto_names,
            protos: &seeing.protos,
            neutral: &seeing.neutral,
            vec: &centered,
            min_score: SEEING_MIN_SCORE,
            min_margin: SEEING_MIN_MARGIN,
            neutral_margin: SEEING_NEUTRAL_MARGIN,
            foreground,
            text: "",
        })
    }

    pub fn image_scores(&self, vec: &[f32]) -> Vec<(String, f64)> {
        let Some(emb) = self.ready_embedder() else {
            return Vec::new();
        };
        let mut st = self.state.lock();
        if Self::ensure_prototypes(&mut st, emb.as_ref()).is_err()
            || Self::ensure_seeing(&mut st, emb.as_ref()).is_err()
        {
            return Vec::new();
        }
        let Some(seeing) = st.seeing.as_ref() else {
            return Vec::new();
        };
        let centered = unit(&sub_vec(vec, &seeing.plain));
        let mut scored: Vec<(String, f64)> = st
            .proto_names
            .iter()
            .zip(seeing.protos.iter())
            .map(|(&name, p)| (name.to_string(), dot(p, &centered)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
    }

    pub fn screen_vectors(&self, now_mono: Option<f64>) -> Vec<Vec<f32>> {
        let t = self.mono_now(now_mono);
        let st = self.state.lock();
        match &st.screen_vector {
            Some((at, v)) if (0.0..SCREEN_VECTOR_TTL).contains(&(t - *at)) => vec![v.clone()],
            _ => Vec::new(),
        }
    }

    pub fn local_audio_vectors(&self, now: f64, filter: AudioVectorFilter) -> Vec<Vec<f32>> {
        let st = self.state.lock();
        st.audio_vectors
            .iter()
            .zip([filter.mic, filter.system])
            .filter_map(|(slot, enabled)| {
                let (at, vector) = slot.as_ref()?;
                (enabled && (0.0..SCREEN_VECTOR_TTL).contains(&(now - at))).then(|| vector.clone())
            })
            .collect()
    }

    pub fn clear_system_audio(&self) {
        self.state.lock().audio_vectors[1] = None;
    }

    pub fn clear_screen(&self) {
        let mut st = self.state.lock();
        st.screen_vector = None;
        st.seen_at = -1e9;
    }

    /// Mobile keeps one temporary frame embedding and one owner voice embedding per session. Raw pixels and audio are not stored in memory.
    pub fn phone_sample(
        &self,
        session: &str,
        at: f64,
        sample: &[u8],
        camera: bool,
        valid: impl Fn() -> bool,
    ) -> bool {
        if sample.is_empty() || session.is_empty() || !at.is_finite() || !valid() {
            return false;
        }
        let Some(emb) = self.ready_embedder() else {
            return false;
        };
        let raw = if camera && emb.supports_multimodal() {
            emb.embed_image(sample)
        } else if !camera && emb.supports_audio() {
            emb.embed_audio(sample)
        } else {
            return false;
        };
        let Ok(vector) = raw else {
            return false;
        };
        if vector.is_empty() || !valid_embedding(&vector, vector.len()) || !valid() {
            return false;
        }
        let mut st = self.state.lock();
        let slot = &mut st.phone_vectors[camera as usize];
        if slot.as_ref().is_some_and(|(_, t, _)| *t > at) {
            return false;
        }
        *slot = Some((session.into(), at, vector));
        true
    }

    pub fn phone_vectors(&self, session: &str, now: f64, filter: PhoneVectorFilter) -> Vec<Vec<f32>> {
        let st = self.state.lock();
        st.phone_vectors
            .iter()
            .zip([filter.mic, filter.camera])
            .filter_map(|(slot, enabled)| {
                let (device, at, vector) = slot.as_ref()?;
                (enabled
                    && !session.is_empty()
                    && device == session
                    && (0.0..SCREEN_VECTOR_TTL).contains(&(now - at)))
                .then(|| vector.clone())
            })
            .collect()
    }

    pub fn clear_vectors(&self) {
        let mut st = self.state.lock();
        st.audio_vectors = [None, None];
        st.screen_vector = None;
        st.seen_at = -1e9;
        st.phone_vectors = [None, None];
        st.feedback.clear();
    }

    fn apply_match(
        &self,
        hit: Option<FeelingMatch>,
        now_mono: Option<f64>,
        background: bool,
        emotions_override: Option<&Emotions>,
        at: Option<f64>,
    ) -> Option<FeelingMatch> {
        let hit = hit?;
        let t = self.mono_now(now_mono);
        let cooldown = if background {
            BACKGROUND_COOLDOWN
        } else {
            self.cooldown_seconds
        };
        let key = (background, hit.feeling.clone());
        {
            let mut st = self.state.lock();
            let last = st.last_fired.get(&key).copied().unwrap_or(-1e9);
            if t - last < cooldown {
                return None;
            }
            if emotions_override.is_none() {
                st.last_fired.insert(key, t);
            }
        }
        let cap = if background { 0.24 } else { 0.45 };
        if let Some(target) = emotions_override.or(self.emotions.as_deref()) {
            target.feel_impulse(&hit.feeling, hit.strength, cap, at);
        }
        Some(hit)
    }

    pub fn react(
        &self,
        text: &str,
        foreground: &str,
        now_mono: Option<f64>,
        emotions_override: Option<&Emotions>,
        at: Option<f64>,
    ) -> Option<FeelingMatch> {
        let hit = self.match_text(text, foreground);
        self.apply_match(hit, now_mono, false, emotions_override, at)
    }

    pub fn thought_feeling(&self, text: &str) -> String {
        match self.match_text(text, "") {
            Some(hit) if hit.margin >= self.min_margin + 0.03 => hit.feeling,
            _ => String::new(),
        }
    }

    pub fn react_background(
        &self,
        text: &str,
        foreground: &str,
        now_mono: Option<f64>,
        emotions_override: Option<&Emotions>,
        at: Option<f64>,
    ) -> Option<FeelingMatch> {
        let hit = self.match_text(text, foreground)?;
        if !background_feelings().contains(&hit.feeling.as_str()) {
            return None;
        }
        self.apply_match(Some(hit), now_mono, true, emotions_override, at)
    }

    pub fn react_image(
        &self,
        image_bytes: &[u8],
        foreground: &str,
        now_mono: Option<f64>,
        direct: bool,
    ) -> Option<FeelingMatch> {
        let t = self.mono_now(now_mono);
        let _look_guard = if direct {
            self.looking.lock()
        } else {
            if t - self.state.lock().seen_at < SEE_EVERY {
                return None;
            }
            self.looking.try_lock()?
        };
        self.state.lock().seen_at = t;
        let hit = self.match_image(image_bytes, foreground, if direct { None } else { Some(t) });
        self.apply_match(hit, Some(t), false, None, None)
    }

    pub fn react_image_vector(
        &self,
        vec: &[f32],
        foreground: &str,
        now_mono: Option<f64>,
    ) -> Option<FeelingMatch> {
        let hit = self.match_image_vector(vec, foreground);
        self.apply_match(hit, now_mono, false, None, None)
    }

    pub fn react_audio(
        &self,
        audio_bytes: &[u8],
        foreground: &str,
        now_mono: Option<f64>,
        background: bool,
    ) -> Option<FeelingMatch> {
        let emb = self.ready_embedder()?;
        if !emb.supports_audio() || audio_bytes.is_empty() { return None; }
        let vec = emb.embed_audio(audio_bytes).ok()?;
        let t = self.mono_now(now_mono);
        self.state.lock().audio_vectors[background as usize] = Some((t, vec.clone()));
        let hit = self.match_sound_vector(&vec, foreground)?;
        if background && !background_feelings().contains(&hit.feeling.as_str()) {
            return None;
        }
        self.apply_match(Some(hit), now_mono, background, None, now_mono)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Database;
    use crate::emotions::Leanings;

    /// Deterministic fake multimodal embedder (dim = 14: 12 prototypes + neutral + bias axis).
    struct FakeEmbedder {
        model_name: String,
    }

    impl FakeEmbedder {
        fn new(name: &str) -> Self {
            Self {
                model_name: name.to_string(),
            }
        }

        fn classify_text(text: &str) -> Vec<f32> {
            let mut v = vec![0.0f32; 19];
            if text == "WEAK_WORK_FEAR" {
                v[0] = 0.86;
                v[17] = 0.78;
                return unit(&v);
            }
            if text == "AMBIVALENT_MIX" {
                v[0] = 0.71;
                v[1] = 0.70;
                return unit(&v);
            }
            if let Some(rest) = text.strip_prefix("PROBE_") {
                if let Ok(idx) = rest.parse::<usize>() {
                    if idx < v.len() {
                        v[idx] = 1.0;
                        return unit(&v);
                    }
                }
            }
            for (idx, proto) in prototypes().iter().enumerate() {
                if idx < 16 && proto.phrases.iter().any(|p| *p == text) {
                    v[idx] = 1.0;
                    return unit(&v);
                }
            }
            v[17] = 1.0;
            unit(&v)
        }
    }

    impl IntuitionEmbedder for FakeEmbedder {
        fn name(&self) -> &str {
            &self.model_name
        }

        fn supports_multimodal(&self) -> bool {
            true
        }

        fn supports_audio(&self) -> bool {
            true
        }

        fn embed_similarity(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|t| Self::classify_text(t)).collect())
        }

        fn embed_image(&self, image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
            // Simulate modality gap: every image shares a strong bias on dim 18
            let mut v = vec![0.0f32; 19];
            v[18] = 2.0;
            if image_bytes == b"IMG_SPIDER" {
                v[0] = 1.0;
            } else if image_bytes == b"IMG_COZY_BED" {
                v[3] = 1.0;
            } else if image_bytes == b"IMG_DESKTOP" {
                v[17] = 1.0;
            }
            Ok(unit(&v))
        }

        fn embed_audio(&self, audio_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
            let mut v = vec![0.0f32; 19];
            if audio_bytes == b"AUDIO_RAIN" {
                v[4] = 1.0;
            } else if audio_bytes == b"AUDIO_ALARM" {
                v[2] = 1.0;
            } else {
                v[17] = 1.0;
            }
            Ok(unit(&v))
        }
    }

    fn make_emotions() -> Arc<Emotions> {
        let db = Arc::new(Database::open(":memory:").unwrap());
        Arc::new(Emotions::new(
            db,
            Arc::new(|| true),
            Arc::new(Leanings::default),
        ))
    }

    #[test]
    fn mobile_and_desktop_vectors_cannot_substitute_for_one_another() {
        let sense = SensoryIntuition::new(Some(Arc::new(FakeEmbedder::new("fake"))), None);
        let _ = sense.match_image(b"IMG_DESKTOP", "app", Some(100.));
        assert!(sense.phone_sample("p1", 100., b"IMG_SPIDER", true, || true));
        assert!(sense.phone_sample("p1", 100., b"AUDIO_RAIN", false, || true));
        assert!(!sense.phone_sample("p1", 99., b"IMG_COZY_BED", true, || true));
        let both = PhoneVectorFilter { mic: true, camera: true };
        let mic_only = PhoneVectorFilter { mic: true, camera: false };
        let cam_only = PhoneVectorFilter { mic: false, camera: true };
        let none = PhoneVectorFilter::default();
        assert_eq!(sense.phone_vectors("p1", 102., both).len(), 2);
        assert_eq!(sense.phone_vectors("p1", 102., mic_only).len(), 1);
        assert!(sense.phone_vectors("p1", 102., none).is_empty());
        assert!(sense.phone_vectors("p2", 102., both).is_empty());
        assert!(sense.phone_vectors("p1", 150., both).is_empty());
        assert_ne!(sense.phone_vectors("p1", 102., cam_only), sense.screen_vectors(Some(102.)));
        sense.clear_screen();
        assert!(sense.screen_vectors(Some(102.)).is_empty());
        assert_eq!(sense.phone_vectors("p1", 102., both).len(), 2);
        sense.clear_vectors();
        assert!(!sense.phone_sample("p1", 101., b"IMG_SPIDER", true, || false));
        assert!(sense.phone_vectors("p1", 102., both).is_empty());
    }

    #[test]
    fn task_decision_needs_threshold_and_margin() {
        let i = SensoryIntuition::new(None, None);
        let cancel = Immediate::CancelBedtime;
        let ordinary = Immediate::Other;
        assert_eq!(i.decide(&[(cancel, 0.96), (ordinary, 0.4)]), cancel);
        assert_eq!(i.decide(&[(ordinary, 0.94), (cancel, 0.89)]), ordinary);
        assert_eq!(i.decide(&[(cancel, 0.94), (Immediate::Screen, 0.93)]), ordinary);
        assert_eq!(i.decide(&[(Immediate::Screen, 0.3), (ordinary, 0.2)]), ordinary);
    }

    #[test]
    fn test_text_match_and_emotion_impulse() {
        let emo = make_emotions();
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeEmbedder::new("fake-mini"));
        let int = SensoryIntuition::new(Some(emb), Some(Arc::clone(&emo)));
        let now_ts = 1_770_000_000.0;

        let hit = int
            .react("PROBE_4", "Bilibili", Some(10.0), None, Some(now_ts))
            .expect("should match calm_nature");
        assert_eq!(hit.prototype, "calm_nature");
        assert_eq!(hit.feeling, "relaxed");
        assert!(emo.values(Some(now_ts))["relaxed"] >= 0.34);

        // Cooldown guard blocks immediate repeat of same feeling
        let blocked = int.react("PROBE_4", "Bilibili", Some(20.0), None, Some(now_ts));
        assert!(blocked.is_none());

        // After cooldown (90s), fires again
        let again = int.react("PROBE_4", "Bilibili", Some(110.0), None, Some(now_ts));
        assert!(again.is_some());
    }

    #[test]
    fn test_anti_false_trigger_guards() {
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeEmbedder::new("embeddinggemma-2"));
        let int = SensoryIntuition::new(Some(emb), None);
        assert!((int.min_score() - 0.83).abs() < 1e-6);

        // Neutral desktop text rejected (guard 3)
        assert!(int.match_text("PROBE_17", "terminal").is_none());

        // Small top-1 vs top-2 margin rejected (guard 2)
        assert!(int.match_text("AMBIVALENT_MIX", "browser").is_none());

        // Guard 4: work foreground enforces stricter vector margin (zero NL regexes)
        assert!(int.match_text("WEAK_WORK_FEAR", "code.exe").is_none());
        assert!(int.match_text("PROBE_0", "code.exe").is_some());
        // Non-sensitive feeling is allowed even in code.exe
        assert!(int.match_text("PROBE_4", "code.exe").is_some());
        assert_eq!(int.observe_input("...", "").action, Immediate::Other);
        assert!(SensoryIntuition::new(None, None).observe_input("hold still", "").feeling.is_none());
    }

    #[test]
    fn test_background_and_thought_feeling() {
        let emo = make_emotions();
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeEmbedder::new("fake-mini"));
        let int = SensoryIntuition::new(Some(emb), Some(Arc::clone(&emo)));
        let now_ts = 1_770_000_000.0;

        // Non-background feeling ("scared") ignored by react_background
        assert!(int.react_background("PROBE_0", "game", Some(10.0), None, Some(now_ts)).is_none());

        // Background feeling ("relaxed") capped at 0.24
        let bg = int
            .react_background("PROBE_4", "desktop", Some(10.0), None, Some(now_ts))
            .expect("background relax");
        assert_eq!(bg.feeling, "relaxed");
        assert!((emo.values(Some(now_ts))["relaxed"] - 0.24).abs() < 1e-3);

        // thought_feeling extracts clear ASCII FeelingId
        assert_eq!(int.thought_feeling("PROBE_8"), "worried");
        assert_eq!(int.thought_feeling("PROBE_17"), "");
    }

    #[test]
    fn test_multimodal_image_and_audio_intuition() {
        let emo = make_emotions();
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeEmbedder::new("fake-mm"));
        let int = SensoryIntuition::new(Some(emb), Some(Arc::clone(&emo)));

        // Modality-gap centering allows spider image to match fear_bug
        let img_hit = int
            .react_image(b"IMG_SPIDER", "Game.exe", Some(100.0), false)
            .expect("spider image should match");
        assert_eq!(img_hit.prototype, "fear_bug");
        assert_eq!(img_hit.feeling, "scared");

        // Screen vector cached within TTL
        assert_eq!(int.screen_vectors(Some(110.0)).len(), 1);
        assert!(int.screen_vectors(Some(140.0)).is_empty());

        // SEE_EVERY (8s) throttles non-direct frames
        assert!(int.react_image(b"IMG_COZY_BED", "Game.exe", Some(103.0), false).is_none());
        // Direct call bypasses SEE_EVERY
        let bed_hit = int
            .react_image(b"IMG_COZY_BED", "Game.exe", Some(103.0), true)
            .expect("direct bed image should match");
        assert_eq!(bed_hit.feeling, "relaxed");

        // Neutral desktop image rejected
        assert!(int.match_image(b"IMG_DESKTOP", "Desktop", None).is_none());

        // Audio/sound intuition
        let rain_hit = int
            .react_audio(b"AUDIO_RAIN", "Desktop", Some(200.0), true)
            .expect("rain audio should match background relax");
        assert_eq!(rain_hit.feeling, "relaxed");
        // Alarm audio is not a background feeling -> blocked in background mode, allowed in foreground
        assert!(int.react_audio(b"AUDIO_ALARM", "Desktop", Some(200.0), true).is_none());
        let alarm_hit = int
            .react_audio(b"AUDIO_ALARM", "Desktop", Some(200.0), false)
            .expect("alarm audio should match foreground");
        assert_eq!(alarm_hit.feeling, "anxious");
    }

    #[test]
    fn test_sensory_prototypes_and_guards() {
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeEmbedder::new("fake-mini"));
        let int = SensoryIntuition::new(Some(emb), None);

        // Sigh / sustained high HR -> worry ("worried")
        let sigh = int.match_text("PROBE_8", "Desktop").expect("sigh should match worry");
        assert_eq!(sigh.feeling, "worried");

        // Gentle warm cue -> happy ("happy")
        let warm = int.match_text("PROBE_5", "Mobile").expect("warm cue should match happy");
        assert_eq!(warm.feeling, "happy");

        // Heart rate spike -> anxious ("anxious"), strong semantic match still works across foregrounds
        let hr = int.match_text("PROBE_2", "Game.exe").expect("hr spike should match anxious");
        assert_eq!(hr.feeling, "anxious");
    }
}
