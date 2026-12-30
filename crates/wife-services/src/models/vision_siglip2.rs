//! Layer 0 (`models/vision_siglip2`): Pure CPU ONNX `SigLIP2` visual semantic embedder (0 VRAM).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use wife_core::cpu_topology::CpuLane;
use wife_infer::onnx_simd::{NativeOnnxSession, OnnxInput};
use wife_mind::intuition::unit;

use crate::models::downloader::catalog_entry;
use crate::models::rgb_frame::RgbFrame;
use crate::models::traits::MultimodalEmbedder;

#[derive(Debug, Clone)]
pub struct Siglip2Prompt {
    pub label: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Siglip2SemanticTag {
    pub label: String,
    pub prompt: String,
    /// Calibrated SigLIP2 probability `sigmoid(logit)` in `[0.0, 1.0]`.
    pub score: f32,
    /// Raw SigLIP2 `logits_per_image` score.
    pub logit: f32,
}

#[derive(Debug, Clone)]
pub struct Siglip2GlanceOutput {
    pub embedding: Vec<f32>,
    pub semantic_tags: Vec<Siglip2SemanticTag>,
}

/// Pure-Rust HuggingFace BPE tokenizer for SigLIP2 `tokenizer.json` (SentencePiece space `U+2581`).
struct Siglip2Tokenizer {
    vocab: HashMap<String, i64>,
    merges: HashMap<(String, String), usize>,
    pad_id: i64,
    eos_id: i64,
    unk_id: i64,
    spm_space: String,
}

impl Siglip2Tokenizer {
    fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read SigLIP2 tokenizer {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let vocab_obj = val
            .pointer("/model/vocab")
            .and_then(|v| v.as_object())
            .context("SigLIP2 tokenizer.json missing model.vocab")?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            if let Some(id) = v.as_i64() {
                vocab.insert(k.clone(), id);
            }
        }
        let mut merges = HashMap::new();
        if let Some(arr) = val.pointer("/model/merges").and_then(|v| v.as_array()) {
            merges.reserve(arr.len());
            for (rank, entry) in arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_owned(), b.to_owned()), rank);
                        }
                    }
                }
            }
        }
        let pad_id = vocab.get("<pad>").copied().unwrap_or(0);
        let eos_id = vocab.get("<eos>").copied().unwrap_or(1);
        let unk_id = vocab.get("<unk>").copied().unwrap_or(3);
        let spm_space = val
            .pointer("/normalizer/content")
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| char::from_u32(0x2581).unwrap().to_string());
        Ok(Self {
            vocab,
            merges,
            pad_id,
            eos_id,
            unk_id,
            spm_space,
        })
    }

    fn encode_one(&self, text: &str, max_len: usize) -> Vec<i64> {
        let max_len = max_len.max(2);
        let normalized = text.trim().to_ascii_lowercase().replace(' ', &self.spm_space);
        let mut pieces: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        while pieces.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..pieces.len() - 1 {
                if let Some(&rank) = self.merges.get(&(pieces[i].clone(), pieces[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(i) = best_idx else { break };
            let merged = format!("{}{}", pieces[i], pieces[i + 1]);
            pieces[i] = merged;
            pieces.remove(i + 1);
        }
        let mut ids = Vec::with_capacity(pieces.len() + 1);
        for p in pieces {
            if ids.len() + 1 >= max_len {
                break;
            }
            ids.push(self.vocab.get(&p).copied().unwrap_or(self.unk_id));
        }
        ids.push(self.eos_id);
        ids
    }

    /// Encode a batch of prompts padded to uniform sequence length (`<= max_len`).
    fn encode_batch(&self, prompts: &[Siglip2Prompt], max_len: usize) -> (usize, Vec<i64>) {
        let seqs: Vec<Vec<i64>> = prompts
            .iter()
            .map(|p| self.encode_one(&p.text, max_len))
            .collect();
        let seq_len = seqs.iter().map(Vec::len).max().unwrap_or(1).min(max_len.max(2));
        let mut flat = vec![self.pad_id; prompts.len() * seq_len];
        for (row, seq) in seqs.iter().enumerate() {
            let take = seq.len().min(seq_len);
            flat[row * seq_len..row * seq_len + take].copy_from_slice(&seq[..take]);
        }
        (seq_len, flat)
    }
}

#[derive(Debug, Clone)]
pub struct Siglip2Config {
    pub model_path: PathBuf,
    pub tokenizer_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub max_text_tokens: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub intra_threads: usize,
    pub prompts: Vec<Siglip2Prompt>,
}

fn default_siglip2_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(4, 8))
        .unwrap_or(4)
}

impl Siglip2Config {
    pub fn from_manifest(manifest_path: impl AsRef<Path>) -> Result<Self> {
        let path = manifest_path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read SigLIP2 manifest {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let rel_model = val
            .pointer("/model/path")
            .and_then(|v| v.as_str())
            .context("SigLIP2 manifest missing model.path")?;
        let model_path = parent.join(rel_model);
        let tokenizer_path = val
            .pointer("/tokenizer/path")
            .and_then(|v| v.as_str())
            .map(|rel| parent.join(rel))
            .filter(|p| p.is_file());
        let width = val
            .pointer("/input/width")
            .and_then(|v| v.as_u64())
            .unwrap_or(224) as u32;
        let height = val
            .pointer("/input/height")
            .and_then(|v| v.as_u64())
            .unwrap_or(224) as u32;
        let max_text_tokens = val
            .pointer("/input/max_text_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let parse_rgb = |ptr: &str, default: [f32; 3]| -> [f32; 3] {
            val.pointer(ptr)
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(default[0] as f64) as f32,
                        a[1].as_f64().unwrap_or(default[1] as f64) as f32,
                        a[2].as_f64().unwrap_or(default[2] as f64) as f32,
                    ]
                })
                .unwrap_or(default)
        };
        let prompts: Vec<Siglip2Prompt> = val
            .get("prompts")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        let label = item.get("label")?.as_str()?.trim().to_string();
                        let text = item.get("text")?.as_str()?.trim().to_string();
                        (!label.is_empty() && !text.is_empty())
                            .then_some(Siglip2Prompt { label, text })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            model_path,
            tokenizer_path,
            width,
            height,
            max_text_tokens,
            mean: parse_rgb("/input/normalization/mean", [0.5, 0.5, 0.5]),
            std: parse_rgb("/input/normalization/std", [0.5, 0.5, 0.5]),
            intra_threads: default_siglip2_threads(),
            prompts,
        })
    }

    pub fn from_onnx_path(model_path: PathBuf) -> Self {
        let tokenizer_path = model_path
            .parent()
            .map(|p| p.join("tokenizer.json"))
            .filter(|p| p.is_file());
        Self {
            model_path,
            tokenizer_path,
            width: 224,
            height: 224,
            max_text_tokens: 64,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            intra_threads: default_siglip2_threads(),
            prompts: Vec::new(),
        }
    }

    /// Discover SigLIP2 strictly from `WIFE_SIGLIP2_MANIFEST` or `resources/model_catalog.json`
    /// (`slot == "vision_semantic"`, zero hardcoded commit SHAs or paths).
    pub fn default_discovered_in(home: &wife_core::home::AppHome) -> Option<Self> {
        if let Ok(p) = std::env::var("WIFE_SIGLIP2_MANIFEST") {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                if let Ok(cfg) = Self::from_manifest(&pb) {
                    return Some(cfg);
                }
            }
        }
        let entry = catalog_entry("vision_semantic")?;
        let base_rel = PathBuf::from(&entry.rel_dir);
        if let Some(manifest_name) = entry.managed_manifest.as_deref() {
            let manifest_rel = base_rel.join(manifest_name);
            if let Some(candidate) = home.find_model_path(&manifest_rel) {
                if let Ok(cfg) = Self::from_manifest(&candidate) {
                    return Some(cfg);
                }
            }
        }
        let onnx_file = entry
            .files
            .iter()
            .find(|f| f.rel_path.to_ascii_lowercase().ends_with(".onnx"))?;
        let tok_file = entry
            .files
            .iter()
            .find(|f| f.rel_path.to_ascii_lowercase().ends_with("tokenizer.json"))?;
        let onnx_path = home.find_model_path(&base_rel.join(&onnx_file.rel_path))?;
        let tok_path = home.find_model_path(&base_rel.join(&tok_file.rel_path))?;
        if onnx_path.is_file() && tok_path.is_file() {
            let mut cfg = Self::from_onnx_path(onnx_path);
            cfg.tokenizer_path = Some(tok_path);
            return Some(cfg);
        }
        None
    }
}

struct Siglip2CachedTextBank {
    /// Cached normalized `[N_prompts, dim]` text embeddings from the SigLIP2 text tower.
    text_embeds: Vec<Vec<f32>>,
    /// Exact affine calibration `logit = logit_scale * dot(img, txt) + logit_bias` recovered
    /// from the first dual-tower `logits_per_image` ONNX evaluation (zero drift vs full dual-tower).
    logit_scale: f32,
    logit_bias: f32,
}

struct Siglip2LoadedState {
    session: NativeOnnxSession,
    tokenizer: Option<Siglip2Tokenizer>,
    prompt_ids: Option<(usize, Vec<i64>)>,
    text_bank: Option<Siglip2CachedTextBank>,
}

fn fit_affine_scale_bias(dots: &[f32], logits: &[f32]) -> Option<(f32, f32)> {
    let n = dots.len().min(logits.len());
    if n < 2 {
        return None;
    }
    let mean_x = dots[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mean_y = logits[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        let dx = dots[i] as f64 - mean_x;
        let dy = logits[i] as f64 - mean_y;
        num += dx * dy;
        den += dx * dx;
    }
    if den < 1e-10 {
        return None;
    }
    let scale = (num / den) as f32;
    let bias = (mean_y - (num / den) * mean_x) as f32;
    (scale.is_finite() && scale > 0.0 && bias.is_finite()).then_some((scale, bias))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// CPU-only dual-tower ONNX SigLIP2 vision + zero-shot semantic tagger (0 VRAM, `<100 ms`).
/// Loads BOTH `vision_model` and `text_model` (`tokenizer.json`, `input_ids`, `text_embeds`,
/// `logits_per_image`), caching calibrated `text_embeds` after the first dual-tower evaluation.
pub struct Siglip2ImageEmbedder {
    config: Siglip2Config,
    state: Mutex<Option<Siglip2LoadedState>>,
}

impl Siglip2ImageEmbedder {
    pub fn new(config: Siglip2Config) -> Self {
        Self {
            config,
            state: Mutex::new(None),
        }
    }

    pub fn from_manifest(manifest_path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::new(Siglip2Config::from_manifest(manifest_path)?))
    }

    pub fn config(&self) -> &Siglip2Config {
        &self.config
    }

    pub fn is_available(&self) -> bool {
        self.config.model_path.is_file()
    }

    pub fn has_text_tower(&self) -> bool {
        self.config.tokenizer_path.as_ref().is_some_and(|p| p.is_file())
            && !self.config.prompts.is_empty()
    }

    pub fn is_loaded(&self) -> bool {
        self.state.lock().is_some()
    }

    pub fn unload(&self) {
        *self.state.lock() = None;
    }

    /// Preprocesses an RGB frame into normalized NCHW `f32` tensor `[1, 3, H, W]` (single-pass fused resize+normalize, zero intermediate clone).
    pub fn preprocess_nchw(&self, frame: &RgbFrame) -> Vec<f32> {
        frame.resize_normalize_nchw(
            self.config.width,
            self.config.height,
            false,
            self.config.mean,
            self.config.std,
        )
    }

    fn ensure_loaded(&self, slot: &mut Option<Siglip2LoadedState>) -> Result<()> {
        if slot.is_some() {
            return Ok(());
        }
        let session = crate::models::load_onnx_session(
            &self.config.model_path,
            CpuLane::Background,
            self.config.intra_threads,
        )?;
        let tokenizer = self
            .config
            .tokenizer_path
            .as_deref()
            .filter(|p| p.is_file())
            .and_then(|p| Siglip2Tokenizer::from_file(p).ok());
        let prompt_ids = tokenizer
            .as_ref()
            .filter(|_| !self.config.prompts.is_empty())
            .map(|tok| tok.encode_batch(&self.config.prompts, self.config.max_text_tokens));
        *slot = Some(Siglip2LoadedState {
            session,
            tokenizer,
            prompt_ids,
            text_bank: None,
        });
        Ok(())
    }

    fn build_tags(&self, logits: &[f32]) -> Vec<Siglip2SemanticTag> {
        let mut tags: Vec<Siglip2SemanticTag> = self
            .config
            .prompts
            .iter()
            .zip(logits.iter())
            .map(|(p, &logit)| Siglip2SemanticTag {
                label: p.label.clone(),
                prompt: p.text.clone(),
                score: sigmoid_f32(logit),
                logit,
            })
            .collect();
        tags.sort_by(|a, b| b.logit.total_cmp(&a.logit));
        tags
    }

    /// Runs dual-tower SigLIP2 inference returning BOTH unit-normalized `image_embeds` AND
    /// zero-shot `semantic_tags` scored from `logits_per_image` (calibrated `text_embeds` cached
    /// after the first dual-tower call so steady-state CPU latency stays `< 100 ms`).
    pub fn classify_frame(&self, frame: &RgbFrame) -> Result<Siglip2GlanceOutput> {
        if !self.is_available() {
            bail!(
                "SigLIP2 vision model unavailable at {}",
                self.config.model_path.display()
            );
        }
        let nchw = self.preprocess_nchw(frame);
        let mut guard = self.state.lock();
        self.ensure_loaded(&mut guard)?;
        let st = guard.as_mut().unwrap();
        let px_shape = [1i64, 3, self.config.height as i64, self.config.width as i64];

        // Steady-state fast path: reuse calibrated text_embeds + (logit_scale, logit_bias) and
        // run ONLY the vision tower (`image_embeds`), cutting CPU latency in half (<50 ms).
        if let Some(bank) = &st.text_bank {
            let inputs = [OnnxInput::SharedF32 {
                name: "pixel_values",
                data: Arc::new(nchw),
                shape: &px_shape,
            }];
            let outputs = st.session.run_f32_outputs(&inputs, &["image_embeds"])?;
            let raw = outputs.into_iter().next().unwrap_or_default();
            if raw.is_empty() {
                bail!("SigLIP2 vision tower returned empty image_embeds");
            }
            let img_emb = unit(&raw);
            let logits: Vec<f32> = bank
                .text_embeds
                .iter()
                .map(|te| {
                    let dot = wife_infer::cpu_simd::dot_f32_simd(&img_emb, te);
                    bank.logit_scale * dot + bank.logit_bias
                })
                .collect();
            return Ok(Siglip2GlanceOutput {
                embedding: img_emb,
                semantic_tags: self.build_tags(&logits),
            });
        }

        // Dual-tower pass: evaluate BOTH `pixel_values` AND `input_ids` -> `image_embeds`,
        // `text_embeds`, `logits_per_image`.
        if let Some((seq_len, ref ids_flat)) = st.prompt_ids {
            let n_prompts = self.config.prompts.len();
            let id_shape = [n_prompts as i64, seq_len as i64];
            let inputs = [
                OnnxInput::SharedF32 {
                    name: "pixel_values",
                    data: Arc::new(nchw),
                    shape: &px_shape,
                },
                OnnxInput::I64 {
                    name: "input_ids",
                    data: ids_flat,
                    shape: &id_shape,
                },
            ];
            let outputs = st
                .session
                .run_f32_outputs(&inputs, &["image_embeds", "text_embeds", "logits_per_image"])?;
            let mut it = outputs.into_iter();
            let raw_img = it.next().unwrap_or_default();
            let raw_txt = it.next().unwrap_or_default();
            let raw_logits = it.next().unwrap_or_default();
            if raw_img.is_empty() {
                bail!("SigLIP2 dual-tower pass returned empty image_embeds");
            }
            let img_emb = unit(&raw_img);
            let dim = img_emb.len();
            if dim > 0 && raw_txt.len() == n_prompts * dim && raw_logits.len() == n_prompts {
                let text_embeds: Vec<Vec<f32>> = raw_txt
                    .chunks_exact(dim)
                    .map(unit)
                    .collect();
                let dots: Vec<f32> = text_embeds
                    .iter()
                    .map(|te| wife_infer::cpu_simd::dot_f32_simd(&img_emb, te))
                    .collect();
                if let Some((logit_scale, logit_bias)) = fit_affine_scale_bias(&dots, &raw_logits) {
                    st.text_bank = Some(Siglip2CachedTextBank {
                        text_embeds,
                        logit_scale,
                        logit_bias,
                    });
                }
            }
            let tags = self.build_tags(&raw_logits);
            return Ok(Siglip2GlanceOutput {
                embedding: img_emb,
                semantic_tags: tags,
            });
        }

        // Vision-only mode when caller explicitly loaded raw ONNX without prompts.
        let inputs = [OnnxInput::SharedF32 {
            name: "pixel_values",
            data: Arc::new(nchw),
            shape: &px_shape,
        }];
        let outputs = st.session.run_f32_outputs(&inputs, &["image_embeds"])?;
        let raw = outputs.into_iter().next().unwrap_or_default();
        if raw.is_empty() {
            bail!("SigLIP2 vision-only pass returned empty image_embeds");
        }
        let _ = &st.tokenizer;
        Ok(Siglip2GlanceOutput {
            embedding: unit(&raw),
            semantic_tags: Vec::new(),
        })
    }

    /// Extracts a unit-normalized SigLIP2 image embedding vector on CPU (in-process AVX2 SIMD, 0 VRAM).
    /// Fails closed with `Err(...)` when the model is unavailable or produces empty embeddings.
    pub fn embed_frame(&self, frame: &RgbFrame) -> Result<Vec<f32>> {
        Ok(self.classify_frame(frame)?.embedding)
    }
}


impl MultimodalEmbedder for Siglip2ImageEmbedder {
    fn embed_texts(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        bail!("Siglip2ImageEmbedder is vision-tower focused; use EmbeddingCache for text embeddings")
    }

    fn embed_image_rgb(&self, frame: &RgbFrame) -> Result<Vec<f32>> {
        self.embed_frame(frame)
    }
}
