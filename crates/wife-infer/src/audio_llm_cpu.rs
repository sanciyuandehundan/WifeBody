//! T1 (Gemma 4 E4B audio perception) in-process CPU-only AVX2/FMA multimodal audio-language engine.
//!
//! Replaces the last external `llama-server.exe` subprocess and HTTP/WAV/Base64 round-trips:
//! - Zero-copy read-only mmap reuse of `embed_cpu::GgufModel` and `cpu_simd.rs` AVX2/FMA/F16C quantized kernels;
//! - Fixed-capacity in-memory 16 kHz PCM ring buffer `AudioPcmRing`;
//! - Pinned to Windows E-cores via `ECoreThreadPool` (CPU-only, **0 VRAM**);
//! - Immutable FP16 LoRA weights bound to individual audio requests;
//! - Built-in deterministic finite-option FSM (`choose_option_from_pcm`) replacing GBNF grammar sampling.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use crate::grammar::{JsonSchemaFsm, VocabByteIndex};

use anyhow::{anyhow, Context, Result};

use crate::cpu_simd::{
    add_inplace_f32_simd, axpy_f32_simd, dot_f32_simd, gelu_tanh_f32_scalar,
    layer_norm_f32_simd, rms_norm_f32_simd, scale_f32_inplace, sigmoid_f32_scalar,
    silu_f32_simd, softmax_f32_simd, ECoreThreadPool, FftPlanF32,
};
use crate::embed_cpu::{
    FastGgufTokenizer, GgufModel, GgufTensor,
};

pub const AUDIO_SAMPLE_RATE: usize = 16_000;

// -- Fixed-capacity in-memory 16 kHz PCM ring buffer (zero WAV / Base64 I/O) --

/// Zero-heap-allocation push, sliding-window 16 kHz `f32` PCM ring buffer.
pub struct AudioPcmRing {
    buf: Vec<f32>,
    write_pos: usize,
    filled: usize,
}

impl AudioPcmRing {
    pub fn with_capacity_secs(secs: usize) -> Self {
        let cap = (secs.max(1)) * AUDIO_SAMPLE_RATE;
        Self {
            buf: vec![0.0f32; cap],
            write_pos: 0,
            filled: 0,
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        let cap = self.buf.len();
        if cap == 0 {
            return;
        }
        for &s in samples {
            self.buf[self.write_pos] = s;
            self.write_pos = (self.write_pos + 1) % cap;
            if self.filled < cap {
                self.filled += 1;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.filled
    }

    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    pub fn snapshot_last(&self, max_samples: usize, out: &mut Vec<f32>) {
        out.clear();
        let take = max_samples.min(self.filled);
        if take == 0 {
            return;
        }
        out.reserve(take);
        let cap = self.buf.len();
        let start = (self.write_pos + cap - take) % cap;
        let first = take.min(cap - start);
        out.extend_from_slice(&self.buf[start..start + first]);
        if first < take {
            out.extend_from_slice(&self.buf[..take - first]);
        }
    }

    pub fn clear(&mut self) {
        self.write_pos = 0;
        self.filled = 0;
    }
}

// -- 128-Mel log-mel extractor (AVX2 FftPlanF32, Gemma audio) --

pub struct AudioMelExtractor {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_len: usize,
    pub win_len: usize,
    pub n_mels: usize,
    window: Vec<f32>,
    mel_filters: Vec<(usize, Vec<f32>)>,
    fft_plan: FftPlanF32,
}

impl AudioMelExtractor {
    pub fn new_128mel(sample_rate: usize) -> Result<Self> {
        anyhow::ensure!(sample_rate > 0, "mel sample_rate must be > 0");
        let win_len = sample_rate / 50;
        let hop_len = sample_rate / 100;
        anyhow::ensure!(win_len >= 2, "mel window length must be >= 2 for sample_rate={sample_rate}");
        anyhow::ensure!(hop_len >= 1, "mel hop length must be >= 1 for sample_rate={sample_rate}");
        let n_fft = win_len.next_power_of_two().max(512);
        let n_mels = 128usize;
        let window: Vec<f32> = (0..win_len)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (win_len as f32)).cos())
            .collect();

        // HTK-spaced center frequencies, with triangle slopes in Hz.
        let top = (1.0 + sample_rate as f64 / 1400.0).ln();
        let hz = |i: usize| 700.0 * (top * i as f64 / (n_mels + 1) as f64).exp_m1();
        let mut mel_filters = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let (l, c, r) = (hz(m), hz(m+1), hz(m+2));
            let mut weights = Vec::new();
            let mut start = 0;
            for k in 0..=n_fft / 2 {
                let f = k as f64 * sample_rate as f64 / n_fft as f64;
                let w = ((f-l)/(c-l)).min((r-f)/(r-c));
                if w > 0.0 {
                    if weights.is_empty() { start = k; }
                    weights.push(w as f32);
                }
            }
            mel_filters.push((start, weights));
        }

        Ok(Self {
            sample_rate,
            n_fft,
            hop_len,
            win_len,
            n_mels,
            window,
            mel_filters,
            fft_plan: FftPlanF32::new(n_fft),
        })
    }

    /// Returns `[n_frames, n_mels]` log-mel features in time-major order.
    pub fn compute(&self, pcm_16k: &[f32]) -> Result<(usize, Vec<f32>)> {
        self.compute_checked(pcm_16k, &|| false)
    }

    fn compute_checked(&self, pcm_16k: &[f32], cancel: Cancel<'_>) -> Result<(usize, Vec<f32>)> {
        if let Some((i, v)) = pcm_16k.iter().copied().enumerate().find(|(_, s)| !s.is_finite()) {
            return Err(anyhow!("non-finite PCM sample {v} at sample index {i}"));
        }
        // Semicausal framing includes a half-window of left padding. The
        // extractor uses the sample following each window for its validity mask.
        let left = self.win_len / 2;
        let n_frames = pcm_16k.len().saturating_sub(self.win_len - left).div_ceil(self.hop_len);
        let n_bins = self.n_fft / 2 + 1;
        let mut out = Vec::with_capacity(n_frames * self.n_mels);
        let mut re = vec![0.0f32; self.n_fft];
        let mut im = vec![0.0f32; self.n_fft];
        let mut spec = vec![0.0f32; n_bins];
        for t in 0..n_frames {
            checkpoint(cancel)?;
            re.fill(0.0);
            im.fill(0.0);
            let off = t * self.hop_len;
            for i in left.saturating_sub(off)..self.win_len {
                re[i] = pcm_16k[off + i - left] * self.window[i];
            }
            self.fft_plan.forward_inplace(&mut re, &mut im);
            crate::cpu_simd::power_spectrum_f32_simd(&re[..n_bins], &im[..n_bins], &mut spec);
            if let Some((b, &sv)) = spec.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(anyhow!("non-finite power spectrum {sv} at frame {t} bin {b}"));
            }
            for value in &mut spec { *value = value.sqrt(); }
            for (m, (s, w)) in self.mel_filters.iter().enumerate() {
                let avail = n_bins.saturating_sub(*s).min(w.len());
                let e = dot_f32_simd(&spec[*s..*s + avail], &w[..avail]);
                if !e.is_finite() || e < 0.0 {
                    return Err(anyhow!("invalid mel energy {e} at frame {t} mel {m}"));
                }
                let lv = (e + 1e-3).ln();
                if !lv.is_finite() {
                    return Err(anyhow!("non-finite log-mel {lv} at frame {t} mel {m}"));
                }
                out.push(lv);
            }
        }
        Ok((n_frames, out))
    }
}

// -- Runtime FP16 LoRA hot-attachment (e4b-audio-lora.gguf) --

#[derive(Clone)]
struct LoraPair {
    a: GgufTensor, // [in_dim, rank]
    b: GgufTensor, // [rank, out_dim]
    scale: f32,    // alpha / A.ne1
}

pub struct GgufLoraAdapter {
    gguf: GgufModel,
    pub alpha: f32,
    pairs: HashMap<String, LoraPair>,
}

impl GgufLoraAdapter {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufModel::open(path)?;
        let alpha = gguf.meta_f32("adapter.lora.alpha").unwrap_or(16.0);
        anyhow::ensure!(alpha.is_finite(), "LoRA adapter.lora.alpha is not finite: {alpha}");

        let mut lora_a_names = Vec::new();
        let mut lora_b_names = Vec::new();
        for name in gguf.tensor_names() {
            if let Some(base) = name.strip_suffix(".lora_a") {
                lora_a_names.push(base.to_string());
            } else if let Some(base) = name.strip_suffix(".lora_b") {
                lora_b_names.push(base.to_string());
            }
        }
        lora_a_names.sort();
        lora_b_names.sort();

        for base in &lora_a_names {
            let kb = format!("{base}.lora_b");
            anyhow::ensure!(
                gguf.has_tensor(&kb),
                "orphan LoRA matrix {base}.lora_a missing {kb}"
            );
        }
        for base in &lora_b_names {
            let ka = format!("{base}.lora_a");
            anyhow::ensure!(
                gguf.has_tensor(&ka),
                "orphan LoRA matrix {base}.lora_b missing {ka}"
            );
        }
        anyhow::ensure!(!lora_a_names.is_empty(), "empty LoRA adapter (0 tensor pairs)");

        let mut pairs = HashMap::with_capacity(lora_a_names.len());
        for base in lora_a_names {
            let ta = gguf.tensor(&format!("{base}.lora_a"))?.clone();
            let tb = gguf.tensor(&format!("{base}.lora_b"))?.clone();
            anyhow::ensure!(
                ta.dims.len() == 2 && tb.dims.len() == 2,
                "LoRA pair {base} must be 2D, got A={:?} B={:?}",
                ta.dims,
                tb.dims
            );
            let in_dim = ta.ne0();
            let rank_a = ta.ne1();
            let rank_b = tb.ne0();
            let out_dim = tb.ne1();
            anyhow::ensure!(
                in_dim > 0 && out_dim > 0 && rank_a > 0 && rank_b > 0,
                "LoRA pair {base} has zero dimension: A={:?} B={:?}",
                ta.dims,
                tb.dims
            );
            anyhow::ensure!(
                rank_a == rank_b,
                "LoRA rank mismatch for {base}: A.ne1={rank_a} != B.ne0={rank_b}"
            );
            let scale = alpha / (rank_a as f32);
            anyhow::ensure!(
                scale.is_finite(),
                "LoRA non-finite scale for {base}: alpha={alpha}, rank={rank_a}"
            );
            pairs.insert(base, LoraPair { a: ta, b: tb, scale });
        }
        Ok(Self { gguf, alpha, pairs })
    }

    pub fn validate_against_base(&self, base_gguf: &GgufModel) -> Result<()> {
        for (base_name, pair) in &self.pairs {
            let base = base_gguf
                .tensor(base_name)
                .with_context(|| format!("LoRA target tensor missing in base model: {base_name}"))?;
            anyhow::ensure!(
                base.dims.len() == 2,
                "LoRA target {base_name} in base model is not 2D: {:?}",
                base.dims
            );
            anyhow::ensure!(
                pair.a.ne0() == base.ne0() && pair.b.ne1() == base.ne1(),
                "LoRA shape mismatch for {base_name}: adapter=({}, {}) vs base=({}, {})",
                pair.a.ne0(),
                pair.b.ne1(),
                base.ne0(),
                base.ne1()
            );
        }
        Ok(())
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    pub fn pair_scale(&self, weight_name: &str) -> Option<f32> {
        self.pairs.get(weight_name).map(|p| p.scale)
    }

}

// -- Architecture definitions and decoding vocabulary --

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioLlmArch {
    Gemma4E4b,
}

struct JsonVocabulary {
    bytes: Vec<Vec<u8>>,
    index: VocabByteIndex,
}

impl JsonVocabulary {
    fn gemma(pieces: &[String], types: &[i32]) -> Self {
        let bytes: Vec<Vec<u8>> = pieces.iter().zip(types).map(|(piece, &kind)| {
            match kind {
                // Only ordinary and byte-fallback tokens serialize JSON.
                // A byte token may contain an incomplete UTF-8 sequence.
                1 => piece.replace(crate::tokenizer::SPM_SPACE, " ").into_bytes(),
                6 => piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>'))
                    .and_then(|p| u8::from_str_radix(p, 16).ok()).into_iter().collect(),
                _ => Vec::new(),
            }
        }).collect();
        let index = VocabByteIndex::build(&bytes);
        Self { bytes, index }
    }
}

struct TokenDecoder {
    pieces: Vec<String>,
    byte_map: HashMap<char, u8>,
    is_gpt2: bool,
}

impl TokenDecoder {
    fn from_gguf(gguf: &GgufModel) -> Result<Self> {
        let arr = gguf
            .meta_str_array("tokenizer.ggml.tokens")
            .context("GGUF missing tokenizer.ggml.tokens")?;
        let mtype = gguf.meta_str("tokenizer.ggml.model").unwrap_or("gemma4");
        let is_gpt2 = mtype.eq_ignore_ascii_case("gpt2");
        let mut byte_map = HashMap::new();
        if is_gpt2 {
            let mut n = 0u32;
            for b in 0u32..=255 {
                let is_direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
                let ch = if is_direct {
                    char::from_u32(b).unwrap()
                } else {
                    let c = char::from_u32(256 + n).unwrap();
                    n += 1;
                    c
                };
                byte_map.insert(ch, b as u8);
            }
        }
        Ok(Self {
            pieces: arr.to_vec(),
            byte_map,
            is_gpt2,
        })
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        let mut out = String::new();
        for &id in ids {
            let Some(tok) = self.pieces.get(id as usize) else {
                continue;
            };
            if self.is_gpt2 {
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_map.get(&ch) {
                        bytes.push(b);
                    } else {
                        if !bytes.is_empty() {
                            out.push_str(&String::from_utf8_lossy(&bytes));
                            bytes.clear();
                        }
                        out.push(ch);
                    }
                }
            } else if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    bytes.push(b);
                }
            } else {
                if !bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                out.push_str(&tok.replace(crate::tokenizer::SPM_SPACE, " "));
            }
        }
        if !bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&bytes));
        }
        out
    }
}

// -- Audio encoder weights (gemma4a Conformer) --

const AUDIO_CHUNK_FRAMES: usize = 256;
const GEMMA4A_MAX_PAST: usize = 12;
const GEMMA4A_RPE_LEN: usize = GEMMA4A_MAX_PAST + 1;
const GEMMA4A_SOFTCAP: f32 = 50.0;

fn build_gemma4a_rel_pos_emb(d_model: usize) -> Vec<f32> {
    let half = d_model / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_inc = (10_000.0f64).ln() / denom;
    let mut inv_ts = Vec::with_capacity(half);
    for i in 0..half {
        inv_ts.push((-(i as f64) * log_inc).exp());
    }
    let mut out = vec![0.0f32; GEMMA4A_RPE_LEN * d_model];
    for p in 0..GEMMA4A_RPE_LEN {
        let pos_id = (GEMMA4A_MAX_PAST - p) as f64;
        let row = &mut out[p * d_model..(p + 1) * d_model];
        for i in 0..half {
            let ang = pos_id * inv_ts[i];
            row[i] = ang.sin() as f32;
            row[half + i] = ang.cos() as f32;
        }
    }
    out
}

// Quantization-aware projections carry calibrated input and output bounds
// in the GGUF. The Q/K/V matrices share the same unmodified input.
struct GemmaAudioProjection {
    weight: GgufTensor,
    bounds: Option<((f32, f32), (f32, f32))>,
}

impl GemmaAudioProjection {
    fn apply(&self, gguf: &GgufModel, x: &[f32], out: &mut [f32], seq: usize,
             pool: &ECoreThreadPool, scratch: &mut Vec<f32>) {
        if let Some(((lo, hi), (a, b))) = self.bounds {
            scratch.resize(x.len(), 0.0);
            for (dst, &value) in scratch.iter_mut().zip(x) { *dst = value.clamp(lo, hi); }
            gguf.matmat(&self.weight, scratch, out, seq, Some(pool));
            for value in out { *value = value.clamp(a, b); }
        } else {
            gguf.matmat(&self.weight, x, out, seq, Some(pool));
        }
    }
}

struct Gemma4AudioLayer {
    attn_q: GemmaAudioProjection,
    attn_k: GemmaAudioProjection,
    attn_v: GemmaAudioProjection,
    attn_out: GemmaAudioProjection,
    ffn_up: GemmaAudioProjection,
    ffn_down: GemmaAudioProjection,
    ffn_up_1: GemmaAudioProjection,
    ffn_down_1: GemmaAudioProjection,
    conv_pw1: GemmaAudioProjection,
    conv_pw2: GemmaAudioProjection,
    ffn_norm: Vec<f32>,
    ffn_post_norm: Vec<f32>,
    attn_pre_norm: Vec<f32>,
    attn_post_norm: Vec<f32>,
    per_dim_scale: Vec<f32>,
    per_dim_k_scale: Option<Vec<f32>>,
    norm_conv: Vec<f32>,
    conv_norm: Vec<f32>,
    conv_dw: Vec<f32>,
    ln2: Vec<f32>,
    ffn_norm_1: Vec<f32>,
    ffn_post_norm_1: Vec<f32>,
    relative: Option<Vec<f32>>,
}

impl Gemma4AudioLayer {
    fn bind(gguf: &GgufModel, count: usize, d: usize, ff: usize, n_heads: usize, pool: &ECoreThreadPool) -> Result<Vec<Self>> {
        let positions = build_gemma4a_rel_pos_emb(d);
        (0..count).map(|i| {
            let pfx = format!("a.blk.{i}");
            let matrix = |key: &str, input, output| -> Result<GemmaAudioProjection> {
                let t = gguf.tensor(&format!("{pfx}.{key}.weight"))?;
                anyhow::ensure!(t.dims == [input, output], "invalid {pfx}.{key} shape");
                let bounds = if gguf.has_tensor(&format!("{pfx}.{key}.input_min")) {
                    let read = |suffix: &str| -> Result<f32> {
                        let v = gguf.load_f32_vec(&format!("{pfx}.{key}.{suffix}"))?;
                        anyhow::ensure!(v.len() == 1 && v[0].is_finite(), "invalid projection bound");
                        Ok(v[0])
                    };
                    let input = (read("input_min")?, read("input_max")?);
                    let output = (read("output_min")?, read("output_max")?);
                    anyhow::ensure!(input.0 <= input.1 && output.0 <= output.1, "reversed projection bounds");
                    Some((input, output))
                } else { None };
                Ok(GemmaAudioProjection { weight: t.clone(), bounds })
            };
            let vector = |key: &str, len| -> Result<Vec<f32>> {
                let v = gguf.load_f32_vec(&format!("{pfx}.{key}"))?;
                anyhow::ensure!(v.len() == len, "invalid {pfx}.{key} length");
                Ok(v)
            };
            let relative = if gguf.has_tensor(&format!("{pfx}.attn_k_rel.weight")) {
                let mut v = vec![0.0; GEMMA4A_RPE_LEN * d];
                matrix("attn_k_rel", d, d)?.apply(gguf, &positions, &mut v, GEMMA4A_RPE_LEN, pool, &mut Vec::new());
                Some(v)
            } else { None };
            Ok(Self {
                attn_q: matrix("attn_q", d, d)?,
                attn_k: matrix("attn_k", d, d)?,
                attn_v: matrix("attn_v", d, d)?,
                attn_out: matrix("attn_out", d, d)?,
                ffn_up: matrix("ffn_up", d, ff)?,
                ffn_down: matrix("ffn_down", ff, d)?,
                ffn_up_1: matrix("ffn_up_1", d, ff)?,
                ffn_down_1: matrix("ffn_down_1", ff, d)?,
                conv_pw1: matrix("conv_pw1", d, 2 * d)?,
                conv_pw2: matrix("conv_pw2", d, d)?,
                ffn_norm: vector("ffn_norm.weight", d)?,
                ffn_post_norm: vector("ffn_post_norm.weight", d)?,
                attn_pre_norm: vector("attn_pre_norm.weight", d)?,
                attn_post_norm: vector("attn_post_norm.weight", d)?,
                per_dim_scale: vector("per_dim_scale.weight", d / n_heads)?,
                per_dim_k_scale: if gguf.has_tensor(&format!("{pfx}.per_dim_k_scale.weight")) { Some(vector("per_dim_k_scale.weight", d / n_heads)?) } else { None },
                norm_conv: vector("norm_conv.weight", d)?,
                conv_norm: vector("conv_norm.weight", d)?,
                conv_dw: vector("conv_dw.weight", 5 * d)?,
                ln2: vector("ln2.weight", d)?,
                ffn_norm_1: vector("ffn_norm_1.weight", d)?,
                ffn_post_norm_1: vector("ffn_post_norm_1.weight", d)?,
                relative,
            })
        }).collect()
    }
}

pub(crate) struct Gemma4AudioEncoder {
    pub(crate) mel: AudioMelExtractor,
    subsampling: [GemmaSubsample; 2],
    pre_bias: Vec<f32>,
    gguf: GgufModel,
    layers: Vec<Gemma4AudioLayer>,
    d_model: usize,
    n_heads: usize,
    n_ff: usize,
    pub(crate) proj_dim: usize,
    eps: f32,
}

impl Gemma4AudioEncoder {
    pub(crate) fn open(path: impl AsRef<Path>, pool: &ECoreThreadPool) -> Result<Self> {
        let gguf = GgufModel::open(path)?;
        let n_blocks = gguf
            .meta_usize("clip.audio.block_count")
            .context("missing clip.audio.block_count in Gemma4 audio mmproj GGUF")?;
        let d_model = gguf
            .meta_usize("clip.audio.embedding_length")
            .context("missing clip.audio.embedding_length in Gemma4 audio mmproj GGUF")?;
        let n_heads = gguf
            .meta_usize("clip.audio.attention.head_count")
            .context("missing clip.audio.attention.head_count in Gemma4 audio mmproj GGUF")?;
        let n_ff = gguf
            .meta_usize("clip.audio.feed_forward_length")
            .context("missing clip.audio.feed_forward_length in Gemma4 audio mmproj GGUF")?;
        let proj_dim = gguf
            .meta_usize("clip.audio.projection_dim")
            .context("missing clip.audio.projection_dim in Gemma4 audio mmproj GGUF")?;
        let eps = gguf
            .meta_f32("clip.audio.attention.layer_norm_epsilon")
            .context("missing clip.audio.attention.layer_norm_epsilon in Gemma4 audio mmproj GGUF")?;
        let n_mels = gguf
            .meta_usize("clip.audio.num_mel_bins")
            .context("missing clip.audio.num_mel_bins in Gemma4 audio mmproj GGUF")?;
        anyhow::ensure!(n_mels == 128, "invalid gemma4a clip.audio.num_mel_bins: {n_mels}");
        anyhow::ensure!(n_heads > 0 && d_model > 0 && d_model % n_heads == 0, "invalid gemma4a heads/d_model: {n_heads}/{d_model}");
        let pre_w = gguf.tensor("a.pre_encode.out.weight")?;
        let proj_w = gguf.tensor("mm.a.input_projection.weight")?;
        anyhow::ensure!(
            proj_w.ne0() == pre_w.ne1(),
            "gemma4a projector input mismatch: mm.a.input_projection.ne0={} != pre_encode.out.ne1={}",
            proj_w.ne0(),
            pre_w.ne1()
        );
        anyhow::ensure!(
            proj_w.ne1() == proj_dim,
            "gemma4a projector output width mismatch: mm.a.input_projection.ne1={} != clip.audio.projection_dim={proj_dim}",
            proj_w.ne1()
        );
        Ok(Self {
            mel: AudioMelExtractor::new_128mel(AUDIO_SAMPLE_RATE)?,
            subsampling: [
                GemmaSubsample::bind(&gguf, 0, 1, 128)?,
                GemmaSubsample::bind(&gguf, 1, 128, 32)?,
            ],
            pre_bias: {
                let v = gguf.load_f32_vec("a.pre_encode.out.bias")?;
                anyhow::ensure!(v.len() == pre_w.ne1(), "Gemma audio output bias width mismatch");
                v
            },
            layers: Gemma4AudioLayer::bind(&gguf, n_blocks, d_model, n_ff, n_heads, pool)?,
            gguf,
            d_model,
            n_heads,
            n_ff,
            proj_dim,
            eps,
        })
    }

    /// 128-mel `[T, 128]` -> two stride-2 2D conv layers -> 12 chunked-causal Conformer layers -> `[T_out, proj_dim]`.
    pub(crate) fn encode(&self, mel: &[f32], n_frames: usize, pool: &ECoreThreadPool, cancel: Cancel<'_>) -> Result<(usize, Vec<f32>)> {
        if n_frames == 0 {
            return Ok((0, Vec::new()));
        }
        let n_mels = 128usize;
        let (t1, f1, c1_out) = self.subsampling[0].apply(mel, n_frames, n_mels, self.eps, pool, cancel)?;
        let (t2, f2, c2_out) = self.subsampling[1].apply(&c1_out, t1, f1, self.eps, pool, cancel)?;
        if t2 == 0 {
            return Ok((0, Vec::new()));
        }

        let flat_in = f2 * 32;
        let d = self.d_model;
        let mut flat = vec![0.0f32; t2 * d];
        let in_proj = self.gguf.tensor("a.input_projection.weight")?;
        anyhow::ensure!(in_proj.dims == [flat_in, d], "Gemma audio input projection mismatch");
        self.gguf.matmat(in_proj, &c2_out, &mut flat, t2, Some(pool));

        let head_dim = d / self.n_heads;
        let q_scale = (head_dim as f32).sqrt().recip() / 2.0f32.ln();
        let k_scale = (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln();
        let pre_w = self.gguf.tensor("a.pre_encode.out.weight")?;
        let mid_dim = pre_w.ne1();
        let proj_w = self.gguf.tensor("mm.a.input_projection.weight")?;
        let out_dim = proj_w.ne1();
        let mut out_all = Vec::with_capacity(t2 * out_dim);

        // Streaming state carried across 256-frame chunks (M21 + H08).
        let mut k_hist: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let mut v_hist: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let mut conv_hist: Vec<Vec<f32>> = vec![vec![0.0f32; 4 * d]; self.layers.len()];

        let mut chunk_start = 0usize;
        while chunk_start < t2 {
            let chunk_end = (chunk_start + AUDIO_CHUNK_FRAMES).min(t2);
            let seq = chunk_end - chunk_start;
            let mut h = flat[chunk_start * d..chunk_end * d].to_vec();
            let mut norm_buf = vec![0.0f32; seq * d];
            let mut ff_buf = vec![0.0f32; seq * self.n_ff];
            let mut tmp_d = vec![0.0f32; seq * d];
            let mut q = vec![0.0f32; seq * d];
            let mut k = vec![0.0f32; seq * d];
            let mut v = vec![0.0f32; seq * d];
            let mut attn_out = vec![0.0f32; seq * d];
            let mut pw1 = vec![0.0f32; seq * 2 * d];
            let mut dw_out = vec![0.0f32; seq * d];
            let mut scores = vec![0.0f32; GEMMA4A_RPE_LEN];
            let mut clipped = Vec::with_capacity(seq * self.n_ff);

            for (li, layer) in self.layers.iter().enumerate() {
                checkpoint(cancel)?;
                // 1. Half-step FFN 0
                let fn0 = &layer.ffn_norm;
                let fp0 = &layer.ffn_post_norm;
                for t in 0..seq {
                    rms_norm_f32_simd(&h[t * d..(t + 1) * d], Some(&fn0), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                }
                layer.ffn_up.apply(&self.gguf, &norm_buf, &mut ff_buf, seq, pool, &mut clipped);
                silu_f32_simd(&mut ff_buf);
                layer.ffn_down.apply(&self.gguf, &ff_buf, &mut tmp_d, seq, pool, &mut clipped);
                for t in 0..seq {
                    rms_norm_f32_simd(&tmp_d[t * d..(t + 1) * d], Some(&fp0), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                    axpy_f32_simd(0.5, &norm_buf[t * d..(t + 1) * d], &mut h[t * d..(t + 1) * d]);
                }

                // 2. Chunked local causal Self-Attention with RPE + Q/K scale + softcap=50
                let an = &layer.attn_pre_norm;
                let ap = &layer.attn_post_norm;
                let pds = &layer.per_dim_scale;
                let pdk = &layer.per_dim_k_scale;
                for t in 0..seq {
                    rms_norm_f32_simd(&h[t * d..(t + 1) * d], Some(&an), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                }
                layer.attn_q.apply(&self.gguf, &norm_buf, &mut q, seq, pool, &mut clipped);
                layer.attn_k.apply(&self.gguf, &norm_buf, &mut k, seq, pool, &mut clipped);
                layer.attn_v.apply(&self.gguf, &norm_buf, &mut v, seq, pool, &mut clipped);
                for t in 0..seq {
                    for hd in 0..self.n_heads {
                        let off = t * d + hd * head_dim;
                        for j in 0..head_dim {
                            q[off + j] *= q_scale * pds[j];
                            let ks = match pdk.as_deref() {
                                Some(w) => k_scale * w[j],
                                None => k_scale,
                            };
                            k[off + j] *= ks;
                        }
                    }
                }

                let hist_len = k_hist[li].len() / d;
                let mut k_ext = Vec::with_capacity((hist_len + seq) * d);
                k_ext.extend_from_slice(&k_hist[li]);
                k_ext.extend_from_slice(&k);
                let mut v_ext = Vec::with_capacity((hist_len + seq) * d);
                v_ext.extend_from_slice(&v_hist[li]);
                v_ext.extend_from_slice(&v);
                let rel_k = layer.relative.as_deref();

                attn_out.fill(0.0);
                for hd in 0..self.n_heads {
                    let ho = hd * head_dim;
                    for qt in 0..seq {
                        let abs_q = hist_len + qt;
                        let win_start = abs_q.saturating_sub(GEMMA4A_MAX_PAST);
                        let win_len = abs_q - win_start + 1;
                        let qv = &q[qt * d + ho..qt * d + ho + head_dim];
                        for j in 0..win_len {
                            let kt = win_start + j;
                            let dist = abs_q - kt; // 0..=GEMMA4A_MAX_PAST
                            let kv = &k_ext[kt * d + ho..kt * d + ho + head_dim];
                            let mut s = dot_f32_simd(qv, kv);
                            if let Some(rp) = rel_k {
                                let p_idx = GEMMA4A_MAX_PAST - dist;
                                let rv = &rp[p_idx * d + ho..p_idx * d + ho + head_dim];
                                s += dot_f32_simd(qv, rv);
                            }
                            scores[j] = (s / GEMMA4A_SOFTCAP).tanh() * GEMMA4A_SOFTCAP;
                        }
                        softmax_f32_simd(&mut scores[..win_len]);
                        let dst = &mut attn_out[qt * d + ho..qt * d + ho + head_dim];
                        for j in 0..win_len {
                            let w = scores[j];
                            if w > 0.0 {
                                let kt = win_start + j;
                                axpy_f32_simd(w, &v_ext[kt * d + ho..kt * d + ho + head_dim], dst);
                            }
                        }
                    }
                }
                let keep = (hist_len + seq).min(GEMMA4A_MAX_PAST);
                let keep_off = (hist_len + seq - keep) * d;
                k_hist[li] = k_ext[keep_off..].to_vec();
                v_hist[li] = v_ext[keep_off..].to_vec();

                layer.attn_out.apply(&self.gguf, &attn_out, &mut tmp_d, seq, pool, &mut clipped);
                for t in 0..seq {
                    rms_norm_f32_simd(&tmp_d[t * d..(t + 1) * d], Some(&ap), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                    add_inplace_f32_simd(&mut h[t * d..(t + 1) * d], &norm_buf[t * d..(t + 1) * d]);
                }

                // 3. Conformer Causal Depthwise Conv (k=5, GLU, t + ki - 4 with 4-frame left history)
                let cn_pre = &layer.norm_conv;
                let cn_mid = &layer.conv_norm;
                let dw = &layer.conv_dw;
                let ln2 = &layer.ln2;
                for t in 0..seq {
                    rms_norm_f32_simd(&h[t * d..(t + 1) * d], Some(&cn_pre), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                }
                layer.conv_pw1.apply(&self.gguf, &norm_buf, &mut pw1, seq, pool, &mut clipped);
                for t in 0..seq {
                    let row = &pw1[t * 2 * d..(t + 1) * 2 * d];
                    for j in 0..d {
                        tmp_d[t * d + j] = row[j] * sigmoid_f32_scalar(row[d + j]);
                    }
                }
                let chist = &mut conv_hist[li];
                for t in 0..seq {
                    for j in 0..d {
                        let mut acc = 0.0f32;
                        for ki in 0..5 {
                            let st = t as isize + ki as isize - 4;
                            let sample = if st < 0 {
                                let hi = (4 + st) as usize;
                                chist[hi * d + j]
                            } else {
                                tmp_d[(st as usize) * d + j]
                            };
                            acc += sample * dw[j * 5 + ki];
                        }
                        dw_out[t * d + j] = acc;
                    }
                }
                // Save last 4 frames for next chunk.
                if seq >= 4 {
                    chist.copy_from_slice(&tmp_d[(seq - 4) * d..seq * d]);
                } else {
                    let shift = 4 - seq;
                    chist.copy_within(seq * d..4 * d, 0);
                    chist[shift * d..4 * d].copy_from_slice(&tmp_d[..seq * d]);
                }

                for t in 0..seq {
                    rms_norm_f32_simd(&dw_out[t * d..(t + 1) * d], Some(&cn_mid), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                }
                silu_f32_simd(&mut norm_buf);
                layer.conv_pw2.apply(&self.gguf, &norm_buf, &mut tmp_d, seq, pool, &mut clipped);
                for t in 0..seq {
                    add_inplace_f32_simd(&mut h[t * d..(t + 1) * d], &tmp_d[t * d..(t + 1) * d]);
                }

                // 4. Half-step FFN 1
                let fn1 = &layer.ffn_norm_1;
                let fp1 = &layer.ffn_post_norm_1;
                for t in 0..seq {
                    rms_norm_f32_simd(&h[t * d..(t + 1) * d], Some(&fn1), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                }
                layer.ffn_up_1.apply(&self.gguf, &norm_buf, &mut ff_buf, seq, pool, &mut clipped);
                silu_f32_simd(&mut ff_buf);
                layer.ffn_down_1.apply(&self.gguf, &ff_buf, &mut tmp_d, seq, pool, &mut clipped);
                for t in 0..seq {
                    rms_norm_f32_simd(&tmp_d[t * d..(t + 1) * d], Some(&fp1), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                    axpy_f32_simd(0.5, &norm_buf[t * d..(t + 1) * d], &mut h[t * d..(t + 1) * d]);
                }

                // 5. Layer output norm (gemma4a.cpp: ln2)
                for t in 0..seq {
                    rms_norm_f32_simd(&h[t * d..(t + 1) * d], Some(&ln2), self.eps, &mut norm_buf[t * d..(t + 1) * d]);
                    h[t * d..(t + 1) * d].copy_from_slice(&norm_buf[t * d..(t + 1) * d]);
                }
            }

            // pre_encode.out -> mm.a.input_projection (exact projector row count)
            let mut mid = vec![0.0f32; seq * mid_dim];
            self.gguf.matmat(pre_w, &h, &mut mid, seq, Some(pool));
            let mut normalized = vec![0.0; mid_dim];
            for row in mid.chunks_exact_mut(mid_dim) {
                add_inplace_f32_simd(row, &self.pre_bias);
                rms_norm_f32_simd(row, None, self.eps, &mut normalized);
                row.copy_from_slice(&normalized);
            }
            let mut chunk_out = vec![0.0f32; seq * out_dim];
            self.gguf.matmat(proj_w, &mid, &mut chunk_out, seq, Some(pool));
            out_all.extend_from_slice(&chunk_out);

            chunk_start = chunk_end;
        }
        anyhow::ensure!(
            out_all.len() == t2 * out_dim,
            "gemma4a encoder output len mismatch: {} != {}",
            out_all.len(),
            t2 * out_dim
        );
        Ok((t2, out_all))
    }
}

type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);

fn checkpoint(cancel: Cancel<'_>) -> Result<()> {
    anyhow::ensure!(!cancel(), "audio inference cancelled");
    Ok(())
}

// Reorder GGML convolution weights once at model load. Contiguous output
// channels can be vectorized without changing any channel's reduction order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accum_conv_pixel_avx2(
    x: *const f32,
    w: *const f32,
    dst: *mut f32,
    input: usize,
    width: usize,
) {
    use std::arch::x86_64::*;
    if width == 32 {
        let mut a0 = _mm256_loadu_ps(dst);
        let mut a1 = _mm256_loadu_ps(dst.add(8));
        let mut a2 = _mm256_loadu_ps(dst.add(16));
        let mut a3 = _mm256_loadu_ps(dst.add(24));
        let mut ic = 0usize;
        while ic < input {
            let s = _mm256_set1_ps(*x.add(ic));
            let wp = w.add(ic * 32);
            a0 = _mm256_fmadd_ps(s, _mm256_loadu_ps(wp), a0);
            a1 = _mm256_fmadd_ps(s, _mm256_loadu_ps(wp.add(8)), a1);
            a2 = _mm256_fmadd_ps(s, _mm256_loadu_ps(wp.add(16)), a2);
            a3 = _mm256_fmadd_ps(s, _mm256_loadu_ps(wp.add(24)), a3);
            ic += 1;
        }
        _mm256_storeu_ps(dst, a0);
        _mm256_storeu_ps(dst.add(8), a1);
        _mm256_storeu_ps(dst.add(16), a2);
        _mm256_storeu_ps(dst.add(24), a3);
        return;
    }
    let mut ic = 0usize;
    while ic < input {
        let s = _mm256_set1_ps(*x.add(ic));
        let wp = w.add(ic * width);
        let mut j = 0usize;
        while j + 8 <= width {
            let acc = _mm256_loadu_ps(dst.add(j));
            _mm256_storeu_ps(dst.add(j), _mm256_fmadd_ps(s, _mm256_loadu_ps(wp.add(j)), acc));
            j += 8;
        }
        while j < width {
            *dst.add(j) += *x.add(ic) * *wp.add(j);
            j += 1;
        }
        ic += 1;
    }
}

struct GemmaSubsample {
    input: usize,
    norm: Vec<f32>,
    weights: Vec<f32>,
}

impl GemmaSubsample {
    fn bind(gguf: &GgufModel, index: usize, input: usize, output: usize) -> Result<Self> {
        let name = format!("a.conv1d.{index}");
        let key = format!("{name}.weight");
        anyhow::ensure!(gguf.tensor(&key)?.dims == [3, 3, input, output], "bad {key} dimensions");
        let src = gguf.load_f32_vec(&key)?;
        let norm = gguf.load_f32_vec(&format!("{name}.norm.weight"))?;
        anyhow::ensure!(norm.len() == output, "bad {name} channel count");
        let mut weights = vec![0.0; src.len()];
        for kernel in 0..9 {
            for ic in 0..input {
                for oc in 0..output {
                    weights[(kernel * input + ic) * output + oc] = src[(oc * input + ic) * 9 + kernel];
                }
            }
        }
        Ok(Self { input, norm, weights })
    }

    fn apply(
        &self,
        x: &[f32],
        h: usize,
        w: usize,
        eps: f32,
        pool: &ECoreThreadPool,
        cancel: Cancel<'_>,
    ) -> Result<(usize, usize, Vec<f32>)> {
        let (oh, ow) = (h.div_ceil(2), w.div_ceil(2));
        let width = self.norm.len();
        let row_stride = ow * width;
        let mut out = vec![0.0; oh * row_stride];
        let out_ptr = out.as_mut_ptr() as usize;
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let input = self.input;
        let norm = &self.norm;
        let weights_all = &self.weights;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = crate::cpu_simd::has_avx2_fma();

        pool.parallel_for(oh, 4, |y0, y1| {
            let mut tmp = vec![0.0f32; width];
            for oy in y0..y1 {
                if cancel() {
                    cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                // SAFETY: Each parallel task owns a disjoint [y0..y1) row range of `out`.
                let row = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(oy * row_stride),
                        row_stride,
                    )
                };
                for (ox, dst) in row.chunks_exact_mut(width).enumerate() {
                    for ky in 0..3 {
                        let y = (oy * 2 + ky).wrapping_sub(1);
                        if y >= h {
                            continue;
                        }
                        for kx in 0..3 {
                            let col = (ox * 2 + kx).wrapping_sub(1);
                            if col >= w {
                                continue;
                            }
                            let start = (y * w + col) * input;
                            let offset = (ky * 3 + kx) * input * width;
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe {
                                    accum_conv_pixel_avx2(
                                        x.as_ptr().add(start),
                                        weights_all.as_ptr().add(offset),
                                        dst.as_mut_ptr(),
                                        input,
                                        width,
                                    );
                                }
                                continue;
                            }
                            let kernels = weights_all[offset..].chunks_exact(width);
                            for (&sample, weights) in x[start..start + input].iter().zip(kernels) {
                                axpy_f32_simd(sample, weights, dst);
                            }
                        }
                    }
                    layer_norm_f32_simd(dst, Some(norm), None, eps, &mut tmp);
                    for (v, &z) in dst.iter_mut().zip(&tmp) {
                        *v = z.max(0.0);
                    }
                }
            }
        });
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            checkpoint(cancel)?;
        }
        Ok((oh, ow, out))
    }
}

// -- In-process multimodal audio-language engine --

enum AudioEncoder {
    Gemma4(Gemma4AudioEncoder),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioAdapter {
    Base,
    Audio,
}

struct Linear {
    weight: GgufTensor,
    delta: Option<LoraPair>,
}

struct KvProjection {
    k: Linear,
    v: Linear,
    norm: Vec<f32>,
}

struct LayerPle {
    gate: Linear,
    proj: Linear,
    norm: Vec<f32>,
}

struct DecoderLayer {
    attention_norm: Vec<f32>,
    q: Linear,
    q_norm: Vec<f32>,
    kv: Option<KvProjection>,
    source: usize,
    output: Linear,
    post_attention: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
    post_ffn: Option<Vec<f32>>,
    ple: Option<LayerPle>,
    scale: f32,
    rotary: Vec<f32>,
    window: usize,
}

struct Ple {
    tokens: GgufTensor,
    projection: Linear,
    norm: Vec<f32>,
}

struct Decoder {
    layers: Vec<DecoderLayer>,
    tokens: GgufTensor,
    head: GgufTensor,
    norm: Vec<f32>,
    ple: Option<Ple>,
    context: usize,
    eps: f32,
    softcap: f32,
    kv_heads: usize,
}

fn rotary_frequencies(dim: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    let inv = 1.0 / dim as f32;
    (0..dim / 2).map(|i| {
        let factor = factors.map_or(1.0, |f| f[i]);
        if !factor.is_finite() || factor <= 0.0 || factor >= 1e20 {
            0.0
        } else {
            base.powf(-((2 * i) as f32) * inv) / factor
        }
    }).collect()
}

impl Decoder {
    fn bind(g: &GgufModel, lora: Option<&GgufLoraAdapter>, arch: AudioLlmArch) -> Result<Self> {
        let gemma = arch == AudioLlmArch::Gemma4E4b;
        let prefix = if gemma { "gemma4" } else { "qwen3vl" };
        let size = |key: &str| g.meta_usize(&format!("{prefix}.{key}")).filter(|n| *n > 0)
            .with_context(|| format!("invalid {prefix}.{key}"));
        let d = size("embedding_length")?;
        let ff = size("feed_forward_length")?;
        let heads = size("attention.head_count")?;
        let kv_heads = size("attention.head_count_kv")?;
        let count = size("block_count")?;
        // Some GGUFs omit an advertised context. Never invent a smaller limit.
        let context = g.meta_usize(&format!("{prefix}.context_length")).unwrap_or(usize::MAX);
        anyhow::ensure!(context > 0, "empty decoder context");
        let eps = g.meta_f32(&format!("{prefix}.attention.layer_norm_rms_epsilon")).context("missing RMS epsilon")?;
        let ple_dim = g.meta_usize("gemma4.embedding_length_per_layer_input").unwrap_or(0);
        let swa = g.meta_bool_array("gemma4.attention.sliding_window_pattern");
        anyhow::ensure!(heads % kv_heads == 0 && (!gemma || swa.is_some_and(|s| s.len() == count)), "invalid GQA or SWA pattern");
        let vector = |name: &str, len| -> Result<Vec<f32>> {
            let v = g.load_f32_vec(name)?;
            anyhow::ensure!(v.len() == len, "invalid {name} width");
            Ok(v)
        };
        let linear = |name: &str, input, output| -> Result<Linear> {
            let w = g.tensor(name)?;
            anyhow::ensure!(w.dims == [input, output], "invalid {name} dimensions {:?}", w.dims);
            Ok(Linear { weight: w.clone(), delta: lora.and_then(|l| l.pairs.get(name)).cloned() })
        };
        let tokens = g.tensor("token_embd.weight")?.clone();
        let head = if g.has_tensor("output.weight") { g.tensor("output.weight")? } else { &tokens };
        anyhow::ensure!(tokens.ne0() == d && head.dims == tokens.dims && tokens.ne1() == g.meta_str_array("tokenizer.ggml.tokens").context("missing vocabulary")?.len(), "invalid language model output width");
        anyhow::ensure!(ple_dim <= d, "invalid PLE dimension");
        let ple = if ple_dim > 0 {
            let width = count.checked_mul(ple_dim).context("PLE width overflow")?;
            let table = g.tensor("per_layer_token_embd.weight")?;
            anyhow::ensure!(table.dims == [width, tokens.ne1()], "invalid PLE token table");
            Some(Ple {
                tokens: table.clone(),
                projection: linear("per_layer_model_proj.weight", d, width)?,
                norm: vector("per_layer_proj_norm.weight", ple_dim)?,
            })
        } else { None };
        let mut layers = Vec::with_capacity(count);
        let mut sources = [None; 2];
        for i in 0..count {
            let local = swa.is_some_and(|s| s[i]);
            let dim = size(if local { "attention.key_length_swa" } else { "attention.key_length" })?;
            let base = g.meta_f32(&format!("{prefix}.rope.freq_base{}", if local { "_swa" } else { "" })).context("missing rotary base")?;
            anyhow::ensure!(dim % 2 == 0 && base > 0.0, "invalid rotary configuration");
            let name = |key: &str| format!("blk.{i}.{key}.weight");
            let norm = |key: &str, width| vector(&name(key), width);
            let proj = |key: &str, input, output| linear(&name(key), input, output);
            let q_dim = heads * dim;
            let kv_dim = kv_heads * dim;
            let factors = if !local && gemma {
                let tensor = name("rope_freqs");
                if g.has_tensor(&tensor) { Some(vector(&tensor, dim / 2)?) }
                else if g.has_tensor("rope_freqs.weight") { Some(vector("rope_freqs.weight", dim / 2)?) }
                else { None }
            } else { None };
            let shared = gemma && i >= count.saturating_sub(g.meta_usize("gemma4.attention.shared_kv_layers").unwrap_or(0));
            let kv = if shared {
                anyhow::ensure!(!g.has_tensor(&name("attn_k")) && !g.has_tensor(&name("attn_v")), "unexpected shared KV weights");
                None
            } else {
                sources[local as usize] = Some(i);
                Some(KvProjection {
                    k: proj("attn_k", d, kv_dim)?,
                    v: proj("attn_v", d, kv_dim)?,
                    norm: norm("attn_k_norm", dim)?,
                })
            };
            layers.push(DecoderLayer {
                attention_norm: norm("attn_norm", d)?,
                q: proj("attn_q", d, q_dim)?,
                q_norm: norm("attn_q_norm", dim)?,
                kv,
                source: sources[local as usize].context("missing shared KV source")?,
                output: proj("attn_output", q_dim, d)?,
                post_attention: gemma.then(|| norm("post_attention_norm", d)).transpose()?,
                ffn_norm: norm("ffn_norm", d)?,
                gate: proj("ffn_gate", d, ff)?,
                up: proj("ffn_up", d, ff)?,
                down: proj("ffn_down", ff, d)?,
                post_ffn: gemma.then(|| norm("post_ffw_norm", d)).transpose()?,
                ple: if ple_dim > 0 { Some(LayerPle {
                    gate: proj("inp_gate", d, ple_dim)?,
                    proj: proj("proj", ple_dim, d)?,
                    norm: norm("post_norm", d)?,
                }) } else { None },
                scale: if g.has_tensor(&name("layer_output_scale")) { norm("layer_output_scale", 1)?[0] } else { 1.0 },
                rotary: rotary_frequencies(dim, base, factors.as_deref()),
                window: if local { size("attention.sliding_window")? } else { context },
            });
        }
        Ok(Self {
            layers, head: head.clone(), tokens, norm: vector("output_norm.weight", d)?, ple,
            context, eps, softcap: g.meta_f32("gemma4.final_logit_softcapping").unwrap_or(0.0), kv_heads,
        })
    }
}

#[derive(Default)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

#[derive(Default)]
struct DeltaScratch {
    rank: Vec<f32>,
    out: Vec<f32>,
}

struct Request<'a> {
    model: &'a NativeCpuAudioLlm,
    adapter: Option<&'a GgufLoraAdapter>,
    cancel: Cancel<'a>,
}

// A request owns its KV, transient projections and adapter selection. Branches
// overwrite only the suffix after the shared prefix, including shared KV layers.
struct DecodeState<'a> {
    request: Request<'a>,
    kv: Vec<Kv>,
    h: Vec<f32>,
    norm: Vec<f32>,
    residual: Vec<f32>,
    q: Vec<f32>,
    attn: Vec<f32>,
    scores: Vec<f32>,
    head: Vec<f32>,
    angles: Vec<(f32, f32)>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ple: Vec<f32>,
    projection: Vec<f32>,
    delta: DeltaScratch,
    logits: Vec<f32>,
    last: Vec<f32>,
}

impl Request<'_> {
    fn project(&self, w: &Linear, x: &[f32], dst: &mut [f32], n: usize, tmp: &mut DeltaScratch) -> Result<()> {
        checkpoint(self.cancel)?;
        let pool = Some(self.model.pool.as_ref());
        self.model.gguf.matmat(&w.weight, x, dst, n, pool);
        if let (Some(lora), Some(pair)) = (self.adapter, &w.delta) {
            tmp.rank.resize(n * pair.a.ne1(), 0.0);
            tmp.out.resize(n * pair.b.ne1(), 0.0);
            lora.gguf.matmat(&pair.a, x, &mut tmp.rank, n, pool);
            lora.gguf.matmat(&pair.b, &tmp.rank, &mut tmp.out, n, pool);
            axpy_f32_simd(pair.scale, &tmp.out, &mut dst[..tmp.out.len()]);
        }
        Ok(())
    }
}

fn normalize_rows(x: &[f32], weight: &[f32], eps: f32, dst: &mut [f32]) {
    for (row, out) in x.chunks_exact(weight.len()).zip(dst.chunks_exact_mut(weight.len())) {
        rms_norm_f32_simd(row, Some(weight), eps, out);
    }
}

fn residual(h: &mut [f32], x: &[f32], weight: Option<&[f32]>, eps: f32, tmp: &mut [f32]) {
    if let Some(w) = weight {
        normalize_rows(x, w, eps, tmp);
        add_inplace_f32_simd(h, tmp);
    } else {
        add_inplace_f32_simd(h, x);
    }
}

fn rotate_heads(x: &mut [f32], weight: &[f32], eps: f32, angles: &[(f32, f32)], tmp: &mut [f32]) {
    let half = angles.len();
    for head in x.chunks_exact_mut(weight.len()) {
        rms_norm_f32_simd(head, Some(weight), eps, tmp);
        for (j, &(sin, cos)) in angles.iter().enumerate() {
            head[j] = tmp[j] * cos - tmp[j + half] * sin;
            head[j + half] = tmp[j] * sin + tmp[j + half] * cos;
        }
    }
}

fn softcap(value: f32, cap: f32) -> f32 {
    if cap > 0.0 { (value * cap.recip()).tanh() * cap } else { value }
}

fn log_normalizer(logits: &[f32]) -> (f32, f64) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits.iter().map(|&v| ((v - max) as f64).exp()).sum::<f64>().ln();
    (max, log_sum)
}

struct Prompt {
    before: Vec<u32>,
    after: Vec<u32>,
}

impl Prompt {
    // Gemma 4 instruction template. Control tokens come from the model's
    // vocabulary. Audio rows replace only the span between BOA and EOA.
    fn gemma(tok: &FastGgufTokenizer, text: &str, audio: bool, assistant_prefix: &str) -> Result<Self> {
        let turn = tok.required_id("<|turn>")?;
        let nl = tok.required_id("\n")?;
        let mut before = vec![tok.bos_id.context("missing Gemma BOS")?, turn, tok.required_id("user")?, nl];
        // The complete instruction is immutable across captures. Keep it
        // before the sound so only this prefix can be reused by the host.
        before.extend(tok.fragment(text));
        let mut after = Vec::new();
        if audio {
            before.push(tok.required_id("<|audio>")?);
            after.push(tok.required_id("<audio|>")?);
        }
        after.extend([tok.required_id("<turn|>")?, nl, turn, tok.required_id("model")?, nl]);
        after.extend(tok.fragment(assistant_prefix));
        Ok(Self { before, after })
    }

    fn occupancy(&self, audio: usize, required: usize, context: usize) -> Result<usize> {
        let used = self.before.len().checked_add(audio).and_then(|x| x.checked_add(self.after.len())).context("input length overflow")?;
        anyhow::ensure!(used > 0 && used <= context && required <= context - used,
            "context exceeded: text={}, audio={audio}, required={required}, context={context}", used - audio);
        Ok(used)
    }
}

const PREFILL_TILE: usize = 64;

#[derive(Clone, Copy)]
enum Input<'a> {
    Token(u32),
    Audio(&'a [f32]),
}

impl<'a> DecodeState<'a> {
    fn new(request: Request<'a>, occupied: usize) -> Self {
        let model = request.model;
        let decoder = &model.weights;
        let d = model.n_embd;
        let tile = occupied.min(PREFILL_TILE);
        let kv = decoder.layers.iter().map(|layer| {
            let size = layer.kv.as_ref().map_or(0, |kv| (occupied + 1) * kv.k.weight.ne1());
            Kv { k: Vec::with_capacity(size), v: Vec::with_capacity(size) }
        }).collect();
        let q = decoder.layers.iter().map(|l| l.q.weight.ne1()).max().unwrap();
        let head = decoder.layers.iter().map(|l| l.q_norm.len()).max().unwrap();
        let ff = decoder.layers[0].gate.weight.ne1().max(decoder.ple.as_ref().map_or(0, |p| p.norm.len()));
        let ple = decoder.ple.as_ref().map_or(0, |p| p.tokens.ne0());
        Self {
            request, kv,
            h: vec![0.0; tile * d],
            norm: vec![0.0; tile * d],
            residual: vec![0.0; tile * d],
            q: vec![0.0; tile * q],
            attn: vec![0.0; tile * q],
            scores: Vec::with_capacity(occupied + 1),
            head: vec![0.0; head],
            angles: vec![(0.0, 0.0); head / 2],
            gate: vec![0.0; tile * ff],
            up: vec![0.0; tile * ff],
            ple: vec![0.0; tile * ple],
            projection: vec![0.0; tile * ple],
            delta: DeltaScratch::default(),
            logits: Vec::new(),
            last: vec![0.0; d],
        }
    }

    fn prefill(&mut self, prompt: &Prompt, audio: &[f32], mut pos: usize) -> Result<()> {
        let d = self.request.model.n_embd;
        let mut inputs = prompt.before[pos..].iter().copied().map(Input::Token)
            .chain(audio.chunks_exact(d).map(Input::Audio))
            .chain(prompt.after.iter().copied().map(Input::Token));
        let mut tile = Vec::with_capacity(PREFILL_TILE);
        loop {
            tile.clear();
            tile.extend(inputs.by_ref().take(PREFILL_TILE));
            if tile.is_empty() { return Ok(()); }
            self.forward(pos, &tile)?;
            pos += tile.len();
        }
    }

    fn forward(&mut self, pos: usize, inputs: &[Input<'_>]) -> Result<()> {
        let request = &self.request;
        checkpoint(request.cancel)?;
        let model = request.model;
        let d = model.n_embd;
        let dec = &model.weights;
        let eps = dec.eps;
        let gemma = model.arch == AudioLlmArch::Gemma4E4b;
        let n = inputs.len();
        anyhow::ensure!(n > 0 && pos + n <= dec.context, "invalid decoder positions");
        let h = &mut self.h[..n * d];
        let norm = &mut self.norm[..n * d];
        let tmp = &mut self.residual[..n * d];
        let delta = &mut self.delta;
        for (&input, row) in inputs.iter().zip(h.chunks_exact_mut(d)) {
            match input {
                Input::Token(id) => {
                    anyhow::ensure!((id as usize) < dec.tokens.ne1(), "token id outside vocabulary");
                    model.gguf.embed_row(&dec.tokens, id as usize, row);
                    if gemma { scale_f32_inplace(row, (d as f32).sqrt()); }
                }
                Input::Audio(embedding) => row.copy_from_slice(embedding),
            }
        }
        if let Some(ple) = &dec.ple {
            let width = ple.tokens.ne0();
            let p = ple.norm.len();
            let inv = std::f32::consts::FRAC_1_SQRT_2;
            request.project(&ple.projection, h, &mut self.projection, n, delta)?;
            for t in 0..n {
                let dst = &mut self.ple[t * width..(t + 1) * width];
                let id = match inputs[t] {
                    Input::Token(id) => id as usize,
                    Input::Audio(_) => 0,
                };
                model.gguf.embed_row(&ple.tokens, id, dst);
                scale_f32_inplace(dst, (p as f32).sqrt() * inv);
                for (i, part) in dst.chunks_exact_mut(p).enumerate() {
                    let start = t * width + i * p;
                    rms_norm_f32_simd(&self.projection[start..start + p], Some(&ple.norm), eps * d as f32, &mut norm[..p]);
                    axpy_f32_simd(inv, &norm[..p], part);
                }
            }
        }
        self.scores.resize(pos + n, 0.0);
        for (i, layer) in dec.layers.iter().enumerate() {
            let dim = layer.q_norm.len();
            let qd = layer.q.weight.ne1();
            let kd = dec.kv_heads * dim;
            let q = &mut self.q[..n * qd];
            let attn = &mut self.attn[..n * qd];
            let scratch = &mut self.head[..dim];
            let angles = &mut self.angles[..dim / 2];
            normalize_rows(h, &layer.attention_norm, eps, norm);
            request.project(&layer.q, norm, q, n, delta)?;
            let kv = &mut self.kv[layer.source];
            if let Some(proj) = &layer.kv {
                let end = (pos + n) * kd;
                kv.k.resize(end, 0.0);
                kv.v.resize(end, 0.0);
                request.project(&proj.k, norm, &mut kv.k[pos * kd..], n, delta)?;
                request.project(&proj.v, norm, &mut kv.v[pos * kd..], n, delta)?;
            }
            attn.fill(0.0);
            let scale = if gemma { 1.0 } else { (dim as f32).sqrt().recip() };
            let group = qd / kd;
            for t in 0..n {
                checkpoint(request.cancel)?;
                let current = pos + t;
                for (pair, &freq) in angles.iter_mut().zip(&layer.rotary) {
                    *pair = (current as f32 * freq).sin_cos();
                }
                let qr = &mut q[t * qd..(t + 1) * qd];
                rotate_heads(qr, &layer.q_norm, eps, angles, scratch);
                if let Some(proj) = &layer.kv {
                    let range = current * kd..(current + 1) * kd;
                    rotate_heads(&mut kv.k[range.clone()], &proj.norm, eps, angles, scratch);
                    if gemma {
                        for head in kv.v[range].chunks_exact_mut(dim) {
                            rms_norm_f32_simd(head, None, eps, scratch);
                            head.copy_from_slice(scratch);
                        }
                    }
                }
                // Shared layers see the entire source tile. Bound each query
                // by its absolute position, never by the allocated cache size.
                let end = current + 1;
                let start = end.saturating_sub(layer.window);
                let scores = &mut self.scores[..end - start];
                for (head, query) in qr.chunks_exact(dim).enumerate() {
                    let offset = start * kd + (head / group) * dim;
                    for (j, score) in scores.iter_mut().enumerate() {
                        let k = offset + j * kd;
                        *score = dot_f32_simd(query, &kv.k[k..k + dim]) * scale;
                    }
                    softmax_f32_simd(scores);
                    let dst = t * qd + head * dim;
                    for (j, &weight) in scores.iter().enumerate() {
                        let k = offset + j * kd;
                        axpy_f32_simd(weight, &kv.v[k..k + dim], &mut attn[dst..dst + dim]);
                    }
                }
            }
            request.project(&layer.output, attn, tmp, n, delta)?;
            residual(h, tmp, layer.post_attention.as_deref(), eps, norm);
            normalize_rows(h, &layer.ffn_norm, eps, norm);
            let ff = n * layer.gate.weight.ne1();
            let gate = &mut self.gate[..ff];
            let up = &mut self.up[..ff];
            request.project(&layer.gate, norm, gate, n, delta)?;
            request.project(&layer.up, norm, up, n, delta)?;
            if gemma {
                for v in gate.iter_mut() { *v = gelu_tanh_f32_scalar(*v); }
            } else {
                silu_f32_simd(gate);
            }
            for (v, &u) in gate.iter_mut().zip(up.iter()) { *v *= u; }
            request.project(&layer.down, gate, tmp, n, delta)?;
            residual(h, tmp, layer.post_ffn.as_deref(), eps, norm);
            if let Some(ple) = &layer.ple {
                let p = ple.gate.weight.ne1();
                let gate = &mut self.gate[..n * p];
                request.project(&ple.gate, h, gate, n, delta)?;
                for (t, row) in gate.chunks_exact_mut(p).enumerate() {
                    let start = (t * dec.layers.len() + i) * p;
                    for (v, &z) in row.iter_mut().zip(&self.ple[start..start + p]) {
                        *v = gelu_tanh_f32_scalar(*v) * z;
                    }
                }
                request.project(&ple.proj, gate, tmp, n, delta)?;
                residual(h, tmp, Some(&ple.norm), eps, norm);
            }
            if layer.scale != 1.0 { scale_f32_inplace(h, layer.scale); }
        }
        rms_norm_f32_simd(&h[(n - 1) * d..], Some(&dec.norm), eps, &mut self.last);
        anyhow::ensure!(self.last.iter().all(|x| x.is_finite()), "non-finite decoder output");
        Ok(())
    }

    fn logits(&mut self) -> Result<()> {
        checkpoint(self.request.cancel)?;
        let m = self.request.model;
        let dec = &m.weights;
        self.logits.resize(dec.head.ne1(), 0.0);
        m.gguf.matmat(&dec.head, &self.last, &mut self.logits, 1, Some(&m.pool));
        if dec.softcap > 0.0 {
            for v in &mut self.logits { *v = softcap(*v, dec.softcap); }
        }
        checkpoint(self.request.cancel)
    }

    fn best_allowed(&mut self, mask: &[u64]) -> Result<u32> {
        let m = self.request.model;
        let count = mask.iter().map(|w| w.count_ones() as usize).sum::<usize>();
        anyhow::ensure!(count > 0, "no valid JSON continuation");
        let sparse = count <= m.weights.head.ne1() / m.pool.worker_count().max(1);
        if !sparse { self.logits()?; }
        let mut best = None;
        for (word, &value) in mask.iter().enumerate() {
            let mut bits = value;
            if bits == 0 { continue; }
            checkpoint(self.request.cancel)?;
            while bits != 0 {
                let id = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let score = if sparse {
                    let z = m.gguf.project_row(&m.weights.head, id, &self.last)?;
                    softcap(z, m.weights.softcap)
                } else {
                    self.logits[id]
                };
                anyhow::ensure!(score.is_finite(), "invalid JSON token score");
                if best.is_none_or(|(_, v)| score > v) { best = Some((id as u32, score)); }
            }
        }
        Ok(best.context("empty JSON token mask")?.0)
    }

    fn choice_scores(&mut self, pos: usize, sequences: &[Vec<u32>]) -> Result<Vec<f64>> {
        let m = self.request.model;
        if sequences.iter().all(|ids| ids.len() == 1) {
            return sequences.iter().map(|ids| {
                checkpoint(self.request.cancel)?;
                let v = m.gguf.project_row(&m.weights.head, ids[0] as usize, &self.last)?;
                Ok(softcap(v, m.weights.softcap) as f64)
            }).collect();
        }
        // Depth-first traversal grouped by common prefix. Save only scalar
        // edge scores for siblings, so no KV or vocabulary-sized clones.
        let mut scores = vec![0.0; sequences.len()];
        let mut order: Vec<_> = (0..sequences.len()).collect();
        order.sort_unstable_by_key(|&i| &sequences[i]);
        let mut stack = vec![(0, order.len(), 0)];
        while let Some((mut lo, hi, depth)) = stack.pop() {
            if depth != 0 {
                self.forward(pos + depth - 1, &[Input::Token(sequences[order[lo]][depth - 1])])?;
            }
            self.logits()?;
            let (max, log_sum) = log_normalizer(&self.logits);
            while lo < hi {
                let id = sequences[order[lo]][depth];
                let logp = (self.logits[id as usize] - max) as f64 - log_sum;
                let mut next = lo;
                while next < hi && sequences[order[next]][depth] == id {
                    scores[order[next]] += logp;
                    next += 1;
                }
                while lo < next && sequences[order[lo]].len() == depth + 1 { lo += 1; }
                if lo < next { stack.push((lo, next, depth + 1)); }
                lo = next;
            }
        }
        Ok(scores)
    }
}

// Only static, host-supplied sensor instructions are registered. No user
// transcript, waveform or soft audio row is retained. The owning model
// supplies both the tokenizer and immutable audio adapter.
#[derive(Default)]
struct AudioInstruction {
    rows: parking_lot::Mutex<Option<Arc<Vec<Kv>>>>,
}

/// CPU-only multimodal audio-language engine for T1 (Gemma 4 E4B + LoRA).
pub struct NativeCpuAudioLlm {
    pub arch: AudioLlmArch,
    gguf: GgufModel,
    encoder: AudioEncoder,
    lora: Option<GgufLoraAdapter>,
    weights: Decoder,
    tokenizer: FastGgufTokenizer,
    decoder: TokenDecoder,
    json_vocabulary: OnceLock<JsonVocabulary>,
    instructions: parking_lot::Mutex<HashMap<Vec<u32>, Arc<AudioInstruction>>>,
    pool: Arc<ECoreThreadPool>,
    n_embd: usize,
}

impl NativeCpuAudioLlm {
    pub fn open_gemma4_e4b(
        model_path: impl AsRef<Path>,
        mmproj_path: impl AsRef<Path>,
        lora_path: Option<&Path>,
        threads: usize,
    ) -> Result<Self> {
        let gguf = GgufModel::open(model_path)?;
        let pool = Arc::new(ECoreThreadPool::new(Some(threads.max(1))));
        let enc = Gemma4AudioEncoder::open(mmproj_path, &pool)?;
        let n_embd = gguf.meta_usize("gemma4.embedding_length").context("missing Gemma width")?;
        anyhow::ensure!(
            enc.proj_dim == n_embd,
            "gemma4a projector width mismatch: encoder={} != lm.n_embd={n_embd}",
            enc.proj_dim
        );
        let encoder = AudioEncoder::Gemma4(enc);
        let lora = match lora_path {
            Some(p) => {
                let adapter = GgufLoraAdapter::open(p)?;
                adapter.validate_against_base(&gguf)?;
                Some(adapter)
            }
            _ => None,
        };
        let tokenizer = FastGgufTokenizer::from_gguf(&gguf)?;
        let decoder = TokenDecoder::from_gguf(&gguf)?;
        let arch = AudioLlmArch::Gemma4E4b;
        let weights = Decoder::bind(&gguf, lora.as_ref(), arch)?;
        Ok(Self {
            arch, n_embd, weights, gguf, encoder, lora, tokenizer, decoder,
            instructions: Default::default(),
            json_vocabulary: OnceLock::new(), pool,
        })
    }

    pub fn has_lora(&self) -> bool {
        self.lora.is_some()
    }

    pub fn lora_pair_count(&self) -> usize {
        self.lora.as_ref().map(|l| l.pair_count()).unwrap_or(0)
    }

    pub fn worker_count(&self) -> usize {
        self.pool.worker_count()
    }

    fn request<'a>(&'a self, adapter: AudioAdapter, cancel: Cancel<'a>) -> Request<'a> {
        Request {
            model: self,
            adapter: match adapter {
                AudioAdapter::Base => None,
                AudioAdapter::Audio => self.lora.as_ref(),
            },
            cancel,
        }
    }

    pub fn encode_audio_pcm(&self, pcm: &[f32]) -> Result<(usize, Vec<f32>)> {
        self.encode_audio_pcm_cancellable(pcm, &|| false)
    }

    pub fn encode_audio_pcm_cancellable(&self, pcm: &[f32], cancel: Cancel<'_>) -> Result<(usize, Vec<f32>)> {
        checkpoint(cancel)?;
        let (count, rows) = match &self.encoder {
            AudioEncoder::Gemma4(enc) => {
                let (frames, mel) = enc.mel.compute_checked(pcm, cancel)?;
                let encoded = enc.encode(&mel, frames, &self.pool, cancel)?;
                anyhow::ensure!(encoded.0 == frames.div_ceil(4), "incorrect Gemma audio length");
                encoded
            }
        };
        checkpoint(cancel)?;
        anyhow::ensure!(count > 0 && count.checked_mul(self.n_embd) == Some(rows.len()), "invalid audio encoder length");
        anyhow::ensure!(rows.iter().all(|v| v.is_finite()), "non-finite audio embedding");
        Ok((count, rows))
    }

    fn prompt(&self, text: &str) -> Prompt {
        Prompt { before: Vec::new(), after: self.tokenizer.complete_prompt(text) }
    }

    /// Split only between complete four-row SIMD groups. The remaining
    /// instruction tokens and all audio rows use the same reduction order
    /// as in a cold request.
    pub fn prepare_audio_instruction(&self, text: &'static str, cancel: Cancel<'_>) -> Result<usize> {
        checkpoint(cancel)?;
        anyhow::ensure!(self.arch == AudioLlmArch::Gemma4E4b, "expected Gemma instruction");
        let prompt = Prompt::gemma(&self.tokenizer, text, true, "")?;
        prompt.occupancy(1, 1, self.weights.context)?;
        let n = prompt.before.len() / 4 * 4;
        if n == 0 { return Ok(0); }
        let slot = self.instructions.lock().entry(prompt.before.clone()).or_default().clone();
        let mut guard = loop {
            checkpoint(cancel)?;
            if let Some(slot) = slot.rows.try_lock_for(std::time::Duration::from_millis(2)) {
                break slot;
            }
        };
        if guard.is_none() {
            let mut state = DecodeState::new(self.request(AudioAdapter::Audio, cancel), n);
            let mut tile = Vec::with_capacity(PREFILL_TILE);
            for (i, ids) in prompt.before[..n].chunks(PREFILL_TILE).enumerate() {
                tile.clear();
                tile.extend(ids.iter().copied().map(Input::Token));
                state.forward(i * PREFILL_TILE, &tile)?;
            }
            checkpoint(cancel)?;
            *guard = Some(Arc::new(state.kv));
        }
        Ok(n)
    }

    fn prefill<'a>(&'a self, prompt: &Prompt, audio: &[f32], required: usize, adapter: AudioAdapter, cancel: Cancel<'a>) -> Result<(usize, DecodeState<'a>)> {
        anyhow::ensure!(audio.len() % self.n_embd == 0, "misaligned encoded audio");
        let used = prompt.occupancy(audio.len() / self.n_embd, required, self.weights.context)?;
        let mut state = DecodeState::new(self.request(adapter, cancel), used);
        let mut reused = 0;
        if adapter == AudioAdapter::Audio && !audio.is_empty() {
            let slot = self.instructions.lock().get(&prompt.before).cloned();
            if let Some(prefix) = slot.and_then(|entry| entry.rows.try_lock()?.clone()) {
                for (dst, src) in state.kv.iter_mut().zip(prefix.iter()) {
                    checkpoint(cancel)?;
                    dst.k.extend_from_slice(&src.k);
                    dst.v.extend_from_slice(&src.v);
                }
                reused = prompt.before.len() / 4 * 4;
            }
        }
        state.prefill(prompt, audio, reused)?;
        Ok((used, state))
    }

    pub fn choose_option_from_pcm(&self, pcm: &[f32], prompt: &str, candidates: &[&str]) -> Result<usize> {
        let (audio, adapter) = if pcm.is_empty() {
            (Vec::new(), AudioAdapter::Base)
        } else {
            (self.encode_audio_pcm(pcm)?.1, AudioAdapter::Audio)
        };
        self.choose_option_encoded(&audio, prompt, candidates, adapter, &|| false)
    }

    pub fn choose_option_encoded(&self, audio: &[f32], prompt: &str, candidates: &[&str], adapter: AudioAdapter, cancel: Cancel<'_>) -> Result<usize> {
        self.choose_continuation(audio, prompt, "", candidates, adapter, cancel)
    }

    pub fn choose_continuation(&self, audio: &[f32], prompt: &str, assistant_prefix: &str, candidates: &[&str], adapter: AudioAdapter, cancel: Cancel<'_>) -> Result<usize> {
        checkpoint(cancel)?;
        anyhow::ensure!((adapter == AudioAdapter::Base || !audio.is_empty()) && !candidates.is_empty(), "missing audio or candidates");
        let mut sequences = Vec::with_capacity(candidates.len());
        for &candidate in candidates {
            let ids = self.tokenizer.lookup_token(candidate).map_or_else(|| self.tokenizer.fragment(candidate), |id| vec![id]);
            anyhow::ensure!(!ids.is_empty() && ids.iter().all(|&id| (id as usize) < self.weights.head.ne1()), "invalid candidate tokens");
            sequences.push(ids);
        }
        let required = sequences.iter().map(Vec::len).max().unwrap();
        let frame = match (self.arch, audio.is_empty()) {
            (AudioLlmArch::Gemma4E4b, false) => Prompt::gemma(&self.tokenizer, prompt, true, assistant_prefix)?,
            (_, true) => self.prompt(prompt),
        };
        let (pos, mut state) = self.prefill(&frame, audio, required, adapter, cancel)?;
        let scores = state.choice_scores(pos, &sequences)?;
        anyhow::ensure!(scores.iter().all(|v| v.is_finite()), "invalid candidate score");
        Ok((1..scores.len()).fold(0, |best, i| if scores[i] > scores[best] { i } else { best }))
    }

    /// Project only admissible rows for small decisions. Free string bodies use
    /// the full parallel head, with the same softcap and lowest-ID tie break.
    pub fn generate_gemma_json(
        &self, audio: &[f32], prompt: &str, schema: &serde_json::Value,
        adapter: AudioAdapter, cancel: Cancel<'_>,
    ) -> Result<String> {
        checkpoint(cancel)?;
        anyhow::ensure!(self.arch == AudioLlmArch::Gemma4E4b
            && (adapter != AudioAdapter::Audio || !audio.is_empty()), "expected Gemma input");
        let mut fsm = JsonSchemaFsm::try_compile(schema)?;
        let types = self.gguf.meta_i32_array("tokenizer.ggml.token_type").context("missing token types")?;
        anyhow::ensure!(types.len() == self.decoder.pieces.len() && types.len() == self.weights.head.ne1(),
            "inconsistent Gemma vocabulary");
        let vocab = self.json_vocabulary.get_or_init(|| JsonVocabulary::gemma(&self.decoder.pieces, types));
        // Supply the deterministic first key as part of the assistant prefix.
        // No choice or free-text value is preselected.
        let key = schema["required"].get(0).and_then(serde_json::Value::as_str).context("missing first JSON field")?;
        let prefix = format!("{{{}:", serde_json::to_string(key)?);
        anyhow::ensure!(fsm.advance_bytes(prefix.as_bytes()), "incompatible JSON prefix");
        let input = Prompt::gemma(&self.tokenizer, prompt, !audio.is_empty(), &prefix)?;
        let (base, mut state) = self.prefill(&input, audio, 1, adapter, cancel)?;
        let budget = crate::generation_budget(crate::RUNAWAY_MAX_TOKENS, base, self.weights.context);
        let mut used = 0;
        let mut bytes = prefix.into_bytes();
        while !fsm.is_complete() {
            checkpoint(cancel)?;
            anyhow::ensure!(used < budget, "unfinished JSON at context boundary");
            let mask = fsm.build_token_bitmask_indexed(&vocab.bytes, &vocab.index, None);
            let id = state.best_allowed(&mask)?;
            let piece = &vocab.bytes[id as usize];
            anyhow::ensure!(fsm.advance_bytes(piece), "inadmissible JSON token");
            bytes.extend_from_slice(piece);
            if fsm.is_complete() { break; }
            let limit = (budget - used).min(PREFILL_TILE).min(base);
            let forced = fsm.collect_forced_tokens_indexed(&vocab.bytes, &vocab.index, limit - 1);
            let mut batch = Vec::with_capacity(1 + forced.len());
            batch.push(Input::Token(id));
            for next in forced {
                bytes.extend_from_slice(&vocab.bytes[next as usize]);
                batch.push(Input::Token(next));
            }
            if fsm.is_complete() { break; }
            state.forward(base + used, &batch)?;
            used += batch.len();
        }
        checkpoint(cancel)?;
        Ok(String::from_utf8(bytes)?)
    }

    pub fn generate_encoded(&self, audio: &[f32], prompt: &str, max_tokens: usize, stop: Option<char>, adapter: AudioAdapter, cancel: Cancel<'_>) -> Result<String> {
        anyhow::ensure!(self.arch == AudioLlmArch::Gemma4E4b && !audio.is_empty(), "expected Gemma audio");
        let frame = Prompt::gemma(&self.tokenizer, prompt, true, "")?;
        self.generate(&frame, audio, max_tokens, stop, adapter, cancel)
    }

    /// Text-only generation uses the base model.
    pub fn generate_text(&self, prompt: &str, max_tokens: usize) -> Result<String> {
        self.generate_text_cancellable(prompt, max_tokens, AudioAdapter::Base, &|| false)
    }

    pub fn generate_text_cancellable(&self, prompt: &str, max_tokens: usize, adapter: AudioAdapter, cancel: Cancel<'_>) -> Result<String> {
        self.generate(&self.prompt(prompt), &[], max_tokens, None, adapter, cancel)
    }

    fn generate(&self, prompt: &Prompt, audio: &[f32], max_tokens: usize, stop: Option<char>, adapter: AudioAdapter, cancel: Cancel<'_>) -> Result<String> {
        let (pos, mut state) = self.prefill(prompt, audio, usize::from(max_tokens > 0), adapter, cancel)?;
        let budget = crate::generation_budget(max_tokens, pos, self.weights.context);
        let boundary = self.tokenizer.lookup_token("<turn|>");
        let mut ids = Vec::new();
        for i in 0..budget {
            state.logits()?;
            let best = (1..state.logits.len()).fold(0, |best, j| if state.logits[j] > state.logits[best] { j } else { best });
            anyhow::ensure!(state.logits[best].is_finite(), "invalid output logit");
            let id = best as u32;
            if Some(id) == self.tokenizer.eos_id || Some(id) == boundary { break; }
            ids.push(id);
            if stop.is_some_and(|ch| self.decoder.decode(&[id]).contains(ch)) || i + 1 == budget { break; }
            state.forward(pos + i, &[Input::Token(id)])?;
        }
        checkpoint(cancel)?;
        Ok(self.decoder.decode(&ids))
    }

    pub fn open_from_manifest(manifest_path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let p = manifest_path.as_ref();
        let raw = std::fs::read_to_string(p)
            .with_context(|| format!("read audio manifest {}", p.display()))?;
        let clean = raw.strip_prefix(char::from_u32(0xfeff).unwrap()).unwrap_or(&raw);
        let val: serde_json::Value = serde_json::from_str(clean)
            .with_context(|| format!("parse audio manifest {}", p.display()))?;
        let base_dir = p.parent().unwrap_or_else(|| Path::new("."));
        let resolve = |s: &str| {
            let pb = Path::new(s);
            if pb.is_absolute() {
                pb.to_path_buf()
            } else {
                std::fs::canonicalize(base_dir.join(pb)).unwrap_or_else(|_| base_dir.join(pb))
            }
        };
        let files: Vec<_> = val
            .get("model_files")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("manifest missing model_files"))?
            .iter()
            .filter_map(|e| e.get("path").and_then(|x| x.as_str()).map(resolve))
            .collect();
        let projector = |p: &Path| p.file_name()
            .is_some_and(|name| name.to_string_lossy().to_ascii_lowercase().contains("mmproj"));
        let mmproj = files
            .iter()
            .find(|f| projector(f))
            .cloned()
            .ok_or_else(|| anyhow!("manifest missing mmproj"))?;
        let main_gguf = files
            .iter()
            .find(|f| !projector(f))
            .cloned()
            .ok_or_else(|| anyhow!("manifest missing main gguf"))?;
        let lora = val
            .get("lora_file")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(resolve);
        Self::open_gemma4_e4b(main_gguf, mmproj, lora.as_deref(), threads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_includes_audio_suffix_and_all_candidate_tokens() {
        let prompt = Prompt { before: vec![1; 900], after: vec![2; 20] };
        assert_eq!(prompt.occupancy(100, 4, 1024).unwrap(), 1020);
        assert!(prompt.occupancy(100, 5, 1024).is_err());
        assert!(prompt.occupancy(usize::MAX, 1, 1024).is_err());
    }

    #[test]
    #[ignore = "requires public Gemma E4B base and projector only"]
    fn gemma_public_choice_and_adapter_isolation() -> Result<()> {
        let root = std::env::var("WIFE_BODY_MODELS_DIR")?;
        let dir = Path::new(&root).join("asr/gemma4-e4b-audio");
        let mut m = NativeCpuAudioLlm::open_gemma4_e4b(
            dir.join("gemma-4-E4B_q4_0-it.gguf"),
            dir.join("gemma-4-E4B-it-mmproj.gguf"), None, 6)?;
        let full = "A ".repeat(750) + "B";
        let prompt = m.prompt(&full);
        assert!(prompt.after.len() > 512);
        assert_eq!(prompt.after, m.tokenizer.encode(&full, m.weights.context));
        let body = m.tokenizer.fragment(&full);
        assert_eq!(&prompt.after[1..1 + body.len()], body.as_slice());
        assert_eq!(m.decoder.decode(&body), full);

        // Supply a deterministic rank-one update entirely in memory.
        let w = &m.weights.layers[0].output.weight;
        let (input, output) = (w.ne0(), w.ne1());
        let values: Vec<_> = (0..input + output).map(|i| (i as f32 * 0.37).sin() * 0.05).collect();
        let tensor = |cols, rows, offset| GgufTensor {
            dims: vec![cols, rows], dtype: crate::embed_cpu::GgmlDtype::F32,
            offset, byte_len: cols * rows * 4,
        };
        let pair = LoraPair { a: tensor(input, 1, 0), b: tensor(1, output, 4 * input), scale: 1.0 };
        let adapter = GgufLoraAdapter {
            gguf: GgufModel::test_f32_storage(&values)?, alpha: 1.0,
            pairs: HashMap::from([("blk.0.attn_output.weight".to_owned(), pair)]),
        };
        adapter.validate_against_base(&m.gguf)?;
        m.weights = Decoder::bind(&m.gguf, Some(&adapter), m.arch)?;
        m.lora = Some(adapter);
        let pcm: Vec<_> = (0..2560).map(|i| 0.2 * (i as f32 * 0.12).sin()).collect();
        let (count, audio) = m.encode_audio_pcm(&pcm)?;
        let short = m.prompt("A");
        let eval = |adapter, rows: &[f32]| -> Result<Vec<f32>> {
            Ok(m.prefill(&short, rows, 1, adapter, &|| false)?.1.last)
        };
        let on = eval(AudioAdapter::Audio, &audio)?;
        let off = eval(AudioAdapter::Base, &[])?;
        assert_ne!(on, eval(AudioAdapter::Base, &audio)?);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| eval(AudioAdapter::Audio, &audio));
            assert_eq!(off, eval(AudioAdapter::Base, &[])?);
            assert_eq!(on, worker.join().unwrap()?);
            Ok(())
        })?;
        let (pos, mut state) = m.prefill(&short, &audio, 3, AudioAdapter::Audio, &|| false)?;
        let mut serial = DecodeState::new(m.request(AudioAdapter::Audio, &|| false), pos);
        for (i, row) in audio.chunks_exact(m.n_embd).enumerate() { serial.forward(i, &[Input::Audio(row)])?; }
        for (i, &id) in short.after.iter().enumerate() { serial.forward(i + count, &[Input::Token(id)])?; }
        let delta = on.iter().zip(&serial.last).map(|(a,b)| (a-b).abs()).fold(0.0, f32::max);
        println!("Gemma tokens={} positions={pos} serial max_abs_diff={delta}",prompt.after.len());
        assert!(delta < 0.01);
        // Exercise the real Gemma turn and audio boundaries, including an
        // instruction whose length does not fill a prefill tile.
        let instruction = "1 + 2 + 3 + 4";
        let frame = Prompt::gemma(&m.tokenizer, instruction, true, "")?;
        assert_eq!(m.decoder.decode(&frame.before), format!("<bos><|turn>user\n{instruction}<|audio>"));
        assert_eq!(m.decoder.decode(&frame.after), "<audio|><turn|>\n<|turn>model\n");
        let framed = |rows: &[f32], adapter| -> Result<Vec<f32>> {
            Ok(m.prefill(&frame, rows, 1, adapter, &|| false)?.1.last)
        };
        let cold = framed(&audio, AudioAdapter::Audio)?;
        let cold_base = framed(&audio, AudioAdapter::Base)?;
        let kept = m.prepare_audio_instruction(instruction, &|| false)?;
        assert!(kept > 0 && kept % 4 == 0 && kept <= frame.before.len());
        assert_eq!(cold, framed(&audio, AudioAdapter::Audio)?);
        assert_eq!(cold_base, framed(&audio, AudioAdapter::Base)?);
        assert_ne!(cold, framed(&vec![0.; audio.len()], AudioAdapter::Audio)?);
        let a = m.tokenizer.required_id("A")?;
        let b = m.tokenizer.required_id("B")?;
        let rows = state.choice_scores(pos, &[vec![a], vec![b]])?;
        assert!(state.logits.is_empty());
        state.logits()?;
        assert_eq!(rows, [state.logits[a as usize] as f64, state.logits[b as usize] as f64]);
        let sequences = [vec![a,b],vec![b,a],vec![a,a],vec![a],vec![a,b]];
        let scores = state.choice_scores(pos, &sequences)?;
        for (ids, actual) in sequences.iter().zip(scores) {
            let (_, mut oracle) = m.prefill(&short, &audio, ids.len(), AudioAdapter::Audio, &|| false)?;
            let mut expected = 0.0;
            for (i, &id) in ids.iter().enumerate() {
                oracle.logits()?;
                let (max, logsum) = log_normalizer(&oracle.logits);
                expected += (oracle.logits[id as usize] - max) as f64 - logsum;
                if i + 1 < ids.len() { oracle.forward(pos + i, &[Input::Token(id)])?; }
            }
            assert_eq!(actual, expected);
        }
        assert_eq!(m.choose_option_encoded(&audio, "A", &["A", "A"], AudioAdapter::Audio, &|| false)?, 0);
        Ok(())
    }

    #[test]
    fn test_audio_pcm_ring_wraparound_and_mel() {
        let mut ring = AudioPcmRing::with_capacity_secs(1);
        ring.push(&vec![1.0f32; 12_000]);
        ring.push(&vec![2.0f32; 8_000]);
        assert_eq!(ring.len(), 16_000);
        let mut out = Vec::new();
        ring.snapshot_last(10_000, &mut out);
        assert_eq!(out.len(), 10_000);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[9_999], 2.0);

        let mel = AudioMelExtractor::new_128mel(AUDIO_SAMPLE_RATE).expect("mel init");
        let tone: Vec<f32> = (0..1600)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin())
            .collect();
        let (frames, feats) = mel.compute(&tone).expect("mel compute");
        assert_eq!((mel.win_len, mel.hop_len, mel.n_fft), (320, 160, 512));
        assert_eq!(frames, 9);
        assert_eq!(feats.len(), 9 * 128);
        for n in [0, 1, 160, 161, 320, 321, 640, 641, 16000, 32000] {
            let (count, values) = mel.compute(&vec![0.0; n]).unwrap();
            assert_eq!(count, n.saturating_sub(160).div_ceil(160));
            assert!(values.iter().all(|x| (*x - 1e-3f32.ln()).abs() < 1e-6));
        }
        assert!(feats.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_gemma4_e4b_and_lora_in_process_encode() {
        let Ok(models_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else { return };
        let root = Path::new(&models_dir).join("asr/gemma4-e4b-audio");
        let model = root.join("gemma-4-E4B_q4_0-it.gguf");
        let mmproj = root.join("gemma-4-E4B-it-mmproj.gguf");
        let lora = root.join("e4b-audio-lora.gguf");
        let t0 = std::time::Instant::now();
        let llm = NativeCpuAudioLlm::open_gemma4_e4b(&model, &mmproj, Some(&lora), 8)
            .expect("open real E4B + mmproj + LoRA");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(llm.lora_pair_count(), 258);
        println!(
            "[AUDIO LLM CPU] E4B loaded in {load_ms:.1} ms | layers={} | lora_pairs={} | workers={}",
            llm.weights.layers.len(),
            llm.lora_pair_count(),
            llm.worker_count()
        );
        // Feed 0.16s synthetic audio directly through the in-process Conformer encoder (zero WAV/HTTP/subprocess).
        let pcm: Vec<f32> = (0..2560)
            .map(|i| 0.15 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 16000.0).sin())
            .collect();
        let t1 = std::time::Instant::now();
        let (n_tok, emb) = llm.encode_audio_pcm(&pcm).expect("encode audio PCM");
        let enc_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(n_tok > 0 && emb.len() == n_tok * llm.n_embd);
        assert!(emb.iter().all(|v| v.is_finite()));
        println!("[AUDIO LLM CPU] E4B encode_audio_pcm tokens={n_tok} latency={enc_ms:.1} ms finite=true");
    }

    #[test]
    fn test_h07_gemma4_rope_freqs_and_scale() {
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        let orig = x.clone();
        // Pair 0 rotates (factor=1.0), pair 1 stays untouched (factor=1e30).
        crate::embed_cpu::apply_rope_neox_with_freqs_inplace(&mut x, 5, 4, 4, 10_000.0, Some(&[1.0, 1e30]));
        assert!((x[0] - orig[0]).abs() > 1e-3 || (x[2] - orig[2]).abs() > 1e-3);
        assert_eq!(x[1].to_bits(), orig[1].to_bits());
        assert_eq!(x[3].to_bits(), orig[3].to_bits());
    }

    #[test]
    fn test_h08_gemma4a_rel_pos_emb_layout() {
        let pe = build_gemma4a_rel_pos_emb(8);
        assert_eq!(pe.len(), GEMMA4A_RPE_LEN * 8);
        // Last row is pos_id = 0 => sin=0, cos=1
        let last = &pe[GEMMA4A_MAX_PAST * 8..];
        for i in 0..4 {
            assert!(last[i].abs() < 1e-6);
            assert!((last[4 + i] - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_m18_m19_mel_validation() {
        assert!(AudioMelExtractor::new_128mel(0).is_err());
        let mel44 = AudioMelExtractor::new_128mel(44_100).expect("44.1kHz mel");
        assert!(mel44.n_fft >= mel44.win_len);
        assert_eq!(mel44.win_len, 882);
        let err = mel44.compute(&vec![f32::NAN; 1102]).unwrap_err().to_string();
        assert!(err.contains("non-finite"), "unexpected error: {err}");
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_m20_real_gemma4_lora_request_isolation() {
        let Ok(models_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else { return };
        let root = Path::new(&models_dir).join("asr/gemma4-e4b-audio");
        let model = root.join("gemma-4-E4B_q4_0-it.gguf");
        let mmproj = root.join("gemma-4-E4B-it-mmproj.gguf");
        let lora = root.join("e4b-audio-lora.gguf");
        let llm = NativeCpuAudioLlm::open_gemma4_e4b(&model, &mmproj, Some(&lora), 4).unwrap();
        let ids = [10, 11];
        let eval = |adapter| {
            let mut state = DecodeState::new(llm.request(adapter, &|| false), ids.len());
            state.forward(0, &ids.map(Input::Token)).unwrap();
            state.last
        };
        let on = eval(AudioAdapter::Audio);
        let off = eval(AudioAdapter::Base);
        assert_ne!(on, off);
        std::thread::scope(|scope| {
            let audio = scope.spawn(|| eval(AudioAdapter::Audio));
            assert_eq!(eval(AudioAdapter::Base), off);
            assert_eq!(audio.join().unwrap(), on);
        });
    }

    #[test]
    fn audio_encoders_reject_missing_clip_audio_metadata() {
        let dir = std::env::temp_dir().join(format!(
            "wife_audio_meta_strict_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("empty_meta.gguf");
        // Valid GGUF v3 header with 0 tensors and 0 metadata KV pairs.
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&path, raw).unwrap();

        let pool = ECoreThreadPool::new(Some(1));
        let err_gemma = Gemma4AudioEncoder::open(&path, &pool).err().unwrap().to_string();
        assert!(
            err_gemma.contains("clip.audio.block_count"),
            "expected strict missing metadata error, got: {err_gemma}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
