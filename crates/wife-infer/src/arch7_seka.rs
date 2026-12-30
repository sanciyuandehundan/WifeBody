//! Arch-7 Inference Extensions for WifeBody Rust/CUDA:
//!   1. `.w4seka` binary codec + QSA prefill L1 spectral key editing + L1 prefix pinning
//!   2. 30L GDN 64K state decay protection (`DeltaS` / `DASC` on-device bounded surprise prior)
//!   3. `.w4mem` binary codec + `< 2 MiB` Memory Inception pre-RoPE canonical rule slots
//!   4. `.w4cv v2` binary codec (backwards-compatible with v1) + angular norm-preserving
//!      multi-channel tangent-space rotation + GCAD cropping (`ja_lock`, `anti_assistant_axis`)
//!
//! 100% byte- and math-aligned with `WifeBrain/tools/qwen4_engine/seka_memory_inception.py`
//! and `WifeBrain/tools/qwen4_engine/extract_cvec.py`.

use std::collections::{BTreeMap, HashSet};
#[cfg(any(test, not(cpu_only)))]
use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::codec::{f16_to_f32, f32_to_f16};
use crate::w4m::{
    align_up_u64, ARCH_ID_QWEN4_35B_A3B, PAGE_ALIGN, W4CV_MAGIC, W4M_FORMAT_VERSION, WeightCodec,
};
#[cfg(not(cpu_only))]
use crate::w4m::DEFAULT_TOTAL_L1_CAP;

#[cfg(not(cpu_only))]
use crate::cuda_ffi::{
    check_rt, qwen4_mem_inception_rotate_k_f32, CudaStream, DeviceBuffer, Qwen4Arch7QsaOpts,
    Qwen4GcadAxisParam, Qwen4MemInceptionRopeParams,
};
#[cfg(not(cpu_only))]
use crate::qwen4_runner::W4CV_ORDER;

// ---------------------------------------------------------------------------
// Exact binary format constants matching seka_memory_inception.py
// ---------------------------------------------------------------------------

pub const SEKA_MAGIC: [u8; 4] = *b"W4SK";
pub const SEKA_FORMAT_VERSION: u32 = 1;
pub const SEKA_HEADER_SIZE: usize = 64;
pub const SEKA_LAYER_ENTRY_SIZE: usize = 40;
pub const SEKA_PAYLOAD_ALIGN: u64 = 64;

pub const MEM_INCEPTION_MAGIC: [u8; 4] = *b"W4MI";
pub const MEM_INCEPTION_FORMAT_VERSION: u32 = 1;
pub const MEM_INCEPTION_FLAG_NEAR_QUERY: u32 = 1 << 0;
pub const MEM_INCEPTION_MAX_BYTES: usize = 2 * 1024 * 1024;
pub const MEM_HEADER_SIZE: usize = 64;
pub const MEM_LAYER_ENTRY_SIZE: usize = 32;
pub const MEM_PAYLOAD_ALIGN: u64 = 64;

pub const W4CV_HEADER_SIZE: usize = 128;
pub const W4CV_V1_CONTAINER_VERSION: u32 = W4M_FORMAT_VERSION; // 2
pub const W4CV_V2_CONTAINER_VERSION: u32 = 3;
pub const W4CV_V2_SCHEMA_VERSION: u16 = 2;

pub const W4CV_FLAG_ANGULAR_ROTATION: u32 = 1 << 0;
pub const W4CV_FLAG_GCAD_CROPPING: u32 = 1 << 1;
pub const W4CV_FLAG_HAS_JA_LOCK: u32 = 1 << 2;
pub const W4CV_FLAG_HAS_ANTI_ASSISTANT: u32 = 1 << 3;
pub const W4CV_FLAG_HAS_AXIS_META: u32 = 1 << 4;

pub const STEERING_MODE_LINEAR: u16 = 0;
pub const STEERING_MODE_ANGULAR_GCAD: u16 = 1;

pub const GATE_MODE_ALWAYS: i32 = 0;
pub const GATE_MODE_BELOW_COS: i32 = 1;
pub const GATE_MODE_ABOVE_COS: i32 = 2;

pub const DEFAULT_GCAD_MAX_ANGLE_RAD: f32 = 0.35;
pub const DEFAULT_GCAD_MAX_DELTA_RATIO: f32 = 0.35;
pub const DEFAULT_GCAD_CROP_COS_MIN: f32 = 0.55;
pub const DEFAULT_GCAD_CROP_COS_MAX: f32 = 0.90;

/// Default PASTA pre-softmax additive QK logit boost for L1 system tokens (`0.0` = disabled by default).
pub const DEFAULT_PASTA_ALPHA: f32 = 0.0;

/// Configurable zero-weight QSA L1 prefix pinning + optional PASTA attention reweighting (`I2b`).
///
/// Disabled by default (`0` tokens, `pasta_alpha = 0.0`). Active whenever `l1_token_end > 0`:
/// - All QSA blocks overlapping `[0, l1_token_end)` are force-pinned via additive union
///   (never evicted even when `l1_token_end > qsa_budget`, e.g. 964-tok natural L1 > 512).
/// - All key positions `k < l1_token_end` receive `+pasta_alpha` pre-softmax QK bias.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct L1PrefixPinConfig {
    pub l1_token_end: usize,
    pub pasta_alpha: f32,
}

impl Default for L1PrefixPinConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl L1PrefixPinConfig {
    pub const fn disabled() -> Self {
        Self {
            l1_token_end: 0,
            pasta_alpha: 0.0,
        }
    }

    pub const fn new(l1_token_end: usize) -> Self {
        Self {
            l1_token_end,
            pasta_alpha: DEFAULT_PASTA_ALPHA,
        }
    }

    pub const fn with_alpha(l1_token_end: usize, pasta_alpha: f32) -> Self {
        Self {
            l1_token_end,
            pasta_alpha,
        }
    }

    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.l1_token_end > 0
    }

    #[inline]
    pub fn pin_blocks(&self, compress_ratio: usize) -> i32 {
        if self.l1_token_end == 0 || compress_ratio == 0 {
            0
        } else {
            self.l1_token_end.div_ceil(compress_ratio) as i32
        }
    }

    #[inline]
    pub fn effective_pasta_alpha(&self) -> f32 {
        if self.l1_token_end > 0 && self.pasta_alpha.is_finite() && self.pasta_alpha >= 0.0 {
            self.pasta_alpha
        } else {
            0.0
        }
    }

    #[inline]
    pub fn sanitized(self) -> Self {
        if self.l1_token_end == 0 {
            Self::disabled()
        } else {
            Self {
                l1_token_end: self.l1_token_end,
                pasta_alpha: self.effective_pasta_alpha(),
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.pasta_alpha.is_finite() && self.pasta_alpha >= 0.0,
            "pasta_alpha must be finite and >= 0.0, got {}",
            self.pasta_alpha
        );
        Ok(())
    }
}

/// CPU parity reference inputs for QSA L1 prefix pinning + PASTA attention reweighting.
pub struct QsaPinPastaCpuInput<'a> {
    /// `[m, nh, 2 * d]` interleaved `[q_head (d), gate (d)]` per query token and head.
    pub q_and_gate: &'a [f32],
    /// `[total_kv, nk, d]` FP32 keys (or FP16-rounded keys for exact GPU KV parity).
    pub k_rows: &'a [f32],
    /// `[total_kv, nk, d]` FP32 values.
    pub v_rows: &'a [f32],
    /// Optional `[m, stride]` block scores for sparse selection (`None` runs dense causal attention).
    pub block_scores: Option<&'a [f32]>,
    pub m: usize,
    pub seq_pos_base: usize,
    pub nh: usize,
    pub nk: usize,
    pub d: usize,
    pub compress_ratio: usize,
    pub keep_blocks: usize,
    pub score_stride: usize,
    pub config: L1PrefixPinConfig,
}

/// Deterministic CPU reference matching QSA additive-union L1 pinning + PASTA `+alpha`
/// across both dense causal prefill and sparse prefill/decode.
pub fn qsa_attention_l1_pin_pasta_cpu(input: &QsaPinPastaCpuInput<'_>) -> Result<Vec<f32>> {
    ensure!(input.m > 0 && input.nh > 0 && input.nk > 0 && input.d > 0);
    ensure!(input.nh % input.nk == 0);
    ensure!(input.compress_ratio > 0 && input.keep_blocks > 0);
    input.config.validate()?;

    let gqa = input.nh / input.nk;
    let inv_sqrt_d = 1.0f32 / (input.d as f32).sqrt();
    let pin_blocks = input.config.pin_blocks(input.compress_ratio) as usize;
    let pasta_end = if input.config.is_enabled() {
        input.config.l1_token_end
    } else {
        0
    };
    let pasta_alpha = input.config.effective_pasta_alpha();

    let mut out = vec![0.0f32; input.m * input.nh * input.d];
    for row in 0..input.m {
        let n = input.seq_pos_base + row + 1;
        let full = n / input.compress_ratio;
        let mut attended: Vec<usize> = Vec::new();
        if let Some(scores_all) = input.block_scores {
            if full <= pin_blocks + input.keep_blocks {
                attended.extend(0..n);
            } else {
                let row_scores = &scores_all[row * input.score_stride..row * input.score_stride + full];
                for tok in 0..(pin_blocks * input.compress_ratio) {
                    attended.push(tok);
                }
                let mut candidates: Vec<(usize, u32)> = (pin_blocks..full)
                    .map(|b| (b, row_scores[b].to_bits()))
                    .collect();
                candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for &(blk, _) in candidates.iter().take(input.keep_blocks) {
                    let base = blk * input.compress_ratio;
                    for off in 0..input.compress_ratio {
                        attended.push(base + off);
                    }
                }
                for tok in (full * input.compress_ratio)..n {
                    attended.push(tok);
                }
            }
        } else {
            attended.extend(0..n);
        }

        for h in 0..input.nh {
            let kvh = h / gqa;
            let q_off = (row * input.nh + h) * 2 * input.d;
            let q = &input.q_and_gate[q_off..q_off + input.d];
            let gate = &input.q_and_gate[q_off + input.d..q_off + 2 * input.d];

            let mut logits = Vec::with_capacity(attended.len());
            let mut peak = f32::NEG_INFINITY;
            for &tok in &attended {
                let k_off = (tok * input.nk + kvh) * input.d;
                let k = &input.k_rows[k_off..k_off + input.d];
                let mut dot = 0.0f32;
                for j in 0..input.d {
                    dot += q[j] * k[j];
                }
                let mut sc = dot * inv_sqrt_d;
                if tok < pasta_end {
                    sc += pasta_alpha;
                }
                if sc > peak {
                    peak = sc;
                }
                logits.push(sc);
            }

            let mut sum = 0.0f32;
            let mut acc = vec![0.0f32; input.d];
            for (&tok, &sc) in attended.iter().zip(&logits) {
                let w = (sc - peak).exp();
                sum += w;
                let v_off = (tok * input.nk + kvh) * input.d;
                let v = &input.v_rows[v_off..v_off + input.d];
                for j in 0..input.d {
                    acc[j] += w * v[j];
                }
            }

            let out_off = (row * input.nh + h) * input.d;
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for j in 0..input.d {
                let sig = 1.0f32 / (1.0f32 + (-gate[j]).exp());
                out[out_off + j] = acc[j] * inv_sum * sig;
            }
        }
    }
    Ok(out)
}

pub const JA_LOCK_AXIS: &str = "ja_lock";
pub const ANTI_ASSISTANT_AXIS: &str = "anti_assistant_axis";

const CANONICAL_EMOTIONS_16: [&str; 16] = [
    "love", "longing", "happy", "shy", "excited", "relaxed", "aroused", "aggrieved",
    "worried", "anxious", "scared", "sad", "frustrated", "sleepy", "puzzled", "angry",
];

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn float_codec_itemsize(codec: WeightCodec) -> Result<usize> {
    match codec {
        WeightCodec::Fp16 => Ok(2),
        WeightCodec::Fp32 => Ok(4),
        other => bail!("unsupported float codec {other:?}; expected Fp16 (1) or Fp32 (3)"),
    }
}

fn decode_float_slice(raw: &[u8], codec: WeightCodec, count: usize) -> Result<Vec<f32>> {
    let itemsize = float_codec_itemsize(codec)?;
    let expected = count
        .checked_mul(itemsize)
        .context("float slice size overflow")?;
    ensure!(
        raw.len() == expected,
        "float slice byte length {} != expected {}",
        raw.len(),
        expected
    );
    let mut out = Vec::with_capacity(count);
    match codec {
        WeightCodec::Fp16 => {
            for chunk in raw.chunks_exact(2) {
                let v = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                ensure!(v.is_finite(), "non-finite FP16 weight in Arch-7 sidecar");
                out.push(v);
            }
        }
        WeightCodec::Fp32 => {
            for chunk in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                ensure!(v.is_finite(), "non-finite FP32 weight in Arch-7 sidecar");
                out.push(v);
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

fn encode_float_slice(vals: &[f32], codec: WeightCodec) -> Result<Vec<u8>> {
    let itemsize = float_codec_itemsize(codec)?;
    let mut out = Vec::with_capacity(vals.len() * itemsize);
    match codec {
        WeightCodec::Fp16 => {
            for &v in vals {
                ensure!(v.is_finite(), "cannot encode non-finite FP16 value");
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        WeightCodec::Fp32 => {
            for &v in vals {
                ensure!(v.is_finite(), "cannot encode non-finite FP32 value");
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

// ===========================================================================
// 1. SEKA Spectral Key Editing (.w4seka)
// ===========================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct SekaLayerSpec {
    pub layer_idx: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rank_pos: usize,
    pub rank_neg: usize,
    /// Row-major `[num_kv_heads, rank_pos, head_dim]`.
    pub u_pos: Vec<f32>,
    /// Row-major `[num_kv_heads, rank_neg, head_dim]`.
    pub u_neg: Vec<f32>,
    /// Length `num_kv_heads`, finite >= 0.
    pub gain_pos: Vec<f32>,
    /// Length `num_kv_heads`, finite in [0, 1].
    pub gain_neg: Vec<f32>,
}

impl SekaLayerSpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.num_kv_heads >= 1 && self.head_dim >= 1,
            "invalid SEKA layer dimensions"
        );
        ensure!(
            self.rank_pos > 0 || self.rank_neg > 0,
            "SEKA layer {} requires rank_pos > 0 or rank_neg > 0",
            self.layer_idx
        );
        let up_expected = self
            .num_kv_heads
            .checked_mul(self.rank_pos)
            .and_then(|v| v.checked_mul(self.head_dim))
            .context("u_pos size overflow")?;
        let un_expected = self
            .num_kv_heads
            .checked_mul(self.rank_neg)
            .and_then(|v| v.checked_mul(self.head_dim))
            .context("u_neg size overflow")?;
        ensure!(self.u_pos.len() == up_expected, "SEKA u_pos length mismatch");
        ensure!(self.u_neg.len() == un_expected, "SEKA u_neg length mismatch");
        ensure!(
            self.gain_pos.len() == self.num_kv_heads && self.gain_neg.len() == self.num_kv_heads,
            "SEKA gain vector length mismatch"
        );
        ensure!(
            self.u_pos.iter().all(|v| v.is_finite()) && self.u_neg.iter().all(|v| v.is_finite()),
            "non-finite SEKA subspace vector"
        );
        ensure!(
            self.gain_pos.iter().all(|v| v.is_finite() && *v >= 0.0),
            "invalid SEKA gain_pos"
        );
        ensure!(
            self.gain_neg
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
            "invalid SEKA gain_neg"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SekaBundle {
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub prefix_tokens: usize,
    pub dtype_code: WeightCodec,
    pub base_model_blake3: [u8; 32],
    pub layers: BTreeMap<usize, SekaLayerSpec>,
}

impl SekaBundle {
    pub fn validate(&self) -> Result<()> {
        float_codec_itemsize(self.dtype_code)?;
        ensure!(
            self.num_kv_heads >= 1 && self.head_dim >= 1,
            "invalid SekaBundle dimensions"
        );
        for (&l_idx, spec) in &self.layers {
            spec.validate()?;
            ensure!(
                spec.layer_idx == l_idx
                    && spec.num_kv_heads == self.num_kv_heads
                    && spec.head_dim == self.head_dim,
                "SEKA layer {l_idx} metadata mismatch"
            );
        }
        Ok(())
    }
}

/// Parse and validate a `.w4seka` binary buffer matching `seka_memory_inception.py`.
pub fn parse_seka_bytes(raw: &[u8]) -> Result<SekaBundle> {
    ensure!(raw.len() >= SEKA_HEADER_SIZE, "truncated .w4seka header");
    ensure!(raw[0..4] == SEKA_MAGIC, "invalid .w4seka magic");
    let version = read_u32_le(raw, 4);
    ensure!(
        version == SEKA_FORMAT_VERSION,
        "unsupported .w4seka version {version}"
    );
    let _flags = read_u32_le(raw, 8);
    let n_layers = read_u32_le(raw, 12) as usize;
    let num_kv_heads = read_u32_le(raw, 16) as usize;
    let head_dim = read_u32_le(raw, 20) as usize;
    let prefix_tokens = read_u32_le(raw, 24) as usize;
    let dtype_u32 = read_u32_le(raw, 28);
    let dtype_u16 = u16::try_from(dtype_u32).context(".w4seka dtype_code out of u16 range")?;
    let dtype_code = WeightCodec::from_u16(dtype_u16)?;
    let itemsize = float_codec_itemsize(dtype_code)?;
    let mut base_model_blake3 = [0u8; 32];
    base_model_blake3.copy_from_slice(&raw[32..64]);

    let dir_end = SEKA_HEADER_SIZE
        .checked_add(
            n_layers
                .checked_mul(SEKA_LAYER_ENTRY_SIZE)
                .context(".w4seka directory size overflow")?,
        )
        .context(".w4seka directory end overflow")?;
    ensure!(raw.len() >= dir_end, "truncated .w4seka layer directory");

    let mut layers = BTreeMap::new();
    for i in 0..n_layers {
        let eo = SEKA_HEADER_SIZE + i * SEKA_LAYER_ENTRY_SIZE;
        let layer_idx = read_u32_le(raw, eo) as usize;
        let rank_pos = read_u32_le(raw, eo + 4) as usize;
        let rank_neg = read_u32_le(raw, eo + 8) as usize;
        let _reserved = read_u32_le(raw, eo + 12);
        let up_off = read_u64_le(raw, eo + 16);
        let un_off = read_u64_le(raw, eo + 24);
        let g_off = read_u64_le(raw, eo + 32);

        ensure!(
            !layers.contains_key(&layer_idx),
            "duplicate layer_idx {layer_idx} in .w4seka directory"
        );
        let up_cnt = num_kv_heads
            .checked_mul(rank_pos)
            .and_then(|v| v.checked_mul(head_dim))
            .context(".w4seka u_pos count overflow")?;
        let un_cnt = num_kv_heads
            .checked_mul(rank_neg)
            .and_then(|v| v.checked_mul(head_dim))
            .context(".w4seka u_neg count overflow")?;
        let up_bytes = up_cnt
            .checked_mul(itemsize)
            .context(".w4seka u_pos bytes overflow")?;
        let un_bytes = un_cnt
            .checked_mul(itemsize)
            .context(".w4seka u_neg bytes overflow")?;
        let g_bytes = num_kv_heads
            .checked_mul(8)
            .context(".w4seka gains bytes overflow")?;

        for (label, off, nbytes) in [
            ("u_pos", up_off, up_bytes),
            ("u_neg", un_off, un_bytes),
            ("gains", g_off, g_bytes),
        ] {
            let off_usize = usize::try_from(off).context(".w4seka offset overflow")?;
            let end = off_usize
                .checked_add(nbytes)
                .context(".w4seka end offset overflow")?;
            ensure!(
                off_usize >= dir_end && (off % SEKA_PAYLOAD_ALIGN) == 0 && end <= raw.len(),
                "invalid .w4seka {label} offset/size at layer {layer_idx}: off={off} bytes={nbytes}"
            );
        }

        let up_start = up_off as usize;
        let un_start = un_off as usize;
        let g_start = g_off as usize;
        let u_pos = decode_float_slice(&raw[up_start..up_start + up_bytes], dtype_code, up_cnt)?;
        let u_neg = decode_float_slice(&raw[un_start..un_start + un_bytes], dtype_code, un_cnt)?;
        let gains =
            decode_float_slice(&raw[g_start..g_start + g_bytes], WeightCodec::Fp32, 2 * num_kv_heads)?;
        let gain_pos = gains[..num_kv_heads].to_vec();
        let gain_neg = gains[num_kv_heads..].to_vec();

        layers.insert(
            layer_idx,
            SekaLayerSpec {
                layer_idx,
                num_kv_heads,
                head_dim,
                rank_pos,
                rank_neg,
                u_pos,
                u_neg,
                gain_pos,
                gain_neg,
            },
        );
    }

    let bundle = SekaBundle {
        num_kv_heads,
        head_dim,
        prefix_tokens,
        dtype_code,
        base_model_blake3,
        layers,
    };
    bundle.validate()?;
    Ok(bundle)
}

pub fn load_seka_binary(path: impl AsRef<Path>) -> Result<SekaBundle> {
    let raw = std::fs::read(path.as_ref())
        .with_context(|| format!("failed to read .w4seka file {}", path.as_ref().display()))?;
    parse_seka_bytes(&raw)
}

pub fn serialize_seka_bytes(bundle: &SekaBundle) -> Result<Vec<u8>> {
    bundle.validate()?;
    let n_layers = bundle.layers.len();
    let dir_bytes = n_layers * SEKA_LAYER_ENTRY_SIZE;
    let mut cursor = align_up_u64((SEKA_HEADER_SIZE + dir_bytes) as u64, SEKA_PAYLOAD_ALIGN);

    let mut entries = Vec::with_capacity(dir_bytes);
    let mut chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(n_layers * 3);
    for spec in bundle.layers.values() {
        let up_raw = encode_float_slice(&spec.u_pos, bundle.dtype_code)?;
        let un_raw = encode_float_slice(&spec.u_neg, bundle.dtype_code)?;
        let mut gains_raw = Vec::with_capacity(spec.num_kv_heads * 8);
        for &g in spec.gain_pos.iter().chain(&spec.gain_neg) {
            gains_raw.extend_from_slice(&g.to_le_bytes());
        }
        let up_off = cursor;
        cursor = align_up_u64(up_off + up_raw.len() as u64, SEKA_PAYLOAD_ALIGN);
        let un_off = cursor;
        cursor = align_up_u64(un_off + un_raw.len() as u64, SEKA_PAYLOAD_ALIGN);
        let g_off = cursor;
        cursor = align_up_u64(g_off + gains_raw.len() as u64, SEKA_PAYLOAD_ALIGN);

        chunks.push((up_off as usize, up_raw));
        chunks.push((un_off as usize, un_raw));
        chunks.push((g_off as usize, gains_raw));

        entries.extend_from_slice(&(spec.layer_idx as u32).to_le_bytes());
        entries.extend_from_slice(&(spec.rank_pos as u32).to_le_bytes());
        entries.extend_from_slice(&(spec.rank_neg as u32).to_le_bytes());
        entries.extend_from_slice(&0u32.to_le_bytes());
        entries.extend_from_slice(&up_off.to_le_bytes());
        entries.extend_from_slice(&un_off.to_le_bytes());
        entries.extend_from_slice(&g_off.to_le_bytes());
    }

    let mut out = vec![0u8; cursor as usize];
    out[0..4].copy_from_slice(&SEKA_MAGIC);
    out[4..8].copy_from_slice(&SEKA_FORMAT_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&0u32.to_le_bytes());
    out[12..16].copy_from_slice(&(n_layers as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(bundle.num_kv_heads as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(bundle.head_dim as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(bundle.prefix_tokens as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(bundle.dtype_code as u32).to_le_bytes());
    out[32..64].copy_from_slice(&bundle.base_model_blake3);
    out[SEKA_HEADER_SIZE..SEKA_HEADER_SIZE + entries.len()].copy_from_slice(&entries);
    for (off, bytes) in chunks {
        out[off..off + bytes.len()].copy_from_slice(&bytes);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
pub struct SekaEditRange {
    pub seq_pos_base: usize,
    pub m_tokens: usize,
    pub prefix_tokens: usize,
}

/// Exact CPU reference for SEKA spectral Key subspace editing on `[m_tokens, H_kv, head_dim]`.
pub fn apply_seka_key_edit_cpu(
    k_inout: &mut [f32],
    spec: &SekaLayerSpec,
    range: SekaEditRange,
) -> Result<()> {
    let h_kv = spec.num_kv_heads;
    let d = spec.head_dim;
    ensure!(
        k_inout.len() == range.m_tokens * h_kv * d,
        "SEKA input tensor length mismatch"
    );
    if range.prefix_tokens <= range.seq_pos_base || range.m_tokens == 0 {
        return Ok(());
    }
    let edit_m = range
        .m_tokens
        .min(range.prefix_tokens - range.seq_pos_base);
    let mut delta = vec![0.0f32; d];
    for ti in 0..edit_m {
        for h in 0..h_kv {
            let k_slice = &mut k_inout[(ti * h_kv + h) * d..(ti * h_kv + h + 1) * d];
            delta.fill(0.0);
            let gp = spec.gain_pos[h];
            if gp != 0.0 {
                for r in 0..spec.rank_pos {
                    let u = &spec.u_pos[(h * spec.rank_pos + r) * d..(h * spec.rank_pos + r + 1) * d];
                    let dot: f32 = k_slice.iter().zip(u).map(|(&a, &b)| a * b).sum();
                    let scale = dot * gp;
                    for j in 0..d {
                        delta[j] += scale * u[j];
                    }
                }
            }
            let gn = spec.gain_neg[h];
            if gn != 0.0 {
                for r in 0..spec.rank_neg {
                    let u = &spec.u_neg[(h * spec.rank_neg + r) * d..(h * spec.rank_neg + r + 1) * d];
                    let dot: f32 = k_slice.iter().zip(u).map(|(&a, &b)| a * b).sum();
                    let scale = dot * gn;
                    for j in 0..d {
                        delta[j] -= scale * u[j];
                    }
                }
            }
            for j in 0..d {
                k_slice[j] += delta[j];
            }
        }
    }
    Ok(())
}

// ===========================================================================
// 2. GDN 64K State Decay Protection (DeltaS + DASC)
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdnDeltaSConfig {
    pub enabled: bool,
    pub surprise_weight: f32,
    pub surprise_cap: f32,
    pub drift_scale: f32,
    pub dasc_horizon_power: f32,
}

impl Default for GdnDeltaSConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            surprise_weight: 0.5,
            surprise_cap: 2.0,
            drift_scale: 1.0,
            dasc_horizon_power: 1.0,
        }
    }
}

impl GdnDeltaSConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.surprise_weight.is_finite() && self.surprise_weight >= 0.0,
            "surprise_weight must be finite >= 0"
        );
        ensure!(
            self.surprise_cap.is_finite() && self.surprise_cap > 0.0,
            "surprise_cap must be finite > 0"
        );
        ensure!(
            self.drift_scale.is_finite() && self.drift_scale > 0.0,
            "drift_scale must be finite > 0"
        );
        ensure!(
            self.dasc_horizon_power.is_finite() && self.dasc_horizon_power >= 0.0,
            "dasc_horizon_power must be finite >= 0"
        );
        Ok(())
    }

    #[inline]
    pub fn weight_cap(&self) -> f32 {
        self.surprise_weight * self.surprise_cap
    }

    #[inline]
    pub fn inv_scale(&self) -> f32 {
        1.0 / self.drift_scale
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GdnHorizonLayer {
    pub horizons: Vec<f32>,
    pub head_weights: Vec<f32>,
    pub long_horizon_mask: Vec<bool>,
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Compute DASC analytical per-head retention half-lives and normalized head weights.
pub fn compute_dasc_layer_horizon(
    a_log: &[f32],
    dt_bias: &[f32],
    horizon_power: f32,
) -> Result<GdnHorizonLayer> {
    ensure!(
        !a_log.is_empty() && a_log.len() == dt_bias.len(),
        "DASC a_log and dt_bias length mismatch"
    );
    ensure!(
        horizon_power.is_finite() && horizon_power >= 0.0,
        "invalid DASC horizon_power"
    );
    let nv = a_log.len();
    let mut horizons = Vec::with_capacity(nv);
    for i in 0..nv {
        let rate = ((a_log[i] as f64).exp() * softplus_f64(dt_bias[i] as f64)).max(1e-6);
        horizons.push((std::f64::consts::LN_2 / rate) as f32);
    }
    let head_weights = if horizon_power == 0.0 {
        vec![1.0f32 / (nv as f32); nv]
    } else {
        let scaled: Vec<f64> = horizons
            .iter()
            .map(|&h| (h as f64).max(1e-6).powf(horizon_power as f64))
            .collect();
        let total: f64 = scaled.iter().sum();
        if total > 0.0 {
            scaled.into_iter().map(|v| (v / total) as f32).collect()
        } else {
            vec![1.0f32 / (nv as f32); nv]
        }
    };
    let mut sorted = horizons.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = if nv % 2 == 1 {
        sorted[nv / 2]
    } else {
        0.5 * (sorted[nv / 2 - 1] + sorted[nv / 2])
    };
    let long_horizon_mask = horizons.iter().map(|&h| h >= median).collect();
    Ok(GdnHorizonLayer {
        horizons,
        head_weights,
        long_horizon_mask,
    })
}

/// Exact CPU reference for `compute_bounded_surprise_prior`.
#[inline]
pub fn compute_bounded_surprise_prior_cpu(block_drift: f32, cfg: &GdnDeltaSConfig) -> f32 {
    if !cfg.enabled {
        return 0.0;
    }
    (block_drift.max(0.0) / cfg.drift_scale).tanh() * (cfg.surprise_weight * cfg.surprise_cap)
}

// ===========================================================================
// 3. Memory Inception Pre-RoPE Canonical Rule Slots (.w4mem, strict < 2 MiB)
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryAnchorMode {
    VirtualPrefix,
    NearQuery,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryInceptionLayer {
    pub layer_idx: usize,
    pub num_kv_heads: usize,
    pub num_slots: usize,
    pub head_dim: usize,
    /// Post-k_norm, PRE-mRoPE `[num_kv_heads, num_slots, head_dim]`.
    pub k_pre_rope: Vec<f32>,
    /// Value slots `[num_kv_heads, num_slots, head_dim]`.
    pub v_slots: Vec<f32>,
    pub attn_scale: f32,
}

impl MemoryInceptionLayer {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.num_kv_heads >= 1 && self.num_slots >= 1 && self.head_dim >= 1,
            "invalid MemoryInceptionLayer dimensions"
        );
        let expected = self
            .num_kv_heads
            .checked_mul(self.num_slots)
            .and_then(|v| v.checked_mul(self.head_dim))
            .context("MemoryInceptionLayer size overflow")?;
        ensure!(
            self.k_pre_rope.len() == expected && self.v_slots.len() == expected,
            "MemoryInceptionLayer K/V length mismatch"
        );
        ensure!(
            self.attn_scale.is_finite() && self.attn_scale > 0.0,
            "MemoryInceptionLayer attn_scale must be finite > 0"
        );
        ensure!(
            self.k_pre_rope.iter().all(|v| v.is_finite())
                && self.v_slots.iter().all(|v| v.is_finite()),
            "non-finite value in MemoryInceptionLayer"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryInceptionBank {
    pub num_slots: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub anchor_mode: MemoryAnchorMode,
    pub dtype_code: WeightCodec,
    pub base_model_blake3: [u8; 32],
    pub layers: BTreeMap<usize, MemoryInceptionLayer>,
}

impl MemoryInceptionBank {
    pub fn payload_bytes(&self) -> Result<usize> {
        let itemsize = float_codec_itemsize(self.dtype_code)?;
        self.layers
            .len()
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.num_kv_heads))
            .and_then(|v| v.checked_mul(self.num_slots))
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(itemsize))
            .context("MemoryInceptionBank payload size overflow")
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.layers.is_empty(),
            "MemoryInceptionBank must contain >= 1 QSA control layer"
        );
        ensure!(
            self.num_slots >= 1 && self.num_kv_heads >= 1 && self.head_dim >= 1,
            "invalid MemoryInceptionBank dimensions"
        );
        for (&l_idx, layer) in &self.layers {
            layer.validate()?;
            ensure!(
                layer.layer_idx == l_idx
                    && layer.num_kv_heads == self.num_kv_heads
                    && layer.num_slots == self.num_slots
                    && layer.head_dim == self.head_dim,
                "MemoryInceptionBank layer {l_idx} dimension mismatch"
            );
        }
        let bytes = self.payload_bytes()?;
        ensure!(
            bytes < MEM_INCEPTION_MAX_BYTES,
            "MemoryInceptionBank payload {bytes} bytes exceeds strict < 2 MiB budget"
        );
        Ok(())
    }
}

/// Parse and validate a `.w4mem` binary buffer matching `seka_memory_inception.py` (strict < 2 MiB).
pub fn parse_memory_inception_bytes(raw: &[u8]) -> Result<MemoryInceptionBank> {
    ensure!(
        raw.len() < MEM_INCEPTION_MAX_BYTES,
        ".w4mem file size {} bytes exceeds strict < 2 MiB budget",
        raw.len()
    );
    ensure!(raw.len() >= MEM_HEADER_SIZE, "truncated .w4mem header");
    ensure!(raw[0..4] == MEM_INCEPTION_MAGIC, "invalid .w4mem magic");
    let version = read_u32_le(raw, 4);
    ensure!(
        version == MEM_INCEPTION_FORMAT_VERSION,
        "unsupported .w4mem version {version}"
    );
    let flags = read_u32_le(raw, 8);
    let n_layers = read_u32_le(raw, 12) as usize;
    let num_slots = read_u32_le(raw, 16) as usize;
    let num_kv_heads = read_u32_le(raw, 20) as usize;
    let head_dim = read_u32_le(raw, 24) as usize;
    let dtype_u32 = read_u32_le(raw, 28);
    let dtype_u16 = u16::try_from(dtype_u32).context(".w4mem dtype_code out of u16 range")?;
    let dtype_code = WeightCodec::from_u16(dtype_u16)?;
    let itemsize = float_codec_itemsize(dtype_code)?;
    let mut base_model_blake3 = [0u8; 32];
    base_model_blake3.copy_from_slice(&raw[32..64]);

    let dir_end = MEM_HEADER_SIZE
        .checked_add(
            n_layers
                .checked_mul(MEM_LAYER_ENTRY_SIZE)
                .context(".w4mem directory size overflow")?,
        )
        .context(".w4mem directory end overflow")?;
    ensure!(raw.len() >= dir_end, "truncated .w4mem layer directory");

    let elem_cnt = num_kv_heads
        .checked_mul(num_slots)
        .and_then(|v| v.checked_mul(head_dim))
        .context(".w4mem element count overflow")?;
    let expected_slot_bytes = elem_cnt
        .checked_mul(itemsize)
        .context(".w4mem slot bytes overflow")?;

    let mut layers = BTreeMap::new();
    for i in 0..n_layers {
        let eo = MEM_HEADER_SIZE + i * MEM_LAYER_ENTRY_SIZE;
        let layer_idx = read_u32_le(raw, eo) as usize;
        let attn_scale = read_f32_le(raw, eo + 4);
        let k_off = read_u64_le(raw, eo + 8);
        let v_off = read_u64_le(raw, eo + 16);
        let slot_bytes = read_u64_le(raw, eo + 24);

        ensure!(
            !layers.contains_key(&layer_idx),
            "duplicate layer_idx {layer_idx} in .w4mem directory"
        );
        ensure!(
            slot_bytes == expected_slot_bytes as u64,
            ".w4mem layer {layer_idx} slot_bytes {slot_bytes} != expected {expected_slot_bytes}"
        );
        for (label, off) in [("k_pre", k_off), ("v_slots", v_off)] {
            let off_usize = usize::try_from(off).context(".w4mem offset overflow")?;
            let end = off_usize
                .checked_add(expected_slot_bytes)
                .context(".w4mem end offset overflow")?;
            ensure!(
                off_usize >= dir_end && (off % MEM_PAYLOAD_ALIGN) == 0 && end <= raw.len(),
                "invalid .w4mem {label} offset/size at layer {layer_idx}"
            );
        }
        let ks = k_off as usize;
        let vs = v_off as usize;
        let k_pre_rope = decode_float_slice(&raw[ks..ks + expected_slot_bytes], dtype_code, elem_cnt)?;
        let v_slots = decode_float_slice(&raw[vs..vs + expected_slot_bytes], dtype_code, elem_cnt)?;
        layers.insert(
            layer_idx,
            MemoryInceptionLayer {
                layer_idx,
                num_kv_heads,
                num_slots,
                head_dim,
                k_pre_rope,
                v_slots,
                attn_scale,
            },
        );
    }

    let anchor_mode = if (flags & MEM_INCEPTION_FLAG_NEAR_QUERY) != 0 {
        MemoryAnchorMode::NearQuery
    } else {
        MemoryAnchorMode::VirtualPrefix
    };
    let bank = MemoryInceptionBank {
        num_slots,
        num_kv_heads,
        head_dim,
        anchor_mode,
        dtype_code,
        base_model_blake3,
        layers,
    };
    bank.validate()?;
    Ok(bank)
}

pub fn load_memory_inception_binary(path: impl AsRef<Path>) -> Result<MemoryInceptionBank> {
    let raw = std::fs::read(path.as_ref())
        .with_context(|| format!("failed to read .w4mem file {}", path.as_ref().display()))?;
    parse_memory_inception_bytes(&raw)
}

pub fn serialize_memory_inception_bytes(bank: &MemoryInceptionBank) -> Result<Vec<u8>> {
    bank.validate()?;
    let n_layers = bank.layers.len();
    let dir_bytes = n_layers * MEM_LAYER_ENTRY_SIZE;
    let mut cursor = align_up_u64((MEM_HEADER_SIZE + dir_bytes) as u64, MEM_PAYLOAD_ALIGN);

    let mut entries = Vec::with_capacity(dir_bytes);
    let mut chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(n_layers * 2);
    for layer in bank.layers.values() {
        let k_raw = encode_float_slice(&layer.k_pre_rope, bank.dtype_code)?;
        let v_raw = encode_float_slice(&layer.v_slots, bank.dtype_code)?;
        let k_off = cursor;
        cursor = align_up_u64(k_off + k_raw.len() as u64, MEM_PAYLOAD_ALIGN);
        let v_off = cursor;
        cursor = align_up_u64(v_off + v_raw.len() as u64, MEM_PAYLOAD_ALIGN);

        entries.extend_from_slice(&(layer.layer_idx as u32).to_le_bytes());
        entries.extend_from_slice(&layer.attn_scale.to_le_bytes());
        entries.extend_from_slice(&k_off.to_le_bytes());
        entries.extend_from_slice(&v_off.to_le_bytes());
        entries.extend_from_slice(&(k_raw.len() as u64).to_le_bytes());

        chunks.push((k_off as usize, k_raw));
        chunks.push((v_off as usize, v_raw));
    }
    ensure!(
        (cursor as usize) < MEM_INCEPTION_MAX_BYTES,
        "serialized .w4mem size {cursor} exceeds strict < 2 MiB budget"
    );

    let flags = if bank.anchor_mode == MemoryAnchorMode::NearQuery {
        MEM_INCEPTION_FLAG_NEAR_QUERY
    } else {
        0
    };
    let mut out = vec![0u8; cursor as usize];
    out[0..4].copy_from_slice(&MEM_INCEPTION_MAGIC);
    out[4..8].copy_from_slice(&MEM_INCEPTION_FORMAT_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&flags.to_le_bytes());
    out[12..16].copy_from_slice(&(n_layers as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(bank.num_slots as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(bank.num_kv_heads as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(bank.head_dim as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(bank.dtype_code as u32).to_le_bytes());
    out[32..64].copy_from_slice(&bank.base_model_blake3);
    out[MEM_HEADER_SIZE..MEM_HEADER_SIZE + entries.len()].copy_from_slice(&entries);
    for (off, bytes) in chunks {
        out[off..off + bytes.len()].copy_from_slice(&bytes);
    }
    Ok(out)
}

/// Conflict-free RoPE positions for Memory Inception slots:
/// - `NearQuery` during single-token decode (`t == 1`): `anchor + [1..=M]` (disjoint from `[0..=anchor]`)
/// - `VirtualPrefix` or any multi-token prefill: `[-M..-1]` (strictly causal & disjoint from `[0..T-1]`)
pub fn memory_inception_positions(
    mode: MemoryAnchorMode,
    anchor: i32,
    num_slots: usize,
    is_single_decode: bool,
) -> Vec<i32> {
    let m = num_slots as i32;
    if mode == MemoryAnchorMode::NearQuery && is_single_decode {
        (1..=m).map(|rel| anchor + rel).collect()
    } else {
        (-m..0).collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MemRopeCpuParams {
    pub num_kv_heads: usize,
    pub num_slots: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub theta: f32,
    pub mode: MemoryAnchorMode,
    pub anchor: i32,
    pub is_single_decode: bool,
}

/// CPU reference for rotating Memory Inception pre-RoPE Keys `[H_kv, M, D]`.
pub fn rotate_memory_inception_keys_cpu(k_pre: &[f32], p: &MemRopeCpuParams) -> Vec<f32> {
    let positions = memory_inception_positions(p.mode, p.anchor, p.num_slots, p.is_single_decode);
    let mut out = k_pre.to_vec();
    let half = p.rotary_dim / 2;
    for h in 0..p.num_kv_heads {
        for (s, &pos) in positions.iter().enumerate() {
            let off = (h * p.num_slots + s) * p.head_dim;
            let row = &mut out[off..off + p.head_dim];
            for pair in 0..half {
                let inv_freq = p
                    .theta
                    .powf(-((2 * pair) as f32) / (p.rotary_dim as f32));
                let ang = (pos as f32) * inv_freq;
                let (sin_a, cos_a) = ang.sin_cos();
                let x1 = row[pair];
                let x2 = row[pair + half];
                row[pair] = x1 * cos_a - x2 * sin_a;
                row[pair + half] = x2 * cos_a + x1 * sin_a;
            }
        }
    }
    out
}

// ===========================================================================
// 4. .w4cv v1/v2 Binary Codec + Angular Tangent-Space Rotation + GCAD Cropping
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GcadAxisConfig {
    pub gate_mode: i32,
    pub gate_threshold: f32,
    pub gate_slope: f32,
    pub max_angle_rad: f32,
    pub crop_cos_min: f32,
    pub crop_cos_max: f32,
    pub max_delta_ratio: f32,
}

impl Default for GcadAxisConfig {
    fn default() -> Self {
        Self {
            gate_mode: GATE_MODE_ALWAYS,
            gate_threshold: 0.0,
            gate_slope: 4.0,
            max_angle_rad: DEFAULT_GCAD_MAX_ANGLE_RAD,
            crop_cos_min: DEFAULT_GCAD_CROP_COS_MIN,
            crop_cos_max: DEFAULT_GCAD_CROP_COS_MAX,
            max_delta_ratio: DEFAULT_GCAD_MAX_DELTA_RATIO,
        }
    }
}

impl GcadAxisConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            matches!(
                self.gate_mode,
                GATE_MODE_ALWAYS | GATE_MODE_BELOW_COS | GATE_MODE_ABOVE_COS
            ),
            "invalid GCAD gate_mode {}",
            self.gate_mode
        );
        ensure!(
            self.max_angle_rad.is_finite()
                && self.max_angle_rad > 0.0
                && self.max_angle_rad <= std::f32::consts::PI + 1e-6,
            "invalid GCAD max_angle_rad {}",
            self.max_angle_rad
        );
        ensure!(
            self.max_delta_ratio.is_finite()
                && self.max_delta_ratio > 0.0
                && self.max_delta_ratio <= 2.0,
            "invalid GCAD max_delta_ratio {}",
            self.max_delta_ratio
        );
        ensure!(
            self.crop_cos_min.is_finite()
                && self.crop_cos_max.is_finite()
                && -1.0 <= self.crop_cos_min
                && self.crop_cos_min < self.crop_cos_max
                && self.crop_cos_max <= 1.0,
            "invalid GCAD crop_cos range"
        );
        ensure!(
            self.gate_threshold.is_finite() && self.gate_slope.is_finite(),
            "non-finite GCAD gate threshold or slope"
        );
        Ok(())
    }
}

pub fn default_axis_gcad_config(axis_name: &str, max_angle_rad: f32) -> GcadAxisConfig {
    match axis_name {
        JA_LOCK_AXIS => GcadAxisConfig {
            gate_mode: GATE_MODE_BELOW_COS,
            gate_threshold: 0.15,
            gate_slope: 6.0,
            max_angle_rad,
            ..Default::default()
        },
        ANTI_ASSISTANT_AXIS => GcadAxisConfig {
            gate_mode: GATE_MODE_BELOW_COS,
            gate_threshold: 0.10,
            gate_slope: 6.0,
            max_angle_rad,
            ..Default::default()
        },
        _ => GcadAxisConfig {
            gate_mode: GATE_MODE_ALWAYS,
            max_angle_rad,
            ..Default::default()
        },
    }
}

/// Exact 128-byte `.w4cv` v1/v2 binary header (`<4s8IHHf32s5QHHIf`).
/// First 116 bytes are 100% byte-identical between v1 (`format_version = 2`) and v2 (`format_version = 3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W4CvV2Header {
    pub magic: [u8; 4],
    pub format_version: u32,
    pub arch_id: u32,
    pub flags: u32,
    pub layer_start: u32,
    pub layer_end_inclusive: u32,
    pub num_layers: u32,
    pub num_channels: u32,
    pub hidden_size: u32,
    pub dtype: u16,
    pub _pad0: u16,
    pub default_total_l1_cap: f32,
    pub base_model_blake3: [u8; 32],
    pub names_offset: u64,
    pub names_bytes: u64,
    pub data_offset: u64,
    pub data_bytes: u64,
    pub total_file_bytes: u64,
    pub cvec_schema_version: u16,
    pub steering_mode: u16,
    pub meta_bytes: u32,
    pub max_angle_rad: f32,
}

impl W4CvV2Header {
    pub fn from_le_bytes(buf: &[u8]) -> Result<Self> {
        ensure!(
            buf.len() >= W4CV_HEADER_SIZE,
            "truncated .w4cv v1/v2 header"
        );
        let magic: [u8; 4] = buf[0..4].try_into().unwrap();
        ensure!(magic == W4CV_MAGIC, "invalid .w4cv magic: {magic:?}");
        let format_version = read_u32_le(buf, 4);
        let arch_id = read_u32_le(buf, 8);
        ensure!(
            arch_id == ARCH_ID_QWEN4_35B_A3B,
            "unsupported .w4cv arch_id {arch_id}"
        );
        ensure!(
            format_version == W4CV_V1_CONTAINER_VERSION
                || format_version == W4CV_V2_CONTAINER_VERSION,
            "unsupported .w4cv container version {format_version}"
        );
        let is_v1 = format_version == W4CV_V1_CONTAINER_VERSION;
        let mut base_model_blake3 = [0u8; 32];
        base_model_blake3.copy_from_slice(&buf[44..76]);
        Ok(Self {
            magic,
            format_version,
            arch_id,
            flags: read_u32_le(buf, 12),
            layer_start: read_u32_le(buf, 16),
            layer_end_inclusive: read_u32_le(buf, 20),
            num_layers: read_u32_le(buf, 24),
            num_channels: read_u32_le(buf, 28),
            hidden_size: read_u32_le(buf, 32),
            dtype: read_u16_le(buf, 36),
            _pad0: read_u16_le(buf, 38),
            default_total_l1_cap: read_f32_le(buf, 40),
            base_model_blake3,
            names_offset: read_u64_le(buf, 76),
            names_bytes: read_u64_le(buf, 84),
            data_offset: read_u64_le(buf, 92),
            data_bytes: read_u64_le(buf, 100),
            total_file_bytes: read_u64_le(buf, 108),
            cvec_schema_version: if is_v1 { 1 } else { read_u16_le(buf, 116) },
            steering_mode: if is_v1 {
                STEERING_MODE_LINEAR
            } else {
                read_u16_le(buf, 118)
            },
            meta_bytes: if is_v1 { 0 } else { read_u32_le(buf, 120) },
            max_angle_rad: if is_v1 {
                DEFAULT_GCAD_MAX_ANGLE_RAD
            } else {
                read_f32_le(buf, 124)
            },
        })
    }

    pub fn to_le_bytes(&self) -> [u8; W4CV_HEADER_SIZE] {
        let mut b = [0u8; W4CV_HEADER_SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..8].copy_from_slice(&self.format_version.to_le_bytes());
        b[8..12].copy_from_slice(&self.arch_id.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&self.layer_start.to_le_bytes());
        b[20..24].copy_from_slice(&self.layer_end_inclusive.to_le_bytes());
        b[24..28].copy_from_slice(&self.num_layers.to_le_bytes());
        b[28..32].copy_from_slice(&self.num_channels.to_le_bytes());
        b[32..36].copy_from_slice(&self.hidden_size.to_le_bytes());
        b[36..38].copy_from_slice(&self.dtype.to_le_bytes());
        b[38..40].copy_from_slice(&self._pad0.to_le_bytes());
        b[40..44].copy_from_slice(&self.default_total_l1_cap.to_le_bytes());
        b[44..76].copy_from_slice(&self.base_model_blake3);
        b[76..84].copy_from_slice(&self.names_offset.to_le_bytes());
        b[84..92].copy_from_slice(&self.names_bytes.to_le_bytes());
        b[92..100].copy_from_slice(&self.data_offset.to_le_bytes());
        b[100..108].copy_from_slice(&self.data_bytes.to_le_bytes());
        b[108..116].copy_from_slice(&self.total_file_bytes.to_le_bytes());
        b[116..118].copy_from_slice(&self.cvec_schema_version.to_le_bytes());
        b[118..120].copy_from_slice(&self.steering_mode.to_le_bytes());
        b[120..124].copy_from_slice(&self.meta_bytes.to_le_bytes());
        b[124..128].copy_from_slice(&self.max_angle_rad.to_le_bytes());
        b
    }
}

#[derive(Deserialize, Serialize)]
struct W4CvMetaJson {
    schema_version: u16,
    steering_mode: u16,
    max_angle_rad: f32,
    #[serde(default)]
    axes: BTreeMap<String, GcadAxisConfig>,
}

/// Unified in-memory representation of a loaded `.w4cv` v1 or v2 bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct W4CvV2Bundle {
    pub header: W4CvV2Header,
    pub axis_names: Vec<String>,
    /// Row-major `[num_layers, num_channels, hidden_size]` decoded FP32 vectors.
    pub vectors: Vec<f32>,
    pub axis_configs: BTreeMap<String, GcadAxisConfig>,
}

impl W4CvV2Bundle {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        load_w4cv_v2(path)
    }
}

/// Parse either a legacy `.w4cv` v1 (`format_version = 2`) or a `.w4cv` v2 (`format_version = 3`) file.
pub fn parse_w4cv_v2_bytes(raw: &[u8]) -> Result<W4CvV2Bundle> {
    let header = W4CvV2Header::from_le_bytes(raw)?;
    ensure!(
        header.total_file_bytes == raw.len() as u64,
        ".w4cv file size mismatch: header={}, actual={}",
        header.total_file_bytes,
        raw.len()
    );
    let expected_data_off = align_up_u64(
        header
            .names_offset
            .checked_add(header.names_bytes)
            .and_then(|v| v.checked_add(header.meta_bytes as u64))
            .context(".w4cv offset overflow")?,
        PAGE_ALIGN,
    );
    ensure!(
        header.names_offset == W4CV_HEADER_SIZE as u64
            && header.data_offset == expected_data_off
            && header
                .data_offset
                .checked_add(header.data_bytes)
                == Some(raw.len() as u64)
            && header.layer_end_inclusive >= header.layer_start
            && header.layer_end_inclusive - header.layer_start + 1 == header.num_layers
            && header.num_layers >= 1
            && header.num_channels >= 1
            && header.hidden_size >= 1
            && header.default_total_l1_cap.is_finite()
            && header.default_total_l1_cap >= 0.0
            && (header.steering_mode == STEERING_MODE_LINEAR
                || header.steering_mode == STEERING_MODE_ANGULAR_GCAD)
            && header.max_angle_rad.is_finite()
            && header.max_angle_rad > 0.0
            && header.max_angle_rad <= std::f32::consts::PI + 1e-6,
        "invalid .w4cv v1/v2 layout or steering metadata"
    );
    if header.format_version == W4CV_V2_CONTAINER_VERSION {
        ensure!(
            header.cvec_schema_version == W4CV_V2_SCHEMA_VERSION,
            "unsupported .w4cv v2 schema version {}",
            header.cvec_schema_version
        );
    }

    let names_start = header.names_offset as usize;
    let names_end = names_start + header.names_bytes as usize;
    let axis_names: Vec<String> = serde_json::from_slice(&raw[names_start..names_end])
        .context("invalid .w4cv axis_names JSON")?;
    ensure!(
        axis_names.len() == header.num_channels as usize,
        ".w4cv channel count mismatch"
    );
    let uniq: HashSet<&str> = axis_names.iter().map(String::as_str).collect();
    ensure!(
        uniq.len() == axis_names.len(),
        "duplicate axis names in .w4cv"
    );
    if header.format_version == W4CV_V1_CONTAINER_VERSION {
        ensure!(
            axis_names.len() == CANONICAL_EMOTIONS_16.len()
                && axis_names
                    .iter()
                    .all(|n| CANONICAL_EMOTIONS_16.contains(&n.as_str())),
            "invalid v1 canonical emotion names"
        );
    }

    let mut axis_configs = BTreeMap::new();
    if header.meta_bytes > 0 {
        let meta_start = names_end;
        let meta_end = meta_start + header.meta_bytes as usize;
        let meta: W4CvMetaJson = serde_json::from_slice(&raw[meta_start..meta_end])
            .context("invalid .w4cv v2 meta JSON")?;
        for name in &axis_names {
            let cfg = meta
                .axes
                .get(name)
                .copied()
                .unwrap_or_else(|| default_axis_gcad_config(name, header.max_angle_rad));
            cfg.validate()?;
            axis_configs.insert(name.clone(), cfg);
        }
    } else {
        for name in &axis_names {
            let cfg = default_axis_gcad_config(name, header.max_angle_rad);
            cfg.validate()?;
            axis_configs.insert(name.clone(), cfg);
        }
    }

    let codec = WeightCodec::from_u16(header.dtype)?;
    let itemsize = float_codec_itemsize(codec)?;
    let numel = (header.num_layers as usize)
        .checked_mul(header.num_channels as usize)
        .and_then(|v| v.checked_mul(header.hidden_size as usize))
        .context(".w4cv element count overflow")?;
    ensure!(
        header.data_bytes == (numel * itemsize) as u64,
        ".w4cv data_bytes mismatch"
    );
    let data_start = header.data_offset as usize;
    let vectors = decode_float_slice(
        &raw[data_start..data_start + header.data_bytes as usize],
        codec,
        numel,
    )?;

    // Reject zero-norm rows (matching extract_cvec.py load_w4cv_v2 invariant).
    let d = header.hidden_size as usize;
    for row in vectors.chunks_exact(d) {
        ensure!(
            row.iter().any(|&v| v != 0.0),
            "zero-norm control vector row in .w4cv"
        );
    }

    Ok(W4CvV2Bundle {
        header,
        axis_names,
        vectors,
        axis_configs,
    })
}

pub fn load_w4cv_v2(path: impl AsRef<Path>) -> Result<W4CvV2Bundle> {
    let raw = std::fs::read(path.as_ref())
        .with_context(|| format!("failed to read .w4cv file {}", path.as_ref().display()))?;
    parse_w4cv_v2_bytes(&raw)
}

pub fn serialize_w4cv_v2_bytes(bundle: &W4CvV2Bundle) -> Result<Vec<u8>> {
    let h = &bundle.header;
    let codec = WeightCodec::from_u16(h.dtype)?;
    let names_raw = serde_json::to_vec(&bundle.axis_names)?;
    let meta_raw = if h.format_version == W4CV_V2_CONTAINER_VERSION {
        let meta = W4CvMetaJson {
            schema_version: W4CV_V2_SCHEMA_VERSION,
            steering_mode: h.steering_mode,
            max_angle_rad: h.max_angle_rad,
            axes: bundle.axis_configs.clone(),
        };
        serde_json::to_vec(&meta)?
    } else {
        Vec::new()
    };
    let data_raw = encode_float_slice(&bundle.vectors, codec)?;
    let names_offset = W4CV_HEADER_SIZE as u64;
    let data_offset = align_up_u64(
        names_offset + names_raw.len() as u64 + meta_raw.len() as u64,
        PAGE_ALIGN,
    );
    let total_file_bytes = data_offset + data_raw.len() as u64;

    let mut hdr = *h;
    hdr.names_offset = names_offset;
    hdr.names_bytes = names_raw.len() as u64;
    hdr.meta_bytes = meta_raw.len() as u32;
    hdr.data_offset = data_offset;
    hdr.data_bytes = data_raw.len() as u64;
    hdr.total_file_bytes = total_file_bytes;

    let mut out = vec![0u8; total_file_bytes as usize];
    out[0..W4CV_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
    let ns = names_offset as usize;
    out[ns..ns + names_raw.len()].copy_from_slice(&names_raw);
    let ms = ns + names_raw.len();
    if !meta_raw.is_empty() {
        out[ms..ms + meta_raw.len()].copy_from_slice(&meta_raw);
    }
    let ds = data_offset as usize;
    out[ds..ds + data_raw.len()].copy_from_slice(&data_raw);
    Ok(out)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact CPU reference for GCAD activation-aware adaptive angle cropping.
pub fn compute_gcad_adaptive_angle_cpu(
    cos_sim: f32,
    raw_angle: f32,
    cfg: &GcadAxisConfig,
) -> f32 {
    let sign = if raw_angle >= 0.0 { 1.0 } else { -1.0 };
    let aligned_cos = cos_sim * sign;
    let span = (cfg.crop_cos_max - cfg.crop_cos_min).max(1e-6);
    let sat_gate = ((cfg.crop_cos_max - aligned_cos) / span).clamp(0.0, 1.0);
    let cond_gate = match cfg.gate_mode {
        GATE_MODE_BELOW_COS => sigmoid_f32((cfg.gate_threshold - cos_sim) * cfg.gate_slope),
        GATE_MODE_ABOVE_COS => sigmoid_f32((cos_sim - cfg.gate_threshold) * cfg.gate_slope),
        _ => 1.0,
    };
    let ratio_cap = 2.0 * (cfg.max_delta_ratio * 0.5).min(1.0).asin();
    let angle_cap = cfg.max_angle_rad.min(ratio_cap);
    (raw_angle * sat_gate * cond_gate).clamp(-angle_cap, angle_cap)
}

/// Exact CPU reference for strict hyperspherical norm-preserving rotation `h' = cos(theta)*h + sin(theta)*||h||*v_perp`.
pub fn angular_norm_preserving_rotate_cpu(h: &[f32], direction: &[f32], theta: f32) -> Vec<f32> {
    let d = h.len();
    assert_eq!(d, direction.len());
    let eps = 1e-6f32;
    let h_norm = h.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let d_norm = direction.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if h_norm <= eps || d_norm <= eps {
        return h.to_vec();
    }
    let inv_h = 1.0 / h_norm;
    let inv_d = 1.0 / d_norm;
    let proj: f32 = h
        .iter()
        .zip(direction)
        .map(|(&hv, &dv)| (hv * inv_h) * (dv * inv_d))
        .sum();
    let u_perp: Vec<f32> = (0..d)
        .map(|j| direction[j] * inv_d - proj * (h[j] * inv_h))
        .collect();
    let u_norm = u_perp.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if u_norm <= eps {
        return h.to_vec();
    }
    let inv_u = 1.0 / u_norm;
    let (sin_t, cos_t) = theta.sin_cos();
    (0..d)
        .map(|j| cos_t * h[j] + sin_t * h_norm * (u_perp[j] * inv_u))
        .collect()
}

/// Exact CPU reference for multi-channel `.w4cv v2` angular tangent-space steering + GCAD cropping.
///
/// HARD INVARIANT: projects EVERY channel onto tangent space `T_h S^(d-1)` BEFORE summing so
/// radial components NEVER amplify tiny orthogonal channels.
pub fn apply_cvec_v2_layer_steering_cpu(
    h: &[f32],
    layer_unit_vecs: &[f32],
    weights: &[f32],
    axis_cfgs: &[GcadAxisConfig],
    global_max_angle_rad: f32,
) -> Result<Vec<f32>> {
    let d = h.len();
    let nc = weights.len();
    ensure!(
        axis_cfgs.len() == nc && layer_unit_vecs.len() == nc * d,
        "cvec v2 steering shape mismatch"
    );
    let eps = 1e-6f32;
    let h_norm = h.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if h_norm <= eps {
        return Ok(h.to_vec());
    }
    let inv_h = 1.0 / h_norm;
    let mut net_tangent = vec![0.0f32; d];
    for c in 0..nc {
        let w = weights[c];
        if w == 0.0 {
            continue;
        }
        let d_raw = &layer_unit_vecs[c * d..(c + 1) * d];
        let d_norm = d_raw.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if d_norm <= eps {
            continue;
        }
        let inv_d = 1.0 / d_norm;
        let cos_sim: f32 = (0..d).map(|j| (h[j] * inv_h) * (d_raw[j] * inv_d)).sum();
        let eff_ang = compute_gcad_adaptive_angle_cpu(cos_sim, w, &axis_cfgs[c]);
        if eff_ang == 0.0 {
            continue;
        }
        let u_perp: Vec<f32> = (0..d)
            .map(|j| d_raw[j] * inv_d - cos_sim * (h[j] * inv_h))
            .collect();
        let u_norm = u_perp.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if u_norm <= eps {
            continue;
        }
        let coeff = eff_ang / u_norm;
        for j in 0..d {
            net_tangent[j] += coeff * u_perp[j];
        }
    }
    let theta_total = net_tangent.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if theta_total <= eps {
        return Ok(h.to_vec());
    }
    let theta_capped = theta_total.min(global_max_angle_rad);
    Ok(angular_norm_preserving_rotate_cpu(
        h,
        &net_tangent,
        theta_capped,
    ))
}

// ===========================================================================
// 5. GPU Resident State for Qwen4GpuRunner (zero allocations when disabled)
// ===========================================================================

#[cfg(not(cpu_only))]
pub(crate) struct GpuSekaLayer {
    pub u_pos: Option<DeviceBuffer<f32>>,
    pub u_neg: Option<DeviceBuffer<f32>>,
    pub gain_pos: DeviceBuffer<f32>,
    pub gain_neg: DeviceBuffer<f32>,
    pub rank_pos: i32,
    pub rank_neg: i32,
}

#[cfg(not(cpu_only))]
pub(crate) struct GpuSekaState {
    pub prefix_tokens: usize,
    pub layers: HashMap<usize, GpuSekaLayer>,
}

#[cfg(not(cpu_only))]
impl GpuSekaState {
    pub fn from_bundle(bundle: &SekaBundle, qsa_kv_heads: usize, qsa_head_dim: usize) -> Result<Self> {
        bundle.validate()?;
        ensure!(
            bundle.num_kv_heads == qsa_kv_heads && bundle.head_dim == qsa_head_dim,
            "SEKA bundle shape ({}, {}) != model QSA ({}, {})",
            bundle.num_kv_heads,
            bundle.head_dim,
            qsa_kv_heads,
            qsa_head_dim
        );
        let mut layers = HashMap::with_capacity(bundle.layers.len());
        for (&l_idx, spec) in &bundle.layers {
            let u_pos = if spec.rank_pos > 0 {
                Some(DeviceBuffer::from_slice(&spec.u_pos)?)
            } else {
                None
            };
            let u_neg = if spec.rank_neg > 0 {
                Some(DeviceBuffer::from_slice(&spec.u_neg)?)
            } else {
                None
            };
            layers.insert(
                l_idx,
                GpuSekaLayer {
                    u_pos,
                    u_neg,
                    gain_pos: DeviceBuffer::from_slice(&spec.gain_pos)?,
                    gain_neg: DeviceBuffer::from_slice(&spec.gain_neg)?,
                    rank_pos: spec.rank_pos as i32,
                    rank_neg: spec.rank_neg as i32,
                },
            );
        }
        Ok(Self {
            prefix_tokens: bundle.prefix_tokens,
            layers,
        })
    }
}

#[cfg(not(cpu_only))]
pub(crate) struct GpuGdnDeltaSState {
    pub config: GdnDeltaSConfig,
    /// Per GDN state index (`0..num_gdn_layers`): `[nv]` normalized DASC head weights.
    pub dasc_head_weights: Vec<DeviceBuffer<f32>>,
    /// Per QSA KV index (`0..num_qsa_layers`): `[max_blocks]` pooled block drift.
    pub qsa_block_drift: Vec<DeviceBuffer<f32>>,
    /// Per QSA KV index: `[compress_ratio]` partial block tail.
    pub qsa_drift_tail: Vec<DeviceBuffer<f32>>,
    /// Per QSA KV index: `[compress_ratio]` post-row-0 snapshot for M=2 MTP rollback.
    pub qsa_snap_drift_tail: Vec<DeviceBuffer<f32>>,
    /// Shared per-step/per-chunk drift accumulator across preceding GDN layers `[max_m]`.
    pub token_drift_accum: DeviceBuffer<f32>,
    /// Shared per-head Frobenius norm scratch `[nv]`.
    pub init_norms: DeviceBuffer<f32>,
    /// 4-byte pinned host scalar holding latest token drift copied asynchronously off-stream.
    pub h_last_drift: crate::cuda_ffi::PinnedMappedBuffer<f32>,
}

#[cfg(not(cpu_only))]
impl GpuGdnDeltaSState {
    pub fn reset_async(&self, stream: &CudaStream) -> Result<()> {
        for b in &self.qsa_block_drift {
            b.zero_async(stream)?;
        }
        for t in &self.qsa_drift_tail {
            t.zero_async(stream)?;
        }
        for s in &self.qsa_snap_drift_tail {
            s.zero_async(stream)?;
        }
        self.token_drift_accum.zero_async(stream)?;
        self.init_norms.zero_async(stream)?;
        unsafe {
            *self.h_last_drift.host_ptr().cast_mut() = 0.0;
        }
        Ok(())
    }
}

#[cfg(not(cpu_only))]
pub(crate) struct GpuMemInceptionLayer {
    pub k_pre_rope: DeviceBuffer<f32>,
    pub k_virt_rot: DeviceBuffer<f32>,
    pub v_slots: DeviceBuffer<f32>,
    pub k_rot_scratch: DeviceBuffer<f32>,
    pub num_slots: i32,
    pub attn_scale: f32,
}

#[cfg(not(cpu_only))]
pub(crate) struct GpuMemInceptionState {
    pub anchor_mode: MemoryAnchorMode,
    pub layers: HashMap<usize, GpuMemInceptionLayer>,
}

#[cfg(not(cpu_only))]
pub(crate) struct MemInceptionGpuUploadConfig {
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub mrope_sec_h: usize,
    pub mrope_sec_w: usize,
}

#[cfg(not(cpu_only))]
impl GpuMemInceptionState {
    pub fn from_bank(
        bank: &MemoryInceptionBank,
        cfg: &MemInceptionGpuUploadConfig,
        stream: &CudaStream,
    ) -> Result<Self> {
        bank.validate()?;
        ensure!(
            bank.num_kv_heads == cfg.qsa_kv_heads && bank.head_dim == cfg.qsa_head_dim,
            "MemoryInceptionBank shape ({}, {}) != model QSA ({}, {})",
            bank.num_kv_heads,
            bank.head_dim,
            cfg.qsa_kv_heads,
            cfg.qsa_head_dim
        );
        let mut layers = HashMap::with_capacity(bank.layers.len());
        for (&l_idx, layer) in &bank.layers {
            let k_pre_rope = DeviceBuffer::from_slice(&layer.k_pre_rope)?;
            let mut k_virt_rot = DeviceBuffer::<f32>::alloc(layer.k_pre_rope.len())?;
            let k_rot_scratch = DeviceBuffer::<f32>::alloc(layer.k_pre_rope.len())?;
            let v_slots = DeviceBuffer::from_slice(&layer.v_slots)?;
            let rp = Qwen4MemInceptionRopeParams {
                n_kv_heads: bank.num_kv_heads as i32,
                num_slots: bank.num_slots as i32,
                head_dim: bank.head_dim as i32,
                rotary_dim: cfg.rotary_dim as i32,
                sec_h: cfg.mrope_sec_h as i32,
                sec_w: cfg.mrope_sec_w as i32,
                near_query: 0,
                fixed_anchor: 0,
                step_ti: 0,
                theta: cfg.rope_theta,
            };
            check_rt(
                unsafe {
                    qwen4_mem_inception_rotate_k_f32(
                        k_pre_rope.as_ptr(),
                        k_virt_rot.as_mut_ptr(),
                        std::ptr::null(),
                        rp,
                        stream.raw(),
                    )
                },
                "mem_inception_pre_rotate_virtual_prefix",
            )?;
            layers.insert(
                l_idx,
                GpuMemInceptionLayer {
                    k_pre_rope,
                    k_virt_rot,
                    v_slots,
                    k_rot_scratch,
                    num_slots: bank.num_slots as i32,
                    attn_scale: layer.attn_scale,
                },
            );
        }
        stream.sync()?;
        Ok(Self {
            anchor_mode: bank.anchor_mode,
            layers,
        })
    }
}

#[cfg(not(cpu_only))]
pub(crate) struct GpuCvecV2State {
    pub layer_start: usize,
    pub layer_end_inclusive: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub steering_mode: u16,
    pub global_max_angle_rad: f32,
    pub total_l1_cap: f32,
    pub axis_names: Vec<String>,
    /// Row-major `[num_layers, num_channels, hidden_size]` FP32 unit-normalized vectors on GPU.
    pub unit_vecs_f32: DeviceBuffer<f32>,
    pub axis_cfgs: DeviceBuffer<Qwen4GcadAxisParam>,
    pub extra_weights: DeviceBuffer<f32>,
    pub host_extra_weights: Vec<f32>,
}

pub const MAX_CVEC_V2_GPU_CHANNELS: usize = 64;

#[cfg(not(cpu_only))]
impl GpuCvecV2State {
    pub fn from_bundle(bundle: &W4CvV2Bundle, expected_hidden: usize) -> Result<Self> {
        let h = &bundle.header;
        ensure!(
            h.hidden_size as usize == expected_hidden,
            ".w4cv v2 hidden_size {} != model {}",
            h.hidden_size,
            expected_hidden
        );
        let d = expected_hidden;
        let nc = h.num_channels as usize;
        ensure!(
            nc > 0 && nc <= MAX_CVEC_V2_GPU_CHANNELS,
            ".w4cv v2 num_channels {} out of GPU kernel range 1..={}",
            nc,
            MAX_CVEC_V2_GPU_CHANNELS
        );
        let nl = h.num_layers as usize;
        let mut unit_vecs = vec![0.0f32; nl * nc * d];
        for (dst, src) in unit_vecs.chunks_exact_mut(d).zip(bundle.vectors.chunks_exact(d)) {
            let norm = src.iter().map(|&v| v * v).sum::<f32>().sqrt();
            ensure!(norm > 1e-12 && norm.is_finite(), "degenerate .w4cv v2 row");
            let inv = 1.0 / norm;
            for j in 0..d {
                dst[j] = src[j] * inv;
            }
        }
        let mut gpu_cfgs = Vec::with_capacity(nc);
        for name in &bundle.axis_names {
            let cfg = bundle
                .axis_configs
                .get(name)
                .copied()
                .unwrap_or_else(|| default_axis_gcad_config(name, h.max_angle_rad));
            let emo_slot = W4CV_ORDER
                .iter()
                .position(|&k| k == name.as_str())
                .map(|i| i as i32)
                .unwrap_or(-1);
            gpu_cfgs.push(Qwen4GcadAxisParam {
                gate_mode: cfg.gate_mode,
                gate_threshold: cfg.gate_threshold,
                gate_slope: cfg.gate_slope,
                max_angle_rad: cfg.max_angle_rad,
                crop_cos_min: cfg.crop_cos_min,
                crop_cos_max: cfg.crop_cos_max,
                max_delta_ratio: cfg.max_delta_ratio,
                emo_slot,
            });
        }
        let host_extra_weights = vec![0.0f32; nc];
        Ok(Self {
            layer_start: h.layer_start as usize,
            layer_end_inclusive: h.layer_end_inclusive as usize,
            num_channels: nc,
            hidden_size: d,
            steering_mode: h.steering_mode,
            global_max_angle_rad: h.max_angle_rad,
            total_l1_cap: if h.default_total_l1_cap > 0.0 {
                h.default_total_l1_cap
            } else {
                DEFAULT_TOTAL_L1_CAP
            },
            axis_names: bundle.axis_names.clone(),
            unit_vecs_f32: DeviceBuffer::from_slice(&unit_vecs)?,
            axis_cfgs: DeviceBuffer::from_slice(&gpu_cfgs)?,
            extra_weights: DeviceBuffer::from_slice(&host_extra_weights)?,
            host_extra_weights,
        })
    }

    pub fn set_axis_weights(
        &mut self,
        weights: &HashMap<String, f32>,
        stream: &CudaStream,
    ) -> Result<()> {
        for (idx, name) in self.axis_names.iter().enumerate() {
            if let Some(&w) = weights.get(name) {
                ensure!(w.is_finite(), "non-finite axis weight for {name}");
                self.host_extra_weights[idx] = w;
            }
        }
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpyAsync(
                    self.extra_weights.as_mut_ptr().cast(),
                    self.host_extra_weights.as_ptr().cast(),
                    self.host_extra_weights.len() * std::mem::size_of::<f32>(),
                    crate::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                )
            },
            "cvec_v2_extra_weights_h2d",
        )?;
        Ok(())
    }

    pub fn layer_vecs_ptr(&self, layer_idx: usize) -> Option<*const f32> {
        if layer_idx < self.layer_start || layer_idx > self.layer_end_inclusive {
            return None;
        }
        let rel = layer_idx - self.layer_start;
        Some(unsafe {
            self.unit_vecs_f32
                .as_ptr()
                .add(rel * self.num_channels * self.hidden_size)
        })
    }
}

/// Consolidated opt-in Arch-7 runtime bundle owned by `Qwen4GpuRunner`.
/// Zero GPU memory and zero kernel launches when all fields remain `None`/`0`.
#[cfg(not(cpu_only))]
#[derive(Default)]
pub(crate) struct Arch7RuntimeState {
    pub seka: Option<GpuSekaState>,
    pub l1_prefix_pin: L1PrefixPinConfig,
    pub gdn_deltas: Option<GpuGdnDeltaSState>,
    pub mem_inception: Option<GpuMemInceptionState>,
    pub cvec_v2: Option<GpuCvecV2State>,
}

#[cfg(not(cpu_only))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QsaPassMode {
    Prefill,
    Decode,
}

#[cfg(not(cpu_only))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct QsaOptsContext {
    pub layer_idx: usize,
    pub kv_idx: usize,
    pub compress_ratio: usize,
    pub mode: QsaPassMode,
    pub isolated: bool,
}

#[cfg(not(cpu_only))]
impl Arch7RuntimeState {
    #[inline]
    pub fn qsa_pin_blocks(&self, compress_ratio: usize) -> i32 {
        self.l1_prefix_pin.pin_blocks(compress_ratio)
    }

    #[inline]
    pub fn has_any_qsa_hook(&self) -> bool {
        self.seka.is_some()
            || self.l1_prefix_pin.is_enabled()
            || self.gdn_deltas.as_ref().is_some_and(|g| g.config.enabled)
            || self.mem_inception.is_some()
    }

    pub fn build_qsa_opts(&self, ctx: QsaOptsContext) -> Option<Qwen4Arch7QsaOpts> {
        if !self.has_any_qsa_hook() {
            return None;
        }
        let mut opts = Qwen4Arch7QsaOpts::default();
        let mut active = false;

        if ctx.mode == QsaPassMode::Prefill {
            if let Some(ref seka) = self.seka {
                if seka.prefix_tokens > 0 {
                    if let Some(ls) = seka.layers.get(&ctx.layer_idx) {
                        opts.seka_u_pos = ls
                            .u_pos
                            .as_ref()
                            .map_or(std::ptr::null(), DeviceBuffer::as_ptr);
                        opts.seka_u_neg = ls
                            .u_neg
                            .as_ref()
                            .map_or(std::ptr::null(), DeviceBuffer::as_ptr);
                        opts.seka_gain_pos = ls.gain_pos.as_ptr();
                        opts.seka_gain_neg = ls.gain_neg.as_ptr();
                        opts.seka_rank_pos = ls.rank_pos;
                        opts.seka_rank_neg = ls.rank_neg;
                        opts.seka_prefix_tokens = seka.prefix_tokens as i32;
                        active = true;
                    }
                }
            }
        }

        if !ctx.isolated && self.l1_prefix_pin.is_enabled() {
            let pin_blocks = self.qsa_pin_blocks(ctx.compress_ratio);
            if pin_blocks > 0 {
                opts.pin_prefix_blocks = pin_blocks;
                opts.pasta_token_end = self.l1_prefix_pin.l1_token_end as i32;
                opts.pasta_alpha = self.l1_prefix_pin.effective_pasta_alpha();
                active = true;
            }
        }

        if !ctx.isolated {
            if let Some(ref gdn) = self.gdn_deltas {
                if gdn.config.enabled && ctx.kv_idx < gdn.qsa_block_drift.len() {
                    opts.gdn_block_drift = gdn.qsa_block_drift[ctx.kv_idx].as_ptr();
                    opts.deltas_weight_cap = gdn.config.weight_cap();
                    opts.deltas_inv_scale = gdn.config.inv_scale();
                    active = true;
                }
            }
        }

        if let Some(ref mem) = self.mem_inception {
            if let Some(ml) = mem.layers.get(&ctx.layer_idx) {
                opts.mem_k_pre_rope = ml.k_pre_rope.as_ptr();
                opts.mem_k_virt_rot = ml.k_virt_rot.as_ptr();
                opts.mem_v_slots = ml.v_slots.as_ptr();
                opts.mem_k_rot_scratch = ml.k_rot_scratch.as_ptr() as *mut f32;
                opts.mem_num_slots = ml.num_slots;
                // Explicitly disable near_query during Prefill (including 1-token vision tails)
                // and enable it on Decode (M=1, M=2, M=3) when bank uses NearQuery.
                opts.mem_near_query = i32::from(
                    ctx.mode == QsaPassMode::Decode
                        && mem.anchor_mode == MemoryAnchorMode::NearQuery,
                );
                opts.mem_attn_scale = ml.attn_scale;
                active = true;
            }
        }

        active.then_some(opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_wifebrain_root() -> Option<std::path::PathBuf> {
        let marker = |root: &Path| {
            root.join("tools")
                .join("qwen4_engine")
                .join("seka_memory_inception.py")
                .is_file()
        };
        if let Some(env_root) = std::env::var_os("WIFE_BRAIN_ROOT") {
            let p = std::path::PathBuf::from(env_root);
            if marker(&p) {
                return Some(p);
            }
        }
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        for anc in manifest_dir.ancestors().take(7) {
            let cand = anc.join("WifeBrain");
            if marker(&cand) {
                return Some(cand);
            }
        }
        None
    }

    fn python_has_torch_and_numpy(exe: &Path) -> bool {
        std::process::Command::new(exe)
            .args(["-X", "utf8", "-c", "import torch, numpy"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    fn find_python_with_torch() -> Option<std::path::PathBuf> {
        if let Some(env_py) = std::env::var_os("WIFE_TEST_PYTHON") {
            let p = std::path::PathBuf::from(env_py);
            if python_has_torch_and_numpy(&p) {
                return Some(p);
            }
            return None;
        }
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let venv_rels = [
            Path::new("venv_cpu_torch").join("Scripts").join("python.exe"),
            Path::new("venv_cpu_torch").join("bin").join("python"),
        ];
        for anc in manifest_dir.ancestors().take(6) {
            for rel in &venv_rels {
                let direct = anc.join(rel);
                if direct.is_file() && python_has_torch_and_numpy(&direct) {
                    return Some(direct);
                }
            }
            if let Ok(entries) = std::fs::read_dir(anc) {
                for entry in entries.flatten() {
                    let child = entry.path();
                    if !child.is_dir() {
                        continue;
                    }
                    for rel in &venv_rels {
                        let cand = child.join(rel);
                        if cand.is_file() && python_has_torch_and_numpy(&cand) {
                            return Some(cand);
                        }
                    }
                }
            }
        }
        let default_py = std::path::PathBuf::from("python");
        python_has_torch_and_numpy(&default_py).then_some(default_py)
    }

    #[test]
    fn seka_binary_roundtrip_and_cpu_math() {
        let h_kv = 2usize;
        let d = 8usize;
        let r_pos = 2usize;
        let r_neg = 1usize;
        let mut u_pos = vec![0.0f32; h_kv * r_pos * d];
        let mut u_neg = vec![0.0f32; h_kv * r_neg * d];
        u_pos[0] = 1.0;
        u_pos[d + 1] = 1.0;
        u_pos[r_pos * d + 2] = 1.0;
        u_pos[r_pos * d + d + 3] = 1.0;
        u_neg[4] = 1.0;
        u_neg[d + 5] = 1.0;

        let spec = SekaLayerSpec {
            layer_idx: 3,
            num_kv_heads: h_kv,
            head_dim: d,
            rank_pos: r_pos,
            rank_neg: r_neg,
            u_pos,
            u_neg,
            gain_pos: vec![0.5, 0.25],
            gain_neg: vec![0.4, 0.5],
        };
        let mut layers = BTreeMap::new();
        layers.insert(3, spec.clone());
        let bundle = SekaBundle {
            num_kv_heads: h_kv,
            head_dim: d,
            prefix_tokens: 2,
            dtype_code: WeightCodec::Fp32,
            base_model_blake3: [0xAB; 32],
            layers,
        };
        let bytes = serialize_seka_bytes(&bundle).unwrap();
        let parsed = parse_seka_bytes(&bytes).unwrap();
        assert_eq!(parsed, bundle);

        let mut k = vec![1.0f32; 3 * h_kv * d];
        apply_seka_key_edit_cpu(
            &mut k,
            &spec,
            SekaEditRange {
                seq_pos_base: 0,
                m_tokens: 3,
                prefix_tokens: 2,
            },
        )
        .unwrap();
        assert!((k[0] - 1.5).abs() < 1e-6);
        assert!((k[4] - 0.6).abs() < 1e-6);
        // Token 2 >= prefix_tokens (2) must remain completely untouched.
        assert!((k[2 * h_kv * d] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn memory_inception_binary_enforces_2mib_cap_and_conflict_free_positions() {
        let mut layers = BTreeMap::new();
        layers.insert(
            15,
            MemoryInceptionLayer {
                layer_idx: 15,
                num_kv_heads: 2,
                num_slots: 4,
                head_dim: 8,
                k_pre_rope: vec![0.25; 2 * 4 * 8],
                v_slots: vec![-0.5; 2 * 4 * 8],
                attn_scale: 1.25,
            },
        );
        let bank = MemoryInceptionBank {
            num_slots: 4,
            num_kv_heads: 2,
            head_dim: 8,
            anchor_mode: MemoryAnchorMode::NearQuery,
            dtype_code: WeightCodec::Fp16,
            base_model_blake3: [0xCD; 32],
            layers,
        };
        let raw = serialize_memory_inception_bytes(&bank).unwrap();
        assert!(raw.len() < MEM_INCEPTION_MAX_BYTES);
        let parsed = parse_memory_inception_bytes(&raw).unwrap();
        assert_eq!(parsed, bank);

        // Verify strict < 2 MiB rejection on oversized file.
        let oversized = vec![0u8; MEM_INCEPTION_MAX_BYTES];
        assert!(parse_memory_inception_bytes(&oversized).is_err());

        // NearQuery on single-token decode uses anchor + [1..=M]; prefill uses [-M..-1].
        assert_eq!(
            memory_inception_positions(MemoryAnchorMode::NearQuery, 1024, 4, true),
            vec![1025, 1026, 1027, 1028]
        );
        assert_eq!(
            memory_inception_positions(MemoryAnchorMode::NearQuery, 1024, 4, false),
            vec![-4, -3, -2, -1]
        );
        assert_eq!(
            memory_inception_positions(MemoryAnchorMode::VirtualPrefix, 1024, 4, true),
            vec![-4, -3, -2, -1]
        );
    }

    #[test]
    fn angular_tangent_space_projection_prevents_radial_amplification() {
        // Reproduces Cold Audit #432: strong radial channel collinear with h + tiny orthogonal channel.
        let d = 16usize;
        let mut h = vec![0.0f32; d];
        h[0] = 3.5;
        let h_norm = 3.5f32;

        let mut vecs = vec![0.0f32; 2 * d];
        vecs[0] = 1.0; // channel 0: purely radial (parallel to h)
        vecs[d + 1] = 1.0; // channel 1: purely orthogonal

        let cfgs = vec![
            GcadAxisConfig {
                gate_mode: GATE_MODE_ALWAYS,
                crop_cos_min: 0.95,
                crop_cos_max: 0.99,
                max_angle_rad: 0.5,
                max_delta_ratio: 1.0,
                ..Default::default()
            },
            GcadAxisConfig {
                gate_mode: GATE_MODE_ALWAYS,
                max_angle_rad: 0.5,
                max_delta_ratio: 1.0,
                ..Default::default()
            },
        ];
        // Tiny orthogonal weight (0.001 rad) paired with strong radial weight (0.3 rad).
        let weights = vec![0.3f32, 0.001f32];
        let out = apply_cvec_v2_layer_steering_cpu(&h, &vecs, &weights, &cfgs, 0.35).unwrap();
        let out_norm = out.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!(
            (out_norm - h_norm).abs() < 1e-5,
            "norm must be strictly preserved: before={h_norm}, after={out_norm}"
        );
        // Angle rotated must be 0.001 rad (NOT amplified by radial channel 0!).
        let dot: f32 = h.iter().zip(&out).map(|(&a, &b)| a * b).sum();
        let angle = (dot / (h_norm * out_norm)).clamp(-1.0, 1.0).acos();
        assert!(
            (angle - 0.001).abs() < 2e-4,
            "radial channel must not amplify orthogonal channel: angle={angle}"
        );
    }

    #[test]
    fn python_generated_w4seka_w4mem_w4cv_v2_zero_bit_and_math_parity() {
        let Some(wb_root) = find_wifebrain_root() else {
            eprintln!("skipping python Arch-7 parity test: WifeBrain root not found");
            return;
        };
        let Some(py_exe) = find_python_with_torch() else {
            eprintln!("skipping python Arch-7 parity test: no python with torch+numpy found");
            return;
        };
        let tmp = std::env::temp_dir().join(format!(
            "wife_arch7_py_parity_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let script = r#"
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
out_dir = Path(sys.argv[2])

from tools.qwen4_engine import seka_memory_inception as smi
from tools.qwen4_engine import extract_cvec as ec
from tools.qwen4_engine.w4m_format import WeightCodec

rng = np.random.default_rng(20261229)

# 1. Real .w4seka
k_l1 = rng.standard_normal((16, 2, 16)).astype(np.float32)
k_dist = rng.standard_normal((16, 2, 16)).astype(np.float32)
seka_bundle = smi.calibrate_seka_bundle(
    {3: (k_l1, k_dist), 7: (k_l1 * 0.5, k_dist * 1.2)},
    config=smi.SekaCalibrationConfig(rank_pos=3, rank_neg=2, default_gain_pos=0.4, default_gain_neg=0.3),
    prefix_tokens=4,
    base_model_blake3=bytes(range(32)),
)
seka_bundle.dtype_code = int(WeightCodec.FP32)
smi.save_seka_binary(out_dir / "test.w4seka", seka_bundle)
k_in = rng.standard_normal((1, 2, 6, 16)).astype(np.float32)
pmask = torch.tensor([True, True, True, True, False, False]).view(1, 1, 6, 1)
k_edited = smi.apply_seka_key_edit(torch.from_numpy(k_in), seka_bundle.layers[3], prefix_mask=pmask).numpy()

# 2. Real .w4mem
raw_kv = {
    15: (rng.standard_normal((2, 6, 16)).astype(np.float32), rng.standard_normal((2, 6, 16)).astype(np.float32)),
    19: (rng.standard_normal((2, 6, 16)).astype(np.float32), rng.standard_normal((2, 6, 16)).astype(np.float32)),
}
mem_bank = smi.build_memory_inception_bank(
    raw_kv, num_slots=4, anchor_mode="near_query", dtype_code=int(WeightCodec.FP32),
    base_model_blake3=bytes(range(10, 42)),
)
mem_bank.layers[15].attn_scale = 1.35
smi.save_memory_inception_binary(out_dir / "test.w4mem", mem_bank)

# 3. Real .w4cv v2 (16 emotions + ja_lock + anti_assistant_axis) AND legacy v1
axis_names = list(ec.CANONICAL_AXES_V2)
vecs_v2 = rng.standard_normal((3, len(axis_names), 16)).astype(np.float32)
vecs_v2 /= np.linalg.norm(vecs_v2, axis=-1, keepdims=True)
ec.save_w4cv_v2(
    out_dir / "test_v2.w4cv",
    vecs_v2,
    axis_names=axis_names,
    options=ec.W4CvV2SaveOptions(
        base_model_blake3=bytes(range(20, 52)),
        layer_start=12,
        layer_end_inclusive=14,
        dtype=WeightCodec.FP32,
        default_total_l1_cap=5.0,
        steering_mode=smi.STEERING_MODE_ANGULAR_GCAD,
        max_angle_rad=0.32,
    ),
)
vecs_v1 = vecs_v2[:, :16, :].copy()
ec.save_w4cv(
    out_dir / "test_v1.w4cv",
    vecs_v1,
    emotion_names=ec.CANONICAL_EMOTIONS_16,
    base_model_blake3=bytes(range(30, 62)),
    layer_start=12,
    layer_end_inclusive=14,
    dtype=WeightCodec.FP16,
    default_total_l1_cap=7.5,
)

# Compute exact Python reference output for .w4cv v2 steering
bundle_loaded = ec.load_w4cv_v2(out_dir / "test_v2.w4cv")
weights_map = {"love": 0.25, "shy": -0.15, "ja_lock": 0.30, "anti_assistant_axis": 0.20}
rt = smi.prepare_cvec_layer_runtime(
    bundle_loaded.vectors[0],
    bundle_loaded.axis_names,
    weights_map,
    (12, bundle_loaded.header.default_total_l1_cap, bundle_loaded.header.max_angle_rad, bundle_loaded.axis_configs),
    torch.device("cpu"),
)
h_in = rng.standard_normal((1, 1, 16)).astype(np.float32)
h_out = smi.apply_cvec_layer_steering(torch.from_numpy(h_in), rt).numpy()

ref = {
    "k_in": k_in[0].transpose(1, 0, 2).reshape(-1).tolist(),
    "k_edited": k_edited[0].transpose(1, 0, 2).reshape(-1).tolist(),
    "h_in": h_in.reshape(-1).tolist(),
    "h_out": h_out.reshape(-1).tolist(),
    "weights_map": weights_map,
    "seka_u_pos_l3_bits": seka_bundle.layers[3].u_pos.view(np.uint32).reshape(-1).tolist(),
    "mem_k_l15_bits": mem_bank.layers[15].k_pre_rope.view(np.uint32).reshape(-1).tolist(),
    "cvec_v2_bits": bundle_loaded.vectors.astype(np.float32).view(np.uint32).reshape(-1).tolist(),
}
(out_dir / "ref.json").write_text(json.dumps(ref), encoding="utf-8")
"#;
        let script_path = tmp.join("gen_arch7_fixtures.py");
        std::fs::write(&script_path, script).unwrap();
        let output = std::process::Command::new(&py_exe)
            .args(["-X", "utf8"])
            .arg(&script_path)
            .arg(&wb_root)
            .arg(&tmp)
            .output()
            .expect("failed to launch python for Arch-7 fixture generation");
        assert!(
            output.status.success(),
            "python Arch-7 fixture generator failed (exe={}): {}",
            py_exe.display(),
            String::from_utf8_lossy(&output.stderr)
        );

        let ref_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tmp.join("ref.json")).unwrap()).unwrap();

        // 1. Verify 0-bit exact unpack of Python-generated .w4seka + exact numerical parity
        let seka = load_seka_binary(tmp.join("test.w4seka")).unwrap();
        assert_eq!(seka.prefix_tokens, 4);
        assert_eq!(seka.layers.len(), 2);
        let py_up_bits: Vec<u32> = serde_json::from_value(ref_val["seka_u_pos_l3_bits"].clone()).unwrap();
        let rs_up_bits: Vec<u32> = seka.layers[&3].u_pos.iter().map(|v| v.to_bits()).collect();
        assert_eq!(rs_up_bits, py_up_bits, ".w4seka u_pos must match Python 0-bit exactly");

        let mut k_rs: Vec<f32> = serde_json::from_value(ref_val["k_in"].clone()).unwrap();
        let k_py: Vec<f32> = serde_json::from_value(ref_val["k_edited"].clone()).unwrap();
        apply_seka_key_edit_cpu(
            &mut k_rs,
            &seka.layers[&3],
            SekaEditRange {
                seq_pos_base: 0,
                m_tokens: 6,
                prefix_tokens: 4,
            },
        )
        .unwrap();
        let max_seka_diff = k_rs
            .iter()
            .zip(&k_py)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_seka_diff < 1e-5, "SEKA CPU parity diff={max_seka_diff}");

        // 2. Verify 0-bit exact unpack of Python-generated .w4mem
        let mem = load_memory_inception_binary(tmp.join("test.w4mem")).unwrap();
        assert_eq!(mem.anchor_mode, MemoryAnchorMode::NearQuery);
        assert_eq!(mem.num_slots, 4);
        assert!((mem.layers[&15].attn_scale - 1.35).abs() < 1e-6);
        let py_mk_bits: Vec<u32> = serde_json::from_value(ref_val["mem_k_l15_bits"].clone()).unwrap();
        let rs_mk_bits: Vec<u32> = mem.layers[&15]
            .k_pre_rope
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(rs_mk_bits, py_mk_bits, ".w4mem k_pre_rope must match Python 0-bit exactly");

        // 3. Verify 0-bit exact unpack of Python-generated .w4cv v2 AND legacy v1 compatibility
        let cv2 = load_w4cv_v2(tmp.join("test_v2.w4cv")).unwrap();
        assert_eq!(cv2.header.format_version, W4CV_V2_CONTAINER_VERSION);
        assert_eq!(cv2.header.steering_mode, STEERING_MODE_ANGULAR_GCAD);
        assert_eq!(cv2.axis_names.len(), 18);
        assert!(cv2.axis_names.contains(&JA_LOCK_AXIS.to_string()));
        assert!(cv2.axis_names.contains(&ANTI_ASSISTANT_AXIS.to_string()));
        let py_cv_bits: Vec<u32> = serde_json::from_value(ref_val["cvec_v2_bits"].clone()).unwrap();
        let rs_cv_bits: Vec<u32> = cv2.vectors.iter().map(|v| v.to_bits()).collect();
        assert_eq!(rs_cv_bits, py_cv_bits, ".w4cv v2 tensor must match Python 0-bit exactly");

        let cv1 = load_w4cv_v2(tmp.join("test_v1.w4cv")).unwrap();
        assert_eq!(cv1.header.format_version, W4CV_V1_CONTAINER_VERSION);
        assert_eq!(cv1.header.steering_mode, STEERING_MODE_LINEAR);
        assert_eq!(cv1.axis_names.len(), 16);

        // Verify exact Python <-> Rust numerical parity for multi-channel angular + GCAD steering
        let h_in: Vec<f32> = serde_json::from_value(ref_val["h_in"].clone()).unwrap();
        let h_py: Vec<f32> = serde_json::from_value(ref_val["h_out"].clone()).unwrap();
        let wmap: HashMap<String, f32> =
            serde_json::from_value(ref_val["weights_map"].clone()).unwrap();
        let weights_vec: Vec<f32> = cv2
            .axis_names
            .iter()
            .map(|n| wmap.get(n).copied().unwrap_or(0.0))
            .collect();
        let cfgs_vec: Vec<GcadAxisConfig> = cv2
            .axis_names
            .iter()
            .map(|n| cv2.axis_configs[n])
            .collect();
        let d = cv2.header.hidden_size as usize;
        let nc = cv2.header.num_channels as usize;
        let h_rs = apply_cvec_v2_layer_steering_cpu(
            &h_in,
            &cv2.vectors[..nc * d],
            &weights_vec,
            &cfgs_vec,
            cv2.header.max_angle_rad,
        )
        .unwrap();
        let max_cv_diff = h_rs
            .iter()
            .zip(&h_py)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_cv_diff < 1e-5, ".w4cv v2 angular+GCAD CPU parity diff={max_cv_diff}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn gpu_arch7_seka_pinning_deltas_mem_inception_and_cvec_v2_parity() -> Result<()> {
        use crate::cuda_ffi::*;

        let stream = CudaStream::new_non_blocking()?;

        // 1. GPU SEKA spectral key edit parity against CPU reference
        let h_kv = 2usize;
        let d = 16usize;
        let r_pos = 3usize;
        let r_neg = 2usize;
        let m = 6usize;
        let prefix = 4usize;
        let mut u_pos = vec![0.0f32; h_kv * r_pos * d];
        let mut u_neg = vec![0.0f32; h_kv * r_neg * d];
        for i in 0..u_pos.len() {
            u_pos[i] = ((i as f32) * 0.17).sin() * 0.2;
        }
        for i in 0..u_neg.len() {
            u_neg[i] = ((i as f32) * 0.23).cos() * 0.2;
        }
        let spec = SekaLayerSpec {
            layer_idx: 3,
            num_kv_heads: h_kv,
            head_dim: d,
            rank_pos: r_pos,
            rank_neg: r_neg,
            u_pos: u_pos.clone(),
            u_neg: u_neg.clone(),
            gain_pos: vec![0.45, 0.30],
            gain_neg: vec![0.35, 0.20],
        };
        let k_init: Vec<f32> = (0..m * h_kv * d)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        let mut k_cpu = k_init.clone();
        apply_seka_key_edit_cpu(
            &mut k_cpu,
            &spec,
            SekaEditRange {
                seq_pos_base: 0,
                m_tokens: m,
                prefix_tokens: prefix,
            },
        )?;
        let mut d_k = DeviceBuffer::from_slice(&k_init)?;
        let d_up = DeviceBuffer::from_slice(&u_pos)?;
        let d_un = DeviceBuffer::from_slice(&u_neg)?;
        let d_gp = DeviceBuffer::from_slice(&spec.gain_pos)?;
        let d_gn = DeviceBuffer::from_slice(&spec.gain_neg)?;
        check_rt(
            unsafe {
                qwen4_seka_edit_tensor_f32(
                    d_k.as_mut_ptr(),
                    d_up.as_ptr(),
                    d_un.as_ptr(),
                    d_gp.as_ptr(),
                    d_gn.as_ptr(),
                    Qwen4SekaEditParams {
                        layer: 0,
                        seq_pos_base: 0,
                        m_tokens: m as i32,
                        prefix_tokens: prefix as i32,
                        n_kv_heads: h_kv as i32,
                        head_dim: d as i32,
                        rank_pos: r_pos as i32,
                        rank_neg: r_neg as i32,
                    },
                    stream.raw(),
                )
            },
            "seka_edit_tensor_test",
        )?;
        stream.sync()?;
        let k_gpu = d_k.to_vec()?;
        let seka_diff = k_gpu
            .iter()
            .zip(&k_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(seka_diff < 1e-5, "GPU SEKA parity diff={seka_diff}");
        // Verify tokens >= prefix_tokens remain untouched on GPU.
        assert_eq!(&k_gpu[prefix * h_kv * d..], &k_init[prefix * h_kv * d..]);

        // 2. GPU QSA L1 Prefix Pinning + GDN DeltaS Bounded Surprise Prior
        let n_blocks = 64usize;
        let keep = 8usize;
        let pin_blocks = 3usize;
        let mut base_scores = vec![0.05f32; n_blocks];
        // Make distractor blocks [10..20) score much higher than L1 blocks [0..3).
        for b in 10..20 {
            base_scores[b] = 5.0 + (b as f32) * 0.1;
        }
        // Give block 42 high GDN state drift so DeltaS lifts it into Top-K!
        let mut block_drift = vec![0.0f32; n_blocks];
        block_drift[42] = 10.0;
        let d_base = DeviceBuffer::from_slice(&base_scores)?;
        let d_drift = DeviceBuffer::from_slice(&block_drift)?;
        let mut d_out_scores = DeviceBuffer::<f32>::alloc(n_blocks)?;
        let mut d_out_ids = DeviceBuffer::<i32>::alloc(keep)?;
        check_rt(
            unsafe {
                qwen4_qsa_select_blocks_arch7_test(
                    d_base.as_ptr(),
                    d_drift.as_ptr(),
                    10.0, // weight * cap = 10.0 -> pushes block 42 above distractors
                    1.0,
                    n_blocks as i32,
                    keep as i32,
                    pin_blocks as i32,
                    d_out_scores.as_mut_ptr(),
                    d_out_ids.as_mut_ptr(),
                    stream.raw(),
                )
            },
            "qsa_select_blocks_arch7_test",
        )?;
        stream.sync()?;
        let ids = d_out_ids.to_vec()?;
        assert_eq!(&ids[..pin_blocks], &[0, 1, 2], "L1 blocks must be pinned");
        assert!(
            ids.contains(&42),
            "high-drift block 42 must be promoted by bounded DeltaS surprise prior: ids={ids:?}"
        );

        // 3. GPU GDN DeltaS drift accumulator & causal block pooling
        let nk = 2usize;
        let nv = 4usize;
        let gdn_d = 16usize;
        let gdn_m = 4usize;
        let c_dim = (2 * nk + nv) * gdn_d;
        let conv_out: Vec<f32> = (0..gdn_m * c_dim).map(|i| ((i as f32) * 0.09).sin()).collect();
        let o_raw: Vec<f32> = (0..gdn_m * nv * gdn_d).map(|i| ((i as f32) * 0.07).cos()).collect();
        let a = vec![0.1f32; gdn_m * nv];
        let b = vec![0.2f32; gdn_m * nv];
        let a_log = vec![-1.0f32, -2.0, -3.0, -4.0];
        let dt_bias = vec![0.0f32; nv];
        let dasc = compute_dasc_layer_horizon(&a_log, &dt_bias, 1.0)?;
        let state = vec![0.05f32; nv * gdn_d * gdn_d];

        let d_conv = DeviceBuffer::from_slice(&conv_out)?;
        let d_oraw = DeviceBuffer::from_slice(&o_raw)?;
        let d_a = DeviceBuffer::from_slice(&a)?;
        let d_b = DeviceBuffer::from_slice(&b)?;
        let d_alog = DeviceBuffer::from_slice(&a_log)?;
        let d_dtb = DeviceBuffer::from_slice(&dt_bias)?;
        let d_dasc = DeviceBuffer::from_slice(&dasc.head_weights)?;
        let d_state = DeviceBuffer::from_slice(&state)?;
        let mut d_inorms = DeviceBuffer::<f32>::alloc(nv)?;
        let mut d_accum = DeviceBuffer::<f32>::alloc(gdn_m)?;
        let mut d_tail = DeviceBuffer::<f32>::alloc(4)?;
        let mut d_blk = DeviceBuffer::<f32>::alloc(2)?;
        check_rt(
            unsafe {
                qwen4_gdn_state_frob_norm_f32(
                    d_state.as_ptr(),
                    d_inorms.as_mut_ptr(),
                    nv as i32,
                    gdn_d as i32,
                    stream.raw(),
                )
            },
            "gdn_frob_norm",
        )?;
        check_rt(
            unsafe {
                qwen4_gdn_accum_drift_f32(
                    d_conv.as_ptr(),
                    d_oraw.as_ptr(),
                    d_a.as_ptr(),
                    d_b.as_ptr(),
                    d_alog.as_ptr(),
                    d_dtb.as_ptr(),
                    d_dasc.as_ptr(),
                    d_inorms.as_ptr(),
                    d_accum.as_mut_ptr(),
                    Qwen4GdnDriftParams {
                        m_tokens: gdn_m as i32,
                        nk: nk as i32,
                        nv: nv as i32,
                        head_dim: gdn_d as i32,
                        reset_accum: 1,
                    },
                    stream.raw(),
                )
            },
            "gdn_accum_drift",
        )?;
        check_rt(
            unsafe {
                qwen4_gdn_pool_block_drift_f32(
                    d_accum.as_ptr(),
                    d_tail.as_mut_ptr(),
                    std::ptr::null_mut(),
                    d_blk.as_mut_ptr(),
                    std::ptr::null(),
                    0,
                    gdn_m as i32,
                    4,
                    1.0,
                    stream.raw(),
                )
            },
            "gdn_pool_drift",
        )?;
        stream.sync()?;
        let accum_v = d_accum.to_vec()?;
        let blk_v = d_blk.to_vec()?;
        let expected_mean: f32 = accum_v.iter().sum::<f32>() / 4.0;
        assert!(expected_mean > 0.0 && expected_mean.is_finite());
        assert!((blk_v[0] - expected_mean).abs() < 1e-5);

        // 4. GPU Memory Inception RoPE parity (virtual_prefix [-M..-1] and near_query anchor+[1..M])
        let num_slots = 4usize;
        let k_pre: Vec<f32> = (0..h_kv * num_slots * d)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let d_kpre = DeviceBuffer::from_slice(&k_pre)?;
        let mut d_krot = DeviceBuffer::<f32>::alloc(k_pre.len())?;
        for (mode, near_flag, anchor) in [
            (MemoryAnchorMode::VirtualPrefix, 0i32, 0i32),
            (MemoryAnchorMode::NearQuery, 1i32, 2048i32),
        ] {
            check_rt(
                unsafe {
                    qwen4_mem_inception_rotate_k_f32(
                        d_kpre.as_ptr(),
                        d_krot.as_mut_ptr(),
                        std::ptr::null(),
                        Qwen4MemInceptionRopeParams {
                            n_kv_heads: h_kv as i32,
                            num_slots: num_slots as i32,
                            head_dim: d as i32,
                            rotary_dim: 8,
                            sec_h: 11,
                            sec_w: 10,
                            near_query: near_flag,
                            fixed_anchor: anchor,
                            step_ti: 0,
                            theta: 1e7,
                        },
                        stream.raw(),
                    )
                },
                "mem_inception_rope_test",
            )?;
            stream.sync()?;
            let gpu_rot = d_krot.to_vec()?;
            let cpu_rot = rotate_memory_inception_keys_cpu(
                &k_pre,
                &MemRopeCpuParams {
                    num_kv_heads: h_kv,
                    num_slots,
                    head_dim: d,
                    rotary_dim: 8,
                    theta: 1e7,
                    mode,
                    anchor,
                    is_single_decode: near_flag != 0,
                },
            );
            let max_diff = gpu_rot
                .iter()
                .zip(&cpu_rot)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "GPU Memory Inception RoPE diff={max_diff}");
        }

        // 5. GPU .w4cv v2 multi-channel angular tangent-space rotation + GCAD parity & norm preservation
        let hidden = 64usize;
        let nc = 4usize; // 2 emotion channels + ja_lock + anti_assistant_axis
        let h_in: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.21).sin() + 0.3).collect();
        let mut unit_vecs = vec![0.0f32; nc * hidden];
        for c in 0..nc {
            let row = &mut unit_vecs[c * hidden..(c + 1) * hidden];
            if c == 0 {
                // Channel 0 intentionally collinear with h_in to test radial rejection on GPU!
                row.copy_from_slice(&h_in);
            } else {
                for j in 0..hidden {
                    row[j] = (((c * 31 + j) as f32) * 0.19).cos();
                }
            }
            let n = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
            for v in row.iter_mut() {
                *v /= n;
            }
        }
        let weights = vec![0.35f32, 0.22, 0.28, -0.18];
        let cfgs = vec![
            default_axis_gcad_config("love", 0.35),
            default_axis_gcad_config("shy", 0.35),
            default_axis_gcad_config(JA_LOCK_AXIS, 0.35),
            default_axis_gcad_config(ANTI_ASSISTANT_AXIS, 0.35),
        ];
        let gpu_cfgs: Vec<Qwen4GcadAxisParam> = cfgs
            .iter()
            .map(|c| Qwen4GcadAxisParam {
                gate_mode: c.gate_mode,
                gate_threshold: c.gate_threshold,
                gate_slope: c.gate_slope,
                max_angle_rad: c.max_angle_rad,
                crop_cos_min: c.crop_cos_min,
                crop_cos_max: c.crop_cos_max,
                max_delta_ratio: c.max_delta_ratio,
                emo_slot: -1,
            })
            .collect();
        let h_cpu = apply_cvec_v2_layer_steering_cpu(&h_in, &unit_vecs, &weights, &cfgs, 0.35)?;

        let mut d_h = DeviceBuffer::from_slice(&h_in)?;
        let d_vecs = DeviceBuffer::from_slice(&unit_vecs)?;
        let d_w = DeviceBuffer::from_slice(&weights)?;
        let d_cfgs = DeviceBuffer::from_slice(&gpu_cfgs)?;
        check_rt(
            unsafe {
                qwen4_cvec_v2_angular_steer_f32(
                    d_h.as_mut_ptr(),
                    d_vecs.as_ptr(),
                    d_w.as_ptr(),
                    d_cfgs.as_ptr(),
                    std::ptr::null(),
                    Qwen4CvecV2SteerParams {
                        m_tokens: 1,
                        num_channels: nc as i32,
                        hidden: hidden as i32,
                        global_max_angle_rad: 0.35,
                        total_l1_cap: 7.5,
                    },
                    stream.raw(),
                )
            },
            "cvec_v2_angular_steer_test",
        )?;
        stream.sync()?;
        let h_gpu = d_h.to_vec()?;
        let cv_diff = h_gpu
            .iter()
            .zip(&h_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(cv_diff < 1e-5, "GPU .w4cv v2 angular+GCAD parity diff={cv_diff}");
        let norm_in = h_in.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let norm_gpu = h_gpu.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm_gpu - norm_in).abs() < 1e-4,
            "GPU angular steering must preserve norm: in={norm_in}, out={norm_gpu}"
        );
        Ok(())
    }

    #[test]
    fn l1_prefix_pin_config_sanitizes_negative_and_non_finite_alpha() {
        let neg = L1PrefixPinConfig::with_alpha(964, -0.5);
        assert_eq!(neg.effective_pasta_alpha(), 0.0);
        assert!(neg.validate().is_err());
        let san = neg.sanitized();
        assert_eq!(san.l1_token_end, 964);
        assert_eq!(san.pasta_alpha, 0.0);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-4] {
            let cfg = L1PrefixPinConfig::with_alpha(512, bad);
            assert_eq!(cfg.effective_pasta_alpha(), 0.0);
            assert_eq!(cfg.sanitized().pasta_alpha, 0.0);
        }

        let dis = L1PrefixPinConfig::with_alpha(0, 0.5);
        assert_eq!(dis.effective_pasta_alpha(), 0.0);
        assert_eq!(dis.sanitized(), L1PrefixPinConfig::disabled());

        let valid = L1PrefixPinConfig::new(964);
        assert_eq!(valid.effective_pasta_alpha(), DEFAULT_PASTA_ALPHA);
        assert_eq!(valid.sanitized(), valid);
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn gpu_arch7_r2_dynamic_sp_qsa_pin_overrides_static_capture() -> Result<()> {
        use crate::cuda_ffi::*;

        let stream = CudaStream::new_non_blocking()?;
        let n_blocks = 64usize;
        let ratio = 4i32;
        let keep = 8usize;
        let mut scores = vec![0.05f32; n_blocks];
        for b in 0..5 {
            scores[b] = 50.0 + (b as f32);
        }
        for b in 20..30 {
            scores[b] = 10.0 + (b as f32) * 0.1;
        }
        let d_scores = DeviceBuffer::from_slice(&scores)?;
        let mut d_ids = DeviceBuffer::<i32>::alloc(keep)?;

        let mut run_select = |sp_pin: i32, static_override: i32| -> Result<Vec<i32>> {
            let mut sp = Qwen4StepParams::default();
            sp.seq_pos = (n_blocks as i32) * ratio - 1;
            sp.qsa_pin_blocks = sp_pin;
            let d_sp = DeviceBuffer::from_slice(&[sp])?;
            check_rt(
                unsafe {
                    qwen4_select_blocks_dynamic_sp_test(
                        d_scores.as_ptr(),
                        d_ids.as_mut_ptr(),
                        d_sp.as_ptr(),
                        0,
                        ratio,
                        keep as i32,
                        static_override,
                        stream.raw(),
                    )
                },
                "select_blocks_dynamic_sp",
            )?;
            stream.sync()?;
            d_ids.to_vec()
        };

        let ids_off = run_select(0, 128)?;
        for b in 0..5i32 {
            assert!(
                ids_off.contains(&b),
                "sp->qsa_pin_blocks=0 must override static pin_override=128: ids={ids_off:?}"
            );
        }

        let ids_on = run_select(3, 0)?;
        assert!(
            ids_on.iter().all(|&b| b >= 3),
            "sp->qsa_pin_blocks=3 must exclude directly-pinned [0..3) from ids: ids={ids_on:?}"
        );
        assert!(ids_on.contains(&3) && ids_on.contains(&4), "ids={ids_on:?}");

        let ids_resized = run_select(5, 3)?;
        assert!(
            ids_resized.iter().all(|&b| (20..30).contains(&(b as usize))),
            "sp->qsa_pin_blocks=5 must override static pin_override=3: ids={ids_resized:?}"
        );
        Ok(())
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn gpu_i2b_qsa_l1_pin_gt_512_tokens_and_pasta05_decode_and_prefill_parity() -> Result<()> {
        use crate::cuda_ffi::*;

        let stream = CudaStream::new_non_blocking()?;
        let nh = 4usize;
        let nk = 2usize;
        let d = 256usize;
        let ratio = 4usize;
        let keep = 128usize;
        let l1_token_end = 605usize;
        let pasta_alpha = 0.5f32;
        let cfg = L1PrefixPinConfig::with_alpha(l1_token_end, pasta_alpha);
        let pin_blocks = cfg.pin_blocks(ratio) as usize;
        assert_eq!(pin_blocks, 152);

        let total_seq = 1538usize;
        let full_blocks = total_seq / ratio;
        let kv_row_elems = 2 * nk * d;

        let mut kv_host_f16 = vec![0u16; total_seq * kv_row_elems];
        let mut k_ref_f32 = vec![0.0f32; total_seq * nk * d];
        let mut v_ref_f32 = vec![0.0f32; total_seq * nk * d];
        for tok in 0..total_seq {
            let row_base = tok * kv_row_elems;
            for h in 0..nk {
                for j in 0..d {
                    let seed_k = ((tok * 13 + h * 7 + j * 3) as f32 * 0.017).sin() * 0.35;
                    let seed_v = if tok < l1_token_end {
                        0.6 + ((tok * 5 + j) as f32 * 0.011).cos() * 0.15
                    } else {
                        -0.4 + ((tok * 7 + j) as f32 * 0.013).sin() * 0.15
                    };
                    let kh = f32_to_f16(seed_k);
                    let vh = f32_to_f16(seed_v);
                    kv_host_f16[row_base + h * d + j] = kh;
                    kv_host_f16[row_base + nk * d + h * d + j] = vh;
                    k_ref_f32[(tok * nk + h) * d + j] = f16_to_f32(kh);
                    v_ref_f32[(tok * nk + h) * d + j] = f16_to_f32(vh);
                }
            }
        }
        let d_kv_backing = DeviceBuffer::from_slice(&kv_host_f16)?;
        let row_ptrs: Vec<u64> = (0..total_seq)
            .map(|t| unsafe { (d_kv_backing.as_ptr() as *mut u16).add(t * kv_row_elems) as u64 })
            .collect();
        let d_row_ptrs = DeviceBuffer::from_slice(&row_ptrs)?;
        let row_table_ptr = d_row_ptrs.as_ptr() as *const *mut u16;

        let q_dec: Vec<f32> = (0..nh * 2 * d)
            .map(|i| ((i as f32) * 0.031).cos() * 0.4)
            .collect();
        let mut block_scores = vec![0.01f32; full_blocks];
        for b in 200..360 {
            block_scores[b] = 5.0 + (b as f32) * 0.02;
        }
        let d_q_dec = DeviceBuffer::from_slice(&q_dec)?;
        let d_scores = DeviceBuffer::from_slice(&block_scores)?;
        let mut d_ids = DeviceBuffer::<i32>::alloc(keep)?;
        let split_stride = (d + 5) & !3;
        let mut d_split_ws = DeviceBuffer::<f32>::alloc(nh * 8 * split_stride)?;
        let mut d_ctx_split = DeviceBuffer::<f32>::alloc(nh * d)?;
        let mut d_ctx_single = DeviceBuffer::<f32>::alloc(nh * d)?;

        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = (total_seq - 1) as i32;
        sp.qsa_pin_blocks = pin_blocks as i32;
        sp.qsa_l1_token_end = l1_token_end as i32;
        sp.qsa_pasta_alpha = pasta_alpha;
        let d_sp = DeviceBuffer::from_slice(&[sp])?;

        check_rt(
            unsafe {
                qwen4_qsa_l1_pin_pasta_decode_test(
                    d_q_dec.as_ptr(),
                    row_table_ptr,
                    d_scores.as_ptr(),
                    d_ids.as_mut_ptr(),
                    d_split_ws.as_mut_ptr(),
                    d_ctx_split.as_mut_ptr(),
                    d_ctx_single.as_mut_ptr(),
                    std::ptr::null_mut(),
                    d_sp.as_ptr(),
                    Qwen4QsaPinPastaTestParams {
                        m: 1,
                        seq_pos_base: (total_seq - 1) as i32,
                        layer: 0,
                        nh: nh as i32,
                        nk: nk as i32,
                        d: d as i32,
                        ratio: ratio as i32,
                        keep: keep as i32,
                        stride: full_blocks as i32,
                        pin_blocks: 0,
                        pasta_token_end: 0,
                        pasta_alpha: 0.0,
                    },
                    stream.raw(),
                )
            },
            "qsa_l1_pin_pasta_decode_test",
        )?;
        stream.sync()?;

        let selected_ids = d_ids.to_vec()?;
        assert_eq!(selected_ids.len(), keep);
        assert!(
            selected_ids.iter().all(|&b| (b as usize) >= pin_blocks),
            "non-pinned top-k ids must be disjoint from pinned L1 [0..{pin_blocks})"
        );

        let cpu_dec = qsa_attention_l1_pin_pasta_cpu(&QsaPinPastaCpuInput {
            q_and_gate: &q_dec,
            k_rows: &k_ref_f32,
            v_rows: &v_ref_f32,
            block_scores: Some(&block_scores),
            m: 1,
            seq_pos_base: total_seq - 1,
            nh,
            nk,
            d,
            compress_ratio: ratio,
            keep_blocks: keep,
            score_stride: full_blocks,
            config: cfg,
        })?;
        let gpu_split = d_ctx_split.to_vec()?;
        let gpu_single = d_ctx_single.to_vec()?;
        let diff_split = gpu_split
            .iter()
            .zip(&cpu_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let diff_single = gpu_single
            .iter()
            .zip(&cpu_dec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_split < 1e-4, "decode split-KV L1-pin+PASTA diff={diff_split}");
        assert!(diff_single < 1e-4, "decode single-warp L1-pin+PASTA diff={diff_single}");

        let cpu_pin_only = qsa_attention_l1_pin_pasta_cpu(&QsaPinPastaCpuInput {
            q_and_gate: &q_dec,
            k_rows: &k_ref_f32,
            v_rows: &v_ref_f32,
            block_scores: Some(&block_scores),
            m: 1,
            seq_pos_base: total_seq - 1,
            nh,
            nk,
            d,
            compress_ratio: ratio,
            keep_blocks: keep,
            score_stride: full_blocks,
            config: L1PrefixPinConfig::with_alpha(l1_token_end, 0.0),
        })?;
        let cpu_no_pin = qsa_attention_l1_pin_pasta_cpu(&QsaPinPastaCpuInput {
            q_and_gate: &q_dec,
            k_rows: &k_ref_f32,
            v_rows: &v_ref_f32,
            block_scores: Some(&block_scores),
            m: 1,
            seq_pos_base: total_seq - 1,
            nh,
            nk,
            d,
            compress_ratio: ratio,
            keep_blocks: keep,
            score_stride: full_blocks,
            config: L1PrefixPinConfig::disabled(),
        })?;
        let pasta_delta = gpu_split
            .iter()
            .zip(&cpu_pin_only)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pin_delta = gpu_split
            .iter()
            .zip(&cpu_no_pin)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pasta_delta > 1e-2, "PASTA +0.5 must measurably boost L1 weights: delta={pasta_delta}");
        assert!(pin_delta > 0.1, "L1 pinning must rescue evicted L1 blocks: delta={pin_delta}");

        let m_sp = 4usize;
        let sp_base = total_seq - m_sp;
        let q_sp: Vec<f32> = (0..m_sp * nh * 2 * d)
            .map(|i| ((i as f32) * 0.023).sin() * 0.35)
            .collect();
        let mut sp_scores = vec![0.01f32; m_sp * full_blocks];
        for r in 0..m_sp {
            for b in 200..360 {
                sp_scores[r * full_blocks + b] = 5.0 + (b as f32) * 0.02 + (r as f32) * 0.001;
            }
        }
        let d_q_sp = DeviceBuffer::from_slice(&q_sp)?;
        let d_sp_scores = DeviceBuffer::from_slice(&sp_scores)?;
        let mut d_sp_ids = DeviceBuffer::<i32>::alloc(m_sp * keep)?;
        let mut d_ctx_sparse = DeviceBuffer::<f32>::alloc(m_sp * nh * d)?;
        check_rt(
            unsafe {
                qwen4_qsa_l1_pin_pasta_prefill_test(
                    d_q_sp.as_ptr(),
                    row_table_ptr,
                    d_sp_scores.as_ptr(),
                    d_sp_ids.as_mut_ptr(),
                    std::ptr::null_mut(),
                    d_ctx_sparse.as_mut_ptr(),
                    m_sp as i32,
                    sp_base as i32,
                    0,
                    nh as i32,
                    nk as i32,
                    d as i32,
                    ratio as i32,
                    keep as i32,
                    full_blocks as i32,
                    pin_blocks as i32,
                    l1_token_end as i32,
                    pasta_alpha,
                    stream.raw(),
                )
            },
            "qsa_l1_pin_pasta_prefill_sparse_tc",
        )?;
        stream.sync()?;
        let cpu_sparse = qsa_attention_l1_pin_pasta_cpu(&QsaPinPastaCpuInput {
            q_and_gate: &q_sp,
            k_rows: &k_ref_f32,
            v_rows: &v_ref_f32,
            block_scores: Some(&sp_scores),
            m: m_sp,
            seq_pos_base: sp_base,
            nh,
            nk,
            d,
            compress_ratio: ratio,
            keep_blocks: keep,
            score_stride: full_blocks,
            config: cfg,
        })?;
        let gpu_sparse = d_ctx_sparse.to_vec()?;
        let diff_sparse = gpu_sparse
            .iter()
            .zip(&cpu_sparse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_sparse < 1e-4, "prefill sparse TC L1-pin+PASTA diff={diff_sparse}");

        let m_fa = 16usize;
        let fa_base = 64usize;
        let fa_l1_end = 45usize;
        let q_fa: Vec<f32> = (0..m_fa * nh * 2 * d)
            .map(|i| ((i as f32) * 0.029).cos() * 0.35)
            .collect();
        let d_q_fa = DeviceBuffer::from_slice(&q_fa)?;
        let mut d_ctx_fa2 = DeviceBuffer::<f32>::alloc(m_fa * nh * d)?;
        let mut d_ctx_dense = DeviceBuffer::<f32>::alloc(m_fa * nh * d)?;
        check_rt(
            unsafe {
                qwen4_qsa_l1_pin_pasta_prefill_test(
                    d_q_fa.as_ptr(),
                    row_table_ptr,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    d_ctx_fa2.as_mut_ptr(),
                    std::ptr::null_mut(),
                    m_fa as i32,
                    fa_base as i32,
                    0,
                    nh as i32,
                    nk as i32,
                    d as i32,
                    ratio as i32,
                    keep as i32,
                    0,
                    0,
                    fa_l1_end as i32,
                    pasta_alpha,
                    stream.raw(),
                )
            },
            "qsa_l1_pin_pasta_prefill_fa2",
        )?;
        check_rt(
            unsafe {
                qwen4_qsa_l1_pin_pasta_decode_test(
                    d_q_fa.as_ptr(),
                    row_table_ptr,
                    d_scores.as_ptr(),
                    d_ids.as_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    d_ctx_dense.as_mut_ptr(),
                    d_sp.as_ptr(),
                    Qwen4QsaPinPastaTestParams {
                        m: m_fa as i32,
                        seq_pos_base: fa_base as i32,
                        layer: 0,
                        nh: nh as i32,
                        nk: nk as i32,
                        d: d as i32,
                        ratio: ratio as i32,
                        keep: keep as i32,
                        stride: 0,
                        pin_blocks: 0,
                        pasta_token_end: fa_l1_end as i32,
                        pasta_alpha,
                    },
                    stream.raw(),
                )
            },
            "qsa_l1_pin_pasta_dense_prefill",
        )?;
        stream.sync()?;
        let cpu_dense = qsa_attention_l1_pin_pasta_cpu(&QsaPinPastaCpuInput {
            q_and_gate: &q_fa,
            k_rows: &k_ref_f32,
            v_rows: &v_ref_f32,
            block_scores: None,
            m: m_fa,
            seq_pos_base: fa_base,
            nh,
            nk,
            d,
            compress_ratio: ratio,
            keep_blocks: keep,
            score_stride: 0,
            config: L1PrefixPinConfig::with_alpha(fa_l1_end, pasta_alpha),
        })?;
        let gpu_fa2 = d_ctx_fa2.to_vec()?;
        let gpu_dense = d_ctx_dense.to_vec()?;
        let diff_fa2 = gpu_fa2
            .iter()
            .zip(&cpu_dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let diff_dense = gpu_dense
            .iter()
            .zip(&cpu_dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_fa2 < 1e-4, "prefill FA2 PASTA +0.5 diff={diff_fa2}");
        assert!(diff_dense < 1e-4, "prefill dense_prefill_context PASTA +0.5 diff={diff_dense}");

        let mut arch7 = Arch7RuntimeState::default();
        arch7.l1_prefix_pin = cfg;
        assert!(
            arch7
                .build_qsa_opts(QsaOptsContext {
                    layer_idx: 3,
                    kv_idx: 0,
                    compress_ratio: ratio,
                    mode: QsaPassMode::Decode,
                    isolated: true,
                })
                .is_none(),
            "isolated Aux branch must never inherit main L1 pin / PASTA"
        );
        let main_opts = arch7
            .build_qsa_opts(QsaOptsContext {
                layer_idx: 3,
                kv_idx: 0,
                compress_ratio: ratio,
                mode: QsaPassMode::Decode,
                isolated: false,
            })
            .expect("main stream should build L1 pin + PASTA opts");
        assert_eq!(main_opts.pin_prefix_blocks, pin_blocks as i32);
        assert_eq!(main_opts.pasta_token_end, l1_token_end as i32);
        assert!((main_opts.pasta_alpha - pasta_alpha).abs() < 1e-6);

        println!(
            "[I2b-CUDA-PARITY] l1_end={} (pin_blocks={}>keep={}), seq={}, diff_split={:.2e}, diff_single={:.2e}, diff_sparse_tc={:.2e}, diff_fa2={:.2e}, diff_dense={:.2e}, pasta_delta={:.4}, pin_delta={:.4}",
            l1_token_end, pin_blocks, keep, total_seq,
            diff_split, diff_single, diff_sparse, diff_fa2, diff_dense, pasta_delta, pin_delta
        );
        Ok(())
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn gpu_arch7_r2_aux_isolated_branch_and_checkpoint_preserve_gdn_deltas() -> Result<()> {
        let stream = CudaStream::new_non_blocking()?;
        let max_blocks = 16usize;
        let ratio = 4usize;

        let initial_blocks: Vec<f32> = (0..max_blocks).map(|i| 0.5 + (i as f32) * 0.25).collect();
        let initial_tail = vec![1.25f32, 2.5, 0.0, 0.0];
        let gdn = GpuGdnDeltaSState {
            config: GdnDeltaSConfig {
                enabled: true,
                ..Default::default()
            },
            dasc_head_weights: vec![DeviceBuffer::from_slice(&[0.5f32, 0.5])?],
            qsa_block_drift: vec![DeviceBuffer::from_slice(&initial_blocks)?],
            qsa_drift_tail: vec![DeviceBuffer::from_slice(&initial_tail)?],
            qsa_snap_drift_tail: vec![DeviceBuffer::from_slice(&vec![0.0f32; ratio])?],
            token_drift_accum: DeviceBuffer::from_slice(&vec![0.0f32; 4])?,
            init_norms: DeviceBuffer::from_slice(&vec![0.0f32; 2])?,
            h_last_drift: crate::cuda_ffi::PinnedMappedBuffer::alloc(1)?,
        };
        let mut arch7 = Arch7RuntimeState::default();
        arch7.gdn_deltas = Some(gdn);

        // 1. In isolated Aux branch (isolated = true), build_qsa_opts must NEVER expose
        //    main's gdn_block_drift pointer or non-zero weight_cap.
        let aux_opts = arch7.build_qsa_opts(QsaOptsContext {
            layer_idx: 3,
            kv_idx: 0,
            compress_ratio: ratio,
            mode: QsaPassMode::Decode,
            isolated: true,
        });
        assert!(
            aux_opts.is_none() || aux_opts.unwrap().gdn_block_drift.is_null(),
            "isolated Aux branch must not read main GDN block drift"
        );
        // Main path (isolated = false) still sees live drift buffer.
        let main_opts = arch7
            .build_qsa_opts(QsaOptsContext {
                layer_idx: 3,
                kv_idx: 0,
                compress_ratio: ratio,
                mode: QsaPassMode::Decode,
                isolated: false,
            })
            .expect("main path should see active GDN DeltaS opts");
        assert!(!main_opts.gdn_block_drift.is_null());

        // 2. Non-isolated branch / checkpoint tail save + mutate + restore preserves qsa_drift_tail
        //    and leaves committed blocks [0..fork_blocks) bit-for-bit intact.
        let gdn_ref = arch7.gdn_deltas.as_ref().unwrap();
        let save_range = [crate::cuda_ffi::Qwen4RestoreRange {
            dst: gdn_ref.qsa_snap_drift_tail[0].as_ptr().cast_mut(),
            src: gdn_ref.qsa_drift_tail[0].as_ptr(),
            count: ratio,
        }];
        check_rt(
            unsafe {
                crate::cuda_ffi::qwen4_restore_ranges(
                    save_range.as_ptr(),
                    1,
                    std::ptr::null(),
                    stream.raw(),
                )
            },
            "save_drift_tail_snapshot",
        )?;
        // Simulate branch tokens mutating tail & writing only beyond committed fork_blocks (pos >= 16 => blk >= 4).
        let branch_accum = DeviceBuffer::from_slice(&[9.0f32, 9.0, 9.0, 9.0])?;
        check_rt(
            unsafe {
                crate::cuda_ffi::qwen4_gdn_pool_block_drift_f32(
                    branch_accum.as_ptr(),
                    gdn_ref.qsa_drift_tail[0].as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    gdn_ref.qsa_block_drift[0].as_ptr() as *mut f32,
                    std::ptr::null(),
                    16,
                    4,
                    ratio as i32,
                    1.0,
                    stream.raw(),
                )
            },
            "branch_pool_beyond_fork",
        )?;
        // Restore tail on branch exit.
        let restore_range = [crate::cuda_ffi::Qwen4RestoreRange {
            dst: gdn_ref.qsa_drift_tail[0].as_ptr().cast_mut(),
            src: gdn_ref.qsa_snap_drift_tail[0].as_ptr(),
            count: ratio,
        }];
        check_rt(
            unsafe {
                crate::cuda_ffi::qwen4_restore_ranges(
                    restore_range.as_ptr(),
                    1,
                    std::ptr::null(),
                    stream.raw(),
                )
            },
            "restore_drift_tail_snapshot",
        )?;
        stream.sync()?;
        assert_eq!(gdn_ref.qsa_drift_tail[0].to_vec()?, initial_tail);
        assert_eq!(
            &gdn_ref.qsa_block_drift[0].to_vec()?[..4],
            &initial_blocks[..4],
            "committed blocks before fork_pos must stay bit-for-bit intact"
        );
        Ok(())
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn gpu_arch7_r2_vision_and_short_prefill_seka_plus_m3_near_query() -> Result<()> {
        use crate::cuda_ffi::*;

        let stream = CudaStream::new_non_blocking()?;
        let h_kv = 2usize;
        let d = 16usize;
        let num_slots = 4usize;

        // 1. Verify explicit Prefill vs Decode mode controls SEKA and Memory Inception near_query
        //    (preventing 1-token vision tail mismatch and M=3 MTP drift).
        let mut seka_layers = BTreeMap::new();
        seka_layers.insert(
            3,
            SekaLayerSpec {
                layer_idx: 3,
                num_kv_heads: h_kv,
                head_dim: d,
                rank_pos: 1,
                rank_neg: 0,
                u_pos: vec![0.25f32; h_kv * d],
                u_neg: Vec::new(),
                gain_pos: vec![0.5f32; h_kv],
                gain_neg: vec![0.0f32; h_kv],
            },
        );
        let seka_bundle = SekaBundle {
            num_kv_heads: h_kv,
            head_dim: d,
            prefix_tokens: 2,
            dtype_code: WeightCodec::Fp32,
            base_model_blake3: [0u8; 32],
            layers: seka_layers,
        };
        let mut mem_layers = BTreeMap::new();
        mem_layers.insert(
            3,
            MemoryInceptionLayer {
                layer_idx: 3,
                num_kv_heads: h_kv,
                num_slots,
                head_dim: d,
                attn_scale: 1.0,
                k_pre_rope: (0..h_kv * num_slots * d)
                    .map(|i| ((i as f32) * 0.17).sin())
                    .collect(),
                v_slots: vec![0.1f32; h_kv * num_slots * d],
            },
        );
        let mem_bank = MemoryInceptionBank {
            num_kv_heads: h_kv,
            head_dim: d,
            num_slots,
            anchor_mode: MemoryAnchorMode::NearQuery,
            dtype_code: WeightCodec::Fp32,
            base_model_blake3: [0u8; 32],
            layers: mem_layers,
        };
        let mut arch7 = Arch7RuntimeState::default();
        arch7.seka = Some(GpuSekaState::from_bundle(&seka_bundle, h_kv, d)?);
        arch7.mem_inception = Some(GpuMemInceptionState::from_bank(
            &mem_bank,
            &MemInceptionGpuUploadConfig {
                qsa_kv_heads: h_kv,
                qsa_head_dim: d,
                rotary_dim: 8,
                rope_theta: 1e7,
                mrope_sec_h: 11,
                mrope_sec_w: 10,
            },
            &stream,
        )?);

        let prefill_opts = arch7
            .build_qsa_opts(QsaOptsContext {
                layer_idx: 3,
                kv_idx: 0,
                compress_ratio: 4,
                mode: QsaPassMode::Prefill,
                isolated: false,
            })
            .unwrap();
        assert_eq!(prefill_opts.seka_prefix_tokens, 2);
        assert_eq!(
            prefill_opts.mem_near_query, 0,
            "Prefill (including 1-token vision tail) must force mem_near_query=0"
        );

        let decode_opts = arch7
            .build_qsa_opts(QsaOptsContext {
                layer_idx: 3,
                kv_idx: 0,
                compress_ratio: 4,
                mode: QsaPassMode::Decode,
                isolated: false,
            })
            .unwrap();
        assert_eq!(
            decode_opts.seka_prefix_tokens, 0,
            "Decode must keep SEKA disabled for 0ms decode overhead"
        );
        assert_eq!(
            decode_opts.mem_near_query, 1,
            "Decode (M=1..=3) must enable mem_near_query=1 for NearQuery bank"
        );

        // 2. Verify production qwen4_seka_edit_kv_rows_step_f16 edits pos < prefix_tokens (0, 1)
        //    and leaves pos >= prefix_tokens (2) completely untouched in FP16 KV rows.
        let row_elems = 2 * h_kv * d; // K + V for 1 layer
        let kv_init: Vec<u16> = (0..3 * row_elems)
            .map(|i| f32_to_f16(0.5 + ((i % d) as f32) * 0.05))
            .collect();
        let d_kv_pool = DeviceBuffer::from_slice(&kv_init)?;
        let base_ptr = d_kv_pool.as_ptr() as u64;
        let row_ptrs = vec![
            base_ptr,
            base_ptr + (row_elems * 2) as u64,
            base_ptr + (2 * row_elems * 2) as u64,
        ];
        let d_rows = DeviceBuffer::from_slice(&row_ptrs)?;
        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = 0;
        sp.m_tokens = 3;
        sp.pos_t = [100, 101, 102, 0];
        let d_sp = DeviceBuffer::from_slice(&[sp])?;
        for step_ti in 0..3i32 {
            check_rt(
                unsafe {
                    qwen4_seka_edit_kv_rows_step_f16(
                        d_rows.as_ptr(),
                        prefill_opts.seka_u_pos,
                        prefill_opts.seka_u_neg,
                        prefill_opts.seka_gain_pos,
                        prefill_opts.seka_gain_neg,
                        d_sp.as_ptr(),
                        step_ti,
                        Qwen4SekaEditParams {
                            layer: 0,
                            seq_pos_base: 0,
                            m_tokens: 1,
                            prefix_tokens: 2,
                            n_kv_heads: h_kv as i32,
                            head_dim: d as i32,
                            rank_pos: 1,
                            rank_neg: 0,
                        },
                        stream.raw(),
                    )
                },
                "seka_edit_kv_rows_step_f16",
            )?;
        }
        stream.sync()?;
        let kv_after = d_kv_pool.to_vec()?;
        assert_ne!(
            &kv_after[..h_kv * d],
            &kv_init[..h_kv * d],
            "row 0 (< prefix_tokens=2) K must be edited by SEKA"
        );
        assert_ne!(
            &kv_after[row_elems..row_elems + h_kv * d],
            &kv_init[row_elems..row_elems + h_kv * d],
            "row 1 (< prefix_tokens=2) K must be edited by SEKA"
        );
        assert_eq!(
            &kv_after[2 * row_elems..3 * row_elems],
            &kv_init[2 * row_elems..3 * row_elems],
            "row 2 (>= prefix_tokens=2) must remain untouched"
        );

        // 3. Verify M=3 MTP decode near_query rotates each step_ti in 0..3 using sp->pos_t[step_ti].
        let mem_layer = &arch7.mem_inception.as_ref().unwrap().layers[&3];
        let mut d_rot = DeviceBuffer::<f32>::alloc(h_kv * num_slots * d)?;
        for step_ti in 0..3i32 {
            check_rt(
                unsafe {
                    qwen4_mem_inception_rotate_k_f32(
                        mem_layer.k_pre_rope.as_ptr(),
                        d_rot.as_mut_ptr(),
                        d_sp.as_ptr(),
                        Qwen4MemInceptionRopeParams {
                            n_kv_heads: h_kv as i32,
                            num_slots: num_slots as i32,
                            head_dim: d as i32,
                            rotary_dim: 8,
                            sec_h: 11,
                            sec_w: 10,
                            near_query: 1,
                            fixed_anchor: 0,
                            step_ti,
                            theta: 1e7,
                        },
                        stream.raw(),
                    )
                },
                "m3_mem_inception_rotate_k",
            )?;
            stream.sync()?;
            let gpu_rot = d_rot.to_vec()?;
            let cpu_rot = rotate_memory_inception_keys_cpu(
                &mem_bank.layers[&3].k_pre_rope,
                &MemRopeCpuParams {
                    num_kv_heads: h_kv,
                    num_slots,
                    head_dim: d,
                    rotary_dim: 8,
                    theta: 1e7,
                    mode: MemoryAnchorMode::NearQuery,
                    anchor: sp.pos_t[step_ti as usize],
                    is_single_decode: true,
                },
            );
            let diff = gpu_rot
                .iter()
                .zip(&cpu_rot)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-5,
                "M=3 decode step_ti={step_ti} near_query RoPE mismatch: diff={diff}"
            );
        }
        Ok(())
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn gpu_arch7_r3_cvec_v2_rejects_over_64_channels() {
        let nc = MAX_CVEC_V2_GPU_CHANNELS + 1;
        let d = 16usize;
        let axis_names: Vec<String> = (0..nc).map(|i| format!("axis_{i}")).collect();
        let vectors = vec![1.0f32; nc * d];
        let bundle = W4CvV2Bundle {
            header: W4CvV2Header {
                magic: W4CV_MAGIC,
                format_version: W4CV_V2_CONTAINER_VERSION,
                arch_id: ARCH_ID_QWEN4_35B_A3B,
                flags: 0,
                layer_start: 12,
                layer_end_inclusive: 12,
                num_layers: 1,
                num_channels: nc as u32,
                hidden_size: d as u32,
                dtype: WeightCodec::Fp32 as u16,
                _pad0: 0,
                default_total_l1_cap: DEFAULT_TOTAL_L1_CAP,
                base_model_blake3: [0u8; 32],
                names_offset: 128,
                names_bytes: 0,
                data_offset: PAGE_ALIGN,
                data_bytes: (vectors.len() * 4) as u64,
                total_file_bytes: PAGE_ALIGN + (vectors.len() * 4) as u64,
                cvec_schema_version: W4CV_V2_SCHEMA_VERSION,
                steering_mode: STEERING_MODE_ANGULAR_GCAD,
                meta_bytes: 0,
                max_angle_rad: DEFAULT_GCAD_MAX_ANGLE_RAD,
            },
            axis_names,
            axis_configs: BTreeMap::new(),
            vectors,
        };
        let err = GpuCvecV2State::from_bundle(&bundle, d)
            .err()
            .expect("num_channels == 65 must be rejected");
        assert!(
            err.to_string().contains("out of GPU kernel range"),
            "unexpected error: {err}"
        );
    }
}
