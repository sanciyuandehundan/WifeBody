//! Full 41-layer (40 trunk + `blk.40` MTP) Qwen4 GPU end-to-end model loader & runner.
//!
//! Features:
//!   - Loads `.w4m` v2 (auto-dispatches `HuffQ3`/`HuffQ4`/`HuffQ5MagSign`)
//!   - Loads companion or inline `.w4ple` into `PleStagingRing` (4-slot Pinned Ring + Copy Stream)
//!   - Loads `masks/*.mask.json` -> GPU `task_bitmasks` table
//!   - Loads `.w4lora` files into fixed `ActiveLoraSlots[4]` (FP16 weights, FP32 accumulate)
//!   - Loads single 16-dim `.w4cv` file (L12..=L28)
//!   - Loads optional 27-layer ViT weights directly from `.w4m` Section B
//!   - Captures & replays **Unified CUDA Graphs** for `M = 1, 2, 3` using fixed-address
//!     256B `Qwen4StepParams` - switching `task_bitmask`, `ActiveLoraSlots[4]`, or
//!     `cvec_scales` requires **0 Graph recaptures**!
//!   - Full `blk.40` MTP speculative draft + `M = 2/3` parallel verification +
//!     **Pending-Replay lossless rollback** (GDN `S`/conv + PLE 9-step conv + QSA tail/KV).

#[cfg(not(cpu_only))]
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;

use crate::codec::{
    decode_q6_k_blocks, decode_q8_0_blocks, f16_to_f32, f32_to_f16,
};
use crate::vision::{Qwen4VitConfig, Qwen4VitWeightsF32, VitBlockWeightsF32};
use crate::w4m::{
    TensorDesc, W4CvHeader, W4LoraHeader, W4LoraTargetDesc, W4mFile, WeightCodec,
    DEFAULT_PLE_HEADS,
};
#[cfg(not(cpu_only))]
use crate::w4m::ActiveUnionPlan;

#[derive(Clone, Debug)]
pub struct Qwen4RuntimeConfig {
    pub num_layers: usize,
    pub has_mtp: bool,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub moe_intermediate: usize,
    pub vocab_size: usize,
    pub hc_count: usize,
    pub hc_lr: usize,
    pub gdn_nk: usize,
    pub gdn_nv: usize,
    pub gdn_d: usize,
    pub qsa_heads: usize,
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub qsa_idx_heads: usize,
    pub qsa_idx_dim: usize,
    pub qsa_compress_ratio: usize,
    pub qsa_budget: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub mrope_sec_h: usize,
    pub mrope_sec_w: usize,
    pub ple_layer_idx: usize,
    pub ple_dilation: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub cvec_start_layer: usize,
    pub cvec_end_inclusive: usize,
    pub max_seq_len: usize,
    pub eps: f32,
    pub layer_is_qsa: Vec<bool>,
}

impl Qwen4RuntimeConfig {
    pub fn from_w4m(w4m: &W4mFile, max_seq_len: usize) -> Self {
        let tc = w4m.config_json.get("text_config").unwrap_or(&w4m.config_json);
        let num_layers = w4m.header.num_layers as usize;
        let has_mtp = w4m.header.num_total_moe_layers as usize > num_layers;
        let hidden_size = w4m.header.hidden_size as usize;
        let moe_intermediate = w4m.header.moe_intermediate as usize;
        let vocab_size = w4m.header.vocab_size as usize;
        let hc_count = tc.get("hc_count").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
        let qsa_heads = tc
            .get("num_attention_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(if hidden_size >= 2048 { 16 } else { 4 }) as usize;
        let qsa_kv_heads = tc
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as usize;
        let qsa_head_dim = tc
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden_size / qsa_heads.max(1)).max(8) as u64) as usize;
        let gdn_nk = tc
            .get("linear_num_key_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(if hidden_size >= 2048 { 16 } else { 2 }) as usize;
        let gdn_nv = tc
            .get("linear_num_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(if hidden_size >= 2048 { 32 } else { 4 }) as usize;
        let gdn_d = tc
            .get("linear_key_head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden_size / gdn_nv.max(1)).max(8) as u64) as usize;
        let qsa_idx_heads = tc
            .get("indexer_n_heads").or_else(||tc.get("index_n_heads"))
            .and_then(|v| v.as_u64())
            .unwrap_or(if hidden_size >= 2048 { 4 } else { 2 }) as usize;
        let qsa_idx_dim = tc
            .get("indexer_head_dim").or_else(||tc.get("index_head_dim"))
            .and_then(|v| v.as_u64())
            .unwrap_or(qsa_head_dim as u64) as usize;
        let qsa_compress_ratio = tc
            .get("indexer_compress_ratio").or_else(||tc.get("index_compress_ratio"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let qsa_budget = tc
            .get("indexer_budget").or_else(||tc.get("index_topk"))
            .and_then(|v| v.as_u64())
            .unwrap_or(2048) as usize;
        let hc_lr = tc
            .get("hc_lowrank").or_else(||tc.get("hc_low_rank"))
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden_size / 8).max(4) as u64) as usize;
        let ple_layer_idx = tc
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_u64())
            .map(|x| x.saturating_sub(1) as usize)
            .unwrap_or(1);
        let ple_n_heads = tc
            .get("heads_per_ngram")
            .and_then(|v| v.as_u64())
            .map(|h| tc.get("ngram_size").and_then(|n| n.as_u64()).unwrap_or(3).saturating_sub(1).saturating_mul(h))
            .unwrap_or(DEFAULT_PLE_HEADS as u64) as usize;
        let ple_head_dim = tc.get("ple_embed_dim").and_then(|v|v.as_u64()).unwrap_or(2048) as usize / ple_n_heads.max(1);
        let rotary_dim = qsa_head_dim.min(64);
        let rope_theta = tc
            .pointer("/rope_parameters/rope_theta").or_else(||tc.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e7) as f32;
        let eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;

        let layer_is_qsa: Vec<bool> = if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_array()) {
            arr.iter()
                .take(num_layers)
                .map(|s| s.as_str() == Some("full_attention"))
                .collect()
        } else {
            (0..num_layers).map(|l| (l + 1) % 4 == 0).collect()
        };

        Self {
            num_layers,
            has_mtp,
            num_experts: w4m.header.num_experts as usize,
            top_k: w4m.header.top_k as usize,
            hidden_size,
            moe_intermediate,
            vocab_size,
            hc_count,
            hc_lr,
            gdn_nk,
            gdn_nv,
            gdn_d,
            qsa_heads,
            qsa_kv_heads,
            qsa_head_dim,
            qsa_idx_heads,
            qsa_idx_dim,
            qsa_compress_ratio,
            qsa_budget,
            rotary_dim,
            rope_theta,
            mrope_sec_h: 11,
            mrope_sec_w: 10,
            ple_layer_idx,
            ple_dilation: 3,
            ple_n_heads,
            ple_head_dim,
            cvec_start_layer: 12,
            cvec_end_inclusive: 28,
            max_seq_len,
            eps,
            layer_is_qsa,
        }
    }
}

/// Decode any `.w4m` dense tensor into FP32 host Vec.
pub fn decode_tensor_f32(w4m: &W4mFile, name: &str) -> Result<Vec<f32>> {
    let desc = w4m
        .tensor_desc(name)
        .with_context(|| format!("missing tensor in .w4m: {name}"))?;
    decode_desc_f32(w4m, desc)
}

pub fn decode_desc_f32(w4m: &W4mFile, desc: &TensorDesc) -> Result<Vec<f32>> {
    let numel = desc.dims().iter().try_fold(1usize, |n, &d| n.checked_mul(d as usize))
        .context("dense tensor dimension overflow")?;
    let mut result = vec![0.0; numel];
    decode_dense_into(w4m.tensor_bytes(desc)?, WeightCodec::from_u16(desc.codec)?, &mut result)?;
    Ok(result)
}

// The token embedding is already backed by pinned memory. Decode directly
// into its final rows, splitting only at whole quantization blocks.
fn decode_dense_into(raw: &[u8], codec: WeightCodec, dst: &mut [f32]) -> Result<()> {
    let (width, bytes) = codec.dense_block().context("expected dense weight codec")?;
    anyhow::ensure!(dst.len() % width == 0
        && (dst.len() / width).checked_mul(bytes) == Some(raw.len()),
        "dense tensor size mismatch for {codec:?}");
    let decode = |x: &[u8], y: &mut [f32]| match codec {
        WeightCodec::Fp32 => {
            for (value, src) in y.iter_mut().zip(x.chunks_exact(4)) {
                *value = f32::from_le_bytes(src.try_into().unwrap());
            }
        }
        WeightCodec::Fp16 => {
            for (value, src) in y.iter_mut().zip(x.chunks_exact(2)) {
                *value = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            }
        }
        WeightCodec::Bf16 => {
            for (value, src) in y.iter_mut().zip(x.chunks_exact(2)) {
                *value = f32::from_bits((u16::from_le_bytes([src[0], src[1]]) as u32) << 16);
            }
        }
        WeightCodec::Q6K => decode_q6_k_blocks(x, y),
        WeightCodec::Q8_0 => decode_q8_0_blocks(x, y),
        _ => unreachable!(),
    };
    // Small layer tensors run on the caller. Large embedding tables are
    // bandwidth bound and have no reduction across blocks.
    const GRAIN: usize = 4 * 1024 * 1024;
    if dst.len() < 2 * GRAIN {
        decode(raw, dst);
    } else {
        let threads = std::thread::available_parallelism().map_or(1, usize::from)
            .min(dst.len() / GRAIN);
        let blocks = (dst.len() / width).div_ceil(threads);
        std::thread::scope(|scope| {
            for (x, y) in raw.chunks(blocks * bytes).zip(dst.chunks_mut(blocks * width)) {
                scope.spawn(move || decode(x, y));
            }
        });
    }
    Ok(())
}

/// A changed computation needs its own writable rows. A compatible prefix
/// survives only when the existing mapping can also hold this request.
#[derive(Debug, PartialEq)]
struct PromptPlan {
    budget: usize,
    replay_rows: Option<usize>,
}

impl PromptPlan {
    fn new(occupied: usize, requested: usize, max: usize, active: usize, current: usize, reuse: bool) -> Result<Self> {
        let budget = crate::generation_budget(requested, occupied, max);
        anyhow::ensure!(budget > 0, "no generation context remains");
        let required = occupied + budget;
        Ok(Self {
            budget,
            replay_rows: (!reuse || required > current).then_some(required.saturating_sub(active)),
        })
    }
}

#[cfg(test)]
mod inference_regression {
    use super::*;

    #[test]
    #[cfg(not(cpu_only))]
    fn language_mirror_rollback_is_byte_exact_across_mixed_slab_widths() {
        let current = vec![vec![Some(4), Some(0), None], vec![Some(11), Some(8), None]];
        let widths = vec![vec![4, 4, 0], vec![3, 3, 0]];
        let next_widths = vec![vec![4, 0, 2], vec![3, 0, 3]];
        let mut next = vec![vec![Some(3), None, Some(10)], vec![Some(7), None, Some(0)]];
        let original: Vec<u8> = (1..=14).collect();
        let mut storage = original.clone();
        let (journal, incoming) = MirrorJournal::compact(
            &current, &widths, &mut next, &next_widths, &mut storage, 12,
        ).unwrap();
        assert_eq!(journal.bytes.len(), 7);
        assert_eq!(next, vec![vec![Some(0), None, Some(10)], vec![Some(4), None, Some(7)]]);
        assert_eq!(incoming, vec![vec![None, None, Some(10)], vec![None, None, Some(7)]]);
        assert_eq!(&storage[..7], &[5, 6, 7, 8, 12, 13, 14]);
        storage[7..12].fill(0xff);
        journal.restore(&mut storage);
        assert_eq!(storage, original);
        let mut bad = widths.clone();
        bad[0][1] = 6;
        assert!(MirrorJournal::compact(&current, &bad, &mut next, &next_widths, &mut storage, 12).is_err());
        assert_eq!(storage, original);
    }

    #[test]
    #[cfg(not(cpu_only))]
    fn resident_slot_reuse_keeps_tiers_and_cold_rows_distinct() {
        let mut layout = TieredExpertLayout {
            offsets: vec![vec![Some(0), Some(2), Some(4), Some(6), Some(8), None]],
            aligned_lens: vec![vec![2, 2, 2, 2, 3, 0]],
            mirror_offsets: Vec::new(), mirror_aligned_lens: Vec::new(),
            game_hot_bytes: 4, daily_hot_bytes: 11, total_expert_bytes: 0, vram_reserved_bytes: 11,
            daily_hot_per_layer: 5, game_hot_per_layer: 2, total_union_experts: 5,
            game_nested_active: true,
        };
        let old = vec![vec![Some(2), Some(4), Some(0), Some(6), Some(8), None]];
        let upload = layout.retain_resident(&old, 8).unwrap();
        assert_eq!(layout.offsets[0], [Some(2), Some(0), Some(4), Some(6), Some(8), None]);
        assert_eq!(upload[0], [None, Some(0), Some(4), None, Some(8), None]);
    }

    #[test]
    fn os_residency_limit_only_reclaims_planned_mappings() {
        assert_eq!(residency_limit(80, 0, None), 80);
        assert_eq!(residency_limit(80, 0, Some((100, 70))), 30);
        assert_eq!(residency_limit(80, 15, Some((100, 70))), 45);
        assert_eq!(residency_limit(80, 15, Some((100, 110))), 5);
        assert_eq!(residency_limit(2, 8, Some((100, 1))), 10);
    }

    #[test]
    fn dense_destinations_match_float_bits_and_quantized_block_boundaries() {
        for codec in [WeightCodec::Fp16, WeightCodec::Bf16, WeightCodec::Fp32,
                      WeightCodec::Q8_0, WeightCodec::Q6K] {
            let (width, bytes) = codec.dense_block().unwrap();
            let raw: Vec<u8> = (0..17 * bytes).map(|i| (i * 13 + i / 5) as u8).collect();
            let mut output = vec![0.; width * 17];
            let n = output.len();
            decode_dense_into(&raw, codec, &mut output).unwrap();
            let expected: Vec<f32> = match codec {
                WeightCodec::Fp16 => raw.chunks_exact(2).map(|v| f16_to_f32(u16::from_le_bytes([v[0],v[1]]))).collect(),
                WeightCodec::Bf16 => raw.chunks_exact(2).map(|v| f32::from_le_bytes([0,0,v[0],v[1]])).collect(),
                WeightCodec::Fp32 => raw.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect(),
                WeightCodec::Q8_0 => crate::codec::dequantize_q8_0(&raw, n).unwrap(),
                WeightCodec::Q6K => crate::codec::dequantize_q6_k(&raw, n).unwrap(),
                _ => unreachable!(),
            };
            assert!(output.iter().zip(expected).all(|(a,b)| a.to_bits() == b.to_bits()));
            assert!(decode_dense_into(&raw[1..], codec, &mut output).is_err());
            assert!(decode_dense_into(&raw, codec, &mut output[..n-1]).is_err());
        }
    }

    #[test]
    fn switched_capacity_is_planned_against_the_new_prompt() {
        let plan = |len, reuse| PromptPlan::new(len, 8192, 131072, 32768, 40000, reuse);
        let changed = plan(35000, false).unwrap();
        assert_eq!(changed.budget, 8192);
        assert_eq!(changed.replay_rows, Some(10424));
        assert_eq!(plan(35000, true).unwrap(), changed);
        assert_eq!(plan(30000, true).unwrap().replay_rows, None);
        assert_eq!(plan(30000, false).unwrap().replay_rows, Some(5424));
        assert_eq!(plan(20000, false).unwrap().replay_rows, Some(0));
        assert_eq!(plan(131071, false).unwrap().budget, 1);
        assert!(plan(131072, true).is_err());
        assert!(plan(usize::MAX, false).is_err());
    }

    #[test]
    fn rejects_consistent_but_wrong_emotion_tensors() {
        let names = serde_json::to_vec(&W4CV_ORDER).unwrap();
        let mut bytes = vec![0; 512 + 17 * 16 * 2];
        bytes[..4].copy_from_slice(&crate::w4m::W4CV_MAGIC);
        for (offset, value) in [(4, 2u32), (8, 1), (16, 12), (20, 28), (24, 17),
            (28, 16), (32, 1), (36, WeightCodec::Fp16 as u32), (76, 128),
            (84, names.len() as u32), (92, 512), (100, 544), (108, bytes.len() as u32)] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[128..128 + names.len()].copy_from_slice(&names);
        let model = Some((1, [0; 32]));
        assert_eq!(validate_w4cv(&bytes, model).unwrap().1.len(), 272);
        let mut bad = bytes.clone();
        bad[512..514].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(validate_w4cv(&bad, model).is_err());
        assert!(validate_w4cv(&bytes, Some((2, [0; 32]))).is_err());
        assert!(validate_w4cv(&bytes, Some((1, [1; 32]))).is_err());
        for (offset, value) in [(16, 11), (20, 29), (24, 16), (36, WeightCodec::Fp32 as u8)] {
            let mut bad = bytes.clone();
            bad[offset] = value;
            assert!(validate_w4cv(&bad, model).is_err());
        }
        for n in [15u32, 17] {
            let size = n * 17 * 2;
            let mut bad = bytes.clone();
            bad.resize(512 + size as usize, 0);
            for (offset, value) in [(28, n), (100, size), (108, size + 512)] {
                bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
            assert!(validate_w4cv(&bad, model).is_err());
        }
        for invalid in ["love", "HAPPY", " happy", "other"] {
            let mut bad = W4CV_ORDER;
            bad[2] = invalid;
            let json = serde_json::to_vec(&bad).unwrap();
            bytes[84..92].copy_from_slice(&(json.len() as u64).to_le_bytes());
            bytes[128..128 + json.len()].copy_from_slice(&json);
            assert!(validate_w4cv(&bytes, model).is_err());
        }
    }

    #[test]
    fn w4cv_permutation_preserves_every_layer_channel_and_fp16_bit() {
        let mut layout = W4CV_ORDER;
        layout.rotate_left(1);
        layout.swap(3, 13);
        let json = serde_json::to_vec(&layout).unwrap();
        let mut bytes = vec![0; 512];
        let header = W4CvHeader {
            magic: crate::w4m::W4CV_MAGIC, format_version: 2, arch_id: 1, flags: 0,
            layer_start: 12, layer_end_inclusive: 28, num_layers: 17, num_emotions: 16,
            hidden_size: 3, dtype: WeightCodec::Fp16 as u16, _pad0: 0, default_total_l1_cap: 7.5,
            base_model_blake3: [7; 32], names_offset: 128, names_bytes: json.len() as u64,
            data_offset: 512, data_bytes: 1632, total_file_bytes: 2144, _reserved: [0; 12],
        };
        bytes[..128].copy_from_slice(&header.to_le_bytes());
        bytes[128..128 + json.len()].copy_from_slice(&json);
        for layer in 0..17u16 {
            for key in layout {
                let dim = W4CV_ORDER.iter().position(|&k| k == key).unwrap() as u16;
                for lane in 0..3 {
                    bytes.extend_from_slice(&(0x8000 + (layer * 16 + dim) * 3 + lane).to_le_bytes());
                }
            }
        }
        let (h, tensor) = validate_w4cv(&bytes, Some((3, [7; 32]))).unwrap();
        assert_eq!(h, header);
        assert_eq!(tensor, (0x8000..0x8000 + 816).collect::<Vec<u16>>());
    }

    fn synthetic_logits(shift: usize) -> [Vec<f32>; 3] {
        std::array::from_fn(|row| {
            let offset = [6, shift, 15][row];
            let mut logits = vec![f32::NEG_INFINITY; 67];
            for i in 0..25 { logits[offset + i] = -0.05 * (i / 3) as f32; }
            logits[66] = f32::NAN;
            logits
        })
    }

    #[test]
    fn synthetic_reference_exercises_all_decisions_and_three_draws() {
        use crate::sampler::*;
        let cfg = SamplingConfig { top_k: 20, ..Default::default() };
        let mut outcomes = [false; 3];
        for shift in [0, 6, 32] {
            let rows = synthetic_logits(shift);
            let [q, p, bonus] = rows.map(|l| distribution_from_logits(&l, &cfg, &[], None).unwrap());
            for seed in 0..64 {
                let mut reference = SamplerRng::new(seed);
                let draft = sample_from_probs(&q, &mut reference).unwrap();
                let (accept, residual) = speculative_accept_or_resample(draft, &p, &q, &mut reference).unwrap();
                if accept {
                    outcomes[0] = true;
                    sample_from_probs(&bonus, &mut reference).unwrap();
                } else {
                    outcomes[if p.iter().any(|x| x.0 == draft) { 2 } else { 1 }] = true;
                    assert!(p.iter().any(|x| x.0 == residual));
                }
                let mut draws = SamplerRng::new(seed);
                for _ in 0..3 { draws.next_f32(); }
                assert_eq!(draws.next_u64(), reference.next_u64());
            }
        }
        assert_eq!(outcomes, [true; 3]);
    }

    #[cfg(not(cpu_only))]
    #[test]
    #[ignore = "requires explicit GPU verification"]
    fn device_mtp_synthetic_matches_sparse_reference_and_conditional_restore() -> Result<()> {
        use crate::cuda_ffi::*;
        use crate::sampler::*;
        let _guard = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let stream = CudaStream::new_non_blocking()?;
        let cfg = SamplingConfig { top_k: 20, ..Default::default() };
        let mut scratch = DeviceBuffer::<u32>::alloc(3 * SAMPLE_WORDS)?;
        let mut ids = DeviceBuffer::<i32>::alloc(3)?;
        let mut outcomes = [false; 3];
        for shift in [0, 6, 32] {
            let rows = synthetic_logits(shift);
            let dev = rows.iter().map(|l| DeviceBuffer::from_slice(l)).collect::<Result<Vec<_>>>()?;
            let probs = rows.iter().map(|l| distribution_from_logits(l, &cfg, &[], None))
                .collect::<Result<Vec<_>>>()?;
            for seed in 0..64 {
                let mut rng = SamplerRng::new(seed);
                let mut reference = rng.clone();
                let draft = sample_from_probs(&probs[0], &mut reference)?;
                let (accept, residual) = speculative_accept_or_resample(draft, &probs[1], &probs[0], &mut reference)?;
                let next = if accept { sample_from_probs(&probs[2], &mut reference)? } else { residual };
                let draft_u = rng.next_f32();
                let accept_u = rng.next_f32();
                let sample_u = rng.next_f32();
                assert_eq!(rng.next_u64(), reference.next_u64());
                let src = DeviceBuffer::from_slice(&[1.0f32; 17])?;
                let mut dst = DeviceBuffer::from_slice(&[2.0f32; 17])?;
                for (i, logits) in dev.iter().enumerate() {
                    check_rt(unsafe {
                        qwen4_sample_token_f32(
                            logits.as_ptr(), logits.len() as i32, std::ptr::null(), std::ptr::null(),
                            0.0, 1.0, std::ptr::null(), std::ptr::null(), 0,
                            cfg.temperature, cfg.top_k as i32, cfg.top_p,
                            if i == 0 { draft_u } else { sample_u },
                            ids.as_mut_ptr().add(i.saturating_sub(1)),
                            scratch.as_mut_ptr().add(i * SAMPLE_WORDS), stream.raw(),
                        )
                    }, "synthetic sample")?;
                    if i == 0 {
                        stream.sync()?;
                        assert_eq!(ids.read_prefix(1)?[0] as u32, draft);
                    }
                }
                let range = Qwen4RestoreRange { dst: dst.as_mut_ptr(), src: src.as_ptr(), count: src.len() };
                check_rt(unsafe {
                    qwen4_mtp_decide(scratch.as_mut_ptr(), draft as i32, accept_u, sample_u,
                        ids.as_mut_ptr(), stream.raw())
                }, "synthetic decision")?;
                check_rt(unsafe {
                    qwen4_restore_ranges(&range, 1, ids.as_ptr(), stream.raw())
                }, "synthetic rollback")?;
                stream.sync()?;
                let result = ids.to_vec()?;
                assert_eq!(result[0] as u32, next);
                assert_eq!(result[1], if accept { 2 } else { 1 });
                let reason = if accept { 0 } else if probs[1].iter().any(|p| p.0 == draft) { 2 } else { 1 };
                assert_eq!(result[2], reason);
                outcomes[reason as usize] = true;
                assert_eq!(dst.to_vec()?, vec![if accept { 2.0 } else { 1.0 }; 17]);
            }
        }
        assert_eq!(outcomes, [true; 3]);
        Ok(())
    }

    #[cfg(not(cpu_only))]
    #[test]
    fn pending_cursor_requires_the_accepted_pair() {
        let c = Cursor {seq: 17, rope: 12, last_m: 2, last_two: [8, 9], logits: true,
            mtp: 15, valid: true, pending: Some((0, 9, 15, 11))};
        assert!(c.draft_aligned());
        assert!(!Cursor {pending: None, ..c}.draft_aligned());
        assert!(!Cursor {mtp: 14, ..c}.draft_aligned());
        assert!(Cursor {mtp: 16, pending: None, ..c}.draft_aligned());
        let before = Cursor { seq: 15, rope: 10, last_two: [6, 7], pending: None, ..c };
        assert_eq!(before.after_verify([8, 9], true), c);
        let rejected = before.after_verify([8, 9], false);
        assert_eq!(rejected, Cursor { seq: 16, rope: 11, last_m: 1, last_two: [7, 8], ..before });
        assert!(rejected.draft_aligned());
    }

    #[test]
    fn aux_prefix_table_enforces_exact_computation_identity_and_lru_budget() {
        let mut table = AuxPrefixTable::new(3, 100);
        let mk_key = |task: &str, lora: [f32; 4], tokens: Vec<u32>| AuxPrefixKey {
            base_digest: [7u8; 32],
            asset_epoch: 1,
            game: false,
            task: task.to_owned(),
            lora_bits: lora.map(f32::to_bits),
            steer_enabled: false,
            cvec_bits: [0u32; 16],
            tokens,
        };
        let mk_lookup = |task: &'static str, lora: [f32; 4]| AuxPrefixLookup {
            base_digest: [7u8; 32],
            asset_epoch: 1,
            game: false,
            task,
            lora_bits: lora.map(f32::to_bits),
            steer_enabled: false,
            cvec_bits: [0u32; 16],
        };

        assert!(table.insert(mk_key("subtitle_ja_zh", [0.0, 0.0, 1.0, 0.0], vec![1, 2, 3]), "sub", 30));
        assert!(table.insert(mk_key("listen_zh", [0.0, 1.0, 0.0, 0.0], vec![1, 2, 4]), "lis", 30));
        assert!(table.insert(mk_key("act", [1.0, 0.0, 0.0, 0.0], vec![10, 20]), "act_short", 20));
        assert_eq!(table.len(), 3);
        assert_eq!(table.total_bytes(), 80);

        // Alternating aux tasks hit their own cached prefixes without evicting each other.
        let sub_q = mk_lookup("subtitle_ja_zh", [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(table.find_longest_match(&sub_q, &[1, 2, 3, 99], 3).map(|(_, v)| *v), Some("sub"));
        let lis_q = mk_lookup("listen_zh", [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(table.find_longest_match(&lis_q, &[1, 2, 4, 88], 3).map(|(_, v)| *v), Some("lis"));

        // Mismatched computation fields MUST NEVER share a prefix.
        let bad_lora = mk_lookup("subtitle_ja_zh", [0.0, 0.0, 0.5, 0.0]);
        assert!(table.find_longest_match(&bad_lora, &[1, 2, 3, 99], 3).is_none());
        let bad_task = mk_lookup("reflect", [0.0, 0.0, 1.0, 0.0]);
        assert!(table.find_longest_match(&bad_task, &[1, 2, 3, 99], 3).is_none());
        let bad_tier = AuxPrefixLookup { game: true, ..sub_q };
        assert!(table.find_longest_match(&bad_tier, &[1, 2, 3, 99], 3).is_none());
        let bad_epoch = AuxPrefixLookup { asset_epoch: 2, ..sub_q };
        assert!(table.find_longest_match(&bad_epoch, &[1, 2, 3, 99], 3).is_none());
        let bad_digest = AuxPrefixLookup { base_digest: [8u8; 32], ..sub_q };
        assert!(table.find_longest_match(&bad_digest, &[1, 2, 3, 99], 3).is_none());
        let bad_steer = AuxPrefixLookup { steer_enabled: true, ..sub_q };
        assert!(table.find_longest_match(&bad_steer, &[1, 2, 3, 99], 3).is_none());
        let mut cvec_nonzero = [0u32; 16];
        cvec_nonzero[0] = 0.5f32.to_bits();
        let bad_cvec = AuxPrefixLookup { cvec_bits: cvec_nonzero, ..sub_q };
        assert!(table.find_longest_match(&bad_cvec, &[1, 2, 3, 99], 3).is_none());

        // Boundary guard: never reuse a prefix longer than the requested boundary.
        assert!(table.find_longest_match(&sub_q, &[1, 2, 3, 99], 2).is_none());

        // Inserting a 4th entry evicts the LRU entry (`act_short`, which was not touched after insert).
        assert!(table.insert(mk_key("act", [1.0, 0.0, 0.0, 0.0], vec![10, 20, 30, 40]), "act_long", 30));
        assert_eq!(table.len(), 3);
        assert_eq!(table.total_bytes(), 90);
        let act_q = mk_lookup("act", [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            table.find_longest_match(&act_q, &[10, 20, 30, 40, 50], 4).map(|(_, v)| *v),
            Some("act_long")
        );
        // Oversized entry exceeding byte cap is rejected cleanly without disturbing existing slots.
        assert!(!table.insert(mk_key("reflect", [1.0, 0.0, 0.0, 0.0], vec![9]), "huge", 101));
        assert_eq!(table.len(), 3);

        // Pre-eviction frees room before allocation so peak budget never overshoots.
        let incoming = mk_key("reflect", [1.0, 0.0, 0.0, 0.0], vec![9, 10]);
        assert!(table.would_evict(&incoming, 40));
        let evicted = table.evict_for(&incoming, 40);
        assert!(!evicted.is_empty());
        assert!(table.total_bytes() + 40 <= 100);
        assert!(table.insert(incoming, "ref_ok", 40));
        assert!(table.total_bytes() <= 100);
    }
}

pub const W4CV_ORDER: [&str; 16] = [
    "love", "longing", "happy", "shy", "excited", "relaxed", "aroused", "aggrieved",
    "worried", "anxious", "scared", "sad", "frustrated", "sleepy", "puzzled", "angry",
];

fn w4cv_layout(
    bytes: &[u8],
    model: Option<(usize, [u8; 32])>,
) -> Result<(W4CvHeader, [usize; 16])> {
    let h = W4CvHeader::from_le_bytes(bytes)?;
    if (h.layer_start, h.layer_end_inclusive, h.num_layers) != (12, 28, 17)
        || h.num_emotions as usize != W4CV_ORDER.len()
        || h.dtype != WeightCodec::Fp16 as u16
        || h.hidden_size == 0
        || model.is_some_and(|m| m != (h.hidden_size as usize, h.base_model_blake3))
        || h.total_file_bytes != bytes.len() as u64
        || h.names_offset < W4CvHeader::SIZE as u64
        || h.names_offset.checked_add(h.names_bytes).is_none_or(|end| end > h.data_offset)
        || h.data_bytes != 17 * 16 * u64::from(h.hidden_size) * 2
        || h.data_offset.checked_add(h.data_bytes).is_none_or(|end| end > h.total_file_bytes)
    {
        bail!("invalid W4CV model or tensor layout");
    }
    let names = &bytes[h.names_offset as usize..(h.names_offset + h.names_bytes) as usize];
    // A fixed length and exactly one occurrence of each canonical key
    // establish a bijection. The manifest cannot specify the file layout.
    let physical: [String; 16] = serde_json::from_slice(names)?;
    let mut source = [0; 16];
    for (slot, key) in source.iter_mut().zip(W4CV_ORDER) {
        *slot = physical.iter().position(|name| name == key)
            .with_context(|| format!("missing W4CV channel {key}"))?;
    }
    Ok((h, source))
}

/// Read the header and channel metadata without decoding tensor data (supports both `.w4cv` v1 and v2).
pub fn check_w4cv_layout(path: &Path, model: (usize, [u8; 32])) -> Result<()> {
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() >= 8
        && mmap[0..4] == crate::w4m::W4CV_MAGIC
        && u32::from_le_bytes(mmap[4..8].try_into().unwrap())
            == crate::arch7_seka::W4CV_V2_CONTAINER_VERSION
    {
        let bundle = crate::arch7_seka::parse_w4cv_v2_bytes(&mmap)?;
        anyhow::ensure!(
            bundle.header.hidden_size as usize == model.0,
            ".w4cv v2 hidden_size {} != expected {}",
            bundle.header.hidden_size,
            model.0
        );
        if bundle.header.base_model_blake3 != [0u8; 32]
            && bundle.header.base_model_blake3 != model.1
        {
            bail!(".w4cv v2 base_model_blake3 mismatch");
        }
        return Ok(());
    }
    w4cv_layout(&mmap, Some(model)).map(|_| ())
}

#[cfg(not(cpu_only))]
enum LoadedCvecAsset {
    V1(Vec<u16>),
    V2(crate::arch7_seka::W4CvV2Bundle),
}

#[cfg(not(cpu_only))]
fn read_w4cv_auto(
    path: &Path,
    model: Option<(usize, [u8; 32])>,
) -> Result<LoadedCvecAsset> {
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() >= 8
        && mmap[0..4] == crate::w4m::W4CV_MAGIC
        && u32::from_le_bytes(mmap[4..8].try_into().unwrap())
            == crate::arch7_seka::W4CV_V2_CONTAINER_VERSION
    {
        drop(mmap);
        let bundle = crate::arch7_seka::W4CvV2Bundle::from_file(path)?;
        if let Some((hidden, digest)) = model {
            anyhow::ensure!(
                bundle.header.hidden_size as usize == hidden,
                ".w4cv v2 hidden_size {} != expected {}",
                bundle.header.hidden_size,
                hidden
            );
            if bundle.header.base_model_blake3 != [0u8; 32]
                && bundle.header.base_model_blake3 != digest
            {
                bail!(".w4cv v2 base_model_blake3 mismatch");
            }
        }
        return Ok(LoadedCvecAsset::V2(bundle));
    }
    let (_, data) = validate_w4cv(&mmap, model)?;
    Ok(LoadedCvecAsset::V1(data))
}

fn validate_w4cv(
    bytes: &[u8],
    model: Option<(usize, [u8; 32])>,
) -> Result<(W4CvHeader, Vec<u16>)> {
    let (h, source) = w4cv_layout(bytes, model)?;
    let raw = &bytes[h.data_offset as usize..(h.data_offset + h.data_bytes) as usize];
    let width = h.hidden_size as usize * 2;
    let mut tensor = Vec::with_capacity(raw.len() / 2);
    for layer in raw.chunks_exact(width * 16) {
        for dim in source {
            let row = &layer[dim * width..(dim + 1) * width];
            tensor.extend(row.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
        }
    }
    anyhow::ensure!(tensor.iter().all(|v| v & 0x7c00 != 0x7c00), "non-finite W4CV weight");
    Ok((h, tensor))
}

fn read_w4cv(path: &Path, model: Option<(usize, [u8; 32])>) -> Result<(W4CvHeader, Vec<u16>)> {
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    validate_w4cv(&mmap, model)
}

pub fn load_w4cv_f16(path: impl AsRef<Path>) -> Result<(W4CvHeader, Vec<u16>)> {
    read_w4cv(path.as_ref(), None)
}

/// Parsed `.w4lora` target matrix in FP16 ready for `ActiveLoraSlots[4]`.
#[derive(Clone, Debug)]
pub struct LoadedLoraTarget {
    pub name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
    pub a_f16: Vec<u16>,
    pub b_f16: Vec<u16>,
}

/// Load a `.w4lora` adapter file (preserving FP16 storage for FP32 accumulation).
pub fn load_w4lora(path: impl AsRef<Path>) -> Result<Vec<LoadedLoraTarget>> {
    load_adapter(path.as_ref(),None)
}

pub fn check_w4lora_header(
    bytes: &[u8], file_size: u64, base: Option<&[u8; 32]>,
) -> Result<W4LoraHeader> {
    let header = bytes.get(..128).context("short W4Lora header")?;
    let hdr: W4LoraHeader = bytemuck::pod_read_unaligned(header);
    let cursor = crate::w4m::align_up_u64(128 + 128 * u64::from(hdr.num_targets), 256);
    if hdr.magic != crate::w4m::W4LORA_MAGIC
        || hdr.format_version != crate::w4m::W4M_FORMAT_VERSION
        || hdr.arch_id != crate::w4m::ARCH_ID_QWEN4_35B_A3B
        || hdr.index_offset != 128 || hdr.data_offset != cursor
        || hdr.num_targets == 0 || cursor >= file_size || hdr.total_file_bytes != file_size
        || !(1..=64).contains(&hdr.max_rank) || !hdr.default_scale.is_finite()
        || !hdr.default_alpha.is_finite() || base.is_some_and(|b| b != &hdr.base_model_blake3)
    {
        bail!("invalid or mismatched .w4lora header");
    }
    Ok(hdr)
}

fn load_adapter(path:&Path,base:Option<&[u8;32]>) -> Result<Vec<LoadedLoraTarget>> {
    let file = File::open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let hdr = check_w4lora_header(&mmap, mmap.len() as u64, base)?;
    let mut cursor = hdr.data_offset;
    let mut names=std::collections::HashSet::new();
    let mut out = Vec::with_capacity(hdr.num_targets as usize);
    let idx_off = hdr.index_offset as usize;
    let td_sz = std::mem::size_of::<W4LoraTargetDesc>();
    for i in 0..hdr.num_targets as usize {
        let off = idx_off + i * td_sz;
        let td: W4LoraTargetDesc =
            bytemuck::pod_read_unaligned(&mmap[off..off + td_sz]);
        let a_n = (td.rank as usize) * (td.in_dim as usize);
        let b_n = (td.out_dim as usize) * (td.rank as usize);
        let width=if hdr.flags & 1 != 0 {4} else {2};
        let a=crate::w4m::align_up_u64(cursor,256);
        let b=crate::w4m::align_up_u64(a+a_n as u64*width,256);
        cursor=b+b_n as u64*width;
        if !(1..=64).contains(&td.rank) || a_n==0 || b_n==0 || !td.scale.is_finite() ||
            td.name_str()?.is_empty() || !names.insert(td.name_str()?.to_owned()) ||
            td.dtype != if width==4 {3} else {1} || td.a_offset!=a || td.b_offset!=b || cursor>hdr.total_file_bytes {
            bail!("invalid .w4lora descriptor {i}");
        }
        let to_f16 = |byte_off: u64, count: usize| -> Result<Vec<u16>> {
            let s = byte_off as usize;
            if td.dtype == WeightCodec::Fp16 as u16 {
                if s + count * 2 > mmap.len() {
                    bail!("lora fp16 slice OOB");
                }
                Ok(mmap[s..s + count * 2]
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect())
            } else {
                if s + count * 4 > mmap.len() {
                    bail!("lora fp32 slice OOB");
                }
                Ok(mmap[s..s + count * 4]
                    .chunks_exact(4)
                    .map(|c| f32_to_f16(f32::from_le_bytes(c.try_into().unwrap())))
                    .collect())
            }
        };
        out.push(LoadedLoraTarget {
            name: td.name_str()?.to_string(),
            in_dim: td.in_dim as usize,
            out_dim: td.out_dim as usize,
            rank: td.rank as usize,
            scale: td.scale * hdr.default_scale,
            a_f16: to_f16(td.a_offset, a_n)?,
            b_f16: to_f16(td.b_offset, b_n)?,
        });
    }
    if cursor!=hdr.total_file_bytes || out.iter().map(|x|x.rank).max()!=Some(hdr.max_rank as usize)
        || out.iter().any(|x| !x.scale.is_finite() || x.a_f16.iter().chain(&x.b_f16).any(|&v| v&0x7c00==0x7c00)) {
        bail!("invalid LoRA length, rank or weights");
    }
    Ok(out)
}

/// Load optional ViT weights from `.w4m` Section B.
pub fn load_vit_from_w4m(w4m: &W4mFile) -> Result<Option<Qwen4VitWeightsF32>> {
    read_vision_layers(w4m, |name| decode_tensor_f32(w4m, name))
}

pub(crate) fn read_vision_layers(
    w4m: &W4mFile, mut read: impl FnMut(&str) -> Result<Vec<f32>>,
) -> Result<Option<Qwen4VitWeightsF32>> {
    if w4m.tensor_desc("model.visual.patch_embed.proj.weight").is_none()
        || w4m.tensor_desc("model.visual.pos_embed.weight").is_none()
    {
        return Ok(None);
    }
    let cfg = Qwen4VitConfig::from_w4m_config(&w4m.config_json)?;
    let depth = cfg.depth;

    let mut blocks = Vec::with_capacity(depth);
    for i in 0..depth {
        let p = format!("model.visual.blocks.{i}");
        blocks.push(VitBlockWeightsF32 {
            norm1_w: read(&format!("{p}.norm1.weight"))?,
            norm1_b: read(&format!("{p}.norm1.bias"))?,
            qkv_w: read(&format!("{p}.attn.qkv.weight"))?,
            qkv_b: read(&format!("{p}.attn.qkv.bias"))?,
            proj_w: read(&format!("{p}.attn.proj.weight"))?,
            proj_b: read(&format!("{p}.attn.proj.bias"))?,
            norm2_w: read(&format!("{p}.norm2.weight"))?,
            norm2_b: read(&format!("{p}.norm2.bias"))?,
            fc1_w: read(&format!("{p}.mlp.linear_fc1.weight"))?,
            fc1_b: read(&format!("{p}.mlp.linear_fc1.bias"))?,
            fc2_w: read(&format!("{p}.mlp.linear_fc2.weight"))?,
            fc2_b: read(&format!("{p}.mlp.linear_fc2.bias"))?,
        });
    }

    Ok(Some(Qwen4VitWeightsF32 {
        cfg,
        patch_embed_w: read("model.visual.patch_embed.proj.weight")?,
        patch_embed_b: read("model.visual.patch_embed.proj.bias")?,
        pos_embed_w: read("model.visual.pos_embed.weight")?,
        blocks,
        merger_norm_w: read("model.visual.merger.norm.weight")?,
        merger_norm_b: read("model.visual.merger.norm.bias")?,
        merger_fc1_w: read("model.visual.merger.linear_fc1.weight")?,
        merger_fc1_b: read("model.visual.merger.linear_fc1.bias")?,
        merger_fc2_w: read("model.visual.merger.linear_fc2.weight")?,
        merger_fc2_b: read("model.visual.merger.linear_fc2.bias")?,
    }))
}

// ===========================================================================
// GPU Full 41-Layer Execution Engine with CUDA Graphs (M = 1, 2, 3)
// ===========================================================================

#[cfg(not(cpu_only))]
use crate::cuda_ffi::{
    check_rt, qwen4_any_codec_moe_fused_ws, qwen4_argmax_rows_f32, qwen4_cvec_v2_angular_steer_f32,
    qwen4_deltanet_step_f32state_ws, qwen4_embed_broadcast_hc_step_f32, qwen4_embed_lookup_f32,
    qwen4_fixed_moe_fused_m2_union_ws, qwen4_fixed_slab_bytes, qwen4_fuse_steer_step_f16,
    qwen4_gdn_accum_drift_f32, qwen4_gdn_core_d128_q8, qwen4_gdn_core_d128_q8_m2_snap,
    qwen4_gdn_pool_block_drift_f32, qwen4_gdn_qkvzab_proj_q8, qwen4_gdn_state_frob_norm_f32,
    qwen4_hc_combine_and_pre_mix_q6k_q8_ws, qwen4_hc_combine_steer_step_f32,
    qwen4_hc_pre_mix_q6k_ws, qwen4_mtp_eh_proj_f32, qwen4_ple_dequant_staged_q8_0_f32,
    qwen4_ple_layer1_q6k_ws, qwen4_ple_layer1_q6k_ws_m2_snap, qwen4_project,
    qwen4_q6k_gemv_from_q8, qwen4_qsa_prefill_kv_f16_fast, qwen4_qsa_prefill_kv_f16_fast_arch7,
    qwen4_qsa_step_kv_f16_fast, qwen4_qsa_step_kv_f16_fast_arch7,
    qwen4_qsa_step_kv_f16_fast_m2_snap, qwen4_qsa_step_kv_f16_fast_m2_snap_arch7,
    qwen4_router_step_top8_ws, qwen4_shared_expert_proj_add_ws, qwen4_tc_gdn_prefill,
    qwen4_tc_grouped_moe_fixed, qwen4_tc_hc_combine_and_pre_mix, qwen4_tc_qsa_prefill_fa2,
    qwen4_tc_qsa_prefill_fa2_arch7,
    qwen4_tc_router_top8, qwen4_unpack_huff_to_fixed_batch, CublasHandle, CudaGraphExec,
    CudaStream, DeviceBuffer, PinnedMappedBuffer, Qwen4CvecV2SteerParams, Qwen4GdnDriftParams,
    Qwen4MoeWorkspace, Qwen4Projection, Qwen4ProjectionSlot, Qwen4StepParams, Qwen4TcWorkspace,
    UploadSlot, QWEN4_TC_W_F16_ELEMS,
};
#[cfg(not(cpu_only))]
use crate::dma_pipeline::{DmaFeederStats, PleMmapSource, PleStagingRing, PLE_PREFILL_SLOT_BYTES};
#[cfg(not(cpu_only))]
use crate::vmm::{VmmPool, VMM_CHUNK_BYTES};
#[cfg(not(cpu_only))]
use crate::w4m::append_ple_ngram_rows;

/// Driver-reported capacity, including the desktop reserve even without DXGI.
#[inline]
pub fn daily_vram_budget_bytes(total_vram: usize) -> usize {
    total_vram.saturating_sub(crate::vram_guard::DAILY_FREE_BYTES)
}

#[inline]
pub fn game_min_free_bytes(total_vram: usize) -> usize {
    crate::vram_guard::dynamic_game_reserve_bytes(
        total_vram,
        crate::vram_guard::query_dxgi_video_memory_info(),
        0,
    ).max(crate::vram_guard::GAME_FREE_BYTES)
}

fn daily_residency(free: usize, reclaim: usize, local: Option<(u64, u64)>) -> usize {
    residency_limit(free, reclaim, local).min(daily_vram_budget_bytes(free.saturating_add(reclaim)))
}

// CUDA can report allocations that would already page under the current
// process's WDDM budget. Reclaim only mappings being replaced, and never
// count shared system memory as device-local residency.
fn residency_limit(free: usize, reclaim: usize, local: Option<(u64, u64)>) -> usize {
    let device = free.saturating_add(reclaim);
    local.map_or(device, |(budget, used)| {
        let resident = budget.saturating_sub(used.saturating_sub(reclaim as u64));
        device.min(resident as usize)
    })
}

pub const GAME_LRU_SLOTS: usize = 4;
#[cfg(not(cpu_only))]
const PREFILL_TILE_TOKENS: usize = 512;
pub const DAILY_INITIAL_KV_TOKENS: usize = 16_384;
pub const GAME_INITIAL_KV_TOKENS: usize = 8_192;

#[cfg(not(cpu_only))]
#[derive(Clone, Debug, Default)]
pub struct DecodeProfile {
    pub total_ms: f32,
    pub embed_ms: f32,
    pub ple_ms: f32,
    pub hc_ms: f32,
    pub gdn_ms: f32,
    pub qsa_ms: f32,
    pub router_ms: f32,
    pub moe_ms: f32,
    pub moe_q4_ms: f32,
    pub moe_q5_ms: f32,
    pub moe_hit_layer_ms: f32,
    pub moe_miss_layer_ms: f32,
    pub moe_hit_layers: u32,
    pub moe_miss_layers: u32,
    pub moe_q4_layers: u32,
    pub moe_q5_layers: u32,
    pub moe_stage_ms: f32,
    pub moe_gate_up_ms: f32,
    pub moe_down_ms: f32,
    pub moe_reduce_ms: f32,
    pub moe_shared_ms: f32,
    pub lm_head_ms: f32,
    pub moe_vram_hits: u32,
    pub moe_host_misses: u32,
}

#[derive(Clone, Debug)]
pub struct RunnerVramTelemetry {
    pub cuda_used_bytes: usize,
    pub cuda_free_bytes: usize,
    pub cuda_total_bytes: usize,
    pub expert_vram_mapped_bytes: usize,
    pub expert_host_mirror_bytes: usize,
    pub kv_vram_mapped_bytes: usize,
    pub active_hot_bytes: usize,
    pub daily_hot_bytes: usize,
    pub game_hot_bytes: usize,
    pub total_union_experts: usize,
    pub vram_resident_experts: usize,
    pub daily_hot_per_layer: usize,
    pub game_hot_per_layer: usize,
    pub is_game_mode: bool,
    pub nested_game_resident: bool,
    pub router_bias_bytes: usize,
    pub branch_mapped_bytes: usize,
    pub branch_vmm_resizes: u64,
    pub branch_prefix_tokens_reused: u64,
    pub spill_d2h_bytes: u64,
    pub pending_archive_tokens: usize,
}

#[cfg(not(cpu_only))]
struct TieredExpertLayout {
    offsets: Vec<Vec<Option<usize>>>,        // Scheme-alpha fixed offsets inside VRAM expert_pool (None if cold)
    mirror_offsets: Vec<Vec<Option<usize>>>, // Compressed Huffman offsets inside host_expert_mirror
    aligned_lens: Vec<Vec<usize>>,           // Scheme-alpha fixed slab byte length (1,622,272 / 2,015,488)
    mirror_aligned_lens: Vec<Vec<usize>>,    // Compressed Huffman aligned byte length
    game_hot_bytes: usize,
    daily_hot_bytes: usize,
    total_expert_bytes: usize,               // Host mirror byte size (compressed Huffman)
    vram_reserved_bytes: usize,              // Max VRAM VA reservation (all Scheme-alpha hot tiers)
    daily_hot_per_layer: usize,
    game_hot_per_layer: usize,
    total_union_experts: usize,
    game_nested_active: bool,
}

#[cfg(not(cpu_only))]
type ExpertOffsets = Vec<Vec<Option<usize>>>;

// A language change can keep the same pinned allocation. Compact common
// slabs towards lower addresses and append only the newly selected slabs.
// Only evicted bytes need an undo journal. A failed transfer restores kept
// ranges in reverse order before writing the evictions back.
#[cfg(not(cpu_only))]
#[derive(Default)]
struct MirrorJournal {
    moves: Vec<(usize, usize, usize)>,
    evictions: Vec<(usize, usize, usize)>,
    bytes: Vec<u8>,
}

#[cfg(not(cpu_only))]
impl MirrorJournal {
    fn compact(
        current: &ExpertOffsets, widths: &[Vec<usize>], next: &mut ExpertOffsets,
        next_widths: &[Vec<usize>], storage: &mut [u8], required: usize,
    ) -> Result<(Self, ExpertOffsets)> {
        anyhow::ensure!(current.len() == next.len() && widths.len() == current.len()
            && next_widths.len() == next.len() && required <= storage.len(), "mirror geometry");
        let mut old = Vec::new();
        let mut new = Vec::new();
        let mut journal = Self::default();
        for (l, row) in current.iter().enumerate() {
            anyhow::ensure!(row.len() == next[l].len() && row.len() == widths[l].len()
                && row.len() == next_widths[l].len(), "expert row width");
            for (e, &slot) in row.iter().enumerate() {
                if let Some(src) = slot {
                    old.push((src, l, e));
                } else if let Some(dst) = next[l][e] {
                    new.push((dst, l, e));
                }
            }
        }
        old.sort_unstable();
        new.sort_unstable();
        let mut dst = 0usize;
        let mut undo = 0usize;
        let mut end = 0usize;
        for (src, l, e) in old {
            let len = widths[l][e];
            anyhow::ensure!(len > 0 && src == end && len <= storage.len() - src, "invalid mirror partition");
            end += len;
            if next[l][e].is_some() {
                anyhow::ensure!(next_widths[l][e] == len, "incompatible compressed expert width");
                next[l][e] = Some(dst);
                if src != dst { journal.moves.push((src, dst, len)); }
                dst += len;
            } else {
                journal.evictions.push((src, undo, len));
                undo += len;
            }
        }
        let mut incoming: ExpertOffsets = next.iter().map(|row| vec![None; row.len()]).collect();
        for (_, l, e) in new {
            next[l][e] = Some(dst);
            incoming[l][e] = Some(dst);
            dst = dst.checked_add(next_widths[l][e]).context("mirror size")?;
        }
        anyhow::ensure!(dst == required, "incomplete expert mirror");
        journal.bytes.try_reserve_exact(undo).context("expert undo journal")?;
        for &(src, _, n) in &journal.evictions {
            journal.bytes.extend_from_slice(&storage[src..src+n]);
        }
        for &(src, dest, n) in &journal.moves {
            storage.copy_within(src..src+n, dest);
        }
        Ok((journal, incoming))
    }

    fn restore(self, storage: &mut [u8]) {
        for &(src, dest, n) in self.moves.iter().rev() {
            storage.copy_within(dest..dest+n, src);
        }
        for (src, saved, n) in self.evictions {
            storage[src..src+n].copy_from_slice(&self.bytes[saved..saved+n]);
        }
    }
}

#[cfg(not(cpu_only))]
impl TieredExpertLayout {
    // Exchange equal-width slots only within the same residency tier.
    // Each physical address is assigned exactly once. A slot may skip
    // upload only if its original expert is still resident at that address.
    fn retain_resident(&mut self, old: &ExpertOffsets, resident: usize) -> Result<ExpertOffsets> {
        use std::collections::BTreeSet;
        let mut slots = HashMap::<(bool, usize), BTreeSet<usize>>::new();
        for (l, row) in self.offsets.iter().enumerate() {
            for (e, &slot) in row.iter().enumerate() {
                if let Some(off) = slot {
                    let key = (off < self.game_hot_bytes, self.aligned_lens[l][e]);
                    anyhow::ensure!(slots.entry(key).or_default().insert(off), "duplicate expert address");
                }
            }
        }
        let mut uploads = self.offsets.clone();
        for (l, row) in self.offsets.iter_mut().enumerate() {
            for (e, slot) in row.iter_mut().enumerate() {
                let (Some(addr), Some(prev)) = (*slot, old[l][e]) else { continue; };
                let width = self.aligned_lens[l][e];
                let key = (addr < self.game_hot_bytes, width);
                if prev + width <= resident && slots.get_mut(&key).unwrap().remove(&prev) {
                    *slot = Some(prev);
                    uploads[l][e] = None;
                }
            }
        }
        for (l, row) in uploads.iter_mut().enumerate() {
            for (e, slot) in row.iter_mut().enumerate() {
                if let Some(addr) = *slot {
                    let key = (addr < self.game_hot_bytes, self.aligned_lens[l][e]);
                    let target = slots.get_mut(&key).and_then(BTreeSet::pop_first).context("missing expert slot")?;
                    *slot = Some(target);
                    self.offsets[l][e] = Some(target);
                }
            }
        }
        Ok(uploads)
    }

    fn populate(
        &self, pool: &mut VmmPool, target: usize,
        mut upload: impl FnMut(u64, usize, usize) -> Result<()>,
    ) -> Result<usize> {
        // On a partial placement, Windows can revise the local budget during
        // the first writes. Grow by one layer's worth per observation instead
        // of committing a multi-GiB suffix before asking the driver again.
        let gran = pool.granularity();
        let flexible = pool.independently_trimmable();
        let step = if flexible {
            crate::vmm::align_up_chunk(target.div_ceil(self.offsets.len().max(1)), gran)
        } else {
            target
        };
        let profile = flexible && std::env::var_os("WIFE_PROFILE_TIER").is_some();
        let mut start = 0usize;
        while start < target {
            let mut end = start.saturating_add(step).min(target);
            if flexible {
                let (free, _) = VmmPool::query_vram_info()?;
                let local = crate::vram_guard::query_dxgi_video_memory_info();
                let bytes = daily_residency(free, 0, local);
                end = end.min(start.saturating_add(bytes / gran * gran));
                if profile { eprintln!("[TIER] start={start} end={end} free={free} local={local:?}"); }
                if end <= start { break; }
            }
            pool.resize_mapped(end)?;
            upload(pool.va_base(), start, end)?;
            start = end;
        }
        Ok(start)
    }

    fn plan_mapping(&self, pool: &mut VmmPool, daily_budget: usize, game_budget: usize)
        -> Result<(usize, usize)> {
        let gran = pool.granularity();
        let daily = crate::vmm::align_up_chunk(self.daily_hot_bytes, gran)
            .min(daily_budget / gran * gran);
        let game = if self.game_nested_active {
            let nested = crate::vmm::align_up_chunk(self.game_hot_bytes, gran);
            anyhow::ensure!(nested <= daily, "nested game experts exceed local memory");
            nested
        } else {
            let aligned_game = crate::vmm::align_up_chunk(self.game_hot_bytes, gran);
            aligned_game.min(daily).min(game_budget / gran * gran)
        };
        // Keep all 2 MiB expert pool chunks independently trimmable so small WDDM
        // VRAM dips trim gracefully by exact 2 MiB chunks instead of collapsing to 0.
        Ok((daily, game))
    }
}

#[cfg(not(cpu_only))]
struct TaskMaskGpuTables {
    task_index_map: HashMap<String, usize>,
    d_task_masks: DeviceBuffer<u64>,
    d_router_bias: Option<DeviceBuffer<u16>>,
    d_router_temp: Option<DeviceBuffer<f32>>,
    d_routed_scale: Option<DeviceBuffer<f32>>,
}

/// Classify whether a layer's non-pruned experts are predominantly 3/4-bit (`HuffQ3`/`HuffQ4`)
/// rather than 5-bit (`HuffQ5MagSign`). Ignores Tier-0 `PrunedDead` (`codec == 0`) slots.
#[cfg(any(not(cpu_only), test))]
pub(crate) fn classify_layer_is_q4_dominant(w4m: &W4mFile, layer_idx: usize) -> bool {
    let n = w4m.header.num_experts as usize;
    let mut q34 = 0usize;
    let mut q5 = 0usize;
    for e in 0..n {
        if w4m.is_expert_pruned_dead(layer_idx, e) {
            continue;
        }
        let Some(entry) = w4m.expert_entry(layer_idx, e) else {
            continue;
        };
        match entry.codec {
            0 => continue,
            30 | 32 => q34 += 1,
            31 => q5 += 1,
            _ => {}
        }
    }
    q34 > 0 && q34 >= q5
}

/// Exact double-buffered ProMoE staging VRAM bytes required when Tier-2 Pinned-RAM offload is active.
#[cfg(any(not(cpu_only), test))]
pub(crate) fn promoe_staging_budget_bytes(top_k: usize, strides: &[u32], has_offload: bool) -> usize {
    if !has_offload || top_k == 0 {
        return 0;
    }
    let max_stride = strides.iter().copied().max().unwrap_or(256) as usize;
    let aligned = crate::w4m::align_up_usize(max_stride.max(256), 256);
    2usize.saturating_mul(top_k).saturating_mul(aligned)
}

/// Edge-layer priority weight protecting input/output layers (`L0..L3` and `L34..L39` in 40L trunk)
/// when ranking clean experts globally across layers for Game/Daily VRAM placement.
#[cfg(any(not(cpu_only), test))]
pub(crate) fn edge_layer_priority_weight(layer: usize, trunk_layers: usize) -> f32 {
    if trunk_layers >= 12 && (layer < 4 || layer >= trunk_layers.saturating_sub(6)) {
        2.0
    } else {
        1.0
    }
}

/// Resolve static `ThreeTierExpertPlan` from embedded `.w4m` v2 metadata, or synthesize one
/// directly from `ActiveUnionPlan` + `.w4m` slab codecs when static metadata is absent so
/// ProMoE async Pinned-RAM DMA works uniformly on both existing `.w4m` and `.w4m v2` files.
#[cfg(any(not(cpu_only), test))]
pub(crate) fn resolve_static_three_tier_plan(
    file: &W4mFile,
    plan: &ActiveUnionPlan,
) -> Result<crate::w4m::ThreeTierExpertPlan> {
    if let Some(p) = file.three_tier_plan() {
        return Ok(p.clone());
    }
    let total_layers = file.header.num_total_moe_layers as usize;
    let num_experts = file.header.num_experts as usize;
    let mut tiers = vec![vec![crate::w4m::ExpertTier::PrunedDead; num_experts]; total_layers];
    let mut codecs = vec![vec![WeightCodec::PrunedDead; num_experts]; total_layers];
    for l in 0..total_layers {
        let union_row = plan.layer_union_experts.get(l).map(Vec::as_slice).unwrap_or(&[]);
        for &eid in union_row {
            let e = eid as usize;
            if e >= num_experts || file.is_expert_pruned_dead(l, e) {
                continue;
            }
            if let Some(entry) = file.expert_entry(l, e) {
                let codec = WeightCodec::from_u16(entry.codec)?;
                if codec != WeightCodec::PrunedDead && !codec.is_retired() {
                    tiers[l][e] = crate::w4m::ExpertTier::VramResident;
                    codecs[l][e] = codec;
                }
            }
        }
    }
    crate::w4m::ThreeTierExpertPlan::from_grids(tiers, codecs)
}

#[cfg(any(not(cpu_only), test))]
fn resolve_plan_router_calibration(
    file: Option<&W4mFile>,
    plan: &ActiveUnionPlan,
) -> Result<Option<crate::w4m::RouterCalibrationTable>> {
    if !plan.router_calibration.is_empty() {
        return Ok(Some(plan.router_calibration.clone()));
    }
    if let Some(w4m) = file {
        return crate::w4m::RouterCalibrationTable::from_w4m_for_plan(w4m, plan);
    }
    Ok(None)
}

/// Derive the live runtime `ThreeTierExpertPlan` against current `active_hot_bytes`:
/// - Tier-0 (`PrunedDead`) experts remain permanently dead (NEVER resurrected);
/// - Clean experts are `VramResident` ONLY when `offsets[l][e]` exists AND `voff + aligned_len <= active_hot_bytes`;
/// - Clean experts outside `active_hot_bytes` (Daily overflow or Game `cuMemUnmap`) with a valid
///   Pinned-RAM mirror offset become runtime `PinnedRamCleanOffload`.
#[cfg(any(not(cpu_only), test))]
pub(crate) fn derive_runtime_three_tier_plan(
    static_plan: &crate::w4m::ThreeTierExpertPlan,
    vram_offsets: &[&[Option<usize>]],
    aligned_lens: &[Vec<usize>],
    mirror_offsets: &[Vec<Option<usize>>],
    active_hot_bytes: usize,
) -> Result<crate::w4m::ThreeTierExpertPlan> {
    let num_layers = static_plan.num_layers.min(vram_offsets.len());
    let num_experts = static_plan.num_experts;
    let mut tiers = vec![vec![crate::w4m::ExpertTier::PrunedDead; num_experts]; num_layers];
    let mut codecs = vec![vec![WeightCodec::PrunedDead; num_experts]; num_layers];
    for l in 0..num_layers {
        for e in 0..num_experts {
            if static_plan
                .tier_of(l, e)
                .is_none_or(crate::w4m::ExpertTier::is_pruned_dead)
            {
                // Hard invariant: Tier-0 dead experts can NEVER be resurrected.
                continue;
            }
            let base_codec = static_plan
                .codecs
                .get(l)
                .and_then(|r| r.get(e))
                .copied()
                .unwrap_or(WeightCodec::HuffQ3);
            if base_codec == WeightCodec::PrunedDead {
                continue;
            }
            let vlen = aligned_lens
                .get(l)
                .and_then(|r| r.get(e))
                .copied()
                .unwrap_or(0);
            let mapped_in_vram = vlen > 0
                && vram_offsets[l]
                    .get(e)
                    .copied()
                    .flatten()
                    .is_some_and(|voff| voff.saturating_add(vlen) <= active_hot_bytes);
            if mapped_in_vram {
                tiers[l][e] = crate::w4m::ExpertTier::VramResident;
                codecs[l][e] = base_codec;
            } else if mirror_offsets
                .get(l)
                .and_then(|r| r.get(e))
                .copied()
                .flatten()
                .is_some()
            {
                tiers[l][e] = crate::w4m::ExpertTier::PinnedRamCleanOffload;
                codecs[l][e] = base_codec;
            }
        }
    }
    crate::w4m::ThreeTierExpertPlan::from_grids(tiers, codecs)
}

#[cfg(not(cpu_only))]
enum Matrix {
    Packed(DeviceBuffer<u8>),
    Plain(DeviceBuffer<f32>),
}

#[cfg(not(cpu_only))]
impl Matrix {
    fn load(file:&W4mFile,name:&str)->Result<Self>{
        let desc=file.tensor_desc(name).with_context(|| format!("missing matrix {name}"))?;
        if desc.codec==WeightCodec::Q6K as u16 {
            Ok(Self::Packed(DeviceBuffer::from_slice(file.tensor_bytes(desc)?)?))
        } else { Ok(Self::Plain(DeviceBuffer::from_slice(&decode_desc_f32(file,desc)?)?)) }
    }

    fn raw_ptr_and_q6(&self) -> (*const std::ffi::c_void, i32) {
        match self {
            Self::Plain(w) => (w.as_ptr().cast(), 0),
            Self::Packed(w) => (w.as_ptr().cast(), 1),
        }
    }
}

#[cfg(not(cpu_only))]
struct Projection {
    matrix: Matrix,
    name:String,
    rows:i32,
    cols:i32,
}

#[cfg(not(cpu_only))]
struct AdapterMatrix {
    a: DeviceBuffer<u16>,
    b_t: DeviceBuffer<u16>,
    scale:f32,
    rank:i32,
}

#[cfg(not(cpu_only))]
impl Projection {
    fn load(file:&W4mFile,name:&str)->Result<Self> {
        let desc=file.tensor_desc(name).with_context(||format!("missing {name}"))?;
        let &[rows,cols]=desc.dims() else {bail!("expected matrix {name}")};
        Ok(Self{matrix:Matrix::load(file,name)?,name:name.to_owned(),rows:rows as i32,cols:cols as i32})
    }
}

#[cfg(not(cpu_only))]
struct GpuHcWeights {
    hc_norm: DeviceBuffer<f32>,
    w_down: Matrix,
    w_up: Matrix,
    w_inject_f16: Option<DeviceBuffer<u16>>,
}

#[cfg(not(cpu_only))]
struct GpuGdnWeights {
    w_qkv: Projection,
    w_z: Projection,
    w_a: Projection,
    w_b: Projection,
    w_out: Projection,
    conv1d_w: DeviceBuffer<f32>,
    a_log: DeviceBuffer<f32>,
    dt_bias: DeviceBuffer<f32>,
    norm_w: DeviceBuffer<f32>, // UNFOLDED linear_attn.norm.weight!
}

#[cfg(not(cpu_only))]
struct GpuQsaWeights {
    w_q: Projection,
    w_k: Projection,
    w_v: Projection,
    w_o: Projection,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    idx_qk_proj: DeviceBuffer<u16>, // FP16 indexer weights (saves 50% VRAM & 2x GEMV BW!)
    idx_q_norm: DeviceBuffer<f32>,
    idx_k_norm: DeviceBuffer<f32>,
}

#[cfg(not(cpu_only))]
struct GpuPleWeights {
    w_key: Matrix,
    w_value: Matrix,
    norm_key: DeviceBuffer<f32>,
    norm_query: DeviceBuffer<f32>,
    norm_conv: DeviceBuffer<f32>,
    conv1d_w: DeviceBuffer<f32>,
}

#[cfg(not(cpu_only))]
struct GpuMoeWeights {
    gate_w: DeviceBuffer<u16>, // FP16 router weights (halves VRAM & doubles GEMV BW)
    sh_gate_w: Projection,
    sh_up_w: Projection,
    sh_down_w: Projection,
    sh_gate_inp: DeviceBuffer<f32>,
    offsets:Vec<Option<usize>>,
    slab_ptrs: DeviceBuffer<u64>,
    is_q4_layer: bool,
}

#[cfg(not(cpu_only))]
enum GpuAttnLayer {
    Gdn(GpuGdnWeights),
    Qsa(GpuQsaWeights),
}

#[cfg(not(cpu_only))]
struct GpuBlock {
    attn_hc: GpuHcWeights,
    attn: GpuAttnLayer,
    mlp_hc: GpuHcWeights,
    moe: GpuMoeWeights,
}

#[cfg(not(cpu_only))]
struct GpuQsaKvState {
    raw_idx_k_tail: DeviceBuffer<f32>,
    pooled_k: IndexKeys,
}

#[cfg(not(cpu_only))]
enum IndexKeys {
    Main(DeviceBuffer<u16>),
    Isolated(VmmPool),
}

#[cfg(not(cpu_only))]
impl IndexKeys {
    fn as_ptr(&self) -> *const u16 {
        match self {
            Self::Main(keys) => keys.as_ptr(),
            Self::Isolated(pool) => pool.va_base() as *const u16,
        }
    }

    fn zero_async(&self, stream: &CudaStream) -> Result<()> {
        match self {
            Self::Main(keys) => keys.zero_async(stream),
            Self::Isolated(pool) if pool.mapped_bytes() > 0 => check_rt(
                unsafe { crate::cuda_ffi::cudaMemsetAsync(
                    pool.va_base() as *mut _, 0, pool.mapped_bytes(), stream.raw()
                ) },
                "clear isolated QSA keys",
            ),
            Self::Isolated(_) => Ok(()),
        }
    }
}
#[cfg(not(cpu_only))]
const SAMPLE_WORDS: usize = 2048;

#[cfg(not(cpu_only))]
struct PenaltyUpload {
    mask: UploadSlot<u64>,
    ids: UploadSlot<i32>,
    values: UploadSlot<f32>,
}

#[cfg(not(cpu_only))]
impl PenaltyUpload {
    fn new(words: usize) -> Result<Self> {
        Ok(Self { mask: UploadSlot::new(words)?, ids: UploadSlot::new(256)?, values: UploadSlot::new(256)? })
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct SamplingStats {
    pub mask_rows: u64,
    pub repeat_rows: u64,
    pub dry_rows: u64,
    pub history_words: u64,
    pub host_rows: u64,
    pub device_pairs: u64,
    pub device_accepted_pairs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftDecision { Accepted, OutsideSupport, RatioRejected }

#[derive(Debug)]
pub struct DeviceMtpStep {
    pub tokens: [u32; 2],
    pub committed: usize,
    pub next: u32,
    pub decision: DraftDecision,
    pub draft_time: std::time::Duration,
    /// Includes conditional rollback and the final ID transfer.
    pub verify_time: std::time::Duration,
}

/// Typed request bundle for `Qwen4GpuRunner::mtp_verify_step_stochastic_regional`
/// (keeps non-`self` parameter count <= 5 and avoids positional bools).
#[derive(Clone, Debug)]
pub struct RegionalMtpVerifyRequest<'a> {
    pub tokens: [u32; 2],
    pub draft_probs: &'a [(u32, f32)],
    pub draft_token_bytes: &'a [u8],
    pub task_name: &'a str,
    pub steer_enabled: bool,
    pub cvec_scales: [f32; 16],
    pub lora_scales: [f32; 4],
    pub sampling: &'a crate::sampler::EnhancedSamplingConfig,
    pub history_prefix: &'a [u32],
    pub region: crate::sampler::DecodeFieldRegion,
    pub region_tracker: Option<&'a crate::grammar::JsonFieldRegionTracker>,
}

#[cfg(not(cpu_only))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cursor {
    seq: usize,
    rope: usize,
    last_m: usize,
    last_two: [i64; 2],
    logits: bool,
    mtp: usize,
    valid: bool,
    pending: Option<(usize, u32, usize, usize)>,
}

#[cfg(not(cpu_only))]
impl Cursor {
    // Captured after drafting, before the M=2 trunk. The draft has already
    // populated the current KV row. Only an accepted second row is pending.
    fn after_verify(self, tokens: [u32; 2], accepted: bool) -> Self {
        let rows = 1 + usize::from(accepted);
        let valid = self.valid && self.mtp == self.seq;
        Self {
            seq: self.seq + rows, rope: self.rope + rows, last_m: rows,
            last_two: if accepted { tokens.map(i64::from) } else { [self.last_two[1], tokens[0] as i64] },
            logits: true, mtp: self.mtp, valid,
            pending: (accepted && valid).then_some((0, tokens[1], self.mtp, self.rope + 1)),
        }
    }

    fn draft_aligned(self) -> bool {
        self.valid && match self.pending {
            Some((row, _, kv, rope)) => row == 0 && self.last_m == 2 && kv == self.mtp
                && self.mtp + 2 == self.seq && rope + 1 == self.rope,
            None => self.mtp + 1 == self.seq,
        }
    }
}

#[cfg(not(cpu_only))]
struct GameCache {
    // Stop the feeder before releasing the device addresses used by its bindings.
    feeder: crate::dma_pipeline::DmaFeeder,
    _lru: DeviceBuffer<u8>,
    layer_slots: Vec<(usize, i32)>,
    slots: DeviceBuffer<u64>,
    table: DeviceBuffer<i16>,
    owners: DeviceBuffer<i16>,
    counters: DeviceBuffer<u32>,
    submit_ns: DeviceBuffer<u64>,
    streak: DeviceBuffer<u8>,
    resolved: DeviceBuffer<u64>,
    timed_out: DeviceBuffer<u32>,
}

#[cfg(not(cpu_only))]
impl GameCache {
    fn timeouts(&self, k_lru: usize) -> Result<u32> {
        Ok(self.counters.to_vec()?.chunks_exact(k_lru + 4)
            .fold(0u32, |sum, row| sum.saturating_add(row[k_lru + 2])))
    }
}

#[cfg(not(cpu_only))]
struct IsolatedState {
    states: Vec<DeviceBuffer<f32>>,
    convs: Vec<DeviceBuffer<f32>>,
    ple: Option<DeviceBuffer<f32>>,
    res: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
}

#[cfg(not(cpu_only))]
impl IsolatedState {
    fn new(r: &Qwen4GpuRunner) -> Result<Self> {
        let alloc = |b: &DeviceBuffer<f32>| DeviceBuffer::alloc(b.len());
        Ok(Self {
            states: DeviceBuffer::matching_group(r.gdn_states.iter())?,
            convs: DeviceBuffer::matching_group(r.gdn_convs.iter())?,
            ple: r.ple_conv_hist.as_ref().map(alloc).transpose()?,
            res: alloc(&r.d_res_hc)?,
            logits: alloc(&r.d_logits)?,
        })
    }

    fn swap(&mut self, r: &mut Qwen4GpuRunner) {
        use std::mem::swap;
        swap(&mut self.states, &mut r.gdn_states);
        swap(&mut self.convs, &mut r.gdn_convs);
        swap(&mut self.ple, &mut r.ple_conv_hist);
        swap(&mut self.res, &mut r.d_res_hc);
        swap(&mut self.logits, &mut r.d_logits);
        swap(&mut r.qsa_kv_states, &mut r.iso_qsa_kv_states);
        swap(&mut r.graph_execs, &mut r.graph_execs_iso);
    }
}

/// KV rows and completed index groups are append-only up to the checkpoint.
/// The owner must discard the checkpoint before overwriting any earlier row.
#[cfg(not(cpu_only))]
#[derive(Clone)]
pub struct GpuStateSnapshot {
    state: std::sync::Arc<DeviceBuffer<f32>>,
    cursor: Cursor,
    epoch: std::sync::Arc<()>,
    isolated: bool,
}

#[cfg(not(cpu_only))]
impl GpuStateSnapshot {
    pub fn position(&self) -> usize { self.cursor.seq }
}

#[cfg(any(not(cpu_only), test))]
const AUX_PREFIX_CACHE_MAX_ENTRIES: usize = 6;
#[cfg(any(not(cpu_only), test))]
const AUX_PREFIX_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Strict computation identity for an isolated auxiliary task prefix.
/// Two auxiliary calls may share a cached prefix ONLY when every field below matches bit-for-bit.
#[cfg(any(not(cpu_only), test))]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AuxPrefixKey {
    pub base_digest: [u8; 32],
    pub asset_epoch: u64,
    pub game: bool,
    pub task: String,
    pub lora_bits: [u32; 4],
    pub steer_enabled: bool,
    pub cvec_bits: [u32; 16],
    pub tokens: Vec<u32>,
}

#[cfg(any(not(cpu_only), test))]
#[derive(Clone, Copy, Debug)]
struct AuxPrefixLookup<'a> {
    base_digest: [u8; 32],
    asset_epoch: u64,
    game: bool,
    task: &'a str,
    lora_bits: [u32; 4],
    steer_enabled: bool,
    cvec_bits: [u32; 16],
}

#[cfg(any(not(cpu_only), test))]
impl AuxPrefixKey {
    fn matches_lookup(&self, q: &AuxPrefixLookup<'_>, tokens: &[u32], boundary: usize) -> bool {
        self.base_digest == q.base_digest
            && self.asset_epoch == q.asset_epoch
            && self.game == q.game
            && self.task == q.task
            && self.lora_bits == q.lora_bits
            && self.steer_enabled == q.steer_enabled
            && self.cvec_bits == q.cvec_bits
            && !self.tokens.is_empty()
            && self.tokens.len() <= boundary
            && tokens.starts_with(&self.tokens)
    }
}

#[cfg(any(not(cpu_only), test))]
struct AuxPrefixSlot<V> {
    key: AuxPrefixKey,
    value: V,
    bytes: usize,
    last_used: u64,
}

/// Bounded LRU multi-task auxiliary prefix table supporting exact and longest-common-prefix reuse
/// strictly within matching effective computation identities.
#[cfg(any(not(cpu_only), test))]
struct AuxPrefixTable<V> {
    entries: Vec<AuxPrefixSlot<V>>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    tick: u64,
}

#[cfg(any(not(cpu_only), test))]
impl<V> AuxPrefixTable<V> {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
            max_entries,
            max_bytes,
            tick: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    fn find_longest_match(
        &mut self,
        q: &AuxPrefixLookup<'_>,
        tokens: &[u32],
        boundary: usize,
    ) -> Option<(&AuxPrefixKey, &V)> {
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.key.matches_lookup(q, tokens, boundary))
            .max_by_key(|(_, e)| (e.key.tokens.len(), e.last_used))
            .map(|(i, _)| i)?;
        self.tick = self.tick.wrapping_add(1);
        let slot = &mut self.entries[best_idx];
        slot.last_used = self.tick;
        Some((&slot.key, &slot.value))
    }

    fn would_evict(&self, key: &AuxPrefixKey, bytes: usize) -> bool {
        if self.max_entries == 0 || bytes > self.max_bytes {
            return false;
        }
        if self.entries.iter().any(|e| e.key == *key) {
            return true;
        }
        self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
    }

    fn evict_for(&mut self, key: &AuxPrefixKey, bytes: usize) -> Vec<V> {
        let mut evicted = Vec::new();
        if self.max_entries == 0 || bytes > self.max_bytes {
            return evicted;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == *key) {
            let removed = self.entries.remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            evicted.push(removed.value);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some(evict_idx) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let removed = self.entries.swap_remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            evicted.push(removed.value);
        }
        evicted
    }

    fn insert(&mut self, key: AuxPrefixKey, value: V, bytes: usize) -> bool {
        if self.max_entries == 0 || bytes > self.max_bytes {
            return false;
        }
        self.tick = self.tick.wrapping_add(1);
        let _ = self.evict_for(&key, bytes);
        if self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            return false;
        }
        self.total_bytes += bytes;
        self.entries.push(AuxPrefixSlot {
            key,
            value,
            bytes,
            last_used: self.tick,
        });
        true
    }
}

#[cfg(not(cpu_only))]
struct AuxPrefixPayload {
    checkpoint: GpuStateSnapshot,
    keys: std::sync::Arc<DeviceBuffer<u8>>,
}

#[cfg(not(cpu_only))]
struct TaskPrefix {
    key: AuxPrefixKey,
    checkpoint: GpuStateSnapshot,
    // While a task is yielded its private buffers still own the exact suffix.
    paused: Option<(Vec<u32>, Cursor)>,
}

#[cfg(not(cpu_only))]
#[derive(Default)]
struct PrefillWorkspace {
    storage: Option<std::sync::Arc<DeviceBuffer<u8>>>,
    d_prev_res_hc: Option<DeviceBuffer<f32>>,
    d_ws_qsa: Option<DeviceBuffer<f32>>,
    embedding_upload: Option<(usize, UploadSlot<Qwen4StepParams>)>,
}

#[cfg(not(cpu_only))]
impl PrefillWorkspace {
    fn buffer<T: bytemuck::Pod>(
        slot: &mut Option<DeviceBuffer<T>>, count: usize,
    ) -> Result<&mut DeviceBuffer<T>> {
        if slot.as_ref().is_none_or(|buf| buf.len() < count) {
            *slot = None;
            *slot = Some(DeviceBuffer::alloc(count)?);
        }
        Ok(slot.as_mut().unwrap())
    }
}

#[cfg(not(cpu_only))]
mod prefill;
#[cfg(not(cpu_only))]
mod priming;
#[cfg(not(cpu_only))]
pub use priming::PrimedPrefix;
#[cfg(not(cpu_only))]
mod telemetry;

#[cfg(not(cpu_only))]
struct GdnDriftBuffers {
    conv_out: *const f32,
    o_raw: *const f32,
    a: *const f32,
    b: *const f32,
    m: i32,
}

#[cfg(not(cpu_only))]
struct QsaPoolOpts {
    sp_ptr: *const Qwen4StepParams,
    seq_pos_base: i32,
    m: i32,
    use_m2_snap: bool,
}

#[cfg(not(cpu_only))]
pub struct Qwen4GpuRunner {
    telemetry: telemetry::TelemetryBuffer,
    prefill_workspace: PrefillWorkspace,
    prefill_weights: prefill::PrefillWeights,
    checkpoint_epoch: std::sync::Arc<()>,
    isolated_state: Option<IsolatedState>,
    task_prefix: Option<TaskPrefix>,
    aux_asset_epoch: u64,
    aux_prefix_cache: AuxPrefixTable<AuxPrefixPayload>,
    aux_prefix_hits: u64,
    branch_resizes: u64,
    branch_reused: u64,
    pub(crate) cfg: Qwen4RuntimeConfig,
    stream: CudaStream,
    // Feeder must join before its source mirror and target allocations drop.
    game_cache: Option<GameCache>,
    promoe_planner: crate::dma_pipeline::ProMoEDoubleBufferPlanner,
    promoe_offload: Option<crate::dma_pipeline::ProMoECleanOffloadEngine>,
    three_tier_plan: Option<crate::w4m::ThreeTierExpertPlan>,
    runtime_three_tier_plan: Option<crate::w4m::ThreeTierExpertPlan>,
    host_expert_mirror: PinnedMappedBuffer<u8>,
    memory:crate::vram_guard::VramGuard,
    strides:[u32;41],
    slab_sizes:Vec<usize>,
    aligned_lens:Vec<Vec<usize>>,
    mirror_offsets:Vec<Vec<Option<usize>>>,
    mirror_aligned_lens:Vec<Vec<usize>>,
    image_ids:[u32;3],
    base_digest:[u8;32],
    active_hot_bytes:usize,
    game_hot_bytes:usize,
    daily_hot_bytes:usize,
    total_expert_bytes:usize,
    daily_hot_per_layer:usize,
    game_hot_per_layer:usize,
    total_union_experts:usize,
    game_lru_slots:usize,
    last_game_dma_stats:DmaFeederStats,
    last_game_timeouts:u32,
    tokenizer_config_json:serde_json::Value,
    row_bytes:usize,
    kv_rows:DeviceBuffer<u64>,
    branch_kv_rows: DeviceBuffer<u64>,
    branch_kv_buf: VmmPool,
    branch_fork_pos: Option<usize>,
    game:bool,
    game_nested_plan_active: bool,
    game_nested_resident: bool,
    inactive_task_tables: Option<TaskMaskGpuTables>,
    isolated:bool,
    branching:bool,
    branch_in_use: bool,
    mtp_pos:usize,
    mtp_history_valid: bool,
    mtp_pending_kv: Option<(usize, u32, usize, usize)>,
    last_logits_valid: bool,
    poisoned: Option<String>,
    vision_override:DeviceBuffer<f32>,
    rope_pos:usize,
    embed_table: PinnedMappedBuffer<f32>,
    lm_head: Projection,
    final_mixer: GpuHcWeights,
    codebooks_lut: DeviceBuffer<u8>,
    blocks: Vec<GpuBlock>,
    ple_weights: Option<GpuPleWeights>,
    ple_ring: Option<PleStagingRing>,
    h_ple_staged_q8: [UploadSlot<u8>; 3],
    d_ple_staged_q8: DeviceBuffer<u8>,
    ple_row_ids: Vec<u64>,
    last_staged_ple_rows: Vec<u64>,
    ple_multipliers: [u64; 3],
    ple_head_offsets: [u64; 16],
    ple_head_vocab_sizes: [u64; 16],
    ple_eos_token_id: u32,
    // Optional blk.40 MTP
    mtp_hnorm: Option<DeviceBuffer<f32>>,
    mtp_enorm: Option<DeviceBuffer<f32>>,
    mtp_eh_proj: Option<DeviceBuffer<f32>>,
    mtp_block: Option<GpuBlock>,
    mtp_final_mixer: Option<GpuHcWeights>,
    // Optional 27L ViT
    pub vit_weights: Option<std::sync::Arc<Qwen4VitWeightsF32>>,
    pub vision_cache: crate::vision::VisionCache,
    // Task masks, optional FP16 KL-distilled router bias, and 82-scalar (tau_l, beta_l) calibration
    task_index_map: HashMap<String, usize>,
    d_task_masks: DeviceBuffer<u64>,
    d_router_bias: Option<DeviceBuffer<u16>>,
    d_router_temp: Option<DeviceBuffer<f32>>,
    d_routed_scale: Option<DeviceBuffer<f32>>,
    // Cached `.w4m`-embedded 82-scalar fallback so `switch_task_masks` never wipes base calibration.
    w4m_router_calibration: Option<crate::w4m::RouterCalibrationTable>,
    // Opt-in per-layer [num_experts] router softmax mass & top-k hit accumulator (zero overhead when None).
    router_stats: Option<crate::w4m::RouterStatsAccumulator>,
    // Control vectors (.w4cv): [17, 16, hidden] FP16
    d_cvec_f16: Option<DeviceBuffer<u16>>,
    d_cvec_deltas: DeviceBuffer<f32>,
    // Opt-in Arch-7 runtime state (SEKA, QSA L1 pin, GDN DeltaS, Memory Inception, .w4cv v2)
    arch7: crate::arch7_seka::Arch7RuntimeState,
    last_gdn_surprise_drift_bits: std::sync::Arc<std::sync::atomic::AtomicU32>,
    last_gdn_group_layers: usize,
    adapters:Vec<HashMap<String,AdapterMatrix>>,
    lora_ranks:Vec<i32>,
    // Persistent recurrent & KV states
    gdn_states: Vec<DeviceBuffer<f32>>,
    gdn_convs: Vec<DeviceBuffer<f32>>,
    gdn_layer_to_state_idx: Vec<Option<usize>>,
    qsa_kv_states: Vec<GpuQsaKvState>,
    iso_qsa_kv_states: Vec<GpuQsaKvState>,
    qsa_layer_to_kv_idx: Vec<Option<usize>>,
    mtp_qsa_kv: Option<GpuQsaKvState>,
    ple_conv_hist: Option<DeviceBuffer<f32>>,
    // Permanent GPU D2D / Ping-Pong snapshot buffers (~62 MiB in Daily; released in Game Mode!)
    d_snap_allocated: bool,
    d_snap_res_hc: Option<DeviceBuffer<f32>>,
    d_snap_gdn_states: Vec<DeviceBuffer<f32>>,
    d_snap_gdn_convs: Vec<DeviceBuffer<f32>>,
    d_snap_ple_hist: Option<DeviceBuffer<f32>>,
    d_snap_qsa_tails: Vec<DeviceBuffer<f32>>,
    d_snap_mtp_tail: Option<DeviceBuffer<f32>>,
    d_snap_logits: Option<DeviceBuffer<f32>>,
    // Step 4 cuBLAS handle (tiny handle only; 16 MiB FP16 scratch is transient per prefill!)
    cublas: CublasHandle,
    // Fixed-address StepParams & Graph scratch buffers (up to M=3)
    d_step_params: DeviceBuffer<Qwen4StepParams>,
    h_step_params: [UploadSlot<Qwen4StepParams>; 3],
    kv_timing: [crate::cuda_ffi::CudaEvent; 2],
    // GPU-side sampling buffers (4 B D2H token ID instead of 1 MB FP32 logits!)
    d_sample_id: DeviceBuffer<i32>,
    h_sample_id: PinnedMappedBuffer<i32>,
    d_sample_scratch: DeviceBuffer<u32>,
    h_mask: UploadSlot<u64>,
    penalties: crate::sampler::PenaltyHistory,
    penalty_upload: [PenaltyUpload; 2],
    sampling_stats: SamplingStats,
    d_argmax_scratch: DeviceBuffer<u32>,
    d_projection_scratch: DeviceBuffer<f32>,
    d_sample_mask: DeviceBuffer<u64>,
    d_latb_mask: DeviceBuffer<u64>,
    h_latb_mask: UploadSlot<u64>,
    d_history_mask: DeviceBuffer<u64>,
    d_dry_ids: DeviceBuffer<i32>,
    d_dry_vals: DeviceBuffer<f32>,
    dry_count: usize,
    d_res_hc: DeviceBuffer<f32>,
    d_mixed: DeviceBuffer<f32>,
    d_inject: DeviceBuffer<f32>,
    d_block_out: DeviceBuffer<f32>,
    d_ple_emb: DeviceBuffer<f32>,
    d_ple_res_tmp: DeviceBuffer<f32>,
    d_router_ids: DeviceBuffer<i32>,
    d_router_w: DeviceBuffer<f32>,
    d_logits: DeviceBuffer<f32>,
    d_mtp_emb: DeviceBuffer<f32>,
    d_mtp_hc: DeviceBuffer<f32>,
    d_mtp_logits: DeviceBuffer<f32>,
    // Zero-alloc Graph workspace buffers (for HC, PLE, GDN)
    d_ws_qsa: DeviceBuffer<f32>,
    d_ws_hc_xn: DeviceBuffer<f32>,
    d_ws_hc_lo: DeviceBuffer<f32>,
    d_ws_ple_gated: DeviceBuffer<f32>,
    d_ws_ple_normed: DeviceBuffer<f32>,
    d_ws_gdn_qkv: DeviceBuffer<f32>,
    d_ws_gdn_conv: DeviceBuffer<f32>,
    d_ws_gdn_z: DeviceBuffer<f32>,
    d_ws_gdn_a: DeviceBuffer<f32>,
    d_ws_gdn_b: DeviceBuffer<f32>,
    d_ws_gdn_gated: DeviceBuffer<f32>,
    // Tiny multi-SM MoE & Router workspaces (< 0.3 MiB, replacing 80 MiB dense_ws!)
    d_moe_h_act: DeviceBuffer<f32>,
    d_moe_y_tmp: DeviceBuffer<f32>,
    d_sh_gate: DeviceBuffer<f32>,
    d_sh_up: DeviceBuffer<f32>,
    d_sh_down: DeviceBuffer<f32>,
    d_sh_scale: DeviceBuffer<f32>,
    d_router_logits: DeviceBuffer<f32>,
    d_router_done: DeviceBuffer<i32>,
    d_moe_staging: DeviceBuffer<u8>,
    moe_staging_stride: usize,
    d_moe_unpack_scratch: DeviceBuffer<u8>,
    moe_unpack_stride: usize,
    d_x_q8: DeviceBuffer<u8>,
    d_hc_xn_q8: DeviceBuffer<u8>,
    d_moe_h_q8: DeviceBuffer<u8>,
    d_gdn_o_raw: DeviceBuffer<f32>,
    d_gdn_q8: DeviceBuffer<u8>,
    d_qsa_split_ws: DeviceBuffer<f32>,
    d_slab_sizes: DeviceBuffer<u32>,
    d_effective_ptrs: DeviceBuffer<u64>,
    // Cached CUDA Graphs keyed by M in {1, 2, 3} -> index 0, 1, 2 (main + isolated subtitle + shared-prefix branch + blk.40 MTP)
    graph_execs: [Option<CudaGraphExec>; 6],
    graph_execs_iso: [Option<CudaGraphExec>; 6],
    graph_execs_branch: [Option<CudaGraphExec>; 6],
    graph_execs_mtp: [Option<CudaGraphExec>; 3],
    graph_exec_mtp_m2: Option<CudaGraphExec>,
    pub graph_capture_count: usize,
    pub graph_launch_count: usize,
    pub seq_pos: usize,
    last_m: usize,
    pub last_two_tokens: [i64; 2],
}

fn plan_has_active_tier2(
    rt_plan: &crate::w4m::ThreeTierExpertPlan,
    mirror_offsets: &[Vec<Option<usize>>],
    active_layers: usize,
) -> bool {
    let layers = active_layers.min(rt_plan.num_layers).min(mirror_offsets.len());
    for l in 0..layers {
        for e in 0..rt_plan.num_experts {
            if rt_plan
                .tier_of(l, e)
                .is_some_and(crate::w4m::ExpertTier::is_pinned_ram_offload)
                && mirror_offsets[l].get(e).copied().flatten().is_some()
            {
                return true;
            }
        }
    }
    false
}

fn all_assigned_experts_resident<'a>(
    layer_offsets: impl Iterator<Item = &'a [Option<usize>]>,
    aligned_lens: &[Vec<usize>],
    active_hot_bytes: usize,
) -> bool {
    let mut total_assigned = 0usize;
    let mut resident = 0usize;
    for (l, offsets) in layer_offsets.enumerate() {
        let Some(lens) = aligned_lens.get(l) else {
            return false;
        };
        for (e, slot) in offsets.iter().enumerate() {
            let len = lens.get(e).copied().unwrap_or(0);
            if len == 0 {
                continue;
            }
            total_assigned += 1;
            match slot {
                Some(off) if off.saturating_add(len) <= active_hot_bytes => resident += 1,
                _ => return false,
            }
        }
    }
    total_assigned > 0 && resident == total_assigned
}

#[cfg(not(cpu_only))]
struct GpuRouterRead {
    layer: usize,
    m_tokens: usize,
    num_experts: usize,
    top_k: usize,
    phase: crate::w4m::RouterStatsPhase,
    logits_ptr: *const f32,
    ids_ptr: *const i32,
}

#[cfg(not(cpu_only))]
fn record_router_stats_into(
    stats: &mut crate::w4m::RouterStatsAccumulator,
    stream: &CudaStream,
    read: GpuRouterRead,
) -> Result<()> {
    if read.m_tokens == 0 || read.num_experts == 0 || read.top_k == 0 {
        return Ok(());
    }
    let logit_count = read.m_tokens * read.num_experts;
    let id_count = read.m_tokens * read.top_k;
    let mut logits = vec![0.0f32; logit_count];
    let mut top_ids = vec![0i32; id_count];
    check_rt(
        unsafe {
            crate::cuda_ffi::cudaMemcpyAsync(
                logits.as_mut_ptr().cast(),
                read.logits_ptr.cast(),
                logit_count * std::mem::size_of::<f32>(),
                crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                stream.raw(),
            )
        },
        "router_stats logits D2H",
    )?;
    check_rt(
        unsafe {
            crate::cuda_ffi::cudaMemcpyAsync(
                top_ids.as_mut_ptr().cast(),
                read.ids_ptr.cast(),
                id_count * std::mem::size_of::<i32>(),
                crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                stream.raw(),
            )
        },
        "router_stats top_ids D2H",
    )?;
    stream.sync()?;
    stats.record_layer_batch(crate::w4m::RouterLayerBatch {
        layer: read.layer,
        m_tokens: read.m_tokens,
        top_k: read.top_k,
        phase: read.phase,
        logits: &logits,
        top_ids: &top_ids,
    });
    Ok(())
}

#[cfg(not(cpu_only))]
impl Qwen4GpuRunner {
    fn load_adapters(file:&W4mFile,paths:&[&Path])->Result<(Vec<HashMap<String,AdapterMatrix>>,Vec<i32>)> {
        if paths.len()>4 {bail!("too many LoRA adapters");}
        let mut adapters=Vec::new();
        let mut ranks=Vec::new();
        for path in paths {
            let mut adapter=HashMap::new();
            let mut rank=0;
            for t in load_adapter(path,Some(&file.header.header_blake3))? {
                let name=if t.name.ends_with(".weight"){t.name}else{format!("{}.weight",t.name)};
                let desc=file.tensor_desc(&name).with_context(||format!("missing adapter target {name}"))?;
                if desc.dims()!=[t.out_dim as u32,t.in_dim as u32] || !(name=="lm_head.weight" ||
                    [".linear_attn.in_proj_qkv.",".linear_attn.in_proj_z.",".linear_attn.out_proj.",
                     ".self_attn.q_proj.",".self_attn.k_proj.",".self_attn.v_proj.",".self_attn.o_proj.",
                     ".mlp.shared_expert.gate_proj.",".mlp.shared_expert.up_proj.",".mlp.shared_expert.down_proj."].iter().any(|s|name.contains(s))) {
                    bail!("unsupported or mismatched adapter target {name}");
                }
                rank=rank.max(t.rank as i32);
                let mut b_t = vec![0u16; t.b_f16.len()];
                for (i, row) in t.b_f16.chunks_exact(t.rank).enumerate() {
                    for (r, &bits) in row.iter().enumerate() {
                        b_t[r * t.out_dim + i] = bits;
                    }
                }
                adapter.insert(name, AdapterMatrix {
                    a: DeviceBuffer::from_slice(&t.a_f16)?,
                    b_t: DeviceBuffer::from_slice(&b_t)?,
                    scale: t.scale,
                    rank: t.rank as i32,
                });
            }
            adapters.push(adapter); ranks.push(rank);
        }
        Ok((adapters,ranks))
    }

    fn projection(&self,p:&Projection)->Qwen4Projection {
        let (weights,q6)=match &p.matrix {
            Matrix::Packed(b)=>(b.as_ptr().cast(),1),
            Matrix::Plain(b)=>(b.as_ptr().cast(),0)
        };
        let mut desc = Qwen4Projection {
            weights, slots: [Qwen4ProjectionSlot::default(); 4], q6, count: 0,
            scratch: self.d_projection_scratch.as_ptr().cast_mut(),
            scratch_bytes: self.d_projection_scratch.len() * std::mem::size_of::<f32>(),
            panels: std::ptr::null(),
        };
        for (i,map) in self.adapters.iter().enumerate() {
            if let Some(t)=map.get(&p.name) {
                desc.slots[i] = Qwen4ProjectionSlot {
                    a: t.a.as_ptr(), b_t: t.b_t.as_ptr(), rank: t.rank, scale: t.scale,
                };
                desc.count=(i+1) as i32;
            }
        }
        desc
    }

    // Prefill is not captured. Prune inactive slots from the descriptor
    // without changing the base matrix algorithm or renumbering the slots.
    fn prefill_projection(&self, p: &Projection, scales: &[f32; 4]) -> Qwen4Projection {
        let mut desc = self.projection(p);
        desc.panels = self.prefill_weights.panels_for(desc.weights as usize);
        desc.count = 0;
        for (i, slot) in desc.slots.iter_mut().enumerate() {
            if scales[i] == 0.0 || slot.scale == 0.0 {
                *slot = Qwen4ProjectionSlot::default();
            } else if slot.rank > 0 {
                desc.count = (i + 1) as i32;
            }
        }
        desc
    }

    fn prefill_project(&self, p: &Projection, x: &DeviceBuffer<f32>, y: &DeviceBuffer<f32>,
                       m: i32, scales: &[f32; 4]) -> Result<()> {
        anyhow::ensure!(x.len() >= m as usize * p.cols as usize && y.len() >= m as usize * p.rows as usize,
            "projection shape mismatch");
        check_rt(unsafe {
            qwen4_project(self.prefill_projection(p, scales), x.as_ptr(), y.as_ptr().cast_mut(),
                self.d_step_params.as_ptr(), m, p.cols, p.rows, self.stream.raw())
        }, &p.name)
    }

    fn project(&self,p:&Projection,x:&DeviceBuffer<f32>,y:&DeviceBuffer<f32>,m:i32)->Result<()> {
        if x.len()<m as usize*p.cols as usize || y.len()<m as usize*p.rows as usize {bail!("projection shape mismatch");}
        check_rt(unsafe{qwen4_project(self.projection(p),x.as_ptr(),y.as_ptr() as *mut f32,self.d_step_params.as_ptr(),m,p.cols,p.rows,self.stream.raw())},&p.name)
    }

    fn load_hc(w4m: &W4mFile, prefix: &str, with_inject: bool) -> Result<GpuHcWeights> {
        let hc_norm = DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.hc_norm.weight"))?)?;
        let w_down = Matrix::load(w4m, &format!("{prefix}.input_mix_weight_down.weight"))?;
        let w_up = Matrix::load(w4m, &format!("{prefix}.input_mix_weight_up.weight"))?;
        let w_inject_f16 = if with_inject {
            let f32_vals = decode_tensor_f32(w4m, &format!("{prefix}.block_inject_weight.weight"))?;
            let f16_vals: Vec<u16> = f32_vals.into_iter().map(f32_to_f16).collect();
            Some(DeviceBuffer::from_slice(&f16_vals)?)
        } else {
            None
        };
        Ok(GpuHcWeights {
            hc_norm,
            w_down,
            w_up,
            w_inject_f16,
        })
    }

    fn shared_expert_lora_projections(&self, moe: &GpuMoeWeights) -> Option<(Qwen4Projection, Qwen4Projection, Qwen4Projection)> {
        let g = self.projection(&moe.sh_gate_w);
        let u = self.projection(&moe.sh_up_w);
        let dn = self.projection(&moe.sh_down_w);
        (g.count > 0 || u.count > 0 || dn.count > 0).then_some((g, u, dn))
    }

    fn has_shared_expert_lora(&self) -> bool {
        self.blocks.iter().any(|b| self.shared_expert_lora_projections(&b.moe).is_some())
    }

    fn load_moe(w4m: &W4mFile, layer_idx: usize, prefix: &str, offsets:Vec<Option<usize>>) -> Result<GpuMoeWeights> {
        let gate_f32 = decode_tensor_f32(w4m, &format!("{prefix}.mlp.gate.weight"))?;
        let gate_f16: Vec<u16> = gate_f32.into_iter().map(f32_to_f16).collect();
        let gate_w = DeviceBuffer::from_slice(&gate_f16)?;
        let sh_gate_w = Projection::load(w4m, &format!("{prefix}.mlp.shared_expert.gate_proj.weight"))?;
        let sh_up_w = Projection::load(w4m, &format!("{prefix}.mlp.shared_expert.up_proj.weight"))?;
        let sh_down_w = Projection::load(w4m, &format!("{prefix}.mlp.shared_expert.down_proj.weight"))?;
        let sh_gate_inp = DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.mlp.shared_expert_gate.weight"))?)?;
        let slab_ptrs=DeviceBuffer::alloc(offsets.len())?;
        let is_q4_layer = classify_layer_is_q4_dominant(w4m, layer_idx);
        Ok(GpuMoeWeights {
            gate_w,
            sh_gate_w,
            sh_up_w,
            sh_down_w,
            sh_gate_inp,
            offsets,
            slab_ptrs,
            is_q4_layer,
        })
    }

    fn load_qsa(w4m: &W4mFile, prefix: &str) -> Result<GpuQsaWeights> {
        Ok(GpuQsaWeights {
            w_q: Projection::load(w4m, &format!("{prefix}.self_attn.q_proj.weight"))?,
            w_k: Projection::load(w4m, &format!("{prefix}.self_attn.k_proj.weight"))?,
            w_v: Projection::load(w4m, &format!("{prefix}.self_attn.v_proj.weight"))?,
            w_o: Projection::load(w4m, &format!("{prefix}.self_attn.o_proj.weight"))?,
            q_norm: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.self_attn.q_norm.weight"))?)?,
            k_norm: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.self_attn.k_norm.weight"))?)?,
            idx_qk_proj: {
                let f32_vals = decode_tensor_f32(w4m, &format!("{prefix}.self_attn.indexer.index_qk_proj.weight"))?;
                let f16_vals: Vec<u16> = f32_vals.into_iter().map(f32_to_f16).collect();
                DeviceBuffer::from_slice(&f16_vals)?
            },
            idx_q_norm: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.self_attn.indexer.q_layernorm.weight"))?)?,
            idx_k_norm: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.self_attn.indexer.k_layernorm.weight"))?)?,
        })
    }

    fn load_gdn(w4m: &W4mFile, prefix: &str) -> Result<GpuGdnWeights> {
        Ok(GpuGdnWeights {
            w_qkv: Projection::load(w4m, &format!("{prefix}.linear_attn.in_proj_qkv.weight"))?,
            w_z: Projection::load(w4m, &format!("{prefix}.linear_attn.in_proj_z.weight"))?,
            w_a: Projection::load(w4m, &format!("{prefix}.linear_attn.in_proj_a.weight"))?,
            w_b: Projection::load(w4m, &format!("{prefix}.linear_attn.in_proj_b.weight"))?,
            w_out: Projection::load(w4m, &format!("{prefix}.linear_attn.out_proj.weight"))?,
            conv1d_w: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.linear_attn.conv1d.weight"))?)?,
            a_log: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.linear_attn.A_log"))?)?,
            dt_bias: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.linear_attn.dt_bias"))?)?,
            norm_w: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{prefix}.linear_attn.norm.weight"))?)?,
        })
    }

    fn alloc_qsa_kv(cfg: &Qwen4RuntimeConfig) -> Result<GpuQsaKvState> {
        let max_pooled = cfg.max_seq_len.div_ceil(cfg.qsa_compress_ratio.max(1)) * cfg.qsa_idx_dim;
        Ok(GpuQsaKvState {
            raw_idx_k_tail: DeviceBuffer::from_slice(&vec![0.0f32; cfg.qsa_compress_ratio * cfg.qsa_idx_dim + 3])?,
            pooled_k: IndexKeys::Main(DeviceBuffer::from_slice(&vec![0u16; max_pooled])?),
        })
    }

    fn alloc_iso_qsa_kv(cfg: &Qwen4RuntimeConfig) -> Result<GpuQsaKvState> {
        let max_pooled = cfg.max_seq_len.div_ceil(cfg.qsa_compress_ratio.max(1)) * cfg.qsa_idx_dim;
        Ok(GpuQsaKvState {
            raw_idx_k_tail: DeviceBuffer::from_slice(&vec![0.0f32; cfg.qsa_compress_ratio * cfg.qsa_idx_dim + 3])?,
            pooled_k: IndexKeys::Isolated(VmmPool::reserve(0, max_pooled * std::mem::size_of::<u16>())?),
        })
    }

    fn build_gpu_router_calibration(
        task_index_map: &HashMap<String, usize>,
        num_total_layers: usize,
        cal: &crate::w4m::RouterCalibrationTable,
    ) -> Result<(Option<DeviceBuffer<f32>>, Option<DeviceBuffer<f32>>)> {
        if cal.is_empty() || task_index_map.is_empty() {
            return Ok((None, None));
        }
        let n_tasks = task_index_map.len();
        let total = n_tasks * num_total_layers;
        let d_temp = if !cal.task_router_temp.is_empty() {
            let mut flat = vec![1.0f32; total];
            for (name, &idx) in task_index_map {
                let tid = crate::w4m::TaskId(name.clone());
                if let Some(vals) = cal.task_router_temp.get(&tid) {
                    if vals.len() != num_total_layers {
                        bail!(
                            "router_temp len {} != num_total_layers {num_total_layers} for task '{name}'",
                            vals.len()
                        );
                    }
                    flat[idx * num_total_layers..(idx + 1) * num_total_layers].copy_from_slice(vals);
                }
            }
            Some(DeviceBuffer::from_slice(&flat)?)
        } else {
            None
        };
        let d_scale = if !cal.task_routed_scale.is_empty() {
            let mut flat = vec![1.0f32; total];
            for (name, &idx) in task_index_map {
                let tid = crate::w4m::TaskId(name.clone());
                if let Some(vals) = cal.task_routed_scale.get(&tid) {
                    if vals.len() != num_total_layers {
                        bail!(
                            "routed_scale len {} != num_total_layers {num_total_layers} for task '{name}'",
                            vals.len()
                        );
                    }
                    flat[idx * num_total_layers..(idx + 1) * num_total_layers].copy_from_slice(vals);
                }
            }
            Some(DeviceBuffer::from_slice(&flat)?)
        } else {
            None
        };
        Ok((d_temp, d_scale))
    }

    fn build_gpu_task_tables(
        union_plan: &ActiveUnionPlan,
        num_experts: usize,
    ) -> Result<(HashMap<String, usize>, DeviceBuffer<u64>, Option<DeviceBuffer<u16>>)> {
        let num_total_layers = union_plan.num_layers();
        let mut task_index_map = HashMap::new();
        let mut flat_masks = Vec::new();
        let has_bias = !union_plan.task_router_bias.is_empty();
        let mut flat_bias = if has_bias {
            Vec::with_capacity(union_plan.task_bitmasks.len() * num_total_layers * num_experts)
        } else {
            Vec::new()
        };
        for (tid, bms) in &union_plan.task_bitmasks {
            let idx = task_index_map.len();
            task_index_map.insert(tid.0.clone(), idx);
            for l in 0..num_total_layers {
                flat_masks.extend_from_slice(&bms[l]);
            }
            if has_bias {
                if let Some(bias) = union_plan.task_router_bias.get(tid) {
                    for l in 0..num_total_layers {
                        flat_bias.extend_from_slice(&bias[l][..num_experts]);
                    }
                } else {
                    flat_bias.resize(flat_bias.len() + num_total_layers * num_experts, 0u16);
                }
            }
        }
        if flat_masks.is_empty() {
            task_index_map.insert("default".to_string(), 0);
            flat_masks.resize(num_total_layers * 4, u64::MAX);
        }
        let d_task_masks = DeviceBuffer::from_slice(&flat_masks)?;
        let d_router_bias = if has_bias && !flat_bias.is_empty() {
            Some(DeviceBuffer::from_slice(&flat_bias)?)
        } else {
            None
        };
        Ok((task_index_map, d_task_masks, d_router_bias))
    }

    pub fn load_from_w4m(
        w4m_path: impl AsRef<Path>,
        ple_companion_path: Option<&Path>,
        union_plan: &ActiveUnionPlan,
        cvec_path: Option<&Path>,
        lora_paths: &[&Path],
        max_seq_len: usize,
    ) -> Result<Self> {
        Self::load_from_w4m_with_game_plan(
            w4m_path,
            ple_companion_path,
            union_plan,
            None,
            cvec_path,
            lora_paths,
            max_seq_len,
        )
    }

    /// Load a Qwen4 model with an optional strictly nested Game mask pack (`Game subset of Daily`).
    /// When provided, 100% of `game_plan`'s non-uniform trunk experts are placed contiguously
    /// in Tier 0 (2 MiB VMM-aligned) and its masks + FP16 `router_bias` are pre-staged on GPU
    /// so `set_game(true)` switches in O(1) with ZERO PCIe cold misses and ZERO GameCache LRU overhead.
    pub fn load_from_w4m_with_game_plan(
        w4m_path: impl AsRef<Path>,
        ple_companion_path: Option<&Path>,
        union_plan: &ActiveUnionPlan,
        game_plan: Option<&ActiveUnionPlan>,
        cvec_path: Option<&Path>,
        lora_paths: &[&Path],
        max_seq_len: usize,
    ) -> Result<Self> {
        Self::load_opened_w4m(
            W4mFile::open(w4m_path)?, ple_companion_path, union_plan, game_plan,
            cvec_path, lora_paths, max_seq_len, false, true,
        )
    }

    /// Consume the same validated mapping used for the tokenizer and mask digest.
    /// Vision has independent host weights and can be decoded during GPU initialization.
    #[allow(clippy::too_many_arguments)]
    pub fn load_opened_w4m(
        w4m: W4mFile,
        ple_companion_path: Option<&Path>,
        union_plan: &ActiveUnionPlan,
        game_plan: Option<&ActiveUnionPlan>,
        cvec_path: Option<&Path>,
        lora_paths: &[&Path],
        max_seq_len: usize,
        initial_game: bool,
        with_vision: bool,
    ) -> Result<Self> {
        w4m.verify_header_blake3()?;
        let mut runner = std::thread::scope(|scope| -> Result<Self> {
            let vision = with_vision.then(|| scope.spawn(|| crate::vision::VisionCache::load(&w4m)));
            let mut runner = Self::load_trunk(
                &w4m, ple_companion_path, union_plan, game_plan,
                cvec_path, lora_paths, max_seq_len, initial_game,
            )?;
            if let Some(vision) = vision {
                let loaded = vision.join().map_err(|_| anyhow::anyhow!("vision loader panicked"))??;
                if let Some((weights, cache)) = loaded {
                    runner.vit_weights = Some(weights);
                    runner.vision_cache = cache;
                }
            }
            Ok(runner)
        })?;
        runner.tokenizer_config_json = w4m.config_json;
        Ok(runner)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_trunk(
        w4m: &W4mFile,
        ple_companion_path: Option<&Path>,
        union_plan: &ActiveUnionPlan,
        game_plan: Option<&ActiveUnionPlan>,
        cvec_path: Option<&Path>,
        lora_paths: &[&Path],
        max_seq_len: usize,
        initial_game: bool,
    ) -> Result<Self> {
        crate::cuda_ffi::init_cuda_device(0)?;
        if w4m.header.num_layers==0 || w4m.header.num_layers>w4m.header.num_total_moe_layers {bail!("invalid trunk depth");}
        let cfg = Qwen4RuntimeConfig::from_w4m(w4m, max_seq_len);
        if cfg.layer_is_qsa.len()!=cfg.num_layers || cfg.hc_count!=4 || cfg.gdn_nv!=cfg.gdn_nk.saturating_mul(2)
            || cfg.qsa_kv_heads==0 || cfg.qsa_heads%cfg.qsa_kv_heads!=0 || cfg.qsa_head_dim>256
            || cfg.qsa_idx_dim==0 || cfg.qsa_idx_dim>256
            || cfg.qsa_idx_dim<cfg.rotary_dim || cfg.qsa_compress_ratio!=4 || cfg.qsa_budget<4
            || cfg.top_k>cfg.num_experts || cfg.top_k>8 || cfg.ple_n_heads!=16 || cfg.ple_head_dim%32!=0
            || cfg.hidden_size>2048 || cfg.moe_intermediate>512 || cfg.vocab_size>248320 || cfg.vocab_size==0
            || [cfg.qsa_heads,cfg.qsa_idx_heads,cfg.qsa_idx_dim,cfg.qsa_head_dim,cfg.gdn_nk,cfg.gdn_d,cfg.hc_lr,cfg.ple_head_dim,cfg.hidden_size,cfg.moe_intermediate,cfg.top_k,cfg.qsa_budget].iter().any(|&n| !(1..=2048).contains(&n))
            || !(1..=135168).contains(&max_seq_len) || union_plan.task_bitmasks.is_empty() {bail!("invalid Qwen4 dimensions or empty task masks");}
        let cvec = cvec_path
            .map(|path| read_w4cv_auto(path, Some((cfg.hidden_size, w4m.header.header_blake3))))
            .transpose()?;
        let stream = CudaStream::new_non_blocking()?;

        let mut embed_table=PinnedMappedBuffer::alloc(cfg.vocab_size*cfg.hidden_size)?;
        let embed = w4m.tensor_desc("model.language_model.embed_tokens.weight")
            .context("missing token embeddings")?;
        decode_dense_into(w4m.tensor_bytes(embed)?, WeightCodec::from_u16(embed.codec)?,
            embed_table.as_mut_slice())?;
        let lm_head = Projection::load(w4m, "lm_head.weight")?;
        let final_mixer = Self::load_hc(w4m, "model.language_model.hyper_connection_mixer", false)?;
        let cb_raw = w4m.codebooks_bytes()?;
        let codebooks_lut = DeviceBuffer::from_slice(cb_raw)?;

        let row_bytes=(cfg.layer_is_qsa.iter().filter(|&&q|q).count()+usize::from(cfg.has_mtp)).max(1)*cfg.qsa_kv_heads*cfg.qsa_head_dim*4;
        // Reserve addresses only. Branch rows and index keys are committed on demand.
        let kv_rows = DeviceBuffer::alloc(max_seq_len * 2)?;
        let branch_kv_rows = DeviceBuffer::alloc(max_seq_len)?;
        let branch_kv_buf = VmmPool::reserve(0, max_seq_len.checked_mul(row_bytes).context("branch KV size")?)?;
        let vision_override=DeviceBuffer::alloc(3*cfg.hidden_size)?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let mut gdn_states = Vec::new();
        let mut gdn_convs = Vec::new();
        let mut gdn_layer_to_state_idx = Vec::with_capacity(cfg.num_layers);
        let mut qsa_kv_states = Vec::new();
        let mut iso_qsa_kv_states = Vec::new();
        let mut qsa_layer_to_kv_idx = Vec::with_capacity(cfg.num_layers);

        let gdn_c_dim = (2 * cfg.gdn_nk + cfg.gdn_nv) * cfg.gdn_d;
        for l in 0..cfg.num_layers {
            let p = format!("model.language_model.layers.{l}");
            let attn_hc = Self::load_hc(w4m, &format!("{p}.attn_hyper_connection"), true)?;
            let attn = if cfg.layer_is_qsa[l] {
                let kv_idx = qsa_kv_states.len();
                qsa_kv_states.push(Self::alloc_qsa_kv(&cfg)?);
                iso_qsa_kv_states.push(Self::alloc_iso_qsa_kv(&cfg)?);
                qsa_layer_to_kv_idx.push(Some(kv_idx));
                gdn_layer_to_state_idx.push(None);
                GpuAttnLayer::Qsa(Self::load_qsa(w4m, &p)?)
            } else {
                let s_idx = gdn_states.len();
                gdn_states.push(DeviceBuffer::from_slice(&vec![0.0f32; cfg.gdn_nv * cfg.gdn_d * cfg.gdn_d])?);
                gdn_convs.push(DeviceBuffer::from_slice(&vec![0.0f32; gdn_c_dim * 3])?);
                gdn_layer_to_state_idx.push(Some(s_idx));
                qsa_layer_to_kv_idx.push(None);
                GpuAttnLayer::Gdn(Self::load_gdn(w4m, &p)?)
            };
            let mlp_hc = Self::load_hc(w4m, &format!("{p}.mlp_hyper_connection"), true)?;
            let moe = Self::load_moe(w4m, l, &p, vec![None; cfg.num_experts])?;
            blocks.push(GpuBlock {
                attn_hc,
                attn,
                mlp_hc,
                moe,
            });
        }

        // Layer-1 PLE weights & mmap ring
        let ple_prefix = format!("model.language_model.layers.{}.ple", cfg.ple_layer_idx);
        let (ple_weights, ple_ring, ple_conv_hist) = if w4m.tensor_desc(&format!("{ple_prefix}.key_proj.weight")).is_some() {
            let pw = GpuPleWeights {
                w_key: Matrix::load(w4m, &format!("{ple_prefix}.key_proj.weight"))?,
                w_value: Matrix::load(w4m, &format!("{ple_prefix}.value_proj.weight"))?,
                norm_key: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{ple_prefix}.norm_key.weight"))?)?,
                norm_query: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{ple_prefix}.norm_query.weight"))?)?,
                norm_conv: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{ple_prefix}.norm_conv.weight"))?)?,
                conv1d_w: DeviceBuffer::from_slice(&decode_tensor_f32(w4m, &format!("{ple_prefix}.conv1d.weight"))?)?,
            };
            let src = if let Some(pp) = ple_companion_path {
                Some(PleMmapSource::open_companion(pp)?)
            } else if w4m.header.ple_bytes > 0 && w4m.header.ple_offset > 0 {
                Some(PleMmapSource::open_inline(
                    &w4m.source_path,
                    w4m.header.ple_offset,
                    w4m.header.ple_bytes,
                )?)
            } else {
                None
            };
            let src=src.context("PLE weights require inline or companion table")?;
            let len=w4m.header.ple_bytes;
            if len>0 {
                if !(src.byte_len() as u64 == len || src.byte_len() as u64 == crate::w4m::align_up_u64(len,4096)) {
                    bail!("PLE table length mismatch: got {} B, expected {len} B", src.byte_len());
                }
            } else {
                let expected_rows = w4m.header.ple_head_offsets
                    .iter()
                    .zip(&w4m.header.ple_head_vocab_sizes)
                    .take(cfg.ple_n_heads)
                    .map(|(&off, &voc)| off.saturating_add(voc))
                    .max()
                    .unwrap_or(0);
                let ple_row_bytes = (cfg.ple_head_dim as u64 / 32)
                    .checked_mul(crate::codec::Q8_0_BLOCK_BYTES as u64)
                    .context("PLE row bytes overflow")?;
                let expected_bytes = expected_rows
                    .checked_mul(ple_row_bytes)
                    .context("PLE expected bytes overflow")?;
                if expected_bytes == 0 || (src.byte_len() as u64) < expected_bytes {
                    bail!(
                        "PLE companion table length mismatch: got {} B, expected >= {expected_bytes} B ({expected_rows} rows x {ple_row_bytes} B)",
                        src.byte_len()
                    );
                }
            }
            let mut ring = PleStagingRing::new(Some(src), PLE_PREFILL_SLOT_BYTES)?;
            ring.start_warmup();
            let hc_dim = cfg.hc_count * cfg.hidden_size;
            let hist = DeviceBuffer::from_slice(&vec![0.0f32; hc_dim * 3 * cfg.ple_dilation])?;
            (Some(pw), Some(ring), Some(hist))
        } else {
            (None, None, None)
        };

        // Optional blk.40 MTP
        let (mtp_hnorm, mtp_enorm, mtp_eh_proj, mut mtp_block, mtp_final_mixer, mtp_qsa_kv) =
            if cfg.has_mtp && w4m.tensor_desc("mtp.pre_fc_norm_hidden.weight").is_some() {
                let hnorm = DeviceBuffer::from_slice(&decode_tensor_f32(w4m, "mtp.pre_fc_norm_hidden.weight")?)?;
                let enorm = DeviceBuffer::from_slice(&decode_tensor_f32(w4m, "mtp.pre_fc_norm_embedding.weight")?)?;
                let fc_e = decode_tensor_f32(w4m, "mtp.fc_embedding.weight")?;
                let fc_h = decode_tensor_f32(w4m, "mtp.fc_hidden.weight")?;
                let d = cfg.hidden_size;
                let mut eh = vec![0.0f32; d * 2 * d];
                for r in 0..d {
                    eh[r * 2 * d..r * 2 * d + d].copy_from_slice(&fc_e[r * d..(r + 1) * d]);
                    eh[r * 2 * d + d..r * 2 * d + 2 * d].copy_from_slice(&fc_h[r * d..(r + 1) * d]);
                }
                let eh_buf = DeviceBuffer::from_slice(&eh)?;
                let mp = "mtp.layers.0";
                let attn_hc = Self::load_hc(w4m, &format!("{mp}.attn_hyper_connection"), true)?;
                let attn = GpuAttnLayer::Qsa(Self::load_qsa(w4m, mp)?);
                let mlp_hc = Self::load_hc(w4m, &format!("{mp}.mlp_hyper_connection"), true)?;
                let moe = Self::load_moe(w4m, cfg.num_layers, mp, vec![None; cfg.num_experts])?;
                let mb = GpuBlock {
                    attn_hc,
                    attn,
                    mlp_hc,
                    moe,
                };
                let mfm = Self::load_hc(w4m, "mtp.hyper_connection_mixer", false)?;
                let mkv = Self::alloc_qsa_kv(&cfg)?;
                (Some(hnorm), Some(enorm), Some(eh_buf), Some(mb), Some(mfm), Some(mkv))
            } else {
                (None, None, None, None, None, None)
            };

        // Flatten task masks, optional FP16 router_bias, and optional 82-scalar (tau_l, beta_l) onto GPU
        let (task_index_map, d_task_masks, d_router_bias) =
            Self::build_gpu_task_tables(union_plan, cfg.num_experts)?;
        let (d_router_temp, d_routed_scale) =
            if let Some(cal) = resolve_plan_router_calibration(Some(w4m), union_plan)? {
                Self::build_gpu_router_calibration(&task_index_map, union_plan.num_layers(), &cal)?
            } else {
                (None, None)
            };

        // Optional .w4cv control vector table (auto-dispatches v1 linear vs v2 angular/GCAD)
        let cvec_layers = cfg.cvec_end_inclusive - cfg.cvec_start_layer + 1;
        let (d_cvec_f16, pending_cvec_v2) = match cvec {
            Some(LoadedCvecAsset::V1(data)) => (Some(DeviceBuffer::from_slice(&data)?), None),
            Some(LoadedCvecAsset::V2(bundle)) => (None, Some(bundle)),
            None => (None, None),
        };
        let d_cvec_deltas = DeviceBuffer::from_slice(&vec![0.0f32; cvec_layers * cfg.hidden_size])?;

        let (adapters,lora_ranks)=Self::load_adapters(w4m,lora_paths)?;
        let max_m = 3usize;
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        let ple_decode_cap = max_m * cfg.ple_n_heads;
        let ple_step_bytes = ple_decode_cap * (cfg.ple_head_dim / 32) * crate::codec::Q8_0_BLOCK_BYTES;
        let ple_alloc = ple_step_bytes.max(64);
        let h_ple_staged_q8 = [
            UploadSlot::<u8>::new(ple_alloc)?,
            UploadSlot::<u8>::new(ple_alloc)?,
            UploadSlot::<u8>::new(ple_alloc)?,
        ];
        let d_ple_staged_q8 = DeviceBuffer::<u8>::alloc(ple_alloc)?;
        let d_snap_allocated = !initial_game;
        let allocate_shadow = |s: &DeviceBuffer<f32>| DeviceBuffer::alloc(s.len());
        let (d_snap_res_hc, d_snap_gdn_states, d_snap_gdn_convs, d_snap_ple_hist,
             d_snap_qsa_tails, d_snap_mtp_tail, d_snap_logits) = if initial_game {
            (None, Vec::new(), Vec::new(), None, Vec::new(), None, None)
        } else {
            (
                Some(DeviceBuffer::<f32>::alloc(max_m * hc_dim)?),
                DeviceBuffer::matching_group(gdn_states.iter())?,
                DeviceBuffer::matching_group(gdn_convs.iter())?,
                ple_conv_hist.as_ref().map(allocate_shadow).transpose()?,
                DeviceBuffer::matching_group(qsa_kv_states.iter().map(|q| &q.raw_idx_k_tail))?,
                mtp_qsa_kv.as_ref().map(|q| allocate_shadow(&q.raw_idx_k_tail)).transpose()?,
                Some(DeviceBuffer::<f32>::alloc(cfg.vocab_size)?),
            )
        };
        let cublas = CublasHandle::new()?;
        let d_step_params = DeviceBuffer::from_slice(&[Qwen4StepParams::default()])?;
        let d_sample_id = DeviceBuffer::<i32>::alloc(4)?;
        let h_sample_id = PinnedMappedBuffer::<i32>::alloc(4)?;
        let d_sample_scratch = DeviceBuffer::<u32>::alloc(3 * SAMPLE_WORDS)?;
        let d_argmax_scratch = DeviceBuffer::<u32>::alloc(512)?;
        let telemetry = telemetry::TelemetryBuffer::new(cfg.vocab_size)?;
        let d_sample_mask = DeviceBuffer::<u64>::alloc((cfg.vocab_size + 63) / 64)?;
        let d_latb_mask = DeviceBuffer::<u64>::alloc((cfg.vocab_size + 63) / 64)?;
        let h_latb_mask = UploadSlot::new(d_latb_mask.len())?;
        let d_history_mask = DeviceBuffer::<u64>::alloc((cfg.vocab_size + 63) / 64)?;
        let d_dry_ids = DeviceBuffer::<i32>::alloc(256)?;
        let d_dry_vals = DeviceBuffer::<f32>::alloc(256)?;
        let d_res_hc = DeviceBuffer::alloc(max_m * hc_dim)?;
        let d_mixed = DeviceBuffer::alloc(max_m * cfg.hidden_size)?;
        let d_inject = DeviceBuffer::alloc(max_m * cfg.hc_count)?;
        let d_block_out = DeviceBuffer::alloc(max_m * cfg.hidden_size)?;
        let d_ple_emb = DeviceBuffer::from_slice(&vec![0.0f32; max_m * cfg.ple_n_heads * cfg.ple_head_dim])?;
        let d_ple_res_tmp = DeviceBuffer::alloc(max_m * hc_dim)?;
        let d_router_ids = DeviceBuffer::alloc(max_m * cfg.top_k)?;
        let d_router_w = DeviceBuffer::alloc(max_m * cfg.top_k)?;
        let d_logits = DeviceBuffer::alloc(max_m * cfg.vocab_size)?;
        let d_mtp_emb = DeviceBuffer::alloc(max_m * cfg.hidden_size)?;
        let d_mtp_hc = DeviceBuffer::alloc(max_m * hc_dim)?;
        let d_mtp_logits = DeviceBuffer::alloc(cfg.vocab_size)?;
        let gdn_v_dim = cfg.gdn_nv * cfg.gdn_d;
        let d_ws_qsa = DeviceBuffer::alloc(
            2 * ((3*cfg.qsa_heads+2*cfg.qsa_kv_heads)*cfg.qsa_head_dim
            + (cfg.qsa_idx_heads+1)*cfg.qsa_idx_dim)
            + (cfg.max_seq_len+cfg.qsa_budget)/cfg.qsa_compress_ratio)?;
        let d_ws_hc_xn = DeviceBuffer::alloc(max_m * hc_dim)?;
        let d_ws_hc_lo = DeviceBuffer::alloc(max_m * cfg.hc_lr)?;
        let d_ws_ple_gated = DeviceBuffer::alloc(max_m * hc_dim)?;
        let d_ws_ple_normed = DeviceBuffer::alloc(max_m * hc_dim)?;
        let d_ws_gdn_qkv = DeviceBuffer::alloc(max_m * gdn_c_dim)?;
        let d_ws_gdn_conv = DeviceBuffer::alloc(max_m * gdn_c_dim)?;
        let d_ws_gdn_z = DeviceBuffer::alloc(max_m * gdn_v_dim)?;
        let d_ws_gdn_a = DeviceBuffer::alloc(max_m * cfg.gdn_nv)?;
        let d_ws_gdn_b = DeviceBuffer::alloc(max_m * cfg.gdn_nv)?;
        let d_ws_gdn_gated = DeviceBuffer::alloc(max_m * gdn_v_dim)?;
        let d_moe_h_act = DeviceBuffer::alloc(max_m * cfg.top_k * 2 * cfg.moe_intermediate)?;
        let d_moe_y_tmp = DeviceBuffer::alloc(max_m * cfg.top_k * cfg.hidden_size)?;
        let d_sh_gate = DeviceBuffer::alloc(max_m * cfg.moe_intermediate)?;
        let d_sh_up = DeviceBuffer::alloc(max_m * cfg.moe_intermediate)?;
        let d_sh_down = DeviceBuffer::alloc(max_m * cfg.hidden_size)?;
        let d_sh_scale = DeviceBuffer::alloc(max_m)?;
        let d_router_logits = DeviceBuffer::alloc(max_m * cfg.num_experts)?;
        let d_router_done = DeviceBuffer::from_slice(&vec![0i32; max_m])?;
        let moe_staging_stride = w4m.layer_max_slab_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(256) as usize;
        let moe_staging_stride = crate::w4m::align_up_usize(moe_staging_stride.max(256), 256);
        anyhow::ensure!(w4m.expert_index.iter().all(|e| e.byte_len as usize <= moe_staging_stride),
            "compressed expert exceeds the staging stride");
        let d_moe_staging = DeviceBuffer::<u8>::alloc(cfg.top_k * moe_staging_stride)?;
        let moe_unpack_stride = unsafe {
            let s40 = qwen4_fixed_slab_bytes(40, cfg.hidden_size as i32, cfg.moe_intermediate as i32);
            let s41 = qwen4_fixed_slab_bytes(41, cfg.hidden_size as i32, cfg.moe_intermediate as i32);
            s40.max(s41).max(256)
        };
        let d_moe_unpack_scratch = DeviceBuffer::<u8>::alloc(cfg.top_k * moe_unpack_stride)?;
        let qd_max = (cfg.qsa_heads * cfg.qsa_head_dim).max(cfg.hidden_size);
        let d_x_q8 = DeviceBuffer::<u8>::alloc(max_m * (qd_max / 32) * 40)?;
        // Prefill reuses the input tile for ranks. Decode produces
        // Q8_1 activations and up to four matrices of ranks concurrently.
        let max_input = qd_max.max(gdn_v_dim).max(cfg.moe_intermediate);
        let q8_words = max_input.div_ceil(32) * 10;
        let panel_words = PREFILL_TILE_TOKENS * q8_words.max(4 * 64);
        let group_words = max_m * (q8_words + 4 * 4 * 64);
        let d_projection_scratch = DeviceBuffer::alloc(panel_words.max(group_words))?;
        let d_hc_xn_q8 = DeviceBuffer::<u8>::alloc(max_m * cfg.hc_count * (cfg.hidden_size / 32) * 40)?;
        let d_moe_h_q8 = DeviceBuffer::<u8>::alloc(max_m * cfg.top_k * (cfg.moe_intermediate / 32) * 40)?;
        let d_gdn_o_raw = DeviceBuffer::<f32>::alloc(max_m * gdn_v_dim)?;
        let d_gdn_q8 = DeviceBuffer::<u8>::alloc(max_m * (gdn_v_dim.max(qd_max) / 32) * 40)?;
        let d_qsa_split_ws = DeviceBuffer::<f32>::alloc(8 * cfg.qsa_heads * ((cfg.qsa_head_dim + 5) & !3))?;
        let slab_sizes_u32: Vec<u32> = w4m.expert_index.iter().map(|e| e.byte_len).collect();
        let d_slab_sizes = DeviceBuffer::from_slice(&slab_sizes_u32)?;
        let d_effective_ptrs = DeviceBuffer::<u64>::alloc(cfg.top_k)?;

        // Reserve full max_seq_len KV virtual address space, but initially physically map ONLY
        // 16K in Daily (~352 MiB) / 8K in Game (~176 MiB) and grow on demand in 2 MiB VMM steps!
        let max_kv_reserved = max_seq_len * row_bytes;
        let daily_init_kv_tokens = max_seq_len.min(DAILY_INITIAL_KV_TOKENS);
        let daily_init_kv_bytes = crate::vmm::align_up_chunk(daily_init_kv_tokens * row_bytes, VMM_CHUNK_BYTES).min(crate::vmm::align_up_chunk(max_kv_reserved, VMM_CHUNK_BYTES));
        let game_init_kv_tokens = max_seq_len.min(GAME_INITIAL_KV_TOKENS);
        let game_init_kv_bytes = crate::vmm::align_up_chunk(game_init_kv_tokens * row_bytes, VMM_CHUNK_BYTES).min(crate::vmm::align_up_chunk(max_kv_reserved, VMM_CHUNK_BYTES));
        let static_three_tier = resolve_static_three_tier_plan(w4m, union_plan)?;
        let use_promoe_game = game_plan.is_none();
        let game_lru_bytes: usize = if use_promoe_game {
            0
        } else {
            w4m.layer_max_slab_bytes[..cfg.num_layers]
                .iter()
                .map(|&s| (s as usize) * GAME_LRU_SLOTS)
                .sum()
        };
        let has_three_tier_offload = static_three_tier
            .pinned_ram_offload_masks
            .iter()
            .any(|m| *m != [0u64; 4]);
        let promoe_staging_bytes = promoe_staging_budget_bytes(
            cfg.top_k,
            &w4m.layer_max_slab_bytes[..cfg.num_layers],
            has_three_tier_offload || use_promoe_game,
        );
        let (free_after_dense, total_vram) = VmmPool::query_vram_info()?;
        let local = crate::vram_guard::query_dxgi_video_memory_info();
        let daily_expert_budget = daily_residency(free_after_dense, 0, local)
            .saturating_sub(daily_init_kv_bytes)
            .saturating_sub(if has_three_tier_offload { promoe_staging_bytes } else { 0 });
        let game_min_free = game_min_free_bytes(total_vram);
        let game_expert_budget = free_after_dense
            .saturating_sub(game_init_kv_bytes)
            .saturating_sub(game_lru_bytes)
            .saturating_sub(promoe_staging_bytes)
            .saturating_sub(game_min_free);
        let mut layout = Self::expert_layout_tiered(w4m, union_plan, game_plan, daily_expert_budget, game_expert_budget)?;
        let inactive_task_tables = if layout.game_nested_active {
            let gp = game_plan.expect("game_nested_active implies game_plan is Some");
            let (g_tasks, g_masks, g_bias) = Self::build_gpu_task_tables(gp, cfg.num_experts)?;
            let (g_temp, g_scale) =
                if let Some(cal) = resolve_plan_router_calibration(Some(w4m), gp)? {
                    Self::build_gpu_router_calibration(&g_tasks, gp.num_layers(), &cal)?
                } else {
                    (None, None)
                };
            Some(TaskMaskGpuTables {
                task_index_map: g_tasks,
                d_task_masks: g_masks,
                d_router_bias: g_bias,
                d_router_temp: g_temp,
                d_routed_scale: g_scale,
            })
        } else {
            None
        };
        let mut host_expert_mirror = PinnedMappedBuffer::<u8>::alloc(layout.total_expert_bytes.max(256))?;
        Self::stage_experts_to_mirror(w4m, &layout.mirror_offsets, &mut host_expert_mirror)?;

        // Group adjacent physical pages on a common alignment of the
        // Daily, Game and full-context boundaries. This preserves their
        // exact byte counts while retiring fewer handles on WDDM.
        let boundaries = daily_init_kv_bytes | game_init_kv_bytes
            | crate::vmm::align_up_chunk(max_kv_reserved, VMM_CHUNK_BYTES);
        let kv_granularity = (boundaries & boundaries.wrapping_neg()).max(VMM_CHUNK_BYTES);
        let mut memory = crate::vram_guard::VramGuard::with_kv_granularity(
            0, layout.vram_reserved_bytes.max(VMM_CHUNK_BYTES), max_kv_reserved,
            VMM_CHUNK_BYTES, kv_granularity,
        )?;
        // Staging the pinned mirror can change WDDM's local budget. Re-read
        // both counters with the live KV pages present before assigning hot slabs.
        let initial_kv = if initial_game { game_init_kv_bytes } else { daily_init_kv_bytes };
        memory.kv_pool.resize_mapped(initial_kv)?;
        let (free, _) = VmmPool::query_vram_info()?;
        let staged = crate::vram_guard::query_dxgi_video_memory_info();
        let remaining = daily_residency(free, 0, staged);
        let (daily_mapped, game_mapped_init) = layout.plan_mapping(
            &mut memory.expert_pool,
            daily_expert_budget.min(remaining.saturating_sub(daily_init_kv_bytes.saturating_sub(initial_kv))),
            game_expert_budget,
        )?;
        // Map and unpack the selected tier once. Preserve the complete compressed
        // mirror so a later switch to Daily can populate the remaining slabs.
        let desired = if initial_game { game_mapped_init } else { daily_mapped };
        let initial_hot = layout.populate(&mut memory.expert_pool, desired, |base, start, end| {
            Self::upload_fixed_experts_from_mirror(
                &layout.offsets,
                &layout.mirror_offsets,
                &layout.aligned_lens,
                &layout.mirror_aligned_lens,
                &host_expert_mirror,
                &d_moe_staging,
                &d_moe_unpack_scratch,
                base,
                start,
                end,
                codebooks_lut.as_ptr(),
                cfg.hidden_size,
                cfg.moe_intermediate,
                &stream,
            )
        })?;
        for (l, blk) in blocks.iter_mut().enumerate() {
            blk.moe.offsets = std::mem::take(&mut layout.offsets[l]);
        }
        if let Some(mb) = mtp_block.as_mut() {
            mb.moe.offsets = std::mem::take(&mut layout.offsets[cfg.num_layers]);
        }

        let vis_toks = crate::vision::VisionSpecialTokens::from_w4m(&w4m.header, &w4m.config_json);
        let top_k_slots = cfg.top_k;
        let three_tier_plan = Some(static_three_tier);
        let last_gdn_group_layers = cfg
            .layer_is_qsa
            .iter()
            .rposition(|&is_qsa| is_qsa)
            .map(|last_qsa| {
                let mut count = 0usize;
                let mut l = last_qsa;
                while l > 0 {
                    l -= 1;
                    if cfg.layer_is_qsa[l] {
                        break;
                    }
                    count += 1;
                }
                count.max(1)
            })
            .unwrap_or(1);
        let w4m_router_calibration =
            crate::w4m::RouterCalibrationTable::from_w4m_for_plan(w4m, union_plan)?;
        let mut runner=Self {
            cfg,
            stream,
            image_ids:[vis_toks.vision_start, vis_toks.image_pad, vis_toks.vision_end],
            base_digest:w4m.header.header_blake3,
            game_cache:None,
            promoe_planner: crate::dma_pipeline::ProMoEDoubleBufferPlanner::new(top_k_slots),
            promoe_offload: None,
            three_tier_plan,
            runtime_three_tier_plan: None,
            host_expert_mirror,
            strides:w4m.layer_max_slab_bytes,
            slab_sizes:w4m.expert_index.iter().map(|e|e.byte_len as usize).collect(),
            aligned_lens:layout.aligned_lens,
            mirror_offsets:layout.mirror_offsets,
            mirror_aligned_lens:layout.mirror_aligned_lens,
            memory,
            active_hot_bytes: initial_hot,
            game_hot_bytes:game_mapped_init,
            daily_hot_bytes:daily_mapped,
            total_expert_bytes:layout.total_expert_bytes,
            daily_hot_per_layer:layout.daily_hot_per_layer,
            game_hot_per_layer:layout.game_hot_per_layer,
            total_union_experts:layout.total_union_experts,
            game_lru_slots:GAME_LRU_SLOTS,
            last_game_dma_stats:DmaFeederStats::default(),
            last_game_timeouts:0,
            tokenizer_config_json: serde_json::Value::Null,
            row_bytes,kv_rows,branch_kv_rows,branch_kv_buf,branch_fork_pos:None,game:false,
            game_nested_plan_active: layout.game_nested_active,
            prefill_workspace: PrefillWorkspace::default(),
            prefill_weights: prefill::PrefillWeights::default(),
            checkpoint_epoch: std::sync::Arc::new(()),
            isolated_state: None,
            task_prefix: None,
            aux_asset_epoch: 0,
            aux_prefix_cache: AuxPrefixTable::new(
                AUX_PREFIX_CACHE_MAX_ENTRIES,
                AUX_PREFIX_CACHE_MAX_BYTES,
            ),
            aux_prefix_hits: 0,
            branch_resizes: 0,
            branch_reused: 0,
            game_nested_resident: false,
            inactive_task_tables,
            isolated:false,branching:false,branch_in_use:false,mtp_pos:0,mtp_history_valid:false,mtp_pending_kv:None,last_logits_valid:false,poisoned:None,rope_pos:0,
            embed_table,
            lm_head,
            final_mixer,
            codebooks_lut,
            blocks,
            ple_weights,
            ple_ring,
            h_ple_staged_q8,
            d_ple_staged_q8,
            ple_row_ids: Vec::with_capacity(ple_decode_cap),
            last_staged_ple_rows: Vec::with_capacity(ple_decode_cap),
            ple_multipliers: w4m.header.ple_multipliers,
            ple_head_offsets: w4m.header.ple_head_offsets,
            ple_head_vocab_sizes: w4m.header.ple_head_vocab_sizes,
            ple_eos_token_id: w4m.header.ple_eos_token_id,
            mtp_hnorm,
            mtp_enorm,
            mtp_eh_proj,
            mtp_block,
            mtp_final_mixer,
            vit_weights: None,
            vision_cache: crate::vision::VisionCache::default(),
            task_index_map,
            d_task_masks,
            d_router_bias,
            d_router_temp,
            d_routed_scale,
            w4m_router_calibration,
            router_stats: None,
            d_cvec_f16,
            d_cvec_deltas,
            arch7: crate::arch7_seka::Arch7RuntimeState::default(),
            last_gdn_surprise_drift_bits: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(
                0.0f32.to_bits(),
            )),
            last_gdn_group_layers,
            adapters,
            lora_ranks,
            gdn_states,
            gdn_convs,
            gdn_layer_to_state_idx,
            qsa_kv_states,
            iso_qsa_kv_states,
            qsa_layer_to_kv_idx,
            mtp_qsa_kv,
            ple_conv_hist,
            d_snap_allocated,
            d_snap_res_hc,
            d_snap_gdn_states,
            d_snap_gdn_convs,
            d_snap_ple_hist,
            d_snap_qsa_tails,
            d_snap_mtp_tail,
            d_snap_logits,
            cublas,
            d_step_params,
            h_step_params: [UploadSlot::new(1)?, UploadSlot::new(1)?, UploadSlot::new(1)?],
            kv_timing: [crate::cuda_ffi::CudaEvent::new()?, crate::cuda_ffi::CudaEvent::new()?],
            vision_override,
            d_sample_id,
            h_sample_id,
            d_sample_scratch,
            h_mask: UploadSlot::new(d_sample_mask.len())?,
            penalties: Default::default(),
            penalty_upload: [PenaltyUpload::new(d_history_mask.len())?, PenaltyUpload::new(d_history_mask.len())?],
            sampling_stats: Default::default(),
            d_argmax_scratch,
            d_projection_scratch,
            telemetry,
            d_sample_mask,
            d_latb_mask,
            h_latb_mask,
            d_history_mask,
            d_dry_ids,
            d_dry_vals,
            dry_count: 0,
            d_res_hc,
            d_mixed,
            d_inject,
            d_block_out,
            d_ple_emb,
            d_ple_res_tmp,
            d_router_ids,
            d_router_w,
            d_logits,
            d_mtp_emb,
            d_mtp_hc,
            d_mtp_logits,
            d_ws_qsa,
            d_ws_hc_xn,
            d_ws_hc_lo,
            d_ws_ple_gated,
            d_ws_ple_normed,
            d_ws_gdn_qkv,
            d_ws_gdn_conv,
            d_ws_gdn_z,
            d_ws_gdn_a,
            d_ws_gdn_b,
            d_ws_gdn_gated,
            d_moe_h_act,
            d_moe_y_tmp,
            d_sh_gate,
            d_sh_up,
            d_sh_down,
            d_sh_scale,
            d_router_logits,
            d_router_done,
            d_moe_staging,
            moe_staging_stride,
            d_moe_unpack_scratch,
            moe_unpack_stride,
            d_x_q8,
            d_hc_xn_q8,
            d_moe_h_q8,
            d_gdn_o_raw,
            d_gdn_q8,
            d_qsa_split_ws,
            d_slab_sizes,
            d_effective_ptrs,
            graph_execs: Default::default(),
            graph_execs_iso: Default::default(),
            graph_execs_branch: Default::default(),
            graph_execs_mtp: [None, None, None],
            graph_exec_mtp_m2: None,
            graph_capture_count: 0,
            graph_launch_count: 0,
            seq_pos: 0,
            last_m:0,
            last_two_tokens: [-1, -1],
        };
        if let Some(bundle) = pending_cvec_v2 {
            runner.set_cvec_v2_bundle(Some(&bundle))?;
        }
        if initial_game {
            runner.set_game(true)?;
        } else {
            runner.refresh_tables()?;
            runner.sync_runtime_three_tier_and_promoe()?;
            // The complete hot set is resident. Queue unpack on the same
            // stream while the host finishes the independent vision load.
            if runner.supports_tc_prefill() {
                runner.prepare_prefill_weights()?;
            }
        }
        Ok(runner)
    }

    fn expert_layout_tiered(
        file: &W4mFile,
        plan: &ActiveUnionPlan,
        game_plan: Option<&ActiveUnionPlan>,
        daily_budget_bytes: usize,
        game_budget_bytes: usize,
    ) -> Result<TieredExpertLayout> {
        let n = file.header.num_experts as usize;
        let trunk_layers = file.header.num_layers as usize;
        let total_layers = file.header.num_total_moe_layers as usize;
        let h_dim = file.header.hidden_size as i32;
        let inter = file.header.moe_intermediate as i32;
        let fixed_q4_len = unsafe { qwen4_fixed_slab_bytes(40, h_dim, inter) };
        let fixed_q5_len = unsafe { qwen4_fixed_slab_bytes(41, h_dim, inter) };
        let fixed_q3_len = unsafe { qwen4_fixed_slab_bytes(42, h_dim, inter) };

        let mut offsets = vec![vec![None; n]; total_layers];
        let mut mirror_offsets = vec![vec![None; n]; total_layers];
        let mut aligned_lens = vec![vec![0usize; n]; total_layers];
        let mut mirror_aligned_lens = vec![vec![0usize; n]; total_layers];
        let mut ranked: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(total_layers);
        let mut pinned_only_tier2: Vec<Vec<(usize, usize)>> = vec![Vec::new(); total_layers];
        let mut total_union_experts = 0usize;
        let ttp = file.three_tier_plan();

        for l in 0..total_layers {
            let mut row = Vec::new();
            for &(id, _) in plan.layer_weighted_mass[l].iter().filter(|(e, _)| (*e as usize) < n) {
                let e = id as usize;
                if file.is_expert_pruned_dead(l, e) {
                    bail!(
                        "HARD INVARIANT VIOLATION: Tier-0 pruned dead expert ({l}, {e}) cannot appear in active union plan"
                    );
                }
                let entry = file.expert_entry(l, e).context("missing expert")?;
                let mlen = crate::w4m::align_up_usize(entry.byte_len as usize, 256);
                let flen = match entry.codec {
                    30 => fixed_q4_len,
                    31 => fixed_q5_len,
                    32 => fixed_q3_len,
                    20 | 21 => bail!(
                        "unsupported retired Marlin codec {} at ({l}, {e})",
                        entry.codec
                    ),
                    0 => bail!("Tier-0 pruned dead expert ({l}, {e}) cannot be loaded"),
                    other => bail!("unsupported expert codec {other} at ({l}, {e})"),
                };
                aligned_lens[l][e] = flen;
                mirror_aligned_lens[l][e] = mlen;
                // Strict three-tier discipline: Tier-2 Pinned-RAM clean offload experts MUST stay
                // in Pinned Host RAM ONLY (never greedily unpacked into VRAM offsets).
                if ttp
                    .and_then(|p| p.tier_of(l, e))
                    .is_some_and(crate::w4m::ExpertTier::is_pinned_ram_offload)
                {
                    pinned_only_tier2[l].push((e, mlen));
                } else {
                    row.push((e, flen, mlen));
                }
            }
            for (task, mask) in &plan.task_bitmasks {
                let active = (0..n).filter(|e| mask[l][e / 64] & (1u64 << (e % 64)) != 0);
                if active.clone().count() < file.header.top_k as usize {
                    bail!("incomplete expert mask {} layer {l}", task.0);
                }
                if active.into_iter().any(|e| aligned_lens[l][e] == 0) {
                    bail!("incomplete expert union {} layer {l}", task.0);
                }
            }
            total_union_experts += row.len();
            ranked.push(row);
        }

        // Place reserved top-48 blk.40 MTP experts immediately after Tier 0 so:
        //   - Daily->Game VMM unmap frees both MTP and Tier 1 in one O(1) shrink;
        //   - Closed-loop Daily tail trim only ever evicts lowest-mass Tier 1 trunk experts,
        //     never erasing blk.40 MTP.
        let mtp_reserve_k = 48usize;
        let mtp_reserve_bytes: usize = ranked[trunk_layers..]
            .iter()
            .map(|r| r.iter().take(mtp_reserve_k).map(|&(_, flen, _)| flen).sum::<usize>())
            .sum();
        let trunk_daily_budget = daily_budget_bytes.saturating_sub(mtp_reserve_bytes);

        let mut vram_cursor = 0usize;
        let mut mir_cursor = 0usize;
        let place_mtp_slice = |start: usize,
                               end_opt: Option<usize>,
                               offsets: &mut [Vec<Option<usize>>],
                               mirror_offsets: &mut [Vec<Option<usize>>],
                               vram_cursor: &mut usize,
                               mir_cursor: &mut usize| {
            for l in trunk_layers..total_layers {
                let slice = &ranked[l];
                let end = end_opt.map_or(slice.len(), |k| k.min(slice.len()));
                if start >= end {
                    continue;
                }
                for &(e, flen, mlen) in &slice[start..end] {
                    if vram_cursor.saturating_add(flen) <= daily_budget_bytes {
                        offsets[l][e] = Some(*vram_cursor);
                        *vram_cursor += flen;
                        mirror_offsets[l][e] = Some(*mir_cursor);
                        *mir_cursor += mlen;
                    }
                }
            }
        };
        let (game_hot_bytes, daily_hot_per_layer, game_hot_per_layer, game_nested_active) =
            if let Some(gp) = game_plan {
                if gp.task_bitmasks.is_empty() {
                    bail!("nested game_plan has empty task_bitmasks");
                }
                let mut in_game = vec![vec![false; n]; trunk_layers];
                let mut game_trunk_count = 0usize;
                for l in 0..trunk_layers {
                    for &eid in &gp.layer_union_experts[l] {
                        let e = eid as usize;
                        if e >= n || aligned_lens[l][e] == 0 {
                            bail!(
                                "nested game_plan layer {l} contains expert {e} not present in daily union"
                            );
                        }
                        in_game[l][e] = true;
                        game_trunk_count += 1;
                    }
                    for (task, mask) in &gp.task_bitmasks {
                        let active = (0..n).filter(|e| mask[l][e / 64] & (1u64 << (e % 64)) != 0);
                        if active.clone().count() < file.header.top_k as usize {
                            bail!("incomplete nested game mask {} layer {l}", task.0);
                        }
                        if active.into_iter().any(|e| !in_game[l][e]) {
                            bail!(
                                "nested game mask {} layer {l} references expert outside game union",
                                task.0
                            );
                        }
                    }
                }
                // Tier 0: 100% of nested Game mask trunk experts (exact non-uniform subset!).
                for l in 0..trunk_layers {
                    for &(e, flen, mlen) in &ranked[l] {
                        if in_game[l][e] {
                            offsets[l][e] = Some(vram_cursor);
                            vram_cursor += flen;
                            mirror_offsets[l][e] = Some(mir_cursor);
                            mir_cursor += mlen;
                        }
                    }
                }
                let g_raw_end = vram_cursor;
                let g_aligned = crate::vmm::align_up_chunk(g_raw_end, VMM_CHUNK_BYTES);
                if g_aligned > trunk_daily_budget {
                    bail!(
                        "nested game_plan ({:.1} MiB aligned) exceeds trunk daily VRAM budget ({:.1} MiB)",
                        g_aligned as f64 / 1048576.0,
                        trunk_daily_budget as f64 / 1048576.0,
                    );
                }
                // Align Tier 1 start strictly to a 2 MiB VMM page boundary so unmapping after
                // Tier 0 on Daily->Game never straddles or truncates any Tier 0 expert!
                vram_cursor = g_aligned;

                // Place reserved blk.40 MTP experts immediately after Tier 0 so tail trims never
                // drop MTP, while Daily->Game unmap still releases both MTP and Tier 1 together.
                place_mtp_slice(
                    0,
                    Some(mtp_reserve_k),
                    &mut offsets,
                    &mut mirror_offsets,
                    &mut vram_cursor,
                    &mut mir_cursor,
                );

                // Tier 1: Remaining Daily-only trunk experts (keep 100% if they fit; else highest
                // weighted mass, filling up to daily_budget_bytes since MTP is already placed).
                let extra_bytes: usize = (0..trunk_layers)
                    .map(|l| {
                        ranked[l]
                            .iter()
                            .filter(|&&(e, _, _)| !in_game[l][e])
                            .map(|&(_, flen, _)| flen)
                            .sum::<usize>()
                    })
                    .sum();
                let mut daily_trunk_count = game_trunk_count;
                if vram_cursor.saturating_add(extra_bytes) <= daily_budget_bytes {
                    for l in 0..trunk_layers {
                        for &(e, flen, mlen) in &ranked[l] {
                            if !in_game[l][e] {
                                offsets[l][e] = Some(vram_cursor);
                                vram_cursor += flen;
                                mirror_offsets[l][e] = Some(mir_cursor);
                                mir_cursor += mlen;
                                daily_trunk_count += 1;
                            }
                        }
                    }
                } else {
                    let mut extra: Vec<(f32, usize, usize, usize, usize)> = Vec::new();
                    for l in 0..trunk_layers {
                        for &(id, score) in &plan.layer_weighted_mass[l] {
                            let e = id as usize;
                            if e < n && !in_game[l][e] {
                                extra.push((score, l, e, aligned_lens[l][e], mirror_aligned_lens[l][e]));
                            }
                        }
                    }
                    extra.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                    for (_, l, e, flen, mlen) in extra {
                        if vram_cursor.saturating_add(flen) <= daily_budget_bytes {
                            offsets[l][e] = Some(vram_cursor);
                            vram_cursor += flen;
                            mirror_offsets[l][e] = Some(mir_cursor);
                            mir_cursor += mlen;
                            daily_trunk_count += 1;
                        }
                    }
                }
                let daily_avg_k = (daily_trunk_count + trunk_layers / 2) / trunk_layers.max(1);
                let game_avg_k = (game_trunk_count + trunk_layers / 2) / trunk_layers.max(1);
                (g_aligned, daily_avg_k, game_avg_k, true)
            } else {
                // Unified 3-Tier ProMoE placement:
                // 1. Protect edge layers (L0..L3, L34..L39 in 40L trunk) with 2x priority boost;
                // 2. Guarantee a minimum per-layer hot floor before filling remaining VRAM globally
                //    by layer_weighted_mass so no layer is starved;
                // 3. Strictly align game_hot_bytes to VMM_CHUNK_BYTES (2 MiB) so Daily<->Game
                //    switches and WDDM trims never straddle a Tier-0 expert slab.
                let mut mass_by_layer = vec![vec![0.0f32; n]; trunk_layers];
                for l in 0..trunk_layers {
                    for &(id, score) in &plan.layer_weighted_mass[l] {
                        if (id as usize) < n {
                            mass_by_layer[l][id as usize] = score;
                        }
                    }
                }
                let game_budget_aligned =
                    (game_budget_bytes.min(trunk_daily_budget) / VMM_CHUNK_BYTES) * VMM_CHUNK_BYTES;
                let mut placed_game = vec![vec![false; n]; trunk_layers];
                let mut game_trunk_count = 0usize;

                // Phase 1: Minimum per-layer floor (edge layers first, then inner layers) up to top_k.
                let floor_k = (file.header.top_k as usize).max(1);
                let mut layer_order: Vec<usize> = (0..trunk_layers).collect();
                layer_order.sort_by(|&a, &b| {
                    edge_layer_priority_weight(b, trunk_layers)
                        .total_cmp(&edge_layer_priority_weight(a, trunk_layers))
                        .then_with(|| a.cmp(&b))
                });
                for &l in &layer_order {
                    for &(e, flen, mlen) in ranked[l].iter().take(floor_k) {
                        if vram_cursor.saturating_add(flen) <= game_budget_aligned {
                            offsets[l][e] = Some(vram_cursor);
                            vram_cursor += flen;
                            mirror_offsets[l][e] = Some(mir_cursor);
                            mir_cursor += mlen;
                            placed_game[l][e] = true;
                            game_trunk_count += 1;
                        }
                    }
                }

                // Phase 2: Global cross-layer ranking by edge-protected weighted mass for all remaining experts.
                let mut global_cands: Vec<(f32, usize, usize, usize, usize)> = Vec::new();
                for l in 0..trunk_layers {
                    let lw = edge_layer_priority_weight(l, trunk_layers);
                    for &(e, flen, mlen) in &ranked[l] {
                        if !placed_game[l][e] {
                            global_cands.push((mass_by_layer[l][e] * lw, l, e, flen, mlen));
                        }
                    }
                }
                global_cands.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                let mut tier1_cands: Vec<(usize, usize, usize, usize)> = Vec::new();
                for (_, l, e, flen, mlen) in global_cands {
                    if vram_cursor.saturating_add(flen) <= game_budget_aligned {
                        offsets[l][e] = Some(vram_cursor);
                        vram_cursor += flen;
                        mirror_offsets[l][e] = Some(mir_cursor);
                        mir_cursor += mlen;
                        placed_game[l][e] = true;
                        game_trunk_count += 1;
                    } else {
                        tier1_cands.push((l, e, flen, mlen));
                    }
                }

                let game_hot_bytes = crate::vmm::align_up_chunk(vram_cursor, VMM_CHUNK_BYTES)
                    .min(game_budget_aligned.max(crate::vmm::align_up_chunk(vram_cursor, VMM_CHUNK_BYTES)));
                vram_cursor = game_hot_bytes;

                // Place reserved blk.40 MTP experts immediately after Tier 0 so closed-loop Daily
                // tail trim only drops lowest-priority Tier 1 trunk experts and never wipes out MTP.
                place_mtp_slice(
                    0,
                    Some(mtp_reserve_k),
                    &mut offsets,
                    &mut mirror_offsets,
                    &mut vram_cursor,
                    &mut mir_cursor,
                );

                // Tier 1: Daily-only trunk warm core in descending priority order so any 2 MiB
                // tail trim evicts only the lowest-priority experts to Tier-2 Pinned RAM.
                let mut daily_trunk_count = game_trunk_count;
                for (l, e, flen, mlen) in tier1_cands {
                    if vram_cursor.saturating_add(flen) <= daily_budget_bytes {
                        offsets[l][e] = Some(vram_cursor);
                        vram_cursor += flen;
                        mirror_offsets[l][e] = Some(mir_cursor);
                        mir_cursor += mlen;
                        daily_trunk_count += 1;
                    }
                }
                let daily_hot_per_layer = (daily_trunk_count + trunk_layers / 2) / trunk_layers.max(1);
                let game_hot_per_layer = (game_trunk_count + trunk_layers / 2) / trunk_layers.max(1);
                (game_hot_bytes, daily_hot_per_layer, game_hot_per_layer, false)
            };

        // Fit any overflow MTP experts beyond mtp_reserve_k into remaining Daily VRAM budget.
        place_mtp_slice(
            mtp_reserve_k,
            None,
            &mut offsets,
            &mut mirror_offsets,
            &mut vram_cursor,
            &mut mir_cursor,
        );
        let daily_hot_bytes = vram_cursor;

        // Tier 2: Remaining cold union experts and explicit Tier-2 clean offload experts
        // stay compressed in Pinned Host RAM ONLY (offsets[l][e] == None).
        for l in 0..total_layers {
            for &(e, _flen, mlen) in &ranked[l] {
                if mirror_offsets[l][e].is_none() {
                    mirror_offsets[l][e] = Some(mir_cursor);
                    mir_cursor += mlen;
                }
            }
            for &(e, mlen) in &pinned_only_tier2[l] {
                if mirror_offsets[l][e].is_none() {
                    mirror_offsets[l][e] = Some(mir_cursor);
                    mir_cursor += mlen;
                }
            }
        }
        let total_expert_bytes = mir_cursor;
        let vram_reserved_bytes = daily_hot_bytes.max(VMM_CHUNK_BYTES);

        Ok(TieredExpertLayout {
            offsets,
            mirror_offsets,
            aligned_lens,
            mirror_aligned_lens,
            game_hot_bytes,
            daily_hot_bytes,
            total_expert_bytes,
            vram_reserved_bytes,
            daily_hot_per_layer,
            game_hot_per_layer,
            total_union_experts,
            game_nested_active,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_fixed_experts_from_mirror(
        vram_offsets: &[Vec<Option<usize>>],
        mirror_offsets: &[Vec<Option<usize>>],
        fixed_lens: &[Vec<usize>],
        mirror_lens: &[Vec<usize>],
        mirror: &PinnedMappedBuffer<u8>,
        d_src_ptrs: &DeviceBuffer<u8>,
        d_dst_ptrs: &DeviceBuffer<u8>,
        vram_base: u64,
        range_start: usize,
        range_end: usize,
        codebooks_lut: *const u8,
        hidden: usize,
        inter: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if range_end <= range_start {
            return Ok(());
        }
        let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for l in 0..vram_offsets.len() {
            for e in 0..vram_offsets[l].len() {
                if let (Some(voff), Some(moff)) = (vram_offsets[l][e], mirror_offsets[l][e]) {
                    let flen = fixed_lens[l][e];
                    let end = voff.saturating_add(flen);
                    if end > range_start && end <= range_end {
                        jobs.push((voff, moff, mirror_lens[l][e], flen));
                    }
                }
            }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // Huffman decoding jumps between tile offsets. Stage contiguous
        // compressed runs through the two existing MoE buffers so these
        // irregular reads hit device memory instead of mapped host memory.
        jobs.sort_unstable_by_key(|j| j.1);
        let staging = [d_src_ptrs, d_dst_ptrs];
        let mut tables = PinnedMappedBuffer::<u64>::alloc(2 * jobs.len())?;
        let mut batches = Vec::new();
        let mut first = 0;
        while first < jobs.len() {
            let buffer = staging[batches.len() % 2];
            let start = jobs[first].1;
            let mut end = start;
            let mut next = first;
            while let Some(&(voff, moff, mlen, _)) = jobs.get(next) {
                let tail = moff.checked_add(mlen).context("expert range")?;
                anyhow::ensure!(mlen > 0 && tail <= mirror.len(), "expert mirror overflow");
                if moff != end || tail - start > buffer.len() { break; }
                tables.as_mut_slice()[next] = buffer.as_ptr() as u64 + (moff - start) as u64;
                tables.as_mut_slice()[jobs.len() + next] = vram_base + voff as u64;
                end = tail;
                next += 1;
            }
            anyhow::ensure!(next > first, "compressed slab exceeds transfer workspace");
            batches.push((first, next - first, start, end));
            first = next;
        }
        use crate::cuda_ffi::CudaEvent;
        let transfer = CudaStream::new_non_blocking()?;
        let ready = [CudaEvent::new_disable_timing()?, CudaEvent::new_disable_timing()?];
        let consumed = [CudaEvent::new_disable_timing()?, CudaEvent::new_disable_timing()?];
        let upload = (|| -> Result<()> {
            for (index, (offset, count, start, end)) in batches.into_iter().enumerate() {
                let half = index % 2;
                if index >= 2 { transfer.wait_event(&consumed[half])?; }
                // The source mirror and pointer tables live until both
                // streams have drained, including on the error path.
                unsafe {
                    staging[half].copy_from_slice_async(&mirror.as_slice()[start..end], &transfer)?;
                }
                ready[half].record(&transfer)?;
                stream.wait_event(&ready[half])?;
                check_rt(unsafe {
                    qwen4_unpack_huff_to_fixed_batch(
                        tables.device_ptr().add(offset).cast(),
                        tables.device_ptr().add(jobs.len() + offset).cast(),
                        codebooks_lut, count as i32, hidden as i32, inter as i32, stream.raw(),
                    )
                }, "staged expert decode")?;
                consumed[half].record(stream)?;
            }
            Ok(())
        })();
        upload.and(transfer.sync()).and(stream.sync())
    }

    fn stage_experts_to_mirror(
        file: &W4mFile,
        offsets: &[Vec<Option<usize>>],
        mirror: &mut PinnedMappedBuffer<u8>,
    ) -> Result<()> {
        let codebooks = file.codebooks_bytes()?;
        let h_dim = file.header.hidden_size as usize;
        let inter = file.header.moe_intermediate as usize;
        let cb_bytes = file.header.codebook_bytes as usize;
        let mirror_addr = mirror.host_mut_ptr() as usize;
        let mirror_len = mirror.len();

        let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
        for (l, row) in offsets.iter().enumerate() {
            for (e, off) in row.iter().enumerate() {
                if let Some(off) = *off {
                    tasks.push((l, e, off));
                }
            }
        }
        tasks.sort_by_key(|t| t.2);
        let n_workers = 4usize.min(tasks.len().max(1));
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let tasks_ref = &tasks;
        let next_ref = &next_idx;

        std::thread::scope(|s| -> Result<()> {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                handles.push(s.spawn(move || -> Result<()> {
                    loop {
                        let i = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= tasks_ref.len() {
                            break;
                        }
                        let (l, e, off) = tasks_ref[i];
                        let entry = file.expert_entry(l, e).context("expert missing")?;
                        let bytes = file.expert_slab_bytes(entry)?;
                        let h = crate::codec::slab_layout(bytes, h_dim, inter, cb_bytes)?;
                        if h.codec != entry.codec || h.codebook_id != entry.codebook_id {
                            bail!("slab header/index mismatch");
                        }
                        if h.codec >= 30 {
                            let start = h.codebook_id as usize * 128;
                            crate::codec::validate_huff_lut(&codebooks[start..start + 128])?;
                        }
                        let aligned = crate::w4m::align_up_usize(bytes.len(), 256);
                        if off + aligned > mirror_len {
                            bail!("host expert mirror overflow at ({l}, {e})");
                        }
                        unsafe {
                            let dst = (mirror_addr + off) as *mut u8;
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                            if aligned > bytes.len() {
                                std::ptr::write_bytes(dst.add(bytes.len()), 0, aligned - bytes.len());
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| anyhow::anyhow!("expert staging worker panicked"))??;
            }
            Ok(())
        })
    }

    fn check_not_poisoned(&self) -> Result<()> {
        if let Some(reason) = &self.poisoned {
            bail!("Qwen4GpuRunner poisoned after failed plan switch: {reason}");
        }
        Ok(())
    }

    fn row_table(&self)->*const u64 {
        if self.isolated {
            self.kv_rows.as_ptr().wrapping_add(self.cfg.max_seq_len)
        } else if self.branch_fork_pos.is_some() {
            self.branch_kv_rows.as_ptr()
        } else {
            self.kv_rows.as_ptr()
        }
    }

    fn build_branch_row_table(&mut self, fork_pos: usize) -> Result<()> {
        // refresh_tables already resolved both the spill-aware main rows
        // and the complete private tail. Splice them at the live cursor.
        let n = self.cfg.max_seq_len;
        anyhow::ensure!(fork_pos <= self.capacity(), "invalid branch fork");
        for (dst, src, len) in [(0, 0, fork_pos), (fork_pos, n, n - fork_pos)] {
            if len == 0 { continue; }
            check_rt(unsafe {
                crate::cuda_ffi::cudaMemcpyAsync(
                    self.branch_kv_rows.as_mut_ptr().add(dst).cast(),
                    self.kv_rows.as_ptr().add(src).cast(),
                    len * std::mem::size_of::<u64>(), crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    self.stream.raw(),
                )
            }, "branch rows D2D")?;
        }
        Ok(())
    }

    fn ensure_kv_mapped(&mut self, needed_tokens: usize) -> Result<()> {
        if needed_tokens > self.capacity() {
            bail!("context length exceeded");
        }
        if self.branching {
            let local = needed_tokens.saturating_sub(self.branch_fork_pos.unwrap_or(0));
            let bytes = local.checked_mul(self.row_bytes).context("branch KV overflow")?;
            if bytes > self.branch_kv_buf.mapped_bytes() {
                let required = crate::vmm::align_up_chunk(bytes, self.branch_kv_buf.granularity());
                self.make_room(required - self.branch_kv_buf.mapped_bytes())?;
                self.branch_kv_buf.resize_mapped(bytes)?;
                self.branch_resizes += 1;
            }
            if self.isolated {
                let bytes = local.div_ceil(self.cfg.qsa_compress_ratio.max(1))
                    * self.cfg.qsa_idx_dim * std::mem::size_of::<u16>();
                for state in &mut self.qsa_kv_states {
                    if let IndexKeys::Isolated(pool) = &mut state.pooled_k {
                        if bytes > pool.mapped_bytes() {
                            let prev = pool.mapped_bytes();
                            let now = pool.resize_mapped(bytes)?;
                            self.branch_resizes += 1;
                            check_rt(unsafe {
                                crate::cuda_ffi::cudaMemsetAsync(
                                    (pool.va_base() + prev as u64) as *mut _, 0, now - prev, self.stream.raw(),
                                )
                            }, "initialize isolated QSA keys")?;
                        }
                    }
                }
            }
            return Ok(());
        }
        let prefix = self.memory.spilled_kv.as_ref()
            .filter(|s| s.replay_used.is_none()).map_or(0, |s| s.spilled_tokens);
        let cap = self.active_rows();
        let local_needed = needed_tokens.saturating_sub(prefix).min(cap);
        let req_bytes = local_needed.saturating_mul(self.row_bytes);
        if req_bytes <= self.memory.kv_pool.mapped_bytes() {
            return Ok(());
        }
        let max_bytes = self.memory.kv_pool.reserved_bytes();
        let target = crate::vmm::align_up_chunk(req_bytes, self.memory.kv_pool.granularity()).min(max_bytes);
        if target > self.memory.kv_pool.mapped_bytes() {
            self.release_branch_pages()?;
            self.make_room(target - self.memory.kv_pool.mapped_bytes())?;
            self.memory.kv_pool.resize_mapped(target)?;
        }
        Ok(())
    }

    fn trim_paged_experts(&mut self) -> Result<bool> {
        // Page residency is charged on first touch. Check after the upload has
        // drained, before publishing device addresses. Unmapped experts are
        // still addressable through the complete pinned mirror.
        let pool = &mut self.memory.expert_pool;
        if !self.game && pool.independently_trimmable() && self.active_hot_bytes > self.game_hot_bytes {
            let mut local = crate::vram_guard::query_dxgi_video_memory_info();
            if self.prefill_weights.is_resident() && local.is_some_and(|(budget, used)| used > budget) {
                self.stream.sync()?;
                self.prefill_weights = prefill::PrefillWeights::default();
                local = crate::vram_guard::query_dxgi_video_memory_info();
            }
            let limit = residency_limit(0, self.active_hot_bytes, local);
            let target = (limit / pool.granularity() * pool.granularity()).max(self.game_hot_bytes);
            if target < self.active_hot_bytes {
                self.stream.sync()?;
                self.active_hot_bytes = pool.resize_mapped(target).inspect_err(|e| {
                    self.poisoned = Some(format!("expert unmap failed: {e:#}"));
                })?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn refresh_tables(&mut self) -> Result<()> {
        let trimmed = self.trim_paged_experts()?;
        self.publish_tables()?;
        if trimmed {
            self.sync_runtime_three_tier_and_promoe()?;
        }
        Ok(())
    }

    fn reconcile_residency(&mut self) -> Result<()> {
        if !self.isolated && !self.branching && self.trim_paged_experts()? {
            self.publish_tables().inspect_err(|e| {
                self.poisoned = Some(format!("expert addresses unavailable: {e:#}"));
            })?;
            self.sync_runtime_three_tier_and_promoe().inspect_err(|e| {
                self.poisoned = Some(format!("ProMoE runtime plan resync failed: {e:#}"));
            })?;
        }
        Ok(())
    }

    fn publish_tables(&mut self) -> Result<()> {
        let gpu=self.memory.expert_pool.va_base();
        let host=self.host_expert_mirror.device_ptr() as u64;
        let hot_limit = self.active_hot_bytes;
        let mut tables = Vec::with_capacity(self.blocks.len() + 2);
        for (l, block) in self.blocks.iter().chain(&self.mtp_block).enumerate() {
            let addrs=block.moe.offsets.iter().enumerate().map(|(e, off)|match (off, self.mirror_offsets[l][e]) {
                (Some(voff), _) if voff.saturating_add(self.aligned_lens[l][e]) <= hot_limit => gpu + *voff as u64,
                (_, Some(moff)) => host + moff as u64,
                _ => 0,
            }).collect::<Vec<_>>();
            tables.push((&block.moe.slab_ptrs, addrs));
        }
        let spill=self.memory.spilled_kv.as_ref();
        let prefix = spill.filter(|s| s.replay_used.is_none()).map_or(0, |s| s.spilled_tokens);
        let tail = spill.filter(|s| s.replay_used.is_some()).map(|s| {
            (self.active_rows(), s.spilled_tokens, s.data.device_ptr() as u64)
        });
        let base=self.memory.kv_pool.va_base();
        let br_base = self.branch_kv_buf.va_base();
        let mut rows = vec![0u64; self.cfg.max_seq_len * 2];
        for (i,dst) in rows[..self.cfg.max_seq_len].iter_mut().enumerate(){
            *dst = if let Some((start, _, ptr)) = tail.filter(|&(start, len, _)| i >= start && i - start < len) {
                ptr + ((i - start) * self.row_bytes) as u64
            } else if i < prefix {
                spill.unwrap().data.device_ptr() as u64 + (i * self.row_bytes) as u64
            } else {
                base + ((i - prefix) * self.row_bytes) as u64
            };
        }
        for i in 0..self.cfg.max_seq_len {
            rows[self.cfg.max_seq_len+i]=br_base+(i*self.row_bytes) as u64;
        }
        tables.push((&self.kv_rows, rows));
        // Retain every source through completion, including enqueue failure.
        let upload = tables.iter().try_for_each(|(dst, src)| unsafe {
            dst.copy_from_slice_async(src, &self.stream)
        });
        upload.and(self.stream.sync())
    }

    fn active_rows(&self)->usize {
        if self.game { self.cfg.max_seq_len.min(32768) } else { self.cfg.max_seq_len }
    }

    fn capacity(&self)->usize {
        if self.isolated {
            self.active_rows()
        } else {
            self.cfg.max_seq_len.min(self.active_rows() + self.spill_tokens())
        }
    }

    fn bind_game_cache(&mut self) -> Result<()> {
        // Allocate once per field across all layers. Hundreds of separate cudaMalloc
        // and H2D calls can otherwise dominate the switch on a WDDM desktop.
        let host = self.host_expert_mirror.host_ptr() as usize;
        let k_lru = self.game_lru_slots;
        let n = self.cfg.num_experts;
        let depth = self.blocks.len();
        let bytes = self.strides[..depth].iter().map(|&s| s as usize * k_lru).sum();
        let lru = DeviceBuffer::<u8>::alloc(bytes)?;
        let mut layer_slots = Vec::with_capacity(depth);
        let mut slots = Vec::new();
        let mut table = vec![-1i16; depth * n];
        let mut bindings = Vec::with_capacity(depth);
        let mut offset = 0usize;
        for (l, block) in self.blocks.iter().enumerate() {
            let stride = self.strides[l] as usize;
            let mut pinned = vec![0; n];
            let mut clean_offload_allowed = [0u64; 4];
            let start = slots.len();
            for (e, off) in block.moe.offsets.iter().enumerate() {
                if let Some(voff) = *off {
                    if voff.saturating_add(self.aligned_lens[l][e]) <= self.active_hot_bytes {
                        table[l * n + e] = (slots.len() - start) as i16;
                        slots.push(self.memory.expert_pool.va_base() + voff as u64);
                        continue;
                    }
                }
                let is_tier0_dead = self
                    .three_tier_plan
                    .as_ref()
                    .and_then(|p| p.tier_of(l, e))
                    .is_some_and(crate::w4m::ExpertTier::is_pruned_dead);
                if !is_tier0_dead {
                    if let Some(moff) = self.mirror_offsets[l][e] {
                        pinned[e] = host + moff;
                        let w = e >> 6;
                        if w < 4 {
                            clean_offload_allowed[w] |= 1u64 << (e & 63);
                        }
                    }
                }
            }
            layer_slots.push((start, (slots.len() - start) as i32));
            let base = lru.as_ptr().wrapping_add(offset);
            slots.extend((0..k_lru).map(|s| base.wrapping_add(s * stride) as u64));
            offset += k_lru * stride;
            let lens = self.slab_sizes[l * n..(l + 1) * n].to_vec();
            // Every layer receives a disjoint segment of exactly k_lru full slabs.
            bindings.push(
                unsafe {
                    crate::dma_pipeline::make_feeder_layer_binding(
                        k_lru, base as usize, stride, pinned, lens,
                    )
                }
                .with_clean_offload_mask(clean_offload_allowed),
            );
        }
        debug_assert_eq!(offset, bytes);
        self.sync_runtime_three_tier_and_promoe()?;
        self.game_cache = Some(GameCache {
            feeder: crate::dma_pipeline::DmaFeeder::start(0, depth, bindings)?,
            _lru: lru,
            layer_slots,
            slots: DeviceBuffer::from_slice(&slots)?,
            table: DeviceBuffer::from_slice(&table)?,
            owners: DeviceBuffer::from_slice(&vec![-1; depth * k_lru])?,
            counters: DeviceBuffer::from_slice(&vec![0; depth * (k_lru + 4)])?,
            submit_ns: DeviceBuffer::from_slice(&vec![0; depth])?,
            streak: DeviceBuffer::from_slice(&vec![0; depth * n])?,
            resolved: DeviceBuffer::from_slice(&vec![0u64; n])?,
            timed_out: DeviceBuffer::from_slice(&[0])?,
        });
        Ok(())
    }

    fn moe_ws(&self) -> Qwen4MoeWorkspace {
        let host_base = self.host_expert_mirror.device_ptr() as u64;
        let host_end = host_base.saturating_add(self.host_expert_mirror.len() as u64);
        Qwen4MoeWorkspace {
            h_act: self.d_moe_h_act.as_ptr() as *mut f32,
            y_tmp: self.d_moe_y_tmp.as_ptr() as *mut f32,
            sh_gate: self.d_sh_gate.as_ptr() as *mut f32,
            sh_up: self.d_sh_up.as_ptr() as *mut f32,
            sh_scale: self.d_sh_scale.as_ptr() as *mut f32,
            router_logits: self.d_router_logits.as_ptr() as *mut f32,
            staging_base: self.d_moe_staging.as_ptr() as *mut u8,
            staging_stride: self.moe_staging_stride,
            host_base,
            host_end,
            all_slab_sizes: self.d_slab_sizes.as_ptr(),
            effective_ptrs: self.d_effective_ptrs.as_ptr() as *mut *const u8,
            num_experts: self.cfg.num_experts as i32,
            x_q8: self.d_x_q8.as_ptr() as *mut std::ffi::c_void,
            h_q8: self.d_moe_h_q8.as_ptr() as *mut std::ffi::c_void,
            unpack_scratch: self.d_moe_unpack_scratch.as_ptr() as *mut u8,
            unpack_stride: self.moe_unpack_stride,
        }
    }

    fn resolve_expert_routes(&self, l: usize, moe: &GpuMoeWeights, m: i32) -> Result<*const *const u8> {
        use crate::cuda_ffi::*;
        let original = moe.slab_ptrs.as_ptr().cast();
        let Some(cache) = &self.game_cache else { return Ok(original) };
        let (start, hot) = cache.layer_slots[l];
        let n = self.cfg.num_experts;
        let k = self.game_lru_slots;
        let state = Qwen4GameCacheState {
            table: cache.table.as_ptr().wrapping_add(l * n).cast_mut(),
            owners: cache.owners.as_ptr().wrapping_add(l * k).cast_mut(),
            streak: cache.streak.as_ptr().wrapping_add(l * n).cast_mut(),
            counters: cache.counters.as_ptr().wrapping_add(l * (k + 4)).cast_mut(),
            submitted: cache.submit_ns.as_ptr().wrapping_add(l).cast_mut(),
            timed_out: cache.timed_out.as_ptr().cast_mut(),
        };
        let resolved = cache.resolved.as_ptr().cast_mut().cast();
        check_rt(unsafe {
            qwen4_game_resolve_routes(
                state, cache.feeder.doorbell_dev_ptr(l), cache.feeder.done_dev_ptr(l),
                self.d_router_ids.as_ptr(), cache.slots.as_ptr().wrapping_add(start).cast(),
                original, resolved, l as i32, n as i32, hot, k as i32, m, self.cfg.top_k as i32,
                crate::dma_pipeline::DEFAULT_DMA_TIMEOUT_NS, self.stream.raw(),
            )
        }, "resolve game expert storage")?;
        Ok(resolved)
    }

    fn exchange_expert_layout(&mut self, layout: &mut TieredExpertLayout) {
        use std::mem::swap;
        swap(&mut self.aligned_lens, &mut layout.aligned_lens);
        swap(&mut self.mirror_offsets, &mut layout.mirror_offsets);
        swap(&mut self.mirror_aligned_lens, &mut layout.mirror_aligned_lens);
        swap(&mut self.total_expert_bytes, &mut layout.total_expert_bytes);
        swap(&mut self.daily_hot_per_layer, &mut layout.daily_hot_per_layer);
        swap(&mut self.game_hot_per_layer, &mut layout.game_hot_per_layer);
        swap(&mut self.total_union_experts, &mut layout.total_union_experts);
        for (b, offsets) in self.blocks.iter_mut().chain(&mut self.mtp_block).zip(&mut layout.offsets) {
            swap(&mut b.moe.offsets, offsets);
        }
    }

    fn switch_resident_experts(&mut self, file: &W4mFile, mut layout: TieredExpertLayout) -> Result<()> {
        let previous: ExpertOffsets = self.blocks.iter().chain(&self.mtp_block)
            .map(|b| b.moe.offsets.clone()).collect();
        let changed = layout.retain_resident(&previous, self.active_hot_bytes)?;
        let (journal, incoming) = MirrorJournal::compact(
            &self.mirror_offsets, &self.mirror_aligned_lens,
            &mut layout.mirror_offsets, &layout.mirror_aligned_lens,
            self.host_expert_mirror.as_mut_slice(), layout.total_expert_bytes,
        )?;
        if let Err(err) = Self::stage_experts_to_mirror(file, &incoming, &mut self.host_expert_mirror) {
            journal.restore(self.host_expert_mirror.as_mut_slice());
            return Err(err);
        }
        let upload = |runner: &Self, slots: &ExpertOffsets| {
            Self::upload_fixed_experts_from_mirror(
                slots, &runner.mirror_offsets, &runner.aligned_lens, &runner.mirror_aligned_lens,
                &runner.host_expert_mirror, &runner.d_moe_staging, &runner.d_moe_unpack_scratch,
                runner.memory.expert_pool.va_base(), 0, runner.active_hot_bytes,
                runner.codebooks_lut.as_ptr(), runner.cfg.hidden_size, runner.cfg.moe_intermediate,
                &runner.stream,
            )
        };
        self.exchange_expert_layout(&mut layout);
        if let Err(err) = upload(self, &changed).and_then(|_| self.refresh_tables()) {
            self.exchange_expert_layout(&mut layout);
            journal.restore(self.host_expert_mirror.as_mut_slice());
            if let Err(restore) = upload(self, &previous).and_then(|_| self.refresh_tables()) {
                self.poisoned = Some(format!("expert replacement failed ({err:#}), restore failed ({restore:#})"));
            }
            return Err(err);
        }
        Ok(())
    }

    pub fn switch_plan(&mut self, file: &W4mFile, plan: &ActiveUnionPlan, paths: &[&Path]) -> Result<()> {
        self.switch_plan_with_game_plan(file, plan, None, paths)
    }

    pub fn switch_plan_with_game_plan(
        &mut self,
        file: &W4mFile,
        plan: &ActiveUnionPlan,
        game_plan: Option<&ActiveUnionPlan>,
        paths: &[&Path],
    ) -> Result<()> {
        file.verify_header_blake3()?;
        if file.header.header_blake3!=self.base_digest || plan.task_bitmasks.is_empty(){bail!("language plan mismatch");}
        let (adapters,ranks)=Self::load_adapters(file,paths)?;
        let (tasks, masks, bias) = Self::build_gpu_task_tables(plan, self.cfg.num_experts)?;
        self.stream.sync()?;
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.release_branch_pages()?;
        self.prefill_weights = prefill::PrefillWeights::default();
        self.prefill_workspace = PrefillWorkspace::default();
        self.graph_execs=Default::default();
        self.graph_execs_iso=Default::default();
        self.graph_execs_branch=Default::default();
        self.graph_execs_mtp=[None,None,None];
        self.graph_exec_mtp_m2 = None;
        let was_game = self.game;
        let was_nested_resident = self.game_nested_resident;
        let (free_now, total_vram) = VmmPool::query_vram_info()?;
        let kv_mapped = self.memory.kv_pool.mapped_bytes();
        let exp_mapped = self.memory.expert_pool.mapped_bytes();
        let reclaim = exp_mapped.saturating_add(self.game_cache.as_ref().map_or(0, |c| c._lru.len()));
        let free_no_exp = free_now.saturating_add(reclaim);
        let daily_budget = daily_residency(free_now, reclaim,
            crate::vram_guard::query_dxgi_video_memory_info());
        let static_three_tier = resolve_static_three_tier_plan(file, plan)?;
        let use_promoe_game = game_plan.is_none();
        let game_lru_bytes: usize = if use_promoe_game {
            0
        } else {
            self.strides[..self.cfg.num_layers]
                .iter()
                .map(|&s| (s as usize) * self.game_lru_slots)
                .sum()
        };
        let has_three_tier_offload = static_three_tier
            .pinned_ram_offload_masks
            .iter()
            .any(|m| *m != [0u64; 4]);
        let promoe_bytes = promoe_staging_budget_bytes(
            self.cfg.top_k,
            &self.strides[..self.cfg.num_layers],
            has_three_tier_offload || use_promoe_game,
        );
        let game_init_kv_bytes = crate::vmm::align_up_chunk(
            self.cfg.max_seq_len.min(GAME_INITIAL_KV_TOKENS) * self.row_bytes,
            self.memory.kv_pool.granularity(),
        )
        .min(self.memory.kv_pool.reserved_bytes());
        let game_min_free = game_min_free_bytes(total_vram);
        let game_budget = free_no_exp
            .saturating_add(kv_mapped)
            .saturating_sub(game_init_kv_bytes)
            .saturating_sub(game_lru_bytes)
            .saturating_sub(promoe_bytes)
            .saturating_sub(game_min_free);
        let mut layout = Self::expert_layout_tiered(file, plan, game_plan, daily_budget, game_budget)?;
        let (daily_temp, daily_scale) =
            if let Some(cal) = resolve_plan_router_calibration(Some(file), plan)? {
                Self::build_gpu_router_calibration(&tasks, plan.num_layers(), &cal)?
            } else {
                (None, None)
            };
        let new_inactive_tables = if layout.game_nested_active {
            let gp = game_plan.expect("game_nested_active implies game_plan is Some");
            let (gt, gm, gb) = Self::build_gpu_task_tables(gp, self.cfg.num_experts)?;
            let (gtemp, gscale) =
                if let Some(cal) = resolve_plan_router_calibration(Some(file), gp)? {
                    Self::build_gpu_router_calibration(&gt, gp.num_layers(), &cal)?
                } else {
                    (None, None)
                };
            Some(TaskMaskGpuTables {
                task_index_map: gt,
                d_task_masks: gm,
                d_router_bias: gb,
                d_router_temp: gtemp,
                d_routed_scale: gscale,
            })
        } else {
            None
        };
        let mut next = crate::vram_guard::VramGuard::with_kv_granularity(
            0,
            layout.vram_reserved_bytes.max(VMM_CHUNK_BYTES),
            self.memory.kv_pool.reserved_bytes(),
            self.memory.vit_pool.reserved_bytes(),
            self.memory.kv_pool.granularity(),
        )?;
        let (daily_mapped, game_mapped) = layout.plan_mapping(
            &mut next.expert_pool, daily_budget, game_budget,
        )?;
        let target_mapped = if was_game { game_mapped } else { daily_mapped };
        let old_mapped = self.memory.expert_pool.mapped_bytes();
        let next_nested = layout.game_nested_active;
        let new_nested_resident = was_game && next_nested;
        // Only share a placement when both tier boundaries, the backing
        // model and the live resident range are identical.
        let same_placement = layout.game_nested_active && self.game_nested_plan_active
            && self.game_cache.is_none() && old_mapped == target_mapped
            && self.daily_hot_bytes == daily_mapped && self.game_hot_bytes == game_mapped
            && self.game_nested_resident == new_nested_resident
            && layout.total_expert_bytes <= self.host_expert_mirror.len()
            && layout.offsets.len() == self.blocks.len() + usize::from(self.mtp_block.is_some())
            && file.expert_index.len() == self.slab_sizes.len()
            && file.expert_index.iter().zip(&self.slab_sizes).all(|(e, n)| e.byte_len as usize == *n);
        if same_placement {
            self.switch_resident_experts(file, layout)?;
            self.retire_owner();
        } else {
            let mut mirror = PinnedMappedBuffer::<u8>::alloc(layout.total_expert_bytes.max(256))?;
            Self::stage_experts_to_mirror(file, &layout.mirror_offsets, &mut mirror)?;
            // From this point all failures must either restore the old feeder
            // and placement or mark the runner unusable.
            self.game_cache = None;
            self.promoe_offload = None;
            // Preserve old layout/mirror metadata until new mapping AND GPU unpack succeed completely!
            let rollback_old = |this: &mut Self, next_opt: Option<&mut crate::vram_guard::VramGuard>, cause: &anyhow::Error| {
                if let Some(n) = next_opt {
                    if let Err(unmap_err) = n.expert_pool.resize_mapped(0) {
                        eprintln!("[wife-infer] failed unmapping candidate expert pool during rollback ({cause:#}): {unmap_err:#}");
                    }
                }
                let old_voffs: Vec<Vec<Option<usize>>> = this
                    .blocks
                    .iter()
                    .chain(&this.mtp_block)
                    .map(|b| b.moe.offsets.clone())
                    .collect();
                let rec = this
                    .memory
                    .expert_pool
                    .resize_mapped(old_mapped)
                    .and_then(|_| {
                        if old_mapped > 0 {
                            Self::upload_fixed_experts_from_mirror(
                                &old_voffs,
                                &this.mirror_offsets,
                                &this.aligned_lens,
                                &this.mirror_aligned_lens,
                                &this.host_expert_mirror,
                                &this.d_moe_staging,
                                &this.d_moe_unpack_scratch,
                                this.memory.expert_pool.va_base(),
                                0,
                                old_mapped,
                                this.codebooks_lut.as_ptr(),
                                this.cfg.hidden_size,
                                this.cfg.moe_intermediate,
                                &this.stream,
                            )
                        } else {
                            Ok(())
                        }
                    })
                    .and_then(|_| this.refresh_tables())
                    .and_then(|_| {
                        if !was_nested_resident {
                            if was_game {
                                this.restore_game_offload()
                            } else {
                                this.sync_runtime_three_tier_and_promoe()
                            }
                        } else {
                            Ok(())
                        }
                    });
                if let Err(rec_err) = rec {
                    this.poisoned = Some(format!("switch_plan failed ({cause:#}); rollback failed ({rec_err:#})"));
                }
            };

            if let Err(err) = self.memory.expert_pool.resize_mapped(0) {
                let now_mapped = self.memory.expert_pool.mapped_bytes();
                if now_mapped < old_mapped {
                    self.poisoned = Some(format!(
                        "partial resize_mapped(0) failure ({now_mapped}/{old_mapped} bytes remain): {err:#}"
                    ));
                }
                if !was_nested_resident {
                    let rebind_res = if was_game {
                        self.restore_game_offload()
                    } else {
                        self.sync_runtime_three_tier_and_promoe()
                    };
                    if let Err(rebind_err) = rebind_res {
                        self.poisoned = Some(format!("resize_mapped(0) failed ({err:#}); offload rollback failed ({rebind_err:#})"));
                        return Err(err.context(format!("offload rollback failed: {rebind_err:#}")));
                    }
                }
                return Err(err);
            }
            let populate = layout.populate(&mut next.expert_pool, target_mapped, |base, start, end| {
                Self::upload_fixed_experts_from_mirror(
                    &layout.offsets,
                    &layout.mirror_offsets,
                    &layout.aligned_lens,
                    &layout.mirror_aligned_lens,
                    &mirror,
                    &self.d_moe_staging,
                    &self.d_moe_unpack_scratch,
                    base,
                    start,
                    end,
                    self.codebooks_lut.as_ptr(),
                    self.cfg.hidden_size,
                    self.cfg.moe_intermediate,
                    &self.stream,
                )
            });
            let target_mapped = match populate {
                Ok(mapped) => mapped,
                Err(err) => {
                    rollback_old(self, Some(&mut next), &err);
                    return Err(err);
                }
            };
            std::mem::swap(&mut self.memory.kv_pool, &mut next.kv_pool);
            next.inherit_tier(&self.memory, was_game);
            let old_memory = std::mem::replace(&mut self.memory, next);
            let old_mirror = std::mem::replace(&mut self.host_expert_mirror, mirror);
            let old_aligned_lens = std::mem::replace(&mut self.aligned_lens, layout.aligned_lens);
            let old_mirror_offsets = std::mem::replace(&mut self.mirror_offsets, layout.mirror_offsets);
            let old_mirror_aligned_lens = std::mem::replace(&mut self.mirror_aligned_lens, layout.mirror_aligned_lens);
            let old_active_hot = std::mem::replace(&mut self.active_hot_bytes, target_mapped);
            let old_daily_hot = std::mem::replace(&mut self.daily_hot_bytes, daily_mapped);
            let old_game_hot = std::mem::replace(&mut self.game_hot_bytes, game_mapped);
            let old_total_exp = std::mem::replace(&mut self.total_expert_bytes, layout.total_expert_bytes);
            let old_daily_k = std::mem::replace(&mut self.daily_hot_per_layer, layout.daily_hot_per_layer);
            let old_game_k = std::mem::replace(&mut self.game_hot_per_layer, layout.game_hot_per_layer);
            let old_union_k = std::mem::replace(&mut self.total_union_experts, layout.total_union_experts);
            let mut old_block_offsets: Vec<Vec<Option<usize>>> = Vec::new();
            for (b, o) in self.blocks.iter_mut().chain(&mut self.mtp_block).zip(layout.offsets.iter_mut()) {
                old_block_offsets.push(std::mem::replace(&mut b.moe.offsets, std::mem::take(o)));
            }
            let finalize_res = self.refresh_tables();
            if let Err(err) = finalize_res {
                self.game_cache = None;
                self.promoe_offload = None;
                let mut failed_new = std::mem::replace(&mut self.memory, old_memory);
                std::mem::swap(&mut self.memory.kv_pool, &mut failed_new.kv_pool);
                self.host_expert_mirror = old_mirror;
                self.aligned_lens = old_aligned_lens;
                self.mirror_offsets = old_mirror_offsets;
                self.mirror_aligned_lens = old_mirror_aligned_lens;
                self.active_hot_bytes = old_active_hot;
                self.daily_hot_bytes = old_daily_hot;
                self.game_hot_bytes = old_game_hot;
                self.total_expert_bytes = old_total_exp;
                self.daily_hot_per_layer = old_daily_k;
                self.game_hot_per_layer = old_game_k;
                self.total_union_experts = old_union_k;
                for (b, o) in self.blocks.iter_mut().chain(&mut self.mtp_block).zip(old_block_offsets) {
                    b.moe.offsets = o;
                }
                rollback_old(self, Some(&mut failed_new), &err);
                return Err(err);
            }
        }
        self.poisoned = None;
        self.three_tier_plan = Some(static_three_tier);
        self.game_nested_plan_active = next_nested;
        self.game_nested_resident = new_nested_resident;
        if new_nested_resident {
            let g_tbl = new_inactive_tables.expect("new_nested_resident implies game tables");
            self.task_index_map = g_tbl.task_index_map;
            self.d_task_masks = g_tbl.d_task_masks;
            self.d_router_bias = g_tbl.d_router_bias;
            self.d_router_temp = g_tbl.d_router_temp;
            self.d_routed_scale = g_tbl.d_routed_scale;
            self.inactive_task_tables = Some(TaskMaskGpuTables {
                task_index_map: tasks,
                d_task_masks: masks,
                d_router_bias: bias,
                d_router_temp: daily_temp,
                d_routed_scale: daily_scale,
            });
        } else {
            self.task_index_map = tasks;
            self.d_task_masks = masks;
            self.d_router_bias = bias;
            self.d_router_temp = daily_temp;
            self.d_routed_scale = daily_scale;
            self.inactive_task_tables = new_inactive_tables;
        }
        if self.game_nested_resident {
            self.promoe_offload = None;
            self.runtime_three_tier_plan = None;
            self.promoe_planner.clear_banks();
        } else {
            self.sync_runtime_three_tier_and_promoe()?;
            if self.game && !self.has_active_promoe_overlap() && !self.all_union_resident_vram() {
                self.bind_game_cache()?;
            }
        }
        self.adapters = adapters;
        self.lora_ranks = ranks;
        self.reset_state()
    }

    /// Atomically reload or clear the `.w4cv` emotion control vector table (`L12..=L28`).
    /// Supports both `.w4cv` v1 (linear) and v2 (angular tangent-space + GCAD).
    /// Validates `base_model_blake3`, layer range, and `hidden_size` BEFORE mutating GPU state,
    /// then invalidates all cached CUDA graphs so no graph holds a stale `d_cvec_f16` pointer.
    pub fn switch_language_assets(
        &mut self, file: &W4mFile, daily: &ActiveUnionPlan, game: Option<&ActiveUnionPlan>,
        paths: &[&Path], cvec_path: Option<&Path>,
    ) -> Result<()> {
        anyhow::ensure!(file.header.header_blake3 == self.base_digest, "W4M digest mismatch");
        let next_cvec = cvec_path
            .map(|path| read_w4cv_auto(path, Some((self.cfg.hidden_size, self.base_digest))))
            .transpose()?;
        // switch_plan invalidates all graph instances and synchronizes the stream.
        self.switch_plan_with_game_plan(file, daily, game, paths)?;
        match next_cvec {
            Some(LoadedCvecAsset::V1(data)) => {
                self.d_cvec_f16 = Some(DeviceBuffer::from_slice(&data)?);
                self.arch7.cvec_v2 = None;
            }
            Some(LoadedCvecAsset::V2(bundle)) => {
                self.set_cvec_v2_bundle(Some(&bundle))?;
            }
            None => {
                self.d_cvec_f16 = None;
                self.arch7.cvec_v2 = None;
            }
        }
        self.arch7.l1_prefix_pin = crate::arch7_seka::L1PrefixPinConfig::disabled();
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.aux_prefix_cache.clear();
        Ok(())
    }

    fn tier_kv_sizes(&self) -> (usize, usize) {
        let cap = self.cfg.max_seq_len.min(crate::vram_guard::GAME_MAX_ACTIVE_TOKENS);
        let max_kv_reserved = self.memory.kv_pool.reserved_bytes();
        let game_init_toks = self.cfg.max_seq_len.min(GAME_INITIAL_KV_TOKENS);
        let game_kv_bytes = crate::vmm::align_up_chunk(
            self.seq_pos.max(game_init_toks).min(cap) * self.row_bytes,
            self.memory.kv_pool.granularity(),
        )
        .min(max_kv_reserved);
        let daily_init_toks = self.cfg.max_seq_len.min(DAILY_INITIAL_KV_TOKENS);
        let daily_kv_bytes = crate::vmm::align_up_chunk(
            self.seq_pos.max(self.spill_tokens()).max(daily_init_toks).min(self.cfg.max_seq_len) * self.row_bytes,
            self.memory.kv_pool.granularity(),
        )
        .min(max_kv_reserved);
        (daily_kv_bytes, game_kv_bytes)
    }

    pub fn tier_residency(&self) -> crate::vram_guard::TierResidency {
        let (daily_kv, game_kv) = self.tier_kv_sizes();
        let promoe_bytes = self
            .promoe_offload
            .as_ref()
            .map_or(0, crate::dma_pipeline::ProMoECleanOffloadEngine::staging_vram_bytes);
        let daily_has_offload = self
            .three_tier_plan
            .as_ref()
            .is_some_and(|p| p.pinned_ram_offload_masks.iter().any(|m| *m != [0u64; 4]));
        let daily_promoe = promoe_staging_budget_bytes(
            self.cfg.top_k,
            &self.strides[..self.cfg.num_layers],
            daily_has_offload,
        );
        let game_promoe = promoe_staging_budget_bytes(
            self.cfg.top_k,
            &self.strides[..self.cfg.num_layers],
            !self.game_nested_plan_active && (daily_has_offload || self.game_hot_bytes < self.daily_hot_bytes),
        );
        crate::vram_guard::TierResidency {
            mapped_bytes: self.memory.expert_pool.mapped_bytes()
                + self.memory.kv_pool.mapped_bytes()
                + promoe_bytes,
            daily_bytes: self
                .daily_hot_bytes
                .saturating_add(daily_kv)
                .saturating_add(daily_promoe),
            game_bytes: self
                .game_hot_bytes
                .saturating_add(game_kv)
                .saturating_add(game_promoe),
            in_game: self.game,
        }
    }

    /// Zero-D2H, zero-disk-IO hot switch between Daily and Game modes using the resident
    /// `host_expert_mirror` and CUDA `cuMem` 2 MiB VMM physical release/remap.
    pub fn set_game(&mut self, game: bool) -> Result<()> {
        self.check_not_poisoned()?;
        if self.game == game {
            return Ok(());
        }
        let started = std::time::Instant::now();
        self.stream.sync()?;
        let pool = &self.memory.expert_pool;
        let nested_target = crate::vmm::align_up_chunk(self.game_hot_bytes, pool.granularity());
        let nested = (game && self.game_nested_plan_active
            && self.inactive_task_tables.is_some()
            && nested_target <= self.daily_hot_bytes
            && nested_target <= pool.mapped_bytes()).then_some(nested_target);
        let weights = std::mem::take(&mut self.prefill_weights);
        if nested.is_some() && weights.is_resident() {
            // The nested tier already owns every required expert. Retire
            // the independent prefill mapping on the submitting thread
            // while a device-bound worker drains the graph and tier pages.
            // Both releases must finish before publishing the new budget.
            std::thread::scope(|scope| {
                let switch = std::thread::Builder::new().name("wife-gpu-tier".into())
                    .spawn_scoped(scope, move || {
                        crate::cuda_ffi::init_cuda_device(0)?;
                        self.switch_drained_tier(game, nested, started)
                    })?;
                drop(weights);
                match switch.join() {
                    Ok(result) => result,
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            })
        } else {
            drop(weights);
            self.switch_drained_tier(game, nested, started)
        }
    }

    fn switch_drained_tier(
        &mut self, game: bool, nested: Option<usize>, started: std::time::Instant,
    ) -> Result<()> {
        let profile = std::env::var_os("WIFE_PROFILE_TIER").is_some();
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.release_branch_pages()?;
        let drained = started.elapsed();
        self.prefill_workspace = PrefillWorkspace::default();
        let released = started.elapsed();
        self.graph_execs = Default::default();
        self.graph_execs_iso = Default::default();
        self.graph_execs_branch = Default::default();
        self.graph_execs_mtp = [None, None, None];
        self.graph_exec_mtp_m2 = None;
        let graphs = started.elapsed();
        let cap = self.cfg.max_seq_len.min(crate::vram_guard::GAME_MAX_ACTIVE_TOKENS);
        let (daily_kv_bytes, game_kv_bytes) = self.tier_kv_sizes();
        let exp_gran = self.memory.expert_pool.granularity();
        if game {
            let (free, total) = VmmPool::query_vram_info()?;
            let budget = free.saturating_add(self.tier_residency().mapped_bytes)
                .saturating_sub(game_min_free_bytes(total))
                .saturating_sub(game_kv_bytes);
            if let Some(nested_target) = nested.filter(|target| *target <= budget) {
                self.promoe_offload = None;
                self.runtime_three_tier_plan = None;
                self.promoe_planner.clear_banks();
                self.memory.transition_daily_to_game_kv_only(
                    nested_target, game_kv_bytes, self.seq_pos, cap, self.row_bytes,
                )?;
                let mapped = started.elapsed();
                self.active_hot_bytes = nested_target;
                self.game = true;
                self.game_nested_resident = true;
                // Game Mode disables MTP: free ~62 MiB Ping-Pong shadow buffers so games get every MiB!
                self.release_snap_buffers();
                let shadows = started.elapsed();
                self.swap_task_tables();
                self.refresh_tables()?;
                if profile {
                    eprintln!("[TIER] total={:?} drain={drained:?} prefill={:?} graphs={:?} mapping={:?} shadow={:?} tables={:?}",
                        started.elapsed(), released - drained, graphs - released, mapped - graphs,
                        shadows - mapped, started.elapsed() - shadows);
                }
            } else {
                // Drop any Daily-mode ProMoE staging before querying free VRAM so staging is not double-counted.
                self.promoe_offload = None;
                let (free_now, total_vram) = VmmPool::query_vram_info()?;
                let cur_exp = self.memory.expert_pool.mapped_bytes();
                let cur_kv = self.memory.kv_pool.mapped_bytes();
                let free_if_zero_exp_no_lru = free_now
                    .saturating_add(cur_exp)
                    .saturating_add(cur_kv)
                    .saturating_sub(game_kv_bytes);
                let use_promoe = self.three_tier_plan.is_some();
                let lru_bytes: usize = if use_promoe {
                    0
                } else {
                    self.strides[..self.cfg.num_layers]
                        .iter()
                        .map(|&s| (s as usize) * self.game_lru_slots)
                        .sum()
                };
                let promoe_bytes = promoe_staging_budget_bytes(
                    self.cfg.top_k,
                    &self.strides[..self.cfg.num_layers],
                    true,
                );
                let extra_game_bytes = lru_bytes.saturating_add(promoe_bytes);
                let free_if_zero_exp = free_if_zero_exp_no_lru.saturating_sub(extra_game_bytes);
                let min_free = game_min_free_bytes(total_vram);
                let max_keep = free_if_zero_exp.saturating_sub(min_free);
                let mut target_hot = max_keep.min(self.game_hot_bytes).min(cur_exp) / exp_gran * exp_gran;

                // Keep chunks independently trimmable: trim gracefully by exact 2 MiB chunks
                // on small WDDM dips instead of collapsing expert_pool.mapped_bytes() to 0.
                if !self.memory.expert_pool.independently_trimmable() && target_hot < self.game_hot_bytes {
                    target_hot = 0;
                }
                self.memory.transition_daily_to_game_kv_only(
                    target_hot, game_kv_bytes, self.seq_pos, cap, self.row_bytes,
                )?;
                // Closed-loop WDDM guard: ensure free VRAM leaves headroom for ProMoE staging + live game reserve.
                let min_free_before_offload = game_min_free_bytes(total_vram).saturating_add(extra_game_bytes);
                for _ in 0..3 {
                    let (free_chk, _total_chk) = VmmPool::query_vram_info()?;
                    if free_chk >= min_free_before_offload || target_hot == 0 {
                        break;
                    }
                    let deficit = min_free_before_offload - free_chk;
                    let trim = ((deficit + exp_gran - 1) / exp_gran) * exp_gran;
                    target_hot = if self.memory.expert_pool.independently_trimmable() {
                        target_hot.saturating_sub(trim)
                    } else {
                        0
                    };
                    self.memory.expert_pool.resize_mapped(target_hot)?;
                }
                // Keep configured `self.game_hot_bytes` immutable; track runtime mapped size in `active_hot_bytes`.
                self.active_hot_bytes = target_hot;
                self.game = true;
                self.game_nested_resident = false;
                if self.game_nested_plan_active {
                    self.swap_task_tables();
                }
                // Game Mode disables MTP: free ~62 MiB Ping-Pong shadow buffers so games get every MiB!
                self.release_snap_buffers();
                self.refresh_tables()?;
                self.sync_runtime_three_tier_and_promoe()?;
                // Eliminate the ~240-320 MiB double VRAM tax: only allocate legacy GameCache LRU
                // + DmaFeeder when ProMoE clean offload is unavailable and cold experts exist.
                if !self.has_active_promoe_overlap() && !self.all_union_resident_vram() {
                    if let Err(err) = self.bind_game_cache() {
                        self.set_game(false)?;
                        return Err(err);
                    }
                }
            }
        } else {
            // Snapshot Game DMA stats & timeout count before tearing down feeder.
            self.promoe_offload = None;
            if let Some(cache) = self.game_cache.take() {
                let s = cache.feeder.stats();
                self.last_game_dma_stats.promote_batches += s.promote_batches;
                self.last_game_dma_stats.promote_slabs += s.promote_slabs;
                self.last_game_dma_stats.dma_bytes += s.dma_bytes;
                self.last_game_dma_stats.wddm_flushes += s.wddm_flushes;
                self.last_game_dma_stats.max_pending = self.last_game_dma_stats.max_pending.max(s.max_pending);
                let tfb = cache.timeouts(self.game_lru_slots)?;
                self.last_game_timeouts = self.last_game_timeouts.saturating_add(tfb);
                drop(cache);
            }
            let prev_hot = self.active_hot_bytes;
            let (free_now, total_vram) = VmmPool::query_vram_info()?;
            let cur_exp = self.memory.expert_pool.mapped_bytes();
            let cur_kv = self.memory.kv_pool.mapped_bytes();
            let available = daily_residency(free_now, cur_exp.saturating_add(cur_kv),
                crate::vram_guard::query_dxgi_video_memory_info());
            let max_daily = available.min(daily_vram_budget_bytes(total_vram)).saturating_sub(daily_kv_bytes);
            let target_hot = ((max_daily.min(self.daily_hot_bytes)) / exp_gran) * exp_gran;

            if self.memory.layout_mode() == crate::vram_guard::VramLayoutMode::Game {
                if let Some(s) = &mut self.memory.spilled_kv {
                    if s.replay_used.is_some() {
                        s.retained_tokens = self.seq_pos.min(cap);
                        s.replay_used = Some(self.seq_pos - s.retained_tokens);
                    } else {
                        s.retained_tokens = self.seq_pos.saturating_sub(s.spilled_tokens);
                    }
                }
                self.memory.transition_game_to_daily(target_hot, daily_kv_bytes)?;
            } else {
                self.memory.kv_pool.resize_mapped(daily_kv_bytes)?;
                self.memory.expert_pool.resize_mapped(target_hot)?;
            }
            self.upload_hot_range(prev_hot, target_hot)?;
            self.active_hot_bytes = target_hot;
            self.game = false;
            if self.game_nested_plan_active {
                self.swap_task_tables();
                self.game_nested_resident = false;
            }
            self.ensure_snap_buffers()?;
            self.refresh_tables()?;
            self.sync_runtime_three_tier_and_promoe()?;
        }
        Ok(())
    }

    pub fn uses_nested_game_masks(&self) -> bool {
        self.game && self.game_nested_plan_active
    }

    /// Synchronize the live runtime `ThreeTierExpertPlan` and `ProMoECleanOffloadEngine` against
    /// current `self.active_hot_bytes`:
    /// - Tier-0 dead experts stay permanently excluded;
    /// - Clean experts within `active_hot_bytes` are runtime Tier-1 (`VramResident`);
    /// - Clean experts outside `active_hot_bytes` (Daily overflow, Game shrink, or static Tier-2)
    ///   with a valid mirror offset become runtime Tier-2 (`PinnedRamCleanOffload`).
    fn sync_runtime_three_tier_and_promoe(&mut self) -> Result<()> {
        let Some(ref static_plan) = self.three_tier_plan else {
            self.runtime_three_tier_plan = None;
            self.promoe_offload = None;
            self.promoe_planner.clear_banks();
            return Ok(());
        };
        if self.game_nested_resident {
            self.runtime_three_tier_plan = None;
            self.promoe_offload = None;
            self.promoe_planner.clear_banks();
            return Ok(());
        }
        let vram_refs: Vec<&[Option<usize>]> = self
            .blocks
            .iter()
            .chain(&self.mtp_block)
            .map(|b| b.moe.offsets.as_slice())
            .collect();
        let rt_plan = derive_runtime_three_tier_plan(
            static_plan,
            &vram_refs,
            &self.aligned_lens,
            &self.mirror_offsets,
            self.active_hot_bytes,
        )?;
        let host = self.host_expert_mirror.host_ptr() as usize;
        let n = self.cfg.num_experts;
        let total_layers = rt_plan.num_layers;
        // Game Mode disables blk.40 MTP; exclude inactive MTP layer so unmapped MTP experts
        // never trigger spurious ProMoE staging or bypass M=1 CUDA Graphs when trunk is 100% resident.
        let active_layers = if self.game {
            self.blocks.len().min(total_layers)
        } else {
            total_layers
        };
        let has_tier2 = plan_has_active_tier2(&rt_plan, &self.mirror_offsets, active_layers);
        let mut promoe_bindings = Vec::with_capacity(total_layers);
        let mut max_stride = 256usize;
        for l in 0..total_layers {
            max_stride = max_stride.max(self.strides[l] as usize);
            let mut pinned = vec![0usize; n];
            let mut clean_offload_allowed = [0u64; 4];
            if l < active_layers {
                for e in 0..n {
                    if rt_plan
                        .tier_of(l, e)
                        .is_some_and(crate::w4m::ExpertTier::is_pinned_ram_offload)
                    {
                        if let Some(moff) = self.mirror_offsets[l][e] {
                            pinned[e] = host + moff;
                            let w = e >> 6;
                            if w < 4 {
                                clean_offload_allowed[w] |= 1u64 << (e & 63);
                            }
                        }
                    }
                }
            }
            let lens = self.slab_sizes[l * n..(l + 1) * n].to_vec();
            promoe_bindings.push(crate::dma_pipeline::ProMoELayerOffloadBinding {
                pinned_host_ptrs: pinned,
                slab_byte_lens: lens,
                clean_offload_allowed,
            });
        }
        self.promoe_planner.clear_banks();
        self.promoe_offload = if has_tier2 {
            Some(crate::dma_pipeline::ProMoECleanOffloadEngine::new(
                self.cfg.top_k,
                max_stride,
                promoe_bindings,
            )?)
        } else {
            None
        };
        self.runtime_three_tier_plan = Some(rt_plan);
        Ok(())
    }

    fn swap_task_tables(&mut self) {
        if let Some(mut inactive) = self.inactive_task_tables.take() {
            std::mem::swap(&mut self.task_index_map, &mut inactive.task_index_map);
            std::mem::swap(&mut self.d_task_masks, &mut inactive.d_task_masks);
            std::mem::swap(&mut self.d_router_bias, &mut inactive.d_router_bias);
            std::mem::swap(&mut self.d_router_temp, &mut inactive.d_router_temp);
            std::mem::swap(&mut self.d_routed_scale, &mut inactive.d_routed_scale);
            self.inactive_task_tables = Some(inactive);
        }
    }

    /// Install per-task 82-scalar `(layer_router_temp, layer_routed_scale)` calibration onto the
    /// live GPU router without requiring any CUDA Graph recapture (`Qwen4StepParams` carries pointers).
    pub fn set_router_calibration(&mut self, cal: &crate::w4m::RouterCalibrationTable) -> Result<()> {
        self.check_not_poisoned()?;
        let (d_temp, d_scale) =
            Self::build_gpu_router_calibration(&self.task_index_map, self.task_mask_layers(), cal)?;
        self.stream.sync()?;
        self.d_router_temp = d_temp;
        self.d_routed_scale = d_scale;
        Ok(())
    }

    fn invalidate_all_graphs(&mut self) {
        self.graph_execs = Default::default();
        self.graph_execs_iso = Default::default();
        self.graph_execs_branch = Default::default();
        self.graph_execs_mtp = [None, None, None];
        self.graph_exec_mtp_m2 = None;
    }

    /// Bind a shared lock-free `AtomicU32` handle so `LivingBrain` and `WifeBrainKernel` can read
    /// the latest bounded GDN `DeltaS` surprise drift scalar in `[0.0, 1.0]` without locking.
    pub fn bind_gdn_surprise_drift_handle(
        &mut self,
        handle: std::sync::Arc<std::sync::atomic::AtomicU32>,
    ) {
        let cur = self
            .last_gdn_surprise_drift_bits
            .load(std::sync::atomic::Ordering::Acquire);
        handle.store(cur, std::sync::atomic::Ordering::Release);
        self.last_gdn_surprise_drift_bits = handle;
    }

    pub fn gdn_surprise_drift_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicU32> {
        std::sync::Arc::clone(&self.last_gdn_surprise_drift_bits)
    }

    /// Lock-free read of the latest bounded GDN `DeltaS` surprise drift scalar in `[0.0, 1.0]`.
    pub fn last_gdn_surprise_drift(&self) -> f32 {
        let v = f32::from_bits(
            self.last_gdn_surprise_drift_bits
                .load(std::sync::atomic::Ordering::Acquire),
        );
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    }

    pub fn is_branch_in_use(&self) -> bool {
        self.branch_in_use
    }

    pub fn has_cvec_v2(&self) -> bool {
        self.arch7.cvec_v2.is_some()
    }

    fn enqueue_gdn_drift_host_copy(&self, m: usize) -> Result<()> {
        if self.isolated || self.branching || m == 0 {
            return Ok(());
        }
        let Some(ref gdn) = self.arch7.gdn_deltas else {
            return Ok(());
        };
        if !gdn.config.enabled || gdn.token_drift_accum.is_empty() {
            return Ok(());
        }
        let last_idx = (m - 1).min(gdn.token_drift_accum.len() - 1);
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpyAsync(
                    gdn.h_last_drift.host_ptr().cast_mut().cast(),
                    gdn.token_drift_accum.as_ptr().add(last_idx).cast(),
                    std::mem::size_of::<f32>(),
                    crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw(),
                )
            },
            "gdn_deltas_last_drift_d2h",
        )
    }

    fn publish_last_gdn_drift(&self) {
        if self.isolated || self.branching {
            return;
        }
        let Some(ref gdn) = self.arch7.gdn_deltas else {
            return;
        };
        if !gdn.config.enabled {
            return;
        }
        let raw = gdn.h_last_drift.as_slice()[0];
        let denom = self.last_gdn_group_layers.max(1) as f32;
        let bounded = if raw.is_finite() && raw > 0.0 {
            ((raw / denom) * gdn.config.inv_scale()).tanh().clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.last_gdn_surprise_drift_bits
            .store(bounded.to_bits(), std::sync::atomic::Ordering::Release);
    }

    /// Opt-in Arch-7: install or clear a `.w4seka` bundle for one-shot QSA prefill L1 key editing.
    /// Zero decode overhead once `seq_pos >= prefix_tokens`.
    pub fn set_seka_bundle(&mut self, bundle: Option<&crate::arch7_seka::SekaBundle>) -> Result<()> {
        self.check_not_poisoned()?;
        anyhow::ensure!(
            !self.branch_in_use,
            "cannot change SEKA bundle inside an active branch"
        );
        let next = match bundle {
            Some(b) => {
                if b.base_model_blake3 != [0u8; 32] && b.base_model_blake3 != self.base_digest {
                    bail!("SEKA bundle base_model_blake3 mismatch");
                }
                Some(crate::arch7_seka::GpuSekaState::from_bundle(
                    b,
                    self.cfg.qsa_kv_heads,
                    self.cfg.qsa_head_dim,
                )?)
            }
            None => None,
        };
        self.stream.sync()?;
        self.arch7.seka = next;
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.aux_prefix_cache.clear();
        Ok(())
    }

    /// Opt-in I2b: pin `[0, l1_token_end)` L1 prefix blocks in QSA sparse selection and apply
    /// `+pasta_alpha` (default `0.0`, opt-in via `L1PrefixPinConfig::with_alpha`) pre-softmax QK
    /// attention bias for key positions `k < l1_token_end`.
    /// Zero CUDA Graph recaptures (`Qwen4StepParams` carries `qsa_pin_blocks`, `qsa_l1_token_end`, `qsa_pasta_alpha`).
    pub fn set_l1_prefix_pin(&mut self, cfg: crate::arch7_seka::L1PrefixPinConfig) {
        if self.branch_in_use {
            return;
        }
        self.arch7.l1_prefix_pin = cfg.sanitized();
    }

    pub fn l1_prefix_pin(&self) -> crate::arch7_seka::L1PrefixPinConfig {
        self.arch7.l1_prefix_pin
    }

    /// Opt-in Arch-7: pin the first `tokens` L1 prefix tokens with default PASTA `0.0` (disabled when `tokens == 0`).
    pub fn set_qsa_pin_prefix_tokens(&mut self, tokens: usize) {
        if self.branch_in_use {
            return;
        }
        self.arch7.l1_prefix_pin = if tokens > 0 {
            crate::arch7_seka::L1PrefixPinConfig::new(tokens)
        } else {
            crate::arch7_seka::L1PrefixPinConfig::disabled()
        };
    }

    pub fn qsa_pin_prefix_tokens(&self) -> usize {
        self.arch7.l1_prefix_pin.l1_token_end
    }

    /// Opt-in Arch-7: enable or disable 30L GDN 64K DeltaS/DASC on-device bounded surprise prior.
    pub fn set_gdn_deltas_config(
        &mut self,
        cfg: Option<crate::arch7_seka::GdnDeltaSConfig>,
    ) -> Result<()> {
        self.check_not_poisoned()?;
        anyhow::ensure!(
            !self.branch_in_use,
            "cannot change GDN DeltaS config inside an active branch"
        );
        let next = match cfg {
            Some(c) if c.enabled => {
                c.validate()?;
                let mut dasc_head_weights = Vec::with_capacity(self.gdn_states.len());
                for blk in &self.blocks {
                    if let GpuAttnLayer::Gdn(g) = &blk.attn {
                        let a_log = g.a_log.to_vec()?;
                        let dt_bias = g.dt_bias.to_vec()?;
                        let prof = crate::arch7_seka::compute_dasc_layer_horizon(
                            &a_log,
                            &dt_bias,
                            c.dasc_horizon_power,
                        )?;
                        dasc_head_weights.push(DeviceBuffer::from_slice(&prof.head_weights)?);
                    }
                }
                let max_blocks = (self.cfg.max_seq_len / self.cfg.qsa_compress_ratio.max(1)).max(1);
                let n_qsa = self.qsa_kv_states.len();
                let mut qsa_block_drift = Vec::with_capacity(n_qsa);
                let mut qsa_drift_tail = Vec::with_capacity(n_qsa);
                let mut qsa_snap_drift_tail = Vec::with_capacity(n_qsa);
                for _ in 0..n_qsa {
                    qsa_block_drift.push(DeviceBuffer::from_slice(&vec![0.0f32; max_blocks])?);
                    qsa_drift_tail.push(DeviceBuffer::from_slice(&vec![
                        0.0f32;
                        self.cfg.qsa_compress_ratio.max(1)
                    ])?);
                    qsa_snap_drift_tail.push(DeviceBuffer::from_slice(&vec![
                        0.0f32;
                        self.cfg.qsa_compress_ratio.max(1)
                    ])?);
                }
                let token_drift_accum =
                    DeviceBuffer::from_slice(&vec![0.0f32; PREFILL_TILE_TOKENS.max(4)])?;
                let init_norms = DeviceBuffer::from_slice(&vec![0.0f32; self.cfg.gdn_nv.max(1)])?;
                let h_last_drift = PinnedMappedBuffer::alloc(1)?;
                Some(crate::arch7_seka::GpuGdnDeltaSState {
                    config: c,
                    dasc_head_weights,
                    qsa_block_drift,
                    qsa_drift_tail,
                    qsa_snap_drift_tail,
                    token_drift_accum,
                    init_norms,
                    h_last_drift,
                })
            }
            _ => None,
        };
        self.stream.sync()?;
        self.arch7.gdn_deltas = next;
        if self.arch7.gdn_deltas.is_none() {
            self.last_gdn_surprise_drift_bits
                .store(0.0f32.to_bits(), std::sync::atomic::Ordering::Release);
        }
        self.checkpoint_epoch = std::sync::Arc::new(());
        self.invalidate_all_graphs();
        Ok(())
    }

    /// Opt-in Arch-7: install or clear a `< 2 MiB` `.w4mem` Memory Inception pre-RoPE rule-slot bank.
    pub fn set_memory_inception_bank(
        &mut self,
        bank: Option<&crate::arch7_seka::MemoryInceptionBank>,
    ) -> Result<()> {
        self.check_not_poisoned()?;
        anyhow::ensure!(
            !self.branch_in_use,
            "cannot change Memory Inception bank inside an active branch"
        );
        let next = match bank {
            Some(b) => {
                if b.base_model_blake3 != [0u8; 32] && b.base_model_blake3 != self.base_digest {
                    bail!("MemoryInceptionBank base_model_blake3 mismatch");
                }
                let upload_cfg = crate::arch7_seka::MemInceptionGpuUploadConfig {
                    qsa_kv_heads: self.cfg.qsa_kv_heads,
                    qsa_head_dim: self.cfg.qsa_head_dim,
                    rotary_dim: self.cfg.rotary_dim,
                    rope_theta: self.cfg.rope_theta,
                    mrope_sec_h: self.cfg.mrope_sec_h,
                    mrope_sec_w: self.cfg.mrope_sec_w,
                };
                Some(crate::arch7_seka::GpuMemInceptionState::from_bank(
                    b,
                    &upload_cfg,
                    &self.stream,
                )?)
            }
            None => None,
        };
        self.stream.sync()?;
        self.arch7.mem_inception = next;
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.aux_prefix_cache.clear();
        self.invalidate_all_graphs();
        Ok(())
    }

    /// Opt-in Arch-7: install or clear a unified `.w4cv` v1/v2 bundle.
    /// - In `STEERING_MODE_ANGULAR_GCAD`, uses tangent-space norm-preserving rotation + GCAD cropping
    ///   supporting 16 emotions + `ja_lock` + `anti_assistant_axis` with zero Graph recaptures on weight updates.
    /// - In `STEERING_MODE_LINEAR` (including legacy `.w4cv` v1 assets), populates `d_cvec_f16` seamlessly.
    pub fn set_cvec_v2_bundle(
        &mut self,
        bundle: Option<&crate::arch7_seka::W4CvV2Bundle>,
    ) -> Result<()> {
        self.check_not_poisoned()?;
        anyhow::ensure!(
            !self.branch_in_use,
            "cannot change .w4cv v2 bundle inside an active branch"
        );
        let mut next_v2 = None;
        let mut next_v1_f16: Option<Option<DeviceBuffer<u16>>> = None;
        if let Some(b) = bundle {
            if b.header.base_model_blake3 != [0u8; 32]
                && b.header.base_model_blake3 != self.base_digest
            {
                bail!(".w4cv v2 base_model_blake3 mismatch");
            }
            if b.header.steering_mode == crate::arch7_seka::STEERING_MODE_LINEAR {
                anyhow::ensure!(
                    b.header.hidden_size as usize == self.cfg.hidden_size
                        && b.header.layer_start as usize == self.cfg.cvec_start_layer
                        && b.header.layer_end_inclusive as usize == self.cfg.cvec_end_inclusive
                        && b.axis_names.len() == W4CV_ORDER.len(),
                    "linear .w4cv shape mismatch against model cvec window"
                );
                let mut source = [0usize; 16];
                for (slot, key) in source.iter_mut().zip(W4CV_ORDER) {
                    *slot = b
                        .axis_names
                        .iter()
                        .position(|n| n == key)
                        .with_context(|| format!("missing canonical linear .w4cv channel {key}"))?;
                }
                let d = self.cfg.hidden_size;
                let nl = b.header.num_layers as usize;
                let mut f16_data = Vec::with_capacity(nl * 16 * d);
                for li in 0..nl {
                    for &src_c in &source {
                        let off = (li * 16 + src_c) * d;
                        for &v in &b.vectors[off..off + d] {
                            f16_data.push(f32_to_f16(v));
                        }
                    }
                }
                next_v1_f16 = Some(Some(DeviceBuffer::from_slice(&f16_data)?));
            } else {
                next_v2 = Some(crate::arch7_seka::GpuCvecV2State::from_bundle(
                    b,
                    self.cfg.hidden_size,
                )?);
            }
        } else {
            next_v1_f16 = Some(None);
        }
        self.stream.sync()?;
        self.arch7.cvec_v2 = next_v2;
        if let Some(v1_opt) = next_v1_f16 {
            self.d_cvec_f16 = v1_opt;
        }
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.aux_prefix_cache.clear();
        self.invalidate_all_graphs();
        Ok(())
    }

    /// Update functional `.w4cv v2` axis weights (e.g. `ja_lock`, `anti_assistant_axis`) without recapturing graphs.
    pub fn set_cvec_v2_axis_weights(&mut self, weights: &HashMap<String, f32>) -> Result<()> {
        self.check_not_poisoned()?;
        anyhow::ensure!(
            !self.branch_in_use,
            "cannot update .w4cv v2 axis weights inside an active branch"
        );
        let Some(ref mut cv2) = self.arch7.cvec_v2 else {
            bail!("no .w4cv v2 bundle installed");
        };
        cv2.set_axis_weights(weights, &self.stream)
    }

    /// Install per-task 82-scalar `(layer_router_temp, layer_routed_scale)` onto the inactive
    /// nested Game task tables so `set_game(true)` activates them atomically.
    pub fn set_game_router_calibration(
        &mut self,
        cal: &crate::w4m::RouterCalibrationTable,
    ) -> Result<()> {
        self.check_not_poisoned()?;
        let Some(ref mut inactive) = self.inactive_task_tables else {
            bail!("no inactive nested game task tables loaded");
        };
        let tasks = inactive.task_index_map.len().max(1);
        let layers = (inactive.d_task_masks.len() / (tasks * 4)).max(1);
        let (d_temp, d_scale) =
            Self::build_gpu_router_calibration(&inactive.task_index_map, layers, cal)?;
        self.stream.sync()?;
        inactive.d_router_temp = d_temp;
        inactive.d_routed_scale = d_scale;
        Ok(())
    }

    pub fn router_bias_bytes(&self) -> usize {
        self.d_router_bias.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<u16>())
    }

    pub fn has_router_calibration(&self) -> bool {
        self.d_router_temp.is_some() || self.d_routed_scale.is_some()
    }

    /// Enable or disable lightweight opt-in per-layer `[num_experts]` router statistics
    /// recording (prefill vs decode softmax mass and top-k hit counts across all MoE layers).
    /// Zero runtime overhead when disabled.
    pub fn set_router_stats_enabled(&mut self, enabled: bool) {
        if enabled {
            let total_layers = self.cfg.num_layers + usize::from(self.mtp_block.is_some());
            self.router_stats = Some(crate::w4m::RouterStatsAccumulator::new(
                total_layers,
                self.cfg.num_experts,
            ));
        } else {
            self.router_stats = None;
        }
    }

    pub fn reset_router_stats(&mut self) {
        if let Some(ref mut stats) = self.router_stats {
            stats.reset();
        }
    }

    /// Return the accumulated router statistics since the last reset/take and reset counters
    /// in place while keeping recording armed. Returns `None` if recording is disabled.
    pub fn take_router_stats(&mut self) -> Option<crate::w4m::RouterStatsAccumulator> {
        let stats = self.router_stats.as_mut()?;
        let snap = stats.clone();
        stats.reset();
        Some(snap)
    }

    fn record_router_stats_raw(
        &mut self,
        layer: usize,
        m_tokens: usize,
        phase: crate::w4m::RouterStatsPhase,
        logits_ptr: *const f32,
        ids_ptr: *const i32,
    ) -> Result<()> {
        let Some(ref mut stats) = self.router_stats else {
            return Ok(());
        };
        record_router_stats_into(
            stats,
            &self.stream,
            GpuRouterRead {
                layer,
                m_tokens,
                num_experts: self.cfg.num_experts,
                top_k: self.cfg.top_k,
                phase,
                logits_ptr,
                ids_ptr,
            },
        )
    }

    pub fn vram_telemetry(&self) -> Result<RunnerVramTelemetry> {
        let (free, total) = VmmPool::query_vram_info()?;
        let hot_limit = self.active_hot_bytes;
        let mut resident = 0usize;
        for (l, blk) in self.blocks.iter().chain(&self.mtp_block).enumerate() {
            for (e, off) in blk.moe.offsets.iter().enumerate() {
                if let Some(off) = off {
                    if off.saturating_add(self.aligned_lens[l][e]) <= hot_limit {
                        resident += 1;
                    }
                }
            }
        }
        Ok(RunnerVramTelemetry {
            cuda_used_bytes: total.saturating_sub(free),
            cuda_free_bytes: free,
            cuda_total_bytes: total,
            expert_vram_mapped_bytes: self.memory.expert_pool.mapped_bytes(),
            expert_host_mirror_bytes: self.host_expert_mirror.len(),
            kv_vram_mapped_bytes: self.memory.kv_pool.mapped_bytes(),
            active_hot_bytes: self.active_hot_bytes,
            daily_hot_bytes: self.daily_hot_bytes,
            game_hot_bytes: self.game_hot_bytes,
            total_union_experts: self.total_union_experts,
            vram_resident_experts: resident,
            daily_hot_per_layer: self.daily_hot_per_layer,
            game_hot_per_layer: self.game_hot_per_layer,
            is_game_mode: self.game,
            nested_game_resident: self.game_nested_resident,
            router_bias_bytes: self.router_bias_bytes(),
            branch_mapped_bytes: self.branch_mapped_bytes(),
            branch_vmm_resizes: self.branch_resizes,
            branch_prefix_tokens_reused: self.branch_reused,
            spill_d2h_bytes: self.memory.spill_d2h_bytes,
            pending_archive_tokens: self.memory.pending_archive_tokens(),
        })
    }

    /// Use `blk.40` MTP draft lookahead expert predictions to asynchronously prefetch
    /// Tier-2 clean Pinned-RAM slabs into monotonic free slots of the standby staging bank.
    /// Hard-enforces Tier-0 (`PrunedDead`) exclusion.
    pub fn prefetch_mtp_tier2_experts(
        &mut self,
        layer: usize,
        predicted_experts: &[i32],
    ) -> Result<Vec<crate::dma_pipeline::StagedExpertSlot>> {
        let Some(ref plan) = self.runtime_three_tier_plan.as_ref().or(self.three_tier_plan.as_ref()) else {
            return Ok(Vec::new());
        };
        let staged = self
            .promoe_planner
            .enqueue_mtp_lookahead(layer, predicted_experts, plan)?;
        if !staged.is_empty() {
            if let Some(ref mut offload) = self.promoe_offload {
                let bank = staged[0].bank;
                let pairs: Vec<(usize, u16)> = staged
                    .iter()
                    .map(|s| (s.staging_slot, s.expert_id))
                    .collect();
                let _ = offload.submit_tier2_async_h2d(layer, bank, &pairs)?;
            }
        }
        Ok(staged)
    }

    pub fn promoe_overlap_stats(&self) -> crate::dma_pipeline::ProMoEOverlapStats {
        self.promoe_planner.stats
    }

    pub fn game_dma_stats(&self) -> (DmaFeederStats, u32) {
        let mut st = self.last_game_dma_stats.clone();
        let mut timeouts = self.last_game_timeouts;
        if let Some(cache) = &self.game_cache {
            let cur = cache.feeder.stats();
            st.promote_batches += cur.promote_batches;
            st.promote_slabs += cur.promote_slabs;
            st.dma_bytes += cur.dma_bytes;
            st.wddm_flushes += cur.wddm_flushes;
            st.max_pending = st.max_pending.max(cur.max_pending);
            if let Ok(count) = cache.timeouts(self.game_lru_slots) {
                timeouts = timeouts.saturating_add(count);
            }
        }
        (st, timeouts)
    }

    pub fn tokenizer_config_json(&self) -> &serde_json::Value {
        &self.tokenizer_config_json
    }

    pub fn config(&self) -> &Qwen4RuntimeConfig {
        &self.cfg
    }

    pub fn is_game_mode(&self) -> bool {
        self.game
    }

    /// Replace only GPU task masks and optional `router_bias` over already-resident experts
    /// (fails if any task mask references an expert not loaded in `self.blocks`).
    pub fn switch_task_masks(&mut self, plan: &ActiveUnionPlan) -> Result<()> {
        anyhow::ensure!(!self.game_nested_resident, "cannot replace an active nested Game table independently");
        if plan.task_bitmasks.is_empty() {
            bail!("empty task mask plan");
        }
        let n = self.cfg.num_experts;
        let hot_limit = self.active_hot_bytes;
        for (l, blk) in self.blocks.iter().chain(&self.mtp_block).enumerate() {
            for (tid, mask) in &plan.task_bitmasks {
                let mut valid_cnt = 0usize;
                for e in 0..n {
                    let active = (mask[l][e >> 6] & (1u64 << (e & 63))) != 0;
                    if active {
                        let in_vram = blk.moe.offsets[e]
                            .is_some_and(|voff| voff.saturating_add(self.aligned_lens[l][e]) <= hot_limit);
                        let in_mirror = self.mirror_offsets[l][e].is_some();
                        if !in_vram && !in_mirror {
                            bail!("task mask {} layer {l} references unloaded expert {e}", tid.0);
                        }
                        valid_cnt += 1;
                    }
                }
                if valid_cnt < self.cfg.top_k {
                    bail!(
                        "task mask {} layer {l} has only {valid_cnt} valid experts (< top_k={})",
                        tid.0,
                        self.cfg.top_k
                    );
                }
            }
        }
        let (tasks, masks, bias) = Self::build_gpu_task_tables(plan, n)?;
        let (d_temp, d_scale) = if !plan.router_calibration.is_empty() {
            Self::build_gpu_router_calibration(&tasks, plan.num_layers(), &plan.router_calibration)?
        } else if let Some(ref base_cal) = self.w4m_router_calibration {
            let expanded = base_cal.for_tasks(tasks.keys().cloned().map(crate::w4m::TaskId));
            Self::build_gpu_router_calibration(&tasks, plan.num_layers(), &expanded)?
        } else {
            (None, None)
        };
        self.stream.sync()?;
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.release_branch_pages()?;
        self.graph_execs = Default::default();
        self.graph_execs_iso = Default::default();
        self.graph_execs_branch = Default::default();
        self.graph_execs_mtp = [None, None, None];
        self.graph_exec_mtp_m2 = None;
        self.task_index_map = tasks;
        self.d_task_masks = masks;
        self.d_router_bias = bias;
        self.d_router_temp = d_temp;
        self.d_routed_scale = d_scale;
        Ok(())
    }

    /// Build a strictly VRAM-resident subset mask for `base_task` (0 Host Miss, 0 PCIe DMA)
    /// so benchmarks can report exact apples-to-apples Step 3/4/5 kernel ceiling alongside
    /// the legacy `masks_ja` cold-miss path.
    /// Exact per-task layer stride stored in `self.d_task_masks` (derived dynamically from the
    /// live GPU mask table -- never hardcoded to 41!).
    #[inline]
    fn task_mask_layers(&self) -> usize {
        let tasks = self.task_index_map.len().max(1);
        (self.d_task_masks.len() / (tasks * 4)).max(1)
    }

    pub fn vram_resident_mask_plan(&self, base_task: &str) -> Result<ActiveUnionPlan> {
        let task_idx = *self
            .task_index_map
            .get(base_task)
            .with_context(|| format!("unknown task {base_task}"))?;
        let n = self.cfg.num_experts;
        let total_layers = self.task_mask_layers();
        let masks_host = self.d_task_masks.to_vec()?;
        let mut out_mask = vec![[0u64; 4]; total_layers];
        let mut layer_union_experts: Vec<Vec<u16>> = vec![Vec::new(); total_layers];
        let mut layer_mass: Vec<Vec<(u16, f32)>> = vec![Vec::new(); total_layers];
        let mut global_to_pool_slot = vec![vec![-1i16; n]; total_layers];
        for (l, blk) in self.blocks.iter().chain(&self.mtp_block).enumerate() {
            let base_off = (task_idx * total_layers + l) * 4;
            let mut cnt = 0usize;
            for e in 0..n {
                let in_task = (masks_host[base_off + (e >> 6)] & (1u64 << (e & 63))) != 0;
                let in_vram = blk.moe.offsets.get(e).copied().flatten().is_some_and(|off| {
                    let len = self.aligned_lens.get(l).and_then(|r| r.get(e)).copied().unwrap_or(0);
                    off + len <= self.active_hot_bytes
                });
                if in_task && in_vram {
                    out_mask[l][e >> 6] |= 1u64 << (e & 63);
                    layer_union_experts[l].push(e as u16);
                    layer_mass[l].push((e as u16, 1.0));
                    global_to_pool_slot[l][e] = cnt as i16;
                    cnt += 1;
                }
            }
            if cnt < self.cfg.top_k {
                bail!("layer {l} has only {cnt} VRAM-resident experts (< top_k={})", self.cfg.top_k);
            }
        }
        let mut task_bitmasks = HashMap::new();
        task_bitmasks.insert(crate::w4m::TaskId(base_task.to_string()), out_mask);
        Ok(ActiveUnionPlan {
            num_layers: total_layers,
            num_experts: n,
            layer_union_experts,
            global_to_pool_slot,
            task_bitmasks,
            task_router_bias: HashMap::new(),
            layer_weighted_mass: layer_mass,
            router_calibration: crate::w4m::RouterCalibrationTable::default(),
        })
    }

    pub fn vocab_size(&self)->usize {self.cfg.vocab_size}
    pub fn context_limit(&self)->usize {self.capacity()}
    pub fn spill_tokens(&self)->usize {self.memory.spilled_kv.as_ref().map_or(0,|s|s.spilled_tokens)}

    /// Live `.w4m` model identity metadata `(base_model_blake3_hex, hidden_size, moe_intermediate)`.
    pub fn model_metadata(&self) -> (String, usize, usize) {
        let hex: String = self.base_digest.iter().map(|b| format!("{b:02x}")).collect();
        (hex, self.cfg.hidden_size, self.cfg.moe_intermediate)
    }

    fn restore_game_offload(&mut self) -> Result<()> {
        self.sync_runtime_three_tier_and_promoe()?;
        if !self.has_active_promoe_overlap() && !self.all_union_resident_vram() {
            self.bind_game_cache()?;
        }
        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp_block.is_some() && !self.game
    }

    fn release_snap_buffers(&mut self) {
        self.d_snap_res_hc = None;
        self.d_snap_gdn_states.clear();
        self.d_snap_gdn_convs.clear();
        self.d_snap_ple_hist = None;
        self.d_snap_qsa_tails.clear();
        self.d_snap_mtp_tail = None;
        self.d_snap_logits = None;
        self.d_snap_allocated = false;
    }

    fn ensure_snap_buffers(&mut self) -> Result<()> {
        if self.d_snap_allocated {
            return Ok(());
        }
        let hc_dim = self.cfg.hc_count * self.cfg.hidden_size;
        self.d_snap_res_hc = Some(DeviceBuffer::<f32>::alloc(3 * hc_dim)?);
        self.d_snap_gdn_states = DeviceBuffer::matching_group(self.gdn_states.iter())?;
        self.d_snap_gdn_convs = DeviceBuffer::matching_group(self.gdn_convs.iter())?;
        self.d_snap_ple_hist = self.ple_conv_hist.as_ref().map(|p| DeviceBuffer::<f32>::alloc(p.len())).transpose()?;
        self.d_snap_qsa_tails = DeviceBuffer::matching_group(self.qsa_kv_states.iter().map(|q| &q.raw_idx_k_tail))?;
        self.d_snap_mtp_tail = self.mtp_qsa_kv.as_ref().map(|q| DeviceBuffer::<f32>::alloc(q.raw_idx_k_tail.len())).transpose()?;
        self.d_snap_logits = Some(DeviceBuffer::<f32>::alloc(self.cfg.vocab_size)?);
        self.d_snap_allocated = true;
        Ok(())
    }

    fn save_branch_snapshot_d2d(&self) -> Result<()> {
        self.transfer_branch(true, self.last_m, self.last_logits_valid)
    }

    /// Exact integer count check: returns true iff every union expert assigned to any active layer
    /// (aligned_lens[l][e] > 0) is currently mapped inside `0..self.active_hot_bytes`.
    /// In Game Mode, disabled `blk.40` MTP is excluded so trunk-only residency is evaluated cleanly.
    fn all_union_resident_vram(&self) -> bool {
        if self.game && self.game_nested_resident {
            return self.game_cache.is_none();
        }
        if self.game {
            all_assigned_experts_resident(
                self.blocks.iter().map(|b| b.moe.offsets.as_slice()),
                &self.aligned_lens,
                self.active_hot_bytes,
            )
        } else {
            all_assigned_experts_resident(
                self.blocks.iter().chain(&self.mtp_block).map(|b| b.moe.offsets.as_slice()),
                &self.aligned_lens,
                self.active_hot_bytes,
            )
        }
    }

    fn can_use_post_row0_snap(&self, m: usize) -> bool {
        m == 2
            && self.d_snap_allocated
            && !self.branch_in_use
            && !self.game
            && !self.isolated
            && !self.branching
            && self.cfg.gdn_d == 128
    }

    fn restore_post_row0_d2d(&self) -> Result<()> {
        self.queue_row0_restore(std::ptr::null())
    }

    fn recurrent_pairs(&self) -> impl Iterator<Item = (&DeviceBuffer<f32>, &DeviceBuffer<f32>)> {
        self.gdn_states.iter().zip(&self.d_snap_gdn_states)
            .chain(self.gdn_convs.iter().zip(&self.d_snap_gdn_convs))
            .chain(self.ple_conv_hist.iter().zip(&self.d_snap_ple_hist))
            .chain(self.qsa_kv_states.iter().map(|kv| &kv.raw_idx_k_tail).zip(&self.d_snap_qsa_tails))
    }

    fn queue_ranges(&self, ranges: &[crate::cuda_ffi::Qwen4RestoreRange], decision: *const i32) -> Result<()> {
        check_rt(unsafe {
            crate::cuda_ffi::qwen4_restore_ranges(ranges.as_ptr(), ranges.len() as i32, decision, self.stream.raw())
        }, "recurrent ranges D2D")
    }

    fn queue_row0_restore(&self, decision: *const i32) -> Result<()> {
        anyhow::ensure!(self.d_snap_allocated, "missing post-row-0 state");
        let mut ranges = Vec::with_capacity(self.recurrent_pairs().size_hint().0 + self.qsa_kv_states.len());
        for (dst, src) in self.recurrent_pairs() {
            anyhow::ensure!(dst.len() == src.len(), "invalid post-row-0 range");
            ranges.push(crate::cuda_ffi::Qwen4RestoreRange {
                dst: dst.as_ptr().cast_mut(), src: src.as_ptr(), count: src.len(),
            });
        }
        if let Some(ref gdn) = self.arch7.gdn_deltas {
            for (dst, src) in gdn.qsa_drift_tail.iter().zip(&gdn.qsa_snap_drift_tail) {
                ranges.push(crate::cuda_ffi::Qwen4RestoreRange {
                    dst: dst.as_ptr().cast_mut(), src: src.as_ptr(), count: src.len(),
                });
            }
        }
        self.queue_ranges(&ranges, decision)
    }

    fn transfer_branch(&self, save: bool, rows: usize, logits: bool) -> Result<()> {
        anyhow::ensure!(self.d_snap_allocated && rows <= 3, "invalid branch snapshot");
        let pairs = self.recurrent_pairs()
            .chain(self.mtp_qsa_kv.iter().map(|kv| &kv.raw_idx_k_tail).zip(&self.d_snap_mtp_tail))
            .chain(std::iter::once(&self.d_res_hc).zip(&self.d_snap_res_hc));
        let mut ranges = Vec::with_capacity(pairs.size_hint().0 + 1);
        let mut add = |live: *const f32, backup: *const f32, count| {
            let (dst, src) = if save { (backup, live) } else { (live, backup) };
            ranges.push(crate::cuda_ffi::Qwen4RestoreRange { dst: dst.cast_mut(), src, count });
        };
        for (live, backup) in pairs {
            anyhow::ensure!(live.len() == backup.len(), "invalid branch range");
            add(live.as_ptr(), backup.as_ptr(), live.len());
        }
        if !self.isolated {
            if let Some(ref gdn) = self.arch7.gdn_deltas {
                for (live, backup) in gdn.qsa_drift_tail.iter().zip(&gdn.qsa_snap_drift_tail) {
                    anyhow::ensure!(live.len() == backup.len(), "invalid drift tail branch range");
                    add(live.as_ptr(), backup.as_ptr(), live.len());
                }
            }
        }
        if logits && rows > 0 {
            let backup = self.d_snap_logits.as_ref().context("missing branch logits")?;
            let off = (rows - 1) * self.cfg.vocab_size;
            add(unsafe { self.d_logits.as_ptr().add(off) }, backup.as_ptr(), self.cfg.vocab_size);
        }
        self.queue_ranges(&ranges, std::ptr::null())
    }

    fn save_verify_state(&self) -> Result<Option<GpuStateSnapshot>> {
        let mut backup = None;
        if self.d_snap_allocated && !self.branch_in_use {
            self.save_branch_snapshot_d2d()?;
        } else {
            self.save_checkpoint(&mut backup)?;
        }
        Ok(backup)
    }

    fn restore_verify_state(&mut self, cursor: Cursor, backup: Option<&GpuStateSnapshot>) -> Result<()> {
        if let Some(checkpoint) = backup {
            self.rewind_checkpoint(checkpoint)?;
        } else {
            self.transfer_branch(false, cursor.last_m, cursor.logits)?;
            self.set_cursor(cursor);
        }
        self.stream.sync()
    }

    fn cursor(&self) -> Cursor {
        Cursor {
            seq: self.seq_pos, rope: self.rope_pos, last_m: self.last_m,
            last_two: self.last_two_tokens, logits: self.last_logits_valid,
            mtp: self.mtp_pos, valid: self.mtp_history_valid, pending: self.mtp_pending_kv,
        }
    }

    fn set_cursor(&mut self, cursor: Cursor) {
        self.seq_pos = cursor.seq;
        self.rope_pos = cursor.rope;
        self.last_m = cursor.last_m;
        self.last_two_tokens = cursor.last_two;
        self.last_logits_valid = cursor.logits;
        self.mtp_pos = cursor.mtp;
        self.mtp_history_valid = cursor.valid;
        self.mtp_pending_kv = cursor.pending;
    }

    fn checkpoint_parts(&self) -> impl Iterator<Item = &DeviceBuffer<f32>> {
        self.gdn_states.iter().chain(&self.gdn_convs).chain(&self.ple_conv_hist)
            .chain(self.qsa_kv_states.iter().map(|kv| &kv.raw_idx_k_tail))
            .chain(self.mtp_qsa_kv.iter().filter(|_| !self.isolated).map(|kv| &kv.raw_idx_k_tail))
            .chain(
                self.arch7
                    .gdn_deltas
                    .iter()
                    .filter(|_| !self.isolated)
                    .flat_map(|g| g.qsa_drift_tail.iter()),
            )
            .chain([&self.d_res_hc])
    }

    fn checkpoint_len(&self) -> usize {
        self.checkpoint_parts().map(DeviceBuffer::len).sum::<usize>() + self.cfg.vocab_size
    }

    fn transfer_checkpoint(&self, packed: &DeviceBuffer<f32>, cursor: Cursor, save: bool) -> Result<()> {
        anyhow::ensure!(packed.len() == self.checkpoint_len() && cursor.last_m <= 3, "checkpoint shape");
        let mut offset = 0;
        let mut ranges = Vec::with_capacity(self.checkpoint_parts().size_hint().0 + 1);
        let mut add = |live: *const f32, count: usize| {
            let base = unsafe { packed.as_ptr().add(offset) };
            let (dst, src) = if save { (base, live) } else { (live, base) };
            ranges.push(crate::cuda_ffi::Qwen4RestoreRange { dst: dst.cast_mut(), src, count });
            offset += count;
        };
        for part in self.checkpoint_parts() { add(part.as_ptr(), part.len()); }
        // Only the last logits row is live. All residual rows remain available
        // for pending MTP replay across a branch or prompt checkpoint.
        if cursor.logits && cursor.last_m > 0 {
            let off = (cursor.last_m - 1) * self.cfg.vocab_size;
            add(unsafe { self.d_logits.as_ptr().add(off) }, self.cfg.vocab_size);
        }
        self.queue_ranges(&ranges, std::ptr::null())
    }

    pub fn save_checkpoint(&self, slot: &mut Option<GpuStateSnapshot>) -> Result<()> {
        let len = self.checkpoint_len();
        self.check_not_poisoned()?;
        let state = match slot.take() {
            Some(old) if old.state.len() == len && std::sync::Arc::strong_count(&old.state) == 1 => old.state,
            _ => std::sync::Arc::new(DeviceBuffer::alloc(len)?),
        };
        let cursor = self.cursor();
        self.transfer_checkpoint(&state, cursor, true)?;
        *slot = Some(GpuStateSnapshot {
            state, cursor, epoch: self.checkpoint_epoch.clone(), isolated: self.isolated,
        });
        Ok(())
    }

    pub fn rewind_checkpoint(&mut self, checkpoint: &GpuStateSnapshot) -> Result<()> {
        self.check_not_poisoned()?;
        anyhow::ensure!(std::sync::Arc::ptr_eq(&self.checkpoint_epoch, &checkpoint.epoch)
            && self.isolated == checkpoint.isolated && checkpoint.position() <= self.seq_pos
            && checkpoint.position() <= self.capacity() && checkpoint.state.len() == self.checkpoint_len(),
            "checkpoint outside live prefix");
        self.transfer_checkpoint(&checkpoint.state, checkpoint.cursor, false)?;
        self.set_cursor(checkpoint.cursor);
        Ok(())
    }

    pub fn with_branch<T>(&mut self, isolated: bool, run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        // Zero-copy prefix branches in Daily mode retain 1 warm branch VMM chunk to avoid
        // repeated cuMemMap/cuMemUnmap thrashing across back-to-back aux calls; Game mode
        // always releases 100% of branch pages immediately on exit.
        let retain = !isolated && !self.game;
        self.branch_scope(isolated, retain, None, run)
    }

    pub fn aux_prefix_hits(&self) -> u64 {
        self.aux_prefix_hits
    }

    pub fn aux_prefix_entries(&self) -> usize {
        self.aux_prefix_cache.len()
    }

    /// Only the native task path opts into keeping an isolated burst resident and reusing
    /// compatible multi-task auxiliary prefixes across alternating aux branches.
    #[allow(clippy::too_many_arguments)]
    pub fn with_task_branch<T>(
        &mut self, _logical: &str, task: &str, lora: &[f32; 4], tokens: &[u32], boundary: usize,
        cancel: &dyn Fn() -> bool, run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<Option<T>> {
        anyhow::ensure!(boundary <= tokens.len(), "invalid task prefix");
        let bits = lora.map(f32::to_bits);
        let lookup = AuxPrefixLookup {
            base_digest: self.base_digest,
            asset_epoch: self.aux_asset_epoch,
            game: self.game,
            task,
            lora_bits: bits,
            steer_enabled: false,
            cvec_bits: [0u32; 16],
        };
        let hot_match = self
            .task_prefix
            .as_ref()
            .is_some_and(|p| p.key.matches_lookup(&lookup, tokens, boundary));
        let mut cached_restore: Option<(AuxPrefixKey, GpuStateSnapshot, std::sync::Arc<DeviceBuffer<u8>>)> = None;
        if !hot_match {
            self.task_prefix = None;
            if !self.game && boundary > 0 {
                if let Some((hit_key, payload)) = self
                    .aux_prefix_cache
                    .find_longest_match(&lookup, tokens, boundary)
                {
                    cached_restore = Some((
                        hit_key.clone(),
                        payload.checkpoint.clone(),
                        std::sync::Arc::clone(&payload.keys),
                    ));
                }
            }
        }
        if cancel() { return Ok(None); }
        let resume = self.task_prefix.as_mut().and_then(|p| p.paused.take())
            .filter(|(ids, cursor)| ids == tokens && cursor.seq == tokens.len())
            .map(|(_, cursor)| cursor);
        let mut restore_keepalive: Option<std::sync::Arc<DeviceBuffer<u8>>> = None;
        let out = self.branch_scope(true, true, resume, |r| {
            if r.seq_pos == 0 {
                if let Some((hit_key, hit_ckpt, hit_keys)) = cached_restore.take() {
                    let pos = hit_key.tokens.len();
                    r.ensure_kv_mapped(pos)?;
                    r.transfer_isolated_prefix(&hit_keys, pos, false)?;
                    // Keep the restored device buffer alive until `branch_scope` syncs `self.stream`.
                    restore_keepalive = Some(hit_keys);
                    r.transfer_checkpoint(&hit_ckpt.state, hit_ckpt.cursor, false)?;
                    r.set_cursor(hit_ckpt.cursor);
                    r.task_prefix = Some(TaskPrefix {
                        key: hit_key,
                        checkpoint: hit_ckpt,
                        paused: None,
                    });
                    r.aux_prefix_hits += 1;
                }
            }
            r.branch_reused += r.seq_pos as u64;
            if resume.is_some() { return run(r).map(Some); }
            if boundary > r.seq_pos {
                if !r.prefill_interruptible(&tokens[r.seq_pos..boundary], task, false, &[0.; 16], lora, cancel)? {
                    return Ok(None);
                }
                let mut slot = r.task_prefix.take().map(|p| p.checkpoint);
                r.save_checkpoint(&mut slot)?;
                let checkpoint = slot.unwrap();
                let key = AuxPrefixKey {
                    base_digest: r.base_digest,
                    asset_epoch: r.aux_asset_epoch,
                    game: r.game,
                    task: task.to_owned(),
                    lora_bits: bits,
                    steer_enabled: false,
                    cvec_bits: [0u32; 16],
                    tokens: tokens[..boundary].to_vec(),
                };
                if !r.game && boundary > 0 {
                    if let Ok(ranges) = r.isolated_prefix_ranges(boundary) {
                        if let Some(kv_bytes) = ranges
                            .iter()
                            .try_fold(0usize, |acc, &(_, len)| acc.checked_add(len))
                        {
                            let ckpt_bytes = r
                                .checkpoint_len()
                                .saturating_mul(std::mem::size_of::<f32>());
                            let total_bytes = kv_bytes.saturating_add(ckpt_bytes);
                            if kv_bytes > 0 && total_bytes <= AUX_PREFIX_CACHE_MAX_BYTES {
                                // Pre-evict LRU entries before allocating so peak VRAM never
                                // overshoots `AUX_PREFIX_CACHE_MAX_BYTES + kv_bytes`, and guard
                                // allocation against live DXGI/CUDA free headroom.
                                if r.aux_prefix_cache.would_evict(&key, total_bytes) {
                                    r.stream.sync()?;
                                    let _ = r.aux_prefix_cache.evict_for(&key, total_bytes);
                                }
                                if prefill::available().is_ok_and(|avail| avail >= kv_bytes) {
                                    if let Ok(buf) = DeviceBuffer::<u8>::alloc(kv_bytes) {
                                        if r.transfer_isolated_prefix(&buf, boundary, true).is_ok() {
                                            r.aux_prefix_cache.insert(
                                                key.clone(),
                                                AuxPrefixPayload {
                                                    checkpoint: checkpoint.clone(),
                                                    keys: std::sync::Arc::new(buf),
                                                },
                                                total_bytes,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                r.task_prefix = Some(TaskPrefix {
                    key,
                    checkpoint,
                    paused: None,
                });
            }
            if !r.prefill_interruptible(&tokens[boundary..], task, false, &[0.; 16], lora, cancel)? {
                return Ok(None);
            }
            run(r).map(Some)
        });
        drop(restore_keepalive);
        out
    }

    pub(crate) fn park_task(&mut self, prompt: &[u32], generated: &[u32]) {
        if !self.isolated || !self.last_logits_valid || self.seq_pos != prompt.len() + generated.len() {
            return;
        }
        let cursor = self.cursor();
        if let Some(p) = &mut self.task_prefix {
            p.paused = Some(([prompt, generated].concat(), cursor));
        }
    }

    fn branch_scope<T>(&mut self, isolated: bool, retain: bool, resume: Option<Cursor>,
        run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.check_not_poisoned()?;
        anyhow::ensure!(!self.branch_in_use, "re-entrant branch");
        let main = self.cursor();
        let mut private = if isolated {
            let mut private = match self.isolated_state.take() {
                Some(state) => state,
                None => IsolatedState::new(self)?,
            };
            private.swap(self);
            Some(private)
        } else {
            // Non-isolated branch shares `branch_kv_buf`, so invalidate the live resident
            // handle; the multi-task `aux_prefix_cache` keeps its own private device copies.
            self.task_prefix = None;
            self.ensure_snap_buffers()?;
            self.save_branch_snapshot_d2d()?;
            self.build_branch_row_table(main.seq)?;
            self.branch_fork_pos = Some(main.seq);
            self.branch_reused += main.seq as u64;
            // Graphs reference the stable row table, not the fork position.
            std::mem::swap(&mut self.graph_execs, &mut self.graph_execs_branch);
            None
        };
        self.branch_in_use = true;
        self.isolated = isolated;
        self.branching = true;
        self.mtp_pending_kv = None;
        self.mtp_history_valid = false;
        let result = (|| {
            if isolated {
                if let Some(cursor) = resume {
                    self.set_cursor(cursor);
                } else if let Some(prefix) = self.task_prefix.as_ref().filter(|_| retain) {
                    self.transfer_checkpoint(&prefix.checkpoint.state, prefix.checkpoint.cursor, false)?;
                    self.set_cursor(prefix.checkpoint.cursor);
                } else {
                    self.task_prefix = None;
                    self.reset_state_async()?;
                }
            }
            run(self)
        })();
        let restore = if let Some(mut state) = private.take() {
            state.swap(self);
            self.isolated_state = Some(state);
            Ok(())
        } else {
            std::mem::swap(&mut self.graph_execs, &mut self.graph_execs_branch);
            self.branch_fork_pos = None;
            self.transfer_branch(false, main.last_m, main.logits)
        };
        self.isolated = false;
        self.branching = false;
        self.branch_in_use = false;
        self.set_cursor(main);
        if let Err(err) = restore.and_then(|_| self.stream.sync()) {
            self.poisoned = Some(err.to_string());
            return Err(err);
        }
        if result.is_err() || (!retain && self.game) {
            self.release_branch_pages()?;
        } else if retain {
            self.trim_idle_branch()?;
        } else {
            // The KV pools keep their virtual addresses. Drop physical pages
            // and prefix ownership, but keep the isolated state's graph bindings
            // for the next call. An explicit release also frees those buffers.
            self.decommit_branch_kv()?;
        }
        if self.game && !isolated { self.release_snap_buffers(); }
        result
    }

    fn trim_idle_branch(&mut self) -> Result<()> {
        let keep = self.task_prefix.as_ref().map_or(0, |p| {
            p.paused.as_ref().map_or(p.key.tokens.len(), |(_, cursor)| cursor.seq)
        });
        // Keep the prefix and one mapped chunk of tail for a burst. Growth
        // always remains demand-driven, independent of generation length.
        let trim = |pool: &mut VmmPool, bytes: usize| -> Result<u64> {
            let chunk = pool.granularity();
            let wanted = crate::vmm::align_up_chunk(bytes, chunk) + chunk;
            if wanted >= pool.mapped_bytes() { return Ok(0); }
            pool.resize_mapped(wanted)?;
            Ok(1)
        };
        self.branch_resizes += trim(&mut self.branch_kv_buf, keep * self.row_bytes)?;
        let idx = keep.div_ceil(self.cfg.qsa_compress_ratio) * self.cfg.qsa_idx_dim * 2;
        for state in &mut self.iso_qsa_kv_states {
            if let IndexKeys::Isolated(pool) = &mut state.pooled_k {
                self.branch_resizes += trim(pool, idx)?;
            }
        }
        Ok(())
    }

    fn branch_mapped_bytes(&self) -> usize {
        self.branch_kv_buf.mapped_bytes() + self.iso_qsa_kv_states.iter().map(|state| {
            match &state.pooled_k {
                IndexKeys::Isolated(pool) => pool.mapped_bytes(),
                _ => 0,
            }
        }).sum::<usize>()
    }

    pub fn release_branch_pages(&mut self) -> Result<()> {
        anyhow::ensure!(!self.branching, "branch still active");
        self.graph_execs_iso = Default::default();
        self.isolated_state = None;
        self.aux_prefix_cache.clear();
        self.decommit_branch_kv()
    }

    fn decommit_branch_kv(&mut self) -> Result<()> {
        self.task_prefix = None;
        if self.branch_kv_buf.mapped_bytes() > 0 {
            self.branch_kv_buf.resize_mapped(0)?;
            self.branch_resizes += 1;
        }
        for state in &mut self.iso_qsa_kv_states {
            if let IndexKeys::Isolated(pool) = &mut state.pooled_k {
                if pool.mapped_bytes() > 0 {
                    pool.resize_mapped(0)?;
                    self.branch_resizes += 1;
                }
            }
        }
        Ok(())
    }

    pub fn branch_kv_mapped_bytes(&self) -> usize {
        self.branch_kv_buf.mapped_bytes()
    }

    fn reset_state_async(&mut self) -> Result<()> {
        for s in &self.gdn_states {
            s.zero_async(&self.stream)?;
        }
        for c in &self.gdn_convs {
            c.zero_async(&self.stream)?;
        }
        if let Some(ph) = &self.ple_conv_hist {
            ph.zero_async(&self.stream)?;
        }
        for kv in &self.qsa_kv_states {
            kv.raw_idx_k_tail.zero_async(&self.stream)?;
            kv.pooled_k.zero_async(&self.stream)?;
        }
        if let Some(mkv) = self.mtp_qsa_kv.as_ref().filter(|_| !self.isolated) {
            mkv.raw_idx_k_tail.zero_async(&self.stream)?;
            mkv.pooled_k.zero_async(&self.stream)?;
        }
        if !self.isolated {
            if let Some(ref gdn) = self.arch7.gdn_deltas {
                gdn.reset_async(&self.stream)?;
            }
            self.last_gdn_surprise_drift_bits
                .store(0.0f32.to_bits(), std::sync::atomic::Ordering::Release);
        }
        self.seq_pos = 0;
        self.last_m = 0;
        self.rope_pos = 0;
        self.mtp_pos = 0;
        self.mtp_history_valid = false;
        self.mtp_pending_kv = None;
        self.last_logits_valid = false;
        self.last_two_tokens = [-1, -1];
        Ok(())
    }

    pub fn lora_active_ranks(&self) -> &[i32] {
        &self.lora_ranks
    }

    pub fn pending_archive(&self) -> Option<u64> { self.memory.pending_archive() }

    pub fn complete_archive(&mut self, ticket: u64) -> bool {
        self.memory.complete_archive(ticket)
    }

    pub fn retire_owner(&mut self) {
        self.memory.retire_owner();
        self.arch7.l1_prefix_pin = crate::arch7_seka::L1PrefixPinConfig::disabled();
        self.checkpoint_epoch = std::sync::Arc::new(());
        self.aux_asset_epoch = self.aux_asset_epoch.wrapping_add(1);
        self.aux_prefix_cache.clear();
    }

    /// Decide capacity before modifying live state. Spill rows belonging to a
    /// previous computation cannot be counted as writable replay storage.
    pub fn prepare_prompt(&mut self, occupied: usize, requested: usize, reuse: bool) -> Result<usize> {
        anyhow::ensure!(!self.branching, "prompt on branch");
        let plan = PromptPlan::new(occupied, requested, self.cfg.max_seq_len,
            self.active_rows(), self.capacity(), reuse)?;
        if let Some(rows) = plan.replay_rows {
            self.begin_replay(rows)?;
        }
        let budget = crate::generation_budget(requested, occupied, self.capacity());
        anyhow::ensure!(budget == plan.budget, "invalid replay capacity");
        Ok(budget)
    }

    fn begin_replay(&mut self, rows: usize) -> Result<()> {
        // The first overwrite of the live prefix retires its checkpoints.
        self.checkpoint_epoch = std::sync::Arc::new(());
        if rows != 0 || self.spill_tokens() != 0 {
            self.stream.sync()?;
            self.memory.prepare_replay(rows, self.row_bytes)?;
            self.refresh_tables()?;
        }
        self.reset_state_async()
    }

    pub(crate) fn replay_context(&mut self, tokens: &[u32], task: &str, cv: &[f32; 16], lora: &[f32; 4]) -> Result<()> {
        anyhow::ensure!(!self.branching && tokens.len() <= self.cfg.max_seq_len, "invalid replay");
        self.begin_replay(tokens.len().saturating_sub(self.active_rows()))?;
        if !tokens.is_empty() {
            self.prefill_tokens_noread(tokens, task, true, cv, lora)?;
        }
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<()> {
        if self.branching {
            self.reset_state_async()?;
        } else {
            self.begin_replay(0)?;
            self.release_branch_pages()?;
        }
        self.stream.sync()
    }

    /// Synchronous diagnostic boundary. Both host-driven verification and
    /// live turn checkpoints use the same packed device representation.
    pub fn capture_snapshot(&self) -> Result<GpuStateSnapshot> {
        let mut snapshot = None;
        self.save_checkpoint(&mut snapshot)?;
        self.stream.sync()?;
        snapshot.context("missing device checkpoint")
    }

    pub fn restore_snapshot(&mut self, snapshot: &GpuStateSnapshot) -> Result<()> {
        self.rewind_checkpoint(snapshot)?;
        if let Err(err) = self.stream.sync() {
            self.poisoned = Some(format!("snapshot restore failed: {err:#}"));
            return Err(err);
        }
        Ok(())
    }

    fn enqueue_trunk_prefix(&self, m: i32) -> Result<()> {
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let cvec_layers = (c.cvec_end_inclusive - c.cvec_start_layer + 1) as i32;

        // 0. Embed lookup + broadcast across HC streams
        check_rt(
            unsafe {
                qwen4_embed_broadcast_hc_step_f32(
                    self.embed_table.device_ptr(),
                    self.d_step_params.as_ptr(),
                    self.vision_override.as_ptr(),
                    self.d_res_hc.as_ptr() as *mut f32,
                    m,
                    hc,
                    d,
                    c.vocab_size as i32,
                    self.stream.raw(),
                )
            },
            "embed_broadcast_hc",
        )?;

        // 1. Fuse 16-dim emotion control vectors if table present (skip when .w4cv v2 angular mode owns steering)
        let angular_v2_active = self.arch7.cvec_v2.as_ref().is_some_and(|cv| {
            cv.steering_mode == crate::arch7_seka::STEERING_MODE_ANGULAR_GCAD
        });
        if !angular_v2_active {
            if let Some(cv) = &self.d_cvec_f16 {
                check_rt(
                    unsafe {
                        qwen4_fuse_steer_step_f16(
                            cv.as_ptr(),
                            self.d_step_params.as_ptr(),
                            self.d_cvec_deltas.as_ptr() as *mut f32,
                            cvec_layers,
                            d,
                            self.stream.raw(),
                        )
                    },
                    "fuse_steer_step",
                )?;
            }
        }

        // 1b. Dequantize staged Q8_0 PLE rows INSIDE the CUDA Graph (zero external event/launch!)
        if self.ple_weights.is_some() && self.ple_ring.as_ref().is_some_and(|r| r.has_source()) {
            check_rt(
                unsafe {
                    qwen4_ple_dequant_staged_q8_0_f32(
                        self.d_ple_staged_q8.as_ptr(),
                        self.d_ple_emb.as_ptr() as *mut f32,
                        m,
                        c.ple_n_heads as i32,
                        c.ple_head_dim as i32,
                        self.stream.raw(),
                    )
                },
                "ple_dequant_graph",
            )?;
        }
        Ok(())
    }

    fn enqueue_layer_pre_moe(
        &self,
        l: usize,
        m: i32,
        use_m2_snap: bool,
        pending_combine: &mut Option<*const f32>,
    ) -> Result<()> {
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let blk = &self.blocks[l];

        if l == c.ple_layer_idx {
            if let (Some(pw), Some(ph)) = (&self.ple_weights, &self.ple_conv_hist) {
                if let Some(prev_steer) = pending_combine.take() {
                    check_rt(
                        unsafe {
                            qwen4_hc_combine_steer_step_f32(
                                self.d_res_hc.as_ptr() as *mut f32,
                                self.d_block_out.as_ptr(),
                                self.d_inject.as_ptr(),
                                prev_steer,
                                self.d_step_params.as_ptr(),
                                m, hc, d, self.stream.raw(),
                            )
                        },
                        "pre_ple_hc_combine",
                    )?;
                }
                let (wk_p, wk_q6) = pw.w_key.raw_ptr_and_q6();
                let (wv_p, wv_q6) = pw.w_value.raw_ptr_and_q6();
                if use_m2_snap {
                    let snap_ph = self.d_snap_ple_hist.as_ref().map_or(std::ptr::null_mut(), |p| p.as_ptr() as *mut f32);
                    check_rt(
                        unsafe {
                            qwen4_ple_layer1_q6k_ws_m2_snap(
                                self.d_res_hc.as_ptr(),
                                self.d_ple_emb.as_ptr(),
                                wk_p, wk_q6,
                                wv_p, wv_q6,
                                pw.norm_key.as_ptr(),
                                pw.norm_query.as_ptr(),
                                pw.norm_conv.as_ptr(),
                                pw.conv1d_w.as_ptr(),
                                ph.as_ptr() as *mut f32,
                                snap_ph,
                                self.d_ple_res_tmp.as_ptr() as *mut f32,
                                std::ptr::null_mut(),
                                self.d_ws_ple_gated.as_ptr() as *mut f32,
                                self.d_ws_ple_normed.as_ptr() as *mut f32,
                                self.d_mixed.as_ptr() as *mut f32,
                                hc,
                                d,
                                (c.ple_head_dim*c.ple_n_heads) as i32,
                                c.ple_dilation as i32,
                                c.eps,
                                self.stream.raw(),
                            )
                        },
                        "ple_layer1_m2_snap",
                    )?;
                } else {
                    check_rt(
                        unsafe {
                            qwen4_ple_layer1_q6k_ws(
                                self.d_res_hc.as_ptr(),
                                self.d_ple_emb.as_ptr(),
                                wk_p, wk_q6,
                                wv_p, wv_q6,
                                pw.norm_key.as_ptr(),
                                pw.norm_query.as_ptr(),
                                pw.norm_conv.as_ptr(),
                                pw.conv1d_w.as_ptr(),
                                ph.as_ptr() as *mut f32,
                                self.d_ple_res_tmp.as_ptr() as *mut f32,
                                std::ptr::null_mut(),
                                self.d_ws_ple_gated.as_ptr() as *mut f32,
                                self.d_ws_ple_normed.as_ptr() as *mut f32,
                                self.d_mixed.as_ptr() as *mut f32,
                                m,
                                hc,
                                d,
                                (c.ple_head_dim*c.ple_n_heads) as i32,
                                c.ple_dilation as i32,
                                c.eps,
                                self.stream.raw(),
                            )
                        },
                        "ple_layer1",
                    )?;
                }
                check_rt(
                    unsafe {
                        crate::cuda_ffi::qwen4_copy_f32(
                            self.d_ple_res_tmp.as_ptr(),
                            self.d_res_hc.as_ptr() as *mut f32,
                            m * hc * d,
                            self.stream.raw(),
                        )
                    },
                    "ple_copy",
                )?;
            }
        }

        // Fused (prev mlp_combine_steer) + Attention / GDN HC pre-mix (Q6_K __dp4a + FP16 w_inject!)
        let (awd_p, awd_q6) = blk.attn_hc.w_down.raw_ptr_and_q6();
        let (awu_p, awu_q6) = blk.attn_hc.w_up.raw_ptr_and_q6();
        let prev_steer_opt = pending_combine.take();
        let prev_bo = if prev_steer_opt.is_some() { self.d_block_out.as_ptr() } else { std::ptr::null() };
        let prev_inj = if prev_steer_opt.is_some() { self.d_inject.as_ptr() } else { std::ptr::null() };
        let prev_st = prev_steer_opt.unwrap_or(std::ptr::null());
        check_rt(
            unsafe {
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_res_hc.as_ptr() as *mut f32,
                    prev_bo,
                    prev_inj,
                    prev_st,
                    self.d_step_params.as_ptr().cast(),
                    blk.attn_hc.hc_norm.as_ptr(),
                    awd_p, awd_q6,
                    awu_p, awu_q6,
                    blk.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    m,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "attn_hc_pre_mix",
        )?;

        match &blk.attn {
            GpuAttnLayer::Gdn(g) => {
                let si = self.gdn_layer_to_state_idx[l].unwrap();
                let gdn_v_dim = (c.gdn_nv * c.gdn_d) as i32;
                let gdn_c_dim = (2 * c.gdn_nk + c.gdn_nv) as i32 * c.gdn_d as i32;
                self.enqueue_gdn_deltas_pre(si)?;
                let no_lora = self.projection(&g.w_qkv).count == 0
                    && self.projection(&g.w_z).count == 0
                    && self.projection(&g.w_a).count == 0
                    && self.projection(&g.w_b).count == 0
                    && self.projection(&g.w_out).count == 0;
                let mut gdn_used_o_raw = true;
                if no_lora && (d & 255) == 0 && c.gdn_d == 128 {
                    let (qkv_p, qkv_q6) = g.w_qkv.matrix.raw_ptr_and_q6();
                    let (z_p, z_q6) = g.w_z.matrix.raw_ptr_and_q6();
                    let (a_p, a_q6) = g.w_a.matrix.raw_ptr_and_q6();
                    let (b_p, b_q6) = g.w_b.matrix.raw_ptr_and_q6();
                    let (o_p, o_q6) = g.w_out.matrix.raw_ptr_and_q6();
                    let use_q8_out = o_q6 != 0 && (gdn_v_dim & 255) == 0;
                    let gated_f32_ptr = if use_q8_out {
                        std::ptr::null_mut()
                    } else {
                        self.d_ws_gdn_gated.as_ptr() as *mut f32
                    };
                    let gated_q8_ptr = if use_q8_out {
                        self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void
                    } else {
                        std::ptr::null_mut()
                    };
                    check_rt(
                        unsafe {
                            crate::cuda_ffi::qwen4_quantize_q8_1(
                                self.d_mixed.as_ptr(),
                                self.d_x_q8.as_ptr() as *mut std::ffi::c_void,
                                d >> 5,
                                m,
                                self.stream.raw(),
                            )
                        },
                        "gdn_pre_quant_x_q8",
                    )?;
                    check_rt(
                        unsafe {
                            qwen4_gdn_qkvzab_proj_q8(
                                self.d_mixed.as_ptr(),
                                self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                                qkv_p, qkv_q6, z_p, z_q6, a_p, a_q6, b_p, b_q6,
                                self.d_ws_gdn_qkv.as_ptr() as *mut f32,
                                self.d_ws_gdn_z.as_ptr() as *mut f32,
                                self.d_ws_gdn_a.as_ptr() as *mut f32,
                                self.d_ws_gdn_b.as_ptr() as *mut f32,
                                m, d, gdn_c_dim, gdn_v_dim, c.gdn_nv as i32,
                                self.stream.raw(),
                            )
                        },
                        "gdn_qkvzab_q8",
                    )?;
                    if use_m2_snap {
                        check_rt(
                            unsafe {
                                qwen4_gdn_core_d128_q8_m2_snap(
                                    self.d_ws_gdn_qkv.as_ptr(),
                                    self.d_ws_gdn_z.as_ptr(),
                                    self.d_ws_gdn_a.as_ptr(),
                                    self.d_ws_gdn_b.as_ptr(),
                                    g.conv1d_w.as_ptr(),
                                    g.a_log.as_ptr(),
                                    g.dt_bias.as_ptr(),
                                    g.norm_w.as_ptr(),
                                    self.gdn_states[si].as_ptr() as *mut f32,
                                    self.gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_snap_gdn_states[si].as_ptr() as *mut f32,
                                    self.d_snap_gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_ws_gdn_conv.as_ptr() as *mut f32,
                                    self.d_gdn_o_raw.as_ptr() as *mut f32,
                                    gated_f32_ptr,
                                    gated_q8_ptr,
                                    c.gdn_nk as i32, c.gdn_nv as i32, c.gdn_d as i32, c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "gdn_core_d128_q8_m2_snap",
                        )?;
                    } else {
                        check_rt(
                            unsafe {
                                qwen4_gdn_core_d128_q8(
                                    self.d_ws_gdn_qkv.as_ptr(),
                                    self.d_ws_gdn_z.as_ptr(),
                                    self.d_ws_gdn_a.as_ptr(),
                                    self.d_ws_gdn_b.as_ptr(),
                                    g.conv1d_w.as_ptr(),
                                    g.a_log.as_ptr(),
                                    g.dt_bias.as_ptr(),
                                    g.norm_w.as_ptr(),
                                    self.gdn_states[si].as_ptr() as *mut f32,
                                    self.gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_ws_gdn_conv.as_ptr() as *mut f32,
                                    self.d_gdn_o_raw.as_ptr() as *mut f32,
                                    gated_f32_ptr,
                                    gated_q8_ptr,
                                    m, c.gdn_nk as i32, c.gdn_nv as i32, c.gdn_d as i32, c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "gdn_core_d128_q8",
                        )?;
                    }
                    if use_q8_out {
                        check_rt(
                            unsafe {
                                qwen4_q6k_gemv_from_q8(
                                    o_p.cast(),
                                    self.d_gdn_q8.as_ptr() as *const std::ffi::c_void,
                                    self.d_block_out.as_ptr() as *mut f32,
                                    m, d, gdn_v_dim, 1.0, 0, 0, self.stream.raw(),
                                )
                            },
                            "gdn_out_q8",
                        )?;
                    } else {
                        self.project(&g.w_out, &self.d_ws_gdn_gated, &self.d_block_out, m)?;
                    }
                } else {
                    let projections = [&g.w_qkv, &g.w_z, &g.w_a, &g.w_b];
                    let widths = projections.map(|p| p.rows);
                    let matrices = projections.map(|p| self.projection(p));
                    let outputs = [
                        &self.d_ws_gdn_qkv, &self.d_ws_gdn_z, &self.d_ws_gdn_a, &self.d_ws_gdn_b,
                    ];
                    for (p, dst) in projections.iter().zip(outputs) {
                        anyhow::ensure!(p.cols == d && p.rows > 0 && dst.len() >= m as usize * p.rows as usize,
                            "invalid GDN projection shape");
                    }
                    let outputs = outputs.map(|dst| dst.as_ptr().cast_mut());
                    check_rt(unsafe {
                        crate::cuda_ffi::qwen4_project_group(
                            matrices.as_ptr(), outputs.as_ptr(), widths.as_ptr(), matrices.len() as i32,
                            self.d_step_params.as_ptr(), self.d_mixed.as_ptr(), m, d, self.stream.raw(),
                        )
                    }, "GDN input projections")?;
                    if use_m2_snap {
                        check_rt(
                            unsafe {
                                qwen4_gdn_core_d128_q8_m2_snap(
                                    self.d_ws_gdn_qkv.as_ptr(),
                                    self.d_ws_gdn_z.as_ptr(),
                                    self.d_ws_gdn_a.as_ptr(),
                                    self.d_ws_gdn_b.as_ptr(),
                                    g.conv1d_w.as_ptr(),
                                    g.a_log.as_ptr(),
                                    g.dt_bias.as_ptr(),
                                    g.norm_w.as_ptr(),
                                    self.gdn_states[si].as_ptr() as *mut f32,
                                    self.gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_snap_gdn_states[si].as_ptr() as *mut f32,
                                    self.d_snap_gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_ws_gdn_conv.as_ptr() as *mut f32,
                                    self.d_gdn_o_raw.as_ptr() as *mut f32,
                                    self.d_ws_gdn_gated.as_ptr() as *mut f32,
                                    std::ptr::null_mut(),
                                    c.gdn_nk as i32,
                                    c.gdn_nv as i32,
                                    c.gdn_d as i32,
                                    c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "gdn_core_d128_q8_m2_snap_lora",
                        )?;
                    } else if c.gdn_d == 128 {
                        check_rt(
                            unsafe {
                                qwen4_gdn_core_d128_q8(
                                    self.d_ws_gdn_qkv.as_ptr(),
                                    self.d_ws_gdn_z.as_ptr(),
                                    self.d_ws_gdn_a.as_ptr(),
                                    self.d_ws_gdn_b.as_ptr(),
                                    g.conv1d_w.as_ptr(),
                                    g.a_log.as_ptr(),
                                    g.dt_bias.as_ptr(),
                                    g.norm_w.as_ptr(),
                                    self.gdn_states[si].as_ptr() as *mut f32,
                                    self.gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_ws_gdn_conv.as_ptr() as *mut f32,
                                    self.d_gdn_o_raw.as_ptr() as *mut f32,
                                    self.d_ws_gdn_gated.as_ptr() as *mut f32,
                                    std::ptr::null_mut(),
                                    m,
                                    c.gdn_nk as i32,
                                    c.gdn_nv as i32,
                                    c.gdn_d as i32,
                                    c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "gdn_core_d128_q8_lora",
                        )?;
                    } else {
                        gdn_used_o_raw = false;
                        check_rt(
                            unsafe {
                                qwen4_deltanet_step_f32state_ws(
                                    self.d_mixed.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    g.conv1d_w.as_ptr(),
                                    g.a_log.as_ptr(),
                                    g.dt_bias.as_ptr(),
                                    g.norm_w.as_ptr(),
                                    self.gdn_states[si].as_ptr() as *mut f32,
                                    self.gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_block_out.as_ptr() as *mut f32,
                                    self.d_ws_gdn_qkv.as_ptr() as *mut f32,
                                    self.d_ws_gdn_conv.as_ptr() as *mut f32,
                                    self.d_ws_gdn_z.as_ptr() as *mut f32,
                                    self.d_ws_gdn_a.as_ptr() as *mut f32,
                                    self.d_ws_gdn_b.as_ptr() as *mut f32,
                                    self.d_ws_gdn_gated.as_ptr() as *mut f32,
                                    m, d, c.gdn_nk as i32, c.gdn_nv as i32, c.gdn_d as i32, c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "gdn_step",
                        )?;
                    }
                    self.project(&g.w_out,&self.d_ws_gdn_gated,&self.d_block_out,m)?;
                }
                let o_raw_ptr = if gdn_used_o_raw {
                    self.d_gdn_o_raw.as_ptr()
                } else {
                    self.d_ws_gdn_gated.as_ptr()
                };
                self.enqueue_gdn_deltas_post(
                    l,
                    si,
                    g,
                    GdnDriftBuffers {
                        conv_out: self.d_ws_gdn_conv.as_ptr(),
                        o_raw: o_raw_ptr,
                        a: self.d_ws_gdn_a.as_ptr(),
                        b: self.d_ws_gdn_b.as_ptr(),
                        m,
                    },
                )?;
            }
            GpuAttnLayer::Qsa(q) => {
                let ki = self.qsa_layer_to_kv_idx[l].unwrap();
                let kv = &self.qsa_kv_states[ki];
                self.enqueue_qsa_deltas_pool(
                    l,
                    ki,
                    QsaPoolOpts {
                        sp_ptr: self.d_step_params.as_ptr(),
                        seq_pos_base: 0,
                        m,
                        use_m2_snap,
                    },
                )?;
                let arch7_opts = self.arch7.build_qsa_opts(
                    crate::arch7_seka::QsaOptsContext {
                        layer_idx: l,
                        kv_idx: ki,
                        compress_ratio: c.qsa_compress_ratio,
                        mode: crate::arch7_seka::QsaPassMode::Decode,
                        isolated: self.isolated,
                    },
                );
                let arch7_ptr = arch7_opts
                    .as_ref()
                    .map_or(std::ptr::null(), |o| o as *const _);
                if m == 2 {
                    let snap_tail = if use_m2_snap {
                        self.d_snap_qsa_tails[ki].as_ptr() as *mut f32
                    } else {
                        std::ptr::null_mut()
                    };
                    check_rt(
                        unsafe {
                            qwen4_qsa_step_kv_f16_fast_m2_snap_arch7(
                                self.d_mixed.as_ptr(),
                                self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                                self.d_step_params.as_ptr(),
                                self.projection(&q.w_q),
                                self.projection(&q.w_k),
                                self.projection(&q.w_v),
                                self.projection(&q.w_o),
                                q.q_norm.as_ptr(),
                                q.k_norm.as_ptr(),
                                q.idx_qk_proj.as_ptr(),
                                q.idx_q_norm.as_ptr(),
                                q.idx_k_norm.as_ptr(),
                                self.row_table(),
                                ki as i32,
                                kv.raw_idx_k_tail.as_ptr() as *mut f32,
                                snap_tail,
                                kv.pooled_k.as_ptr() as *mut u16,
                                self.d_block_out.as_ptr() as *mut f32,
                                self.d_ws_qsa.as_ptr() as *mut f32,
                                self.d_qsa_split_ws.as_ptr() as *mut f32,
                                self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                                c.max_seq_len as i32,
                                d,
                                c.qsa_heads as i32,
                                c.qsa_kv_heads as i32,
                                c.qsa_head_dim as i32,
                                c.qsa_idx_heads as i32,
                                c.qsa_idx_dim as i32,
                                c.qsa_compress_ratio as i32,
                                c.qsa_budget as i32,
                                c.rotary_dim as i32,
                                c.rope_theta,
                                c.mrope_sec_h as i32,
                                c.mrope_sec_w as i32,
                                c.eps,
                                arch7_ptr,
                                self.stream.raw(),
                            )
                        },
                        "qsa_step_m2_snap",
                    )?;
                } else {
                    check_rt(
                        unsafe {
                            qwen4_qsa_step_kv_f16_fast_arch7(
                                self.d_mixed.as_ptr(),
                                self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                                self.d_step_params.as_ptr(),
                                self.projection(&q.w_q),
                                self.projection(&q.w_k),
                                self.projection(&q.w_v),
                                self.projection(&q.w_o),
                                q.q_norm.as_ptr(),
                                q.k_norm.as_ptr(),
                                q.idx_qk_proj.as_ptr(),
                                q.idx_q_norm.as_ptr(),
                                q.idx_k_norm.as_ptr(),
                                self.row_table(),
                                ki as i32,
                                kv.raw_idx_k_tail.as_ptr() as *mut f32,
                                kv.pooled_k.as_ptr() as *mut u16,
                                self.d_block_out.as_ptr() as *mut f32,
                                self.d_ws_qsa.as_ptr() as *mut f32,
                                self.d_qsa_split_ws.as_ptr() as *mut f32,
                                self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                                m,
                                c.max_seq_len as i32,
                                d,
                                c.qsa_heads as i32,
                                c.qsa_kv_heads as i32,
                                c.qsa_head_dim as i32,
                                c.qsa_idx_heads as i32,
                                c.qsa_idx_dim as i32,
                                c.qsa_compress_ratio as i32,
                                c.qsa_budget as i32,
                                c.rotary_dim as i32,
                                c.rope_theta,
                                c.mrope_sec_h as i32,
                                c.mrope_sec_w as i32,
                                c.eps,
                                arch7_ptr,
                                self.stream.raw(),
                            )
                        },
                        "qsa_step",
                    )?;
                }
            }
        }

        // Fused Attention combine + MLP / MoE HC pre-mix!
        let (mwd_p, mwd_q6) = blk.mlp_hc.w_down.raw_ptr_and_q6();
        let (mwu_p, mwu_q6) = blk.mlp_hc.w_up.raw_ptr_and_q6();
        check_rt(
            unsafe {
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_res_hc.as_ptr() as *mut f32,
                    self.d_block_out.as_ptr(),
                    self.d_inject.as_ptr(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    blk.mlp_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    blk.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    m,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mlp_hc_pre_mix",
        )?;

        // Masked Top-K router reading task_mask_idx + 82-scalar (tau_l, beta_l) from StepParams
        let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    self.d_mixed.as_ptr(),
                    blk.moe.gate_w.as_ptr(),
                    self.d_task_masks.as_ptr(),
                    bias_ptr,
                    self.d_step_params.as_ptr(),
                    self.d_router_logits.as_ptr() as *mut f32,
                    self.d_router_done.as_ptr() as *mut i32,
                    l as i32,
                    self.task_mask_layers() as i32,
                    self.d_router_ids.as_ptr() as *mut i32,
                    self.d_router_w.as_ptr() as *mut f32,
                    m,
                    d,
                    c.num_experts as i32,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "router_step_top8",
        )?;
        Ok(())
    }

    fn gdn_preceding_count(&self, qsa_layer: usize) -> usize {
        let mut count = 0usize;
        let mut idx = qsa_layer;
        while idx > 0 {
            idx -= 1;
            if self.cfg.layer_is_qsa.get(idx).copied().unwrap_or(false) {
                break;
            }
            count += 1;
        }
        count
    }

    fn enqueue_gdn_deltas_pre(&self, si: usize) -> Result<()> {
        if self.isolated {
            return Ok(());
        }
        let Some(ref gdn) = self.arch7.gdn_deltas else {
            return Ok(());
        };
        if !gdn.config.enabled {
            return Ok(());
        }
        check_rt(
            unsafe {
                qwen4_gdn_state_frob_norm_f32(
                    self.gdn_states[si].as_ptr(),
                    gdn.init_norms.as_ptr() as *mut f32,
                    self.cfg.gdn_nv as i32,
                    self.cfg.gdn_d as i32,
                    self.stream.raw(),
                )
            },
            "gdn_deltas_state_frob",
        )
    }

    fn enqueue_gdn_deltas_post(
        &self,
        layer: usize,
        si: usize,
        g: &GpuGdnWeights,
        bufs: GdnDriftBuffers,
    ) -> Result<()> {
        if self.isolated {
            return Ok(());
        }
        let Some(ref gdn) = self.arch7.gdn_deltas else {
            return Ok(());
        };
        if !gdn.config.enabled {
            return Ok(());
        }
        let reset_accum = i32::from(
            layer == 0 || self.cfg.layer_is_qsa.get(layer - 1).copied().unwrap_or(false),
        );
        check_rt(
            unsafe {
                qwen4_gdn_accum_drift_f32(
                    bufs.conv_out,
                    bufs.o_raw,
                    bufs.a,
                    bufs.b,
                    g.a_log.as_ptr(),
                    g.dt_bias.as_ptr(),
                    gdn.dasc_head_weights[si].as_ptr(),
                    gdn.init_norms.as_ptr(),
                    gdn.token_drift_accum.as_ptr() as *mut f32,
                    Qwen4GdnDriftParams {
                        m_tokens: bufs.m,
                        nk: self.cfg.gdn_nk as i32,
                        nv: self.cfg.gdn_nv as i32,
                        head_dim: self.cfg.gdn_d as i32,
                        reset_accum,
                    },
                    self.stream.raw(),
                )
            },
            "gdn_deltas_accum",
        )
    }

    fn enqueue_qsa_deltas_pool(&self, layer: usize, ki: usize, opts: QsaPoolOpts) -> Result<()> {
        if self.isolated {
            return Ok(());
        }
        let Some(ref gdn) = self.arch7.gdn_deltas else {
            return Ok(());
        };
        if !gdn.config.enabled || ki >= gdn.qsa_block_drift.len() {
            return Ok(());
        }
        let gdn_cnt = self.gdn_preceding_count(layer);
        if gdn_cnt == 0 {
            return Ok(());
        }
        let snap_tail = if opts.use_m2_snap {
            gdn.qsa_snap_drift_tail[ki].as_ptr() as *mut f32
        } else {
            std::ptr::null_mut()
        };
        check_rt(
            unsafe {
                qwen4_gdn_pool_block_drift_f32(
                    gdn.token_drift_accum.as_ptr(),
                    gdn.qsa_drift_tail[ki].as_ptr() as *mut f32,
                    snap_tail,
                    gdn.qsa_block_drift[ki].as_ptr() as *mut f32,
                    opts.sp_ptr,
                    opts.seq_pos_base,
                    opts.m,
                    self.cfg.qsa_compress_ratio as i32,
                    1.0 / (gdn_cnt as f32),
                    self.stream.raw(),
                )
            },
            "qsa_deltas_pool",
        )
    }

    fn enqueue_cvec_v2_angular_steer(
        &self,
        layer: usize,
        block_out: *mut f32,
        m: i32,
    ) -> Result<()> {
        let Some(ref cv2) = self.arch7.cvec_v2 else {
            return Ok(());
        };
        if cv2.steering_mode != crate::arch7_seka::STEERING_MODE_ANGULAR_GCAD {
            return Ok(());
        }
        let Some(vecs_ptr) = cv2.layer_vecs_ptr(layer) else {
            return Ok(());
        };
        check_rt(
            unsafe {
                qwen4_cvec_v2_angular_steer_f32(
                    block_out,
                    vecs_ptr,
                    cv2.extra_weights.as_ptr(),
                    cv2.axis_cfgs.as_ptr(),
                    self.d_step_params.as_ptr(),
                    Qwen4CvecV2SteerParams {
                        m_tokens: m,
                        num_channels: cv2.num_channels as i32,
                        hidden: cv2.hidden_size as i32,
                        global_max_angle_rad: cv2.global_max_angle_rad,
                        total_l1_cap: cv2.total_l1_cap,
                    },
                    self.stream.raw(),
                )
            },
            "cvec_v2_angular_steer",
        )
    }

    fn layer_steer_ptr(&self, l: usize) -> *const f32 {
        if self.arch7.cvec_v2.as_ref().is_some_and(|cv| {
            cv.steering_mode == crate::arch7_seka::STEERING_MODE_ANGULAR_GCAD
        }) {
            return std::ptr::null();
        }
        let c = &self.cfg;
        if l >= c.cvec_start_layer && l <= c.cvec_end_inclusive && self.d_cvec_f16.is_some() {
            unsafe { self.d_cvec_deltas.as_ptr().add((l - c.cvec_start_layer) * c.hidden_size) }
        } else {
            std::ptr::null()
        }
    }

    fn enqueue_trunk_suffix(
        &self,
        m: i32,
        pending_combine: Option<*const f32>,
        project_logits: bool,
    ) -> Result<()> {
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let (fwd_p, fwd_q6) = self.final_mixer.w_down.raw_ptr_and_q6();
        let (fwu_p, fwu_q6) = self.final_mixer.w_up.raw_ptr_and_q6();
        check_rt(
            unsafe {
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_res_hc.as_ptr() as *mut f32,
                    if pending_combine.is_some() { self.d_block_out.as_ptr() } else { std::ptr::null() },
                    if pending_combine.is_some() { self.d_inject.as_ptr() } else { std::ptr::null() },
                    pending_combine.unwrap_or(std::ptr::null()),
                    self.d_step_params.as_ptr().cast(),
                    self.final_mixer.hc_norm.as_ptr(),
                    fwd_p, fwd_q6,
                    fwu_p, fwu_q6,
                    std::ptr::null(),
                    self.d_mixed.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    m,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "final_hc_mixer",
        )?;
        if project_logits {
            self.project(&self.lm_head, &self.d_mixed, &self.d_logits, m)?;
        }
        Ok(())
    }

    /// True when live ProMoE out-of-order overlap + HOBBIT async PCIe 4.0 DMA is active.
    pub fn has_active_promoe_overlap(&self) -> bool {
        self.promoe_offload.is_some()
            && self.runtime_three_tier_plan.is_some()
            && !self.game_nested_resident
    }

    /// Live per-layer ProMoE Out-of-Order Overlap + HOBBIT Async PCIe 4.0 DMA (`M = 1`):
    ///   Phase 1 (Copy Stream): initiate async H2D of Tier-2 `HuffQ3` misses FIRST;
    ///   Phase 2 (Compute Stream): unconditionally quantize `d_mixed -> d_x_q8`, then execute
    ///     all live Tier-1 VRAM experts + Shared Expert concurrently;
    ///   Phase 3 (Compute Stream): wait on ALL referenced `wait_banks`, unpack & accumulate Tier-2.
    fn run_layer_moe_promoe_overlap(&mut self, l: usize) -> Result<()> {
        let top_k = self.cfg.top_k;
        let d = self.cfg.hidden_size as i32;
        let inter = self.cfg.moe_intermediate as i32;
        let stride = self.strides[l] as usize;
        self.stream.sync()?;
        if self.router_stats.is_some() {
            self.record_router_stats_raw(
                l,
                1,
                crate::w4m::RouterStatsPhase::Decode,
                self.d_router_logits.as_ptr(),
                self.d_router_ids.as_ptr(),
            )?;
        }
        let top_ids = self.d_router_ids.read_prefix(top_k)?;
        let sched = {
            let plan = self
                .runtime_three_tier_plan
                .as_ref()
                .context("ProMoE overlap requires live runtime ThreeTierExpertPlan")?;
            self.promoe_planner
                .plan_layer_overlap(l, &top_ids, plan, stride)?
        };

        // Phase 1: Issue async Tier-2 H2D DMA on independent copy_stream FIRST.
        let mut eff_ptrs_host = vec![0u64; top_k];
        {
            let offload = self
                .promoe_offload
                .as_mut()
                .context("ProMoE overlap requires ProMoECleanOffloadEngine")?;
            if !sched.pinned_dma_slots.is_empty() {
                let pairs: Vec<(usize, u16)> = sched
                    .pinned_dma_slots
                    .iter()
                    .map(|t| (t.staging_slot, t.expert_id))
                    .collect();
                let _ = offload.submit_tier2_async_h2d(l, sched.bank, &pairs)?;
            }
            for &(topk_slot, eid) in &sched.vram_resident_slots {
                let e = eid as usize;
                let voff = self.blocks[l].moe.offsets[e].with_context(|| {
                    format!("Tier-1 VRAM expert ({l}, {e}) missing VRAM offset in ProMoE overlap")
                })?;
                let end = voff.saturating_add(self.aligned_lens[l][e]);
                anyhow::ensure!(
                    end <= self.active_hot_bytes,
                    "ProMoE Tier-1 expert ({l}, {e}) offset end={end} exceeds live active_hot_bytes={}",
                    self.active_hot_bytes
                );
                eff_ptrs_host[topk_slot] = self.memory.expert_pool.va_base() + voff as u64;
            }
            for t in sched
                .prefetched_hit_slots
                .iter()
                .chain(sched.pinned_dma_slots.iter())
            {
                eff_ptrs_host[t.topk_slot] =
                    offload.staged_slot_ptr(t.bank, t.staging_slot)? as u64;
            }
        }
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpyAsync(
                    self.d_effective_ptrs.as_mut_ptr().cast(),
                    eff_ptrs_host.as_ptr().cast(),
                    top_k * std::mem::size_of::<u64>(),
                    crate::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream.raw(),
                )
            },
            "promoe eff_ptrs H2D",
        )?;

        // Unconditionally quantize current-layer `d_mixed -> d_x_q8` BEFORE Phase 2 so
        // `qwen4_shared_expert_add_ws` NEVER reads stale BlockQ8_1 even when `vram_slot_mask == 0`!
        check_rt(
            unsafe {
                crate::cuda_ffi::qwen4_quantize_q8_1(
                    self.d_mixed.as_ptr(),
                    self.d_x_q8.as_ptr() as *mut std::ffi::c_void,
                    d >> 5,
                    1,
                    self.stream.raw(),
                )
            },
            "promoe_quantize_x_q8",
        )?;

        let mws = self.moe_ws();
        let io = crate::cuda_ffi::Qwen4ProMoESubsetIo {
            x: self.d_mixed.as_ptr(),
            top_weights: self.d_router_w.as_ptr(),
            eff_ptrs: self.d_effective_ptrs.as_ptr().cast(),
            codebooks_lut: self.codebooks_lut.as_ptr(),
            y_out: self.d_block_out.as_mut_ptr(),
        };

        // Phase 2: Immediately run Tier-1 VRAM experts + Shared Expert on compute stream while DMA runs!
        if sched.vram_slot_mask != 0 {
            check_rt(
                unsafe {
                    crate::cuda_ffi::qwen4_promoe_compute_subset_ws(
                        io,
                        mws,
                        crate::cuda_ffi::Qwen4ProMoESubsetParams {
                            slot_mask: sched.vram_slot_mask,
                            unpack_first: 0,
                            overwrite: 1,
                            quantize_x: 0,
                            hidden: d,
                            inter,
                            top_k: top_k as i32,
                        },
                        self.stream.raw(),
                    )
                },
                "promoe_phase2_tier1",
            )?;
        } else {
            self.d_block_out.zero_async(&self.stream)?;
        }

        let sh_lora = self.shared_expert_lora_projections(&self.blocks[l].moe);
        if let Some((sh_g, sh_u, sh_d)) = sh_lora {
            check_rt(
                unsafe {
                    qwen4_shared_expert_proj_add_ws(
                        self.d_mixed.as_ptr(),
                        sh_g, sh_u, sh_d,
                        self.blocks[l].moe.sh_gate_inp.as_ptr(),
                        self.d_sh_gate.as_ptr() as *mut f32,
                        self.d_sh_up.as_ptr() as *mut f32,
                        self.d_sh_down.as_ptr() as *mut f32,
                        self.d_sh_scale.as_ptr() as *mut f32,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.d_step_params.as_ptr(),
                        1, d, inter, self.stream.raw(),
                    )
                },
                "promoe_shared_lora",
            )?;
        } else {
            let (sg_p, sg_q6) = self.blocks[l].moe.sh_gate_w.matrix.raw_ptr_and_q6();
            let (su_p, su_q6) = self.blocks[l].moe.sh_up_w.matrix.raw_ptr_and_q6();
            let (sd_p, sd_q6) = self.blocks[l].moe.sh_down_w.matrix.raw_ptr_and_q6();
            check_rt(
                unsafe {
                    crate::cuda_ffi::qwen4_shared_expert_add_ws(
                        self.d_mixed.as_ptr(),
                        sg_p, sg_q6, su_p, su_q6, sd_p, sd_q6,
                        self.blocks[l].moe.sh_gate_inp.as_ptr(),
                        self.d_block_out.as_ptr() as *mut f32,
                        mws, 1, d, inter, self.stream.raw(),
                    )
                },
                "promoe_shared_add",
            )?;
        }

        // Phase 3: Wait on ALL staging banks referenced by prefetched hits or new DMAs, then accumulate Tier-2.
        if !sched.wait_banks.is_empty() {
            if let Some(ref offload) = self.promoe_offload {
                for &bank in &sched.wait_banks {
                    offload.wait_bank_on_compute(bank, &self.stream)?;
                }
            }
            if sched.offload_slot_mask != 0 {
                check_rt(
                    unsafe {
                        crate::cuda_ffi::qwen4_promoe_compute_subset_ws(
                            io,
                            mws,
                            crate::cuda_ffi::Qwen4ProMoESubsetParams {
                                slot_mask: sched.offload_slot_mask,
                                unpack_first: 1,
                                overwrite: 0,
                                quantize_x: 0,
                                hidden: d,
                                inter,
                                top_k: top_k as i32,
                            },
                            self.stream.raw(),
                        )
                    },
                    "promoe_phase3_tier2",
                )?;
            }
            if let Some(ref offload) = self.promoe_offload {
                for &bank in &sched.wait_banks {
                    offload.record_bank_consumed(bank, &self.stream)?;
                }
            }
        }
        Ok(())
    }

    fn run_trunk_forward_promoe_m1(&mut self, project_logits: bool) -> Result<()> {
        self.enqueue_trunk_prefix(1)?;
        let mut pending_combine: Option<*const f32> = None;
        let depth = self.blocks.len();
        for l in 0..depth {
            self.enqueue_layer_pre_moe(l, 1, false, &mut pending_combine)?;
            self.run_layer_moe_promoe_overlap(l)?;
            self.enqueue_cvec_v2_angular_steer(l, self.d_block_out.as_ptr() as *mut f32, 1)?;
            pending_combine = Some(self.layer_steer_ptr(l));
        }
        self.enqueue_trunk_suffix(1, pending_combine, project_logits)
    }

    fn enqueue_layer_moe(&self, l: usize, m: i32, use_m2_union_moe: bool) -> Result<()> {
        let c = &self.cfg;
        let d = c.hidden_size as i32;
        let inter = c.moe_intermediate as i32;
        let blk = &self.blocks[l];
        let slabs = self.resolve_expert_routes(l, &blk.moe, m)?;
        let sh_lora = self.shared_expert_lora_projections(&blk.moe);
        let (sg_p, sg_q6, su_p, su_q6, sd_p, sd_q6, sh_inp_p) = if sh_lora.is_some() {
            (std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null())
        } else {
            let (gp, gq) = blk.moe.sh_gate_w.matrix.raw_ptr_and_q6();
            let (up, uq) = blk.moe.sh_up_w.matrix.raw_ptr_and_q6();
            let (dp, dq) = blk.moe.sh_down_w.matrix.raw_ptr_and_q6();
            (gp, gq, up, uq, dp, dq, blk.moe.sh_gate_inp.as_ptr())
        };
        if use_m2_union_moe {
            check_rt(
                unsafe {
                    qwen4_fixed_moe_fused_m2_union_ws(
                        self.d_mixed.as_ptr(),
                        self.d_router_ids.as_ptr(),
                        self.d_router_w.as_ptr(),
                        slabs,
                        sg_p, sg_q6,
                        su_p, su_q6,
                        sd_p, sd_q6,
                        sh_inp_p,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.moe_ws(),
                        d,
                        inter,
                        c.top_k as i32,
                        self.stream.raw(),
                    )
                },
                "fixed_moe_m2_union",
            )?;
        } else {
            check_rt(
                unsafe {
                    qwen4_any_codec_moe_fused_ws(
                        self.d_mixed.as_ptr(),
                        self.d_router_ids.as_ptr(),
                        self.d_router_w.as_ptr(),
                        slabs,
                        self.codebooks_lut.as_ptr(),
                        sg_p, sg_q6,
                        su_p, su_q6,
                        sd_p, sd_q6,
                        sh_inp_p,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.moe_ws(),
                        l as i32,
                        m,
                        d,
                        inter,
                        c.top_k as i32,
                        self.stream.raw(),
                    )
                },
                "any_codec_moe_fused",
            )?;
        }
        if let Some((sh_g, sh_u, sh_d)) = sh_lora {
            check_rt(
                unsafe {
                    qwen4_shared_expert_proj_add_ws(
                        self.d_mixed.as_ptr(),
                        sh_g, sh_u, sh_d,
                        blk.moe.sh_gate_inp.as_ptr(),
                        self.d_sh_gate.as_ptr() as *mut f32,
                        self.d_sh_up.as_ptr() as *mut f32,
                        self.d_sh_down.as_ptr() as *mut f32,
                        self.d_sh_scale.as_ptr() as *mut f32,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.d_step_params.as_ptr(),
                        m, d, inter,
                        self.stream.raw(),
                    )
                },
                "shared_expert_lora",
            )?;
        }
        Ok(())
    }

    fn run_trunk_forward_eager_with_router_stats(
        &mut self,
        m: i32,
        project_logits: bool,
    ) -> Result<()> {
        self.enqueue_trunk_prefix(m)?;
        let mut pending_combine: Option<*const f32> = None;
        let use_m2_snap = m == 2
            && !self.game
            && self.d_snap_allocated
            && !self.branching
            && !self.isolated
            && self.cfg.gdn_d == 128;
        let use_m2_union_moe = m == 2 && self.all_union_resident_vram();
        let depth = self.blocks.len();
        for l in 0..depth {
            self.enqueue_layer_pre_moe(l, m, use_m2_snap, &mut pending_combine)?;
            self.record_router_stats_raw(
                l,
                m as usize,
                crate::w4m::RouterStatsPhase::Decode,
                self.d_router_logits.as_ptr(),
                self.d_router_ids.as_ptr(),
            )?;
            self.enqueue_layer_moe(l, m, use_m2_union_moe)?;
            self.enqueue_cvec_v2_angular_steer(l, self.d_block_out.as_ptr() as *mut f32, m)?;
            pending_combine = Some(self.layer_steer_ptr(l));
        }
        self.enqueue_trunk_suffix(m, pending_combine, project_logits)
    }

    fn enqueue_trunk_forward(&self, m: i32, project_logits: bool) -> Result<()> {
        let c = &self.cfg;
        self.enqueue_trunk_prefix(m)?;
        let mut pending_combine: Option<*const f32> = None;
        let use_m2_snap = m == 2
            && !self.game
            && self.d_snap_allocated
            && !self.branching
            && !self.isolated
            && c.gdn_d == 128;
        let use_m2_union_moe = m == 2 && self.all_union_resident_vram();

        for l in 0..self.blocks.len() {
            self.enqueue_layer_pre_moe(l, m, use_m2_snap, &mut pending_combine)?;
            self.enqueue_layer_moe(l, m, use_m2_union_moe)?;
            self.enqueue_cvec_v2_angular_steer(l, self.d_block_out.as_ptr() as *mut f32, m)?;
            pending_combine = Some(self.layer_steer_ptr(l));
        }
        self.enqueue_trunk_suffix(m, pending_combine, project_logits)
    }

    pub fn profile_decode_step(&mut self, token: u32, task_name: &str) -> Result<DecodeProfile> {
        self.check_not_poisoned()?;
        if self.seq_pos.checked_add(1).is_none_or(|end| end > self.capacity()) {
            bail!("context length exceeded in profile_decode_step");
        }
        if token as usize >= self.cfg.vocab_size {
            bail!("token outside embedding vocabulary in profile_decode_step");
        }
        if !self.task_index_map.contains_key(task_name) {
            bail!("unknown task mask {task_name}");
        }
        // Profiling a cold main stream must not leave a branch allocation
        // behind. Preserve an existing burst and its live prefix if present.
        let retain = !self.game && (self.branch_mapped_bytes() > 0 || self.task_prefix.is_some());
        self.branch_scope(false, retain, None, |this| {
            this.ensure_kv_mapped(this.seq_pos + 1)?;
            this.profile_decode_step_inner(token, task_name)
        })
    }

    fn profile_decode_step_inner(&mut self, token: u32, task_name: &str) -> Result<DecodeProfile> {
        use crate::cuda_ffi::CudaEvent;
        let has_ple_src = self.stage_ple_q8_for_graph(&[token])?;
        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = self.seq_pos as i32;
        sp.m_tokens = 1;
        sp.task_mask_idx = *self
            .task_index_map
            .get(task_name)
            .with_context(|| format!("unknown task mask {task_name}"))? as i32;
        sp.token_ids[0] = token as i32;
        let p = self.rope_pos as i32;
        sp.pos_t[0] = p;
        sp.pos_h[0] = p;
        sp.pos_w[0] = p;
        self.upload_step(sp)?;
        self.stream.sync()?;

        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let inter = c.moe_intermediate as i32;
        let m = 1i32;
        let cvec_layers = (c.cvec_end_inclusive - c.cvec_start_layer + 1) as i32;

        let e0 = CudaEvent::new()?;
        let e1 = CudaEvent::new()?;
        let mut prof = DecodeProfile::default();
        let t_total_0 = CudaEvent::new()?;
        let t_total_1 = CudaEvent::new()?;

        let time_section = |acc: &mut f32, stream: &CudaStream, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            e0.record(stream)?;
            f()?;
            e1.record(stream)?;
            e1.sync()?;
            *acc += e0.elapsed_ms(&e1)?;
            Ok(())
        };

        t_total_0.record(&self.stream)?;
        time_section(&mut prof.ple_ms, &self.stream, &mut || {
            if has_ple_src {
                check_rt(
                    unsafe {
                        qwen4_ple_dequant_staged_q8_0_f32(
                            self.d_ple_staged_q8.as_ptr(),
                            self.d_ple_emb.as_ptr() as *mut f32,
                            m,
                            c.ple_n_heads as i32,
                            c.ple_head_dim as i32,
                            self.stream.raw(),
                        )
                    },
                    "ple_dequant_profile",
                )?;
            }
            Ok(())
        })?;
        time_section(&mut prof.embed_ms, &self.stream, &mut || {
            check_rt(
                unsafe {
                    qwen4_embed_broadcast_hc_step_f32(
                        self.embed_table.device_ptr(),
                        self.d_step_params.as_ptr(),
                        self.vision_override.as_ptr(),
                        self.d_res_hc.as_ptr() as *mut f32,
                        m,
                        hc,
                        d,
                        c.vocab_size as i32,
                        self.stream.raw(),
                    )
                },
                "embed_broadcast_hc",
            )?;
            let angular_v2_active = self.arch7.cvec_v2.as_ref().is_some_and(|cv| {
                cv.steering_mode == crate::arch7_seka::STEERING_MODE_ANGULAR_GCAD
            });
            if !angular_v2_active {
                if let Some(cv) = &self.d_cvec_f16 {
                    check_rt(
                        unsafe {
                            qwen4_fuse_steer_step_f16(
                                cv.as_ptr(),
                                self.d_step_params.as_ptr(),
                                self.d_cvec_deltas.as_ptr() as *mut f32,
                                cvec_layers,
                                d,
                                self.stream.raw(),
                            )
                        },
                        "fuse_steer_step",
                    )?;
                }
            }
            Ok(())
        })?;

        for (l, blk) in self.blocks.iter().enumerate() {
            if l == c.ple_layer_idx {
                if let (Some(pw), Some(ph)) = (&self.ple_weights, &self.ple_conv_hist) {
                    time_section(&mut prof.ple_ms, &self.stream, &mut || {
                        let (wk_p, wk_q6) = pw.w_key.raw_ptr_and_q6();
                        let (wv_p, wv_q6) = pw.w_value.raw_ptr_and_q6();
                        check_rt(
                            unsafe {
                                qwen4_ple_layer1_q6k_ws(
                                    self.d_res_hc.as_ptr(),
                                    self.d_ple_emb.as_ptr(),
                                    wk_p, wk_q6,
                                    wv_p, wv_q6,
                                    pw.norm_key.as_ptr(),
                                    pw.norm_query.as_ptr(),
                                    pw.norm_conv.as_ptr(),
                                    pw.conv1d_w.as_ptr(),
                                    ph.as_ptr() as *mut f32,
                                    self.d_ple_res_tmp.as_ptr() as *mut f32,
                                    std::ptr::null_mut(),
                                    self.d_ws_ple_gated.as_ptr() as *mut f32,
                                    self.d_ws_ple_normed.as_ptr() as *mut f32,
                                    self.d_mixed.as_ptr() as *mut f32,
                                    m,
                                    hc,
                                    d,
                                    (c.ple_head_dim * c.ple_n_heads) as i32,
                                    c.ple_dilation as i32,
                                    c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "ple_layer1",
                        )?;
                        check_rt(
                            unsafe {
                                crate::cuda_ffi::qwen4_copy_f32(
                                    self.d_ple_res_tmp.as_ptr(),
                                    self.d_res_hc.as_ptr() as *mut f32,
                                    m * hc * d,
                                    self.stream.raw(),
                                )
                            },
                            "ple_copy",
                        )
                    })?;
                }
            }

            time_section(&mut prof.hc_ms, &self.stream, &mut || {
                let (awd_p, awd_q6) = blk.attn_hc.w_down.raw_ptr_and_q6();
                let (awu_p, awu_q6) = blk.attn_hc.w_up.raw_ptr_and_q6();
                check_rt(
                    unsafe {
                        qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                            self.d_res_hc.as_ptr() as *mut f32,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            self.d_step_params.as_ptr().cast(),
                            blk.attn_hc.hc_norm.as_ptr(),
                            awd_p, awd_q6,
                            awu_p, awu_q6,
                            blk.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                            self.d_mixed.as_ptr() as *mut f32,
                            self.d_inject.as_ptr() as *mut f32,
                            self.d_ws_hc_xn.as_ptr() as *mut f32,
                            self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                            self.d_ws_hc_lo.as_ptr() as *mut f32,
                            std::ptr::null_mut(),
                            m,
                            hc,
                            d,
                            lr,
                            c.eps,
                            self.stream.raw(),
                        )
                    },
                    "attn_hc_pre_mix",
                )
            })?;

            match &blk.attn {
                GpuAttnLayer::Gdn(g) => {
                    let si = self.gdn_layer_to_state_idx[l].unwrap();
                    let gdn_v_dim = (c.gdn_nv * c.gdn_d) as i32;
                    let gdn_c_dim = (2 * c.gdn_nk + c.gdn_nv) as i32 * c.gdn_d as i32;
                    time_section(&mut prof.gdn_ms, &self.stream, &mut || {
                        self.enqueue_gdn_deltas_pre(si)?;
                        let (qkv_p, qkv_q6) = g.w_qkv.matrix.raw_ptr_and_q6();
                        let (z_p, z_q6) = g.w_z.matrix.raw_ptr_and_q6();
                        let (a_p, a_q6) = g.w_a.matrix.raw_ptr_and_q6();
                        let (b_p, b_q6) = g.w_b.matrix.raw_ptr_and_q6();
                        let (o_p, o_q6) = g.w_out.matrix.raw_ptr_and_q6();
                        let use_q8_out = o_q6 != 0 && (gdn_v_dim & 255) == 0;
                        let gated_f32_ptr = if use_q8_out {
                            std::ptr::null_mut()
                        } else {
                            self.d_ws_gdn_gated.as_ptr() as *mut f32
                        };
                        let gated_q8_ptr = if use_q8_out {
                            self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void
                        } else {
                            std::ptr::null_mut()
                        };
                        check_rt(
                            unsafe {
                                qwen4_gdn_qkvzab_proj_q8(
                                    self.d_mixed.as_ptr(),
                                    std::ptr::null(),
                                    qkv_p, qkv_q6, z_p, z_q6, a_p, a_q6, b_p, b_q6,
                                    self.d_ws_gdn_qkv.as_ptr() as *mut f32,
                                    self.d_ws_gdn_z.as_ptr() as *mut f32,
                                    self.d_ws_gdn_a.as_ptr() as *mut f32,
                                    self.d_ws_gdn_b.as_ptr() as *mut f32,
                                    m, d, gdn_c_dim, gdn_v_dim, c.gdn_nv as i32, self.stream.raw(),
                                )
                            },
                            "gdn_qkvzab_q8",
                        )?;
                        check_rt(
                            unsafe {
                                qwen4_gdn_core_d128_q8(
                                    self.d_ws_gdn_qkv.as_ptr(),
                                    self.d_ws_gdn_z.as_ptr(),
                                    self.d_ws_gdn_a.as_ptr(),
                                    self.d_ws_gdn_b.as_ptr(),
                                    g.conv1d_w.as_ptr(),
                                    g.a_log.as_ptr(),
                                    g.dt_bias.as_ptr(),
                                    g.norm_w.as_ptr(),
                                    self.gdn_states[si].as_ptr() as *mut f32,
                                    self.gdn_convs[si].as_ptr() as *mut f32,
                                    self.d_ws_gdn_conv.as_ptr() as *mut f32,
                                    self.d_gdn_o_raw.as_ptr() as *mut f32,
                                    gated_f32_ptr,
                                    gated_q8_ptr,
                                    m, c.gdn_nk as i32, c.gdn_nv as i32, c.gdn_d as i32, c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "gdn_core_d128_q8",
                        )?;
                        if use_q8_out {
                            check_rt(
                                unsafe {
                                    qwen4_q6k_gemv_from_q8(
                                        o_p.cast(),
                                        self.d_gdn_q8.as_ptr() as *const std::ffi::c_void,
                                        self.d_block_out.as_ptr() as *mut f32,
                                        m, d, gdn_v_dim, 1.0, 0, 0, self.stream.raw(),
                                    )
                                },
                                "gdn_out_q8",
                            )?;
                        } else {
                            self.project(&g.w_out, &self.d_ws_gdn_gated, &self.d_block_out, m)?;
                        }
                        self.enqueue_gdn_deltas_post(
                            l,
                            si,
                            g,
                            GdnDriftBuffers {
                                conv_out: self.d_ws_gdn_conv.as_ptr(),
                                o_raw: self.d_gdn_o_raw.as_ptr(),
                                a: self.d_ws_gdn_a.as_ptr(),
                                b: self.d_ws_gdn_b.as_ptr(),
                                m,
                            },
                        )?;
                        Ok(())
                    })?;
                }
                GpuAttnLayer::Qsa(q) => {
                    let ki = self.qsa_layer_to_kv_idx[l].unwrap();
                    let kv = &self.qsa_kv_states[ki];
                    self.enqueue_qsa_deltas_pool(
                        l,
                        ki,
                        QsaPoolOpts {
                            sp_ptr: self.d_step_params.as_ptr(),
                            seq_pos_base: 0,
                            m,
                            use_m2_snap: false,
                        },
                    )?;
                    let arch7_opts = self.arch7.build_qsa_opts(
                        crate::arch7_seka::QsaOptsContext {
                            layer_idx: l,
                            kv_idx: ki,
                            compress_ratio: c.qsa_compress_ratio,
                            mode: crate::arch7_seka::QsaPassMode::Decode,
                            isolated: self.isolated,
                        },
                    );
                    let arch7_ptr = arch7_opts
                        .as_ref()
                        .map_or(std::ptr::null(), |o| o as *const _);
                    time_section(&mut prof.qsa_ms, &self.stream, &mut || {
                        check_rt(
                            unsafe {
                                qwen4_qsa_step_kv_f16_fast_arch7(
                                    self.d_mixed.as_ptr(),
                                    self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                                    self.d_step_params.as_ptr(),
                                    self.projection(&q.w_q),
                                    self.projection(&q.w_k),
                                    self.projection(&q.w_v),
                                    self.projection(&q.w_o),
                                    q.q_norm.as_ptr(),
                                    q.k_norm.as_ptr(),
                                    q.idx_qk_proj.as_ptr(),
                                    q.idx_q_norm.as_ptr(),
                                    q.idx_k_norm.as_ptr(),
                                    self.row_table(),
                                    ki as i32,
                                    kv.raw_idx_k_tail.as_ptr() as *mut f32,
                                    kv.pooled_k.as_ptr() as *mut u16,
                                    self.d_block_out.as_ptr() as *mut f32,
                                    self.d_ws_qsa.as_ptr() as *mut f32,
                                    self.d_qsa_split_ws.as_ptr() as *mut f32,
                                    self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                                    m,
                                    c.max_seq_len as i32,
                                    d,
                                    c.qsa_heads as i32,
                                    c.qsa_kv_heads as i32,
                                    c.qsa_head_dim as i32,
                                    c.qsa_idx_heads as i32,
                                    c.qsa_idx_dim as i32,
                                    c.qsa_compress_ratio as i32,
                                    c.qsa_budget as i32,
                                    c.rotary_dim as i32,
                                    c.rope_theta,
                                    c.mrope_sec_h as i32,
                                    c.mrope_sec_w as i32,
                                    c.eps,
                                    arch7_ptr,
                                    self.stream.raw(),
                                )
                            },
                            "qsa_step",
                        )
                    })?;
                }
            }

            time_section(&mut prof.hc_ms, &self.stream, &mut || {
                check_rt(
                    unsafe {
                        let (mwd_p, mwd_q6) = blk.mlp_hc.w_down.raw_ptr_and_q6();
                        let (mwu_p, mwu_q6) = blk.mlp_hc.w_up.raw_ptr_and_q6();
                        qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                            self.d_res_hc.as_ptr() as *mut f32,
                            self.d_block_out.as_ptr(),
                            self.d_inject.as_ptr(),
                            std::ptr::null(),
                            self.d_step_params.as_ptr().cast(),
                            blk.mlp_hc.hc_norm.as_ptr(),
                            mwd_p, mwd_q6,
                            mwu_p, mwu_q6,
                            blk.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                            self.d_mixed.as_ptr() as *mut f32,
                            self.d_inject.as_ptr() as *mut f32,
                            self.d_ws_hc_xn.as_ptr() as *mut f32,
                            self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                            self.d_ws_hc_lo.as_ptr() as *mut f32,
                            std::ptr::null_mut(),
                            m,
                            hc,
                            d,
                            lr,
                            c.eps,
                            self.stream.raw(),
                        )
                    },
                    "mlp_hc_pre_mix",
                )
            })?;

            if let Some(cache) = &self.game_cache {
                cache.feeder.check_running()?;
                cache.timed_out.zero_async(&self.stream)?;
                cache.feeder.set_active(true);
            }
            let mut slabs: *const *const u8 = std::ptr::null();
            let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
            time_section(&mut prof.router_ms, &self.stream, &mut || {
                check_rt(
                    unsafe {
                        qwen4_router_step_top8_ws(
                            self.d_mixed.as_ptr(),
                            blk.moe.gate_w.as_ptr(),
                            self.d_task_masks.as_ptr(),
                            bias_ptr,
                            self.d_step_params.as_ptr(),
                            self.d_router_logits.as_ptr() as *mut f32,
                            self.d_router_done.as_ptr() as *mut i32,
                            l as i32,
                            self.task_mask_layers() as i32,
                            self.d_router_ids.as_ptr() as *mut i32,
                            self.d_router_w.as_ptr() as *mut f32,
                            m,
                            d,
                            c.num_experts as i32,
                            c.top_k as i32,
                            self.stream.raw(),
                        )
                    },
                    "router_step_top8",
                )?;
                slabs = self.resolve_expert_routes(l, &blk.moe, m)?;
                Ok(())
            })?;
            if let Some(cache) = &self.game_cache {
                cache.feeder.set_active(false);
                cache.feeder.check_running()?;
            }
            let mut layer_misses = 0u32;
            let ids = self.d_router_ids.read_prefix(c.top_k)?;
            let addresses = if let Some(cache) = &self.game_cache {
                cache.resolved.to_vec()?
            } else {
                blk.moe.slab_ptrs.to_vec()?
            };
            let host = self.host_expert_mirror.device_ptr() as u64;
            let end = host.saturating_add(self.host_expert_mirror.len() as u64);
            for &eid in &ids {
                if addresses.get(eid as usize).is_some_and(|&p| p != 0 && !(host..end).contains(&p)) {
                    prof.moe_vram_hits += 1;
                } else {
                    prof.moe_host_misses += 1;
                    layer_misses += 1;
                }
            }
            let mws = self.moe_ws();
            let sh_lora = self.shared_expert_lora_projections(&blk.moe);
            let (sg_p, sg_q6) = blk.moe.sh_gate_w.matrix.raw_ptr_and_q6();
            let (su_p, su_q6) = blk.moe.sh_up_w.matrix.raw_ptr_and_q6();
            let (sd_p, sd_q6) = blk.moe.sh_down_w.matrix.raw_ptr_and_q6();
            let mut layer_ms = 0.0f32;
            let mut sh_ms = 0.0f32;
            time_section(&mut layer_ms, &self.stream, &mut || {
                check_rt(unsafe {
                    qwen4_any_codec_moe_fused_ws(
                        self.d_mixed.as_ptr(),
                        self.d_router_ids.as_ptr(),
                        self.d_router_w.as_ptr(),
                        slabs,
                        self.codebooks_lut.as_ptr(),
                        std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(),
                        self.d_block_out.as_ptr() as *mut f32,
                        mws, l as i32, 1, d, inter, c.top_k as i32, self.stream.raw(),
                    )
                }, "moe_routed_fixed")
            })?;
            time_section(&mut sh_ms, &self.stream, &mut || {
                if let Some((sh_g, sh_u, sh_d)) = sh_lora {
                    check_rt(unsafe {
                        qwen4_shared_expert_proj_add_ws(
                            self.d_mixed.as_ptr(), sh_g, sh_u, sh_d,
                            blk.moe.sh_gate_inp.as_ptr(),
                            self.d_sh_gate.as_ptr() as *mut f32,
                            self.d_sh_up.as_ptr() as *mut f32,
                            self.d_sh_down.as_ptr() as *mut f32,
                            self.d_sh_scale.as_ptr() as *mut f32,
                            self.d_block_out.as_ptr() as *mut f32,
                            self.d_step_params.as_ptr(),
                            1, d, inter, self.stream.raw(),
                        )
                    }, "moe_sh_lora")
                } else {
                    check_rt(unsafe {
                        crate::cuda_ffi::qwen4_shared_expert_add_ws(
                            self.d_mixed.as_ptr(), sg_p, sg_q6, su_p, su_q6, sd_p, sd_q6,
                            blk.moe.sh_gate_inp.as_ptr(), self.d_block_out.as_ptr() as *mut f32,
                            mws, 1, d, inter, self.stream.raw(),
                        )
                    }, "moe_sh")
                }
            })?;
            let tot_layer_ms = layer_ms + sh_ms;
            prof.moe_gate_up_ms += layer_ms;
            prof.moe_shared_ms += sh_ms;
            prof.moe_ms += tot_layer_ms;
            if blk.moe.is_q4_layer {
                prof.moe_q4_ms += tot_layer_ms;
                prof.moe_q4_layers += 1;
            } else {
                prof.moe_q5_ms += tot_layer_ms;
                prof.moe_q5_layers += 1;
            }
            if layer_misses == 0 {
                prof.moe_hit_layer_ms += tot_layer_ms;
                prof.moe_hit_layers += 1;
            } else {
                prof.moe_miss_layer_ms += tot_layer_ms;
                prof.moe_miss_layers += 1;
            }
            self.enqueue_cvec_v2_angular_steer(l, self.d_block_out.as_ptr() as *mut f32, m)?;
            let steer_ptr = self.layer_steer_ptr(l);
            time_section(&mut prof.hc_ms, &self.stream, &mut || {
                check_rt(
                    unsafe {
                        qwen4_hc_combine_steer_step_f32(
                            self.d_res_hc.as_ptr() as *mut f32,
                            self.d_block_out.as_ptr(),
                            self.d_inject.as_ptr(),
                            steer_ptr,
                            self.d_step_params.as_ptr(),
                            m,
                            hc,
                            d,
                            self.stream.raw(),
                        )
                    },
                    "mlp_hc_combine_steer",
                )
            })?;
        }

        time_section(&mut prof.hc_ms, &self.stream, &mut || {
            let (fwd_p, fwd_q6) = self.final_mixer.w_down.raw_ptr_and_q6();
            let (fwu_p, fwu_q6) = self.final_mixer.w_up.raw_ptr_and_q6();
            check_rt(
                unsafe {
                    qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                        self.d_res_hc.as_ptr() as *mut f32,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        self.d_step_params.as_ptr().cast(),
                        self.final_mixer.hc_norm.as_ptr(),
                        fwd_p, fwd_q6,
                        fwu_p, fwu_q6,
                        std::ptr::null(),
                        self.d_mixed.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        self.d_ws_hc_xn.as_ptr() as *mut f32,
                        self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                        self.d_ws_hc_lo.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        m,
                        hc,
                        d,
                        lr,
                        c.eps,
                        self.stream.raw(),
                    )
                },
                "final_hc_mixer",
            )
        })?;
        time_section(&mut prof.lm_head_ms, &self.stream, &mut || {
            self.project(&self.lm_head, &self.d_mixed, &self.d_logits, m)
        })?;
        t_total_1.record(&self.stream)?;
        t_total_1.sync()?;
        prof.total_ms = t_total_0.elapsed_ms(&t_total_1)?;
        Ok(prof)
    }

    fn populate_arch7_step_params(&self, sp: &mut Qwen4StepParams) {
        if !self.isolated {
            if self.arch7.l1_prefix_pin.is_enabled() {
                sp.qsa_pin_blocks = self.arch7.qsa_pin_blocks(self.cfg.qsa_compress_ratio);
                sp.qsa_l1_token_end = self.arch7.l1_prefix_pin.l1_token_end as i32;
                sp.qsa_pasta_alpha = self.arch7.l1_prefix_pin.effective_pasta_alpha();
            } else {
                sp.qsa_pin_blocks = 0;
                sp.qsa_l1_token_end = 0;
                sp.qsa_pasta_alpha = 0.0;
            }
            if let Some(ref gdn) = self.arch7.gdn_deltas {
                sp.deltas_enabled = i32::from(gdn.config.enabled);
                sp.deltas_weight_cap = gdn.config.weight_cap();
                sp.deltas_inv_scale = gdn.config.inv_scale();
            }
        } else {
            sp.qsa_pin_blocks = 0;
            sp.qsa_l1_token_end = 0;
            sp.qsa_pasta_alpha = 0.0;
            sp.deltas_enabled = 0;
        }
        if let Some(ref cv2) = self.arch7.cvec_v2 {
            sp.cvec_v2_mode = cv2.steering_mode as i32;
            sp.cvec_v2_num_channels = cv2.num_channels as i32;
            sp.cvec_v2_global_max_rad = cv2.global_max_angle_rad;
            sp.cvec_v2_total_l1_cap = cv2.total_l1_cap;
        }
    }

    fn upload_step(&mut self, mut sp: Qwen4StepParams) -> Result<()> {
        sp.router_temp_ptr = self.d_router_temp.as_ref().map_or(0, |b| b.as_ptr() as u64);
        sp.routed_scale_ptr = self.d_routed_scale.as_ref().map_or(0, |b| b.as_ptr() as u64);
        self.populate_arch7_step_params(&mut sp);
        self.h_step_params.rotate_left(1);
        self.h_step_params[0].upload(&[sp], &self.d_step_params, &self.stream)
    }

    fn prepare_ple_rows(&mut self, tokens: &[u32]) -> Result<()> {
        let mut prev = self.last_two_tokens;
        self.ple_row_ids.clear();
        self.ple_row_ids.reserve(tokens.len() * self.cfg.ple_n_heads);
        for &tok in tokens {
            append_ple_ngram_rows(
                &mut self.ple_row_ids, tok as i64, &prev, &self.ple_multipliers,
                &self.ple_head_offsets[..self.cfg.ple_n_heads],
                &self.ple_head_vocab_sizes[..self.cfg.ple_n_heads],
                self.ple_eos_token_id, 3, self.cfg.ple_n_heads / 2,
            )?;
            prev = [prev[1], tok as i64];
        }
        Ok(())
    }

    /// Gather into a rotating 3-slot pinned host ring with zero per-step row-ID allocations
    /// and skip redundant host-gather + H2D transfer when the staged PLE row IDs are identical.
    fn stage_ple_q8_for_graph(&mut self, tokens: &[u32]) -> Result<bool> {
        if self.ple_weights.is_none() || self.ple_ring.is_none() {
            return Ok(false);
        }
        self.prepare_ple_rows(tokens)?;
        let Some(src) = self.ple_ring.as_ref().and_then(PleStagingRing::source_ref) else {
            self.last_staged_ple_rows.clear();
            self.d_ple_emb.zero_async(&self.stream)?;
            return Ok(false);
        };
        if !self.ple_row_ids.is_empty() && self.ple_row_ids == self.last_staged_ple_rows {
            return Ok(true);
        }
        self.h_ple_staged_q8.rotate_left(1);
        let submit_res = (|| -> Result<()> {
            let nbytes = src.gather_q8_rows(
                &self.ple_row_ids,
                self.cfg.ple_head_dim,
                self.h_ple_staged_q8[0].writable()?,
            )?;
            self.h_ple_staged_q8[0].submit(nbytes, &self.d_ple_staged_q8, &self.stream)
        })();
        if let Err(err) = submit_res {
            self.last_staged_ple_rows.clear();
            return Err(err);
        }
        self.last_staged_ple_rows.clear();
        self.last_staged_ple_rows.extend_from_slice(&self.ple_row_ids);
        Ok(true)
    }

    /// Execute `M in {1, 2, 3}` tokens via **Unified CUDA Graph** and return full logits (used for Golden tests).
    pub fn forward_tokens_graphed(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
    ) -> Result<Vec<f32>> {
        self.forward_step(tokens, task_name, steer_enabled, cvec_scales, lora_scales, None, true)
    }

    /// Execute `M in {1, 2, 3}` tokens via **Unified CUDA Graph** with **0 B D2H** (used for forced/replay steps).
    pub fn forward_tokens_graphed_noread(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
    ) -> Result<()> {
        let _ = self.forward_step(tokens, task_name, steer_enabled, cvec_scales, lora_scales, None, false)?;
        Ok(())
    }

    /// Execute `M in {1, 2, 3}` tokens via **Unified CUDA Graph** and sample directly on GPU
    /// (**4 B D2H `u32` token ID** instead of 1 MB FP32 logits!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_graphed_sample(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        sampling: &crate::sampler::SamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
        allowed_mask: Option<&[u64]>,
    ) -> Result<u32> {
        sampling.validate()?;
        if sampling.temperature > 0.0 && sampling.top_k != 1 && !sampling.supports_device_mtp() {
            self.forward_tokens_graphed_noread(tokens, task_name, steer_enabled, cvec_scales, lora_scales)?;
            return self.sample_last_logits_gpu(sampling, rng, history, allowed_mask);
        }
        self.forward_in_flight(tokens, task_name, steer_enabled, cvec_scales, lora_scales, None, true, |r| {
            let offset = (tokens.len() - 1) * r.cfg.vocab_size;
            let logits = unsafe { r.d_logits.as_ptr().add(offset) };
            r.queue_one(logits, sampling, rng, history, allowed_mask)
        })?;
        self.sample_id()
    }

    pub fn sampling_stats(&self) -> SamplingStats { self.sampling_stats }

    /// Read only the sampled ID. Unbounded and large stochastic supports
    /// retain the CPU reference implementation with its original RNG order.
    /// Sample the last logits row using `EnhancedSamplingConfig` (Min-P, DRY seq_breakers, local EDT,
    /// and region-gated Adaptive-LATB) directly on GPU (4B D2H!) when `top_k in 1..=256` or greedy.
    pub fn sample_last_logits_gpu_enhanced(
        &mut self,
        ext: &crate::sampler::EnhancedSamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
        allowed_mask: Option<&[u64]>,
    ) -> Result<u32> {
        self.check_not_poisoned()?;
        anyhow::ensure!(self.last_logits_valid && self.last_m != 0, "no live logits to sample");
        ext.validate()?;
        let cfg = &ext.base;
        if cfg.temperature > 0.0 && cfg.top_k != 1 && !cfg.supports_device_mtp() {
            self.sampling_stats.host_rows += 1;
            return crate::sampler::sample_token_enhanced(
                &self.read_last_logits()?,
                ext,
                rng,
                history,
                allowed_mask,
            );
        }
        let off = self.last_m.saturating_sub(1) * self.cfg.vocab_size;
        let logits = unsafe { self.d_logits.as_ptr().add(off) };
        let u = if cfg.temperature == 0.0 || cfg.top_k == 1 { 0.0 } else { rng.next_f32() };
        self.queue_distribution_enhanced(logits, ext, u, history, allowed_mask)?;
        self.queue_read_ids(1)?;
        self.stream.sync()?;
        self.sample_id()
    }

    fn queue_distribution_enhanced(
        &mut self,
        logits: *const f32,
        ext: &crate::sampler::EnhancedSamplingConfig,
        u: f32,
        history: &[u32],
        allowed: Option<&[u64]>,
    ) -> Result<()> {
        use std::ptr::null;
        let cfg = &ext.base;
        let mask = if let Some(bits) = allowed {
            self.sampling_stats.mask_rows += 1;
            let dst = self.h_mask.writable()?;
            let n = dst.len().min(bits.len());
            dst[..n].copy_from_slice(&bits[..n]);
            dst[n..].fill(0);
            self.h_mask.submit(self.d_sample_mask.len(), &self.d_sample_mask, &self.stream)?;
            self.d_sample_mask.as_ptr()
        } else {
            null()
        };
        let (latb_ptr, latb_margin, latb_pen) = if ext.latb_active {
            if let Some(ref latb) = ext.latb {
                if !latb.foreign_token_bits.is_empty() && latb.soft_penalty != 0.0 {
                    let dst = self.h_latb_mask.writable()?;
                    let n = dst.len().min(latb.foreign_token_bits.len());
                    dst[..n].copy_from_slice(&latb.foreign_token_bits[..n]);
                    dst[n..].fill(0);
                    self.h_latb_mask
                        .submit(self.d_latb_mask.len(), &self.d_latb_mask, &self.stream)?;
                    (self.d_latb_mask.as_ptr(), latb.confidence_margin, latb.soft_penalty)
                } else {
                    (null(), 0.0, 0.0)
                }
            } else {
                (null(), 0.0, 0.0)
            }
        } else {
            (null(), 0.0, 0.0)
        };
        let repeat = cfg.presence_penalty != 0.0 || cfg.repeat_penalty != 1.0;
        let dry = cfg.dry_multiplier > 0.0;
        let staging = &mut self.penalty_upload[0];
        if dry || repeat {
            self.penalties
                .reconcile(history, if repeat { self.cfg.vocab_size } else { 0 });
        }
        let history_mask = if repeat && !self.penalties.tokens.is_empty() {
            self.sampling_stats.repeat_rows += 1;
            if let Some(range) = self.penalties.dirty.clone() {
                let n = range.len();
                staging.mask.writable()?[..n].copy_from_slice(&self.penalties.mask[range.clone()]);
                staging
                    .mask
                    .submit_at(n, range.start, &self.d_history_mask, &self.stream)?;
                self.penalties.dirty = None;
                self.sampling_stats.history_words += n as u64;
            }
            self.d_history_mask.as_ptr()
        } else {
            null()
        };
        if dry {
            self.sampling_stats.dry_rows += 1;
            let pairs = crate::sampler::compute_dry_penalties_with_breakers(
                &self.penalties.tokens,
                cfg.dry_multiplier,
                cfg.dry_base,
                cfg.dry_allowed_length,
                &ext.dry_seq_breakers,
            );
            let dry_count = pairs.len();
            self.dry_count = dry_count;
            if dry_count > 0 {
                anyhow::ensure!(dry_count <= self.d_dry_ids.len(), "DRY support overflow");
                let ids = staging.ids.writable()?;
                let vals = staging.values.writable()?;
                for (i, (id, val)) in pairs.into_iter().enumerate() {
                    ids[i] = id;
                    vals[i] = val;
                }
                staging.ids.submit(dry_count, &self.d_dry_ids, &self.stream)?;
                staging.values.submit(dry_count, &self.d_dry_vals, &self.stream)?;
            }
        }
        let (edt_en, edt_min, edt_max, edt_lo, edt_hi) = match ext.edt {
            Some(ref e) => (1, e.min_temp, e.max_temp, e.low_entropy, e.high_entropy),
            None => (0, 0.0, 0.0, 0.0, 0.0),
        };
        check_rt(
            unsafe {
                crate::cuda_ffi::qwen4_sample_token_f32_enhanced(
                    crate::cuda_ffi::Qwen4EnhancedSampleIo {
                        logits,
                        allowed_mask: mask,
                        history_mask,
                        latb_foreign_mask: latb_ptr,
                        dry_ids: self.d_dry_ids.as_ptr(),
                        dry_vals: self.d_dry_vals.as_ptr(),
                        out_id: self.d_sample_id.as_mut_ptr(),
                        scratch_u32: self.d_sample_scratch.as_mut_ptr(),
                    },
                    crate::cuda_ffi::Qwen4EnhancedSampleParams {
                        vocab: self.cfg.vocab_size as i32,
                        dry_count: if dry { self.dry_count as i32 } else { 0 },
                        top_k: cfg.top_k as i32,
                        edt_enabled: edt_en,
                        presence_penalty: cfg.presence_penalty,
                        repeat_penalty: cfg.repeat_penalty,
                        latb_confidence_margin: latb_margin,
                        latb_soft_penalty: latb_pen,
                        temperature: cfg.temperature,
                        min_p: if ext.min_p > 0.0 { ext.min_p } else { cfg.min_p },
                        top_p: cfg.top_p,
                        edt_min_temp: edt_min,
                        edt_max_temp: edt_max,
                        edt_low_entropy: edt_lo,
                        edt_high_entropy: edt_hi,
                        rand_u: u,
                    },
                    self.stream.raw(),
                )
            },
            "qwen4_sample_token_f32_enhanced",
        )
    }

    pub fn sample_last_logits_gpu(
        &mut self,
        sampling: &crate::sampler::SamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
        allowed_mask: Option<&[u64]>,
    ) -> Result<u32> {
        self.check_not_poisoned()?;
        anyhow::ensure!(self.last_logits_valid && self.last_m != 0, "no live logits to sample");
        sampling.validate()?;
        if sampling.temperature > 0.0 && sampling.top_k != 1 && !sampling.supports_device_mtp() {
            self.sampling_stats.host_rows += 1;
            return crate::sampler::sample_token(&self.read_last_logits()?, sampling, rng, history, allowed_mask);
        }
        let off = self.last_m.saturating_sub(1) * self.cfg.vocab_size;
        let logits = unsafe { self.d_logits.as_ptr().add(off) };
        self.queue_one(logits, sampling, rng, history, allowed_mask)?;
        self.stream.sync()?;
        self.sample_id()
    }

    fn sample_logits_row_gpu(
        &mut self, row: usize, sampling: &crate::sampler::SamplingConfig, history: &[u32],
    ) -> Result<u32> {
        sampling.validate()?;
        let logits = unsafe { self.d_logits.as_ptr().add(row * self.cfg.vocab_size) };
        let greedy = crate::sampler::SamplingConfig { temperature: 0.0, top_k: 1, ..sampling.clone() };
        self.queue_distribution(logits, 0, &greedy, 0.0, history, None, None)?;
        self.queue_read_ids(1)?;
        self.stream.sync()?;
        self.sample_id()
    }

    fn sample_id(&self) -> Result<u32> {
        let id = self.h_sample_id.as_slice()[0];
        anyhow::ensure!(id >= 0 && (id as usize) < self.cfg.vocab_size, "invalid sampled token {id}");
        Ok(id as u32)
    }

    fn queue_read_ids(&mut self, count: usize) -> Result<()> {
        anyhow::ensure!(count <= self.h_sample_id.len() && count <= self.d_sample_id.len(), "invalid sample read");
        // The caller completes this stream before reading or reusing the slot.
        check_rt(unsafe {
            crate::cuda_ffi::cudaMemcpyAsync(
                self.h_sample_id.host_mut_ptr().cast(), self.d_sample_id.as_ptr().cast(),
                count * std::mem::size_of::<i32>(), crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                self.stream.raw(),
            )
        }, "sample IDs D2H")
    }

    fn queue_one(
        &mut self, logits: *const f32, cfg: &crate::sampler::SamplingConfig,
        rng: &mut crate::sampler::SamplerRng, history: &[u32], mask: Option<&[u64]>,
    ) -> Result<()> {
        let u = if cfg.temperature == 0.0 || cfg.top_k == 1 { 0.0 } else { rng.next_f32() };
        self.queue_distribution(logits, 0, cfg, u, history, None, mask)?;
        self.queue_read_ids(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_distribution(
        &mut self, logits: *const f32, slot: usize, cfg: &crate::sampler::SamplingConfig,
        u: f32, history: &[u32], append: Option<u32>, allowed: Option<&[u64]>,
    ) -> Result<()> {
        use std::ptr::null;
        let mask = if let Some(bits) = allowed {
            self.sampling_stats.mask_rows += 1;
            let dst = self.h_mask.writable()?;
            let n = dst.len().min(bits.len());
            dst[..n].copy_from_slice(&bits[..n]);
            dst[n..].fill(0);
            self.h_mask.submit(self.d_sample_mask.len(), &self.d_sample_mask, &self.stream)?;
            self.d_sample_mask.as_ptr()
        } else { null() };
        let repeat = cfg.presence_penalty != 0.0 || cfg.repeat_penalty != 1.0;
        let dry = cfg.dry_multiplier > 0.0;
        let staging = &mut self.penalty_upload[usize::from(slot == 2)];
        if dry || repeat {
            // q and p use the same history. Only the bonus sees the draft.
            if slot == 0 {
                self.penalties.reconcile(history, if repeat { self.cfg.vocab_size } else { 0 });
            }
            if let Some(id) = append { self.penalties.push(id); }
        }
        let history_mask = if repeat && !self.penalties.tokens.is_empty() {
            self.sampling_stats.repeat_rows += 1;
            if let Some(range) = self.penalties.dirty.clone() {
                let n = range.len();
                staging.mask.writable()?[..n].copy_from_slice(&self.penalties.mask[range.clone()]);
                staging.mask.submit_at(n, range.start, &self.d_history_mask, &self.stream)?;
                self.penalties.dirty = None;
                self.sampling_stats.history_words += n as u64;
            }
            self.d_history_mask.as_ptr()
        } else { null() };
        if dry { self.sampling_stats.dry_rows += 1; }
        if dry && slot != 1 {
            let pairs = crate::sampler::compute_dry_penalties(
                &self.penalties.tokens, cfg.dry_multiplier, cfg.dry_base, cfg.dry_allowed_length,
            );
            let dry_count = pairs.len();
            self.dry_count = dry_count;
            if dry_count > 0 {
                anyhow::ensure!(dry_count <= self.d_dry_ids.len(), "DRY support overflow");
                let ids = staging.ids.writable()?;
                let vals = staging.values.writable()?;
                for (i, (id, val)) in pairs.into_iter().enumerate() {
                    ids[i] = id;
                    vals[i] = val;
                }
                staging.ids.submit(dry_count, &self.d_dry_ids, &self.stream)?;
                staging.values.submit(dry_count, &self.d_dry_vals, &self.stream)?;
            }
        }
        // q and p write result[0] at distinct times. The bonus writes result[1].
        // When min_p > 0.0 on stochastic sampling, dispatch through qwen4_sample_token_f32_enhanced
        // which populates the exact same SAMPLE_WORDS sparse support layout for qwen4_mtp_decide.
        if cfg.min_p > 0.0 && cfg.temperature > 0.0 && cfg.top_k != 1 {
            check_rt(
                unsafe {
                    crate::cuda_ffi::qwen4_sample_token_f32_enhanced(
                        crate::cuda_ffi::Qwen4EnhancedSampleIo {
                            logits,
                            allowed_mask: mask,
                            history_mask,
                            latb_foreign_mask: null(),
                            dry_ids: self.d_dry_ids.as_ptr(),
                            dry_vals: self.d_dry_vals.as_ptr(),
                            out_id: self.d_sample_id.as_mut_ptr().add(slot.saturating_sub(1)),
                            scratch_u32: self.d_sample_scratch.as_mut_ptr().add(slot * SAMPLE_WORDS),
                        },
                        crate::cuda_ffi::Qwen4EnhancedSampleParams {
                            vocab: self.cfg.vocab_size as i32,
                            dry_count: if dry { self.dry_count as i32 } else { 0 },
                            top_k: cfg.top_k as i32,
                            edt_enabled: 0,
                            presence_penalty: cfg.presence_penalty,
                            repeat_penalty: cfg.repeat_penalty,
                            latb_confidence_margin: 0.0,
                            latb_soft_penalty: 0.0,
                            temperature: cfg.temperature,
                            min_p: cfg.min_p,
                            top_p: cfg.top_p,
                            edt_min_temp: 0.0,
                            edt_max_temp: 0.0,
                            edt_low_entropy: 0.0,
                            edt_high_entropy: 0.0,
                            rand_u: u,
                        },
                        self.stream.raw(),
                    )
                },
                "qwen4_sample_token_f32_enhanced(min_p)",
            )
        } else {
            check_rt(unsafe {
                crate::cuda_ffi::qwen4_sample_token_f32(
                    logits, self.cfg.vocab_size as i32, mask, history_mask,
                    cfg.presence_penalty, cfg.repeat_penalty, self.d_dry_ids.as_ptr(),
                    self.d_dry_vals.as_ptr(), if dry { self.dry_count as i32 } else { 0 }, cfg.temperature, cfg.top_k as i32,
                    cfg.top_p, u, self.d_sample_id.as_mut_ptr().add(slot.saturating_sub(1)),
                    self.d_sample_scratch.as_mut_ptr().add(slot * SAMPLE_WORDS), self.stream.raw(),
                )
            }, "qwen4_sample_token_f32")
        }
    }

    /// Read ONLY the last row of logits (`vocab` FP32 values) to CPU (only for Golden / explicit inspection).
    pub fn read_last_logits(&self) -> Result<Vec<f32>> {
        self.check_not_poisoned()?;
        anyhow::ensure!(self.last_logits_valid && self.last_m != 0, "no live logits to read");
        self.stream.sync()?;
        let vocab = self.cfg.vocab_size;
        let off = self.last_m.saturating_sub(1) * vocab;
        let mut out: Vec<f32> = Vec::with_capacity(vocab);
        let bytes = vocab * std::mem::size_of::<f32>();
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpy(
                    out.as_mut_ptr().cast(),
                    self.d_logits.as_ptr().add(off).cast(),
                    bytes,
                    crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "read_last_logits D2H",
        )?;
        unsafe { out.set_len(vocab) };
        Ok(out)
    }

    /// Batched chunked prefill returning 0 B D2H (caller can sample last logits directly on GPU!).
    pub fn prefill_tokens_noread(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
    ) -> Result<()> {
        self.prefill_tokens_inner(tokens, task_name, steer_enabled, cvec_scales, lora_scales, false, &|| false)?;
        Ok(())
    }

    /// Batched chunked prefill + GPU-side sampling (returns ONLY 4 B token_id via D2H!).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tokens_sample(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        sampling: &crate::sampler::SamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
        allowed_mask: Option<&[u64]>,
    ) -> Result<u32> {
        self.prefill_tokens_inner(tokens, task_name, steer_enabled, cvec_scales, lora_scales, false, &|| false)?;
        self.sample_last_logits_gpu(sampling, rng, history, allowed_mask)
    }

    /// Batched chunked prefill (chunk up to 32 tokens per pass):
    /// - Reuses Q6_K dense weights across up to 8 tokens per load (`M_TILE = 8`)
    /// - Batches GDN projections/recurrence (register-resident S loaded 1x per chunk!)
    /// - Batches QSA Q/K/V/idx/O projections via `qwen4_qsa_prefill_kv_f16`
    /// - Runs `lm_head` ONLY on the very last prompt token (saves ~15 GB on a 37-tok prompt!)
    /// - Leaves `d_res_hc[0]` and `last_m=1` compatible with `blk.40` MTP drafting.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
    ) -> Result<Vec<f32>> {
        self.prefill_tokens_inner(tokens, task_name, steer_enabled, cvec_scales, lora_scales, true, &|| false)
    }

    /// Natural prefill boundary for reusable prompt checkpoints. Each
    /// submission uses the same token tile and PLE slot geometry.
    pub fn prefill_tile_tokens(&self) -> usize {
        let bytes = self.cfg.ple_n_heads * (self.cfg.ple_head_dim / 32) * crate::codec::Q8_0_BLOCK_BYTES;
        if bytes > 0 && self.ple_ring.as_ref().is_some_and(|r| r.has_source()) {
            PREFILL_TILE_TOKENS.min((PLE_PREFILL_SLOT_BYTES / bytes).max(1))
        } else {
            PREFILL_TILE_TOKENS
        }
    }

    /// Stop only between completed submissions. A false result leaves a partial
    /// prefix, never a usable last-logits row for the requested prompt.
    pub fn prefill_interruptible(
        &mut self, tokens: &[u32], task: &str, steer: bool, cv: &[f32; 16],
        lora: &[f32; 4], cancel: &dyn Fn() -> bool,
    ) -> Result<bool> {
        if cancel() { return Ok(false); }
        if tokens.is_empty() { return Ok(true); }
        let start = self.seq_pos;
        self.prefill_tokens_inner(tokens, task, steer, cv, lora, false, cancel)?;
        Ok(self.seq_pos == start + tokens.len() && !cancel())
    }

    fn upload_hot_range(&self, from: usize, to: usize) -> Result<()> {
        if from >= to { return Ok(()); }
        let voff_pairs: Vec<Vec<Option<usize>>> = self.blocks.iter().chain(&self.mtp_block).map(|b| b.moe.offsets.clone()).collect();
        Self::upload_fixed_experts_from_mirror(
            &voff_pairs,
            &self.mirror_offsets,
            &self.aligned_lens,
            &self.mirror_aligned_lens,
            &self.host_expert_mirror,
            &self.d_moe_staging,
            &self.d_moe_unpack_scratch,
            self.memory.expert_pool.va_base(),
            from,
            to,
            self.codebooks_lut.as_ptr(),
            self.cfg.hidden_size,
            self.cfg.moe_intermediate,
            &self.stream,
        )
    }

    fn has_game_offload(&self) -> bool {
        self.game_cache.is_some() || (self.game && self.promoe_offload.is_some())
    }

    fn lend_game_pages(&mut self, bytes: usize) -> Result<()> {
        // Bulk prefill reads the complete mirror directly. The decode graph
        // and offload engine do not use static hot pages until the next step.
        if !self.has_game_offload() || self.active_hot_bytes == 0 { return Ok(()); }
        let (free, total) = VmmPool::query_vram_info()?;
        let gran = self.memory.expert_pool.granularity();
        let deficit = game_min_free_bytes(total).saturating_add(bytes).saturating_sub(free);
        if deficit == 0 { return Ok(()); }
        let target = self.active_hot_bytes.saturating_sub(crate::vmm::align_up_chunk(deficit, gran));
        self.stream.sync()?;
        self.active_hot_bytes = self.memory.expert_pool.resize_mapped(target).inspect_err(|e| {
            self.poisoned = Some(format!("game prefill unmap failed: {e:#}"));
        })?;
        self.publish_tables()?;
        self.sync_runtime_three_tier_and_promoe()
    }

    fn return_game_pages(&mut self, previous: usize) -> Result<()> {
        let current = self.active_hot_bytes;
        if current == previous { return Ok(()); }
        self.stream.sync()?;
        self.memory.expert_pool.resize_mapped(previous)?;
        self.upload_hot_range(current, previous)?;
        self.active_hot_bytes = previous;
        self.publish_tables()?;
        self.sync_runtime_three_tier_and_promoe()
    }

    /// Derive exact runtime VMM pool sizing dynamically from the loaded `.w4m` geometry and
    /// active daily/game hot-expert layouts (single source of truth; zero static defaults).
    pub fn current_vram_sizing(&self) -> crate::vram_guard::VramPoolSizing {
        let daily_ctx = self.cfg.max_seq_len;
        let game_ctx = crate::vram_guard::GAME_MAX_ACTIVE_TOKENS.min(daily_ctx);
        crate::vram_guard::VramPoolSizing::from_geometry(
            self.qsa_kv_states.len().max(1),
            self.cfg.qsa_kv_heads,
            self.cfg.qsa_head_dim,
            daily_ctx,
            game_ctx,
            self.daily_hot_bytes.max(VMM_CHUNK_BYTES),
            self.game_hot_bytes.max(VMM_CHUNK_BYTES),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_tokens_inner(
        &mut self, tokens: &[u32], task: &str, steer: bool, cv: &[f32; 16],
        lora: &[f32; 4], read: bool, cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let mut workspace = std::mem::take(&mut self.prefill_workspace);
        let previous = self.active_hot_bytes;
        let result = self.prefill_with_workspace(
            &mut workspace, tokens, task, steer, cv, lora, read, None, cancel,
        );
        if self.has_game_offload() && tokens.len() > 3 {
            // The graph retains static addresses. Restore even on cancellation
            // and refuse further launches after any failed mapping or upload.
            drop(workspace);
            self.return_game_pages(previous).inspect_err(|e| {
                self.poisoned = Some(format!("game expert restore failed: {e:#}"));
            })?;
        } else if result.is_ok() {
            self.prefill_workspace = workspace;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_with_workspace(
        &mut self,
        workspace: &mut PrefillWorkspace,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        read_logits: bool,
        vision_override: Option<(&crate::vision::EncodedVisionSpan, &[i32], &[i32], &[i32])>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        self.check_not_poisoned()?;
        if tokens.is_empty() {
            bail!("prefill_tokens requires non-empty tokens");
        }
        if self.seq_pos.checked_add(tokens.len()).is_none_or(|end| end > self.capacity()) {
            bail!("context length exceeded in prefill_tokens");
        }
        if tokens.iter().any(|&t| t as usize >= self.cfg.vocab_size) {
            bail!("token outside embedding vocabulary");
        }
        let task_idx = *self
            .task_index_map
            .get(task_name)
            .with_context(|| format!("unknown task mask {task_name}"))? as i32;

        let mtp_enabled_here = vision_override.is_none()
            && !self.branching && !self.isolated && !self.game
            && self.mtp_hnorm.is_some()
            && self.mtp_enorm.is_some()
            && self.mtp_eh_proj.is_some()
            && self.mtp_block.is_some()
            && self.mtp_qsa_kv.is_some();
        if self.mtp_can_draft() {
            if let Some((row, token, kv, rope)) = self.mtp_pending_kv {
                self.mtp_populate_kv_row(row, token, kv, rope, task_name)?;
                self.mtp_pos = kv + 1;
                self.mtp_pending_kv = None;
            }
        }
        let seka_needs_prefill = self
            .arch7
            .seka
            .as_ref()
            .is_some_and(|s| self.seq_pos < s.prefix_tokens);
        if tokens.len() <= 3 && vision_override.is_none() && !seka_needs_prefill {
            if cancel() { return Ok(Vec::new()); }
            let start = self.seq_pos;
            let rope = self.rope_pos;
            let aligned = mtp_enabled_here && (start == 0 || (self.mtp_history_valid
                && self.mtp_pos + 1 == start && self.last_m != 0));
            // Consume the old residual on the same stream before the trunk
            // overwrites it. The new residual rows follow the graph in order.
            if aligned && start != 0 {
                self.queue_mtp_row(self.last_m - 1, tokens[0], start - 1, rope, task_name)?;
            }
            self.forward_in_flight(tokens, task_name, steer_enabled, cvec_scales, lora_scales,
                None, true, |runner| {
                    if aligned {
                        for (i, &token) in tokens.iter().enumerate().skip(1) {
                            runner.queue_mtp_row(i - 1, token, start + i - 1, rope + i, task_name)?;
                        }
                    }
                    Ok(())
                })?;
            if aligned {
                self.mtp_pos = self.seq_pos - 1;
                self.mtp_history_valid = true;
            }
            return if read_logits { self.read_last_logits() } else { Ok(Vec::new()) };
        }
        self.ensure_kv_mapped(self.seq_pos + tokens.len())?;

        let c = self.cfg.clone();
        let max_chunk = self.prefill_tile_tokens().min(tokens.len());
        let prof_pf = std::env::var("WIFE_PROFILE_STEP4").as_deref() == Ok("1");
        let (mut pf_ple_ms, mut pf_hc_ms, mut pf_gdn_ms, mut pf_qsa_ms, mut pf_rtr_ms, mut pf_moe_ms, mut pf_lm_ms) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let t_pf_start = std::time::Instant::now();
        let use_tc = max_chunk >= 8 && self.supports_tc_prefill();
        let sg_q6_all = self.blocks.iter().all(|b| {
            b.moe.sh_gate_w.matrix.raw_ptr_and_q6().1 != 0
                && b.moe.sh_up_w.matrix.raw_ptr_and_q6().1 != 0
                && b.moe.sh_down_w.matrix.raw_ptr_and_q6().1 != 0
        });
        let tc_moe_ok = use_tc
            && (c.hidden_size & 127) == 0
            && (c.moe_intermediate & 127) == 0
            && (c.hidden_size & 255) == 0
            && (c.moe_intermediate & 255) == 0
            && sg_q6_all;
        let rem_chunk = tokens.len() % max_chunk;
        let max_fallback_m = if !tc_moe_ok {
            max_chunk
        } else if rem_chunk > 0 && rem_chunk < 8 {
            rem_chunk
        } else {
            0
        };
        let hc = c.hc_count;
        let d = c.hidden_size;
        let hc_dim = hc * d;
        let lr = c.hc_lr;
        let inter = c.moe_intermediate;
        let gdn_c_dim = (2 * c.gdn_nk + c.gdn_nv) * c.gdn_d;
        let gdn_v_dim = c.gdn_nv * c.gdn_d;
        let cvec_layers = (c.cvec_end_inclusive - c.cvec_start_layer + 1) as i32;

        let qd = c.qsa_heads * c.qsa_head_dim;
        let kd = c.qsa_kv_heads * c.qsa_head_dim;
        let id = (c.qsa_idx_heads + 1) * c.qsa_idx_dim;
        let qsa_pool_cap = (c.max_seq_len + c.qsa_budget) / c.qsa_compress_ratio;
        let end_blocks = (self.seq_pos + tokens.len()) / c.qsa_compress_ratio;
        let keep = c.qsa_budget / c.qsa_compress_ratio;
        let stride = if end_blocks > keep { end_blocks } else { 0 };
        let aux = max_chunk * (c.qsa_idx_dim + stride + if stride > 0 { keep } else { 0 });
        let projected = max_chunk * (3 * qd + 2 * kd + id);
        let d_ws_qsa = PrefillWorkspace::buffer(&mut workspace.d_ws_qsa, projected + qsa_pool_cap.max(aux))?;
        let qsa_raw = unsafe { d_ws_qsa.as_ptr().add(projected) as *mut f32 };
        let qsa_scores = unsafe { qsa_raw.add(max_chunk * c.qsa_idx_dim) };
        let qsa_ids = unsafe { qsa_scores.add(max_chunk * stride) as *mut i32 };
        let has_sh_lora = self.has_shared_expert_lora();
        let host_base = self.host_expert_mirror.device_ptr() as u64;
        let host_end = host_base.saturating_add(self.host_expert_mirror.len() as u64);

        // Step 4 Tensor Core transient workspace (16 MiB shared FP16 weight scratch + Grouped MoE!)
        let max_k = hc_dim.max(qd).max(gdn_v_dim).max(d).max(inter);
        // A flexible Daily tier can shrink after the workspace is charged.
        // Size the decode scratch for every reachable non-core expert.
        let fixed_limit = if self.has_game_offload() {
            0
        } else if !self.game && self.memory.expert_pool.independently_trimmable() {
            self.active_hot_bytes.min(self.game_hot_bytes)
        } else {
            self.active_hot_bytes
        };
        let max_cold_slots = if tc_moe_ok && !self.game_nested_resident {
            self.blocks.iter().enumerate().map(|(l, blk)| {
                (0..c.num_experts).filter(|&e| {
                    let mirror_has = self.mirror_offsets.get(l).and_then(|r| r.get(e)).copied().flatten().is_some();
                    let in_vram = blk.moe.offsets.get(e).copied().flatten().is_some_and(|off| {
                        let len = self.aligned_lens.get(l).and_then(|r| r.get(e)).copied().unwrap_or(0);
                        off + len <= fixed_limit
                    });
                    mirror_has && !in_vram
                }).count()
            }).max().unwrap_or(0).min(max_chunk * c.top_k)
        } else {
            0
        };

        // Keep the length-dependent QSA range independent. The other 49
        // temporaries have one shared device allocation and disjoint views.
        let n_emb_cap = (max_chunk + 3) / 4;
        macro_rules! scratch {
            ($($name:ident : $ty:ty = $count:expr),+ $(,)?) => {
                let mut layout = crate::cuda_ffi::DeviceLayout::default();
                $(let $name = layout.reserve::<$ty>($count)?;)+
                self.lend_game_pages(layout.bytes())?;
                let retained = workspace.storage.as_ref().map_or(0, |s| s.len());
                self.make_room(layout.bytes().saturating_sub(retained))?;
                let storage = layout.allocate(&mut workspace.storage)?;
                $(let $name = &mut $name.bind(storage)?;)+
            }
        }
        scratch! {
            d_res_hc: f32 = max_chunk * hc_dim,
            d_mtp_res_pair: f32 = max_chunk * hc_dim,
            d_mixed: f32 = max_chunk * d,
            d_inject: f32 = max_chunk * hc,
            d_block_out: f32 = max_chunk * d,
            d_ple_emb: f32 = max_chunk * c.ple_n_heads * c.ple_head_dim,
            d_ple_tmp: f32 = max_chunk * hc_dim,
            d_ws_hc_xn: f32 = max_chunk * hc_dim,
            d_ws_hc_lo: f32 = max_chunk * lr,
            d_ws_ple_gated: f32 = max_chunk * hc_dim,
            d_ws_ple_normed: f32 = max_chunk * hc_dim,
            d_ws_gdn_qkv: f32 = max_chunk * gdn_c_dim,
            d_ws_gdn_conv: f32 = max_chunk * gdn_c_dim,
            d_ws_gdn_z: f32 = max_chunk * gdn_v_dim,
            d_ws_gdn_a: f32 = max_chunk * c.gdn_nv,
            d_ws_gdn_b: f32 = max_chunk * c.gdn_nv,
            d_ws_gdn_gated: f32 = max_chunk * gdn_v_dim,
            d_router_ids: i32 = max_chunk * c.top_k,
            d_router_w: f32 = max_chunk * c.top_k,
            d_moe_h_act: f32 = (max_fallback_m * c.top_k * 2 * inter).max(1),
            d_moe_y_tmp: f32 = (max_fallback_m * c.top_k * d).max(1),
            d_sh_gate: f32 = max_chunk * inter,
            d_sh_up: f32 = max_chunk * inter,
            d_sh_down: f32 = if has_sh_lora { max_chunk * d } else { 1 },
            d_sh_scale: f32 = max_chunk,
            d_router_logits: f32 = max_chunk * c.num_experts,
            d_router_done: i32 = max_chunk,
            d_pf_x_q8: u8 = max_chunk * (d / 32) * 40,
            d_pf_h_q8: u8 = (max_fallback_m * c.top_k * (inter / 32) * 40).max(1),
            d_pf_xn_q8: u8 = max_chunk * hc * (d / 32) * 40,
            d_tc_w_f16: u16 = if use_tc { QWEN4_TC_W_F16_ELEMS } else { 1 },
            d_tc_x_f16: u16 = if use_tc { max_chunk * max_k } else { 1 },
            d_tc_hc_up: f32 = if use_tc { max_chunk * hc_dim } else { 1 },
            d_tc_gdn_oraw: f32 = if use_tc { max_chunk * gdn_v_dim } else { 1 },
            d_tc_grp_counts: i32 = if use_tc { c.num_experts } else { 1 },
            d_tc_grp_offsets: i32 = if use_tc { c.num_experts + 1 } else { 1 },
            d_tc_act_eids: i32 = if use_tc { c.num_experts } else { 1 },
            d_tc_act_offs: i32 = if use_tc { c.num_experts } else { 1 },
            d_tc_act_cnts: i32 = if use_tc { c.num_experts } else { 1 },
            d_tc_n_active: i32 = 1,
            d_tc_sorted_pair: i32 = if use_tc { max_chunk * c.top_k } else { 1 },
            d_tc_pair_y: f32 = if use_tc { max_chunk * c.top_k * d } else { 1 },
            d_tc_sorted_wt: f32 = if use_tc { max_chunk * c.top_k } else { 1 },
            d_tc_moe_h_f16: u16 = if use_tc { max_chunk * c.top_k * inter } else { 1 },
            d_tc_eff_ptrs: u64 = if use_tc { c.num_experts } else { 1 },
            d_tc_cold_ids: i32 = if use_tc { c.num_experts } else { 1 },
            d_tc_cold_cnt: i32 = 1,
            d_tc_cold_scratch: u8 = (max_cold_slots * self.moe_unpack_stride).max(1),
            d_emb_params_buf: Qwen4StepParams = n_emb_cap,
            d_vis_chunk_f32: f32 = if vision_override.is_some() { max_chunk * d } else { 1 },
            d_qsa_mrope_params: Qwen4StepParams = if vision_override.is_some() { (max_chunk + 2) / 3 } else { 1 },
        }
        self.lend_game_pages(0)?;
        self.reconcile_residency()?;
        d_router_done.zero_async(&self.stream)?;
        // Scratch belongs to the runner. It grows only with live tensor shapes.
        let d_prev_res_hc = PrefillWorkspace::buffer(&mut workspace.d_prev_res_hc, hc_dim)?;
        let mut mtp_has_prev_res = false;
        let mut mtp_chain_ok = false;
        if mtp_enabled_here {
            if self.seq_pos == 0 {
                self.mtp_pos = 0;
                self.mtp_history_valid = true;
                mtp_chain_ok = true;
            } else if self.mtp_history_valid && self.mtp_pos + 1 == self.seq_pos && self.last_m > 0 {
                check_rt(
                    unsafe {
                        crate::cuda_ffi::qwen4_copy_f32(
                            self.d_res_hc.as_ptr().add((self.last_m - 1) * hc_dim),
                            d_prev_res_hc.as_ptr() as *mut f32,
                            hc_dim as i32,
                            self.stream.raw(),
                        )
                    },
                    "prefill seed d_prev_res_hc",
                )?;
                mtp_has_prev_res = true;
                mtp_chain_ok = true;
            } else {
                self.mtp_history_valid = false;
            }
        }
        if use_tc { self.prepare_prefill_weights()?; }
        let tc_ws = Qwen4TcWorkspace {
            cublas_handle: self.cublas.raw(),
            w_f16_scratch: d_tc_w_f16.as_mut_ptr(),
            w_f16_elems: QWEN4_TC_W_F16_ELEMS,
            x_f16_scratch: d_tc_x_f16.as_mut_ptr(),
            x_f16_elems: if use_tc { max_chunk * max_k } else { 0 },
            hc_up_tmp: d_tc_hc_up.as_mut_ptr(),
            gdn_o_raw: d_tc_gdn_oraw.as_mut_ptr(),
            qsa_ik_raw: qsa_raw,
            qsa_scores,
            qsa_ids,
            moe_grp_counts: d_tc_grp_counts.as_mut_ptr(),
            moe_grp_offsets: d_tc_grp_offsets.as_mut_ptr(),
            moe_active_eids: d_tc_act_eids.as_mut_ptr(),
            moe_active_offs: d_tc_act_offs.as_mut_ptr(),
            moe_active_cnts: d_tc_act_cnts.as_mut_ptr(),
            moe_n_active: d_tc_n_active.as_mut_ptr(),
            moe_sorted_pair: d_tc_sorted_pair.as_mut_ptr(),
            moe_sorted_wt: d_tc_sorted_wt.as_mut_ptr(),
            moe_h_f16: d_tc_moe_h_f16.as_mut_ptr(),
            moe_eff_ptrs: d_tc_eff_ptrs.as_mut_ptr() as *mut *const u8,
            moe_cold_scratch: if max_cold_slots > 0 { d_tc_cold_scratch.as_mut_ptr() } else { std::ptr::null_mut() },
            moe_cold_stride: self.moe_unpack_stride,
            max_cold_slots: max_cold_slots as i32,
            moe_cold_ids: d_tc_cold_ids.as_mut_ptr(),
            slab_bytes: std::ptr::null(),
            staging: self.d_moe_staging.as_ptr().cast_mut(),
            staging_stride: self.moe_staging_stride,
            moe_cold_counter: d_tc_cold_cnt.as_mut_ptr(),
            max_m: max_chunk as i32,
            num_experts: c.num_experts as i32,
            top_k: c.top_k as i32,
            active_bound: c.num_experts as i32,
            moe_pair_y: d_tc_pair_y.as_mut_ptr(),
            matrices: self.prefill_weights.matrices.as_ptr(),
            matrix_count: self.prefill_weights.matrices.len(),
        };
        if workspace.embedding_upload.as_ref().is_none_or(|(n, _)| *n < n_emb_cap) {
            workspace.embedding_upload = Some((n_emb_cap, UploadSlot::new(n_emb_cap)?));
        }
        let (_, emb_upload) = workspace.embedding_upload.as_mut().unwrap();
        let mws = Qwen4MoeWorkspace {
            h_act: d_moe_h_act.as_ptr() as *mut f32,
            y_tmp: d_moe_y_tmp.as_ptr() as *mut f32,
            sh_gate: d_sh_gate.as_ptr() as *mut f32,
            sh_up: d_sh_up.as_ptr() as *mut f32,
            sh_scale: d_sh_scale.as_ptr() as *mut f32,
            router_logits: d_router_logits.as_ptr() as *mut f32,
            staging_base: self.d_moe_staging.as_ptr() as *mut u8,
            staging_stride: self.moe_staging_stride,
            host_base,
            host_end,
            all_slab_sizes: self.d_slab_sizes.as_ptr(),
            effective_ptrs: self.d_effective_ptrs.as_ptr() as *mut *const u8,
            num_experts: c.num_experts as i32,
            x_q8: d_pf_x_q8.as_ptr() as *mut std::ffi::c_void,
            h_q8: d_pf_h_q8.as_ptr() as *mut std::ffi::c_void,
            unpack_scratch: self.d_moe_unpack_scratch.as_ptr() as *mut u8,
            unpack_stride: self.moe_unpack_stride,
        };

        let tc_alloc_ms = t_pf_start.elapsed().as_secs_f64() * 1000.0;
        let mut pos = 0usize;
        while pos < tokens.len() {
            if cancel() { return Ok(Vec::new()); }
            let chunk = &tokens[pos..tokens.len().min(pos + max_chunk)];
            let m = chunk.len();
            let m_i32 = m as i32;
            let chunk_tc = use_tc && m >= 8;
            let is_last_chunk = pos + m == tokens.len();

            // Submit on the independent copy stream. Layer zero has no PLE
            // dependency and can execute while these rows are in flight.
            let pending_ple = if self.ple_weights.is_some() && self.ple_ring.as_ref().is_some_and(PleStagingRing::has_source) {
                self.prepare_ple_rows(chunk)?;
                Some(self.ple_ring.as_mut().unwrap().submit_gather_async(&self.ple_row_ids, c.ple_head_dim)?)
            } else {
                if self.ple_weights.is_some() { d_ple_emb.zero_async(&self.stream)?; }
                None
            };

            // Each step record holds four IDs. One launch consumes the whole chunk.
            let mut base_sp = Qwen4StepParams::default();
            base_sp.seq_pos = self.seq_pos as i32;
            base_sp.m_tokens = m_i32;
            base_sp.task_mask_idx = task_idx;
            base_sp.steer_enabled = if steer_enabled { 1 } else { 0 };
            base_sp.cvec_scales = *cvec_scales;
            base_sp.lora_active_count = self.lora_ranks.len() as i32;
            for (i, &r) in self.lora_ranks.iter().take(4).enumerate() {
                base_sp.lora_rank[i] = r;
                base_sp.lora_scale[i] = lora_scales[i];
            }
            self.populate_arch7_step_params(&mut base_sp);

            let n_emb_groups = (m + 3) / 4;
            let h_emb_params_vec = emb_upload.writable()?;
            for g in 0..n_emb_groups {
                let eoff = g * 4;
                let take = (m - eoff).min(4);
                let mut sp = base_sp;
                sp.m_tokens = take as i32;
                if vision_override.is_some() {
                    sp.use_vision_embed = ((1u32 << take) - 1) as i32;
                }
                for i in 0..take {
                    sp.token_ids[i] = chunk[eoff + i] as i32;
                }
                h_emb_params_vec[g] = sp;
            }
            emb_upload.submit(n_emb_groups, &d_emb_params_buf, &self.stream)?;
            let vision_ptr: *const f32 = if let Some((span, _, _, _)) = vision_override {
                let offset = pos * d;
                let elements = m * d;
                match &span.rows {
                    crate::vision::VisionRows::Device(dev) => unsafe { dev.as_ptr().add(offset) },
                    crate::vision::VisionRows::Host(host) => {
                        check_rt(unsafe {
                            crate::cuda_ffi::cudaMemcpyAsync(
                                d_vis_chunk_f32.as_mut_ptr().cast(),
                                host.as_ptr().add(offset).cast(),
                                elements * std::mem::size_of::<f32>(),
                                crate::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                                self.stream.raw(),
                            )
                        }, "prefill vision host H2D")?;
                        d_vis_chunk_f32.as_ptr()
                    }
                }
            } else {
                std::ptr::null()
            };
            if let Some((_, pt, ph, pw)) = vision_override {
                let n_qsa_groups = (m + 2) / 3;
                let mut qsa_sps = Vec::with_capacity(n_qsa_groups);
                for g in 0..n_qsa_groups {
                    let sub = g * 3;
                    let sub_m = (m - sub).min(3);
                    let mut sp = base_sp;
                    sp.seq_pos = (self.seq_pos + sub) as i32;
                    sp.m_tokens = sub_m as i32;
                    for j in 0..sub_m {
                        sp.pos_t[j] = pt[pos + sub + j];
                        sp.pos_h[j] = ph[pos + sub + j];
                        sp.pos_w[j] = pw[pos + sub + j];
                    }
                    qsa_sps.push(sp);
                }
                check_rt(unsafe {
                    crate::cuda_ffi::cudaMemcpyAsync(
                        d_qsa_mrope_params.as_mut_ptr().cast(),
                        qsa_sps.as_ptr().cast(),
                        qsa_sps.len() * std::mem::size_of::<Qwen4StepParams>(),
                        crate::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream.raw(),
                    )
                }, "prefill vision qsa mrope params H2D")?;
                // Keep qsa_sps alive until H2D completes before moving on.
                self.stream.sync()?;
            }
            check_rt(unsafe {
                qwen4_embed_broadcast_hc_step_f32(
                    self.embed_table.device_ptr(), d_emb_params_buf.as_ptr(),
                    vision_ptr, d_res_hc.as_ptr() as *mut f32,
                    m_i32, hc as i32, d as i32, c.vocab_size as i32, self.stream.raw(),
                )
            }, "prefill embed")?;
            // Write chunk-level StepParams without any sync stall
            self.upload_step(base_sp)?;

            let angular_v2_active = self.arch7.cvec_v2.as_ref().is_some_and(|cv| {
                cv.steering_mode == crate::arch7_seka::STEERING_MODE_ANGULAR_GCAD
            });
            if !angular_v2_active {
                if let Some(cv) = &self.d_cvec_f16 {
                    check_rt(
                        unsafe {
                            qwen4_fuse_steer_step_f16(
                                cv.as_ptr(),
                                self.d_step_params.as_ptr(),
                                self.d_cvec_deltas.as_ptr() as *mut f32,
                                cvec_layers,
                                d as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill fuse_steer",
                    )?;
                }
            }

            // 2. Run all 40 trunk layers batched across `m` tokens!
            for (l, blk) in self.blocks.iter().enumerate() {
                let t0_ple = if prof_pf { let _ = self.stream.sync(); Some(std::time::Instant::now()) } else { None };
                if l == c.ple_layer_idx {
                    if let Some((src, slot)) = pending_ple {
                        let ring = self.ple_ring.as_ref().unwrap();
                        ring.wait_on_stream(&self.stream, slot)?;
                        check_rt(unsafe {
                            qwen4_ple_dequant_staged_q8_0_f32(
                                src, d_ple_emb.as_mut_ptr(), m_i32,
                                c.ple_n_heads as i32, c.ple_head_dim as i32, self.stream.raw(),
                            )
                        }, "prefill ple_dequant")?;
                        ring.record_consumed(&self.stream, slot)?;
                    }
                    if let (Some(pw), Some(ph)) = (&self.ple_weights, &self.ple_conv_hist) {
                        let (wk_p, wk_q6) = pw.w_key.raw_ptr_and_q6();
                        let (wv_p, wv_q6) = pw.w_value.raw_ptr_and_q6();
                        check_rt(
                            unsafe {
                                qwen4_ple_layer1_q6k_ws(
                                    d_res_hc.as_ptr(),
                                    d_ple_emb.as_ptr(),
                                    wk_p, wk_q6,
                                    wv_p, wv_q6,
                                    pw.norm_key.as_ptr(),
                                    pw.norm_query.as_ptr(),
                                    pw.norm_conv.as_ptr(),
                                    pw.conv1d_w.as_ptr(),
                                    ph.as_ptr() as *mut f32,
                                    d_ple_tmp.as_ptr() as *mut f32,
                                    std::ptr::null_mut(),
                                    d_ws_ple_gated.as_ptr() as *mut f32,
                                    d_ws_ple_normed.as_ptr() as *mut f32,
                                    d_mixed.as_ptr() as *mut f32,
                                    m_i32,
                                    hc as i32,
                                    d as i32,
                                    (c.ple_head_dim * c.ple_n_heads) as i32,
                                    c.ple_dilation as i32,
                                    c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "prefill ple",
                        )?;
                        check_rt(
                            unsafe {
                                crate::cuda_ffi::qwen4_copy_f32(
                                    d_ple_tmp.as_ptr(),
                                    d_res_hc.as_ptr() as *mut f32,
                                    m_i32 * hc_dim as i32,
                                    self.stream.raw(),
                                )
                            },
                            "prefill ple_copy",
                        )?;
                    }
                }

                if let Some(t) = t0_ple { let _ = self.stream.sync(); pf_ple_ms += t.elapsed().as_secs_f64() * 1000.0; }
                let t0_hc = if prof_pf { Some(std::time::Instant::now()) } else { None };
                let (awd_p, awd_q6) = blk.attn_hc.w_down.raw_ptr_and_q6();
                let (awu_p, awu_q6) = blk.attn_hc.w_up.raw_ptr_and_q6();
                if chunk_tc && (awd_q6 != 0 || awu_q6 != 0) {
                    check_rt(
                        unsafe {
                            qwen4_tc_hc_combine_and_pre_mix(
                                tc_ws,
                                d_res_hc.as_ptr() as *mut f32,
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                self.d_step_params.as_ptr().cast(),
                                blk.attn_hc.hc_norm.as_ptr(),
                                awd_p, awd_q6,
                                awu_p, awu_q6,
                                blk.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                d_mixed.as_ptr() as *mut f32,
                                d_inject.as_ptr() as *mut f32,
                                d_ws_hc_xn.as_ptr() as *mut f32,
                                d_ws_hc_lo.as_ptr() as *mut f32,
                                m_i32, hc as i32, d as i32, lr as i32, c.eps,
                                self.stream.raw(),
                            )
                        },
                        "prefill attn_hc_tc",
                    )?;
                } else {
                    check_rt(
                        unsafe {
                            qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                                d_res_hc.as_ptr() as *mut f32,
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                self.d_step_params.as_ptr().cast(),
                                blk.attn_hc.hc_norm.as_ptr(),
                                awd_p, awd_q6,
                                awu_p, awu_q6,
                                blk.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                d_mixed.as_ptr() as *mut f32,
                                d_inject.as_ptr() as *mut f32,
                                d_ws_hc_xn.as_ptr() as *mut f32,
                                d_pf_xn_q8.as_ptr() as *mut std::ffi::c_void,
                                d_ws_hc_lo.as_ptr() as *mut f32,
                                std::ptr::null_mut(),
                                m_i32, hc as i32, d as i32, lr as i32, c.eps,
                                self.stream.raw(),
                            )
                        },
                        "prefill attn_hc_pre",
                    )?;
                }

                if let Some(t) = t0_hc { let _ = self.stream.sync(); pf_hc_ms += t.elapsed().as_secs_f64() * 1000.0; }
                let t0_att = if prof_pf { Some(std::time::Instant::now()) } else { None };
                let is_qsa_l = matches!(&blk.attn, GpuAttnLayer::Qsa(_));
                match &blk.attn {
                    GpuAttnLayer::Gdn(g) => {
                        let si = self.gdn_layer_to_state_idx[l].unwrap();
                        self.enqueue_gdn_deltas_pre(si)?;
                        let no_lora = self.projection(&g.w_qkv).count == 0
                            && self.projection(&g.w_z).count == 0
                            && self.projection(&g.w_a).count == 0
                            && self.projection(&g.w_b).count == 0
                            && self.projection(&g.w_out).count == 0;
                        let used_tc_oraw = chunk_tc && no_lora && c.gdn_d == 128 && !tc_ws.gdn_o_raw.is_null();
                        if chunk_tc && no_lora {
                            let (qkv_p, qkv_q6) = g.w_qkv.matrix.raw_ptr_and_q6();
                            let (z_p, z_q6) = g.w_z.matrix.raw_ptr_and_q6();
                            let (a_p, a_q6) = g.w_a.matrix.raw_ptr_and_q6();
                            let (b_p, b_q6) = g.w_b.matrix.raw_ptr_and_q6();
                            let (o_p, o_q6) = g.w_out.matrix.raw_ptr_and_q6();
                            check_rt(
                                unsafe {
                                    qwen4_tc_gdn_prefill(
                                        tc_ws,
                                        d_mixed.as_ptr(),
                                        qkv_p, qkv_q6,
                                        z_p, z_q6,
                                        a_p, a_q6,
                                        b_p, b_q6,
                                        o_p, o_q6,
                                        g.conv1d_w.as_ptr(),
                                        g.a_log.as_ptr(),
                                        g.dt_bias.as_ptr(),
                                        g.norm_w.as_ptr(),
                                        self.gdn_states[si].as_ptr() as *mut f32,
                                        self.gdn_convs[si].as_ptr() as *mut f32,
                                        d_ws_gdn_qkv.as_ptr() as *mut f32,
                                        d_ws_gdn_conv.as_ptr() as *mut f32,
                                        d_ws_gdn_z.as_ptr() as *mut f32,
                                        d_ws_gdn_a.as_ptr() as *mut f32,
                                        d_ws_gdn_b.as_ptr() as *mut f32,
                                        d_ws_gdn_gated.as_ptr() as *mut f32,
                                        d_block_out.as_ptr() as *mut f32,
                                        m_i32, d as i32, c.gdn_nk as i32, c.gdn_nv as i32, c.gdn_d as i32, c.eps,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill gdn_tc",
                            )?;
                        } else {
                            self.prefill_project(&g.w_qkv, &d_mixed, &d_ws_gdn_qkv, m_i32, lora_scales)?;
                            self.prefill_project(&g.w_z, &d_mixed, &d_ws_gdn_z, m_i32, lora_scales)?;
                            self.prefill_project(&g.w_a, &d_mixed, &d_ws_gdn_a, m_i32, lora_scales)?;
                            self.prefill_project(&g.w_b, &d_mixed, &d_ws_gdn_b, m_i32, lora_scales)?;
                            check_rt(
                                unsafe {
                                    qwen4_deltanet_step_f32state_ws(
                                        d_mixed.as_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        g.conv1d_w.as_ptr(),
                                        g.a_log.as_ptr(),
                                        g.dt_bias.as_ptr(),
                                        g.norm_w.as_ptr(),
                                        self.gdn_states[si].as_ptr() as *mut f32,
                                        self.gdn_convs[si].as_ptr() as *mut f32,
                                        d_block_out.as_ptr() as *mut f32,
                                        d_ws_gdn_qkv.as_ptr() as *mut f32,
                                        d_ws_gdn_conv.as_ptr() as *mut f32,
                                        d_ws_gdn_z.as_ptr() as *mut f32,
                                        d_ws_gdn_a.as_ptr() as *mut f32,
                                        d_ws_gdn_b.as_ptr() as *mut f32,
                                        d_ws_gdn_gated.as_ptr() as *mut f32,
                                        m_i32, d as i32, c.gdn_nk as i32, c.gdn_nv as i32, c.gdn_d as i32, c.eps,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill gdn",
                            )?;
                            self.prefill_project(&g.w_out, &d_ws_gdn_gated, &d_block_out, m_i32, lora_scales)?;
                        }
                        let o_raw_ptr = if used_tc_oraw {
                            tc_ws.gdn_o_raw as *const f32
                        } else {
                            d_ws_gdn_gated.as_ptr()
                        };
                        self.enqueue_gdn_deltas_post(
                            l,
                            si,
                            g,
                            GdnDriftBuffers {
                                conv_out: d_ws_gdn_conv.as_ptr(),
                                o_raw: o_raw_ptr,
                                a: d_ws_gdn_a.as_ptr(),
                                b: d_ws_gdn_b.as_ptr(),
                                m: m_i32,
                            },
                        )?;
                    }
                    GpuAttnLayer::Qsa(q) => {
                        let ki = self.qsa_layer_to_kv_idx[l].unwrap();
                        let kv = &self.qsa_kv_states[ki];
                        self.enqueue_qsa_deltas_pool(
                            l,
                            ki,
                            QsaPoolOpts {
                                sp_ptr: std::ptr::null(),
                                seq_pos_base: self.seq_pos as i32,
                                m: m_i32,
                                use_m2_snap: false,
                            },
                        )?;
                        let arch7_opts = self.arch7.build_qsa_opts(
                            crate::arch7_seka::QsaOptsContext {
                                layer_idx: l,
                                kv_idx: ki,
                                compress_ratio: c.qsa_compress_ratio,
                                mode: crate::arch7_seka::QsaPassMode::Prefill,
                                isolated: self.isolated,
                            },
                        );
                        let arch7_ptr = arch7_opts
                            .as_ref()
                            .map_or(std::ptr::null(), |o| o as *const _);
                        let no_lora = self.projection(&q.w_q).count == 0
                            && self.projection(&q.w_k).count == 0
                            && self.projection(&q.w_v).count == 0
                            && self.projection(&q.w_o).count == 0;
                        if vision_override.is_some() {
                            // 3D M-RoPE per-token coordinates for vision chunks while keeping
                            // all 40 HC + PLE + 30 GDN + 40 Router/MoE layers Tensor-Core batched!
                            let n_qsa_groups = (m + 2) / 3;
                            for g in 0..n_qsa_groups {
                                let sub = g * 3;
                                let sub_m = (m - sub).min(3) as i32;
                                check_rt(
                                    unsafe {
                                        qwen4_qsa_step_kv_f16_fast_arch7(
                                            d_mixed.as_ptr().add(sub * d),
                                            std::ptr::null(),
                                            d_qsa_mrope_params.as_ptr().add(g),
                                            self.prefill_projection(&q.w_q, lora_scales),
                                            self.prefill_projection(&q.w_k, lora_scales),
                                            self.prefill_projection(&q.w_v, lora_scales),
                                            self.prefill_projection(&q.w_o, lora_scales),
                                            q.q_norm.as_ptr(),
                                            q.k_norm.as_ptr(),
                                            q.idx_qk_proj.as_ptr(),
                                            q.idx_q_norm.as_ptr(),
                                            q.idx_k_norm.as_ptr(),
                                            self.row_table(),
                                            ki as i32,
                                            kv.raw_idx_k_tail.as_ptr() as *mut f32,
                                            kv.pooled_k.as_ptr() as *mut u16,
                                            d_block_out.as_mut_ptr().add(sub * d),
                                            self.d_ws_qsa.as_ptr() as *mut f32,
                                            self.d_qsa_split_ws.as_ptr() as *mut f32,
                                            self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                                            sub_m,
                                            c.max_seq_len as i32,
                                            d as i32,
                                            c.qsa_heads as i32,
                                            c.qsa_kv_heads as i32,
                                            c.qsa_head_dim as i32,
                                            c.qsa_idx_heads as i32,
                                            c.qsa_idx_dim as i32,
                                            c.qsa_compress_ratio as i32,
                                            c.qsa_budget as i32,
                                            c.rotary_dim as i32,
                                            c.rope_theta,
                                            c.mrope_sec_h as i32,
                                            c.mrope_sec_w as i32,
                                            c.eps,
                                            arch7_ptr,
                                            self.stream.raw(),
                                        )
                                    },
                                    "prefill vision qsa_mrope",
                                )?;
                            }
                        } else if chunk_tc && no_lora {
                            let (wq_p, wq_q6) = q.w_q.matrix.raw_ptr_and_q6();
                            let (wk_p, wk_q6) = q.w_k.matrix.raw_ptr_and_q6();
                            let (wv_p, wv_q6) = q.w_v.matrix.raw_ptr_and_q6();
                            let (wo_p, wo_q6) = q.w_o.matrix.raw_ptr_and_q6();
                            check_rt(
                                unsafe {
                                    qwen4_tc_qsa_prefill_fa2_arch7(
                                        tc_ws,
                                        d_mixed.as_ptr(),
                                        self.seq_pos as i32,
                                        self.rope_pos as i32,
                                        wq_p, wq_q6,
                                        wk_p, wk_q6,
                                        wv_p, wv_q6,
                                        wo_p, wo_q6,
                                        q.q_norm.as_ptr(),
                                        q.k_norm.as_ptr(),
                                        q.idx_qk_proj.as_ptr(),
                                        q.idx_q_norm.as_ptr(),
                                        q.idx_k_norm.as_ptr(),
                                        self.row_table(),
                                        ki as i32,
                                        kv.raw_idx_k_tail.as_ptr() as *mut f32,
                                        kv.pooled_k.as_ptr() as *mut u16,
                                        d_block_out.as_ptr() as *mut f32,
                                        d_ws_qsa.as_ptr() as *mut f32,
                                        m_i32,
                                        c.max_seq_len as i32,
                                        d as i32,
                                        c.qsa_heads as i32,
                                        c.qsa_kv_heads as i32,
                                        c.qsa_head_dim as i32,
                                        c.qsa_idx_heads as i32,
                                        c.qsa_idx_dim as i32,
                                        c.qsa_compress_ratio as i32,
                                        c.qsa_budget as i32,
                                        c.rotary_dim as i32,
                                        c.rope_theta,
                                        c.mrope_sec_h as i32,
                                        c.mrope_sec_w as i32,
                                        c.eps,
                                        arch7_ptr,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill qsa_fa2_tc",
                            )?;
                        } else {
                            check_rt(
                                unsafe {
                                    qwen4_qsa_prefill_kv_f16_fast_arch7(
                                        d_mixed.as_ptr(),
                                        self.d_step_params.as_ptr(),
                                        self.seq_pos as i32,
                                        self.rope_pos as i32,
                                        self.prefill_projection(&q.w_q, lora_scales),
                                        self.prefill_projection(&q.w_k, lora_scales),
                                        self.prefill_projection(&q.w_v, lora_scales),
                                        self.prefill_projection(&q.w_o, lora_scales),
                                        q.q_norm.as_ptr(),
                                        q.k_norm.as_ptr(),
                                        q.idx_qk_proj.as_ptr(),
                                        q.idx_q_norm.as_ptr(),
                                        q.idx_k_norm.as_ptr(),
                                        self.row_table(),
                                        ki as i32,
                                        kv.raw_idx_k_tail.as_ptr() as *mut f32,
                                        kv.pooled_k.as_ptr() as *mut u16,
                                        d_block_out.as_ptr() as *mut f32,
                                        d_ws_qsa.as_ptr() as *mut f32,
                                        m_i32,
                                        c.max_seq_len as i32,
                                        d as i32,
                                        c.qsa_heads as i32,
                                        c.qsa_kv_heads as i32,
                                        c.qsa_head_dim as i32,
                                        c.qsa_idx_heads as i32,
                                        c.qsa_idx_dim as i32,
                                        c.qsa_compress_ratio as i32,
                                        c.qsa_budget as i32,
                                        c.rotary_dim as i32,
                                        c.rope_theta,
                                        c.mrope_sec_h as i32,
                                        c.mrope_sec_w as i32,
                                        c.eps,
                                        arch7_ptr,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill qsa",
                            )?;
                        }
                    }
                }

                if let Some(t) = t0_att { let _ = self.stream.sync(); let ms = t.elapsed().as_secs_f64() * 1000.0; if is_qsa_l { pf_qsa_ms += ms; } else { pf_gdn_ms += ms; } }
                let t0_mhc = if prof_pf { Some(std::time::Instant::now()) } else { None };
                // Fuse attn hc_combine directly into mlp_hc_pre!
                let (mwd_p, mwd_q6) = blk.mlp_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = blk.mlp_hc.w_up.raw_ptr_and_q6();
                if chunk_tc && (mwd_q6 != 0 || mwu_q6 != 0) {
                    check_rt(
                        unsafe {
                            qwen4_tc_hc_combine_and_pre_mix(
                                tc_ws,
                                d_res_hc.as_ptr() as *mut f32,
                                d_block_out.as_ptr(),
                                d_inject.as_ptr(),
                                std::ptr::null(),
                                self.d_step_params.as_ptr().cast(),
                                blk.mlp_hc.hc_norm.as_ptr(),
                                mwd_p, mwd_q6,
                                mwu_p, mwu_q6,
                                blk.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                d_mixed.as_ptr() as *mut f32,
                                d_inject.as_ptr() as *mut f32,
                                d_ws_hc_xn.as_ptr() as *mut f32,
                                d_ws_hc_lo.as_ptr() as *mut f32,
                                m_i32, hc as i32, d as i32, lr as i32, c.eps,
                                self.stream.raw(),
                            )
                        },
                        "prefill mlp_hc_tc",
                    )?;
                } else {
                    check_rt(
                        unsafe {
                            qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                                d_res_hc.as_ptr() as *mut f32,
                                d_block_out.as_ptr(),
                                d_inject.as_ptr(),
                                std::ptr::null(),
                                self.d_step_params.as_ptr().cast(),
                                blk.mlp_hc.hc_norm.as_ptr(),
                                mwd_p, mwd_q6,
                                mwu_p, mwu_q6,
                                blk.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                d_mixed.as_ptr() as *mut f32,
                                d_inject.as_ptr() as *mut f32,
                                d_ws_hc_xn.as_ptr() as *mut f32,
                                d_pf_xn_q8.as_ptr() as *mut std::ffi::c_void,
                                d_ws_hc_lo.as_ptr() as *mut f32,
                                std::ptr::null_mut(),
                                m_i32, hc as i32, d as i32, lr as i32, c.eps,
                                self.stream.raw(),
                            )
                        },
                        "prefill mlp_hc_pre",
                    )?;
                }

                if let Some(t) = t0_mhc { let _ = self.stream.sync(); pf_hc_ms += t.elapsed().as_secs_f64() * 1000.0; }
                let t0_rtr = if prof_pf { Some(std::time::Instant::now()) } else { None };
                let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                if chunk_tc {
                    check_rt(
                        unsafe {
                            qwen4_tc_router_top8(
                                tc_ws,
                                d_mixed.as_ptr(),
                                blk.moe.gate_w.as_ptr(),
                                self.d_task_masks.as_ptr(),
                                bias_ptr,
                                self.d_step_params.as_ptr().cast(),
                                d_router_logits.as_ptr() as *mut f32,
                                l as i32,
                                self.task_mask_layers() as i32,
                                d_router_ids.as_ptr() as *mut i32,
                                d_router_w.as_ptr() as *mut f32,
                                m_i32, d as i32, c.num_experts as i32, c.top_k as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill router_tc",
                    )?;
                } else {
                    check_rt(
                        unsafe {
                            qwen4_router_step_top8_ws(
                                d_mixed.as_ptr(),
                                blk.moe.gate_w.as_ptr(),
                                self.d_task_masks.as_ptr(),
                                bias_ptr,
                                self.d_step_params.as_ptr(),
                                d_router_logits.as_ptr() as *mut f32,
                                d_router_done.as_ptr() as *mut i32,
                                l as i32,
                                self.task_mask_layers() as i32,
                                d_router_ids.as_ptr() as *mut i32,
                                d_router_w.as_ptr() as *mut f32,
                                m_i32, d as i32, c.num_experts as i32, c.top_k as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill router",
                    )?;
                }

                if let Some(t) = t0_rtr { let _ = self.stream.sync(); pf_rtr_ms += t.elapsed().as_secs_f64() * 1000.0; }
                if let Some(ref mut stats) = self.router_stats {
                    record_router_stats_into(
                        stats,
                        &self.stream,
                        GpuRouterRead {
                            layer: l,
                            m_tokens: m,
                            num_experts: c.num_experts,
                            top_k: c.top_k,
                            phase: crate::w4m::RouterStatsPhase::Prefill,
                            logits_ptr: d_router_logits.as_ptr(),
                            ids_ptr: d_router_ids.as_ptr(),
                        },
                    )?;
                }
                let t0_moe = if prof_pf { Some(std::time::Instant::now()) } else { None };
                let sh_lora = self.shared_expert_lora_projections(&blk.moe).map(|_| (
                    self.prefill_projection(&blk.moe.sh_gate_w, lora_scales),
                    self.prefill_projection(&blk.moe.sh_up_w, lora_scales),
                    self.prefill_projection(&blk.moe.sh_down_w, lora_scales),
                ));
                let (sg_p, sg_q6, su_p, su_q6, sd_p, sd_q6, sh_inp_p) = if sh_lora.is_some() {
                    (std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null())
                } else {
                    let (gp, gq) = blk.moe.sh_gate_w.matrix.raw_ptr_and_q6();
                    let (up, uq) = blk.moe.sh_up_w.matrix.raw_ptr_and_q6();
                    let (dp, dq) = blk.moe.sh_down_w.matrix.raw_ptr_and_q6();
                    (gp, gq, up, uq, dp, dq, blk.moe.sh_gate_inp.as_ptr())
                };
                if tc_moe_ok && m >= 8 && (sh_lora.is_some() || (sg_q6 != 0 && su_q6 != 0 && sd_q6 != 0)) {
                    check_rt(
                        unsafe {
                            qwen4_tc_grouped_moe_fixed(
                                Qwen4TcWorkspace {
                                    active_bound: self.mirror_offsets[l].iter().flatten().count() as i32,
                                    slab_bytes: self.d_slab_sizes.as_ptr().add(l * c.num_experts),
                                    ..tc_ws
                                },
                                d_mixed.as_ptr(),
                                d_router_ids.as_ptr(),
                                d_router_w.as_ptr(),
                                blk.moe.slab_ptrs.as_ptr() as *const *const u8,
                                self.codebooks_lut.as_ptr(),
                                sg_p, sg_q6,
                                su_p, su_q6,
                                sd_p, sd_q6,
                                sh_inp_p,
                                d_sh_gate.as_ptr() as *mut f32,
                                d_sh_up.as_ptr() as *mut f32,
                                d_sh_scale.as_ptr() as *mut f32,
                                d_block_out.as_ptr() as *mut f32,
                                m_i32, d as i32, inter as i32, c.top_k as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill moe_grouped_tc",
                    )?;
                } else {
                    check_rt(
                        unsafe {
                            qwen4_any_codec_moe_fused_ws(
                                d_mixed.as_ptr(),
                                d_router_ids.as_ptr(),
                                d_router_w.as_ptr(),
                                blk.moe.slab_ptrs.as_ptr() as *const *const u8,
                                self.codebooks_lut.as_ptr(),
                                sg_p, sg_q6,
                                su_p, su_q6,
                                sd_p, sd_q6,
                                sh_inp_p,
                                d_block_out.as_ptr() as *mut f32,
                                mws,
                                l as i32, m_i32, d as i32, inter as i32, c.top_k as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill moe",
                    )?;
                }
                if let Some((sh_g, sh_u, sh_d)) = sh_lora {
                    check_rt(
                        unsafe {
                            qwen4_shared_expert_proj_add_ws(
                                d_mixed.as_ptr(),
                                sh_g, sh_u, sh_d,
                                blk.moe.sh_gate_inp.as_ptr(),
                                d_sh_gate.as_ptr() as *mut f32,
                                d_sh_up.as_ptr() as *mut f32,
                                d_sh_down.as_ptr() as *mut f32,
                                d_sh_scale.as_ptr() as *mut f32,
                                d_block_out.as_ptr() as *mut f32,
                                self.d_step_params.as_ptr(),
                                m_i32, d as i32, inter as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill shared_expert_lora",
                    )?;
                }

                if let Some(t) = t0_moe { let _ = self.stream.sync(); pf_moe_ms += t.elapsed().as_secs_f64() * 1000.0; }
                self.enqueue_cvec_v2_angular_steer(l, d_block_out.as_ptr() as *mut f32, m_i32)?;
                let steer_ptr = self.layer_steer_ptr(l);
                check_rt(
                    unsafe {
                        qwen4_hc_combine_steer_step_f32(
                            d_res_hc.as_ptr() as *mut f32,
                            d_block_out.as_ptr(),
                            d_inject.as_ptr(),
                            steer_ptr,
                            self.d_step_params.as_ptr(),
                            m_i32, hc as i32, d as i32,
                            self.stream.raw(),
                        )
                    },
                    "prefill mlp_hc_combine",
                )?;
            }

            // Step 5 (H08 & H09): Populate blk.40 MTP QSA KV cache incrementally across ALL chunks
            // using real adjacent (hidden_i, token_{i+1}) pairs at the exact KV/RoPE offset!
            // Strictly gated on `!branching && !isolated && !game` so auxiliary branches never
            // mutate main blk.40 pooled_k or mtp_pos!
            let mut mtp_rows_written = 0usize;
            if mtp_enabled_here && mtp_chain_ok {
                if let (Some(hnorm), Some(enorm), Some(eh), Some(mb), Some(mkv)) = (
                    &self.mtp_hnorm,
                    &self.mtp_enorm,
                    &self.mtp_eh_proj,
                    &self.mtp_block,
                    &self.mtp_qsa_kv,
                ) {
                    let (src_res_ptr, m_mtp, tok_start_idx, kv_base, rope_base) = if mtp_has_prev_res {
                        // Pair [d_prev_res_hc, d_res_hc[0..m-1]] with chunk[0..m] -> m rows!
                        check_rt(
                            unsafe {
                                crate::cuda_ffi::qwen4_copy_f32(
                                    d_prev_res_hc.as_ptr(),
                                    d_mtp_res_pair.as_ptr() as *mut f32,
                                    hc_dim as i32,
                                    self.stream.raw(),
                                )
                            },
                            "prefill mtp_pair_prev",
                        )?;
                        if m > 1 {
                            check_rt(
                                unsafe {
                                    crate::cuda_ffi::qwen4_copy_f32(
                                        d_res_hc.as_ptr(),
                                        d_mtp_res_pair.as_ptr().add(hc_dim) as *mut f32,
                                        ((m - 1) * hc_dim) as i32,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill mtp_pair_cur",
                            )?;
                        }
                        (d_mtp_res_pair.as_ptr(), m, 0usize, self.mtp_pos, self.rope_pos)
                    } else if m >= 2 {
                        (d_res_hc.as_ptr(), m - 1, 1usize, self.mtp_pos, self.rope_pos + 1)
                    } else {
                        (std::ptr::null(), 0, 0usize, self.mtp_pos, self.rope_pos)
                    };
                    if m_mtp > 0 {
                        let m_mtp_i32 = m_mtp as i32;
                        let n_mtp_g = (m_mtp + 3) / 4;
                        let h_emb_params_vec = emb_upload.writable()?;
                        for g in 0..n_mtp_g {
                            let eoff = g * 4;
                            let take = (m_mtp - eoff).min(4);
                            let mut sp = base_sp;
                            sp.m_tokens = take as i32;
                            for i in 0..take {
                                sp.token_ids[i] = chunk[tok_start_idx + eoff + i] as i32;
                            }
                            h_emb_params_vec[g] = sp;
                        }
                        emb_upload.submit(n_mtp_g, &d_emb_params_buf, &self.stream)?;
                        check_rt(unsafe {
                            qwen4_embed_lookup_f32(
                                self.embed_table.device_ptr(), d_emb_params_buf.as_ptr(),
                                d_block_out.as_ptr() as *mut f32,
                                m_mtp_i32, d as i32, c.vocab_size as i32, self.stream.raw(),
                            )
                        }, "prefill mtp_embed")?;
                        check_rt(
                            unsafe {
                                qwen4_mtp_eh_proj_f32(
                                    src_res_ptr,
                                    d_block_out.as_ptr(),
                                    hnorm.as_ptr(),
                                    enorm.as_ptr(),
                                    eh.as_ptr(),
                                    d_ple_tmp.as_ptr() as *mut f32,
                                    m_mtp_i32,
                                    hc as i32,
                                    d as i32,
                                    c.eps,
                                    self.stream.raw(),
                                )
                            },
                            "prefill mtp_eh_proj",
                        )?;
                        let (mwd_p, mwd_q6) = mb.attn_hc.w_down.raw_ptr_and_q6();
                        let (mwu_p, mwu_q6) = mb.attn_hc.w_up.raw_ptr_and_q6();
                        if chunk_tc && m_mtp >= 8 {
                            check_rt(
                                unsafe {
                                    qwen4_tc_hc_combine_and_pre_mix(
                                        tc_ws,
                                        d_ple_tmp.as_ptr() as *mut f32,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        self.d_step_params.as_ptr().cast(),
                                        mb.attn_hc.hc_norm.as_ptr(),
                                        mwd_p, mwd_q6,
                                        mwu_p, mwu_q6,
                                        mb.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                        d_mixed.as_ptr() as *mut f32,
                                        d_inject.as_ptr() as *mut f32,
                                        d_ws_hc_xn.as_ptr() as *mut f32,
                                        d_ws_hc_lo.as_ptr() as *mut f32,
                                        m_mtp_i32, hc as i32, d as i32, lr as i32, c.eps,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill mtp_attn_hc_tc",
                            )?;
                        } else {
                            check_rt(
                                unsafe {
                                    qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                                        d_ple_tmp.as_ptr() as *mut f32,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        self.d_step_params.as_ptr().cast(),
                                        mb.attn_hc.hc_norm.as_ptr(),
                                        mwd_p, mwd_q6,
                                        mwu_p, mwu_q6,
                                        mb.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                        d_mixed.as_ptr() as *mut f32,
                                        d_inject.as_ptr() as *mut f32,
                                        d_ws_hc_xn.as_ptr() as *mut f32,
                                        d_pf_xn_q8.as_ptr() as *mut std::ffi::c_void,
                                        d_ws_hc_lo.as_ptr() as *mut f32,
                                        std::ptr::null_mut(),
                                        m_mtp_i32, hc as i32, d as i32, lr as i32, c.eps,
                                        self.stream.raw(),
                                    )
                                },
                                "prefill mtp_attn_hc",
                            )?;
                        }
                        if let GpuAttnLayer::Qsa(q) = &mb.attn {
                            if chunk_tc && m_mtp >= 8 && self.projection(&q.w_q).count == 0
                                && self.projection(&q.w_k).count == 0
                                && self.projection(&q.w_v).count == 0
                                && self.projection(&q.w_o).count == 0
                            {
                                let (wq_p, wq_q6) = q.w_q.matrix.raw_ptr_and_q6();
                                let (wk_p, wk_q6) = q.w_k.matrix.raw_ptr_and_q6();
                                let (wv_p, wv_q6) = q.w_v.matrix.raw_ptr_and_q6();
                                let (wo_p, wo_q6) = q.w_o.matrix.raw_ptr_and_q6();
                                check_rt(
                                    unsafe {
                                        qwen4_tc_qsa_prefill_fa2(
                                            tc_ws,
                                            d_mixed.as_ptr(),
                                            kv_base as i32,
                                            rope_base as i32,
                                            wq_p, wq_q6,
                                            wk_p, wk_q6,
                                            wv_p, wv_q6,
                                            wo_p, wo_q6,
                                            q.q_norm.as_ptr(),
                                            q.k_norm.as_ptr(),
                                            q.idx_qk_proj.as_ptr(),
                                            q.idx_q_norm.as_ptr(),
                                            q.idx_k_norm.as_ptr(),
                                            self.row_table(),
                                            self.qsa_kv_states.len() as i32,
                                            mkv.raw_idx_k_tail.as_ptr() as *mut f32,
                                            mkv.pooled_k.as_ptr() as *mut u16,
                                            d_block_out.as_ptr() as *mut f32,
                                            d_ws_qsa.as_ptr() as *mut f32,
                                            m_mtp_i32,
                                            c.max_seq_len as i32,
                                            d as i32,
                                            c.qsa_heads as i32,
                                            c.qsa_kv_heads as i32,
                                            c.qsa_head_dim as i32,
                                            c.qsa_idx_heads as i32,
                                            c.qsa_idx_dim as i32,
                                            c.qsa_compress_ratio as i32,
                                            c.qsa_budget as i32,
                                            c.rotary_dim as i32,
                                            c.rope_theta,
                                            c.mrope_sec_h as i32,
                                            c.mrope_sec_w as i32,
                                            c.eps,
                                            self.stream.raw(),
                                        )
                                    },
                                    "prefill mtp_qsa_kv_tc",
                                )?;
                            } else {
                                check_rt(
                                    unsafe {
                                        qwen4_qsa_prefill_kv_f16_fast(
                                            d_mixed.as_ptr(),
                                            self.d_step_params.as_ptr(),
                                            kv_base as i32,
                                            rope_base as i32,
                                            self.prefill_projection(&q.w_q, lora_scales),
                                            self.prefill_projection(&q.w_k, lora_scales),
                                            self.prefill_projection(&q.w_v, lora_scales),
                                            self.prefill_projection(&q.w_o, lora_scales),
                                            q.q_norm.as_ptr(),
                                            q.k_norm.as_ptr(),
                                            q.idx_qk_proj.as_ptr(),
                                            q.idx_q_norm.as_ptr(),
                                            q.idx_k_norm.as_ptr(),
                                            self.row_table(),
                                            self.qsa_kv_states.len() as i32,
                                            mkv.raw_idx_k_tail.as_ptr() as *mut f32,
                                            mkv.pooled_k.as_ptr() as *mut u16,
                                            d_block_out.as_ptr() as *mut f32,
                                            d_ws_qsa.as_ptr() as *mut f32,
                                            m_mtp_i32,
                                            c.max_seq_len as i32,
                                            d as i32,
                                            c.qsa_heads as i32,
                                            c.qsa_kv_heads as i32,
                                            c.qsa_head_dim as i32,
                                            c.qsa_idx_heads as i32,
                                            c.qsa_idx_dim as i32,
                                            c.qsa_compress_ratio as i32,
                                            c.qsa_budget as i32,
                                            c.rotary_dim as i32,
                                            c.rope_theta,
                                            c.mrope_sec_h as i32,
                                            c.mrope_sec_w as i32,
                                            c.eps,
                                            self.stream.raw(),
                                        )
                                    },
                                    "prefill mtp_qsa_kv",
                                )?;
                            }
                            mtp_rows_written = m_mtp;
                            if self.router_stats.is_some() {
                                let (mwd_p, mwd_q6) = mb.mlp_hc.w_down.raw_ptr_and_q6();
                                let (mwu_p, mwu_q6) = mb.mlp_hc.w_up.raw_ptr_and_q6();
                                check_rt(
                                    unsafe {
                                        qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                                            d_ple_tmp.as_ptr() as *mut f32,
                                            d_block_out.as_ptr(),
                                            d_inject.as_ptr(),
                                            std::ptr::null(),
                                            self.d_step_params.as_ptr().cast(),
                                            mb.mlp_hc.hc_norm.as_ptr(),
                                            mwd_p, mwd_q6,
                                            mwu_p, mwu_q6,
                                            mb.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                                            d_mixed.as_ptr() as *mut f32,
                                            d_inject.as_ptr() as *mut f32,
                                            d_ws_hc_xn.as_ptr() as *mut f32,
                                            d_pf_xn_q8.as_ptr() as *mut std::ffi::c_void,
                                            d_ws_hc_lo.as_ptr() as *mut f32,
                                            std::ptr::null_mut(),
                                            m_mtp_i32, hc as i32, d as i32, lr as i32, c.eps,
                                            self.stream.raw(),
                                        )
                                    },
                                    "prefill mtp_mlp_hc_stats",
                                )?;
                                let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                                check_rt(
                                    unsafe {
                                        qwen4_router_step_top8_ws(
                                            d_mixed.as_ptr(),
                                            mb.moe.gate_w.as_ptr(),
                                            self.d_task_masks.as_ptr(),
                                            bias_ptr,
                                            self.d_step_params.as_ptr(),
                                            d_router_logits.as_ptr() as *mut f32,
                                            d_router_done.as_ptr() as *mut i32,
                                            c.num_layers as i32,
                                            self.task_mask_layers() as i32,
                                            d_router_ids.as_ptr() as *mut i32,
                                            d_router_w.as_ptr() as *mut f32,
                                            m_mtp_i32, d as i32, c.num_experts as i32, c.top_k as i32,
                                            self.stream.raw(),
                                        )
                                    },
                                    "prefill mtp_router_stats",
                                )?;
                                if let Some(ref mut stats) = self.router_stats {
                                    record_router_stats_into(
                                        stats,
                                        &self.stream,
                                        GpuRouterRead {
                                            layer: c.num_layers,
                                            m_tokens: m_mtp,
                                            num_experts: c.num_experts,
                                            top_k: c.top_k,
                                            phase: crate::w4m::RouterStatsPhase::Prefill,
                                            logits_ptr: d_router_logits.as_ptr(),
                                            ids_ptr: d_router_ids.as_ptr(),
                                        },
                                    )?;
                                }
                            }
                        }
                    }
                    // Save this chunk's final residual so the NEXT chunk pairs boundary row seamlessly.
                    check_rt(
                        unsafe {
                            crate::cuda_ffi::qwen4_copy_f32(
                                d_res_hc.as_ptr().add((m - 1) * hc_dim),
                                d_prev_res_hc.as_ptr() as *mut f32,
                                hc_dim as i32,
                                self.stream.raw(),
                            )
                        },
                        "prefill save d_prev_res_hc",
                    )?;
                    mtp_has_prev_res = true;
                }
            }

            if is_last_chunk && vision_override.is_none() {
                // Copy ONLY the last token's residual into self.d_res_hc[0] for final mixer + lm_head (m=1!) + MTP!
                check_rt(
                    unsafe {
                        crate::cuda_ffi::qwen4_copy_f32(
                            d_res_hc.as_ptr().add((m - 1) * hc_dim),
                            self.d_res_hc.as_ptr() as *mut f32,
                            hc_dim as i32,
                            self.stream.raw(),
                        )
                    },
                    "prefill last_res_copy",
                )?;
                let (fwd_p, fwd_q6) = self.final_mixer.w_down.raw_ptr_and_q6();
                let (fwu_p, fwu_q6) = self.final_mixer.w_up.raw_ptr_and_q6();
                check_rt(
                    unsafe {
                        qwen4_hc_pre_mix_q6k_ws(
                            self.d_res_hc.as_ptr(),
                            self.final_mixer.hc_norm.as_ptr(),
                            fwd_p, fwd_q6,
                            fwu_p, fwu_q6,
                            std::ptr::null(),
                            self.d_mixed.as_ptr() as *mut f32,
                            std::ptr::null_mut(),
                            self.d_ws_hc_xn.as_ptr() as *mut f32,
                            self.d_ws_hc_lo.as_ptr() as *mut f32,
                            1, hc as i32, d as i32, lr as i32, c.eps,
                            self.stream.raw(),
                        )
                    },
                    "prefill final_hc_mixer",
                )?;
                let t0_lm = if prof_pf { let _ = self.stream.sync(); Some(std::time::Instant::now()) } else { None };
                self.prefill_project(&self.lm_head, &self.d_mixed, &self.d_logits, 1, lora_scales)?;
                if let Some(t) = t0_lm { let _ = self.stream.sync(); pf_lm_ms += t.elapsed().as_secs_f64() * 1000.0; }
            }

            self.enqueue_gdn_drift_host_copy(m)?;
            self.stream.sync()?;
            self.publish_last_gdn_drift();
            for &tok in chunk {
                self.last_two_tokens = [self.last_two_tokens[1], tok as i64];
            }
            self.seq_pos += m;
            self.rope_pos += m;
            if mtp_enabled_here {
                if mtp_chain_ok && mtp_rows_written > 0 {
                    self.mtp_pos += mtp_rows_written;
                    self.mtp_history_valid = self.mtp_pos + 1 == self.seq_pos;
                } else {
                    self.mtp_history_valid = false;
                }
            }
            self.last_m = 1;
            if is_last_chunk {
                self.last_logits_valid = vision_override.is_none();
            }
            pos += m;
        }

        if prof_pf {
            eprintln!(
                "[PF PROF m={} tc={use_tc} cold_slots={max_cold_slots}] alloc={tc_alloc_ms:.2} ple={pf_ple_ms:.2} hc={pf_hc_ms:.2} gdn={pf_gdn_ms:.2} qsa={pf_qsa_ms:.2} rtr={pf_rtr_ms:.2} moe={pf_moe_ms:.2} lm={pf_lm_ms:.2} (sum={:.2} ms)",
                tokens.len(),
                tc_alloc_ms + pf_ple_ms + pf_hc_ms + pf_gdn_ms + pf_qsa_ms + pf_rtr_ms + pf_moe_ms + pf_lm_ms,
            );
        }
        if read_logits {
            self.d_logits.read_prefix(c.vocab_size)
        } else {
            Ok(Vec::new())
        }
    }

    pub fn forward_image(&mut self,span:&crate::vision::EncodedVisionSpan,task:&str,steer:bool,cv:&[f32;16],lora:&[f32;4])->Result<()> {
        self.forward_image_interruptible(span, task, steer, cv, lora, &|| false).map(|_| ())
    }

    pub fn forward_image_interruptible(
        &mut self, span: &crate::vision::EncodedVisionSpan, task: &str, steer: bool,
        cv: &[f32; 16], lora: &[f32; 4], cancel: &dyn Fn() -> bool,
    ) -> Result<bool> {
        if cancel() { return Ok(false); }
        let count = span.num_tokens();
        if count == 0 || span.elements() != count * self.cfg.hidden_size || self.seq_pos + count + 2 > self.capacity() {
            bail!("image span width or context mismatch");
        }
        self.ensure_kv_mapped(self.seq_pos + count + 2)?;
        self.forward_in_flight(&[self.image_ids[0]], task, steer, cv, lora, None, false, |_| Ok(()))?;
        if cancel() { return Ok(false); }
        let base = self.rope_pos;
        let (pt, ph, pw) = span.mrope_3d_coords(base as i32);
        let pad_tokens = vec![self.image_ids[1]; count];
        let start_pos = self.seq_pos;
        let mut workspace = std::mem::take(&mut self.prefill_workspace);
        let previous = self.active_hot_bytes;
        let res = self.prefill_with_workspace(
            &mut workspace,
            &pad_tokens,
            task,
            steer,
            cv,
            lora,
            false,
            Some((span, &pt, &ph, &pw)),
            cancel,
        );
        if self.has_game_offload() {
            drop(workspace);
            self.return_game_pages(previous).inspect_err(|e| {
                self.poisoned = Some(format!("game expert restore failed after vision prefill: {e:#}"));
            })?;
        } else if res.is_ok() {
            self.prefill_workspace = workspace;
        }
        res?;
        if cancel() || self.seq_pos != start_pos + count {
            return Ok(false);
        }
        self.rope_pos = span.next_rope_pos(base);
        self.forward_tokens_graphed_noread(&[self.image_ids[2]], task, steer, cv, lora)?;
        Ok(!cancel())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step(&mut self,tokens:&[u32],task_name:&str,steer_enabled:bool,cvec_scales:&[f32;16],lora_scales:&[f32;4],
        image:Option<(&[i32],&[i32],&[i32])>, read_logits: bool)->Result<Vec<f32>>{
        self.forward_in_flight(tokens, task_name, steer_enabled, cvec_scales, lora_scales, image, image.is_none(), |_| Ok(()))?;
        if read_logits {
            self.d_logits.read_prefix(tokens.len() * self.cfg.vocab_size)
        } else {
            Ok(Vec::new())
        }
    }

    /// A greedy branch can queue the masked argmax behind the trunk on
    /// the same stream. No RNG is advanced before the next pause check.
    pub(crate) fn advance_greedy_branch(
        &mut self, token: u32, task: &str, lora: &[f32; 4],
        sampling: &crate::sampler::SamplingConfig, history: &[u32],
        mask: impl FnOnce() -> Vec<u64>,
    ) -> Result<u32> {
        debug_assert!(sampling.temperature == 0.0 || sampling.top_k == 1);
        self.forward_in_flight(&[token], task, false, &[0.0; 16], lora, None, true, |r| {
            r.stream.query()?;
            let allowed = mask();
            r.queue_distribution(r.d_logits.as_ptr(), 0, sampling, 0.0, history, None, Some(&allowed))?;
            r.queue_read_ids(1)
        })?;
        self.sample_id()
    }

    /// Run CPU mask construction while the graph executes. No outstanding
    /// graph or active DMA feeder escapes the call, including on launch error.
    pub fn forward_token_overlapped(
        &mut self, token: u32, task: &str, steer: bool, cv: &[f32; 16], lora: &[f32; 4],
        work: impl FnOnce(),
    ) -> Result<()> {
        self.forward_in_flight(&[token], task, steer, cv, lora, None, true, |runner| {
            // Flush WDDM submission before starting independent CPU work.
            runner.stream.query()?;
            work();
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_flight(
        &mut self, tokens: &[u32], task_name: &str, steer_enabled: bool,
        cvec_scales: &[f32; 16], lora_scales: &[f32; 4], image: Option<(&[i32], &[i32], &[i32])>,
        project_logits: bool, after_launch: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.check_not_poisoned()?;
        let m = tokens.len();
        if !(1..=3).contains(&m) {
            bail!("CUDA Graph runner expects M in 1..=3, got {m}");
        }
        if self.seq_pos.checked_add(m).is_none_or(|end| end>self.capacity()) { bail!("context length exceeded"); }
        if tokens.iter().any(|&t| t as usize>=self.cfg.vocab_size) {bail!("token outside embedding vocabulary");}
        if !self.task_index_map.contains_key(task_name){bail!("unknown task mask {task_name}");}
        self.ensure_kv_mapped(self.seq_pos + m)?;
        self.reconcile_residency()?;
        self.stage_ple_q8_for_graph(tokens)?;

        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = self.seq_pos as i32;
        sp.m_tokens = m as i32;
        sp.task_mask_idx = *self.task_index_map.get(task_name).with_context(|| format!("unknown task mask {task_name}"))? as i32;
        sp.steer_enabled = if steer_enabled { 1 } else { 0 };
        sp.cvec_scales = *cvec_scales;
        sp.lora_active_count = self.lora_ranks.len() as i32;
        for (i, &r) in self.lora_ranks.iter().take(4).enumerate() {
            sp.lora_rank[i] = r;
            sp.lora_scale[i] = lora_scales[i];
        }
        for (i, &tok) in tokens.iter().enumerate() {
            sp.token_ids[i] = tok as i32;
            let p = (self.rope_pos + i) as i32;
            sp.pos_t[i] = p;
            sp.pos_h[i] = p;
            sp.pos_w[i] = p;
            if let Some((t,h,w))=image {
                sp.pos_t[i]=t[i];sp.pos_h[i]=h[i];sp.pos_w[i]=w[i];sp.use_vision_embed|=1<<i;
            }
        }
        self.upload_step(sp)?;

        // Live ProMoE out-of-order overlap + HOBBIT async PCIe 4.0 DMA path for M=1 when
        // Tier-2 Pinned-RAM offload is active (cannot be captured into a static single-stream graph).
        if m == 1 && self.has_active_promoe_overlap() {
            let run = self
                .run_trunk_forward_promoe_m1(project_logits)
                .and_then(|_| self.enqueue_gdn_drift_host_copy(m))
                .and_then(|_| after_launch(self));
            let completed = self.stream.sync();
            if let Err(err) = run.and(completed) {
                self.poisoned = Some(format!("promoe forward stream failed: {err:#}"));
                return Err(err);
            }
            self.publish_last_gdn_drift();
        } else if self.router_stats.is_some() {
            if self.promoe_offload.is_some() {
                self.promoe_planner.clear_banks();
            }
            if let Some(c) = &self.game_cache {
                c.feeder.check_running()?;
                c.timed_out.zero_async(&self.stream)?;
                c.feeder.set_active(true);
            }
            let run = self
                .run_trunk_forward_eager_with_router_stats(m as i32, project_logits)
                .and_then(|_| self.enqueue_gdn_drift_host_copy(m))
                .and_then(|_| after_launch(self));
            let completed = self.stream.sync();
            let feeder = if let Some(c) = &self.game_cache {
                c.feeder.set_active(false);
                c.feeder.check_running()
            } else {
                Ok(())
            };
            if let Err(err) = run.and(completed).and(feeder) {
                self.poisoned = Some(format!("eager router-stats forward failed: {err:#}"));
                return Err(err);
            }
            self.publish_last_gdn_drift();
        } else {
            // Non-ProMoE path (e.g. M > 1 speculative verification via static CUDA Graph):
            // clear stale staging bank tracking so unconsumed prefetches never saturate `bank_next_slot`.
            if self.promoe_offload.is_some() {
                self.promoe_planner.clear_banks();
            }
            // All inputs use the same parameterized graph. Intermediate image
            // and cold-cache rows do not require a vocabulary projection.
            let gi = m - 1 + if project_logits { 0 } else { 3 };
            if self.graph_execs[gi].is_none() {
                self.stream.sync()?;
                let graph = self.stream.capture(|| self.enqueue_trunk_forward(m as i32, project_logits))?;
                let exec = graph.instantiate()?;
                self.graph_execs[gi] = Some(exec);
                self.graph_capture_count += 1;
            }
            if let Some(c)=&self.game_cache {
                c.feeder.check_running()?;
                c.timed_out.zero_async(&self.stream)?;
                c.feeder.set_active(true);
            }
            let run = self.graph_execs[gi].as_ref().unwrap().launch(&self.stream)
                .and_then(|_| self.enqueue_gdn_drift_host_copy(m))
                .and_then(|_| after_launch(self));
            let completed = self.stream.sync();
            let feeder = if let Some(c) = &self.game_cache {
                c.feeder.set_active(false);
                c.feeder.check_running()
            } else { Ok(()) };
            if let Err(err) = run.and(completed).and(feeder) {
                self.poisoned = Some(format!("forward stream failed: {err:#}"));
                return Err(err);
            }
            self.publish_last_gdn_drift();
            self.graph_launch_count+=1;
        }

        for &tok in tokens {
            self.last_two_tokens = [self.last_two_tokens[1], tok as i64];
        }
        self.seq_pos += m;
        self.rope_pos+=m;
        self.last_m=m;
        self.last_logits_valid = project_logits;
        if !self.branching && !self.isolated && !self.game {
            // Short/decode trunk steps do not populate blk.40 KV rows; callers maintaining MTP
            // (mtp_verify_step_gpu / mtp_advance_kv_row) explicitly restore validity.
            self.mtp_history_valid = false;
        }

        Ok(())
    }

    fn enqueue_mtp_draft(&self, res_row: usize) -> Result<()> {
        let (Some(hnorm), Some(enorm), Some(eh), Some(mb), Some(mfm), Some(mkv)) = (
            &self.mtp_hnorm,
            &self.mtp_enorm,
            &self.mtp_eh_proj,
            &self.mtp_block,
            &self.mtp_final_mixer,
            &self.mtp_qsa_kv,
        ) else {
            bail!("model has no blk.40 MTP head");
        };
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let inter = c.moe_intermediate as i32;

        check_rt(
            unsafe {
                qwen4_embed_lookup_f32(
                    self.embed_table.device_ptr(),
                    self.d_step_params.as_ptr(),
                    self.d_mtp_emb.as_ptr() as *mut f32,
                    1,
                    d,
                    c.vocab_size as i32,
                    self.stream.raw(),
                )
            },
            "mtp_embed",
        )?;
        check_rt(
            unsafe {
                qwen4_mtp_eh_proj_f32(
                    self.d_res_hc.as_ptr().add(res_row * c.hc_count * c.hidden_size),
                    self.d_mtp_emb.as_ptr(),
                    hnorm.as_ptr(),
                    enorm.as_ptr(),
                    eh.as_ptr(),
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    1,
                    hc,
                    d,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_eh_proj",
        )?;
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.attn_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.attn_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.attn_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_attn_hc_pre",
        )?;
        if let GpuAttnLayer::Qsa(q) = &mb.attn {
            check_rt(
                unsafe {
                    qwen4_qsa_step_kv_f16_fast(
                        self.d_mixed.as_ptr(),
                        self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                        self.d_step_params.as_ptr(),
                        self.projection(&q.w_q),
                        self.projection(&q.w_k),
                        self.projection(&q.w_v),
                        self.projection(&q.w_o),
                        q.q_norm.as_ptr(),
                        q.k_norm.as_ptr(),
                        q.idx_qk_proj.as_ptr(),
                        q.idx_q_norm.as_ptr(),
                        q.idx_k_norm.as_ptr(),
                        self.row_table(),
                        self.qsa_kv_states.len() as i32,
                        mkv.raw_idx_k_tail.as_ptr() as *mut f32,
                        mkv.pooled_k.as_ptr() as *mut u16,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.d_ws_qsa.as_ptr() as *mut f32,
                        self.d_qsa_split_ws.as_ptr() as *mut f32,
                        self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                        1,
                        c.max_seq_len as i32,
                        d,
                        c.qsa_heads as i32,
                        c.qsa_kv_heads as i32,
                        c.qsa_head_dim as i32,
                        c.qsa_idx_heads as i32,
                        c.qsa_idx_dim as i32,
                        c.qsa_compress_ratio as i32,
                        c.qsa_budget as i32,
                        c.rotary_dim as i32,
                        c.rope_theta,
                        c.mrope_sec_h as i32,
                        c.mrope_sec_w as i32,
                        c.eps,
                        self.stream.raw(),
                    )
                },
                "mtp_qsa",
            )?;
        }
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.mlp_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.mlp_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    self.d_block_out.as_ptr(),
                    self.d_inject.as_ptr(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.mlp_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_mlp_hc_pre",
        )?;
        let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    self.d_mixed.as_ptr(),
                    mb.moe.gate_w.as_ptr(),
                    self.d_task_masks.as_ptr(),
                    bias_ptr,
                    self.d_step_params.as_ptr(),
                    self.d_router_logits.as_ptr() as *mut f32,
                    self.d_router_done.as_ptr() as *mut i32,
                    c.num_layers as i32,
                    self.task_mask_layers() as i32,
                    self.d_router_ids.as_ptr() as *mut i32,
                    self.d_router_w.as_ptr() as *mut f32,
                    1,
                    d,
                    c.num_experts as i32,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "mtp_router",
        )?;
        check_rt(
            unsafe {
                let (sg_p, sg_q6) = mb.moe.sh_gate_w.matrix.raw_ptr_and_q6();
                let (su_p, su_q6) = mb.moe.sh_up_w.matrix.raw_ptr_and_q6();
                let (sd_p, sd_q6) = mb.moe.sh_down_w.matrix.raw_ptr_and_q6();
                qwen4_any_codec_moe_fused_ws(
                    self.d_mixed.as_ptr(),
                    self.d_router_ids.as_ptr(),
                    self.d_router_w.as_ptr(),
                    mb.moe.slab_ptrs.as_ptr() as *const *const u8,
                    self.codebooks_lut.as_ptr(),
                    sg_p, sg_q6,
                    su_p, su_q6,
                    sd_p, sd_q6,
                    mb.moe.sh_gate_inp.as_ptr(),
                    self.d_block_out.as_ptr() as *mut f32,
                    self.moe_ws(),
                    c.num_layers as i32,
                    1,
                    d,
                    inter,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "mtp_moe",
        )?;
        check_rt(
            unsafe {
                qwen4_hc_combine_steer_step_f32(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    self.d_block_out.as_ptr(),
                    self.d_inject.as_ptr(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr(),
                    1,
                    hc,
                    d,
                    self.stream.raw(),
                )
            },
            "mtp_mlp_combine",
        )?;
        check_rt(
            unsafe {
                let (fwd_p, fwd_q6) = mfm.w_down.raw_ptr_and_q6();
                let (fwu_p, fwu_q6) = mfm.w_up.raw_ptr_and_q6();
                qwen4_hc_pre_mix_q6k_ws(
                    self.d_mtp_hc.as_ptr(),
                    mfm.hc_norm.as_ptr(),
                    fwd_p, fwd_q6,
                    fwu_p, fwu_q6,
                    std::ptr::null(),
                    self.d_mixed.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_final_mix",
        )?;
        self.project(&self.lm_head, &self.d_mixed, &self.d_mtp_logits, 1)
    }

    /// Fused `M=2` `blk.40` Graph:
    ///   - Row 0 (`d_res_hc[0]`, `tok_1`): populates missing `blk.40` KV row `kv_pos`
    ///   - Row 1 (`d_res_hc[1]`, `tok_2`): populates KV row `kv_pos+1` AND drafts next token!
    /// Eliminates `mtp_populate_kv_row` + its host `stream.sync()` on every accepted step!
    fn enqueue_mtp_draft_m2(&self) -> Result<()> {
        let (Some(hnorm), Some(enorm), Some(eh), Some(mb), Some(mfm), Some(mkv)) = (
            &self.mtp_hnorm,
            &self.mtp_enorm,
            &self.mtp_eh_proj,
            &self.mtp_block,
            &self.mtp_final_mixer,
            &self.mtp_qsa_kv,
        ) else {
            bail!("model has no blk.40 MTP head");
        };
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let inter = c.moe_intermediate as i32;
        let hc_dim = c.hc_count * c.hidden_size;

        check_rt(
            unsafe {
                qwen4_embed_lookup_f32(
                    self.embed_table.device_ptr(),
                    self.d_step_params.as_ptr(),
                    self.d_mtp_emb.as_ptr() as *mut f32,
                    2,
                    d,
                    c.vocab_size as i32,
                    self.stream.raw(),
                )
            },
            "mtp_m2_embed",
        )?;
        check_rt(
            unsafe {
                qwen4_mtp_eh_proj_f32(
                    self.d_res_hc.as_ptr(),
                    self.d_mtp_emb.as_ptr(),
                    hnorm.as_ptr(),
                    enorm.as_ptr(),
                    eh.as_ptr(),
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    2,
                    hc,
                    d,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_m2_eh_proj",
        )?;
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.attn_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.attn_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.attn_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    2,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_m2_attn_hc_pre",
        )?;
        if let GpuAttnLayer::Qsa(q) = &mb.attn {
            check_rt(
                unsafe {
                    qwen4_qsa_step_kv_f16_fast_m2_snap(
                        self.d_mixed.as_ptr(),
                        self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                        self.d_step_params.as_ptr(),
                        self.projection(&q.w_q),
                        self.projection(&q.w_k),
                        self.projection(&q.w_v),
                        self.projection(&q.w_o),
                        q.q_norm.as_ptr(),
                        q.k_norm.as_ptr(),
                        q.idx_qk_proj.as_ptr(),
                        q.idx_q_norm.as_ptr(),
                        q.idx_k_norm.as_ptr(),
                        self.row_table(),
                        self.qsa_kv_states.len() as i32,
                        mkv.raw_idx_k_tail.as_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        mkv.pooled_k.as_ptr() as *mut u16,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.d_ws_qsa.as_ptr() as *mut f32,
                        self.d_qsa_split_ws.as_ptr() as *mut f32,
                        self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                        c.max_seq_len as i32,
                        d,
                        c.qsa_heads as i32,
                        c.qsa_kv_heads as i32,
                        c.qsa_head_dim as i32,
                        c.qsa_idx_heads as i32,
                        c.qsa_idx_dim as i32,
                        c.qsa_compress_ratio as i32,
                        c.qsa_budget as i32,
                        c.rotary_dim as i32,
                        c.rope_theta,
                        c.mrope_sec_h as i32,
                        c.mrope_sec_w as i32,
                        c.eps,
                        self.stream.raw(),
                    )
                },
                "mtp_m2_qsa",
            )?;
        }
        let hc_r1 = unsafe { self.d_mtp_hc.as_ptr().add(hc_dim) as *mut f32 };
        let bo_r1 = unsafe { self.d_block_out.as_ptr().add(c.hidden_size) };
        let inj_r1 = unsafe { self.d_inject.as_ptr().add(c.hc_count) as *mut f32 };
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.mlp_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.mlp_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    hc_r1,
                    bo_r1,
                    inj_r1,
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.mlp_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    inj_r1,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_m2_mlp_hc_pre",
        )?;
        let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    self.d_mixed.as_ptr(),
                    mb.moe.gate_w.as_ptr(),
                    self.d_task_masks.as_ptr(),
                    bias_ptr,
                    self.d_step_params.as_ptr(),
                    self.d_router_logits.as_ptr() as *mut f32,
                    self.d_router_done.as_ptr() as *mut i32,
                    c.num_layers as i32,
                    self.task_mask_layers() as i32,
                    self.d_router_ids.as_ptr() as *mut i32,
                    self.d_router_w.as_ptr() as *mut f32,
                    1,
                    d,
                    c.num_experts as i32,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "mtp_m2_router",
        )?;
        check_rt(
            unsafe {
                let (sg_p, sg_q6) = mb.moe.sh_gate_w.matrix.raw_ptr_and_q6();
                let (su_p, su_q6) = mb.moe.sh_up_w.matrix.raw_ptr_and_q6();
                let (sd_p, sd_q6) = mb.moe.sh_down_w.matrix.raw_ptr_and_q6();
                qwen4_any_codec_moe_fused_ws(
                    self.d_mixed.as_ptr(),
                    self.d_router_ids.as_ptr(),
                    self.d_router_w.as_ptr(),
                    mb.moe.slab_ptrs.as_ptr() as *const *const u8,
                    self.codebooks_lut.as_ptr(),
                    sg_p, sg_q6,
                    su_p, su_q6,
                    sd_p, sd_q6,
                    mb.moe.sh_gate_inp.as_ptr(),
                    self.d_block_out.as_ptr() as *mut f32,
                    self.moe_ws(),
                    c.num_layers as i32,
                    1,
                    d,
                    inter,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "mtp_m2_moe",
        )?;
        check_rt(
            unsafe {
                qwen4_hc_combine_steer_step_f32(
                    hc_r1,
                    self.d_block_out.as_ptr(),
                    inj_r1,
                    std::ptr::null(),
                    self.d_step_params.as_ptr(),
                    1,
                    hc,
                    d,
                    self.stream.raw(),
                )
            },
            "mtp_m2_mlp_combine",
        )?;
        check_rt(
            unsafe {
                let (fwd_p, fwd_q6) = mfm.w_down.raw_ptr_and_q6();
                let (fwu_p, fwu_q6) = mfm.w_up.raw_ptr_and_q6();
                qwen4_hc_pre_mix_q6k_ws(
                    hc_r1,
                    mfm.hc_norm.as_ptr(),
                    fwd_p, fwd_q6,
                    fwu_p, fwu_q6,
                    std::ptr::null(),
                    self.d_mixed.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_m2_final_mix",
        )?;
        self.project(&self.lm_head, &self.d_mixed, &self.d_mtp_logits, 1)
    }

    fn mtp_populate_kv_row(
        &mut self, row: usize, token: u32, kv: usize, rope: usize, task: &str,
    ) -> Result<()> {
        self.queue_mtp_row(row, token, kv, rope, task)?;
        self.stream.sync()
    }

    fn queue_mtp_row(
        &mut self, row: usize, token: u32, kv: usize, rope: usize, task: &str,
    ) -> Result<()> {
        anyhow::ensure!(row < 3, "invalid MTP residual row");
        let ptr = unsafe { self.d_res_hc.as_ptr().add(row * self.cfg.hc_count * self.cfg.hidden_size) };
        self.enqueue_mtp_kv(ptr, token, kv, rope, task)
    }

    fn enqueue_mtp_kv(
        &mut self, res_ptr: *const f32, token_id: u32, kv_pos: usize, rope_pos: usize, task_name: &str,
    ) -> Result<()> {
        anyhow::ensure!((token_id as usize) < self.cfg.vocab_size && kv_pos < self.capacity(),
            "invalid MTP KV input");
        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = kv_pos as i32;
        sp.m_tokens = 1;
        sp.task_mask_idx = *self
            .task_index_map
            .get(task_name)
            .with_context(|| format!("unknown task mask {task_name}"))? as i32;
        sp.token_ids[0] = token_id as i32;
        sp.pos_t[0] = rope_pos as i32;
        sp.pos_h[0] = sp.pos_t[0];
        sp.pos_w[0] = sp.pos_t[0];
        self.upload_step(sp)?;
        let (Some(hnorm), Some(enorm), Some(eh), Some(mb), Some(mkv)) = (
            &self.mtp_hnorm,
            &self.mtp_enorm,
            &self.mtp_eh_proj,
            &self.mtp_block,
            &self.mtp_qsa_kv,
        ) else {
            return Ok(());
        };
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        check_rt(
            unsafe {
                qwen4_embed_lookup_f32(
                    self.embed_table.device_ptr(),
                    self.d_step_params.as_ptr(),
                    self.d_mtp_emb.as_ptr() as *mut f32,
                    1,
                    d,
                    c.vocab_size as i32,
                    self.stream.raw(),
                )
            },
            "mtp_kv_embed",
        )?;
        check_rt(
            unsafe {
                qwen4_mtp_eh_proj_f32(
                    res_ptr,
                    self.d_mtp_emb.as_ptr(),
                    hnorm.as_ptr(),
                    enorm.as_ptr(),
                    eh.as_ptr(),
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    1,
                    hc,
                    d,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_kv_eh_proj",
        )?;
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.attn_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.attn_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.attn_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_kv_attn_hc_pre",
        )?;
        if let GpuAttnLayer::Qsa(q) = &mb.attn {
            check_rt(
                unsafe {
                    qwen4_qsa_step_kv_f16_fast(
                        self.d_mixed.as_ptr(),
                        self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                        self.d_step_params.as_ptr(),
                        self.projection(&q.w_q),
                        self.projection(&q.w_k),
                        self.projection(&q.w_v),
                        self.projection(&q.w_o),
                        q.q_norm.as_ptr(),
                        q.k_norm.as_ptr(),
                        q.idx_qk_proj.as_ptr(),
                        q.idx_q_norm.as_ptr(),
                        q.idx_k_norm.as_ptr(),
                        self.row_table(),
                        self.qsa_kv_states.len() as i32,
                        mkv.raw_idx_k_tail.as_ptr() as *mut f32,
                        mkv.pooled_k.as_ptr() as *mut u16,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.d_ws_qsa.as_ptr() as *mut f32,
                        self.d_qsa_split_ws.as_ptr() as *mut f32,
                        self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                        1,
                        c.max_seq_len as i32,
                        d,
                        c.qsa_heads as i32,
                        c.qsa_kv_heads as i32,
                        c.qsa_head_dim as i32,
                        c.qsa_idx_heads as i32,
                        c.qsa_idx_dim as i32,
                        c.qsa_compress_ratio as i32,
                        c.qsa_budget as i32,
                        c.rotary_dim as i32,
                        c.rope_theta,
                        c.mrope_sec_h as i32,
                        c.mrope_sec_w as i32,
                        c.eps,
                        self.stream.raw(),
                    )
                },
                "mtp_kv_qsa",
            )?;
        }
        Ok(())
    }

    fn queue_mtp_advance(&mut self, token_id: u32, task: &str) -> Result<()> {
        anyhow::ensure!(self.mtp_can_draft() && self.last_m > 0, "unaligned MTP advance");
        if let Some((row, token, kv, rope)) = self.mtp_pending_kv {
            self.queue_mtp_row(row, token, kv, rope, task)?;
            self.mtp_pending_kv = None;
            self.mtp_pos = kv + 1;
        }
        self.queue_mtp_row(self.last_m - 1, token_id, self.mtp_pos, self.rope_pos, task)?;
        self.mtp_pos += 1;
        Ok(())
    }

    /// Maintain blk.40 KV contiguity for callers doing a separate trunk step.
    pub fn mtp_advance_kv_row(&mut self, token_id: u32, task_name: &str) -> Result<()> {
        if !self.has_mtp() { return Ok(()); }
        self.queue_mtp_advance(token_id, task_name).and(self.stream.sync())
    }

    /// Keep pending KV, current KV, trunk, and ID selection on one stream.
    /// Timing events isolate KV cost without an intermediate host wait.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_advance_and_sample(
        &mut self, token: u32, task: &str, cv: &[f32; 16], lora: &[f32; 4],
        cfg: &crate::sampler::SamplingConfig, rng: &mut crate::sampler::SamplerRng, history: &[u32],
    ) -> Result<(u32, std::time::Duration)> {
        self.check_not_poisoned()?;
        cfg.validate()?;
        anyhow::ensure!(self.seq_pos < self.capacity(), "context length exceeded");
        self.kv_timing[0].record(&self.stream)?;
        self.queue_mtp_advance(token, task).context("MTP KV advance")?;
        self.kv_timing[1].record(&self.stream)?;
        let next = self.forward_tokens_graphed_sample(&[token], task, true, cv, lora, cfg, rng, history, None)?;
        self.mtp_confirm_step_synced();
        let ms = self.kv_timing[0].elapsed_ms(&self.kv_timing[1])?;
        Ok((next, std::time::Duration::from_secs_f64(ms as f64 / 1000.0)))
    }

    /// Mark that the caller just ran an M=1 trunk step matching the previously populated MTP row.
    pub fn mtp_confirm_step_synced(&mut self) {
        self.mtp_history_valid = self.mtp_pos + 1 == self.seq_pos && self.mtp_pending_kv.is_none();
    }

    /// Check whether `blk.40` MTP history is currently complete and aligned for drafting.
    pub fn mtp_can_draft(&self) -> bool {
        if !self.has_mtp() || self.branching || self.isolated || !self.mtp_history_valid {
            return false;
        }
        self.cursor().draft_aligned()
    }

    /// Only the greedy API enqueues argmax. Both graph shapes end at logits.
    pub fn mtp_draft_next_token(&mut self, token_id: u32, task_name: &str) -> Result<u32> {
        self.launch_mtp_logits(token_id, task_name)?;
        check_rt(unsafe {
            qwen4_argmax_rows_f32(
                self.d_mtp_logits.as_ptr(), self.d_sample_id.as_mut_ptr(), 1,
                self.cfg.vocab_size as i32, self.d_argmax_scratch.as_mut_ptr().cast(),
                self.d_argmax_scratch.as_mut_ptr().add(256).cast(), self.stream.raw(),
            )
        }, "mtp_argmax_gpu")?;
        self.queue_read_ids(1)?;
        self.stream.sync()?;
        self.sample_id()
    }

    /// Two-step speculative drafting (`M=3` verify `[cur_tok, d1, d2]`):
    /// Step 1 drafts `d1` from exact trunk residual `d_res_hc[last_m - 1]`.
    /// Step 2 self-drafts `d2` from `blk.40`'s own output residual `d_mtp_hc` + `embed(d1)`
    /// into the scratch MTP KV slot at `mtp_pos` (leaving `self.mtp_pos` at `mtp_pos_after_d1`
    /// so `mtp_verify_step_gpu(&[cur_tok, d1, d2], ...)` overwrites `mtp_pos` cleanly with
    /// exact trunk residuals for all accepted tokens!).
    pub fn mtp_draft_two_tokens(&mut self, cur_tok: u32, task_name: &str) -> Result<[u32; 2]> {
        let d1 = self.mtp_draft_next_token(cur_tok, task_name)?;
        if self.mtp_pos + 1 >= self.capacity() {
            return Ok([d1, d1]);
        }
        let saved_mtp_pos = self.mtp_pos;
        let task_idx = *self
            .task_index_map
            .get(task_name)
            .with_context(|| format!("unknown task mask {task_name}"))? as i32;
        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = saved_mtp_pos as i32;
        sp.m_tokens = 1;
        sp.task_mask_idx = task_idx;
        sp.token_ids[0] = d1 as i32;
        sp.pos_t[0] = (self.rope_pos + 1) as i32;
        sp.pos_h[0] = sp.pos_t[0];
        sp.pos_w[0] = sp.pos_t[0];
        self.upload_step(sp)?;
        self.enqueue_mtp_draft_from_self_hc()?;
        check_rt(unsafe {
            qwen4_argmax_rows_f32(
                self.d_mtp_logits.as_ptr(), self.d_sample_id.as_mut_ptr(), 1,
                self.cfg.vocab_size as i32, self.d_argmax_scratch.as_mut_ptr().cast(),
                self.d_argmax_scratch.as_mut_ptr().add(256).cast(), self.stream.raw(),
            )
        }, "mtp_argmax_m3_d2")?;
        self.queue_read_ids(1)?;
        self.stream.sync()?;
        let d2 = self.sample_id()?;
        self.mtp_pos = saved_mtp_pos;
        Ok([d1, d2])
    }

    fn enqueue_mtp_draft_from_self_hc(&self) -> Result<()> {
        let (Some(hnorm), Some(enorm), Some(eh), Some(mb), Some(mfm), Some(mkv)) = (
            &self.mtp_hnorm,
            &self.mtp_enorm,
            &self.mtp_eh_proj,
            &self.mtp_block,
            &self.mtp_final_mixer,
            &self.mtp_qsa_kv,
        ) else {
            bail!("model has no blk.40 MTP head");
        };
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let inter = c.moe_intermediate as i32;
        check_rt(
            unsafe {
                qwen4_embed_lookup_f32(
                    self.embed_table.device_ptr(),
                    self.d_step_params.as_ptr(),
                    self.d_mtp_emb.as_ptr() as *mut f32,
                    1,
                    d,
                    c.vocab_size as i32,
                    self.stream.raw(),
                )
            },
            "mtp_d2_embed",
        )?;
        // Copy row 0 -> row 1 so res_hc and out_hc are strictly disjoint (__restrict__).
        let hc_dim = c.hc_count * c.hidden_size;
        check_rt(
            unsafe {
                crate::cuda_ffi::qwen4_copy_f32(
                    self.d_mtp_hc.as_ptr(),
                    self.d_mtp_hc.as_ptr().add(hc_dim) as *mut f32,
                    hc_dim as i32,
                    self.stream.raw(),
                )
            },
            "mtp_d2_copy_hc",
        )?;
        // Feed blk.40's own output hidden state (row 1) as the residual input for step 2.
        check_rt(
            unsafe {
                qwen4_mtp_eh_proj_f32(
                    self.d_mtp_hc.as_ptr().add(hc_dim),
                    self.d_mtp_emb.as_ptr(),
                    hnorm.as_ptr(),
                    enorm.as_ptr(),
                    eh.as_ptr(),
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    1,
                    hc,
                    d,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_d2_eh_proj",
        )?;
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.attn_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.attn_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.attn_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.attn_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_d2_attn_hc_pre",
        )?;
        if let GpuAttnLayer::Qsa(q) = &mb.attn {
            check_rt(
                unsafe {
                    qwen4_qsa_step_kv_f16_fast(
                        self.d_mixed.as_ptr(),
                        self.d_x_q8.as_ptr() as *const std::ffi::c_void,
                        self.d_step_params.as_ptr(),
                        self.projection(&q.w_q),
                        self.projection(&q.w_k),
                        self.projection(&q.w_v),
                        self.projection(&q.w_o),
                        q.q_norm.as_ptr(),
                        q.k_norm.as_ptr(),
                        q.idx_qk_proj.as_ptr(),
                        q.idx_q_norm.as_ptr(),
                        q.idx_k_norm.as_ptr(),
                        self.row_table(),
                        self.qsa_kv_states.len() as i32,
                        mkv.raw_idx_k_tail.as_ptr() as *mut f32,
                        mkv.pooled_k.as_ptr() as *mut u16,
                        self.d_block_out.as_ptr() as *mut f32,
                        self.d_ws_qsa.as_ptr() as *mut f32,
                        self.d_qsa_split_ws.as_ptr() as *mut f32,
                        self.d_gdn_q8.as_ptr() as *mut std::ffi::c_void,
                        1,
                        c.max_seq_len as i32,
                        d,
                        c.qsa_heads as i32,
                        c.qsa_kv_heads as i32,
                        c.qsa_head_dim as i32,
                        c.qsa_idx_heads as i32,
                        c.qsa_idx_dim as i32,
                        c.qsa_compress_ratio as i32,
                        c.qsa_budget as i32,
                        c.rotary_dim as i32,
                        c.rope_theta,
                        c.mrope_sec_h as i32,
                        c.mrope_sec_w as i32,
                        c.eps,
                        self.stream.raw(),
                    )
                },
                "mtp_d2_qsa",
            )?;
        }
        check_rt(
            unsafe {
                let (mwd_p, mwd_q6) = mb.mlp_hc.w_down.raw_ptr_and_q6();
                let (mwu_p, mwu_q6) = mb.mlp_hc.w_up.raw_ptr_and_q6();
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    self.d_block_out.as_ptr(),
                    self.d_inject.as_ptr(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    mb.mlp_hc.hc_norm.as_ptr(),
                    mwd_p, mwd_q6,
                    mwu_p, mwu_q6,
                    mb.mlp_hc.w_inject_f16.as_ref().unwrap().as_ptr(),
                    self.d_mixed.as_ptr() as *mut f32,
                    self.d_inject.as_ptr() as *mut f32,
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_d2_mlp_hc_pre",
        )?;
        let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    self.d_mixed.as_ptr(),
                    mb.moe.gate_w.as_ptr(),
                    self.d_task_masks.as_ptr(),
                    bias_ptr,
                    self.d_step_params.as_ptr(),
                    self.d_router_logits.as_ptr() as *mut f32,
                    self.d_router_done.as_ptr() as *mut i32,
                    c.num_layers as i32,
                    self.task_mask_layers() as i32,
                    self.d_router_ids.as_ptr() as *mut i32,
                    self.d_router_w.as_ptr() as *mut f32,
                    1,
                    d,
                    c.num_experts as i32,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "mtp_d2_router",
        )?;
        check_rt(
            unsafe {
                let (sg_p, sg_q6) = mb.moe.sh_gate_w.matrix.raw_ptr_and_q6();
                let (su_p, su_q6) = mb.moe.sh_up_w.matrix.raw_ptr_and_q6();
                let (sd_p, sd_q6) = mb.moe.sh_down_w.matrix.raw_ptr_and_q6();
                qwen4_any_codec_moe_fused_ws(
                    self.d_mixed.as_ptr(),
                    self.d_router_ids.as_ptr(),
                    self.d_router_w.as_ptr(),
                    mb.moe.slab_ptrs.as_ptr() as *const *const u8,
                    self.codebooks_lut.as_ptr(),
                    sg_p, sg_q6,
                    su_p, su_q6,
                    sd_p, sd_q6,
                    mb.moe.sh_gate_inp.as_ptr(),
                    self.d_block_out.as_ptr() as *mut f32,
                    self.moe_ws(),
                    c.num_layers as i32,
                    1,
                    d,
                    inter,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "mtp_d2_moe",
        )?;
        check_rt(
            unsafe {
                qwen4_hc_combine_steer_step_f32(
                    self.d_mtp_hc.as_ptr() as *mut f32,
                    self.d_block_out.as_ptr(),
                    self.d_inject.as_ptr(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr(),
                    1,
                    hc,
                    d,
                    self.stream.raw(),
                )
            },
            "mtp_d2_mlp_combine",
        )?;
        check_rt(
            unsafe {
                let (fwd_p, fwd_q6) = mfm.w_down.raw_ptr_and_q6();
                let (fwu_p, fwu_q6) = mfm.w_up.raw_ptr_and_q6();
                qwen4_hc_pre_mix_q6k_ws(
                    self.d_mtp_hc.as_ptr(),
                    mfm.hc_norm.as_ptr(),
                    fwd_p, fwd_q6,
                    fwu_p, fwu_q6,
                    std::ptr::null(),
                    self.d_mixed.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "mtp_d2_final_mix",
        )?;
        self.project(&self.lm_head, &self.d_mixed, &self.d_mtp_logits, 1)
    }

    fn launch_mtp_logits(&mut self, token_id: u32, task_name: &str) -> Result<()> {
        self.check_not_poisoned()?;
        if self.mtp_block.is_none() || self.mtp_qsa_kv.is_none() {
            bail!("model has no blk.40 MTP head");
        }
        let c_max_seq = self.cfg.max_seq_len;
        let vocab_size = self.cfg.vocab_size;
        if self.game || self.branching || self.isolated || self.last_m == 0 || self.last_m > 3 || self.seq_pos == 0 || self.seq_pos > c_max_seq || token_id as usize >= vocab_size {
            bail!("invalid draft position");
        }
        let task_idx = *self
            .task_index_map
            .get(task_name)
            .with_context(|| format!("unknown task mask {task_name}"))? as i32;

        if let Some((r0, tok1, kv_p, rp_p)) = self.mtp_pending_kv.take() {
            if self.mtp_history_valid && r0 == 0 && self.last_m == 2 && kv_p == self.mtp_pos && self.mtp_pos + 2 == self.seq_pos {
                let mut sp = Qwen4StepParams::default();
                sp.seq_pos = kv_p as i32;
                sp.m_tokens = 2;
                sp.task_mask_idx = task_idx;
                sp.token_ids[0] = tok1 as i32;
                sp.token_ids[1] = token_id as i32;
                sp.pos_t[0] = rp_p as i32;
                sp.pos_h[0] = sp.pos_t[0];
                sp.pos_w[0] = sp.pos_t[0];
                sp.pos_t[1] = self.rope_pos as i32;
                sp.pos_h[1] = sp.pos_t[1];
                sp.pos_w[1] = sp.pos_t[1];
                self.upload_step(sp)?;
                if self.graph_exec_mtp_m2.is_none() {
                    self.stream.sync()?;
                    let g = self.stream.capture(|| self.enqueue_mtp_draft_m2())?;
                    self.graph_exec_mtp_m2 = Some(g.instantiate()?);
                    self.graph_capture_count += 1;
                }
                self.graph_exec_mtp_m2
                    .as_ref()
                    .unwrap()
                    .launch(&self.stream)?;
                self.graph_launch_count += 1;
                self.mtp_pos += 2;
                self.trigger_mtp_lookahead_prefetch()?;
                if self.router_stats.is_some() {
                    let mtp_layer = self.cfg.num_layers;
                    self.record_router_stats_raw(
                        mtp_layer,
                        1,
                        crate::w4m::RouterStatsPhase::Decode,
                        self.d_router_logits.as_ptr(),
                        self.d_router_ids.as_ptr(),
                    )?;
                }
                return Ok(());
            }
            if self.mtp_history_valid {
                self.mtp_populate_kv_row(r0, tok1, kv_p, rp_p, task_name)?;
                self.mtp_pos = kv_p + 1;
            }
        }

        if !self.mtp_history_valid || self.mtp_pos + 1 != self.seq_pos {
            bail!(
                "MTP history incomplete or misaligned: mtp_pos={} seq_pos={} valid={}",
                self.mtp_pos,
                self.seq_pos,
                self.mtp_history_valid
            );
        }
        let res_row = self.last_m - 1;
        let mut sp = Qwen4StepParams::default();
        sp.seq_pos = self.mtp_pos as i32;
        sp.m_tokens = 1;
        sp.task_mask_idx = task_idx;
        sp.token_ids[0] = token_id as i32;
        sp.pos_t[0] = self.rope_pos as i32;
        sp.pos_h[0] = sp.pos_t[0];
        sp.pos_w[0] = sp.pos_t[0];
        self.upload_step(sp)?;

        if self.graph_execs_mtp[res_row].is_none() {
            self.stream.sync()?;
            let g = self.stream.capture(|| self.enqueue_mtp_draft(res_row))?;
            self.graph_execs_mtp[res_row] = Some(g.instantiate()?);
            self.graph_capture_count += 1;
        }
        self.graph_execs_mtp[res_row]
            .as_ref()
            .unwrap()
            .launch(&self.stream)?;
        self.graph_launch_count += 1;
        self.mtp_pos += 1;
        self.trigger_mtp_lookahead_prefetch()?;
        if self.router_stats.is_some() {
            let mtp_layer = self.cfg.num_layers;
            self.record_router_stats_raw(
                mtp_layer,
                1,
                crate::w4m::RouterStatsPhase::Decode,
                self.d_router_logits.as_ptr(),
                self.d_router_ids.as_ptr(),
            )?;
        }
        Ok(())
    }

    /// Prefetch Tier-2 clean experts strictly for `blk.40` (layer `self.cfg.num_layers`) ONLY when
    /// `blk.40` itself has runtime Tier-2 Pinned-RAM offload experts. Never aliases `blk.40` expert
    /// IDs onto trunk Layer 0, and avoids any host `stream.sync()` on the MTP hot path when `blk.40`
    /// is fully VRAM-resident.
    fn trigger_mtp_lookahead_prefetch(&mut self) -> Result<()> {
        if !self.has_active_promoe_overlap() {
            return Ok(());
        }
        let mtp_layer = self.cfg.num_layers;
        let mtp_has_tier2 = self
            .runtime_three_tier_plan
            .as_ref()
            .and_then(|p| p.pinned_ram_offload_masks.get(mtp_layer))
            .is_some_and(|m| *m != [0u64; 4]);
        if !mtp_has_tier2 {
            return Ok(());
        }
        self.stream.sync()?;
        let predicted = self.d_router_ids.read_prefix(self.cfg.top_k)?;
        let _ = self.prefetch_mtp_tier2_experts(mtp_layer, &predicted)?;
        Ok(())
    }

    /// Predict and asynchronously prefetch Tier-2 clean offload experts for a specific trunk `layer`
    /// using that layer's own router weights (`blocks[layer].moe.gate_w`) over the current draft
    /// hidden state `d_mixed` (never reusing another layer's expert IDs).
    pub fn predict_and_prefetch_layer_tier2(
        &mut self,
        layer: usize,
    ) -> Result<Vec<crate::dma_pipeline::StagedExpertSlot>> {
        if !self.has_active_promoe_overlap() || layer >= self.blocks.len() {
            return Ok(Vec::new());
        }
        let layer_has_tier2 = self
            .runtime_three_tier_plan
            .as_ref()
            .and_then(|p| p.pinned_ram_offload_masks.get(layer))
            .is_some_and(|m| *m != [0u64; 4]);
        if !layer_has_tier2 {
            return Ok(Vec::new());
        }
        let c = &self.cfg;
        let bias_ptr = self.d_router_bias.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    self.d_mixed.as_ptr(),
                    self.blocks[layer].moe.gate_w.as_ptr(),
                    self.d_task_masks.as_ptr(),
                    bias_ptr,
                    self.d_step_params.as_ptr(),
                    self.d_router_logits.as_ptr() as *mut f32,
                    self.d_router_done.as_ptr() as *mut i32,
                    layer as i32,
                    self.task_mask_layers() as i32,
                    self.d_router_ids.as_ptr() as *mut i32,
                    self.d_router_w.as_ptr() as *mut f32,
                    1,
                    c.hidden_size as i32,
                    c.num_experts as i32,
                    c.top_k as i32,
                    self.stream.raw(),
                )
            },
            "predict_layer_tier2_router",
        )?;
        self.stream.sync()?;
        let predicted = self.d_router_ids.read_prefix(c.top_k)?;
        self.prefetch_mtp_tier2_experts(layer, &predicted)
    }

    /// Execute one `blk.40` MTP draft step and sample `(draft_tok, draft_probs)` from the exact
    /// normalized sampling distribution on `d_mtp_logits` for lossless stochastic speculative decoding.
    pub fn mtp_draft_next_token_with_sampling(
        &mut self,
        token_id: u32,
        task_name: &str,
        sampling: &crate::sampler::SamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
    ) -> Result<(u32, Vec<(u32, f32)>)> {
        sampling.validate()?;
        if sampling.temperature <= 0.0 || sampling.top_k == 1 {
            let greedy = self.mtp_draft_next_token(token_id, task_name)?;
            return Ok((greedy, vec![(greedy, 1.0)]));
        }
        self.launch_mtp_logits(token_id, task_name)?;
        self.stream.sync()?;
        self.sampling_stats.host_rows += 1;
        let vocab = self.cfg.vocab_size;
        let mut draft_logits = vec![0.0f32; vocab];
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpy(
                    draft_logits.as_mut_ptr().cast(),
                    self.d_mtp_logits.as_ptr().cast(),
                    vocab * std::mem::size_of::<f32>(),
                    crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "mtp_draft_logits D2H",
        )?;
        let probs = crate::sampler::distribution_from_logits(&draft_logits, sampling, history, None)?;
        let tok = crate::sampler::sample_from_probs(&probs, rng)?;
        Ok((tok, probs))
    }

    /// Execute one `blk.40` MTP draft step using `EnhancedSamplingConfig` (Min-P, DRY seq_breakers,
    /// local EDT, Adaptive-LATB) so draft `q` and target `p` remain 100% transform-symmetric.
    pub fn mtp_draft_next_token_enhanced(
        &mut self,
        token_id: u32,
        task_name: &str,
        sampling: &crate::sampler::EnhancedSamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
    ) -> Result<(u32, Vec<(u32, f32)>)> {
        sampling.validate()?;
        self.launch_mtp_logits(token_id, task_name)?;
        self.stream.sync()?;
        self.sampling_stats.host_rows += 1;
        let vocab = self.cfg.vocab_size;
        let mut draft_logits = vec![0.0f32; vocab];
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpy(
                    draft_logits.as_mut_ptr().cast(),
                    self.d_mtp_logits.as_ptr().cast(),
                    vocab * std::mem::size_of::<f32>(),
                    crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "mtp_draft_logits_enhanced D2H",
        )?;
        let probs = crate::sampler::distribution_from_logits_enhanced(
            &draft_logits,
            sampling,
            history,
            None,
        )?;
        let tok = crate::sampler::sample_from_probs(&probs, rng)?;
        Ok((tok, probs))
    }

    /// Regional `blk.40` MTP verification using `EnhancedSamplingConfig` + `DecodeFieldRegion`:
    /// relaxes acceptance strictly inside invisible `inner_thought` while keeping `text`/`voice`/
    /// `voice_kana`/`body` and JSON structure 100% strictly lossless.
    pub fn mtp_verify_step_stochastic_regional(
        &mut self,
        req: &RegionalMtpVerifyRequest<'_>,
        rng: &mut crate::sampler::SamplerRng,
    ) -> Result<(Vec<u32>, u32, bool)> {
        self.check_not_poisoned()?;
        req.sampling.validate()?;
        let tokens = &req.tokens;
        let meta = self.cursor();
        let backup = self.save_verify_state()?;
        if let Err(err) = self.forward_tokens_graphed_noread(
            tokens,
            req.task_name,
            req.steer_enabled,
            &req.cvec_scales,
            &req.lora_scales,
        ) {
            if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                self.poisoned = Some(format!(
                    "regional verify forward failed ({err:#}); restore failed ({rb_err:#})"
                ));
                return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
            }
            return Err(err);
        }
        let mut hist = req.history_prefix.to_vec();
        hist.push(tokens[0]);
        let effective_region = req
            .region_tracker
            .map_or(req.region, |tr| tr.effective_mtp_region(req.draft_token_bytes));
        let row0_sampling = match req.region_tracker {
            Some(tr) => req.sampling.with_latb_active(tr.allows_latb_suppression()),
            None => req.sampling.clone(),
        };
        let row0_res = self
            .read_d_logits_row(0)
            .and_then(|l0| {
                crate::sampler::distribution_from_logits_enhanced(&l0, &row0_sampling, &hist, None)
            })
            .and_then(|p0| {
                crate::sampler::speculative_accept_or_resample_regional(
                    crate::sampler::RegionalSpeculativeInput {
                        draft_tok: tokens[1],
                        target_probs: &p0,
                        draft_probs: req.draft_probs,
                        region: effective_region,
                        relaxed: req.sampling.mtp_relaxed_inner_thought,
                        draft_token_bytes: Some(req.draft_token_bytes),
                    },
                    rng,
                )
            });
        let (accepted_draft, next_from_row0) = match row0_res {
            Ok(pair) => pair,
            Err(err) => {
                let _ = self.restore_verify_state(meta, backup.as_ref());
                return Err(err);
            }
        };
        if !accepted_draft {
            self.restore_verify_state(meta, backup.as_ref())?;
            self.forward_tokens_graphed_noread(
                &[tokens[0]],
                req.task_name,
                req.steer_enabled,
                &req.cvec_scales,
                &req.lora_scales,
            )?;
            if meta.valid && self.mtp_pos + 1 == self.seq_pos {
                self.mtp_history_valid = true;
            }
            return Ok((vec![tokens[0]], next_from_row0, true));
        }
        hist.push(tokens[1]);
        let row1_sampling = match req.region_tracker {
            Some(tr) => {
                let mut next_tr = tr.clone();
                next_tr.advance_bytes(req.draft_token_bytes);
                req.sampling.with_latb_active(next_tr.allows_latb_suppression())
            }
            None => req.sampling.clone(),
        };
        let row1_logits = self.read_d_logits_row(1)?;
        let p1 = crate::sampler::distribution_from_logits_enhanced(
            &row1_logits,
            &row1_sampling,
            &hist,
            None,
        )?;
        let next_tok = crate::sampler::sample_from_probs(&p1, rng)?;
        if meta.valid && !self.game && !self.branching && !self.isolated {
            self.mtp_populate_kv_row(0, tokens[1], meta.mtp, meta.rope + 1, req.task_name)?;
            self.mtp_pos = meta.mtp + 1;
            self.mtp_history_valid = self.mtp_pos + 1 == self.seq_pos;
        }
        Ok((vec![tokens[0], tokens[1]], next_tok, false))
    }

    /// Requires an aligned Daily main cursor and two free positions.
    pub fn can_sample_mtp_device(&self, cfg: &crate::sampler::SamplingConfig) -> bool {
        cfg.supports_device_mtp() && self.can_use_post_row0_snap(2) && self.mtp_can_draft()
            && self.capacity().saturating_sub(self.seq_pos) >= 2
    }

    /// One lossless speculative step. History is generated-only and includes
    /// current. The caller emits tokens[..committed] up to EOS, then uses next.
    /// RNG order is draft, acceptance, then exactly one residual or bonus draw.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_step_device(
        &mut self, current: u32, task: &str, steer: bool, cv: &[f32; 16], lora: &[f32; 4],
        cfg: &crate::sampler::SamplingConfig, rng: &mut crate::sampler::SamplerRng,
        history: &[u32],
    ) -> Result<DeviceMtpStep> {
        use std::time::Instant;
        self.check_not_poisoned()?;
        anyhow::ensure!(self.can_sample_mtp_device(cfg), "ineligible device MTP step");
        anyhow::ensure!(history.last() == Some(&current), "MTP history must include current token");
        let start = Instant::now();
        let mut draws = rng.clone();
        self.launch_mtp_logits(current, task)?;
        // CPU PLE hashing needs this ID. The draft support stays in slot zero.
        self.queue_one(self.d_mtp_logits.as_ptr(), cfg, &mut draws, history, None)?;
        self.stream.sync()?;
        let draft = self.sample_id()?;
        let draft_time = start.elapsed();
        let verify = Instant::now();
        let tokens = [current, draft];
        let meta = self.cursor();
        let accept_u = draws.next_f32();
        let sample_u = draws.next_f32();
        self.forward_in_flight(&tokens, task, steer, cv, lora, None, true, |r| {
            let target = r.d_logits.as_ptr();
            let bonus = unsafe { target.add(r.cfg.vocab_size) };
            r.queue_distribution(target, 1, cfg, sample_u, history, None, None)?;
            r.queue_distribution(bonus, 2, cfg, sample_u, history, Some(draft), None)?;
            check_rt(unsafe {
                crate::cuda_ffi::qwen4_mtp_decide(
                    r.d_sample_scratch.as_mut_ptr(), draft as i32, accept_u, sample_u,
                    r.d_sample_id.as_mut_ptr(), r.stream.raw(),
                )
            }, "MTP decision")?;
            r.queue_row0_restore(r.d_sample_id.as_ptr())?;
            r.queue_read_ids(3)
        })?;
        let result = self.h_sample_id.as_slice();
        let accepted = result[1] == 2;
        let reason = result[2];
        self.set_cursor(meta.after_verify(tokens, accepted));
        if !accepted && (cfg.dry_multiplier > 0.0 || cfg.repeat_penalty != 1.0 || cfg.presence_penalty != 0.0) {
            self.penalties.rewind(history.len());
        }
        let next = self.sample_id()?;
        let decision = match (accepted, reason) {
            (true, 0) => DraftDecision::Accepted,
            (false, 1) => DraftDecision::OutsideSupport,
            (false, 2) => DraftDecision::RatioRejected,
            _ => bail!("invalid MTP decision"),
        };
        *rng = draws;
        self.sampling_stats.device_pairs += 1;
        self.sampling_stats.device_accepted_pairs += u64::from(accepted);
        Ok(DeviceMtpStep {
            tokens, committed: 1 + usize::from(accepted), next, decision,
            draft_time, verify_time: verify.elapsed(),
        })
    }

    /// Read one row of `d_logits` (length `vocab_size`) synchronously onto host memory.
    fn read_d_logits_row(&mut self, row: usize) -> Result<Vec<f32>> {
        self.sampling_stats.host_rows += 1;
        let vocab = self.cfg.vocab_size;
        let mut out = vec![0.0f32; vocab];
        self.stream.sync()?;
        check_rt(
            unsafe {
                crate::cuda_ffi::cudaMemcpy(
                    out.as_mut_ptr().cast(),
                    self.d_logits.as_ptr().add(row * vocab).cast(),
                    vocab * std::mem::size_of::<f32>(),
                    crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "read_d_logits_row D2H",
        )?;
        Ok(out)
    }

    /// Lossless stochastic speculative verification for `M = 2` (`tokens = [cur_tok, draft_tok]`).
    /// Accepts `draft_tok` with probability `min(1, p(draft)/q(draft))` and on reject resamples
    /// from normalized `max(0, p - q)`. Marginal distribution matches the target model exactly.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_verify_step_stochastic(
        &mut self,
        tokens: &[u32; 2],
        draft_probs: &[(u32, f32)],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        sampling: &crate::sampler::SamplingConfig,
        rng: &mut crate::sampler::SamplerRng,
        history_prefix: &[u32],
    ) -> Result<(Vec<u32>, u32, bool)> {
        self.check_not_poisoned()?;
        sampling.validate()?;
        let use_post_row0 = self.can_use_post_row0_snap(2);
        if use_post_row0 {
            if let Some((r0, tok1, kv_p, rp_p)) = self.mtp_pending_kv.take() {
                if self.mtp_history_valid {
                    self.mtp_populate_kv_row(r0, tok1, kv_p, rp_p, task_name)?;
                    self.mtp_pos = kv_p + 1;
                }
            }
            let meta = self.cursor();
            self.forward_tokens_graphed_noread(tokens, task_name, steer_enabled, cvec_scales, lora_scales)?;
            let mut hist = history_prefix.to_vec();
            hist.push(tokens[0]);
            let decision = (|| -> Result<(bool, u32)> {
                let logits = self.read_d_logits_row(0)?;
                let p = crate::sampler::distribution_from_logits(&logits, sampling, &hist, None)?;
                let (accept, next) = crate::sampler::speculative_accept_or_resample(tokens[1], &p, draft_probs, rng)?;
                if !accept { return Ok((false, next)); }
                hist.push(tokens[1]);
                let logits = self.read_d_logits_row(1)?;
                let bonus = crate::sampler::distribution_from_logits(&logits, sampling, &hist, None)?;
                Ok((true, crate::sampler::sample_from_probs(&bonus, rng)?))
            })();
            let accepted = matches!(decision, Ok((true, _)));
            if !accepted {
                if let Err(err) = self.restore_post_row0_d2d() {
                    self.poisoned = Some(format!("stochastic rollback failed: {err:#}"));
                    return Err(err);
                }
            }
            self.set_cursor(meta.after_verify(*tokens, accepted));
            let (_, next) = decision?;
            return Ok((tokens[..self.last_m].to_vec(), next, !accepted));
        }

        // General path using Ping-Pong D2D rollback (private device storage inside a branch).
        let meta = self.cursor();
        let backup = self.save_verify_state()?;

        if let Err(err) = self.forward_tokens_graphed_noread(tokens, task_name, steer_enabled, cvec_scales, lora_scales) {
            if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                self.poisoned = Some(format!("forward_tokens failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
            }
            return Err(err);
        }
        let mut hist = history_prefix.to_vec();
        hist.push(tokens[0]);
        let row0_res = self
            .read_d_logits_row(0)
            .and_then(|l0| crate::sampler::distribution_from_logits(&l0, sampling, &hist, None))
            .and_then(|p0| crate::sampler::speculative_accept_or_resample(tokens[1], &p0, draft_probs, rng));
        let (accepted_draft, next_from_row0) = match row0_res {
            Ok(pair) => pair,
            Err(err) => {
                if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                    self.poisoned = Some(format!("row0 sampling failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                    return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
                }
                return Err(err);
            }
        };
        if !accepted_draft {
            self.restore_verify_state(meta, backup.as_ref())?;
            self.forward_tokens_graphed_noread(&[tokens[0]], task_name, steer_enabled, cvec_scales, lora_scales)?;
            if meta.valid && self.mtp_pos + 1 == self.seq_pos {
                self.mtp_history_valid = true;
            }
            return Ok((vec![tokens[0]], next_from_row0, true));
        }
        hist.push(tokens[1]);
        let row1_logits = match self.read_d_logits_row(1) {
            Ok(v) => v,
            Err(err) => {
                if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                    self.poisoned = Some(format!("read_d_logits_row(1) failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                    return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
                }
                return Err(err);
            }
        };
        let p1 = match crate::sampler::distribution_from_logits(&row1_logits, sampling, &hist, None) {
            Ok(v) => v,
            Err(err) => {
                if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                    self.poisoned = Some(format!("row1 distribution failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                    return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
                }
                return Err(err);
            }
        };
        let next_tok = match crate::sampler::sample_from_probs(&p1, rng) {
            Ok(v) => v,
            Err(err) => {
                if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                    self.poisoned = Some(format!("row1 sample failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                    return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
                }
                return Err(err);
            }
        };
        if meta.valid && !self.game && !self.branching && !self.isolated {
            self.mtp_populate_kv_row(0, tokens[1], meta.mtp, meta.rope + 1, task_name)?;
            self.mtp_pos = meta.mtp + 1;
            self.mtp_history_valid = self.mtp_pos + 1 == self.seq_pos;
        }
        Ok((vec![tokens[0], tokens[1]], next_tok, false))
    }

    /// Production Step 5 zero-D2H / zero-logits-D2H speculative verification for `M in {2, 3}`:
    /// - Strictly penalty-free greedy fast path (`qwen4_argmax_rows_f32`); validates token IDs
    ///   before casting and restores pre-verify state on invalid logits.
    /// - Maintains `blk.40` MTP KV contiguity when accepting 2+ tokens.
    /// - Uses a dedicated device checkpoint if called nested inside an outer `with_branch`.
    pub fn mtp_verify_step_gpu(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
    ) -> Result<(Vec<u32>, u32, bool)> {
        self.mtp_verify_step_gpu_inner(tokens, task_name, steer_enabled, cvec_scales, lora_scales, None, &[])
    }

    /// Penalty-aware speculative verification routing each verify row through the exact same
    /// GPU penalty sampler with the exact accepted prefix history.
    pub fn mtp_verify_step_gpu_with_sampling(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        sampling: &crate::sampler::SamplingConfig,
        history_prefix: &[u32],
    ) -> Result<(Vec<u32>, u32, bool)> {
        sampling.validate()?;
        if sampling.temperature > 0.0 && sampling.top_k != 1 {
            bail!("mtp_verify_step_gpu_with_sampling requires greedy temperature==0.0 or top_k==1");
        }
        let has_pen = sampling.dry_multiplier > 0.0
            || sampling.presence_penalty != 0.0
            || sampling.repeat_penalty != 1.0;
        let samp_opt = if has_pen { Some(sampling) } else { None };
        self.mtp_verify_step_gpu_inner(tokens, task_name, steer_enabled, cvec_scales, lora_scales, samp_opt, history_prefix)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_verify_step_gpu_inner(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        sampling_opt: Option<&crate::sampler::SamplingConfig>,
        history_prefix: &[u32],
    ) -> Result<(Vec<u32>, u32, bool)> {
        self.check_not_poisoned()?;
        if tokens.is_empty() || tokens.len() > 3 {
            bail!("mtp_verify_step_gpu expects 1..=3 tokens, got {}", tokens.len());
        }
        let m = tokens.len();
        let vocab = self.cfg.vocab_size;
        // Greedy verification can enqueue argmax and the exact number
        // of ID bytes behind the graph, using its single completion fence.
        let verify = |runner: &mut Self| {
            runner.forward_in_flight(tokens, task_name, steer_enabled, cvec_scales,
                lora_scales, None, true, |r| {
                    if sampling_opt.is_none() {
                        check_rt(unsafe {
                            qwen4_argmax_rows_f32(
                                r.d_logits.as_ptr(), r.d_sample_id.as_mut_ptr(), m as i32, vocab as i32,
                                r.d_argmax_scratch.as_mut_ptr().cast(),
                                r.d_argmax_scratch.as_mut_ptr().add(256).cast(), r.stream.raw(),
                            )
                        }, "MTP verify argmax")?;
                        r.queue_read_ids(m)?;
                    }
                    Ok(())
                })
        };
        if m == 1 {
            verify(self)?;
            let next = if let Some(s) = sampling_opt {
                let mut hist = history_prefix.to_vec();
                hist.push(tokens[0]);
                self.sample_logits_row_gpu(0, s, &hist)?
            } else {
                self.sample_id()?
            };
            return Ok((vec![tokens[0]], next, false));
        }
        // First-principles Zero-Replay M=2 Daily fast path:
        //   - NO pre-verify 60 MiB snapshot!
        //   - graph_execs[1] writes post-row-0 (gdn_S, conv_state, ple_hist, qsa_tail) directly from registers!
        //   - On ACCEPT: 0.00 ms rollback, defer blk.40 row-0 KV populate into next M=2 draft Graph!
        //   - On REJECT: ~0.18 ms async D2D restore of post-row-0 state, ZERO M=1 replay!
        let use_post_row0 = self.can_use_post_row0_snap(m);
        if use_post_row0 {
            if let Some((r0, tok1, kv_p, rp_p)) = self.mtp_pending_kv.take() {
                if self.mtp_history_valid {
                    self.mtp_populate_kv_row(r0, tok1, kv_p, rp_p, task_name)?;
                    self.mtp_pos = kv_p + 1;
                }
            }
            let meta = self.cursor();
            verify(self)?;
            let mut preds = [0u32; 2];
            if let Some(s) = sampling_opt {
                let mut hist = history_prefix.to_vec();
                for row in 0..2 {
                    hist.push(tokens[row]);
                    match self.sample_logits_row_gpu(row, s, &hist) {
                        Ok(tok) => preds[row] = tok,
                        Err(err) => {
                            if let Err(re) = self.restore_post_row0_d2d() {
                                self.poisoned = Some(format!("post-row0 restore failed after sampling error: {re}"));
                            } else {
                                self.seq_pos = meta.seq + 1;
                                self.rope_pos = meta.rope + 1;
                                self.last_m = 1;
                                self.last_two_tokens = [meta.last_two[1], tokens[0] as i64];
                                self.last_logits_valid = true;
                                self.mtp_pending_kv = None;
                                self.mtp_pos = meta.mtp;
                                self.mtp_history_valid = meta.valid && (meta.mtp + 1 == self.seq_pos);
                            }
                            return Err(err);
                        }
                    }
                }
            } else {
                for i in 0..2 {
                    let id = self.h_sample_id.as_slice()[i];
                    if id < 0 || id as usize >= vocab {
                        self.poisoned = Some(format!("mtp_verify_argmax_m2 invalid token {id} at row {i}"));
                        bail!("mtp_verify_argmax_m2 returned invalid token {id} at row {i}");
                    }
                    preds[i] = id as u32;
                }
            }
            if preds[0] != tokens[1] {
                self.restore_post_row0_d2d()?;
                self.seq_pos = meta.seq + 1;
                self.rope_pos = meta.rope + 1;
                self.last_m = 1;
                self.last_two_tokens = [meta.last_two[1], tokens[0] as i64];
                self.last_logits_valid = true;
                self.mtp_pending_kv = None;
                self.mtp_pos = meta.mtp;
                self.mtp_history_valid = meta.valid && (meta.mtp + 1 == self.seq_pos);
                return Ok((vec![tokens[0]], preds[0], true));
            } else {
                self.mtp_pos = meta.mtp;
                if meta.valid && meta.mtp + 2 == self.seq_pos {
                    self.mtp_pending_kv = Some((0, tokens[1], meta.mtp, meta.rope + 1));
                    self.mtp_history_valid = true;
                } else {
                    self.mtp_pending_kv = None;
                    self.mtp_history_valid = false;
                }
                return Ok((vec![tokens[0], tokens[1]], preds[1], false));
            }
        }
        // M08: Never overwrite an outer with_branch Ping-Pong D2D snapshot!
        let meta = self.cursor();
        let backup = self.save_verify_state()?;

        if let Err(err) = verify(self) {
            if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                self.poisoned = Some(format!("forward_tokens failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
            }
            return Err(err);
        }

        let mut preds = [0u32; 3];
        if let Some(s) = sampling_opt {
            let mut hist = history_prefix.to_vec();
            for row in 0..m {
                hist.push(tokens[row]);
                match self.sample_logits_row_gpu(row, s, &hist) {
                    Ok(tok) => preds[row] = tok,
                    Err(err) => {
                        if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                            self.poisoned = Some(format!("sample_logits_row_gpu failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                            return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
                        }
                        return Err(err);
                    }
                }
            }
        } else {
            for i in 0..m {
                let id = self.h_sample_id.as_slice()[i];
                if id < 0 || id as usize >= vocab {
                    if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                        self.poisoned = Some(format!("invalid token {id} at row {i}; restore_pre_verify failed ({rb_err:#})"));
                        bail!("mtp_verify_argmax_m returned invalid token {id} at row {i}; restore_pre_verify failed: {rb_err:#}");
                    }
                    bail!("mtp_verify_argmax_m returned invalid token {id} at row {i}");
                }
                preds[i] = id as u32;
            }
        }

        let mut accepted = vec![tokens[0]];
        let mut rejected = false;
        let mut next_tok = preds[0];
        for i in 1..m {
            if preds[i - 1] != tokens[i] {
                rejected = true;
                next_tok = preds[i - 1];
                break;
            }
            accepted.push(tokens[i]);
            next_tok = preds[i];
        }

        if rejected {
            // Lossless GPU-resident Ping-Pong rollback (~0.10 ms D2D, ZERO D2H/H2D!)
            self.restore_verify_state(meta, backup.as_ref())?;
            // Replay strictly the accepted prefix (leaves d_res_hc[last_m-1] exact!)
            for (k, &tok) in accepted.iter().enumerate() {
                if k > 0 && meta.valid && self.mtp_pos + 1 == self.seq_pos {
                    self.mtp_populate_kv_row(self.last_m - 1, tok, self.mtp_pos, self.rope_pos, task_name)?;
                    self.mtp_pos += 1;
                }
                self.forward_tokens_graphed_noread(&[tok], task_name, steer_enabled, cvec_scales, lora_scales)?;
            }
            if meta.valid && self.mtp_pos + 1 == self.seq_pos {
                self.mtp_history_valid = true;
            }
        } else if accepted.len() >= 2 && meta.valid && !self.game && !self.branching && !self.isolated {
            // H10: Populate missing blk.40 KV row(s) using verify residual row(s) + accepted token(s).
            let mut kv_p = meta.mtp;
            let mut rp_p = meta.rope + 1;
            for i in 1..accepted.len() {
                self.mtp_populate_kv_row(i - 1, accepted[i], kv_p, rp_p, task_name)?;
                kv_p += 1;
                rp_p += 1;
            }
            self.mtp_pos = kv_p;
            self.mtp_history_valid = self.mtp_pos + 1 == self.seq_pos;
        }
        Ok((accepted, next_tok, rejected))
    }

    /// Verify candidate tokens `[cur_tok, draft_0, ...]` in parallel (`M=2` or `M=3`)
    /// with **GPU Ping-Pong lossless Pending-Replay rollback** (ZERO 60 MiB D2H/H2D!):
    /// if a draft is rejected, restores the committed GPU snapshot and cleanly replays
    /// strictly the accepted prefix so subsequent continuation logits match single-step
    /// reference with `max_abs_diff <= 1e-4`!
    pub fn mtp_verify_with_pending_replay(
        &mut self,
        tokens: &[u32],
        task_name: &str,
        steer_enabled: bool,
        cvec_scales: &[f32; 16],
        lora_scales: &[f32; 4],
        forced_reject_at: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>, bool)> {
        self.check_not_poisoned()?;
        let m = tokens.len();
        if m == 0 || m > 3 {
            bail!("mtp_verify_with_pending_replay expects 1..=3 tokens, got {m}");
        }
        let vocab = self.cfg.vocab_size;
        let use_post_row0 = forced_reject_at != Some(0) && self.can_use_post_row0_snap(m);
        if use_post_row0 {
            if let Some((r0, tok1, kv_p, rp_p)) = self.mtp_pending_kv.take() {
                if self.mtp_history_valid {
                    self.mtp_populate_kv_row(r0, tok1, kv_p, rp_p, task_name)?;
                    self.mtp_pos = kv_p + 1;
                }
            }
            let meta = self.cursor();
            self.forward_tokens_graphed_noread(tokens, task_name, steer_enabled, cvec_scales, lora_scales)?;
            check_rt(
                unsafe {
                    qwen4_argmax_rows_f32(
                        self.d_logits.as_ptr(),
                        self.d_sample_id.as_ptr() as *mut i32,
                        2,
                        vocab as i32,
                        self.d_argmax_scratch.as_ptr() as *mut f32,
                        self.d_argmax_scratch.as_ptr().add(256) as *mut i32,
                        self.stream.raw(),
                    )
                },
                "mtp_verify_argmax_rows_m2",
            )?;
            unsafe {
                self.d_sample_id
                    .to_vec_async(self.h_sample_id.as_mut_slice(), &self.stream)?;
            }
            self.stream.sync()?;
            for i in 0..2 {
                let id = self.h_sample_id.as_slice()[i];
                if id < 0 || id as usize >= vocab {
                    self.poisoned = Some(format!("mtp_verify_argmax_rows_m2 invalid token {id} at row {i}"));
                    bail!("mtp_verify_argmax_rows_m2 returned invalid token {id} at row {i}");
                }
            }
            let pred0 = self.h_sample_id.as_slice()[0] as u32;
            let rejected = forced_reject_at == Some(1) || pred0 != tokens[1];
            if rejected {
                self.restore_post_row0_d2d()?;
                self.stream.sync()?;
                self.seq_pos = meta.seq + 1;
                self.rope_pos = meta.rope + 1;
                self.last_m = 1;
                self.last_two_tokens = [meta.last_two[1], tokens[0] as i64];
                self.last_logits_valid = true;
                self.mtp_pending_kv = None;
                self.mtp_pos = meta.mtp;
                self.mtp_history_valid = meta.valid && (meta.mtp + 1 == self.seq_pos);
                let mut out = vec![0.0f32; vocab];
                check_rt(
                    unsafe {
                        crate::cuda_ffi::cudaMemcpy(
                            out.as_mut_ptr().cast(),
                            self.d_logits.as_ptr().cast(),
                            vocab * std::mem::size_of::<f32>(),
                            crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                        )
                    },
                    "mtp_verify_m2 read_row0_logits",
                )?;
                return Ok((vec![tokens[0]], out, true));
            } else {
                self.mtp_pos = meta.mtp;
                if meta.valid && meta.mtp + 2 == self.seq_pos {
                    self.mtp_pending_kv = Some((0, tokens[1], meta.mtp, meta.rope + 1));
                    self.mtp_history_valid = true;
                } else {
                    self.mtp_pending_kv = None;
                    self.mtp_history_valid = false;
                }
                let mut out = vec![0.0f32; vocab];
                check_rt(
                    unsafe {
                        crate::cuda_ffi::cudaMemcpy(
                            out.as_mut_ptr().cast(),
                            self.d_logits.as_ptr().add(vocab).cast(),
                            vocab * std::mem::size_of::<f32>(),
                            crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                        )
                    },
                    "mtp_verify_m2 read_row1_logits",
                )?;
                return Ok((vec![tokens[0], tokens[1]], out, false));
            }
        }
        // M08: Never overwrite an outer with_branch Ping-Pong D2D snapshot!
        let meta = self.cursor();
        let backup = self.save_verify_state()?;

        if let Err(err) = self.forward_tokens_graphed_noread(tokens, task_name, steer_enabled, cvec_scales, lora_scales) {
            if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                self.poisoned = Some(format!("forward_tokens failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
            }
            return Err(err);
        }
        if let Err(err) = check_rt(
            unsafe {
                qwen4_argmax_rows_f32(
                    self.d_logits.as_ptr(),
                    self.d_sample_id.as_ptr() as *mut i32,
                    m as i32,
                    vocab as i32,
                    self.d_argmax_scratch.as_ptr() as *mut f32,
                    self.d_argmax_scratch.as_ptr().add(256) as *mut i32,
                    self.stream.raw(),
                )
            },
            "mtp_verify_argmax_rows",
        ) {
            if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                self.poisoned = Some(format!("mtp_verify_argmax_rows failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
            }
            return Err(err);
        }
        if let Err(err) = unsafe {
            self.d_sample_id
                .to_vec_async(self.h_sample_id.as_mut_slice(), &self.stream)
        }
        .and_then(|_| self.stream.sync())
        {
            if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                self.poisoned = Some(format!("d_sample_id copy failed ({err:#}); restore_pre_verify failed ({rb_err:#})"));
                return Err(err.context(format!("restore_pre_verify failed: {rb_err:#}")));
            }
            return Err(err);
        }

        for i in 0..m {
            let id = self.h_sample_id.as_slice()[i];
            if id < 0 || id as usize >= vocab {
                if let Err(rb_err) = self.restore_verify_state(meta, backup.as_ref()) {
                    self.poisoned = Some(format!("invalid token {id} at row {i}; restore_pre_verify failed ({rb_err:#})"));
                    bail!("mtp_verify_argmax_rows returned invalid token {id} at row {i}; restore_pre_verify failed: {rb_err:#}");
                }
                bail!("mtp_verify_argmax_rows returned invalid token {id} at row {i}");
            }
        }

        let mut accepted = vec![tokens[0]];
        let mut rejected = false;
        for i in 1..m {
            let pred = self.h_sample_id.as_slice()[i - 1] as u32;
            let force_rej = forced_reject_at == Some(i);
            if force_rej || pred != tokens[i] {
                rejected = true;
                break;
            }
            accepted.push(tokens[i]);
        }

        let last_valid_logits = if rejected {
            self.restore_verify_state(meta, backup.as_ref())?;
            for (k, &tok) in accepted.iter().enumerate() {
                if k > 0 && meta.valid && self.mtp_pos + 1 == self.seq_pos {
                    self.mtp_populate_kv_row(self.last_m - 1, tok, self.mtp_pos, self.rope_pos, task_name)?;
                    self.mtp_pos += 1;
                }
                self.forward_tokens_graphed_noread(&[tok], task_name, steer_enabled, cvec_scales, lora_scales)?;
                if k + 1 == accepted.len() {
                    if meta.valid && self.mtp_pos + 1 == self.seq_pos {
                        self.mtp_history_valid = true;
                    }
                    return Ok((accepted, self.read_last_logits()?, true));
                }
            }
            self.read_last_logits()?
        } else {
            if accepted.len() >= 2 && meta.valid && !self.game && !self.branching && !self.isolated {
                let mut kv_p = meta.mtp;
                let mut rp_p = meta.rope + 1;
                for i in 1..accepted.len() {
                    self.mtp_populate_kv_row(i - 1, accepted[i], kv_p, rp_p, task_name)?;
                    kv_p += 1;
                    rp_p += 1;
                }
                self.mtp_pos = kv_p;
                self.mtp_history_valid = self.mtp_pos + 1 == self.seq_pos;
            }
            // Read only the final accepted row (1x vocab FP32).
            let off = (accepted.len() - 1) * vocab;
            let mut out = vec![0.0f32; vocab];
            check_rt(
                unsafe {
                    crate::cuda_ffi::cudaMemcpy(
                        out.as_mut_ptr().cast(),
                        self.d_logits.as_ptr().add(off).cast(),
                        vocab * std::mem::size_of::<f32>(),
                        crate::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "mtp_verify read_accepted_logits",
            )?;
            out
        };
        Ok((accepted, last_valid_logits, rejected))
    }
}

#[cfg(not(cpu_only))]
impl Drop for Qwen4GpuRunner {
    fn drop(&mut self) {
        let _ = self.stream.sync();
        self.graph_execs = Default::default();
        self.graph_execs_iso = Default::default();
        self.graph_execs_branch = Default::default();
        self.graph_execs_mtp = [None, None, None];
        self.graph_exec_mtp_m2 = None;
    }
}

#[cfg(test)]
mod arch56_r2_cpu_tests {
    use super::*;

    #[test]
    fn classify_layer_is_q4_dominant_ignores_pruned_expert0_in_mixed_layers() {
        let bytes = crate::w4m::build_synthetic_three_tier_w4m_bytes().unwrap();
        let tmp = std::env::temp_dir().join("wife_test_is_q4_layer_mixed.w4m");
        std::fs::write(&tmp, &bytes).unwrap();
        let w4m = W4mFile::open(&tmp).unwrap();
        // Synthetic three-tier w4m has: e0=PrunedDead(0), e1=HuffQ5(31), e2=HuffQ4(30), e3=HuffQ3(32).
        // Old code checked ONLY e0 and misclassified as non-Q4 (false); scanning non-dead gives
        // q34=2 >= q5=1 -> true!
        assert!(classify_layer_is_q4_dominant(&w4m, 0));
        assert!(classify_layer_is_q4_dominant(&w4m, 1));
        assert_eq!(promoe_staging_budget_bytes(8, &[1024, 2048], false), 0);
        assert_eq!(promoe_staging_budget_bytes(8, &[1024, 2048], true), 2 * 8 * 2048);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn derive_runtime_three_tier_plan_reclassifies_unmapped_and_preserves_tier0_dead() {
        use crate::w4m::{ExpertTier, ThreeTierExpertPlan};

        // Static .w4m plan: e0=Tier0(PrunedDead), e1=Tier1(Q5), e2=Tier1(Q4), e3=Tier2(Q3).
        let static_plan = ThreeTierExpertPlan::from_grids(
            vec![vec![
                ExpertTier::PrunedDead,
                ExpertTier::VramResident,
                ExpertTier::VramResident,
                ExpertTier::PinnedRamCleanOffload,
            ]],
            vec![vec![
                WeightCodec::PrunedDead,
                WeightCodec::HuffQ5MagSign,
                WeightCodec::HuffQ4,
                WeightCodec::HuffQ3,
            ]],
        )
        .unwrap();

        // Simulate Game mode cuMemUnmap shrink: active_hot_bytes = 2048.
        // e1 sits at 0..1024 (in VRAM), e2 sits at 2048..3072 (unmapped! > active_hot_bytes),
        // e3 has offsets=None (strictly Pinned RAM). All clean experts have mirror_offsets.
        let vram_row = [None, Some(0usize), Some(2048usize), None];
        let vram_refs = [&vram_row[..]];
        let aligned_lens = vec![vec![0usize, 1024, 1024, 1024]];
        let mirror_offsets = vec![vec![None, Some(0usize), Some(512), Some(1024)]];

        let rt = derive_runtime_three_tier_plan(
            &static_plan,
            &vram_refs,
            &aligned_lens,
            &mirror_offsets,
            2048,
        )
        .unwrap();
        assert_eq!(rt.tier_of(0, 0), Some(ExpertTier::PrunedDead), "Tier-0 MUST stay dead forever");
        assert_eq!(rt.tier_of(0, 1), Some(ExpertTier::VramResident), "e1 fits in active_hot_bytes");
        assert_eq!(
            rt.tier_of(0, 2),
            Some(ExpertTier::PinnedRamCleanOffload),
            "unmapped e2 MUST demote to runtime PinnedRamCleanOffload (never illegal VRAM deref!)"
        );
        assert_eq!(
            rt.tier_of(0, 3),
            Some(ExpertTier::PinnedRamCleanOffload),
            "static Tier-2 e3 remains PinnedRamCleanOffload"
        );

        // Verify clear_banks prevents saturation across non-ProMoE M>1 steps:
        let mut planner = crate::dma_pipeline::ProMoEDoubleBufferPlanner::new(2);
        assert_eq!(planner.enqueue_mtp_lookahead(0, &[2, 3], &rt).unwrap().len(), 2);
        // Without clear_banks standby bank is full (cap=2); after non-ProMoE M>1 clear_banks it resets cleanly.
        assert!(planner.enqueue_mtp_lookahead(0, &[2], &rt).unwrap().is_empty());
        planner.clear_banks();
        assert_eq!(planner.enqueue_mtp_lookahead(0, &[2, 3], &rt).unwrap().len(), 2);
    }
}

#[cfg(all(test, not(cpu_only)))]
mod arch56_r2_gpu_tests {
    use super::*;
    use crate::cuda_ffi::{
        check_rt, init_cuda_device, qwen4_router_step_top8_ws, qwen4_sample_token_f32_enhanced,
        CudaStream, DeviceBuffer, Qwen4EnhancedSampleIo, Qwen4EnhancedSampleParams, Qwen4StepParams,
    };

    #[test]
    fn cuda_82scalar_router_temp_and_routed_scale_apply_on_gpu() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _dev = init_cuda_device(0).expect("CUDA device 0");
        let stream = CudaStream::new_non_blocking().unwrap();

        let hidden = 128usize;
        let num_experts = 8usize;
        let top_k = 4usize;
        let num_layers = 2usize;
        // Construct deterministic hidden vector and router weights so expert logits are distinct.
        let mut x_host = vec![0.0f32; hidden];
        x_host[0] = 1.0;
        let mut gate_f16 = vec![0u16; num_experts * hidden];
        for e in 0..num_experts {
            gate_f16[e * hidden] = f32_to_f16(1.0 + 0.5 * (e as f32));
        }
        let masks = vec![[0xFFu64, 0, 0, 0]; num_layers];
        let d_x = DeviceBuffer::from_slice(&x_host).unwrap();
        let d_gw = DeviceBuffer::from_slice(&gate_f16).unwrap();
        let d_masks = DeviceBuffer::from_slice(&masks).unwrap();
        let d_logits = DeviceBuffer::<f32>::alloc(num_experts).unwrap();
        let d_done = DeviceBuffer::from_slice(&[0i32]).unwrap();
        let d_ids_base = DeviceBuffer::<i32>::alloc(top_k).unwrap();
        let d_w_base = DeviceBuffer::<f32>::alloc(top_k).unwrap();
        let d_ids_cal = DeviceBuffer::<i32>::alloc(top_k).unwrap();
        let d_w_cal = DeviceBuffer::<f32>::alloc(top_k).unwrap();

        // 1. Baseline (null pointers => tau=1.0, beta=1.0)
        let sp_base = DeviceBuffer::from_slice(&[Qwen4StepParams::default()]).unwrap();
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    d_x.as_ptr(), d_gw.as_ptr(), d_masks.as_ptr().cast(), std::ptr::null(),
                    sp_base.as_ptr(), d_logits.as_ptr() as *mut f32, d_done.as_ptr() as *mut i32,
                    1, num_layers as i32, d_ids_base.as_ptr() as *mut i32, d_w_base.as_ptr() as *mut f32,
                    1, hidden as i32, num_experts as i32, top_k as i32, stream.raw(),
                )
            },
            "router base",
        )
        .unwrap();

        // 2. Calibrated (layer 1: tau_l = 0.5 sharpens distribution; beta_l = 1.75 scales routed branch!)
        let d_temp = DeviceBuffer::from_slice(&[1.0f32, 0.5f32]).unwrap();
        let d_scale = DeviceBuffer::from_slice(&[1.0f32, 1.75f32]).unwrap();
        let mut sp_c = Qwen4StepParams::default();
        sp_c.router_temp_ptr = d_temp.as_ptr() as u64;
        sp_c.routed_scale_ptr = d_scale.as_ptr() as u64;
        let sp_cal = DeviceBuffer::from_slice(&[sp_c]).unwrap();
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    d_x.as_ptr(), d_gw.as_ptr(), d_masks.as_ptr().cast(), std::ptr::null(),
                    sp_cal.as_ptr(), d_logits.as_ptr() as *mut f32, d_done.as_ptr() as *mut i32,
                    1, num_layers as i32, d_ids_cal.as_ptr() as *mut i32, d_w_cal.as_ptr() as *mut f32,
                    1, hidden as i32, num_experts as i32, top_k as i32, stream.raw(),
                )
            },
            "router calibrated",
        )
        .unwrap();
        stream.sync().unwrap();

        let w_base = d_w_base.to_vec().unwrap();
        let w_cal = d_w_cal.to_vec().unwrap();
        let sum_base: f32 = w_base.iter().sum();
        let sum_cal: f32 = w_cal.iter().sum();
        assert!((sum_base - 1.0).abs() < 1e-5, "baseline weights must sum to 1.0, got {sum_base}");
        assert!(
            (sum_cal - 1.75).abs() < 1e-4,
            "calibrated routed weights must sum to beta_l=1.75 (scaling routed branch only!), got {sum_cal}"
        );
        // tau_l = 0.5 sharpens the top-1 share relative to baseline:
        assert!(
            (w_cal[0] / sum_cal) > (w_base[0] / sum_base) + 0.05,
            "tau_l=0.5 must sharpen top-1 probability: base={} cal_norm={}",
            w_base[0] / sum_base,
            w_cal[0] / sum_cal
        );

        // 3. Verify beta_l scales routed MoE output while leaving shared_expert 100% unscaled!
        let inter = 128usize;
        let lut = crate::codec::fixed_uniform_huff_q3_lut();
        let d_lut = DeviceBuffer::from_slice(&lut).unwrap();
        let gu_q = vec![1i8; 2 * inter * hidden];
        let dn_q = vec![1i8; hidden * inter];
        let gu_sc = vec![f32_to_f16(0.1); 2 * inter * (hidden / crate::w4m::GROUP_SIZE)];
        let dn_sc = vec![f32_to_f16(0.1); hidden * (inter / crate::w4m::GROUP_SIZE)];
        let slab = crate::codec::pack_huff_q3_expert_slab(
            &gu_q,
            &gu_sc,
            &dn_q,
            &dn_sc,
            crate::codec::HuffQ3SlabMeta {
                hidden,
                inter,
                codebook_id: 0,
                residence_tier: crate::w4m::TIER_VRAM_RESIDENT,
            },
        )
        .unwrap();
        let d_slab = DeviceBuffer::from_slice(&slab).unwrap();
        let d_ptrs = DeviceBuffer::from_slice(&vec![d_slab.as_ptr() as u64; num_experts]).unwrap();
        let d_sh_g = DeviceBuffer::from_slice(&vec![0.05f32; inter * hidden]).unwrap();
        let d_sh_u = DeviceBuffer::from_slice(&vec![0.05f32; inter * hidden]).unwrap();
        let d_sh_d = DeviceBuffer::from_slice(&vec![0.05f32; hidden * inter]).unwrap();
        let d_sh_inp = DeviceBuffer::from_slice(&vec![0.25f32; hidden]).unwrap();
        let d_y_base_routed = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        let d_y_base_full = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        let d_y_beta_full = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        // Use tau_l = 1.0, beta_l = 1.75 so routed weights are exact 1.75x of base.
        let d_temp_one = DeviceBuffer::from_slice(&[1.0f32, 1.0f32]).unwrap();
        let mut sp_beta_only = Qwen4StepParams::default();
        sp_beta_only.router_temp_ptr = d_temp_one.as_ptr() as u64;
        sp_beta_only.routed_scale_ptr = d_scale.as_ptr() as u64;
        let d_sp_beta = DeviceBuffer::from_slice(&[sp_beta_only]).unwrap();
        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    d_x.as_ptr(), d_gw.as_ptr(), d_masks.as_ptr().cast(), std::ptr::null(),
                    d_sp_beta.as_ptr(), d_logits.as_ptr() as *mut f32, d_done.as_ptr() as *mut i32,
                    1, num_layers as i32, d_ids_cal.as_ptr() as *mut i32, d_w_cal.as_ptr() as *mut f32,
                    1, hidden as i32, num_experts as i32, top_k as i32, stream.raw(),
                )
            },
            "router beta_only",
        )
        .unwrap();
        for (ids_b, w_b, with_sh, out_b) in [
            (&d_ids_base, &d_w_base, false, &d_y_base_routed),
            (&d_ids_base, &d_w_base, true, &d_y_base_full),
            (&d_ids_cal, &d_w_cal, true, &d_y_beta_full),
        ] {
            check_rt(
                unsafe {
                    crate::cuda_ffi::qwen4_huff_q4_q5magsign_moe_fused(
                        d_x.as_ptr(),
                        ids_b.as_ptr(),
                        w_b.as_ptr(),
                        d_ptrs.as_ptr().cast(),
                        d_lut.as_ptr(),
                        if with_sh { d_sh_g.as_ptr() } else { std::ptr::null() },
                        if with_sh { d_sh_u.as_ptr() } else { std::ptr::null() },
                        if with_sh { d_sh_d.as_ptr() } else { std::ptr::null() },
                        if with_sh { d_sh_inp.as_ptr() } else { std::ptr::null() },
                        out_b.as_ptr() as *mut f32,
                        1, hidden as i32, inter as i32, top_k as i32, stream.raw(),
                    )
                },
                "beta_l shared independence moe",
            )
            .unwrap();
        }
        stream.sync().unwrap();
        let y_r = d_y_base_routed.to_vec().unwrap();
        let y_f = d_y_base_full.to_vec().unwrap();
        let y_b = d_y_beta_full.to_vec().unwrap();
        for i in 0..hidden {
            let shared_contrib = y_f[i] - y_r[i];
            let expected = shared_contrib + 1.75 * y_r[i];
            assert!(
                (y_b[i] - expected).abs() < 1e-4,
                "beta_l must scale routed branch by 1.75x and leave shared_expert untouched at {i}: got={} exp={expected}",
                y_b[i]
            );
        }
    }

    #[test]
    fn cuda_expert_layout_tiered_keeps_tier2_strictly_in_pinned_ram() {
        let bytes = crate::w4m::build_synthetic_three_tier_w4m_bytes().unwrap();
        let tmp = std::env::temp_dir().join("wife_test_tier2_layout_pinned_only.w4m");
        std::fs::write(&tmp, &bytes).unwrap();
        let w4m = W4mFile::open(&tmp).unwrap();
        // Synthetic w4m has: e0=Tier0(PrunedDead), e1/e2=Tier1(VramResident), e3=Tier2(PinnedRamCleanOffload).
        let tbl = crate::w4m::TaskMaskTable::from_json_with_shape(
            crate::w4m::TaskMaskFileJson {
                schema_version: 2,
                language: "ja".into(),
                task_id: "speech_ja".into(),
                layers: vec![
                    crate::w4m::LayerMaskJson { layer: 0, keep_experts: vec![1, 2, 3], expert_mass: vec![0.5, 0.3, 0.2] },
                    crate::w4m::LayerMaskJson { layer: 1, keep_experts: vec![1, 2, 3], expert_mass: vec![0.5, 0.3, 0.2] },
                ],
                ..Default::default()
            },
            1,
            2,
            4,
        )
        .unwrap();
        let plan = ActiveUnionPlan::build(&[tbl], None).unwrap();
        let layout = Qwen4GpuRunner::expert_layout_tiered(
            &w4m,
            &plan,
            None,
            64 * 1024 * 1024,
            64 * 1024 * 1024,
        )
        .unwrap();
        for l in 0..2 {
            assert!(layout.offsets[l][0].is_none() && layout.mirror_offsets[l][0].is_none(), "Tier-0 dead must never be placed");
            assert!(layout.offsets[l][1].is_some() && layout.offsets[l][2].is_some(), "Tier-1 must be placed in VRAM");
            assert!(layout.offsets[l][3].is_none(), "Tier-2 Pinned-RAM expert MUST NOT be placed in VRAM offsets");
            assert!(layout.mirror_offsets[l][3].is_some(), "Tier-2 Pinned-RAM expert MUST be placed in mirror_offsets");
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cuda_promoe_all_tier2_vram_mask_zero_shared_expert_matches_reference() {
        use crate::codec::{fixed_uniform_huff_q3_lut, pack_huff_q3_expert_slab, HuffQ3SlabMeta};
        use crate::cuda_ffi::{
            qwen4_fixed_slab_bytes, qwen4_huff_q4_q5magsign_moe_fused,
            qwen4_promoe_compute_subset_ws, qwen4_quantize_q8_1, qwen4_shared_expert_add_ws,
            PinnedMappedBuffer, Qwen4MoeWorkspace, Qwen4ProMoESubsetIo, Qwen4ProMoESubsetParams,
        };
        use crate::dma_pipeline::{
            ProMoECleanOffloadEngine, ProMoEDoubleBufferPlanner, ProMoELayerOffloadBinding,
        };
        use crate::w4m::{
            ExpertTier, ThreeTierExpertPlan, GROUP_SIZE, TIER_PINNED_RAM_CLEAN_OFFLOAD,
        };

        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _dev = init_cuda_device(0).expect("CUDA device 0");
        let stream = CudaStream::new_non_blocking().unwrap();

        let (hidden, inter, top_k) = (256usize, 256usize, 2usize);
        let lut = fixed_uniform_huff_q3_lut();
        let d_lut = DeviceBuffer::from_slice(&lut).unwrap();
        let make_slab = |val: i8| -> Vec<u8> {
            let gu_q = vec![val; 2 * inter * hidden];
            let dn_q = vec![val; hidden * inter];
            let gu_sc = vec![f32_to_f16(0.05); 2 * inter * (hidden / GROUP_SIZE)];
            let dn_sc = vec![f32_to_f16(0.05); hidden * (inter / GROUP_SIZE)];
            pack_huff_q3_expert_slab(
                &gu_q,
                &gu_sc,
                &dn_q,
                &dn_sc,
                HuffQ3SlabMeta {
                    hidden,
                    inter,
                    codebook_id: 0,
                    residence_tier: TIER_PINNED_RAM_CLEAN_OFFLOAD,
                },
            )
            .unwrap()
        };
        let slab1 = make_slab(1);
        let slab2 = make_slab(-1);
        let stride = crate::w4m::align_up_usize(slab1.len().max(slab2.len()), 256);
        let mut pinned = PinnedMappedBuffer::<u8>::alloc(2 * stride).unwrap();
        pinned.as_mut_slice()[..slab1.len()].copy_from_slice(&slab1);
        pinned.as_mut_slice()[stride..stride + slab2.len()].copy_from_slice(&slab2);
        let host_base = pinned.host_ptr() as usize;

        // Layer 0: e0=PrunedDead, e1/e2=Tier-2 Pinned-RAM ONLY -> vram_slot_mask == 0!
        let plan = ThreeTierExpertPlan::from_grids(
            vec![vec![
                ExpertTier::PrunedDead,
                ExpertTier::PinnedRamCleanOffload,
                ExpertTier::PinnedRamCleanOffload,
            ]],
            vec![vec![
                WeightCodec::PrunedDead,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
            ]],
        )
        .unwrap();
        let mut offload = ProMoECleanOffloadEngine::new(
            top_k,
            stride,
            vec![ProMoELayerOffloadBinding {
                pinned_host_ptrs: vec![0, host_base, host_base + stride],
                slab_byte_lens: vec![0, slab1.len(), slab2.len()],
                clean_offload_allowed: plan.pinned_ram_offload_masks[0],
            }],
        )
        .unwrap();
        let mut planner = ProMoEDoubleBufferPlanner::new(top_k);
        let top_ids = [1i32, 2];
        let weights = [0.6f32, 0.4];
        let sched = planner.plan_layer_overlap(0, &top_ids, &plan, stride).unwrap();
        assert_eq!(sched.vram_slot_mask, 0, "all Top-K must be Tier-2");
        assert_eq!(sched.offload_slot_mask, 0b11);

        let x_host: Vec<f32> = (0..hidden).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let d_x = DeviceBuffer::from_slice(&x_host).unwrap();
        let d_w = DeviceBuffer::from_slice(&weights).unwrap();
        // Construct real Q6_K shared expert matrices (sh_q6 == 1) so `qwen4_shared_expert_add_ws`
        // takes the exact `__dp4a` kernel path that reads `ws.x_q8`!
        let make_q6k = |rows: usize, cols: usize, scale_f32: f32| -> (Vec<u8>, Vec<f32>) {
            let n_blocks = rows * (cols / 256);
            let mut raw = vec![0u8; n_blocks * 210];
            let d_bits = f32_to_f16(scale_f32).to_le_bytes();
            for b in 0..n_blocks {
                let blk = &mut raw[b * 210..(b + 1) * 210];
                blk[..128].fill(0x11); // low nibbles = 1
                blk[128..192].fill(0xAA); // high 2-bits = 2 -> q = (1 | 32) - 32 = +1
                blk[192..208].fill(1u8); // int8 scale = +1
                blk[208] = d_bits[0];
                blk[209] = d_bits[1];
            }
            let mut f32_ref = vec![0.0f32; rows * cols];
            decode_q6_k_blocks(&raw, &mut f32_ref);
            (raw, f32_ref)
        };
        let (sh_g_q6, sh_g_f32) = make_q6k(inter, hidden, 0.04);
        let (sh_u_q6, sh_u_f32) = make_q6k(inter, hidden, 0.03);
        let (sh_d_q6, sh_d_f32) = make_q6k(hidden, inter, 0.02);
        let d_sh_g_q6 = DeviceBuffer::from_slice(&sh_g_q6).unwrap();
        let d_sh_u_q6 = DeviceBuffer::from_slice(&sh_u_q6).unwrap();
        let d_sh_d_q6 = DeviceBuffer::from_slice(&sh_d_q6).unwrap();
        let d_sh_g = DeviceBuffer::from_slice(&sh_g_f32).unwrap();
        let d_sh_u = DeviceBuffer::from_slice(&sh_u_f32).unwrap();
        let d_sh_d = DeviceBuffer::from_slice(&sh_d_f32).unwrap();
        let d_sh_inp = DeviceBuffer::from_slice(&vec![0.2f32; hidden]).unwrap();

        // Deliberately poison d_x_q8 with garbage bytes to catch any missing pre-Phase-2 quantize!
        let d_x_q8 = DeviceBuffer::from_slice(&vec![0x7Fu8; (hidden / 32) * 40]).unwrap();
        let d_h_q8 = DeviceBuffer::<u8>::alloc(top_k * (inter / 32) * 40).unwrap();
        let fixed_q3_bytes = unsafe { qwen4_fixed_slab_bytes(42, hidden as i32, inter as i32) };
        let d_unpack = DeviceBuffer::<u8>::alloc(top_k * fixed_q3_bytes).unwrap();
        let d_sh_gate = DeviceBuffer::<f32>::alloc(inter).unwrap();
        let d_sh_up = DeviceBuffer::<f32>::alloc(inter).unwrap();
        let d_sh_scale = DeviceBuffer::<f32>::alloc(1).unwrap();
        let mut d_y = DeviceBuffer::<f32>::alloc(hidden).unwrap();

        // Phase 1: Async H2D Tier-2 slabs
        let dma_pairs: Vec<(usize, u16)> = sched
            .pinned_dma_slots
            .iter()
            .map(|t| (t.staging_slot, t.expert_id))
            .collect();
        let _ = offload.submit_tier2_async_h2d(0, sched.bank, &dma_pairs).unwrap();
        let eff_ptrs: Vec<u64> = sched
            .pinned_dma_slots
            .iter()
            .map(|t| offload.staged_slot_ptr(t.bank, t.staging_slot).unwrap() as u64)
            .collect();
        let d_eff_ptrs = DeviceBuffer::from_slice(&eff_ptrs).unwrap();

        // Unconditional pre-Phase-2 quantization overwrites poisoned d_x_q8 BEFORE shared_expert!
        check_rt(
            unsafe {
                qwen4_quantize_q8_1(
                    d_x.as_ptr(),
                    d_x_q8.as_ptr() as *mut std::ffi::c_void,
                    (hidden >> 5) as i32,
                    1,
                    stream.raw(),
                )
            },
            "pre-phase2 quantize_q8_1",
        )
        .unwrap();
        d_y.zero_async(&stream).unwrap();

        let ws = Qwen4MoeWorkspace {
            h_act: std::ptr::null_mut(),
            y_tmp: std::ptr::null_mut(),
            sh_gate: d_sh_gate.as_ptr() as *mut f32,
            sh_up: d_sh_up.as_ptr() as *mut f32,
            sh_scale: d_sh_scale.as_ptr() as *mut f32,
            router_logits: std::ptr::null_mut(),
            staging_base: std::ptr::null_mut(),
            staging_stride: 0,
            host_base: 0,
            host_end: 0,
            all_slab_sizes: std::ptr::null(),
            effective_ptrs: std::ptr::null_mut(),
            num_experts: 3,
            x_q8: d_x_q8.as_ptr() as *mut std::ffi::c_void,
            h_q8: d_h_q8.as_ptr() as *mut std::ffi::c_void,
            unpack_scratch: d_unpack.as_ptr() as *mut u8,
            unpack_stride: fixed_q3_bytes,
        };
        check_rt(
            unsafe {
                qwen4_shared_expert_add_ws(
                    d_x.as_ptr(),
                    d_sh_g_q6.as_ptr().cast(), 1,
                    d_sh_u_q6.as_ptr().cast(), 1,
                    d_sh_d_q6.as_ptr().cast(), 1,
                    d_sh_inp.as_ptr(),
                    d_y.as_mut_ptr(),
                    ws, 1, hidden as i32, inter as i32, stream.raw(),
                )
            },
            "phase2 shared_expert",
        )
        .unwrap();
        for &bank in &sched.wait_banks {
            offload.wait_bank_on_compute(bank, &stream).unwrap();
        }
        check_rt(
            unsafe {
                qwen4_promoe_compute_subset_ws(
                    Qwen4ProMoESubsetIo {
                        x: d_x.as_ptr(),
                        top_weights: d_w.as_ptr(),
                        eff_ptrs: d_eff_ptrs.as_ptr().cast(),
                        codebooks_lut: d_lut.as_ptr(),
                        y_out: d_y.as_mut_ptr(),
                    },
                    ws,
                    Qwen4ProMoESubsetParams {
                        slot_mask: sched.offload_slot_mask,
                        unpack_first: 1,
                        overwrite: 0,
                        quantize_x: 0,
                        hidden: hidden as i32,
                        inter: inter as i32,
                        top_k: top_k as i32,
                    },
                    stream.raw(),
                )
            },
            "phase3 tier2 all-offload",
        )
        .unwrap();
        for &bank in &sched.wait_banks {
            offload.record_bank_consumed(bank, &stream).unwrap();
        }

        // Reference single-pass FP32 HuffQ3 + Shared Expert
        let d_s1 = DeviceBuffer::from_slice(&slab1).unwrap();
        let d_s2 = DeviceBuffer::from_slice(&slab2).unwrap();
        let d_ref_ptrs = DeviceBuffer::from_slice(&[0u64, d_s1.as_ptr() as u64, d_s2.as_ptr() as u64]).unwrap();
        let d_top_ids = DeviceBuffer::from_slice(&top_ids).unwrap();
        let mut d_y_ref = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        check_rt(
            unsafe {
                qwen4_huff_q4_q5magsign_moe_fused(
                    d_x.as_ptr(),
                    d_top_ids.as_ptr(),
                    d_w.as_ptr(),
                    d_ref_ptrs.as_ptr().cast(),
                    d_lut.as_ptr(),
                    d_sh_g.as_ptr(),
                    d_sh_u.as_ptr(),
                    d_sh_d.as_ptr(),
                    d_sh_inp.as_ptr(),
                    d_y_ref.as_mut_ptr(),
                    1, hidden as i32, inter as i32, top_k as i32, stream.raw(),
                )
            },
            "reference all-tier2 + shared",
        )
        .unwrap();
        stream.sync().unwrap();

        let y_got = d_y.to_vec().unwrap();
        let y_ref = d_y_ref.to_vec().unwrap();
        let mut max_diff = 0.0f32;
        let mut max_ref = 1e-6f32;
        for (&a, &b) in y_got.iter().zip(&y_ref) {
            assert!(a.is_finite() && b.is_finite());
            max_diff = max_diff.max((a - b).abs());
            max_ref = max_ref.max(b.abs());
        }
        let rel_err = max_diff / max_ref;
        assert!(
            rel_err < 0.02,
            "all-Tier-2 (vram_slot_mask==0) + shared_expert diverged: max_diff={max_diff}, rel_err={rel_err}"
        );
    }

    #[test]
    fn cuda_enhanced_sampler_matches_cpu_min_p_edt_dry_and_latb() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _dev = init_cuda_device(0).expect("CUDA device 0");
        let stream = CudaStream::new_non_blocking().unwrap();

        let vocab = 128usize;
        let mut logits = vec![-2.0f32; vocab];
        logits[3] = 5.0;
        logits[7] = 4.6;
        logits[11] = 5.4; // foreign token leading by +0.4 (< margin 3.0) -> suppressed when LATB active!
        logits[19] = 0.2; // weak tail -> cut by Min-P = 0.05!

        let latb = crate::sampler::AdaptiveLatbBias::new(vec![1u64 << 11, 0], 3.0, -8.0);
        let mut ext = crate::sampler::EnhancedSamplingConfig::from_base(
            crate::sampler::SamplingConfig {
                temperature: 0.8,
                top_k: 16,
                top_p: 0.95,
                dry_multiplier: 0.0,
                ..Default::default()
            },
        );
        ext.min_p = 0.05;
        ext.edt = Some(crate::sampler::EdtConfig::default());
        ext.latb = Some(latb.clone());

        let d_logits = DeviceBuffer::from_slice(&logits).unwrap();
        let d_latb = DeviceBuffer::from_slice(&latb.foreign_token_bits).unwrap();
        let d_out = DeviceBuffer::<i32>::alloc(1).unwrap();
        let d_scratch = DeviceBuffer::<u32>::alloc(SAMPLE_WORDS).unwrap();

        for &latb_active in &[true, false] {
            let cfg_case = ext.with_latb_active(latb_active);
            let cpu_probs =
                crate::sampler::distribution_from_logits_enhanced(&logits, &cfg_case, &[], None)
                    .unwrap();
            for &u in &[0.01f32, 0.25, 0.55, 0.90] {
                let mut acc = 0.0f32;
                let mut cpu_pick = cpu_probs.last().unwrap().0;
                for &(id, p) in &cpu_probs {
                    acc += p;
                    if u <= acc {
                        cpu_pick = id;
                        break;
                    }
                }
                let edt = cfg_case.edt.unwrap();
                check_rt(
                    unsafe {
                        qwen4_sample_token_f32_enhanced(
                            Qwen4EnhancedSampleIo {
                                logits: d_logits.as_ptr(),
                                allowed_mask: std::ptr::null(),
                                history_mask: std::ptr::null(),
                                latb_foreign_mask: if latb_active {
                                    d_latb.as_ptr()
                                } else {
                                    std::ptr::null()
                                },
                                dry_ids: std::ptr::null(),
                                dry_vals: std::ptr::null(),
                                out_id: d_out.as_ptr() as *mut i32,
                                scratch_u32: d_scratch.as_ptr() as *mut u32,
                            },
                            Qwen4EnhancedSampleParams {
                                vocab: vocab as i32,
                                dry_count: 0,
                                top_k: cfg_case.base.top_k as i32,
                                edt_enabled: 1,
                                presence_penalty: 0.0,
                                repeat_penalty: 1.0,
                                latb_confidence_margin: latb.confidence_margin,
                                latb_soft_penalty: latb.soft_penalty,
                                temperature: cfg_case.base.temperature,
                                min_p: cfg_case.min_p,
                                top_p: cfg_case.base.top_p,
                                edt_min_temp: edt.min_temp,
                                edt_max_temp: edt.max_temp,
                                edt_low_entropy: edt.low_entropy,
                                edt_high_entropy: edt.high_entropy,
                                rand_u: u,
                            },
                            stream.raw(),
                        )
                    },
                    "qwen4_sample_token_f32_enhanced",
                )
                .unwrap();
                stream.sync().unwrap();
                let gpu_pick = d_out.to_vec().unwrap()[0] as u32;
                assert_eq!(
                    gpu_pick, cpu_pick,
                    "GPU enhanced sampler mismatch (latb_active={latb_active}, u={u})"
                );
            }
        }
    }

    #[test]
    fn all_assigned_experts_resident_checks_exact_vram_prefix() {
        let offsets = [
            vec![Some(0usize), Some(1024), None],
            vec![Some(2048usize), Some(3072), None],
        ];
        let lens = vec![vec![1024, 1024, 0], vec![1024, 1024, 0]];
        // Every assigned expert fits inside 4096 bytes -> resident even in non-nested Game Mode.
        assert!(all_assigned_experts_resident(
            offsets.iter().map(Vec::as_slice),
            &lens,
            4096
        ));
        // If active_hot_bytes trims the last expert -> false (offload needed).
        assert!(!all_assigned_experts_resident(
            offsets.iter().map(Vec::as_slice),
            &lens,
            3072
        ));
        // Empty assignment returns false.
        let empty_lens = vec![vec![0, 0, 0]];
        assert!(!all_assigned_experts_resident(
            [&offsets[0][..]].into_iter(),
            &empty_lens,
            4096
        ));
    }

    #[test]
    fn game_mode_excludes_disabled_mtp_layer_from_residency_and_tier2_detection() {
        // 40 trunk layers fully resident in [0..game_hot_bytes), plus 1 blk.40 MTP layer
        // placed at >= game_hot_bytes (the exact layout produced by expert_layout_tiered).
        let num_trunk = 40usize;
        let num_total = 41usize;
        let num_experts = 4usize;
        let slab = 1024usize;
        let mut offsets = Vec::with_capacity(num_total);
        let mut lens = Vec::with_capacity(num_total);
        let mut mirror_offsets = Vec::with_capacity(num_total);
        let mut cursor = 0usize;
        for _ in 0..num_trunk {
            offsets.push(vec![Some(cursor), Some(cursor + slab), None, None]);
            lens.push(vec![slab, slab, 0, 0]);
            mirror_offsets.push(vec![Some(cursor), Some(cursor + slab), None, None]);
            cursor += 2 * slab;
        }
        let game_hot_bytes = cursor;
        // blk.40 MTP starts at game_hot_bytes (outside Game VRAM mapping).
        offsets.push(vec![Some(game_hot_bytes), Some(game_hot_bytes + slab), None, None]);
        lens.push(vec![slab, slab, 0, 0]);
        mirror_offsets.push(vec![Some(game_hot_bytes), Some(game_hot_bytes + slab), None, None]);

        // Trunk-only (Game Mode) is 100% VRAM resident, whereas 41-layer (Daily) is not at game_hot_bytes.
        assert!(all_assigned_experts_resident(
            offsets[..num_trunk].iter().map(Vec::as_slice),
            &lens,
            game_hot_bytes
        ));
        assert!(!all_assigned_experts_resident(
            offsets.iter().map(Vec::as_slice),
            &lens,
            game_hot_bytes
        ));

        // Build static 3-tier plan with all assigned experts as VramResident, then derive runtime plan at game_hot_bytes.
        let mut tiers = vec![vec![crate::w4m::ExpertTier::PrunedDead; num_experts]; num_total];
        let mut codecs = vec![vec![WeightCodec::PrunedDead; num_experts]; num_total];
        for l in 0..num_total {
            tiers[l][0] = crate::w4m::ExpertTier::VramResident;
            tiers[l][1] = crate::w4m::ExpertTier::VramResident;
            codecs[l][0] = WeightCodec::HuffQ4;
            codecs[l][1] = WeightCodec::HuffQ4;
        }
        let static_plan = crate::w4m::ThreeTierExpertPlan::from_grids(tiers, codecs).unwrap();
        let vram_refs: Vec<&[Option<usize>]> = offsets.iter().map(Vec::as_slice).collect();
        let rt_plan = derive_runtime_three_tier_plan(
            &static_plan,
            &vram_refs,
            &lens,
            &mirror_offsets,
            game_hot_bytes,
        )
        .unwrap();

        // Layer 40 became PinnedRamCleanOffload at game_hot_bytes, but Game Mode (active_layers=40)
        // must report has_tier2 == false while Daily Mode (active_layers=41) reports has_tier2 == true.
        assert!(!plan_has_active_tier2(&rt_plan, &mirror_offsets, num_trunk));
        assert!(plan_has_active_tier2(&rt_plan, &mirror_offsets, num_total));
    }
}
