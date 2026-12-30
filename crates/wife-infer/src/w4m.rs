//! `.w4m` v2 container structs, mmap reader, 41-layer mask union planner,
//! and exact `uint64` PLE 2-gram / 3-gram 16-head hashing.
//!
//! Byte-for-byte aligned with `WifeBrain/tools/qwen4_engine/w4m_format.py`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

pub const W4M_MAGIC: [u8; 4] = *b"W4M\0";
pub const W4LORA_MAGIC: [u8; 4] = *b"W4L\0";
pub const W4CV_MAGIC: [u8; 4] = *b"W4C\0";
pub const W4M_FORMAT_VERSION_V1: u32 = 1;
pub const W4M_FORMAT_VERSION: u32 = 2;
pub const ARCH_ID_QWEN4_35B_A3B: u32 = 1;

pub const FLAG_HAS_VISION: u32 = 1 << 0;
pub const FLAG_HAS_MTP: u32 = 1 << 1;
pub const FLAG_INLINE_PLE: u32 = 1 << 2;
pub const FLAG_MIXED_PRECISION_EXPERTS: u32 = 1 << 3;
pub const FLAG_HAS_TIER_METADATA: u32 = 1 << 4;

pub const TIER_PRUNED_DEAD: u8 = 0;
pub const TIER_VRAM_RESIDENT: u8 = 1;
pub const TIER_PINNED_RAM_CLEAN_OFFLOAD: u8 = 2;

pub const TENSOR_FLAG_NORM_FOLDED_PLUS_ONE: u32 = 1 << 0;
pub const TENSOR_FLAG_VISION_SECTION: u32 = 1 << 1;

pub const LORA_FLAG_FP32_WEIGHTS: u32 = 1 << 0;

pub const PAGE_ALIGN: u64 = 4096;
pub const SLAB_STRIDE_ALIGN: u32 = 256;
pub const QUANT_GUARD_BYTES: usize = 16;
pub const GROUP_SIZE: usize = 128;

pub const HUFF_MAX_LEN: usize = 7;
pub const HUFF_LUT_SIZE: usize = 1 << HUFF_MAX_LEN; // 128B

/// Reference defaults used only when external schemas/tests do not supply an opened `W4mHeader`.
/// Production runtime paths resolve exact layer counts, expert counts, and token IDs dynamically
/// from `W4mHeader` and `config_json`.
pub const NUM_TRUNK_LAYERS: usize = 40;
pub const NUM_TOTAL_MOE_LAYERS: usize = 41; // 40 trunk + blk.40 MTP
pub const DEFAULT_NUM_EXPERTS: usize = 256;
pub const DEFAULT_TOP_K: usize = 8;
pub const DEFAULT_HIDDEN_SIZE: usize = 2048;
pub const DEFAULT_MOE_INTERMEDIATE: usize = 512;
pub const DEFAULT_VOCAB_SIZE: usize = 248_320;
pub const DEFAULT_PLE_EOS_TOKEN_ID: u32 = 248_044;
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 248_056;
pub const DEFAULT_PLE_NGRAM_SIZE: usize = 3;
pub const DEFAULT_PLE_HEADS_PER_NGRAM: usize = 8;
pub const DEFAULT_PLE_HEADS: usize = (DEFAULT_PLE_NGRAM_SIZE - 1) * DEFAULT_PLE_HEADS_PER_NGRAM; // 16
pub const DEFAULT_TOTAL_L1_CAP: f32 = 7.5;

#[inline]
pub fn align_up_u64(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

#[inline]
pub fn align_up_usize(value: usize, alignment: usize) -> usize {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

/// Three-tier expert residency classification aligned with Python `w4m_format.py`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertTier {
    /// Permanently pruned by behavioral contrast (0-bit).
    /// HARD INVARIANT: never loaded to VRAM, never placed in Pinned RAM, never fetched.
    PrunedDead = 0,
    /// Hot clean experts resident in GPU VRAM (mixed precision HuffQ3/HuffQ4/HuffQ5MagSign).
    VramResident = 1,
    /// Clean active experts outside VRAM budget (`Clean_Active \ VRAM_Resident`),
    /// held as HuffQ3 in host Pinned RAM for async PCIe 4.0 DMA offload.
    PinnedRamCleanOffload = 2,
}

impl ExpertTier {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::PrunedDead),
            1 => Ok(Self::VramResident),
            2 => Ok(Self::PinnedRamCleanOffload),
            other => bail!("invalid ExpertTier value: {other}"),
        }
    }

    #[inline]
    pub fn is_pruned_dead(self) -> bool {
        self == Self::PrunedDead
    }

    #[inline]
    pub fn is_pinned_ram_offload(self) -> bool {
        self == Self::PinnedRamCleanOffload
    }
}

/// Exact `WeightCodec` enum matching `w4m_format.py`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightCodec {
    PrunedDead = 0,
    Fp16 = 1,
    Bf16 = 2,
    Fp32 = 3,
    Q8_0 = 10,
    Q6K = 11,
    // Reserved retired codec IDs; do not reuse.
    MarlinW4 = 20,
    MarlinW5 = 21,
    HuffQ4 = 30,
    HuffQ5MagSign = 31,
    HuffQ3 = 32,
    FixedQ4 = 40,
    FixedQ5 = 41,
    FixedQ3 = 42,
}

impl WeightCodec {
    pub(crate) fn dense_block(self) -> Option<(usize, usize)> {
        use crate::codec::{Q6_K_BLOCK_BYTES, Q6_K_BLOCK_SIZE, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE};
        match self {
            Self::Fp16 | Self::Bf16 => Some((1, 2)),
            Self::Fp32 => Some((1, 4)),
            Self::Q6K => Some((Q6_K_BLOCK_SIZE, Q6_K_BLOCK_BYTES)),
            Self::Q8_0 => Some((Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES)),
            _ => None,
        }
    }

    pub fn from_u16(v: u16) -> Result<Self> {
        match v {
            0 => Ok(Self::PrunedDead),
            1 => Ok(Self::Fp16),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::Fp32),
            10 => Ok(Self::Q8_0),
            11 => Ok(Self::Q6K),
            20 => Ok(Self::MarlinW4),
            21 => Ok(Self::MarlinW5),
            30 => Ok(Self::HuffQ4),
            31 => Ok(Self::HuffQ5MagSign),
            32 => Ok(Self::HuffQ3),
            40 => Ok(Self::FixedQ4),
            41 => Ok(Self::FixedQ5),
            42 => Ok(Self::FixedQ3),
            other => bail!("unknown WeightCodec id: {other}"),
        }
    }

    #[inline]
    pub fn is_retired(self) -> bool {
        matches!(self, Self::MarlinW4 | Self::MarlinW5)
    }

    #[inline]
    pub fn is_expert_compressed(self) -> bool {
        matches!(
            self,
            Self::HuffQ4 | Self::HuffQ5MagSign | Self::HuffQ3
        )
    }

    #[inline]
    pub fn is_expert_fixed(self) -> bool {
        matches!(self, Self::FixedQ4 | Self::FixedQ5 | Self::FixedQ3)
    }
}

/// Exact 512-byte `.w4m` v2 header (`<4s13I3Q16Q16Q11Q32s56s`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W4mHeader {
    pub magic: [u8; 4],
    pub format_version: u32,
    pub arch_id: u32,
    pub flags: u32,
    pub num_layers: u32,
    pub num_total_moe_layers: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub hidden_size: u32,
    pub moe_intermediate: u32,
    pub vocab_size: u32,
    pub ple_eos_token_id: u32,
    pub image_token_id: u32,
    pub _pad0: u32,
    pub ple_multipliers: [u64; 3],
    pub ple_head_offsets: [u64; 16],
    pub ple_head_vocab_sizes: [u64; 16],
    pub config_offset: u64,
    pub config_bytes: u64,
    pub tensor_dir_offset: u64,
    pub tensor_dir_count: u64,
    pub expert_index_offset: u64,
    pub layer_max_slab_offset: u64,
    pub codebook_offset: u64,
    pub codebook_bytes: u64,
    pub ple_offset: u64,
    pub ple_bytes: u64,
    pub total_file_bytes: u64,
    pub header_blake3: [u8; 32],
    pub _reserved: [u8; 56],
}

/// Exact 144-byte tensor directory entry (`<96sQQ4IHHIII`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TensorDesc {
    pub name: [u8; 96],
    pub file_offset: u64,
    pub byte_len: u64,
    pub shape: [u32; 4],
    pub codec: u16,
    pub ndim: u16,
    pub flags: u32,
    pub crc32: u32,
    pub _pad: u32,
}

impl TensorDesc {
    pub fn name_str(&self) -> Result<&str> {
        let nul = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..nul]).context("invalid UTF-8 in TensorDesc.name")
    }

    pub fn dims(&self) -> &[u32] {
        let n = (self.ndim as usize).min(4);
        &self.shape[..n]
    }
}

/// Exact 24-byte routed expert slab index entry (`<HHHHQII`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ExpertSlabEntry {
    pub layer: u16,
    pub expert_id: u16,
    pub codec: u16,
    pub codebook_id: u16,
    pub file_offset: u64,
    pub byte_len: u32,
    pub slab_crc32: u32,
}

/// Exact 64-byte micro-header at the start of every `ExpertSlab` (`<10IHH5I`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ExpertSlabHeader {
    pub gate_up_scales_off: u32,
    pub gate_up_tile_offs_off: u32,
    pub gate_up_huff_off: u32,
    pub gate_up_sign_off: u32,
    pub down_scales_off: u32,
    pub down_tile_offs_off: u32,
    pub down_huff_off: u32,
    pub down_sign_off: u32,
    pub gate_up_words: u32,
    pub down_words: u32,
    pub codebook_id: u16,
    pub codec: u16,
    pub _reserved: [u32; 5],
}

impl ExpertSlabHeader {
    /// Residence tier stored at byte offset 44 (`_reserved[0]`):
    /// `1 = VramResident`, `2 = PinnedRamCleanOffload`, `0 = unset (legacy)`.
    #[inline]
    pub fn residence_tier(&self) -> u8 {
        self._reserved[0] as u8
    }
}

/// Optional BLAKE3-protected three-tier metadata stored under `config_json["w4m_v2_three_tier"]`.
/// Bitmask rows use flexible `Vec<u64>` (`ceil(num_experts / 64)` words, `<= 4`) so both
/// 256-expert production artifacts (`[u64; 4]`) and smaller synthetic test fixtures (`E <= 192`)
/// match Python `w4m_format.py::bool_matrix_to_bitmasks` identically.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct W4mThreeTierConfig {
    pub schema_version: u32,
    #[serde(default)]
    pub pruned_dead_mask: Vec<Vec<u64>>,
    #[serde(default)]
    pub vram_resident_mask: Vec<Vec<u64>>,
    #[serde(default)]
    pub pinned_ram_offload_mask: Vec<Vec<u64>>,
    #[serde(default)]
    pub per_expert_tier: Vec<Vec<u8>>,
    #[serde(default)]
    pub per_expert_codec: Vec<Vec<u16>>,
}

/// Normalize flexible `Vec<Vec<u64>>` bitmasks (`ceil(E/64)..=4` words per layer) into `[u64; 4]`.
fn normalize_flex_bitmasks(
    rows: &[Vec<u64>],
    num_layers: usize,
    num_experts: usize,
    field_name: &str,
) -> Result<Vec<[u64; 4]>> {
    if rows.len() != num_layers {
        bail!("{field_name} layer len {} != expected {num_layers}", rows.len());
    }
    let min_words = num_experts.div_ceil(64).max(1);
    let mut out = vec![[0u64; 4]; num_layers];
    for (l, row) in rows.iter().enumerate() {
        if row.len() < min_words || row.len() > 4 {
            bail!(
                "{field_name} layer {l} word count {} outside [{min_words}..=4] for num_experts={num_experts}",
                row.len()
            );
        }
        for (w, &bits) in row.iter().enumerate() {
            out[l][w] = bits;
        }
        // Reject any stray bits set at expert index >= num_experts.
        for e in num_experts..256 {
            if bit_is_set(&out[l], e) {
                bail!("{field_name} layer {l} sets out-of-range expert bit {e} >= {num_experts}");
            }
        }
    }
    Ok(out)
}

/// Partition of a layer's Top-K routed experts for ProMoE out-of-order overlap execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProMoERoutePartition {
    /// `(slot_idx, expert_id)` entries already resident in GPU VRAM (Tier 1).
    pub vram_resident_slots: Vec<(usize, u16)>,
    /// `(slot_idx, expert_id)` entries residing in clean Pinned RAM offload pool (Tier 2).
    pub pinned_offload_slots: Vec<(usize, u16)>,
    /// Bitmask of Top-K slots (`0..top_k`) belonging to Tier 1.
    pub vram_slot_mask: u32,
    /// Bitmask of Top-K slots (`0..top_k`) belonging to Tier 2.
    pub offload_slot_mask: u32,
}

/// Validated three-tier expert placement table enforcing hard Tier-0 isolation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreeTierExpertPlan {
    pub num_layers: usize,
    pub num_experts: usize,
    pub tiers: Vec<Vec<ExpertTier>>,
    pub codecs: Vec<Vec<WeightCodec>>,
    pub pruned_dead_masks: Vec<[u64; 4]>,
    pub vram_resident_masks: Vec<[u64; 4]>,
    pub pinned_ram_offload_masks: Vec<[u64; 4]>,
}

#[inline]
fn bit_is_set(mask: &[u64; 4], idx: usize) -> bool {
    let w = idx >> 6;
    w < 4 && ((mask[w] >> (idx & 63)) & 1) != 0
}

#[inline]
fn set_bit(mask: &mut [u64; 4], idx: usize) {
    let w = idx >> 6;
    if w < 4 {
        mask[w] |= 1u64 << (idx & 63);
    }
}

impl ThreeTierExpertPlan {
    /// Construct and validate a three-tier plan from per-layer `ExpertTier` and `WeightCodec` grids.
    pub fn from_grids(
        tiers: Vec<Vec<ExpertTier>>,
        codecs: Vec<Vec<WeightCodec>>,
    ) -> Result<Self> {
        let num_layers = tiers.len();
        if num_layers == 0 || codecs.len() != num_layers {
            bail!("ThreeTierExpertPlan grid layer mismatch");
        }
        let num_experts = tiers[0].len();
        if num_experts == 0 || num_experts > 256 {
            bail!("ThreeTierExpertPlan invalid expert count {num_experts}");
        }
        let mut pruned_dead_masks = vec![[0u64; 4]; num_layers];
        let mut vram_resident_masks = vec![[0u64; 4]; num_layers];
        let mut pinned_ram_offload_masks = vec![[0u64; 4]; num_layers];

        for l in 0..num_layers {
            if tiers[l].len() != num_experts || codecs[l].len() != num_experts {
                bail!("ThreeTierExpertPlan ragged layer {l}");
            }
            for e in 0..num_experts {
                match tiers[l][e] {
                    ExpertTier::PrunedDead => {
                        set_bit(&mut pruned_dead_masks[l], e);
                    }
                    ExpertTier::VramResident => {
                        if codecs[l][e] == WeightCodec::PrunedDead {
                            bail!("Tier-1 VRAM expert ({l}, {e}) cannot use PrunedDead codec");
                        }
                        if codecs[l][e].is_retired() {
                            bail!(
                                "Tier-1 VRAM expert ({l}, {e}) uses unsupported retired codec {:?}",
                                codecs[l][e]
                            );
                        }
                        set_bit(&mut vram_resident_masks[l], e);
                    }
                    ExpertTier::PinnedRamCleanOffload => {
                        if codecs[l][e] == WeightCodec::PrunedDead {
                            bail!("Tier-2 Pinned-RAM expert ({l}, {e}) cannot use PrunedDead codec");
                        }
                        if codecs[l][e].is_retired() {
                            bail!(
                                "Tier-2 Pinned-RAM expert ({l}, {e}) uses unsupported retired codec {:?}",
                                codecs[l][e]
                            );
                        }
                        set_bit(&mut pinned_ram_offload_masks[l], e);
                    }
                }
            }
        }
        let plan = Self {
            num_layers,
            num_experts,
            tiers,
            codecs,
            pruned_dead_masks,
            vram_resident_masks,
            pinned_ram_offload_masks,
        };
        plan.validate()?;
        Ok(plan)
    }

    /// Build a three-tier plan from a serialized `W4mThreeTierConfig` and validate all masks.
    pub fn from_config(
        cfg: &W4mThreeTierConfig,
        num_layers: usize,
        num_experts: usize,
    ) -> Result<Self> {
        if cfg.schema_version != 2 {
            bail!(
                "unsupported w4m_v2_three_tier schema_version {} (expected 2)",
                cfg.schema_version
            );
        }
        if cfg.per_expert_tier.len() != num_layers || cfg.per_expert_codec.len() != num_layers {
            bail!(
                "w4m_v2_three_tier layer count mismatch: tiers={}, codecs={}, expected={num_layers}",
                cfg.per_expert_tier.len(),
                cfg.per_expert_codec.len()
            );
        }
        let mut tiers = Vec::with_capacity(num_layers);
        let mut codecs = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if cfg.per_expert_tier[l].len() != num_experts
                || cfg.per_expert_codec[l].len() != num_experts
            {
                bail!("w4m_v2_three_tier expert count mismatch at layer {l}");
            }
            let row_t = cfg.per_expert_tier[l]
                .iter()
                .map(|&v| ExpertTier::from_u8(v))
                .collect::<Result<Vec<_>>>()?;
            let row_c = cfg.per_expert_codec[l]
                .iter()
                .map(|&v| WeightCodec::from_u16(v))
                .collect::<Result<Vec<_>>>()?;
            tiers.push(row_t);
            codecs.push(row_c);
        }
        let plan = Self::from_grids(tiers, codecs)?;
        if !cfg.pruned_dead_mask.is_empty() {
            let norm = normalize_flex_bitmasks(
                &cfg.pruned_dead_mask,
                num_layers,
                num_experts,
                "w4m_v2_three_tier.pruned_dead_mask",
            )?;
            if norm != plan.pruned_dead_masks {
                bail!("w4m_v2_three_tier pruned_dead_mask disagrees with per_expert_tier");
            }
        }
        if !cfg.vram_resident_mask.is_empty() {
            let norm = normalize_flex_bitmasks(
                &cfg.vram_resident_mask,
                num_layers,
                num_experts,
                "w4m_v2_three_tier.vram_resident_mask",
            )?;
            if norm != plan.vram_resident_masks {
                bail!("w4m_v2_three_tier vram_resident_mask disagrees with per_expert_tier");
            }
        }
        if !cfg.pinned_ram_offload_mask.is_empty() {
            let norm = normalize_flex_bitmasks(
                &cfg.pinned_ram_offload_mask,
                num_layers,
                num_experts,
                "w4m_v2_three_tier.pinned_ram_offload_mask",
            )?;
            if norm != plan.pinned_ram_offload_masks {
                bail!("w4m_v2_three_tier pinned_ram_offload_mask disagrees with per_expert_tier");
            }
        }
        Ok(plan)
    }

    /// Derive a three-tier plan from `(clean_active_plan, vram_resident_plan)` plus optional
    /// explicit Tier-0 dead bitmasks. Strictly enforces `Tier2 = Clean_Active \ VRAM_Resident`
    /// and guarantees zero overlap with `Tier0`.
    pub fn from_clean_and_vram_plans(
        clean_active: &ActiveUnionPlan,
        vram_resident: &ActiveUnionPlan,
        explicit_pruned_dead: Option<&[[u64; 4]]>,
    ) -> Result<Self> {
        let num_layers = clean_active.num_layers;
        let num_experts = clean_active.num_experts;
        if vram_resident.num_layers != num_layers || vram_resident.num_experts != num_experts {
            bail!("three-tier plan shape mismatch between clean_active and vram_resident");
        }
        if let Some(dead) = explicit_pruned_dead {
            if dead.len() != num_layers {
                bail!("explicit_pruned_dead layer len {} != {num_layers}", dead.len());
            }
        }
        let mut tiers = vec![vec![ExpertTier::PrunedDead; num_experts]; num_layers];
        let mut codecs = vec![vec![WeightCodec::PrunedDead; num_experts]; num_layers];
        for l in 0..num_layers {
            let mut clean_set = vec![false; num_experts];
            for &eid in &clean_active.layer_union_experts[l] {
                let e = eid as usize;
                if e < num_experts {
                    if explicit_pruned_dead.is_some_and(|d| bit_is_set(&d[l], e)) {
                        bail!("Tier-0 pruned dead expert ({l}, {e}) cannot be in clean_active plan");
                    }
                    clean_set[e] = true;
                    tiers[l][e] = ExpertTier::PinnedRamCleanOffload;
                    codecs[l][e] = WeightCodec::HuffQ3;
                }
            }
            for &eid in &vram_resident.layer_union_experts[l] {
                let e = eid as usize;
                if e >= num_experts || !clean_set[e] {
                    bail!("Tier-1 VRAM expert ({l}, {e}) must be a subset of clean_active plan");
                }
                tiers[l][e] = ExpertTier::VramResident;
                codecs[l][e] = WeightCodec::HuffQ4;
            }
        }
        Self::from_grids(tiers, codecs)
    }

    /// Enforce hard pairwise disjointness and complete coverage across Tier 0 / Tier 1 / Tier 2.
    pub fn validate(&self) -> Result<()> {
        for l in 0..self.num_layers {
            let p = self.pruned_dead_masks[l];
            let v = self.vram_resident_masks[l];
            let o = self.pinned_ram_offload_masks[l];
            for w in 0..4 {
                if (p[w] & v[w]) != 0 || (p[w] & o[w]) != 0 || (v[w] & o[w]) != 0 {
                    bail!("ThreeTierExpertPlan tier masks overlap at layer {l} word {w}");
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn tier_of(&self, layer: usize, expert_id: usize) -> Option<ExpertTier> {
        self.tiers.get(layer).and_then(|row| row.get(expert_id)).copied()
    }

    /// Hard assertion preventing Tier-0 (`PrunedDead`) resurrection on any load, route, or DMA path.
    pub fn assert_not_pruned_dead(&self, layer: usize, expert_id: usize) -> Result<ExpertTier> {
        let tier = self
            .tier_of(layer, expert_id)
            .with_context(|| format!("expert ({layer}, {expert_id}) out of bounds"))?;
        if tier.is_pruned_dead() {
            bail!(
                "HARD INVARIANT VIOLATION: Tier-0 pruned dead expert ({layer}, {expert_id}) cannot be loaded or fetched"
            );
        }
        Ok(tier)
    }

    /// Partition routed `top_experts` into Tier-1 VRAM compute slots and Tier-2 async DMA slots.
    /// Immediately returns `Err` if any selected expert is Tier-0 (`PrunedDead`).
    pub fn partition_topk(&self, layer: usize, top_experts: &[i32]) -> Result<ProMoERoutePartition> {
        if layer >= self.num_layers {
            bail!("layer {layer} out of bounds for ThreeTierExpertPlan");
        }
        if top_experts.len() > 32 {
            bail!("top_k {} exceeds 32-slot bitmask", top_experts.len());
        }
        let mut vram_resident_slots = Vec::with_capacity(top_experts.len());
        let mut pinned_offload_slots = Vec::new();
        let mut vram_slot_mask = 0u32;
        let mut offload_slot_mask = 0u32;

        for (slot, &eid_i32) in top_experts.iter().enumerate() {
            if eid_i32 < 0 {
                continue;
            }
            let eid = eid_i32 as usize;
            let tier = self.assert_not_pruned_dead(layer, eid)?;
            match tier {
                ExpertTier::VramResident => {
                    vram_resident_slots.push((slot, eid as u16));
                    vram_slot_mask |= 1u32 << slot;
                }
                ExpertTier::PinnedRamCleanOffload => {
                    pinned_offload_slots.push((slot, eid as u16));
                    offload_slot_mask |= 1u32 << slot;
                }
                ExpertTier::PrunedDead => unreachable!(),
            }
        }
        Ok(ProMoERoutePartition {
            vram_resident_slots,
            pinned_offload_slots,
            vram_slot_mask,
            offload_slot_mask,
        })
    }

    /// Count `(tier0_dead, tier1_vram, tier2_pinned_offload)` across all layers.
    pub fn tier_counts(&self) -> (usize, usize, usize) {
        let mut t0 = 0usize;
        let mut t1 = 0usize;
        let mut t2 = 0usize;
        for row in &self.tiers {
            for &t in row {
                match t {
                    ExpertTier::PrunedDead => t0 += 1,
                    ExpertTier::VramResident => t1 += 1,
                    ExpertTier::PinnedRamCleanOffload => t2 += 1,
                }
            }
        }
        (t0, t1, t2)
    }
}

/// Exact 128-byte `.w4lora` header (`<4s5Iff32sQQQ40s`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W4LoraHeader {
    pub magic: [u8; 4],
    pub format_version: u32,
    pub arch_id: u32,
    pub flags: u32,
    pub num_targets: u32,
    pub max_rank: u32,
    pub default_alpha: f32,
    pub default_scale: f32,
    pub base_model_blake3: [u8; 32],
    pub index_offset: u64,
    pub data_offset: u64,
    pub total_file_bytes: u64,
    pub _reserved: [u8; 40],
}

/// Exact 128-byte `.w4lora` target descriptor (`<96sQQIIHHf`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W4LoraTargetDesc {
    pub name: [u8; 96],
    pub a_offset: u64,
    pub b_offset: u64,
    pub in_dim: u32,
    pub out_dim: u32,
    pub rank: u16,
    pub dtype: u16,
    pub scale: f32,
}

impl W4LoraTargetDesc {
    pub fn name_str(&self) -> Result<&str> {
        let nul = self.name.iter().position(|&b| b == 0).unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..nul]).context("invalid UTF-8 in W4LoraTargetDesc.name")
    }
}

/// Exact 128-byte `.w4cv` header (`<4s8IHHf32s5Q12s`).
///
/// NOTE: Python `struct.pack("<4s8IHHf32s5Q12s")` places the 5 `u64` fields at
/// byte offset `76` (NOT 8-byte aligned!). We decode/encode with explicit
/// little-endian byte helpers to guarantee 0 hidden padding and 0 UB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W4CvHeader {
    pub magic: [u8; 4],
    pub format_version: u32,
    pub arch_id: u32,
    pub flags: u32,
    pub layer_start: u32,
    pub layer_end_inclusive: u32,
    pub num_layers: u32,
    pub num_emotions: u32,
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
    pub _reserved: [u8; 12],
}

impl W4CvHeader {
    pub const SIZE: usize = 128;

    pub fn from_le_bytes(buf: &[u8]) -> Result<Self> {
        if buf.len() < Self::SIZE {
            bail!("W4CvHeader needs {} bytes, got {}", Self::SIZE, buf.len());
        }
        let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let u16_at = |o: usize| u16::from_le_bytes(buf[o..o + 2].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());

        let magic: [u8; 4] = buf[0..4].try_into().unwrap();
        if u32_at(4) != W4M_FORMAT_VERSION || u32_at(8) != ARCH_ID_QWEN4_35B_A3B { bail!("unsupported .w4cv version or architecture"); }
        if magic != W4CV_MAGIC {
            bail!("invalid W4CvHeader magic: {magic:?}");
        }
        let base_model_blake3: [u8; 32] = buf[44..76].try_into().unwrap();
        let _reserved: [u8; 12] = buf[116..128].try_into().unwrap();
        Ok(Self {
            magic,
            format_version: u32_at(4),
            arch_id: u32_at(8),
            flags: u32_at(12),
            layer_start: u32_at(16),
            layer_end_inclusive: u32_at(20),
            num_layers: u32_at(24),
            num_emotions: u32_at(28),
            hidden_size: u32_at(32),
            dtype: u16_at(36),
            _pad0: u16_at(38),
            default_total_l1_cap: f32_at(40),
            base_model_blake3,
            names_offset: u64_at(76),
            names_bytes: u64_at(84),
            data_offset: u64_at(92),
            data_bytes: u64_at(100),
            total_file_bytes: u64_at(108),
            _reserved,
        })
    }

    pub fn to_le_bytes(&self) -> [u8; Self::SIZE] {
        let mut b = [0u8; Self::SIZE];
        b[0..4].copy_from_slice(&self.magic);
        b[4..8].copy_from_slice(&self.format_version.to_le_bytes());
        b[8..12].copy_from_slice(&self.arch_id.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&self.layer_start.to_le_bytes());
        b[20..24].copy_from_slice(&self.layer_end_inclusive.to_le_bytes());
        b[24..28].copy_from_slice(&self.num_layers.to_le_bytes());
        b[28..32].copy_from_slice(&self.num_emotions.to_le_bytes());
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
        b[116..128].copy_from_slice(&self._reserved);
        b
    }
}

// Compile-time binary layout parity assertions against w4m_format.py
const _: () = assert!(std::mem::size_of::<W4mHeader>() == 512);
const _: () = assert!(std::mem::size_of::<TensorDesc>() == 144);
const _: () = assert!(std::mem::size_of::<ExpertSlabEntry>() == 24);
const _: () = assert!(std::mem::size_of::<ExpertSlabHeader>() == 64);
const _: () = assert!(std::mem::size_of::<W4LoraHeader>() == 128);
const _: () = assert!(std::mem::size_of::<W4LoraTargetDesc>() == 128);
const _: () = assert!(W4CvHeader::SIZE == 128);

// All fields are integer/byte arrays with zero hidden padding in #[repr(C)].
unsafe impl Zeroable for W4mHeader {}
unsafe impl Pod for W4mHeader {}
unsafe impl Zeroable for TensorDesc {}
unsafe impl Pod for TensorDesc {}
// The 128-byte C layouts contain only byte arrays, integers and IEEE
// floats. Their field widths sum to the exact struct sizes asserted above.
unsafe impl Zeroable for W4LoraHeader {}
unsafe impl Pod for W4LoraHeader {}
unsafe impl Zeroable for W4LoraTargetDesc {}
unsafe impl Pod for W4LoraTargetDesc {}

// ---------------------------------------------------------------------------
// W4mFile reader (mmap metadata + coalesced 4KB expert slab reader)
// ---------------------------------------------------------------------------

pub struct W4mFile {
    #[cfg(not(cpu_only))]
    pub(crate) source_path: std::path::PathBuf,
    file: parking_lot::Mutex<File>,
    mmap: Mmap,
    pub header: W4mHeader,
    pub config_json: serde_json::Value,
    pub tensors: Vec<TensorDesc>,
    tensor_map: HashMap<String, usize>,
    pub expert_index: Vec<ExpertSlabEntry>,
    pub layer_max_slab_bytes: [u32; NUM_TOTAL_MOE_LAYERS],
    pub three_tier_plan: Option<ThreeTierExpertPlan>,
}

impl W4mFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("failed to open .w4m file: {}", path_ref.display()))?;
        let meta = file.metadata()?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 512 {
            bail!(".w4m file too small: {} bytes", mmap.len());
        }
        let header: W4mHeader = *bytemuck::from_bytes(&mmap[0..512]);
        if header.magic != W4M_MAGIC {
            bail!("invalid .w4m magic: {:?}", header.magic);
        }
        if header.format_version != W4M_FORMAT_VERSION_V1
            && header.format_version != W4M_FORMAT_VERSION
        {
            bail!(
                "unsupported .w4m format_version: {} (expected 1 or {})",
                header.format_version,
                W4M_FORMAT_VERSION
            );
        }
        if header.total_file_bytes != meta.len() {
            bail!(
                ".w4m file size mismatch: header={}, disk={}",
                header.total_file_bytes,
                meta.len()
            );
        }

        let layers = u64::from(header.num_total_moe_layers);
        let experts = u64::from(header.num_experts);
        let mixed_prec = (header.flags & FLAG_MIXED_PRECISION_EXPERTS) != 0;
        let min_cb_bytes = layers * HUFF_LUT_SIZE as u64;
        let cb_ok = if mixed_prec {
            header.codebook_bytes >= min_cb_bytes
                && header.codebook_bytes % HUFF_LUT_SIZE as u64 == 0
        } else {
            header.codebook_bytes == min_cb_bytes
        };
        if header.arch_id != ARCH_ID_QWEN4_35B_A3B
            || !(1..=41).contains(&layers)
            || !(1..=256).contains(&experts)
            || !cb_ok
        {
            bail!("invalid W4M architecture or directory dimensions");
        }
        let num_codebooks = header.codebook_bytes / HUFF_LUT_SIZE as u64;
        if header.ple_bytes != 0 || header.ple_multipliers != [0;3] || header.ple_head_offsets != [0;16] || header.ple_head_vocab_sizes != [0;16] {
            for (&off, &size) in header.ple_head_offsets.iter().zip(&header.ple_head_vocab_sizes) {
                validate_ple_extent(off, size)?;
            }
        }
        let mut cursor = PAGE_ALIGN;
        let mut section = |offset: u64, bytes: u64| -> Result<()> {
            if offset != cursor || offset.checked_add(bytes).is_none_or(|end| end > meta.len()) {
                bail!("invalid W4M section at {offset}, expected {cursor}, size {bytes}");
            }
            cursor = align_up_u64(offset + bytes, PAGE_ALIGN);
            Ok(())
        };
        section(header.config_offset,header.config_bytes)?;
        section(header.tensor_dir_offset,header.tensor_dir_count.checked_mul(144).context("tensor directory overflow")?)?;
        section(header.expert_index_offset,layers*experts*24)?;
        section(header.layer_max_slab_offset,layers*4)?;
        section(header.codebook_offset,header.codebook_bytes)?;
        // Parse config JSON
        let cfg_start = header.config_offset as usize;
        let cfg_end = cfg_start + header.config_bytes as usize;
        if cfg_end > mmap.len() {
            bail!("config section out of bounds");
        }
        let config_json: serde_json::Value = if header.config_bytes > 0 {
            serde_json::from_slice(&mmap[cfg_start..cfg_end])
                .context("failed to parse ModelConfigJson in .w4m")?
        } else {
            serde_json::Value::Object(Default::default())
        };

        // Parse tensor directory
        let td_start = header.tensor_dir_offset as usize;
        let td_count = header.tensor_dir_count as usize;
        let td_bytes = td_count * std::mem::size_of::<TensorDesc>();
        if td_start + td_bytes > mmap.len() {
            bail!("tensor directory out of bounds");
        }
        let mut tensors = Vec::with_capacity(td_count);
        let mut tensor_map = HashMap::with_capacity(td_count);
        for i in 0..td_count {
            let off = td_start + i * std::mem::size_of::<TensorDesc>();
            let desc: TensorDesc =
                bytemuck::pod_read_unaligned(&mmap[off..off + std::mem::size_of::<TensorDesc>()]);
            let name = desc.name_str()?.to_string();
            if desc.ndim > 4 || desc.byte_len == 0 || name.is_empty() || tensor_map.insert(name, i).is_some() {
                bail!("invalid or duplicate tensor at index {i}");
            }
            let n=desc.dims().iter().try_fold(1u64, |n,&d| n.checked_mul(d.into())).context("tensor shape overflow")?;
            let expected = WeightCodec::from_u16(desc.codec)?.dense_block().and_then(|(width, bytes)| {
                let width = width as u64;
                (n % width == 0).then_some(n / width)?.checked_mul(bytes as u64)
            });
            if desc.ndim==0 || expected!=Some(desc.byte_len) { bail!("tensor shape/byte length mismatch at {i}"); }
            section(desc.file_offset, desc.byte_len)?;
            tensors.push(desc);
        }

        // Parse expert index (num_total_moe_layers * num_experts)
        let n_entries = (header.num_total_moe_layers as usize) * (header.num_experts as usize);
        let ex_start = header.expert_index_offset as usize;
        let ex_bytes = n_entries * std::mem::size_of::<ExpertSlabEntry>();
        if ex_start + ex_bytes > mmap.len() {
            bail!("expert index out of bounds");
        }
        let mut expert_index = Vec::with_capacity(n_entries);
        for i in 0..n_entries {
            let off = ex_start + i * std::mem::size_of::<ExpertSlabEntry>();
            let entry: ExpertSlabEntry = bytemuck::pod_read_unaligned(
                &mmap[off..off + std::mem::size_of::<ExpertSlabEntry>()],
            );
            if (entry.layer as usize, entry.expert_id as usize)
                != (i / experts as usize, i % experts as usize)
            {
                bail!("invalid expert index coordinates at {i}");
            }
            let codec = WeightCodec::from_u16(entry.codec)?;
            if codec == WeightCodec::PrunedDead {
                if entry.file_offset != 0
                    || entry.byte_len != 0
                    || entry.slab_crc32 != 0
                    || entry.codebook_id != 0
                {
                    bail!("invalid Tier-0 PrunedDead expert entry {i}: must be zero-length");
                }
            } else if codec.is_retired() {
                bail!(
                    "unsupported retired codec {:?} (id={}) in expert index entry {i}",
                    codec,
                    entry.codec
                );
            } else {
                if entry.byte_len < 80
                    || entry.byte_len % 16 != 0
                    || u64::from(entry.codebook_id) >= num_codebooks
                    || !codec.is_expert_compressed()
                {
                    bail!("invalid expert index entry {i}");
                }
                section(entry.file_offset, entry.byte_len.into())?;
            }
            expert_index.push(entry);
        }

        // Parse layer_max_slab_bytes[41]
        let mut layer_max_slab_bytes = [0u32; NUM_TOTAL_MOE_LAYERS];
        let lms_start = header.layer_max_slab_offset as usize;
        for (l, dst) in layer_max_slab_bytes.iter_mut().take(layers as usize).enumerate() {
            let off = lms_start + l * 4;
            *dst = u32::from_le_bytes(mmap[off..off + 4].try_into().unwrap());
        }
        for e in &expert_index {
            if e.codec == WeightCodec::PrunedDead as u16 {
                continue;
            }
            let stride = layer_max_slab_bytes[e.layer as usize];
            if stride % SLAB_STRIDE_ALIGN != 0 || stride < e.byte_len {
                bail!("invalid layer {} slab stride",e.layer);
            }
        }
        if header.flags & FLAG_INLINE_PLE != 0 {
            if header.ple_bytes == 0 { bail!("empty inline PLE"); }
            section(header.ple_offset,header.ple_bytes)?;
        } else if header.ple_offset != 0 { bail!("unexpected inline PLE offset"); }
        if cursor != meta.len() { bail!("invalid W4M padded size"); }

        // Parse optional BLAKE3-protected three-tier metadata (`config_json["w4m_v2_three_tier"]`).
        let three_tier_plan = if let Some(val) = config_json.get("w4m_v2_three_tier") {
            let parsed: W4mThreeTierConfig = serde_json::from_value(val.clone())
                .context("failed to parse config_json[\"w4m_v2_three_tier\"]")?;
            let plan = ThreeTierExpertPlan::from_config(&parsed, layers as usize, experts as usize)?;
            for entry in &expert_index {
                let l = entry.layer as usize;
                let e = entry.expert_id as usize;
                let tier = plan.tiers[l][e];
                let entry_codec = WeightCodec::from_u16(entry.codec)?;
                if tier.is_pruned_dead() && entry_codec != WeightCodec::PrunedDead {
                    bail!(
                        "Tier-0 PrunedDead expert ({l}, {e}) must not carry slab payload (codec={entry_codec:?})"
                    );
                }
                if !tier.is_pruned_dead() && entry_codec == WeightCodec::PrunedDead {
                    bail!(
                        "active Tier-{} expert ({l}, {e}) has missing PrunedDead slab payload",
                        tier as u8
                    );
                }
                if plan.codecs[l][e] != entry_codec {
                    bail!(
                        "three-tier codec mismatch at ({l}, {e}): metadata={:?}, slab={entry_codec:?}",
                        plan.codecs[l][e]
                    );
                }
            }
            Some(plan)
        } else if (header.flags & FLAG_HAS_TIER_METADATA) != 0 {
            bail!("W4mHeader sets FLAG_HAS_TIER_METADATA but config_json[\"w4m_v2_three_tier\"] is missing");
        } else {
            None
        };

        Ok(Self {
            #[cfg(not(cpu_only))]
            source_path: path_ref.to_owned(),
            file: parking_lot::Mutex::new(file),
            mmap,
            header,
            config_json,
            tensors,
            tensor_map,
            expert_index,
            layer_max_slab_bytes,
            three_tier_plan,
        })
    }

    #[inline]
    pub fn three_tier_plan(&self) -> Option<&ThreeTierExpertPlan> {
        self.three_tier_plan.as_ref()
    }

    #[inline]
    pub fn is_expert_pruned_dead(&self, layer: usize, expert_id: usize) -> bool {
        if let Some(plan) = &self.three_tier_plan {
            if plan.tier_of(layer, expert_id).is_some_and(ExpertTier::is_pruned_dead) {
                return true;
            }
        }
        self.expert_entry(layer, expert_id)
            .is_some_and(|e| e.codec == WeightCodec::PrunedDead as u16)
    }

    pub fn tensor_desc(&self, name: &str) -> Option<&TensorDesc> {
        self.tensor_map.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_bytes(&self, desc: &TensorDesc) -> Result<&[u8]> {
        let start = desc.file_offset as usize;
        let end = start.checked_add(desc.byte_len as usize).context("section overflow")?;
        if end > self.mmap.len() {
            bail!("tensor out of bounds: {start}..{end} > {}", self.mmap.len());
        }
        Ok(&self.mmap[start..end])
    }

    pub fn codebooks_bytes(&self) -> Result<&[u8]> {
        let start = self.header.codebook_offset as usize;
        let end = start.checked_add(self.header.codebook_bytes as usize).context("section overflow")?;
        if end > self.mmap.len() {
            bail!("codebook section out of bounds");
        }
        Ok(&self.mmap[start..end])
    }

    pub fn expert_entry(&self, layer: usize, expert_id: usize) -> Option<&ExpertSlabEntry> {
        let stride = self.header.num_experts as usize;
        if expert_id >= stride || layer >= self.header.num_total_moe_layers as usize { return None; }
        let idx = layer * stride + expert_id;
        self.expert_index.get(idx)
    }

    pub fn expert_slab_bytes(&self, entry: &ExpertSlabEntry) -> Result<&[u8]> {
        if entry.codec == WeightCodec::PrunedDead as u16 {
            bail!(
                "refusing to read Tier-0 pruned dead expert ({}, {})",
                entry.layer,
                entry.expert_id
            );
        }
        let start = entry.file_offset as usize;
        let end = start.checked_add(entry.byte_len as usize).context("section overflow")?;
        if end > self.mmap.len() {
            bail!(
                "expert slab ({}, {}) out of bounds: {start}..{end} > {}",
                entry.layer,
                entry.expert_id,
                self.mmap.len()
            );
        }
        Ok(&self.mmap[start..end])
    }

    /// Coalesced 4096B-aligned batch reader for expert slabs (merges adjacent ranges
    /// separated by <= `gap_merge_bytes` to maximize NVMe sequential bandwidth).
    pub fn read_expert_slabs_coalesced(
        &self,
        requests: &[(u16, u16)],
        gap_merge_bytes: u64,
    ) -> Result<Vec<Vec<u8>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut items: Vec<(usize, u64, u64)> = requests
            .iter()
            .enumerate()
            .map(|(i, &(l, e))| {
                let entry = self
                    .expert_entry(l as usize, e as usize)
                    .with_context(|| format!("missing expert ({l}, {e})"))?;
                if entry.codec == WeightCodec::PrunedDead as u16 {
                    bail!("refusing coalesced read of Tier-0 pruned dead expert ({l}, {e})");
                }
                Ok((i, entry.file_offset, entry.byte_len as u64))
            })
            .collect::<Result<_>>()?;
        items.sort_by_key(|x| x.1);

        // Build merged 4096B-aligned read spans
        struct Span {
            start: u64,
            end: u64,
            members: Vec<(usize, u64, u64)>,
        }
        let mut spans: Vec<Span> = Vec::new();
        for (orig_idx, off, len) in items {
            let aligned_end = align_up_u64(off + len, PAGE_ALIGN);
            if let Some(last) = spans.last_mut() {
                if off <= last.end.saturating_add(gap_merge_bytes) {
                    last.end = last.end.max(aligned_end);
                    last.members.push((orig_idx, off, len));
                    continue;
                }
            }
            spans.push(Span {
                start: off,
                end: aligned_end,
                members: vec![(orig_idx, off, len)],
            });
        }

        let mut file = self.file.lock();
        let file_len = file.metadata()?.len();
        let mut results: Vec<Vec<u8>> = vec![Vec::new(); requests.len()];
        let mut scratch = Vec::new();

        for span in spans {
            for &(orig_idx, off, len) in &span.members {
                let mem_end = off
                    .checked_add(len)
                    .with_context(|| format!("expert slab request #{orig_idx} range overflow"))?;
                if mem_end > file_len {
                    bail!(
                        "expert slab request #{orig_idx} out of bounds: {off}..{mem_end} > file_len {file_len}"
                    );
                }
            }
            if span.start > file_len {
                bail!("coalesced span start {} > file_len {file_len}", span.start);
            }
            let read_end = span.end.min(file_len);
            let read_len_u64 = read_end
                .checked_sub(span.start)
                .context("coalesced span read range underflow")?;
            let read_len = usize::try_from(read_len_u64).context("coalesced span size overflow")?;
            scratch.resize(read_len, 0);
            file.seek(SeekFrom::Start(span.start))?;
            file.read_exact(&mut scratch)?;
            for (orig_idx, off, len) in span.members {
                let rel_u64 = off
                    .checked_sub(span.start)
                    .context("coalesced member offset before span start")?;
                let rel = usize::try_from(rel_u64).context("coalesced member rel overflow")?;
                let len_u = usize::try_from(len).context("coalesced member len overflow")?;
                let rel_end = rel
                    .checked_add(len_u)
                    .context("coalesced member end overflow")?;
                let slice = scratch.get(rel..rel_end).with_context(|| {
                    format!(
                        "coalesced read buffer too short for request #{orig_idx}: {rel}..{rel_end} > {}",
                        scratch.len()
                    )
                })?;
                results[orig_idx] = slice.to_vec();
            }
        }
        Ok(results)
    }

    /// Compute BLAKE3 digest matching `pack_w4m.py`: covers byte range
    /// `[0 .. align_up(codebook_offset + codebook_bytes, PAGE_ALIGN))` with
    /// `W4mHeader.header_blake3` zeroed.
    pub fn verify_header_blake3(&self) -> Result<()> {
        let mut h = self.header;
        h.header_blake3 = [0u8; 32];
        let meta_end = align_up_u64(
            self.header.codebook_offset + self.header.codebook_bytes,
            PAGE_ALIGN,
        ) as usize;
        if meta_end > self.mmap.len() || meta_end < 512 {
            bail!("metadata region out of bounds for BLAKE3 check: {meta_end} > {}", self.mmap.len());
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytemuck::bytes_of(&h));
        hasher.update(&self.mmap[512..meta_end]);
        let got = *hasher.finalize().as_bytes();
        if got != self.header.header_blake3 {
            bail!("W4mHeader BLAKE3 mismatch");
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// TaskMaskTable (schema_version = 2) & ActiveUnionPlan
// ---------------------------------------------------------------------------

/// Strongly typed 3-family decoupling for `(her_lang, his_lang)` mask selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskFamily {
    /// Family A: `speech` / `vision` / `act` / `profile` / `reflect` / `episodic_bridge`.
    /// Bound to `(her_lang, his_lang)` via `think_{her}_in_{his}.mask.json`.
    Think,
    /// Family B: `listen` / `calculator`.
    /// Bound ONLY to `his_lang` via `listen_his_{his}.mask.json` (retained across `her_lang` switch!).
    Listen,
    /// Family C: `subtitle`.
    /// Loaded ONLY when `her_lang != his_lang` via `subtitle_{her}_to_{his}.mask.json`.
    Subtitle,
}

impl TaskFamily {
    pub fn from_task_name(name: &str) -> Self {
        let t = name.trim();
        if t == "subtitle" || t.starts_with("subtitle_") {
            Self::Subtitle
        } else if matches!(t, "listen" | "calculator") || t.starts_with("listen_his_") {
            Self::Listen
        } else {
            Self::Think
        }
    }

    pub fn is_structured_think(task_name: &str) -> bool {
        matches!(
            task_name.trim(),
            "act" | "profile" | "profile_single_pass" | "reflect" | "episodic_bridge"
        )
    }

    pub fn is_speech(task_name: &str) -> bool {
        let t = task_name.trim();
        t == "speech" || t.starts_with("speech_")
    }

    pub fn is_vision(task_name: &str) -> bool {
        let t = task_name.trim();
        t == "vision" || t.starts_with("vision_")
    }

    /// Foreground dialogue channels: `speech` and `vision` emit `{inner_thought, voice, body}` and share the persona LoRA.
    pub fn is_dialogue(task_name: &str) -> bool {
        Self::is_speech(task_name) || Self::is_vision(task_name) || matches!(task_name.trim(), "blind" | "blind_zh" | "blind_ja" | "blind_en")
    }
}

/// Strongly typed LoRA adapter family for hard isolation in `ActiveLoraSlots[4]`.
/// Replaces ambiguous string matching (and completely forbids `binding == "all"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraFamily {
    /// Unified `Think` family adapter (`think_{her}_in_{his}`).
    /// Allowed on ALL Family A tasks (`speech`/`vision`/`act`/`profile`/`reflect`/`episodic_bridge`),
    /// HARD-BLOCKED from `Listen` and `Subtitle`!
    Think,
    /// Pure conversational persona/style adapter (e.g. `lpfchan_ja`).
    /// Allowed ONLY on dialogue tasks (`speech`/`speech_*` and `vision`/`vision_*`).
    /// HARD-BLOCKED from `Subtitle`, `Listen`, and structured `Think` tasks!
    SpeechPersona,
    /// Structured JSON/tool adapter for `Think` family (`act`/`profile`/`profile_single_pass`/`reflect`/`episodic_bridge`).
    /// HARD-BLOCKED from `Subtitle` and `Listen`!
    ThinkStructured,
    /// `his_lang`-only comprehension adapter (`listen`/`calculator`).
    /// HARD-BLOCKED from `Think` and `Subtitle`!
    ListenHis,
    /// Route B translation adapter (`subtitle`).
    /// HARD-BLOCKED from `Think` and `Listen`!
    Subtitle,
}

impl LoraFamily {
    pub fn allows_task(self, task_id: &str) -> bool {
        let fam = TaskFamily::from_task_name(task_id);
        match self {
            Self::Think => fam == TaskFamily::Think,
            Self::SpeechPersona => fam == TaskFamily::Think && TaskFamily::is_dialogue(task_id),
            Self::ThinkStructured => {
                fam == TaskFamily::Think && TaskFamily::is_structured_think(task_id)
            }
            Self::ListenHis => fam == TaskFamily::Listen,
            Self::Subtitle => fam == TaskFamily::Subtitle,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TaskId(pub String);

#[derive(Clone, Copy, Debug, Default)]
pub struct DialogueVisual {
    pub requested: bool,
    pub seen: bool,
}

impl TaskId {
    /// Routing depends on the current visual input, never on natural-language content.
    pub fn dialogue(her: &str, input: DialogueVisual) -> Self {
        let task = if input.seen { "vision" } else if input.requested { "blind" } else { "speech" };
        Self(format!("{task}_{her}"))
    }

    pub fn family(&self) -> TaskFamily {
        TaskFamily::from_task_name(&self.0)
    }

    pub fn default_weight(&self) -> f32 {
        let s = self.0.as_str();
        if s.starts_with("speech_") || s.starts_with("think_") {
            0.75
        } else if s == "listen" || s.starts_with("listen_his_") {
            0.05
        } else if s == "act" {
            0.05
        } else if s == "subtitle" || s.starts_with("subtitle_") {
            0.08
        } else {
            0.07 / 6.0
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerMaskJson {
    pub layer: usize,
    pub keep_experts: Vec<u16>,
    #[serde(default)]
    pub expert_mass: Vec<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskMaskFileJson {
    pub schema_version: u32,
    #[serde(default)]
    pub base_model_blake3: String,
    pub language: String,
    pub task_id: String,
    pub layers: Vec<LayerMaskJson>,
    /// Optional KL-distilled per-layer router bias (40x256 or 41x256 FP32 -> stored as FP16 on GPU).
    #[serde(default)]
    pub router_bias: Option<Vec<Vec<f32>>>,
    /// Optional per-expert tier grid (`0=PrunedDead, 1=VramResident, 2=PinnedRamCleanOffload`).
    #[serde(default)]
    pub tier_map: Option<Vec<Vec<u8>>>,
    /// Optional per-layer Tier-0 pruned dead bitmask (`ceil(E/64)..=4` u64 words per layer).
    #[serde(default)]
    pub pruned_dead_mask: Option<Vec<Vec<u64>>>,
    /// Optional per-layer Tier-1 VRAM resident bitmask (`ceil(E/64)..=4` u64 words per layer).
    #[serde(default)]
    pub vram_resident_mask: Option<Vec<Vec<u64>>>,
    /// Optional per-layer Tier-2 clean Pinned-RAM offload bitmask (`ceil(E/64)..=4` u64 words per layer).
    #[serde(default)]
    pub pinned_ram_offload_mask: Option<Vec<Vec<u64>>>,
    /// Optional per-expert `WeightCodec` table (`[L][E]`).
    #[serde(default)]
    pub expert_codecs: Option<Vec<Vec<u16>>>,
    /// Optional 82-scalar calibration: per-layer router temperature `tau_l` (`> 0.0`).
    #[serde(default)]
    pub layer_router_temp: Option<Vec<f32>>,
    /// Optional 82-scalar calibration: per-layer routed branch scale `beta_l` (`>= 0.0`).
    #[serde(default)]
    pub layer_routed_scale: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct TaskMaskTable {
    pub language: String,
    pub task_id: TaskId,
    pub num_layers: usize,
    pub num_experts: usize,
    pub bitmasks: Vec<[u64; 4]>,
    pub masses: Vec<Vec<(u16, f32)>>,
    pub router_bias: Option<Vec<Vec<u16>>>,
    pub three_tier_plan: Option<ThreeTierExpertPlan>,
    pub layer_router_temp: Option<Vec<f32>>,
    pub layer_routed_scale: Option<Vec<f32>>,
}

impl TaskMaskTable {
    pub fn from_json(parsed: TaskMaskFileJson) -> Result<Self> {
        let inferred_layers = parsed.layers.len();
        let inferred_trunk = inferred_layers.saturating_sub(1).max(1);
        Self::from_json_with_shape(parsed, inferred_trunk, inferred_layers, DEFAULT_NUM_EXPERTS)
    }

    pub fn from_json_for_header(parsed: TaskMaskFileJson, header: &W4mHeader) -> Result<Self> {
        Self::from_json_with_shape(
            parsed,
            header.num_layers as usize,
            header.num_total_moe_layers as usize,
            header.num_experts as usize,
        )
    }

    pub fn from_json_with_shape(
        parsed: TaskMaskFileJson,
        num_trunk_layers: usize,
        num_total_moe_layers: usize,
        num_experts: usize,
    ) -> Result<Self> {
        if parsed.schema_version != 2 {
            bail!(
                "unsupported mask schema_version {} (expected 2)",
                parsed.schema_version
            );
        }
        if num_total_moe_layers == 0 || num_experts == 0 || num_experts > 256 {
            bail!(
                "invalid mask shape: layers={num_total_moe_layers}, experts={num_experts}"
            );
        }
        if parsed.layers.len() != num_total_moe_layers {
            bail!(
                "mask {} must contain exactly {} layers, got {}",
                parsed.task_id,
                num_total_moe_layers,
                parsed.layers.len()
            );
        }
        let mut bitmasks = vec![[0u64; 4]; num_total_moe_layers];
        let mut masses: Vec<Vec<(u16, f32)>> = vec![Vec::new(); num_total_moe_layers];

        let mut seen = vec![false; num_total_moe_layers];
        for lm in parsed.layers {
            if lm.layer >= num_total_moe_layers {
                bail!("invalid layer index {} in mask {}", lm.layer, parsed.task_id);
            }
            if std::mem::replace(&mut seen[lm.layer], true) || lm.keep_experts.is_empty() {
                bail!("duplicate or empty mask layer {}", lm.layer);
            }
            if lm.expert_mass.len() != lm.keep_experts.len() {
                bail!(
                    "layer {} expert_mass len ({}) != keep_experts len ({})",
                    lm.layer,
                    lm.expert_mass.len(),
                    lm.keep_experts.len()
                );
            }
            for (i, &eid) in lm.keep_experts.iter().enumerate() {
                if eid as usize >= num_experts {
                    bail!("expert_id {eid} out of range 0..{}", num_experts - 1);
                }
                let word = &mut bitmasks[lm.layer][(eid as usize) >> 6];
                let bit = 1u64 << (eid & 63);
                let mass = lm.expert_mass[i];
                if *word & bit != 0 || !mass.is_finite() || mass < 0.0 {
                    bail!("duplicate expert or invalid mass at layer {} expert {eid}", lm.layer);
                }
                *word |= bit;
                masses[lm.layer].push((eid, mass));
            }
        }
        let router_bias = if let Some(rows) = parsed.router_bias {
            if rows.len() != num_trunk_layers && rows.len() != num_total_moe_layers {
                bail!(
                    "mask {} router_bias must have {} or {} layers, got {}",
                    parsed.task_id,
                    num_trunk_layers,
                    num_total_moe_layers,
                    rows.len()
                );
            }
            let mut tbl = vec![vec![0u16; num_experts]; num_total_moe_layers];
            for (l, row) in rows.iter().enumerate() {
                if row.len() != num_experts {
                    bail!(
                        "mask {} router_bias layer {l} len {} != {}",
                        parsed.task_id,
                        row.len(),
                        num_experts
                    );
                }
                for (e, &v) in row.iter().enumerate() {
                    if !v.is_finite() {
                        bail!("mask {} router_bias non-finite value at ({l}, {e})", parsed.task_id);
                    }
                    let h = crate::codec::f32_to_f16(v);
                    if (h & 0x7c00) == 0x7c00 {
                        bail!(
                            "mask {} router_bias overflows FP16 at layer {l} expert {e}: {v}",
                            parsed.task_id
                        );
                    }
                    tbl[l][e] = h;
                }
            }
            Some(tbl)
        } else {
            None
        };
        let three_tier_plan = if let Some(tier_map) = parsed.tier_map {
            let codecs_u16 = parsed.expert_codecs.unwrap_or_else(|| {
                tier_map
                    .iter()
                    .map(|row| {
                        row.iter()
                            .map(|&t| match t {
                                TIER_PRUNED_DEAD => WeightCodec::PrunedDead as u16,
                                TIER_PINNED_RAM_CLEAN_OFFLOAD => WeightCodec::HuffQ3 as u16,
                                _ => WeightCodec::HuffQ4 as u16,
                            })
                            .collect()
                    })
                    .collect()
            });
            let cfg = W4mThreeTierConfig {
                schema_version: 2,
                pruned_dead_mask: parsed.pruned_dead_mask.unwrap_or_default(),
                vram_resident_mask: parsed.vram_resident_mask.unwrap_or_default(),
                pinned_ram_offload_mask: parsed.pinned_ram_offload_mask.unwrap_or_default(),
                per_expert_tier: tier_map,
                per_expert_codec: codecs_u16,
            };
            let plan = ThreeTierExpertPlan::from_config(&cfg, num_total_moe_layers, num_experts)?;
            for l in 0..num_total_moe_layers {
                for w in 0..4 {
                    if (bitmasks[l][w] & plan.pruned_dead_masks[l][w]) != 0 {
                        bail!(
                            "mask {} layer {l} activates a Tier-0 pruned dead expert",
                            parsed.task_id
                        );
                    }
                }
            }
            Some(plan)
        } else if let Some(dead_masks_raw) = parsed.pruned_dead_mask {
            let dead_masks = normalize_flex_bitmasks(
                &dead_masks_raw,
                num_total_moe_layers,
                num_experts,
                "pruned_dead_mask",
            )?;
            for l in 0..num_total_moe_layers {
                for w in 0..4 {
                    if (bitmasks[l][w] & dead_masks[l][w]) != 0 {
                        bail!(
                            "mask {} layer {l} activates a Tier-0 pruned dead expert",
                            parsed.task_id
                        );
                    }
                }
            }
            None
        } else {
            None
        };

        let validate_layer_scalars =
            |opt: Option<Vec<f32>>, min_exclusive: bool, name: &str| -> Result<Option<Vec<f32>>> {
                let Some(vals) = opt else { return Ok(None); };
                if vals.len() != num_trunk_layers && vals.len() != num_total_moe_layers {
                    bail!(
                        "mask {} {name} must have {} or {} entries, got {}",
                        parsed.task_id,
                        num_trunk_layers,
                        num_total_moe_layers,
                        vals.len()
                    );
                }
                let mut full = vec![1.0f32; num_total_moe_layers];
                for (l, &v) in vals.iter().enumerate() {
                    let ok = if min_exclusive {
                        v.is_finite() && v > 0.0
                    } else {
                        v.is_finite() && v >= 0.0
                    };
                    if !ok {
                        bail!("mask {} invalid {name} at layer {l}: {v}", parsed.task_id);
                    }
                    full[l] = v;
                }
                Ok(Some(full))
            };
        let layer_router_temp = validate_layer_scalars(parsed.layer_router_temp, true, "layer_router_temp")?;
        let layer_routed_scale = validate_layer_scalars(parsed.layer_routed_scale, false, "layer_routed_scale")?;

        Ok(Self {
            language: parsed.language,
            task_id: TaskId(parsed.task_id),
            num_layers: num_total_moe_layers,
            num_experts,
            bitmasks,
            masses,
            router_bias,
            three_tier_plan,
            layer_router_temp,
            layer_routed_scale,
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("failed to read mask file {}", path.as_ref().display()))?;
        let parsed: TaskMaskFileJson = serde_json::from_str(&raw)?;
        Self::from_json(parsed)
    }

    pub fn load_for_header(path: impl AsRef<Path>, header: &W4mHeader) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("failed to read mask file {}", path.as_ref().display()))?;
        let parsed: TaskMaskFileJson = serde_json::from_str(&raw)?;
        Self::from_json_for_header(parsed, header)
    }

    /// Build a full-expert identity mask for arbitrary model layer/expert dimensions.
    pub fn full_identity_with_shape(
        language: &str,
        task_id: &str,
        num_layers: usize,
        num_experts: usize,
    ) -> Self {
        let mut mask_row = [0u64; 4];
        for e in 0..num_experts.min(256) {
            mask_row[e >> 6] |= 1u64 << (e & 63);
        }
        let bitmasks = vec![mask_row; num_layers];
        let uniform = if num_experts > 0 { 1.0f32 / num_experts as f32 } else { 0.0 };
        let masses = (0..num_layers)
            .map(|_| (0..num_experts as u16).map(|e| (e, uniform)).collect())
            .collect();
        Self {
            language: language.to_string(),
            task_id: TaskId(task_id.to_string()),
            num_layers,
            num_experts,
            bitmasks,
            masses,
            router_bias: None,
            three_tier_plan: None,
            layer_router_temp: None,
            layer_routed_scale: None,
        }
    }

    /// Build a full-expert identity mask using default Qwen4-35B dimensions (for tests & golden checks).
    pub fn full_identity(language: &str, task_id: &str) -> Self {
        Self::full_identity_with_shape(language, task_id, NUM_TOTAL_MOE_LAYERS, DEFAULT_NUM_EXPERTS)
    }
}

#[derive(Clone, Debug)]
pub struct UnionDiff {
    pub evict: Vec<(u16, u16)>,
    pub load: Vec<(u16, u16)>,
    pub kept_count: usize,
}

#[derive(Clone, Debug)]
pub struct ActiveUnionPlan {
    pub num_layers: usize,
    pub num_experts: usize,
    pub layer_union_experts: Vec<Vec<u16>>,
    pub global_to_pool_slot: Vec<Vec<i16>>,
    pub task_bitmasks: HashMap<TaskId, Vec<[u64; 4]>>,
    pub task_router_bias: HashMap<TaskId, Vec<Vec<u16>>>,
    pub layer_weighted_mass: Vec<Vec<(u16, f32)>>,
    pub router_calibration: RouterCalibrationTable,
}

impl ActiveUnionPlan {
    pub fn build(
        tables: &[TaskMaskTable],
        task_weights: Option<&HashMap<TaskId, f32>>,
    ) -> Result<Self> {
        let num_layers = tables.first().map(|t| t.num_layers).unwrap_or(NUM_TOTAL_MOE_LAYERS);
        let num_experts = tables.first().map(|t| t.num_experts).unwrap_or(DEFAULT_NUM_EXPERTS);
        let mut active_lang: Option<&str> = None;
        let mut seen_tasks: HashSet<&TaskId> = HashSet::with_capacity(tables.len());
        for t in tables {
            if t.num_layers != num_layers || t.num_experts != num_experts {
                bail!(
                    "ActiveUnionPlan::build mismatched shapes: ({}, {}) vs ({}, {}) for task '{}'",
                    num_layers,
                    num_experts,
                    t.num_layers,
                    t.num_experts,
                    t.task_id.0
                );
            }
            let lang = t.language.trim();
            let allow_cross_lang = t.task_id.family() == TaskFamily::Listen
                || lang.is_empty()
                || lang.eq_ignore_ascii_case("shared");
            if !allow_cross_lang {
                match active_lang {
                    None => active_lang = Some(lang),
                    Some(prev) if !prev.eq_ignore_ascii_case(lang) => {
                        bail!(
                            "ActiveUnionPlan::build mixed languages: '{prev}' vs '{lang}' (task '{}')",
                            t.task_id.0
                        );
                    }
                    _ => {}
                }
            }
            if !seen_tasks.insert(&t.task_id) {
                bail!(
                    "ActiveUnionPlan::build duplicate task_id '{}' in language '{lang}'",
                    t.task_id.0
                );
            }
        }

        let router_calibration = RouterCalibrationTable::from_tables(tables)?;

        let mut layer_union_experts: Vec<Vec<u16>> = vec![Vec::new(); num_layers];
        let mut global_to_pool_slot = vec![vec![-1i16; num_experts]; num_layers];
        let mut task_bitmasks = HashMap::new();
        let mut task_router_bias = HashMap::new();
        let mut layer_weighted_mass: Vec<Vec<(u16, f32)>> = vec![Vec::new(); num_layers];

        let mut score_acc = vec![vec![0.0f32; num_experts]; num_layers];
        let mut present = vec![vec![false; num_experts]; num_layers];

        for t in tables {
            task_bitmasks.insert(t.task_id.clone(), t.bitmasks.clone());
            if let Some(ref bias) = t.router_bias {
                task_router_bias.insert(t.task_id.clone(), bias.clone());
            }
            let w = task_weights
                .and_then(|m| m.get(&t.task_id).copied())
                .unwrap_or_else(|| t.task_id.default_weight());
            for l in 0..num_layers {
                for &(eid, mass) in &t.masses[l] {
                    present[l][eid as usize] = true;
                    score_acc[l][eid as usize] += w * mass;
                }
            }
        }

        for l in 0..num_layers {
            let mut union = Vec::new();
            let mut weighted = Vec::new();
            for e in 0..num_experts {
                if present[l][e] {
                    let slot = union.len() as i16;
                    global_to_pool_slot[l][e] = slot;
                    union.push(e as u16);
                    weighted.push((e as u16, score_acc[l][e]));
                }
            }
            weighted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            layer_union_experts[l] = union;
            layer_weighted_mass[l] = weighted;
        }

        Ok(Self {
            num_layers,
            num_experts,
            layer_union_experts,
            global_to_pool_slot,
            task_bitmasks,
            task_router_bias,
            layer_weighted_mass,
            router_calibration,
        })
    }

    /// Build an unmasked full non-dead calibration plan directly from an opened `.w4m` file.
    /// Activates every non-`PrunedDead` expert with a valid stored codec across all MoE layers
    /// (e.g. 256/256 on an unpruned base `.w4m`), while strictly excluding Tier-0 `PrunedDead`
    /// experts so hard container invariants remain intact.
    pub fn unmasked_for_w4m(w4m: &W4mFile, her_lang: &str, his_lang: &str) -> Result<Self> {
        let num_layers = w4m.header.num_total_moe_layers as usize;
        let num_experts = w4m.header.num_experts as usize;
        let top_k = w4m.header.top_k as usize;
        let her = her_lang.trim().to_ascii_lowercase();
        let his = his_lang.trim().to_ascii_lowercase();
        let mut bitmasks = vec![[0u64; 4]; num_layers];
        let mut layer_union_experts = vec![Vec::new(); num_layers];
        let mut global_to_pool_slot = vec![vec![-1i16; num_experts]; num_layers];
        let mut layer_weighted_mass = vec![Vec::new(); num_layers];

        for l in 0..num_layers {
            let mut active_ids = Vec::new();
            for e in 0..num_experts {
                if w4m.is_expert_pruned_dead(l, e) {
                    continue;
                }
                let Some(entry) = w4m.expert_entry(l, e) else {
                    continue;
                };
                if entry.codec == 0 {
                    continue;
                }
                active_ids.push(e as u16);
            }
            if active_ids.len() < top_k {
                bail!(
                    "unmasked_for_w4m layer {l} has only {} non-dead experts (< top_k={top_k})",
                    active_ids.len()
                );
            }
            let uniform_mass = 1.0f32 / active_ids.len() as f32;
            for (slot, &eid) in active_ids.iter().enumerate() {
                let e = eid as usize;
                bitmasks[l][e >> 6] |= 1u64 << (e & 63);
                global_to_pool_slot[l][e] = slot as i16;
                layer_weighted_mass[l].push((eid, uniform_mass));
            }
            layer_union_experts[l] = active_ids;
        }

        let mut task_names = vec![
            format!("think_{her}_in_{his}"),
            format!("listen_his_{his}"),
            format!("speech_{her}"),
            "speech".to_string(),
            format!("vision_{her}"),
            "vision".to_string(),
            format!("blind_{her}"),
            "blind".to_string(),
            "act".to_string(),
            "profile".to_string(),
            "profile_single_pass".to_string(),
            "reflect".to_string(),
            "episodic_bridge".to_string(),
            "listen".to_string(),
            "calculator".to_string(),
        ];
        if her != his {
            task_names.push(format!("subtitle_{her}_to_{his}"));
            task_names.push("subtitle".to_string());
        }
        let mut task_bitmasks = HashMap::with_capacity(task_names.len());
        for name in task_names {
            task_bitmasks.insert(TaskId(name), bitmasks.clone());
        }

        Ok(Self {
            num_layers,
            num_experts,
            layer_union_experts,
            global_to_pool_slot,
            task_bitmasks,
            task_router_bias: HashMap::new(),
            layer_weighted_mass,
            router_calibration: RouterCalibrationTable::default(),
        })
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn total_union_experts(&self) -> usize {
        self.layer_union_experts.iter().map(|v| v.len()).sum()
    }

    /// Compute exact `(diff_evict, diff_load)` for atomic language hot-switch (`zh <-> ja`).
    pub fn diff_against(&self, new_plan: &ActiveUnionPlan) -> UnionDiff {
        let mut evict = Vec::new();
        let mut load = Vec::new();
        let mut kept_count = 0usize;
        let max_layers = self.layer_union_experts.len().max(new_plan.layer_union_experts.len());
        for l in 0..max_layers {
            let old_l = self.layer_union_experts.get(l).map(Vec::as_slice).unwrap_or(&[]);
            let new_l = new_plan.layer_union_experts.get(l).map(Vec::as_slice).unwrap_or(&[]);
            let old_set: HashSet<u16> = old_l.iter().copied().collect();
            let new_set: HashSet<u16> = new_l.iter().copied().collect();
            for &e in old_l {
                if new_set.contains(&e) {
                    kept_count += 1;
                } else {
                    evict.push((l as u16, e));
                }
            }
            for &e in new_l {
                if !old_set.contains(&e) {
                    load.push((l as u16, e));
                }
            }
        }
        UnionDiff {
            evict,
            load,
            kept_count,
        }
    }
}

/// Per-task 82-scalar (41 layers x {tau_l, beta_l}) router calibration table.
/// Carried alongside `ActiveUnionPlan` without breaking existing workspace struct literals.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RouterCalibrationTable {
    pub num_layers: usize,
    pub task_router_temp: HashMap<TaskId, Vec<f32>>,
    pub task_routed_scale: HashMap<TaskId, Vec<f32>>,
}

impl RouterCalibrationTable {
    pub fn is_empty(&self) -> bool {
        self.task_router_temp.is_empty() && self.task_routed_scale.is_empty()
    }

    /// Return a calibration table covering `tasks`, preserving exact per-task entries and
    /// falling back to the base `.w4m` layer vector for any task not yet listed.
    pub fn for_tasks(&self, tasks: impl IntoIterator<Item = TaskId>) -> Self {
        let default_temp = self.task_router_temp.values().next().cloned();
        let default_scale = self.task_routed_scale.values().next().cloned();
        let mut out = Self {
            num_layers: self.num_layers,
            task_router_temp: HashMap::new(),
            task_routed_scale: HashMap::new(),
        };
        for tid in tasks {
            if let Some(v) = self.task_router_temp.get(&tid).cloned().or_else(|| default_temp.clone()) {
                out.task_router_temp.insert(tid.clone(), v);
            }
            if let Some(v) = self.task_routed_scale.get(&tid).cloned().or_else(|| default_scale.clone()) {
                out.task_routed_scale.insert(tid, v);
            }
        }
        out
    }

    /// Build a validated calibration table from loaded `TaskMaskTable` entries.
    pub fn from_tables(tables: &[TaskMaskTable]) -> Result<Self> {
        let num_layers = tables.first().map(|t| t.num_layers).unwrap_or(NUM_TOTAL_MOE_LAYERS);
        let mut task_router_temp = HashMap::new();
        let mut task_routed_scale = HashMap::new();
        for t in tables {
            if let Some(ref temps) = t.layer_router_temp {
                if temps.len() != num_layers {
                    bail!(
                        "task '{}' layer_router_temp len {} != num_layers {num_layers}",
                        t.task_id.0,
                        temps.len()
                    );
                }
                if temps.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                    bail!("task '{}' has non-positive or non-finite layer_router_temp", t.task_id.0);
                }
                task_router_temp.insert(t.task_id.clone(), temps.clone());
            }
            if let Some(ref scales) = t.layer_routed_scale {
                if scales.len() != num_layers {
                    bail!(
                        "task '{}' layer_routed_scale len {} != num_layers {num_layers}",
                        t.task_id.0,
                        scales.len()
                    );
                }
                if scales.iter().any(|&v| !v.is_finite()) {
                    bail!("task '{}' has non-finite layer_routed_scale", t.task_id.0);
                }
                task_routed_scale.insert(t.task_id.clone(), scales.clone());
            }
        }
        Ok(Self {
            num_layers,
            task_router_temp,
            task_routed_scale,
        })
    }

    /// Parse optional default per-layer `(layer_router_temp, layer_routed_scale)` embedded in
    /// `.w4m` v2 `config_json["w4m_v2_three_tier"]`, applying them across all tasks in `plan`.
    pub fn from_w4m_for_plan(w4m: &W4mFile, plan: &ActiveUnionPlan) -> Result<Option<Self>> {
        let Some(meta) = w4m.config_json.get("w4m_v2_three_tier") else {
            return Ok(None);
        };
        let num_layers = plan.num_layers();
        let parse_vec = |key: &str, require_pos: bool| -> Result<Option<Vec<f32>>> {
            let Some(arr) = meta.get(key).and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            if arr.len() != num_layers {
                bail!("w4m_v2_three_tier.{key} len {} != num_layers {num_layers}", arr.len());
            }
            let mut out = Vec::with_capacity(num_layers);
            for (i, v) in arr.iter().enumerate() {
                let f = v.as_f64().with_context(|| format!("{key}[{i}] not numeric"))? as f32;
                if !f.is_finite() || (require_pos && f <= 0.0) {
                    bail!("invalid {key}[{i}] = {f}");
                }
                out.push(f);
            }
            Ok(Some(out))
        };
        let temps = parse_vec("layer_router_temp", true)?;
        let scales = parse_vec("layer_routed_scale", false)?;
        if temps.is_none() && scales.is_none() {
            return Ok(None);
        }
        let mut cal = Self {
            num_layers,
            task_router_temp: HashMap::new(),
            task_routed_scale: HashMap::new(),
        };
        for tid in plan.task_bitmasks.keys() {
            if let Some(ref t) = temps {
                cal.task_router_temp.insert(tid.clone(), t.clone());
            }
            if let Some(ref s) = scales {
                cal.task_routed_scale.insert(tid.clone(), s.clone());
            }
        }
        Ok(Some(cal))
    }
}

/// Phase tag separating prompt prefill from autoregressive decode router statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterStatsPhase {
    Prefill,
    Decode,
}

/// Borrowed single-layer router batch passed into `RouterStatsAccumulator::record_layer_batch`.
pub struct RouterLayerBatch<'a> {
    pub layer: usize,
    pub m_tokens: usize,
    pub phase: RouterStatsPhase,
    pub logits: &'a [f32],
    pub top_ids: &'a [i32],
    pub top_k: usize,
}

/// Opt-in per-layer `[num_experts]` router softmax mass & top-k hit accumulator
/// split into prefill vs decode for local quantized contrastive mask calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterStatsAccumulator {
    pub num_layers: usize,
    pub num_experts: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefill_mass_sum: Vec<Vec<f64>>,
    pub decode_mass_sum: Vec<Vec<f64>>,
    pub prefill_top8_hits: Vec<Vec<u64>>,
    pub decode_top8_hits: Vec<Vec<u64>>,
}

impl RouterStatsAccumulator {
    pub fn new(num_layers: usize, num_experts: usize) -> Self {
        Self {
            num_layers,
            num_experts,
            prefill_tokens: 0,
            decode_tokens: 0,
            prefill_mass_sum: vec![vec![0.0; num_experts]; num_layers],
            decode_mass_sum: vec![vec![0.0; num_experts]; num_layers],
            prefill_top8_hits: vec![vec![0; num_experts]; num_layers],
            decode_top8_hits: vec![vec![0; num_experts]; num_layers],
        }
    }

    pub fn reset(&mut self) {
        self.prefill_tokens = 0;
        self.decode_tokens = 0;
        for row in &mut self.prefill_mass_sum {
            row.fill(0.0);
        }
        for row in &mut self.decode_mass_sum {
            row.fill(0.0);
        }
        for row in &mut self.prefill_top8_hits {
            row.fill(0);
        }
        for row in &mut self.decode_top8_hits {
            row.fill(0);
        }
    }

    pub fn record_layer_batch(&mut self, batch: RouterLayerBatch<'_>) {
        if batch.layer >= self.num_layers || batch.m_tokens == 0 || self.num_experts == 0 {
            return;
        }
        let ne = self.num_experts;
        if batch.logits.len() < batch.m_tokens.saturating_mul(ne) {
            return;
        }
        if batch.layer == 0 {
            match batch.phase {
                RouterStatsPhase::Prefill => self.prefill_tokens += batch.m_tokens as u64,
                RouterStatsPhase::Decode => self.decode_tokens += batch.m_tokens as u64,
            }
        }
        let (mass_row, hits_row) = match batch.phase {
            RouterStatsPhase::Prefill => (
                &mut self.prefill_mass_sum[batch.layer],
                &mut self.prefill_top8_hits[batch.layer],
            ),
            RouterStatsPhase::Decode => (
                &mut self.decode_mass_sum[batch.layer],
                &mut self.decode_top8_hits[batch.layer],
            ),
        };
        let mut exps = vec![0.0f64; ne];
        for ti in 0..batch.m_tokens {
            let row = &batch.logits[ti * ne..(ti + 1) * ne];
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v.is_finite() && v > max_v {
                    max_v = v;
                }
            }
            if max_v.is_finite() {
                let mut sum_e = 0.0f64;
                for (e, &v) in row.iter().enumerate() {
                    let p = if v.is_finite() {
                        ((v - max_v) as f64).exp()
                    } else {
                        0.0
                    };
                    exps[e] = p;
                    sum_e += p;
                }
                if sum_e > 0.0 && sum_e.is_finite() {
                    let inv = 1.0 / sum_e;
                    for e in 0..ne {
                        mass_row[e] += exps[e] * inv;
                    }
                }
            }
            if batch.top_k > 0
                && batch.top_ids.len() >= (ti + 1).saturating_mul(batch.top_k)
            {
                let ids = &batch.top_ids[ti * batch.top_k..(ti + 1) * batch.top_k];
                for &eid in ids {
                    if eid >= 0 && (eid as usize) < ne {
                        hits_row[eid as usize] += 1;
                    }
                }
            }
        }
    }
}

/// Per-group aggregated router stats ready for compact JSON serialization (`< 2 MB`).
/// Field names match `calibrate_local_quant_masks.py::load_wife_eval_router_stats` verbatim.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RouterStatsGroup {
    pub role: String,
    pub count: usize,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub prefill_mass: Vec<Vec<f32>>,
    pub decode_mass: Vec<Vec<f32>>,
    pub prefill_top8_hits: Vec<Vec<u64>>,
    pub decode_top8_hits: Vec<Vec<u64>>,
}

/// Compact per-group router statistics dump produced by `wife-eval --dump-router-stats`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RouterStatsDump {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_model_blake3: String,
    #[serde(default)]
    pub hidden_size: usize,
    #[serde(default)]
    pub moe_intermediate: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub groups: std::collections::BTreeMap<String, RouterStatsGroup>,
}

/// High-precision `f64` aggregator that finalizes into compact `f32` `RouterStatsDump`.
#[derive(Clone, Debug)]
pub struct RouterStatsDumpBuilder {
    base_model_blake3: String,
    hidden_size: usize,
    moe_intermediate: usize,
    num_layers: usize,
    num_experts: usize,
    groups: std::collections::BTreeMap<String, (String, usize, RouterStatsAccumulator)>,
}

impl RouterStatsDumpBuilder {
    pub fn new(num_layers: usize, num_experts: usize) -> Self {
        Self {
            base_model_blake3: String::new(),
            hidden_size: 0,
            moe_intermediate: 0,
            num_layers,
            num_experts,
            groups: std::collections::BTreeMap::new(),
        }
    }

    pub fn set_model_metadata(
        &mut self,
        base_model_blake3: String,
        hidden_size: usize,
        moe_intermediate: usize,
    ) {
        self.base_model_blake3 = base_model_blake3;
        self.hidden_size = hidden_size;
        self.moe_intermediate = moe_intermediate;
    }

    pub fn add_probe(&mut self, group_key: &str, probe: &RouterStatsAccumulator) {
        self.add_probe_with_role(group_key, "positive", probe);
    }

    pub fn add_probe_with_role(
        &mut self,
        group_key: &str,
        role: &str,
        probe: &RouterStatsAccumulator,
    ) {
        if self.num_layers == 0 && probe.num_layers > 0 {
            self.num_layers = probe.num_layers;
            self.num_experts = probe.num_experts;
        }
        let nl = self.num_layers.min(probe.num_layers);
        let ne = self.num_experts.min(probe.num_experts);
        let entry = self
            .groups
            .entry(group_key.to_string())
            .or_insert_with(|| {
                (
                    role.to_string(),
                    0,
                    RouterStatsAccumulator::new(self.num_layers, self.num_experts),
                )
            });
        if entry.0 != "negative" && role == "negative" {
            entry.0 = "negative".to_string();
        }
        entry.1 += 1;
        entry.2.prefill_tokens += probe.prefill_tokens;
        entry.2.decode_tokens += probe.decode_tokens;
        for l in 0..nl {
            for e in 0..ne {
                entry.2.prefill_mass_sum[l][e] += probe.prefill_mass_sum[l][e];
                entry.2.decode_mass_sum[l][e] += probe.decode_mass_sum[l][e];
                entry.2.prefill_top8_hits[l][e] += probe.prefill_top8_hits[l][e];
                entry.2.decode_top8_hits[l][e] += probe.decode_top8_hits[l][e];
            }
        }
    }

    pub fn finish(&self) -> RouterStatsDump {
        let mut groups = std::collections::BTreeMap::new();
        for (k, (role, count, acc)) in &self.groups {
            let to_f32 = |rows: &[Vec<f64>]| -> Vec<Vec<f32>> {
                rows.iter()
                    .map(|r| r.iter().map(|&v| v as f32).collect())
                    .collect()
            };
            groups.insert(
                k.clone(),
                RouterStatsGroup {
                    role: role.clone(),
                    count: *count,
                    prefill_tokens: acc.prefill_tokens,
                    decode_tokens: acc.decode_tokens,
                    prefill_mass: to_f32(&acc.prefill_mass_sum),
                    decode_mass: to_f32(&acc.decode_mass_sum),
                    prefill_top8_hits: acc.prefill_top8_hits.clone(),
                    decode_top8_hits: acc.decode_top8_hits.clone(),
                },
            );
        }
        RouterStatsDump {
            base_model_blake3: self.base_model_blake3.clone(),
            hidden_size: self.hidden_size,
            moe_intermediate: self.moe_intermediate,
            num_layers: self.num_layers,
            num_experts: self.num_experts,
            groups,
        }
    }
}

// ---------------------------------------------------------------------------
// Exact uint64 PLE 2-gram / 3-gram 16-head hashing (matches w4m_format.py)
// ---------------------------------------------------------------------------

fn validate_ple_extent(offset: u64, size: u64) -> Result<()> {
    if size == 0 || offset.checked_add(size).is_none_or(|end| end > 1u64 << 63) {
        bail!("PLE head outside int64 row range");
    }
    Ok(())
}

pub fn compute_ple_ngram_rows_step(
    current_token: i64,
    prev_tokens: &[i64],
    ple_multipliers: &[u64],
    ple_head_offsets: &[u64],
    ple_head_vocab_sizes: &[u64],
    eos_token_id: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
) -> Result<Vec<u64>> {
    let mut ids = Vec::new();
    append_ple_ngram_rows(
        &mut ids, current_token, prev_tokens, ple_multipliers, ple_head_offsets,
        ple_head_vocab_sizes, eos_token_id, ngram_size, heads_per_ngram,
    )?;
    Ok(ids)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_ple_ngram_rows(
    ids: &mut Vec<u64>,
    current_token: i64,
    prev_tokens: &[i64],
    ple_multipliers: &[u64],
    ple_head_offsets: &[u64],
    ple_head_vocab_sizes: &[u64],
    eos_token_id: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
) -> Result<()> {
    let n_prev = ngram_size.saturating_sub(1);
    if current_token < 0 || ngram_size < 2 || heads_per_ngram == 0 { bail!("invalid PLE token or dimensions"); }
    let n_heads = n_prev.checked_mul(heads_per_ngram).context("PLE head count overflow")?;
    if prev_tokens.len() != n_prev {
        bail!("expected {n_prev} prev_tokens, got {}", prev_tokens.len());
    }
    if ple_multipliers.len() < ngram_size {
        bail!("expected >= {ngram_size} ple_multipliers");
    }
    if ple_head_offsets.len() < n_heads || ple_head_vocab_sizes.len() < n_heads {
        bail!("expected >= {n_heads} head offsets/vocab_sizes");
    }

    for h in 0..n_heads { validate_ple_extent(ple_head_offsets[h], ple_head_vocab_sizes[h])?; }
    ids.try_reserve(n_heads)?;
    let eos = eos_token_id as i64;
    let mut mixed = (current_token as u64).wrapping_mul(ple_multipliers[0]);
    let mut cut = false;
    for back in 1..ngram_size {
        let t = prev_tokens[n_prev - back];
        cut |= t < 0 || t == eos;
        let token = if cut { eos as u64 } else { t as u64 };
        mixed ^= token.wrapping_mul(ple_multipliers[back]);
        let base = (back - 1) * heads_per_ngram;
        for h in base..base + heads_per_ngram {
            ids.push(mixed % ple_head_vocab_sizes[h] + ple_head_offsets[h]);
        }
    }
    Ok(())
}

pub fn compute_ple_ngram_rows(
    tokens: &[i64],
    is_image: Option<&[bool]>,
    ple_multipliers: &[u64],
    ple_head_offsets: &[u64],
    ple_head_vocab_sizes: &[u64],
    eos_token_id: u32,
    image_token_id: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
) -> Result<Vec<Vec<u64>>> {
    if let Some(mask) = is_image {
        if mask.len() != tokens.len() {
            bail!("is_image length must match tokens length");
        }
    }
    let n_prev = ngram_size.saturating_sub(1);
    if ngram_size < 2 || ngram_size > ple_multipliers.len() || heads_per_ngram == 0 { bail!("invalid PLE dimensions"); }
    let eff: Vec<i64> = tokens
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            if is_image.is_some_and(|m| m[i]) {
                image_token_id as i64
            } else {
                tok
            }
        })
        .collect();

    let mut out = Vec::with_capacity(eff.len());
    let mut prev = vec![-1i64; n_prev];
    for i in 0..eff.len() {
        for k in 0..n_prev {
            let idx = i as isize - n_prev as isize + k as isize;
            prev[k] = if idx >= 0 { eff[idx as usize] } else { -1 };
        }
        out.push(compute_ple_ngram_rows_step(
            eff[i],
            &prev,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            eos_token_id,
            ngram_size,
            heads_per_ngram,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn find_python_with_imports(modules: &[&str]) -> Option<String> {
    let check_stmt = format!("import {}", modules.join(", "));
    let candidates: Vec<String> = std::env::var("WIFE_TEST_PYTHON")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && Path::new(s).is_file())
        .into_iter()
        .chain(std::iter::once("python".to_string()))
        .collect();
    for py in candidates {
        let ok = std::process::Command::new(&py)
            .arg("-c")
            .arg(&check_stmt)
            .output()
            .is_ok_and(|o| o.status.success());
        if ok {
            return Some(py);
        }
    }
    eprintln!(
        "[skip] no Python interpreter with required modules ({})",
        modules.join(", ")
    );
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brain_tools_dir() -> Option<String> {
        if let Some(p) = std::env::var_os("WIFE_BRAIN_TOOLS_DIR") {
            let path = std::path::PathBuf::from(p);
            if path.is_dir() {
                return Some(path.to_string_lossy().into_owned());
            }
        }
        let mut bases = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            bases.push(cwd);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                bases.push(dir.to_path_buf());
            }
        }
        for base in bases {
            for ancestor in base.ancestors().take(6) {
                let candidate = ancestor.join("WifeBrain").join("tools");
                if candidate.is_dir() {
                    return Some(candidate.to_string_lossy().into_owned());
                }
            }
        }
        None
    }

    fn protocol_contract_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../resources/protocol_contract.json")
    }

    #[test]
    fn w4cv_header_roundtrip_unaligned_u64_offset_76() {
        let hdr = W4CvHeader {
            magic: W4CV_MAGIC,
            format_version: 2,
            arch_id: ARCH_ID_QWEN4_35B_A3B,
            flags: 3,
            layer_start: 12,
            layer_end_inclusive: 28,
            num_layers: 17,
            num_emotions: 16,
            hidden_size: 2048,
            dtype: WeightCodec::Fp16 as u16,
            _pad0: 0,
            default_total_l1_cap: DEFAULT_TOTAL_L1_CAP,
            base_model_blake3: [0xAB; 32],
            names_offset: 128,
            names_bytes: 256,
            data_offset: 4096,
            data_bytes: 1_114_112,
            total_file_bytes: 1_118_208,
            _reserved: [0; 12],
        };
        let raw = hdr.to_le_bytes();
        assert_eq!(raw.len(), 128);
        assert_eq!(u64::from_le_bytes(raw[76..84].try_into().unwrap()), 128);
        let back = W4CvHeader::from_le_bytes(&raw).unwrap();
        assert_eq!(back, hdr);
    }

    #[test]
    fn ple_hash_eos_truncation_and_image_token_cross_python() {
        let mults = [0x1a2b_3c4d_5e6f_7081u64, 0x2233_4455_6677_8899u64, 0x0f1e_2d3c_4b5a_6978u64];
        let offs: Vec<u64> = (0..16).map(|i| i * 1000).collect();
        let vocs: Vec<u64> = (0..16).map(|i| 997 + i).collect();
        let tokens = [101i64, 202, 303, DEFAULT_PLE_EOS_TOKEN_ID as i64, 404, 505];
        let is_img = [false, false, false, false, true, false];

        let rows = compute_ple_ngram_rows(
            &tokens,
            Some(&is_img),
            &mults,
            &offs,
            &vocs,
            DEFAULT_PLE_EOS_TOKEN_ID,
            DEFAULT_IMAGE_TOKEN_ID,
            3,
            8,
        )
        .unwrap();
        assert_eq!(rows.len(), tokens.len());
        // Current token being EOS must NOT truncate its own predecessors
        let eos_step = &rows[3];
        let manual_ctx = [DEFAULT_PLE_EOS_TOKEN_ID as u64, 303u64, 202u64];
        let mixed2 = manual_ctx[0].wrapping_mul(mults[0]) ^ manual_ctx[1].wrapping_mul(mults[1]);
        assert_eq!(eos_step[0], (mixed2 % vocs[0]) + offs[0]);
        let mixed3 = mixed2 ^ manual_ctx[2].wrapping_mul(mults[2]);
        assert_eq!(eos_step[8], (mixed3 % vocs[8]) + offs[8]);

        // Token right after EOS must have both predecessors replaced with EOS
        let after_eos = &rows[4];
        let img_ctx = [
            DEFAULT_IMAGE_TOKEN_ID as u64,
            DEFAULT_PLE_EOS_TOKEN_ID as u64,
            DEFAULT_PLE_EOS_TOKEN_ID as u64,
        ];
        let m2 = img_ctx[0].wrapping_mul(mults[0]) ^ img_ctx[1].wrapping_mul(mults[1]);
        let m3 = m2 ^ img_ctx[2].wrapping_mul(mults[2]);
        assert_eq!(after_eos[0], (m2 % vocs[0]) + offs[0]);
        assert_eq!(after_eos[8], (m3 % vocs[8]) + offs[8]);

        let Some(tools_dir) = brain_tools_dir() else { return; };
        // Cross-verify against Python w4m_format.py if a compatible interpreter is available
        if let Some(py) = find_python_with_imports(&["numpy"]) {
            let script = format!(
                "import sys, json; sys.path.insert(0, r'{tools_dir}'); \
                 from qwen4_engine.w4m_format import compute_ple_ngram_rows; \
                 out = compute_ple_ngram_rows({tokens:?}, {mults:?}, {offs:?}, {vocs:?}, \
                 is_image=[False,False,False,False,True,False]).tolist(); print(json.dumps(out))"
            );
            let out = std::process::Command::new(py)
                .env("WIFE_PROTOCOL_CONTRACT_JSON", protocol_contract_path())
                .arg("-c")
                .arg(&script)
                .output()
                .expect("python ple cross check failed to launch");
            assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
            let py_rows: Vec<Vec<u64>> = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(rows, py_rows, "Rust PLE hash diverged from Python w4m_format.py");
        }
    }

    #[test]
    fn rejects_bad_ple_ranges_and_cv_version() {
        let step = |t,off,size| compute_ple_ngram_rows_step(t,&[0],&[1,2],&[off],&[size],0,2,1);
        assert!(step(-1,0,1).is_err());
        assert!(step(0,u64::MAX,1).is_err());
        assert!(step(1,i64::MAX as u64,1).is_ok());
        assert!(step(1,i64::MAX as u64,2).is_err());
        let mut cv = [0u8;128];
        cv[..4].copy_from_slice(&W4CV_MAGIC);
        assert!(W4CvHeader::from_le_bytes(&cv).is_err());
    }

    #[test]
    fn active_union_plan_dedup_and_diff() {
        let make = |lang: &str, task: &str, exps: &[u16], masses: &[f32]| {
            let layers = (0..NUM_TOTAL_MOE_LAYERS)
                .map(|l| LayerMaskJson {
                    layer: l,
                    keep_experts: exps.to_vec(),
                    expert_mass: masses.to_vec(),
                })
                .collect();
            TaskMaskTable::from_json(TaskMaskFileJson {
                schema_version: 2,
                base_model_blake3: String::new(),
                language: lang.to_string(),
                task_id: task.to_string(),
                layers,
                router_bias: None,
                ..Default::default()
            })
            .unwrap()
        };
        let ja_speech = make("ja", "speech_ja", &[1, 3, 5], &[0.5, 0.3, 0.2]);
        let ja_act = make("ja", "act", &[3, 7], &[0.6, 0.4]);
        let old_plan = ActiveUnionPlan::build(&[ja_speech, ja_act], None).unwrap();
        assert_eq!(old_plan.layer_union_experts[0], vec![1, 3, 5, 7]);
        assert_eq!(old_plan.global_to_pool_slot[0][3], 1);
        assert_eq!(old_plan.global_to_pool_slot[0][2], -1);
        // Expert 3 has highest weighted mass: 0.75*0.3 + 0.05*0.6 = 0.255 vs expert 1: 0.375
        assert_eq!(old_plan.layer_weighted_mass[0][0].0, 1);

        let ja_speech_next = make("ja", "speech_ja", &[3, 5, 9], &[0.4, 0.4, 0.2]);
        let new_plan = ActiveUnionPlan::build(&[ja_speech_next], None).unwrap();
        let diff = old_plan.diff_against(&new_plan);
        assert_eq!(diff.kept_count, 2 * NUM_TOTAL_MOE_LAYERS);
        assert_eq!(diff.evict.len(), 2 * NUM_TOTAL_MOE_LAYERS);
        assert_eq!(diff.load.len(), NUM_TOTAL_MOE_LAYERS);
    }

    #[test]
    fn cross_verify_python_struct_packing_and_synthetic_w4m() {
        let Some(tools_dir) = brain_tools_dir() else { return; };
        let Some(py) = find_python_with_imports(&["numpy"]) else { return; };
        let script = r#"
import sys, json, struct
sys.path.insert(0, sys.argv[1])
from qwen4_engine import w4m_format as wf
hdr = wf.W4mHeader(
    ple_multipliers=(111, 222, 333),
    ple_head_offsets=tuple(range(16)),
    ple_head_vocab_sizes=tuple(100 + i for i in range(16)),
    config_offset=4096,
    config_bytes=123,
    tensor_dir_offset=8192,
    tensor_dir_count=2,
    expert_index_offset=12288,
    layer_max_slab_offset=16384,
    codebook_offset=20480,
    codebook_bytes=256,
    ple_offset=0,
    ple_bytes=0,
    total_file_bytes=40960,
    header_blake3=bytes(range(32)),
)
td = wf.TensorDesc(name="model.test.w", file_offset=4096, byte_len=512, shape=(16, 32), codec=wf.WeightCodec.Q6_K, flags=1, crc32=0x12345678)
es = wf.ExpertSlabEntry(layer=40, expert_id=7, codec=wf.WeightCodec.HUFF_Q5_MAG_SIGN, codebook_id=2, file_offset=8192, byte_len=4096, slab_crc32=0xDEADBEEF)
sh = wf.ExpertSlabHeader(64, 128, 256, 512, 1024, 1280, 1536, 1792, 64, 32, 2, wf.WeightCodec.HUFF_Q5_MAG_SIGN)
cv = wf.W4CvHeader(base_model_blake3=bytes([0x5A]*32), names_offset=128, names_bytes=64, data_offset=4096, data_bytes=8192, total_file_bytes=12288)
print(json.dumps({
    "hdr": hdr.pack().hex(),
    "td": td.pack().hex(),
    "es": es.pack().hex(),
    "sh": sh.pack().hex(),
    "cv": cv.pack().hex(),
}))
"#;
        let out = std::process::Command::new(py)
            .env("WIFE_PROTOCOL_CONTRACT_JSON", protocol_contract_path())
            .arg("-c")
            .arg(script)
            .arg(&tools_dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let unhex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };

        let hdr_b = unhex(v["hdr"].as_str().unwrap());
        let hdr: W4mHeader = *bytemuck::from_bytes(&hdr_b);
        assert_eq!(hdr.magic, W4M_MAGIC);
        assert_eq!(hdr.ple_multipliers, [111, 222, 333]);
        assert_eq!(hdr.ple_head_vocab_sizes[15], 115);
        assert_eq!(hdr.total_file_bytes, 40960);
        assert_eq!(hdr.header_blake3[31], 31);

        let td_b = unhex(v["td"].as_str().unwrap());
        let td: TensorDesc = *bytemuck::from_bytes(&td_b);
        assert_eq!(td.name_str().unwrap(), "model.test.w");
        assert_eq!(td.dims(), &[16, 32]);
        assert_eq!(td.codec, WeightCodec::Q6K as u16);
        assert_eq!(td.crc32, 0x12345678);

        let es_b = unhex(v["es"].as_str().unwrap());
        let es: ExpertSlabEntry = *bytemuck::from_bytes(&es_b);
        assert_eq!(es.layer, 40);
        assert_eq!(es.expert_id, 7);
        assert_eq!(es.codec, WeightCodec::HuffQ5MagSign as u16);
        assert_eq!(es.slab_crc32, 0xDEADBEEF);

        let sh_b = unhex(v["sh"].as_str().unwrap());
        let sh: ExpertSlabHeader = *bytemuck::from_bytes(&sh_b);
        assert_eq!(sh.gate_up_scales_off, 64);
        assert_eq!(sh.down_sign_off, 1792);
        assert_eq!(sh.codec, WeightCodec::HuffQ5MagSign as u16);

        let cv_b = unhex(v["cv"].as_str().unwrap());
        let cv = W4CvHeader::from_le_bytes(&cv_b).unwrap();
        assert_eq!(cv.names_offset, 128);
        assert_eq!(cv.data_offset, 4096);
        assert_eq!(cv.total_file_bytes, 12288);
        assert_eq!(cv.base_model_blake3, [0x5A; 32]);
    }

    #[test]
    fn open_synthetic_w4m_verify_blake3_and_coalesced_read() {
        let Some(tools_dir) = brain_tools_dir() else { return; };
        let Some(py) = find_python_with_imports(&["numpy", "blake3"]) else { return; };
        let tmp_dir = std::env::temp_dir().join("wife_infer_synth_w4m_test");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let w4m_path = tmp_dir.join("synth.w4m");
        let script = format!(
            r#"
import sys, json, struct, zlib, numpy as np
sys.path.insert(0, r'{tools_dir}')
from qwen4_engine import w4m_format as wf
out = r"{}"
cfg = json.dumps({{"model_type": "qwen4_moe_test"}}).encode("utf-8")
cfg_off = 4096
cfg_sec = cfg + b"\x00" * (wf.align_up(len(cfg), 4096) - len(cfg))
td_off = cfg_off + len(cfg_sec)
td = wf.TensorDesc("model.test.w", 24576, 210, (1, 256), wf.WeightCodec.Q6_K, 0, 123)
td_raw = td.pack()
td_sec = td_raw + b"\x00" * (4096 - len(td_raw))
ex_off = td_off + len(td_sec)
# 2 layers x 2 experts = 4 slabs at 4096B offsets
slab0 = b"\x11" * 128 + b"\x00" * 16
slab1 = b"\x22" * 128 + b"\x00" * 16
slab2 = b"\x33" * 128 + b"\x00" * 16
slab3 = b"\x44" * 128 + b"\x00" * 16
entries = [
    wf.ExpertSlabEntry(0, 0, wf.WeightCodec.HUFF_Q4, 0, 28672, len(slab0), zlib.crc32(slab0)),
    wf.ExpertSlabEntry(0, 1, wf.WeightCodec.HUFF_Q4, 0, 32768, len(slab1), zlib.crc32(slab1)),
    wf.ExpertSlabEntry(1, 0, wf.WeightCodec.HUFF_Q5_MAG_SIGN, 1, 36864, len(slab2), zlib.crc32(slab2)),
    wf.ExpertSlabEntry(1, 1, wf.WeightCodec.HUFF_Q5_MAG_SIGN, 1, 40960, len(slab3), zlib.crc32(slab3)),
]
ex_raw = b"".join(e.pack() for e in entries)
ex_sec = ex_raw + b"\x00" * (4096 - len(ex_raw))
lms_off = ex_off + len(ex_sec)
lms_raw = struct.pack("<2I", 256, 256)
lms_sec = lms_raw + b"\x00" * (4096 - len(lms_raw))
cb_off = lms_off + len(lms_sec)
cb_raw = bytes([0x10] * 256)
cb_sec = cb_raw + b"\x00" * (4096 - len(cb_raw))
total_bytes = 45056
hdr = wf.W4mHeader(
    num_layers=1, num_total_moe_layers=2, num_experts=2, top_k=1,
    config_offset=cfg_off, config_bytes=len(cfg),
    tensor_dir_offset=td_off, tensor_dir_count=1,
    expert_index_offset=ex_off, layer_max_slab_offset=lms_off,
    codebook_offset=cb_off, codebook_bytes=len(cb_raw),
    total_file_bytes=total_bytes,
)
hpad = b"\x00" * (4096 - wf.W4M_HEADER_SIZE)
blake_in = hdr.pack(zero_blake3=True) + hpad + cfg_sec + td_sec + ex_sec + lms_sec + cb_sec
hdr.header_blake3 = wf.blake3_digest(blake_in)
with open(out, "wb") as f:
    f.write(hdr.pack() + hpad + cfg_sec + td_sec + ex_sec + lms_sec + cb_sec)
    f.write(b"\xAA" * 210 + b"\x00" * (4096 - 210))
    for s in (slab0, slab1, slab2, slab3):
        f.write(s + b"\x00" * (4096 - len(s)))
"#,
            w4m_path.display()
        );
        let out = std::process::Command::new(py)
            .env("WIFE_PROTOCOL_CONTRACT_JSON", protocol_contract_path())
            .arg("-c")
            .arg(script)
            .arg(&tools_dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

        let wf = W4mFile::open(&w4m_path).unwrap();
        wf.verify_header_blake3().unwrap();
        assert!(wf.expert_entry(0,2).is_none());
        assert!(wf.expert_entry(usize::MAX,0).is_none());
        assert_eq!(wf.layer_max_slab_bytes[0], 256);
        assert_eq!(wf.layer_max_slab_bytes[1], 256);
        let blobs = wf.read_expert_slabs_coalesced(&[(0, 0), (1, 1), (0, 1)], 8192).unwrap();
        assert_eq!(blobs[0][0], 0x11);
        assert_eq!(blobs[1][0], 0x44);
        assert_eq!(blobs[2][0], 0x22);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn task_family_lora_family_and_router_bias_validation() {
        assert_eq!(TaskFamily::from_task_name("speech_ja"), TaskFamily::Think);
        assert_eq!(TaskFamily::from_task_name("vision_ja"), TaskFamily::Think);
        assert_eq!(TaskFamily::from_task_name("think_ja_in_zh"), TaskFamily::Think);
        assert_eq!(TaskFamily::from_task_name("listen"), TaskFamily::Listen);
        assert_eq!(TaskFamily::from_task_name("calculator"), TaskFamily::Listen);
        assert_eq!(TaskFamily::from_task_name("listen_his_zh"), TaskFamily::Listen);
        assert_eq!(TaskFamily::from_task_name("subtitle"), TaskFamily::Subtitle);
        assert_eq!(TaskFamily::from_task_name("subtitle_ja_to_zh"), TaskFamily::Subtitle);

        assert_eq!(serde_json::from_str::<LoraFamily>("\"think\"").unwrap(), LoraFamily::Think);
        assert!(LoraFamily::Think.allows_task("speech"));
        assert!(LoraFamily::Think.allows_task("speech_ja"));
        assert!(LoraFamily::Think.allows_task("vision"));
        assert!(LoraFamily::Think.allows_task("vision_ja"));
        assert!(LoraFamily::Think.allows_task("act"));
        assert!(LoraFamily::Think.allows_task("profile"));
        assert!(LoraFamily::Think.allows_task("reflect"));
        assert!(LoraFamily::Think.allows_task("episodic_bridge"));
        assert!(!LoraFamily::Think.allows_task("listen"));
        assert!(!LoraFamily::Think.allows_task("calculator"));
        assert!(!LoraFamily::Think.allows_task("subtitle"));
        assert!(!LoraFamily::Think.allows_task("subtitle_ja_to_zh"));
        assert!(LoraFamily::SpeechPersona.allows_task("speech_ja"));
        assert!(LoraFamily::SpeechPersona.allows_task("vision"));
        assert!(LoraFamily::SpeechPersona.allows_task("vision_ja"));
        assert!(!LoraFamily::SpeechPersona.allows_task("subtitle"));
        assert!(!LoraFamily::SpeechPersona.allows_task("listen"));
        assert!(!LoraFamily::SpeechPersona.allows_task("calculator"));
        assert!(!LoraFamily::SpeechPersona.allows_task("act"));
        assert!(LoraFamily::ThinkStructured.allows_task("act"));
        assert!(!LoraFamily::ThinkStructured.allows_task("vision"));
        assert!(!LoraFamily::ThinkStructured.allows_task("vision_ja"));
        assert!(!LoraFamily::ThinkStructured.allows_task("speech_ja"));
        assert!(!LoraFamily::ThinkStructured.allows_task("subtitle"));
        assert!(!LoraFamily::ThinkStructured.allows_task("listen"));
        assert!(LoraFamily::ListenHis.allows_task("listen"));
        assert!(LoraFamily::ListenHis.allows_task("calculator"));
        assert!(!LoraFamily::ListenHis.allows_task("speech_ja"));
        assert!(LoraFamily::Subtitle.allows_task("subtitle"));
        assert!(!LoraFamily::Subtitle.allows_task("speech_ja"));

        let layers: Vec<LayerMaskJson> = (0..NUM_TOTAL_MOE_LAYERS)
            .map(|l| LayerMaskJson {
                layer: l,
                keep_experts: (0..8u16).collect(),
                expert_mass: vec![0.125; 8],
            })
            .collect();
        let ok40 = TaskMaskTable::from_json(TaskMaskFileJson {
            schema_version: 2,
            base_model_blake3: String::new(),
            language: "ja".into(),
            task_id: "think_ja_in_zh".into(),
            layers: layers.clone(),
            router_bias: Some(vec![vec![0.25f32; DEFAULT_NUM_EXPERTS]; NUM_TRUNK_LAYERS]),
            ..Default::default()
        })
        .unwrap();
        let b40 = ok40.router_bias.unwrap();
        assert_eq!(b40[0][0], crate::codec::f32_to_f16(0.25));
        assert_eq!(b40[40][0], 0u16);

        let bad_len = TaskMaskTable::from_json(TaskMaskFileJson {
            schema_version: 2,
            base_model_blake3: String::new(),
            language: "ja".into(),
            task_id: "think_ja_in_zh".into(),
            layers: layers.clone(),
            router_bias: Some(vec![vec![0.0f32; 128]; NUM_TRUNK_LAYERS]),
            ..Default::default()
        });
        assert!(bad_len.is_err());

        let bad_nan = TaskMaskTable::from_json(TaskMaskFileJson {
            schema_version: 2,
            base_model_blake3: String::new(),
            language: "ja".into(),
            task_id: "think_ja_in_zh".into(),
            layers,
            router_bias: Some(vec![vec![f32::NAN; DEFAULT_NUM_EXPERTS]; NUM_TRUNK_LAYERS]),
            ..Default::default()
        });
        assert!(bad_nan.is_err());
    }

    #[test]
    fn audit_p1_5_lora_family_routing_profile_single_pass_and_vision() {
        assert!(TaskFamily::is_structured_think("profile_single_pass"));
        assert!(LoraFamily::ThinkStructured.allows_task("profile_single_pass"));
        assert!(LoraFamily::Think.allows_task("profile_single_pass"));
        assert!(!LoraFamily::SpeechPersona.allows_task("profile_single_pass"));
        assert!(!TaskFamily::is_structured_think("vision"));
        assert!(LoraFamily::SpeechPersona.allows_task("vision_zh"));
        assert!(LoraFamily::SpeechPersona.allows_task("vision"));
        assert!(LoraFamily::SpeechPersona.allows_task("speech_ja"));
    }

    fn build_synthetic_w4m_bytes(version: u32, mixed_three_tier: bool) -> Vec<u8> {
        let num_layers = 2u32;
        let num_experts = 4u32;
        let lut_q3 = crate::codec::fixed_uniform_huff_q3_lut();
        let dummy_slab = {
            let mut s = vec![0x22u8; 128];
            s.extend_from_slice(&[0u8; 16]);
            s
        };
        let mut cfg_obj = serde_json::json!({ "model_type": "qwen4_moe_test" });
        let mut flags = 0u32;
        let cb_raw = if mixed_three_tier {
            flags = FLAG_MIXED_PRECISION_EXPERTS | FLAG_HAS_TIER_METADATA;
            let pruned = vec![[1u64 << 0, 0, 0, 0]; 2];
            let vram = vec![[(1u64 << 1) | (1u64 << 2), 0, 0, 0]; 2];
            let pinned = vec![[1u64 << 3, 0, 0, 0]; 2];
            let tiers = vec![
                vec![TIER_PRUNED_DEAD, TIER_VRAM_RESIDENT, TIER_VRAM_RESIDENT, TIER_PINNED_RAM_CLEAN_OFFLOAD];
                2
            ];
            let codecs = vec![
                vec![
                    WeightCodec::PrunedDead as u16,
                    WeightCodec::HuffQ5MagSign as u16,
                    WeightCodec::HuffQ4 as u16,
                    WeightCodec::HuffQ3 as u16,
                ];
                2
            ];
            cfg_obj["w4m_v2_three_tier"] = serde_json::json!({
                "schema_version": 2,
                "pruned_dead_mask": pruned,
                "vram_resident_mask": vram,
                "pinned_ram_offload_mask": pinned,
                "per_expert_tier": tiers,
                "per_expert_codec": codecs,
            });
            let mut cbs = vec![0x10u8; (num_layers as usize) * 3 * HUFF_LUT_SIZE];
            for l in 0..num_layers as usize {
                let off = (l * 3 + 2) * HUFF_LUT_SIZE;
                cbs[off..off + HUFF_LUT_SIZE].copy_from_slice(&lut_q3);
            }
            cbs
        } else {
            vec![0x10u8; (num_layers as usize) * HUFF_LUT_SIZE]
        };

        let cfg_bytes = serde_json::to_vec(&cfg_obj).unwrap();
        let pad4k = |v: &[u8]| -> Vec<u8> {
            let n = align_up_usize(v.len(), PAGE_ALIGN as usize);
            let mut b = v.to_vec();
            b.resize(n, 0);
            b
        };
        let cfg_sec = pad4k(&cfg_bytes);
        let cfg_off = PAGE_ALIGN;
        let td_off = cfg_off + cfg_sec.len() as u64;
        let td_sec = Vec::<u8>::new();
        let ex_off = td_off;
        let ex_raw_len = (num_layers * num_experts) as usize * std::mem::size_of::<ExpertSlabEntry>();
        let ex_sec_len = align_up_usize(ex_raw_len, PAGE_ALIGN as usize);
        let lms_off = ex_off + ex_sec_len as u64;
        let lms_raw: Vec<u8> = (0..num_layers).flat_map(|_| 256u32.to_le_bytes()).collect();
        let lms_sec = pad4k(&lms_raw);
        let cb_off = lms_off + lms_sec.len() as u64;
        let cb_sec = pad4k(&cb_raw);

        let mut slab_cursor = cb_off + cb_sec.len() as u64;
        let mut entries = Vec::new();
        let mut slab_pages = Vec::new();
        for l in 0..num_layers as u16 {
            for e in 0..num_experts as u16 {
                if mixed_three_tier && e == 0 {
                    entries.push(ExpertSlabEntry {
                        layer: l,
                        expert_id: e,
                        codec: WeightCodec::PrunedDead as u16,
                        codebook_id: 0,
                        file_offset: 0,
                        byte_len: 0,
                        slab_crc32: 0,
                    });
                    continue;
                }
                let (codec, cb_id) = if mixed_three_tier {
                    match e {
                        1 => (WeightCodec::HuffQ5MagSign as u16, l * 3 + 1),
                        2 => (WeightCodec::HuffQ4 as u16, l * 3),
                        _ => (WeightCodec::HuffQ3 as u16, l * 3 + 2),
                    }
                } else {
                    (WeightCodec::HuffQ4 as u16, l)
                };
                entries.push(ExpertSlabEntry {
                    layer: l,
                    expert_id: e,
                    codec,
                    codebook_id: cb_id,
                    file_offset: slab_cursor,
                    byte_len: dummy_slab.len() as u32,
                    slab_crc32: 0,
                });
                let page = pad4k(&dummy_slab);
                slab_cursor += page.len() as u64;
                slab_pages.push(page);
            }
        }
        let mut ex_sec = Vec::with_capacity(ex_sec_len);
        for ent in &entries {
            ex_sec.extend_from_slice(bytemuck::bytes_of(ent));
        }
        ex_sec.resize(ex_sec_len, 0);

        let mut hdr = W4mHeader {
            magic: W4M_MAGIC,
            format_version: version,
            arch_id: ARCH_ID_QWEN4_35B_A3B,
            flags,
            num_layers: 1,
            num_total_moe_layers: num_layers,
            num_experts,
            top_k: 2,
            hidden_size: 128,
            moe_intermediate: 128,
            vocab_size: 256,
            ple_eos_token_id: DEFAULT_PLE_EOS_TOKEN_ID,
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
            _pad0: 0,
            ple_multipliers: [0; 3],
            ple_head_offsets: [0; 16],
            ple_head_vocab_sizes: [0; 16],
            config_offset: cfg_off,
            config_bytes: cfg_bytes.len() as u64,
            tensor_dir_offset: td_off,
            tensor_dir_count: 0,
            expert_index_offset: ex_off,
            layer_max_slab_offset: lms_off,
            codebook_offset: cb_off,
            codebook_bytes: cb_raw.len() as u64,
            ple_offset: 0,
            ple_bytes: 0,
            total_file_bytes: slab_cursor,
            header_blake3: [0u8; 32],
            _reserved: [0u8; 56],
        };
        let hpad = vec![0u8; PAGE_ALIGN as usize - 512];
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytemuck::bytes_of(&hdr));
        hasher.update(&hpad);
        hasher.update(&cfg_sec);
        hasher.update(&td_sec);
        hasher.update(&ex_sec);
        hasher.update(&lms_sec);
        hasher.update(&cb_sec);
        hdr.header_blake3 = *hasher.finalize().as_bytes();

        let mut file_bytes = Vec::with_capacity(slab_cursor as usize);
        file_bytes.extend_from_slice(bytemuck::bytes_of(&hdr));
        file_bytes.extend_from_slice(&hpad);
        file_bytes.extend_from_slice(&cfg_sec);
        file_bytes.extend_from_slice(&td_sec);
        file_bytes.extend_from_slice(&ex_sec);
        file_bytes.extend_from_slice(&lms_sec);
        file_bytes.extend_from_slice(&cb_sec);
        for p in slab_pages {
            file_bytes.extend_from_slice(&p);
        }
        file_bytes
    }

    pub(crate) fn build_synthetic_three_tier_w4m_bytes_inner() -> Result<Vec<u8>> {
        Ok(build_synthetic_w4m_bytes(W4M_FORMAT_VERSION, true))
    }

    #[test]
    fn w4m_v1_compat_and_v2_mixed_precision_three_tier_isolation() {
        let tmp = std::env::temp_dir().join("wife_infer_w4m_v1_v2_mix_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let v1_path = tmp.join("legacy_v1.w4m");
        std::fs::write(&v1_path, build_synthetic_w4m_bytes(W4M_FORMAT_VERSION_V1, false)).unwrap();
        let v1 = W4mFile::open(&v1_path).unwrap();
        v1.verify_header_blake3().unwrap();
        assert_eq!(v1.header.format_version, 1);
        assert!(v1.three_tier_plan().is_none());
        assert!(!v1.is_expert_pruned_dead(0, 0));

        let v2_path = tmp.join("mixed_v2.w4m");
        std::fs::write(&v2_path, build_synthetic_w4m_bytes(W4M_FORMAT_VERSION, true)).unwrap();
        let v2 = W4mFile::open(&v2_path).unwrap();
        v2.verify_header_blake3().unwrap();
        assert_eq!(v2.header.format_version, 2);
        let plan = v2.three_tier_plan().expect("v2 three-tier plan must be present");
        assert_eq!(plan.tier_counts(), (2, 4, 2));
        assert!(v2.is_expert_pruned_dead(0, 0));
        assert!(!v2.is_expert_pruned_dead(0, 3));

        let dead_entry = v2.expert_entry(0, 0).unwrap();
        assert!(v2.expert_slab_bytes(dead_entry).is_err());
        assert!(v2.read_expert_slabs_coalesced(&[(0, 0)], 4096).is_err());
        assert!(v2.read_expert_slabs_coalesced(&[(0, 1), (0, 3)], 4096).is_ok());

        let part = plan.partition_topk(0, &[1, 3, 2]).unwrap();
        assert_eq!(part.vram_resident_slots, vec![(0, 1), (2, 2)]);
        assert_eq!(part.pinned_offload_slots, vec![(1, 3)]);
        assert_eq!(part.vram_slot_mask, 0b101);
        assert_eq!(part.offload_slot_mask, 0b010);
        assert!(plan.partition_topk(0, &[1, 0]).is_err());

        let est = crate::vram_guard::estimate_three_tier_residency(plan, 128, 128, 2, 1024);
        assert_eq!(est.tier0_pruned_count, 2);
        assert_eq!(est.tier0_vram_bytes, 0);
        assert_eq!(est.tier0_pinned_bytes, 0);
        assert!(est.tier1_vram_bytes > 0);
        assert!(est.tier2_pinned_bytes > 0);
        assert!(est.staging_vram_bytes > 0);

        let bad_mask = TaskMaskTable::from_json_with_shape(
            TaskMaskFileJson {
                schema_version: 2,
                language: "ja".into(),
                task_id: "speech_ja".into(),
                layers: vec![
                    LayerMaskJson { layer: 0, keep_experts: vec![0, 1], expert_mass: vec![0.5, 0.5] },
                    LayerMaskJson { layer: 1, keep_experts: vec![1, 2], expert_mass: vec![0.5, 0.5] },
                ],
                pruned_dead_mask: Some(vec![vec![1u64 << 0]; 2]),
                ..Default::default()
            },
            1,
            2,
            4,
        );
        assert!(bad_mask.is_err());

        let ok_82 = TaskMaskTable::from_json_with_shape(
            TaskMaskFileJson {
                schema_version: 2,
                language: "ja".into(),
                task_id: "speech_ja".into(),
                layers: vec![
                    LayerMaskJson { layer: 0, keep_experts: vec![1, 2], expert_mass: vec![0.6, 0.4] },
                    LayerMaskJson { layer: 1, keep_experts: vec![1, 3], expert_mass: vec![0.7, 0.3] },
                ],
                pruned_dead_mask: Some(vec![vec![1u64 << 0]; 2]),
                layer_router_temp: Some(vec![1.15, 0.92]),
                layer_routed_scale: Some(vec![1.05, 0.98]),
                ..Default::default()
            },
            1,
            2,
            4,
        )
        .unwrap();
        // Verify compact 1-word bitmask (matching Python bool_matrix_to_bitmasks for E <= 64) deserializes cleanly.
        let compact_cfg: W4mThreeTierConfig = serde_json::from_value(serde_json::json!({
            "schema_version": 2,
            "pruned_dead_mask": [[1]],
            "vram_resident_mask": [[6]],
            "pinned_ram_offload_mask": [[8]],
            "per_expert_tier": [[0, 1, 1, 2]],
            "per_expert_codec": [[0, 31, 30, 32]]
        }))
        .unwrap();
        let compact_plan = ThreeTierExpertPlan::from_config(&compact_cfg, 1, 4).unwrap();
        assert_eq!(compact_plan.tier_of(0, 0), Some(ExpertTier::PrunedDead));
        assert_eq!(compact_plan.tier_of(0, 3), Some(ExpertTier::PinnedRamCleanOffload));
        assert_eq!(ok_82.layer_router_temp.as_deref(), Some(&[1.15f32, 0.92][..]));
        assert_eq!(ok_82.layer_routed_scale.as_deref(), Some(&[1.05f32, 0.98][..]));

        let cal = RouterCalibrationTable::from_tables(&[ok_82]).unwrap();
        assert_eq!(
            cal.task_router_temp.get(&TaskId("speech_ja".into())).map(Vec::as_slice),
            Some(&[1.15f32, 0.92][..])
        );
        assert_eq!(
            cal.task_routed_scale.get(&TaskId("speech_ja".into())).map(Vec::as_slice),
            Some(&[1.05f32, 0.98][..])
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn active_union_plan_allows_listen_mixed_languages_and_carries_router_calibration() {
        let speech = TaskMaskTable::from_json_with_shape(
            TaskMaskFileJson {
                schema_version: 2,
                language: "ja".into(),
                task_id: "speech_ja".into(),
                layers: vec![
                    LayerMaskJson { layer: 0, keep_experts: vec![0, 1], expert_mass: vec![0.6, 0.4] },
                    LayerMaskJson { layer: 1, keep_experts: vec![1, 2], expert_mass: vec![0.7, 0.3] },
                ],
                layer_router_temp: Some(vec![1.1, 0.95]),
                layer_routed_scale: Some(vec![1.02, 0.97]),
                ..Default::default()
            },
            1,
            2,
            4,
        )
        .unwrap();
        let listen_shared = TaskMaskTable::from_json_with_shape(
            TaskMaskFileJson {
                schema_version: 2,
                language: "shared".into(),
                task_id: "listen".into(),
                layers: vec![
                    LayerMaskJson { layer: 0, keep_experts: vec![0, 2], expert_mass: vec![0.5, 0.5] },
                    LayerMaskJson { layer: 1, keep_experts: vec![0, 3], expert_mass: vec![0.5, 0.5] },
                ],
                ..Default::default()
            },
            1,
            2,
            4,
        )
        .unwrap();
        let listen_his = TaskMaskTable::from_json_with_shape(
            TaskMaskFileJson {
                schema_version: 2,
                language: "zh".into(),
                task_id: "listen_his_zh".into(),
                layers: vec![
                    LayerMaskJson { layer: 0, keep_experts: vec![1, 3], expert_mass: vec![0.5, 0.5] },
                    LayerMaskJson { layer: 1, keep_experts: vec![2, 3], expert_mass: vec![0.5, 0.5] },
                ],
                ..Default::default()
            },
            1,
            2,
            4,
        )
        .unwrap();
        let plan = ActiveUnionPlan::build(&[speech, listen_shared, listen_his], None).unwrap();
        assert_eq!(plan.num_layers(), 2);
        assert_eq!(plan.num_experts(), 4);
        assert!(plan.task_bitmasks.contains_key(&TaskId("speech_ja".into())));
        assert!(plan.task_bitmasks.contains_key(&TaskId("listen".into())));
        assert!(plan.task_bitmasks.contains_key(&TaskId("listen_his_zh".into())));
        assert!(!plan.router_calibration.is_empty());
        assert_eq!(
            plan.router_calibration
                .task_router_temp
                .get(&TaskId("speech_ja".into()))
                .map(Vec::as_slice),
            Some(&[1.1f32, 0.95][..])
        );
        assert_eq!(
            plan.router_calibration
                .task_routed_scale
                .get(&TaskId("speech_ja".into()))
                .map(Vec::as_slice),
            Some(&[1.02f32, 0.97][..])
        );
    }

    #[test]
    fn router_stats_accumulator_and_dump_builder_math() {
        let mut acc = RouterStatsAccumulator::new(2, 4);
        // Prefill: 2 tokens on layer 0 and layer 1.
        // Token 0 logits: [0, 0, 0, 0] -> uniform 0.25 each; top-2 = [0, 1].
        // Token 1 logits: [2, 0, 0, 0] -> e^2 / (e^2 + 3) on expert 0; top-2 = [0, 2].
        let prefill_logits = [0.0f32, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0];
        let prefill_ids = [0i32, 1, 0, 2];
        acc.record_layer_batch(RouterLayerBatch {
            layer: 0,
            m_tokens: 2,
            top_k: 2,
            phase: RouterStatsPhase::Prefill,
            logits: &prefill_logits,
            top_ids: &prefill_ids,
        });
        acc.record_layer_batch(RouterLayerBatch {
            layer: 1,
            m_tokens: 2,
            top_k: 2,
            phase: RouterStatsPhase::Prefill,
            logits: &prefill_logits,
            top_ids: &prefill_ids,
        });
        // Decode: 1 token on layer 0 and layer 1.
        let decode_logits = [0.0f32, 3.0, 0.0, 0.0];
        let decode_ids = [1i32, 3];
        acc.record_layer_batch(RouterLayerBatch {
            layer: 0,
            m_tokens: 1,
            top_k: 2,
            phase: RouterStatsPhase::Decode,
            logits: &decode_logits,
            top_ids: &decode_ids,
        });
        acc.record_layer_batch(RouterLayerBatch {
            layer: 1,
            m_tokens: 1,
            top_k: 2,
            phase: RouterStatsPhase::Decode,
            logits: &decode_logits,
            top_ids: &decode_ids,
        });

        assert_eq!(acc.prefill_tokens, 2);
        assert_eq!(acc.decode_tokens, 1);
        let prefill_sum_l0: f64 = acc.prefill_mass_sum[0].iter().sum();
        let decode_sum_l0: f64 = acc.decode_mass_sum[0].iter().sum();
        assert!((prefill_sum_l0 - 2.0).abs() < 1e-6);
        assert!((decode_sum_l0 - 1.0).abs() < 1e-6);
        assert_eq!(acc.prefill_top8_hits[0], vec![2, 1, 1, 0]);
        assert_eq!(acc.decode_top8_hits[0], vec![0, 1, 0, 1]);

        let mut builder = RouterStatsDumpBuilder::new(2, 4);
        builder.set_model_metadata("a".repeat(64), 2048, 512);
        builder.add_probe_with_role("speech_ja", "positive", &acc);
        builder.add_probe_with_role("speech_ja", "positive", &acc);
        builder.add_probe_with_role("neg_refusal", "negative", &acc);
        let dump = builder.finish();
        assert_eq!(dump.base_model_blake3, "a".repeat(64));
        assert_eq!(dump.hidden_size, 2048);
        assert_eq!(dump.moe_intermediate, 512);
        let grp = dump.groups.get("speech_ja").unwrap();
        assert_eq!(grp.role, "positive");
        assert_eq!(grp.count, 2);
        assert_eq!(grp.prefill_tokens, 4);
        assert_eq!(grp.decode_tokens, 2);
        assert_eq!(grp.prefill_top8_hits[0], vec![4, 2, 2, 0]);
        assert_eq!(grp.decode_top8_hits[0], vec![0, 2, 0, 2]);
        let neg = dump.groups.get("neg_refusal").unwrap();
        assert_eq!(neg.role, "negative");
        assert_eq!(neg.count, 1);

        // Verify exact serialized JSON keys match calibrate_local_quant_masks.py verbatim.
        let val = serde_json::to_value(&dump).unwrap();
        assert_eq!(val["base_model_blake3"], "a".repeat(64));
        assert_eq!(val["hidden_size"], 2048);
        assert_eq!(val["moe_intermediate"], 512);
        assert!(val["groups"]["speech_ja"].get("prefill_mass").is_some());
        assert!(val["groups"]["speech_ja"].get("decode_mass").is_some());
        assert!(val["groups"]["speech_ja"].get("prefill_mass_sum").is_none());
        assert!(val["groups"]["speech_ja"].get("decode_mass_sum").is_none());
        assert_eq!(val["groups"]["speech_ja"]["role"], "positive");
        assert_eq!(val["groups"]["neg_refusal"]["role"], "negative");
    }

    #[test]
    fn unmasked_for_w4m_activates_all_non_dead_experts_only() {
        let bytes = build_synthetic_three_tier_w4m_bytes_inner().unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_unmasked_w4m_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("synth_3tier.w4m");
        std::fs::write(&path, &bytes).unwrap();
        let w4m = W4mFile::open(&path).unwrap();

        let plan = ActiveUnionPlan::unmasked_for_w4m(&w4m, "ja", "zh").unwrap();
        assert_eq!(plan.num_layers(), w4m.header.num_total_moe_layers as usize);
        assert_eq!(plan.num_experts(), w4m.header.num_experts as usize);
        // Synthetic three-tier w4m has expert 0 as PrunedDead and experts 1, 2, 3 live.
        for l in 0..plan.num_layers() {
            assert_eq!(plan.layer_union_experts[l], vec![1, 2, 3]);
            assert!(!plan.layer_union_experts[l].contains(&0));
        }
        assert!(plan.task_bitmasks.contains_key(&TaskId("speech_ja".into())));
        assert!(plan.task_bitmasks.contains_key(&TaskId("subtitle".into())));
        assert!(plan.task_bitmasks.contains_key(&TaskId("listen".into())));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
pub(crate) fn build_synthetic_three_tier_w4m_bytes() -> Result<Vec<u8>> {
    tests::build_synthetic_three_tier_w4m_bytes_inner()
}
