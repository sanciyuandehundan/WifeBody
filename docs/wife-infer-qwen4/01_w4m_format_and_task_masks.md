# 01. Single-Copy Container Format (`.w4m` v2) & Per-Task Mask Specification

> **Core Goal**: Store exactly **1 copy** of the complete **41-layer (40 main + `blk.40` MTP) x 256-expert** model + shared backbone + 27-layer ViT + PLE on disk; load only the **union slice** required for the active Japanese companion task suite (`her_lang = ja` + `his_lang` subtitles); keep shared experts **once** in VRAM; switch task masks in microseconds via 256-bit bitmaps; execute atomic diff-reloads when switching brain manifests or mask profiles.

---

## 1. Four Permanent Offline Weight Normalizations

Before writing `.w4m` v2 to disk, `pack_w4m.py` enforces four source-level normalizations to eliminate runtime channel mismatches, norm-offset bugs, and LoRA drift:

1. **Unified 41-Layer Expert Indexing**: `blk.40` (`mtp.layers.0`) also contains 256 routed experts. All `41 x 256 = 10,496` routed experts share one `ExpertSlabIndex` and one per-task mask-pruning pipeline.
2. **Offline Gemma Zero-Centered `1 + w` Folding**:
   - All zero-centered RMSNorm weights in the official checkpoint (`rms_norm(x) * (1 + w)`—81 `hc_norm` tensors across 40x2 layer norms + final `hyper_connection_mixer` + MTP, `q_norm`/`k_norm`, `indexer.{q,k}_layernorm`, and Layer-1 PLE `norm_key`/`norm_query`/`norm_conv`) are folded offline into `w' = 1.0 + w` (`TENSOR_FLAG_NORM_FOLDED_PLUS_ONE`).
   - **Sole Exception**: The 30 `linear_attn.norm.weight` tensors (GDN gated output norm) use standard weights and **must never have `+1` added**.
   - Runtime kernels execute uniform `rms_norm(x) * w'` with zero branches.
3. **Native HF GDN GQA Layout (`h_k = h_v >> 1`, Zero Reordering)**:
   - Retain Hugging Face's native `repeat_interleave(2)` channel layout verbatim so runtime `.w4lora` adapters align 1:1 with cloud PyTorch training channels. CUDA kernels map `16 k_heads -> 32 v_heads` with a single bit-shift (`h_k = h_v >> 1`).
4. **4096B Disk Alignment + 256B VRAM Stride + 16B `uint4` Guard**:
   - Every `ExpertSlab` starts on a 4096B boundary on disk (enabling coalesced async reads) and ends with 16 zero guard bytes (`QUANT_GUARD_BYTES`) so GPU 128-bit `uint4` vector loads never read out of bounds.
   - `layer_max_slab_bytes[41]` (rounded up to 256B) provides fixed-stride GPU LRU slots in Game mode.

---

## 2. `.w4m` v2 Binary Container Layout

Authoritative Rust definitions: [w4m.rs](../../crates/wife-infer/src/w4m.rs) (byte-for-byte aligned with `WifeBrain/tools/qwen4_engine/w4m_format.py`).

### 2.1 File Sections

```text
+-----------------------------------------------------------------------+
| 0x0000  W4mHeader (512 bytes, magic = "W4M\0", version = 2)           |
|         Contains exact 64-bit PLE hash tables (never cast to FP32!)   |
+-----------------------------------------------------------------------+
|         ModelConfigJson (padded to 4096B)                             |
|         Exact Qwen4 text_config + vision_config + tokenizer vocab/bpe |
+-----------------------------------------------------------------------+
|         TensorDirectory (array of TensorDesc, padded to 4096B)        |
|         Dense / GDN / QSA / Shared / HC / final_mixer / lm_head / ViT |
+-----------------------------------------------------------------------+
|         ExpertSlabIndex (41 x 256 = 10,496 entries, 4KB-aligned)      |
|         + layer_max_slab_bytes[41] (256B-aligned stride per layer)    |
+-----------------------------------------------------------------------+
|         CodebookTable (HuffQ4 / HuffQ5MagSign 128B LUTs, 4KB-aligned) |
+-----------------------------------------------------------------------+
|         Section A: Dense & Shared Backbone Blobs (4KB-aligned)        |
|           - embed_tokens (row-aligned, loaded into Pinned RAM only)   |
|           - 30x GDN + 10x QSA + 40x Shared/HC/Router + final_mixer    |
|           - lm_head (Q6K) + blk.40 MTP Dense/QSA/HC/Shared            |
|           - Layer-1 PLE key_proj / value_proj / conv1d / norms        |
+-----------------------------------------------------------------------+
|         Section B: Vision Tower Blobs (4KB-aligned)                   |
|           - 27-layer Qwen4 ViT (standard LayerNorm+bias) + Merger     |
+-----------------------------------------------------------------------+
|         Section C: Routed Expert Slabs (10,496 slabs, 4KB-aligned)    |
|           - Slab(l, e) = SlabHeader(64B) + gate_up + down + 16B guard |
+-----------------------------------------------------------------------+
|         Section D: Layer-1 PLE N-gram Table (companion PLE GGUF/.w4ple)|
|           - 16 heads x 10M x 128 dim, Q8_0 (21.76 GB), 4KB-aligned    |
+-----------------------------------------------------------------------+
```

### 2.2 Binary Structs (`#[repr(C)]`, Little-Endian)

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct W4mHeader {
    pub magic: [u8; 4],                  // *b"W4M\0"
    pub format_version: u32,             // 2
    pub arch_id: u32,                    // 1 = Qwen4-35B-A3B-MoE-Hybrid
    pub flags: u32,                      // bit0=has_vision, bit1=has_mtp, bit2=inline_ple
    pub num_layers: u32,                 // 40 (main)
    pub num_total_moe_layers: u32,       // 41 (including blk.40 MTP)
    pub num_experts: u32,                // 256
    pub top_k: u32,                      // 8
    pub hidden_size: u32,                // 2048
    pub moe_intermediate: u32,           // 512
    pub vocab_size: u32,                 // 248320
    pub ple_eos_token_id: u32,           // 248044
    pub image_token_id: u32,             // 248056
    pub _pad0: u32,
    // Exact 64-bit PLE hash constants (45-bit multipliers; never truncate to FP32)
    pub ple_multipliers: [u64; 3],       // layer_multipliers[0..3]
    pub ple_head_offsets: [u64; 16],     // ngram_heads_offsets[0..16]
    pub ple_head_vocab_sizes: [u64; 16], // ngram_heads_vocab_sizes[0..16]
    // Section offsets
    pub config_offset: u64,
    pub config_bytes: u64,
    pub tensor_dir_offset: u64,
    pub tensor_dir_count: u64,
    pub expert_index_offset: u64,        // 41 * 256 = 10,496 entries
    pub layer_max_slab_offset: u64,      // [u32; 41]
    pub codebook_offset: u64,
    pub codebook_bytes: u64,
    pub ple_offset: u64,
    pub ple_bytes: u64,
    pub total_file_bytes: u64,           // Routine boot verifies file size (no full SHA-256)
    pub header_blake3: [u8; 32],         // Covers Header + Config + Directory + Index + Codebook
    pub _reserved: [u8; 56],
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightCodec {
    Fp16 = 1,
    Bf16 = 2,
    Fp32 = 3,
    Q8_0 = 10,          // PLE lookup rows / sensitive projections
    Q6K = 11,           // lm_head / DeltaNet / QSA / Shared / HC / ViT
    // Reserved retired codec IDs (20, 21); rejected at load time, do not reuse.
    HuffQ4 = 30,        // Bounded 7-bit Huffman 4-bit (L4-L33)
    HuffQ5MagSign = 31, // Magnitude(7-bit Huff) + NonZero-Sign 5-bit (L0-3, L34-40)
    HuffQ3 = 32,        // Bounded 7-bit Huffman 3-bit (cold/offload tier)
    FixedQ4 = 40,       // Unpacked GPU-resident 4-bit fixed-width slab
    FixedQ5 = 41,       // Unpacked GPU-resident 5-bit bitplane slab
    FixedQ3 = 42,       // Unpacked GPU-resident 3-bit fixed-width slab
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpertSlabEntry {
    pub layer: u16,                      // 0..=40 (40 = blk.40 MTP)
    pub expert_id: u16,                  // 0..=255
    pub codec: u16,                      // WeightCodec
    pub codebook_id: u16,                // Index into 128-entry LUT
    pub file_offset: u64,                // Strictly 4096B aligned
    pub byte_len: u32,                   // Physical size (64B header + payload + 16B guard)
    pub slab_crc32: u32,                 // Checked on ingest/debug only
}

/// Fixed 64-byte per-slab header so GPU kernels locate every sub-stream in O(1)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpertSlabHeader {
    pub gate_up_scales_off: u32,         // FP16 group-128 scales
    pub gate_up_tile_offs_off: u32,      // Per-row/tile bit_offset table
    pub gate_up_huff_off: u32,           // Canonical Huffman bitstream
    pub gate_up_sign_off: u32,           // HuffQ5MagSign non-zero sign stream (0 for HuffQ4)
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
```

### 2.3 Layer Precision Tiers & `HuffQ5MagSign`

- **Zero 3-bit / IQ3 quantization anywhere**.
- **Dense / GDN / QSA / Shared / HC / `final_mixer` / `lm_head` / MTP Dense / ViT**: `Q6K` (1D norms, biases, routers, conv1d remain `FP16`/`FP32`).
- **Routed Experts (41 x 256 = 10,496)**:
  - **Sensitive Entry & Exit Layers (`L0–L3`, `L34–L39`, `blk.40` MTP — 11 layers)**: **`HuffQ5MagSign`** encodes 4-bit magnitude `|q| in [0..15]` via bounded 7-bit canonical Huffman plus 1 sign bit **only when `q != 0`**, achieving ~4.26–4.45 bpp (~1.60–1.67 MiB/expert) with bit-exact 5-bit reconstruction.
  - **Middle Layers (`L4–L33` — 30 layers)**: **`HuffQ4`** bounded 7-bit canonical Huffman, achieving ~3.17–3.75 bpp (~1.19–1.40 MiB/expert) with bit-exact 4-bit reconstruction.
  - Total single-copy `.w4m` v2 disk size (excluding companion PLE): ~17.35 GiB (`18,629,824,512` bytes on the official `qwen4-wife-official.w4m` build).

---

## 3. Pure-Japanese Per-Task Optimal Mask Schema

Companion speech runs strictly in Japanese (`her_lang = ja`); auxiliary tasks follow `(her_lang = ja, his_lang)` where `subtitle` translates Japanese `voice` into `his_lang` when `his_lang != ja`:

| `task_id` | Language Scope | Responsibility | Fusion Hotness Weight |
|---|---|---|---|
| `speech_ja` | Pure Japanese (`her_lang = ja`) | Companion dialogue (`voice` + `voice_kana`), CoSER inner thought, vocal/spatial `body`, intimacy, sleep ASMR | `0.75` |
| `listen` / `act` | Follows active `(ja, his_lang)` | Auditory comprehension, tool & desktop action JSON decisions | `0.10` |
| `subtitle` | Active when `his_lang != ja` | Non-preemptible async `his_lang` subtitle translation for Japanese `voice` | `0.08` |
| `profile` / `reflect` / `episodic_bridge` / `vision` / `calculator` | Follows active `(ja, his_lang)` | Profile memory, narrative reflection, soft-watermark archive, vision, structured arithmetic | `0.07` |

```json
{
  "schema_version": 2,
  "base_model_blake3": "<32-byte hex matching W4mHeader.header_blake3>",
  "language": "ja",
  "task_id": "speech_ja",
  "calibration_meta": {
    "probe_count": 512,
    "energy_retained": 0.9954,
    "kl_divergence_vs_256e": 0.0038,
    "created_at": "2026-12-25T00:00:00Z"
  },
  "layers": [
    {
      "layer": 0,
      "keep_experts": [0, 3, 7, 12],
      "expert_mass": [0.0412, 0.0985, 0.0173, 0.0640]
    }
  ]
}
```

- `layers` contains exactly **41 entries** (`0..=40`, including `blk.40` MTP).
- `expert_mass` stores calibrated normalized expected routing mass aligned 1:1 with `keep_experts`.

---

## 4. Union Loading, Shared VRAM Pool & Atomic Diff-Reload

```rust
#[derive(Clone, Debug)]
pub struct ActiveUnionPlan {
    pub num_layers: usize,
    pub num_experts: usize,
    pub layer_union_experts: Vec<Vec<u16>>,
    pub global_to_pool_slot: Vec<Vec<i16>>,
    pub task_bitmasks: HashMap<TaskId, Vec<[u64; 4]>>,
    pub task_router_bias: HashMap<TaskId, Vec<Vec<u16>>>,
    pub layer_weighted_mass: Vec<Vec<(u16, f32)>>,
}
```

- Typical Japanese task-suite union spans ~4,150 expert instances (~4,040 across `L0–L39` + ~110 in `blk.40` MTP), cutting active footprints by ~60.5% while preserving **`max_diff == 0`** per-task routing parity.
- **6-Step Atomic Profile / `his_lang` Mask Diff-Reload (`<= 1.2 s`)**:
  1. Drain and pause active requests across main and branch contexts.
  2. Reset Paged KV, 30L GDN states/conv buffers, Layer-1 PLE 9-step dilated conv state, and the 4-slot anchor ring.
  3. Recompute `enabled_tasks` and compute `diff_evict = old \ new` and `diff_load = new \ old`.
  4. Retain `old ∩ new` experts in place (zero copy), free `diff_evict`, and asynchronously read coalesced `diff_load` ranges.
  5. Swap active `.w4lora` adapters (strongly typed by `LoraFamily` and `(her_lang, his_lang)`) and 16-dim `.w4cv` table.
  6. Atomically publish updated `global_to_pool_slot`, `task_bitmasks`, and `ActiveLoraSlots[4]`.

---

## 5. Shelf Manifest ([models_shelf.rs](../../crates/wife-services/src/engines/models_shelf.rs)) & Steering ([steering.rs](../../crates/wife-mind/src/domain/steering.rs)) Contract

- Sole native backend identifiers: `BACKEND_WIFE_INFER_NATIVE = "wife_infer_native"` and `ARCH_QWEN4_MOE = "qwen4_moe_hybrid"`.
- Zero legacy external-server executable fields: `models_shelf.rs` strictly validates `.w4m` v2 (`W4M_MAGIC`, `W4M_FORMAT_VERSION = 2`, byte length, and `header_blake3`), companion PLE file, `mask_dir`, `.w4lora` adapters (`W4LORA_MAGIC`), and single-file `.w4cv` control vectors (`W4CV_MAGIC`).
- `steering.rs` binds all 16 canonical emotions (`CANONICAL_EMOTIONS_16`) to single-file `.w4cv` tensor indices with per-emotion `(per_unit, max)` scaling and `DEFAULT_TOTAL_L1_CAP = 7.5` (overridable by manifest `total_l1_cap`).
