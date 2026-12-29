#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// Masked Top-K router:
//   Applies 256-bit task mask [4 x u64] BEFORE softmax/topk (or masks logits to -inf),
//   normalizes top-K weights to sum to 1.0, and maps global expert IDs -> pool slots.
//   NOTE: Matches exact doc 01/02 behavior: mask excludes inactive experts cleanly.
int qwen4_router_masked_top8(
    const float* hidden_states,       // [T, hidden]
    const float* gate_weight,         // [num_experts, hidden]
    const uint64_t* mask_u64x4,       // [4] 256-bit task mask
    const int16_t* global_to_slot,    // [num_experts] (-1 if absent)
    int32_t* out_expert_ids,          // [T, top_k]
    int16_t* out_pool_slots,          // [T, top_k]
    float* out_weights,               // [T, top_k]
    int t,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
);

// Q6_K matrix-vector / matrix-matrix multiplication: y[t, r] = sum_c W_q6k[r, c] * x[t, c]
int qwen4_q6k_gemv_gemm(
    const uint8_t* w_q6k,   // [rows, (cols / 256) * 210]
    const float* x,         // [t, cols]
    float* y,               // [t, rows]
    int t,
    int rows,
    int cols,
    cudaStream_t stream
);

// Q6_K GEMV/GEMM with optional epilogue: y[t, r] = silu(dot * scale) (if apply_silu != 0)
int qwen4_q6k_gemv_silu_scale(
    const uint8_t* w_q6k,
    const float* x,
    float* y,
    int t,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    cudaStream_t stream
);

// Pre-allocated tiny workspace eliminating per-call allocation
// and enabling full 66-SM Graph-capturable MoE & Router execution.
// When `staging_base != nullptr`, cold slabs inside [host_base, host_end) are
// burst-copied contiguously via coalesced uint4 PCIe reads into VRAM staging first!
struct Qwen4MoeWorkspace {
    float* h_act;                   // [max_m * top_k * 2 * inter] (legacy fallback)
    float* y_tmp;                   // [max_m * top_k * hidden] (legacy fallback)
    float* sh_gate;                 // [max_m * inter]
    float* sh_up;                   // [max_m * inter]
    float* sh_scale;                // [max_m]
    float* router_logits;           // [max_m * num_experts]
    uint8_t* staging_base;          // [top_k * staging_stride] VRAM burst staging (nullable)
    size_t staging_stride;          // 256B-aligned max slab size
    uint64_t host_base;             // start of PinnedMappedBuffer host mirror
    uint64_t host_end;              // end of PinnedMappedBuffer host mirror
    const uint32_t* all_slab_sizes; // [num_total_layers * num_experts] byte lengths
    const uint8_t** effective_ptrs; // [top_k] resolved VRAM/unpacked slab pointers
    int num_experts;                // stride into all_slab_sizes
    void* x_q8;                     // [max_m * (hidden / 32)] BlockQ8_1 (nullable)
    void* h_q8;                     // [max_m * top_k * (inter / 32)] BlockQ8_1 (nullable)
    uint8_t* unpack_scratch;        // [top_k * unpack_stride] VRAM Scheme-alpha cold unpack (nullable)
    size_t unpack_stride;           // 256B-aligned max fixed slab size (2,015,488B for Q5)
};

// Fixed-length Scheme-alpha expert slab header (codec 40 = FixedQ4, 41 = BitplaneQ5, 42 = FixedQ3).
// `codec` sits at byte offset 42, IDENTICAL to ExpertSlabHeaderDev, so any slab pointer
// can dispatch cleanly by reading offset 42 (compile-time verified via static_assert)!
struct alignas(16) Qwen4FixedExpertHeader {
    uint32_t gu_scales_off;    // 64
    uint32_t gu_low4_off;      // align16(64 + 2*inter*(hidden/128)*2)
    uint32_t gu_hi1_off;       // 0 for FixedQ4/FixedQ3, align16(gu_low4_off + 2*inter*(hidden/32)*16) for BitplaneQ5
    uint32_t dn_scales_off;    // align16(end of gu)
    uint32_t dn_low4_off;      // align16(dn_scales_off + hidden*(inter/128)*2)
    uint32_t dn_hi1_off;       // 0 for FixedQ4/FixedQ3, align16(dn_low4_off + hidden*(inter/32)*16) for BitplaneQ5
    uint32_t total_bytes;      // aligned up to 256B
    uint32_t _pad0[3];         // bytes 28..40
    uint16_t hidden;           // bytes 40..42
    uint16_t codec;            // bytes 42..44 (40 = FixedQ4, 41 = BitplaneQ5, 42 = FixedQ3) -- matches ExpertSlabHeader!
    uint16_t inter;            // bytes 44..46
    uint16_t _pad1;            // bytes 46..48
    uint32_t reserved[4];      // bytes 48..64
};

// ProMoE out-of-order masked subset compute parameters (tier-1 resident phase vs tier-2 staged phase).
struct Qwen4ProMoESubsetParams {
    uint32_t slot_mask;     // bit k == 1 => execute top-k slot k
    int unpack_first;       // non-zero => unpack compressed HuffQ3/Q4/Q5 slabs in slot_mask into ws.unpack_scratch
    int overwrite;          // 1 => overwrite y_out (Tier-1 phase), 0 => accumulate into y_out (Tier-2 phase)
    int quantize_x;         // 1 => quantize x -> ws.x_q8 before compute, 0 => reuse ws.x_q8
    int hidden;
    int inter;
    int top_k;
};

// ProMoE out-of-order masked subset compute I/O pointers.
struct Qwen4ProMoESubsetIo {
    const float* x;
    const float* top_weights;
    const uint8_t* const* eff_ptrs;
    const uint8_t* codebooks_lut;
    float* y_out;
};

// ProMoE out-of-order subset MoE compute: executes ONLY top-k slots enabled in `params.slot_mask`.
// Allows Tier-1 VRAM experts + Shared Expert to run on compute_stream while Tier-2 HuffQ3 slabs
// stream asynchronously over PCIe 4.0 on copy_stream into the double-buffered staging slab.
int qwen4_promoe_compute_subset_ws(
    Qwen4ProMoESubsetIo io,
    Qwen4MoeWorkspace ws,
    Qwen4ProMoESubsetParams params,
    cudaStream_t stream
);

// Exact byte size (256B aligned) of a Scheme-alpha fixed slab.
size_t qwen4_fixed_slab_bytes(int codec, int hidden, int inter);

// Quantize FP32 [batch, nb * 32] -> BlockQ8_1 [batch, nb] (40B per 32 elems).
int qwen4_quantize_q8_1(
    const float* x,
    void* out_q8,
    int nb,
    int batch,
    cudaStream_t stream
);

// Fast Q6_K GEMV consuming pre-quantized BlockQ8_1 [m, cols / 32].
int qwen4_q6k_gemv_from_q8(
    const uint8_t* w_q6k,
    const void* x_q8,
    float* y,
    int m,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    int add_inplace,
    cudaStream_t stream
);

// Batch GPU unpack: Huffman / Marlin slabs -> Scheme-alpha FixedQ4(40) / BitplaneQ5(41).
// Each job unpacks src_ptrs[i] -> dst_ptrs[i]. Zero host overhead!
int qwen4_unpack_huff_to_fixed_batch(
    const uint8_t* const* src_ptrs,
    uint8_t* const* dst_ptrs,
    const uint8_t* codebooks_lut,
    int count,
    int hidden,
    int inter,
    cudaStream_t stream
);

// Single-slab GPU unpack into dst (for unit test & cold miss verification).
int qwen4_unpack_huff_to_fixed_single(
    const uint8_t* src_slab,
    uint8_t* dst_fixed,
    const uint8_t* codebooks_lut,
    int hidden,
    int inter,
    cudaStream_t stream
);

// Direct Scheme-alpha FixedQ4(40)/BitplaneQ5(41) MoE fused kernel (with on-the-fly cold unpack fallback).
int qwen4_fixed_moe_fused_ws(
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    const uint8_t* codebooks_lut,
    const void* sh_gate_w,
    int sh_gate_q6,
    const void* sh_up_w,
    int sh_up_q6,
    const void* sh_down_w,
    int sh_down_q6,
    const float* sh_gate_inp,
    float* y_out,
    Qwen4MoeWorkspace ws,
    int layer_idx,
    int t,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

// True weight-reuse M=2 Union-Dedup Scheme-alpha FixedQ4(40)/BitplaneQ5(41) MoE kernel.
// Deduplicates active top-K experts across row 0 & row 1 (n_uniq <= 2*top_k <= 16),
// loading every overlapping expert's HBM weight ONCE and computing both rows in registers!
// REQUIRES all selected slabs to be VRAM-resident FixedQ4(40) or BitplaneQ5(41).
int qwen4_fixed_moe_fused_m2_union_ws(
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    const void* sh_gate_w,
    int sh_gate_q6,
    const void* sh_up_w,
    int sh_up_q6,
    const void* sh_down_w,
    int sh_down_q6,
    const float* sh_gate_inp,
    float* y_out,
    Qwen4MoeWorkspace ws,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

// Direct Q6_K/FP32 gated shared expert: y[m] += sigmoid(sh_gate_inp . x[m]) * down(silu(gate(x)) * up(x))
int qwen4_shared_expert_add_ws(
    const float* x,
    const void* sh_gate_w,
    int sh_gate_q6,
    const void* sh_up_w,
    int sh_up_q6,
    const void* sh_down_w,
    int sh_down_q6,
    const float* sh_gate_inp,
    float* y_inout,
    Qwen4MoeWorkspace ws,
    int m,
    int hidden,
    int inter,
    cudaStream_t stream
);

// Uncompressed P2a MarlinW4/MarlinW5 MoE + Gated Shared Expert fused reference kernel.
// codec = 20 (MarlinW4) or 21 (MarlinW5).
// Each expert entry is packed as in pack_marlin_expert_slab (64B header + scales + packed + 16B guard).
int qwen4_marlin_w4_w5_moe_fused(
    const float* x,                   // [T, hidden]
    const int32_t* top_experts,       // [T, top_k]
    const float* top_weights,         // [T, top_k]
    const uint8_t* const* slab_ptrs,  // [num_experts] pointer to each ExpertSlab
    const float* sh_gate_w,           // [inter, hidden] (nullable)
    const float* sh_up_w,             // [inter, hidden] (nullable)
    const float* sh_down_w,           // [hidden, inter] (nullable)
    const float* sh_gate_inp,         // [hidden] scalar gate weight (nullable)
    float* y_out,                     // [T, hidden]
    int t,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

// Branchless register-level 128B SMEM LUT HuffQ4 (codec=30) & HuffQ5MagSign (codec=31)
// MoE fused kernel with 16B uint4 trailing zero sentinel safety.
// Produces BIT-EXACT identical dequantized integer values as MarlinW4/MarlinW5!
int qwen4_huff_q4_q5magsign_moe_fused(
    const float* x,                   // [T, hidden]
    const int32_t* top_experts,       // [T, top_k]
    const float* top_weights,         // [T, top_k]
    const uint8_t* const* slab_ptrs,  // [num_experts] pointer to each ExpertSlab
    const uint8_t* codebooks_lut,     // [num_codebooks, 128]
    const float* sh_gate_w,           // [inter, hidden] (nullable)
    const float* sh_up_w,             // [inter, hidden] (nullable)
    const float* sh_down_w,           // [hidden, inter] (nullable)
    const float* sh_gate_inp,         // [hidden] (nullable)
    float* y_out,                     // [T, hidden]
    int t,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

// Helper: decode single Huffman slab matrix (HuffQ4 or HuffQ5MagSign) into int8 [rows, cols]
// for direct 0-bit verification against CPU/Marlin integer weights.
int qwen4_huff_decode_matrix_i8(
    const uint8_t* huff_bytes,
    const uint8_t* sign_bytes,        // nullptr for HuffQ4
    const uint8_t* lut_128,
    const uint32_t* row_huff_offs,
    const uint32_t* row_sign_offs,    // nullptr for HuffQ4
    int8_t* out_i8,
    int rows,
    int cols,
    int codec,                        // 30 = HuffQ4, 31 = HuffQ5MagSign
    cudaStream_t stream
);

// Unified ActiveLoraSlots[4]:
//   y[t, o] += sum_{s=0..active_count-1} scale[s] * (B_s @ (A_s @ x[t]))[o]
//   Supports arbitrary rank in 1..=64 (including rank=37 for lm_head LPFchan).
struct Qwen4LoraSlot {
    const __half* a;   // [rank, in_dim]
    const __half* b;   // [out_dim, rank]
    int rank;
    float scale;
};

int qwen4_lora_multi_add_f16(
    const float* x,                  // [T, in_dim]
    float* y,                        // [T, out_dim] (accumulated in place)
    const Qwen4LoraSlot* slots_host, // up to 4 slots (copied via kernel param)
    int active_count,
    int t,
    int in_dim,
    int out_dim,
    cudaStream_t stream
);

// ---------- Game-Mode Dual-Track Cold Expert DMA (Windows WDDM Stable) ----------
// 64B cache-line aligned device-host shared doorbell & completion flag.
struct alignas(64) Qwen4MissDoorbellEntry {
    uint32_t seq_no;          // monotonic sequence written with release.sys after payload
    uint32_t layer;           // trunk layer index 0..39
    uint32_t promote_count;   // 0..=8 experts to DMA H2D into GPU LRU
    uint32_t tick;            // monotonic LRU step tick
    int32_t  expert_ids[8];   // global expert IDs (0..255)
    int16_t  lru_slots[8];    // target dynamic GPU LRU slot (0..k_lru-1)
};

struct alignas(64) Qwen4DmaDoneEntry {
    uint32_t done_seq;        // host release after the flushed copy stream has completed
    uint32_t status;          // 0 = ok, 1 = error
    uint32_t transferred;     // slabs transferred
    uint32_t _pad[13];
};

// Codec-agnostic fused MoE kernel supporting MarlinW4(20), MarlinW5(21), HuffQ4(30), HuffQ5MagSign(31)
// in the same layer/model seamlessly.
int qwen4_any_codec_moe_fused(
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    const uint8_t* codebooks_lut,
    const float* sh_gate_w,
    const float* sh_up_w,
    const float* sh_down_w,
    const float* sh_gate_inp,
    float* y_out,
    int t,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

// Multi-SM (66 SM) zero-alloc Graph-capturable MoE + direct Q6_K/FP32 gated shared expert.
int qwen4_any_codec_moe_fused_ws(
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    const uint8_t* codebooks_lut,
    const void* sh_gate_w,
    int sh_gate_q6,
    const void* sh_up_w,
    int sh_up_q6,
    const void* sh_down_w,
    int sh_down_q6,
    const float* sh_gate_inp,
    float* y_out,
    Qwen4MoeWorkspace ws,
    int layer_idx,
    int t,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

// Individual Daily MoE stages for exact microsecond profiling.
int qwen4_moe_stage_daily_ws(
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    Qwen4MoeWorkspace ws,
    int layer_idx,
    int ti,
    int top_k,
    cudaStream_t stream
);
int qwen4_moe_gate_up_daily_ws(
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* eff_ptrs,
    const uint8_t* codebooks_lut,
    Qwen4MoeWorkspace ws,
    int ti,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);
int qwen4_moe_down_daily_ws(
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    const uint8_t* const* eff_ptrs,
    const uint8_t* codebooks_lut,
    Qwen4MoeWorkspace ws,
    int ti,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);
int qwen4_moe_reduce_daily_ws(
    float* y_out,
    Qwen4MoeWorkspace ws,
    int ti,
    int hidden,
    int top_k,
    cudaStream_t stream
);

// Only storage decisions are made here. The router and MoE kernels are
// shared with Daily so cache state cannot change the reduction order.
struct Qwen4GameCacheState {
    int16_t* table;
    int16_t* owners;
    uint8_t* streak;
    uint32_t* counters; // last use per slot, tick, sequence, timeout count, timed-out sequence
    uint64_t* submitted;
    uint32_t* timed_out;
};

int qwen4_game_resolve_routes(
    Qwen4GameCacheState state,
    Qwen4MissDoorbellEntry* request,
    const Qwen4DmaDoneEntry* done,
    const int32_t* ids,
    const uint8_t* const* slots,
    const uint8_t* const* original,
    const uint8_t** resolved,
    int layer, int num_experts, int hot, int k_lru, int m, int top_k,
    uint64_t timeout_ns, cudaStream_t stream
);

// Fast multi-SM router logits (float4 + shared x) + FP16 variant.
int qwen4_router_logits_f32(
    const float* hidden_states,
    const float* gate_weight,
    float* out_logits,
    int m,
    int hidden,
    int num_experts,
    cudaStream_t stream
);

int qwen4_unpack_active_cold_slabs(
    const int32_t* cold_ids, const int32_t* n_cold, int capacity,
    const uint8_t* const* slab_ptrs, const uint32_t* sizes,
    uint8_t* staging, size_t staging_stride, int staging_count,
    uint8_t* cold_scratch, size_t cold_stride,
    const uint8_t* codebooks_lut, int hidden, int inter, cudaStream_t stream
);

int qwen4_router_logits_f16(
    const float* hidden_states,
    const __half* gate_weight,
    float* out_logits,
    int m,
    int hidden,
    int num_experts,
    cudaStream_t stream
);

}  // extern "C"
