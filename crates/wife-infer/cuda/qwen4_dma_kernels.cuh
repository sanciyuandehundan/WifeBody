#pragma once

#include "qwen4_moe_kernels.cuh"
#include "qwen4_arch7_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// Fixed-address 256B GPU parameter block updated via a single cudaMemcpyAsync per step.
// Keeps CUDA Graphs (M = 1, 2, 3) 100% static with ZERO recaptures when switching
// task_bitmask, emotion steering scales, or ActiveLoraSlots[4]!
struct alignas(64) Qwen4StepParams {
    int32_t  token_ids[4];          // 0..16
    int32_t  pos_t[4];              // 16..32
    int32_t  pos_h[4];              // 32..48
    int32_t  pos_w[4];              // 48..64
    int32_t  seq_pos;               // 64..68  (base KV position before appending M tokens)
    int32_t  m_tokens;              // 68..72  (1, 2, or 3)
    int32_t  task_mask_idx;         // 72..76  (index into GPU task_masks[num_tasks, 41, 4])
    int32_t  steer_enabled;         // 76..80  (0/1: background aux ALWAYS 0)
    int32_t  lora_active_count;     // 80..84  (0..=4)
    int32_t  lora_rank[4];          // 84..100 (arbitrary rank 1..=64, e.g. 37)
    float    lora_scale[4];         // 100..116
    float    cvec_scales[16];       // 116..180 (16-dim capped emotion scales)
    int32_t  use_vision_embed;      // 180..184 (bitmask per token 0..M-1)
    uint64_t router_temp_ptr;       // 184..192 (nullable const float* [num_tasks * num_layers], 1/tau_l)
    uint64_t routed_scale_ptr;      // 192..200 (nullable const float* [num_tasks * num_layers], beta_l)
    int32_t  qsa_pin_blocks;        // 200..204 (opt-in L1 prefix pinning blocks; 0 disables)
    int32_t  deltas_enabled;        // 204..208 (opt-in GDN DeltaS surprise prior; 0 disables)
    float    deltas_weight_cap;     // 208..212 (surprise_weight * surprise_cap)
    float    deltas_inv_scale;      // 212..216 (1.0f / drift_scale)
    int32_t  cvec_v2_mode;          // 216..220 (0 = v1 linear, 1 = v2 angular+GCAD)
    int32_t  cvec_v2_num_channels;  // 220..224
    float    cvec_v2_global_max_rad;// 224..228
    float    cvec_v2_total_l1_cap;  // 228..232
    int32_t  qsa_l1_token_end;      // 232..236 (exact L1 token end for PASTA; 0 disables)
    float    qsa_pasta_alpha;       // 236..240 (pre-softmax QK logit boost for k < qsa_l1_token_end)
    int32_t  _pad[4];               // 240..256
};

// Projection adapters store B transposed at load time, so a warp reads
// consecutive output channels at each rank. A retains its file layout.
struct Qwen4ProjectionSlot {
    const __half* a;
    const __half* b_t;
    int rank;
    float scale;
};

struct Qwen4Projection {
    const void* weights;
    Qwen4ProjectionSlot slots[4];
    int q6;
    int count;
    float* scratch;  // stream-ordered Q8_1 input, then [tokens, 4, 64] adapter activations
    size_t scratch_bytes;
    const uint8_t* panels; // Immutable Daily prefill view, never stored in a decode graph.
};
// The host arrays describe up to four independent output ranges.
// Kernel arguments are copied into the graph at submission.
int qwen4_project_group(const Qwen4Projection* matrices, float* const* outputs, const int* widths,
                        int count, const Qwen4StepParams* sp, const float* x, int m, int cols,
                        cudaStream_t stream);
size_t qwen4_projection_panel_bytes();
int qwen4_pack_projection(const uint8_t* raw, uint8_t* dst, size_t blocks, cudaStream_t stream);
int qwen4_project(Qwen4Projection w, const float* x, float* y, const Qwen4StepParams* sp,
                  int m, int cols, int rows, cudaStream_t stream);

// Embed lookup + broadcast to 4 HC streams reading token_ids from fixed StepParams*.
int qwen4_embed_broadcast_hc_step_f32(
    const float* embed_table,       // [vocab, hidden] (device or UVA mapped)
    const Qwen4StepParams* sp,
    const float* vision_override,   // nullable [M, hidden]
    float* out_hc,                  // [M, hc, hidden]
    int m,
    int hc,
    int hidden,
    int vocab_size,
    cudaStream_t stream
);

// Dequantize staged Q8_0 PLE rows [T, n_heads * head_dim] transferred via Pinned Staging Ring.
int qwen4_ple_dequant_staged_q8_0_f32(
    const uint8_t* staged_q8,       // [T * n_heads * (head_dim/32) * 34]
    float* ple_emb_out,             // [T, n_heads * head_dim]
    int t,
    int n_heads,
    int head_dim,
    cudaStream_t stream
);

// Fuse 16-dim emotion control vectors using scales inside fixed GPU StepParams*.
int qwen4_fuse_steer_step_f16(
    const __half* table,            // [num_layers, 16, hidden]
    const Qwen4StepParams* sp,
    float* out_deltas,              // [num_layers, hidden]
    int num_layers,
    int hidden,
    cudaStream_t stream
);

// HC combine + optional steer driven by StepParams->steer_enabled (0 Graph recaptures!).
int qwen4_hc_combine_steer_step_f32(
    float* res_hc,                  // [M, hc, D]
    const float* block_out,         // [M, D]
    const float* inject,            // [M, hc]
    const float* steer_delta,       // [D] (nullable)
    const Qwen4StepParams* sp,
    int m,
    int hc,
    int d,
    cudaStream_t stream
);

// Masked Top-K router reading task_mask_idx directly from StepParams*.
int qwen4_router_step_top8(
    const float* hidden_states,     // [M, hidden]
    const float* gate_weight,       // [num_experts, hidden]
    const uint64_t* all_task_masks, // [num_tasks, num_layers, 4]
    const Qwen4StepParams* sp,
    int layer_idx,
    int num_layers,
    int32_t* out_expert_ids,        // [M, top_k]
    float* out_weights,             // [M, top_k]
    int m,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
);

// Single-kernel fused FP16 Masked Top-K router reading task_mask_idx from StepParams*.
// Supports optional FP16 per-task, per-layer router_bias [num_tasks, num_layers, num_experts].
// `done_cnt` must be zero-initialized [M]; self-resets to 0 on every launch (CUDA-Graph-safe!).
int qwen4_router_step_top8_ws(
    const float* hidden_states,
    const __half* gate_weight,
    const uint64_t* all_task_masks,
    const __half* all_router_bias,
    const Qwen4StepParams* sp,
    float* router_logits_ws,        // [M, num_experts]
    int32_t* done_cnt,              // [M], zero-initialized, self-resetting
    int layer_idx,
    int num_layers,
    int32_t* out_expert_ids,
    float* out_weights,
    int m,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
);

// Graph-capturable QSA step with flat GPU FP16 KV pool + compressed 4-token pooled_k.
// Reads seq_pos & pos_3d directly from fixed StepParams* so CUDA Graph replays at any context length!
int qwen4_qsa_step_kv_f16(
    const float* x,                 // [M, hidden]
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,               // [n_heads * 2 * head_dim, hidden]
    Qwen4Projection w_k,               // [n_kv_heads * head_dim, hidden]
    Qwen4Projection w_v,               // [n_kv_heads * head_dim, hidden]
    Qwen4Projection w_o,               // [hidden, n_heads * head_dim]
    const float* q_norm,            // [head_dim] (folded 1+w)
    const float* k_norm,            // [head_dim] (folded 1+w)
    const float* idx_qk_proj,       // [idx_heads * idx_dim + idx_dim, hidden]
    const float* idx_q_norm,        // [idx_dim] (folded 1+w)
    const float* idx_k_norm,        // [idx_dim] (folded 1+w)
    __half* const* kv_rows, // per-token [layer, K/V, kv_heads, head_dim]
    int layer,
    float* raw_idx_k_tail,          // [compress_ratio*idx_dim + 3] (sliding tail raw k_idx buffer)
    __half* pooled_k_cache,         // [max_seq / compress_ratio, idx_dim] FP16
    float* y_out,                   // [M, hidden]
    float* workspace, // 3*Q + 2*KV + (idx_heads+1)*idx_dim + (max_seq+budget)/ratio floats
    int m,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    cudaStream_t stream
);

// Fast QSA step with fused Q/K/V Q6_K __dp4a, FP16 idx_qk_proj, and FlashDecoding Split-KV.
int qwen4_qsa_step_kv_f16_fast(
    const float* x,
    const void* x_q8,               // pre-quantized BlockQ8_1 [1, hidden/32] (nullable)
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,  // [idx_heads * idx_dim + idx_dim, hidden] FP16!
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    float* split_ws,                // [8 * n_heads * (head_dim + 2)] floats (nullable -> fallback)
    void* ctx_q8,                   // [n_heads * head_dim / 32] BlockQ8_1 (nullable)
    int m,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    cudaStream_t stream
);

// True Weight-Reuse M=2 QSA step with optional post-row-0 raw_idx_k_tail snapshot.
// REQUIRES workspace sized for 2 rows: 2*(3*Q + 2*KV + (idx_heads+1)*idx_dim) + (max_seq+budget)/ratio floats!
// Also requires ctx_q8 sized for 2 rows if w_o.q6 && !w_o.count.
int qwen4_qsa_step_kv_f16_fast_m2_snap(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    float* snap_raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    float* split_ws,
    void* ctx_q8,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    cudaStream_t stream
);

// Batched QSA prefill (arbitrary m >= 1): batches Q/K/V/idx/O projections across all m tokens
// for 4-8x weight bandwidth reuse while writing exact FP16 KV + 4-token pooled_k cache.
int qwen4_qsa_prefill_kv_f16_fast(
    const float* x,
    const Qwen4StepParams* sp,
    int seq_pos_base,
    int rope_pos_base,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    int m,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    cudaStream_t stream
);

// Arch-7 opt-in overloads (pass nullptr for zero-overhead default path).
int qwen4_qsa_step_kv_f16_fast_arch7(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    float* split_ws,
    void* ctx_q8,
    int m,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    const Qwen4Arch7QsaOpts* arch7,
    cudaStream_t stream
);

int qwen4_qsa_step_kv_f16_fast_m2_snap_arch7(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    float* snap_raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    float* split_ws,
    void* ctx_q8,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    const Qwen4Arch7QsaOpts* arch7,
    cudaStream_t stream
);

int qwen4_qsa_prefill_kv_f16_fast_arch7(
    const float* x,
    const Qwen4StepParams* sp,
    int seq_pos_base,
    int rope_pos_base,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    int m,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    const Qwen4Arch7QsaOpts* arch7,
    cudaStream_t stream
);

// Fast FP16 linear projection (uint4 __half22float2 + shared x).
int qwen4_linear_f16(
    const float* x,
    const __half* w_f16,
    float* y,
    int m,
    int in_dim,
    int out_dim,
    cudaStream_t stream
);

// Batched QSA prefill (arbitrary m >= 1): batches Q/K/V/idx/O projections across all m tokens
// for 4-8x weight bandwidth reuse while writing exact FP16 KV + 4-token pooled_k cache.
int qwen4_qsa_prefill_kv_f16(
    const float* x,
    const Qwen4StepParams* sp,
    int seq_pos_base,
    int rope_pos_base,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const float* idx_qk_proj,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace, // m*(3*qd + 2*kd + id) + (max_seq+budget)/ratio
    int m,
    int max_seq,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int budget,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps,
    cudaStream_t stream
);

// Graph-capturable linear layer: y[m, o] = sum_k x[m, k] * w[o, k].
int qwen4_linear_f32(
    const float* x,                 // [M, in_dim]
    const float* w,                 // [out_dim, in_dim]
    float* y,                       // [M, out_dim]
    int m,
    int in_dim,
    int out_dim,
    cudaStream_t stream
);

// Graph-capturable shared expert with Multi-LoRA (reads StepParams.lora_scale dynamically).
int qwen4_shared_expert_proj_add_ws(
    const float* x,
    Qwen4Projection sh_gate,
    Qwen4Projection sh_up,
    Qwen4Projection sh_down,
    const float* sh_gate_inp,
    float* sh_gate_buf,
    float* sh_up_buf,
    float* sh_down_buf,
    float* sh_scale_buf,
    float* y_inout,
    const Qwen4StepParams* sp,
    int m,
    int hidden,
    int inter,
    cudaStream_t stream
);

// Graph-capturable Multi-LoRA using fixed GPU device pointer arrays + StepParams ranks/scales.
int qwen4_lora_step_add_f16(
    const float* x,                 // [M, in_dim]
    float* y,                       // [M, out_dim]
    const __half* const* a_ptrs,    // [4] device array of pointers (nullable entries allowed)
    const __half* const* b_ptrs,    // [4] device array of pointers
    const Qwen4StepParams* sp,
    int m,
    int in_dim,
    int out_dim,
    cudaStream_t stream
);

// Utility kernels for end-to-end 41-layer Graph capture.
int qwen4_copy_f32(const float* src, float* dst, int count, cudaStream_t stream);
int qwen4_add_inplace_f32(float* dst, const float* src, int count, cudaStream_t stream);
// A block retains the original order of all entropy terms above cutoff.
// These are centered differences, never logits or sampling candidates.
struct Qwen4LogitBlock {
    float deltas[256];
    uint32_t count;
    float runner_up_delta;
};
int qwen4_logit_support(const float* logits, int vocab, void* scratch,
                        Qwen4LogitBlock* mapped, cudaStream_t stream);

int qwen4_argmax_rows_f32(
    const float* logits,
    int32_t* out_ids,
    int m,
    int vocab,
    float* part_vals,
    int32_t* part_ids,
    cudaStream_t stream
);

// Multi-SM GPU sampling kernel (greedy / Top-K / Top-P / temperature / allowed_mask / repeat / presence / DRY).
// Writes a single int32 token ID (4 bytes D2H!) into `out_id` (-1 if mask leaves 0 valid tokens).
// Returns -2 if configuration requires CPU fallback (e.g. top_k == 0 with top_p < 1.0 or top_k > 256).
// `scratch_u32` must hold at least 2048 uint32 elements (8 KiB).
int qwen4_sample_token_f32(
    const float* logits,
    int vocab,
    const uint64_t* allowed_mask,
    const uint64_t* history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* dry_ids,
    const float* dry_vals,
    int dry_count,
    float temperature,
    int top_k,
    float top_p,
    float rand_u,
    int32_t* out_id,
    uint32_t* scratch_u32,
    cudaStream_t stream
);

struct Qwen4EnhancedSampleIo {
    const float* logits;
    const uint64_t* allowed_mask;
    const uint64_t* history_mask;
    const uint64_t* latb_foreign_mask;
    const int32_t* dry_ids;
    const float* dry_vals;
    int32_t* out_id;
    uint32_t* scratch_u32;
};

struct Qwen4EnhancedSampleParams {
    int vocab;
    int dry_count;
    int top_k;
    int edt_enabled;
    float presence_penalty;
    float repeat_penalty;
    float latb_confidence_margin;
    float latb_soft_penalty;
    float temperature;
    float min_p;
    float top_p;
    float edt_min_temp;
    float edt_max_temp;
    float edt_low_entropy;
    float edt_high_entropy;
    float rand_u;
};

// Zero-latency enhanced GPU sampler supporting Adaptive-LATB, DRY breakers, local EDT, Min-P, Top-P.
// Returns 0 on success (4B out_id written) or -2 when CPU fallback is required (top_k == 0 || top_k > 256).
int qwen4_sample_token_f32_enhanced(
    Qwen4EnhancedSampleIo io,
    Qwen4EnhancedSampleParams params,
    cudaStream_t stream
);

struct Qwen4RestoreRange {
    float* dst;
    const float* src;
    size_t count;
};

// Host descriptors are copied by value into kernel arguments before return.
// When result is present, leave the accepted pair intact.
int qwen4_restore_ranges(const Qwen4RestoreRange* ranges, int n,
                         const int32_t* result, cudaStream_t stream);

// Three 2048-word sampler workspaces in draft, target, bonus order.
// result[0..2] initially holds target and bonus picks made with sample_u.
// Returns next ID, committed count and reason (0 accepted, 1 absent, 2 ratio).
int qwen4_mtp_decide(uint32_t* rows, int draft, float accept_u, float sample_u,
                     int32_t* result, cudaStream_t stream);

// Fast GPU Q6_K -> FP32 unpack (used at load time for small dense tensors if desired).
int qwen4_dequant_q6k_to_f32(
    const uint8_t* w_q6k,
    float* out_f32,
    int rows,
    int cols,
    cudaStream_t stream
);

// Broadcast one embedding vector across HC streams for MTP blk.40 eh_proj.
int qwen4_embed_lookup_f32(
    const float* embed_table,       // [vocab, hidden]
    const Qwen4StepParams* sp,
    float* out_emb,                 // [M, hidden]
    int m,
    int hidden,
    int vocab_size,
    cudaStream_t stream
);

int qwen4_select_blocks_dynamic_sp_test(
    const float* scores,
    int* ids,
    const Qwen4StepParams* sp,
    int ti,
    int ratio,
    int keep,
    int pin_override,
    cudaStream_t stream
);

struct Qwen4QsaPinPastaTestParams {
    int32_t m;
    int32_t seq_pos_base;
    int32_t layer;
    int32_t nh;
    int32_t nk;
    int32_t d;
    int32_t ratio;
    int32_t keep;
    int32_t stride;
    int32_t pin_blocks;
    int32_t pasta_token_end;
    float   pasta_alpha;
};

int qwen4_qsa_l1_pin_pasta_decode_test(
    const float* q,
    __half* const* kv_rows,
    const float* scores,
    int* ids,
    float* split_ws,
    float* ctx_split,
    float* ctx_single,
    float* ctx_dense,
    const Qwen4StepParams* sp,
    Qwen4QsaPinPastaTestParams p,
    cudaStream_t stream
);

}  // extern "C"
