#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// RMSNorm (weight already folded 1+w when zero-centered; linear_attn.norm.weight is unfolded).
int qwen4_rms_norm_f32(
    const float* x,
    const float* weight,
    float* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
);

// Hyper-Connection pre-mix:
//   xn[c] = rms_norm(res_hc[c]) * hc_norm[c]  (folded 1+w)
//   lo = silu((W_down @ xn_flat) / hc)
//   inject = (W_inject @ xn_flat) / hc
//   gate = W_up @ lo
//   mixed = mean_c(xn[c] * sigmoid(gate[c]))
// Accepts both fp32 buffers directly (exact P2a reference) and fp16 wrapper.
int qwen4_hc_pre_mix_f32(
    const float* res_hc,    // [T, hc, D]
    const float* hc_norm,   // [hc * D] (folded 1+w)
    const float* w_down,    // [hc_lr, hc * D]
    const float* w_up,      // [hc * D, hc_lr]
    const float* w_inject,  // [hc, hc * D] (nullable for final hyper_connection_mixer)
    float* mixed_out,       // [T, D]
    float* inject_out,      // [T, hc] (nullable when w_inject == nullptr)
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
);

int qwen4_hc_pre_mix_f16(
    const __half* res_hc,
    const float* hc_norm,
    const __half* w_down,
    const __half* w_up,
    const __half* w_inject,
    __half* mixed_out,
    float* inject_out,
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
);

// Hyper-Connection post-combine with optional in-place 16-dim emotion steering delta:
//   cur = block_out + (steer_enabled ? steer_delta : 0)
//   res_hc[c] += cur * (2.0 * sigmoid(inject[c]))
int qwen4_hc_combine_steer_f32(
    float* res_hc,            // [T, hc, D] (in/out)
    const float* block_out,   // [T, D]
    const float* inject,      // [T, hc]
    const float* steer_delta, // [D] (nullable)
    int steer_enabled,
    int t,
    int hc,
    int d,
    cudaStream_t stream
);

int qwen4_hc_combine_steer_f16(
    __half* res_hc,
    const __half* block_out,
    const float* inject,
    const float* steer_delta,
    int steer_enabled,
    int t,
    int hc,
    int d,
    cudaStream_t stream
);

// Fuse 16-dim emotion vector deltas for 17 layers (L12..=L28) in < 1.5 us:
//   out[l, d] = sum_{k=0..15} scales[k] * table[l, k, d]
int qwen4_fuse_steer_vectors_f16(
    const __half* table,    // [num_layers, num_emotions, hidden]
    const float* scales,    // [num_emotions]
    float* out_deltas,      // [num_layers, hidden]
    int num_layers,
    int num_emotions,
    int hidden,
    cudaStream_t stream
);

// Layer-1 PLE full operator chain (including 9-step dilated causal depthwise conv1d k=4, d=3):
//   key = key_proj(ple_emb), value = value_proj(ple_emb)
//   k = gnorm(key, norm_key), q = gnorm(res_hc, norm_query)
//   s_c = dot(k_c, q_c) / sqrt(D)
//   g_c = sigmoid(sign(s_c) * sqrt(max(|s_c|, 1e-6)))
//   gated[c] = value * g_c
//   normed = gnorm(gated, norm_conv)
//   conv_out = silu(dilated_conv1d(hist, normed, w_conv, k=4, d=3))
//   res_hc_out = res_hc + gated + conv_out
int qwen4_ple_layer1_f32(
    const float* res_hc_in,      // [T, hc, D]
    const float* ple_emb,        // [T, D]
    const float* w_key,          // [hc * D, D]
    const float* w_value,        // [D, D]
    const float* norm_key,       // [hc * D] (folded 1+w)
    const float* norm_query,     // [hc * D] (folded 1+w)
    const float* norm_conv,      // [hc * D] (folded 1+w)
    const float* conv1d_w,       // [hc * D, 4]
    float* conv_hist,            // [hc * D, 9] (in/out)
    float* res_hc_out,           // [T, hc, D]
    float* gate_out,             // [T, hc] (nullable)
    int t,
    int hc,
    int d,
    int dilation,
    float eps,
    cudaStream_t stream
);

// Gather 16 Q8_0 rows (each 128 dims = 4 Q8_0 blocks = 136B) into ple_emb [T, 2048] FP32.
int qwen4_ple_gather_q8_0_f32(
    const uint8_t* ple_table_q8,
    const uint64_t* row_ids,     // [T, n_heads]
    float* ple_emb_out,          // [T, n_heads * head_dim]
    int t,
    int n_heads,
    int head_dim,
    cudaStream_t stream
);

// GatedDeltaNet single-step / sequential decode kernel (FP32 state S[32,128,128]):
//   Native HF GQA: h_k = h_v >> 1 (ZERO reorder!)
//   1/sqrt(head_dim) output scaling
//   UNFOLDED linear_attn.norm.weight + sigmoid(z) gate (NEVER silu!)
int qwen4_deltanet_step_f32state(
    const float* x,              // [T, hidden]
    const float* w_qkv,          // [C, hidden]  (C = (2*nk + nv)*d)
    const float* w_z,            // [nv*d, hidden]
    const float* w_a,            // [nv, hidden]
    const float* w_b,            // [nv, hidden]
    const float* w_out,          // [hidden, nv*d]
    const float* conv1d_w,       // [C, 4]
    const float* a_log,          // [nv]
    const float* dt_bias,        // [nv]
    const float* norm_w,         // [d] (UNFOLDED!)
    float* state,                // [nv, d, d] (in/out)
    float* conv_state,           // [C, 3] (in/out)
    float* y_out,                // [T, hidden]
    int t,
    int hidden,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
);

// GatedDeltaNet chunkwise prefill (chunk_size = 64, WY/block update inside SMEM/FP32).
int qwen4_deltanet_chunkwise_prefill(
    const float* x,
    const float* w_qkv,
    const float* w_z,
    const float* w_a,
    const float* w_b,
    const float* w_out,
    const float* conv1d_w,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* conv_state,
    float* y_out,
    int t,
    int hidden,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
);

// QSA sparse attention (exact math, NO hardcoded 256 sliding window / 64 sink):
//   q_full interleaved [Q_h | gate_h], q_norm/k_norm folded 1+w,
//   interleaved M-RoPE (rotary_dim=64, section=[11,11,10], theta=1e7),
//   4-token mean pooled_k rotated at FIRST member pos,
//   ReLU scoring -> Top-512 full blocks + L%4 tail,
//   attention output * sigmoid(gate_h) -> o_proj.
int qwen4_qsa_attention_f32(
    const float* x,                 // [T, hidden]
    const int32_t* pos_3d,          // [3, T] (pos_t, pos_h, pos_w)
    const float* w_q,               // [n_heads * 2 * head_dim, hidden]
    const float* w_k,               // [n_kv_heads * head_dim, hidden]
    const float* w_v,               // [n_kv_heads * head_dim, hidden]
    const float* w_o,               // [hidden, n_heads * head_dim]
    const float* q_norm,            // [head_dim] (folded 1+w)
    const float* k_norm,            // [head_dim] (folded 1+w)
    const float* idx_qk_proj,       // [idx_heads * idx_dim + idx_dim, hidden]
    const float* idx_q_norm,        // [idx_dim] (folded 1+w)
    const float* idx_k_norm,        // [idx_dim] (folded 1+w)
    float* y_out,                   // [T, hidden]
    float* pooled_k_out,            // [T / compress_ratio, idx_dim] (nullable)
    float* idx_scores_last_out,     // [T / compress_ratio] (nullable)
    int t,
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

// QSA FP16 paged KV decode attention (uses existing paged KV pool + pooled_k scores).
int qwen4_qsa_paged_decode_f16(
    const float* q_rot,             // [n_heads, head_dim]
    const float* gate,              // [n_heads, head_dim]
    const __half* const* k_pages,   // [num_pages] -> [PAGE_TOKENS, n_kv_heads, head_dim]
    const __half* const* v_pages,
    const int32_t* selected_blocks, // [num_sel_blocks] block indices (each 4 tokens)
    int num_sel_blocks,
    int tail_start_tok,
    int total_len,
    int page_tokens,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float* ctx_gated_out,           // [n_heads * head_dim]
    cudaStream_t stream
);

// MTP blk.40 4-stream wide residual projection:
//   cat([hnorm(res_hc[c]), enorm(embed_tok)], dim=-1) -> eh_proj -> [T, hc, D]
int qwen4_mtp_eh_proj_f32(
    const float* res_hc,    // [T, hc, D]
    const float* embed_tok, // [T, D]
    const float* hnorm_w,   // [hc * D] (grouped per-stream, folded 1+w)
    const float* enorm_w,   // [D] (folded 1+w)
    const float* eh_proj_w, // [D, 2 * D]
    float* out_hc,          // [T, hc, D]
    int t,
    int hc,
    int d,
    float eps,
    cudaStream_t stream
);

int qwen4_mtp_eh_proj_f16(
    const __half* res_hc,
    const __half* embed_tok,
    const float* hnorm_w,
    const float* enorm_w,
    const __half* eh_proj_w,
    __half* out_hc,
    int t,
    int hc,
    int d,
    float eps,
    cudaStream_t stream
);

int qwen4_hc_pre_mix_f32_ws(
    const float* res_hc,
    const float* hc_norm,
    const float* w_down,
    const float* w_up,
    const float* w_inject,
    float* mixed_out,
    float* inject_out,
    float* scratch_xn,      // [T * hc * D]
    float* scratch_lo,      // [T * hc_lr]
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
);

// Direct Q6_K/FP32 multi-SM HC-4 pre-mix (ZERO dense_ws expansion!).
// When `xn_q8 != nullptr`, uses pre-allocated BlockQ8_1 buffer for __dp4a speed.
int qwen4_hc_pre_mix_q6k_ws(
    const float* res_hc,
    const float* hc_norm,
    const void* w_down,
    int w_down_q6,
    const void* w_up,
    int w_up_q6,
    const float* w_inject,
    float* mixed_out,
    float* inject_out,
    float* scratch_xn,      // [T * hc * D]
    float* scratch_lo,      // [T * hc_lr]
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
);

// Ultra-fast fused HC-4 pre-mix using FP16 w_inject and pre-allocated BlockQ8_1 scratch.
// Optionally fuses the previous block's `hc_combine + steer` directly into the `hc_norm` pass!
int qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
    float* res_hc,          // [T, hc, D] (in/out when do_combine != 0)
    const float* prev_block_out, // [T, D] (nullable when do_combine == 0)
    const float* prev_inject,    // [T, hc] (nullable when do_combine == 0)
    const float* prev_steer_delta, // [D] (nullable)
    const void* step_params,       // Qwen4StepParams* (nullable when do_combine == 0)
    const float* hc_norm,
    const void* w_down,
    int w_down_q6,
    const void* w_up,
    int w_up_q6,
    const __half* w_inject_f16, // [hc, hc*D] FP16 (nullable for final mixer)
    float* mixed_out,
    float* inject_out,
    float* scratch_xn,          // [T * hc * D]
    void* scratch_xn_q8,        // [T * hc * (D / 32)] BlockQ8_1
    float* scratch_lo,          // [T * hc_lr]
    void* scratch_lo_q8,        // [T * (hc_lr / 32)] BlockQ8_1
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
);

// Fast fused GDN decode/small-batch step:
//   - Fused QKVZAB projection sharing BlockQ8_1(x)
//   - Fused conv1d + SiLU + L2-norm QK (64 CTAs)
//   - Split-dv d=128 Delta Rule recurrence (128 CTAs, 0 register spill!)
//   - Fused RMSNorm(unfolded) * sigmoid(z) -> BlockQ8_1(gated)
//   - Caller runs w_out (or fused here via qwen4_q6k_gemv_from_q8)
int qwen4_gdn_qkvzab_proj_q8(
    const float* x,
    const void* x_q8,
    const void* w_qkv, int qkv_q6,
    const void* w_z,   int z_q6,
    const void* w_a,   int a_q6,
    const void* w_b,   int b_q6,
    float* qkv_out,
    float* z_out,
    float* a_out,
    float* b_out,
    int m,
    int hidden,
    int c_dim,
    int v_dim,
    int nv,
    cudaStream_t stream
);

int qwen4_gdn_core_d128_q8(
    const float* qkv,
    const float* z,
    const float* a,
    const float* b,
    const float* conv1d_w,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* conv_state,
    float* conv_out,
    float* o_raw_tmp,       // [T * nv * d]
    float* gated_out,       // [T * nv * d] (optional if only gated_q8 needed, nullable)
    void* gated_q8_out,     // [T * nv * (d / 32)] BlockQ8_1
    int t,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
);

// True Zero-Replay M=2 GDN core: writes post-row-0 (state, conv_state) directly
// from registers to (snap_state, snap_conv_state) before processing row 1!
int qwen4_gdn_core_d128_q8_m2_snap(
    const float* qkv,
    const float* z,
    const float* a,
    const float* b,
    const float* conv1d_w,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* conv_state,
    float* snap_state,
    float* snap_conv_state,
    float* conv_out,
    float* o_raw_tmp,
    float* gated_out,
    void* gated_q8_out,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
);

// M=2 Layer-1 PLE with post-row-0 conv_hist snapshot (for zero-replay reject).
int qwen4_ple_layer1_q6k_ws_m2_snap(
    const float* res_hc_in,
    const float* ple_emb,
    const void* w_key,
    int w_key_q6,
    const void* w_value,
    int w_value_q6,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv1d_w,
    float* conv_hist,
    float* snap_conv_hist,
    float* res_hc_out,
    float* gate_out,
    float* gated_buf,
    float* normed_buf,
    float* val_buf,
    int hc,
    int d,
    int ple_width,
    int dilation,
    float eps,
    cudaStream_t stream
);

int qwen4_ple_layer1_f32_ws(
    const float* res_hc_in,
    const float* ple_emb,
    const float* w_key,
    const float* w_value,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv1d_w,
    float* conv_hist,
    float* res_hc_out,
    float* gate_out,
    float* gated_buf,       // [T * hc * D]
    float* normed_buf,      // [T * hc * D]
    int t,
    int hc,
    int d,
    int ple_width,
    int dilation,
    float eps,
    cudaStream_t stream
);

// Direct Q6_K/FP32 multi-SM Layer-1 PLE (ZERO dense_ws expansion!).
int qwen4_ple_layer1_q6k_ws(
    const float* res_hc_in,
    const float* ple_emb,
    const void* w_key,
    int w_key_q6,
    const void* w_value,
    int w_value_q6,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv1d_w,
    float* conv_hist,
    float* res_hc_out,
    float* gate_out,
    float* gated_buf,       // [T * hc * D]
    float* normed_buf,      // [T * hc * D]
    float* val_buf,         // [T * D]
    int t,
    int hc,
    int d,
    int ple_width,
    int dilation,
    float eps,
    cudaStream_t stream
);

int qwen4_deltanet_step_f32state_ws(
    const float* x,
    const float* w_qkv,
    const float* w_z,
    const float* w_a,
    const float* w_b,
    const float* w_out,
    const float* conv1d_w,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* conv_state,
    float* y_out,
    float* ws_qkv,          // [T * C]
    float* ws_conv_out,     // [T * C]
    float* ws_z,            // [T * nv * d]
    float* ws_a,            // [T * nv]
    float* ws_b,            // [T * nv]
    float* ws_gated,        // [T * nv * d]
    int t,
    int hidden,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
);

}  // extern "C"
