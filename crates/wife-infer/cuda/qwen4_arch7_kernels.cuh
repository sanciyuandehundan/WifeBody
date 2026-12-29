#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

struct Qwen4StepParams;

// Optional Arch-7 QSA runtime controls (pass nullptr when disabled for zero overhead).
struct Qwen4Arch7QsaOpts {
    // 1. SEKA prefill L1 spectral key editing (seka_prefix_tokens == 0 disables)
    const float* seka_u_pos;       // [n_kv_heads, seka_rank_pos, head_dim]
    const float* seka_u_neg;       // [n_kv_heads, seka_rank_neg, head_dim]
    const float* seka_gain_pos;    // [n_kv_heads]
    const float* seka_gain_neg;    // [n_kv_heads]
    int32_t seka_rank_pos;
    int32_t seka_rank_neg;
    int32_t seka_prefix_tokens;
    // 2. QSA L1 prefix pinning + PASTA attention reweighting (0 disables)
    int32_t pin_prefix_blocks;
    int32_t pasta_token_end;       // key positions k < pasta_token_end receive +pasta_alpha
    float   pasta_alpha;           // pre-softmax additive QK logit boost (default 0.5f)
    // 3. GDN DeltaS bounded surprise prior (gdn_block_drift == nullptr disables)
    const float* gdn_block_drift;  // [max_seq / compress_ratio] fp32
    float deltas_weight_cap;       // surprise_weight * surprise_cap
    float deltas_inv_scale;        // 1.0f / drift_scale
    // 4. Memory Inception pre-RoPE canonical rule slots (mem_num_slots == 0 disables)
    const float* mem_k_pre_rope;   // [n_kv_heads, mem_num_slots, head_dim]
    const float* mem_k_virt_rot;   // pre-rotated at [-M..-1] [n_kv_heads, mem_num_slots, head_dim]
    const float* mem_v_slots;      // [n_kv_heads, mem_num_slots, head_dim]
    float* mem_k_rot_scratch;      // [n_kv_heads, mem_num_slots, head_dim] (near_query t==1 scratch)
    int32_t mem_num_slots;
    int32_t mem_near_query;        // 0 = virtual_prefix [-M..-1], 1 = near_query anchor+[1..M]
    float mem_attn_scale;          // > 0.0f
};

// Exact 32-byte per-axis GCAD configuration matching Rust #[repr(C)] Qwen4GcadAxisParam.
struct Qwen4GcadAxisParam {
    int32_t gate_mode;             // 0 = Always, 1 = BelowCos, 2 = AboveCos
    float gate_threshold;
    float gate_slope;
    float max_angle_rad;
    float crop_cos_min;
    float crop_cos_max;
    float max_delta_ratio;
    int32_t emo_slot;              // 0..15 maps to sp->cvec_scales[emo_slot]; -1 uses channel_weights[c]
};

struct Qwen4SekaEditParams {
    int32_t layer;
    int32_t seq_pos_base;
    int32_t m_tokens;
    int32_t prefix_tokens;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t rank_pos;
    int32_t rank_neg;
};

struct Qwen4GdnDriftParams {
    int32_t m_tokens;
    int32_t nk;
    int32_t nv;
    int32_t head_dim;
    int32_t reset_accum;           // 1 = overwrite token_drift_accum, 0 = accumulate +=
};

struct Qwen4MemInceptionRopeParams {
    int32_t n_kv_heads;
    int32_t num_slots;
    int32_t head_dim;
    int32_t rotary_dim;
    int32_t sec_h;
    int32_t sec_w;
    int32_t near_query;            // 0 = virtual_prefix [-M..-1], 1 = anchor + [1..M]
    int32_t fixed_anchor;          // anchor when sp == nullptr
    int32_t step_ti;               // index into sp->pos_t[ti] when sp != nullptr
    float theta;
};

struct Qwen4CvecV2SteerParams {
    int32_t m_tokens;
    int32_t num_channels;
    int32_t hidden;
    float global_max_angle_rad;
    float total_l1_cap;
};

// 1. SEKA spectral key editing directly on QSA FP16 KV rows (one-shot prefill, 0ms decode).
int qwen4_seka_edit_kv_rows_f16(
    __half* const* kv_rows,
    const float* u_pos,
    const float* u_neg,
    const float* gain_pos,
    const float* gain_neg,
    Qwen4SekaEditParams p,
    cudaStream_t stream
);

// SEKA spectral key editing for step/vision M-RoPE prefill using device-side sp->seq_pos + step_ti.
int qwen4_seka_edit_kv_rows_step_f16(
    __half* const* kv_rows,
    const float* u_pos,
    const float* u_neg,
    const float* gain_pos,
    const float* gain_neg,
    const Qwen4StepParams* sp,
    int32_t step_ti,
    Qwen4SekaEditParams p,
    cudaStream_t stream
);

// SEKA spectral key editing on contiguous [m_tokens, n_kv_heads, head_dim] FP32 tensor.
int qwen4_seka_edit_tensor_f32(
    float* k_inout,
    const float* u_pos,
    const float* u_neg,
    const float* gain_pos,
    const float* gain_neg,
    Qwen4SekaEditParams p,
    cudaStream_t stream
);

// 2. GDN DeltaS / DASC pure on-device drift computation & causal block pooling (0 D2H syncs).
int qwen4_gdn_state_frob_norm_f32(
    const float* state,            // [nv, head_dim, head_dim]
    float* init_norms_out,         // [nv]
    int32_t nv,
    int32_t head_dim,
    cudaStream_t stream
);

int qwen4_gdn_accum_drift_f32(
    const float* conv_out,         // [m, (2*nk+nv)*d]
    const float* o_raw,            // [m, nv*d]
    const float* a,                // [m, nv]
    const float* b,                // [m, nv]
    const float* a_log,            // [nv]
    const float* dt_bias,          // [nv]
    const float* dasc_weights,     // [nv] (normalized, sum=1)
    const float* init_norms,       // [nv] (nullable)
    float* token_drift_accum,      // [m] (in/out)
    Qwen4GdnDriftParams p,
    cudaStream_t stream
);

int qwen4_gdn_pool_block_drift_f32(
    const float* token_drift_accum,// [m]
    float* drift_tail,             // [compress_ratio]
    float* snap_drift_tail,        // [compress_ratio] (nullable; M=2 post-row-0 snapshot)
    float* block_drift_out,        // [max_blocks]
    const Qwen4StepParams* sp,     // nullable -> uses seq_pos_base
    int32_t seq_pos_base,
    int32_t m_tokens,
    int32_t compress_ratio,
    float inv_gdn_count,
    cudaStream_t stream
);

// 3. Memory Inception pre-RoPE canonical key rotation (virtual_prefix [-M..-1] or near_query anchor+[1..M]).
int qwen4_mem_inception_rotate_k_f32(
    const float* k_pre_rope,       // [n_kv_heads, num_slots, head_dim]
    float* k_rot_out,              // [n_kv_heads, num_slots, head_dim]
    const Qwen4StepParams* sp,     // nullable
    Qwen4MemInceptionRopeParams p,
    cudaStream_t stream
);

// 4. .w4cv v2 angular norm-preserving multi-channel tangent-space rotation + GCAD cropping.
int qwen4_cvec_v2_angular_steer_f32(
    float* hidden_inout,           // [m, hidden] (in-place)
    const float* layer_unit_vecs,  // [num_channels, hidden] fp32 unit directions
    const float* channel_weights,  // [num_channels] fp32 signed weights (nullable if sp supplies emotions)
    const Qwen4GcadAxisParam* axis_cfgs, // [num_channels]
    const Qwen4StepParams* sp,     // nullable
    Qwen4CvecV2SteerParams p,
    cudaStream_t stream
);

// Test helper: runs QSA block selection with optional L1 prefix pinning & DeltaS bounded surprise prior.
int qwen4_qsa_select_blocks_arch7_test(
    const float* base_scores,      // [n_blocks]
    const float* gdn_block_drift,  // [n_blocks] (nullable)
    float deltas_weight_cap,
    float deltas_inv_scale,
    int32_t n_blocks,
    int32_t keep,
    int32_t pin_blocks,
    float* out_scores,             // [n_blocks]
    int32_t* out_ids,              // [keep]
    cudaStream_t stream
);

}  // extern "C"
