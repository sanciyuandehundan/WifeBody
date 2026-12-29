#pragma once

#include "qwen4_arch7_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// Sorted host descriptors. Both addresses refer to immutable device data.
struct Qwen4TcMatrix {
    uintptr_t q6;
    uintptr_t half_data;
    size_t elements;
};

// Tensor Core prefill keeps reusable matrices in local memory. Projections
// outside the resident set decode directly into the shared tile scratch.
struct Qwen4TcWorkspace {
    void* cublas_handle;            // cublasHandle_t
    __half* w_f16_scratch;          // 16 MiB (8M half) shared weight unpack scratch
    size_t w_f16_elems;             // 8 * 1024 * 1024
    __half* x_f16_scratch;          // [max_m * max_k] reusable converted FP16 activation
    size_t x_f16_elems;
    float* hc_up_tmp;               // [max_m * hc * hidden] for batched HC up gate-mix
    float* gdn_o_raw;               // [max_m * nv * d] for batched GDN norm+gate
    float* qsa_ik_raw;              // [max_m * idx_dim] raw indexer key before pooling
    float* qsa_scores;              // Per-query transient workspace for sparse prefill
    int32_t* qsa_ids;               // Per-query transient workspace for sparse prefill
    // Grouped MoE buffers (zero-sync GPU bucket sort)
    int32_t* moe_grp_counts;        // [num_experts]
    int32_t* moe_grp_offsets;       // [num_experts + 1]
    int32_t* moe_active_eids;       // [num_experts]
    int32_t* moe_active_offs;       // [num_experts]
    int32_t* moe_active_cnts;       // [num_experts]
    int32_t* moe_n_active;          // [1]
    int32_t* moe_sorted_pair;       // [max_m * top_k] original (token, k) pair index per bucket slot
    float* moe_sorted_wt;           // [max_m * top_k]
    __half* moe_h_f16;              // [max_m * top_k * inter]
    const uint8_t** moe_eff_ptrs;   // [num_experts] effective FixedQ4/Q5 ptrs (after cold unpack)
    uint8_t* moe_cold_scratch;      // optional scratch for non-fixed cold slabs
    size_t moe_cold_stride;         // 256B-aligned fixed slab stride
    int max_cold_slots;             // capacity of moe_cold_scratch
    int32_t* moe_cold_ids;          // [max_cold_slots] source ID for each occupied slot
    const uint32_t* slab_bytes;     // [num_experts] compressed size for this layer
    uint8_t* staging;               // [top_k, staging_stride]
    size_t staging_stride;
    int32_t* moe_cold_counter;      // [1]
    int max_m;
    int num_experts;
    int top_k;
    int active_bound;                // maximum routable experts in this layer
    float* moe_pair_y;              // [max_m * top_k * hidden] per-pair expert rows for the fixed-order reduce
    const Qwen4TcMatrix* matrices;
    size_t matrix_count;
};

int qwen4_tc_unpack_matrices(const Qwen4TcMatrix* matrices, size_t count, cudaStream_t stream);

constexpr size_t QWEN4_TC_W_F16_ELEMS = 8u * 1024u * 1024u; // strictly 16 MiB

int qwen4_tc_cublas_create(void** out_handle);
int qwen4_tc_cublas_destroy(void* handle);

int qwen4_tc_f32_to_f16(
    const float* x,
    __half* out,
    size_t n,
    cudaStream_t stream
);

int qwen4_tc_f16_gemm(
    void* cublas_handle,
    const __half* x_f16,
    const __half* w_f16,
    float* y_f32,
    int m,
    int cols,
    int rows,
    float alpha,
    float beta,
    int y_stride,
    cudaStream_t stream
);

int qwen4_tc_q6k_gemm_from_f16x(
    Qwen4TcWorkspace tc,
    const uint8_t* w_q6k,
    const __half* x_f16,
    float* y_f32,
    int m,
    int cols,
    int rows,
    float alpha,
    float beta,
    int y_stride,
    cudaStream_t stream
);

int qwen4_tc_q6k_gemm(
    Qwen4TcWorkspace tc,
    const uint8_t* w_q6k,
    const float* x_f32,
    float* y_f32,
    int m,
    int cols,
    int rows,
    float alpha,
    float beta,
    int y_stride,
    cudaStream_t stream
);

int qwen4_tc_hc_combine_and_pre_mix(
    Qwen4TcWorkspace tc,
    float* res_hc,
    const float* prev_block_out,
    const float* prev_inject,
    const float* prev_steer_delta,
    const void* step_params,
    const float* hc_norm,
    const void* w_down, int w_down_q6,
    const void* w_up, int w_up_q6,
    const __half* w_inject_f16,
    float* mixed_out,
    float* inject_out,
    float* scratch_xn,
    float* scratch_lo,
    int m,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
);

int qwen4_tc_router_top8(
    Qwen4TcWorkspace tc,
    const float* x,
    const __half* gate_w_f16,
    const uint64_t* all_task_masks,
    const __half* all_router_bias,
    const void* step_params,
    float* logits_buf,
    int layer_idx,
    int num_layers,
    int32_t* out_ids,
    float* out_weights,
    int m,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
);

int qwen4_tc_grouped_moe_fixed(
    Qwen4TcWorkspace tc,
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    const uint8_t* codebooks_lut,
    const void* sh_gate_w, int sh_gate_q6,
    const void* sh_up_w, int sh_up_q6,
    const void* sh_down_w, int sh_down_q6,
    const float* sh_gate_inp,
    float* sh_gate_buf,
    float* sh_up_buf,
    float* sh_scale_buf,
    float* y_out,
    int m,
    int hidden,
    int inter,
    int top_k,
    cudaStream_t stream
);

int qwen4_tc_gdn_prefill(
    Qwen4TcWorkspace tc,
    const float* x,
    const void* w_qkv, int qkv_q6,
    const void* w_z,   int z_q6,
    const void* w_a,   int a_q6,
    const void* w_b,   int b_q6,
    const void* w_out, int out_q6,
    const float* conv1d_w,
    const float* a_log,
    const float* dt_bias,
    const float* norm_w,
    float* state,
    float* conv_state,
    float* ws_qkv,
    float* ws_conv_out,
    float* ws_z,
    float* ws_a,
    float* ws_b,
    float* ws_gated,
    float* y_out,
    int m,
    int hidden,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
);

int qwen4_batch_sparse_qsa(
    float* q_all, float* k_all, float* v_all, float* iq_all, float* ctx_all,
    const float* q_norm, const float* k_norm, const float* idx_q_norm, const float* idx_k_norm,
    __half* const* kv_rows, int layer, float* raw_idx_k_tail, __half* pooled_k_cache,
    float* raw_keys, float* scores, int* ids,
    int m, int seq_pos_base, int rope_pos_base,
    int n_heads, int n_kv_heads, int head_dim, int idx_heads, int idx_dim,
    int compress_ratio, int keep, int rotary_dim, float theta, int sec_h, int sec_w,
    float eps, cudaStream_t stream
);

int qwen4_tc_qsa_prefill_fa2(
    Qwen4TcWorkspace tc,
    const float* x,
    int seq_pos_base,
    int rope_pos_base,
    const void* w_q, int q_q6,
    const void* w_k, int k_q6,
    const void* w_v, int v_q6,
    const void* w_o, int o_q6,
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

int qwen4_batch_sparse_qsa_arch7(
    float* q_all, float* k_all, float* v_all, float* iq_all, float* ctx_all,
    const float* q_norm, const float* k_norm, const float* idx_q_norm, const float* idx_k_norm,
    __half* const* kv_rows, int layer, float* raw_idx_k_tail, __half* pooled_k_cache,
    float* raw_keys, float* scores, int* ids,
    int m, int seq_pos_base, int rope_pos_base,
    int n_heads, int n_kv_heads, int head_dim, int idx_heads, int idx_dim,
    int compress_ratio, int keep, int rotary_dim, float theta, int sec_h, int sec_w,
    float eps, const Qwen4Arch7QsaOpts* arch7, cudaStream_t stream
);

int qwen4_tc_qsa_prefill_fa2_arch7(
    Qwen4TcWorkspace tc,
    const float* x,
    int seq_pos_base,
    int rope_pos_base,
    const void* w_q, int q_q6,
    const void* w_k, int k_q6,
    const void* w_v, int v_q6,
    const void* w_o, int o_q6,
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

int qwen4_qsa_l1_pin_pasta_prefill_test(
    const float* q_all,
    __half* const* kv_rows,
    const float* scores,
    int* ids,
    float* ctx_fa2,
    float* ctx_sparse,
    int m,
    int seq_pos_base,
    int layer,
    int nh,
    int nk,
    int d,
    int ratio,
    int keep,
    int stride,
    int pin_blocks,
    int pasta_token_end,
    float pasta_alpha,
    cudaStream_t stream
);

}  // extern "C"
