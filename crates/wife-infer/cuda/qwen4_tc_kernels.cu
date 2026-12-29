#include "qwen4_tc_kernels.cuh"
#include "qwen4_common.cuh"
#include "qwen4_dma_kernels.cuh"
#include "qwen4_moe_kernels.cuh"
#include "qwen4_text_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

namespace {

using namespace qwen4;
using namespace nvcuda;

inline int check_cuda_tc(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

inline int check_cublas_tc(cublasStatus_t st) {
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (10000 + static_cast<int>(st));
}

// ===========================================================================
// 1. Fast FP32 -> FP16 and Q6_K -> FP16 Scratch Unpackers (L2-resident 16 MiB!)
// ===========================================================================
__global__ void f32_to_f16_vec_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t n
) {
    size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 v = __ldg(reinterpret_cast<const float4*>(src + idx));
        __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        *reinterpret_cast<__half2*>(dst + idx) = h0;
        *reinterpret_cast<__half2*>(dst + idx + 2) = h1;
    } else {
        for (size_t i = idx; i < n; ++i) {
            dst[i] = __float2half_rn(src[i]);
        }
    }
}

// 1 warp (32 lanes) unpacks 1 Q6_K block (256 elems, 210B) -> 256 contiguous __half!
// Matches exact GGML block_q6_K layout in qwen4_common.cuh.
__global__ void dequant_q6k_to_f16_rows_kernel(
    const uint8_t* __restrict__ w_q6k,
    __half* __restrict__ out_f16,
    int row_start,
    int chunk_rows,
    int n_blocks
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = chunk_rows * n_blocks;
    if (warp_global >= total_warps) return;

    const int r_local = warp_global / n_blocks;
    const int b = warp_global - r_local * n_blocks;
    const int r = row_start + r_local;

    const uint8_t* block = w_q6k + (static_cast<size_t>(r) * n_blocks + b) * Q6_K_BLOCK_BYTES;
    const float d = f16_bits_to_f32(read_u16_unaligned(block + 208));
    const int is_idx = lane >> 4;
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(block + 192) + is_idx;
    __half* dst = out_f16 + (static_cast<size_t>(r_local) * n_blocks + b) * Q6_K_BLOCK_SIZE;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_base = block + half * 64 + lane;
        const uint8_t ql0 = __ldg(ql_base);
        const uint8_t ql1 = __ldg(ql_base + 32);
        const uint8_t qh0 = __ldg(block + 128 + half * 32 + lane);
        const int8_t* sh = sc_ptr + half * 8;
        const float sc0 = d * static_cast<float>(__ldg(sh));
        const float sc1 = d * static_cast<float>(__ldg(sh + 2));
        const float sc2 = d * static_cast<float>(__ldg(sh + 4));
        const float sc3 = d * static_cast<float>(__ldg(sh + 6));

        const int q0 = static_cast<int>((ql0 & 0x0Fu) | ((qh0 & 0x03u) << 4)) - 32;
        const int q1 = static_cast<int>((ql1 & 0x0Fu) | (((qh0 >> 2) & 0x03u) << 4)) - 32;
        const int q2 = static_cast<int>((ql0 >> 4) | (((qh0 >> 4) & 0x03u) << 4)) - 32;
        const int q3 = static_cast<int>((ql1 >> 4) | (((qh0 >> 6) & 0x03u) << 4)) - 32;

        const int off = half * 128 + lane;
        dst[off + 0]  = __float2half_rn(sc0 * static_cast<float>(q0));
        dst[off + 32] = __float2half_rn(sc1 * static_cast<float>(q1));
        dst[off + 64] = __float2half_rn(sc2 * static_cast<float>(q2));
        dst[off + 96] = __float2half_rn(sc3 * static_cast<float>(q3));
    }
}

// ===========================================================================
// 2. Batched HC-4 Combine + Norm + Epilogue Gate-Mix & Shared Expert Epilogue
// ===========================================================================
__global__ void hc_combine_norm_batch_kernel(
    float* __restrict__ res_hc,               // [m, hc, d]
    const float* __restrict__ prev_block_out, // [m, d] nullable
    const float* __restrict__ prev_inject,    // [m, hc] nullable
    const float* __restrict__ prev_steer,     // [d] nullable
    const Qwen4StepParams* __restrict__ sp,
    const float* __restrict__ hc_norm,        // [hc * d]
    float* __restrict__ scratch_xn,           // [m, hc * d]
    int hc,
    int d,
    float eps,
    int do_combine
) {
    extern __shared__ float rbuf[];
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int hc_dim = hc * d;
    const int steer_on = (do_combine && prev_steer != nullptr && sp != nullptr && sp->steer_enabled != 0);

    float* rc = res_hc + static_cast<size_t>(t) * hc_dim + c * d;
    float* xn = scratch_xn + static_cast<size_t>(t) * hc_dim + c * d;
    const float* nw = hc_norm + c * d;

    float sq = 0.0f;
    if (do_combine) {
        const float gate = 2.0f * sigmoidf_safe(__ldg(&prev_inject[static_cast<size_t>(t) * hc + c]));
        const float* bo = prev_block_out + static_cast<size_t>(t) * d;
        for (int i = tid; i < d; i += blockDim.x) {
            float cur = __ldg(&bo[i]);
            if (steer_on) cur += __ldg(&prev_steer[i]);
            float v = rc[i] + cur * gate;
            rc[i] = v;
            sq = fmaf(v, v, sq);
        }
    } else {
        for (int i = tid; i < d; i += blockDim.x) {
            float v = __ldg(&rc[i]);
            sq = fmaf(v, v, sq);
        }
    }
    const float inv = rsqrtf(block_reduce_sum(sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        xn[i] = rc[i] * inv * __ldg(&nw[i]);
    }
}

__global__ void hc_silu_scale_inplace_kernel(float* __restrict__ lo, size_t n, float scale) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        lo[i] = siluf(lo[i] * scale);
    }
}

__global__ void hc_gate_mix_batch_kernel(
    const float* __restrict__ gate_up,    // [m, hc * d]
    const float* __restrict__ scratch_xn, // [m, hc * d]
    float* __restrict__ mixed_out,        // [m, d]
    int m,
    int hc,
    int d
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(m) * d;
    if (idx >= total) return;
    int t = static_cast<int>(idx / d);
    int i = static_cast<int>(idx - static_cast<size_t>(t) * d);
    size_t base = static_cast<size_t>(t) * hc * d + i;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        size_t off = base + static_cast<size_t>(c) * d;
        acc = fmaf(__ldg(&scratch_xn[off]), sigmoidf_safe(__ldg(&gate_up[off])), acc);
    }
    mixed_out[idx] = acc / static_cast<float>(hc);
}

__global__ void shared_swiglu_gate_batch_kernel(
    const float* __restrict__ sh_gate,
    const float* __restrict__ sh_up,
    const float* __restrict__ sh_scale,
    float* __restrict__ sh_act_out,
    int m,
    int inter
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(m) * inter;
    if (idx >= total) return;
    int t = static_cast<int>(idx / inter);
    float s = sigmoidf_safe(__ldg(&sh_scale[t]));
    sh_act_out[idx] = siluf(__ldg(&sh_gate[idx])) * __ldg(&sh_up[idx]) * s;
}

__global__ void router_scale_dot_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hidden
) {
    __shared__ float rbuf[32];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float* xt = x + static_cast<size_t>(t) * hidden;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        acc = fmaf(__ldg(&xt[i]), __ldg(&w[i]), acc);
    }
    float total = block_reduce_sum(acc, rbuf, tid, blockDim.x);
    if (tid == 0) out[t] = total;
}

// ===========================================================================
// 3. Batched Masked Top-8 Router (replaces 1-thread serial loop across m tokens)
// ===========================================================================
__global__ void router_masked_top8_batch_kernel(
    const float* __restrict__ all_logits, // [m, num_experts]
    const uint64_t* __restrict__ all_task_masks,
    const __half* __restrict__ all_router_bias,
    const Qwen4StepParams* __restrict__ sp,
    int layer_idx,
    int num_layers,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int num_experts,
    int top_k
) {
    const int ti = blockIdx.x;
    const int tid = threadIdx.x;
    int task_idx = sp ? sp->task_mask_idx : 0;
    if (task_idx < 0) task_idx = 0;
    const size_t row_off = static_cast<size_t>(task_idx) * num_layers + layer_idx;
    const uint64_t* mask = all_task_masks + row_off * 4;
    const __half* bias = all_router_bias ? (all_router_bias + row_off * num_experts) : nullptr;
    const float* all_temp = (sp != nullptr && sp->router_temp_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->router_temp_ptr))
        : nullptr;
    const float* all_scale = (sp != nullptr && sp->routed_scale_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->routed_scale_ptr))
        : nullptr;
    const float inv_tau = all_temp ? (1.0f / fmaxf(__ldg(&all_temp[row_off]), 1e-6f)) : 1.0f;
    const float beta_l = all_scale ? __ldg(&all_scale[row_off]) : 1.0f;
    const float* logits = all_logits + static_cast<size_t>(ti) * num_experts;

    __shared__ float s_raw[256];
    __shared__ float s_biased[256];
    __shared__ float s_max;
    __shared__ float s_sum;
    __shared__ int s_picked[8];
    __shared__ float s_picked_p[8];
    __shared__ float s_red[32];

    float val = -FLT_MAX;
    float bval = -FLT_MAX;
    bool active = false;
    if (tid < num_experts) {
        active = ((mask[tid >> 6] >> (tid & 63)) & 1ull) != 0ull;
        if (active) {
            val = logits[tid];
            bval = (bias ? (val + __half2float(__ldg(&bias[tid]))) : val) * inv_tau;
        }
        s_raw[tid] = val;
        s_biased[tid] = bval;
    }
    __syncthreads();

    // Warp + block reduction for max(bval) - matches Daily/Game decode routing semantics exactly.
    float mx = warp_reduce_max(bval);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_red[lane] : -FLT_MAX;
        v = warp_reduce_max(v);
        if (lane == 0) s_max = v;
    }
    __syncthreads();

    float e = active ? expf(bval - s_max) : 0.0f;
    float sm = block_reduce_sum(e, s_red, tid, 256);
    if (tid == 0) s_sum = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    __syncthreads();
    if (tid < num_experts) {
        s_raw[tid] = e * s_sum;
    }
    __syncthreads();

    // Parallel top-K selection (8 rounds of warp-reduced argmax over biased score).
    for (int k = 0; k < top_k; ++k) {
        float cur = (tid < num_experts) ? s_biased[tid] : -FLT_MAX;
        int cur_id = tid;
        // Warp argmax (lowest index wins tie)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, cur, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, cur_id, off);
            if (ov > cur || (ov == cur && oi < cur_id)) {
                cur = ov;
                cur_id = oi;
            }
        }
        if (lane == 0) {
            s_red[wid] = cur;
            s_red[wid + 8] = __int_as_float(cur_id);
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_red[lane] : -FLT_MAX;
            int bi = (lane < 8) ? __float_as_int(s_red[lane + 8]) : 1000000;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                if (bi >= 0 && bi < num_experts && s_biased[bi] > -1e30f) {
                    s_picked[k] = bi;
                    s_picked_p[k] = s_raw[bi];
                    s_biased[bi] = -FLT_MAX;
                } else {
                    s_picked[k] = 0;
                    s_picked_p[k] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += s_picked_p[k];
        float inv_w = (wsum > 0.0f) ? (beta_l / wsum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[static_cast<size_t>(ti) * top_k + k] = s_picked[k];
            out_weights[static_cast<size_t>(ti) * top_k + k] = s_picked_p[k] * inv_w;
        }
    }
}

// ===========================================================================
// 4. Zero-Sync GPU Bucket-Sorted Grouped MoE Tensor Core (FixedQ4 / BitplaneQ5!)
// ===========================================================================
__global__ void moe_group_tokens_by_expert_kernel(
    const int32_t* __restrict__ top_experts, // [m * top_k]
    const float* __restrict__ top_weights,   // [m * top_k]
    int32_t* __restrict__ grp_counts,        // [num_experts]
    int32_t* __restrict__ grp_offsets,       // [num_experts + 1]
    int32_t* __restrict__ active_eids,       // [num_experts]
    int32_t* __restrict__ active_offs,       // [num_experts]
    int32_t* __restrict__ active_cnts,       // [num_experts]
    int32_t* __restrict__ n_active_out,      // [1]
    int32_t* __restrict__ sorted_pair,       // [m * top_k] original (token, k) pair index = tok * top_k + k
    float* __restrict__ sorted_wt,           // [m * top_k]
    int m,
    int top_k,
    int num_experts
) {
    __shared__ int s_counts[256];
    __shared__ int s_cursor[256];
    const int tid = threadIdx.x;
    const int n_pairs = m * top_k;

    if (tid < num_experts) {
        s_counts[tid] = 0;
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += blockDim.x) {
        int e = top_experts[i];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0;
        int na = 0;
        for (int e = 0; e < num_experts; ++e) {
            int c = s_counts[e];
            s_cursor[e] = run;
            grp_counts[e] = c;
            grp_offsets[e] = run;
            if (c > 0) {
                active_eids[na] = e;
                active_offs[na] = run;
                active_cnts[na] = c;
                ++na;
            }
            run += c;
        }
        grp_offsets[num_experts] = run;
        *n_active_out = na;
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += blockDim.x) {
        int e = top_experts[i];
        if (e >= 0 && e < num_experts) {
            int pos = atomicAdd(&s_cursor[e], 1);
            sorted_pair[pos] = i;
            sorted_wt[pos] = top_weights[i];
        }
    }
}

// Fast 1-pass check & unpack for any active expert not yet in FixedQ4(40)/BitplaneQ5(41) format.
// When all active experts are resident FixedQ4/Q5 (typical Daily Prefill), exits immediately!
__global__ void moe_prepare_eff_ptrs_kernel(
    const int32_t* __restrict__ active_eids,
    const int32_t* __restrict__ n_active,
    const uint8_t* const* __restrict__ slab_ptrs,
    const uint8_t** __restrict__ eff_ptrs,
    int32_t* __restrict__ cold_ids,
    int32_t* __restrict__ cold_counter,
    uint8_t* __restrict__ cold_scratch,
    size_t cold_stride,
    int max_cold_slots
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *n_active) return;
    const int e = active_eids[idx];
    const uint8_t* p = slab_ptrs[e];
    if (!p) {
        eff_ptrs[e] = nullptr;
        return;
    }
    const auto* ch = reinterpret_cast<const Qwen4FixedExpertHeader*>(p);
    if (ch->codec == 40 || ch->codec == 41 || ch->codec == 42 || !cold_scratch || max_cold_slots <= 0) {
        eff_ptrs[e] = p;
    } else {
        int slot = atomicAdd(cold_counter, 1);
        if (slot < max_cold_slots) {
            cold_ids[slot] = e;
            eff_ptrs[e] = cold_scratch + static_cast<size_t>(slot) * cold_stride;
        } else {
            eff_ptrs[e] = p;
        }
    }
}

// 4-lane-per-row (1 uint32 = 8 weights per thread) branchless FixedQ4/BitplaneQ5 unpacker!
// Guarantees 100% warp utilization across all 128 threads in Grouped MoE WMMA kernels!
__device__ __forceinline__ void unpack_fixed_u32_to_f16(
    const uint4* lo4_row,
    const uint32_t* hi1_row,
    const __half* sc_row,
    bool is_q5,
    int blk32,
    int w,      // 0..3 within uint4 (8 weights: lo[4*w..+4] and hi[16+4*w..+4])
    __half* dst32
) {
    const uint32_t* lo_u32 = reinterpret_cast<const uint32_t*>(&lo4_row[blk32]);
    const uint32_t v = __ldg(&lo_u32[w]);
    const float dw = __half2float(__ldg(&sc_row[blk32 >> 2]));
    const uint32_t hi = is_q5 ? __ldg(&hi1_row[blk32]) : 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx_lo = w * 4 + i;
        const int idx_hi = 16 + idx_lo;
        const uint32_t u_lo = (v >> (8 * i)) & 0x0Fu;
        const uint32_t u_hi = (v >> (8 * i + 4)) & 0x0Fu;
        int q_lo, q_hi;
        if (!is_q5) {
            q_lo = static_cast<int>(u_lo) - 8;
            q_hi = static_cast<int>(u_hi) - 8;
        } else {
            q_lo = static_cast<int>(u_lo | (((hi >> idx_lo) & 1u) << 4)) - 16;
            q_hi = static_cast<int>(u_hi | (((hi >> idx_hi) & 1u) << 4)) - 16;
        }
        dst32[idx_lo] = __float2half_rn(dw * static_cast<float>(q_lo));
        dst32[idx_hi] = __float2half_rn(dw * static_cast<float>(q_hi));
    }
}

// BF16 unpacker for Grouped MoE down projection (eliminates FP16 SwiGLU overflow up to 3.4e38).
__device__ __forceinline__ void unpack_fixed_u32_to_bf16(
    const uint4* lo4_row,
    const uint32_t* hi1_row,
    const __half* sc_row,
    bool is_q5,
    int blk32,
    int w,
    __nv_bfloat16* dst32
) {
    const uint32_t* lo_u32 = reinterpret_cast<const uint32_t*>(&lo4_row[blk32]);
    const uint32_t v = __ldg(&lo_u32[w]);
    const float dw = __half2float(__ldg(&sc_row[blk32 >> 2]));
    const uint32_t hi = is_q5 ? __ldg(&hi1_row[blk32]) : 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx_lo = w * 4 + i;
        const int idx_hi = 16 + idx_lo;
        const uint32_t u_lo = (v >> (8 * i)) & 0x0Fu;
        const uint32_t u_hi = (v >> (8 * i + 4)) & 0x0Fu;
        int q_lo, q_hi;
        if (!is_q5) {
            q_lo = static_cast<int>(u_lo) - 8;
            q_hi = static_cast<int>(u_hi) - 8;
        } else {
            q_lo = static_cast<int>(u_lo | (((hi >> idx_lo) & 1u) << 4)) - 16;
            q_hi = static_cast<int>(u_hi | (((hi >> idx_hi) & 1u) << 4)) - 16;
        }
        dst32[idx_lo] = __float2bfloat16_rn(dw * static_cast<float>(q_lo));
        dst32[idx_hi] = __float2bfloat16_rn(dw * static_cast<float>(q_hi));
    }
}

// 4-lane-per-row (8 weights/thread) branchless FixedQ3 (codec=42) unpacker to FP16.
__device__ __forceinline__ void unpack_fixed_q3_to_f16(
    const uint32_t* q3_row,
    const __half* sc_row,
    int blk32,
    int w,      // 0..3 -> 8 weights [w*8 .. w*8+7]
    __half* dst32
) {
    const uint32_t b0 = __ldg(&q3_row[3 * blk32 + 0]);
    const uint32_t b1 = __ldg(&q3_row[3 * blk32 + 1]);
    const uint32_t b2 = __ldg(&q3_row[3 * blk32 + 2]);
    const float dw = __half2float(__ldg(&sc_row[blk32 >> 2]));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = w * 8 + i;
        const int u = static_cast<int>(((b0 >> idx) & 1u) | (((b1 >> idx) & 1u) << 1) | (((b2 >> idx) & 1u) << 2));
        dst32[idx] = __float2half_rn(dw * static_cast<float>(u - 4));
    }
}

// 4-lane-per-row (8 weights/thread) branchless FixedQ3 (codec=42) unpacker to BF16.
__device__ __forceinline__ void unpack_fixed_q3_to_bf16(
    const uint32_t* q3_row,
    const __half* sc_row,
    int blk32,
    int w,
    __nv_bfloat16* dst32
) {
    const uint32_t b0 = __ldg(&q3_row[3 * blk32 + 0]);
    const uint32_t b1 = __ldg(&q3_row[3 * blk32 + 1]);
    const uint32_t b2 = __ldg(&q3_row[3 * blk32 + 2]);
    const float dw = __half2float(__ldg(&sc_row[blk32 >> 2]));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = w * 8 + i;
        const int u = static_cast<int>(((b0 >> idx) & 1u) | (((b1 >> idx) & 1u) << 1) | (((b2 >> idx) & 1u) << 2));
        dst32[idx] = __float2bfloat16_rn(dw * static_cast<float>(u - 4));
    }
}

// Grouped MoE gate_up + SwiGLU using WMMA 16x16x16 Tensor Core!
// Direct zero-HBM-roundtrip consumption of Step 3 FixedQ4 (40) & BitplaneQ5 (41)!
// Stores SwiGLU intermediate as BF16 to match FP32 dynamic range with zero FP16 Inf overflow.
// Grid = (inter / 16, num_experts), Block = 128 (4 warps).
// Each warp processes 16 tokens in the expert bucket; all 4 warps share the exact same
// gate/up weight tile in SMEM -> 1 weight load serves up to 64 tokens per pass!
__global__ void moe_grouped_gate_up_swiglu_wmma_kernel(
    const __half* __restrict__ x_f16,         // [m, hidden]
    const int32_t* __restrict__ active_eids,
    const int32_t* __restrict__ active_offs,
    const int32_t* __restrict__ active_cnts,
    const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ sorted_pair,
    const uint8_t* const* __restrict__ eff_ptrs,
    __nv_bfloat16* __restrict__ h_bf16_out,   // [m * top_k, inter]
    int hidden,
    int inter,
    int top_k
) {
    const int act_idx = blockIdx.y;
    if (act_idx >= *n_active) return;

    const int e = active_eids[act_idx];
    const uint8_t* slab = eff_ptrs[e];
    if (!slab) return;
    const auto* fh = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
    if (fh->codec != 40 && fh->codec != 41 && fh->codec != 42) return;

    const int off = active_offs[act_idx];
    const int cnt = active_cnts[act_idx];
    const int n0 = blockIdx.x * 16;
    const bool is_q5 = (fh->codec == 41);
    const bool is_q3 = (fh->codec == 42);
    const int nb = hidden >> 5;
    const int ng = hidden >> 7;
    const uint4* gu_lo4 = reinterpret_cast<const uint4*>(slab + fh->gu_low4_off);
    const uint32_t* gu_q3 = reinterpret_cast<const uint32_t*>(slab + fh->gu_low4_off);
    const uint32_t* gu_hi1 = is_q5 ? reinterpret_cast<const uint32_t*>(slab + fh->gu_hi1_off) : nullptr;
    const __half* gu_sc = reinterpret_cast<const __half*>(slab + fh->gu_scales_off);

    constexpr int TK = 32;
    constexpr int S_STRIDE = TK + 8; // bank-conflict padding (40 halfs = 80B)
    __shared__ __half s_x[64 * S_STRIDE];
    __shared__ __half s_wg[16 * S_STRIDE];
    __shared__ __half s_wu[16 * S_STRIDE];
    __shared__ float s_g[4][256];
    __shared__ float s_u[4][256];
    __shared__ int s_tok[64];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;

    for (int m_base = 0; m_base < cnt; m_base += 64) {
        const int valid_m = min(64, cnt - m_base);
        if (tid < 64) {
            s_tok[tid] = (tid < valid_m) ? (sorted_pair[off + m_base + tid] / top_k) : -1;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_u;
        wmma::fill_fragment(acc_g, 0.0f);
        wmma::fill_fragment(acc_u, 0.0f);
        const bool warp_active = (wid * 16 < valid_m);

        for (int k0 = 0; k0 < hidden; k0 += TK) {
            const int blk32 = k0 >> 5;
            // 100% thread utilization: 32 rows (16 gate + 16 up) x 4 threads/row = 128 threads!
            {
                const int row_u = tid >> 2;   // 0..31
                const int w_u = tid & 3;      // 0..3 (8 weights each)
                const bool is_up = (row_u >= 16);
                const int r_loc = row_u & 15;
                const int r = (is_up ? inter : 0) + n0 + r_loc;
                __half* dst = is_up ? (&s_wu[r_loc * S_STRIDE]) : (&s_wg[r_loc * S_STRIDE]);
                if (is_q3) {
                    unpack_fixed_q3_to_f16(
                        gu_q3 + static_cast<size_t>(r) * nb * 3u,
                        gu_sc + static_cast<size_t>(r) * ng,
                        blk32, w_u, dst
                    );
                } else {
                    unpack_fixed_u32_to_f16(
                        gu_lo4 + static_cast<size_t>(r) * nb,
                        is_q5 ? (gu_hi1 + static_cast<size_t>(r) * nb) : nullptr,
                        gu_sc + static_cast<size_t>(r) * ng,
                        is_q5, blk32, w_u, dst
                    );
                }
            }
            // Collaboratively load x[valid_m, k0..k0+32] (uint4/half2 vectorized: 64*32/8 = 256 half8).
            const int row_x = tid >> 1;    // 0..63
            const int half_x = tid & 1;    // 0 or 1 (16 halfs = 32B)
            const int tok = s_tok[row_x];
            __half* sx_dst = &s_x[row_x * S_STRIDE + half_x * 16];
            if (tok >= 0) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(tok) * hidden + k0 + half_x * 16);
                uint4* d_u4 = reinterpret_cast<uint4*>(sx_dst);
                d_u4[0] = __ldg(&x_u4[0]);
                d_u4[1] = __ldg(&x_u4[1]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* d_u4 = reinterpret_cast<uint4*>(sx_dst);
                d_u4[0] = z;
                d_u4[1] = z;
            }
            __syncthreads();

            if (warp_active) {
                const __half* mx_base = &s_x[(wid * 16) * S_STRIDE];
#pragma unroll
                for (int ks = 0; ks < TK; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbg;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbu;
                    wmma::load_matrix_sync(fa, mx_base + ks, S_STRIDE);
                    wmma::load_matrix_sync(fbg, &s_wg[ks], S_STRIDE);
                    wmma::load_matrix_sync(fbu, &s_wu[ks], S_STRIDE);
                    wmma::mma_sync(acc_g, fa, fbg, acc_g);
                    wmma::mma_sync(acc_u, fa, fbu, acc_u);
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            wmma::store_matrix_sync(s_g[wid], acc_g, 16, wmma::mem_row_major);
            wmma::store_matrix_sync(s_u[wid], acc_u, 16, wmma::mem_row_major);
            const int lane = tid & 31;
            const int wm = min(16, valid_m - wid * 16);
            for (int i = lane; i < wm * 16; i += 32) {
                const int rm = i >> 4;
                const int rn = i & 15;
                float gv = s_g[wid][i];
                float uv = s_u[wid][i];
                h_bf16_out[static_cast<size_t>(off + m_base + wid * 16 + rm) * inter + n0 + rn] =
                    __float2bfloat16_rn(siluf(gv) * uv);
            }
        }
        __syncthreads();
    }
}

// Grouped MoE down projection using BF16 WMMA 16x16x16 Tensor Core (FP32 exponent range)!
// Grid = (hidden / 16, num_experts), Block = 128 (4 warps).
// Each (token, k) pair owns a private row in `pair_y`; the fixed-order reduce kernel below sums
// the top_k rows per token, so the result is bit-identical run to run (no float atomics).
__global__ void moe_grouped_down_wmma_kernel(
    const __nv_bfloat16* __restrict__ h_bf16, // [m * top_k, inter]
    const int32_t* __restrict__ active_eids,
    const int32_t* __restrict__ active_offs,
    const int32_t* __restrict__ active_cnts,
    const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_wt,
    const uint8_t* const* __restrict__ eff_ptrs,
    float* __restrict__ pair_y,               // [m * top_k, hidden], only valid nonzero pairs are written
    int hidden,
    int inter
) {
    const int act_idx = blockIdx.y;
    if (act_idx >= *n_active) return;

    const int e = active_eids[act_idx];
    const uint8_t* slab = eff_ptrs[e];
    if (!slab) return;
    const auto* fh = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
    if (fh->codec != 40 && fh->codec != 41 && fh->codec != 42) return;

    const int off = active_offs[act_idx];
    const int cnt = active_cnts[act_idx];
    const int n0 = blockIdx.x * 16;
    const bool is_q5 = (fh->codec == 41);
    const bool is_q3 = (fh->codec == 42);
    const int nb = inter >> 5;
    const int ng = inter >> 7;
    const uint4* dn_lo4 = reinterpret_cast<const uint4*>(slab + fh->dn_low4_off);
    const uint32_t* dn_q3 = reinterpret_cast<const uint32_t*>(slab + fh->dn_low4_off);
    const uint32_t* dn_hi1 = is_q5 ? reinterpret_cast<const uint32_t*>(slab + fh->dn_hi1_off) : nullptr;
    const __half* dn_sc = reinterpret_cast<const __half*>(slab + fh->dn_scales_off);

    constexpr int TK = 64; // 16 rows x 8 threads/row = 128 threads (100% utilization, 2x fewer barriers!)
    constexpr int S_STRIDE = TK + 8;
    __shared__ __nv_bfloat16 s_h[64 * S_STRIDE];
    __shared__ __nv_bfloat16 s_w[16 * S_STRIDE];
    __shared__ float s_o[4][256];
    __shared__ int s_tok[64];
    __shared__ float s_wt[64];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;

    for (int m_base = 0; m_base < cnt; m_base += 64) {
        const int valid_m = min(64, cnt - m_base);
        if (tid < 64) {
            if (tid < valid_m) {
                s_tok[tid] = sorted_pair[off + m_base + tid];
                s_wt[tid] = sorted_wt[off + m_base + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid] = 0.0f;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        const bool warp_active = (wid * 16 < valid_m);

        for (int k0 = 0; k0 < inter; k0 += TK) {
            // 16 rows x 2 blk32 x 4 threads = 128 threads (100% active!)
            const int r_loc = tid >> 3;         // 0..15
            const int sub_b = (tid >> 2) & 1;   // 0 or 1 (k0 + sub_b*32)
            const int w_u = tid & 3;            // 0..3
            const int r = n0 + r_loc;
            const int blk32 = (k0 >> 5) + sub_b;
            if (is_q3) {
                unpack_fixed_q3_to_bf16(
                    dn_q3 + static_cast<size_t>(r) * nb * 3u,
                    dn_sc + static_cast<size_t>(r) * ng,
                    blk32, w_u, &s_w[r_loc * S_STRIDE + sub_b * 32]
                );
            } else {
                unpack_fixed_u32_to_bf16(
                    dn_lo4 + static_cast<size_t>(r) * nb,
                    is_q5 ? (dn_hi1 + static_cast<size_t>(r) * nb) : nullptr,
                    dn_sc + static_cast<size_t>(r) * ng,
                    is_q5, blk32, w_u, &s_w[r_loc * S_STRIDE + sub_b * 32]
                );
            }
            // Collaboratively load s_h[64, 64] (64*64/8 = 512 uint4 -> 4 uint4/thread!)
            for (int u = tid; u < 512; u += 128) {
                const int row_h = u >> 3;   // 0..63
                const int seg = u & 7;      // 0..7 (8 bf16 = 16B = uint4)
                __nv_bfloat16* sh_dst = &s_h[row_h * S_STRIDE + seg * 8];
                if (row_h < valid_m) {
                    const uint4* h_u4 = reinterpret_cast<const uint4*>(
                        h_bf16 + static_cast<size_t>(off + m_base + row_h) * inter + k0 + seg * 8
                    );
                    *reinterpret_cast<uint4*>(sh_dst) = __ldg(h_u4);
                } else {
                    *reinterpret_cast<uint4*>(sh_dst) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            if (warp_active) {
                const __nv_bfloat16* mh_base = &s_h[(wid * 16) * S_STRIDE];
#pragma unroll
                for (int ks = 0; ks < TK; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, mh_base + ks, S_STRIDE);
                    wmma::load_matrix_sync(fb, &s_w[ks], S_STRIDE);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
            }
            __syncthreads();
        }

        if (warp_active) {
            wmma::store_matrix_sync(s_o[wid], acc, 16, wmma::mem_row_major);
            const int lane = tid & 31;
            const int wm = min(16, valid_m - wid * 16);
            for (int i = lane; i < wm * 16; i += 32) {
                const int rm = i >> 4;
                const int rn = i & 15;
                const int pair = s_tok[wid * 16 + rm];
                const float wt = s_wt[wid * 16 + rm];
                if (pair >= 0 && wt != 0.0f) {
                    pair_y[static_cast<size_t>(pair) * hidden + n0 + rn] = wt * s_o[wid][i];
                }
            }
        }
        __syncthreads();
    }
}

// Do not clear m * top_k * hidden floats just to represent missing rows.
// Test the same predicates as the down projection once per pair and read
// only written rows. The reduction order remains k = 0 .. top_k - 1.
__global__ void moe_pair_reduce_kernel(
    const float* __restrict__ pair_y, float* __restrict__ y_out,
    const int32_t* __restrict__ top_experts, const float* __restrict__ top_weights,
    const uint8_t* const* __restrict__ eff_ptrs, int num_experts, int hidden, int top_k
) {
    const size_t tok = blockIdx.x;
    __shared__ uint32_t valid;
    if (threadIdx.x < 32) {
        bool written = false;
        if (threadIdx.x < top_k) {
            const int pair = tok * top_k + threadIdx.x;
            const int id = top_experts[pair];
            if (id >= 0 && id < num_experts && top_weights[pair] != 0.0f) {
                const auto* hdr = reinterpret_cast<const Qwen4FixedExpertHeader*>(eff_ptrs[id]);
                written = hdr && (hdr->codec == 40 || hdr->codec == 41 || hdr->codec == 42);
            }
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, written);
        if (threadIdx.x == 0) valid = mask;
    }
    __syncthreads();
    for (int n = threadIdx.x; n < hidden; n += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += (valid & (1u << k)) ? pair_y[(tok * top_k + k) * hidden + n] : 0.0f;
        }
        y_out[tok * hidden + n] = acc;
    }
}

// ===========================================================================
// 5. Batched QSA Prefill: Prepare Heads + Pool K + Causal FlashAttention-2
// ===========================================================================
// Single launch for ALL m tokens: Q/K/idxQ RMSNorm + M-RoPE + KV cache store + ik_raw store!
// Grid = (nh + nk + ni + 1, m), Block = 128
__global__ void qsa_prepare_heads_batch_kernel(
    float* __restrict__ q_all,       // [m, 2 * nh * d]
    float* __restrict__ k_all,       // [m, nk * d]
    const float* __restrict__ v_all, // [m, nk * d]
    float* __restrict__ iq_all,      // [m, (ni + 1) * di]
    float* __restrict__ ik_raw_out,  // [m, di]
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ iw,
    __half* const* __restrict__ rows,
    int layer,
    int seq_pos_base,
    int rope_pos_base,
    int nh, int nk, int d, int ni, int di,
    int rot, float theta, int sh, int sw, float eps
) {
    const int h = blockIdx.x;
    const int ti = blockIdx.y;
    const int pos = seq_pos_base + ti;
    const int rpos = rope_pos_base + ti;
    const int qd = nh * d;
    const int kd = nk * d;
    const int id = (ni + 1) * di;

    if (h == nh + nk + ni) {
        // Copy the raw index key for the pooling pass.
        const float* src = iq_all + static_cast<size_t>(ti) * id + ni * di;
        float* dst = ik_raw_out + static_cast<size_t>(ti) * di;
        for (int j = threadIdx.x; j < di; j += blockDim.x) dst[j] = src[j];
        return;
    }

    const bool is_k = (h >= nh && h < nh + nk);
    float* p;
    const float* w;
    int dim;
    if (h < nh) {
        p = q_all + static_cast<size_t>(ti) * 2 * qd + 2 * h * d;
        w = qw;
        dim = d;
    } else if (is_k) {
        p = k_all + static_cast<size_t>(ti) * kd + (h - nh) * d;
        w = kw;
        dim = d;
    } else {
        p = iq_all + static_cast<size_t>(ti) * id + (h - nh - nk) * di;
        w = iw;
        dim = di;
    }

    __shared__ float rbuf[32];
    float sq = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = p[j];
        sq = fmaf(v, v, sq);
    }
    float inv = rsqrtf(block_reduce_sum(sq, rbuf, threadIdx.x, blockDim.x) / static_cast<float>(dim) + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) p[j] *= inv * __ldg(&w[j]);
    __syncthreads();

    rotate_qsa_head<false>(p, rot, theta, rpos, rpos, rpos, sh, sw);
    __syncthreads();

    if (is_k) {
        const int kv = h - nh;
        __half* kc = rows[pos] + static_cast<size_t>(layer) * 2 * nk * d + kv * d;
        __half* vc = kc + nk * d;
        const float* v_src = v_all + static_cast<size_t>(ti) * kd + kv * d;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            kc[j] = __float2half_rn(p[j]);
            vc[j] = __float2half_rn(v_src[j]);
        }
    }
}

// The raw index matrix contains only the key column (no query heads).
__global__ void qsa_pool_k_batch_kernel(
    const float* __restrict__ ik_raw, // [m, di]
    const float* __restrict__ pw,     // [di]
    float* __restrict__ tail,         // [ratio * di + 3]
    __half* __restrict__ pool,        // [max_pooled * di]
    int m, int seq_pos_base, int rope_pos_base,
    int di, int ratio, int rot, float theta, int sh, int sw, float eps
) {
    pool_index_group<false>(ik_raw, pw, tail, pool, m, seq_pos_base, rope_pos_base, 0,
        di, ratio, rot, theta, sh, sw, eps);
}

// Causal FlashAttention-2 Prefill kernel (full visible when total_seq <= budget).
// Grid = (nh, ceil(m / BM)), Block = BM * 32 (BM = 4 warps = 4 Query tokens sharing SMEM K/V tiles!).
template <int BM, int BC, int MAX_D>
__global__ void qsa_fa2_prefill_causal_f16_kernel(
    const float* __restrict__ q_all,  // [m, nh * 2 * d]
    __half* const* __restrict__ rows,
    int layer,
    float* __restrict__ ctx_all,      // [m, nh * d]
    int seq_pos_base,
    int m,
    int nh,
    int nk,
    int d,
    int pasta_token_end,
    float pasta_alpha_log2,
    const float* __restrict__ mem_k_rot,
    const float* __restrict__ mem_v,
    int mem_num_slots,
    float mem_log2_scale
) {
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * BM;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ti = q_base + wid;
    const int kvh = h / (nh / nk);
    const float scale = rsqrtf(static_cast<float>(d));

    __shared__ __half s_k[BC * MAX_D];
    __shared__ __half s_v[BC * MAX_D];

    const int q_pos = seq_pos_base + ti;
    const int q_valid = (ti < m);
    const int group_max_pos = seq_pos_base + min(m - 1, q_base + BM - 1);
    const int n_total_kv = group_max_pos + 1;
    const bool use_vec8 = ((d & 7) == 0);
    const int d8 = d >> 3;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2e;

    float2 q_reg2[4];
    float2 acc2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg2[i] = make_float2(0.0f, 0.0f);
        acc2[i] = make_float2(0.0f, 0.0f);
    }
    const int d2 = d >> 1;
    if (q_valid) {
        const float2* qr2 = reinterpret_cast<const float2*>(q_all + (static_cast<size_t>(ti) * nh + h) * 2 * d);
        for (int j2 = lane; j2 < d2; j2 += 32) q_reg2[j2 >> 5] = __ldg(&qr2[j2]);
    }
    float peak = -FLT_MAX;
    float sum = 0.0f;
    const int tid = threadIdx.x;
    const int num_threads = BM * 32;

    for (int kv_start = 0; kv_start < n_total_kv; kv_start += BC) {
        const int kv_len = min(BC, n_total_kv - kv_start);
        // 128-bit coalesced uint4 K/V tile load into SMEM!
        if (use_vec8) {
            const int total_u4 = kv_len * d8;
            for (int u = tid; u < total_u4; u += num_threads) {
                const int kt = u / d8;
                const int j8 = u - kt * d8;
                const uint4* kc4 = reinterpret_cast<const uint4*>(rows[kv_start + kt] + static_cast<size_t>(layer) * 2 * nk * d + kvh * d);
                *reinterpret_cast<uint4*>(&s_k[kt * d + j8 * 8]) = __ldg(&kc4[j8]);
                *reinterpret_cast<uint4*>(&s_v[kt * d + j8 * 8]) = __ldg(&kc4[nk * d8 + j8]);
            }
        } else {
            for (int idx = tid; idx < kv_len * d; idx += num_threads) {
                const int kt = idx / d;
                const int j = idx - kt * d;
                const __half* kc = rows[kv_start + kt] + static_cast<size_t>(layer) * 2 * nk * d + kvh * d;
                s_k[idx] = __ldg(&kc[j]);
                s_v[idx] = __ldg(&kc[nk * d + j]);
            }
        }
        __syncthreads();

        if (q_valid && kv_start <= q_pos) {
            const int inner_end = min(kv_len, q_pos - kv_start + 1);
            // Tile-batched online softmax: zero shuffles in dot loop, rescale acc ONCE per tile!
            float tile_scores[BC];
            float tile_max = -FLT_MAX;
            for (int kt = 0; kt < inner_end; ++kt) {
                const __half2* kr2 = reinterpret_cast<const __half2*>(&s_k[kt * d]);
                float dot = 0.0f;
                for (int j2 = lane; j2 < d2; j2 += 32) {
                    float2 kv = __half22float2(kr2[j2]);
                    float2 qv = q_reg2[j2 >> 5];
                    dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, dot));
                }
                float sc = warp_reduce_sum(dot) * scale_log2;
                if (kv_start + kt < pasta_token_end) sc += pasta_alpha_log2;
                tile_scores[kt] = sc;
                if (sc > tile_max) tile_max = sc;
            }
            const float next = fmaxf(peak, tile_max);
            const float alpha = exp2f(peak - next);
            sum *= alpha;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc2[i].x *= alpha;
                acc2[i].y *= alpha;
            }
            for (int kt = 0; kt < inner_end; ++kt) {
                const float beta = exp2f(tile_scores[kt] - next);
                sum += beta;
                const __half2* vr2 = reinterpret_cast<const __half2*>(&s_v[kt * d]);
                for (int j2 = lane; j2 < d2; j2 += 32) {
                    float2 vv = __half22float2(vr2[j2]);
                    float2& a = acc2[j2 >> 5];
                    a.x = fmaf(beta, vv.x, a.x);
                    a.y = fmaf(beta, vv.y, a.y);
                }
            }
            peak = next;
        }
        __syncthreads();
    }

    if (q_valid && mem_num_slots > 0 && mem_k_rot != nullptr && mem_v != nullptr) {
        for (int ms = 0; ms < mem_num_slots; ++ms) {
            const size_t moff = (static_cast<size_t>(kvh) * mem_num_slots + ms) * d;
            const float2* km2 = reinterpret_cast<const float2*>(mem_k_rot + moff);
            float dot = 0.0f;
            for (int j2 = lane; j2 < d2; j2 += 32) {
                float2 kv = __ldg(&km2[j2]);
                float2 qv = q_reg2[j2 >> 5];
                dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, dot));
            }
            const float sc = warp_reduce_sum(dot) * scale_log2 + mem_log2_scale;
            const float next = fmaxf(peak, sc);
            const float alpha = (peak == -FLT_MAX) ? 0.0f : exp2f(peak - next);
            const float beta = exp2f(sc - next);
            sum = sum * alpha + beta;
            const float2* vm2 = reinterpret_cast<const float2*>(mem_v + moff);
            for (int j2 = lane; j2 < d2; j2 += 32) {
                float2 vv = __ldg(&vm2[j2]);
                float2& a = acc2[j2 >> 5];
                a.x = fmaf(a.x, alpha, beta * vv.x);
                a.y = fmaf(a.y, alpha, beta * vv.y);
            }
            peak = next;
        }
    }

    if (q_valid) {
        const float2* gr2 = reinterpret_cast<const float2*>(q_all + (static_cast<size_t>(ti) * nh + h) * 2 * d + d);
        float2* dst2 = reinterpret_cast<float2*>(ctx_all + (static_cast<size_t>(ti) * nh + h) * d);
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int j2 = lane; j2 < d2; j2 += 32) {
            float2 gv = __ldg(&gr2[j2]);
            float2 a = acc2[j2 >> 5];
            dst2[j2] = make_float2(a.x * inv_sum * sigmoidf_safe(gv.x), a.y * inv_sum * sigmoidf_safe(gv.y));
        }
    }
}

// Sparse fallback index_scores/select_blocks/sparse_context for ultra-long prefill (> budget).
__global__ void qsa_index_scores_tc_kernel(
    const float* iq, const __half* pool, float* scores,
    int pos, int ni, int di, int ratio, int keep, int stride,
    const float* gdn_block_drift, float deltas_weight_cap, float deltas_inv_scale
) {
    const int row = blockIdx.y;
    iq += static_cast<size_t>(row) * (ni + 1) * di;
    scores += static_cast<size_t>(row) * stride;
    int n = (pos + row + 1) / ratio;
    if (n <= keep) return;
    const bool use_prior = (gdn_block_drift != nullptr) && (deltas_weight_cap > 0.0f);
    int lane = threadIdx.x & 31;
    for (int b = blockIdx.x * 8 + (threadIdx.x >> 5); b < n; b += gridDim.x * 8) {
        float score = 0.0f;
        for (int h = 0; h < ni; ++h) {
            float dot = 0.0f;
            for (int j = lane; j < di; j += 32) {
                dot = fmaf(iq[h * di + j], __half2float(__ldg(&pool[static_cast<size_t>(b) * di + j])), dot);
            }
            score += fmaxf(0.0f, warp_reduce_sum(dot));
        }
        if (lane == 0) {
            float sc = score * rsqrtf(static_cast<float>(di));
            if (use_prior) {
                sc += deltas_weight_cap * tanhf(fmaxf(__ldg(&gdn_block_drift[b]), 0.0f) * deltas_inv_scale);
            }
            scores[b] = sc;
        }
    }
}

__global__ void qsa_select_blocks_tc_kernel(
    const float* scores, int* ids, int pos, int ratio, int keep, int stride, int pin_blocks
) {
    const int row = blockIdx.x;
    scores += static_cast<size_t>(row) * stride;
    ids += static_cast<size_t>(row) * keep;
    int n = (pos + row + 1) / ratio;
    select_qsa_blocks_256_after_pin(scores, ids, n, keep, pin_blocks);
}

// Cache the query in registers and load two independent K rows together.
// The dot products may overlap, but the online softmax and V updates must
// follow the selected token order. The final odd token only updates once.
template<int HeadDim>
__global__ void qsa_sparse_context_tc_kernel(
    const float* q, __half* const* rows, int layer, const int* ids,
    float* ctx, int pos, int nh, int nk, int dim, int ratio, int keep,
    int pin_blocks, int pasta_token_end, float pasta_alpha,
    const float* mem_k_rot, const float* mem_v, int mem_num_slots, float mem_log_scale
) {
    // The runtime scale retains the original rsqrtf rounding. Only
    // specialize the number of lanes, never the floating-point scale.
    constexpr int Unroll = 2;
    constexpr int Groups = HeadDim ? HeadDim / 32 : 8;
    const int width = HeadDim ? HeadDim : dim;
    const int row = blockIdx.y;
    const int h = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (h >= nh) return;
    const int lane = threadIdx.x & 31;
    const int kvh = h / (nh / nk);
    const int n = pos + row + 1;
    const int full = n / ratio;
    const int p = (pin_blocks > 0) ? pin_blocks : 0;
    const bool full_dense = (full <= p + keep);
    const int pinned_toks = full_dense ? 0 : (p * ratio);
    const int selected_toks = full_dense ? 0 : (keep * ratio);
    const int count = full_dense ? n : (pinned_toks + selected_toks + (n % ratio));
    ids += size_t(row) * keep;
    const size_t off = (size_t(row) * nh + h) * width;
    const size_t head = (size_t(layer) * 2 * nk + kvh) * width;
    const float scale = rsqrtf(static_cast<float>(dim));
    float query[Groups] = {}, acc[Groups] = {};
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
        if (HeadDim != 0 || j * 32 + lane < dim) query[j] = q[off * 2 + j * 32 + lane];
    }

    float sum = 0.0f, peak = -FLT_MAX;
    for (int base = 0; base < count; base += Unroll) {
        const __half* keys[Unroll];
        int toks[Unroll];
        float dots[Unroll] = {};
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            const int i = min(base + u, count - 1);
            int tok;
            if (full_dense || i < pinned_toks) {
                tok = i;
            } else if (i < pinned_toks + selected_toks) {
                const int si = i - pinned_toks;
                tok = ids[si / ratio] * ratio + (si % ratio);
            } else {
                tok = full * ratio + (i - pinned_toks - selected_toks);
            }
            toks[u] = tok;
            keys[u] = rows[tok] + head;
        }
#pragma unroll
        for (int j = 0; j < Groups; ++j) {
#pragma unroll
            for (int u = 0; u < Unroll; ++u) {
                if (HeadDim != 0 || j * 32 + lane < dim) {
                    dots[u] = fmaf(query[j], __half2float(__ldg(keys[u] + j * 32 + lane)), dots[u]);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            if (base + u >= count) break;
            float score = warp_reduce_sum(dots[u]) * scale;
            if (toks[u] < pasta_token_end) score += pasta_alpha;
            const float next = fmaxf(peak, score);
            const float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
            const float beta = expf(score - next);
            sum = sum * alpha + beta;
            const __half* values = keys[u] + nk * width;
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                if (HeadDim != 0 || j * 32 + lane < dim) {
                    acc[j] = fmaf(beta, __half2float(__ldg(values + j * 32 + lane)), acc[j] * alpha);
                }
            }
            peak = next;
        }
    }
    if (mem_num_slots > 0 && mem_k_rot != nullptr && mem_v != nullptr) {
        for (int ms = 0; ms < mem_num_slots; ++ms) {
            const size_t moff = (static_cast<size_t>(kvh) * mem_num_slots + ms) * width;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                if (HeadDim != 0 || j * 32 + lane < dim) {
                    dot = fmaf(query[j], __ldg(mem_k_rot + moff + j * 32 + lane), dot);
                }
            }
            const float score = warp_reduce_sum(dot) * scale + mem_log_scale;
            const float next = fmaxf(peak, score);
            const float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
            const float beta = expf(score - next);
            sum = sum * alpha + beta;
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                if (HeadDim != 0 || j * 32 + lane < dim) {
                    acc[j] = fmaf(beta, __ldg(mem_v + moff + j * 32 + lane), acc[j] * alpha);
                }
            }
            peak = next;
        }
    }
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
        const int i = j * 32 + lane;
        if (HeadDim != 0 || i < dim) ctx[off + i] = (acc[j] / sum) * sigmoidf_safe(q[off * 2 + width + i]);
    }
}

// ===========================================================================
// 6. Batched GDN prefill with register-resident state
// ===========================================================================
constexpr int GDN_CONV_STEPS = 4;
__global__ void gdn_conv_silu_l2norm_tc_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_out,
    int t, int c_dim, int nk, int d, float eps
) {
    __shared__ float rbuf[32];
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int ch = head * d + tid;
    if (ch >= c_dim) return;

    const float* cw = conv1d_w + static_cast<size_t>(ch) * 4;
    float* st = conv_state + static_cast<size_t>(ch) * 3;
    const float w0 = __ldg(&cw[0]), w1 = __ldg(&cw[1]), w2 = __ldg(&cw[2]), w3 = __ldg(&cw[3]);
    // Only the first block reads the three historical samples. Other
    // blocks obtain their full left context from the immutable input.
    constexpr int STEPS = GDN_CONV_STEPS;
    const int start = blockIdx.y * STEPS;
    const float* cur = qkv + ch;
    float s0 = start ? cur[static_cast<size_t>(start - 3) * c_dim] : st[0];
    float s1 = start ? cur[static_cast<size_t>(start - 2) * c_dim] : st[1];
    float s2 = start ? cur[static_cast<size_t>(start - 1) * c_dim] : st[2];
    const bool is_qk = (head < 2 * nk);

    for (int ti = start; ti < min(start + STEPS, t); ++ti) {
        float x_cur = __ldg(&qkv[static_cast<size_t>(ti) * c_dim + ch]);
        float val = siluf(fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x_cur * w3))));
        s0 = s1; s1 = s2; s2 = x_cur;
        if (is_qk) {
            float sq = block_reduce_sum(val * val, rbuf, tid, d);
            val *= rsqrtf(sq + eps);
        }
        conv_out[static_cast<size_t>(ti) * c_dim + ch] = val;
    }
    if (start == 0) {
        if (t <= STEPS) {
            st[0] = s0; st[1] = s1; st[2] = s2;
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) st[i] = cur[static_cast<size_t>(t - 3 + i) * c_dim];
        }
    }
}

// Stage 32 timesteps per block while preserving the recurrent update order.
// Cuts global memory reads and __syncthreads() pressure drastically across long prefills!
__global__ void gdn_chunk32_recurrence_d128_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ o_raw_out,
    int t, int nk, int nv
) {
    constexpr int D = 128;
    constexpr int CHUNK = 32; // 32 * 128 * 2 * 4 = 32 KiB SMEM for Q & K!
    constexpr int ROWS_WARP = 32;
    __shared__ float q_smem[CHUNK][D];
    __shared__ float k_smem[CHUNK][D];
    __shared__ float g_smem[CHUNK];
    __shared__ float b_smem[CHUNK];
    __shared__ float part_smem[4][32];

    const int hv = blockIdx.x;
    const int dv_blk = blockIdx.y;
    const int hk = hv >> 1;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv = dv_blk * 32 + lane;
    const int dk0 = wid * ROWS_WARP;
    const int k_dim = nk * D;
    const int c_dim = 2 * k_dim + nv * D;
    const float scale = rsqrtf(static_cast<float>(D));
    const float neg_exp_a = -expf(__ldg(&a_log[hv]));
    const float dt_b = __ldg(&dt_bias[hv]);

    float* s_head = state + static_cast<size_t>(hv) * D * D + dv;
    float s_reg[ROWS_WARP];
#pragma unroll
    for (int i = 0; i < ROWS_WARP; ++i) {
        s_reg[i] = s_head[static_cast<size_t>(dk0 + i) * D];
    }

    for (int t0 = 0; t0 < t; t0 += CHUNK) {
        const int len = min(CHUNK, t - t0);
        // Collaboratively preload Q, K, g, b for the entire chunk!
        for (int idx = tid; idx < len * D; idx += 128) {
            int s = idx >> 7;
            int d_idx = idx & 127;
            const float* row = conv_out + static_cast<size_t>(t0 + s) * c_dim;
            q_smem[s][d_idx] = __ldg(&row[hk * D + d_idx]);
            k_smem[s][d_idx] = __ldg(&row[k_dim + hk * D + d_idx]);
        }
        if (tid < len) {
            g_smem[tid] = expf(neg_exp_a * softplusf_safe(__ldg(&a[static_cast<size_t>(t0 + tid) * nv + hv]) + dt_b));
            b_smem[tid] = sigmoidf_safe(__ldg(&b[static_cast<size_t>(t0 + tid) * nv + hv]));
        }
        __syncthreads();

        for (int s = 0; s < len; ++s) {
            const float gt = g_smem[s];
            const float bt = b_smem[s];
            const float* k_ptr = k_smem[s];
            const float* q_ptr = q_smem[s];

            float v_part = 0.0f;
#pragma unroll
            for (int i = 0; i < ROWS_WARP; ++i) {
                float sp = s_reg[i] * gt;
                s_reg[i] = sp;
                v_part = fmaf(k_ptr[dk0 + i], sp, v_part);
            }
            part_smem[wid][lane] = v_part;
            __syncthreads();

            const float v_pred = part_smem[0][lane] + part_smem[1][lane] + part_smem[2][lane] + part_smem[3][lane];
            __syncthreads();
            const float vt = __ldg(&conv_out[static_cast<size_t>(t0 + s) * c_dim + 2 * k_dim + hv * D + dv]);
            const float delta = (vt - v_pred) * bt;

            float o_part = 0.0f;
#pragma unroll
            for (int i = 0; i < ROWS_WARP; ++i) {
                float sn = fmaf(k_ptr[dk0 + i], delta, s_reg[i]);
                s_reg[i] = sn;
                o_part = fmaf(q_ptr[dk0 + i], sn, o_part);
            }
            part_smem[wid][lane] = o_part;
            __syncthreads();

            if (wid == 0) {
                o_raw_out[(static_cast<size_t>(t0 + s) * nv + hv) * D + dv] =
                    (part_smem[0][lane] + part_smem[1][lane] + part_smem[2][lane] + part_smem[3][lane]) * scale;
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < ROWS_WARP; ++i) {
        s_head[static_cast<size_t>(dk0 + i) * D] = s_reg[i];
    }
}

__global__ void gdn_norm_gate_batch_kernel(
    const float* __restrict__ o_raw,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    int nv,
    float eps
) {
    constexpr int D = 128;
    __shared__ float rbuf[32];
    const int hv = blockIdx.x;
    const int step = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t off = (static_cast<size_t>(step) * nv + hv) * D;

    float ov = __ldg(&o_raw[off + tid]);
    float sq = block_reduce_sum(ov * ov, rbuf, tid, D);
    float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps);
    gated_out[off + tid] = (ov * inv_rms * __ldg(&norm_w[tid])) * sigmoidf_safe(__ldg(&z[off + tid]));
}

}  // namespace

extern "C" {

int qwen4_tc_cublas_create(void** out_handle) {
    cublasHandle_t h = nullptr;
    cublasStatus_t st = cublasCreate_v2(&h);
    if (st != CUBLAS_STATUS_SUCCESS) return check_cublas_tc(st);
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    *out_handle = static_cast<void*>(h);
    return 0;
}

int qwen4_tc_cublas_destroy(void* handle) {
    if (!handle) return 0;
    return check_cublas_tc(cublasDestroy_v2(static_cast<cublasHandle_t>(handle)));
}

int qwen4_tc_f32_to_f16(const float* x, __half* out, size_t n, cudaStream_t stream) {
    if (n == 0) return 0;
    size_t n4 = (n + 3u) >> 2;
    f32_to_f16_vec_kernel<<<static_cast<unsigned>((n4 + 255u) >> 8), 256, 0, stream>>>(x, out, n);
    return check_cuda_tc(cudaGetLastError());
}

// Computes row-major Y[m, rows] = alpha * X[m, cols] @ W[rows, cols]^T + beta * Y[m, rows]
// with row-major Y stride `y_stride` (defaults to `rows`).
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
) {
    if (m <= 0 || cols <= 0 || rows <= 0) return 0;
    auto h = static_cast<cublasHandle_t>(cublas_handle);
    cublasStatus_t st = cublasSetStream_v2(h, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return check_cublas_tc(st);
    // A workspace-backed split-K reduction can vary with the number of
    // prompt rows. A cached prefix and its replay need the same reduction.
    st = cublasSetWorkspace_v2(h, nullptr, 0);
    if (st != CUBLAS_STATUS_SUCCESS) return check_cublas_tc(st);
    const int ldc = (y_stride > 0) ? y_stride : rows;
    st = cublasGemmEx(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        rows, m, cols,
        &alpha,
        w_f16, CUDA_R_16F, cols,
        x_f16, CUDA_R_16F, cols,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return check_cublas_tc(st);
}

int qwen4_tc_unpack_matrices(const Qwen4TcMatrix* matrices, size_t count, cudaStream_t stream) {
    for (size_t i = 0; i < count; ++i) {
        const auto& matrix = matrices[i];
        const size_t blocks = matrix.elements / Q6_K_BLOCK_SIZE;
        if (!matrix.q6 || !matrix.half_data || blocks == 0 || blocks > INT_MAX ||
            matrix.elements % Q6_K_BLOCK_SIZE != 0) return cudaErrorInvalidValue;
        // The layout is a flat sequence of independent 256-element blocks.
        dequant_q6k_to_f16_rows_kernel<<<(blocks + 7) / 8, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(matrix.q6), reinterpret_cast<__half*>(matrix.half_data),
            0, static_cast<int>(blocks), 1
        );
    }
    return check_cuda_tc(cudaGetLastError());
}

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
) {
    if (m <= 0 || cols <= 0 || rows <= 0) return 0;
    if ((cols & 255) != 0 || !tc.cublas_handle || !tc.w_f16_scratch) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int n_blocks = cols >> 8;
    const int ldc = (y_stride > 0) ? y_stride : rows;
    const uintptr_t key = reinterpret_cast<uintptr_t>(w_q6k);
    size_t lo = 0, hi = tc.matrix_count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (tc.matrices[mid].q6 < key) lo = mid + 1;
        else hi = mid;
    }
    const __half* resident = nullptr;
    if (lo < tc.matrix_count && tc.matrices[lo].q6 == key) {
        if (tc.matrices[lo].elements != static_cast<size_t>(cols) * rows)
            return cudaErrorInvalidValue;
        resident = reinterpret_cast<const __half*>(tc.matrices[lo].half_data);
    }
    // Keep the same cuBLAS tile boundaries and reduction for both layouts.
    int max_chunk = static_cast<int>(tc.w_f16_elems / static_cast<size_t>(cols));
    if (max_chunk > 16) max_chunk &= ~15;
    if (max_chunk < 1) return static_cast<int>(cudaErrorInvalidValue);

    for (int r0 = 0; r0 < rows; r0 += max_chunk) {
        const int chunk = (rows - r0 < max_chunk) ? (rows - r0) : max_chunk;
        const __half* tile = tc.w_f16_scratch;
        if (resident) {
            tile = resident + static_cast<size_t>(r0) * cols;
        } else {
            const int grid = (chunk * n_blocks + 7) >> 3;
            dequant_q6k_to_f16_rows_kernel<<<grid, 256, 0, stream>>>(
                w_q6k, tc.w_f16_scratch, r0, chunk, n_blocks
            );
        }
        int rc = qwen4_tc_f16_gemm(
            tc.cublas_handle, x_f16, tile,
            y_f32 + r0, m, cols, chunk, alpha, beta, ldc, stream
        );
        if (rc) return rc;
    }
    return check_cuda_tc(cudaGetLastError());
}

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
) {
    if (m <= 0 || cols <= 0 || rows <= 0) return 0;
    const size_t x_elems = static_cast<size_t>(m) * cols;
    if (x_elems > tc.x_f16_elems) return static_cast<int>(cudaErrorInvalidValue);
    int rc = qwen4_tc_f32_to_f16(x_f32, tc.x_f16_scratch, x_elems, stream);
    if (rc) return rc;
    return qwen4_tc_q6k_gemm_from_f16x(tc, w_q6k, tc.x_f16_scratch, y_f32, m, cols, rows, alpha, beta, y_stride, stream);
}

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
    int m, int hc, int d, int hc_lr, float eps,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    const int hc_dim = hc * d;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int do_combine = (prev_block_out != nullptr && prev_inject != nullptr) ? 1 : 0;

    hc_combine_norm_batch_kernel<<<dim3(hc, m), 512, 32 * sizeof(float), stream>>>(
        res_hc, prev_block_out, prev_inject, prev_steer_delta,
        static_cast<const Qwen4StepParams*>(step_params),
        hc_norm, scratch_xn, hc, d, eps, do_combine
    );

    const size_t xn_elems = static_cast<size_t>(m) * hc_dim;
    int rc = qwen4_tc_f32_to_f16(scratch_xn, tc.x_f16_scratch, xn_elems, stream);
    if (rc) return rc;

    if (w_inject_f16 && inject_out) {
        rc = qwen4_tc_f16_gemm(
            tc.cublas_handle, tc.x_f16_scratch, w_inject_f16,
            inject_out, m, hc_dim, hc, inv_hc, 0.0f, hc, stream
        );
        if (rc) return rc;
    }
    if (w_down_q6) {
        rc = qwen4_tc_q6k_gemm_from_f16x(
            tc, static_cast<const uint8_t*>(w_down), tc.x_f16_scratch,
            scratch_lo, m, hc_dim, hc_lr, 1.0f, 0.0f, hc_lr, stream
        );
    } else {
        rc = qwen4_linear_f32(scratch_xn, static_cast<const float*>(w_down), scratch_lo, m, hc_dim, hc_lr, stream);
    }
    if (rc) return rc;

    const size_t lo_elems = static_cast<size_t>(m) * hc_lr;
    hc_silu_scale_inplace_kernel<<<static_cast<unsigned>((lo_elems + 255u) >> 8), 256, 0, stream>>>(
        scratch_lo, lo_elems, inv_hc
    );

    if (w_up_q6 && tc.hc_up_tmp) {
        rc = qwen4_tc_q6k_gemm(
            tc, static_cast<const uint8_t*>(w_up), scratch_lo,
            tc.hc_up_tmp, m, hc_lr, hc_dim, 1.0f, 0.0f, hc_dim, stream
        );
        if (rc) return rc;
        const size_t total_d = static_cast<size_t>(m) * d;
        hc_gate_mix_batch_kernel<<<static_cast<unsigned>((total_d + 255u) >> 8), 256, 0, stream>>>(
            tc.hc_up_tmp, scratch_xn, mixed_out, m, hc, d
        );
    } else {
        rc = qwen4_hc_pre_mix_q6k_ws(
            res_hc, hc_norm, w_down, w_down_q6, w_up, w_up_q6, nullptr,
            mixed_out, nullptr, scratch_xn, scratch_lo, m, hc, d, hc_lr, eps, stream
        );
        if (rc) return rc;
    }
    return check_cuda_tc(cudaGetLastError());
}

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
    int m, int hidden, int num_experts, int top_k,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    const size_t x_elems = static_cast<size_t>(m) * hidden;
    int rc = qwen4_tc_f32_to_f16(x, tc.x_f16_scratch, x_elems, stream);
    if (rc) return rc;
    rc = qwen4_tc_f16_gemm(
        tc.cublas_handle, tc.x_f16_scratch, gate_w_f16,
        logits_buf, m, hidden, num_experts, 1.0f, 0.0f, num_experts, stream
    );
    if (rc) return rc;
    router_masked_top8_batch_kernel<<<m, 256, 0, stream>>>(
        logits_buf, all_task_masks, all_router_bias,
        static_cast<const Qwen4StepParams*>(step_params),
        layer_idx, num_layers, out_ids, out_weights, num_experts, top_k
    );
    return check_cuda_tc(cudaGetLastError());
}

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
    int m, int hidden, int inter, int top_k,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    if ((hidden & 127) != 0 || (inter & 127) != 0 || hidden <= 0 || inter <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (sh_gate_w && sh_up_w && sh_down_w && sh_gate_inp) {
        if (!(sh_gate_q6 && sh_up_q6 && sh_down_q6) || (hidden & 255) != 0 || (inter & 255) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    const int num_experts = tc.num_experts;
    if (!tc.moe_pair_y || num_experts < 1 || num_experts > 256 || top_k < 1 || top_k > 8 ||
        m > tc.max_m || tc.active_bound < 1 || tc.active_bound > num_experts) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!tc.moe_cold_counter || tc.max_cold_slots < 0 ||
        (tc.max_cold_slots > 0 && (!tc.moe_cold_ids || !tc.moe_cold_scratch ||
         !tc.moe_cold_stride || !tc.slab_bytes || !tc.staging || !tc.staging_stride || !codebooks_lut))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int groups = min(tc.active_bound, m * top_k);
    const size_t x_elems = static_cast<size_t>(m) * hidden;

    // 1. Convert x -> FP16 once (shared across Grouped MoE + Shared Expert!).
    int rc = qwen4_tc_f32_to_f16(x, tc.x_f16_scratch, x_elems, stream);
    if (rc) return rc;

    // 2. Bucket sort (token, k) pairs by expert_id on GPU (ZERO sync!).
    moe_group_tokens_by_expert_kernel<<<1, 256, 0, stream>>>(
        top_experts, top_weights,
        tc.moe_grp_counts, tc.moe_grp_offsets,
        tc.moe_active_eids, tc.moe_active_offs, tc.moe_active_cnts, tc.moe_n_active,
        tc.moe_sorted_pair, tc.moe_sorted_wt,
        m, top_k, num_experts
    );

    // 3. Build effective FixedQ4/Q5 pointer table (zero-cost when all resident!).
    cudaMemsetAsync(tc.moe_cold_counter, 0, sizeof(int32_t), stream);
    moe_prepare_eff_ptrs_kernel<<<(num_experts + 255) / 256, 256, 0, stream>>>(
        tc.moe_active_eids, tc.moe_n_active, slab_ptrs, tc.moe_eff_ptrs,
        tc.moe_cold_ids, tc.moe_cold_counter,
        tc.moe_cold_scratch, tc.moe_cold_stride, tc.max_cold_slots
    );
    if (tc.moe_cold_scratch && tc.moe_cold_ids && tc.max_cold_slots > 0 && codebooks_lut) {
        rc = qwen4_unpack_active_cold_slabs(
            tc.moe_cold_ids, tc.moe_cold_counter, min(tc.max_cold_slots, groups),
            slab_ptrs, tc.slab_bytes, tc.staging, tc.staging_stride, top_k,
            tc.moe_cold_scratch, tc.moe_cold_stride, codebooks_lut, hidden, inter, stream
        );
        if (rc) return rc;
    }

    // 4. Grouped WMMA Tensor Core Gate/Up + SwiGLU -> h_bf16[sorted_pos, inter]
    __nv_bfloat16* h_bf16 = reinterpret_cast<__nv_bfloat16*>(tc.moe_h_f16);
    dim3 g_gu((inter + 15) / 16, groups, 1);
    moe_grouped_gate_up_swiglu_wmma_kernel<<<g_gu, 128, 0, stream>>>(
        tc.x_f16_scratch,
        tc.moe_active_eids, tc.moe_active_offs, tc.moe_active_cnts, tc.moe_n_active,
        tc.moe_sorted_pair, tc.moe_eff_ptrs, h_bf16,
        hidden, inter, top_k
    );

    // 6. Grouped BF16 WMMA Tensor Core Down -> pair_y rows, then fixed-order reduce -> y_out[tok, hidden]
    dim3 g_dn((hidden + 15) / 16, groups, 1);
    moe_grouped_down_wmma_kernel<<<g_dn, 128, 0, stream>>>(
        h_bf16,
        tc.moe_active_eids, tc.moe_active_offs, tc.moe_active_cnts, tc.moe_n_active,
        tc.moe_sorted_pair, tc.moe_sorted_wt, tc.moe_eff_ptrs, tc.moe_pair_y,
        hidden, inter
    );
    moe_pair_reduce_kernel<<<m, 256, 0, stream>>>(
        tc.moe_pair_y, y_out, top_experts, top_weights, tc.moe_eff_ptrs,
        num_experts, hidden, top_k
    );

    // 7. Shared expert using Tensor Core (reuses tc.x_f16_scratch!).
    if (sh_gate_w && sh_up_w && sh_down_w && sh_gate_inp) {
        if (sh_gate_q6 && sh_up_q6 && sh_down_q6) {
            rc = qwen4_tc_q6k_gemm_from_f16x(tc, static_cast<const uint8_t*>(sh_gate_w), tc.x_f16_scratch, sh_gate_buf, m, hidden, inter, 1.0f, 0.0f, inter, stream);
            if (!rc) rc = qwen4_tc_q6k_gemm_from_f16x(tc, static_cast<const uint8_t*>(sh_up_w), tc.x_f16_scratch, sh_up_buf, m, hidden, inter, 1.0f, 0.0f, inter, stream);
            if (rc) return rc;
            router_scale_dot_kernel<<<m, 256, 0, stream>>>(x, sh_gate_inp, sh_scale_buf, hidden);
            const size_t total_i = static_cast<size_t>(m) * inter;
            shared_swiglu_gate_batch_kernel<<<static_cast<unsigned>((total_i + 255u) >> 8), 256, 0, stream>>>(
                sh_gate_buf, sh_up_buf, sh_scale_buf, sh_gate_buf, m, inter
            );
            rc = qwen4_tc_q6k_gemm(tc, static_cast<const uint8_t*>(sh_down_w), sh_gate_buf, y_out, m, inter, hidden, 1.0f, 1.0f, hidden, stream);
            if (rc) return rc;
        }
    }
    (void)codebooks_lut;
    return check_cuda_tc(cudaGetLastError());
}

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
    int m, int hidden, int nk, int nv, int d, float eps,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    const int k_dim = nk * d;
    const int v_dim = nv * d;
    const int c_dim = 2 * k_dim + v_dim;

    // 1. Convert x -> FP16 once, share across qkv, z, a, b Tensor Core projections!
    int rc = qwen4_tc_f32_to_f16(x, tc.x_f16_scratch, static_cast<size_t>(m) * hidden, stream);
    if (rc) return rc;
    auto proj_from_x = [&](const void* w, int is_q6, float* dst, int rows) -> int {
        if (is_q6) return qwen4_tc_q6k_gemm_from_f16x(tc, static_cast<const uint8_t*>(w), tc.x_f16_scratch, dst, m, hidden, rows, 1.0f, 0.0f, rows, stream);
        return qwen4_linear_f32(x, static_cast<const float*>(w), dst, m, hidden, rows, stream);
    };
    rc = proj_from_x(w_qkv, qkv_q6, ws_qkv, c_dim);
    if (!rc) rc = proj_from_x(w_z, z_q6, ws_z, v_dim);
    if (!rc) rc = proj_from_x(w_a, a_q6, ws_a, nv);
    if (!rc) rc = proj_from_x(w_b, b_q6, ws_b, nv);
    if (rc) return rc;

    // 2. Chunk-32 SMEM-prefetched register-resident Delta Rule recurrence + batched norm*gate.
    //    Conv1d runs strictly inside the matching branch so fallback never advances conv_state twice.
    if (d == 128 && tc.gdn_o_raw != nullptr) {
        const int conv_tiles = (m + GDN_CONV_STEPS - 1) / GDN_CONV_STEPS;
        gdn_conv_silu_l2norm_tc_kernel<<<dim3(2 * nk + nv, conv_tiles), d, 0, stream>>>(
            ws_qkv, conv1d_w, conv_state, ws_conv_out, m, c_dim, nk, d, eps
        );
        gdn_chunk32_recurrence_d128_kernel<<<dim3(nv, 4), 128, 0, stream>>>(
            ws_conv_out, ws_a, ws_b, a_log, dt_bias, state, tc.gdn_o_raw, m, nk, nv
        );
        gdn_norm_gate_batch_kernel<<<dim3(nv, m), 128, 0, stream>>>(
            tc.gdn_o_raw, ws_z, norm_w, ws_gated, nv, eps
        );
    } else {
        rc = qwen4_deltanet_step_f32state_ws(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            conv1d_w, a_log, dt_bias, norm_w, state, conv_state, nullptr,
            ws_qkv, ws_conv_out, ws_z, ws_a, ws_b, ws_gated,
            m, hidden, nk, nv, d, eps, stream
        );
        if (rc) return rc;
    }

    // 4. Output projection via Tensor Core.
    if (out_q6) {
        rc = qwen4_tc_q6k_gemm(tc, static_cast<const uint8_t*>(w_out), ws_gated, y_out, m, v_dim, hidden, 1.0f, 0.0f, hidden, stream);
    } else {
        rc = qwen4_linear_f32(ws_gated, static_cast<const float*>(w_out), y_out, m, v_dim, hidden, stream);
    }
    return rc ? rc : check_cuda_tc(cudaGetLastError());
}

int qwen4_batch_sparse_qsa_arch7(
    float* q_all, float* k_all, float* v_all, float* iq_all, float* ctx_all,
    const float* q_norm, const float* k_norm, const float* idx_q_norm, const float* idx_k_norm,
    __half* const* kv_rows, int layer, float* raw_idx_k_tail, __half* pooled_k_cache,
    float* raw_keys, float* scores, int* ids,
    int m, int seq_pos_base, int rope_pos_base,
    int n_heads, int n_kv_heads, int head_dim, int idx_heads, int idx_dim,
    int compress_ratio, int keep, int rotary_dim, float theta, int sec_h, int sec_w,
    float eps, const Qwen4Arch7QsaOpts* arch7, cudaStream_t stream
) {
    if (!scores || !ids || !raw_keys) return static_cast<int>(cudaErrorInvalidValue);
    const int stride = (seq_pos_base + m) / compress_ratio;
    qsa_prepare_heads_batch_kernel<<<dim3(n_heads + n_kv_heads + idx_heads + 1, m), 128, 0, stream>>>(
        q_all, k_all, v_all, iq_all, raw_keys, q_norm, k_norm, idx_q_norm, kv_rows, layer,
        seq_pos_base, rope_pos_base, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim,
        rotary_dim, theta, sec_h, sec_w, eps
    );
    if (arch7 != nullptr && arch7->seka_prefix_tokens > seq_pos_base) {
        Qwen4SekaEditParams sep{};
        sep.layer = layer;
        sep.seq_pos_base = seq_pos_base;
        sep.m_tokens = m;
        sep.prefix_tokens = arch7->seka_prefix_tokens;
        sep.n_kv_heads = n_kv_heads;
        sep.head_dim = head_dim;
        sep.rank_pos = arch7->seka_rank_pos;
        sep.rank_neg = arch7->seka_rank_neg;
        int src = qwen4_seka_edit_kv_rows_f16(
            kv_rows, arch7->seka_u_pos, arch7->seka_u_neg,
            arch7->seka_gain_pos, arch7->seka_gain_neg, sep, stream
        );
        if (src) return src;
    }
    qsa_pool_k_batch_kernel<<<dim3(1, (m + compress_ratio - 1) / compress_ratio), 128, 0, stream>>>(
        raw_keys, idx_k_norm, raw_idx_k_tail, pooled_k_cache,
        m, seq_pos_base, rope_pos_base, idx_dim, compress_ratio, rotary_dim, theta, sec_h, sec_w, eps
    );
    const float* gdn_drift = arch7 ? arch7->gdn_block_drift : nullptr;
    const float deltas_wcap = arch7 ? arch7->deltas_weight_cap : 0.0f;
    const float deltas_invs = arch7 ? arch7->deltas_inv_scale : 1.0f;
    const int pin_blocks = arch7 ? arch7->pin_prefix_blocks : 0;
    const int pasta_end = arch7 ? arch7->pasta_token_end : 0;
    const float pasta_alpha = arch7 ? arch7->pasta_alpha : 0.0f;
    const int mem_slots = (arch7 && arch7->mem_num_slots > 0 && arch7->mem_k_virt_rot && arch7->mem_v_slots)
        ? arch7->mem_num_slots : 0;
    const float* mem_k = mem_slots > 0 ? arch7->mem_k_virt_rot : nullptr;
    const float* mem_v = mem_slots > 0 ? arch7->mem_v_slots : nullptr;
    const float mem_log_scale = (mem_slots > 0 && arch7->mem_attn_scale > 0.0f) ? logf(arch7->mem_attn_scale) : 0.0f;

    const int grid_x = min(64, (stride + 7) / 8);
    qsa_index_scores_tc_kernel<<<dim3(grid_x, m), 256, 0, stream>>>(
        iq_all, pooled_k_cache, scores, seq_pos_base, idx_heads, idx_dim, compress_ratio, keep, stride,
        gdn_drift, deltas_wcap, deltas_invs
    );
    qsa_select_blocks_tc_kernel<<<m, 256, 0, stream>>>(
        scores, ids, seq_pos_base, compress_ratio, keep, stride, pin_blocks
    );
    const dim3 queries((n_heads + 3) / 4, m);
    if (head_dim == 256) {
        qsa_sparse_context_tc_kernel<256><<<queries, 128, 0, stream>>>(
            q_all, kv_rows, layer, ids, ctx_all, seq_pos_base, n_heads, n_kv_heads, head_dim, compress_ratio, keep,
            pin_blocks, pasta_end, pasta_alpha,
            mem_k, mem_v, mem_slots, mem_log_scale);
    } else if (head_dim == 128) {
        qsa_sparse_context_tc_kernel<128><<<queries, 128, 0, stream>>>(
            q_all, kv_rows, layer, ids, ctx_all, seq_pos_base, n_heads, n_kv_heads, head_dim, compress_ratio, keep,
            pin_blocks, pasta_end, pasta_alpha,
            mem_k, mem_v, mem_slots, mem_log_scale);
    } else {
        qsa_sparse_context_tc_kernel<0><<<queries, 128, 0, stream>>>(
            q_all, kv_rows, layer, ids, ctx_all, seq_pos_base, n_heads, n_kv_heads, head_dim, compress_ratio, keep,
            pin_blocks, pasta_end, pasta_alpha,
            mem_k, mem_v, mem_slots, mem_log_scale);
    }
    return check_cuda_tc(cudaGetLastError());
}

int qwen4_batch_sparse_qsa(
    float* q_all, float* k_all, float* v_all, float* iq_all, float* ctx_all,
    const float* q_norm, const float* k_norm, const float* idx_q_norm, const float* idx_k_norm,
    __half* const* kv_rows, int layer, float* raw_idx_k_tail, __half* pooled_k_cache,
    float* raw_keys, float* scores, int* ids,
    int m, int seq_pos_base, int rope_pos_base,
    int n_heads, int n_kv_heads, int head_dim, int idx_heads, int idx_dim,
    int compress_ratio, int keep, int rotary_dim, float theta, int sec_h, int sec_w,
    float eps, cudaStream_t stream
) {
    return qwen4_batch_sparse_qsa_arch7(
        q_all, k_all, v_all, iq_all, ctx_all, q_norm, k_norm, idx_q_norm, idx_k_norm,
        kv_rows, layer, raw_idx_k_tail, pooled_k_cache, raw_keys, scores, ids,
        m, seq_pos_base, rope_pos_base, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim,
        compress_ratio, keep, rotary_dim, theta, sec_h, sec_w, eps, nullptr, stream
    );
}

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
) {
    if (m <= 0) return 0;
    if (idx_dim <= 0 || idx_dim > 256 || head_dim <= 0 || head_dim > 256 ||
        rotary_dim > idx_dim || rotary_dim > head_dim || compress_ratio <= 0 ||
        budget < compress_ratio || n_kv_heads <= 0 || n_heads % n_kv_heads) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int qd = n_heads * head_dim;
    const int kd = n_kv_heads * head_dim;
    const int id = (idx_heads + 1) * idx_dim;
    const int keep = budget / compress_ratio;
    float* q_all = workspace;
    float* k_all = q_all + static_cast<size_t>(m) * 2 * qd;
    float* v_all = k_all + static_cast<size_t>(m) * kd;
    float* iq_all = v_all + static_cast<size_t>(m) * kd;
    float* ctx_all = iq_all + static_cast<size_t>(m) * id;

    int rc = qwen4_tc_f32_to_f16(x, tc.x_f16_scratch, static_cast<size_t>(m) * hidden, stream);
    if (rc) return rc;
    auto proj_x = [&](const void* w, int is_q6, float* dst, int rows) -> int {
        if (is_q6) return qwen4_tc_q6k_gemm_from_f16x(tc, static_cast<const uint8_t*>(w), tc.x_f16_scratch, dst, m, hidden, rows, 1.0f, 0.0f, rows, stream);
        return qwen4_linear_f32(x, static_cast<const float*>(w), dst, m, hidden, rows, stream);
    };
    rc = proj_x(w_q, q_q6, q_all, 2 * qd);
    if (!rc) rc = proj_x(w_k, k_q6, k_all, kd);
    if (!rc) rc = proj_x(w_v, v_q6, v_all, kd);
    if (!rc) rc = qwen4_tc_f16_gemm(tc.cublas_handle, tc.x_f16_scratch, idx_qk_proj_f16, iq_all, m, hidden, id, 1.0f, 0.0f, id, stream);
    if (rc) return rc;

    const int end_pos = seq_pos_base + m;
    if (end_pos / compress_ratio > keep) {
        rc = qwen4_batch_sparse_qsa_arch7(
            q_all, k_all, v_all, iq_all, ctx_all, q_norm, k_norm, idx_q_norm, idx_k_norm,
            kv_rows, layer, raw_idx_k_tail, pooled_k_cache, tc.qsa_ik_raw, tc.qsa_scores, tc.qsa_ids,
            m, seq_pos_base, rope_pos_base, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim,
            compress_ratio, keep, rotary_dim, theta, sec_h, sec_w, eps, arch7, stream
        );
        if (rc) return rc;
    } else {
        qsa_prepare_heads_batch_kernel<<<dim3(n_heads + n_kv_heads + idx_heads + 1, m), 128, 0, stream>>>(
            q_all, k_all, v_all, iq_all, tc.qsa_ik_raw,
            q_norm, k_norm, idx_q_norm, kv_rows, layer,
            seq_pos_base, rope_pos_base,
            n_heads, n_kv_heads, head_dim, idx_heads, idx_dim,
            rotary_dim, theta, sec_h, sec_w, eps
        );
        if (arch7 != nullptr && arch7->seka_prefix_tokens > seq_pos_base) {
            Qwen4SekaEditParams sep{};
            sep.layer = layer;
            sep.seq_pos_base = seq_pos_base;
            sep.m_tokens = m;
            sep.prefix_tokens = arch7->seka_prefix_tokens;
            sep.n_kv_heads = n_kv_heads;
            sep.head_dim = head_dim;
            sep.rank_pos = arch7->seka_rank_pos;
            sep.rank_neg = arch7->seka_rank_neg;
            rc = qwen4_seka_edit_kv_rows_f16(
                kv_rows, arch7->seka_u_pos, arch7->seka_u_neg,
                arch7->seka_gain_pos, arch7->seka_gain_neg, sep, stream
            );
            if (rc) return rc;
        }
        qsa_pool_k_batch_kernel<<<dim3(1, (m + compress_ratio - 1) / compress_ratio), 128, 0, stream>>>(
            tc.qsa_ik_raw, idx_k_norm, raw_idx_k_tail, pooled_k_cache,
            m, seq_pos_base, rope_pos_base,
            idx_dim, compress_ratio, rotary_dim, theta, sec_h, sec_w, eps
        );
        const int pasta_end = arch7 ? arch7->pasta_token_end : 0;
        const float pasta_alpha = arch7 ? arch7->pasta_alpha : 0.0f;
        const float pasta_alpha_log2 = pasta_alpha * 1.4426950408889634f;
        const int mem_slots = (arch7 && arch7->mem_num_slots > 0 && arch7->mem_k_virt_rot && arch7->mem_v_slots)
            ? arch7->mem_num_slots : 0;
        const float* mem_k = mem_slots > 0 ? arch7->mem_k_virt_rot : nullptr;
        const float* mem_v = mem_slots > 0 ? arch7->mem_v_slots : nullptr;
        const float mem_log2_scale = (mem_slots > 0 && arch7->mem_attn_scale > 0.0f) ? log2f(arch7->mem_attn_scale) : 0.0f;
        constexpr int BM = 8;
        constexpr int BC = 16;
        dim3 g_fa(n_heads, (m + BM - 1) / BM);
        qsa_fa2_prefill_causal_f16_kernel<BM, BC, 256><<<g_fa, BM * 32, 0, stream>>>(
            q_all, kv_rows, layer, ctx_all, seq_pos_base, m, n_heads, n_kv_heads, head_dim,
            pasta_end, pasta_alpha_log2,
            mem_k, mem_v, mem_slots, mem_log2_scale
        );
    }

    if (o_q6) {
        rc = qwen4_tc_q6k_gemm(tc, static_cast<const uint8_t*>(w_o), ctx_all, y_out, m, qd, hidden, 1.0f, 0.0f, hidden, stream);
    } else {
        rc = qwen4_linear_f32(ctx_all, static_cast<const float*>(w_o), y_out, m, qd, hidden, stream);
    }
    return rc ? rc : check_cuda_tc(cudaGetLastError());
}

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
) {
    return qwen4_tc_qsa_prefill_fa2_arch7(
        tc, x, seq_pos_base, rope_pos_base, w_q, q_q6, w_k, k_q6, w_v, v_q6, w_o, o_q6,
        q_norm, k_norm, idx_qk_proj_f16, idx_q_norm, idx_k_norm, kv_rows, layer, raw_idx_k_tail,
        pooled_k_cache, y_out, workspace, m, max_seq, hidden, n_heads, n_kv_heads, head_dim,
        idx_heads, idx_dim, compress_ratio, budget, rotary_dim, theta, sec_h, sec_w, eps,
        nullptr, stream
    );
}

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
) {
    if (!q_all || !kv_rows || m <= 0 || nh <= 0 || nk <= 0 || d <= 0 || ratio <= 0 || keep <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (ctx_fa2 != nullptr) {
        const float pasta_alpha_log2 = pasta_alpha * 1.4426950408889634f;
        constexpr int BM = 8;
        constexpr int BC = 16;
        dim3 g_fa(nh, (m + BM - 1) / BM);
        qsa_fa2_prefill_causal_f16_kernel<BM, BC, 256><<<g_fa, BM * 32, 0, stream>>>(
            q_all, kv_rows, layer, ctx_fa2, seq_pos_base, m, nh, nk, d,
            pasta_token_end, pasta_alpha_log2,
            nullptr, nullptr, 0, 0.0f
        );
    }
    if (ctx_sparse != nullptr) {
        if (!scores || !ids) return static_cast<int>(cudaErrorInvalidValue);
        qsa_select_blocks_tc_kernel<<<m, 256, 0, stream>>>(
            scores, ids, seq_pos_base, ratio, keep, stride, pin_blocks
        );
        const dim3 queries((nh + 3) / 4, m);
        if (d == 256) {
            qsa_sparse_context_tc_kernel<256><<<queries, 128, 0, stream>>>(
                q_all, kv_rows, layer, ids, ctx_sparse, seq_pos_base, nh, nk, d, ratio, keep,
                pin_blocks, pasta_token_end, pasta_alpha,
                nullptr, nullptr, 0, 0.0f
            );
        } else if (d == 128) {
            qsa_sparse_context_tc_kernel<128><<<queries, 128, 0, stream>>>(
                q_all, kv_rows, layer, ids, ctx_sparse, seq_pos_base, nh, nk, d, ratio, keep,
                pin_blocks, pasta_token_end, pasta_alpha,
                nullptr, nullptr, 0, 0.0f
            );
        } else {
            qsa_sparse_context_tc_kernel<0><<<queries, 128, 0, stream>>>(
                q_all, kv_rows, layer, ids, ctx_sparse, seq_pos_base, nh, nk, d, ratio, keep,
                pin_blocks, pasta_token_end, pasta_alpha,
                nullptr, nullptr, 0, 0.0f
            );
        }
    }
    return check_cuda_tc(cudaGetLastError());
}

}  // extern "C"
