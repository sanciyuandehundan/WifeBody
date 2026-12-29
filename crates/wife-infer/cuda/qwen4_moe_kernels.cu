#include "qwen4_moe_kernels.cuh"
#include "qwen4_common.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

using namespace qwen4;

namespace {

inline int check_cuda(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// Compute grid-stride cap from the active device's physical SM count
// (16 CTAs/SM fills latency slots on any GPU: e.g. 66 SMs -> 1056 CTAs).
inline int dp4a_grid_cap_for_current_device() {
    static thread_local int cached_dev = -1;
    static thread_local int cached_cap = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 1056;
    }
    if (dev == cached_dev && cached_cap > 0) {
        return cached_cap;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        cached_dev = dev;
        cached_cap = sms * 16;
        return cached_cap;
    }
    return 1056;
}

struct __align__(4) ExpertSlabHeaderDev {
    uint32_t gate_up_scales_off;
    uint32_t gate_up_tile_offs_off;
    uint32_t gate_up_huff_off;
    uint32_t gate_up_sign_off;
    uint32_t down_scales_off;
    uint32_t down_tile_offs_off;
    uint32_t down_huff_off;
    uint32_t down_sign_off;
    uint32_t gate_up_words;
    uint32_t down_words;
    uint16_t codebook_id;
    uint16_t codec;
    uint32_t reserved[5];
};

static_assert(sizeof(ExpertSlabHeaderDev) == 64, "ExpertSlabHeaderDev must be 64B");
static_assert(sizeof(Qwen4FixedExpertHeader) == 64, "Qwen4FixedExpertHeader must be 64B");
static_assert(offsetof(Qwen4FixedExpertHeader, codec) == offsetof(ExpertSlabHeaderDev, codec),
              "codec field offset MUST match between ExpertSlabHeaderDev and Qwen4FixedExpertHeader");

// ===========================================================================
// Fast Multi-SM Router Logits (float4 128-bit + shared x broadcast)
// ===========================================================================
__global__ void router_logits_f32_kernel(
    const float* __restrict__ hidden_states,
    const float* __restrict__ gate_weight,
    float* __restrict__ out_logits,
    int hidden,
    int num_experts
) {
    extern __shared__ float x_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps_per_blk = blockDim.x >> 5;

    const float* x = hidden_states + static_cast<size_t>(ti) * hidden;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xs4 = reinterpret_cast<float4*>(x_smem);
        const int n4 = hidden >> 2;
        for (int i = tid; i < n4; i += blockDim.x) xs4[i] = __ldg(&x4[i]);
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) x_smem[i] = __ldg(&x[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * warps_per_blk + wid;
    if (e >= num_experts) return;

    const float* wr = gate_weight + static_cast<size_t>(e) * hidden;
    float acc = 0.0f;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_smem);
        const int n4 = hidden >> 2;
        for (int i = lane; i < n4; i += 32) {
            float4 wv = __ldg(&wr4[i]);
            float4 xv = x4[i];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (int i = lane; i < hidden; i += 32) {
            acc = fmaf(__ldg(&wr[i]), x_smem[i], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_logits[static_cast<size_t>(ti) * num_experts + e] = acc;
    }
}

__global__ void router_logits_f16_kernel(
    const float* __restrict__ hidden_states,
    const __half* __restrict__ gate_weight,
    float* __restrict__ out_logits,
    int hidden,
    int num_experts
) {
    extern __shared__ float x_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps_per_blk = blockDim.x >> 5;

    const float* x = hidden_states + static_cast<size_t>(ti) * hidden;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xs4 = reinterpret_cast<float4*>(x_smem);
        const int n4 = hidden >> 2;
        for (int i = tid; i < n4; i += blockDim.x) xs4[i] = __ldg(&x4[i]);
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) x_smem[i] = __ldg(&x[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * warps_per_blk + wid;
    if (e >= num_experts) return;

    const __half* wr = gate_weight + static_cast<size_t>(e) * hidden;
    float acc = 0.0f;
    if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
        const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_smem);
        const int n8 = hidden >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 raw = __ldg(&wr8[i]);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float4 x0 = x4[i * 2];
            float4 x1 = x4[i * 2 + 1];
            float2 w0 = __half22float2(h2[0]);
            float2 w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]);
            float2 w3 = __half22float2(h2[3]);
            acc = fmaf(w0.x, x0.x, acc);
            acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x0.z, acc);
            acc = fmaf(w1.y, x0.w, acc);
            acc = fmaf(w2.x, x1.x, acc);
            acc = fmaf(w2.y, x1.y, acc);
            acc = fmaf(w3.x, x1.z, acc);
            acc = fmaf(w3.y, x1.w, acc);
        }
    } else if ((hidden & 1) == 0 && (reinterpret_cast<uintptr_t>(wr) & 3u) == 0u) {
        const __half2* wr2 = reinterpret_cast<const __half2*>(wr);
        const float2* x2 = reinterpret_cast<const float2*>(x_smem);
        const int n2 = hidden >> 1;
        for (int i = lane; i < n2; i += 32) {
            float2 wv = __half22float2(__ldg(&wr2[i]));
            float2 xv = x2[i];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
        }
    } else {
        for (int i = lane; i < hidden; i += 32) {
            acc = fmaf(__half2float(__ldg(&wr[i])), x_smem[i], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_logits[static_cast<size_t>(ti) * num_experts + e] = acc;
    }
}

// ---------- Fallback single-block router (when caller has no ws) ----------
__global__ void router_masked_top8_kernel(
    const float* __restrict__ hidden_states,
    const float* __restrict__ gate_weight,
    const uint64_t* __restrict__ mask_u64x4,
    const int16_t* __restrict__ global_to_slot,
    int32_t* __restrict__ out_expert_ids,
    int16_t* __restrict__ out_pool_slots,
    float* __restrict__ out_weights,
    int hidden,
    int num_experts,
    int top_k
) {
    extern __shared__ float smem[];
    int ti = blockIdx.x;
    int tid = threadIdx.x;
    const float* x = hidden_states + static_cast<size_t>(ti) * hidden;
    float* probs = smem;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        int word = e >> 6;
        int bit = e & 63;
        bool active = (word < 4) && (((mask_u64x4[word] >> bit) & 1ULL) != 0ULL);
        if (!active) {
            probs[e] = -FLT_MAX;
        } else {
            const float* wr = gate_weight + static_cast<size_t>(e) * hidden;
            float acc = 0.0f;
            if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
                const float4* wr4 = reinterpret_cast<const float4*>(wr);
                const float4* x4 = reinterpret_cast<const float4*>(x);
                for (int k = 0; k < (hidden >> 2); ++k) {
                    float4 wv = __ldg(&wr4[k]);
                    float4 xv = __ldg(&x4[k]);
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                    acc = fmaf(wv.z, xv.z, acc);
                    acc = fmaf(wv.w, xv.w, acc);
                }
            } else {
                for (int k = 0; k < hidden; ++k) acc = fmaf(x[k], wr[k], acc);
            }
            probs[e] = acc;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float max_l = -FLT_MAX;
        for (int e = 0; e < num_experts; ++e) {
            if (probs[e] > max_l) max_l = probs[e];
        }
        float sum_e = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            if (probs[e] > -FLT_MAX * 0.5f) {
                float ex = expf(probs[e] - max_l);
                probs[e] = ex;
                sum_e += ex;
            } else {
                probs[e] = -1.0f;
            }
        }
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            if (probs[e] >= 0.0f) probs[e] *= inv_s;
        }

        int32_t* o_ids = out_expert_ids + static_cast<size_t>(ti) * top_k;
        int16_t* o_slots = out_pool_slots + static_cast<size_t>(ti) * top_k;
        float* o_w = out_weights + static_cast<size_t>(ti) * top_k;

        float picked_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best = -1.0f;
            int best_e = -1;
            for (int e = 0; e < num_experts; ++e) {
                if (probs[e] > best) {
                    best = probs[e];
                    best_e = e;
                }
            }
            if (best_e >= 0) {
                o_ids[k] = best_e;
                o_slots[k] = global_to_slot ? global_to_slot[best_e] : static_cast<int16_t>(best_e);
                o_w[k] = best;
                picked_sum += best;
                probs[best_e] = -1.0f;
            } else {
                o_ids[k] = 0;
                o_slots[k] = -1;
                o_w[k] = 0.0f;
            }
        }
        float inv_p = (picked_sum > 0.0f) ? (1.0f / picked_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) o_w[k] *= inv_p;
    }
}

// ===========================================================================
// High-Bandwidth __dp4a Q6_K GEMV / Tiled GEMM (BlockQ8_1, 8 lanes/row!)
// Replaces scalar 1-byte FP32 q6k_block_dot_warp (~46-372 GB/s -> 520-580+ GB/s!)
// ===========================================================================
template <int ROWS_PER_CTA, bool USE_GLOBAL_Q8>
__global__ __launch_bounds__(ROWS_PER_CTA * 8, (ROWS_PER_CTA <= 16) ? 8 : 4)
void q6k_gemv_q8_1_dp4a_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x_f32,
    const BlockQ8_1* __restrict__ x_q8_global,
    float* __restrict__ y,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    const float* __restrict__ scale_vec,
    int add_inplace
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3; // 0..ROWS_PER_CTA-1
    const int ti = blockIdx.y;
    const int n_blocks = cols >> 8; // cols / 256
    const int nb_q8 = n_blocks << 3; // cols / 32
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;

    if constexpr (USE_GLOBAL_Q8) {
        const int* src_i = reinterpret_cast<const int*>(x_q8_global + static_cast<size_t>(ti) * nb_q8);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x_f32 + static_cast<size_t>(ti) * cols, s_x_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const float row_scale = scale_vec ? scale_vec[ti] : scale;
    const int stride = gridDim.x * ROWS_PER_CTA;
    for (int r = blockIdx.x * ROWS_PER_CTA + sub_id; r < rows; r += stride) {
        const uint8_t* w_row = w_q6k + static_cast<size_t>(r) * row_bytes;
        float v = q6k_row_dot_q8_1_subwarp8(w_row, s_x_q8, n_blocks, lane8);
        if (lane8 == 0) {
            v *= row_scale;
            if (apply_silu) v = siluf(v);
            float* dst = &y[static_cast<size_t>(ti) * rows + r];
            if (add_inplace) *dst += v;
            else *dst = v;
        }
    }
}

// Fast multi-row Q6_K GEMV for large cols (>= 4096, e.g. hc_down [256, 8192]):
// 1 full warp (32 lanes) handles 1 row -> 4 concurrent Q6_K blocks in flight per warp!
template <bool USE_GLOBAL_Q8>
__global__ void q6k_gemv_q8_1_warp32_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x_f32,
    const BlockQ8_1* __restrict__ x_q8_global,
    float* __restrict__ y,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    const float* __restrict__ scale_vec,
    int add_inplace
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int lane8 = lane & 7;
    const int grp4 = lane >> 3; // 0..3
    const int ti = blockIdx.y;
    const int n_blocks = cols >> 8;
    const int nb_q8 = n_blocks << 3;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;

    if constexpr (USE_GLOBAL_Q8) {
        const int* src_i = reinterpret_cast<const int*>(x_q8_global + static_cast<size_t>(ti) * nb_q8);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x_f32 + static_cast<size_t>(ti) * cols, s_x_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const int r = blockIdx.x * warps + wid;
    if (r >= rows) return;
    const uint8_t* w_row = w_q6k + static_cast<size_t>(r) * row_bytes;
    float acc[1] = {0.0f};
    // Zero warp divergence: all 32 lanes stay in lockstep using uniform branchless load_u32_a2!
    for (int b = grp4; b < n_blocks; b += 4) {
        q6k_block_dot_q8_1_subwarp8_a<1, 0>(
            w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
            s_x_q8 + (b << 3), 0, lane8, acc
        );
    }
    float v = warp_reduce_sum(acc[0]);
    if (lane == 0) {
        v *= (scale_vec ? scale_vec[ti] : scale);
        if (apply_silu) v = siluf(v);
        float* dst = &y[static_cast<size_t>(ti) * rows + r];
        if (add_inplace) *dst += v;
        else *dst = v;
    }
}

// True M=2 dual-row Q6_K __dp4a kernel: loads each Q6_K weight block ONCE from HBM
// and accumulates acc[0] (row 0) & acc[1] (row 1) simultaneously in registers!
template <int ROWS_PER_CTA, bool USE_GLOBAL_Q8>
__global__ __launch_bounds__(ROWS_PER_CTA * 8, (ROWS_PER_CTA <= 16) ? 8 : 4)
void q6k_gemv_q8_1_dp4a_m2_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x_f32,
    const BlockQ8_1* __restrict__ x_q8_global,
    float* __restrict__ y,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    const float* __restrict__ scale_vec,
    int add_inplace
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int n_blocks = cols >> 8;
    const int nb_q8 = n_blocks << 3;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;

    if constexpr (USE_GLOBAL_Q8) {
        const int* src_i = reinterpret_cast<const int*>(x_q8_global);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = 2 * nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x_f32, s_x_q8, nb_q8, tid, blockDim.x);
        quantize_q8_1_cta(x_f32 + cols, s_x_q8 + nb_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const float sc0 = scale_vec ? scale_vec[0] : scale;
    const float sc1 = scale_vec ? scale_vec[1] : scale;
    const int stride = gridDim.x * ROWS_PER_CTA;
    for (int r = blockIdx.x * ROWS_PER_CTA + sub_id; r < rows; r += stride) {
        const uint8_t* w_row = w_q6k + static_cast<size_t>(r) * row_bytes;
        float acc[2] = {0.0f, 0.0f};
        if ((n_blocks & 1) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
            for (int b = 0; b < n_blocks; b += 2) {
                q6k_block_dot_q8_1_subwarp8_a<2, 1>(
                    w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                    s_x_q8 + (b << 3), nb_q8, lane8, acc
                );
                q6k_block_dot_q8_1_subwarp8_a<2, 2>(
                    w_row + static_cast<size_t>(b + 1) * Q6_K_BLOCK_BYTES,
                    s_x_q8 + ((b + 1) << 3), nb_q8, lane8, acc
                );
            }
        } else {
            for (int b = 0; b < n_blocks; ++b) {
                q6k_block_dot_q8_1_subwarp8<2>(
                    w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                    s_x_q8 + (b << 3), nb_q8, lane8, acc
                );
            }
        }
        float v0 = subwarp8_reduce_sum(acc[0]);
        float v1 = subwarp8_reduce_sum(acc[1]);
        if (lane8 == 0) {
            v0 *= sc0; v1 *= sc1;
            if (apply_silu) { v0 = siluf(v0); v1 = siluf(v1); }
            if (add_inplace) {
                y[r] += v0;
                y[rows + r] += v1;
            } else {
                y[r] = v0;
                y[rows + r] = v1;
            }
        }
    }
}

template <bool USE_GLOBAL_Q8>
__global__ void q6k_gemv_q8_1_warp32_m2_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x_f32,
    const BlockQ8_1* __restrict__ x_q8_global,
    float* __restrict__ y,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    const float* __restrict__ scale_vec,
    int add_inplace
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int lane8 = lane & 7;
    const int grp4 = lane >> 3;
    const int n_blocks = cols >> 8;
    const int nb_q8 = n_blocks << 3;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;

    if constexpr (USE_GLOBAL_Q8) {
        const int* src_i = reinterpret_cast<const int*>(x_q8_global);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = 2 * nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x_f32, s_x_q8, nb_q8, tid, blockDim.x);
        quantize_q8_1_cta(x_f32 + cols, s_x_q8 + nb_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const int r = blockIdx.x * warps + wid;
    if (r >= rows) return;
    const uint8_t* w_row = w_q6k + static_cast<size_t>(r) * row_bytes;
    float acc[2] = {0.0f, 0.0f};
    for (int b = grp4; b < n_blocks; b += 4) {
        q6k_block_dot_q8_1_subwarp8_a<2, 0>(
            w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
            s_x_q8 + (b << 3), nb_q8, lane8, acc
        );
    }
    float v0 = warp_reduce_sum(acc[0]);
    float v1 = warp_reduce_sum(acc[1]);
    if (lane == 0) {
        v0 *= (scale_vec ? scale_vec[0] : scale);
        v1 *= (scale_vec ? scale_vec[1] : scale);
        if (apply_silu) { v0 = siluf(v0); v1 = siluf(v1); }
        if (add_inplace) {
            y[r] += v0;
            y[rows + r] += v1;
        } else {
            y[r] = v0;
            y[rows + r] = v1;
        }
    }
}

// Fast small-batch tiled Q6_K GEMM (M_TILE = 2, 3, 4) sharing weights across tokens with __dp4a!
template <int M_TILE, int K_CHUNK_BLOCKS>
__global__ void q6k_gemm_q8_1_dp4a_tiled_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x,
    float* __restrict__ y,
    int t,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    const float* __restrict__ scale_vec,
    int add_inplace
) {
    constexpr int K_CHUNK_Q8 = K_CHUNK_BLOCKS * 8;
    __shared__ BlockQ8_1 s_x[M_TILE * K_CHUNK_Q8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int rows_per_cta = blockDim.x >> 3;
    const int r = blockIdx.x * rows_per_cta + sub_id;
    const int t0 = blockIdx.y * M_TILE;
    const int n_blocks = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    const uint8_t* w_row = (r < rows) ? (w_q6k + static_cast<size_t>(r) * row_bytes) : nullptr;
    const int n_warps = blockDim.x >> 5;

    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < n_blocks; k0 += K_CHUNK_BLOCKS) {
        const int kb = (n_blocks - k0 < K_CHUNK_BLOCKS) ? (n_blocks - k0) : K_CHUNK_BLOCKS;
        const int kb_q8 = kb << 3;
        const int total_q8 = M_TILE * kb_q8;
        for (int idx = wid; idx < total_q8; idx += n_warps) {
            int m = idx / kb_q8;
            int qb = idx - m * kb_q8;
            int ti = t0 + m;
            if (ti < t) {
                quantize_q8_1_one_warp(
                    x + static_cast<size_t>(ti) * cols + ((k0 << 3) + qb) * 32,
                    &s_x[m * K_CHUNK_Q8 + qb],
                    lane
                );
            }
        }
        __syncthreads();

        if (w_row != nullptr) {
            const uint8_t* wb = w_row + static_cast<size_t>(k0) * Q6_K_BLOCK_BYTES;
            for (int b = 0; b < kb; ++b) {
                q6k_block_dot_q8_1_subwarp8<M_TILE>(
                    wb + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                    s_x + (b << 3),
                    K_CHUNK_Q8,
                    lane8,
                    acc
                );
            }
        }
        __syncthreads();
    }

    if (r < rows) {
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            float v = subwarp8_reduce_sum(acc[m]);
            int ti = t0 + m;
            if (lane8 == 0 && ti < t) {
                v *= (scale_vec ? scale_vec[ti] : scale);
                if (apply_silu) v = siluf(v);
                float* dst = &y[static_cast<size_t>(ti) * rows + r];
                if (add_inplace) *dst += v;
                else *dst = v;
            }
        }
    }
}

__global__ void quantize_q8_1_kernel(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ out_q8,
    int nb
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp_id;
    if (blk >= nb) return;
    const int b = blockIdx.y;
    const int gblk = b * nb + blk;
    quantize_q8_1_one_warp(x + static_cast<size_t>(gblk) * 32, &out_q8[gblk], lane);
}

// Exact flat-block Q6_K fallback for synthetic matrices where (rows*cols)%256==0 but cols%256!=0.
__global__ void q6k_gemv_gemm_unaligned_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x,
    float* __restrict__ y,
    int t,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    const float* __restrict__ scale_vec,
    int add_inplace
) {
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int ti = blockIdx.y;
    if (r >= rows || ti >= t) return;
    int lane = threadIdx.x & 31;
    const float* xt = x + static_cast<size_t>(ti) * cols;
    size_t start = static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        size_t elem = start + i;
        acc = fmaf(dequant_q6_k_elem(w_q6k + (elem / 256) * 210, static_cast<int>(elem % 256)), xt[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float v = acc * (scale_vec ? scale_vec[ti] : scale);
        if (apply_silu) v = siluf(v);
        float* dst = &y[static_cast<size_t>(ti) * rows + r];
        if (add_inplace) *dst += v;
        else *dst = v;
    }
}

void launch_q6k_gemv_gemm(
    const uint8_t* w_q6k,
    const float* x,
    float* y,
    int t,
    int rows,
    int cols,
    float scale,
    int apply_silu,
    int add_inplace,
    cudaStream_t stream
) {
    if (t <= 0 || rows <= 0) return;
    if ((cols & 255) != 0) {
        q6k_gemv_gemm_unaligned_kernel<<<dim3((rows + 3) / 4, t), 128, 0, stream>>>(
            w_q6k, x, y, t, rows, cols, scale, apply_silu, nullptr, add_inplace
        );
        return;
    }
    const int nb_q8 = cols >> 5;
    const size_t smem_q8 = static_cast<size_t>(nb_q8) * sizeof(BlockQ8_1);

    if (t == 1 && smem_q8 <= 40 * 1024) {
        if (cols >= 4096 && rows <= 512) {
            // hc_down [256, 8192]: 1 warp/row = 4 concurrent Q6_K blocks in flight!
            int warps = 4;
            int bx = (rows + warps - 1) / warps;
            q6k_gemv_q8_1_warp32_kernel<false><<<dim3(bx, 1), warps * 32, smem_q8, stream>>>(
                w_q6k, x, nullptr, y, rows, cols, scale, apply_silu, nullptr, add_inplace
            );
        } else {
            // 8 lanes/row, 16 rows/CTA (128 threads, <=64 regs, max occupancy!), grid-stride cap scales with SM count.
            constexpr int ROWS_CTA = 16;
            int bx = (rows + ROWS_CTA - 1) / ROWS_CTA;
            int cap = dp4a_grid_cap_for_current_device();
            int grid_x = (bx > cap) ? cap : bx;
            q6k_gemv_q8_1_dp4a_kernel<ROWS_CTA, false><<<dim3(grid_x, 1), ROWS_CTA * 8, smem_q8, stream>>>(
                w_q6k, x, nullptr, y, rows, cols, scale, apply_silu, nullptr, add_inplace
            );
        }
        return;
    }
    if (t == 2 && 2 * smem_q8 <= 40 * 1024) {
        if (cols >= 4096 && rows <= 512) {
            int warps = 4;
            int bx = (rows + warps - 1) / warps;
            q6k_gemv_q8_1_warp32_m2_kernel<false><<<dim3(bx, 1), warps * 32, 2 * smem_q8, stream>>>(
                w_q6k, x, nullptr, y, rows, cols, scale, apply_silu, nullptr, add_inplace
            );
        } else {
            constexpr int ROWS_CTA = 16;
            int bx = (rows + ROWS_CTA - 1) / ROWS_CTA;
            int cap = dp4a_grid_cap_for_current_device();
            int grid_x = (bx > cap) ? cap : bx;
            q6k_gemv_q8_1_dp4a_m2_kernel<ROWS_CTA, false><<<dim3(grid_x, 1), ROWS_CTA * 8, 2 * smem_q8, stream>>>(
                w_q6k, x, nullptr, y, rows, cols, scale, apply_silu, nullptr, add_inplace
            );
        }
        return;
    }
    constexpr int ROWS_CTA = 16; // 128 threads = 16 subwarps/CTA
    int bx = (rows + ROWS_CTA - 1) / ROWS_CTA;
    if (t == 1) {
        q6k_gemm_q8_1_dp4a_tiled_kernel<1, 8><<<dim3(bx, 1), ROWS_CTA * 8, 0, stream>>>(
            w_q6k, x, y, t, rows, cols, scale, apply_silu, nullptr, add_inplace
        );
    } else if (t == 2) {
        q6k_gemm_q8_1_dp4a_tiled_kernel<2, 8><<<dim3(bx, 1), ROWS_CTA * 8, 0, stream>>>(
            w_q6k, x, y, t, rows, cols, scale, apply_silu, nullptr, add_inplace
        );
    } else if (t == 3) {
        q6k_gemm_q8_1_dp4a_tiled_kernel<3, 8><<<dim3(bx, 1), ROWS_CTA * 8, 0, stream>>>(
            w_q6k, x, y, t, rows, cols, scale, apply_silu, nullptr, add_inplace
        );
    } else {
        int by = (t + 3) / 4;
        q6k_gemm_q8_1_dp4a_tiled_kernel<4, 4><<<dim3(bx, by), ROWS_CTA * 8, 0, stream>>>(
            w_q6k, x, y, t, rows, cols, scale, apply_silu, nullptr, add_inplace
        );
    }
}

// ---------- Direct FP32 / Q6_K Shared Expert Helpers ----------
__global__ void fp32_gemv_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int t,
    int rows,
    int cols
) {
    extern __shared__ float x_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int r = blockIdx.x * warps + wid;
    const float* xt = x + static_cast<size_t>(ti) * cols;
    for (int i = tid; i < cols; i += blockDim.x) x_smem[i] = xt[i];
    __syncthreads();
    if (r >= rows) return;
    const float* wr = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) acc = fmaf(__ldg(&wr[i]), x_smem[i], acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(ti) * rows + r] = acc;
}

__global__ void fp32_gemv_scale_add_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ scale_vec,
    float* __restrict__ y,
    int t,
    int rows,
    int cols
) {
    extern __shared__ float x_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int r = blockIdx.x * warps + wid;
    const float* xt = x + static_cast<size_t>(ti) * cols;
    for (int i = tid; i < cols; i += blockDim.x) x_smem[i] = xt[i];
    __syncthreads();
    if (r >= rows) return;
    const float* wr = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) acc = fmaf(__ldg(&wr[i]), x_smem[i], acc);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(ti) * rows + r] += scale_vec[ti] * acc;
}

template <int M_TILE>
__global__ void q6k_gemv_gemm_scale_add_tiled_kernel(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x,
    const float* __restrict__ scale_vec,
    float* __restrict__ y,
    int t,
    int rows,
    int cols
) {
    constexpr int K_CHUNK_BLOCKS = 2; // inter = 512 = 2 Q6_K blocks!
    constexpr int K_CHUNK = K_CHUNK_BLOCKS * Q6_K_BLOCK_SIZE;
    __shared__ float x_smem[M_TILE * K_CHUNK];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int r = blockIdx.x * warps + wid;
    const int t0 = blockIdx.y * M_TILE;
    const int n_blocks = cols / Q6_K_BLOCK_SIZE;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    const uint8_t* w_row = (r < rows) ? (w_q6k + static_cast<size_t>(r) * row_bytes) : nullptr;
    float acc[M_TILE];
#pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < n_blocks; k0 += K_CHUNK_BLOCKS) {
        const int kb = (n_blocks - k0 < K_CHUNK_BLOCKS) ? (n_blocks - k0) : K_CHUNK_BLOCKS;
        const int k_elems = kb * Q6_K_BLOCK_SIZE;
        const int c0 = k0 * Q6_K_BLOCK_SIZE;
        for (int idx = tid; idx < M_TILE * k_elems; idx += blockDim.x) {
            int m = idx / k_elems;
            int col_off = idx - m * k_elems;
            int ti = t0 + m;
            x_smem[m * K_CHUNK + col_off] = (ti < t) ? __ldg(&x[static_cast<size_t>(ti) * cols + c0 + col_off]) : 0.0f;
        }
        __syncthreads();
        if (w_row != nullptr) {
            const uint8_t* wb = w_row + static_cast<size_t>(k0) * Q6_K_BLOCK_BYTES;
            for (int b = 0; b < kb; ++b) {
                q6k_block_dot_warp<M_TILE>(wb + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, x_smem + b * Q6_K_BLOCK_SIZE, K_CHUNK, lane, acc);
            }
        }
        __syncthreads();
    }
    if (r < rows) {
#pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            float v = warp_reduce_sum(acc[m]);
            int ti = t0 + m;
            if (lane == 0 && ti < t) y[static_cast<size_t>(ti) * rows + r] += scale_vec[ti] * v;
        }
    }
}

// Fused Shared Expert gate + up + silu_mul + scalar gate dot (Q6_K __dp4a, single launch!)
// Grid = ((inter + ROWS_CTA - 1) / ROWS_CTA + 1, m) -> 65 CTAs for inter=512 (98% of 66 SMs!)
template <int ROWS_CTA, bool USE_GLOBAL_Q8>
__global__ __launch_bounds__(ROWS_CTA * 8, 8)
void sh_gate_up_swiglu_q6k_dp4a_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    const BlockQ8_1* __restrict__ x_q8,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ h_out,
    void* __restrict__ h_q8_out,
    float* __restrict__ sh_scale,
    int hidden,
    int inter
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int n_blocks = hidden >> 8;
    const int nb_q8 = n_blocks << 3;
    const float* xt = x + static_cast<size_t>(ti) * hidden;

    if (blockIdx.x == 0) {
        __shared__ float rbuf[32];
        float sg = 0.0f;
        for (int i = tid; i < hidden; i += blockDim.x) {
            sg = fmaf(__ldg(&sh_gate_inp[i]), __ldg(&xt[i]), sg);
        }
        float total = block_reduce_sum(sg, rbuf, tid, blockDim.x);
        if (tid == 0) sh_scale[ti] = sigmoidf_safe(total);
        return;
    }

    if constexpr (USE_GLOBAL_Q8) {
        const int* src_i = reinterpret_cast<const int*>(x_q8 + static_cast<size_t>(ti) * nb_q8);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(xt, s_x_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const int blk_idx = blockIdx.x - 1;
    const int r = blk_idx * ROWS_CTA + sub_id;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    if (r < inter) {
        float g = q6k_row_dot_q8_1_subwarp8(w_gate + static_cast<size_t>(r) * row_bytes, s_x_q8, n_blocks, lane8);
        float u = q6k_row_dot_q8_1_subwarp8(w_up + static_cast<size_t>(r) * row_bytes, s_x_q8, n_blocks, lane8);
        if (lane8 == 0) {
            h_out[static_cast<size_t>(ti) * inter + r] = siluf(g) * u;
        }
    }
    (void)h_q8_out;
}

// True M=2 dual-row Shared Expert gate + up + silu_mul + scalar gate dot (Q6_K __dp4a)!
// Loads w_gate and w_up ONCE from HBM and accumulates BOTH tokens in registers!
template <int ROWS_CTA, bool USE_GLOBAL_Q8>
__global__ __launch_bounds__(ROWS_CTA * 8, 8)
void sh_gate_up_swiglu_q6k_dp4a_m2_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    const BlockQ8_1* __restrict__ x_q8,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ h_out,
    float* __restrict__ sh_scale,
    int hidden,
    int inter
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int n_blocks = hidden >> 8;
    const int nb_q8 = n_blocks << 3;

    if (blockIdx.x == 0) {
        __shared__ float rbuf[32];
        float sg0 = 0.0f, sg1 = 0.0f;
        const float* x1 = x + hidden;
        for (int i = tid; i < hidden; i += blockDim.x) {
            float gw = __ldg(&sh_gate_inp[i]);
            sg0 = fmaf(gw, __ldg(&x[i]), sg0);
            sg1 = fmaf(gw, __ldg(&x1[i]), sg1);
        }
        float t0 = block_reduce_sum(sg0, rbuf, tid, blockDim.x);
        float t1 = block_reduce_sum(sg1, rbuf, tid, blockDim.x);
        if (tid == 0) {
            sh_scale[0] = sigmoidf_safe(t0);
            sh_scale[1] = sigmoidf_safe(t1);
        }
        return;
    }

    if constexpr (USE_GLOBAL_Q8) {
        const int* src_i = reinterpret_cast<const int*>(x_q8);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = 2 * nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x, s_x_q8, nb_q8, tid, blockDim.x);
        quantize_q8_1_cta(x + hidden, s_x_q8 + nb_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const int blk_idx = blockIdx.x - 1;
    const int r = blk_idx * ROWS_CTA + sub_id;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    if (r < inter) {
        const uint8_t* wg_row = w_gate + static_cast<size_t>(r) * row_bytes;
        const uint8_t* wu_row = w_up + static_cast<size_t>(r) * row_bytes;
        float gacc[2] = {0.0f, 0.0f};
        float uacc[2] = {0.0f, 0.0f};
        if ((n_blocks & 1) == 0 && (reinterpret_cast<uintptr_t>(wg_row) & 3u) == 0u && (reinterpret_cast<uintptr_t>(wu_row) & 3u) == 0u) {
            for (int b = 0; b < n_blocks; b += 2) {
                q6k_block_dot_q8_1_subwarp8_a<2, 1>(wg_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, s_x_q8 + (b << 3), nb_q8, lane8, gacc);
                q6k_block_dot_q8_1_subwarp8_a<2, 2>(wg_row + static_cast<size_t>(b + 1) * Q6_K_BLOCK_BYTES, s_x_q8 + ((b + 1) << 3), nb_q8, lane8, gacc);
                q6k_block_dot_q8_1_subwarp8_a<2, 1>(wu_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, s_x_q8 + (b << 3), nb_q8, lane8, uacc);
                q6k_block_dot_q8_1_subwarp8_a<2, 2>(wu_row + static_cast<size_t>(b + 1) * Q6_K_BLOCK_BYTES, s_x_q8 + ((b + 1) << 3), nb_q8, lane8, uacc);
            }
        } else {
            for (int b = 0; b < n_blocks; ++b) {
                q6k_block_dot_q8_1_subwarp8<2>(wg_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, s_x_q8 + (b << 3), nb_q8, lane8, gacc);
                q6k_block_dot_q8_1_subwarp8<2>(wu_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, s_x_q8 + (b << 3), nb_q8, lane8, uacc);
            }
        }
        float g0 = subwarp8_reduce_sum(gacc[0]);
        float g1 = subwarp8_reduce_sum(gacc[1]);
        float u0 = subwarp8_reduce_sum(uacc[0]);
        float u1 = subwarp8_reduce_sum(uacc[1]);
        if (lane8 == 0) {
            h_out[r] = siluf(g0) * u0;
            h_out[inter + r] = siluf(g1) * u1;
        }
    }
}

__global__ void sh_swiglu_and_gate_scalar_kernel(
    float* __restrict__ sh_gate,
    const float* __restrict__ sh_up,
    const float* __restrict__ x,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_scale,
    int hidden,
    int inter
) {
    __shared__ float rbuf[32];
    const int ti = blockIdx.x;
    const int tid = threadIdx.x;
    float* g = sh_gate + static_cast<size_t>(ti) * inter;
    const float* u = sh_up + static_cast<size_t>(ti) * inter;
    for (int i = tid; i < inter; i += blockDim.x) {
        g[i] = siluf(g[i]) * u[i];
    }
    const float* xt = x + static_cast<size_t>(ti) * hidden;
    float sg = 0.0f;
    for (int c = tid; c < hidden; c += blockDim.x) {
        sg = fmaf(__ldg(&sh_gate_inp[c]), xt[c], sg);
    }
    float total = block_reduce_sum(sg, rbuf, tid, blockDim.x);
    if (tid == 0) {
        sh_scale[ti] = sigmoidf_safe(total);
    }
}

// ===========================================================================
// MarlinW4 / MarlinW5 helpers
// ===========================================================================
__device__ __forceinline__ float dot_marlin_w4_row(
    const uint8_t* packed,
    const __half* scales,
    const float* x,
    int row,
    int cols
) {
    int n_groups = cols / GROUP_SIZE;
    const uint8_t* prow = packed + static_cast<size_t>(row) * (cols / 2);
    const __half* srow = scales + static_cast<size_t>(row) * n_groups;
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        float sc = __half2float(__ldg(&srow[g]));
        int c0 = g * GROUP_SIZE;
        float gacc = 0.0f;
        for (int i = 0; i < GROUP_SIZE; i += 2) {
            uint8_t byte = __ldg(&prow[(c0 + i) >> 1]);
            int q0 = static_cast<int>(byte & 0x0Fu) - 8;
            int q1 = static_cast<int>(byte >> 4) - 8;
            gacc = fmaf(static_cast<float>(q0), x[c0 + i], gacc);
            gacc = fmaf(static_cast<float>(q1), x[c0 + i + 1], gacc);
        }
        acc = fmaf(gacc, sc, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_marlin_w5_row(
    const uint8_t* packed,
    const __half* scales,
    const float* x,
    int row,
    int cols
) {
    int n_groups = cols / GROUP_SIZE;
    int chunks_per_row = cols / 8;
    const uint8_t* prow = packed + static_cast<size_t>(row) * chunks_per_row * 5;
    const __half* srow = scales + static_cast<size_t>(row) * n_groups;
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        float sc = __half2float(__ldg(&srow[g]));
        int c0 = g * GROUP_SIZE;
        float gacc = 0.0f;
        for (int i = 0; i < GROUP_SIZE; i += 8) {
            const uint8_t* p = prow + ((c0 + i) / 8) * 5;
            uint64_t word =
                static_cast<uint64_t>(__ldg(&p[0])) |
                (static_cast<uint64_t>(__ldg(&p[1])) << 8) |
                (static_cast<uint64_t>(__ldg(&p[2])) << 16) |
                (static_cast<uint64_t>(__ldg(&p[3])) << 24) |
                (static_cast<uint64_t>(__ldg(&p[4])) << 32);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int q = static_cast<int>((word >> (5 * k)) & 0x1Fu) - 16;
                gacc = fmaf(static_cast<float>(q), x[c0 + i + k], gacc);
            }
        }
        acc = fmaf(gacc, sc, acc);
    }
    return acc;
}

// ===========================================================================
// Ultra-Fast 128-bit (uint4) + 64-bit MSB Bitstream Reader
// Works identically & fault-safely on BOTH VRAM and UVA Mapped Pinned RAM!
// (Guaranteed 16B alignment + 16B trailing zero sentinel per slab_layout.)
// ===========================================================================
struct FastU64BitReader {
    const uint4* __restrict__ vec_ptr;
    uint4 cache;
    int cache_idx;    // next u32 word in cache: 0..4 (4 -> load next uint4!)
    uint64_t bitbuf;  // MSB-first valid bits in [63 .. 64-nbits], lower bits 0
    int nbits;

    __device__ __forceinline__ uint32_t next_u32_be() {
        if (cache_idx == 4) {
            cache = __ldg(vec_ptr++);
            cache_idx = 0;
        }
        uint32_t w = (cache_idx == 0) ? cache.x :
                     (cache_idx == 1) ? cache.y :
                     (cache_idx == 2) ? cache.z : cache.w;
        ++cache_idx;
        return __byte_perm(w, 0u, 0x0123u);
    }

    __device__ __forceinline__ FastU64BitReader(const uint8_t* ptr, uint32_t start_bit)
        : bitbuf(0), nbits(0) {
        size_t byte_off = static_cast<size_t>(start_bit >> 3);
        int bit_off = static_cast<int>(start_bit & 7u);
        vec_ptr = reinterpret_cast<const uint4*>(ptr) + (byte_off >> 4);
        cache_idx = static_cast<int>((byte_off >> 2) & 3u);
        int byte_in_word = static_cast<int>(byte_off & 3u);
        cache = __ldg(vec_ptr++);
        uint32_t w = next_u32_be();
        int skip_bits = (byte_in_word << 3) + bit_off;
        bitbuf = static_cast<uint64_t>(w) << (32 + skip_bits);
        nbits = 32 - skip_bits;
        bitbuf |= static_cast<uint64_t>(next_u32_be()) << (32 - nbits);
        nbits += 32;
    }

    __device__ __forceinline__ void ensure_28() {
        if (nbits < 28) {
            bitbuf |= static_cast<uint64_t>(next_u32_be()) << (32 - nbits);
            nbits += 32;
        }
    }

    __device__ __forceinline__ void ensure_4() {
        if (nbits < 4) {
            bitbuf |= static_cast<uint64_t>(next_u32_be()) << (32 - nbits);
            nbits += 32;
        }
    }

    __device__ __forceinline__ uint32_t next_huff_u32_unchecked(const uint32_t* lut_smem) {
        uint32_t peek = static_cast<uint32_t>(bitbuf >> 57);
        uint32_t entry = lut_smem[peek];
        int clen = static_cast<int>(entry >> 4);
        bitbuf <<= clen;
        nbits -= clen;
        return entry & 0x0Fu;
    }

    __device__ __forceinline__ uint8_t next_huff_unchecked(const uint8_t* lut_smem) {
        uint32_t peek = static_cast<uint32_t>(bitbuf >> 57);
        uint8_t entry = lut_smem[peek];
        int clen = entry >> 4;
        bitbuf <<= clen;
        nbits -= clen;
        return entry & 0x0Fu;
    }

    __device__ __forceinline__ uint8_t next_huff(const uint8_t* lut_smem) {
        if (nbits < HUFF_MAX_LEN) {
            bitbuf |= static_cast<uint64_t>(next_u32_be()) << (32 - nbits);
            nbits += 32;
        }
        return next_huff_unchecked(lut_smem);
    }

    __device__ __forceinline__ int next_sign_if_nonzero_unchecked(int mag) {
        int has_mag = (mag != 0);
        int sgn = has_mag ? static_cast<int>(bitbuf >> 63) : 0;
        bitbuf <<= has_mag;
        nbits -= has_mag;
        return (mag ^ -sgn) + sgn;
    }

    __device__ __forceinline__ int next_bit() {
        if (nbits == 0) {
            bitbuf |= static_cast<uint64_t>(next_u32_be()) << 32;
            nbits = 32;
        }
        int b = static_cast<int>(bitbuf >> 63);
        bitbuf <<= 1;
        nbits -= 1;
        return b;
    }
};

__device__ __forceinline__ float dot_huff_q4_row_fast(
    const uint8_t* __restrict__ huff_bytes,
    const uint32_t* __restrict__ row_huff_offs,
    const __half* __restrict__ scales,
    const uint32_t* __restrict__ lut_smem,
    const float* __restrict__ x,
    int row,
    int cols
) {
    const int n_groups = cols / GROUP_SIZE;
    const __half* srow = scales + static_cast<size_t>(row) * n_groups;
    FastU64BitReader br(huff_bytes, __ldg(&row_huff_offs[row]));
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = __half2float(__ldg(&srow[g]));
        const float4* xg4 = reinterpret_cast<const float4*>(x + g * GROUP_SIZE);
        float gacc = 0.0f;
        for (int i = 0; i < (GROUP_SIZE >> 2); ++i) {
            br.ensure_28();
            int q0 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 8;
            int q1 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 8;
            int q2 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 8;
            int q3 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 8;
            float4 xv = xg4[i];
            gacc = fmaf(static_cast<float>(q0), xv.x, gacc);
            gacc = fmaf(static_cast<float>(q1), xv.y, gacc);
            gacc = fmaf(static_cast<float>(q2), xv.z, gacc);
            gacc = fmaf(static_cast<float>(q3), xv.w, gacc);
        }
        acc = fmaf(gacc, sc, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_huff_q5_magsign_row_fast(
    const uint8_t* __restrict__ huff_bytes,
    const uint8_t* __restrict__ sign_bytes,
    const uint32_t* __restrict__ row_huff_offs,
    const uint32_t* __restrict__ row_sign_offs,
    const __half* __restrict__ scales,
    const uint32_t* __restrict__ lut_smem,
    const float* __restrict__ x,
    int row,
    int cols
) {
    const int n_groups = cols / GROUP_SIZE;
    const __half* srow = scales + static_cast<size_t>(row) * n_groups;
    FastU64BitReader hr(huff_bytes, __ldg(&row_huff_offs[row]));
    FastU64BitReader sr(sign_bytes, __ldg(&row_sign_offs[row]));
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = __half2float(__ldg(&srow[g]));
        const float4* xg4 = reinterpret_cast<const float4*>(x + g * GROUP_SIZE);
        float gacc = 0.0f;
        for (int i = 0; i < (GROUP_SIZE >> 2); ++i) {
            hr.ensure_28();
            sr.ensure_4();
            int m0 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
            int q0 = sr.next_sign_if_nonzero_unchecked(m0);
            int m1 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
            int q1 = sr.next_sign_if_nonzero_unchecked(m1);
            int m2 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
            int q2 = sr.next_sign_if_nonzero_unchecked(m2);
            int m3 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
            int q3 = sr.next_sign_if_nonzero_unchecked(m3);
            float4 xv = xg4[i];
            gacc = fmaf(static_cast<float>(q0), xv.x, gacc);
            gacc = fmaf(static_cast<float>(q1), xv.y, gacc);
            gacc = fmaf(static_cast<float>(q2), xv.z, gacc);
            gacc = fmaf(static_cast<float>(q3), xv.w, gacc);
        }
        acc = fmaf(gacc, sc, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_huff_q3_row_fast(
    const uint8_t* __restrict__ huff_bytes,
    const uint32_t* __restrict__ row_huff_offs,
    const __half* __restrict__ scales,
    const uint32_t* __restrict__ lut_smem,
    const float* __restrict__ x,
    int row,
    int cols
) {
    const int n_groups = cols / GROUP_SIZE;
    const __half* srow = scales + static_cast<size_t>(row) * n_groups;
    FastU64BitReader br(huff_bytes, __ldg(&row_huff_offs[row]));
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = __half2float(__ldg(&srow[g]));
        const float4* xg4 = reinterpret_cast<const float4*>(x + g * GROUP_SIZE);
        float gacc = 0.0f;
        for (int i = 0; i < (GROUP_SIZE >> 2); ++i) {
            br.ensure_28();
            int q0 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 4;
            int q1 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 4;
            int q2 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 4;
            int q3 = static_cast<int>(br.next_huff_u32_unchecked(lut_smem)) - 4;
            float4 xv = xg4[i];
            gacc = fmaf(static_cast<float>(q0), xv.x, gacc);
            gacc = fmaf(static_cast<float>(q1), xv.y, gacc);
            gacc = fmaf(static_cast<float>(q2), xv.z, gacc);
            gacc = fmaf(static_cast<float>(q3), xv.w, gacc);
        }
        acc = fmaf(gacc, sc, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_any_codec_row(
    uint16_t codec,
    const uint8_t* data,
    const uint8_t* sign_data,
    const uint32_t* h_offs,
    const uint32_t* s_offs,
    const __half* scales,
    const uint32_t* lut_smem,
    const float* x,
    int row,
    int cols
) {
    if (codec == 20) return dot_marlin_w4_row(data, scales, x, row, cols);
    if (codec == 21) return dot_marlin_w5_row(data, scales, x, row, cols);
    if (codec == 30) return dot_huff_q4_row_fast(data, h_offs, scales, lut_smem, x, row, cols);
    if (codec == 32) return dot_huff_q3_row_fast(data, h_offs, scales, lut_smem, x, row, cols);
    return dot_huff_q5_magsign_row_fast(data, sign_data, h_offs, s_offs, scales, lut_smem, x, row, cols);
}

// ===========================================================================
// Scheme-Alpha Unbranching Fixed Layouts: FixedQ4 (40), BitplaneQ5 (41), FixedQ3 (42)
// 100% bit-exact GPU unpackers + uint4/uint3 + BlockQ8_1 __dp4a MoE kernels!
// ===========================================================================
__host__ __device__ __forceinline__ size_t align_up_16(size_t v) { return (v + 15u) & ~size_t(15u); }
__host__ __device__ __forceinline__ size_t align_up_256(size_t v) { return (v + 255u) & ~size_t(255u); }

__host__ __device__ __forceinline__ Qwen4FixedExpertHeader make_fixed_header(int codec, int hidden, int inter) {
    Qwen4FixedExpertHeader h{};
    const int gu_rows = 2 * inter;
    const int gu_cols = hidden;
    const int dn_rows = hidden;
    const int dn_cols = inter;
    const size_t blk_lo_bytes = (codec == 42) ? 12u : 16u;
    const size_t gu_sc_bytes = static_cast<size_t>(gu_rows) * (gu_cols / GROUP_SIZE) * 2u;
    const size_t gu_lo_bytes = static_cast<size_t>(gu_rows) * (gu_cols / 32) * blk_lo_bytes;
    const size_t gu_hi_bytes = (codec == 41) ? (static_cast<size_t>(gu_rows) * (gu_cols / 32) * 4u) : 0u;
    const size_t dn_sc_bytes = static_cast<size_t>(dn_rows) * (dn_cols / GROUP_SIZE) * 2u;
    const size_t dn_lo_bytes = static_cast<size_t>(dn_rows) * (dn_cols / 32) * blk_lo_bytes;
    const size_t dn_hi_bytes = (codec == 41) ? (static_cast<size_t>(dn_rows) * (dn_cols / 32) * 4u) : 0u;

    size_t off = 64u;
    h.gu_scales_off = static_cast<uint32_t>(off);
    off = align_up_16(off + gu_sc_bytes);
    h.gu_low4_off = static_cast<uint32_t>(off);
    off = align_up_16(off + gu_lo_bytes);
    if (codec == 41) {
        h.gu_hi1_off = static_cast<uint32_t>(off);
        off = align_up_16(off + gu_hi_bytes);
    } else {
        h.gu_hi1_off = 0u;
    }
    h.dn_scales_off = static_cast<uint32_t>(off);
    off = align_up_16(off + dn_sc_bytes);
    h.dn_low4_off = static_cast<uint32_t>(off);
    off = align_up_16(off + dn_lo_bytes);
    if (codec == 41) {
        h.dn_hi1_off = static_cast<uint32_t>(off);
        off = align_up_16(off + dn_hi_bytes);
    } else {
        h.dn_hi1_off = 0u;
    }
    h.codec = static_cast<uint16_t>(codec);
    h.hidden = static_cast<uint16_t>(hidden);
    h.inter = static_cast<uint16_t>(inter);
    h.total_bytes = static_cast<uint32_t>(align_up_256(off));
    return h;
}

__device__ __forceinline__ uint4 pack_u32_low4_gemma(const uint8_t* u32) {
    uint4 out;
    out.x = (static_cast<uint32_t>(u32[0]  & 0x0Fu) | (static_cast<uint32_t>(u32[16] & 0x0Fu) << 4))
          | ((static_cast<uint32_t>(u32[1] & 0x0Fu) | (static_cast<uint32_t>(u32[17] & 0x0Fu) << 4)) << 8)
          | ((static_cast<uint32_t>(u32[2] & 0x0Fu) | (static_cast<uint32_t>(u32[18] & 0x0Fu) << 4)) << 16)
          | ((static_cast<uint32_t>(u32[3] & 0x0Fu) | (static_cast<uint32_t>(u32[19] & 0x0Fu) << 4)) << 24);
    out.y = (static_cast<uint32_t>(u32[4]  & 0x0Fu) | (static_cast<uint32_t>(u32[20] & 0x0Fu) << 4))
          | ((static_cast<uint32_t>(u32[5] & 0x0Fu) | (static_cast<uint32_t>(u32[21] & 0x0Fu) << 4)) << 8)
          | ((static_cast<uint32_t>(u32[6] & 0x0Fu) | (static_cast<uint32_t>(u32[22] & 0x0Fu) << 4)) << 16)
          | ((static_cast<uint32_t>(u32[7] & 0x0Fu) | (static_cast<uint32_t>(u32[23] & 0x0Fu) << 4)) << 24);
    out.z = (static_cast<uint32_t>(u32[8]  & 0x0Fu) | (static_cast<uint32_t>(u32[24] & 0x0Fu) << 4))
          | ((static_cast<uint32_t>(u32[9] & 0x0Fu) | (static_cast<uint32_t>(u32[25] & 0x0Fu) << 4)) << 8)
          | ((static_cast<uint32_t>(u32[10] & 0x0Fu) | (static_cast<uint32_t>(u32[26] & 0x0Fu) << 4)) << 16)
          | ((static_cast<uint32_t>(u32[11] & 0x0Fu) | (static_cast<uint32_t>(u32[27] & 0x0Fu) << 4)) << 24);
    out.w = (static_cast<uint32_t>(u32[12] & 0x0Fu) | (static_cast<uint32_t>(u32[28] & 0x0Fu) << 4))
          | ((static_cast<uint32_t>(u32[13] & 0x0Fu) | (static_cast<uint32_t>(u32[29] & 0x0Fu) << 4)) << 8)
          | ((static_cast<uint32_t>(u32[14] & 0x0Fu) | (static_cast<uint32_t>(u32[30] & 0x0Fu) << 4)) << 16)
          | ((static_cast<uint32_t>(u32[15] & 0x0Fu) | (static_cast<uint32_t>(u32[31] & 0x0Fu) << 4)) << 24);
    return out;
}

__device__ __forceinline__ void unpack_one_slab_row(
    uint16_t src_codec,
    const uint8_t* huff_data,
    const uint8_t* sign_data,
    const uint32_t* h_offs,
    const uint32_t* s_offs,
    const uint32_t* lut_smem,
    uint4* dst_lo4_row,
    uint32_t* dst_hi1_row,
    int row,
    int cols
) {
    const int nb = cols >> 5;
    uint8_t u[32];
    if (src_codec == 30) {
        FastU64BitReader br(huff_data, __ldg(&h_offs[row]));
        for (int b = 0; b < nb; ++b) {
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                br.ensure_28();
                u[i + 0] = static_cast<uint8_t>(br.next_huff_u32_unchecked(lut_smem));
                u[i + 1] = static_cast<uint8_t>(br.next_huff_u32_unchecked(lut_smem));
                u[i + 2] = static_cast<uint8_t>(br.next_huff_u32_unchecked(lut_smem));
                u[i + 3] = static_cast<uint8_t>(br.next_huff_u32_unchecked(lut_smem));
            }
            dst_lo4_row[b] = pack_u32_low4_gemma(u);
        }
    } else if (src_codec == 31) {
        FastU64BitReader hr(huff_data, __ldg(&h_offs[row]));
        FastU64BitReader sr(sign_data, __ldg(&s_offs[row]));
        for (int b = 0; b < nb; ++b) {
            uint32_t hi = 0u;
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                hr.ensure_28();
                sr.ensure_4();
                int m0 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
                int q0 = sr.next_sign_if_nonzero_unchecked(m0);
                int m1 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
                int q1 = sr.next_sign_if_nonzero_unchecked(m1);
                int m2 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
                int q2 = sr.next_sign_if_nonzero_unchecked(m2);
                int m3 = static_cast<int>(hr.next_huff_u32_unchecked(lut_smem));
                int q3 = sr.next_sign_if_nonzero_unchecked(m3);
                uint32_t v0 = static_cast<uint32_t>(q0 + 16);
                uint32_t v1 = static_cast<uint32_t>(q1 + 16);
                uint32_t v2 = static_cast<uint32_t>(q2 + 16);
                uint32_t v3 = static_cast<uint32_t>(q3 + 16);
                u[i + 0] = static_cast<uint8_t>(v0 & 0x0Fu);
                u[i + 1] = static_cast<uint8_t>(v1 & 0x0Fu);
                u[i + 2] = static_cast<uint8_t>(v2 & 0x0Fu);
                u[i + 3] = static_cast<uint8_t>(v3 & 0x0Fu);
                hi |= ((v0 >> 4) << (i + 0)) | ((v1 >> 4) << (i + 1)) | ((v2 >> 4) << (i + 2)) | ((v3 >> 4) << (i + 3));
            }
            dst_lo4_row[b] = pack_u32_low4_gemma(u);
            dst_hi1_row[b] = hi;
        }
    } else if (src_codec == 32) {
        // HuffQ3 -> FixedQ3 (3x uint32 bitplanes per 32 weights = 12 bytes per block).
        uint32_t* dst_bp = reinterpret_cast<uint32_t*>(dst_lo4_row);
        FastU64BitReader br(huff_data, __ldg(&h_offs[row]));
        for (int b = 0; b < nb; ++b) {
            uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                br.ensure_28();
                uint32_t s0 = br.next_huff_u32_unchecked(lut_smem) & 0x07u;
                uint32_t s1 = br.next_huff_u32_unchecked(lut_smem) & 0x07u;
                uint32_t s2 = br.next_huff_u32_unchecked(lut_smem) & 0x07u;
                uint32_t s3 = br.next_huff_u32_unchecked(lut_smem) & 0x07u;
                p0 |= ((s0 & 1u) << (i + 0)) | ((s1 & 1u) << (i + 1)) | ((s2 & 1u) << (i + 2)) | ((s3 & 1u) << (i + 3));
                p1 |= (((s0 >> 1) & 1u) << (i + 0)) | (((s1 >> 1) & 1u) << (i + 1)) | (((s2 >> 1) & 1u) << (i + 2)) | (((s3 >> 1) & 1u) << (i + 3));
                p2 |= (((s0 >> 2) & 1u) << (i + 0)) | (((s1 >> 2) & 1u) << (i + 1)) | (((s2 >> 2) & 1u) << (i + 2)) | (((s3 >> 2) & 1u) << (i + 3));
            }
            dst_bp[3 * b + 0] = p0;
            dst_bp[3 * b + 1] = p1;
            dst_bp[3 * b + 2] = p2;
        }
    } else if (src_codec == 20) {
        const uint8_t* prow = huff_data + static_cast<size_t>(row) * (cols >> 1);
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = prow + b * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = __ldg(&bp[i]);
                u[2 * i] = byte & 0x0Fu;
                u[2 * i + 1] = byte >> 4;
            }
            dst_lo4_row[b] = pack_u32_low4_gemma(u);
        }
    } else if (src_codec == 21) {
        const uint8_t* prow = huff_data + static_cast<size_t>(row) * (cols / 8) * 5;
        for (int b = 0; b < nb; ++b) {
            uint32_t hi = 0u;
#pragma unroll
            for (int c8 = 0; c8 < 4; ++c8) {
                const uint8_t* p = prow + (b * 4 + c8) * 5;
                uint64_t word = static_cast<uint64_t>(__ldg(&p[0]))
                              | (static_cast<uint64_t>(__ldg(&p[1])) << 8)
                              | (static_cast<uint64_t>(__ldg(&p[2])) << 16)
                              | (static_cast<uint64_t>(__ldg(&p[3])) << 24)
                              | (static_cast<uint64_t>(__ldg(&p[4])) << 32);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t v = static_cast<uint32_t>((word >> (5 * k)) & 0x1Fu);
                    int idx = c8 * 8 + k;
                    u[idx] = static_cast<uint8_t>(v & 0x0Fu);
                    hi |= ((v >> 4) << idx);
                }
            }
            dst_lo4_row[b] = pack_u32_low4_gemma(u);
            dst_hi1_row[b] = hi;
        }
    }
}

__device__ __forceinline__ void unpack_one_slab_cta(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ codebooks_lut,
    uint32_t* lut_smem,
    int hidden,
    int inter
) {
    const auto* hdr = reinterpret_cast<const ExpertSlabHeaderDev*>(src);
    const uint16_t sc = hdr->codec;
    if (sc != 20 && sc != 21 && sc != 30 && sc != 31 && sc != 32) return;
    const int dst_codec = (sc == 32) ? 42 : ((sc == 20 || sc == 30) ? 40 : 41);
    const Qwen4FixedExpertHeader fh = make_fixed_header(dst_codec, hidden, inter);
    const int tid = threadIdx.x;

    if (sc == 30 || sc == 31 || sc == 32) {
        const uint8_t* cb_src = codebooks_lut + static_cast<size_t>(hdr->codebook_id) * HUFF_LUT_SIZE;
        for (int i = tid; i < HUFF_LUT_SIZE; i += blockDim.x) lut_smem[i] = static_cast<uint32_t>(__ldg(&cb_src[i]));
        __syncthreads();
    }

    const int gu_rows = 2 * inter;
    const int dn_rows = hidden;
    const int total_rows = gu_rows + dn_rows;
    const int nb_gu = hidden >> 5;
    const int nb_dn = inter >> 5;
    const size_t blk_bytes = (dst_codec == 42) ? 12u : 16u;

    if (blockIdx.x == 0) {
        if (tid == 0) {
            *reinterpret_cast<Qwen4FixedExpertHeader*>(dst) = fh;
        }
        // Copy gate_up & down FP16 scales with uint4 (16B aligned).
        const size_t gu_sc_u4 = (static_cast<size_t>(gu_rows) * (hidden / GROUP_SIZE) * 2u) >> 4;
        const size_t dn_sc_u4 = (static_cast<size_t>(dn_rows) * (inter / GROUP_SIZE) * 2u) >> 4;
        const uint4* sg = reinterpret_cast<const uint4*>(src + hdr->gate_up_scales_off);
        uint4* dg = reinterpret_cast<uint4*>(dst + fh.gu_scales_off);
        for (size_t i = tid; i < gu_sc_u4; i += blockDim.x) dg[i] = __ldg(&sg[i]);
        const uint4* sd = reinterpret_cast<const uint4*>(src + hdr->down_scales_off);
        uint4* dd = reinterpret_cast<uint4*>(dst + fh.dn_scales_off);
        for (size_t i = tid; i < dn_sc_u4; i += blockDim.x) dd[i] = __ldg(&sd[i]);
    }

    const int r = blockIdx.x * blockDim.x + tid;
    if (r >= total_rows) return;

    if (r < gu_rows) {
        const uint32_t* h_offs = reinterpret_cast<const uint32_t*>(src + hdr->gate_up_tile_offs_off);
        const uint32_t* s_offs = h_offs + gu_rows;
        uint4* lo_row = reinterpret_cast<uint4*>(dst + fh.gu_low4_off + static_cast<size_t>(r) * nb_gu * blk_bytes);
        uint32_t* hi_row = (dst_codec == 41)
            ? (reinterpret_cast<uint32_t*>(dst + fh.gu_hi1_off) + static_cast<size_t>(r) * nb_gu)
            : nullptr;
        unpack_one_slab_row(sc, src + hdr->gate_up_huff_off, src + hdr->gate_up_sign_off,
                            h_offs, s_offs, lut_smem, lo_row, hi_row, r, hidden);
    } else {
        const int dr = r - gu_rows;
        const uint32_t* h_offs = reinterpret_cast<const uint32_t*>(src + hdr->down_tile_offs_off);
        const uint32_t* s_offs = h_offs + dn_rows;
        uint4* lo_row = reinterpret_cast<uint4*>(dst + fh.dn_low4_off + static_cast<size_t>(dr) * nb_dn * blk_bytes);
        uint32_t* hi_row = (dst_codec == 41)
            ? (reinterpret_cast<uint32_t*>(dst + fh.dn_hi1_off) + static_cast<size_t>(dr) * nb_dn)
            : nullptr;
        unpack_one_slab_row(sc, src + hdr->down_huff_off, src + hdr->down_sign_off,
                            h_offs, s_offs, lut_smem, lo_row, hi_row, dr, inter);
    }
}

__global__ void unpack_huff_to_fixed_batch_kernel(
    const uint8_t* const* __restrict__ src_ptrs,
    uint8_t* const* __restrict__ dst_ptrs,
    const uint8_t* __restrict__ codebooks_lut,
    int hidden,
    int inter
) {
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];
    const int idx = blockIdx.y;
    const uint8_t* src = src_ptrs[idx];
    uint8_t* dst = dst_ptrs[idx];
    if (!src || !dst) return;
    unpack_one_slab_cta(src, dst, codebooks_lut, lut_smem, hidden, inter);
}

__global__ void unpack_huff_to_fixed_single_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ codebooks_lut,
    int hidden,
    int inter
) {
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];
    if (!src || !dst) return;
    unpack_one_slab_cta(src, dst, codebooks_lut, lut_smem, hidden, inter);
}

// Runtime cold-miss unpack: ONLY runs on slabs whose effective_ptrs[k] is NOT already FixedQ4(40)/BitplaneQ5(41)/FixedQ3(42)!
// On all-VRAM-hit layers, every CTA exits immediately on line 3 in < 1 us!
__global__ void unpack_cold_staging_to_fixed_kernel(
    const uint8_t** __restrict__ effective_ptrs,
    uint8_t* __restrict__ unpack_scratch,
    size_t unpack_stride,
    const uint8_t* __restrict__ codebooks_lut,
    int hidden,
    int inter
) {
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];
    const int k = blockIdx.y;
    const uint8_t* src = effective_ptrs[k];
    if (!src) return;
    const auto* hdr = reinterpret_cast<const ExpertSlabHeaderDev*>(src);
    const uint16_t sc = hdr->codec;
    if (sc == 40 || sc == 41 || sc == 42) return;
    uint8_t* dst = unpack_scratch + static_cast<size_t>(k) * unpack_stride;
    unpack_one_slab_cta(src, dst, codebooks_lut, lut_smem, hidden, inter);
}

__global__ void unpack_cold_staging_masked_kernel(
    const uint8_t* const* __restrict__ effective_ptrs,
    uint8_t* __restrict__ unpack_scratch,
    size_t unpack_stride,
    const uint8_t* __restrict__ codebooks_lut,
    uint32_t slot_mask,
    int hidden,
    int inter
) {
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];
    const int k = blockIdx.y;
    if (((slot_mask >> k) & 1u) == 0u) return;
    const uint8_t* src = effective_ptrs[k];
    if (!src) return;
    const auto* hdr = reinterpret_cast<const ExpertSlabHeaderDev*>(src);
    const uint16_t sc = hdr->codec;
    if (sc == 40 || sc == 41 || sc == 42) return;
    uint8_t* dst = unpack_scratch + static_cast<size_t>(k) * unpack_stride;
    unpack_one_slab_cta(src, dst, codebooks_lut, lut_smem, hidden, inter);
}

// Read each active compressed expert with coalesced transactions. Decode
// from device-local memory so Huffman bit offsets never cause PCIe gathers.
__global__ void stage_active_cold_kernel(
    const int32_t* ids, const int32_t* count, int first,
    const uint8_t* const* slabs, const uint32_t* sizes,
    uint8_t* staging, size_t stride
) {
    int s = first + blockIdx.y;
    if (s >= *count) return;
    int e = ids[s];
    const uint4* src = reinterpret_cast<const uint4*>(slabs[e]);
    uint4* dst = reinterpret_cast<uint4*>(staging + blockIdx.y * stride);
    size_t n = (static_cast<size_t>(sizes[e]) + 15) / 16;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

__global__ void unpack_active_cold_slabs_kernel(
    const int32_t* count, int first, const uint8_t* staging, size_t stride,
    uint8_t* scratch, size_t cold_stride, const uint8_t* codebooks_lut,
    int hidden, int inter
) {
    int s = first + blockIdx.y;
    if (s >= *count) return;
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];
    unpack_one_slab_cta(staging + blockIdx.y * stride, scratch + s * cold_stride,
        codebooks_lut, lut_smem, hidden, inter);
}

// ===========================================================================
// Ultra-Fast Scheme-Alpha MoE Kernels (100% coalesced uint4 + __dp4a!)
// ===========================================================================
// Grid = (inter / 32, top_k, 1), Block = 256 (32 subwarps of 8 lanes = 32 (gate,up) pairs!)
// Fuses: cold-ptr redirect + gate_up + SwiGLU + quantize BlockQ8_1(h_act) directly!
__global__ void moe_gate_up_swiglu_q8_fixed_kernel(
    const BlockQ8_1* __restrict__ x_q8,
    const uint8_t* const* __restrict__ eff_ptrs,
    const uint8_t* __restrict__ unpack_scratch,
    size_t unpack_stride,
    BlockQ8_1* __restrict__ h_q8_out, // [top_k, inter / 32]
    int hidden,
    int inter,
    int top_k,
    uint32_t slot_mask = 0xFFFFFFFFu
) {
    extern __shared__ BlockQ8_1 s_x[];
    __shared__ float s_act[32];

    const int k = blockIdx.y;
    if (((slot_mask >> k) & 1u) == 0u) return;
    const uint8_t* slab = eff_ptrs[k];
    if (!slab) return;
    if (unpack_scratch) {
        const auto* ch = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
        if (ch->codec != 40 && ch->codec != 41 && ch->codec != 42) {
            slab = unpack_scratch + static_cast<size_t>(k) * unpack_stride;
        }
    }

    const int tid = threadIdx.x;
    const int nb_x = hidden >> 5;
    const int total_ints = nb_x * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
    const int* src_i = reinterpret_cast<const int*>(x_q8);
    int* dst_i = reinterpret_cast<int*>(s_x);
    for (int i = tid; i < total_ints; i += 256) dst_i[i] = __ldg(&src_i[i]);
    __syncthreads();

    const auto* fh = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
    const uint16_t fcodec = fh->codec;
    const bool is_q5 = (fcodec == 41);
    const bool is_q3 = (fcodec == 42);
    const uint4* gu_lo4 = reinterpret_cast<const uint4*>(slab + fh->gu_low4_off);
    const uint32_t* gu_q3 = reinterpret_cast<const uint32_t*>(slab + fh->gu_low4_off);
    const uint32_t* gu_hi1 = is_q5 ? reinterpret_cast<const uint32_t*>(slab + fh->gu_hi1_off) : nullptr;
    const __half* gu_sc = reinterpret_cast<const __half*>(slab + fh->gu_scales_off);
    const int n_groups = hidden >> 7; // hidden / 128

    const int sub_id = tid >> 3;      // 0..31
    const int lane8 = tid & 7;        // 0..7
    const int blk_idx = blockIdx.x;
    const int r_g = blk_idx * 32 + sub_id;
    const int r_u = inter + r_g;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (r_g < inter) {
        const size_t base_g = static_cast<size_t>(r_g) * nb_x;
        const size_t base_u = static_cast<size_t>(r_u) * nb_x;
        const size_t sc_g = static_cast<size_t>(r_g) * n_groups;
        const size_t sc_u = static_cast<size_t>(r_u) * n_groups;
        if (is_q3) {
            for (int b = lane8; b < nb_x; b += 8) {
                const BlockQ8_1 xb = s_x[b];
                const int g = b >> 2;
                float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                const size_t og = (base_g + b) * 3u;
                const size_t ou = (base_u + b) * 3u;
                g_acc += dot_fixed_q3_q8_1(__ldg(&gu_q3[og]), __ldg(&gu_q3[og + 1]), __ldg(&gu_q3[og + 2]), dg, xb);
                u_acc += dot_fixed_q3_q8_1(__ldg(&gu_q3[ou]), __ldg(&gu_q3[ou + 1]), __ldg(&gu_q3[ou + 2]), du, xb);
            }
        } else if (!is_q5) {
            for (int b = lane8; b < nb_x; b += 8) {
                const BlockQ8_1 xb = s_x[b];
                const int g = b >> 2;
                float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                g_acc += dot_fixed_q4_q8_1(__ldg(&gu_lo4[base_g + b]), dg, xb);
                u_acc += dot_fixed_q4_q8_1(__ldg(&gu_lo4[base_u + b]), du, xb);
            }
        } else {
            for (int b = lane8; b < nb_x; b += 8) {
                const BlockQ8_1 xb = s_x[b];
                const int g = b >> 2;
                float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                g_acc += dot_bitplane_q5_q8_1(__ldg(&gu_lo4[base_g + b]), __ldg(&gu_hi1[base_g + b]), dg, xb);
                u_acc += dot_bitplane_q5_q8_1(__ldg(&gu_lo4[base_u + b]), __ldg(&gu_hi1[base_u + b]), du, xb);
            }
        }
        g_acc = subwarp8_reduce_sum(g_acc);
        u_acc = subwarp8_reduce_sum(u_acc);
        if (lane8 == 0) {
            s_act[sub_id] = siluf(g_acc) * u_acc;
        }
    }
    __syncthreads();

    if (tid < 32) {
        BlockQ8_1* dst_q8 = h_q8_out + static_cast<size_t>(k) * (inter >> 5) + blk_idx;
        quantize_q8_1_one_warp(s_act, dst_q8, tid);
    }
}

// Fused down + weighted top_k reduction (ZERO y_tmp, ZERO reduce kernel launch!)
// Grid = (hidden / 16, 1, 1) -> 128 CTAs across 66 SMs for hidden=2048!
// Block = 256 (8 warps -> warp k owns expert k in [0..7]!)
// Each warp loads h_q8[k] into SMEM, computes 16 output rows with 100% coalesced uint4 reads,
// weights by top_weights[k], and warp 0 sums across k=0..7 and writes y_out[r]!
__global__ void moe_down_reduce_fixed_kernel(
    const BlockQ8_1* __restrict__ h_q8, // [top_k, inter / 32]
    const int32_t* __restrict__ top_experts,
    const float* __restrict__ top_weights,
    const uint8_t* const* __restrict__ eff_ptrs,
    const uint8_t* __restrict__ unpack_scratch,
    size_t unpack_stride,
    float* __restrict__ y_out,
    int hidden,
    int inter,
    int top_k,
    int overwrite,
    uint32_t slot_mask = 0xFFFFFFFFu
) {
    // Max inter = 512 => nb_h = 16 => 8 * 16 * 40B = 5.12 KiB SMEM!
    __shared__ BlockQ8_1 s_h[8 * 16];
    __shared__ float s_y[8][16];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..7 (expert index k)
    const int lane = tid & 31;
    const int lane8 = lane & 7;
    const int sub4 = lane >> 3;     // 0..3 (4 rows per wave)
    const int r_base = blockIdx.x * 16;
    const int nb_h = inter >> 5;    // 16 for inter=512
    const int n_groups = inter >> 7;// 4 for inter=512

    // Initialize partial output slot to 0
    if (lane < 16) s_y[wid][lane] = 0.0f;

    if (wid < top_k && wid < 8 && (((slot_mask >> wid) & 1u) != 0u)) {
        const float wt = top_weights[wid];
        const uint8_t* slab = eff_ptrs[wid];
        if (slab && wt != 0.0f) {
            if (unpack_scratch) {
                const auto* ch = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
                if (ch->codec != 40 && ch->codec != 41 && ch->codec != 42) {
                    slab = unpack_scratch + static_cast<size_t>(wid) * unpack_stride;
                }
            }
            BlockQ8_1* my_sh = s_h + wid * nb_h;
            const int* src_i = reinterpret_cast<const int*>(h_q8 + static_cast<size_t>(wid) * nb_h);
            int* dst_i = reinterpret_cast<int*>(my_sh);
            const int total_ints = nb_h * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
            for (int i = lane; i < total_ints; i += 32) dst_i[i] = __ldg(&src_i[i]);
            __syncwarp();

            const auto* fh = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
            const uint16_t fcodec = fh->codec;
            const bool is_q5 = (fcodec == 41);
            const bool is_q3 = (fcodec == 42);
            const uint4* dn_lo4 = reinterpret_cast<const uint4*>(slab + fh->dn_low4_off);
            const uint32_t* dn_q3 = reinterpret_cast<const uint32_t*>(slab + fh->dn_low4_off);
            const uint32_t* dn_hi1 = is_q5 ? reinterpret_cast<const uint32_t*>(slab + fh->dn_hi1_off) : nullptr;
            const __half* dn_sc = reinterpret_cast<const __half*>(slab + fh->dn_scales_off);

#pragma unroll
            for (int wave = 0; wave < 4; ++wave) {
                const int ro = wave * 4 + sub4;
                const int r = r_base + ro;
                float acc = 0.0f;
                if (r < hidden) {
                    const size_t base_r = static_cast<size_t>(r) * nb_h;
                    const size_t sc_r = static_cast<size_t>(r) * n_groups;
                    if (is_q3) {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            const size_t ob = (base_r + b) * 3u;
                            acc += dot_fixed_q3_q8_1(__ldg(&dn_q3[ob]), __ldg(&dn_q3[ob + 1]), __ldg(&dn_q3[ob + 2]), dw, my_sh[b]);
                        }
                    } else if (!is_q5) {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            acc += dot_fixed_q4_q8_1(__ldg(&dn_lo4[base_r + b]), dw, my_sh[b]);
                        }
                    } else {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            acc += dot_bitplane_q5_q8_1(__ldg(&dn_lo4[base_r + b]), __ldg(&dn_hi1[base_r + b]), dw, my_sh[b]);
                        }
                    }
                    acc = subwarp8_reduce_sum(acc);
                    if (lane8 == 0) s_y[wid][ro] = wt * acc;
                }
            }
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int r = r_base + lane;
        if (r < hidden) {
            float sum = s_y[0][lane] + s_y[1][lane] + s_y[2][lane] + s_y[3][lane]
                      + s_y[4][lane] + s_y[5][lane] + s_y[6][lane] + s_y[7][lane];
            if (overwrite) y_out[r] = sum;
            else y_out[r] += sum;
        }
    }
    (void)top_experts;
}

// ===========================================================================
// True Weight-Reuse M=2 Union-Dedup FixedQ4 / BitplaneQ5 MoE Kernels
// ===========================================================================
struct MoeUnionM2Meta {
    int32_t eids[16];
    int16_t slot0[16]; // 0..top_k-1 if row 0 uses this expert, else -1
    int16_t slot1[16]; // 0..top_k-1 if row 1 uses this expert, else -1
    float w0[16];
    float w1[16];
    int32_t n_uniq;
};

__global__ void moe_union_dedup_m2_kernel(
    const int32_t* __restrict__ top_experts,
    const float* __restrict__ top_weights,
    MoeUnionM2Meta* __restrict__ meta,
    int top_k
) {
    if (threadIdx.x != 0) return;
    int n = 0;
    for (int k = 0; k < top_k; ++k) {
        int e = top_experts[k];
        float w = top_weights[k];
        meta->eids[n] = e;
        meta->slot0[n] = static_cast<int16_t>(k);
        meta->slot1[n] = -1;
        meta->w0[n] = w;
        meta->w1[n] = 0.0f;
        ++n;
    }
    for (int k = 0; k < top_k; ++k) {
        int e = top_experts[top_k + k];
        float w = top_weights[top_k + k];
        int found = -1;
        for (int u = 0; u < n; ++u) {
            if (meta->eids[u] == e) { found = u; break; }
        }
        if (found >= 0) {
            meta->slot1[found] = static_cast<int16_t>(k);
            meta->w1[found] = w;
        } else {
            meta->eids[n] = e;
            meta->slot0[n] = -1;
            meta->slot1[n] = static_cast<int16_t>(k);
            meta->w0[n] = 0.0f;
            meta->w1[n] = w;
            ++n;
        }
    }
    meta->n_uniq = n;
}

// Grid = (inter / 32, 2 * top_k, 1), Block = 256
// Overlapping experts load FixedQ4/BitplaneQ5 weights ONCE and dot with BOTH s_x0 and s_x1!
__global__ void moe_gate_up_swiglu_q8_fixed_m2_kernel(
    const BlockQ8_1* __restrict__ x_q8, // [2, hidden/32]
    const MoeUnionM2Meta* __restrict__ meta,
    const uint8_t* const* __restrict__ slab_ptrs,
    BlockQ8_1* __restrict__ h_q8_out,   // [2, top_k, inter/32]
    int hidden,
    int inter,
    int top_k
) {
    extern __shared__ BlockQ8_1 s_x[];
    __shared__ float s_act0[32];
    __shared__ float s_act1[32];

    const int u = blockIdx.y;
    if (u >= meta->n_uniq) return;
    const int s0 = static_cast<int>(meta->slot0[u]);
    const int s1 = static_cast<int>(meta->slot1[u]);
    if (s0 < 0 && s1 < 0) return;
    const int eid = meta->eids[u];
    const uint8_t* slab = slab_ptrs[eid];
    if (!slab) return;

    const auto* fh = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
    if (fh->codec != 40 && fh->codec != 41 && fh->codec != 42) return;

    const int tid = threadIdx.x;
    const int nb_x = hidden >> 5;
    const int row_ints = nb_x * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
    int* dst_i = reinterpret_cast<int*>(s_x);
    if (s0 >= 0) {
        const int* src0 = reinterpret_cast<const int*>(x_q8);
        for (int i = tid; i < row_ints; i += 256) dst_i[i] = __ldg(&src0[i]);
    }
    if (s1 >= 0) {
        const int* src1 = reinterpret_cast<const int*>(x_q8 + nb_x);
        int* dst1 = dst_i + row_ints;
        for (int i = tid; i < row_ints; i += 256) dst1[i] = __ldg(&src1[i]);
    }
    __syncthreads();

    const bool is_q5 = (fh->codec == 41);
    const bool is_q3 = (fh->codec == 42);
    const uint4* gu_lo4 = reinterpret_cast<const uint4*>(slab + fh->gu_low4_off);
    const uint32_t* gu_q3 = reinterpret_cast<const uint32_t*>(slab + fh->gu_low4_off);
    const uint32_t* gu_hi1 = is_q5 ? reinterpret_cast<const uint32_t*>(slab + fh->gu_hi1_off) : nullptr;
    const __half* gu_sc = reinterpret_cast<const __half*>(slab + fh->gu_scales_off);
    const int n_groups = hidden >> 7;
    const int sub_id = tid >> 3;
    const int lane8 = tid & 7;
    const int blk_idx = blockIdx.x;
    const int r_g = blk_idx * 32 + sub_id;
    const int r_u = inter + r_g;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    if (r_g < inter) {
        const size_t base_g = static_cast<size_t>(r_g) * nb_x;
        const size_t base_u = static_cast<size_t>(r_u) * nb_x;
        const size_t sc_g = static_cast<size_t>(r_g) * n_groups;
        const size_t sc_u = static_cast<size_t>(r_u) * n_groups;
        const BlockQ8_1* sx0 = s_x;
        const BlockQ8_1* sx1 = s_x + nb_x;
        if (s0 >= 0 && s1 >= 0) {
            if (is_q3) {
                for (int b = lane8; b < nb_x; b += 8) {
                    const int g = b >> 2;
                    float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                    float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                    const size_t og = (base_g + b) * 3u;
                    const size_t ou = (base_u + b) * 3u;
                    uint32_t g_b0 = __ldg(&gu_q3[og]), g_b1 = __ldg(&gu_q3[og + 1]), g_b2 = __ldg(&gu_q3[og + 2]);
                    uint32_t u_b0 = __ldg(&gu_q3[ou]), u_b1 = __ldg(&gu_q3[ou + 1]), u_b2 = __ldg(&gu_q3[ou + 2]);
                    const BlockQ8_1 x0 = sx0[b];
                    const BlockQ8_1 x1 = sx1[b];
                    g0 += dot_fixed_q3_q8_1(g_b0, g_b1, g_b2, dg, x0);
                    g1 += dot_fixed_q3_q8_1(g_b0, g_b1, g_b2, dg, x1);
                    u0 += dot_fixed_q3_q8_1(u_b0, u_b1, u_b2, du, x0);
                    u1 += dot_fixed_q3_q8_1(u_b0, u_b1, u_b2, du, x1);
                }
            } else if (!is_q5) {
                for (int b = lane8; b < nb_x; b += 8) {
                    const int g = b >> 2;
                    float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                    float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                    uint4 wg = __ldg(&gu_lo4[base_g + b]);
                    uint4 wu = __ldg(&gu_lo4[base_u + b]);
                    const BlockQ8_1 x0 = sx0[b];
                    const BlockQ8_1 x1 = sx1[b];
                    g0 += dot_fixed_q4_q8_1(wg, dg, x0);
                    g1 += dot_fixed_q4_q8_1(wg, dg, x1);
                    u0 += dot_fixed_q4_q8_1(wu, du, x0);
                    u1 += dot_fixed_q4_q8_1(wu, du, x1);
                }
            } else {
                for (int b = lane8; b < nb_x; b += 8) {
                    const int g = b >> 2;
                    float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                    float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                    uint4 wg = __ldg(&gu_lo4[base_g + b]);
                    uint32_t hwg = __ldg(&gu_hi1[base_g + b]);
                    uint4 wu = __ldg(&gu_lo4[base_u + b]);
                    uint32_t hwu = __ldg(&gu_hi1[base_u + b]);
                    const BlockQ8_1 x0 = sx0[b];
                    const BlockQ8_1 x1 = sx1[b];
                    g0 += dot_bitplane_q5_q8_1(wg, hwg, dg, x0);
                    g1 += dot_bitplane_q5_q8_1(wg, hwg, dg, x1);
                    u0 += dot_bitplane_q5_q8_1(wu, hwu, du, x0);
                    u1 += dot_bitplane_q5_q8_1(wu, hwu, du, x1);
                }
            }
        } else {
            const BlockQ8_1* sx = (s0 >= 0) ? sx0 : sx1;
            if (is_q3) {
                for (int b = lane8; b < nb_x; b += 8) {
                    const int g = b >> 2;
                    float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                    float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                    const size_t og = (base_g + b) * 3u;
                    const size_t ou = (base_u + b) * 3u;
                    const BlockQ8_1 xb = sx[b];
                    g0 += dot_fixed_q3_q8_1(__ldg(&gu_q3[og]), __ldg(&gu_q3[og + 1]), __ldg(&gu_q3[og + 2]), dg, xb);
                    u0 += dot_fixed_q3_q8_1(__ldg(&gu_q3[ou]), __ldg(&gu_q3[ou + 1]), __ldg(&gu_q3[ou + 2]), du, xb);
                }
            } else if (!is_q5) {
                for (int b = lane8; b < nb_x; b += 8) {
                    const int g = b >> 2;
                    float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                    float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                    const BlockQ8_1 xb = sx[b];
                    g0 += dot_fixed_q4_q8_1(__ldg(&gu_lo4[base_g + b]), dg, xb);
                    u0 += dot_fixed_q4_q8_1(__ldg(&gu_lo4[base_u + b]), du, xb);
                }
            } else {
                for (int b = lane8; b < nb_x; b += 8) {
                    const int g = b >> 2;
                    float dg = __half2float(__ldg(&gu_sc[sc_g + g]));
                    float du = __half2float(__ldg(&gu_sc[sc_u + g]));
                    const BlockQ8_1 xb = sx[b];
                    g0 += dot_bitplane_q5_q8_1(__ldg(&gu_lo4[base_g + b]), __ldg(&gu_hi1[base_g + b]), dg, xb);
                    u0 += dot_bitplane_q5_q8_1(__ldg(&gu_lo4[base_u + b]), __ldg(&gu_hi1[base_u + b]), du, xb);
                }
            }
            if (s0 < 0) { g1 = g0; u1 = u0; }
        }
        if (s0 >= 0) {
            g0 = subwarp8_reduce_sum(g0);
            u0 = subwarp8_reduce_sum(u0);
            if (lane8 == 0) s_act0[sub_id] = siluf(g0) * u0;
        }
        if (s1 >= 0) {
            g1 = subwarp8_reduce_sum(g1);
            u1 = subwarp8_reduce_sum(u1);
            if (lane8 == 0) s_act1[sub_id] = siluf(g1) * u1;
        }
    }
    __syncthreads();

    const int nb_h = inter >> 5;
    if (s0 >= 0 && tid < 32) {
        quantize_q8_1_one_warp(s_act0, h_q8_out + static_cast<size_t>(s0) * nb_h + blk_idx, tid);
    }
    if (s1 >= 0 && tid < 32) {
        quantize_q8_1_one_warp(s_act1, h_q8_out + static_cast<size_t>(top_k + s1) * nb_h + blk_idx, tid);
    }
}

// Grid = (hidden / 16, 1, 1), Block = 256 (8 warps)
// Loops over n_uniq (<= 16, typically 10-12 => max 2 iters/warp), loading each expert ONCE!
__global__ void moe_down_reduce_fixed_m2_kernel(
    const BlockQ8_1* __restrict__ h_q8, // [2, top_k, inter / 32]
    const MoeUnionM2Meta* __restrict__ meta,
    const uint8_t* const* __restrict__ slab_ptrs,
    float* __restrict__ y_out,          // [2, hidden]
    int hidden,
    int inter,
    int top_k
) {
    __shared__ BlockQ8_1 s_h0[8 * 16];
    __shared__ BlockQ8_1 s_h1[8 * 16];
    __shared__ float s_y0[8][16];
    __shared__ float s_y1[8][16];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lane8 = lane & 7;
    const int sub4 = lane >> 3;
    const int r_base = blockIdx.x * 16;
    const int nb_h = inter >> 5;
    const int n_groups = inter >> 7;
    const int n_uniq = meta->n_uniq;

    // Deduplication changes the processing order for the second token.
    // Preserve each token's original top-k order and rounding before the sum.
    if (tid < 128) {
        s_y0[tid >> 4][tid & 15] = 0.0f;
        s_y1[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();
    BlockQ8_1* sh0 = s_h0 + wid * nb_h;
    BlockQ8_1* sh1 = s_h1 + wid * nb_h;
    const int h_ints = nb_h * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));

    for (int u = wid; u < n_uniq; u += 8) {
        const int s0 = static_cast<int>(meta->slot0[u]);
        const int s1 = static_cast<int>(meta->slot1[u]);
        const float wt0 = meta->w0[u];
        const float wt1 = meta->w1[u];
        const bool use0 = (s0 >= 0 && wt0 != 0.0f);
        const bool use1 = (s1 >= 0 && wt1 != 0.0f);
        if (!use0 && !use1) continue;
        const uint8_t* slab = slab_ptrs[meta->eids[u]];
        if (!slab) continue;
        const auto* fh = reinterpret_cast<const Qwen4FixedExpertHeader*>(slab);
        if (fh->codec != 40 && fh->codec != 41 && fh->codec != 42) continue;

        if (use0) {
            const int* src0 = reinterpret_cast<const int*>(h_q8 + static_cast<size_t>(s0) * nb_h);
            int* dst0 = reinterpret_cast<int*>(sh0);
            for (int i = lane; i < h_ints; i += 32) dst0[i] = __ldg(&src0[i]);
        }
        if (use1) {
            const int* src1 = reinterpret_cast<const int*>(h_q8 + static_cast<size_t>(top_k + s1) * nb_h);
            int* dst1 = reinterpret_cast<int*>(sh1);
            for (int i = lane; i < h_ints; i += 32) dst1[i] = __ldg(&src1[i]);
        }
        __syncwarp();

        const bool is_q5 = (fh->codec == 41);
        const bool is_q3 = (fh->codec == 42);
        const uint4* dn_lo4 = reinterpret_cast<const uint4*>(slab + fh->dn_low4_off);
        const uint32_t* dn_q3 = reinterpret_cast<const uint32_t*>(slab + fh->dn_low4_off);
        const uint32_t* dn_hi1 = is_q5 ? reinterpret_cast<const uint32_t*>(slab + fh->dn_hi1_off) : nullptr;
        const __half* dn_sc = reinterpret_cast<const __half*>(slab + fh->dn_scales_off);

#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const int r = r_base + wave * 4 + sub4;
            if (r < hidden) {
                const size_t base_r = static_cast<size_t>(r) * nb_h;
                const size_t sc_r = static_cast<size_t>(r) * n_groups;
                float a0 = 0.0f, a1 = 0.0f;
                if (use0 && use1) {
                    if (is_q3) {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            const size_t ob = (base_r + b) * 3u;
                            uint32_t b0 = __ldg(&dn_q3[ob]), b1 = __ldg(&dn_q3[ob + 1]), b2 = __ldg(&dn_q3[ob + 2]);
                            a0 += dot_fixed_q3_q8_1(b0, b1, b2, dw, sh0[b]);
                            a1 += dot_fixed_q3_q8_1(b0, b1, b2, dw, sh1[b]);
                        }
                    } else if (!is_q5) {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            uint4 wv = __ldg(&dn_lo4[base_r + b]);
                            a0 += dot_fixed_q4_q8_1(wv, dw, sh0[b]);
                            a1 += dot_fixed_q4_q8_1(wv, dw, sh1[b]);
                        }
                    } else {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            uint4 wv = __ldg(&dn_lo4[base_r + b]);
                            uint32_t hw = __ldg(&dn_hi1[base_r + b]);
                            a0 += dot_bitplane_q5_q8_1(wv, hw, dw, sh0[b]);
                            a1 += dot_bitplane_q5_q8_1(wv, hw, dw, sh1[b]);
                        }
                    }
                    a0 = subwarp8_reduce_sum(a0);
                    a1 = subwarp8_reduce_sum(a1);
                    if (lane8 == 0) {
                        s_y0[s0][wave * 4 + sub4] = wt0 * a0;
                        s_y1[s1][wave * 4 + sub4] = wt1 * a1;
                    }
                } else {
                    const BlockQ8_1* sh = use0 ? sh0 : sh1;
                    if (is_q3) {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            const size_t ob = (base_r + b) * 3u;
                            a0 += dot_fixed_q3_q8_1(__ldg(&dn_q3[ob]), __ldg(&dn_q3[ob + 1]), __ldg(&dn_q3[ob + 2]), dw, sh[b]);
                        }
                    } else if (!is_q5) {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            a0 += dot_fixed_q4_q8_1(__ldg(&dn_lo4[base_r + b]), dw, sh[b]);
                        }
                    } else {
                        for (int b = lane8; b < nb_h; b += 8) {
                            float dw = __half2float(__ldg(&dn_sc[sc_r + (b >> 2)]));
                            a0 += dot_bitplane_q5_q8_1(__ldg(&dn_lo4[base_r + b]), __ldg(&dn_hi1[base_r + b]), dw, sh[b]);
                        }
                    }
                    a0 = subwarp8_reduce_sum(a0);
                    if (lane8 == 0) {
                        if (use0) s_y0[s0][wave * 4 + sub4] = wt0 * a0;
                        else s_y1[s1][wave * 4 + sub4] = wt1 * a0;
                    }
                }
            }
        }
    }

    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int r = r_base + lane;
        if (r < hidden) {
            y_out[r] = s_y0[0][lane] + s_y0[1][lane] + s_y0[2][lane] + s_y0[3][lane]
                     + s_y0[4][lane] + s_y0[5][lane] + s_y0[6][lane] + s_y0[7][lane];
            y_out[hidden + r] = s_y1[0][lane] + s_y1[1][lane] + s_y1[2][lane] + s_y1[3][lane]
                              + s_y1[4][lane] + s_y1[5][lane] + s_y1[6][lane] + s_y1[7][lane];
        }
    }
}

// ===========================================================================
// The expert placement has already been resolved without touching the
// original top-k order or weights. All tiers use the same arithmetic.
__device__ __forceinline__ const uint8_t* resolve_expert_slab(
    int ti, int k, int top_k, const int32_t* top_experts, const float* top_weights,
    const uint8_t* const* slab_ptrs, int& eid, float& weight
) {
    const size_t index = static_cast<size_t>(ti) * top_k + k;
    eid = top_experts[index];
    weight = top_weights[index];
    return (weight == 0.0f || eid < 0) ? nullptr : slab_ptrs[eid];
}

// Coalesced uint4 128-bit PCIe burst copy of cold slabs residing in [host_base, host_end)
// into fast VRAM staging[k * staging_stride].
// Grid = (4, top_k, 1), Block = 256 -> 1,024 threads streaming each missed slab contiguously!
__global__ void prefetch_cold_slabs_kernel(
    int ti,
    int top_k,
    const int32_t* __restrict__ top_experts,
    const float* __restrict__ top_weights,
    const uint8_t* const* __restrict__ slab_ptrs,
    const uint32_t* __restrict__ layer_slab_sizes,
    uint64_t host_base,
    uint64_t host_end,
    uint8_t* __restrict__ staging_base,
    size_t staging_stride,
    const uint8_t** __restrict__ effective_ptrs
) {
    const int chunk_idx = blockIdx.x;
    const int k = blockIdx.y;
    const int tid = threadIdx.x;
    int eid = -1;
    float wt = 0.0f;
    const uint8_t* src = resolve_expert_slab(
        ti, k, top_k, top_experts, top_weights, slab_ptrs, eid, wt
    );
    if (src == nullptr) {
        if (chunk_idx == 0 && tid == 0) effective_ptrs[k] = nullptr;
        return;
    }
    uint64_t addr = reinterpret_cast<uintptr_t>(src);
    if (staging_base != nullptr && addr >= host_base && addr < host_end && eid >= 0) {
        uint8_t* dst = staging_base + static_cast<size_t>(k) * staging_stride;
        size_t nbytes = static_cast<size_t>(layer_slab_sizes[eid]);
        size_t n16 = (nbytes + 15u) >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        for (size_t i = static_cast<size_t>(chunk_idx) * blockDim.x + tid; i < n16; i += stride) {
            d4[i] = __ldg(&s4[i]);
        }
        if (chunk_idx == 0 && tid == 0) effective_ptrs[k] = dst;
    } else {
        if (chunk_idx == 0 && tid == 0) effective_ptrs[k] = src;
    }
}

// High-occupancy Gate+Up raw kernel:
//   BlockDim = 32 (1 warp), Grid = ((2 * inter + 31) / 32, top_k, t)
//   -> 256 blocks/token for inter=512, top_k=8 (ALL 4 warp schedulers/SM active!)
//   -> ZERO __syncthreads() after x_smem/lut load!
//   -> Fused SiLU(g)*u happens at zero cost during moe_down_weighted_kernel SMEM load!
__global__ void moe_gu_raw_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ top_experts,
    const float* __restrict__ top_weights,
    const uint8_t* const* __restrict__ slab_ptrs,
    const uint8_t* const* __restrict__ eff_ptrs,
    const uint8_t* __restrict__ codebooks_lut,
    float* __restrict__ gu_raw_out,   // [t, top_k, 2 * inter]
    int hidden,
    int inter,
    int top_k
) {
    extern __shared__ float x_smem[];
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];

    const int k = blockIdx.y;
    const int ti = blockIdx.z;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * 32 + tid;

    int eid = -1;
    float wt = 0.0f;
    const uint8_t* slab = eff_ptrs
        ? eff_ptrs[k]
        : resolve_expert_slab(
            ti, k, top_k, top_experts, top_weights, slab_ptrs, eid, wt
        );
    if (slab == nullptr) return;

    const float* xt = x + static_cast<size_t>(ti) * hidden;
    if ((hidden & 3) == 0 && (reinterpret_cast<uintptr_t>(xt) & 15u) == 0u) {
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        float4* xs4 = reinterpret_cast<float4*>(x_smem);
        const int n4 = hidden >> 2;
        for (int c = tid; c < n4; c += 32) xs4[c] = __ldg(&xt4[c]);
    } else {
        for (int c = tid; c < hidden; c += 32) x_smem[c] = __ldg(&xt[c]);
    }
    const auto* hdr = reinterpret_cast<const ExpertSlabHeaderDev*>(slab);
    const uint16_t codec = hdr->codec;
    if (codec == 30 || codec == 31 || codec == 32) {
        const uint8_t* cb_src = codebooks_lut + static_cast<size_t>(hdr->codebook_id) * HUFF_LUT_SIZE;
        for (int c = tid; c < HUFF_LUT_SIZE; c += 32) lut_smem[c] = static_cast<uint32_t>(__ldg(&cb_src[c]));
    }
    __syncwarp();

    if (row >= 2 * inter) return;
    const __half* gu_sc = reinterpret_cast<const __half*>(slab + hdr->gate_up_scales_off);
    const uint32_t* gu_h_offs = reinterpret_cast<const uint32_t*>(slab + hdr->gate_up_tile_offs_off);
    const uint32_t* gu_s_offs = gu_h_offs + (2 * inter);
    const uint8_t* gu_data = slab + hdr->gate_up_huff_off;
    const uint8_t* gu_sign = slab + hdr->gate_up_sign_off;

    float val;
    if (codec == 30) {
        val = dot_huff_q4_row_fast(gu_data, gu_h_offs, gu_sc, lut_smem, x_smem, row, hidden);
    } else if (codec == 32) {
        val = dot_huff_q3_row_fast(gu_data, gu_h_offs, gu_sc, lut_smem, x_smem, row, hidden);
    } else if (codec == 31) {
        val = dot_huff_q5_magsign_row_fast(gu_data, gu_sign, gu_h_offs, gu_s_offs, gu_sc, lut_smem, x_smem, row, hidden);
    } else if (codec == 20) {
        val = dot_marlin_w4_row(gu_data, gu_sc, x_smem, row, hidden);
    } else {
        val = dot_marlin_w5_row(gu_data, gu_sc, x_smem, row, hidden);
    }
    gu_raw_out[(static_cast<size_t>(ti) * top_k + k) * (2 * inter) + row] = val;
}

// BlockDim = 64 (2 warps), Grid = ((hidden + 63) / 64, top_k, t) -> 256 blocks/token for hidden=2048, top_k=8!
// When `gu_is_raw != 0`, reads [gate | up] from `h_act` (stride 2*inter) and fuses silu(g)*u during SMEM load!
__global__ void moe_down_weighted_kernel(
    const float* __restrict__ h_act,
    const int32_t* __restrict__ top_experts,
    const float* __restrict__ top_weights,
    const uint8_t* const* __restrict__ slab_ptrs,
    const uint8_t* const* __restrict__ eff_ptrs,
    const uint8_t* __restrict__ codebooks_lut,
    float* __restrict__ y_tmp_out,    // [t, top_k, hidden]
    int hidden,
    int inter,
    int top_k
) {
    extern __shared__ float h_smem[];
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];

    const int k = blockIdx.y;
    const int ti = blockIdx.z;
    const int tid = threadIdx.x;
    const int d = blockIdx.x * 64 + tid;

    int eid = -1;
    float wt = 0.0f;
    const uint8_t* orig_slab = resolve_expert_slab(
        ti, k, top_k, top_experts, top_weights, slab_ptrs, eid, wt
    );
    const uint8_t* slab = eff_ptrs ? eff_ptrs[k] : orig_slab;
    if (orig_slab == nullptr || slab == nullptr) {
        if (d < hidden) {
            y_tmp_out[(static_cast<size_t>(ti) * top_k + k) * hidden + d] = 0.0f;
        }
        return;
    }

    const float* gu_src = h_act + (static_cast<size_t>(ti) * top_k + k) * (2 * inter);
    for (int i = tid; i < inter; i += 64) {
        h_smem[i] = siluf(gu_src[i]) * gu_src[inter + i];
    }
    const auto* hdr = reinterpret_cast<const ExpertSlabHeaderDev*>(slab);
    const uint16_t codec = hdr->codec;
    if (codec == 30 || codec == 31 || codec == 32) {
        const uint8_t* cb_src = codebooks_lut + static_cast<size_t>(hdr->codebook_id) * HUFF_LUT_SIZE;
        for (int c = tid; c < HUFF_LUT_SIZE; c += 64) lut_smem[c] = static_cast<uint32_t>(__ldg(&cb_src[c]));
    }
    __syncthreads();

    if (d < hidden) {
        const __half* dn_sc = reinterpret_cast<const __half*>(slab + hdr->down_scales_off);
        const uint32_t* dn_h_offs = reinterpret_cast<const uint32_t*>(slab + hdr->down_tile_offs_off);
        const uint32_t* dn_s_offs = dn_h_offs + hidden;
        const uint8_t* dn_data = slab + hdr->down_huff_off;
        const uint8_t* dn_sign = slab + hdr->down_sign_off;
        float dv;
        if (codec == 30) {
            dv = dot_huff_q4_row_fast(dn_data, dn_h_offs, dn_sc, lut_smem, h_smem, d, inter);
        } else if (codec == 32) {
            dv = dot_huff_q3_row_fast(dn_data, dn_h_offs, dn_sc, lut_smem, h_smem, d, inter);
        } else if (codec == 31) {
            dv = dot_huff_q5_magsign_row_fast(dn_data, dn_sign, dn_h_offs, dn_s_offs, dn_sc, lut_smem, h_smem, d, inter);
        } else if (codec == 20) {
            dv = dot_marlin_w4_row(dn_data, dn_sc, h_smem, d, inter);
        } else {
            dv = dot_marlin_w5_row(dn_data, dn_sc, h_smem, d, inter);
        }
        y_tmp_out[(static_cast<size_t>(ti) * top_k + k) * hidden + d] = wt * dv;
    }
}

__global__ void moe_reduce_topk_kernel(
    const float* __restrict__ y_tmp,
    float* __restrict__ y_out,
    int hidden,
    int top_k,
    int overwrite
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int ti = blockIdx.y;
    if (d >= hidden) return;
    const float* base = y_tmp + static_cast<size_t>(ti) * top_k * hidden + d;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc += base[static_cast<size_t>(k) * hidden];
    }
    float* dst = &y_out[static_cast<size_t>(ti) * hidden + d];
    if (overwrite) *dst = acc;
    else *dst += acc;
}

// ---------- Decode single Huff matrix to int8 for 0-bit verification ----------
__global__ void huff_decode_matrix_i8_kernel(
    const uint8_t* __restrict__ huff_bytes,
    const uint8_t* __restrict__ sign_bytes,
    const uint8_t* __restrict__ lut_128,
    const uint32_t* __restrict__ row_huff_offs,
    const uint32_t* __restrict__ row_sign_offs,
    int8_t* __restrict__ out_i8,
    int rows,
    int cols,
    int codec
) {
    __shared__ uint8_t lut_smem[HUFF_LUT_SIZE];
    for (int i = threadIdx.x; i < HUFF_LUT_SIZE; i += blockDim.x) {
        lut_smem[i] = lut_128[i];
    }
    __syncthreads();

    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int8_t* dst = out_i8 + static_cast<size_t>(r) * cols;

    if (codec == 30) {
        FastU64BitReader hr(huff_bytes, row_huff_offs[r]);
        for (int c = 0; c < cols; ++c) {
            dst[c] = static_cast<int8_t>(static_cast<int>(hr.next_huff(lut_smem)) - 8);
        }
    } else if (codec == 32) {
        FastU64BitReader hr(huff_bytes, row_huff_offs[r]);
        for (int c = 0; c < cols; ++c) {
            dst[c] = static_cast<int8_t>(static_cast<int>(hr.next_huff(lut_smem)) - 4);
        }
    } else {
        FastU64BitReader hr(huff_bytes, row_huff_offs[r]);
        FastU64BitReader sr(sign_bytes, row_sign_offs[r]);
        for (int c = 0; c < cols; ++c) {
            int mag = static_cast<int>(hr.next_huff(lut_smem));
            int q = 0;
            if (mag != 0) {
                int sgn = sr.next_bit();
                q = (mag ^ -sgn) + sgn;
            }
            dst[c] = static_cast<int8_t>(q);
        }
    }
}

// ---------- Legacy single-block fused MoE (used by unit tests & engine.rs) ----------
__device__ __forceinline__ void eval_single_expert_add_legacy(
    const float* xt,
    const uint8_t* slab,
    const uint8_t* codebooks_lut,
    uint32_t* lut_smem,
    float* h_act,
    float* y_acc,
    float wt,
    int hidden,
    int inter,
    int tid,
    int nthreads
) {
    const auto* hdr = reinterpret_cast<const ExpertSlabHeaderDev*>(slab);
    const uint16_t codec = hdr->codec;
    if (codec == 30 || codec == 31 || codec == 32) {
        const uint8_t* cb_src = codebooks_lut + static_cast<size_t>(hdr->codebook_id) * HUFF_LUT_SIZE;
        for (int i = tid; i < HUFF_LUT_SIZE; i += nthreads) lut_smem[i] = static_cast<uint32_t>(cb_src[i]);
        __syncthreads();
    }

    const __half* gu_sc = reinterpret_cast<const __half*>(slab + hdr->gate_up_scales_off);
    const uint8_t* gu_data = slab + hdr->gate_up_huff_off;
    const __half* dn_sc = reinterpret_cast<const __half*>(slab + hdr->down_scales_off);
    const uint8_t* dn_data = slab + hdr->down_huff_off;
    const uint32_t* gu_h_offs = reinterpret_cast<const uint32_t*>(slab + hdr->gate_up_tile_offs_off);
    const uint32_t* gu_s_offs = gu_h_offs + (2 * inter);
    const uint8_t* gu_sign = slab + hdr->gate_up_sign_off;
    const uint32_t* dn_h_offs = reinterpret_cast<const uint32_t*>(slab + hdr->down_tile_offs_off);
    const uint32_t* dn_s_offs = dn_h_offs + hidden;
    const uint8_t* dn_sign = slab + hdr->down_sign_off;

    for (int i = tid; i < inter; i += nthreads) {
        float g = dot_any_codec_row(codec, gu_data, gu_sign, gu_h_offs, gu_s_offs, gu_sc, lut_smem, xt, i, hidden);
        float u = dot_any_codec_row(codec, gu_data, gu_sign, gu_h_offs, gu_s_offs, gu_sc, lut_smem, xt, inter + i, hidden);
        h_act[i] = siluf(g) * u;
    }
    __syncthreads();

    for (int d = tid; d < hidden; d += nthreads) {
        float dv = dot_any_codec_row(codec, dn_data, dn_sign, dn_h_offs, dn_s_offs, dn_sc, lut_smem, h_act, d, inter);
        y_acc[d] += wt * dv;
    }
    __syncthreads();
}

__global__ void any_codec_moe_fused_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ top_experts,
    const float* __restrict__ top_weights,
    const uint8_t* const* __restrict__ slab_ptrs,
    const uint8_t* __restrict__ codebooks_lut,
    const float* __restrict__ sh_gate_w,
    const float* __restrict__ sh_up_w,
    const float* __restrict__ sh_down_w,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ y_out,
    int hidden,
    int inter,
    int top_k
) {
    extern __shared__ float smem[];
    __shared__ uint32_t lut_smem[HUFF_LUT_SIZE];
    int ti = blockIdx.x;
    int tid = threadIdx.x;
    const float* xt = x + static_cast<size_t>(ti) * hidden;
    float* h_act = smem;
    float* y_acc = smem + inter;

    for (int d = tid; d < hidden; d += blockDim.x) y_acc[d] = 0.0f;
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        int eid = top_experts[static_cast<size_t>(ti) * top_k + k];
        float wt = top_weights[static_cast<size_t>(ti) * top_k + k];
        if (wt == 0.0f || eid < 0) continue;
        eval_single_expert_add_legacy(
            xt, slab_ptrs[eid], codebooks_lut, lut_smem,
            h_act, y_acc, wt, hidden, inter, tid, blockDim.x
        );
    }

    if (sh_gate_w && sh_up_w && sh_down_w && sh_gate_inp) {
        for (int i = tid; i < inter; i += blockDim.x) {
            const float* gr = sh_gate_w + static_cast<size_t>(i) * hidden;
            const float* ur = sh_up_w + static_cast<size_t>(i) * hidden;
            float gv = 0.0f, uv = 0.0f;
            for (int c = 0; c < hidden; ++c) {
                float xc = xt[c];
                gv = fmaf(gr[c], xc, gv);
                uv = fmaf(ur[c], xc, uv);
            }
            h_act[i] = siluf(gv) * uv;
        }
        __syncthreads();
        float sg = 0.0f;
        for (int c = 0; c < hidden; ++c) sg = fmaf(sh_gate_inp[c], xt[c], sg);
        float sh_scale = sigmoidf_safe(sg);
        for (int d = tid; d < hidden; d += blockDim.x) {
            const float* dr = sh_down_w + static_cast<size_t>(d) * inter;
            float acc = 0.0f;
            for (int i = 0; i < inter; ++i) acc = fmaf(dr[i], h_act[i], acc);
            y_acc[d] += sh_scale * acc;
        }
        __syncthreads();
    }

    float* yt = y_out + static_cast<size_t>(ti) * hidden;
    for (int d = tid; d < hidden; d += blockDim.x) yt[d] = y_acc[d];
}

// ---------- Unified ActiveLoraSlots[4] ----------
struct LoraParamsPack {
    Qwen4LoraSlot slots[4];
};

__global__ void lora_multi_add_kernel_f16(
    const float* __restrict__ x,
    float* __restrict__ y,
    LoraParamsPack params,
    int active_count,
    int in_dim,
    int out_dim
) {
    __shared__ float mid[64];
    int ti = blockIdx.x;
    int tid = threadIdx.x;
    const float* xt = x + static_cast<size_t>(ti) * in_dim;
    float* yt = y + static_cast<size_t>(ti) * out_dim;

    for (int s = 0; s < active_count; ++s) {
        const Qwen4LoraSlot& slot = params.slots[s];
        if (slot.rank <= 0 || slot.scale == 0.0f || !slot.a || !slot.b) continue;
        int rank = slot.rank;
        for (int r = tid; r < rank; r += blockDim.x) {
            const __half* ar = slot.a + static_cast<size_t>(r) * in_dim;
            float acc = 0.0f;
            for (int k = 0; k < in_dim; ++k) acc = fmaf(__half2float(ar[k]), xt[k], acc);
            mid[r] = acc;
        }
        __syncthreads();

        for (int o = tid; o < out_dim; o += blockDim.x) {
            const __half* br = slot.b + static_cast<size_t>(o) * rank;
            float acc = 0.0f;
            for (int r = 0; r < rank; ++r) acc = fmaf(__half2float(br[r]), mid[r], acc);
            yt[o] += slot.scale * acc;
        }
        __syncthreads();
    }
}

// ===========================================================================
// Game-Mode Dual-Track Cold Expert DMA Kernels (Windows WDDM 100% Stable)
// ===========================================================================
static_assert(sizeof(Qwen4MissDoorbellEntry) == 64, "MissDoorbellEntry must be 64B");
static_assert(sizeof(Qwen4DmaDoneEntry) == 64, "DmaDoneEntry must be 64B");

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    uint32_t val;
    asm volatile("ld.global.acquire.sys.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.global.release.sys.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

// Resolve the addresses selected by the canonical router. A promotion is
// visible only to later invocations. Every slot used by any row in this graph
// is pinned for the full launch, even if it is absent from the final row.
__global__ void game_resolve_routes_kernel(
    Qwen4GameCacheState state,
    Qwen4MissDoorbellEntry* request,
    const Qwen4DmaDoneEntry* done,
    const int32_t* ids,
    const uint8_t* const* slots,
    const uint8_t* const* original,
    const uint8_t** resolved,
    int layer, int num_experts, int hot, int k_lru, int m, int top_k,
    uint64_t timeout_ns
) {
    __shared__ bool idle;
    __shared__ uint32_t tick;
    __shared__ uint8_t admit[256];
    uint32_t* last = state.counters;
    uint32_t* seq = last + k_lru + 1;
    const int e = threadIdx.x;
    if (e == 0) {
        tick = ++last[k_lru];
        uint32_t pending = *seq;
        idle = ld_acquire_sys_u32(&done->done_seq) == pending;
        if (idle && pending != 0 && *state.submitted && ld_acquire_sys_u32(&done->status) == 0) {
            *state.submitted = 0;
            const uint32_t count = min(request->promote_count, 8u);
            for (uint32_t i = 0; i < count; ++i) {
                int slot = request->lru_slots[i], id = request->expert_ids[i];
                if (slot >= 0 && slot < k_lru && id >= 0 && id < num_experts && state.owners[slot] < 0) {
                    state.owners[slot] = static_cast<int16_t>(id);
                    state.table[id] = static_cast<int16_t>(hot + slot);
                }
            }
        } else if (!idle && seq[2] != pending) {
            uint64_t now = read_globaltimer_ns();
            if (now >= *state.submitted && now - *state.submitted > timeout_ns) {
                seq[2] = pending;
                ++seq[1];
                *state.timed_out = 1;
            }
        }
    }
    __syncthreads();
    if (e < num_experts) {
        int slot = state.table[e];
        int streak = state.streak[e];
        bool selected = false;
        for (int i = 0; i < m; ++i) {
            bool hit = false;
            for (int j = 0; j < top_k; ++j) hit |= ids[i * top_k + j] == e;
            selected |= hit;
            streak = hit && slot < 0 ? min(streak + 1, 255) : 0;
        }
        state.streak[e] = static_cast<uint8_t>(streak);
        admit[e] = streak >= 2;
        if (selected) {
            resolved[e] = slot < 0 ? original[e] : slots[slot];
            if (slot >= hot) last[slot - hot] = tick;
        }
    }
    __syncthreads();
    if (e != 0 || !idle || *state.timed_out) return;
    int count = 0;
    // Select victims in router order. A slot chosen in this pass cannot
    // be reused until the asynchronous copy has published its sequence.
    for (int j = 0; j < top_k && count < k_lru && count < 8; ++j) {
        int id = ids[(m - 1) * top_k + j];
        if (id < 0 || id >= num_experts || !admit[id]) continue;
        int victim = -1;
        uint32_t age = 0;
        for (int s = 0; s < k_lru; ++s) {
            if (last[s] == tick) continue;
            if (state.owners[s] < 0) { victim = s; break; }
            uint32_t delta = tick - last[s];
            if (delta > age) { age = delta; victim = s; }
        }
        if (victim < 0) break;
        int old = state.owners[victim];
        if (old >= 0) state.table[old] = -1;
        state.owners[victim] = -1;
        last[victim] = tick;
        state.streak[id] = 0;
        request->expert_ids[count] = id;
        request->lru_slots[count++] = victim;
    }
    if (count == 0) return;
    request->layer = layer;
    request->tick = tick;
    request->promote_count = count;
    uint32_t next = *seq + 1u;
    if (next == 0) next = 1;
    *seq = next;
    *state.submitted = read_globaltimer_ns();
    __threadfence_system();
    st_release_sys_u32(&request->seq_no, next);
}

}  // namespace

extern "C" {

int qwen4_router_logits_f32(
    const float* hidden_states,
    const float* gate_weight,
    float* out_logits,
    int m,
    int hidden,
    int num_experts,
    cudaStream_t stream
) {
    if (m <= 0 || num_experts <= 0) return 0;
    const int warps = 8;
    dim3 grid((num_experts + warps - 1) / warps, m);
    size_t smem = static_cast<size_t>(hidden) * sizeof(float);
    router_logits_f32_kernel<<<grid, warps * 32, smem, stream>>>(
        hidden_states, gate_weight, out_logits, hidden, num_experts
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_unpack_active_cold_slabs(
    const int32_t* cold_ids, const int32_t* n_cold, int capacity,
    const uint8_t* const* slab_ptrs, const uint32_t* sizes,
    uint8_t* staging, size_t staging_stride, int staging_count,
    uint8_t* cold_scratch, size_t cold_stride,
    const uint8_t* codebooks_lut, int hidden, int inter, cudaStream_t stream
) {
    if (capacity <= 0) return 0;
    if (!cold_ids || !n_cold || !slab_ptrs || !sizes || !staging || !cold_scratch ||
        !codebooks_lut || staging_count <= 0 || !staging_stride || !cold_stride) return cudaErrorInvalidValue;
    const int total_rows = 2 * inter + hidden;
    for (int start = 0; start < capacity; start += staging_count) {
        const int n = min(staging_count, capacity - start);
        stage_active_cold_kernel<<<dim3(32, n), 256, 0, stream>>>(
            cold_ids, n_cold, start, slab_ptrs, sizes, staging, staging_stride
        );
        unpack_active_cold_slabs_kernel<<<dim3((total_rows + 255) / 256, n), 256, 0, stream>>>(
            n_cold, start, staging, staging_stride, cold_scratch, cold_stride, codebooks_lut, hidden, inter
        );
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_router_logits_f16(
    const float* hidden_states,
    const __half* gate_weight,
    float* out_logits,
    int m,
    int hidden,
    int num_experts,
    cudaStream_t stream
) {
    if (m <= 0 || num_experts <= 0) return 0;
    const int warps = 2; // 128 CTAs for 256 experts -> 2 CTAs/SM on 66 SMs!
    dim3 grid((num_experts + warps - 1) / warps, m);
    size_t smem = static_cast<size_t>(hidden) * sizeof(float);
    router_logits_f16_kernel<<<grid, warps * 32, smem, stream>>>(
        hidden_states, gate_weight, out_logits, hidden, num_experts
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_router_masked_top8(
    const float* hidden_states,
    const float* gate_weight,
    const uint64_t* mask_u64x4,
    const int16_t* global_to_slot,
    int32_t* out_expert_ids,
    int16_t* out_pool_slots,
    float* out_weights,
    int t,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    router_masked_top8_kernel<<<t, 128, static_cast<size_t>(num_experts) * sizeof(float), stream>>>(
        hidden_states, gate_weight, mask_u64x4, global_to_slot,
        out_expert_ids, out_pool_slots, out_weights, hidden, num_experts, top_k
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_q6k_gemv_gemm(
    const uint8_t* w_q6k,
    const float* x,
    float* y,
    int t,
    int rows,
    int cols,
    cudaStream_t stream
) {
    launch_q6k_gemv_gemm(w_q6k, x, y, t, rows, cols, 1.0f, 0, 0, stream);
    return check_cuda(cudaGetLastError());
}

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
) {
    launch_q6k_gemv_gemm(w_q6k, x, y, t, rows, cols, scale, apply_silu, 0, stream);
    return check_cuda(cudaGetLastError());
}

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
) {
    if (m <= 0 || !sh_gate_w || !sh_up_w || !sh_down_w || !sh_gate_inp) return 0;

    if (sh_gate_q6 && sh_up_q6 && m == 2 && hidden <= 4096 && (hidden & 255) == 0 && (inter & 31) == 0) {
        constexpr int ROWS_CTA = 8;
        int blk_inter = (inter + ROWS_CTA - 1) / ROWS_CTA;
        dim3 grid(blk_inter + 1, 1);
        size_t smem_q8 = static_cast<size_t>(2 * (hidden >> 5)) * sizeof(BlockQ8_1);
        if (ws.x_q8) {
            sh_gate_up_swiglu_q6k_dp4a_m2_kernel<ROWS_CTA, true><<<grid, ROWS_CTA * 8, smem_q8, stream>>>(
                static_cast<const uint8_t*>(sh_gate_w),
                static_cast<const uint8_t*>(sh_up_w),
                x, static_cast<const BlockQ8_1*>(ws.x_q8), sh_gate_inp,
                ws.sh_gate, ws.sh_scale, hidden, inter
            );
        } else {
            sh_gate_up_swiglu_q6k_dp4a_m2_kernel<ROWS_CTA, false><<<grid, ROWS_CTA * 8, smem_q8, stream>>>(
                static_cast<const uint8_t*>(sh_gate_w),
                static_cast<const uint8_t*>(sh_up_w),
                x, nullptr, sh_gate_inp,
                ws.sh_gate, ws.sh_scale, hidden, inter
            );
        }
        if (sh_down_q6 && (inter & 255) == 0) {
            constexpr int D_ROWS = 16;
            int bx = (hidden + D_ROWS - 1) / D_ROWS;
            size_t smem_h_q8 = static_cast<size_t>(2 * (inter >> 5)) * sizeof(BlockQ8_1);
            q6k_gemv_q8_1_dp4a_m2_kernel<D_ROWS, false><<<dim3(bx, 1), D_ROWS * 8, smem_h_q8, stream>>>(
                static_cast<const uint8_t*>(sh_down_w),
                ws.sh_gate, nullptr, y_inout,
                hidden, inter, 1.0f, 0, ws.sh_scale, 1
            );
            return check_cuda(cudaGetLastError());
        }
    } else if (sh_gate_q6 && sh_up_q6 && m == 1 && hidden <= 8192 && (hidden & 255) == 0 && (inter & 31) == 0) {
        // 65 CTAs for inter=512 (98% of 66 SMs!) + sh_down 128 CTAs (2 CTAs/SM!)
        constexpr int ROWS_CTA = 8;
        int blk_inter = (inter + ROWS_CTA - 1) / ROWS_CTA;
        dim3 grid(blk_inter + 1, 1);
        size_t smem_q8 = static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);
        if (ws.x_q8) {
            sh_gate_up_swiglu_q6k_dp4a_kernel<ROWS_CTA, true><<<grid, ROWS_CTA * 8, smem_q8, stream>>>(
                static_cast<const uint8_t*>(sh_gate_w),
                static_cast<const uint8_t*>(sh_up_w),
                x, static_cast<const BlockQ8_1*>(ws.x_q8), sh_gate_inp,
                ws.sh_gate, nullptr, ws.sh_scale, hidden, inter
            );
        } else {
            sh_gate_up_swiglu_q6k_dp4a_kernel<ROWS_CTA, false><<<grid, ROWS_CTA * 8, smem_q8, stream>>>(
                static_cast<const uint8_t*>(sh_gate_w),
                static_cast<const uint8_t*>(sh_up_w),
                x, nullptr, sh_gate_inp,
                ws.sh_gate, nullptr, ws.sh_scale, hidden, inter
            );
        }
        if (sh_down_q6 && (inter & 255) == 0) {
            constexpr int D_ROWS = 16;
            int bx = (hidden + D_ROWS - 1) / D_ROWS;
            size_t smem_h_q8 = static_cast<size_t>(inter >> 5) * sizeof(BlockQ8_1);
            q6k_gemv_q8_1_dp4a_kernel<D_ROWS, false><<<dim3(bx, 1), D_ROWS * 8, smem_h_q8, stream>>>(
                static_cast<const uint8_t*>(sh_down_w),
                ws.sh_gate, nullptr, y_inout,
                hidden, inter, 1.0f, 0, ws.sh_scale, 1
            );
            return check_cuda(cudaGetLastError());
        }
    } else {
        if (sh_gate_q6) {
            launch_q6k_gemv_gemm(static_cast<const uint8_t*>(sh_gate_w), x, ws.sh_gate, m, inter, hidden, 1.0f, 0, 0, stream);
        } else {
            fp32_gemv_kernel<<<dim3((inter + 3) / 4, m), 128, static_cast<size_t>(hidden) * sizeof(float), stream>>>(
                static_cast<const float*>(sh_gate_w), x, ws.sh_gate, m, inter, hidden
            );
        }
        if (sh_up_q6) {
            launch_q6k_gemv_gemm(static_cast<const uint8_t*>(sh_up_w), x, ws.sh_up, m, inter, hidden, 1.0f, 0, 0, stream);
        } else {
            fp32_gemv_kernel<<<dim3((inter + 3) / 4, m), 128, static_cast<size_t>(hidden) * sizeof(float), stream>>>(
                static_cast<const float*>(sh_up_w), x, ws.sh_up, m, inter, hidden
            );
        }
        sh_swiglu_and_gate_scalar_kernel<<<m, 256, 0, stream>>>(
            ws.sh_gate, ws.sh_up, x, sh_gate_inp, ws.sh_scale, hidden, inter
        );
    }
    if (sh_down_q6) {
        if ((inter & 255) != 0) {
            q6k_gemv_gemm_unaligned_kernel<<<dim3((hidden + 3) / 4, m), 128, 0, stream>>>(
                static_cast<const uint8_t*>(sh_down_w), ws.sh_gate, y_inout, m, hidden, inter, 1.0f, 0, ws.sh_scale, 1
            );
        } else if (m == 1) {
            constexpr int ROWS_CTA = 32;
            int bx = (hidden + ROWS_CTA - 1) / ROWS_CTA;
            size_t smem_h_q8 = static_cast<size_t>(inter >> 5) * sizeof(BlockQ8_1);
            q6k_gemv_q8_1_dp4a_kernel<ROWS_CTA, false><<<dim3(bx, 1), ROWS_CTA * 8, smem_h_q8, stream>>>(
                static_cast<const uint8_t*>(sh_down_w), ws.sh_gate, nullptr, y_inout,
                hidden, inter, 1.0f, 0, ws.sh_scale, 1
            );
        } else {
            constexpr int ROWS_CTA = 16;
            int bx = (hidden + ROWS_CTA - 1) / ROWS_CTA;
            if (m == 2) {
                q6k_gemm_q8_1_dp4a_tiled_kernel<2, 2><<<dim3(bx, 1), ROWS_CTA * 8, 0, stream>>>(
                    static_cast<const uint8_t*>(sh_down_w), ws.sh_gate, y_inout, m, hidden, inter, 1.0f, 0, ws.sh_scale, 1
                );
            } else if (m == 3) {
                q6k_gemm_q8_1_dp4a_tiled_kernel<3, 2><<<dim3(bx, 1), ROWS_CTA * 8, 0, stream>>>(
                    static_cast<const uint8_t*>(sh_down_w), ws.sh_gate, y_inout, m, hidden, inter, 1.0f, 0, ws.sh_scale, 1
                );
            } else {
                int by = (m + 3) / 4;
                q6k_gemm_q8_1_dp4a_tiled_kernel<4, 2><<<dim3(bx, by), ROWS_CTA * 8, 0, stream>>>(
                    static_cast<const uint8_t*>(sh_down_w), ws.sh_gate, y_inout, m, hidden, inter, 1.0f, 0, ws.sh_scale, 1
                );
            }
        }
    } else {
        fp32_gemv_scale_add_kernel<<<dim3((hidden + 3) / 4, m), 128, static_cast<size_t>(inter) * sizeof(float), stream>>>(
            static_cast<const float*>(sh_down_w), ws.sh_gate, ws.sh_scale, y_inout, m, hidden, inter
        );
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_marlin_w4_w5_moe_fused(
    const float* x,
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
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
) {
    if (t <= 0) return 0;
    size_t smem = static_cast<size_t>(inter + hidden) * sizeof(float);
    any_codec_moe_fused_kernel<<<t, 256, smem, stream>>>(
        x, top_experts, top_weights, slab_ptrs, nullptr,
        sh_gate_w, sh_up_w, sh_down_w, sh_gate_inp,
        y_out, hidden, inter, top_k
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_huff_q4_q5magsign_moe_fused(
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
) {
    if (t <= 0) return 0;
    size_t smem = static_cast<size_t>(inter + hidden) * sizeof(float);
    any_codec_moe_fused_kernel<<<t, 256, smem, stream>>>(
        x, top_experts, top_weights, slab_ptrs, codebooks_lut,
        sh_gate_w, sh_up_w, sh_down_w, sh_gate_inp,
        y_out, hidden, inter, top_k
    );
    return check_cuda(cudaGetLastError());
}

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
) {
    if (t <= 0) return 0;
    size_t smem = static_cast<size_t>(inter + hidden) * sizeof(float);
    any_codec_moe_fused_kernel<<<t, 256, smem, stream>>>(
        x, top_experts, top_weights, slab_ptrs, codebooks_lut,
        sh_gate_w, sh_up_w, sh_down_w, sh_gate_inp,
        y_out, hidden, inter, top_k
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_moe_stage_daily_ws(
    const int32_t* top_experts,
    const float* top_weights,
    const uint8_t* const* slab_ptrs,
    Qwen4MoeWorkspace ws,
    int layer_idx,
    int ti,
    int top_k,
    cudaStream_t stream
) {
    if (!ws.staging_base || !ws.all_slab_sizes || !ws.effective_ptrs) return 0;
    const uint32_t* layer_sizes = ws.all_slab_sizes + static_cast<size_t>(layer_idx) * ws.num_experts;
    prefetch_cold_slabs_kernel<<<dim3(4, top_k, 1), 256, 0, stream>>>(
        ti, top_k, top_experts, top_weights, slab_ptrs,
        layer_sizes, ws.host_base, ws.host_end, ws.staging_base, ws.staging_stride, ws.effective_ptrs
    );
    if (ws.unpack_scratch && ws.unpack_stride > 0) {
        // NOTE: Only called by profile_decode_step; codebooks_lut isn't in signature so
        // callers needing cold unpack should use qwen4_fixed_moe_fused_ws!
    }
    return check_cuda(cudaGetLastError());
}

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
) {
    if (ws.x_q8 && ws.h_q8 && ws.unpack_scratch && ws.effective_ptrs) {
        const float* xt = x + static_cast<size_t>(ti) * hidden;
        BlockQ8_1* xq = reinterpret_cast<BlockQ8_1*>(ws.x_q8) + static_cast<size_t>(ti) * (hidden >> 5);
        BlockQ8_1* hq = reinterpret_cast<BlockQ8_1*>(ws.h_q8) + static_cast<size_t>(ti) * top_k * (inter >> 5);
        const int total_rows = 2 * inter + hidden;
        dim3 g_unp((total_rows + 255) / 256, top_k, 1);
        unpack_cold_staging_to_fixed_kernel<<<g_unp, 256, 0, stream>>>(
            ws.effective_ptrs, ws.unpack_scratch, ws.unpack_stride, codebooks_lut, hidden, inter
        );
        qwen4_quantize_q8_1(xt, xq, hidden >> 5, 1, stream);
        dim3 g_gu((inter + 31) / 32, top_k, 1);
        size_t smem_x = static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);
        moe_gate_up_swiglu_q8_fixed_kernel<<<g_gu, 256, smem_x, stream>>>(
            xq, ws.effective_ptrs, ws.unpack_scratch, ws.unpack_stride, hq, hidden, inter, top_k
        );
        return check_cuda(cudaGetLastError());
    }
    dim3 g_gu((2 * inter + 31) / 32, top_k, 1);
    const float* xt = x + static_cast<size_t>(ti) * hidden;
    const int32_t* te = top_experts + static_cast<size_t>(ti) * top_k;
    const float* tw = top_weights + static_cast<size_t>(ti) * top_k;
    float* ha = ws.h_act + static_cast<size_t>(ti) * top_k * (2 * inter);
    moe_gu_raw_kernel<<<g_gu, 32, static_cast<size_t>(hidden) * sizeof(float), stream>>>(
        xt, te, tw, nullptr, eff_ptrs, codebooks_lut,
        ha, hidden, inter, top_k
    );
    return check_cuda(cudaGetLastError());
}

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
) {
    if (ws.x_q8 && ws.h_q8 && ws.unpack_scratch && ws.effective_ptrs) {
        (void)slab_ptrs;
        (void)codebooks_lut;
        return 0;
    }
    dim3 g_dn((hidden + 63) / 64, top_k, 1);
    const int32_t* te = top_experts + static_cast<size_t>(ti) * top_k;
    const float* tw = top_weights + static_cast<size_t>(ti) * top_k;
    const float* ha = ws.h_act + static_cast<size_t>(ti) * top_k * (2 * inter);
    float* yt = ws.y_tmp + static_cast<size_t>(ti) * top_k * hidden;
    moe_down_weighted_kernel<<<g_dn, 64, static_cast<size_t>(inter) * sizeof(float), stream>>>(
        ha, te, tw, slab_ptrs, eff_ptrs, codebooks_lut,
        yt, hidden, inter, top_k
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_moe_reduce_daily_ws(
    float* y_out,
    Qwen4MoeWorkspace ws,
    int ti,
    int hidden,
    int top_k,
    cudaStream_t stream
) {
    dim3 g_red((hidden + 255) / 256, 1);
    const float* yt = ws.y_tmp + static_cast<size_t>(ti) * top_k * hidden;
    float* yo = y_out + static_cast<size_t>(ti) * hidden;
    moe_reduce_topk_kernel<<<g_red, 256, 0, stream>>>(yt, yo, hidden, top_k, 1);
    return check_cuda(cudaGetLastError());
}

size_t qwen4_fixed_slab_bytes(int codec, int hidden, int inter) {
    return static_cast<size_t>(make_fixed_header(codec, hidden, inter).total_bytes);
}

int qwen4_quantize_q8_1(
    const float* x,
    void* out_q8,
    int nb,
    int batch,
    cudaStream_t stream
) {
    if (nb <= 0 || batch <= 0) return 0;
    dim3 grid((nb + 3) >> 2, batch);
    quantize_q8_1_kernel<<<grid, 128, 0, stream>>>(x, static_cast<BlockQ8_1*>(out_q8), nb);
    return check_cuda(cudaGetLastError());
}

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
) {
    if (m <= 0 || rows <= 0 || (cols & 255) != 0) return 0;
    const int nb_q8 = cols >> 5;
    const size_t smem_q8 = static_cast<size_t>(nb_q8) * sizeof(BlockQ8_1);
    if (m == 2 && 2 * smem_q8 <= 40 * 1024) {
        if (cols >= 4096 && rows <= 512) {
            int warps = 4;
            int bx = (rows + warps - 1) / warps;
            q6k_gemv_q8_1_warp32_m2_kernel<true><<<dim3(bx, 1), warps * 32, 2 * smem_q8, stream>>>(
                w_q6k, nullptr, static_cast<const BlockQ8_1*>(x_q8), y,
                rows, cols, scale, apply_silu, nullptr, add_inplace
            );
        } else {
            constexpr int ROWS_CTA = 16;
            int bx = (rows + ROWS_CTA - 1) / ROWS_CTA;
            int cap = dp4a_grid_cap_for_current_device();
            int grid_x = (bx > cap) ? cap : bx;
            q6k_gemv_q8_1_dp4a_m2_kernel<ROWS_CTA, true><<<dim3(grid_x, 1), ROWS_CTA * 8, 2 * smem_q8, stream>>>(
                w_q6k, nullptr, static_cast<const BlockQ8_1*>(x_q8), y,
                rows, cols, scale, apply_silu, nullptr, add_inplace
            );
        }
        return check_cuda(cudaGetLastError());
    }
    if (cols >= 4096 && rows <= 512) {
        int warps = 4;
        int bx = (rows + warps - 1) / warps;
        q6k_gemv_q8_1_warp32_kernel<true><<<dim3(bx, m), warps * 32, smem_q8, stream>>>(
            w_q6k, nullptr, static_cast<const BlockQ8_1*>(x_q8), y,
            rows, cols, scale, apply_silu, nullptr, add_inplace
        );
    } else {
        constexpr int ROWS_CTA = 16;
        int bx = (rows + ROWS_CTA - 1) / ROWS_CTA;
        int cap = dp4a_grid_cap_for_current_device();
        int grid_x = (bx > cap) ? cap : bx;
        q6k_gemv_q8_1_dp4a_kernel<ROWS_CTA, true><<<dim3(grid_x, m), ROWS_CTA * 8, smem_q8, stream>>>(
            w_q6k, nullptr, static_cast<const BlockQ8_1*>(x_q8), y,
            rows, cols, scale, apply_silu, nullptr, add_inplace
        );
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_unpack_huff_to_fixed_batch(
    const uint8_t* const* src_ptrs,
    uint8_t* const* dst_ptrs,
    const uint8_t* codebooks_lut,
    int count,
    int hidden,
    int inter,
    cudaStream_t stream
) {
    if (count <= 0) return 0;
    int total_rows = 2 * inter + hidden;
    dim3 grid((total_rows + 255) / 256, count, 1);
    unpack_huff_to_fixed_batch_kernel<<<grid, 256, 0, stream>>>(
        src_ptrs, dst_ptrs, codebooks_lut, hidden, inter
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_unpack_huff_to_fixed_single(
    const uint8_t* src_slab,
    uint8_t* dst_fixed,
    const uint8_t* codebooks_lut,
    int hidden,
    int inter,
    cudaStream_t stream
) {
    int total_rows = 2 * inter + hidden;
    int grid_x = (total_rows + 255) / 256;
    unpack_huff_to_fixed_single_kernel<<<grid_x, 256, 0, stream>>>(
        src_slab, dst_fixed, codebooks_lut, hidden, inter
    );
    return check_cuda(cudaGetLastError());
}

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
) {
    if (t <= 0) return 0;
    if (!ws.x_q8 || !ws.h_q8 || !ws.unpack_scratch || !ws.effective_ptrs || !ws.staging_base || !ws.all_slab_sizes || inter > 512 || top_k > 8 || (hidden & 127) != 0 || (inter & 127) != 0) {
        return qwen4_any_codec_moe_fused_ws(
            x, top_experts, top_weights, slab_ptrs, codebooks_lut,
            sh_gate_w, sh_gate_q6, sh_up_w, sh_up_q6, sh_down_w, sh_down_q6,
            sh_gate_inp, y_out, ws, layer_idx, t, hidden, inter, top_k, stream
        );
    }
    const uint32_t* layer_sizes = ws.all_slab_sizes + static_cast<size_t>(layer_idx) * ws.num_experts;
    const int total_rows = 2 * inter + hidden;
    const size_t smem_x = static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);

    // Pre-quantize ALL t tokens x -> ws.x_q8 once (shared with Shared Expert!).
    qwen4_quantize_q8_1(x, ws.x_q8, hidden >> 5, t, stream);

    for (int ti = 0; ti < t; ++ti) {
        const int32_t* te = top_experts + static_cast<size_t>(ti) * top_k;
        const float* tw = top_weights + static_cast<size_t>(ti) * top_k;
        const BlockQ8_1* xq = static_cast<const BlockQ8_1*>(ws.x_q8) + static_cast<size_t>(ti) * (hidden >> 5);
        BlockQ8_1* hq = static_cast<BlockQ8_1*>(ws.h_q8) + static_cast<size_t>(ti) * top_k * (inter >> 5);
        float* yo = y_out + static_cast<size_t>(ti) * hidden;

        prefetch_cold_slabs_kernel<<<dim3(4, top_k, 1), 256, 0, stream>>>(
            0, top_k, te, tw, slab_ptrs,
            layer_sizes, ws.host_base, ws.host_end, ws.staging_base, ws.staging_stride, ws.effective_ptrs
        );
        unpack_cold_staging_to_fixed_kernel<<<dim3((total_rows + 255) / 256, top_k, 1), 256, 0, stream>>>(
            ws.effective_ptrs, ws.unpack_scratch, ws.unpack_stride, codebooks_lut, hidden, inter
        );
        moe_gate_up_swiglu_q8_fixed_kernel<<<dim3((inter + 31) / 32, top_k, 1), 256, smem_x, stream>>>(
            xq, ws.effective_ptrs, ws.unpack_scratch, ws.unpack_stride, hq, hidden, inter, top_k
        );
        moe_down_reduce_fixed_kernel<<<(hidden + 15) / 16, 256, 0, stream>>>(
            hq, te, tw, ws.effective_ptrs, ws.unpack_scratch, ws.unpack_stride, yo, hidden, inter, top_k, 1
        );
    }

    int rc = qwen4_shared_expert_add_ws(
        x, sh_gate_w, sh_gate_q6, sh_up_w, sh_up_q6, sh_down_w, sh_down_q6,
        sh_gate_inp, y_out, ws, t, hidden, inter, stream
    );
    return rc ? rc : check_cuda(cudaGetLastError());
}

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
) {
    if (!ws.x_q8 || !ws.h_q8 || !ws.y_tmp || inter > 512 || top_k > 8 || (hidden & 127) != 0 || (inter & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    qwen4_quantize_q8_1(x, ws.x_q8, hidden >> 5, 2, stream);
    auto* meta = reinterpret_cast<MoeUnionM2Meta*>(ws.y_tmp);
    moe_union_dedup_m2_kernel<<<1, 32, 0, stream>>>(top_experts, top_weights, meta, top_k);

    const size_t smem_x2 = static_cast<size_t>(2 * (hidden >> 5)) * sizeof(BlockQ8_1);
    moe_gate_up_swiglu_q8_fixed_m2_kernel<<<dim3((inter + 31) / 32, 2 * top_k, 1), 256, smem_x2, stream>>>(
        static_cast<const BlockQ8_1*>(ws.x_q8), meta, slab_ptrs,
        static_cast<BlockQ8_1*>(ws.h_q8), hidden, inter, top_k
    );
    moe_down_reduce_fixed_m2_kernel<<<(hidden + 15) / 16, 256, 0, stream>>>(
        static_cast<const BlockQ8_1*>(ws.h_q8), meta, slab_ptrs, y_out, hidden, inter, top_k
    );
    int rc = qwen4_shared_expert_add_ws(
        x, sh_gate_w, sh_gate_q6, sh_up_w, sh_up_q6, sh_down_w, sh_down_q6,
        sh_gate_inp, y_out, ws, 2, hidden, inter, stream
    );
    return rc ? rc : check_cuda(cudaGetLastError());
}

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
) {
    if (t <= 0) return 0;
    if (ws.x_q8 && ws.h_q8 && ws.unpack_scratch && ws.effective_ptrs && ws.staging_base && ws.all_slab_sizes && inter <= 512 && top_k <= 8 && (hidden & 127) == 0 && (inter & 127) == 0) {
        return qwen4_fixed_moe_fused_ws(
            x, top_experts, top_weights, slab_ptrs, codebooks_lut,
            sh_gate_w, sh_gate_q6, sh_up_w, sh_up_q6, sh_down_w, sh_down_q6,
            sh_gate_inp, y_out, ws, layer_idx, t, hidden, inter, top_k, stream
        );
    }
    const uint8_t** eff = (ws.staging_base && ws.all_slab_sizes && ws.effective_ptrs) ? ws.effective_ptrs : nullptr;
    if (eff && t == 1) {
        const uint32_t* layer_sizes = ws.all_slab_sizes + static_cast<size_t>(layer_idx) * ws.num_experts;
        prefetch_cold_slabs_kernel<<<dim3(4, top_k, 1), 256, 0, stream>>>(
            0, top_k, top_experts, top_weights, slab_ptrs,
            layer_sizes, ws.host_base, ws.host_end, ws.staging_base, ws.staging_stride, eff
        );
        dim3 g_gu((2 * inter + 31) / 32, top_k, 1);
        moe_gu_raw_kernel<<<g_gu, 32, static_cast<size_t>(hidden) * sizeof(float), stream>>>(
            x, top_experts, top_weights, slab_ptrs, eff, codebooks_lut,
            ws.h_act, hidden, inter, top_k
        );
        dim3 g_dn((hidden + 63) / 64, top_k, 1);
        moe_down_weighted_kernel<<<g_dn, 64, static_cast<size_t>(inter) * sizeof(float), stream>>>(
            ws.h_act, top_experts, top_weights, slab_ptrs, eff, codebooks_lut,
            ws.y_tmp, hidden, inter, top_k
        );
        dim3 g_red((hidden + 255) / 256, 1);
        moe_reduce_topk_kernel<<<g_red, 256, 0, stream>>>(ws.y_tmp, y_out, hidden, top_k, 1);
    } else {
        // Batched prefill (t > 1): single launch across ALL t tokens (8,192+ blocks saturating 66 SMs)!
        dim3 g_gu((2 * inter + 31) / 32, top_k, t);
        moe_gu_raw_kernel<<<g_gu, 32, static_cast<size_t>(hidden) * sizeof(float), stream>>>(
            x, top_experts, top_weights, slab_ptrs, nullptr, codebooks_lut,
            ws.h_act, hidden, inter, top_k
        );
        dim3 g_dn((hidden + 63) / 64, top_k, t);
        moe_down_weighted_kernel<<<g_dn, 64, static_cast<size_t>(inter) * sizeof(float), stream>>>(
            ws.h_act, top_experts, top_weights, slab_ptrs, nullptr, codebooks_lut,
            ws.y_tmp, hidden, inter, top_k
        );
        dim3 g_red((hidden + 255) / 256, t);
        moe_reduce_topk_kernel<<<g_red, 256, 0, stream>>>(ws.y_tmp, y_out, hidden, top_k, 1);
    }

    int rc = qwen4_shared_expert_add_ws(
        x, sh_gate_w, sh_gate_q6, sh_up_w, sh_up_q6, sh_down_w, sh_down_q6,
        sh_gate_inp, y_out, ws, t, hidden, inter, stream
    );
    return rc ? rc : check_cuda(cudaGetLastError());
}

int qwen4_huff_decode_matrix_i8(
    const uint8_t* huff_bytes,
    const uint8_t* sign_bytes,
    const uint8_t* lut_128,
    const uint32_t* row_huff_offs,
    const uint32_t* row_sign_offs,
    int8_t* out_i8,
    int rows,
    int cols,
    int codec,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return 0;
    huff_decode_matrix_i8_kernel<<<(rows + 63) / 64, 64, 0, stream>>>(
        huff_bytes, sign_bytes, lut_128, row_huff_offs, row_sign_offs,
        out_i8, rows, cols, codec
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_lora_multi_add_f16(
    const float* x,
    float* y,
    const Qwen4LoraSlot* slots_host,
    int active_count,
    int t,
    int in_dim,
    int out_dim,
    cudaStream_t stream
) {
    if (t <= 0 || active_count <= 0) return 0;
    if (active_count > 4 || !slots_host) return cudaErrorInvalidValue;
    for (int i = 0; i < active_count; ++i) if (slots_host[i].rank > 64) return cudaErrorInvalidValue;
    LoraParamsPack pack{};
    for (int i = 0; i < active_count; ++i) pack.slots[i] = slots_host[i];
    lora_multi_add_kernel_f16<<<t, 256, 0, stream>>>(x, y, pack, active_count, in_dim, out_dim);
    return check_cuda(cudaGetLastError());
}

int qwen4_promoe_compute_subset_ws(
    Qwen4ProMoESubsetIo io,
    Qwen4MoeWorkspace ws,
    Qwen4ProMoESubsetParams params,
    cudaStream_t stream
) {
    if (params.top_k <= 0 || params.top_k > 8 || params.inter > 512 ||
        (params.hidden & 127) != 0 || (params.inter & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    if (!ws.x_q8 || !ws.h_q8 || !io.eff_ptrs || !io.y_out) {
        return cudaErrorInvalidValue;
    }
    if (params.slot_mask == 0u) {
        if (params.overwrite) {
            return check_cuda(cudaMemsetAsync(io.y_out, 0, static_cast<size_t>(params.hidden) * sizeof(float), stream));
        }
        return 0;
    }
    if (params.quantize_x) {
        int rc = qwen4_quantize_q8_1(io.x, ws.x_q8, params.hidden >> 5, 1, stream);
        if (rc) return rc;
    }
    if (params.unpack_first && ws.unpack_scratch && ws.unpack_stride > 0 && io.codebooks_lut) {
        const int total_rows = 2 * params.inter + params.hidden;
        unpack_cold_staging_masked_kernel<<<dim3((total_rows + 255) / 256, params.top_k, 1), 256, 0, stream>>>(
            io.eff_ptrs, ws.unpack_scratch, ws.unpack_stride, io.codebooks_lut,
            params.slot_mask, params.hidden, params.inter
        );
    }
    const size_t smem_x = static_cast<size_t>(params.hidden >> 5) * sizeof(BlockQ8_1);
    moe_gate_up_swiglu_q8_fixed_kernel<<<dim3((params.inter + 31) / 32, params.top_k, 1), 256, smem_x, stream>>>(
        static_cast<const BlockQ8_1*>(ws.x_q8), io.eff_ptrs, ws.unpack_scratch, ws.unpack_stride,
        static_cast<BlockQ8_1*>(ws.h_q8), params.hidden, params.inter, params.top_k, params.slot_mask
    );
    moe_down_reduce_fixed_kernel<<<(params.hidden + 15) / 16, 256, 0, stream>>>(
        static_cast<const BlockQ8_1*>(ws.h_q8), nullptr, io.top_weights, io.eff_ptrs,
        ws.unpack_scratch, ws.unpack_stride, io.y_out, params.hidden, params.inter,
        params.top_k, params.overwrite, params.slot_mask
    );
    return check_cuda(cudaGetLastError());
}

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
) {
    if (num_experts < 1 || num_experts > 256 || top_k < 1 || top_k > 8 ||
        m < 1 || m > 3 || k_lru < 1 || k_lru > 8 || hot < 0) return cudaErrorInvalidValue;
    game_resolve_routes_kernel<<<1, 256, 0, stream>>>(
        state, request, done, ids, slots, original, resolved,
        layer, num_experts, hot, k_lru, m, top_k, timeout_ns
    );
    return check_cuda(cudaGetLastError());
}

}  // extern "C"
