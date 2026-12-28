#include "qwen4_text_kernels.cuh"
#include "qwen4_moe_kernels.cuh"
#include "qwen4_dma_kernels.cuh"
#include "qwen4_common.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <vector>

using namespace qwen4;

namespace {

inline int check_cuda(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// ---------- Ultra-Fast Multi-SM HC-4 Pre-Mix (Fused Combine+Norm+Q8_1 + Q6_K __dp4a!) ----------
// Grid = (hc=4, t), Block = 512 -> 4 SMs run all 4 streams in parallel!
// When `do_combine != 0`, fuses `res_hc += (prev_block_out + steer) * (2*sigmoid(prev_inject))`
// into the exact same pass (eliminates 80 kernel launches & 2.5 MiB DRAM round-trip!).
__global__ void hc_combine_norm_4streams_q8_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ prev_block_out,
    const float* __restrict__ prev_inject,
    const float* __restrict__ prev_steer_delta,
    const Qwen4StepParams* __restrict__ sp,
    const float* __restrict__ hc_norm,
    float* __restrict__ scratch_xn,
    BlockQ8_1* __restrict__ scratch_xn_q8,
    int hc,
    int d,
    float eps,
    int do_combine
) {
    extern __shared__ float rbuf[];
    const int c = blockIdx.x;
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const size_t stream_off = (static_cast<size_t>(ti) * hc + c) * d;
    float* xc = res_hc + stream_off;
    const float* wc = hc_norm + c * d;
    float* xnc = scratch_xn + stream_off;

    const float sc = do_combine
        ? (2.0f * sigmoidf_safe(__ldg(&prev_inject[static_cast<size_t>(ti) * hc + c])))
        : 0.0f;
    const bool use_steer = do_combine && sp && sp->steer_enabled && prev_steer_delta != nullptr;
    const float* bo = do_combine ? (prev_block_out + static_cast<size_t>(ti) * d) : nullptr;

    float sum_sq = 0.0f;
    if (d <= 2048 && (d & 3) == 0 && (reinterpret_cast<uintptr_t>(xc) & 15u) == 0u) {
        __shared__ float s_xn[2048];
        float4* x4 = reinterpret_cast<float4*>(xc);
        const float4* bo4 = reinterpret_cast<const float4*>(bo);
        const float4* st4 = reinterpret_cast<const float4*>(prev_steer_delta);
        const float4* w4 = reinterpret_cast<const float4*>(wc);
        float4* xn4 = reinterpret_cast<float4*>(xnc);
        float4* sxn4 = reinterpret_cast<float4*>(s_xn);
        const int n4 = d >> 2;
        if (n4 == blockDim.x) {
            // Exact 1 float4/thread fast path (d=2048, block=512): ZERO global re-reads!
            float4 v = x4[tid];
            if (do_combine) {
                float4 b = __ldg(&bo4[tid]);
                if (use_steer) {
                    float4 st = __ldg(&st4[tid]);
                    b.x += st.x; b.y += st.y; b.z += st.z; b.w += st.w;
                }
                v.x = fmaf(b.x, sc, v.x);
                v.y = fmaf(b.y, sc, v.y);
                v.z = fmaf(b.z, sc, v.z);
                v.w = fmaf(b.w, sc, v.w);
                x4[tid] = v;
            }
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
            float total_sq = block_reduce_sum(sum_sq, rbuf, tid, blockDim.x);
            float inv_rms = rsqrtf(total_sq / static_cast<float>(d) + eps);
            float4 wv = __ldg(&w4[tid]);
            float4 xv = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y, v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
            xn4[tid] = xv;
            if (scratch_xn_q8 != nullptr && (d & 31) == 0) {
                sxn4[tid] = xv;
                __syncthreads();
                const int nb_d = d >> 5;
                BlockQ8_1* dst_q8 = scratch_xn_q8 + (static_cast<size_t>(ti) * hc + c) * nb_d;
                for (int blk = wid; blk < nb_d; blk += n_warps) {
                    quantize_q8_1_one_warp(s_xn + blk * 32, &dst_q8[blk], lane);
                }
            }
            return;
        }
        if (do_combine) {
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 v = x4[i];
                float4 b = __ldg(&bo4[i]);
                if (use_steer) {
                    float4 st = __ldg(&st4[i]);
                    b.x += st.x; b.y += st.y; b.z += st.z; b.w += st.w;
                }
                v.x = fmaf(b.x, sc, v.x);
                v.y = fmaf(b.y, sc, v.y);
                v.z = fmaf(b.z, sc, v.z);
                v.w = fmaf(b.w, sc, v.w);
                x4[i] = v;
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
            }
        } else {
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 v = x4[i];
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
            }
        }
        float total_sq = block_reduce_sum(sum_sq, rbuf, tid, blockDim.x);
        float inv_rms = rsqrtf(total_sq / static_cast<float>(d) + eps);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = x4[i];
            float4 wv = __ldg(&w4[i]);
            xn4[i] = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y, v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
        }
    } else {
        if (do_combine) {
            for (int i = tid; i < d; i += blockDim.x) {
                float cur = __ldg(&bo[i]);
                if (use_steer) cur += __ldg(&prev_steer_delta[i]);
                float v = fmaf(cur, sc, xc[i]);
                xc[i] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
        } else {
            for (int i = tid; i < d; i += blockDim.x) {
                float v = xc[i];
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        float total_sq = block_reduce_sum(sum_sq, rbuf, tid, blockDim.x);
        float inv_rms = rsqrtf(total_sq / static_cast<float>(d) + eps);
        for (int i = tid; i < d; i += blockDim.x) {
            xnc[i] = xc[i] * inv_rms * __ldg(&wc[i]);
        }
    }

    if (scratch_xn_q8 != nullptr && (d & 31) == 0) {
        __syncthreads();
        const int nb_d = d >> 5;
        BlockQ8_1* dst_q8 = scratch_xn_q8 + (static_cast<size_t>(ti) * hc + c) * nb_d;
        for (int blk = wid; blk < nb_d; blk += n_warps) {
            quantize_q8_1_one_warp(xnc + blk * 32, &dst_q8[blk], lane);
        }
    }
}

// Fused HC down (Q6_K __dp4a, 1 warp/row = 4 concurrent Q6_K blocks in flight!)
// + FP16 w_inject (4 extra CTAs) in ONE launch saturating 66 SMs!
// Grid = ((hc_lr + 3) / 4 + (has_inject ? hc : 0), t), Block = 128 (4 warps)
__global__ void hc_down_and_inject_q6k_q8_kernel(
    const uint8_t* __restrict__ w_down_q6k,
    const __half* __restrict__ w_inject_f16,
    const float* __restrict__ xn,
    const BlockQ8_1* __restrict__ xn_q8,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int hc,
    int d,
    int hc_lr
) {
    extern __shared__ BlockQ8_1 s_xn_q8[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int hc_dim = hc * d;
    const int down_blocks = hc_lr;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if (blockIdx.x >= down_blocks) {
        // Compute inject[c] = (w_inject_f16[c] . xn) * inv_hc across 128 threads
        __shared__ float rbuf[32];
        const int c = blockIdx.x - down_blocks;
        if (c >= hc || !w_inject_f16 || !inject_out) return;
        const __half* wr = w_inject_f16 + static_cast<size_t>(c) * hc_dim;
        const float* xr = xn + static_cast<size_t>(ti) * hc_dim;
        float acc = 0.0f;
        if ((hc_dim & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
            const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            const int n8 = hc_dim >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                uint4 raw = __ldg(&wr8[i]);
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                float4 x0 = __ldg(&x4[i * 2]);
                float4 x1 = __ldg(&x4[i * 2 + 1]);
                float2 w0 = __half22float2(h2[0]);
                float2 w1 = __half22float2(h2[1]);
                float2 w2 = __half22float2(h2[2]);
                float2 w3 = __half22float2(h2[3]);
                acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
                acc = fmaf(w1.x, x0.z, acc); acc = fmaf(w1.y, x0.w, acc);
                acc = fmaf(w2.x, x1.x, acc); acc = fmaf(w2.y, x1.y, acc);
                acc = fmaf(w3.x, x1.z, acc); acc = fmaf(w3.y, x1.w, acc);
            }
        } else {
            for (int i = tid; i < hc_dim; i += blockDim.x) {
                acc = fmaf(__half2float(__ldg(&wr[i])), __ldg(&xr[i]), acc);
            }
        }
        float total = block_reduce_sum(acc, rbuf, tid, blockDim.x);
        if (tid == 0) inject_out[static_cast<size_t>(ti) * hc + c] = total * inv_hc;
        return;
    }

    const int n_blocks = hc_dim >> 8;
    const int nb_q8 = n_blocks << 3;
    const BlockQ8_1* xn_base = xn_q8 + static_cast<size_t>(ti) * nb_q8;

    // 1 CTA (4 warps = 128 threads) per row -> 256 CTAs (16 warps/SM on 66 SMs!).
    // b = wid + grp4 * 4 => warps 0,2 are ALWAYS even (ALIGN_MODE=1), warps 1,3 ALWAYS odd (ALIGN_MODE=2)!
    const int r = blockIdx.x;
    if (r >= hc_lr) return;
    const int lane8 = lane & 7;
    const int grp4 = lane >> 3; // 0..3
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    const uint8_t* w_row = w_down_q6k + static_cast<size_t>(r) * row_bytes;
    float acc[1] = {0.0f};
    if ((wid & 1) == 0) {
        for (int b = wid + (grp4 << 2); b < n_blocks; b += 16) {
            q6k_block_dot_q8_1_subwarp8_a<1, 1>(
                w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                xn_base + (b << 3), 0, lane8, acc
            );
        }
    } else {
        for (int b = wid + (grp4 << 2); b < n_blocks; b += 16) {
            q6k_block_dot_q8_1_subwarp8_a<1, 2>(
                w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                xn_base + (b << 3), 0, lane8, acc
            );
        }
    }
    float v = warp_reduce_sum(acc[0]);
    __shared__ float s_w[4];
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float sum = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        lo_out[static_cast<size_t>(ti) * hc_lr + r] = siluf(sum * inv_hc);
    }
}

// True M=2 dual-row HC down (Q6_K __dp4a) + FP16 w_inject: loads weights ONCE from HBM!
__global__ void hc_down_and_inject_q6k_q8_m2_kernel(
    const uint8_t* __restrict__ w_down_q6k,
    const __half* __restrict__ w_inject_f16,
    const float* __restrict__ xn,
    const BlockQ8_1* __restrict__ xn_q8,
    float* __restrict__ lo_out,
    float* __restrict__ inject_out,
    int hc,
    int d,
    int hc_lr
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int hc_dim = hc * d;
    const int down_blocks = hc_lr;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if (blockIdx.x >= down_blocks) {
        __shared__ float rbuf[32];
        const int c = blockIdx.x - down_blocks;
        if (c >= hc || !w_inject_f16 || !inject_out) return;
        const __half* wr = w_inject_f16 + static_cast<size_t>(c) * hc_dim;
        const float* xr0 = xn;
        const float* xr1 = xn + hc_dim;
        float acc0 = 0.0f, acc1 = 0.0f;
        if ((hc_dim & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
            const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
            const float4* x04 = reinterpret_cast<const float4*>(xr0);
            const float4* x14 = reinterpret_cast<const float4*>(xr1);
            const int n8 = hc_dim >> 3;
            for (int i = tid; i < n8; i += blockDim.x) {
                uint4 raw = __ldg(&wr8[i]);
                const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
                float2 w0 = __half22float2(h2[0]);
                float2 w1 = __half22float2(h2[1]);
                float2 w2 = __half22float2(h2[2]);
                float2 w3 = __half22float2(h2[3]);
                float4 a0 = __ldg(&x04[i * 2]), a1 = __ldg(&x04[i * 2 + 1]);
                float4 b0 = __ldg(&x14[i * 2]), b1 = __ldg(&x14[i * 2 + 1]);
                acc0 = fmaf(w0.x, a0.x, acc0); acc0 = fmaf(w0.y, a0.y, acc0);
                acc0 = fmaf(w1.x, a0.z, acc0); acc0 = fmaf(w1.y, a0.w, acc0);
                acc0 = fmaf(w2.x, a1.x, acc0); acc0 = fmaf(w2.y, a1.y, acc0);
                acc0 = fmaf(w3.x, a1.z, acc0); acc0 = fmaf(w3.y, a1.w, acc0);
                acc1 = fmaf(w0.x, b0.x, acc1); acc1 = fmaf(w0.y, b0.y, acc1);
                acc1 = fmaf(w1.x, b0.z, acc1); acc1 = fmaf(w1.y, b0.w, acc1);
                acc1 = fmaf(w2.x, b1.x, acc1); acc1 = fmaf(w2.y, b1.y, acc1);
                acc1 = fmaf(w3.x, b1.z, acc1); acc1 = fmaf(w3.y, b1.w, acc1);
            }
        } else {
            for (int i = tid; i < hc_dim; i += blockDim.x) {
                float wv = __half2float(__ldg(&wr[i]));
                acc0 = fmaf(wv, __ldg(&xr0[i]), acc0);
                acc1 = fmaf(wv, __ldg(&xr1[i]), acc1);
            }
        }
        float t0 = block_reduce_sum(acc0, rbuf, tid, blockDim.x);
        float t1 = block_reduce_sum(acc1, rbuf, tid, blockDim.x);
        if (tid == 0) {
            inject_out[c] = t0 * inv_hc;
            inject_out[hc + c] = t1 * inv_hc;
        }
        return;
    }

    const int n_blocks = hc_dim >> 8;
    const int nb_q8 = n_blocks << 3;
    const int r = blockIdx.x;
    if (r >= hc_lr) return;
    const int lane8 = lane & 7;
    const int grp4 = lane >> 3;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    const uint8_t* w_row = w_down_q6k + static_cast<size_t>(r) * row_bytes;
    float acc[2] = {0.0f, 0.0f};
    if ((wid & 1) == 0) {
        for (int b = wid + (grp4 << 2); b < n_blocks; b += 16) {
            q6k_block_dot_q8_1_subwarp8_a<2, 1>(
                w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                xn_q8 + (b << 3), nb_q8, lane8, acc
            );
        }
    } else {
        for (int b = wid + (grp4 << 2); b < n_blocks; b += 16) {
            q6k_block_dot_q8_1_subwarp8_a<2, 2>(
                w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                xn_q8 + (b << 3), nb_q8, lane8, acc
            );
        }
    }
    float v0 = warp_reduce_sum(acc[0]);
    float v1 = warp_reduce_sum(acc[1]);
    __shared__ float s_w0[4];
    __shared__ float s_w1[4];
    if (lane == 0) { s_w0[wid] = v0; s_w1[wid] = v1; }
    __syncthreads();
    if (tid == 0) {
        lo_out[r] = siluf((s_w0[0] + s_w0[1] + s_w0[2] + s_w0[3]) * inv_hc);
        lo_out[hc_lr + r] = siluf((s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3]) * inv_hc);
    }
}

template <bool ALIGN4>
__device__ __forceinline__ float hc_up_q6k_blk_f32(
    const uint8_t* blk,
    const float* xb,
    int lane8,
    int is_idx,
    int l_off
) {
    const float dd = f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk + 208)));
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(blk + 192) + is_idx;
    float hsum = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_base = blk + half * 64 + l_off;
        const uint8_t* qh_base = blk + 128 + half * 32 + l_off;
        uint32_t ql0, ql1, qh0;
        if constexpr (ALIGN4) {
            ql0 = __ldg(reinterpret_cast<const uint32_t*>(ql_base));
            ql1 = __ldg(reinterpret_cast<const uint32_t*>(ql_base + 32));
            qh0 = __ldg(reinterpret_cast<const uint32_t*>(qh_base));
        } else {
            ql0 = load_u32_a2(ql_base);
            ql1 = load_u32_a2(ql_base + 32);
            qh0 = load_u32_a2(qh_base);
        }
        const int8_t* sh = sc_ptr + half * 8;
        const float sc0 = static_cast<float>(__ldg(sh));
        const float sc1 = static_cast<float>(__ldg(sh + 2));
        const float sc2 = static_cast<float>(__ldg(sh + 4));
        const float sc3 = static_cast<float>(__ldg(sh + 6));
        const int s0 = q6k_u6_to_s8x4((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4));
        const int s1 = q6k_u6_to_s8x4((ql1 & 0x0F0F0F0Fu) | ((qh0 & 0x0C0C0C0Cu) << 2));
        const int s2 = q6k_u6_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
        const int s3 = q6k_u6_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0xC0C0C0C0u) >> 2));
        const float* xh = xb + half * 128 + l_off;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w0 = sc0 * static_cast<float>(static_cast<int8_t>(s0 >> (8 * k)));
            const float w1 = sc1 * static_cast<float>(static_cast<int8_t>(s1 >> (8 * k)));
            const float w2 = sc2 * static_cast<float>(static_cast<int8_t>(s2 >> (8 * k)));
            const float w3 = sc3 * static_cast<float>(static_cast<int8_t>(s3 >> (8 * k)));
            hsum = fmaf(w0, xh[k], hsum);
            hsum = fmaf(w1, xh[32 + k], hsum);
            hsum = fmaf(w2, xh[64 + k], hsum);
            hsum = fmaf(w3, xh[96 + k], hsum);
        }
    }
    return dd * hsum;
}

template <bool ALIGN4>
__device__ __forceinline__ void hc_up_q6k_blk_f32_m2(
    const uint8_t* blk,
    const float* xb0,
    const float* xb1,
    int is_idx,
    int l_off,
    float& acc0,
    float& acc1
) {
    const float dd = f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk + 208)));
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(blk + 192) + is_idx;
    float hsum0 = 0.0f, hsum1 = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_base = blk + half * 64 + l_off;
        const uint8_t* qh_base = blk + 128 + half * 32 + l_off;
        uint32_t ql0, ql1, qh0;
        if constexpr (ALIGN4) {
            ql0 = __ldg(reinterpret_cast<const uint32_t*>(ql_base));
            ql1 = __ldg(reinterpret_cast<const uint32_t*>(ql_base + 32));
            qh0 = __ldg(reinterpret_cast<const uint32_t*>(qh_base));
        } else {
            ql0 = load_u32_a2(ql_base);
            ql1 = load_u32_a2(ql_base + 32);
            qh0 = load_u32_a2(qh_base);
        }
        const int8_t* sh = sc_ptr + half * 8;
        const float sc0 = static_cast<float>(__ldg(sh));
        const float sc1 = static_cast<float>(__ldg(sh + 2));
        const float sc2 = static_cast<float>(__ldg(sh + 4));
        const float sc3 = static_cast<float>(__ldg(sh + 6));
        const int s0 = q6k_u6_to_s8x4((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4));
        const int s1 = q6k_u6_to_s8x4((ql1 & 0x0F0F0F0Fu) | ((qh0 & 0x0C0C0C0Cu) << 2));
        const int s2 = q6k_u6_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
        const int s3 = q6k_u6_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0xC0C0C0C0u) >> 2));
        const float* xh0 = xb0 + half * 128 + l_off;
        const float* xh1 = xb1 + half * 128 + l_off;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w0 = sc0 * static_cast<float>(static_cast<int8_t>(s0 >> (8 * k)));
            const float w1 = sc1 * static_cast<float>(static_cast<int8_t>(s1 >> (8 * k)));
            const float w2 = sc2 * static_cast<float>(static_cast<int8_t>(s2 >> (8 * k)));
            const float w3 = sc3 * static_cast<float>(static_cast<int8_t>(s3 >> (8 * k)));
            hsum0 = fmaf(w0, xh0[k], hsum0);
            hsum0 = fmaf(w1, xh0[32 + k], hsum0);
            hsum0 = fmaf(w2, xh0[64 + k], hsum0);
            hsum0 = fmaf(w3, xh0[96 + k], hsum0);
            hsum1 = fmaf(w0, xh1[k], hsum1);
            hsum1 = fmaf(w1, xh1[32 + k], hsum1);
            hsum1 = fmaf(w2, xh1[64 + k], hsum1);
            hsum1 = fmaf(w3, xh1[96 + k], hsum1);
        }
    }
    acc0 = fmaf(dd, hsum0, acc0);
    acc1 = fmaf(dd, hsum1, acc1);
}

// Each warp handles the four residual streams for one output channel.
// Partition by stream, with the original eight-lane dots and FP32 gate order.
template <int M>
__global__ void hc_up_gate_mix_q6k_q8_kernel(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ out, int d, int rank
) {
    extern __shared__ float inputs[];
    const int tid = threadIdx.x;
    const int first = blockIdx.y * M;
    for (int i = tid; i < M * rank; i += blockDim.x)
        inputs[i] = __ldg(lo + first * rank + i);
    __syncthreads();
    const int i = (blockIdx.x * blockDim.x + tid) >> 5;
    if (i >= d) return;
    const int lane = tid & 7;
    const int c = (tid >> 3) & 3;
    const int blocks = rank >> 8;
    const auto* row = weights + size_t(c * d + i) * blocks * Q6_K_BLOCK_BYTES;
    float sums[M] = {};
    for (int b = 0; b < blocks; ++b) {
        const auto* block = row + b * Q6_K_BLOCK_BYTES;
        const float* x = inputs + b * 256;
        if constexpr (M == 2) {
            if ((uintptr_t(block) & 3u) == 0) {
                hc_up_q6k_blk_f32_m2<true>(block, x, x + rank, lane / 4, lane * 4, sums[0], sums[1]);
            } else {
                hc_up_q6k_blk_f32_m2<false>(block, x, x + rank, lane / 4, lane * 4, sums[0], sums[1]);
            }
        } else {
            if ((uintptr_t(block) & 3u) == 0) {
                sums[0] += hc_up_q6k_blk_f32<true>(block, x, lane, lane / 4, lane * 4);
            } else {
                sums[0] += hc_up_q6k_blk_f32<false>(block, x, lane, lane / 4, lane * 4);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float g = subwarp8_reduce_sum(sums[t]);
        const float g0 = __shfl_sync(0xffffffffu, g, 0);
        const float g1 = __shfl_sync(0xffffffffu, g, 8);
        const float g2 = __shfl_sync(0xffffffffu, g, 16);
        const float g3 = __shfl_sync(0xffffffffu, g, 24);
        if ((tid & 31) == 0) {
            const float* x = xn + (first + t) * 4 * d + i;
            out[(first + t) * d + i] = (x[0] * sigmoidf_safe(g0)
                + x[d] * sigmoidf_safe(g1)
                + x[2 * d] * sigmoidf_safe(g2)
                + x[3 * d] * sigmoidf_safe(g3)) * 0.25f;
        }
    }
}

// Other stream counts use the original per-channel dot traversal.
template <int M>
__global__ void hc_up_variable_q6k_kernel(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ out, int hc, int d, int rank
) {
    extern __shared__ float inputs[];
    const int first = blockIdx.y * M;
    const int tid = threadIdx.x;
    for (int i = tid; i < M * rank; i += blockDim.x)
        inputs[i] = __ldg(lo + first * rank + i);
    __syncthreads();
    const int i = (blockIdx.x * blockDim.x + tid) >> 3;
    const unsigned active = __ballot_sync(0xffffffffu, i < d);
    if (i >= d) return;
    const int lane = tid & 7;
    const int blocks = rank >> 8;
    float mixed[M] = {};
    for (int c = 0; c < hc; ++c) {
        const auto* row = weights + size_t(c * d + i) * blocks * Q6_K_BLOCK_BYTES;
        float acc[M] = {};
        for (int b = 0; b < blocks; ++b) {
            for (int k = lane; k < 256; k += 8) {
                const float value = dequant_q6_k_elem(row + b * Q6_K_BLOCK_BYTES, k);
                #pragma unroll
                for (int t = 0; t < M; ++t)
                    acc[t] = fmaf(value, inputs[t * rank + b * 256 + k], acc[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float gate = subwarp8_reduce_sum_mask(active, acc[t]);
            if (lane == 0) mixed[t] += xn[((first + t) * hc + c) * d + i] * sigmoidf_safe(gate);
        }
    }
    if (lane == 0) {
        const float inv = 1.0f / float(hc);
        #pragma unroll
        for (int t = 0; t < M; ++t) out[(first + t) * d + i] = mixed[t] * inv;
    }
}

// ---------- Ultra-Fast Fused GDN Kernels (Q8_1 QKVZAB + Conv+L2Norm + Split-dv d=128 + NormGateQ8) ----------
__global__ __launch_bounds__(128, 8)
void gdn_qkvzab_proj_q8_kernel(
    const float* __restrict__ x,
    const BlockQ8_1* __restrict__ x_q8,
    const void* __restrict__ w_qkv, int qkv_q6,
    const void* __restrict__ w_z,   int z_q6,
    const void* __restrict__ w_a,   int a_q6,
    const void* __restrict__ w_b,   int b_q6,
    float* __restrict__ qkv_out,
    float* __restrict__ z_out,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    int hidden,
    int c_dim,
    int v_dim,
    int nv
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int nb_q8 = hidden >> 5;
    const int n_blocks = hidden >> 8;

    if (x_q8 != nullptr) {
        const int* src_i = reinterpret_cast<const int*>(x_q8 + static_cast<size_t>(ti) * nb_q8);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x + static_cast<size_t>(ti) * hidden, s_x_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const int total_rows = c_dim + v_dim + 2 * nv;
    const int r = blockIdx.x * 16 + sub_id;
    if (r >= total_rows) return;

    const void* w_ptr = nullptr;
    int is_q6 = 0;
    int local_r = 0;
    float* dst = nullptr;
    if (r < c_dim) {
        w_ptr = w_qkv; is_q6 = qkv_q6; local_r = r; dst = qkv_out + static_cast<size_t>(ti) * c_dim + r;
    } else if (r < c_dim + v_dim) {
        w_ptr = w_z; is_q6 = z_q6; local_r = r - c_dim; dst = z_out + static_cast<size_t>(ti) * v_dim + local_r;
    } else if (r < c_dim + v_dim + nv) {
        w_ptr = w_a; is_q6 = a_q6; local_r = r - c_dim - v_dim; dst = a_out + static_cast<size_t>(ti) * nv + local_r;
    } else {
        w_ptr = w_b; is_q6 = b_q6; local_r = r - c_dim - v_dim - nv; dst = b_out + static_cast<size_t>(ti) * nv + local_r;
    }

    if (is_q6) {
        const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
        const uint8_t* w_row = static_cast<const uint8_t*>(w_ptr) + static_cast<size_t>(local_r) * row_bytes;
        float v = q6k_row_dot_q8_1_subwarp8(w_row, s_x_q8, n_blocks, lane8);
        if (lane8 == 0) *dst = v;
    } else {
        const float* xt = x + static_cast<size_t>(ti) * hidden;
        const float* w_row = static_cast<const float*>(w_ptr) + static_cast<size_t>(local_r) * hidden;
        float acc = 0.0f;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(xt);
        const int n4 = hidden >> 2;
        for (int k = lane8; k < n4; k += 8) {
            float4 wv = __ldg(&w4[k]);
            float4 xv = __ldg(&x4[k]);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
        float v = subwarp8_reduce_sum(acc);
        if (lane8 == 0) *dst = v;
    }
}

// True M=2 dual-row GDN QKVZAB projection: loads w_qkv, w_z, w_a, w_b ONCE from HBM!
__global__ __launch_bounds__(128, 8)
void gdn_qkvzab_proj_q8_m2_kernel(
    const float* __restrict__ x,
    const BlockQ8_1* __restrict__ x_q8,
    const void* __restrict__ w_qkv, int qkv_q6,
    const void* __restrict__ w_z,   int z_q6,
    const void* __restrict__ w_a,   int a_q6,
    const void* __restrict__ w_b,   int b_q6,
    float* __restrict__ qkv_out,
    float* __restrict__ z_out,
    float* __restrict__ a_out,
    float* __restrict__ b_out,
    int hidden,
    int c_dim,
    int v_dim,
    int nv
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int nb_q8 = hidden >> 5;
    const int n_blocks = hidden >> 8;

    if (x_q8 != nullptr) {
        const int* src_i = reinterpret_cast<const int*>(x_q8);
        int* dst_i = reinterpret_cast<int*>(s_x_q8);
        const int total_ints = 2 * nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
        for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    } else {
        quantize_q8_1_cta(x, s_x_q8, nb_q8, tid, blockDim.x);
        quantize_q8_1_cta(x + hidden, s_x_q8 + nb_q8, nb_q8, tid, blockDim.x);
    }
    __syncthreads();

    const int total_rows = c_dim + v_dim + 2 * nv;
    const int r = blockIdx.x * 16 + sub_id;
    if (r >= total_rows) return;

    const void* w_ptr = nullptr;
    int is_q6 = 0;
    int local_r = 0;
    float* dst0 = nullptr;
    float* dst1 = nullptr;
    if (r < c_dim) {
        w_ptr = w_qkv; is_q6 = qkv_q6; local_r = r; dst0 = qkv_out + r; dst1 = qkv_out + c_dim + r;
    } else if (r < c_dim + v_dim) {
        w_ptr = w_z; is_q6 = z_q6; local_r = r - c_dim; dst0 = z_out + local_r; dst1 = z_out + v_dim + local_r;
    } else if (r < c_dim + v_dim + nv) {
        w_ptr = w_a; is_q6 = a_q6; local_r = r - c_dim - v_dim; dst0 = a_out + local_r; dst1 = a_out + nv + local_r;
    } else {
        w_ptr = w_b; is_q6 = b_q6; local_r = r - c_dim - v_dim - nv; dst0 = b_out + local_r; dst1 = b_out + nv + local_r;
    }

    if (is_q6) {
        const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
        const uint8_t* w_row = static_cast<const uint8_t*>(w_ptr) + static_cast<size_t>(local_r) * row_bytes;
        float acc[2] = {0.0f, 0.0f};
        if ((n_blocks & 1) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
            for (int b = 0; b < n_blocks; b += 2) {
                q6k_block_dot_q8_1_subwarp8_a<2, 1>(w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, s_x_q8 + (b << 3), nb_q8, lane8, acc);
                q6k_block_dot_q8_1_subwarp8_a<2, 2>(w_row + static_cast<size_t>(b + 1) * Q6_K_BLOCK_BYTES, s_x_q8 + ((b + 1) << 3), nb_q8, lane8, acc);
            }
        } else {
            for (int b = 0; b < n_blocks; ++b) {
                q6k_block_dot_q8_1_subwarp8<2>(w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES, s_x_q8 + (b << 3), nb_q8, lane8, acc);
            }
        }
        float v0 = subwarp8_reduce_sum(acc[0]);
        float v1 = subwarp8_reduce_sum(acc[1]);
        if (lane8 == 0) { *dst0 = v0; *dst1 = v1; }
    } else {
        const float* w_row = static_cast<const float*>(w_ptr) + static_cast<size_t>(local_r) * hidden;
        float acc0 = 0.0f, acc1 = 0.0f;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x04 = reinterpret_cast<const float4*>(x);
        const float4* x14 = reinterpret_cast<const float4*>(x + hidden);
        const int n4 = hidden >> 2;
        for (int k = lane8; k < n4; k += 8) {
            float4 wv = __ldg(&w4[k]);
            float4 a = __ldg(&x04[k]);
            float4 b = __ldg(&x14[k]);
            acc0 = fmaf(wv.x, a.x, acc0); acc0 = fmaf(wv.y, a.y, acc0);
            acc0 = fmaf(wv.z, a.z, acc0); acc0 = fmaf(wv.w, a.w, acc0);
            acc1 = fmaf(wv.x, b.x, acc1); acc1 = fmaf(wv.y, b.y, acc1);
            acc1 = fmaf(wv.z, b.z, acc1); acc1 = fmaf(wv.w, b.w, acc1);
        }
        float v0 = subwarp8_reduce_sum(acc0);
        float v1 = subwarp8_reduce_sum(acc1);
        if (lane8 == 0) { *dst0 = v0; *dst1 = v1; }
    }
}

// Fused conv1d + SiLU + L2-norm QK across 64 CTAs (2*nk + nv heads, 128 threads/CTA = d=128).
// 100% race-free for ANY t >= 1!
__global__ void gdn_conv_silu_l2norm_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_out,
    int t,
    int c_dim,
    int nk,
    int d,
    float eps
) {
    __shared__ float rbuf[32];
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int ch = head * d + tid;
    if (ch >= c_dim) return;

    const float* cw = conv1d_w + static_cast<size_t>(ch) * 4;
    float* st = conv_state + static_cast<size_t>(ch) * 3;
    const float w0 = __ldg(&cw[0]), w1 = __ldg(&cw[1]), w2 = __ldg(&cw[2]), w3 = __ldg(&cw[3]);
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const bool is_qk = (head < 2 * nk);

    for (int ti = 0; ti < t; ++ti) {
        float x_cur = __ldg(&qkv[static_cast<size_t>(ti) * c_dim + ch]);
        float val = siluf(fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x_cur * w3))));
        s0 = s1; s1 = s2; s2 = x_cur;
        if (is_qk) {
            float sq = block_reduce_sum(val * val, rbuf, tid, d);
            val *= rsqrtf(sq + eps);
        }
        conv_out[static_cast<size_t>(ti) * c_dim + ch] = val;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

// Split-dv d=128 Delta Rule recurrence:
//   Grid = (nv=32, 4) = 128 CTAs (2 CTAs/SM!), Block = 128 (4 warps x 32 dk rows)
//   s_reg[32] => ONLY 32 state regs/thread -> 0 register spill, 128B coalesced cache lines!
__global__ void gdn_recurrence_d128_split_dv_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ o_raw_out,
    int t,
    int nk,
    int nv
) {
    constexpr int D = 128;
    constexpr int ROWS_WARP = 32;
    __shared__ float q_smem[D];
    __shared__ float k_smem[D];
    __shared__ float part_smem[4][32];

    const int hv = blockIdx.x;
    const int dv_blk = blockIdx.y; // 0..3
    const int hk = hv >> 1;
    const int tid = threadIdx.x;   // 0..127
    const int wid = tid >> 5;      // 0..3
    const int lane = tid & 31;     // 0..31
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

    for (int step = 0; step < t; ++step) {
        const float* row = conv_out + static_cast<size_t>(step) * c_dim;
        q_smem[tid] = __ldg(&row[hk * D + tid]);
        k_smem[tid] = __ldg(&row[k_dim + hk * D + tid]);
        __syncthreads();

        const float gt = expf(neg_exp_a * softplusf_safe(__ldg(&a[static_cast<size_t>(step) * nv + hv]) + dt_b));
        const float bt = sigmoidf_safe(__ldg(&b[static_cast<size_t>(step) * nv + hv]));

        float v_part = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS_WARP; ++i) {
            float sp = s_reg[i] * gt;
            s_reg[i] = sp;
            v_part = fmaf(k_smem[dk0 + i], sp, v_part);
        }
        part_smem[wid][lane] = v_part;
        __syncthreads();

        const float v_pred = part_smem[0][lane] + part_smem[1][lane] + part_smem[2][lane] + part_smem[3][lane];
        __syncthreads();
        const float vt = __ldg(&row[2 * k_dim + hv * D + dv]);
        const float delta = (vt - v_pred) * bt;

        float o_part = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS_WARP; ++i) {
            float sn = fmaf(k_smem[dk0 + i], delta, s_reg[i]);
            s_reg[i] = sn;
            o_part = fmaf(q_smem[dk0 + i], sn, o_part);
        }
        part_smem[wid][lane] = o_part;
        __syncthreads();

        if (wid == 0) {
            const float o_val = (part_smem[0][lane] + part_smem[1][lane] + part_smem[2][lane] + part_smem[3][lane]) * scale;
            o_raw_out[(static_cast<size_t>(step) * nv + hv) * D + dv] = o_val;
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < ROWS_WARP; ++i) {
        s_head[static_cast<size_t>(dk0 + i) * D] = s_reg[i];
    }
}

// Zero-replay M=2 conv1d + SiLU + L2-norm: saves post-row-0 (s0,s1,s2) directly from registers!
__global__ void gdn_conv_silu_l2norm_m2_snap_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    float* __restrict__ snap_conv_state,
    float* __restrict__ conv_out,
    int c_dim,
    int nk,
    int d,
    float eps
) {
    __shared__ float rbuf[32];
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int ch = head * d + tid;
    if (ch >= c_dim) return;

    const float* cw = conv1d_w + static_cast<size_t>(ch) * 4;
    float* st = conv_state + static_cast<size_t>(ch) * 3;
    float* sn = snap_conv_state + static_cast<size_t>(ch) * 3;
    const float w0 = __ldg(&cw[0]), w1 = __ldg(&cw[1]), w2 = __ldg(&cw[2]), w3 = __ldg(&cw[3]);
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const bool is_qk = (head < 2 * nk);

#pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
        float x_cur = __ldg(&qkv[static_cast<size_t>(ti) * c_dim + ch]);
        float val = siluf(fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x_cur * w3))));
        s0 = s1; s1 = s2; s2 = x_cur;
        if (is_qk) {
            float sq = block_reduce_sum(val * val, rbuf, tid, d);
            val *= rsqrtf(sq + eps);
        }
        conv_out[static_cast<size_t>(ti) * c_dim + ch] = val;
        if (ti == 0) {
            sn[0] = s0; sn[1] = s1; sn[2] = s2;
        }
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

// Zero-replay M=2 Split-dv d=128 Delta Rule recurrence:
// Writes post-row-0 s_reg[0..31] directly from REGISTERS to snap_state (write-only, 0 extra reads!)
// before continuing straight to step 1!
__global__ void gdn_recurrence_d128_split_dv_m2_snap_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ snap_state,
    float* __restrict__ o_raw_out,
    int nk,
    int nv
) {
    constexpr int D = 128;
    constexpr int ROWS_WARP = 32;
    __shared__ float q_smem[D];
    __shared__ float k_smem[D];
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
    float* sn_head = snap_state + static_cast<size_t>(hv) * D * D + dv;
    float s_reg[ROWS_WARP];
#pragma unroll
    for (int i = 0; i < ROWS_WARP; ++i) {
        s_reg[i] = s_head[static_cast<size_t>(dk0 + i) * D];
    }

#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const float* row = conv_out + static_cast<size_t>(step) * c_dim;
        q_smem[tid] = __ldg(&row[hk * D + tid]);
        k_smem[tid] = __ldg(&row[k_dim + hk * D + tid]);
        __syncthreads();

        const float gt = expf(neg_exp_a * softplusf_safe(__ldg(&a[static_cast<size_t>(step) * nv + hv]) + dt_b));
        const float bt = sigmoidf_safe(__ldg(&b[static_cast<size_t>(step) * nv + hv]));

        float v_part = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS_WARP; ++i) {
            float sp = s_reg[i] * gt;
            s_reg[i] = sp;
            v_part = fmaf(k_smem[dk0 + i], sp, v_part);
        }
        part_smem[wid][lane] = v_part;
        __syncthreads();

        const float v_pred = part_smem[0][lane] + part_smem[1][lane] + part_smem[2][lane] + part_smem[3][lane];
        __syncthreads();
        const float vt = __ldg(&row[2 * k_dim + hv * D + dv]);
        const float delta = (vt - v_pred) * bt;

        float o_part = 0.0f;
#pragma unroll
        for (int i = 0; i < ROWS_WARP; ++i) {
            float sn = fmaf(k_smem[dk0 + i], delta, s_reg[i]);
            s_reg[i] = sn;
            o_part = fmaf(q_smem[dk0 + i], sn, o_part);
        }
        part_smem[wid][lane] = o_part;
        __syncthreads();

        if (wid == 0) {
            const float o_val = (part_smem[0][lane] + part_smem[1][lane] + part_smem[2][lane] + part_smem[3][lane]) * scale;
            o_raw_out[(static_cast<size_t>(step) * nv + hv) * D + dv] = o_val;
        }
        if (step == 0) {
#pragma unroll
            for (int i = 0; i < ROWS_WARP; ++i) {
                sn_head[static_cast<size_t>(dk0 + i) * D] = s_reg[i];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < ROWS_WARP; ++i) {
        s_head[static_cast<size_t>(dk0 + i) * D] = s_reg[i];
    }
}

// Fused RMSNorm (UNFOLDED norm_w!) * sigmoid(z) -> directly outputs BlockQ8_1(gated)!
// Grid = (nv=32, t), Block = 128 (d=128)
__global__ void gdn_norm_gate_q8_kernel(
    const float* __restrict__ o_raw,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    BlockQ8_1* __restrict__ gated_q8_out,
    int nv,
    float eps
) {
    constexpr int D = 128;
    __shared__ float o_smem[D];
    __shared__ float rbuf[32];
    const int hv = blockIdx.x;
    const int step = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t off = (static_cast<size_t>(step) * nv + hv) * D;

    float ov = __ldg(&o_raw[off + tid]);
    float sq = block_reduce_sum(ov * ov, rbuf, tid, D);
    float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(D)) + eps);
    float gv = (ov * inv_rms * __ldg(&norm_w[tid])) * sigmoidf_safe(__ldg(&z[off + tid]));
    o_smem[tid] = gv;
    if (gated_out) gated_out[off + tid] = gv;
    __syncthreads();

    if (gated_q8_out) {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        BlockQ8_1* dst = gated_q8_out + (static_cast<size_t>(step) * nv + hv) * 4 + wid;
        quantize_q8_1_one_warp(o_smem + wid * 32, dst, lane);
    }
}

// ---------- Fast Multi-SM HC-4 Pre-Mix (Direct Q6_K/FP32, ZERO dense_ws!) ----------
__global__ void hc_norm_and_inject_kernel(
    const float* __restrict__ res_hc,
    const float* __restrict__ hc_norm,
    const float* __restrict__ w_inject,
    float* __restrict__ scratch_xn,
    float* __restrict__ inject_out,
    int hc,
    int d,
    float eps
) {
    extern __shared__ float rbuf[];
    const int ti = blockIdx.x;
    const int tid = threadIdx.x;
    const int hc_dim = hc * d;
    const float* xr = res_hc + static_cast<size_t>(ti) * hc_dim;
    float* xn = scratch_xn + static_cast<size_t>(ti) * hc_dim;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    for (int c = 0; c < hc; ++c) {
        const float* xc = xr + c * d;
        const float* wc = hc_norm + c * d;
        float* xnc = xn + c * d;
        float sum_sq = 0.0f;
        if ((d & 3) == 0 && (reinterpret_cast<uintptr_t>(xc) & 15u) == 0u) {
            const float4* x4 = reinterpret_cast<const float4*>(xc);
            const int n4 = d >> 2;
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 v = x4[i];
                sum_sq = fmaf(v.x, v.x, sum_sq);
                sum_sq = fmaf(v.y, v.y, sum_sq);
                sum_sq = fmaf(v.z, v.z, sum_sq);
                sum_sq = fmaf(v.w, v.w, sum_sq);
            }
            float total_sq = block_reduce_sum(sum_sq, rbuf, tid, blockDim.x);
            float inv_rms = rsqrtf(total_sq / static_cast<float>(d) + eps);
            const float4* w4 = reinterpret_cast<const float4*>(wc);
            float4* xn4 = reinterpret_cast<float4*>(xnc);
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 v = x4[i];
                float4 wv = __ldg(&w4[i]);
                xn4[i] = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y, v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
            }
        } else {
            for (int i = tid; i < d; i += blockDim.x) {
                float v = xc[i];
                sum_sq = fmaf(v, v, sum_sq);
            }
            float total_sq = block_reduce_sum(sum_sq, rbuf, tid, blockDim.x);
            float inv_rms = rsqrtf(total_sq / static_cast<float>(d) + eps);
            for (int i = tid; i < d; i += blockDim.x) {
                xnc[i] = xc[i] * inv_rms * __ldg(&wc[i]);
            }
        }
    }
    __syncthreads();

    if (w_inject != nullptr && inject_out != nullptr) {
        if ((hc_dim & 3) == 0 && (reinterpret_cast<uintptr_t>(xn) & 15u) == 0u) {
            const float4* xn4 = reinterpret_cast<const float4*>(xn);
            const int n4 = hc_dim >> 2;
            for (int c = 0; c < hc; ++c) {
                const float4* w4 = reinterpret_cast<const float4*>(w_inject + static_cast<size_t>(c) * hc_dim);
                float acc = 0.0f;
                for (int k = tid; k < n4; k += blockDim.x) {
                    float4 wv = __ldg(&w4[k]);
                    float4 xv = xn4[k];
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                    acc = fmaf(wv.z, xv.z, acc);
                    acc = fmaf(wv.w, xv.w, acc);
                }
                float total = block_reduce_sum(acc, rbuf, tid, blockDim.x);
                if (tid == 0) {
                    inject_out[static_cast<size_t>(ti) * hc + c] = total * inv_hc;
                }
            }
        } else {
            for (int c = 0; c < hc; ++c) {
                const float* wr = w_inject + static_cast<size_t>(c) * hc_dim;
                float acc = 0.0f;
                for (int k = tid; k < hc_dim; k += blockDim.x) {
                    acc = fmaf(__ldg(&wr[k]), xn[k], acc);
                }
                float total = block_reduce_sum(acc, rbuf, tid, blockDim.x);
                if (tid == 0) {
                    inject_out[static_cast<size_t>(ti) * hc + c] = total * inv_hc;
                }
            }
        }
    }
}

__global__ void hc_down_f32_silu_scale_kernel(
    const float* __restrict__ w_down,
    const float* __restrict__ xn,
    float* __restrict__ lo,
    int hc_dim,
    int hc_lr,
    float inv_hc
) {
    const int ti = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + wid;
    if (r >= hc_lr) return;
    const float* wr = w_down + static_cast<size_t>(r) * hc_dim;
    const float* xr = xn + static_cast<size_t>(ti) * hc_dim;
    float acc = 0.0f;
    for (int k = lane; k < hc_dim; k += 32) {
        acc = fmaf(__ldg(&wr[k]), xr[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) lo[static_cast<size_t>(ti) * hc_lr + r] = siluf(acc * inv_hc);
}

// Each warp computes 1 output dimension i across all hc=4 streams from Q6_K w_up
// issuing all 4 rows in parallel (4x MLP) when hc==4 && hc_lr==256!
__global__ void hc_up_gate_mix_q6k_kernel(
    const uint8_t* __restrict__ w_up_q6k,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    int hc,
    int d,
    int hc_lr
) {
    extern __shared__ float lo_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + wid;

    const float* lot = lo + static_cast<size_t>(ti) * hc_lr;
    for (int k = tid; k < hc_lr; k += blockDim.x) {
        lo_smem[k] = lot[k];
    }
    __syncthreads();
    if (i >= d) return;

    const int n_blocks = hc_lr / Q6_K_BLOCK_SIZE;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * Q6_K_BLOCK_BYTES;
    const float* xnt = xn + static_cast<size_t>(ti) * hc * d;
    if ((hc_lr & 255) != 0) {
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const int row = c * d + i;
            size_t start = static_cast<size_t>(row) * hc_lr;
            float acc = 0.0f;
            for (int k = lane; k < hc_lr; k += 32) {
                size_t elem = start + k;
                acc = fmaf(dequant_q6_k_elem(w_up_q6k + (elem / 256) * 210, static_cast<int>(elem % 256)), lo_smem[k], acc);
            }
            float g = warp_reduce_sum(acc);
            if (lane == 0) sum += xnt[row] * sigmoidf_safe(g);
        }
        if (lane == 0) mixed_out[static_cast<size_t>(ti) * d + i] = sum * (1.0f / static_cast<float>(hc));
        return;
    }
    if (hc == 4) {
        float acc0[1] = {0.0f}, acc1[1] = {0.0f}, acc2[1] = {0.0f}, acc3[1] = {0.0f};
        const uint8_t* r0 = w_up_q6k + static_cast<size_t>(0 * d + i) * row_bytes;
        const uint8_t* r1 = w_up_q6k + static_cast<size_t>(1 * d + i) * row_bytes;
        const uint8_t* r2 = w_up_q6k + static_cast<size_t>(2 * d + i) * row_bytes;
        const uint8_t* r3 = w_up_q6k + static_cast<size_t>(3 * d + i) * row_bytes;
        for (int b = 0; b < n_blocks; ++b) {
            const float* xb = lo_smem + b * Q6_K_BLOCK_SIZE;
            const size_t bo = static_cast<size_t>(b) * Q6_K_BLOCK_BYTES;
            q6k_block_dot_warp<1>(r0 + bo, xb, 0, lane, acc0);
            q6k_block_dot_warp<1>(r1 + bo, xb, 0, lane, acc1);
            q6k_block_dot_warp<1>(r2 + bo, xb, 0, lane, acc2);
            q6k_block_dot_warp<1>(r3 + bo, xb, 0, lane, acc3);
        }
        float g0 = warp_reduce_sum(acc0[0]);
        float g1 = warp_reduce_sum(acc1[0]);
        float g2 = warp_reduce_sum(acc2[0]);
        float g3 = warp_reduce_sum(acc3[0]);
        if (lane == 0) {
            float sum = xnt[0 * d + i] * sigmoidf_safe(g0)
                      + xnt[1 * d + i] * sigmoidf_safe(g1)
                      + xnt[2 * d + i] * sigmoidf_safe(g2)
                      + xnt[3 * d + i] * sigmoidf_safe(g3);
            mixed_out[static_cast<size_t>(ti) * d + i] = sum * 0.25f;
        }
    } else {
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const int row = c * d + i;
            float g = q6k_row_dot_warp(w_up_q6k + static_cast<size_t>(row) * row_bytes, lo_smem, n_blocks, lane);
            if (lane == 0) {
                sum += xnt[row] * sigmoidf_safe(g);
            }
        }
        if (lane == 0) {
            mixed_out[static_cast<size_t>(ti) * d + i] = sum * (1.0f / static_cast<float>(hc));
        }
    }
}

__global__ void hc_up_gate_mix_f32_kernel(
    const float* __restrict__ w_up,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    float* __restrict__ mixed_out,
    int hc,
    int d,
    int hc_lr
) {
    extern __shared__ float lo_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int i = blockIdx.x * warps + wid;

    const float* lot = lo + static_cast<size_t>(ti) * hc_lr;
    for (int k = tid; k < hc_lr; k += blockDim.x) lo_smem[k] = lot[k];
    __syncthreads();
    if (i >= d) return;

    const float* xnt = xn + static_cast<size_t>(ti) * hc * d;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const int row = c * d + i;
        const float* wr = w_up + static_cast<size_t>(row) * hc_lr;
        float g = 0.0f;
        for (int k = lane; k < hc_lr; k += 32) g = fmaf(__ldg(&wr[k]), lo_smem[k], g);
        g = warp_reduce_sum(g);
        if (lane == 0) sum += xnt[row] * sigmoidf_safe(g);
    }
    if (lane == 0) mixed_out[static_cast<size_t>(ti) * d + i] = sum * (1.0f / static_cast<float>(hc));
}

// ---------- Fast PLE Gate + Group RMSNorm (after direct Q6_K key/value GEMV) ----------
__global__ void ple_gate_norm_kernel(
    const float* __restrict__ res_hc_in,
    const float* __restrict__ val_buf,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    float* __restrict__ gated_buf,   // in: raw key [T, hc*D], out: gated [T, hc*D]
    float* __restrict__ normed_buf,  // out: normed [T, hc*D]
    float* __restrict__ gate_out,    // [T, hc] or nullptr
    int hc,
    int d,
    float eps
) {
    extern __shared__ float rbuf[];
    const int ti = blockIdx.x;
    const int tid = threadIdx.x;
    const int hc_dim = hc * d;
    const float* res = res_hc_in + static_cast<size_t>(ti) * hc_dim;
    const float* val = val_buf + static_cast<size_t>(ti) * d;
    float* gated = gated_buf + static_cast<size_t>(ti) * hc_dim;
    float* normed = normed_buf + static_cast<size_t>(ti) * hc_dim;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d));

    for (int c = 0; c < hc; ++c) {
        const float* qc = res + c * d;
        const float* nk_w = norm_key + c * d;
        const float* nq_w = norm_query + c * d;
        const float* nc_w = norm_conv + c * d;
        float* gc = gated + c * d;
        float* nc = normed + c * d;

        float k_sq = 0.0f, q_sq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float kv = gc[i];
            float qv = qc[i];
            k_sq = fmaf(kv, kv, k_sq);
            q_sq = fmaf(qv, qv, q_sq);
        }
        float k_inv = rsqrtf(block_reduce_sum(k_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
        float q_inv = rsqrtf(block_reduce_sum(q_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);

        float dot = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            dot = fmaf(gc[i] * k_inv * nk_w[i], qc[i] * q_inv * nq_w[i], dot);
        }
        float s = block_reduce_sum(dot, rbuf, tid, blockDim.x) * inv_sqrt_d;
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float signed_mag = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
        float g = sigmoidf_safe(signed_mag);
        if (tid == 0 && gate_out != nullptr) {
            gate_out[static_cast<size_t>(ti) * hc + c] = g;
        }

        float g_sq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float gv = val[i] * g;
            gc[i] = gv;
            g_sq = fmaf(gv, gv, g_sq);
        }
        float g_inv = rsqrtf(block_reduce_sum(g_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
        for (int i = tid; i < d; i += blockDim.x) {
            nc[i] = gc[i] * g_inv * nc_w[i];
        }
    }
}

// One warp owns 16 value columns for a complete token sequence. Its
// half-warps retain the two 64-term dots and the same FP32 update order
// as the single-token recurrence. No state reduction crosses a warp.
__global__ void gdn_prefill_d128(
    const float* __restrict__ conv, const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, float* __restrict__ out, int tokens, int nk, int nv
) {
    constexpr int Frames = 8;
    constexpr int D = 128;
    constexpr int H = 64;
    const int hv = blockIdx.x;
    const int lane = threadIdx.x;
    const int dv = blockIdx.y * 16 + (lane & 15);
    const int half = lane / 16;
    const int hk = hv >> 1;
    const int width = (2 * nk + nv) * D;
    const float scale = rsqrtf(float(D));
    const float decay = -expf(a_log[hv]);
    const float shift = dt_bias[hv];
    float* column = state + (size_t(hv) * D + half * H) * D + dv;
    float s[H];
#pragma unroll
    for (int j = 0; j < H; ++j) s[j] = column[j * D];

    // Offset the second half by four words so the two broadcasts
    // use different shared-memory banks. Each lane loads one float4.
    __shared__ __align__(16) float qs[Frames][D + 4];
    __shared__ __align__(16) float ks[Frames][D + 4];
    for (int base = 0; base < tokens; base += Frames) {
        const int count = min(Frames, tokens - base);
        const int local = half * (H + 4);
        const int dst = local + (lane & 15) * 4;
        for (int f = 0; f < count; ++f) {
            const float* src = conv + size_t(base + f) * width + hk * D + 4 * lane;
            *reinterpret_cast<float4*>(&qs[f][dst]) = __ldg(reinterpret_cast<const float4*>(src));
            *reinterpret_cast<float4*>(&ks[f][dst]) = __ldg(reinterpret_cast<const float4*>(src + nk * D));
        }
        __syncwarp();
        for (int f = 0; f < count; ++f) {
            const size_t token = base + f;
            const size_t off = token * nv + hv;
            const float gate = expf(decay * softplusf_safe(a[off] + shift));
            const float beta = sigmoidf_safe(b[off]);
            const float v = conv[token * width + (2 * nk + hv) * D + dv];
            float pred = 0.0f;
#pragma unroll
            for (int j = 0; j < H; ++j) {
                s[j] *= gate;
                pred = fmaf(ks[f][local + j], s[j], pred);
            }
            const float other = __shfl_xor_sync(0xffffffffu, pred, 16);
            const float delta = (v - (half ? other + pred : pred + other)) * beta;
            float value = 0.0f;
#pragma unroll
            for (int j = 0; j < H; ++j) {
                s[j] = fmaf(ks[f][local + j], delta, s[j]);
                value = fmaf(qs[f][local + j], s[j], value);
            }
            const float upper = __shfl_xor_sync(0xffffffffu, value, 16);
            if (!half) out[off * D + dv] = (value + upper) * scale;
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < H; ++j) column[j * D] = s[j];
}

__global__ void gdn_prefill_gate_d128(
    float* out, const float* z, const float* norm, float eps
) {
    const int i = threadIdx.x;
    const size_t offset = size_t(blockIdx.x) * 128 + i;
    const float v = out[offset];
    __shared__ float rbuf[32];
    const float inv = rsqrtf(block_reduce_sum(v * v, rbuf, i, 128) / 128.0f + eps);
    out[offset] = (v * inv * norm[i]) * sigmoidf_safe(z[offset]);
}

// ---------- Fast GDN Recurrence (Split-K=2, 64-reg S half-column, ZERO spill, 1x VRAM pass!) ----------
__global__ void gdn_recurrence_and_gate_d128_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ z,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ state,
    float* __restrict__ gated_out,
    int t,
    int nk,
    int nv,
    float eps
) {
    constexpr int D = 128;
    constexpr int H = 64;
    __shared__ float q_smem[D];
    __shared__ float k_smem[D];
    __shared__ float part_smem[D];
    __shared__ float o_smem[D];
    __shared__ float rbuf[32];

    const int hv = blockIdx.x;
    const int hk = hv >> 1;
    const int tid = threadIdx.x;   // 0..255
    const int half = tid >> 7;     // 0 or 1
    const int dv = tid & 127;      // 0..127
    const int dk0 = half * H;
    const int k_dim = nk * D;
    const int c_dim = 2 * k_dim + nv * D;
    const float scale = rsqrtf(static_cast<float>(D));
    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float* s_head = state + static_cast<size_t>(hv) * D * D;
    float s_reg[H];
#pragma unroll
    for (int i = 0; i < H; ++i) {
        s_reg[i] = s_head[(dk0 + i) * D + dv];
    }

    for (int step = 0; step < t; ++step) {
        const float* row = conv_out + static_cast<size_t>(step) * c_dim;
        const float* qt = row + hk * D;
        const float* kt = row + k_dim + hk * D;
        const float* vt = row + 2 * k_dim + hv * D;

        if (half == 0) {
            q_smem[dv] = qt[dv];
            k_smem[dv] = kt[dv];
        }
        __syncthreads();

        const float gt = expf(neg_exp_a * softplusf_safe(a[static_cast<size_t>(step) * nv + hv] + dt_b));
        const float bt = sigmoidf_safe(b[static_cast<size_t>(step) * nv + hv]);

        float v_part = 0.0f;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            float sp = s_reg[i] * gt;
            s_reg[i] = sp;
            v_part = fmaf(k_smem[dk0 + i], sp, v_part);
        }
        if (half == 1) part_smem[dv] = v_part;
        __syncthreads();
        if (half == 0) part_smem[dv] = (vt[dv] - (v_part + part_smem[dv])) * bt;
        __syncthreads();

        const float delta = part_smem[dv];
        __syncthreads();
        float o_part = 0.0f;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            float sn = fmaf(k_smem[dk0 + i], delta, s_reg[i]);
            s_reg[i] = sn;
            o_part = fmaf(q_smem[dk0 + i], sn, o_part);
        }
        if (half == 1) part_smem[dv] = o_part;
        __syncthreads();
        if (half == 0) o_smem[dv] = (o_part + part_smem[dv]) * scale;
        __syncthreads();

        float ov = (half == 0) ? o_smem[dv] : 0.0f;
        float inv_rms = rsqrtf(block_reduce_sum(ov * ov, rbuf, tid, 256) / static_cast<float>(D) + eps);
        if (half == 0) {
            const float* zt = z + static_cast<size_t>(step) * nv * D + hv * D;
            float* ot = gated_out + static_cast<size_t>(step) * nv * D + hv * D;
            ot[dv] = (ov * inv_rms * norm_w[dv]) * sigmoidf_safe(zt[dv]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < H; ++i) {
        s_head[(dk0 + i) * D + dv] = s_reg[i];
    }
}

// ---------- RMSNorm ----------
__global__ void rms_norm_kernel_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem, tid, blockDim.x);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

// ---------- HC-4 Pre-Mix ----------
// One block per token row t. Supports arbitrary hc, d, hc_lr cleanly.
__global__ void hc_pre_mix_kernel_f32(
    const float* __restrict__ res_hc,   // [T, hc, D]
    const float* __restrict__ hc_norm,  // [hc * D] (folded 1+w)
    const float* __restrict__ w_down,   // [hc_lr, hc * D]
    const float* __restrict__ w_up,     // [hc * D, hc_lr]
    const float* __restrict__ w_inject, // [hc, hc * D] or nullptr
    float* __restrict__ mixed_out,      // [T, D]
    float* __restrict__ inject_out,     // [T, hc] or nullptr
    int hc,
    int d,
    int hc_lr,
    float eps,
    float* __restrict__ scratch_xn,     // [T, hc * D]
    float* __restrict__ scratch_lo      // [T, hc_lr]
) {
    extern __shared__ float smem[];
    int t_idx = blockIdx.x;
    int tid = threadIdx.x;
    int hc_dim = hc * d;

    const float* xr = res_hc + static_cast<size_t>(t_idx) * hc_dim;
    float* xn = scratch_xn + static_cast<size_t>(t_idx) * hc_dim;
    float* lo = scratch_lo + static_cast<size_t>(t_idx) * hc_lr;
    float inv_hc = 1.0f / static_cast<float>(hc);

    // 1. Grouped RMSNorm FIRST (before mixing)
    for (int c = 0; c < hc; ++c) {
        const float* xc = xr + c * d;
        const float* wc = hc_norm + c * d;
        float* xnc = xn + c * d;
        float sum_sq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float v = xc[i];
            sum_sq += v * v;
        }
        float total_sq = block_reduce_sum(sum_sq, smem, tid, blockDim.x);
        float inv_rms = rsqrtf(total_sq / static_cast<float>(d) + eps);
        for (int i = tid; i < d; i += blockDim.x) {
            xnc[i] = xc[i] * inv_rms * wc[i];
        }
    }
    __syncthreads();

    // 2. Combined W_down [hc_lr, hc_dim] -> SiLU & W_inject [hc, hc_dim]
    int n_comb = hc_lr + (w_inject != nullptr ? hc : 0);
    for (int r = tid; r < n_comb; r += blockDim.x) {
        if (r < hc_lr) {
            const float* wr = w_down + static_cast<size_t>(r) * hc_dim;
            float acc = 0.0f;
            for (int k = 0; k < hc_dim; ++k) {
                acc += wr[k] * xn[k];
            }
            lo[r] = siluf(acc * inv_hc);
        } else {
            int c = r - hc_lr;
            const float* wr = w_inject + static_cast<size_t>(c) * hc_dim;
            float acc = 0.0f;
            for (int k = 0; k < hc_dim; ++k) {
                acc += wr[k] * xn[k];
            }
            if (inject_out != nullptr) {
                inject_out[static_cast<size_t>(t_idx) * hc + c] = acc * inv_hc;
            }
        }
    }
    __syncthreads();

    // 3. gate = W_up @ lo, mixed[i] = mean_c(xn[c, i] * sigmoid(gate[c, i]))
    float* mout = mixed_out + static_cast<size_t>(t_idx) * d;
    for (int i = tid; i < d; i += blockDim.x) {
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            int row = c * d + i;
            const float* wu = w_up + static_cast<size_t>(row) * hc_lr;
            float g = 0.0f;
            for (int j = 0; j < hc_lr; ++j) {
                g += wu[j] * lo[j];
            }
            sum += xn[row] * sigmoidf_safe(g);
        }
        mout[i] = sum * inv_hc;
    }
}

__global__ void f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __half2float(src[idx]);
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half_rn(src[idx]);
}

// ---------- HC-4 Combine + In-Place 16-dim Emotion Steering ----------
__global__ void hc_combine_steer_kernel_f32(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ steer_delta,
    int steer_enabled,
    int t,
    int hc,
    int d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t * hc * d;
    if (idx >= total) return;
    int col = idx % d;
    int tmp = idx / d;
    int c = tmp % hc;
    int ti = tmp / hc;

    float cur = block_out[ti * d + col];
    if (steer_enabled && steer_delta != nullptr) {
        cur += steer_delta[col];
    }
    float scale = 2.0f * sigmoidf_safe(inject[ti * hc + c]);
    res_hc[idx] += cur * scale;
}

__global__ void hc_combine_steer_kernel_f16(
    __half* __restrict__ res_hc,
    const __half* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ steer_delta,
    int steer_enabled,
    int t,
    int hc,
    int d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t * hc * d;
    if (idx >= total) return;
    int col = idx % d;
    int tmp = idx / d;
    int c = tmp % hc;
    int ti = tmp / hc;

    float cur = __half2float(block_out[ti * d + col]);
    if (steer_enabled && steer_delta != nullptr) {
        cur += steer_delta[col];
    }
    float scale = 2.0f * sigmoidf_safe(inject[ti * hc + c]);
    float prev = __half2float(res_hc[idx]);
    res_hc[idx] = __float2half_rn(prev + cur * scale);
}

// ---------- Fuse 16-dim Emotion Steering Vectors ----------
__global__ void fuse_steer_vectors_kernel(
    const __half* __restrict__ table,
    const float* __restrict__ scales,
    float* __restrict__ out_deltas,
    int num_layers,
    int num_emotions,
    int hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_layers * hidden;
    if (idx >= total) return;
    int l = idx / hidden;
    int d = idx % hidden;
    float acc = 0.0f;
    const size_t layer_base = static_cast<size_t>(l) * num_emotions * hidden;
    for (int k = 0; k < num_emotions; ++k) {
        float s = scales[k];
        if (s != 0.0f) {
            acc += s * __half2float(table[layer_base + static_cast<size_t>(k) * hidden + d]);
        }
    }
    out_deltas[idx] = acc;
}

// ---------- PLE Gather Q8_0 ----------
__global__ void ple_gather_q8_0_kernel(
    const uint8_t* __restrict__ ple_table_q8,
    const uint64_t* __restrict__ row_ids,
    float* __restrict__ ple_emb_out,
    int t,
    int n_heads,
    int head_dim
) {
    int blocks_per_row = head_dim / Q8_0_BLOCK_SIZE;
    size_t row_bytes = static_cast<size_t>(blocks_per_row) * Q8_0_BLOCK_BYTES;
    size_t total = static_cast<size_t>(t) * n_heads * head_dim;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int dim_i = static_cast<int>(idx % head_dim);
    size_t rh = idx / head_dim;
    uint64_t table_row = row_ids[rh];
    int blk = dim_i / Q8_0_BLOCK_SIZE;
    int off = dim_i & (Q8_0_BLOCK_SIZE - 1);
    const uint8_t* bptr = ple_table_q8 + table_row * row_bytes + static_cast<size_t>(blk) * Q8_0_BLOCK_BYTES;
    ple_emb_out[idx] = dequant_q8_0_elem(bptr, off);
}

// ---------- PLE Layer-1 Step-by-Step + 9-step Dilated Conv1d (k=4, d=3) ----------
__global__ void ple_proj_and_gate_kernel(
    const float* __restrict__ res_hc_in,  // [T, hc, D]
    const float* __restrict__ ple_emb,    // [T, D]
    const float* __restrict__ w_key,      // [hc*D, D]
    const float* __restrict__ w_value,    // [D, D]
    const float* __restrict__ norm_key,   // [hc*D]
    const float* __restrict__ norm_query, // [hc*D]
    const float* __restrict__ norm_conv,  // [hc*D]
    float* __restrict__ gated_buf,        // [T, hc*D]
    float* __restrict__ normed_buf,       // [T, hc*D]
    float* __restrict__ gate_out,         // [T, hc] or nullptr
    int ple_width,
    int hc,
    int d,
    float eps
) {
    extern __shared__ float smem[];
    int t_idx = blockIdx.x;
    int tid = threadIdx.x;
    int hc_dim = hc * d;

    const float* emb = ple_emb + static_cast<size_t>(t_idx) * ple_width;
    const float* res = res_hc_in + static_cast<size_t>(t_idx) * hc_dim;
    float* gated = gated_buf + static_cast<size_t>(t_idx) * hc_dim;
    float* normed = normed_buf + static_cast<size_t>(t_idx) * hc_dim;

    // Shared memory layout:
    //   smem[0..32) reduction scratch
    //   smem_val[0..d) value projection
    //   smem_key[0..hc*d) not safe if huge -> compute per-stream key in global/reg
    // Keep value in SMEM if d fits, otherwise compute directly.
    float* rbuf = smem;
    float* val_smem = smem + 32;
    for (int i = tid; i < d; i += blockDim.x) {
        const float* wv = w_value + static_cast<size_t>(i) * ple_width;
        float acc = 0.0f;
        for (int j = 0; j < ple_width; ++j) acc += wv[j] * emb[j];
        val_smem[i] = acc;
    }
    __syncthreads();

    float inv_sqrt_d = rsqrtf(static_cast<float>(d));
    for (int c = 0; c < hc; ++c) {
        const float* qc = res + c * d;
        const float* nk_w = norm_key + c * d;
        const float* nq_w = norm_query + c * d;
        const float* nc_w = norm_conv + c * d;
        float* gc = gated + c * d;
        float* nc = normed + c * d;

        // First compute raw key_c[i] and store temporarily in gc[i], track sum_sq for key & query
        float k_sq = 0.0f;
        float q_sq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            const float* wk = w_key + static_cast<size_t>(c * d + i) * ple_width;
            float kv = 0.0f;
            for (int j = 0; j < ple_width; ++j) kv += wk[j] * emb[j];
            gc[i] = kv;
            k_sq += kv * kv;
            float qv = qc[i];
            q_sq += qv * qv;
        }
        float k_inv_rms = rsqrtf(block_reduce_sum(k_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
        float q_inv_rms = rsqrtf(block_reduce_sum(q_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);

        float dot = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float kn = gc[i] * k_inv_rms * nk_w[i];
            float qn = qc[i] * q_inv_rms * nq_w[i];
            dot += kn * qn;
        }
        float s = block_reduce_sum(dot, rbuf, tid, blockDim.x) * inv_sqrt_d;
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float signed_mag = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
        float g = sigmoidf_safe(signed_mag);
        if (tid == 0 && gate_out != nullptr) {
            gate_out[static_cast<size_t>(t_idx) * hc + c] = g;
        }

        // gated[c] = value * g, then grouped RMSNorm with norm_conv
        float g_sq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float gv = val_smem[i] * g;
            gc[i] = gv;
            g_sq += gv * gv;
        }
        float g_inv_rms = rsqrtf(block_reduce_sum(g_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
        for (int i = tid; i < d; i += blockDim.x) {
            nc[i] = gc[i] * g_inv_rms * nc_w[i];
        }
    }
}

__global__ void ple_dilated_conv_residual_kernel(
    const float* __restrict__ res_hc_in,   // [T, hc_dim]
    const float* __restrict__ gated_buf,   // [T, hc_dim]
    const float* __restrict__ normed_buf,  // [T, hc_dim]
    const float* __restrict__ conv1d_w,    // [hc_dim, 4]
    float* __restrict__ conv_hist,         // [hc_dim, hist] (hist = 3 * dilation = 9)
    float* __restrict__ res_hc_out,        // [T, hc_dim]
    int t,
    int hc_dim,
    int dilation
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    int hist = 3 * dilation;
    const float* cw = conv1d_w + static_cast<size_t>(ch) * 4;
    float* hrow = conv_hist + static_cast<size_t>(ch) * hist;

    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    // For each step ti, padded index (hist + ti) receives normed_buf[ti, ch].
    // Taps: pos = hist + ti - (3 - k) * dilation = ti + k * dilation.
    for (int ti = 0; ti < t; ++ti) {
        auto get_pad = [&](int p) -> float {
            if (p < hist) return hrow[p];
            return normed_buf[static_cast<size_t>(p - hist) * hc_dim + ch];
        };
        float conv_val =
            get_pad(ti) * w0 +
            get_pad(ti + dilation) * w1 +
            get_pad(ti + 2 * dilation) * w2 +
            get_pad(ti + 3 * dilation) * w3;
        size_t off = static_cast<size_t>(ti) * hc_dim + ch;
        res_hc_out[off] = res_hc_in[off] + gated_buf[off] + siluf(conv_val);
    }

    // Update hist ring (oldest first) in-place with last `hist` elements of [hrow, normed]
    if (t >= hist) {
        int start = t - hist;
        for (int h = 0; h < hist; ++h) {
            hrow[h] = normed_buf[static_cast<size_t>(start + h) * hc_dim + ch];
        }
    } else {
        int keep = hist - t;
        for (int h = 0; h < keep; ++h) {
            hrow[h] = hrow[h + t];
        }
        for (int h = 0; h < t; ++h) {
            hrow[keep + h] = normed_buf[static_cast<size_t>(h) * hc_dim + ch];
        }
    }
}

// ---------- GatedDeltaNet ----------
__global__ void gdn_linear_proj_kernel(
    const float* __restrict__ x,      // [T, hidden]
    const float* __restrict__ w_qkv,  // [C, hidden]
    const float* __restrict__ w_z,    // [nv*d, hidden]
    const float* __restrict__ w_a,    // [nv, hidden]
    const float* __restrict__ w_b,    // [nv, hidden]
    float* __restrict__ qkv_out,      // [T, C]
    float* __restrict__ z_out,        // [T, nv*d]
    float* __restrict__ a_out,        // [T, nv]
    float* __restrict__ b_out,        // [T, nv]
    int t,
    int hidden,
    int c_dim,
    int v_dim,
    int nv
) {
    int total_rows = c_dim + v_dim + 2 * nv;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t * total_rows;
    if (idx >= total) return;
    int r = idx % total_rows;
    int ti = idx / total_rows;
    const float* xt = x + static_cast<size_t>(ti) * hidden;

    const float* wr = nullptr;
    float* dst = nullptr;
    if (r < c_dim) {
        wr = w_qkv + static_cast<size_t>(r) * hidden;
        dst = qkv_out + static_cast<size_t>(ti) * c_dim + r;
    } else if (r < c_dim + v_dim) {
        int rr = r - c_dim;
        wr = w_z + static_cast<size_t>(rr) * hidden;
        dst = z_out + static_cast<size_t>(ti) * v_dim + rr;
    } else if (r < c_dim + v_dim + nv) {
        int rr = r - c_dim - v_dim;
        wr = w_a + static_cast<size_t>(rr) * hidden;
        dst = a_out + static_cast<size_t>(ti) * nv + rr;
    } else {
        int rr = r - c_dim - v_dim - nv;
        wr = w_b + static_cast<size_t>(rr) * hidden;
        dst = b_out + static_cast<size_t>(ti) * nv + rr;
    }
    float acc = 0.0f;
    for (int k = 0; k < hidden; ++k) acc += wr[k] * xt[k];
    *dst = acc;
}

constexpr int GDN_WINDOW = 8;
__global__ void gdn_conv1d_silu_kernel(
    const float* __restrict__ qkv,       // [T, C]
    const float* __restrict__ conv1d_w,  // [C, 4]
    float* __restrict__ conv_state,      // [C, 3] (in/out)
    float* __restrict__ conv_out,        // [T, C]
    int t,
    int c_dim
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c_dim) return;
    const float* cw = conv1d_w + static_cast<size_t>(ch) * 4;
    float* st = conv_state + static_cast<size_t>(ch) * 3;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    auto get_p = [&](int p) -> float {
        return (p < 3) ? st[p] : qkv[static_cast<size_t>(p - 3) * c_dim + ch];
    };
    // Only the first window reads or advances the incoming state.
    // Later windows have all three prior samples in the immutable input.
    const int first = blockIdx.y * GDN_WINDOW;
    for (int ti = first; ti < min(t, first + GDN_WINDOW); ++ti) {
        float val =
            get_p(ti) * w0 +
            get_p(ti + 1) * w1 +
            get_p(ti + 2) * w2 +
            get_p(ti + 3) * w3;
        conv_out[static_cast<size_t>(ti) * c_dim + ch] = siluf(val);
    }
    if (first != 0) return;
    float n0 = get_p(t);
    float n1 = get_p(t + 1);
    float n2 = get_p(t + 2);
    st[0] = n0;
    st[1] = n1;
    st[2] = n2;
}

__global__ void gdn_l2_norm_qk_kernel(
    float* __restrict__ conv_out,  // [T, C] (first 2*nk*d are q, k)
    int t,
    int c_dim,
    int nk,
    int d,
    float eps
) {
    extern __shared__ float smem[];
    int idx = blockIdx.x; // [0, t * 2 * nk)
    int tid = threadIdx.x;
    int two_nk = 2 * nk;
    int ti = idx / two_nk;
    int hk = idx % two_nk;
    float* vec = conv_out + static_cast<size_t>(ti) * c_dim + hk * d;
    float sq = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float v = vec[i];
        sq += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(sq, smem, tid, blockDim.x) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        vec[i] *= inv;
    }
}

// One block per v-head hv. Exact Delta Rule with h_k = h_v >> 1, 1/sqrt(d),
// unfolded norm_w, and sigmoid(z) gate (NEVER silu!).
__global__ void gdn_recurrence_and_gate_kernel(
    const float* __restrict__ conv_out,  // [T, C] (L2-normed q, k; raw silu v)
    const float* __restrict__ z,         // [T, nv * d]
    const float* __restrict__ a,         // [T, nv]
    const float* __restrict__ b,         // [T, nv]
    const float* __restrict__ a_log,     // [nv]
    const float* __restrict__ dt_bias,   // [nv]
    const float* __restrict__ norm_w,    // [d] (UNFOLDED!)
    float* __restrict__ state,           // [nv, d, d] (in/out)
    float* __restrict__ gated_out,       // [T, nv * d]
    int t,
    int nk,
    int nv,
    int d,
    float eps
) {
    extern __shared__ float smem[];
    int hv = blockIdx.x;
    int hk = hv >> 1;  // Native HF GQA layout (zero reorder!)
    int tid = threadIdx.x;
    int k_dim = nk * d;
    int c_dim = 2 * k_dim + nv * d;
    float scale = rsqrtf(static_cast<float>(d));
    float neg_exp_a = -expf(a_log[hv]);
    float dt_b = dt_bias[hv];

    float* s_head = state + static_cast<size_t>(hv) * d * d;
    // SMEM layout: q[d], k[d], out_vec[d], rbuf[32]
    float* q_smem = smem;
    float* k_smem = smem + d;
    float* o_smem = smem + 2 * d;
    float* rbuf = smem + 3 * d;

    for (int step = 0; step < t; ++step) {
        const float* row = conv_out + static_cast<size_t>(step) * c_dim;
        const float* qt = row + hk * d;
        const float* kt = row + k_dim + hk * d;
        const float* vt = row + 2 * k_dim + hv * d;

        float g_val = neg_exp_a * softplusf_safe(a[static_cast<size_t>(step) * nv + hv] + dt_b);
        float gt = expf(g_val);
        float bt = sigmoidf_safe(b[static_cast<size_t>(step) * nv + hv]);

        for (int i = tid; i < d; i += blockDim.x) {
            q_smem[i] = qt[i];
            k_smem[i] = kt[i];
        }
        __syncthreads();

        // Each thread handles column(s) dv of S[dk, dv] independently!
        for (int dv = tid; dv < d; dv += blockDim.x) {
            float v_pred = 0.0f;
            for (int dk = 0; dk < d; ++dk) {
                float s_prev = s_head[dk * d + dv] * gt;
                s_head[dk * d + dv] = s_prev;
                v_pred += k_smem[dk] * s_prev;
            }
            float delta = (vt[dv] - v_pred) * bt;
            float out_acc = 0.0f;
            for (int dk = 0; dk < d; ++dk) {
                float s_new = s_head[dk * d + dv] + k_smem[dk] * delta;
                s_head[dk * d + dv] = s_new;
                out_acc += q_smem[dk] * s_new;
            }
            o_smem[dv] = out_acc * scale;
        }
        __syncthreads();

        // RMSNorm with UNFOLDED norm_w * sigmoid(z)
        float sq = 0.0f;
        for (int dv = tid; dv < d; dv += blockDim.x) {
            float ov = o_smem[dv];
            sq += ov * ov;
        }
        float inv_rms = rsqrtf(block_reduce_sum(sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
        const float* zt = z + static_cast<size_t>(step) * nv * d + hv * d;
        float* ot = gated_out + static_cast<size_t>(step) * nv * d + hv * d;
        for (int dv = tid; dv < d; dv += blockDim.x) {
            ot[dv] = (o_smem[dv] * inv_rms * norm_w[dv]) * sigmoidf_safe(zt[dv]);
        }
        __syncthreads();
    }
}

__global__ void matmul_f32_kernel(
    const float* __restrict__ x, // [T, in_dim]
    const float* __restrict__ w, // [out_dim, in_dim]
    float* __restrict__ y,       // [T, out_dim]
    int t,
    int in_dim,
    int out_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t * out_dim;
    if (idx >= total) return;
    int o = idx % out_dim;
    int ti = idx / out_dim;
    const float* xt = x + static_cast<size_t>(ti) * in_dim;
    const float* wr = w + static_cast<size_t>(o) * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) acc += xt[k] * wr[k];
    y[idx] = acc;
}

// ---------- QSA Attention ----------
__device__ __forceinline__ void apply_mrope_inplace(
    float* vec,
    int rotary_dim,
    float theta,
    int pos_t,
    int pos_h,
    int pos_w,
    int sec_h,
    int sec_w
) {
    int half = rotary_dim >> 1;
    for (int p = 0; p < half; ++p) {
        float ang = mrope_angle(p, rotary_dim, theta, pos_t, pos_h, pos_w, sec_h, sec_w);
        float c = cosf(ang);
        float s = sinf(ang);
        float x1 = vec[p];
        float x2 = vec[p + half];
        vec[p] = x1 * c - x2 * s;
        vec[p + half] = x2 * c + x1 * s;
    }
}

__global__ void qsa_qkv_norm_rope_kernel(
    const float* __restrict__ x,          // [T, hidden]
    const int32_t* __restrict__ pos_3d,   // [3, T]
    const float* __restrict__ w_q,        // [n_heads * 2 * head_dim, hidden]
    const float* __restrict__ w_k,        // [n_kv_heads * head_dim, hidden]
    const float* __restrict__ w_v,        // [n_kv_heads * head_dim, hidden]
    const float* __restrict__ q_norm,     // [head_dim] (folded 1+w)
    const float* __restrict__ k_norm,     // [head_dim] (folded 1+w)
    float* __restrict__ q_out,            // [T, n_heads, head_dim]
    float* __restrict__ gate_out,         // [T, n_heads, head_dim]
    float* __restrict__ k_out,            // [T, n_kv_heads, head_dim]
    float* __restrict__ v_out,            // [T, n_kv_heads, head_dim]
    int t,
    int hidden,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps
) {
    extern __shared__ float smem[];
    int total_items = n_heads + n_kv_heads;
    int bid = blockIdx.x;
    int ti = bid / total_items;
    int hi = bid % total_items;
    int tid = threadIdx.x;

    int pos_t = pos_3d[ti];
    int pos_h = pos_3d[t + ti];
    int pos_w = pos_3d[2 * t + ti];
    const float* xt = x + static_cast<size_t>(ti) * hidden;

    float* vec = smem;
    float* rbuf = smem + head_dim;

    if (hi < n_heads) {
        // Interleaved [Q_h | gate_h] in w_q
        size_t q_base = (static_cast<size_t>(hi) * 2 * head_dim) * hidden;
        size_t g_base = (static_cast<size_t>(hi) * 2 * head_dim + head_dim) * hidden;
        float* qo = q_out + (static_cast<size_t>(ti) * n_heads + hi) * head_dim;
        float* go = gate_out + (static_cast<size_t>(ti) * n_heads + hi) * head_dim;

        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float* wqr = w_q + q_base + static_cast<size_t>(i) * hidden;
            const float* wgr = w_q + g_base + static_cast<size_t>(i) * hidden;
            float qv = 0.0f, gv = 0.0f;
            for (int k = 0; k < hidden; ++k) {
                float xk = xt[k];
                qv += wqr[k] * xk;
                gv += wgr[k] * xk;
            }
            vec[i] = qv;
            go[i] = gv;
            sq += qv * qv;
        }
        float inv_rms = rsqrtf(block_reduce_sum(sq, rbuf, tid, blockDim.x) / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms * q_norm[i];
        }
        __syncthreads();
        if (tid == 0) {
            apply_mrope_inplace(vec, rotary_dim, theta, pos_t, pos_h, pos_w, sec_h, sec_w);
        }
        __syncthreads();
        for (int i = tid; i < head_dim; i += blockDim.x) {
            qo[i] = vec[i];
        }
    } else {
        int kv = hi - n_heads;
        size_t kv_base = static_cast<size_t>(kv) * head_dim * hidden;
        float* ko = k_out + (static_cast<size_t>(ti) * n_kv_heads + kv) * head_dim;
        float* vo = v_out + (static_cast<size_t>(ti) * n_kv_heads + kv) * head_dim;

        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += blockDim.x) {
            const float* wkr = w_k + kv_base + static_cast<size_t>(i) * hidden;
            const float* wvr = w_v + kv_base + static_cast<size_t>(i) * hidden;
            float kv_val = 0.0f, vv = 0.0f;
            for (int k = 0; k < hidden; ++k) {
                float xk = xt[k];
                kv_val += wkr[k] * xk;
                vv += wvr[k] * xk;
            }
            vec[i] = kv_val;
            vo[i] = vv;
            sq += kv_val * kv_val;
        }
        float inv_rms = rsqrtf(block_reduce_sum(sq, rbuf, tid, blockDim.x) / static_cast<float>(head_dim) + eps);
        for (int i = tid; i < head_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms * k_norm[i];
        }
        __syncthreads();
        if (tid == 0) {
            apply_mrope_inplace(vec, rotary_dim, theta, pos_t, pos_h, pos_w, sec_h, sec_w);
        }
        __syncthreads();
        for (int i = tid; i < head_dim; i += blockDim.x) {
            ko[i] = vec[i];
        }
    }
}

__global__ void qsa_indexer_proj_kernel(
    const float* __restrict__ x,          // [T, hidden]
    const int32_t* __restrict__ pos_3d,   // [3, T]
    const float* __restrict__ idx_qk_proj,// [idx_heads*idx_dim + idx_dim, hidden]
    const float* __restrict__ idx_q_norm, // [idx_dim]
    float* __restrict__ idx_q_out,        // [T, idx_heads, idx_dim]
    float* __restrict__ idx_k_raw_out,    // [T, idx_dim]
    int t,
    int hidden,
    int idx_heads,
    int idx_dim,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps
) {
    extern __shared__ float smem[];
    int total_h = idx_heads + 1;
    int bid = blockIdx.x;
    int ti = bid / total_h;
    int hi = bid % total_h;
    int tid = threadIdx.x;
    const float* xt = x + static_cast<size_t>(ti) * hidden;

    if (hi < idx_heads) {
        float* vec = smem;
        float* rbuf = smem + idx_dim;
        size_t base = static_cast<size_t>(hi) * idx_dim * hidden;
        float sq = 0.0f;
        for (int i = tid; i < idx_dim; i += blockDim.x) {
            const float* wr = idx_qk_proj + base + static_cast<size_t>(i) * hidden;
            float acc = 0.0f;
            for (int k = 0; k < hidden; ++k) acc += wr[k] * xt[k];
            vec[i] = acc;
            sq += acc * acc;
        }
        float inv_rms = rsqrtf(block_reduce_sum(sq, rbuf, tid, blockDim.x) / static_cast<float>(idx_dim) + eps);
        for (int i = tid; i < idx_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms * idx_q_norm[i];
        }
        __syncthreads();
        if (tid == 0) {
            apply_mrope_inplace(
                vec, rotary_dim, theta,
                pos_3d[ti], pos_3d[t + ti], pos_3d[2 * t + ti],
                sec_h, sec_w
            );
        }
        __syncthreads();
        float* qo = idx_q_out + (static_cast<size_t>(ti) * idx_heads + hi) * idx_dim;
        for (int i = tid; i < idx_dim; i += blockDim.x) qo[i] = vec[i];
    } else {
        size_t base = static_cast<size_t>(idx_heads) * idx_dim * hidden;
        float* ko = idx_k_raw_out + static_cast<size_t>(ti) * idx_dim;
        for (int i = tid; i < idx_dim; i += blockDim.x) {
            const float* wr = idx_qk_proj + base + static_cast<size_t>(i) * hidden;
            float acc = 0.0f;
            for (int k = 0; k < hidden; ++k) acc += wr[k] * xt[k];
            ko[i] = acc;
        }
    }
}

__global__ void qsa_pool_k_kernel(
    const float* __restrict__ idx_k_raw,   // [T, idx_dim]
    const int32_t* __restrict__ pos_3d,    // [3, T]
    const float* __restrict__ idx_k_norm,  // [idx_dim] (folded 1+w)
    float* __restrict__ pooled_k,          // [n_pool, idx_dim]
    int t,
    int n_pool,
    int idx_dim,
    int compress_ratio,
    int rotary_dim,
    float theta,
    int sec_h,
    int sec_w,
    float eps
) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    if (b >= n_pool) return;
    int tid = threadIdx.x;
    float* vec = smem;
    float* rbuf = smem + idx_dim;
    float inv_r = 1.0f / static_cast<float>(compress_ratio);
    int first_t = b * compress_ratio;

    float sq = 0.0f;
    for (int i = tid; i < idx_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < compress_ratio; ++r) {
            acc += idx_k_raw[static_cast<size_t>(first_t + r) * idx_dim + i];
        }
        float m = acc * inv_r;
        vec[i] = m;
        sq += m * m;
    }
    float inv_rms = rsqrtf(block_reduce_sum(sq, rbuf, tid, blockDim.x) / static_cast<float>(idx_dim) + eps);
    for (int i = tid; i < idx_dim; i += blockDim.x) {
        vec[i] = vec[i] * inv_rms * idx_k_norm[i];
    }
    __syncthreads();
    if (tid == 0) {
        // Rotate at block's FIRST member 3D position!
        apply_mrope_inplace(
            vec, rotary_dim, theta,
            pos_3d[first_t], pos_3d[t + first_t], pos_3d[2 * t + first_t],
            sec_h, sec_w
        );
    }
    __syncthreads();
    float* po = pooled_k + static_cast<size_t>(b) * idx_dim;
    for (int i = tid; i < idx_dim; i += blockDim.x) po[i] = vec[i];
}

// Per-query sparse ReLU block scoring + causal Top-512 + L%4 tail exact attention.
// One block per (ti, hi) when n_pool is moderate (P2a exact reference).
__global__ void qsa_sparse_attn_kernel(
    const float* __restrict__ q,          // [T, n_heads, head_dim]
    const float* __restrict__ gate,       // [T, n_heads, head_dim]
    const float* __restrict__ k,          // [T, n_kv_heads, head_dim]
    const float* __restrict__ v,          // [T, n_kv_heads, head_dim]
    const float* __restrict__ idx_q,      // [T, idx_heads, idx_dim]
    const float* __restrict__ pooled_k,   // [n_pool, idx_dim]
    float* __restrict__ ctx_gated,        // [T, n_heads * head_dim]
    float* __restrict__ idx_scores_last,  // [n_pool] or nullptr
    int t,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int idx_heads,
    int idx_dim,
    int compress_ratio,
    int top_blocks_cap
) {
    extern __shared__ float smem[];
    int bid = blockIdx.x;
    int ti = bid / n_heads;
    int hi = bid % n_heads;
    int tid = threadIdx.x;
    int gqa = n_heads / n_kv_heads;
    int kvh = hi / gqa;
    float attn_scale = rsqrtf(static_cast<float>(head_dim));
    float idx_scale = rsqrtf(static_cast<float>(idx_dim));

    int full_b = (ti + 1) / compress_ratio;
    int tail_start = full_b * compress_ratio;
    int tail_len = (ti + 1) - tail_start;

    // Score array in global? For P2a sequences up to ~4096, full_b <= 1024 fits in 4KB SMEM!
    float* scores = smem;            // [full_b]
    int32_t* keep = reinterpret_cast<int32_t*>(smem + full_b); // [min(full_b, top_blocks_cap)]
    int cap_k = (full_b < top_blocks_cap) ? full_b : top_blocks_cap;

    const float* iq = idx_q + static_cast<size_t>(ti) * idx_heads * idx_dim;
    for (int b = tid; b < full_b; b += blockDim.x) {
        const float* pk = pooled_k + static_cast<size_t>(b) * idx_dim;
        float s_sum = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float* iqh = iq + h * idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; ++d) dot += iqh[d] * pk[d];
            if (dot > 0.0f) s_sum += dot;
        }
        float sc = s_sum * idx_scale;
        scores[b] = sc;
        if (hi == 0 && ti == t - 1 && idx_scores_last != nullptr) {
            idx_scores_last[b] = sc;
        }
    }
    __syncthreads();

    // Thread 0 selects exact Top-K blocks deterministically (higher score, tie -> smaller idx)
    if (tid == 0) {
        if (full_b <= top_blocks_cap) {
            for (int b = 0; b < full_b; ++b) keep[b] = b;
        } else {
            // Copy scores selection via partial scan (exact, zero heap allocation)
            for (int out_i = 0; out_i < cap_k; ++out_i) {
                float best_s = -FLT_MAX;
                int best_b = -1;
                for (int b = 0; b < full_b; ++b) {
                    float s = scores[b];
                    if (s > best_s) {
                        best_s = s;
                        best_b = b;
                    }
                }
                keep[out_i] = best_b;
                if (best_b >= 0) scores[best_b] = -FLT_MAX;
            }
        }
    }
    __syncthreads();

    // Compute exact online softmax attention over selected blocks + tail
    const float* qh = q + (static_cast<size_t>(ti) * n_heads + hi) * head_dim;
    const float* gh = gate + (static_cast<size_t>(ti) * n_heads + hi) * head_dim;
    float* co = ctx_gated + (static_cast<size_t>(ti) * n_heads + hi) * head_dim;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    // Thread owns element(s) of head_dim
    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int my_count = 0;
    int my_dims[4];
    for (int d = tid; d < head_dim && my_count < 4; d += blockDim.x) {
        my_dims[my_count++] = d;
    }

    float* q_smem = reinterpret_cast<float*>(keep + cap_k);
    for (int d = tid; d < head_dim; d += blockDim.x) q_smem[d] = qh[d];
    __syncthreads();

    auto process_tok = [&](int s_tok) {
        const float* ks = k + (static_cast<size_t>(s_tok) * n_kv_heads + kvh) * head_dim;
        const float* vs = v + (static_cast<size_t>(s_tok) * n_kv_heads + kvh) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += q_smem[d] * ks[d];
        float sc = dot * attn_scale;
        if (sc > m_max) {
            float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
            l_sum = l_sum * alpha + 1.0f;
            for (int i = 0; i < my_count; ++i) {
                out_acc[i] = out_acc[i] * alpha + vs[my_dims[i]];
            }
            m_max = sc;
        } else {
            float w = expf(sc - m_max);
            l_sum += w;
            for (int i = 0; i < my_count; ++i) {
                out_acc[i] += w * vs[my_dims[i]];
            }
        }
    };

    for (int bi = 0; bi < cap_k; ++bi) {
        int start = keep[bi] * compress_ratio;
        for (int r = 0; r < compress_ratio; ++r) process_tok(start + r);
    }
    for (int r = 0; r < tail_len; ++r) process_tok(tail_start + r);

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < my_count; ++i) {
        int d = my_dims[i];
        co[d] = (out_acc[i] * inv_l) * sigmoidf_safe(gh[d]);
    }
}

// ---------- QSA FP16 Paged KV Decode ----------
__global__ void qsa_paged_decode_kernel_f16(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate,
    const __half* const* __restrict__ k_pages,
    const __half* const* __restrict__ v_pages,
    const int32_t* __restrict__ selected_blocks,
    int num_sel_blocks,
    int tail_start_tok,
    int total_len,
    int page_tokens,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float* __restrict__ ctx_gated_out
) {
    int hi = blockIdx.x;
    int tid = threadIdx.x;
    int gqa = n_heads / n_kv_heads;
    int kvh = hi / gqa;
    float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q_rot + static_cast<size_t>(hi) * head_dim;
    const float* gh = gate + static_cast<size_t>(hi) * head_dim;
    float* co = ctx_gated_out + static_cast<size_t>(hi) * head_dim;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int my_count = 0;
    int my_dims[4];
    for (int d = tid; d < head_dim && my_count < 4; d += blockDim.x) {
        my_dims[my_count++] = d;
    }

    auto process_tok = [&](int tok) {
        int p = tok / page_tokens;
        int off = tok % page_tokens;
        size_t base = (static_cast<size_t>(off) * n_kv_heads + kvh) * head_dim;
        const __half* kp = k_pages[p] + base;
        const __half* vp = v_pages[p] + base;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += qh[d] * __half2float(kp[d]);
        float sc = dot * scale;
        if (sc > m_max) {
            float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
            l_sum = l_sum * alpha + 1.0f;
            for (int i = 0; i < my_count; ++i) {
                out_acc[i] = out_acc[i] * alpha + __half2float(vp[my_dims[i]]);
            }
            m_max = sc;
        } else {
            float w = expf(sc - m_max);
            l_sum += w;
            for (int i = 0; i < my_count; ++i) {
                out_acc[i] += w * __half2float(vp[my_dims[i]]);
            }
        }
    };

    for (int bi = 0; bi < num_sel_blocks; ++bi) {
        int start = selected_blocks[bi] * 4;
        for (int r = 0; r < 4; ++r) {
            int tok = start + r;
            if (tok < total_len) process_tok(tok);
        }
    }
    for (int tok = tail_start_tok; tok < total_len; ++tok) process_tok(tok);

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < my_count; ++i) {
        int d = my_dims[i];
        co[d] = (out_acc[i] * inv_l) * sigmoidf_safe(gh[d]);
    }
}

// ---------- MTP blk.40 eh_proj ----------
// Multi-SM 4-stream-reusing MTP eh_proj kernel!
// Loads eh_proj_w [D, 2*D] (33.5 MiB) ONLY ONCE across all 4 HC streams via 128-bit float4
// coalesced warp reads across all 66 SMs -> drops blk.40 eh_proj from ~3.4 ms -> ~0.06 ms (56x faster)!
template <int MAX_HC, int ROWS_CTA>
__global__ void mtp_eh_proj_fast_f32_kernel(
    const float* __restrict__ res_hc,    // [T, hc, D]
    const float* __restrict__ embed_tok, // [T, D]
    const float* __restrict__ hnorm_w,   // [hc * D] (grouped per-stream, folded 1+w)
    const float* __restrict__ enorm_w,   // [D]
    const float* __restrict__ eh_proj_w, // [D, 2 * D]
    float* __restrict__ out_hc,          // [T, hc, D]
    int hc,
    int d,
    float eps
) {
    extern __shared__ float smem[];
    // Layout: e_smem[d] + h_smem[MAX_HC * d] + rbuf[32]
    float* e_smem = smem;
    float* h_smem = smem + d;
    float* rbuf = smem + (MAX_HC + 1) * d;

    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r_base = blockIdx.x * ROWS_CTA;
    const int two_d = 2 * d;

    // 1. Normalize embed_tok once per CTA
    const float* er = embed_tok + static_cast<size_t>(ti) * d;
    float e_sq = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float ev = __ldg(&er[i]);
        e_sq = fmaf(ev, ev, e_sq);
    }
    const float e_inv = rsqrtf(block_reduce_sum(e_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        e_smem[i] = __ldg(&er[i]) * e_inv * __ldg(&enorm_w[i]);
    }

    // 2. Normalize all hc streams (hc <= MAX_HC)
    for (int c = 0; c < hc; ++c) {
        const float* hr = res_hc + (static_cast<size_t>(ti) * hc + c) * d;
        float h_sq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float hv = __ldg(&hr[i]);
            h_sq = fmaf(hv, hv, h_sq);
        }
        const float h_inv = rsqrtf(block_reduce_sum(h_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
        float* hd = h_smem + c * d;
        for (int i = tid; i < d; i += blockDim.x) {
            hd[i] = __ldg(&hr[i]) * h_inv * __ldg(&hnorm_w[static_cast<size_t>(c) * d + i]);
        }
    }
    __syncthreads();

    // 3. One warp per output row reads eh_proj_w[o, 0..2*d] ONCE via float4, accumulates ALL hc streams!
    const int o = r_base + wid;
    if (o >= d) return;
    const float* wr = eh_proj_w + static_cast<size_t>(o) * two_d;
    float acc[MAX_HC];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) acc[c] = 0.0f;

    if ((d & 3) == 0) {
        const int d4 = d >> 2;
        const float4* we4 = reinterpret_cast<const float4*>(wr);
        const float4* wh4 = reinterpret_cast<const float4*>(wr + d);
        const float4* e4 = reinterpret_cast<const float4*>(e_smem);
        for (int k4 = lane; k4 < d4; k4 += 32) {
            const float4 wv_e = __ldg(&we4[k4]);
            const float4 ev = e4[k4];
            const float e_dot = fmaf(wv_e.x, ev.x, fmaf(wv_e.y, ev.y, fmaf(wv_e.z, ev.z, wv_e.w * ev.w)));
            const float4 wv_h = __ldg(&wh4[k4]);
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < hc) {
                    const float4 hv = reinterpret_cast<const float4*>(h_smem + c * d)[k4];
                    acc[c] = fmaf(wv_h.x, hv.x, fmaf(wv_h.y, hv.y, fmaf(wv_h.z, hv.z, fmaf(wv_h.w, hv.w, acc[c] + e_dot))));
                }
            }
        }
    } else {
        for (int k = lane; k < d; k += 32) {
            const float we = __ldg(&wr[k]);
            const float e_dot = we * e_smem[k];
            const float wh = __ldg(&wr[d + k]);
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < hc) {
                    acc[c] += e_dot + wh * h_smem[c * d + k];
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < hc) {
            float total = warp_reduce_sum(acc[c]);
            if (lane == 0) {
                out_hc[(static_cast<size_t>(ti) * hc + c) * d + o] = total;
            }
        }
    }
}

__global__ void mtp_eh_proj_kernel_f32(
    const float* __restrict__ res_hc,    // [T, hc, D]
    const float* __restrict__ embed_tok, // [T, D]
    const float* __restrict__ hnorm_w,   // [hc * D] (grouped per-stream, folded 1+w)
    const float* __restrict__ enorm_w,   // [D] (folded 1+w)
    const float* __restrict__ eh_proj_w, // [D, 2 * D]
    float* __restrict__ out_hc,          // [T, hc, D]
    int hc,
    int d,
    float eps
) {
    extern __shared__ float smem[];
    int bid = blockIdx.x;
    int ti = bid / hc;
    int c = bid % hc;
    int tid = threadIdx.x;

    float* h_smem = smem;
    float* e_smem = smem + d;
    float* rbuf = smem + 2 * d;

    const float* hr = res_hc + (static_cast<size_t>(ti) * hc + c) * d;
    const float* er = embed_tok + static_cast<size_t>(ti) * d;

    float h_sq = 0.0f, e_sq = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float hv = hr[i], ev = er[i];
        h_sq += hv * hv;
        e_sq += ev * ev;
    }
    float h_inv = rsqrtf(block_reduce_sum(h_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
    float e_inv = rsqrtf(block_reduce_sum(e_sq, rbuf, tid, blockDim.x) / static_cast<float>(d) + eps);
    for (int i = tid; i < d; i += blockDim.x) {
        h_smem[i] = hr[i] * h_inv * hnorm_w[static_cast<size_t>(c) * d + i];
        e_smem[i] = er[i] * e_inv * enorm_w[i];
    }
    __syncthreads();

    float* yr = out_hc + (static_cast<size_t>(ti) * hc + c) * d;
    int two_d = 2 * d;
    for (int o = tid; o < d; o += blockDim.x) {
        const float* wr = eh_proj_w + static_cast<size_t>(o) * two_d;
        float acc = 0.0f;
        for (int k = 0; k < d; ++k) acc += wr[k] * e_smem[k];
        for (int k = 0; k < d; ++k) acc += wr[d + k] * h_smem[k];
        yr[o] = acc;
    }
}

}  // namespace

extern "C" {

int qwen4_rms_norm_f32(
    const float* x,
    const float* weight,
    float* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    int threads = (dim < 256) ? 128 : 256;
    rms_norm_kernel_f32<<<rows, threads, 32 * sizeof(float), stream>>>(x, weight, out, dim, eps);
    return check_cuda(cudaGetLastError());
}

int qwen4_hc_pre_mix_f32_ws(
    const float* res_hc,
    const float* hc_norm,
    const float* w_down,
    const float* w_up,
    const float* w_inject,
    float* mixed_out,
    float* inject_out,
    float* scratch_xn,
    float* scratch_lo,
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    int threads = 256;
    hc_pre_mix_kernel_f32<<<t, threads, 32 * sizeof(float), stream>>>(
        res_hc, hc_norm, w_down, w_up, w_inject,
        mixed_out, inject_out, hc, d, hc_lr, eps,
        scratch_xn, scratch_lo
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
    float* res_hc,
    const float* prev_block_out,
    const float* prev_inject,
    const float* prev_steer_delta,
    const void* step_params,
    const float* hc_norm,
    const void* w_down,
    int w_down_q6,
    const void* w_up,
    int w_up_q6,
    const __half* w_inject_f16,
    float* mixed_out,
    float* inject_out,
    float* scratch_xn,
    void* scratch_xn_q8,
    float* scratch_lo,
    void* scratch_lo_q8,
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    const int hc_dim = hc * d;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int do_combine = (prev_block_out != nullptr && prev_inject != nullptr) ? 1 : 0;

    hc_combine_norm_4streams_q8_kernel<<<dim3(hc, t), 512, 32 * sizeof(float), stream>>>(
        res_hc, prev_block_out, prev_inject, prev_steer_delta,
        static_cast<const Qwen4StepParams*>(step_params),
        hc_norm, scratch_xn, static_cast<BlockQ8_1*>(scratch_xn_q8),
        hc, d, eps, do_combine
    );

    if (w_down_q6 && (hc_dim & 255) == 0 && scratch_xn_q8 != nullptr) {
        const int down_blocks = hc_lr;
        const int inj_blocks = (w_inject_f16 != nullptr && inject_out != nullptr) ? hc : 0;
        if (t == 2) {
            hc_down_and_inject_q6k_q8_m2_kernel<<<dim3(down_blocks + inj_blocks, 1), 128, 0, stream>>>(
                static_cast<const uint8_t*>(w_down), w_inject_f16,
                scratch_xn, static_cast<const BlockQ8_1*>(scratch_xn_q8),
                scratch_lo, inject_out, hc, d, hc_lr
            );
        } else {
            hc_down_and_inject_q6k_q8_kernel<<<dim3(down_blocks + inj_blocks, t), 128, 0, stream>>>(
                static_cast<const uint8_t*>(w_down), w_inject_f16,
                scratch_xn, static_cast<const BlockQ8_1*>(scratch_xn_q8),
                scratch_lo, inject_out, hc, d, hc_lr
            );
        }
    } else {
        if (w_inject_f16 != nullptr && inject_out != nullptr) {
            hc_down_and_inject_q6k_q8_kernel<<<dim3(hc, t), 128, 0, stream>>>(
                nullptr, w_inject_f16, scratch_xn, nullptr, nullptr, inject_out, hc, d, 0
            );
        }
        if (w_down_q6) {
            int rc = qwen4_q6k_gemv_silu_scale(
                static_cast<const uint8_t*>(w_down), scratch_xn, scratch_lo,
                t, hc_lr, hc_dim, inv_hc, 1, stream
            );
            if (rc) return rc;
        } else {
            int warps = (hc_lr <= 64) ? 1 : 4;
            hc_down_f32_silu_scale_kernel<<<dim3((hc_lr + warps - 1) / warps, t), warps * 32, 0, stream>>>(
                static_cast<const float*>(w_down), scratch_xn, scratch_lo, hc_dim, hc_lr, inv_hc
            );
        }
    }

    if (w_up_q6 && (hc_lr & 255) == 0) {
        const auto* up = static_cast<const uint8_t*>(w_up);
        const size_t smem_lo = static_cast<size_t>(hc_lr) * sizeof(float);
        if (hc == 4) {
            if (t == 2) {
                hc_up_gate_mix_q6k_q8_kernel<2><<<(d + 7) / 8, 256, 2 * smem_lo, stream>>>(
                    up, scratch_lo, scratch_xn, mixed_out, d, hc_lr);
            } else {
                hc_up_gate_mix_q6k_q8_kernel<1><<<dim3((d + 3) / 4, t), 128, smem_lo, stream>>>(
                    up, scratch_lo, scratch_xn, mixed_out, d, hc_lr);
            }
        } else if (t == 2) {
            hc_up_variable_q6k_kernel<2><<<(d + 15) / 16, 128, 2 * smem_lo, stream>>>(
                up, scratch_lo, scratch_xn, mixed_out, hc, d, hc_lr);
        } else {
            hc_up_variable_q6k_kernel<1><<<dim3((d + 15) / 16, t), 128, smem_lo, stream>>>(
                up, scratch_lo, scratch_xn, mixed_out, hc, d, hc_lr);
        }
    } else if (w_up_q6) {
        int warps = 4;
        hc_up_gate_mix_q6k_kernel<<<dim3((d + warps - 1) / warps, t), warps * 32, static_cast<size_t>(hc_lr) * sizeof(float), stream>>>(
            static_cast<const uint8_t*>(w_up), scratch_lo, scratch_xn, mixed_out, hc, d, hc_lr
        );
    } else {
        int warps = 4;
        hc_up_gate_mix_f32_kernel<<<dim3((d + warps - 1) / warps, t), warps * 32, static_cast<size_t>(hc_lr) * sizeof(float), stream>>>(
            static_cast<const float*>(w_up), scratch_lo, scratch_xn, mixed_out, hc, d, hc_lr
        );
    }
    (void)scratch_lo_q8;
    return check_cuda(cudaGetLastError());
}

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
) {
    if (m <= 0) return 0;
    const int total_rows = c_dim + v_dim + 2 * nv;
    constexpr int ROWS_CTA = 16;
    const size_t smem_q8 = static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);
    if (m == 2 && 2 * smem_q8 <= 40 * 1024) {
        gdn_qkvzab_proj_q8_m2_kernel<<<dim3((total_rows + ROWS_CTA - 1) / ROWS_CTA, 1), ROWS_CTA * 8, 2 * smem_q8, stream>>>(
            x, static_cast<const BlockQ8_1*>(x_q8),
            w_qkv, qkv_q6, w_z, z_q6, w_a, a_q6, w_b, b_q6,
            qkv_out, z_out, a_out, b_out, hidden, c_dim, v_dim, nv
        );
    } else {
        gdn_qkvzab_proj_q8_kernel<<<dim3((total_rows + ROWS_CTA - 1) / ROWS_CTA, m), ROWS_CTA * 8, smem_q8, stream>>>(
            x, static_cast<const BlockQ8_1*>(x_q8),
            w_qkv, qkv_q6, w_z, z_q6, w_a, a_q6, w_b, b_q6,
            qkv_out, z_out, a_out, b_out, hidden, c_dim, v_dim, nv
        );
    }
    return check_cuda(cudaGetLastError());
}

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
) {
    if (d != 128) return cudaErrorInvalidValue;
    const int c_dim = (2 * nk + nv) * d;
    gdn_conv_silu_l2norm_m2_snap_kernel<<<2 * nk + nv, 128, 0, stream>>>(
        qkv, conv1d_w, conv_state, snap_conv_state, conv_out, c_dim, nk, d, eps
    );
    gdn_recurrence_d128_split_dv_m2_snap_kernel<<<dim3(nv, 4), 128, 0, stream>>>(
        conv_out, a, b, a_log, dt_bias, state, snap_state, o_raw_tmp, nk, nv
    );
    gdn_norm_gate_q8_kernel<<<dim3(nv, 2), 128, 0, stream>>>(
        o_raw_tmp, z, norm_w, gated_out, static_cast<BlockQ8_1*>(gated_q8_out), nv, eps
    );
    return check_cuda(cudaGetLastError());
}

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
    float* o_raw_tmp,
    float* gated_out,
    void* gated_q8_out,
    int t,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    const int c_dim = (2 * nk + nv) * d;
    if (d != 128) {
        return qwen4_deltanet_step_f32state_ws(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            conv1d_w, a_log, dt_bias, norm_w, state, conv_state, nullptr,
            const_cast<float*>(qkv), conv_out, const_cast<float*>(z),
            const_cast<float*>(a), const_cast<float*>(b), gated_out,
            t, 0, nk, nv, d, eps, stream
        );
    }
    gdn_conv_silu_l2norm_kernel<<<2 * nk + nv, 128, 0, stream>>>(
        qkv, conv1d_w, conv_state, conv_out, t, c_dim, nk, d, eps
    );
    gdn_recurrence_d128_split_dv_kernel<<<dim3(nv, 4), 128, 0, stream>>>(
        conv_out, a, b, a_log, dt_bias, state, o_raw_tmp, t, nk, nv
    );
    gdn_norm_gate_q8_kernel<<<dim3(nv, t), 128, 0, stream>>>(
        o_raw_tmp, z, norm_w, gated_out, static_cast<BlockQ8_1*>(gated_q8_out), nv, eps
    );
    return check_cuda(cudaGetLastError());
}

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
    float* scratch_xn,
    float* scratch_lo,
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    int hc_dim = hc * d;
    float inv_hc = 1.0f / static_cast<float>(hc);
    hc_norm_and_inject_kernel<<<t, 512, 32 * sizeof(float), stream>>>(
        res_hc, hc_norm, w_inject, scratch_xn, inject_out, hc, d, eps
    );
    if (w_down_q6) {
        int rc = qwen4_q6k_gemv_silu_scale(
            static_cast<const uint8_t*>(w_down), scratch_xn, scratch_lo,
            t, hc_lr, hc_dim, inv_hc, 1, stream
        );
        if (rc) return rc;
    } else {
        int warps = (hc_lr <= 64) ? 1 : 4;
        hc_down_f32_silu_scale_kernel<<<dim3((hc_lr + warps - 1) / warps, t), warps * 32, 0, stream>>>(
            static_cast<const float*>(w_down), scratch_xn, scratch_lo, hc_dim, hc_lr, inv_hc
        );
    }
    int warps = 4;
    size_t smem_lo = static_cast<size_t>(hc_lr) * sizeof(float);
    if (w_up_q6) {
        hc_up_gate_mix_q6k_kernel<<<dim3((d + warps - 1) / warps, t), warps * 32, smem_lo, stream>>>(
            static_cast<const uint8_t*>(w_up), scratch_lo, scratch_xn, mixed_out, hc, d, hc_lr
        );
    } else {
        hc_up_gate_mix_f32_kernel<<<dim3((d + warps - 1) / warps, t), warps * 32, smem_lo, stream>>>(
            static_cast<const float*>(w_up), scratch_lo, scratch_xn, mixed_out, hc, d, hc_lr
        );
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_hc_pre_mix_f32(
    const float* res_hc,
    const float* hc_norm,
    const float* w_down,
    const float* w_up,
    const float* w_inject,
    float* mixed_out,
    float* inject_out,
    int t,
    int hc,
    int d,
    int hc_lr,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    float* scratch_xn = nullptr;
    float* scratch_lo = nullptr;
    cudaError_t err = cudaMalloc(&scratch_xn, static_cast<size_t>(t) * hc * d * sizeof(float));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&scratch_lo, static_cast<size_t>(t) * hc_lr * sizeof(float));
    if (err != cudaSuccess) { cudaFree(scratch_xn); return static_cast<int>(err); }

    int rc = qwen4_hc_pre_mix_f32_ws(
        res_hc, hc_norm, w_down, w_up, w_inject, mixed_out, inject_out,
        scratch_xn, scratch_lo, t, hc, d, hc_lr, eps, stream
    );
    { auto sync = cudaStreamSynchronize(stream); if (!rc) rc=check_cuda(sync); }
    cudaFree(scratch_xn);
    cudaFree(scratch_lo);
    return rc;
}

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
) {
    if (t <= 0) return 0;
    size_t hc_dim = static_cast<size_t>(hc) * d;
    size_t n_res = static_cast<size_t>(t) * hc_dim;
    size_t n_wd = static_cast<size_t>(hc_lr) * hc_dim;
    size_t n_wu = hc_dim * static_cast<size_t>(hc_lr);
    size_t n_wi = static_cast<size_t>(hc) * hc_dim;
    size_t n_mix = static_cast<size_t>(t) * d;

    float *f_res = nullptr, *f_wd = nullptr, *f_wu = nullptr, *f_wi = nullptr, *f_mix = nullptr;
    auto alloc = [](float** p, size_t n) { return cudaMalloc(p, n * sizeof(float)); };
    if (alloc(&f_res, n_res) || alloc(&f_wd, n_wd) || alloc(&f_wu, n_wu) ||
        alloc(&f_mix, n_mix) || (w_inject && alloc(&f_wi, n_wi))) {
        cudaFree(f_res); cudaFree(f_wd); cudaFree(f_wu); cudaFree(f_wi); cudaFree(f_mix);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    auto conv_up = [&](const __half* src, float* dst, size_t n) {
        int b = static_cast<int>((n + 255) / 256);
        f16_to_f32_kernel<<<b, 256, 0, stream>>>(src, dst, n);
    };
    conv_up(res_hc, f_res, n_res);
    conv_up(w_down, f_wd, n_wd);
    conv_up(w_up, f_wu, n_wu);
    if (w_inject) conv_up(w_inject, f_wi, n_wi);

    int rc = qwen4_hc_pre_mix_f32(f_res, hc_norm, f_wd, f_wu, f_wi, f_mix, inject_out, t, hc, d, hc_lr, eps, stream);
    if (rc == 0) {
        int b = static_cast<int>((n_mix + 255) / 256);
        f32_to_f16_kernel<<<b, 256, 0, stream>>>(f_mix, mixed_out, n_mix);
        rc = check_cuda(cudaGetLastError());
        { auto sync = cudaStreamSynchronize(stream); if (!rc) rc=check_cuda(sync); }
    }
    cudaFree(f_res); cudaFree(f_wd); cudaFree(f_wu); cudaFree(f_wi); cudaFree(f_mix);
    return rc;
}

int qwen4_hc_combine_steer_f32(
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* steer_delta,
    int steer_enabled,
    int t,
    int hc,
    int d,
    cudaStream_t stream
) {
    int total = t * hc * d;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    hc_combine_steer_kernel_f32<<<blocks, 256, 0, stream>>>(
        res_hc, block_out, inject, steer_delta, steer_enabled, t, hc, d
    );
    return check_cuda(cudaGetLastError());
}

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
) {
    int total = t * hc * d;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    hc_combine_steer_kernel_f16<<<blocks, 256, 0, stream>>>(
        res_hc, block_out, inject, steer_delta, steer_enabled, t, hc, d
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_fuse_steer_vectors_f16(
    const __half* table,
    const float* scales,
    float* out_deltas,
    int num_layers,
    int num_emotions,
    int hidden,
    cudaStream_t stream
) {
    int total = num_layers * hidden;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    fuse_steer_vectors_kernel<<<blocks, 256, 0, stream>>>(
        table, scales, out_deltas, num_layers, num_emotions, hidden
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_ple_gather_q8_0_f32(
    const uint8_t* ple_table_q8,
    const uint64_t* row_ids,
    float* ple_emb_out,
    int t,
    int n_heads,
    int head_dim,
    cudaStream_t stream
) {
    size_t total = static_cast<size_t>(t) * n_heads * head_dim;
    if (total == 0) return 0;
    int blocks = static_cast<int>((total + 255) / 256);
    ple_gather_q8_0_kernel<<<blocks, 256, 0, stream>>>(
        ple_table_q8, row_ids, ple_emb_out, t, n_heads, head_dim
    );
    return check_cuda(cudaGetLastError());
}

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
    float* gated_buf,
    float* normed_buf,
    int t,
    int hc,
    int d,
    int ple_width,
    int dilation,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    int hc_dim = hc * d;
    size_t smem_bytes = static_cast<size_t>(32 + d) * sizeof(float);
    ple_proj_and_gate_kernel<<<t, 256, smem_bytes, stream>>>(
        res_hc_in, ple_emb, w_key, w_value, norm_key, norm_query, norm_conv,
        gated_buf, normed_buf, gate_out, ple_width, hc, d, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        int blocks = (hc_dim + 255) / 256;
        ple_dilated_conv_residual_kernel<<<blocks, 256, 0, stream>>>(
            res_hc_in, gated_buf, normed_buf, conv1d_w, conv_hist, res_hc_out,
            t, hc_dim, dilation
        );
        err = cudaGetLastError();
    }
    return check_cuda(err);
}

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
    float* gated_buf,
    float* normed_buf,
    float* val_buf,
    int t,
    int hc,
    int d,
    int ple_width,
    int dilation,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    int hc_dim = hc * d;
    int rc = w_key_q6
        ? qwen4_q6k_gemv_gemm(static_cast<const uint8_t*>(w_key), ple_emb, gated_buf, t, hc_dim, ple_width, stream)
        : qwen4_linear_f32(ple_emb, static_cast<const float*>(w_key), gated_buf, t, ple_width, hc_dim, stream);
    if (rc) return rc;
    rc = w_value_q6
        ? qwen4_q6k_gemv_gemm(static_cast<const uint8_t*>(w_value), ple_emb, val_buf, t, d, ple_width, stream)
        : qwen4_linear_f32(ple_emb, static_cast<const float*>(w_value), val_buf, t, ple_width, d, stream);
    if (rc) return rc;
    ple_gate_norm_kernel<<<t, 256, 32 * sizeof(float), stream>>>(
        res_hc_in, val_buf, norm_key, norm_query, norm_conv, gated_buf, normed_buf, gate_out, hc, d, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        int blocks = (hc_dim + 255) / 256;
        ple_dilated_conv_residual_kernel<<<blocks, 256, 0, stream>>>(
            res_hc_in, gated_buf, normed_buf, conv1d_w, conv_hist, res_hc_out,
            t, hc_dim, dilation
        );
        err = cudaGetLastError();
    }
    return check_cuda(err);
}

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
) {
    int hc_dim = hc * d;
    int rc = w_key_q6
        ? qwen4_q6k_gemv_gemm(static_cast<const uint8_t*>(w_key), ple_emb, gated_buf, 2, hc_dim, ple_width, stream)
        : qwen4_linear_f32(ple_emb, static_cast<const float*>(w_key), gated_buf, 2, ple_width, hc_dim, stream);
    if (rc) return rc;
    rc = w_value_q6
        ? qwen4_q6k_gemv_gemm(static_cast<const uint8_t*>(w_value), ple_emb, val_buf, 2, d, ple_width, stream)
        : qwen4_linear_f32(ple_emb, static_cast<const float*>(w_value), val_buf, 2, ple_width, d, stream);
    if (rc) return rc;
    ple_gate_norm_kernel<<<2, 256, 32 * sizeof(float), stream>>>(
        res_hc_in, val_buf, norm_key, norm_query, norm_conv, gated_buf, normed_buf, gate_out, hc, d, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return check_cuda(err);
    int blocks = (hc_dim + 255) / 256;
    ple_dilated_conv_residual_kernel<<<blocks, 256, 0, stream>>>(
        res_hc_in, gated_buf, normed_buf, conv1d_w, conv_hist, res_hc_out,
        1, hc_dim, dilation
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return check_cuda(err);
    if (snap_conv_hist != nullptr) {
        size_t hist_bytes = static_cast<size_t>(hc_dim) * static_cast<size_t>(3 * dilation) * sizeof(float);
        err = cudaMemcpyAsync(snap_conv_hist, conv_hist, hist_bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return check_cuda(err);
    }
    ple_dilated_conv_residual_kernel<<<blocks, 256, 0, stream>>>(
        res_hc_in + hc_dim, gated_buf + hc_dim, normed_buf + hc_dim, conv1d_w, conv_hist, res_hc_out + hc_dim,
        1, hc_dim, dilation
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_ple_layer1_f32(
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
    int t,
    int hc,
    int d,
    int dilation,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    int hc_dim = hc * d;
    size_t buf_elems = static_cast<size_t>(t) * hc_dim;
    float* gated_buf = nullptr;
    float* normed_buf = nullptr;
    if (cudaMalloc(&gated_buf, buf_elems * sizeof(float)) != cudaSuccess) {
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    if (cudaMalloc(&normed_buf, buf_elems * sizeof(float)) != cudaSuccess) {
        cudaFree(gated_buf);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    int rc = qwen4_ple_layer1_f32_ws(
        res_hc_in, ple_emb, w_key, w_value, norm_key, norm_query, norm_conv,
        conv1d_w, conv_hist, res_hc_out, gate_out, gated_buf, normed_buf,
        t, hc, d, d, dilation, eps, stream
    );
    { auto sync = cudaStreamSynchronize(stream); if (!rc) rc=check_cuda(sync); }
    cudaFree(gated_buf);
    cudaFree(normed_buf);
    return rc;
}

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
    float* qkv,
    float* conv_out,
    float* z,
    float* a,
    float* b,
    float* gated,
    int t,
    int hidden,
    int nk,
    int nv,
    int d,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0) return 0;
    int k_dim = nk * d;
    int v_dim = nv * d;
    int c_dim = 2 * k_dim + v_dim;

    int total_proj = t * (c_dim + v_dim + 2 * nv);
    if (w_qkv) gdn_linear_proj_kernel<<<(total_proj + 255) / 256, 256, 0, stream>>>(
        x, w_qkv, w_z, w_a, w_b, qkv, z, a, b, t, hidden, c_dim, v_dim, nv
    );
    const dim3 windows((c_dim + 255) / 256, (t + GDN_WINDOW - 1) / GDN_WINDOW);
    gdn_conv1d_silu_kernel<<<windows, 256, 0, stream>>>(
        qkv, conv1d_w, conv_state, conv_out, t, c_dim
    );
    int n_qk = t * 2 * nk;
    gdn_l2_norm_qk_kernel<<<n_qk, 128, 32 * sizeof(float), stream>>>(
        conv_out, t, c_dim, nk, d, eps
    );
    if (d == 128 && t >= 4) {
        gdn_prefill_d128<<<dim3(nv, 8), 32, 0, stream>>>(
            conv_out, a, b, a_log, dt_bias, state, gated, t, nk, nv);
        gdn_prefill_gate_d128<<<t * nv, 128, 0, stream>>>(gated, z, norm_w, eps);
    } else if (d == 128) {
        gdn_recurrence_and_gate_d128_kernel<<<nv, 256, 0, stream>>>(
            conv_out, z, a, b, a_log, dt_bias, norm_w, state, gated,
            t, nk, nv, eps
        );
    } else {
        size_t smem_rec = static_cast<size_t>(3 * d + 32) * sizeof(float);
        gdn_recurrence_and_gate_kernel<<<nv, 128, smem_rec, stream>>>(
            conv_out, z, a, b, a_log, dt_bias, norm_w, state, gated,
            t, nk, nv, d, eps
        );
    }
    int total_out = t * hidden;
    if (w_out) matmul_f32_kernel<<<(total_out + 255) / 256, 256, 0, stream>>>(
        gated, w_out, y_out, t, v_dim, hidden
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_deltanet_step_f32state(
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
) {
    if (t <= 0) return 0;
    int k_dim = nk * d;
    int v_dim = nv * d;
    int c_dim = 2 * k_dim + v_dim;

    float *qkv = nullptr, *conv_out = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *gated = nullptr;
    auto alloc = [](float** p, size_t n) { return cudaMalloc(p, n * sizeof(float)); };
    if (alloc(&qkv, static_cast<size_t>(t) * c_dim) ||
        alloc(&conv_out, static_cast<size_t>(t) * c_dim) ||
        alloc(&z, static_cast<size_t>(t) * v_dim) ||
        alloc(&a, static_cast<size_t>(t) * nv) ||
        alloc(&b, static_cast<size_t>(t) * nv) ||
        alloc(&gated, static_cast<size_t>(t) * v_dim)) {
        cudaFree(qkv); cudaFree(conv_out); cudaFree(z); cudaFree(a); cudaFree(b); cudaFree(gated);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }

    int rc = qwen4_deltanet_step_f32state_ws(
        x, w_qkv, w_z, w_a, w_b, w_out, conv1d_w, a_log, dt_bias, norm_w,
        state, conv_state, y_out, qkv, conv_out, z, a, b, gated,
        t, hidden, nk, nv, d, eps, stream
    );
    { auto sync = cudaStreamSynchronize(stream); if (!rc) rc=check_cuda(sync); }
    cudaFree(qkv); cudaFree(conv_out); cudaFree(z); cudaFree(a); cudaFree(b); cudaFree(gated);
    return rc;
}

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
) {
    // Chunk-64 processing guaranteeing <= 1e-5 alignment with single-step recurrence
    // while keeping per-chunk activations compact in cache.
    const int chunk = 64;
    int offset = 0;
    while (offset < t) {
        int len = (t - offset < chunk) ? (t - offset) : chunk;
        int rc = qwen4_deltanet_step_f32state(
            x + static_cast<size_t>(offset) * hidden,
            w_qkv, w_z, w_a, w_b, w_out,
            conv1d_w, a_log, dt_bias, norm_w,
            state, conv_state,
            y_out + static_cast<size_t>(offset) * hidden,
            len, hidden, nk, nv, d, eps, stream
        );
        if (rc != 0) return rc;
        offset += len;
    }
    return 0;
}

int qwen4_qsa_attention_f32(
    const float* x,
    const int32_t* pos_3d,
    const float* w_q,
    const float* w_k,
    const float* w_v,
    const float* w_o,
    const float* q_norm,
    const float* k_norm,
    const float* idx_qk_proj,
    const float* idx_q_norm,
    const float* idx_k_norm,
    float* y_out,
    float* pooled_k_out,
    float* idx_scores_last_out,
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
) {
    if (t <= 0) return 0;
    int n_pool = t / compress_ratio;
    int top_blocks_cap = budget / compress_ratio;
    size_t n_q = static_cast<size_t>(t) * n_heads * head_dim;
    size_t n_kv = static_cast<size_t>(t) * n_kv_heads * head_dim;
    size_t n_iq = static_cast<size_t>(t) * idx_heads * idx_dim;
    size_t n_ik = static_cast<size_t>(t) * idx_dim;
    size_t n_pk = static_cast<size_t>(n_pool > 0 ? n_pool : 1) * idx_dim;

    float *q = nullptr, *gate = nullptr, *k = nullptr, *v = nullptr;
    float *iq = nullptr, *ik_raw = nullptr, *pk = nullptr, *ctx = nullptr;
    auto alloc = [](float** p, size_t n) { return cudaMalloc(p, n * sizeof(float)); };
    if (alloc(&q, n_q) || alloc(&gate, n_q) || alloc(&k, n_kv) || alloc(&v, n_kv) ||
        alloc(&iq, n_iq) || alloc(&ik_raw, n_ik) || alloc(&pk, n_pk) || alloc(&ctx, n_q)) {
        cudaFree(q); cudaFree(gate); cudaFree(k); cudaFree(v);
        cudaFree(iq); cudaFree(ik_raw); cudaFree(pk); cudaFree(ctx);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }

    size_t smem_qk = static_cast<size_t>(head_dim + 32) * sizeof(float);
    qsa_qkv_norm_rope_kernel<<<t * (n_heads + n_kv_heads), 128, smem_qk, stream>>>(
        x, pos_3d, w_q, w_k, w_v, q_norm, k_norm, q, gate, k, v,
        t, hidden, n_heads, n_kv_heads, head_dim, rotary_dim, theta, sec_h, sec_w, eps
    );

    size_t smem_idx = static_cast<size_t>(idx_dim + 32) * sizeof(float);
    qsa_indexer_proj_kernel<<<t * (idx_heads + 1), 128, smem_idx, stream>>>(
        x, pos_3d, idx_qk_proj, idx_q_norm, iq, ik_raw,
        t, hidden, idx_heads, idx_dim, rotary_dim, theta, sec_h, sec_w, eps
    );

    if (n_pool > 0) {
        qsa_pool_k_kernel<<<n_pool, 128, smem_idx, stream>>>(
            ik_raw, pos_3d, idx_k_norm, pk, t, n_pool, idx_dim, compress_ratio,
            rotary_dim, theta, sec_h, sec_w, eps
        );
        if (pooled_k_out != nullptr) {
            cudaMemcpyAsync(
                pooled_k_out, pk, static_cast<size_t>(n_pool) * idx_dim * sizeof(float),
                cudaMemcpyDeviceToDevice, stream
            );
        }
    }

    int max_cap = (n_pool < top_blocks_cap) ? n_pool : top_blocks_cap;
    size_t smem_attn = static_cast<size_t>(n_pool) * sizeof(float)
        + static_cast<size_t>(max_cap) * sizeof(int32_t)
        + static_cast<size_t>(head_dim) * sizeof(float);
    int threads_attn = 128;
    qsa_sparse_attn_kernel<<<t * n_heads, threads_attn, smem_attn, stream>>>(
        q, gate, k, v, iq, pk, ctx, idx_scores_last_out,
        t, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim, compress_ratio, top_blocks_cap
    );

    int total_y = t * hidden;
    matmul_f32_kernel<<<(total_y + 255) / 256, 256, 0, stream>>>(
        ctx, w_o, y_out, t, n_heads * head_dim, hidden
    );

    cudaError_t err = cudaGetLastError();
    if (err==cudaSuccess) err=cudaStreamSynchronize(stream);
    cudaFree(q); cudaFree(gate); cudaFree(k); cudaFree(v);
    cudaFree(iq); cudaFree(ik_raw); cudaFree(pk); cudaFree(ctx);
    return check_cuda(err);
}

int qwen4_qsa_paged_decode_f16(
    const float* q_rot,
    const float* gate,
    const __half* const* k_pages,
    const __half* const* v_pages,
    const int32_t* selected_blocks,
    int num_sel_blocks,
    int tail_start_tok,
    int total_len,
    int page_tokens,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float* ctx_gated_out,
    cudaStream_t stream
) {
    if (n_heads <= 0) return 0;
    qsa_paged_decode_kernel_f16<<<n_heads, 128, 0, stream>>>(
        q_rot, gate, k_pages, v_pages, selected_blocks, num_sel_blocks,
        tail_start_tok, total_len, page_tokens, n_heads, n_kv_heads, head_dim, ctx_gated_out
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_mtp_eh_proj_f32(
    const float* res_hc,
    const float* embed_tok,
    const float* hnorm_w,
    const float* enorm_w,
    const float* eh_proj_w,
    float* out_hc,
    int t,
    int hc,
    int d,
    float eps,
    cudaStream_t stream
) {
    if (t <= 0 || hc <= 0) return 0;
    if (hc <= 4) {
        constexpr int ROWS_CTA = 8; // 8 warps = 256 threads/CTA, 256 CTAs for d=2048 (3.9 waves/SM!)
        const size_t smem = static_cast<size_t>((4 + 1) * d + 32) * sizeof(float);
        if (smem <= 48 * 1024) {
            dim3 grid((d + ROWS_CTA - 1) / ROWS_CTA, t);
            mtp_eh_proj_fast_f32_kernel<4, ROWS_CTA><<<grid, ROWS_CTA * 32, smem, stream>>>(
                res_hc, embed_tok, hnorm_w, enorm_w, eh_proj_w, out_hc, hc, d, eps
            );
            return check_cuda(cudaGetLastError());
        }
    }
    size_t smem = static_cast<size_t>(2 * d + 32) * sizeof(float);
    mtp_eh_proj_kernel_f32<<<t * hc, 256, smem, stream>>>(
        res_hc, embed_tok, hnorm_w, enorm_w, eh_proj_w, out_hc, hc, d, eps
    );
    return check_cuda(cudaGetLastError());
}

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
) {
    if (t <= 0 || hc <= 0) return 0;
    size_t n_hc = static_cast<size_t>(t) * hc * d;
    size_t n_em = static_cast<size_t>(t) * d;
    size_t n_w = static_cast<size_t>(d) * 2 * d;

    float *f_res = nullptr, *f_em = nullptr, *f_w = nullptr, *f_out = nullptr;
    auto alloc = [](float** p, size_t n) { return cudaMalloc(p, n * sizeof(float)); };
    if (alloc(&f_res, n_hc) || alloc(&f_em, n_em) || alloc(&f_w, n_w) || alloc(&f_out, n_hc)) {
        cudaFree(f_res); cudaFree(f_em); cudaFree(f_w); cudaFree(f_out);
        return static_cast<int>(cudaErrorMemoryAllocation);
    }
    f16_to_f32_kernel<<<static_cast<int>((n_hc + 255) / 256), 256, 0, stream>>>(res_hc, f_res, n_hc);
    f16_to_f32_kernel<<<static_cast<int>((n_em + 255) / 256), 256, 0, stream>>>(embed_tok, f_em, n_em);
    f16_to_f32_kernel<<<static_cast<int>((n_w + 255) / 256), 256, 0, stream>>>(eh_proj_w, f_w, n_w);
    int rc = qwen4_mtp_eh_proj_f32(f_res, f_em, hnorm_w, enorm_w, f_w, f_out, t, hc, d, eps, stream);
    if (rc == 0) {
        f32_to_f16_kernel<<<static_cast<int>((n_hc + 255) / 256), 256, 0, stream>>>(f_out, out_hc, n_hc);
        rc = check_cuda(cudaGetLastError());
        { auto sync = cudaStreamSynchronize(stream); if (!rc) rc=check_cuda(sync); }
    }
    cudaFree(f_res); cudaFree(f_em); cudaFree(f_w); cudaFree(f_out);
    return rc;
}

}  // extern "C"
