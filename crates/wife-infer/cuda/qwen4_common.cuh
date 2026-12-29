#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace qwen4 {

constexpr int Q6_K_BLOCK_SIZE = 256;
constexpr int Q6_K_BLOCK_BYTES = 210;
constexpr int Q8_0_BLOCK_SIZE = 32;
constexpr int Q8_0_BLOCK_BYTES = 34;
constexpr int GROUP_SIZE = 128;
constexpr int HUFF_MAX_LEN = 7;
constexpr int HUFF_LUT_SIZE = 128;

// QSA scores are nonnegative. Integer radix selection therefore has the
// same ordering as the original positive FP32 threshold search. Keep the
// two stable groups separate so attention reductions see unchanged IDs.
__device__ __forceinline__ void select_qsa_blocks_256(
    const float* scores, int* ids, int n, int keep
) {
    if (n <= keep || keep <= 0) return;
    __shared__ int bins[256];
    __shared__ unsigned selected;
    __shared__ int remaining;
    __shared__ int offsets[8];
    __shared__ int written;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    if (tid == 0) { selected = 0; remaining = keep; written = 0; }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        bins[tid] = 0;
        __syncthreads();
        const unsigned prefix = selected;
        for (int i = tid; i < n; i += 256) {
            const unsigned bits = __float_as_uint(scores[i]);
            if ((bits & mask) == prefix) {
                const unsigned digit = (bits >> shift) & 255u;
                atomicAdd(&bins[digit], 1);
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int hi = 255 - 8 * lane;
            int sum = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum += bins[hi - j];
            int scan = sum;
            for (int delta = 1; delta < 32; delta <<= 1) {
                int prior = __shfl_up_sync(0xffffffffu, scan, delta);
                if (lane >= delta) scan += prior;
            }
            int rank = remaining - (scan - sum);
            __syncwarp();
            if (rank > 0 && rank <= sum) {
                for (int j = 0; j < 8; ++j) {
                    const int count = bins[hi - j];
                    if (rank <= count) {
                        selected = prefix | (static_cast<unsigned>(hi - j) << shift);
                        remaining = rank;
                        break;
                    }
                    rank -= count;
                }
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned cutoff = selected;
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < n; base += 256) {
            const int i = base + tid;
            const unsigned bits = i < n ? __float_as_uint(scores[i]) : 0u;
            const bool emit = i < n && (pass == 0 ? bits > cutoff : bits == cutoff);
            const unsigned votes = __ballot_sync(0xffffffffu, emit);
            if (lane == 0) offsets[warp] = __popc(votes);
            __syncthreads();
            if (tid == 0) {
                int pos = written;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int count = offsets[w];
                    offsets[w] = pos;
                    pos += count;
                }
                written = pos;
            }
            __syncthreads();
            const int slot = offsets[warp] + __popc(votes & ((1u << lane) - 1u));
            if (emit && slot < keep) ids[slot] = i;
            const bool done = written >= keep;
            __syncthreads();
            if (done) return;
        }
    }
}

// Opt-in L1 prefix pinning: guarantees blocks [0..min(pin_blocks, keep)) are retained
// with zero duplicates, while selecting the remaining (keep - eff_pin) blocks by score.
__device__ __forceinline__ void select_qsa_blocks_256_pinned(
    const float* scores, int* ids, int n, int keep, int pin_blocks
) {
    if (n <= keep || keep <= 0) return;
    if (pin_blocks <= 0) {
        select_qsa_blocks_256(scores, ids, n, keep);
        return;
    }
    const int eff_pin = (pin_blocks < keep) ? pin_blocks : keep;
    const int tid = threadIdx.x;
    for (int i = tid; i < eff_pin; i += 256) {
        ids[i] = i;
    }
    __syncthreads();
    const int rem_keep = keep - eff_pin;
    if (rem_keep <= 0) return;
    select_qsa_blocks_256(scores + eff_pin, ids + eff_pin, n - eff_pin, rem_keep);
    __syncthreads();
    for (int i = eff_pin + tid; i < keep; i += 256) {
        ids[i] += eff_pin;
    }
}

// Additive-union L1 prefix pinning for QSA sparse selection:
// Blocks [0..pin_blocks) are unconditionally attended directly by the context kernel,
// so this helper selects `keep` non-pinned blocks strictly from [pin_blocks..n) when
// n > pin_blocks + keep. Handles arbitrary L1 lengths (including pin_blocks > keep,
// solving the 512-token QSA cliff) with zero history starvation and zero duplicates.
__device__ __forceinline__ void select_qsa_blocks_256_after_pin(
    const float* scores, int* ids, int n, int keep, int pin_blocks
) {
    if (keep <= 0) return;
    const int p = (pin_blocks > 0) ? pin_blocks : 0;
    if (p <= 0) {
        select_qsa_blocks_256(scores, ids, n, keep);
        return;
    }
    if (n <= p + keep) return;
    const int tid = threadIdx.x;
    select_qsa_blocks_256(scores + p, ids, n - p, keep);
    __syncthreads();
    for (int i = tid; i < keep; i += 256) {
        ids[i] += p;
    }
}

__device__ __forceinline__ float sigmoidf_safe(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf(float x) {
    return x * sigmoidf_safe(x);
}

__device__ __forceinline__ float softplusf_safe(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float gelu_pytorch_tanhf(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    float inner = kBeta * (x + kKappa * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum_mask(unsigned mask, float v) {
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

// ===========================================================================
// Pre-quantized L2/SMEM-Resident BlockQ8_1 (40B per 32 elements)
// Exact same layout as Gemma4 for __dp4a Q4, 4+1 Bitplane Q5, and Q6_K!
// ===========================================================================
struct __align__(4) BlockQ8_1 {
    int32_t q[8];
    float d;
    float neg8_d_sumq;
};

__device__ __forceinline__ void quantize_q8_1_one_warp(
    const float* __restrict__ src,
    BlockQ8_1* __restrict__ dst_blk,
    int lane
) {
    float v = src[lane];
    float amax = warp_reduce_max(fabsf(v));
    float dx = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(v * id);
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;
    int q1 = __shfl_down_sync(0xFFFFFFFFu, qv, 1);
    int q2 = __shfl_down_sync(0xFFFFFFFFu, qv, 2);
    int q3 = __shfl_down_sync(0xFFFFFFFFu, qv, 3);
    if ((lane & 3) == 0) {
        uint32_t packed = (static_cast<uint32_t>(qv & 0xFF))
                        | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                        | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                        | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        dst_blk->q[lane >> 2] = static_cast<int32_t>(packed);
    }
    float sq = warp_reduce_sum(static_cast<float>(qv));
    if (lane == 0) {
        dst_blk->d = dx;
        dst_blk->neg8_d_sumq = -8.0f * dx * sq;
    }
}

__device__ __forceinline__ void quantize_q8_1_cta(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ s_x,
    int nb,
    int tid,
    int n_threads
) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = n_threads >> 5;
    for (int blk = wid; blk < nb; blk += n_warps) {
        quantize_q8_1_one_warp(x + blk * 32, &s_x[blk], lane);
    }
}

// Fast 128-bit FixedQ4 (u = q + 8 in [0..15]) dot BlockQ8_1.
// Packing: wq.{x,y,z,w} low nibbles = u[0..15], high nibbles = u[16..31].
__device__ __forceinline__ float dot_fixed_q4_q8_1(
    uint4 wq, float dw, const BlockQ8_1& xb
) {
    int dp = 0;
    dp = __dp4a(static_cast<int>(wq.x & 0x0F0F0F0Fu), xb.q[0], dp);
    dp = __dp4a(static_cast<int>(wq.y & 0x0F0F0F0Fu), xb.q[1], dp);
    dp = __dp4a(static_cast<int>(wq.z & 0x0F0F0F0Fu), xb.q[2], dp);
    dp = __dp4a(static_cast<int>(wq.w & 0x0F0F0F0Fu), xb.q[3], dp);
    dp = __dp4a(static_cast<int>((wq.x >> 4) & 0x0F0F0F0Fu), xb.q[4], dp);
    dp = __dp4a(static_cast<int>((wq.y >> 4) & 0x0F0F0F0Fu), xb.q[5], dp);
    dp = __dp4a(static_cast<int>((wq.z >> 4) & 0x0F0F0F0Fu), xb.q[6], dp);
    dp = __dp4a(static_cast<int>((wq.w >> 4) & 0x0F0F0F0Fu), xb.q[7], dp);
    return dw * fmaf(xb.d, static_cast<float>(dp), xb.neg8_d_sumq);
}

// Fast 128-bit low4 + 32-bit high1 BitplaneQ5 (u = q + 16 in [1..31]) dot BlockQ8_1.
// Single __dp4a per 4 weights (lo | hi_bit*16 in [0..31], exact int8 range)!
__device__ __forceinline__ float dot_bitplane_q5_q8_1(
    uint4 wq, uint32_t hi1, float dw, const BlockQ8_1& xb
) {
    constexpr uint32_t kExpand = 0x02040810u; // bit i -> byte i value 0x10 (16)
    constexpr uint32_t kMask10 = 0x10101010u;
    int dp = 0;
    int w0 = static_cast<int>((wq.x & 0x0F0F0F0Fu) | ((( hi1        & 0x0Fu) * kExpand) & kMask10));
    int w1 = static_cast<int>((wq.y & 0x0F0F0F0Fu) | ((((hi1 >>  4) & 0x0Fu) * kExpand) & kMask10));
    int w2 = static_cast<int>((wq.z & 0x0F0F0F0Fu) | ((((hi1 >>  8) & 0x0Fu) * kExpand) & kMask10));
    int w3 = static_cast<int>((wq.w & 0x0F0F0F0Fu) | ((((hi1 >> 12) & 0x0Fu) * kExpand) & kMask10));
    int w4 = static_cast<int>(((wq.x >> 4) & 0x0F0F0F0Fu) | ((((hi1 >> 16) & 0x0Fu) * kExpand) & kMask10));
    int w5 = static_cast<int>(((wq.y >> 4) & 0x0F0F0F0Fu) | ((((hi1 >> 20) & 0x0Fu) * kExpand) & kMask10));
    int w6 = static_cast<int>(((wq.z >> 4) & 0x0F0F0F0Fu) | ((((hi1 >> 24) & 0x0Fu) * kExpand) & kMask10));
    int w7 = static_cast<int>(((wq.w >> 4) & 0x0F0F0F0Fu) | ((((hi1 >> 28) & 0x0Fu) * kExpand) & kMask10));
    dp = __dp4a(w0, xb.q[0], dp);
    dp = __dp4a(w1, xb.q[1], dp);
    dp = __dp4a(w2, xb.q[2], dp);
    dp = __dp4a(w3, xb.q[3], dp);
    dp = __dp4a(w4, xb.q[4], dp);
    dp = __dp4a(w5, xb.q[5], dp);
    dp = __dp4a(w6, xb.q[6], dp);
    dp = __dp4a(w7, xb.q[7], dp);
    // Offset is -16 instead of -8 => 2 * neg8_d_sumq!
    return dw * fmaf(xb.d, static_cast<float>(dp), 2.0f * xb.neg8_d_sumq);
}

// Fast 96-bit (3x uint32 bitplanes) FixedQ3 (u = q + 4 in [0..7]) dot BlockQ8_1.
// Carry-free bit-expand multiplier 0x00204081u places bits 0..3 at byte lanes 0..3 with 0 overlap!
__device__ __forceinline__ float dot_fixed_q3_q8_1(
    uint32_t b0, uint32_t b1, uint32_t b2, float dw, const BlockQ8_1& xb
) {
    constexpr uint32_t kExpand0 = 0x00204081u;
    constexpr uint32_t kMask01 = 0x01010101u;
    int dp = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int sh = g << 2;
        uint32_t e0 = (((b0 >> sh) & 0x0Fu) * kExpand0) & kMask01;
        uint32_t e1 = (((b1 >> sh) & 0x0Fu) * kExpand0) & kMask01;
        uint32_t e2 = (((b2 >> sh) & 0x0Fu) * kExpand0) & kMask01;
        int w = static_cast<int>(e0 | (e1 << 1) | (e2 << 2));
        dp = __dp4a(w, xb.q[g], dp);
    }
    // Offset is -4 instead of -8 => 0.5 * neg8_d_sumq!
    return dw * fmaf(xb.d, static_cast<float>(dp), 0.5f * xb.neg8_d_sumq);
}

// Safe 2-byte-aligned u32 load (for mixed even/odd Q6_K blocks in the same warp without divergence!).
__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    uint32_t lo = static_cast<uint32_t>(__ldg(p16));
    uint32_t hi = static_cast<uint32_t>(__ldg(p16 + 1));
    return lo | (hi << 16);
}

// Zero-shuffle 2-mod-4 byte-aligned u32 load using two coalesced L1-cached uint32 __ldg + SHF.R.
// No warp sync, no branch, no dependency stall across lanes!
__device__ __forceinline__ uint32_t load_u32_odd_noshfl(const uint8_t* p) {
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t w0 = __ldg(p4);
    const uint32_t w1 = __ldg(p4 + 1);
    return __funnelshift_r(w0, w1, 16);
}

// Branchless 4x uint6 [0..63] -> 4x int8 [-32..+31] inside uint32_t (zero borrow!).
__device__ __forceinline__ int q6k_u6_to_s8x4(uint32_t u) {
    return static_cast<int>((u & 0x1F1F1F1Fu) | (((~u) & 0x20202020u) * 7u));
}

// 8-lane subwarp cooperative Q6_K block (256 elems, 210B) dot product against 8 BlockQ8_1 blocks.
// ALIGN_MODE=0: mixed 2B alignment (load_u32_a2, zero divergence inside warp32)
// ALIGN_MODE=1: 4B-aligned (even Q6_K blocks) -> single coalesced ld.global.nc.u32!
// ALIGN_MODE=2: 2-mod-4 aligned (odd Q6_K blocks) -> branchless L1 u32 pair + SHF.R!
template <int M_TILE, int ALIGN_MODE>
__device__ __forceinline__ void q6k_block_dot_q8_1_subwarp8_a(
    const uint8_t* block,
    const BlockQ8_1* x_q8_base,
    int x_q8_stride,
    int lane8,
    float (&acc)[M_TILE]
) {
    const float d = f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(block + 208)));
    const int is_idx = lane8 >> 2; // 0 for l=0..15, 1 for l=16..31
    const int l_off = lane8 << 2;  // 0, 4, 8, ..., 28
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(block + 192) + is_idx;
    float hsum[M_TILE];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int m = 0; m < M_TILE; ++m) hsum[m] = 0.0f;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_base = block + half * 64 + l_off;
        const uint8_t* qh_base = block + 128 + half * 32 + l_off;
        uint32_t ql0, ql1, qh0;
        if constexpr (ALIGN_MODE == 1) {
            ql0 = __ldg(reinterpret_cast<const uint32_t*>(ql_base));
            ql1 = __ldg(reinterpret_cast<const uint32_t*>(ql_base + 32));
            qh0 = __ldg(reinterpret_cast<const uint32_t*>(qh_base));
        } else if constexpr (ALIGN_MODE == 2) {
            ql0 = load_u32_odd_noshfl(ql_base);
            ql1 = load_u32_odd_noshfl(ql_base + 32);
            qh0 = load_u32_odd_noshfl(qh_base);
        } else {
            ql0 = load_u32_a2(ql_base);
            ql1 = load_u32_a2(ql_base + 32);
            qh0 = load_u32_a2(qh_base);
        }
        const int8_t* sh = sc_ptr + half * 8;
        const int sc0 = static_cast<int>(__ldg(sh));
        const int sc1 = static_cast<int>(__ldg(sh + 2));
        const int sc2 = static_cast<int>(__ldg(sh + 4));
        const int sc3 = static_cast<int>(__ldg(sh + 6));

        const int s0 = q6k_u6_to_s8x4((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4));
        const int s1 = q6k_u6_to_s8x4((ql1 & 0x0F0F0F0Fu) | ((qh0 & 0x0C0C0C0Cu) << 2));
        const int s2 = q6k_u6_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
        const int s3 = q6k_u6_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh0 & 0xC0C0C0C0u) >> 2));

        const int xoff = half * 4;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int m = 0; m < M_TILE; ++m) {
            const BlockQ8_1* xm = x_q8_base + m * x_q8_stride + xoff;
            const int dp0 = __dp4a(s0, xm[0].q[lane8], 0);
            const int dp1 = __dp4a(s1, xm[1].q[lane8], 0);
            const int dp2 = __dp4a(s2, xm[2].q[lane8], 0);
            const int dp3 = __dp4a(s3, xm[3].q[lane8], 0);
            hsum[m] = fmaf(static_cast<float>(sc0 * dp0), xm[0].d, hsum[m]);
            hsum[m] = fmaf(static_cast<float>(sc1 * dp1), xm[1].d, hsum[m]);
            hsum[m] = fmaf(static_cast<float>(sc2 * dp2), xm[2].d, hsum[m]);
            hsum[m] = fmaf(static_cast<float>(sc3 * dp3), xm[3].d, hsum[m]);
        }
    }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int m = 0; m < M_TILE; ++m) {
        acc[m] = fmaf(d, hsum[m], acc[m]);
    }
}

template <int M_TILE>
__device__ __forceinline__ void q6k_block_dot_q8_1_subwarp8(
    const uint8_t* block,
    const BlockQ8_1* x_q8_base,
    int x_q8_stride,
    int lane8,
    float (&acc)[M_TILE]
) {
    if ((reinterpret_cast<uintptr_t>(block) & 3u) == 0u) {
        q6k_block_dot_q8_1_subwarp8_a<M_TILE, 1>(block, x_q8_base, x_q8_stride, lane8, acc);
    } else {
        q6k_block_dot_q8_1_subwarp8_a<M_TILE, 2>(block, x_q8_base, x_q8_stride, lane8, acc);
    }
}

__device__ __forceinline__ float q6k_row_dot_q8_1_subwarp8(
    const uint8_t* w_row,
    const BlockQ8_1* x_q8,
    int n_blocks,
    int lane8
) {
    float acc[1] = {0.0f};
    if ((n_blocks & 1) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
        for (int b = 0; b < n_blocks; b += 2) {
            q6k_block_dot_q8_1_subwarp8_a<1, 1>(
                w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                x_q8 + b * 8,
                0,
                lane8,
                acc
            );
            q6k_block_dot_q8_1_subwarp8_a<1, 2>(
                w_row + static_cast<size_t>(b + 1) * Q6_K_BLOCK_BYTES,
                x_q8 + (b + 1) * 8,
                0,
                lane8,
                acc
            );
        }
    } else {
        for (int b = 0; b < n_blocks; ++b) {
            q6k_block_dot_q8_1_subwarp8<1>(
                w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
                x_q8 + b * 8,
                0,
                lane8,
                acc
            );
        }
    }
    return subwarp8_reduce_sum(acc[0]);
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int tid, int n_threads) {
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (n_threads + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        float val = (lane < n_warps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(val);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float result = smem[0];
    __syncthreads(); // readers must finish before the next reduction reuses smem
    return result;
}

__device__ __forceinline__ uint16_t read_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float dequant_q6_k_elem(const uint8_t* block, int idx) {
    // Matches exact GGML block_q6_K and w4m_format.py dequantize_q6_k
    int half = idx >> 7;        // 0 or 1
    int rem = idx & 127;        // 0..127
    int grp = rem >> 5;         // 0..3 (q1, q2, q3, q4)
    int l = rem & 31;           // 0..31
    int is_idx = l >> 4;        // 0 or 1

    const uint8_t* ql = block + half * 64 + ((grp & 1) * 32) + l;
    const uint8_t* qh = block + 128 + half * 32 + l;
    int8_t scale = reinterpret_cast<const int8_t*>(block + 192)[half * 8 + grp * 2 + is_idx];
    float d = f16_bits_to_f32(read_u16_unaligned(block + 208));

    uint8_t ql_nib = (grp < 2) ? (ql[0] & 0x0Fu) : (ql[0] >> 4);
    uint8_t qh_bits = (qh[0] >> (grp * 2)) & 0x03u;
    int q = static_cast<int>(ql_nib | (qh_bits << 4)) - 32;
    return d * static_cast<float>(scale) * static_cast<float>(q);
}

// Warp-cooperative dot product for a single 256-elem (210B) Q6_K block.
// Each lane l in [0..31] reads 2 ql bytes + 1 qh byte per half (100% coalesced 32B sectors),
// computes 8 weights total, and accumulates into acc[0..M_TILE-1].
// `x_tile` is row-major [M_TILE, 256] (typically in shared memory with stride `x_stride`).
template <int M_TILE>
__device__ __forceinline__ void q6k_block_dot_warp(
    const uint8_t* __restrict__ block,
    const float* __restrict__ x_tile,
    int x_stride,
    int lane,
    float (&acc)[M_TILE]
) {
    const float d = f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(block + 208)));
    const int is_idx = lane >> 4;
    const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(block + 192) + is_idx;
    float hsum[M_TILE];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int m = 0; m < M_TILE; ++m) hsum[m] = 0.0f;

#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_base = block + half * 64 + lane;
        const uint8_t ql0 = __ldg(ql_base);
        const uint8_t ql1 = __ldg(ql_base + 32);
        const uint8_t qh0 = __ldg(block + 128 + half * 32 + lane);
        const int8_t* sh = sc_ptr + half * 8;
        const float sc0 = static_cast<float>(__ldg(sh));
        const float sc1 = static_cast<float>(__ldg(sh + 2));
        const float sc2 = static_cast<float>(__ldg(sh + 4));
        const float sc3 = static_cast<float>(__ldg(sh + 6));

        const float w0 = sc0 * static_cast<float>(static_cast<int>((ql0 & 0x0Fu) | ((qh0 & 0x03u) << 4)) - 32);
        const float w1 = sc1 * static_cast<float>(static_cast<int>((ql1 & 0x0Fu) | (((qh0 >> 2) & 0x03u) << 4)) - 32);
        const float w2 = sc2 * static_cast<float>(static_cast<int>((ql0 >> 4) | (((qh0 >> 4) & 0x03u) << 4)) - 32);
        const float w3 = sc3 * static_cast<float>(static_cast<int>((ql1 >> 4) | (((qh0 >> 6) & 0x03u) << 4)) - 32);

        const int xoff = half * 128 + lane;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int m = 0; m < M_TILE; ++m) {
            const float* xm = x_tile + m * x_stride + xoff;
            hsum[m] = fmaf(w0, xm[0], hsum[m]);
            hsum[m] = fmaf(w1, xm[32], hsum[m]);
            hsum[m] = fmaf(w2, xm[64], hsum[m]);
            hsum[m] = fmaf(w3, xm[96], hsum[m]);
        }
    }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int m = 0; m < M_TILE; ++m) {
        acc[m] = fmaf(d, hsum[m], acc[m]);
    }
}

// Convenience wrapper for a single Q6_K row dot product against a single vector `x` (in smem or global).
__device__ __forceinline__ float q6k_row_dot_warp(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ x,
    int n_blocks,
    int lane
) {
    float acc[1] = {0.0f};
    for (int b = 0; b < n_blocks; ++b) {
        q6k_block_dot_warp<1>(
            w_row + static_cast<size_t>(b) * Q6_K_BLOCK_BYTES,
            x + b * Q6_K_BLOCK_SIZE,
            0,
            lane,
            acc
        );
    }
    return warp_reduce_sum(acc[0]);
}

__device__ __forceinline__ float dequant_q8_0_elem(const uint8_t* block, int idx) {
    float d = f16_bits_to_f32(read_u16_unaligned(block));
    int8_t q = reinterpret_cast<const int8_t*>(block + 2)[idx];
    return d * static_cast<float>(q);
}

// Interleaved M-RoPE angle for pair p in [0, rotary_dim/2).
__device__ __forceinline__ float mrope_angle(
    int p,
    int rotary_dim,
    float theta,
    int pos_t,
    int pos_h,
    int pos_w,
    int sec_h,
    int sec_w
) {
    float inv_freq = powf(theta, -static_cast<float>(2 * p) / static_cast<float>(rotary_dim));
    int pos = pos_t;
    if ((p % 3) == 1 && (p / 3) < sec_h) {
        pos = pos_h;
    } else if ((p % 3) == 2 && (p / 3) < sec_w) {
        pos = pos_w;
    }
    return static_cast<float>(pos) * inv_freq;
}

// The two projection paths have distinct trigonometric contracts.
// Each rotary pair is independent and written by exactly one thread.
template<bool Intrinsic>
__device__ __forceinline__ void rotate_qsa_head(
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
    for (int p = threadIdx.x; p < half; p += blockDim.x) {
        float ang = mrope_angle(p, rotary_dim, theta, pos_t, pos_h, pos_w, sec_h, sec_w);
        float c, s;
        if constexpr (Intrinsic) {
            __sincosf(ang, &s, &c);
        } else {
            c = cosf(ang);
            s = sinf(ang);
        }
        float x1 = vec[p];
        float x2 = vec[p + half];
        vec[p] = x1 * c - x2 * s;
        vec[p + half] = x2 * c + x1 * s;
    }
}

// One block per completed compression group. Only the first group
// may need keys left by an earlier chunk. It also owns the tail update,
// after all of its threads have finished reading the previous tail.
template<bool Intrinsic>
__device__ __forceinline__ void pool_index_group(
    const float* iq, const float* weight, float* tail, __half* pool,
    int m, int base, int rope_base, int ni, int di, int ratio,
    int rot, float theta, int sh, int sw, float eps
) {
    const int first = int(blockIdx.y) * ratio - base % ratio;
    const int stride = (ni + 1) * di;
    float* coords = tail + ratio * di;
    if (first + ratio <= m) {
        const int t = first < 0 ? int(coords[0]) : rope_base + first;
        const int y = first < 0 ? int(coords[1]) : t;
        const int x = first < 0 ? int(coords[2]) : t;
        __shared__ float buf[256];
        __shared__ float warp_sums[32];
        float sq = 0.0f;
        for (int j = threadIdx.x; j < di; j += blockDim.x) {
            float sum = 0.0f;
            for (int r = 0; r < ratio; ++r) {
                const int row = first + r;
                sum += row < 0 ? tail[r * di + j] : iq[size_t(row) * stride + ni * di + j];
            }
            const float v = sum / ratio;
            buf[j] = v;
            sq += v * v;
        }
        const float inv = rsqrtf(block_reduce_sum(sq, warp_sums, threadIdx.x, blockDim.x) / di + eps);
        for (int j = threadIdx.x; j < di; j += blockDim.x) buf[j] *= inv * weight[j];
        __syncthreads();
        rotate_qsa_head<Intrinsic>(buf, rot, theta, t, y, x, sh, sw);
        __syncthreads();
        __half* dst = pool + size_t((base + first) / ratio) * di;
        for (int j = threadIdx.x; j < di; j += blockDim.x) dst[j] = __float2half_rn(buf[j]);
    }
    if (blockIdx.y != 0) return;
    const int last = m - 1 - (base + m - 1) % ratio;
    if (last >= 0 && threadIdx.x == 0) {
        coords[0] = coords[1] = coords[2] = float(rope_base + last);
    }
    // Preserve even the unused suffix of a partial group for rollback.
    for (int i = max(0, m - ratio); i < m; ++i) {
        const int r = (base + i) % ratio;
        for (int j = threadIdx.x; j < di; j += blockDim.x) {
            tail[r * di + j] = iq[size_t(i) * stride + ni * di + j];
        }
    }
}

}  // namespace qwen4
