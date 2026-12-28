#pragma once

#include "qwen4_common.cuh"

namespace qwen4 {

// The adapter path quantizes activations as Q8_1. It must keep eight
// separate FP32 reduction lanes and the exact scale applied after each
// 256-value block, including when the projection itself has no active slot.
struct __align__(16) Q6Panel {
    int4 coefficients[2][8];
    int2 scales[2];
    float d;
};
static_assert(sizeof(Q6Panel) == 288);

__device__ __forceinline__ int4 q6_coefficients(const uint8_t* p, int h, int lane) {
    const auto* lo = p + h * 64 + lane * 4;
    const uint32_t a = load_u32_a2(lo);
    const uint32_t b = load_u32_a2(lo + 32);
    const uint32_t hi = load_u32_a2(p + 128 + h * 32 + lane * 4);
    return make_int4(
        q6k_u6_to_s8x4((a & 0x0F0F0F0Fu) | ((hi & 0x03030303u) << 4)),
        q6k_u6_to_s8x4((b & 0x0F0F0F0Fu) | ((hi & 0x0C0C0C0Cu) << 2)),
        q6k_u6_to_s8x4(((a >> 4) & 0x0F0F0F0Fu) | (hi & 0x30303030u)),
        q6k_u6_to_s8x4(((b >> 4) & 0x0F0F0F0Fu) | ((hi & 0xC0C0C0C0u) >> 2)));
}

__global__ void pack_q6_panels(const uint8_t* raw, Q6Panel* panels, size_t blocks) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx = tid / 8;
    if (idx >= blocks) return;
    const auto* p = raw + idx * Q6_K_BLOCK_BYTES;
    auto& out = panels[idx];
    const int lane = tid % 8;
    #pragma unroll
    for (int h = 0; h < 2; ++h) out.coefficients[h][lane] = q6_coefficients(p, h, lane);
    if (lane < 2) {
        int2 scales;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            reinterpret_cast<uint8_t*>(&scales)[j] = p[192 + 2 * j + lane];
        out.scales[lane] = scales;
    }
    if (lane == 0) out.d = f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(p + 208)));
}

// Eight threads own the same 8-token by 3-channel rectangle. Reuse
// each packed activation across channels and each weight across tokens.
// Complete the entire rectangle before the original subwarp reduction.
template <bool Packed>
__global__ void q6_project_tiles(
    const uint8_t* __restrict__ weights, const BlockQ8_1* __restrict__ input,
    float* __restrict__ dst, int tokens, int rows, int cols
) {
    constexpr int M = 8;
    constexpr int N = 3;
    constexpr int K8 = 16;
    constexpr int vectors = 8 * sizeof(BlockQ8_1) / sizeof(uint4);
    static_assert(vectors * sizeof(uint4) == 8 * sizeof(BlockQ8_1));
    __shared__ __align__(16) BlockQ8_1 activations[M * K8];
    const int tid = threadIdx.x;
    const int lane = tid & 7;
    const int first = (blockIdx.x * (blockDim.x / 8) + tid / 8) * N;
    const int base = blockIdx.y * M;
    const int blocks = cols / Q6_K_BLOCK_SIZE;
    float sums[N][M] = {};
    for (int k = 0; k < blocks; k += 2) {
        const int count = min(2, blocks - k);
        for (int v = tid; v < M * 2 * vectors; v += blockDim.x) {
            const int t = base + v / (2 * vectors);
            const int x = v % (2 * vectors);
            auto* sm = reinterpret_cast<uint4*>(activations);
            const auto* src = reinterpret_cast<const uint4*>(input);
            sm[v] = t < tokens && x < count * vectors
                ? __ldg(src + (size_t(t) * blocks + k) * vectors + x)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        for (int b = 0; b < count; ++b) {
            float inner[N][M] = {};
            float d[N];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int w[N][4], sc[N][4];
                #pragma unroll
                for (int r = 0; r < N; ++r) {
                    const int row = min(first + r, rows - 1);
                    const size_t idx = size_t(row) * blocks + k + b;
                    int4 coeff;
                    if constexpr (Packed) {
                        const auto& panel = reinterpret_cast<const Q6Panel*>(weights)[idx];
                        coeff = panel.coefficients[h][lane];
                        const int scales = h ? panel.scales[lane / 4].y : panel.scales[lane / 4].x;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) sc[r][j] = int8_t(scales >> (j * 8));
                        d[r] = panel.d;
                    } else {
                        const auto* p = weights + idx * Q6_K_BLOCK_BYTES;
                        coeff = q6_coefficients(p, h, lane);
                        const auto* scale = reinterpret_cast<const int8_t*>(p + 192 + h * 8 + lane / 4);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) sc[r][j] = __ldg(scale + j * 2);
                        d[r] = f16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(p + 208)));
                    }
                    w[r][0] = coeff.x;
                    w[r][1] = coeff.y;
                    w[r][2] = coeff.z;
                    w[r][3] = coeff.w;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const auto& a = activations[m * K8 + b * 8 + h * 4 + j];
                        const int x = a.q[lane];
                        #pragma unroll
                        for (int r = 0; r < N; ++r) {
                            const int dp = __dp4a(w[r][j], x, 0);
                            inner[r][m] = fmaf(float(sc[r][j] * dp), a.d, inner[r][m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < N; ++r) {
                #pragma unroll
                for (int m = 0; m < M; ++m) sums[r][m] = fmaf(d[r], inner[r][m], sums[r][m]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int r = 0; r < N; ++r) {
            const float v = subwarp8_reduce_sum(sums[r][m]);
            if (!lane && base + m < tokens && first + r < rows)
                dst[size_t(base + m) * rows + first + r] = v;
        }
    }
}

} // namespace qwen4
