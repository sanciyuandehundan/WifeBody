#pragma once

#include "qwen4_dma_kernels.cuh"
#include "qwen4_common.cuh"
#include <climits>

namespace qwen4 {

// Projections with the same input share an activation quantization and
// one rank reduction launch. Keep the slot order and every FP32 add.
struct ProjectionGroup {
    Qwen4Projection matrices[4];
    float* outputs[4];
    int widths[4];
    int count;
    int slots = 0;
    int rank = 0;
};

__global__ void prepare_group(const __grid_constant__ ProjectionGroup group,
    const Qwen4StepParams* sp, const float* x, BlockQ8_1* q8, float* ranks, int k) {
    const int tile = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const float* row = x + size_t(t) * k;
    // Full warps quantize activations or compute one A*x rank. The
    // activation and rank ranges are disjoint until both consumers run.
    if (tile < k / 32) {
        quantize_q8_1_one_warp(row + tile * 32, q8 + t * (k / 32) + tile, lane);
        return;
    }
    const int idx = tile - k / 32;
    const int s = idx / group.rank;
    const int r = idx % group.rank;
    const int j = s / group.slots;
    const int which = s % group.slots;
    if (j >= group.count || which >= group.matrices[j].count) return;
    const auto& a = group.matrices[j].slots[which];
    if (r >= a.rank || a.scale * sp->lora_scale[which] == 0.0f) return;
    float z = 0.0f;
    const auto* w = a.a + size_t(r) * k;
    for (int i = lane; i < k; i += 32) z += row[i] * __half2float(w[i]);
    z = warp_reduce_sum(z);
    if (lane == 0) ranks[((t * 4 + j) * 4 + which) * 64 + r] = z;
}

template <int M>
__global__ void group_products(const __grid_constant__ ProjectionGroup group,
    const BlockQ8_1* q8, int k) {
    extern __shared__ BlockQ8_1 staged[];
    const int tid = threadIdx.x;
    const int nb = k >> 5;
    const int n = k >> 8;
    const int vectors = M * nb * sizeof(BlockQ8_1) / sizeof(uint4);
    auto* dst = reinterpret_cast<uint4*>(staged);
    const auto* src = reinterpret_cast<const uint4*>(q8);
    for (int i = tid; i < vectors; i += blockDim.x) dst[i] = __ldg(src + i);
    __syncthreads();
    int r = blockIdx.x * (blockDim.x / 8) + tid / 8;
    int j = 0;
    while (j < group.count && r >= group.widths[j]) r -= group.widths[j++];
    const unsigned active = __ballot_sync(0xffffffffu, j != group.count);
    if (j == group.count) return;
    const auto* row = static_cast<const uint8_t*>(group.matrices[j].weights)
        + size_t(r) * n * Q6_K_BLOCK_BYTES;
    float sums[M] = {};
    if ((n & 1) == 0 && (uintptr_t(row) & 3u) == 0) {
        for (int b = 0; b < n; b += 2) {
            q6k_block_dot_q8_1_subwarp8_a<M, 1>(row + b * Q6_K_BLOCK_BYTES,
                staged + 8 * b, nb, tid & 7, sums);
            q6k_block_dot_q8_1_subwarp8_a<M, 2>(row + (b + 1) * Q6_K_BLOCK_BYTES,
                staged + 8 * (b + 1), nb, tid & 7, sums);
        }
    } else {
        for (int b = 0; b < n; ++b)
            q6k_block_dot_q8_1_subwarp8<M>(row + b * Q6_K_BLOCK_BYTES, staged + 8 * b, nb, tid & 7, sums);
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float val = subwarp8_reduce_sum_mask(active, sums[t]);
        if ((tid & 7) == 0) group.outputs[j][t * group.widths[j] + r] = val;
    }
}

// Stream consecutive channels at each rank. The trunk frequently uses
// rank 16. Exposing all loads lets them overlap without reassociation.
__device__ __forceinline__ float adapter_dot(
    const Qwen4ProjectionSlot& slot, const float* mid, int rows, int channel
) {
    float z = 0.0f;
    if (slot.rank == 16) {
        #pragma unroll
        for (int r = 0; r < 16; ++r)
            z += mid[r] * __half2float(slot.b_t[size_t(r) * rows + channel]);
    } else {
        #pragma unroll 8
        for (int r = 0; r < slot.rank; ++r)
            z += mid[r] * __half2float(slot.b_t[size_t(r) * rows + channel]);
    }
    return z;
}

__global__ void add_group(const __grid_constant__ ProjectionGroup group, const Qwen4StepParams* sp,
    const float* ranks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = 0;
    while (j < group.count && i >= group.widths[j]) i -= group.widths[j++];
    if (j == group.count) return;
    const int rows = group.widths[j];
    const int t = blockIdx.y;
    float* dst = group.outputs[j] + t * rows + i;
    float value = *dst;
    const auto& w = group.matrices[j];
    for (int s = 0; s < w.count; ++s) {
        const auto& slot = w.slots[s];
        const float scale = slot.scale * sp->lora_scale[s];
        if (!slot.rank || scale == 0.0f) continue;
        const auto* mid = ranks + ((t * 4 + j) * 4 + s) * 64;
        value += adapter_dot(slot, mid, rows, i) * scale;
    }
    *dst = value;
}

// Only the subwarp Q6 path shares this reduction order. Wide matrices
// with few output channels use a different warp-wide dot product.
inline bool group_shape(int m, int k) {
    return m >= 1 && m <= 3 && k > 0 && (k & 255) == 0
        && size_t(m) * (k >> 5) * sizeof(BlockQ8_1) <= 40 * 1024;
}

inline bool group_matrix(const Qwen4Projection& w, int k, int rows) {
    return w.q6 && rows > 0 && !(k >= 4096 && rows <= 512);
}

inline int decode_group(ProjectionGroup group, const Qwen4StepParams* sp, const float* x,
                        int m, int k, cudaStream_t stream) {
    if (group.count < 1 || group.count > 4 || !sp || !x || !group_shape(m, k))
        return cudaErrorInvalidValue;
    int rows = 0;
    group.rank = group.slots = 1;
    for (int j = 0; j < group.count; ++j) {
        const auto& w = group.matrices[j];
        if (!group_matrix(w, k, group.widths[j]) || group.widths[j] > INT_MAX / m - rows
            || !w.weights || !group.outputs[j] || w.count < 0 || w.count > 4)
            return cudaErrorInvalidValue;
        rows += group.widths[j];
        group.slots = max(group.slots, w.count);
        for (int s = 0; s < w.count; ++s) {
            const auto& slot = w.slots[s];
            if (slot.rank < 0 || slot.rank > 64 || (slot.rank > 0 && (!slot.a || !slot.b_t)))
                return cudaErrorInvalidValue;
            group.rank = max(group.rank, slot.rank);
        }
    }
    const size_t bytes = size_t(m) * (k >> 5) * sizeof(BlockQ8_1);
    const auto& first = group.matrices[0];
    if (!first.scratch || first.scratch_bytes < bytes + size_t(m) * 4 * 4 * 64 * sizeof(float))
        return cudaErrorInvalidValue;
    auto* q8 = reinterpret_cast<BlockQ8_1*>(first.scratch);
    float* ranks = first.scratch + bytes / sizeof(float);
    const int warps = k / 32 + group.count * group.slots * group.rank;
    prepare_group<<<dim3(warps, m), 32, 0, stream>>>(group, sp, x, q8, ranks, k);
    if (group.count == 1 && m <= 2 && rows > k) {
        // The vocabulary projection has many rows sharing one activation.
        // Its grid-stride GEMV retains the input in shared memory across rows.
        const int rc = qwen4_q6k_gemv_from_q8(
            static_cast<const uint8_t*>(first.weights), q8, group.outputs[0],
            m, rows, k, 1.0f, 0, 0, stream);
        if (rc) return rc;
    } else {
        const int grid = (rows - 1) / 16 + 1;
        if (m == 1) group_products<1><<<grid, 128, bytes, stream>>>(group, q8, k);
        if (m == 2) group_products<2><<<grid, 128, bytes, stream>>>(group, q8, k);
        if (m == 3) group_products<3><<<grid, 128, bytes, stream>>>(group, q8, k);
    }
    add_group<<<dim3((rows - 1) / 64 + 1, m), 64, 0, stream>>>(group, sp, ranks);
    return int(cudaGetLastError());
}
} // namespace qwen4
