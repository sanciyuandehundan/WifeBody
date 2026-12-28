#include "qwen4_vision_kernels.cuh"
#include "qwen4_common.cuh"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

using namespace qwen4;

namespace {

inline int check_cuda(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// Reorder [3, t_patch, gh//m, m, p, gw//m, m, p] -> [gh//m, gw//m, m, m, 3, t_patch, p, p]
__global__ void vit_preprocess_rgb24_kernel(
    const uint8_t* __restrict__ rgb24,
    float* __restrict__ patches_out,
    int width,
    int height,
    int grid_h,
    int grid_w,
    int p,
    int t_patch,
    int m
) {
    int patch_dim = 3 * t_patch * p * p;
    int n_patches = grid_h * grid_w;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_patches) * patch_dim;
    if (idx >= total) return;

    int rem = static_cast<int>(idx % patch_dim);
    int n = static_cast<int>(idx / patch_dim);

    // Unpack output patch index n -> (ghm, gwm, mh, mw)
    int mw = n % m; n /= m;
    int mh = n % m; n /= m;
    int gm_w = grid_w / m;
    int gwm = n % gm_w;
    int ghm = n / gm_w;

    // Unpack rem -> (ch, tp, py, px)
    int px = rem % p; rem /= p;
    int py = rem % p; rem /= p;
    /* int tp = rem % t_patch; */ rem /= t_patch;
    int ch = rem;

    int y = ((ghm * m + mh) * p) + py;
    int x = ((gwm * m + mw) * p) + px;
    if (y >= height) y = height - 1;
    if (x >= width) x = width - 1;

    uint8_t raw = rgb24[(static_cast<size_t>(y) * width + x) * 3 + ch];
    float norm = (static_cast<float>(raw) / 255.0f - 0.5f) / 0.5f;
    patches_out[idx] = norm;
}

// Exact bilinear + align_corners=True interpolation from [side, side, hidden]
// followed by 2x2 merge reorder and addition to x_in_out.
__global__ void vit_pos_embed_bilinear_add_kernel(
    const float* __restrict__ pos_embed,
    float* __restrict__ x_in_out,
    int side,
    int grid_h,
    int grid_w,
    int hidden,
    int m
) {
    int n_patches = grid_h * grid_w;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_patches) * hidden;
    if (idx >= total) return;

    int d = static_cast<int>(idx % hidden);
    int n = static_cast<int>(idx / hidden);

    int mw = n % m; n /= m;
    int mh = n % m; n /= m;
    int gm_w = grid_w / m;
    int gwm = n % gm_w;
    int ghm = n / gm_w;

    int gh = ghm * m + mh;
    int gw = gwm * m + mw;

    float fy = (grid_h > 1) ? (static_cast<float>(gh) * static_cast<float>(side - 1) / static_cast<float>(grid_h - 1)) : 0.0f;
    float fx = (grid_w > 1) ? (static_cast<float>(gw) * static_cast<float>(side - 1) / static_cast<float>(grid_w - 1)) : 0.0f;

    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    int y1 = (y0 + 1 < side) ? (y0 + 1) : (side - 1);
    int x1 = (x0 + 1 < side) ? (x0 + 1) : (side - 1);
    float wy = fy - static_cast<float>(y0);
    float wx = fx - static_cast<float>(x0);

    float v00 = pos_embed[(static_cast<size_t>(y0) * side + x0) * hidden + d];
    float v01 = pos_embed[(static_cast<size_t>(y0) * side + x1) * hidden + d];
    float v10 = pos_embed[(static_cast<size_t>(y1) * side + x0) * hidden + d];
    float v11 = pos_embed[(static_cast<size_t>(y1) * side + x1) * hidden + d];

    float top = v00 + (v01 - v00) * wx;
    float bot = v10 + (v11 - v10) * wx;
    x_in_out[idx] += top + (bot - top) * wy;
}

// Standard LayerNorm WITH bias
__global__ void vit_layernorm_kernel_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int dim,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) sum += xr[i];
    float mean = block_reduce_sum(sum, smem, tid, blockDim.x) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float diff = xr[i] - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum, smem, tid, blockDim.x) / static_cast<float>(dim) + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * inv_std * w[i] + b[i];
    }
}

// 2D Vision RoPE in 2x2 merged order
__global__ void vit_rope_2d_kernel_f32(
    float* __restrict__ qkv,
    int grid_h,
    int grid_w,
    int heads,
    int head_dim,
    int m,
    float theta
) {
    int n_tokens = grid_h * grid_w;
    int half = head_dim >> 1;      // 36 for head_dim=72
    int qtr = half >> 1;           // 18 (h freqs, w freqs)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tokens * 2 * heads * half;
    if (idx >= total) return;

    int pair = idx % half; idx /= half;
    int h = idx % heads; idx /= heads;
    int qk = idx % 2; // 0 = Q, 1 = K
    int n = idx / 2;

    int tmp = n;
    int mw = tmp % m; tmp /= m;
    int mh = tmp % m; tmp /= m;
    int gm_w = grid_w / m;
    int gwm = tmp % gm_w;
    int ghm = tmp / gm_w;
    int pos_h = ghm * m + mh;
    int pos_w = gwm * m + mw;

    int f_idx = (pair < qtr) ? pair : (pair - qtr);
    int pos = (pair < qtr) ? pos_h : pos_w;
    float inv_freq = powf(theta, -static_cast<float>(2 * f_idx) / static_cast<float>(half));
    float ang = static_cast<float>(pos) * inv_freq;
    float c = cosf(ang);
    float s = sinf(ang);

    size_t base = ((static_cast<size_t>(n) * 3 + qk) * heads + h) * head_dim;
    float x1 = qkv[base + pair];
    float x2 = qkv[base + pair + half];
    qkv[base + pair] = x1 * c - x2 * s;
    qkv[base + pair + half] = x2 * c + x1 * s;
}

// Each warp handles one query. Multiple queries reuse the same K/V
// tile. A lane owns up to three head dimensions and participates in just
// one reduction for each query/key pair, in the original FP32 order.
template<int QUERIES>
__global__ void vit_attention_kernel(
    const float* __restrict__ qkv, float* __restrict__ out,
    int n_tokens, int heads, int head_dim
) {
    constexpr int TILE = 16;
    constexpr int WIDTH = 80;
    __shared__ float keys[TILE][WIDTH];
    __shared__ float values[TILE][WIDTH];
    const int lane = threadIdx.x & 31;
    const int head = blockIdx.x % heads;
    const int query = (blockIdx.x / heads) * QUERIES + threadIdx.x / 32;
    const size_t stride = static_cast<size_t>(3) * heads * head_dim;
    const size_t base = static_cast<size_t>(query) * stride + head * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    float q[3] = {}, acc[3] = {};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int d = lane + i * 32;
        if (query < n_tokens && d < head_dim) q[i] = qkv[base + d];
    }
    float peak = -FLT_MAX;
    float total = 0.0f;
    for (int start = 0; start < n_tokens; start += TILE) {
        const int length = min(TILE, n_tokens - start);
        for (int j = threadIdx.x; j < length * WIDTH; j += QUERIES * 32) {
            const int row = j / WIDTH;
            const int d = j % WIDTH;
            if (d < head_dim) {
                const size_t offset = static_cast<size_t>(start + row) * stride + (heads + head) * head_dim + d;
                keys[row][d] = qkv[offset];
                values[row][d] = qkv[offset + heads * head_dim];
            }
        }
        __syncthreads();
        if (query < n_tokens) {
            for (int r = 0; r < length; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int d = lane + i * 32;
                    if (d < head_dim) dot += q[i] * keys[r][d];
                }
                const float score = warp_reduce_sum(dot) * scale;
                if (score > peak) {
                    const float alpha = peak == -FLT_MAX ? 0.0f : expf(peak - score);
                    total = total * alpha + 1.0f;
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const int d = lane + i * 32;
                        if (d < head_dim) acc[i] = acc[i] * alpha + values[r][d];
                    }
                    peak = score;
                } else {
                    const float weight = expf(score - peak);
                    total += weight;
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const int d = lane + i * 32;
                        if (d < head_dim) acc[i] += weight * values[r][d];
                    }
                }
            }
        }
        __syncthreads();
    }
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int d = lane + i * 32;
        if (query < n_tokens && d < head_dim) {
            out[(static_cast<size_t>(query) * heads + head) * head_dim + d] = acc[i] * inv;
        }
    }
}

__global__ void vit_gelu_tanh_kernel(float* __restrict__ x, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) x[idx] = gelu_pytorch_tanhf(x[idx]);
}

// Register-tiled FP32 projection. Bias and all multiply-adds are applied
// in input-column order, including the padded tail.
template<int MR, int NR>
__global__ void vit_project_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ y, int n, int in_dim, int out_dim
) {
    __shared__ float inputs[16 * MR][16];
    __shared__ float weights[16 * NR][17];
    const int u = threadIdx.x, v = threadIdx.y;
    const int row = (blockIdx.y + blockIdx.z * gridDim.y) * (MR * 16) + v;
    const int col = blockIdx.x * (NR * 16);
    float acc[MR][NR];
    #pragma unroll
    for (int j = 0; j < NR; ++j) {
        int o = col + j * 16 + u;
        const float bias = (b && o < out_dim) ? b[o] : 0.0f;
        #pragma unroll
        for (int i = 0; i < MR; ++i) acc[i][j] = bias;
    }
    for (int k = 0; k < in_dim; k += 16) {
        #pragma unroll
        for (int i = 0; i < MR; ++i) {
            const int r = row + i * 16;
            inputs[v + i * 16][u] = (r < n && k + u < in_dim) ? x[size_t(r) * in_dim + k + u] : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < NR; ++j) {
            const int o = col + j * 16 + v;
            weights[v + j * 16][u] = (o < out_dim && k + u < in_dim) ? w[size_t(o) * in_dim + k + u] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            #pragma unroll
            for (int i = 0; i < MR; ++i) {
                #pragma unroll
                for (int j = 0; j < NR; ++j) {
                    acc[i][j] = fmaf(inputs[v + i * 16][p], weights[u + j * 16][p], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < MR; ++i) {
        const int r = row + i * 16;
        #pragma unroll
        for (int j = 0; j < NR; ++j) {
            const int o = col + j * 16 + u;
            if (r < n && o < out_dim) y[size_t(r) * out_dim + o] = acc[i][j];
        }
    }
}

template<int R>
void launch_vit_projection(
    const float* x, const float* w, const float* b, float* y, int n, int in_dim, int out_dim,
    cudaStream_t stream
) {
    constexpr int tile = 16 * R;
    const int rows = (n + tile - 1) / tile;
    dim3 grid((out_dim + tile - 1) / tile, min(rows, 65535), (rows + 65534) / 65535);
    vit_project_kernel<R, R><<<grid, dim3(16, 16), 0, stream>>>(x, w, b, y, n, in_dim, out_dim);
}

__global__ void vit_add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) a[idx] += b[idx];
}

}  // namespace

extern "C" {

int qwen4_vit_preprocess_rgb24(
    const uint8_t* rgb24,
    float* patches_out,
    int width,
    int height,
    int patch_size,
    int t_patch,
    int merge_size,
    cudaStream_t stream
) {
    if (patch_size<=0 || merge_size<=0 || width<=0 || height<=0) return cudaErrorInvalidValue;
    size_t stride=size_t(patch_size)*merge_size;
    int grid_h=((height+stride-1)/stride)*merge_size;
    int grid_w=((width+stride-1)/stride)*merge_size;
    size_t total = static_cast<size_t>(grid_h) * grid_w * 3 * t_patch * patch_size * patch_size;
    if (total == 0) return 0;
    vit_preprocess_rgb24_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        rgb24, patches_out, width, height, grid_h, grid_w, patch_size, t_patch, merge_size
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_pos_embed_bilinear_add(
    const float* pos_embed,
    float* x_in_out,
    int side,
    int grid_h,
    int grid_w,
    int hidden,
    int merge_size,
    cudaStream_t stream
) {
    size_t total = static_cast<size_t>(grid_h) * grid_w * hidden;
    if (total == 0) return 0;
    vit_pos_embed_bilinear_add_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        pos_embed, x_in_out, side, grid_h, grid_w, hidden, merge_size
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0 || dim <= 0) return 0;
    vit_layernorm_kernel_f32<<<rows, 256, 32 * sizeof(float), stream>>>(
        x, weight, bias, out, dim, eps
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_rope_2d_f32(
    float* qkv,
    int grid_h,
    int grid_w,
    int heads,
    int head_dim,
    int merge_size,
    float theta,
    cudaStream_t stream
) {
    int n_tokens = grid_h * grid_w;
    int total = n_tokens * 2 * heads * (head_dim >> 1);
    if (total <= 0) return 0;
    vit_rope_2d_kernel_f32<<<(total + 255) / 256, 256, 0, stream>>>(
        qkv, grid_h, grid_w, heads, head_dim, merge_size, theta
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_fa2_d72_f32(
    const float* qkv,
    float* out,
    int n_tokens,
    int heads,
    int head_dim,
    cudaStream_t stream
) {
    if (n_tokens <= 0 || heads <= 0) return 0;
    if (head_dim <= 0 || head_dim > 80) return static_cast<int>(cudaErrorInvalidValue);
    constexpr int queries = 8;
    vit_attention_kernel<queries><<<((n_tokens + queries - 1) / queries) * heads, queries * 32, 0, stream>>>(
        qkv, out, n_tokens, heads, head_dim
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_gelu_tanh_inplace(
    float* x,
    int count,
    cudaStream_t stream
) {
    if (count <= 0) return 0;
    vit_gelu_tanh_kernel<<<(count + 255) / 256, 256, 0, stream>>>(x, count);
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_linear_bias_f32(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int n,
    int in_dim,
    int out_dim,
    cudaStream_t stream
) {
    if (n<=0 || out_dim<=0) return 0;
    if (n <= 16) launch_vit_projection<1>(x, w, b, y, n, in_dim, out_dim, stream);
    else if (n <= 64) launch_vit_projection<2>(x, w, b, y, n, in_dim, out_dim, stream);
    else launch_vit_projection<4>(x, w, b, y, n, in_dim, out_dim, stream);
    return check_cuda(cudaGetLastError());
}

int qwen4_vit_add_inplace_f32(
    float* a,
    const float* b,
    int count,
    cudaStream_t stream
) {
    if (count <= 0) return 0;
    vit_add_inplace_kernel<<<(count + 255) / 256, 256, 0, stream>>>(a, b, count);
    return check_cuda(cudaGetLastError());
}

}  // extern "C"
