#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// Normalize uint8 RGB24 [H, W, 3] to [-1, 1], duplicate to temporal_patch_size=2,
// and reorder into 2x2 spatial-merge patch sequence [grid_h*grid_w, 3*t_patch*p*p].
int qwen4_vit_preprocess_rgb24(
    const uint8_t* rgb24,   // [H, W, 3]
    float* patches_out,     // [grid_h * grid_w, 3 * t_patch * patch * patch]
    int width,
    int height,
    int patch_size,
    int t_patch,
    int merge_size,
    cudaStream_t stream
);

// Bilinear align_corners=True interpolation of pos_embed [side, side, hidden]
// to [grid_h, grid_w, hidden], reordered into 2x2 merge order and added to x.
int qwen4_vit_pos_embed_bilinear_add(
    const float* pos_embed, // [side * side, hidden]
    float* x_in_out,        // [grid_h * grid_w, hidden]
    int side,
    int grid_h,
    int grid_w,
    int hidden,
    int merge_size,
    cudaStream_t stream
);

// Standard LayerNorm WITH bias (used by ALL 27 Qwen4 ViT blocks + merger).
int qwen4_vit_layernorm_f32(
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream
);

// 2D Vision RoPE in 2x2 spatially merged patch order (theta=10000).
int qwen4_vit_rope_2d_f32(
    float* qkv,             // [N, 3, heads, head_dim] (rotates q and k in place)
    int grid_h,
    int grid_w,
    int heads,
    int head_dim,
    int merge_size,
    float theta,
    cudaStream_t stream
);

// Dedicated Full 2D FlashAttention-2 kernel supporting non-power-of-two head_dim = 72
// (SMEM tile padded to 80 floats, masked tail lanes).
int qwen4_vit_fa2_d72_f32(
    const float* qkv,       // [N, 3, heads, head_dim] (head_dim <= 80, exact 72)
    float* out,             // [N, heads * head_dim]
    int n_tokens,
    int heads,
    int head_dim,
    cudaStream_t stream
);

// GELU (tanh approximation: gelu_pytorch_tanh) in place.
int qwen4_vit_gelu_tanh_inplace(
    float* x,
    int count,
    cudaStream_t stream
);

// Linear layer with bias: y[N, out_dim] = x[N, in_dim] @ W[out_dim, in_dim]^T + b[out_dim]
int qwen4_vit_linear_bias_f32(
    const float* x,
    const float* w,
    const float* b,         // nullable
    float* y,
    int n,
    int in_dim,
    int out_dim,
    cudaStream_t stream
);

// Residual add: a[count] += b[count]
int qwen4_vit_add_inplace_f32(
    float* a,
    const float* b,
    int count,
    cudaStream_t stream
);

}  // extern "C"
