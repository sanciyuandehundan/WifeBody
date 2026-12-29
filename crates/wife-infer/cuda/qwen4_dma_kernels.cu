#include "qwen4_dma_kernels.cuh"
#include "qwen4_common.cuh"
#include "qwen4_projection.cuh"
#include "qwen4_decode_group.cuh"
#include "qwen4_tc_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

using namespace qwen4;

namespace {

static_assert(sizeof(Qwen4StepParams) == 256, "Qwen4StepParams must be exactly 256 bytes");

inline int check_cuda(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

__global__ void embed_broadcast_hc_step_kernel(
    const float* __restrict__ embed_table,
    const Qwen4StepParams* __restrict__ sp,
    const float* __restrict__ vision_override,
    float* __restrict__ out_hc,
    int m,
    int hc,
    int hidden,
    int vocab_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * hidden;
    if (idx >= total) return;
    int ti = idx / hidden;
    int d = idx % hidden;
    int tok = sp[ti / 4].token_ids[ti % 4];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    float val;
    if (vision_override != nullptr && ((sp[ti / 4].use_vision_embed >> (ti % 4)) & 1) != 0) {
        val = vision_override[static_cast<size_t>(ti) * hidden + d];
    } else {
        val = embed_table[static_cast<size_t>(tok) * hidden + d];
    }
    for (int c = 0; c < hc; ++c) {
        out_hc[(static_cast<size_t>(ti) * hc + c) * hidden + d] = val;
    }
}

__global__ void embed_lookup_step_kernel(
    const float* __restrict__ embed_table,
    const Qwen4StepParams* __restrict__ sp,
    float* __restrict__ out_emb,
    int m,
    int hidden,
    int vocab_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * hidden;
    if (idx >= total) return;
    int ti = idx / hidden;
    int d = idx % hidden;
    int tok = sp[ti / 4].token_ids[ti % 4];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    out_emb[idx] = embed_table[static_cast<size_t>(tok) * hidden + d];
}

__global__ void ple_dequant_staged_q8_0_kernel(
    const uint8_t* __restrict__ staged_q8,
    float* __restrict__ ple_emb_out,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int blk = idx / Q8_0_BLOCK_SIZE;
    int off = idx % Q8_0_BLOCK_SIZE;
    const uint8_t* bp = staged_q8 + static_cast<size_t>(blk) * Q8_0_BLOCK_BYTES;
    ple_emb_out[idx] = dequant_q8_0_elem(bp, off);
}

__global__ void fuse_steer_step_kernel(
    const __half* __restrict__ table,
    const Qwen4StepParams* __restrict__ sp,
    float* __restrict__ out_deltas,
    int num_layers,
    int hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_layers * hidden;
    if (idx >= total) return;
    int l = idx / hidden;
    int d = idx % hidden;
    if (!sp->steer_enabled) {
        out_deltas[idx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    const __half* base = table + static_cast<size_t>(l) * 16 * hidden + d;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        acc = fmaf(sp->cvec_scales[k], __half2float(base[k * hidden]), acc);
    }
    out_deltas[idx] = acc;
}

__global__ void hc_combine_steer_step_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    const float* __restrict__ steer_delta,
    const Qwen4StepParams* __restrict__ sp,
    int m,
    int hc,
    int d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * hc * d;
    if (idx >= total) return;
    int col = idx % d;
    int tmp = idx / d;
    int c = tmp % hc;
    int ti = tmp / hc;
    float cur = block_out[static_cast<size_t>(ti) * d + col];
    if (sp->steer_enabled && steer_delta != nullptr) {
        cur += steer_delta[col];
    }
    float sc = 2.0f * sigmoidf_safe(inject[static_cast<size_t>(ti) * hc + c]);
    res_hc[idx] += cur * sc;
}

__global__ void router_step_select_from_logits_kernel(
    const float* __restrict__ logits,
    const uint64_t* __restrict__ all_task_masks,
    const __half* __restrict__ all_router_bias,
    const Qwen4StepParams* __restrict__ sp,
    int layer_idx,
    int num_layers,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    int num_experts,
    int top_k
) {
    // Warp-parallel 32-lane masked softmax + bias + deterministic Top-K!
    // For num_experts == 256: 8 experts per lane in registers, ZERO SMEM, ZERO __syncthreads()!
    const int ti = blockIdx.x;
    const int lane = threadIdx.x & 31;
    int task_idx = sp->task_mask_idx;
    if (task_idx < 0) task_idx = 0;
    const size_t row_off = static_cast<size_t>(task_idx) * num_layers + layer_idx;
    const uint64_t* mask_u64x4 = all_task_masks + row_off * 4;
    const __half* bias = all_router_bias ? (all_router_bias + row_off * num_experts) : nullptr;
    const float* all_temp = (sp != nullptr && sp->router_temp_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->router_temp_ptr))
        : nullptr;
    const float* all_scale = (sp != nullptr && sp->routed_scale_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->routed_scale_ptr))
        : nullptr;
    const float inv_tau = all_temp ? (1.0f / fmaxf(__ldg(&all_temp[row_off]), 1e-6f)) : 1.0f;
    const float beta_l = all_scale ? __ldg(&all_scale[row_off]) : 1.0f;
    const float* lr = logits + static_cast<size_t>(ti) * num_experts;
    int32_t* o_ids = out_expert_ids + static_cast<size_t>(ti) * top_k;
    float* o_w = out_weights + static_cast<size_t>(ti) * top_k;

    if (num_experts <= 256 && top_k <= 16) {
        constexpr int MAX_PER_LANE = 8;
        float vals[MAX_PER_LANE];
        int eids[MAX_PER_LANE];
        float local_max = -FLT_MAX;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            int e = lane + i * 32;
            eids[i] = e;
            if (e < num_experts) {
                int word = e >> 6;
                int bit = e & 63;
                bool active = (word < 4) && (((mask_u64x4[word] >> bit) & 1ULL) != 0ULL);
                if (active) {
                    float v = (__ldg(&lr[e]) + (bias ? __half2float(__ldg(&bias[e])) : 0.0f)) * inv_tau;
                    vals[i] = v;
                    if (v > local_max) local_max = v;
                } else {
                    vals[i] = -FLT_MAX;
                }
            } else {
                vals[i] = -FLT_MAX;
            }
        }
        float max_l = warp_reduce_max(local_max);
        float local_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            if (vals[i] > -FLT_MAX * 0.5f) {
                float ex = expf(vals[i] - max_l);
                vals[i] = ex;
                local_sum += ex;
            } else {
                vals[i] = -1.0f;
            }
        }
        float sum_e = warp_reduce_sum(local_sum);
        float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            if (vals[i] >= 0.0f) vals[i] *= inv_s;
        }

        float picked_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int be = -1;
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                float v = vals[i];
                if (v > bv || (v == bv && v >= 0.0f && (be < 0 || eids[i] < be))) {
                    bv = v;
                    be = eids[i];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, be, off);
                if (oi >= 0 && (be < 0 || ov > bv || (ov == bv && oi < be))) {
                    bv = ov;
                    be = oi;
                }
            }
            if (lane == 0) {
                o_ids[k] = (be >= 0) ? be : 0;
                o_w[k] = (be >= 0) ? bv : 0.0f;
                if (be >= 0) picked_sum += bv;
            }
            if (be >= 0 && (be & 31) == lane) {
                int slot = be >> 5;
#pragma unroll
                for (int i = 0; i < MAX_PER_LANE; ++i) {
                    if (i == slot) vals[i] = -1.0f;
                }
            }
        }
        if (lane == 0) {
            float inv_p = (picked_sum > 0.0f) ? (beta_l / picked_sum) : 0.0f;
            for (int k = 0; k < top_k; ++k) o_w[k] *= inv_p;
        }
        return;
    }
}

__global__ void router_step_top8_kernel(
    const float* __restrict__ hidden_states,
    const float* __restrict__ gate_weight,
    const uint64_t* __restrict__ all_task_masks,
    const Qwen4StepParams* __restrict__ sp,
    int layer_idx,
    int num_layers,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    int hidden,
    int num_experts,
    int top_k
) {
    extern __shared__ float probs[];
    int ti = blockIdx.x;
    int tid = threadIdx.x;
    const float* x = hidden_states + static_cast<size_t>(ti) * hidden;
    int task_idx = sp->task_mask_idx;
    if (task_idx < 0) task_idx = 0;
    const size_t row_off = static_cast<size_t>(task_idx) * num_layers + layer_idx;
    const uint64_t* mask_u64x4 = all_task_masks + row_off * 4;
    const float* all_temp = (sp->router_temp_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->router_temp_ptr))
        : nullptr;
    const float* all_scale = (sp->routed_scale_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->routed_scale_ptr))
        : nullptr;
    const float inv_tau = all_temp ? (1.0f / fmaxf(__ldg(&all_temp[row_off]), 1e-6f)) : 1.0f;
    const float beta_l = all_scale ? __ldg(&all_scale[row_off]) : 1.0f;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        int word = e >> 6;
        int bit = e & 63;
        bool active = (word < 4) && (((mask_u64x4[word] >> bit) & 1ULL) != 0ULL);
        if (!active) {
            probs[e] = -FLT_MAX;
        } else {
            const float* wr = gate_weight + static_cast<size_t>(e) * hidden;
            float acc = 0.0f;
            for (int k = 0; k < hidden; ++k) acc += x[k] * wr[k];
            probs[e] = acc * inv_tau;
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
                o_w[k] = best;
                picked_sum += best;
                probs[best_e] = -1.0f;
            } else {
                o_ids[k] = 0;
                o_w[k] = 0.0f;
            }
        }
        float inv_p = (picked_sum > 0.0f) ? (beta_l / picked_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) o_w[k] *= inv_p;
    }
}

// Graph workspace is reused in stream order. Only the raw tail and its first
// member's M-RoPE coordinates survive a step.
__global__ void prepare_heads(float* q, float* k, float* v, float* iq,
    const float* qw, const float* kw, const float* iw, const float* pw,
    __half* const* rows, int layer, float* tail, __half* pool, const Qwen4StepParams* sp,
    int ti, int nh, int nk, int d, int ni, int di, int ratio, int rot,
    float theta, int sh, int sw, float eps) {
    int pos = sp->seq_pos + ti;
    int h = blockIdx.x;
    int t = sp->pos_t[ti], y = sp->pos_h[ti], x = sp->pos_w[ti];
    bool key = h >= nh && h < nh + nk;
    bool is_pool = h >= nh + nk + ni;
    __shared__ float pool_buf[256];
    float* p;
    const float* w;
    int dim;
    if (h < nh) {
        p = q + 2*h*d; w = qw; dim = d;
    } else if (key) {
        p = k + (h-nh)*d; w = kw; dim = d;
    } else if (!is_pool) {
        p = iq + (h-nh-nk)*di; w = iw; dim = di;
    } else {
        int r = pos % ratio;
        float* coords = tail + ratio*di;
        if (!r && !threadIdx.x) { coords[0]=t; coords[1]=y; coords[2]=x; }
        for (int j=threadIdx.x; j<di; j+=blockDim.x) tail[r*di+j] = iq[ni*di+j];
        if (r+1 != ratio) return;
        __syncthreads();
        t=coords[0]; y=coords[1]; x=coords[2];
        p = pool_buf; w = pw; dim = di;
        for (int j=threadIdx.x; j<di; j+=blockDim.x) {
            float sum=0;
            for (int i=0;i<ratio;++i) sum+=tail[i*di+j];
            p[j]=sum/ratio;
        }
        __syncthreads();
    }
    __shared__ float warp_sums[32];
    float sum=0;
    for (int j=threadIdx.x; j<dim; j+=blockDim.x) sum+=p[j]*p[j];
    float inv=rsqrtf(block_reduce_sum(sum,warp_sums,threadIdx.x,blockDim.x)/dim+eps);
    for (int j=threadIdx.x;j<dim;j+=blockDim.x) p[j]*=inv*w[j];
    __syncthreads();
    rotate_qsa_head<true>(p,rot,theta,t,y,x,sh,sw);
    __syncthreads();
    if (is_pool) {
        __half* dst = pool + size_t(pos/ratio)*di;
        for (int j=threadIdx.x;j<di;j+=blockDim.x) dst[j]=__float2half_rn(p[j]);
    } else if (key) {
        __half* kc=rows[pos]+size_t(layer)*2*nk*d;
        __half* vc=kc+nk*d;
        size_t off=size_t(h-nh)*d;
        for (int j=threadIdx.x;j<d;j+=blockDim.x) {
            kc[off+j]=__float2half_rn(p[j]);
            vc[off+j]=__float2half_rn(v[(h-nh)*d+j]);
        }
    }
}

__global__ void index_scores(const float* iq, const __half* pool, float* scores,
    const Qwen4StepParams* sp, int ti, int ni, int di, int ratio, int keep,
    const float* gdn_block_drift, float deltas_weight_cap, float deltas_inv_scale) {
    int n=(sp->seq_pos+ti+1)/ratio;
    if (n<=keep) return;
    const float w_cap = (sp != nullptr) ? ((sp->deltas_enabled != 0) ? sp->deltas_weight_cap : 0.0f) : deltas_weight_cap;
    const float inv_s = (sp != nullptr) ? sp->deltas_inv_scale : deltas_inv_scale;
    const bool use_prior = (gdn_block_drift != nullptr) && (w_cap > 0.0f);
    int lane=threadIdx.x%32;
    for (int b=blockIdx.x*8+threadIdx.x/32;b<n;b+=gridDim.x*8) {
        float score=0;
        for (int h=0;h<ni;++h) {
            float dot=0;
            for (int j=lane;j<di;j+=32) dot+=iq[h*di+j]*__half2float(__ldg(&pool[size_t(b)*di+j]));
            score+=fmaxf(0.f,warp_reduce_sum(dot));
        }
        if (!lane) {
            float sc = score*rsqrtf(float(di));
            if (use_prior) {
                sc += w_cap * tanhf(fmaxf(__ldg(&gdn_block_drift[b]), 0.0f) * inv_s);
            }
            scores[b] = sc;
        }
    }
}

// Nonnegative IEEE-754 values have unsigned bit order. Find the kth largest
// threshold once per token, preserving the lower block index on ties.
__global__ void select_blocks(const float* scores, int* ids, const Qwen4StepParams* sp,
    int ti, int ratio, int keep, int pin_override) {
    int n=(sp->seq_pos+ti+1)/ratio;
    int pin = (sp != nullptr) ? sp->qsa_pin_blocks : pin_override;
    select_qsa_blocks_256_after_pin(scores, ids, n, keep, pin);
}

// Fast FlashDecoding Split-KV sparse attention (16 heads x 8 splits = 128 CTAs filling 66 SMs!)
// Vectorized uint4 (8 FP16 elems) K/V loads for head_dim == 256!
constexpr int QSA_KV_SPLITS = 8;

template<bool Dense>
__device__ __forceinline__ void context_partial(
    const float* q, __half* const* rows, int layer, const int* ids,
    float* out_p, int pos, int nh, int nk, int d, int ratio, int keep,
    int split_id, int lane,
    int pin_blocks, int pasta_token_end, float pasta_alpha,
    const float* mem_k_rot, const float* mem_v, int mem_num_slots, float mem_log_scale
) {
    const int h = blockIdx.x;
    const int n = pos + 1;
    const int full = n / ratio;
    const int p = (pin_blocks > 0) ? pin_blocks : 0;
    const bool full_dense = Dense || (full <= p + keep);
    const int pinned_toks = full_dense ? 0 : (p * ratio);
    const int selected_toks = full_dense ? 0 : (keep * ratio);
    const int total = full_dense ? n : (pinned_toks + selected_toks + (n % ratio));
    const int chunk = (total + QSA_KV_SPLITS - 1) / QSA_KV_SPLITS;
    const int start = split_id * chunk;
    const int end = min(start + chunk, total);

    if (start >= end) {
        if (lane == 0) {
            out_p[d] = -FLT_MAX;
            out_p[d + 1] = 0.0f;
        }
        return;
    }

    const int kvh = h / (nh / nk);
    const float* qh = q + static_cast<size_t>(h) * 2 * d;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d));
    const bool fold_mem = (split_id == 0) && (mem_num_slots > 0) && (mem_k_rot != nullptr) && (mem_v != nullptr);

    if (d == 256) {
        const int d0 = lane * 8;
        const float4 q0 = *reinterpret_cast<const float4*>(qh + d0);
        const float4 q1 = *reinterpret_cast<const float4*>(qh + d0 + 4);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float sum = 0.0f, peak = -FLT_MAX;
        const size_t kv_layer_off = static_cast<size_t>(layer) * 2 * nk * d;
        const size_t kv_head_off = static_cast<size_t>(kvh) * d + d0;

        for (int i = start; i < end; ++i) {
            int tok;
            if (full_dense || i < pinned_toks) {
                tok = i;
            } else if (i < pinned_toks + selected_toks) {
                const int si = i - pinned_toks;
                tok = ids[si / ratio] * ratio + (si % ratio);
            } else {
                tok = full * ratio + (i - pinned_toks - selected_toks);
            }
            const __half* kc = rows[tok] + kv_layer_off;
            const __half* vc = kc + static_cast<size_t>(nk) * d;
            uint4 kr = __ldg(reinterpret_cast<const uint4*>(kc + kv_head_off));
            const __half2* kh = reinterpret_cast<const __half2*>(&kr);
            float2 k0 = __half22float2(kh[0]);
            float2 k1 = __half22float2(kh[1]);
            float2 k2 = __half22float2(kh[2]);
            float2 k3 = __half22float2(kh[3]);
            float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, fmaf(q0.w, k1.y,
                        fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, q1.w * k3.y)))))));
            float score = warp_reduce_sum(dot) * inv_sqrt_d;
            if (tok < pasta_token_end) score += pasta_alpha;
            float next = fmaxf(peak, score);
            float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
            float beta = expf(score - next);
            sum = sum * alpha + beta;

            uint4 vr = __ldg(reinterpret_cast<const uint4*>(vc + kv_head_off));
            const __half2* vh = reinterpret_cast<const __half2*>(&vr);
            float2 v0 = __half22float2(vh[0]);
            float2 v1 = __half22float2(vh[1]);
            float2 v2 = __half22float2(vh[2]);
            float2 v3 = __half22float2(vh[3]);
            acc[0] = fmaf(acc[0], alpha, beta * v0.x);
            acc[1] = fmaf(acc[1], alpha, beta * v0.y);
            acc[2] = fmaf(acc[2], alpha, beta * v1.x);
            acc[3] = fmaf(acc[3], alpha, beta * v1.y);
            acc[4] = fmaf(acc[4], alpha, beta * v2.x);
            acc[5] = fmaf(acc[5], alpha, beta * v2.y);
            acc[6] = fmaf(acc[6], alpha, beta * v3.x);
            acc[7] = fmaf(acc[7], alpha, beta * v3.y);
            peak = next;
        }
        if (fold_mem) {
            for (int ms = 0; ms < mem_num_slots; ++ms) {
                const size_t moff = (static_cast<size_t>(kvh) * mem_num_slots + ms) * d + d0;
                const float4 km0 = __ldg(reinterpret_cast<const float4*>(mem_k_rot + moff));
                const float4 km1 = __ldg(reinterpret_cast<const float4*>(mem_k_rot + moff + 4));
                float dot = fmaf(q0.x, km0.x, fmaf(q0.y, km0.y, fmaf(q0.z, km0.z, fmaf(q0.w, km0.w,
                            fmaf(q1.x, km1.x, fmaf(q1.y, km1.y, fmaf(q1.z, km1.z, q1.w * km1.w)))))));
                float score = warp_reduce_sum(dot) * inv_sqrt_d + mem_log_scale;
                float next = fmaxf(peak, score);
                float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
                float beta = expf(score - next);
                sum = sum * alpha + beta;
                const float4 vm0 = __ldg(reinterpret_cast<const float4*>(mem_v + moff));
                const float4 vm1 = __ldg(reinterpret_cast<const float4*>(mem_v + moff + 4));
                acc[0] = fmaf(acc[0], alpha, beta * vm0.x);
                acc[1] = fmaf(acc[1], alpha, beta * vm0.y);
                acc[2] = fmaf(acc[2], alpha, beta * vm0.z);
                acc[3] = fmaf(acc[3], alpha, beta * vm0.w);
                acc[4] = fmaf(acc[4], alpha, beta * vm1.x);
                acc[5] = fmaf(acc[5], alpha, beta * vm1.y);
                acc[6] = fmaf(acc[6], alpha, beta * vm1.z);
                acc[7] = fmaf(acc[7], alpha, beta * vm1.w);
                peak = next;
            }
        }
        *reinterpret_cast<float4*>(out_p + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(out_p + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            out_p[d] = peak;
            out_p[d + 1] = sum;
        }
    } else {
        float acc[8] = {};
        float sum = 0.0f, peak = -FLT_MAX;
        for (int i = start; i < end; ++i) {
            int tok;
            if (full_dense || i < pinned_toks) {
                tok = i;
            } else if (i < pinned_toks + selected_toks) {
                const int si = i - pinned_toks;
                tok = ids[si / ratio] * ratio + (si % ratio);
            } else {
                tok = full * ratio + (i - pinned_toks - selected_toks);
            }
            const __half* kc = rows[tok] + static_cast<size_t>(layer) * 2 * nk * d;
            const __half* vc = kc + static_cast<size_t>(nk) * d;
            size_t off = static_cast<size_t>(kvh) * d;
            float dot = 0.0f;
            for (int j = lane; j < d; j += 32) dot += qh[j] * __half2float(__ldg(&kc[off + j]));
            float score = warp_reduce_sum(dot) * inv_sqrt_d;
            if (tok < pasta_token_end) score += pasta_alpha;
            float next = fmaxf(peak, score);
            float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
            float beta = expf(score - next);
            sum = sum * alpha + beta;
            for (int j = lane; j < d; j += 32) acc[j / 32] = fmaf(acc[j / 32], alpha, beta * __half2float(__ldg(&vc[off + j])));
            peak = next;
        }
        if (fold_mem) {
            for (int ms = 0; ms < mem_num_slots; ++ms) {
                const size_t moff = (static_cast<size_t>(kvh) * mem_num_slots + ms) * d;
                float dot = 0.0f;
                for (int j = lane; j < d; j += 32) dot += qh[j] * __ldg(&mem_k_rot[moff + j]);
                float score = warp_reduce_sum(dot) * inv_sqrt_d + mem_log_scale;
                float next = fmaxf(peak, score);
                float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
                float beta = expf(score - next);
                sum = sum * alpha + beta;
                for (int j = lane; j < d; j += 32) acc[j / 32] = fmaf(acc[j / 32], alpha, beta * __ldg(&mem_v[moff + j]));
                peak = next;
            }
        }
        for (int j = lane; j < d; j += 32) out_p[j] = acc[j / 32];
        if (lane == 0) {
            out_p[d] = peak;
            out_p[d + 1] = sum;
        }
    }
}

__global__ void sparse_context_split_kv_kernel(
    const float* q, __half* const* rows, int layer, const int* ids,
    float* split_ws, const Qwen4StepParams* sp, int direct_pos, int ti,
    int nh, int nk, int d, int ratio, int keep,
    int pin_override, int pasta_end_override, float pasta_alpha_override,
    const float* mem_k_rot, const float* mem_v, int mem_num_slots, float mem_log_scale
) {
    const int stride = (d + 5) & ~3;
    const int pos = direct_pos >= 0 ? direct_pos : sp->seq_pos + ti;
    const int pin_blocks = (sp != nullptr) ? sp->qsa_pin_blocks : pin_override;
    const int pasta_end = (sp != nullptr) ? sp->qsa_l1_token_end : pasta_end_override;
    const float pasta_alpha = (sp != nullptr) ? sp->qsa_pasta_alpha : pasta_alpha_override;
    float* part = split_ws + (size_t(blockIdx.x) * QSA_KV_SPLITS + blockIdx.y) * stride;
    context_partial<false>(q, rows, layer, ids, part, pos, nh, nk, d, ratio, keep, blockIdx.y, threadIdx.x,
        pin_blocks, pasta_end, pasta_alpha,
        mem_k_rot, mem_v, mem_num_slots, mem_log_scale);
}

__device__ __forceinline__ void context_reduce(
    const float* q, const float* base, float* ctx, int d, int stride_s
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid >= d) return;
    float max_p = -FLT_MAX;
    float p_arr[QSA_KV_SPLITS];
    float s_arr[QSA_KV_SPLITS];
#pragma unroll
    for (int s = 0; s < QSA_KV_SPLITS; ++s) {
        p_arr[s] = base[s * stride_s + d];
        s_arr[s] = base[s * stride_s + d + 1];
        if (s_arr[s] > 0.0f && p_arr[s] > max_p) max_p = p_arr[s];
    }
    float total_s = 0.0f;
    float total_a = 0.0f;
#pragma unroll
    for (int s = 0; s < QSA_KV_SPLITS; ++s) {
        if (s_arr[s] > 0.0f) {
            float w = expf(p_arr[s] - max_p);
            total_s = fmaf(s_arr[s], w, total_s);
            total_a = fmaf(base[s * stride_s + tid], w, total_a);
        }
    }
    const float g = __ldg(&q[static_cast<size_t>(h) * 2 * d + d + tid]);
    ctx[static_cast<size_t>(h) * d + tid] = ((total_s > 0.0f) ? (total_a / total_s) : 0.0f) * sigmoidf_safe(g);
}

__global__ void sparse_context_reduce_kernel(
    const float* q, const float* split_ws, float* ctx, int d
) {
    const int stride = (d + 5) & ~3;
    context_reduce(q, split_ws + size_t(blockIdx.x) * QSA_KV_SPLITS * stride, ctx, d, stride);
}

// Each token and query head owns eight warps. Their contiguous causal
// ranges, online softmax and final FP32 reduction match the decode path.
// Shared memory replaces the per-token global partials and launch pair.
__global__ void dense_prefill_context(
    const float* q, __half* const* rows, int layer, float* ctx,
    int seq_base, int nh, int nk, int d,
    int pasta_token_end, float pasta_alpha,
    const float* mem_k_rot, const float* mem_v, int mem_num_slots, float mem_log_scale
) {
    __shared__ __align__(16) float parts[QSA_KV_SPLITS * 260];
    const int stride = (d + 5) & ~3;
    const int split = threadIdx.x / 32;
    const size_t offset = size_t(blockIdx.y) * nh * d;
    const float* query = q + 2 * offset;
    context_partial<true>(query, rows, layer, nullptr, parts + split * stride,
        seq_base + int(blockIdx.y), nh, nk, d, 1, 0, split, threadIdx.x % 32,
        0, pasta_token_end, pasta_alpha,
        mem_k_rot, mem_v, mem_num_slots, mem_log_scale);
    __syncthreads();
    context_reduce(query, parts, ctx + offset, d, stride);
}

// Fast vectorized FP16 linear projection (uint4 __half22float2 + shared x!)
__global__ void linear_f16_warp_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    extern __shared__ float x_smem[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int o = blockIdx.x * warps + wid;
    const float* xt = x + static_cast<size_t>(ti) * in_dim;
    for (int k = tid; k < in_dim; k += blockDim.x) x_smem[k] = __ldg(&xt[k]);
    __syncthreads();
    if (o >= out_dim) return;
    const __half* wr = w + static_cast<size_t>(o) * in_dim;
    float acc = 0.0f;
    if ((in_dim & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
        const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_smem);
        const int n8 = in_dim >> 3;
        for (int k = lane; k < n8; k += 32) {
            uint4 raw = __ldg(&wr8[k]);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float4 x0 = x4[k * 2];
            float4 x1 = x4[k * 2 + 1];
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
        for (int k = lane; k < in_dim; k += 32) acc = fmaf(__half2float(__ldg(&wr[k])), x_smem[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(ti) * out_dim + o] = acc;
}

// True M=2 dual-row FP16 linear projection: loads w ONCE from HBM!
__global__ void linear_f16_warp_m2_kernel(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ y,
    int in_dim,
    int out_dim
) {
    extern __shared__ float x_smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps = blockDim.x >> 5;
    const int o = blockIdx.x * warps + wid;
    const int total_in = 2 * in_dim;
    for (int k = tid; k < total_in; k += blockDim.x) x_smem[k] = __ldg(&x[k]);
    __syncthreads();
    if (o >= out_dim) return;
    const __half* wr = w + static_cast<size_t>(o) * in_dim;
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((in_dim & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
        const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
        const float4* x04 = reinterpret_cast<const float4*>(x_smem);
        const float4* x14 = reinterpret_cast<const float4*>(x_smem + in_dim);
        const int n8 = in_dim >> 3;
        for (int k = lane; k < n8; k += 32) {
            uint4 raw = __ldg(&wr8[k]);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float2 w0 = __half22float2(h2[0]);
            float2 w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]);
            float2 w3 = __half22float2(h2[3]);
            float4 a0 = x04[k * 2], a1 = x04[k * 2 + 1];
            float4 b0 = x14[k * 2], b1 = x14[k * 2 + 1];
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
        const float* x1 = x_smem + in_dim;
        for (int k = lane; k < in_dim; k += 32) {
            float wv = __half2float(__ldg(&wr[k]));
            acc0 = fmaf(wv, x_smem[k], acc0);
            acc1 = fmaf(wv, x1[k], acc1);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        y[o] = acc0;
        y[out_dim + o] = acc1;
    }
}

// True M=2 dual-row fused QSA Q/K/V Q6_K __dp4a projection: loads weights ONCE from HBM!
__global__ void qsa_qkv_proj_q8_m2_kernel(
    const float* __restrict__ x,
    const BlockQ8_1* __restrict__ x_q8,
    const void* __restrict__ w_q, int q_q6,
    const void* __restrict__ w_k, int k_q6,
    const void* __restrict__ w_v, int v_q6,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int hidden,
    int rows_q,
    int rows_k,
    int rows_v
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int nb_q8 = hidden >> 5;
    const int n_blocks = hidden >> 8;

    const int* src_i = reinterpret_cast<const int*>(x_q8);
    int* dst_i = reinterpret_cast<int*>(s_x_q8);
    const int total_ints = 2 * nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
    for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    __syncthreads();

    const int total_rows = rows_q + rows_k + rows_v;
    const int r = blockIdx.x * 32 + sub_id;
    if (r >= total_rows) return;

    const void* w_ptr = nullptr;
    int is_q6 = 0;
    int local_r = 0;
    float* dst0 = nullptr;
    float* dst1 = nullptr;
    if (r < rows_q) {
        w_ptr = w_q; is_q6 = q_q6; local_r = r; dst0 = q_out + r; dst1 = q_out + rows_q + r;
    } else if (r < rows_q + rows_k) {
        w_ptr = w_k; is_q6 = k_q6; local_r = r - rows_q; dst0 = k_out + local_r; dst1 = k_out + rows_k + local_r;
    } else {
        w_ptr = w_v; is_q6 = v_q6; local_r = r - rows_q - rows_k; dst0 = v_out + local_r; dst1 = v_out + rows_v + local_r;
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

// Fused QSA Q/K/V Q6_K __dp4a projection sharing BlockQ8_1(x) in SMEM (1 launch instead of 3!)
__global__ void qsa_qkv_proj_q8_kernel(
    const float* __restrict__ x,
    const BlockQ8_1* __restrict__ x_q8,
    const void* __restrict__ w_q, int q_q6,
    const void* __restrict__ w_k, int k_q6,
    const void* __restrict__ w_v, int v_q6,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int hidden,
    int rows_q,
    int rows_k,
    int rows_v
) {
    extern __shared__ BlockQ8_1 s_x_q8[];
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane8 = tid & 7;
    const int sub_id = tid >> 3;
    const int nb_q8 = hidden >> 5;
    const int n_blocks = hidden >> 8;

    const int* src_i = reinterpret_cast<const int*>(x_q8 + static_cast<size_t>(ti) * nb_q8);
    int* dst_i = reinterpret_cast<int*>(s_x_q8);
    const int total_ints = nb_q8 * static_cast<int>(sizeof(BlockQ8_1) / sizeof(int));
    for (int i = tid; i < total_ints; i += blockDim.x) dst_i[i] = __ldg(&src_i[i]);
    __syncthreads();

    const int total_rows = rows_q + rows_k + rows_v;
    const int r = blockIdx.x * 32 + sub_id;
    if (r >= total_rows) return;

    const void* w_ptr = nullptr;
    int is_q6 = 0;
    int local_r = 0;
    float* dst = nullptr;
    if (r < rows_q) {
        w_ptr = w_q; is_q6 = q_q6; local_r = r; dst = q_out + static_cast<size_t>(ti) * rows_q + r;
    } else if (r < rows_q + rows_k) {
        w_ptr = w_k; is_q6 = k_q6; local_r = r - rows_q; dst = k_out + static_cast<size_t>(ti) * rows_k + local_r;
    } else {
        w_ptr = w_v; is_q6 = v_q6; local_r = r - rows_q - rows_k; dst = v_out + static_cast<size_t>(ti) * rows_v + local_r;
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

__global__ void sparse_context(const float* q, __half* const* rows, int layer,
    const int* ids, float* ctx, const Qwen4StepParams* sp, int ti, int nh, int nk,
    int d, int ratio, int keep,
    int pin_override, int pasta_end_override, float pasta_alpha_override,
    const float* mem_k_rot, const float* mem_v, int mem_num_slots, float mem_log_scale) {
    const int n = sp->seq_pos + ti + 1;
    const int full = n / ratio;
    const int pin_blocks = (sp != nullptr) ? sp->qsa_pin_blocks : pin_override;
    const int pasta_end = (sp != nullptr) ? sp->qsa_l1_token_end : pasta_end_override;
    const float pasta_alpha = (sp != nullptr) ? sp->qsa_pasta_alpha : pasta_alpha_override;
    const int p = (pin_blocks > 0) ? pin_blocks : 0;
    const bool full_dense = (full <= p + keep);
    const int pinned_toks = full_dense ? 0 : (p * ratio);
    const int selected_toks = full_dense ? 0 : (keep * ratio);
    const int total = full_dense ? n : (pinned_toks + selected_toks + (n % ratio));
    int h = blockIdx.x, kvh = h / (nh / nk), lane = threadIdx.x;
    q += h * 2 * d;
    float acc[8] = {}, sum = 0, peak = -FLT_MAX;
    const float inv_sqrt_d = rsqrtf(float(d));
    for (int i = 0; i < total; ++i) {
        int tok;
        if (full_dense || i < pinned_toks) {
            tok = i;
        } else if (i < pinned_toks + selected_toks) {
            const int si = i - pinned_toks;
            tok = ids[si / ratio] * ratio + (si % ratio);
        } else {
            tok = full * ratio + (i - pinned_toks - selected_toks);
        }
        const __half* kc = rows[tok] + size_t(layer) * 2 * nk * d;
        const __half* vc = kc + nk * d;
        size_t off = size_t(kvh) * d;
        float dot = 0;
        for (int j = lane; j < d; j += 32) dot += q[j] * __half2float(kc[off + j]);
        float score = warp_reduce_sum(dot) * inv_sqrt_d;
        if (tok < pasta_end) score += pasta_alpha;
        float next = fmaxf(peak, score);
        float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
        float beta = expf(score - next);
        sum = sum * alpha + beta;
        for (int j = lane; j < d; j += 32) acc[j / 32] = acc[j / 32] * alpha + beta * __half2float(vc[off + j]);
        peak = next;
    }
    if (mem_num_slots > 0 && mem_k_rot != nullptr && mem_v != nullptr) {
        for (int ms = 0; ms < mem_num_slots; ++ms) {
            const size_t moff = (static_cast<size_t>(kvh) * mem_num_slots + ms) * d;
            float dot = 0.0f;
            for (int j = lane; j < d; j += 32) dot += q[j] * __ldg(&mem_k_rot[moff + j]);
            float score = warp_reduce_sum(dot) * inv_sqrt_d + mem_log_scale;
            float next = fmaxf(peak, score);
            float alpha = (peak == -FLT_MAX) ? 0.0f : expf(peak - next);
            float beta = expf(score - next);
            sum = sum * alpha + beta;
            for (int j = lane; j < d; j += 32) acc[j / 32] = acc[j / 32] * alpha + beta * __ldg(&mem_v[moff + j]);
            peak = next;
        }
    }
    for (int j=lane;j<d;j+=32) ctx[h*d+j]=acc[j/32]/sum*sigmoidf_safe(q[d+j]);
}

// Direct-position variant for batched prefill (no StepParams pointer indirection)
__global__ void prepare_heads_pos(float* q, float* k, float* v, float* iq,
    const float* qw, const float* kw, const float* iw, const float* pw,
    __half* const* rows, int layer, float* tail, __half* pool,
    int base, int rope_base, int nh, int nk, int d, int ni, int di, int ratio, int rot,
    float theta, int sh, int sw, float eps, int m) {
    const int h = blockIdx.x;
    const int i = blockIdx.y;
    const int pos = base + i;
    const int rpos = rope_base + i;
    if (h == nh + nk + ni) {
        pool_index_group<true>(iq, pw, tail, pool, m, base, rope_base, ni, di, ratio,
            rot, theta, sh, sw, eps);
        return;
    }
    const bool key = h >= nh && h < nh + nk;
    float* p;
    const float* w;
    int dim;
    if (h < nh) {
        p = q + (size_t(i) * nh + h) * 2 * d;
        w = qw;
        dim = d;
    } else if (key) {
        p = k + (size_t(i) * nk + h - nh) * d;
        w = kw;
        dim = d;
    } else {
        p = iq + (size_t(i) * (ni + 1) + h - nh - nk) * di;
        w = iw;
        dim = di;
    }
    __shared__ float warp_sums[32];
    float sum = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) sum += p[j] * p[j];
    const float inv = rsqrtf(block_reduce_sum(sum, warp_sums, threadIdx.x, blockDim.x) / dim + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) p[j] *= inv * w[j];
    __syncthreads();
    rotate_qsa_head<true>(p, rot, theta, rpos, rpos, rpos, sh, sw);
    __syncthreads();
    if (key) {
        const size_t off = size_t(h - nh) * d;
        __half* kc = rows[pos] + size_t(layer) * 2 * nk * d + off;
        __half* vc = kc + nk * d;
        const float* src = v + size_t(i) * nk * d + off;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            kc[j] = __float2half_rn(p[j]);
            vc[j] = __float2half_rn(src[j]);
        }
    }
}

__global__ void index_scores_pos(const float* iq, const __half* pool, float* scores,
    int pos, int ni, int di, int ratio, int keep) {
    int n=(pos+1)/ratio;
    if (n<=keep) return;
    int lane=threadIdx.x%32;
    for (int b=blockIdx.x*8+threadIdx.x/32;b<n;b+=gridDim.x*8) {
        float score=0;
        for (int h=0;h<ni;++h) {
            float dot=0;
            for (int j=lane;j<di;j+=32) dot+=iq[h*di+j]*__half2float(__ldg(&pool[size_t(b)*di+j]));
            score+=fmaxf(0.f,warp_reduce_sum(dot));
        }
        if (!lane) scores[b]=score*rsqrtf(float(di));
    }
}

__global__ void select_blocks_pos(const float* scores, int* ids, int pos, int ratio, int keep) {
    int n=(pos+1)/ratio;
    select_qsa_blocks_256(scores, ids, n, keep);
}

__global__ void sparse_context_pos(const float* q, __half* const* rows, int layer,
    const int* ids, float* ctx, int pos, int nh, int nk, int d, int ratio, int keep) {
    int n=pos+1, full=n/ratio, selected=min(full,keep)*ratio;
    int h=blockIdx.x, kvh=h/(nh/nk), lane=threadIdx.x;
    q+=h*2*d;
    float acc[8]={}, sum=0, peak=-FLT_MAX;
    for (int i=0;i<selected+n%ratio;++i) {
        int tok=full<=keep ? i : (i<selected ? ids[i/ratio]*ratio+i%ratio : full*ratio+i-selected);
        const __half* kc=rows[tok]+size_t(layer)*2*nk*d;
        const __half* vc=kc+nk*d;
        size_t off=size_t(kvh)*d;
        float dot=0;
        for (int j=lane;j<d;j+=32) dot+=q[j]*__half2float(kc[off+j]);
        float score=warp_reduce_sum(dot)*rsqrtf(float(d));
        float next=fmaxf(peak,score);
        float alpha=expf(peak-next), beta=expf(score-next);
        sum=sum*alpha+beta;
        for (int j=lane;j<d;j+=32) acc[j/32]=acc[j/32]*alpha+beta*__half2float(vc[off+j]);
        peak=next;
    }
    for (int j=lane;j<d;j+=32) ctx[h*d+j]=acc[j/32]/sum*sigmoidf_safe(q[d+j]);
}

__global__ void linear_f32_warp_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int m,
    int in_dim,
    int out_dim
) {
    extern __shared__ float x_smem[];
    int ti = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int warps = blockDim.x >> 5;
    int o = blockIdx.x * warps + wid;
    const float* xt = x + static_cast<size_t>(ti) * in_dim;
    for (int k = tid; k < in_dim; k += blockDim.x) x_smem[k] = __ldg(&xt[k]);
    __syncthreads();
    if (o >= out_dim) return;
    const float* wr = w + static_cast<size_t>(o) * in_dim;
    float acc = 0.0f;
    if ((in_dim & 3) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) {
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x_smem);
        int n4 = in_dim >> 2;
        for (int k = lane; k < n4; k += 32) {
            float4 wv = __ldg(&w4[k]);
            float4 xv = x4[k];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (int k = lane; k < in_dim; k += 32) acc = fmaf(__ldg(&wr[k]), x_smem[k], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(ti) * out_dim + o] = acc;
}

__global__ void linear_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int m,
    int in_dim,
    int out_dim
) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int ti = blockIdx.y;
    if (o >= out_dim || ti >= m) return;
    const float* xt = x + static_cast<size_t>(ti) * in_dim;
    const float* wr = w + static_cast<size_t>(o) * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) acc = fmaf(wr[k], xt[k], acc);
    y[static_cast<size_t>(ti) * out_dim + o] = acc;
}

__global__ void lora_step_add_f16_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    const __half* const* __restrict__ a_ptrs,
    const __half* const* __restrict__ b_ptrs,
    const Qwen4StepParams* __restrict__ sp,
    int in_dim,
    int out_dim
) {
    __shared__ float mid[64];
    int ti = blockIdx.x;
    int tid = threadIdx.x;
    int active = sp->lora_active_count;
    if (active <= 0) return;
    if (active > 4) active = 4;

    const float* xt = x + static_cast<size_t>(ti) * in_dim;
    float* yt = y + static_cast<size_t>(ti) * out_dim;

    for (int s = 0; s < active; ++s) {
        const __half* a = a_ptrs[s];
        const __half* b = b_ptrs[s];
        int rank = sp->lora_rank[s];
        float scale = sp->lora_scale[s];
        if (!a || !b || rank <= 0 || rank > 64 || scale == 0.0f) continue;
        for (int r = tid; r < rank; r += blockDim.x) {
            const __half* ar = a + static_cast<size_t>(r) * in_dim;
            float acc = 0.0f;
            for (int k = 0; k < in_dim; ++k) acc = fmaf(__half2float(ar[k]), xt[k], acc);
            mid[r] = acc;
        }
        __syncthreads();
        for (int o = tid; o < out_dim; o += blockDim.x) {
            const __half* br = b + static_cast<size_t>(o) * rank;
            float acc = 0.0f;
            for (int r = 0; r < rank; ++r) acc = fmaf(__half2float(br[r]), mid[r], acc);
            yt[o] += scale * acc;
        }
        __syncthreads();
    }
}

__global__ void copy_f32_kernel(const float* src, float* dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}

__global__ void add_inplace_f32_kernel(float* dst, const float* src, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
    uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ bool mask_bit_allowed(const uint64_t* mask, int idx) {
    return !mask || (((__ldg(&mask[idx >> 6]) >> (idx & 63)) & 1ULL) != 0ULL);
}

__device__ __forceinline__ float apply_history_penalties(
    float v,
    int idx,
    const uint64_t* history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* dry_ids,
    const float* dry_vals,
    int dry_count
) {
    if (!isfinite(v)) return v;
    if (history_mask != nullptr && (presence_penalty != 0.0f || repeat_penalty != 1.0f)) {
        bool seen = (((__ldg(&history_mask[idx >> 6]) >> (idx & 63)) & 1ULL) != 0ULL);
        if (seen) {
            if (repeat_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
            }
            if (presence_penalty != 0.0f) {
                v -= presence_penalty;
            }
        }
    }
    if (dry_count > 0 && dry_ids != nullptr && dry_vals != nullptr) {
        for (int d = 0; d < dry_count; ++d) {
            if (dry_ids[d] == idx) {
                v -= dry_vals[d];
                break;
            }
        }
    }
    return v;
}

__device__ __forceinline__ void warp_argmax_better(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
    }
}

__device__ __forceinline__ float apply_latb_and_penalties(
    float v,
    int idx,
    const uint64_t* latb_foreign_mask,
    float latb_best_allowed,
    float latb_margin,
    float latb_penalty,
    const uint64_t* history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* dry_ids,
    const float* dry_vals,
    int dry_count
) {
    if (!isfinite(v)) return v;
    if (latb_foreign_mask != nullptr && latb_penalty != 0.0f && isfinite(latb_best_allowed)) {
        bool is_foreign = (((__ldg(&latb_foreign_mask[idx >> 6]) >> (idx & 63)) & 1ULL) != 0ULL);
        if (is_foreign && (v - latb_best_allowed) < latb_margin) {
            v = isinf(latb_penalty) ? -CUDART_INF_F : (v + latb_penalty);
            if (!isfinite(v)) return v;
        }
    }
    return apply_history_penalties(
        v, idx, history_mask, presence_penalty, repeat_penalty, dry_ids, dry_vals, dry_count
    );
}

__global__ void latb_best_allowed_stage1_kernel(
    const float* __restrict__ logits,
    int vocab,
    const uint64_t* __restrict__ allowed_mask,
    const uint64_t* __restrict__ latb_foreign_mask,
    float* __restrict__ blk_max
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int stride = gridDim.x * blockDim.x;
    float bv = -CUDART_INF_F;
    for (int k = bid * blockDim.x + tid; k < vocab; k += stride) {
        if (!mask_bit_allowed(allowed_mask, k)) continue;
        bool is_foreign = (((__ldg(&latb_foreign_mask[k >> 6]) >> (k & 63)) & 1ULL) != 0ULL);
        if (is_foreign) continue;
        float v = __ldg(&logits[k]);
        if (isfinite(v) && v > bv) bv = v;
    }
    bv = warp_reduce_max(bv);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = bv;
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? sm[lane] : -CUDART_INF_F;
        wv = warp_reduce_max(wv);
        if (lane == 0) blk_max[bid] = wv;
    }
}

__global__ void latb_best_allowed_stage2_kernel(
    const float* __restrict__ blk_max,
    uint32_t* __restrict__ scratch
) {
    int tid = threadIdx.x;
    float v = (tid < 64) ? blk_max[tid] : -CUDART_INF_F;
    v = warp_reduce_max(v);
    __shared__ float sm[2];
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float best = fmaxf(sm[0], sm[1]);
        scratch[1800] = __float_as_uint(best);
    }
}

__global__ void argmax_stage1_enhanced_kernel(
    Qwen4EnhancedSampleIo io,
    Qwen4EnhancedSampleParams p,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int stride = gridDim.x * blockDim.x;
    float best_allowed = (io.latb_foreign_mask != nullptr)
        ? __uint_as_float(io.scratch_u32[1800])
        : -CUDART_INF_F;

    float bv = -FLT_MAX;
    int bi = 0x7FFFFFFF;
    bool has_any = false;
    for (int k = bid * blockDim.x + tid; k < p.vocab; k += stride) {
        if (!mask_bit_allowed(io.allowed_mask, k)) continue;
        float v = __ldg(&io.logits[k]);
        if (!isfinite(v)) continue;
        v = apply_latb_and_penalties(
            v, k, io.latb_foreign_mask, best_allowed, p.latb_confidence_margin, p.latb_soft_penalty,
            io.history_mask, p.presence_penalty, p.repeat_penalty, io.dry_ids, io.dry_vals, p.dry_count
        );
        if (!isfinite(v)) continue;
        has_any = true;
        warp_argmax_better(bv, bi, v, k);
    }
    if (!has_any) {
        bv = -FLT_MAX;
        bi = -1;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_vals[8];
    __shared__ int s_ids[8];
    if (lane == 0) { s_vals[wid] = bv; s_ids[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_vals[lane] : -FLT_MAX;
        int wi = (lane < 8) ? s_ids[lane] : -1;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, offset);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) { blk_vals[bid] = wv; blk_ids[bid] = wi; }
    }
}

__global__ void topk_radix_hist_enhanced_kernel(
    Qwen4EnhancedSampleIo io,
    Qwen4EnhancedSampleParams p,
    int shift
) {
    __shared__ uint32_t shist[256];
    uint32_t* hist = io.scratch_u32;
    uint32_t* st = io.scratch_u32 + 256;
    if (shift < 24 && st[2] == 0u) return;
    uint32_t prefix = (shift == 24) ? 0u : st[0];
    uint32_t mask_hi = (shift == 24) ? 0u : (~0u << (shift + 8));
    float best_allowed = (io.latb_foreign_mask != nullptr)
        ? __uint_as_float(io.scratch_u32[1800])
        : -CUDART_INF_F;

    int tid = threadIdx.x;
    shist[tid] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int k = blockIdx.x * blockDim.x + tid; k < p.vocab; k += stride) {
        if (!mask_bit_allowed(io.allowed_mask, k)) continue;
        float v = __ldg(&io.logits[k]);
        if (!isfinite(v)) continue;
        v = apply_latb_and_penalties(
            v, k, io.latb_foreign_mask, best_allowed, p.latb_confidence_margin, p.latb_soft_penalty,
            io.history_mask, p.presence_penalty, p.repeat_penalty, io.dry_ids, io.dry_vals, p.dry_count
        );
        if (!isfinite(v)) continue;
        uint32_t ord = float_to_ordered_u32(v);
        if (shift < 24 && (ord & mask_hi) != prefix) continue;
        atomicAdd(&shist[(ord >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    uint32_t c = shist[tid];
    if (c > 0) atomicAdd(&hist[tid], c);
}

__global__ void topk_collect_gt_enhanced_kernel(
    Qwen4EnhancedSampleIo io,
    Qwen4EnhancedSampleParams p
) {
    uint32_t* st = io.scratch_u32 + 256;
    if (st[2] == 0u) return;
    const uint32_t thresh = st[0];
    int32_t* gt_ids = reinterpret_cast<int32_t*>(io.scratch_u32 + 264);
    float* gt_vals = reinterpret_cast<float*>(io.scratch_u32 + 520);
    float best_allowed = (io.latb_foreign_mask != nullptr)
        ? __uint_as_float(io.scratch_u32[1800])
        : -CUDART_INF_F;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int chunk = (p.vocab + 63) / 64;
    const int lo = b * chunk;
    const int hi = min(p.vocab, lo + chunk);

    uint32_t local_eq = 0u;
    for (int k = lo + tid; k < hi; k += blockDim.x) {
        if (!mask_bit_allowed(io.allowed_mask, k)) continue;
        float v = __ldg(&io.logits[k]);
        if (!isfinite(v)) continue;
        v = apply_latb_and_penalties(
            v, k, io.latb_foreign_mask, best_allowed, p.latb_confidence_margin, p.latb_soft_penalty,
            io.history_mask, p.presence_penalty, p.repeat_penalty, io.dry_ids, io.dry_vals, p.dry_count
        );
        if (!isfinite(v)) continue;
        uint32_t ord = float_to_ordered_u32(v);
        if (ord > thresh) {
            uint32_t s = atomicAdd(&st[3], 1u);
            if (s < 256u) { gt_ids[s] = k; gt_vals[s] = v; }
        } else if (ord == thresh) {
            ++local_eq;
        }
    }
    __shared__ uint32_t s_eq[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_eq += __shfl_down_sync(0xFFFFFFFFu, local_eq, off);
    if (lane == 0) s_eq[wid] = local_eq;
    __syncthreads();
    if (tid == 0) {
        uint32_t total = 0u;
        for (int w = 0; w < 8; ++w) total += s_eq[w];
        io.scratch_u32[b] = total;
    }
}

__global__ void topk_collect_eq_enhanced_kernel(
    Qwen4EnhancedSampleIo io,
    Qwen4EnhancedSampleParams p
) {
    uint32_t* st = io.scratch_u32 + 256;
    if (st[2] == 0u) return;
    const int b = blockIdx.x;
    const uint32_t take = io.scratch_u32[128 + b];
    if (take == 0u) return;
    const uint32_t thresh = st[0];
    const uint32_t out_base = io.scratch_u32[64 + b];
    int32_t* eq_ids = reinterpret_cast<int32_t*>(io.scratch_u32 + 776);
    float best_allowed = (io.latb_foreign_mask != nullptr)
        ? __uint_as_float(io.scratch_u32[1800])
        : -CUDART_INF_F;
    const int chunk = (p.vocab + 63) / 64;
    const int lo = b * chunk;
    const int hi = min(p.vocab, lo + chunk);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ uint32_t s_wc[8];
    uint32_t written = 0u;
    for (int c = lo; c < hi && written < take; c += 256) {
        int k = c + tid;
        bool match = false;
        if (k < hi && mask_bit_allowed(io.allowed_mask, k)) {
            float v = __ldg(&io.logits[k]);
            if (isfinite(v)) {
                v = apply_latb_and_penalties(
                    v, k, io.latb_foreign_mask, best_allowed, p.latb_confidence_margin, p.latb_soft_penalty,
                    io.history_mask, p.presence_penalty, p.repeat_penalty, io.dry_ids, io.dry_vals, p.dry_count
                );
                match = isfinite(v) && (float_to_ordered_u32(v) == thresh);
            }
        }
        uint32_t ballot = __ballot_sync(0xFFFFFFFFu, match);
        uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) s_wc[wid] = __popc(ballot);
        __syncthreads();
        uint32_t warp_base = 0u, total_chunk = 0u;
        for (int w = 0; w < 8; ++w) {
            if (w < wid) warp_base += s_wc[w];
            total_chunk += s_wc[w];
        }
        if (match) {
            uint32_t pos = written + warp_base + lane_off;
            if (pos < take) eq_ids[out_base + pos] = k;
        }
        written += total_chunk;
        __syncthreads();
    }
}

__global__ void topk_sort_sample_enhanced_kernel(
    Qwen4EnhancedSampleParams p,
    uint32_t* __restrict__ scratch,
    int32_t* __restrict__ out_id
) {
    uint32_t* st = scratch + 256;
    const int i = threadIdx.x;
    const int gt = min(p.top_k, static_cast<int>(st[3]));
    const int count = min(p.top_k, gt + static_cast<int>(st[4]));
    if (count == 0) {
        if (i == 0) out_id[0] = -1;
        return;
    }
    int32_t* ids = reinterpret_cast<int32_t*>(scratch + 264);
    float* values = reinterpret_cast<float*>(scratch + 520);
    const int32_t* tied = reinterpret_cast<const int32_t*>(scratch + 776);
    __shared__ uint32_t keys[256];
    __shared__ int32_t tokens[256];
    __shared__ float probs[256];
    __shared__ float eff_temp;
    __shared__ float sum;
    __shared__ float mass;
    __shared__ int keep;
    if (i < gt) {
        keys[i] = float_to_ordered_u32(values[i]);
        tokens[i] = ids[i];
    }
    __syncthreads();
    if (i < gt) {
        const uint32_t key = keys[i];
        const int id = tokens[i];
        int rank = 0;
        for (int j = 0; j < gt; ++j)
            rank += keys[j] > key || (keys[j] == key && tokens[j] < id);
        ids[rank] = id;
        values[rank] = ordered_u32_to_float(key);
    } else if (i < count) {
        ids[i] = tied[i - gt];
        values[i] = ordered_u32_to_float(st[0]);
    }
    __syncthreads();
    if (i == 0) {
        float t_eff = p.temperature;
        if (p.edt_enabled && count > 1) {
            double se = 0.0, sze = 0.0;
            const float m0 = values[0];
            for (int j = 0; j < count; ++j) {
                double z = static_cast<double>(values[j] - m0);
                if (z > -30.0) {
                    double ex = exp(z);
                    se += ex;
                    sze += z * ex;
                }
            }
            float h = (se > 0.0) ? static_cast<float>(fmax(0.0, log(se) - sze / se)) : 0.0f;
            float span = p.edt_high_entropy - p.edt_low_entropy;
            float u = (span > 0.0f) ? fminf(fmaxf((h - p.edt_low_entropy) / span, 0.0f), 1.0f) : 0.0f;
            float smooth = u * u * (3.0f - 2.0f * u);
            t_eff = p.edt_min_temp + (p.edt_max_temp - p.edt_min_temp) * smooth;
        }
        eff_temp = fmaxf(t_eff, 1e-6f);
    }
    __syncthreads();
    if (i < count) probs[i] = expf((values[i] - values[0]) / eff_temp);
    __syncthreads();
    if (i == 0) {
        float total = 0.0f;
        for (int j = 0; j < count; ++j) total += probs[j];
        sum = total;
    }
    __syncthreads();
    if (i < count) probs[i] /= sum;
    __syncthreads();

    // Optional Min-P truncation + renormalization before Top-P (matches CPU order exactly).
    if (i == 0) {
        int n_minp = count;
        float m_minp = 1.0f;
        if (p.min_p > 0.0f && count > 1) {
            const float cutoff = probs[0] * p.min_p;
            int k_mp = 1;
            while (k_mp < count && probs[k_mp] >= cutoff) ++k_mp;
            if (k_mp < count) {
                n_minp = k_mp;
                float ren = 0.0f;
                for (int j = 0; j < k_mp; ++j) ren += probs[j];
                m_minp = ren;
            }
        }
        keep = n_minp;
        mass = m_minp;
    }
    __syncthreads();
    if (keep < count && i < keep && mass > 0.0f) {
        probs[i] /= mass;
    }
    __syncthreads();

    const int after_minp = keep;
    const bool truncate_topp = p.top_p < 1.0f && after_minp > 1;
    if (i == 0) {
        float total = 0.0f;
        int n = after_minp;
        if (truncate_topp) {
            n = 0;
            do {
                total += probs[n++];
            } while (n < after_minp && total < p.top_p);
        }
        mass = total;
        keep = n;
        st[5] = n;
    }
    __syncthreads();
    if (i < keep) {
        if (truncate_topp && mass > 0.0f) probs[i] /= mass;
        values[i] = probs[i];
    }
    __syncthreads();
    if (i == 0) {
        float acc = 0.0f;
        int chosen = keep - 1;
        for (int j = 0; j < keep; ++j) {
            acc += probs[j];
            if (p.rand_u <= acc) {
                chosen = j;
                break;
            }
        }
        out_id[0] = ids[chosen];
    }
}

__global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    int vocab,
    const uint64_t* __restrict__ allowed_mask,
    const uint64_t* __restrict__ history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* __restrict__ dry_ids,
    const float* __restrict__ dry_vals,
    int dry_count,
    float* __restrict__ blk_vals,
    int32_t* __restrict__ blk_ids
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int stride = gridDim.x * blockDim.x;
    int idx = bid * blockDim.x + tid;

    float bv = -FLT_MAX;
    int bi = 0x7FFFFFFF;
    bool has_any = false;
    const bool has_hist_pen = (history_mask != nullptr) && (presence_penalty != 0.0f || repeat_penalty != 1.0f);

    if (!allowed_mask && !has_hist_pen && dry_count == 0 && (vocab & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) {
        const float4* l4 = reinterpret_cast<const float4*>(logits);
        int n4 = vocab >> 2;
        for (int k = idx; k < n4; k += stride) {
            float4 v4 = __ldg(&l4[k]);
            int base = k << 2;
            if (isfinite(v4.x)) { has_any = true; warp_argmax_better(bv, bi, v4.x, base); }
            if (isfinite(v4.y)) { has_any = true; warp_argmax_better(bv, bi, v4.y, base + 1); }
            if (isfinite(v4.z)) { has_any = true; warp_argmax_better(bv, bi, v4.z, base + 2); }
            if (isfinite(v4.w)) { has_any = true; warp_argmax_better(bv, bi, v4.w, base + 3); }
        }
    } else {
        for (int k = idx; k < vocab; k += stride) {
            if (!mask_bit_allowed(allowed_mask, k)) continue;
            float v = __ldg(&logits[k]);
            if (!isfinite(v)) continue;
            v = apply_history_penalties(v, k, history_mask, presence_penalty, repeat_penalty, dry_ids, dry_vals, dry_count);
            if (!isfinite(v)) continue;
            has_any = true;
            warp_argmax_better(bv, bi, v, k);
        }
    }
    if (!has_any) {
        bv = -FLT_MAX;
        bi = -1;
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float s_vals[8];
    __shared__ int s_ids[8];
    if (lane == 0) {
        s_vals[wid] = bv;
        s_ids[wid] = bi;
    }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_vals[lane] : -FLT_MAX;
        int wi = (lane < 8) ? s_ids[lane] : -1;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, offset);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            blk_vals[bid] = wv;
            blk_ids[bid] = wi;
        }
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ blk_vals,
    const int32_t* __restrict__ blk_ids,
    int n_blks,
    int32_t* __restrict__ out_id
) {
    int tid = threadIdx.x;
    float bv = (tid < n_blks) ? blk_vals[tid] : -FLT_MAX;
    int bi = (tid < n_blks) ? blk_ids[tid] : -1;
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[2];
    __shared__ int si[2];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float rv = sv[0];
        int ri = si[0];
        if (si[1] >= 0 && (ri < 0 || sv[1] > rv || (sv[1] == rv && si[1] < ri))) {
            rv = sv[1];
            ri = si[1];
        }
        out_id[0] = ri;
    }
}

__global__ void argmax_rows_batch_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab
) {
    int ti = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* row = logits + static_cast<size_t>(ti) * vocab;
    float bv = -FLT_MAX;
    int bi = -1;
    for (int k = tid; k < vocab; k += blockDim.x) {
        float v = __ldg(&row[k]);
        if (isfinite(v) && (bi < 0 || v > bv || (v == bv && k < bi))) {
            bv = v;
            bi = k;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_vals[8];
    __shared__ int s_ids[8];
    if (lane == 0) { s_vals[wid] = bv; s_ids[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_vals[lane] : -FLT_MAX;
        int wi = (lane < 8) ? s_ids[lane] : -1;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, offset);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) out_ids[ti] = wi;
    }
}

// Exact L2-hot 4-pass 8-bit ordered-float radix histogram Top-K selector.
// scratch layout (uint32_t, 2048 elems = 8 KiB):
//   [0..256):     hist[256]
//   [256..264):   st: prefix, rem, total_valid, gt_cnt, eq_cnt, normalized support size
//   [264..520):   gt_ids[256]
//   [520..776):   gt_vals[256]
//   [776..1800):  eq_ids[1024]
__global__ void topk_radix_hist_kernel(
    const float* __restrict__ logits,
    int vocab,
    const uint64_t* __restrict__ allowed_mask,
    const uint64_t* __restrict__ history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* __restrict__ dry_ids,
    const float* __restrict__ dry_vals,
    int dry_count,
    int shift,
    uint32_t* __restrict__ scratch
) {
    __shared__ uint32_t shist[256];
    uint32_t* hist = scratch;
    uint32_t* st = scratch + 256;
    if (shift < 24 && st[2] == 0u) return;
    uint32_t prefix = (shift == 24) ? 0u : st[0];
    uint32_t mask_hi = (shift == 24) ? 0u : (~0u << (shift + 8));

    int tid = threadIdx.x;
    shist[tid] = 0;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    int idx = blockIdx.x * blockDim.x + tid;
    for (int k = idx; k < vocab; k += stride) {
        if (!mask_bit_allowed(allowed_mask, k)) continue;
        float v = __ldg(&logits[k]);
        if (!isfinite(v)) continue;
        v = apply_history_penalties(v, k, history_mask, presence_penalty, repeat_penalty, dry_ids, dry_vals, dry_count);
        if (!isfinite(v)) continue;
        uint32_t ord = float_to_ordered_u32(v);
        if (shift < 24 && (ord & mask_hi) != prefix) continue;
        atomicAdd(&shist[(ord >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    uint32_t c = shist[tid];
    if (c > 0) atomicAdd(&hist[tid], c);
}

__device__ __forceinline__ uint32_t warp_inclusive_count(uint32_t value) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t previous = __shfl_up_sync(0xffffffffu, value, d);
        if (lane >= d) value += previous;
    }
    return value;
}

__global__ void topk_radix_select_kernel(
    int shift, int top_k, uint32_t* __restrict__ scratch
) {
    // One lane per bin in descending order. Snapshot the prefix and
    // residual rank before the owner of the selected bin updates them.
    __shared__ uint32_t sums[8];
    const int tid = threadIdx.x;
    const int bin = 255 - tid;
    const uint32_t count = scratch[bin];
    uint32_t* st = scratch + 256;
    const uint32_t prefix = shift == 24 ? 0u : st[0];
    const uint32_t rank = shift == 24 ? static_cast<uint32_t>(top_k) : st[1];
    const uint32_t inclusive = warp_inclusive_count(count);
    if ((tid & 31) == 31) sums[tid >> 5] = inclusive;
    scratch[bin] = 0;
    __syncthreads();
    uint32_t above = inclusive - count;
    uint32_t total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < (tid >> 5)) above += sums[w];
        total += sums[w];
    }
    if (tid == 0 && shift == 24) st[2] = total;
    const uint32_t target = min(rank, total);
    if (above < target && target <= above + count) {
        st[0] = prefix | (static_cast<uint32_t>(bin) << shift);
        st[1] = target - above;
    }
}

// Pass A: collect strictly-greater (> thresh) elements and count equal (== thresh) elements per contiguous block slice.
// Reuses scratch[0..64) for eq_counts, [64..128) for eq_base, [128..192) for eq_take.
__global__ void topk_collect_gt_and_count_eq_kernel(
    const float* __restrict__ logits,
    int vocab,
    const uint64_t* __restrict__ allowed_mask,
    const uint64_t* __restrict__ history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* __restrict__ dry_ids,
    const float* __restrict__ dry_vals,
    int dry_count,
    uint32_t* __restrict__ scratch
) {
    uint32_t* st = scratch + 256;
    if (st[2] == 0u) return;
    const uint32_t thresh = st[0];
    int32_t* gt_ids = reinterpret_cast<int32_t*>(scratch + 264);
    float* gt_vals = reinterpret_cast<float*>(scratch + 520);
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int chunk = (vocab + 63) / 64;
    const int lo = b * chunk;
    const int hi = min(vocab, lo + chunk);

    uint32_t local_eq = 0u;
    for (int k = lo + tid; k < hi; k += blockDim.x) {
        if (!mask_bit_allowed(allowed_mask, k)) continue;
        float v = __ldg(&logits[k]);
        if (!isfinite(v)) continue;
        v = apply_history_penalties(v, k, history_mask, presence_penalty, repeat_penalty, dry_ids, dry_vals, dry_count);
        if (!isfinite(v)) continue;
        uint32_t ord = float_to_ordered_u32(v);
        if (ord > thresh) {
            uint32_t s = atomicAdd(&st[3], 1u);
            if (s < 256u) {
                gt_ids[s] = k;
                gt_vals[s] = v;
            }
        } else if (ord == thresh) {
            ++local_eq;
        }
    }
    __shared__ uint32_t s_eq[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_eq += __shfl_down_sync(0xFFFFFFFFu, local_eq, off);
    }
    if (lane == 0) s_eq[wid] = local_eq;
    __syncthreads();
    if (tid == 0) {
        uint32_t total = 0u;
        for (int w = 0; w < 8; ++w) total += s_eq[w];
        scratch[b] = total;
    }
}

// Pass B: deterministic prefix sum over block eq counts to pick ONLY the smallest `need_eq` vocab IDs.
__global__ void topk_eq_prefix_kernel(int top_k, uint32_t* __restrict__ scratch) {
    uint32_t* st = scratch + 256;
    const uint32_t eff_k = min(static_cast<uint32_t>(top_k), st[2]);
    const uint32_t need = eff_k - min(eff_k, st[3]);
    const int b = 2 * threadIdx.x;
    const uint32_t first = scratch[b];
    const uint32_t second = scratch[b + 1];
    const uint32_t end = warp_inclusive_count(first + second);
    const uint32_t base = end - first - second;
    scratch[64 + b] = base;
    scratch[65 + b] = base + first;
    scratch[128 + b] = min(need, base + first) - min(need, base);
    scratch[129 + b] = min(need, end) - min(need, base + first);
    if (threadIdx.x == 31) st[4] = min(end, need);
}

// Pass C: deterministic ascending-vocab-ID gather using warp ballot + SMEM prefix.
__global__ void topk_collect_eq_exact_kernel(
    const float* __restrict__ logits,
    int vocab,
    const uint64_t* __restrict__ allowed_mask,
    const uint64_t* __restrict__ history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* __restrict__ dry_ids,
    const float* __restrict__ dry_vals,
    int dry_count,
    uint32_t* __restrict__ scratch
) {
    uint32_t* st = scratch + 256;
    if (st[2] == 0u) return;
    const int b = blockIdx.x;
    const uint32_t take = scratch[128 + b];
    if (take == 0u) return;

    const uint32_t thresh = st[0];
    const uint32_t out_base = scratch[64 + b];
    int32_t* eq_ids = reinterpret_cast<int32_t*>(scratch + 776);
    const int chunk = (vocab + 63) / 64;
    const int lo = b * chunk;
    const int hi = min(vocab, lo + chunk);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ uint32_t s_wc[8];

    uint32_t written = 0u;
    for (int c = lo; c < hi && written < take; c += 256) {
        int k = c + tid;
        bool match = false;
        if (k < hi && mask_bit_allowed(allowed_mask, k)) {
            float v = __ldg(&logits[k]);
            if (isfinite(v)) {
                v = apply_history_penalties(v, k, history_mask, presence_penalty, repeat_penalty, dry_ids, dry_vals, dry_count);
                match = isfinite(v) && (float_to_ordered_u32(v) == thresh);
            }
        }
        uint32_t ballot = __ballot_sync(0xFFFFFFFFu, match);
        uint32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) s_wc[wid] = __popc(ballot);
        __syncthreads();
        uint32_t warp_base = 0u;
        uint32_t total_chunk = 0u;
        for (int w = 0; w < 8; ++w) {
            if (w < wid) warp_base += s_wc[w];
            total_chunk += s_wc[w];
        }
        if (match) {
            uint32_t pos = written + warp_base + lane_off;
            if (pos < take) {
                eq_ids[out_base + pos] = k;
            }
        }
        written += total_chunk;
        __syncthreads();
    }
}

__global__ void topk_sort_sample_kernel(
    int top_k,
    float temperature,
    float top_p,
    float rand_u,
    uint32_t* __restrict__ scratch,
    int32_t* __restrict__ out_id
) {
    uint32_t* st = scratch + 256;
    const int i = threadIdx.x;
    const int gt = min(top_k, static_cast<int>(st[3]));
    const int count = min(top_k, gt + static_cast<int>(st[4]));
    if (count == 0) {
        if (i == 0) out_id[0] = -1;
        return;
    }
    int32_t* ids = reinterpret_cast<int32_t*>(scratch + 264);
    float* values = reinterpret_cast<float*>(scratch + 520);
    const int32_t* tied = reinterpret_cast<const int32_t*>(scratch + 776);
    __shared__ uint32_t keys[256];
    __shared__ int32_t tokens[256];
    __shared__ float probs[256];
    __shared__ float sum;
    __shared__ float mass;
    __shared__ int keep;
    if (i < gt) {
        keys[i] = float_to_ordered_u32(values[i]);
        tokens[i] = ids[i];
    }
    __syncthreads();
    // Each strictly greater item has one unique (value DESC, ID ASC)
    // rank. The threshold ties already arrive in ascending ID order.
    if (i < gt) {
        const uint32_t key = keys[i];
        const int id = tokens[i];
        int rank = 0;
        for (int j = 0; j < gt; ++j)
            rank += keys[j] > key || (keys[j] == key && tokens[j] < id);
        ids[rank] = id;
        values[rank] = ordered_u32_to_float(key);
    } else if (i < count) {
        ids[i] = tied[i - gt];
        values[i] = ordered_u32_to_float(st[0]);
    }
    __syncthreads();
    if (i < count) probs[i] = expf((values[i] - values[0]) / temperature);
    __syncthreads();
    // Only the prefix sums are order dependent. Preserve the exact FP32
    // accumulation, division, cutoff and random draw of the reference.
    if (i == 0) {
        float total = 0.0f;
        for (int j = 0; j < count; ++j) total += probs[j];
        sum = total;
    }
    __syncthreads();
    if (i < count) probs[i] /= sum;
    __syncthreads();
    const bool truncate = top_p < 1.0f && count > 1;
    if (i == 0) {
        float total = 0.0f;
        int n = count;
        if (truncate) {
            n = 0;
            do {
                total += probs[n++];
            } while (n < count && total < top_p);
        }
        mass = total;
        keep = n;
        st[5] = n;
    }
    __syncthreads();
    if (i < keep) {
        if (truncate) probs[i] /= mass;
        values[i] = probs[i];
    }
    __syncthreads();
    if (i == 0) {
        float acc = 0.0f;
        int chosen = keep - 1;
        for (int j = 0; j < keep; ++j) {
            acc += probs[j];
            if (rand_u <= acc) {
                chosen = j;
                break;
            }
        }
        out_id[0] = ids[chosen];
    }
}

struct RestoreBatch {
    Qwen4RestoreRange ranges[96];
};
static_assert(sizeof(RestoreBatch) < 4096);

__global__ void restore_ranges_kernel(const __grid_constant__ RestoreBatch batch, const int32_t* result) {
    if (result && result[1] == 2) return;
    const Qwen4RestoreRange& r = batch.ranges[blockIdx.y];
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < r.count;
         i += gridDim.x * blockDim.x) {
        r.dst[i] = r.src[i];
    }
}

struct SparseSupport {
    int n;
    const int32_t* ids;
    float* probs;

    __device__ explicit SparseSupport(uint32_t* row)
        : n(row[261]), ids(reinterpret_cast<int32_t*>(row + 264)),
          probs(reinterpret_cast<float*>(row + 520)) {}

    __device__ float mass(int id) const {
        for (int i = 0; i < n; ++i) if (ids[i] == id) return probs[i];
        return 0.0f;
    }
};

// q, p and bonus each own one radix workspace. Only the small ordered
// supports participate in the decision. Preserve target order on rejection.
__global__ void mtp_decide_kernel(uint32_t* rows, int draft, float accept_u,
                                  float sample_u, int32_t* result) {
    const SparseSupport q(rows), p(rows + 2048), bonus(rows + 4096);
    const int target_pick = result[0], bonus_pick = result[1];
    result[0] = -1;
    result[1] = 0;
    if (!q.n || !p.n) return;
    const float qx = q.mass(draft), px = p.mass(draft);
    if (accept_u < (qx > 0.0f ? fminf(1.0f, px / qx) : 0.0f)) {
        if (!bonus.n) return;
        result[0] = bonus_pick;
        result[1] = 2;
        result[2] = 0;
        return;
    }
    result[1] = 1;
    result[2] = px == 0.0f ? 1 : 2;
    float sum = 0.0f;
    for (int i = 0; i < p.n; ++i) {
        const float diff = fmaxf(0.0f, p.probs[i] - q.mass(p.ids[i]));
        p.probs[i] = diff;
        sum += diff;
    }
    result[0] = target_pick;
    if (!(sum > 0.0f) || !isfinite(sum)) return;
    float acc = 0.0f;
    for (int i = 0; i < p.n; ++i) {
        if (p.probs[i] <= 0.0f) continue;
        result[0] = p.ids[i];
        acc += p.probs[i] / sum;
        if (sample_u <= acc) return;
    }
}

__global__ void dequant_q6k_to_f32_kernel(
    const uint8_t* __restrict__ w_q6k,
    float* __restrict__ out_f32,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int blk = idx / Q6_K_BLOCK_SIZE;
    int off = idx % Q6_K_BLOCK_SIZE;
    out_f32[idx] = dequant_q6_k_elem(w_q6k + static_cast<size_t>(blk) * Q6_K_BLOCK_BYTES, off);
}

}  // namespace

extern "C" {

int qwen4_embed_broadcast_hc_step_f32(
    const float* embed_table,
    const Qwen4StepParams* sp,
    const float* vision_override,
    float* out_hc,
    int m,
    int hc,
    int hidden,
    int vocab_size,
    cudaStream_t stream
) {
    int total = m * hidden;
    if (total <= 0) return 0;
    embed_broadcast_hc_step_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        embed_table, sp, vision_override, out_hc, m, hc, hidden, vocab_size
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_embed_lookup_f32(
    const float* embed_table,
    const Qwen4StepParams* sp,
    float* out_emb,
    int m,
    int hidden,
    int vocab_size,
    cudaStream_t stream
) {
    int total = m * hidden;
    if (total <= 0) return 0;
    embed_lookup_step_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        embed_table, sp, out_emb, m, hidden, vocab_size
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_ple_dequant_staged_q8_0_f32(
    const uint8_t* staged_q8,
    float* ple_emb_out,
    int t,
    int n_heads,
    int head_dim,
    cudaStream_t stream
) {
    int total = t * n_heads * head_dim;
    if (total <= 0) return 0;
    ple_dequant_staged_q8_0_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        staged_q8, ple_emb_out, total
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_fuse_steer_step_f16(
    const __half* table,
    const Qwen4StepParams* sp,
    float* out_deltas,
    int num_layers,
    int hidden,
    cudaStream_t stream
) {
    int total = num_layers * hidden;
    if (total <= 0) return 0;
    fuse_steer_step_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        table, sp, out_deltas, num_layers, hidden
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_hc_combine_steer_step_f32(
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* steer_delta,
    const Qwen4StepParams* sp,
    int m,
    int hc,
    int d,
    cudaStream_t stream
) {
    int total = m * hc * d;
    if (total <= 0) return 0;
    hc_combine_steer_step_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        res_hc, block_out, inject, steer_delta, sp, m, hc, d
    );
    return check_cuda(cudaGetLastError());
}

// Single-kernel fused FP16 router GEMV + masked bias softmax + register Top-K!
// Eliminates 40 sequential kernel launches per token (100% CUDA-Graph-safe self-resetting counter).
__global__ void router_f16_fused_top8_kernel(
    const float* __restrict__ hidden_states,
    const __half* __restrict__ gate_weight,
    const uint64_t* __restrict__ all_task_masks,
    const __half* __restrict__ all_router_bias,
    const Qwen4StepParams* __restrict__ sp,
    float* __restrict__ logits,
    int32_t* __restrict__ done_cnt,
    int layer_idx,
    int num_layers,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    int hidden,
    int num_experts,
    int top_k
) {
    __shared__ int s_last;
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps_per_blk = blockDim.x >> 5;

    // Read x directly through L1 cache (__ldg): 8 KiB sits 100% hot in every SM's 128 KiB L1,
    // eliminating the SMEM copy AND the first __syncthreads() barrier across all CTAs!
    const float* x = hidden_states + static_cast<size_t>(ti) * hidden;
    const int e = blockIdx.x * warps_per_blk + wid;
    if (e < num_experts) {
        const __half* wr = gate_weight + static_cast<size_t>(e) * hidden;
        float acc = 0.0f;
        if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const int n8 = hidden >> 3;
            for (int i = lane; i < n8; i += 32) {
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
        } else if ((hidden & 1) == 0 && (reinterpret_cast<uintptr_t>(wr) & 3u) == 0u && (reinterpret_cast<uintptr_t>(x) & 7u) == 0u) {
            const __half2* wr2 = reinterpret_cast<const __half2*>(wr);
            const float2* x2 = reinterpret_cast<const float2*>(x);
            const int n2 = hidden >> 1;
            for (int i = lane; i < n2; i += 32) {
                float2 wv = __half22float2(__ldg(&wr2[i]));
                float2 xv = __ldg(&x2[i]);
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, acc));
            }
        } else {
            for (int i = lane; i < hidden; i += 32) {
                acc = fmaf(__half2float(__ldg(&wr[i])), __ldg(&x[i]), acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            logits[static_cast<size_t>(ti) * num_experts + e] = acc;
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        int old = atomicAdd(&done_cnt[ti], 1);
        s_last = (old == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    if (tid == 0) done_cnt[ti] = 0;
    if (wid != 0) return;

    int task_idx = sp->task_mask_idx;
    if (task_idx < 0) task_idx = 0;
    const size_t row_off = static_cast<size_t>(task_idx) * num_layers + layer_idx;
    const uint64_t* mask_u64x4 = all_task_masks + row_off * 4;
    const __half* bias = all_router_bias ? (all_router_bias + row_off * num_experts) : nullptr;
    const float* all_temp = (sp->router_temp_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->router_temp_ptr))
        : nullptr;
    const float* all_scale = (sp->routed_scale_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->routed_scale_ptr))
        : nullptr;
    const float inv_tau = all_temp ? (1.0f / fmaxf(__ldg(&all_temp[row_off]), 1e-6f)) : 1.0f;
    const float beta_l = all_scale ? __ldg(&all_scale[row_off]) : 1.0f;
    const float* lr = logits + static_cast<size_t>(ti) * num_experts;
    int32_t* o_ids = out_expert_ids + static_cast<size_t>(ti) * top_k;
    float* o_w = out_weights + static_cast<size_t>(ti) * top_k;

    constexpr int MAX_PER_LANE = 8;
    float vals[MAX_PER_LANE];
    int eids[MAX_PER_LANE];
    float local_max = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        int ei = lane + i * 32;
        eids[i] = ei;
        if (ei < num_experts) {
            int word = ei >> 6;
            int bit = ei & 63;
            bool active = (word < 4) && (((mask_u64x4[word] >> bit) & 1ULL) != 0ULL);
            if (active) {
                float v = (__ldcg(&lr[ei]) + (bias ? __half2float(__ldg(&bias[ei])) : 0.0f)) * inv_tau;
                vals[i] = v;
                if (v > local_max) local_max = v;
            } else {
                vals[i] = -FLT_MAX;
            }
        } else {
            vals[i] = -FLT_MAX;
        }
    }
    float max_l = warp_reduce_max(local_max);
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        if (vals[i] > -FLT_MAX * 0.5f) {
            float ex = expf(vals[i] - max_l);
            vals[i] = ex;
            local_sum += ex;
        } else {
            vals[i] = -1.0f;
        }
    }
    float sum_e = warp_reduce_sum(local_sum);
    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        if (vals[i] >= 0.0f) vals[i] *= inv_s;
    }

    float picked_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int be = -1;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            float v = vals[i];
            if (v > bv || (v == bv && v >= 0.0f && (be < 0 || eids[i] < be))) {
                bv = v;
                be = eids[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            if (oi >= 0 && (be < 0 || ov > bv || (ov == bv && oi < be))) {
                bv = ov;
                be = oi;
            }
        }
        if (lane == 0) {
            o_ids[k] = (be >= 0) ? be : 0;
            o_w[k] = (be >= 0) ? bv : 0.0f;
            if (be >= 0) picked_sum += bv;
        }
        if (be >= 0 && (be & 31) == lane) {
            int slot = be >> 5;
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                if (i == slot) vals[i] = -1.0f;
            }
        }
    }
    if (lane == 0) {
        float inv_p = (picked_sum > 0.0f) ? (beta_l / picked_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) o_w[k] *= inv_p;
    }
}

// True M=2 dual-row fused FP16 router GEMV + masked bias softmax + register Top-K!
// Loads gate_weight ONCE from HBM; last CTA's warp 0 & warp 1 select row 0 & row 1 in parallel!
__global__ void router_f16_fused_top8_m2_kernel(
    const float* __restrict__ hidden_states,
    const __half* __restrict__ gate_weight,
    const uint64_t* __restrict__ all_task_masks,
    const __half* __restrict__ all_router_bias,
    const Qwen4StepParams* __restrict__ sp,
    float* __restrict__ logits,
    int32_t* __restrict__ done_cnt,
    int layer_idx,
    int num_layers,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    int hidden,
    int num_experts,
    int top_k
) {
    __shared__ int s_last;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warps_per_blk = blockDim.x >> 5;

    const float* x0 = hidden_states;
    const float* x1 = hidden_states + hidden;
    const int e = blockIdx.x * warps_per_blk + wid;
    if (e < num_experts) {
        const __half* wr = gate_weight + static_cast<size_t>(e) * hidden;
        float acc0 = 0.0f, acc1 = 0.0f;
        if ((hidden & 7) == 0 && (reinterpret_cast<uintptr_t>(wr) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(x0) & 15u) == 0u && (reinterpret_cast<uintptr_t>(x1) & 15u) == 0u) {
            const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
            const float4* x04 = reinterpret_cast<const float4*>(x0);
            const float4* x14 = reinterpret_cast<const float4*>(x1);
            const int n8 = hidden >> 3;
            for (int i = lane; i < n8; i += 32) {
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
            for (int i = lane; i < hidden; i += 32) {
                float wv = __half2float(__ldg(&wr[i]));
                acc0 = fmaf(wv, __ldg(&x0[i]), acc0);
                acc1 = fmaf(wv, __ldg(&x1[i]), acc1);
            }
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            logits[e] = acc0;
            logits[num_experts + e] = acc1;
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        int old = atomicAdd(&done_cnt[0], 1);
        s_last = (old == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    if (tid == 0) done_cnt[0] = 0;
    if (wid >= 2) return;

    const int ti = wid; // warp 0 -> row 0, warp 1 -> row 1 in parallel!
    int task_idx = sp->task_mask_idx;
    if (task_idx < 0) task_idx = 0;
    const size_t row_off = static_cast<size_t>(task_idx) * num_layers + layer_idx;
    const uint64_t* mask_u64x4 = all_task_masks + row_off * 4;
    const __half* bias = all_router_bias ? (all_router_bias + row_off * num_experts) : nullptr;
    const float* all_temp = (sp->router_temp_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->router_temp_ptr))
        : nullptr;
    const float* all_scale = (sp->routed_scale_ptr != 0ull)
        ? reinterpret_cast<const float*>(static_cast<uintptr_t>(sp->routed_scale_ptr))
        : nullptr;
    const float inv_tau = all_temp ? (1.0f / fmaxf(__ldg(&all_temp[row_off]), 1e-6f)) : 1.0f;
    const float beta_l = all_scale ? __ldg(&all_scale[row_off]) : 1.0f;
    const float* lr = logits + static_cast<size_t>(ti) * num_experts;
    int32_t* o_ids = out_expert_ids + static_cast<size_t>(ti) * top_k;
    float* o_w = out_weights + static_cast<size_t>(ti) * top_k;

    constexpr int MAX_PER_LANE = 8;
    float vals[MAX_PER_LANE];
    int eids[MAX_PER_LANE];
    float local_max = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        int ei = lane + i * 32;
        eids[i] = ei;
        if (ei < num_experts) {
            int word = ei >> 6;
            int bit = ei & 63;
            bool active = (word < 4) && (((mask_u64x4[word] >> bit) & 1ULL) != 0ULL);
            if (active) {
                float v = (__ldcg(&lr[ei]) + (bias ? __half2float(__ldg(&bias[ei])) : 0.0f)) * inv_tau;
                vals[i] = v;
                if (v > local_max) local_max = v;
            } else {
                vals[i] = -FLT_MAX;
            }
        } else {
            vals[i] = -FLT_MAX;
        }
    }
    float max_l = warp_reduce_max(local_max);
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        if (vals[i] > -FLT_MAX * 0.5f) {
            float ex = expf(vals[i] - max_l);
            vals[i] = ex;
            local_sum += ex;
        } else {
            vals[i] = -1.0f;
        }
    }
    float sum_e = warp_reduce_sum(local_sum);
    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; ++i) {
        if (vals[i] >= 0.0f) vals[i] *= inv_s;
    }

    float picked_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int be = -1;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; ++i) {
            float v = vals[i];
            if (v > bv || (v == bv && v >= 0.0f && (be < 0 || eids[i] < be))) {
                bv = v;
                be = eids[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            if (oi >= 0 && (be < 0 || ov > bv || (ov == bv && oi < be))) {
                bv = ov;
                be = oi;
            }
        }
        if (lane == 0) {
            o_ids[k] = (be >= 0) ? be : 0;
            o_w[k] = (be >= 0) ? bv : 0.0f;
            if (be >= 0) picked_sum += bv;
        }
        if (be >= 0 && (be & 31) == lane) {
            int slot = be >> 5;
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; ++i) {
                if (i == slot) vals[i] = -1.0f;
            }
        }
    }
    if (lane == 0) {
        float inv_p = (picked_sum > 0.0f) ? (beta_l / picked_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) o_w[k] *= inv_p;
    }
}

int qwen4_router_step_top8_ws(
    const float* hidden_states,
    const __half* gate_weight,
    const uint64_t* all_task_masks,
    const __half* all_router_bias,
    const Qwen4StepParams* sp,
    float* router_logits_ws,
    int32_t* done_cnt,
    int layer_idx,
    int num_layers,
    int32_t* out_expert_ids,
    float* out_weights,
    int m,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    if (done_cnt != nullptr && num_experts <= 256 && top_k <= 16) {
        const int warps = 8; // 32 CTAs x 256 thr for 256 experts (measured fastest: 3.73 us/call!)
        if (m == 2) {
            dim3 grid((num_experts + warps - 1) / warps, 1);
            router_f16_fused_top8_m2_kernel<<<grid, warps * 32, 0, stream>>>(
                hidden_states, gate_weight, all_task_masks, all_router_bias, sp,
                router_logits_ws, done_cnt, layer_idx, num_layers,
                out_expert_ids, out_weights, hidden, num_experts, top_k
            );
        } else {
            dim3 grid((num_experts + warps - 1) / warps, m);
            router_f16_fused_top8_kernel<<<grid, warps * 32, 0, stream>>>(
                hidden_states, gate_weight, all_task_masks, all_router_bias, sp,
                router_logits_ws, done_cnt, layer_idx, num_layers,
                out_expert_ids, out_weights, hidden, num_experts, top_k
            );
        }
        return check_cuda(cudaGetLastError());
    }
    int rc = qwen4_router_logits_f16(hidden_states, gate_weight, router_logits_ws, m, hidden, num_experts, stream);
    if (rc) return rc;
    int threads = (num_experts <= 256 && top_k <= 16) ? 32 : 128;
    router_step_select_from_logits_kernel<<<m, threads, 0, stream>>>(
        router_logits_ws, all_task_masks, all_router_bias, sp, layer_idx, num_layers,
        out_expert_ids, out_weights, num_experts, top_k
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_router_step_top8(
    const float* hidden_states,
    const float* gate_weight,
    const uint64_t* all_task_masks,
    const Qwen4StepParams* sp,
    int layer_idx,
    int num_layers,
    int32_t* out_expert_ids,
    float* out_weights,
    int m,
    int hidden,
    int num_experts,
    int top_k,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    router_step_top8_kernel<<<m, 128, static_cast<size_t>(num_experts) * sizeof(float), stream>>>(
        hidden_states, gate_weight, all_task_masks, sp, layer_idx, num_layers,
        out_expert_ids, out_weights, hidden, num_experts, top_k
    );
    return check_cuda(cudaGetLastError());
}

// A*x is independent of the output channel. Compute it once per active
// rank and token, preserving the original lane traversal and warp sum.
__global__ void projection_adapter_down(
    Qwen4Projection w, const float* x, const Qwen4StepParams* sp, int cols
) {
    const int s = blockIdx.z;
    const auto slot = w.slots[s];
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= slot.rank || slot.scale * sp->lora_scale[s] == 0.0f) return;
    const int lane = threadIdx.x & 31;
    const auto* a = slot.a + size_t(r) * cols;
    const auto* row = x + size_t(blockIdx.y) * cols;
    float z = 0.0f;
    for (int i = lane; i < cols; i += 32) z += row[i] * __half2float(a[i]);
    z = warp_reduce_sum(z);
    if (lane == 0) w.scratch[(blockIdx.y * 4 + s) * 64 + r] = z;
}

// The transposed FP16 rows are coalesced for arbitrary ranks, including
// the rank-37 persona. Each lane accumulates the original slot and rank
// sequence in FP32. No atomics or parallel reductions across adapters.
__global__ void projection_adapter_up(
    Qwen4Projection w, float* y, const Qwen4StepParams* sp, int rows
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const size_t offset = size_t(blockIdx.y) * rows + i;
    float value = y[offset];
    for (int s = 0; s < w.count; ++s) {
        const auto slot = w.slots[s];
        const float scale = slot.scale * sp->lora_scale[s];
        if (!slot.rank || scale == 0.0f) continue;
        const float* mid = w.scratch + (blockIdx.y * 4 + s) * 64;
        value += adapter_dot(slot, mid, rows, i) * scale;
    }
    y[offset] = value;
}

static int project_adapters(Qwen4Projection w, const float* x, float* y,
                            const Qwen4StepParams* sp, int m, int cols, int rows, cudaStream_t stream) {
    if (!w.count || m <= 0) return 0;
    if (!w.scratch || w.scratch_bytes < size_t(m) * 4 * 64 * sizeof(float) ||
        w.count < 0 || w.count > 4) return cudaErrorInvalidValue;
    int rank = 0;
    for (int s = 0; s < w.count; ++s) rank = max(rank, w.slots[s].rank);
    if (rank <= 0 || rank > 64) return cudaErrorInvalidValue;
    const int warps = m <= 3 ? 1 : 4;
    projection_adapter_down<<<dim3((rank + warps - 1) / warps, m, w.count), warps * 32, 0, stream>>>(
        w, x, sp, cols);
    projection_adapter_up<<<dim3((rows + 127) / 128, m), 128, 0, stream>>>(w, y, sp, rows);
    return check_cuda(cudaGetLastError());
}

int qwen4_project_group(const Qwen4Projection* matrices, float* const* outputs, const int* widths,
                        int count, const Qwen4StepParams* sp, const float* x, int m, int cols,
                        cudaStream_t stream) {
    if (count < 1 || count > 4 || !matrices || !outputs || !widths) return cudaErrorInvalidValue;
    ProjectionGroup group = {};
    group.count = count;
    bool grouped = group_shape(m, cols);
    bool adapters = false;
    for (int i = 0; i < count; ++i) {
        group.matrices[i] = matrices[i];
        group.outputs[i] = outputs[i];
        group.widths[i] = widths[i];
        grouped &= group_matrix(matrices[i], cols, widths[i]);
        adapters |= matrices[i].count != 0;
    }
    if (grouped && adapters) return decode_group(group, sp, x, m, cols, stream);
    for (int i = 0; i < count; ++i) {
        int rc = qwen4_project(matrices[i], x, outputs[i], sp, m, cols, widths[i], stream);
        if (rc) return rc;
    }
    return 0;
}

size_t qwen4_projection_panel_bytes() { return sizeof(Q6Panel); }

int qwen4_pack_projection(const uint8_t* raw, uint8_t* dst, size_t blocks, cudaStream_t stream) {
    if (!raw || !dst || !blocks || blocks > size_t(INT_MAX) || uintptr_t(dst) % alignof(Q6Panel))
        return cudaErrorInvalidValue;
    pack_q6_panels<<<(blocks + 31) / 32, 256, 0, stream>>>(raw, reinterpret_cast<Q6Panel*>(dst), blocks);
    return check_cuda(cudaGetLastError());
}

int qwen4_project(Qwen4Projection w,const float* x,float* y,const Qwen4StepParams* sp,
                  int m,int cols,int rows,cudaStream_t stream) {
    int rc = 0;
    if (w.count && cols >= 2048 && rows >= 128 && group_shape(m, cols) && group_matrix(w, cols, rows)) {
        return decode_group({{w}, {y}, {rows}, 1}, sp, x, m, cols, stream);
    }
    if (w.q6 && m >= 4 && rows >= 128 && (cols & 255) == 0 && !(cols >= 4096 && rows <= 512)) {
        const int blocks = cols >> 5;
        if (!w.scratch || w.scratch_bytes < size_t(m) * blocks * sizeof(BlockQ8_1))
            return cudaErrorInvalidValue;
        rc = qwen4_quantize_q8_1(x, w.scratch, blocks, m, stream);
        if (rc) return rc;
        const auto* q8 = reinterpret_cast<const BlockQ8_1*>(w.scratch);
        if (w.panels) {
            q6_project_tiles<true><<<dim3((rows + 23) / 24, (m + 7) / 8), 64, 0, stream>>>(
                w.panels, q8, y, m, rows, cols);
        } else {
            q6_project_tiles<false><<<dim3((rows + 47) / 48, (m + 7) / 8), 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.weights), q8, y, m, rows, cols);
        }
        rc = check_cuda(cudaGetLastError());
    } else if (w.q6) {
        rc = qwen4_q6k_gemv_gemm(static_cast<const uint8_t*>(w.weights), x, y, m, rows, cols, stream);
    } else {
        rc = qwen4_linear_f32(x, static_cast<const float*>(w.weights), y, m, cols, rows, stream);
    }
    return rc ? rc : project_adapters(w, x, y, sp, m, cols, rows, stream);
}

int qwen4_qsa_step_kv_f16(
    const float* x,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const float* idx_qk_proj,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows, // per-token [layer, K/V, kv_heads, head_dim]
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
    if (m <= 0) return 0;
    if (idx_dim <= 0 || idx_dim > 256 || head_dim>256 || rotary_dim>idx_dim || rotary_dim>head_dim || compress_ratio<=0 ||
        budget<compress_ratio || n_kv_heads<=0 || n_heads%n_kv_heads || !workspace) return cudaErrorInvalidValue;
    int qd=n_heads*head_dim, kd=n_kv_heads*head_dim, id=(idx_heads+1)*idx_dim;
    int keep=budget/compress_ratio;
    float *q=workspace, *k=q+2*qd, *v=k+kd, *iq=v+kd, *ctx=iq+id, *scores=ctx+qd;
    int* ids=reinterpret_cast<int*>(scores+max_seq/compress_ratio);
    for (int i=0;i<m;++i) {
        const float* row=x+size_t(i)*hidden;
        int rc=qwen4_project(w_q,row,q,sp,1,hidden,2*qd,stream);
        if (!rc) rc=qwen4_project(w_k,row,k,sp,1,hidden,kd,stream);
        if (!rc) rc=qwen4_project(w_v,row,v,sp,1,hidden,kd,stream);
        if (rc) return rc;
        linear_f32_warp_kernel<<<dim3((id+3)/4,1),128,static_cast<size_t>(hidden)*sizeof(float),stream>>>(row,idx_qk_proj,iq,1,hidden,id);
        prepare_heads<<<n_heads+n_kv_heads+idx_heads+1,128,0,stream>>>(q,k,v,iq,q_norm,k_norm,
            idx_q_norm,idx_k_norm,kv_rows,layer,raw_idx_k_tail,pooled_k_cache,sp,i,
            n_heads,n_kv_heads,head_dim,idx_heads,idx_dim,compress_ratio,rotary_dim,theta,sec_h,sec_w,eps);
        index_scores<<<256,256,0,stream>>>(iq,pooled_k_cache,scores,sp,i,idx_heads,idx_dim,compress_ratio,keep,
            nullptr, 0.0f, 1.0f);
        select_blocks<<<1,256,0,stream>>>(scores,ids,sp,i,compress_ratio,keep,0);
        sparse_context<<<n_heads,32,0,stream>>>(q,kv_rows,layer,ids,ctx,sp,i,n_heads,
            n_kv_heads,head_dim,compress_ratio,keep, 0, 0, 0.0f, nullptr, nullptr, 0, 0.0f);
        rc=qwen4_project(w_o,ctx,y_out+size_t(i)*hidden,sp,1,qd,hidden,stream);
        if (rc) return rc;
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_linear_f16(
    const float* x,
    const __half* w_f16,
    float* y,
    int m,
    int in_dim,
    int out_dim,
    cudaStream_t stream
) {
    if (m <= 0 || out_dim <= 0) return 0;
    int warps = (out_dim <= 64) ? 1 : 4;
    dim3 grid((out_dim + warps - 1) / warps, m);
    linear_f16_warp_kernel<<<grid, warps * 32, static_cast<size_t>(in_dim) * sizeof(float), stream>>>(
        x, w_f16, y, in_dim, out_dim
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_qsa_step_kv_f16_fast_arch7(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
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
    float* split_ws,
    void* ctx_q8,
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
    if (idx_dim <= 0 || idx_dim > 256 || head_dim>256 || rotary_dim>idx_dim || rotary_dim>head_dim || compress_ratio<=0 ||
        budget<compress_ratio || n_kv_heads<=0 || n_heads%n_kv_heads || !workspace) return cudaErrorInvalidValue;
    int qd=n_heads*head_dim, kd=n_kv_heads*head_dim, id=(idx_heads+1)*idx_dim;
    int keep=budget/compress_ratio;
    float *q=workspace, *k=q+2*qd, *v=k+kd, *iq=v+kd, *ctx=iq+id, *scores=ctx+qd;
    int* ids=reinterpret_cast<int*>(scores+max_seq/compress_ratio);
    const bool can_fuse_qkv = (x_q8 != nullptr) && ((hidden & 255) == 0);
    const size_t smem_x_q8 = static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);

    const float* gdn_drift = arch7 ? arch7->gdn_block_drift : nullptr;
    const float deltas_wcap = arch7 ? arch7->deltas_weight_cap : 0.0f;
    const float deltas_invs = arch7 ? arch7->deltas_inv_scale : 1.0f;
    const int pin_override = arch7 ? arch7->pin_prefix_blocks : 0;
    const int pasta_end_override = arch7 ? arch7->pasta_token_end : 0;
    const float pasta_alpha_override = arch7 ? arch7->pasta_alpha : 0.0f;
    const int mem_slots = (arch7 && arch7->mem_num_slots > 0 && arch7->mem_v_slots) ? arch7->mem_num_slots : 0;
    const float mem_log_scale = (mem_slots > 0 && arch7->mem_attn_scale > 0.0f) ? logf(arch7->mem_attn_scale) : 0.0f;

    for (int i=0;i<m;++i) {
        const float* row=x+size_t(i)*hidden;
        if (can_fuse_qkv && (w_q.count || w_k.count || w_v.count)
            && group_shape(1, hidden) && group_matrix(w_q, hidden, 2 * qd)
            && group_matrix(w_k, hidden, kd) && group_matrix(w_v, hidden, kd))
        {
            int rc = decode_group({{w_q, w_k, w_v}, {q, k, v}, {2 * qd, kd, kd}, 3},
                                  sp, row, 1, hidden, stream);
            if (rc) return rc;
        } else if (can_fuse_qkv) {
            const BlockQ8_1* rq8 = static_cast<const BlockQ8_1*>(x_q8) + size_t(i) * (hidden >> 5);
            qwen4_quantize_q8_1(row, const_cast<BlockQ8_1*>(rq8), hidden >> 5, 1, stream);
            int total_rows = 2*qd + 2*kd;
            qsa_qkv_proj_q8_kernel<<<dim3((total_rows + 31) / 32, 1), 256, smem_x_q8, stream>>>(
                row, rq8, w_q.weights, w_q.q6, w_k.weights, w_k.q6, w_v.weights, w_v.q6,
                q, k, v, hidden, 2*qd, kd, kd
            );
            int rc = project_adapters(w_q, row, q, sp, 1, hidden, 2 * qd, stream);
            if (!rc) rc = project_adapters(w_k, row, k, sp, 1, hidden, kd, stream);
            if (!rc) rc = project_adapters(w_v, row, v, sp, 1, hidden, kd, stream);
            if (rc) return rc;
        } else {
            int rc=qwen4_project(w_q,row,q,sp,1,hidden,2*qd,stream);
            if (!rc) rc=qwen4_project(w_k,row,k,sp,1,hidden,kd,stream);
            if (!rc) rc=qwen4_project(w_v,row,v,sp,1,hidden,kd,stream);
            if (rc) return rc;
        }
        qwen4_linear_f16(row, idx_qk_proj_f16, iq, 1, hidden, id, stream);
        prepare_heads<<<n_heads+n_kv_heads+idx_heads+1,128,0,stream>>>(q,k,v,iq,q_norm,k_norm,
            idx_q_norm,idx_k_norm,kv_rows,layer,raw_idx_k_tail,pooled_k_cache,sp,i,
            n_heads,n_kv_heads,head_dim,idx_heads,idx_dim,compress_ratio,rotary_dim,theta,sec_h,sec_w,eps);

        if (arch7 && arch7->seka_prefix_tokens > 0 && (arch7->seka_rank_pos > 0 || arch7->seka_rank_neg > 0)) {
            Qwen4SekaEditParams sep{};
            sep.layer = layer;
            sep.seq_pos_base = 0;
            sep.m_tokens = 1;
            sep.prefix_tokens = arch7->seka_prefix_tokens;
            sep.n_kv_heads = n_kv_heads;
            sep.head_dim = head_dim;
            sep.rank_pos = arch7->seka_rank_pos;
            sep.rank_neg = arch7->seka_rank_neg;
            int src = qwen4_seka_edit_kv_rows_step_f16(
                kv_rows, arch7->seka_u_pos, arch7->seka_u_neg,
                arch7->seka_gain_pos, arch7->seka_gain_neg, sp, i, sep, stream
            );
            if (src) return src;
        }

        const float* mem_k_use = nullptr;
        const float* mem_v_use = nullptr;
        if (mem_slots > 0) {
            mem_v_use = arch7->mem_v_slots;
            if (arch7->mem_near_query != 0 && arch7->mem_k_pre_rope != nullptr && arch7->mem_k_rot_scratch != nullptr) {
                Qwen4MemInceptionRopeParams rp{};
                rp.n_kv_heads = n_kv_heads;
                rp.num_slots = mem_slots;
                rp.head_dim = head_dim;
                rp.rotary_dim = rotary_dim;
                rp.sec_h = sec_h;
                rp.sec_w = sec_w;
                rp.near_query = 1;
                rp.fixed_anchor = 0;
                rp.step_ti = i;
                rp.theta = theta;
                int rrc = qwen4_mem_inception_rotate_k_f32(arch7->mem_k_pre_rope, arch7->mem_k_rot_scratch, sp, rp, stream);
                if (rrc) return rrc;
                mem_k_use = arch7->mem_k_rot_scratch;
            } else {
                mem_k_use = arch7->mem_k_virt_rot;
            }
        }

        index_scores<<<64,256,0,stream>>>(iq,pooled_k_cache,scores,sp,i,idx_heads,idx_dim,compress_ratio,keep,
            gdn_drift, deltas_wcap, deltas_invs);
        select_blocks<<<1,256,0,stream>>>(scores,ids,sp,i,compress_ratio,keep,pin_override);
        if (split_ws != nullptr) {
            sparse_context_split_kv_kernel<<<dim3(n_heads, QSA_KV_SPLITS), 32, 0, stream>>>(
                q, kv_rows, layer, ids, split_ws, sp, -1, i, n_heads, n_kv_heads, head_dim, compress_ratio, keep,
                pin_override, pasta_end_override, pasta_alpha_override,
                mem_k_use, mem_v_use, mem_slots, mem_log_scale
            );
            sparse_context_reduce_kernel<<<n_heads, head_dim, 0, stream>>>(q, split_ws, ctx, head_dim);
        } else {
            sparse_context<<<n_heads,32,0,stream>>>(q,kv_rows,layer,ids,ctx,sp,i,n_heads,
                n_kv_heads,head_dim,compress_ratio,keep,
                pin_override, pasta_end_override, pasta_alpha_override,
                mem_k_use, mem_v_use, mem_slots, mem_log_scale);
        }
        int rc;
        if (ctx_q8 != nullptr && w_o.q6 && !w_o.count && (qd & 255) == 0) {
            qwen4_quantize_q8_1(ctx, ctx_q8, qd >> 5, 1, stream);
            rc = qwen4_q6k_gemv_from_q8(static_cast<const uint8_t*>(w_o.weights), ctx_q8,
                                        y_out+size_t(i)*hidden, 1, hidden, qd, 1.0f, 0, 0, stream);
        } else {
            rc = qwen4_project(w_o,ctx,y_out+size_t(i)*hidden,sp,1,qd,hidden,stream);
        }
        if (rc) return rc;
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_qsa_step_kv_f16_fast(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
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
    float* split_ws,
    void* ctx_q8,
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
    return qwen4_qsa_step_kv_f16_fast_arch7(
        x, x_q8, sp, w_q, w_k, w_v, w_o, q_norm, k_norm, idx_qk_proj_f16, idx_q_norm, idx_k_norm,
        kv_rows, layer, raw_idx_k_tail, pooled_k_cache, y_out, workspace, split_ws, ctx_q8,
        m, max_seq, hidden, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim, compress_ratio,
        budget, rotary_dim, theta, sec_h, sec_w, eps, nullptr, stream
    );
}

int qwen4_qsa_step_kv_f16_fast_m2_snap_arch7(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    float* snap_raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    float* split_ws,
    void* ctx_q8,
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
    if (idx_dim <= 0 || idx_dim > 256 || head_dim > 256 || rotary_dim > idx_dim || rotary_dim > head_dim ||
        compress_ratio <= 0 || budget < compress_ratio || n_kv_heads <= 0 || (n_heads % n_kv_heads) || !workspace) {
        return cudaErrorInvalidValue;
    }
    int qd = n_heads * head_dim, kd = n_kv_heads * head_dim, id = (idx_heads + 1) * idx_dim;
    int keep = budget / compress_ratio;
    float* q_all = workspace;
    float* k_all = q_all + 2 * 2 * qd;
    float* v_all = k_all + 2 * kd;
    float* iq_all = v_all + 2 * kd;
    float* ctx_all = iq_all + 2 * id;
    float* scores = ctx_all + 2 * qd;
    int* ids = reinterpret_cast<int*>(scores + max_seq / compress_ratio);

    const float* gdn_drift = arch7 ? arch7->gdn_block_drift : nullptr;
    const float deltas_wcap = arch7 ? arch7->deltas_weight_cap : 0.0f;
    const float deltas_invs = arch7 ? arch7->deltas_inv_scale : 1.0f;
    const int pin_override = arch7 ? arch7->pin_prefix_blocks : 0;
    const int pasta_end_override = arch7 ? arch7->pasta_token_end : 0;
    const float pasta_alpha_override = arch7 ? arch7->pasta_alpha : 0.0f;
    const int mem_slots = (arch7 && arch7->mem_num_slots > 0 && arch7->mem_v_slots) ? arch7->mem_num_slots : 0;
    const float mem_log_scale = (mem_slots > 0 && arch7->mem_attn_scale > 0.0f) ? logf(arch7->mem_attn_scale) : 0.0f;

    const bool can_fuse_qkv = (x_q8 != nullptr) && ((hidden & 255) == 0);
    const size_t smem_x_q8 = static_cast<size_t>(2 * (hidden >> 5)) * sizeof(BlockQ8_1);
    if (can_fuse_qkv && (w_q.count || w_k.count || w_v.count)
        && group_shape(2, hidden) && group_matrix(w_q, hidden, 2 * qd)
        && group_matrix(w_k, hidden, kd) && group_matrix(w_v, hidden, kd))
    {
        int rc = decode_group({{w_q, w_k, w_v}, {q_all, k_all, v_all}, {2 * qd, kd, kd}, 3},
                              sp, x, 2, hidden, stream);
        if (rc) return rc;
    } else if (can_fuse_qkv && smem_x_q8 <= 40 * 1024) {
        qwen4_quantize_q8_1(x, const_cast<void*>(x_q8), hidden >> 5, 2, stream);
        int total_rows = 2 * qd + 2 * kd;
        qsa_qkv_proj_q8_m2_kernel<<<dim3((total_rows + 31) / 32, 1), 256, smem_x_q8, stream>>>(
            x, static_cast<const BlockQ8_1*>(x_q8),
            w_q.weights, w_q.q6, w_k.weights, w_k.q6, w_v.weights, w_v.q6,
            q_all, k_all, v_all, hidden, 2 * qd, kd, kd
        );
        int rc = project_adapters(w_q, x, q_all, sp, 2, hidden, 2 * qd, stream);
        if (!rc) rc = project_adapters(w_k, x, k_all, sp, 2, hidden, kd, stream);
        if (!rc) rc = project_adapters(w_v, x, v_all, sp, 2, hidden, kd, stream);
        if (rc) return rc;
    } else {
        int rc = qwen4_project(w_q, x, q_all, sp, 2, hidden, 2 * qd, stream);
        if (!rc) rc = qwen4_project(w_k, x, k_all, sp, 2, hidden, kd, stream);
        if (!rc) rc = qwen4_project(w_v, x, v_all, sp, 2, hidden, kd, stream);
        if (rc) return rc;
    }

    int warps_idx = (id <= 64) ? 1 : 4;
    linear_f16_warp_m2_kernel<<<dim3((id + warps_idx - 1) / warps_idx, 1), warps_idx * 32, static_cast<size_t>(2 * hidden) * sizeof(float), stream>>>(
        x, idx_qk_proj_f16, iq_all, hidden, id
    );

    for (int i = 0; i < 2; ++i) {
        float* q = q_all + static_cast<size_t>(i) * 2 * qd;
        float* k = k_all + static_cast<size_t>(i) * kd;
        float* v = v_all + static_cast<size_t>(i) * kd;
        float* iq = iq_all + static_cast<size_t>(i) * id;
        float* ctx = ctx_all + static_cast<size_t>(i) * qd;
        prepare_heads<<<n_heads + n_kv_heads + idx_heads + 1, 128, 0, stream>>>(
            q, k, v, iq, q_norm, k_norm, idx_q_norm, idx_k_norm, kv_rows, layer,
            raw_idx_k_tail, pooled_k_cache, sp, i,
            n_heads, n_kv_heads, head_dim, idx_heads, idx_dim, compress_ratio, rotary_dim, theta, sec_h, sec_w, eps
        );
        if (i == 0 && snap_raw_idx_k_tail != nullptr) {
            size_t tail_bytes = (static_cast<size_t>(compress_ratio) * idx_dim + 3) * sizeof(float);
            cudaError_t err = cudaMemcpyAsync(snap_raw_idx_k_tail, raw_idx_k_tail, tail_bytes, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) return check_cuda(err);
        }
        const float* mem_k_use = nullptr;
        const float* mem_v_use = nullptr;
        if (mem_slots > 0) {
            mem_v_use = arch7->mem_v_slots;
            if (arch7->mem_near_query != 0 && arch7->mem_k_pre_rope != nullptr && arch7->mem_k_rot_scratch != nullptr) {
                Qwen4MemInceptionRopeParams rp{};
                rp.n_kv_heads = n_kv_heads;
                rp.num_slots = mem_slots;
                rp.head_dim = head_dim;
                rp.rotary_dim = rotary_dim;
                rp.sec_h = sec_h;
                rp.sec_w = sec_w;
                rp.near_query = 1;
                rp.fixed_anchor = 0;
                rp.step_ti = i;
                rp.theta = theta;
                int rrc = qwen4_mem_inception_rotate_k_f32(arch7->mem_k_pre_rope, arch7->mem_k_rot_scratch, sp, rp, stream);
                if (rrc) return rrc;
                mem_k_use = arch7->mem_k_rot_scratch;
            } else {
                mem_k_use = arch7->mem_k_virt_rot;
            }
        }
        index_scores<<<64, 256, 0, stream>>>(iq, pooled_k_cache, scores, sp, i, idx_heads, idx_dim, compress_ratio, keep,
            gdn_drift, deltas_wcap, deltas_invs);
        select_blocks<<<1, 256, 0, stream>>>(scores, ids, sp, i, compress_ratio, keep, pin_override);
        if (split_ws != nullptr) {
            sparse_context_split_kv_kernel<<<dim3(n_heads, QSA_KV_SPLITS), 32, 0, stream>>>(
                q, kv_rows, layer, ids, split_ws, sp, -1, i, n_heads, n_kv_heads, head_dim, compress_ratio, keep,
                pin_override, pasta_end_override, pasta_alpha_override,
                mem_k_use, mem_v_use, mem_slots, mem_log_scale
            );
            sparse_context_reduce_kernel<<<n_heads, head_dim, 0, stream>>>(q, split_ws, ctx, head_dim);
        } else {
            sparse_context<<<n_heads, 32, 0, stream>>>(
                q, kv_rows, layer, ids, ctx, sp, i, n_heads, n_kv_heads, head_dim, compress_ratio, keep,
                pin_override, pasta_end_override, pasta_alpha_override,
                mem_k_use, mem_v_use, mem_slots, mem_log_scale
            );
        }
    }

    int rc;
    if (ctx_q8 != nullptr && w_o.q6 && !w_o.count && (qd & 255) == 0 && static_cast<size_t>(2 * (qd >> 5)) * sizeof(BlockQ8_1) <= 40 * 1024) {
        qwen4_quantize_q8_1(ctx_all, ctx_q8, qd >> 5, 2, stream);
        rc = qwen4_q6k_gemv_from_q8(static_cast<const uint8_t*>(w_o.weights), ctx_q8, y_out, 2, hidden, qd, 1.0f, 0, 0, stream);
    } else {
        rc = qwen4_project(w_o, ctx_all, y_out, sp, 2, qd, hidden, stream);
    }
    return rc ? rc : check_cuda(cudaGetLastError());
}

int qwen4_qsa_step_kv_f16_fast_m2_snap(
    const float* x,
    const void* x_q8,
    const Qwen4StepParams* sp,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const __half* idx_qk_proj_f16,
    const float* idx_q_norm,
    const float* idx_k_norm,
    __half* const* kv_rows,
    int layer,
    float* raw_idx_k_tail,
    float* snap_raw_idx_k_tail,
    __half* pooled_k_cache,
    float* y_out,
    float* workspace,
    float* split_ws,
    void* ctx_q8,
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
    return qwen4_qsa_step_kv_f16_fast_m2_snap_arch7(
        x, x_q8, sp, w_q, w_k, w_v, w_o, q_norm, k_norm, idx_qk_proj_f16, idx_q_norm, idx_k_norm,
        kv_rows, layer, raw_idx_k_tail, snap_raw_idx_k_tail, pooled_k_cache, y_out, workspace,
        split_ws, ctx_q8, max_seq, hidden, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim,
        compress_ratio, budget, rotary_dim, theta, sec_h, sec_w, eps, nullptr, stream
    );
}

int qwen4_qsa_prefill_kv_f16_fast_arch7(
    const float* x,
    const Qwen4StepParams* sp,
    int seq_pos_base,
    int rope_pos_base,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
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
    if (idx_dim <= 0 || idx_dim > 256 || head_dim>256 || rotary_dim>idx_dim || rotary_dim>head_dim || compress_ratio<=0 ||
        budget<compress_ratio || n_kv_heads<=0 || n_heads%n_kv_heads || !workspace) return cudaErrorInvalidValue;
    int qd=n_heads*head_dim, kd=n_kv_heads*head_dim, id=(idx_heads+1)*idx_dim;
    int keep=budget/compress_ratio;
    float *q_all=workspace;
    float *k_all=q_all+size_t(m)*2*qd;
    float *v_all=k_all+size_t(m)*kd;
    float *iq_all=v_all+size_t(m)*kd;
    float *ctx_all=iq_all+size_t(m)*id;
    float *scores=ctx_all+size_t(m)*qd;
    if (seq_pos_base < 0 || m > max_seq - seq_pos_base || m > 65535) return cudaErrorInvalidValue;

    int rc=qwen4_project(w_q,x,q_all,sp,m,hidden,2*qd,stream);
    if (!rc) rc=qwen4_project(w_k,x,k_all,sp,m,hidden,kd,stream);
    if (!rc) rc=qwen4_project(w_v,x,v_all,sp,m,hidden,kd,stream);
    if (!rc) rc=qwen4_linear_f16(x,idx_qk_proj_f16,iq_all,m,hidden,id,stream);
    if (rc) return rc;

    const int blocks = (seq_pos_base + m) / compress_ratio;
    if (blocks > keep) {
        float* raw_keys = scores;
        float* batched_scores = raw_keys + static_cast<size_t>(m) * idx_dim;
        int* batched_ids = reinterpret_cast<int*>(batched_scores + static_cast<size_t>(m) * blocks);
        rc = qwen4_batch_sparse_qsa_arch7(
            q_all, k_all, v_all, iq_all, ctx_all, q_norm, k_norm, idx_q_norm, idx_k_norm,
            kv_rows, layer, raw_idx_k_tail, pooled_k_cache, raw_keys, batched_scores, batched_ids,
            m, seq_pos_base, rope_pos_base, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim,
            compress_ratio, keep, rotary_dim, theta, sec_h, sec_w, eps, arch7, stream
        );
        if (rc) return rc;
    } else {
        prepare_heads_pos<<<dim3(n_heads+n_kv_heads+idx_heads+1,m),128,0,stream>>>(
            q_all,k_all,v_all,iq_all,q_norm,k_norm,idx_q_norm,idx_k_norm,kv_rows,layer,
            raw_idx_k_tail,pooled_k_cache,seq_pos_base,rope_pos_base,n_heads,n_kv_heads,head_dim,
            idx_heads,idx_dim,compress_ratio,rotary_dim,theta,sec_h,sec_w,eps,m);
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
        const int pasta_end = arch7 ? arch7->pasta_token_end : 0;
        const float pasta_alpha = arch7 ? arch7->pasta_alpha : 0.0f;
        const int mem_slots = (arch7 && arch7->mem_num_slots > 0 && arch7->mem_k_virt_rot && arch7->mem_v_slots)
            ? arch7->mem_num_slots : 0;
        const float* mem_k = mem_slots > 0 ? arch7->mem_k_virt_rot : nullptr;
        const float* mem_v = mem_slots > 0 ? arch7->mem_v_slots : nullptr;
        const float mem_log_scale = (mem_slots > 0 && arch7->mem_attn_scale > 0.0f) ? logf(arch7->mem_attn_scale) : 0.0f;
        dense_prefill_context<<<dim3(n_heads,m),32*QSA_KV_SPLITS,0,stream>>>(
            q_all,kv_rows,layer,ctx_all,seq_pos_base,n_heads,n_kv_heads,head_dim,
            pasta_end, pasta_alpha,
            mem_k, mem_v, mem_slots, mem_log_scale);
    }
    rc=qwen4_project(w_o,ctx_all,y_out,sp,m,qd,hidden,stream);
    return rc ? rc : check_cuda(cudaGetLastError());
}

int qwen4_qsa_prefill_kv_f16_fast(
    const float* x,
    const Qwen4StepParams* sp,
    int seq_pos_base,
    int rope_pos_base,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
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
    return qwen4_qsa_prefill_kv_f16_fast_arch7(
        x, sp, seq_pos_base, rope_pos_base, w_q, w_k, w_v, w_o, q_norm, k_norm, idx_qk_proj_f16,
        idx_q_norm, idx_k_norm, kv_rows, layer, raw_idx_k_tail, pooled_k_cache, y_out, workspace,
        m, max_seq, hidden, n_heads, n_kv_heads, head_dim, idx_heads, idx_dim, compress_ratio,
        budget, rotary_dim, theta, sec_h, sec_w, eps, nullptr, stream
    );
}

int qwen4_qsa_prefill_kv_f16(
    const float* x,
    const Qwen4StepParams* sp,
    int seq_pos_base,
    int rope_pos_base,
    Qwen4Projection w_q,
    Qwen4Projection w_k,
    Qwen4Projection w_v,
    Qwen4Projection w_o,
    const float* q_norm,
    const float* k_norm,
    const float* idx_qk_proj,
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
    if (m <= 0) return 0;
    if (idx_dim <= 0 || idx_dim > 256 || head_dim>256 || rotary_dim>idx_dim || rotary_dim>head_dim || compress_ratio<=0 ||
        budget<compress_ratio || n_kv_heads<=0 || n_heads%n_kv_heads || !workspace) return cudaErrorInvalidValue;
    int qd=n_heads*head_dim, kd=n_kv_heads*head_dim, id=(idx_heads+1)*idx_dim;
    int keep=budget/compress_ratio;
    float *q_all=workspace;
    float *k_all=q_all+size_t(m)*2*qd;
    float *v_all=k_all+size_t(m)*kd;
    float *iq_all=v_all+size_t(m)*kd;
    float *ctx_all=iq_all+size_t(m)*id;
    float *scores=ctx_all+size_t(m)*qd;
    int* ids=reinterpret_cast<int*>(scores+max_seq/compress_ratio);

    int rc=qwen4_project(w_q,x,q_all,sp,m,hidden,2*qd,stream);
    if (!rc) rc=qwen4_project(w_k,x,k_all,sp,m,hidden,kd,stream);
    if (!rc) rc=qwen4_project(w_v,x,v_all,sp,m,hidden,kd,stream);
    if (!rc) rc=qwen4_linear_f32(x,idx_qk_proj,iq_all,m,hidden,id,stream);
    if (rc) return rc;

    for (int i=0;i<m;++i) {
        int pos = seq_pos_base + i;
        int rpos = rope_pos_base + i;
        float* q = q_all + size_t(i)*2*qd;
        float* k = k_all + size_t(i)*kd;
        float* v = v_all + size_t(i)*kd;
        float* iq = iq_all + size_t(i)*id;
        float* ctx = ctx_all + size_t(i)*qd;
        prepare_heads_pos<<<n_heads+n_kv_heads+idx_heads+1,128,0,stream>>>(q,k,v,iq,q_norm,k_norm,
            idx_q_norm,idx_k_norm,kv_rows,layer,raw_idx_k_tail,pooled_k_cache,pos,rpos,
            n_heads,n_kv_heads,head_dim,idx_heads,idx_dim,compress_ratio,rotary_dim,theta,sec_h,sec_w,eps,1);
        index_scores_pos<<<64,256,0,stream>>>(iq,pooled_k_cache,scores,pos,idx_heads,idx_dim,compress_ratio,keep);
        select_blocks_pos<<<1,256,0,stream>>>(scores,ids,pos,compress_ratio,keep);
        sparse_context_pos<<<n_heads,32,0,stream>>>(q,kv_rows,layer,ids,ctx,pos,n_heads,
            n_kv_heads,head_dim,compress_ratio,keep);
    }
    rc=qwen4_project(w_o,ctx_all,y_out,sp,m,qd,hidden,stream);
    return rc ? rc : check_cuda(cudaGetLastError());
}

int qwen4_linear_f32(
    const float* x,
    const float* w,
    float* y,
    int m,
    int in_dim,
    int out_dim,
    cudaStream_t stream
) {
    if (m <= 0 || out_dim <= 0) return 0;
    if (in_dim <= 8192) {
        int warps = (out_dim <= 64) ? 1 : 4;
        dim3 grid((out_dim + warps - 1) / warps, m);
        linear_f32_warp_kernel<<<grid, warps * 32, static_cast<size_t>(in_dim) * sizeof(float), stream>>>(
            x, w, y, m, in_dim, out_dim
        );
    } else {
        dim3 grid((out_dim + 127) / 128, m);
        linear_f32_kernel<<<grid, 128, 0, stream>>>(x, w, y, m, in_dim, out_dim);
    }
    return check_cuda(cudaGetLastError());
}

int qwen4_lora_step_add_f16(
    const float* x,
    float* y,
    const __half* const* a_ptrs,
    const __half* const* b_ptrs,
    const Qwen4StepParams* sp,
    int m,
    int in_dim,
    int out_dim,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    lora_step_add_f16_kernel<<<m, 256, 0, stream>>>(x, y, a_ptrs, b_ptrs, sp, in_dim, out_dim);
    return check_cuda(cudaGetLastError());
}

int qwen4_copy_f32(const float* src, float* dst, int count, cudaStream_t stream) {
    if (count <= 0) return 0;
    copy_f32_kernel<<<(count + 255) / 256, 256, 0, stream>>>(src, dst, count);
    return check_cuda(cudaGetLastError());
}

int qwen4_add_inplace_f32(float* dst, const float* src, int count, cudaStream_t stream) {
    if (count <= 0) return 0;
    add_inplace_f32_kernel<<<(count + 255) / 256, 256, 0, stream>>>(dst, src, count);
    return check_cuda(cudaGetLastError());
}

// Find the two largest finite entries, including ties. Both reductions
// exchange order statistics only, so no floating point sum is reordered.
__device__ __forceinline__ float2 merge_logits(float2 a, float2 b) {
    return a.x >= b.x ? make_float2(a.x, fmaxf(a.y, b.x))
                      : make_float2(b.x, fmaxf(b.y, a.x));
}

__device__ __forceinline__ float2 block_top_two(float2 pair) {
    __shared__ float2 partial[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float x = __shfl_xor_sync(0xffffffffu, pair.x, d);
        const float y = __shfl_xor_sync(0xffffffffu, pair.y, d);
        pair = merge_logits(pair, make_float2(x, y));
    }
    if (lane == 0) partial[warp] = pair;
    __syncthreads();
    pair = partial[lane & 7];
#pragma unroll
    for (int d = 4; d; d >>= 1) {
        const float x = __shfl_xor_sync(0xffffffffu, pair.x, d);
        const float y = __shfl_xor_sync(0xffffffffu, pair.y, d);
        pair = merge_logits(pair, make_float2(x, y));
    }
    return pair;
}

__global__ void logit_top_two_kernel(const float* logits, int vocab, float2* scratch) {
    float2 pair = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < vocab; i += 256 * 256) {
        const float v = logits[i];
        if (isfinite(v)) pair = merge_logits(pair, make_float2(v, -CUDART_INF_F));
    }
    pair = block_top_two(pair);
    if (threadIdx.x == 0) scratch[blockIdx.x] = pair;
}

__global__ void logit_support_kernel(const float* logits, int vocab, const float2* scratch,
                                     Qwen4LogitBlock* mapped) {
    const float2 top = block_top_two(scratch[threadIdx.x]);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i = blockIdx.x * 256 + tid;
    const float v = i < vocab ? logits[i] : -CUDART_INF_F;
    const float delta = __fsub_rn(v, top.x);
    const bool keep = isfinite(v) && delta > -30.0f;
    const unsigned bits = __ballot_sync(0xffffffffu, keep);
    __shared__ unsigned sizes[8];
    if (lane == 0) sizes[warp] = __popc(bits);
    __syncthreads();
    unsigned offset = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) offset += sizes[w];
    }
    auto& block = mapped[blockIdx.x];
    if (keep) block.deltas[offset + __popc(bits & ((1u << lane) - 1u))] = delta;
    if (tid == 255) {
        block.count = offset + sizes[7];
        block.runner_up_delta = __fsub_rn(top.y, top.x);
    }
}

int qwen4_logit_support(const float* logits, int vocab, void* scratch,
                        Qwen4LogitBlock* mapped, cudaStream_t stream) {
    if (vocab <= 0 || !logits || !scratch || !mapped) return cudaErrorInvalidValue;
    auto* pairs = static_cast<float2*>(scratch);
    logit_top_two_kernel<<<256, 256, 0, stream>>>(logits, vocab, pairs);
    logit_support_kernel<<<(vocab - 1) / 256 + 1, 256, 0, stream>>>(logits, vocab, pairs, mapped);
    return check_cuda(cudaGetLastError());
}

// Multi-SM 64-CTA split argmax using per-runner device scratch (zero global mutable state).
__global__ void argmax_rows_part_kernel(
    const float* __restrict__ logits,
    int vocab,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids
) {
    const int part = blockIdx.x;
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + static_cast<size_t>(ti) * vocab;
    const int stride = 64 * 256;
    float bv = -FLT_MAX;
    int bi = -1;
    for (int k = part * 256 + tid; k < vocab; k += stride) {
        float v = __ldg(&row[k]);
        if (isfinite(v) && (bi < 0 || v > bv || (v == bv && k < bi))) {
            bv = v;
            bi = k;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_vals[8];
    __shared__ int s_ids[8];
    if (lane == 0) { s_vals[wid] = bv; s_ids[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_vals[lane] : -FLT_MAX;
        int wi = (lane < 8) ? s_ids[lane] : -1;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, offset);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            part_vals[ti * 64 + part] = wv;
            part_ids[ti * 64 + part] = wi;
        }
    }
}

__global__ void argmax_rows_reduce_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ out_ids
) {
    const int ti = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const int lane = tid & 31;
    const int wid = tid >> 5;
    float bv = part_vals[ti * 64 + tid];
    int bi = part_ids[ti * 64 + tid];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, offset);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, offset);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_v[2];
    __shared__ int s_i[2];
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float v0 = s_v[0], v1 = s_v[1];
        int i0 = s_i[0], i1 = s_i[1];
        out_ids[ti] = (i1 >= 0 && (i0 < 0 || v1 > v0 || (v1 == v0 && i1 < i0))) ? i1 : i0;
    }
}

int qwen4_argmax_rows_f32(
    const float* logits,
    int32_t* out_ids,
    int m,
    int vocab,
    float* part_vals,
    int32_t* part_ids,
    cudaStream_t stream
) {
    if (m <= 0 || vocab <= 0) return 0;
    if (m <= 4 && vocab >= 4096 && part_vals != nullptr && part_ids != nullptr) {
        argmax_rows_part_kernel<<<dim3(64, m), 256, 0, stream>>>(logits, vocab, part_vals, part_ids);
        argmax_rows_reduce_kernel<<<m, 64, 0, stream>>>(part_vals, part_ids, out_ids);
        return check_cuda(cudaGetLastError());
    }
    argmax_rows_batch_kernel<<<m, 256, 0, stream>>>(logits, out_ids, vocab);
    return check_cuda(cudaGetLastError());
}

int qwen4_sample_token_f32(
    const float* logits,
    int vocab,
    const uint64_t* allowed_mask,
    const uint64_t* history_mask,
    float presence_penalty,
    float repeat_penalty,
    const int32_t* dry_ids,
    const float* dry_vals,
    int dry_count,
    float temperature,
    int top_k,
    float top_p,
    float rand_u,
    int32_t* out_id,
    uint32_t* scratch_u32,
    cudaStream_t stream
) {
    if (vocab <= 0 || !logits || !out_id || !scratch_u32) return cudaErrorInvalidValue;
    if (temperature == 0.0f || top_k == 1) {
        float* blk_vals = reinterpret_cast<float*>(scratch_u32);
        int32_t* blk_ids = reinterpret_cast<int32_t*>(scratch_u32 + 64);
        argmax_stage1_kernel<<<64, 256, 0, stream>>>(
            logits, vocab, allowed_mask, history_mask, presence_penalty, repeat_penalty,
            dry_ids, dry_vals, dry_count, blk_vals, blk_ids
        );
        argmax_stage2_kernel<<<1, 64, 0, stream>>>(blk_vals, blk_ids, 64, out_id);
        return check_cuda(cudaGetLastError());
    }
    if (top_k <= 0 || top_k > 256) {
        return -2;
    }
    cudaError_t err = cudaMemsetAsync(scratch_u32, 0, 264 * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return check_cuda(err);
    for (int shift = 24; shift >= 0; shift -= 8) {
        topk_radix_hist_kernel<<<64, 256, 0, stream>>>(
            logits, vocab, allowed_mask, history_mask, presence_penalty, repeat_penalty,
            dry_ids, dry_vals, dry_count, shift, scratch_u32
        );
        topk_radix_select_kernel<<<1, 256, 0, stream>>>(shift, top_k, scratch_u32);
    }
    topk_collect_gt_and_count_eq_kernel<<<64, 256, 0, stream>>>(
        logits, vocab, allowed_mask, history_mask, presence_penalty, repeat_penalty,
        dry_ids, dry_vals, dry_count, scratch_u32
    );
    topk_eq_prefix_kernel<<<1, 32, 0, stream>>>(top_k, scratch_u32);
    topk_collect_eq_exact_kernel<<<64, 256, 0, stream>>>(
        logits, vocab, allowed_mask, history_mask, presence_penalty, repeat_penalty,
        dry_ids, dry_vals, dry_count, scratch_u32
    );
    topk_sort_sample_kernel<<<1, (top_k + 31) & ~31, 0, stream>>>(
        top_k, temperature, top_p, rand_u, scratch_u32, out_id
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_sample_token_f32_enhanced(
    Qwen4EnhancedSampleIo io,
    Qwen4EnhancedSampleParams p,
    cudaStream_t stream
) {
    if (p.vocab <= 0 || !io.logits || !io.out_id || !io.scratch_u32) return cudaErrorInvalidValue;
    if (io.latb_foreign_mask != nullptr && p.latb_soft_penalty != 0.0f) {
        float* blk_max = reinterpret_cast<float*>(io.scratch_u32 + 1808);
        latb_best_allowed_stage1_kernel<<<64, 256, 0, stream>>>(
            io.logits, p.vocab, io.allowed_mask, io.latb_foreign_mask, blk_max
        );
        latb_best_allowed_stage2_kernel<<<1, 64, 0, stream>>>(blk_max, io.scratch_u32);
    }
    if (p.temperature == 0.0f || p.top_k == 1) {
        float* blk_vals = reinterpret_cast<float*>(io.scratch_u32);
        int32_t* blk_ids = reinterpret_cast<int32_t*>(io.scratch_u32 + 64);
        argmax_stage1_enhanced_kernel<<<64, 256, 0, stream>>>(io, p, blk_vals, blk_ids);
        argmax_stage2_kernel<<<1, 64, 0, stream>>>(blk_vals, blk_ids, 64, io.out_id);
        return check_cuda(cudaGetLastError());
    }
    if (p.top_k <= 0 || p.top_k > 256) {
        return -2;
    }
    cudaError_t err = cudaMemsetAsync(io.scratch_u32, 0, 264 * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return check_cuda(err);
    for (int shift = 24; shift >= 0; shift -= 8) {
        topk_radix_hist_enhanced_kernel<<<64, 256, 0, stream>>>(io, p, shift);
        topk_radix_select_kernel<<<1, 256, 0, stream>>>(shift, p.top_k, io.scratch_u32);
    }
    topk_collect_gt_enhanced_kernel<<<64, 256, 0, stream>>>(io, p);
    topk_eq_prefix_kernel<<<1, 32, 0, stream>>>(p.top_k, io.scratch_u32);
    topk_collect_eq_enhanced_kernel<<<64, 256, 0, stream>>>(io, p);
    topk_sort_sample_enhanced_kernel<<<1, (p.top_k + 31) & ~31, 0, stream>>>(
        p, io.scratch_u32, io.out_id
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_restore_ranges(const Qwen4RestoreRange* ranges, int n,
                         const int32_t* result, cudaStream_t stream) {
    while (n > 0) {
        RestoreBatch batch{};
        const int count = n < 96 ? n : 96;
        for (int i = 0; i < count; ++i) batch.ranges[i] = ranges[i];
        restore_ranges_kernel<<<dim3(32, count), 256, 0, stream>>>(batch, result);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return check_cuda(err);
        ranges += count;
        n -= count;
    }
    return 0;
}

int qwen4_mtp_decide(uint32_t* rows, int draft, float accept_u, float sample_u,
                     int32_t* result, cudaStream_t stream) {
    mtp_decide_kernel<<<1, 1, 0, stream>>>(rows, draft, accept_u, sample_u, result);
    return check_cuda(cudaGetLastError());
}

int qwen4_dequant_q6k_to_f32(const uint8_t* w_q6k, float* out_f32, int rows, int cols, cudaStream_t stream) {
    int total = rows * cols;
    if (total <= 0) return 0;
    dequant_q6k_to_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(w_q6k, out_f32, total);
    return check_cuda(cudaGetLastError());
}

__global__ static void sh_swiglu_and_gate_scalar_proj_kernel(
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
        float gv = fminf(fmaxf(g[i], -80.0f), 80.0f);
        float sig = 1.0f / (1.0f + __expf(-gv));
        g[i] = (g[i] * sig) * u[i];
    }
    const float* xt = x + static_cast<size_t>(ti) * hidden;
    float sg = 0.0f;
    for (int c = tid; c < hidden; c += blockDim.x) {
        sg = fmaf(__ldg(&sh_gate_inp[c]), xt[c], sg);
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sg += __shfl_down_sync(0xffffffffu, sg, off);
    }
    if (lane == 0) rbuf[warp] = sg;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? rbuf[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) {
            float clamped = fminf(fmaxf(val, -80.0f), 80.0f);
            sh_scale[ti] = 1.0f / (1.0f + __expf(-clamped));
        }
    }
}

__global__ static void sh_scaled_add_rows_kernel(
    float* __restrict__ y_inout,
    const float* __restrict__ down,
    const float* __restrict__ scale,
    int hidden
) {
    const int ti = blockIdx.y;
    const float s = scale[ti];
    float* y = y_inout + static_cast<size_t>(ti) * hidden;
    const float* d = down + static_cast<size_t>(ti) * hidden;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += blockDim.x * gridDim.x) {
        y[i] += s * d[i];
    }
}

int qwen4_shared_expert_proj_add_ws(
    const float* x,
    Qwen4Projection sh_gate,
    Qwen4Projection sh_up,
    Qwen4Projection sh_down,
    const float* sh_gate_inp,
    float* sh_gate_buf,
    float* sh_up_buf,
    float* sh_down_buf,
    float* sh_scale_buf,
    float* y_inout,
    const Qwen4StepParams* sp,
    int m,
    int hidden,
    int inter,
    cudaStream_t stream
) {
    if (m <= 0) return 0;
    const Qwen4Projection pair[] = {sh_gate, sh_up};
    float* outputs[] = {sh_gate_buf, sh_up_buf};
    const int widths[] = {inter, inter};
    int rc = qwen4_project_group(pair, outputs, widths, 2, sp, x, m, hidden, stream);
    if (rc) return rc;
    sh_swiglu_and_gate_scalar_proj_kernel<<<m, 256, 0, stream>>>(
        sh_gate_buf, sh_up_buf, x, sh_gate_inp, sh_scale_buf, hidden, inter
    );
    rc = qwen4_project(sh_down, sh_gate_buf, sh_down_buf, sp, m, inter, hidden, stream);
    if (rc) return rc;
    sh_scaled_add_rows_kernel<<<dim3((hidden + 255) / 256, m), 256, 0, stream>>>(
        y_inout, sh_down_buf, sh_scale_buf, hidden
    );
    return check_cuda(cudaGetLastError());
}

int qwen4_select_blocks_dynamic_sp_test(
    const float* scores,
    int* ids,
    const Qwen4StepParams* sp,
    int ti,
    int ratio,
    int keep,
    int pin_override,
    cudaStream_t stream
) {
    if (!scores || !ids || !sp || ratio <= 0 || keep <= 0) return cudaErrorInvalidValue;
    select_blocks<<<1, 256, 0, stream>>>(scores, ids, sp, ti, ratio, keep, pin_override);
    return check_cuda(cudaGetLastError());
}

int qwen4_qsa_l1_pin_pasta_decode_test(
    const float* q,
    __half* const* kv_rows,
    const float* scores,
    int* ids,
    float* split_ws,
    float* ctx_split,
    float* ctx_single,
    float* ctx_dense,
    const Qwen4StepParams* sp,
    Qwen4QsaPinPastaTestParams p,
    cudaStream_t stream
) {
    if (!q || !kv_rows || !scores || !ids || !sp || p.ratio <= 0 || p.keep <= 0 || p.nh <= 0 || p.nk <= 0 || p.d <= 0) {
        return cudaErrorInvalidValue;
    }
    select_blocks<<<1, 256, 0, stream>>>(scores, ids, sp, 0, p.ratio, p.keep, p.pin_blocks);
    if (ctx_split != nullptr && split_ws != nullptr) {
        sparse_context_split_kv_kernel<<<dim3(p.nh, QSA_KV_SPLITS), 32, 0, stream>>>(
            q, kv_rows, p.layer, ids, split_ws, sp, -1, 0, p.nh, p.nk, p.d, p.ratio, p.keep,
            p.pin_blocks, p.pasta_token_end, p.pasta_alpha,
            nullptr, nullptr, 0, 0.0f
        );
        sparse_context_reduce_kernel<<<p.nh, p.d, 0, stream>>>(q, split_ws, ctx_split, p.d);
    }
    if (ctx_single != nullptr) {
        sparse_context<<<p.nh, 32, 0, stream>>>(
            q, kv_rows, p.layer, ids, ctx_single, sp, 0, p.nh, p.nk, p.d, p.ratio, p.keep,
            p.pin_blocks, p.pasta_token_end, p.pasta_alpha,
            nullptr, nullptr, 0, 0.0f
        );
    }
    if (ctx_dense != nullptr) {
        dense_prefill_context<<<dim3(p.nh, p.m), 32 * QSA_KV_SPLITS, 0, stream>>>(
            q, kv_rows, p.layer, ctx_dense, p.seq_pos_base, p.nh, p.nk, p.d,
            p.pasta_token_end, p.pasta_alpha,
            nullptr, nullptr, 0, 0.0f
        );
    }
    return check_cuda(cudaGetLastError());
}

}  // extern "C"
