#include "qwen4_arch7_kernels.cuh"
#include "qwen4_common.cuh"
#include "qwen4_dma_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

using namespace qwen4;

namespace {

inline int check_cuda_arch7(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// ===========================================================================
// 1. SEKA Spectral Key Editing (one-shot prefill on L1 prefix tokens)
// ===========================================================================

__global__ void seka_edit_kv_rows_f16_kernel(
    __half* const* __restrict__ kv_rows,
    const float* __restrict__ u_pos,
    const float* __restrict__ u_neg,
    const float* __restrict__ gain_pos,
    const float* __restrict__ gain_neg,
    Qwen4SekaEditParams p
) {
    const int h = blockIdx.x;
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = p.seq_pos_base + ti;
    if (h >= p.n_kv_heads || pos >= p.prefix_tokens) return;

    __shared__ float s_k[256];
    __shared__ float s_delta[256];
    __shared__ float rbuf[32];

    const int d = p.head_dim;
    __half* kc = kv_rows[pos]
        + static_cast<size_t>(p.layer) * 2 * p.n_kv_heads * d
        + static_cast<size_t>(h) * d;

    for (int j = tid; j < d; j += blockDim.x) {
        s_k[j] = __half2float(kc[j]);
        s_delta[j] = 0.0f;
    }
    __syncthreads();

    if (p.rank_pos > 0 && u_pos != nullptr && gain_pos != nullptr) {
        const float gp = __ldg(&gain_pos[h]);
        if (gp != 0.0f) {
            for (int r = 0; r < p.rank_pos; ++r) {
                const float* ur = u_pos + (static_cast<size_t>(h) * p.rank_pos + r) * d;
                float part = 0.0f;
                for (int j = tid; j < d; j += blockDim.x) {
                    part = fmaf(s_k[j], __ldg(&ur[j]), part);
                }
                const float proj = block_reduce_sum(part, rbuf, tid, blockDim.x) * gp;
                for (int j = tid; j < d; j += blockDim.x) {
                    s_delta[j] = fmaf(proj, __ldg(&ur[j]), s_delta[j]);
                }
                __syncthreads();
            }
        }
    }

    if (p.rank_neg > 0 && u_neg != nullptr && gain_neg != nullptr) {
        const float gn = __ldg(&gain_neg[h]);
        if (gn != 0.0f) {
            for (int r = 0; r < p.rank_neg; ++r) {
                const float* ur = u_neg + (static_cast<size_t>(h) * p.rank_neg + r) * d;
                float part = 0.0f;
                for (int j = tid; j < d; j += blockDim.x) {
                    part = fmaf(s_k[j], __ldg(&ur[j]), part);
                }
                const float proj = block_reduce_sum(part, rbuf, tid, blockDim.x) * gn;
                for (int j = tid; j < d; j += blockDim.x) {
                    s_delta[j] = fmaf(-proj, __ldg(&ur[j]), s_delta[j]);
                }
                __syncthreads();
            }
        }
    }

    for (int j = tid; j < d; j += blockDim.x) {
        kc[j] = __float2half_rn(s_k[j] + s_delta[j]);
    }
}

__global__ void seka_edit_kv_rows_step_f16_kernel(
    __half* const* __restrict__ kv_rows,
    const float* __restrict__ u_pos,
    const float* __restrict__ u_neg,
    const float* __restrict__ gain_pos,
    const float* __restrict__ gain_neg,
    const Qwen4StepParams* __restrict__ sp,
    int32_t step_ti,
    Qwen4SekaEditParams p
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = ((sp != nullptr) ? sp->seq_pos : p.seq_pos_base) + step_ti;
    if (h >= p.n_kv_heads || pos < 0 || pos >= p.prefix_tokens) return;

    __shared__ float s_k[256];
    __shared__ float s_delta[256];
    __shared__ float rbuf[32];

    const int d = p.head_dim;
    __half* kc = kv_rows[pos]
        + static_cast<size_t>(p.layer) * 2 * p.n_kv_heads * d
        + static_cast<size_t>(h) * d;

    for (int j = tid; j < d; j += blockDim.x) {
        s_k[j] = __half2float(kc[j]);
        s_delta[j] = 0.0f;
    }
    __syncthreads();

    if (p.rank_pos > 0 && u_pos != nullptr && gain_pos != nullptr) {
        const float gp = __ldg(&gain_pos[h]);
        if (gp != 0.0f) {
            for (int r = 0; r < p.rank_pos; ++r) {
                const float* ur = u_pos + (static_cast<size_t>(h) * p.rank_pos + r) * d;
                float part = 0.0f;
                for (int j = tid; j < d; j += blockDim.x) {
                    part = fmaf(s_k[j], __ldg(&ur[j]), part);
                }
                const float proj = block_reduce_sum(part, rbuf, tid, blockDim.x) * gp;
                for (int j = tid; j < d; j += blockDim.x) {
                    s_delta[j] = fmaf(proj, __ldg(&ur[j]), s_delta[j]);
                }
                __syncthreads();
            }
        }
    }

    if (p.rank_neg > 0 && u_neg != nullptr && gain_neg != nullptr) {
        const float gn = __ldg(&gain_neg[h]);
        if (gn != 0.0f) {
            for (int r = 0; r < p.rank_neg; ++r) {
                const float* ur = u_neg + (static_cast<size_t>(h) * p.rank_neg + r) * d;
                float part = 0.0f;
                for (int j = tid; j < d; j += blockDim.x) {
                    part = fmaf(s_k[j], __ldg(&ur[j]), part);
                }
                const float proj = block_reduce_sum(part, rbuf, tid, blockDim.x) * gn;
                for (int j = tid; j < d; j += blockDim.x) {
                    s_delta[j] = fmaf(-proj, __ldg(&ur[j]), s_delta[j]);
                }
                __syncthreads();
            }
        }
    }

    for (int j = tid; j < d; j += blockDim.x) {
        kc[j] = __float2half_rn(s_k[j] + s_delta[j]);
    }
}

__global__ void seka_edit_tensor_f32_kernel(
    float* __restrict__ k_inout,
    const float* __restrict__ u_pos,
    const float* __restrict__ u_neg,
    const float* __restrict__ gain_pos,
    const float* __restrict__ gain_neg,
    Qwen4SekaEditParams p
) {
    const int h = blockIdx.x;
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = p.seq_pos_base + ti;
    if (h >= p.n_kv_heads || pos >= p.prefix_tokens) return;

    __shared__ float s_k[256];
    __shared__ float s_delta[256];
    __shared__ float rbuf[32];

    const int d = p.head_dim;
    float* kc = k_inout + (static_cast<size_t>(ti) * p.n_kv_heads + h) * d;

    for (int j = tid; j < d; j += blockDim.x) {
        s_k[j] = kc[j];
        s_delta[j] = 0.0f;
    }
    __syncthreads();

    if (p.rank_pos > 0 && u_pos != nullptr && gain_pos != nullptr) {
        const float gp = __ldg(&gain_pos[h]);
        if (gp != 0.0f) {
            for (int r = 0; r < p.rank_pos; ++r) {
                const float* ur = u_pos + (static_cast<size_t>(h) * p.rank_pos + r) * d;
                float part = 0.0f;
                for (int j = tid; j < d; j += blockDim.x) {
                    part = fmaf(s_k[j], __ldg(&ur[j]), part);
                }
                const float proj = block_reduce_sum(part, rbuf, tid, blockDim.x) * gp;
                for (int j = tid; j < d; j += blockDim.x) {
                    s_delta[j] = fmaf(proj, __ldg(&ur[j]), s_delta[j]);
                }
                __syncthreads();
            }
        }
    }

    if (p.rank_neg > 0 && u_neg != nullptr && gain_neg != nullptr) {
        const float gn = __ldg(&gain_neg[h]);
        if (gn != 0.0f) {
            for (int r = 0; r < p.rank_neg; ++r) {
                const float* ur = u_neg + (static_cast<size_t>(h) * p.rank_neg + r) * d;
                float part = 0.0f;
                for (int j = tid; j < d; j += blockDim.x) {
                    part = fmaf(s_k[j], __ldg(&ur[j]), part);
                }
                const float proj = block_reduce_sum(part, rbuf, tid, blockDim.x) * gn;
                for (int j = tid; j < d; j += blockDim.x) {
                    s_delta[j] = fmaf(-proj, __ldg(&ur[j]), s_delta[j]);
                }
                __syncthreads();
            }
        }
    }

    for (int j = tid; j < d; j += blockDim.x) {
        kc[j] = s_k[j] + s_delta[j];
    }
}

// ===========================================================================
// 2. GDN DeltaS / DASC Pure On-Device Drift & Causal Block Pooling
// ===========================================================================

__global__ void gdn_state_frob_norm_kernel(
    const float* __restrict__ state,
    float* __restrict__ init_norms_out,
    int32_t nv,
    int32_t head_dim
) {
    const int hv = blockIdx.x;
    if (hv >= nv) return;
    __shared__ float rbuf[32];
    const size_t head_elems = static_cast<size_t>(head_dim) * head_dim;
    const float* sh = state + static_cast<size_t>(hv) * head_elems;
    float acc = 0.0f;
    for (size_t i = threadIdx.x; i < head_elems; i += blockDim.x) {
        float v = __ldg(&sh[i]);
        acc = fmaf(v, v, acc);
    }
    const float sum_sq = block_reduce_sum(acc, rbuf, threadIdx.x, blockDim.x);
    if (threadIdx.x == 0) {
        init_norms_out[hv] = sqrtf(fmaxf(sum_sq, 0.0f));
    }
}

// One CTA per token ti in [0..m_tokens): computes per-head drift_hv matching
// Python compute_gdn_chunk_drift_vectorized and reduces across nv heads with DASC weights.
__global__ void gdn_accum_drift_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ o_raw,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ dasc_weights,
    const float* __restrict__ init_norms,
    float* __restrict__ token_drift_accum,
    Qwen4GdnDriftParams p
) {
    const int ti = blockIdx.x;
    if (ti >= p.m_tokens) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warps = blockDim.x >> 5;

    const int k_dim = p.nk * p.head_dim;
    const int c_dim = 2 * k_dim + p.nv * p.head_dim;
    const float* v_row = conv_out + static_cast<size_t>(ti) * c_dim + 2 * k_dim;
    const float* o_prev_row = (ti > 0)
        ? (o_raw + static_cast<size_t>(ti - 1) * p.nv * p.head_dim)
        : nullptr;

    float weighted_sum = 0.0f;
    for (int hv = wid; hv < p.nv; hv += warps) {
        const float* vh = v_row + static_cast<size_t>(hv) * p.head_dim;
        const float* oph = o_prev_row ? (o_prev_row + static_cast<size_t>(hv) * p.head_dim) : nullptr;
        float diff_sq = 0.0f;
        float prev_sq = 0.0f;
        for (int j = lane; j < p.head_dim; j += 32) {
            const float vv = __ldg(&vh[j]);
            const float op = oph ? __ldg(&oph[j]) : 0.0f;
            const float df = vv - op;
            diff_sq = fmaf(df, df, diff_sq);
            prev_sq = fmaf(op, op, prev_sq);
        }
        diff_sq = warp_reduce_sum(diff_sq);
        prev_sq = warp_reduce_sum(prev_sq);
        if (lane == 0) {
            const float g_val = -expf(__ldg(&a_log[hv]))
                * softplusf_safe(__ldg(&a[static_cast<size_t>(ti) * p.nv + hv]) + __ldg(&dt_bias[hv]));
            const float beta_val = sigmoidf_safe(__ldg(&b[static_cast<size_t>(ti) * p.nv + hv]));
            const float decay_factor = fmaxf(0.0f, 1.0f - expf(fminf(g_val, 0.0f)));
            const float write_term = beta_val * sqrtf(fmaxf(diff_sq, 0.0f));
            const float erase_norm = (ti == 0 && init_norms != nullptr)
                ? __ldg(&init_norms[hv])
                : sqrtf(fmaxf(prev_sq, 0.0f));
            const float erase_term = decay_factor * erase_norm;
            const float drift_hv = sqrtf(write_term * write_term + erase_term * erase_term + 1e-12f);
            const float hw = dasc_weights
                ? __ldg(&dasc_weights[hv])
                : (1.0f / static_cast<float>(p.nv));
            weighted_sum += drift_hv * hw;
        }
    }

    __shared__ float warp_part[8];
    if (lane == 0) warp_part[wid] = weighted_sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += warp_part[w];
        if (p.reset_accum) {
            token_drift_accum[ti] = total;
        } else {
            token_drift_accum[ti] += total;
        }
    }
}

__global__ void gdn_pool_block_drift_kernel(
    const float* __restrict__ token_drift_accum,
    float* __restrict__ drift_tail,
    float* __restrict__ snap_drift_tail,
    float* __restrict__ block_drift_out,
    const Qwen4StepParams* __restrict__ sp,
    int32_t seq_pos_base,
    int32_t m_tokens,
    int32_t compress_ratio,
    float inv_gdn_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int base = (sp != nullptr) ? sp->seq_pos : seq_pos_base;
    const float inv_r = 1.0f / static_cast<float>(compress_ratio);
    for (int i = 0; i < m_tokens; ++i) {
        const int pos = base + i;
        const int r = pos % compress_ratio;
        drift_tail[r] = token_drift_accum[i] * inv_gdn_count;
        if (r + 1 == compress_ratio) {
            float sum = 0.0f;
            for (int k = 0; k < compress_ratio; ++k) sum += drift_tail[k];
            block_drift_out[pos / compress_ratio] = sum * inv_r;
        }
        if (i == 0 && snap_drift_tail != nullptr) {
            for (int k = 0; k < compress_ratio; ++k) snap_drift_tail[k] = drift_tail[k];
        }
    }
}

// ===========================================================================
// 3. Memory Inception Pre-RoPE Canonical Key Rotation
// ===========================================================================

__global__ void mem_inception_rotate_k_kernel(
    const float* __restrict__ k_pre_rope,
    float* __restrict__ k_rot_out,
    const Qwen4StepParams* __restrict__ sp,
    Qwen4MemInceptionRopeParams p
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= p.n_kv_heads || s >= p.num_slots) return;

    const int anchor = (sp != nullptr) ? sp->pos_t[p.step_ti] : p.fixed_anchor;
    const int pos = (p.near_query != 0) ? (anchor + s + 1) : (-p.num_slots + s);

    const size_t off = (static_cast<size_t>(h) * p.num_slots + s) * p.head_dim;
    const float* src = k_pre_rope + off;
    float* dst = k_rot_out + off;

    for (int j = tid; j < p.head_dim; j += blockDim.x) {
        dst[j] = __ldg(&src[j]);
    }
    __syncthreads();

    rotate_qsa_head<false>(dst, p.rotary_dim, p.theta, pos, pos, pos, p.sec_h, p.sec_w);
}

// ===========================================================================
// 4. .w4cv v2 Angular Norm-Preserving Multi-Channel Tangent-Space Rotation
// ===========================================================================

__device__ __forceinline__ float gcad_adaptive_angle_dev(
    float cos_sim,
    float raw_angle,
    const Qwen4GcadAxisParam& cfg
) {
    const float sign = (raw_angle >= 0.0f) ? 1.0f : -1.0f;
    const float aligned_cos = cos_sim * sign;
    const float span = fmaxf(1e-6f, cfg.crop_cos_max - cfg.crop_cos_min);
    const float sat_gate = fminf(fmaxf((cfg.crop_cos_max - aligned_cos) / span, 0.0f), 1.0f);

    float cond_gate = 1.0f;
    if (cfg.gate_mode == 1) {
        // GATE_MODE_BELOW_COS
        cond_gate = sigmoidf_safe((cfg.gate_threshold - cos_sim) * cfg.gate_slope);
    } else if (cfg.gate_mode == 2) {
        // GATE_MODE_ABOVE_COS
        cond_gate = sigmoidf_safe((cos_sim - cfg.gate_threshold) * cfg.gate_slope);
    }

    const float ratio_cap = 2.0f * asinf(fminf(1.0f, cfg.max_delta_ratio * 0.5f));
    const float angle_cap = fminf(cfg.max_angle_rad, ratio_cap);
    const float gated = raw_angle * sat_gate * cond_gate;
    return fminf(fmaxf(gated, -angle_cap), angle_cap);
}

// One CTA (256 threads) per token ti in [0..m_tokens).
// Projects EVERY channel onto tangent space T_h S^(d-1) BEFORE summing so
// radial channels NEVER amplify orthogonal channels!
__global__ void cvec_v2_angular_steer_f32_kernel(
    float* __restrict__ hidden_inout,
    const float* __restrict__ layer_unit_vecs,
    const float* __restrict__ channel_weights,
    const Qwen4GcadAxisParam* __restrict__ axis_cfgs,
    const Qwen4StepParams* __restrict__ sp,
    Qwen4CvecV2SteerParams p
) {
    if (sp != nullptr && !sp->steer_enabled) return;
    const int ti = blockIdx.x;
    if (ti >= p.m_tokens || p.num_channels <= 0 || p.hidden <= 0) return;

    extern __shared__ float smem[];
    float* s_h = smem;                         // [hidden]
    float* s_tan = smem + p.hidden;            // [hidden]
    float* rbuf = smem + 2 * p.hidden;         // [32]
    __shared__ float s_weights[64];

    const int tid = threadIdx.x;
    const int d = p.hidden;
    const int nc = (p.num_channels <= 64) ? p.num_channels : 64;

    // 1. Resolve live weights & enforce total_l1_cap on device (0 D2H syncs).
    if (tid == 0) {
        float l1_sum = 0.0f;
        for (int c = 0; c < nc; ++c) {
            const int emo = axis_cfgs[c].emo_slot;
            float w = 0.0f;
            if (sp != nullptr && emo >= 0 && emo < 16) {
                w = sp->cvec_scales[emo];
            } else if (channel_weights != nullptr) {
                w = channel_weights[c];
            }
            s_weights[c] = w;
            l1_sum += fabsf(w);
        }
        const float l1_cap = (sp != nullptr && sp->cvec_v2_total_l1_cap > 0.0f)
            ? sp->cvec_v2_total_l1_cap
            : p.total_l1_cap;
        if (l1_cap > 0.0f && l1_sum > l1_cap) {
            const float scale = l1_cap / l1_sum;
            for (int c = 0; c < nc; ++c) s_weights[c] *= scale;
        }
    }

    float* h_row = hidden_inout + static_cast<size_t>(ti) * d;
    float h_sq = 0.0f;
    for (int j = tid; j < d; j += blockDim.x) {
        const float hv = h_row[j];
        s_h[j] = hv;
        s_tan[j] = 0.0f;
        h_sq = fmaf(hv, hv, h_sq);
    }
    const float h_norm = sqrtf(fmaxf(block_reduce_sum(h_sq, rbuf, tid, blockDim.x), 0.0f));
    constexpr float kEps = 1e-6f;
    if (h_norm <= kEps) return;
    const float inv_h_norm = 1.0f / h_norm;

    // 2. Project each active channel onto T_h S^(d-1) BEFORE summing.
    for (int c = 0; c < nc; ++c) {
        const float w_c = s_weights[c];
        if (w_c == 0.0f) continue;

        const float* d_vec = layer_unit_vecs + static_cast<size_t>(c) * d;
        float dot_part = 0.0f;
        for (int j = tid; j < d; j += blockDim.x) {
            dot_part = fmaf(s_h[j] * inv_h_norm, __ldg(&d_vec[j]), dot_part);
        }
        const float cos_sim = block_reduce_sum(dot_part, rbuf, tid, blockDim.x);
        const float eff_ang = gcad_adaptive_angle_dev(cos_sim, w_c, axis_cfgs[c]);
        if (eff_ang == 0.0f) continue;

        float u_sq = 0.0f;
        for (int j = tid; j < d; j += blockDim.x) {
            const float u_j = __ldg(&d_vec[j]) - cos_sim * (s_h[j] * inv_h_norm);
            u_sq = fmaf(u_j, u_j, u_sq);
        }
        const float u_norm = sqrtf(fmaxf(block_reduce_sum(u_sq, rbuf, tid, blockDim.x), 0.0f));
        if (u_norm <= kEps) continue;

        const float coeff = eff_ang / u_norm;
        for (int j = tid; j < d; j += blockDim.x) {
            const float u_j = __ldg(&d_vec[j]) - cos_sim * (s_h[j] * inv_h_norm);
            s_tan[j] = fmaf(coeff, u_j, s_tan[j]);
        }
        __syncthreads();
    }

    // 3. Global angle cap + exact norm-preserving hyperspherical rotation.
    float tan_sq = 0.0f;
    for (int j = tid; j < d; j += blockDim.x) {
        const float tv = s_tan[j];
        tan_sq = fmaf(tv, tv, tan_sq);
    }
    const float theta_total = sqrtf(fmaxf(block_reduce_sum(tan_sq, rbuf, tid, blockDim.x), 0.0f));
    if (theta_total <= kEps) return;

    const float global_cap = (sp != nullptr && sp->cvec_v2_global_max_rad > 0.0f)
        ? sp->cvec_v2_global_max_rad
        : p.global_max_angle_rad;
    const float theta_capped = fminf(theta_total, global_cap);
    const float inv_tan = 1.0f / theta_total;

    // Re-orthogonalize normalized tangent vector against h_unit for strict ||h'|| == ||h||.
    float proj_nt_part = 0.0f;
    for (int j = tid; j < d; j += blockDim.x) {
        proj_nt_part = fmaf(s_h[j] * inv_h_norm, s_tan[j] * inv_tan, proj_nt_part);
    }
    const float proj_nt = block_reduce_sum(proj_nt_part, rbuf, tid, blockDim.x);

    float uf_sq = 0.0f;
    for (int j = tid; j < d; j += blockDim.x) {
        const float uf_j = s_tan[j] * inv_tan - proj_nt * (s_h[j] * inv_h_norm);
        uf_sq = fmaf(uf_j, uf_j, uf_sq);
    }
    const float uf_norm = sqrtf(fmaxf(block_reduce_sum(uf_sq, rbuf, tid, blockDim.x), 0.0f));
    if (uf_norm <= kEps) return;

    const float cos_t = cosf(theta_capped);
    const float sin_t_h = sinf(theta_capped) * h_norm;
    const float inv_uf = 1.0f / uf_norm;
    for (int j = tid; j < d; j += blockDim.x) {
        const float v_perp_j = (s_tan[j] * inv_tan - proj_nt * (s_h[j] * inv_h_norm)) * inv_uf;
        h_row[j] = fmaf(cos_t, s_h[j], sin_t_h * v_perp_j);
    }
}

__global__ void qsa_select_blocks_arch7_test_kernel(
    const float* __restrict__ base_scores,
    const float* __restrict__ gdn_block_drift,
    float deltas_weight_cap,
    float deltas_inv_scale,
    int32_t n_blocks,
    int32_t keep,
    int32_t pin_blocks,
    float* __restrict__ out_scores,
    int32_t* __restrict__ out_ids
) {
    const int tid = threadIdx.x;
    for (int b = tid; b < n_blocks; b += 256) {
        float sc = fmaxf(0.0f, base_scores[b]);
        if (gdn_block_drift != nullptr && deltas_weight_cap > 0.0f) {
            sc += deltas_weight_cap * tanhf(fmaxf(gdn_block_drift[b], 0.0f) * deltas_inv_scale);
        }
        out_scores[b] = sc;
    }
    __syncthreads();
    select_qsa_blocks_256_pinned(out_scores, out_ids, n_blocks, keep, pin_blocks);
}

}  // namespace

extern "C" {

int qwen4_seka_edit_kv_rows_f16(
    __half* const* kv_rows,
    const float* u_pos,
    const float* u_neg,
    const float* gain_pos,
    const float* gain_neg,
    Qwen4SekaEditParams p,
    cudaStream_t stream
) {
    if (p.m_tokens <= 0 || p.prefix_tokens <= p.seq_pos_base || p.n_kv_heads <= 0) return 0;
    if (p.head_dim <= 0 || p.head_dim > 256 || (p.rank_pos <= 0 && p.rank_neg <= 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int edit_m = min(p.m_tokens, p.prefix_tokens - p.seq_pos_base);
    seka_edit_kv_rows_f16_kernel<<<dim3(p.n_kv_heads, edit_m), 128, 0, stream>>>(
        kv_rows, u_pos, u_neg, gain_pos, gain_neg, p
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_seka_edit_kv_rows_step_f16(
    __half* const* kv_rows,
    const float* u_pos,
    const float* u_neg,
    const float* gain_pos,
    const float* gain_neg,
    const Qwen4StepParams* sp,
    int32_t step_ti,
    Qwen4SekaEditParams p,
    cudaStream_t stream
) {
    if (p.prefix_tokens <= 0 || p.n_kv_heads <= 0) return 0;
    if (p.head_dim <= 0 || p.head_dim > 256 || (p.rank_pos <= 0 && p.rank_neg <= 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    seka_edit_kv_rows_step_f16_kernel<<<p.n_kv_heads, 128, 0, stream>>>(
        kv_rows, u_pos, u_neg, gain_pos, gain_neg, sp, step_ti, p
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_seka_edit_tensor_f32(
    float* k_inout,
    const float* u_pos,
    const float* u_neg,
    const float* gain_pos,
    const float* gain_neg,
    Qwen4SekaEditParams p,
    cudaStream_t stream
) {
    if (p.m_tokens <= 0 || p.prefix_tokens <= p.seq_pos_base || p.n_kv_heads <= 0) return 0;
    if (p.head_dim <= 0 || p.head_dim > 256 || (p.rank_pos <= 0 && p.rank_neg <= 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int edit_m = min(p.m_tokens, p.prefix_tokens - p.seq_pos_base);
    seka_edit_tensor_f32_kernel<<<dim3(p.n_kv_heads, edit_m), 128, 0, stream>>>(
        k_inout, u_pos, u_neg, gain_pos, gain_neg, p
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_gdn_state_frob_norm_f32(
    const float* state,
    float* init_norms_out,
    int32_t nv,
    int32_t head_dim,
    cudaStream_t stream
) {
    if (nv <= 0 || head_dim <= 0 || !state || !init_norms_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    gdn_state_frob_norm_kernel<<<nv, 256, 0, stream>>>(state, init_norms_out, nv, head_dim);
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_gdn_accum_drift_f32(
    const float* conv_out,
    const float* o_raw,
    const float* a,
    const float* b,
    const float* a_log,
    const float* dt_bias,
    const float* dasc_weights,
    const float* init_norms,
    float* token_drift_accum,
    Qwen4GdnDriftParams p,
    cudaStream_t stream
) {
    if (p.m_tokens <= 0) return 0;
    if (p.nv <= 0 || p.head_dim <= 0 || !conv_out || !o_raw || !a || !b || !a_log || !dt_bias || !token_drift_accum) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    gdn_accum_drift_kernel<<<p.m_tokens, 256, 0, stream>>>(
        conv_out, o_raw, a, b, a_log, dt_bias, dasc_weights, init_norms, token_drift_accum, p
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_gdn_pool_block_drift_f32(
    const float* token_drift_accum,
    float* drift_tail,
    float* snap_drift_tail,
    float* block_drift_out,
    const Qwen4StepParams* sp,
    int32_t seq_pos_base,
    int32_t m_tokens,
    int32_t compress_ratio,
    float inv_gdn_count,
    cudaStream_t stream
) {
    if (m_tokens <= 0) return 0;
    if (compress_ratio <= 0 || !token_drift_accum || !drift_tail || !block_drift_out) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    gdn_pool_block_drift_kernel<<<1, 1, 0, stream>>>(
        token_drift_accum, drift_tail, snap_drift_tail, block_drift_out,
        sp, seq_pos_base, m_tokens, compress_ratio, inv_gdn_count
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_mem_inception_rotate_k_f32(
    const float* k_pre_rope,
    float* k_rot_out,
    const Qwen4StepParams* sp,
    Qwen4MemInceptionRopeParams p,
    cudaStream_t stream
) {
    if (p.n_kv_heads <= 0 || p.num_slots <= 0 || p.head_dim <= 0 || p.rotary_dim > p.head_dim) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    mem_inception_rotate_k_kernel<<<dim3(p.n_kv_heads, p.num_slots), 128, 0, stream>>>(
        k_pre_rope, k_rot_out, sp, p
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_cvec_v2_angular_steer_f32(
    float* hidden_inout,
    const float* layer_unit_vecs,
    const float* channel_weights,
    const Qwen4GcadAxisParam* axis_cfgs,
    const Qwen4StepParams* sp,
    Qwen4CvecV2SteerParams p,
    cudaStream_t stream
) {
    if (p.m_tokens <= 0 || p.num_channels <= 0) return 0;
    if (p.hidden <= 0 || !hidden_inout || !layer_unit_vecs || !axis_cfgs) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t smem_bytes = static_cast<size_t>(2 * p.hidden + 32) * sizeof(float);
    cvec_v2_angular_steer_f32_kernel<<<p.m_tokens, 256, smem_bytes, stream>>>(
        hidden_inout, layer_unit_vecs, channel_weights, axis_cfgs, sp, p
    );
    return check_cuda_arch7(cudaGetLastError());
}

int qwen4_qsa_select_blocks_arch7_test(
    const float* base_scores,
    const float* gdn_block_drift,
    float deltas_weight_cap,
    float deltas_inv_scale,
    int32_t n_blocks,
    int32_t keep,
    int32_t pin_blocks,
    float* out_scores,
    int32_t* out_ids,
    cudaStream_t stream
) {
    if (n_blocks <= 0 || keep <= 0 || !base_scores || !out_scores || !out_ids) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    qsa_select_blocks_arch7_test_kernel<<<1, 256, 0, stream>>>(
        base_scores, gdn_block_drift, deltas_weight_cap, deltas_inv_scale,
        n_blocks, keep, pin_blocks, out_scores, out_ids
    );
    return check_cuda_arch7(cudaGetLastError());
}

}  // extern "C"
