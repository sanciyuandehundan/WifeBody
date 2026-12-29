//! P3: Stabilized multi-head continuous-time Flow-Then-Jump Delta-Rule Fast Weights (`M_t`).
//!
//! Guarantees (`.w4cm` v2):
//! - Flow first: exact continuous exponential decay `M_pre = exp(-max(dt, 0) / tau_mem_h) * M_prev`.
//! - Read from decayed memory `r_t = M_pre @ q_hat`, `fw_conf = ||r_flat||_2 / sqrt(Nh)`.
//! - Event-triggered write gate WITHOUT `lambda` attenuation: `eta_t = sigmoid(eta_logits) * obs_f` in `[0, 1]`.
//! - Delta-rule update on `M_pre`: `M_post = M_pre + eta_t * (v_t - M_pre @ k_hat) @ k_hat^T`,
//!   zero write on silent steps (`has_obs == 0.0` -> pure decay).
//! - Strict per-head Frobenius bound `||M_h||_F <= max_fro = 4.0 * sqrt(V)`.
//! - Explicit epoch-scoped reset on character/session switch.

use anyhow::{ensure, Result};

use crate::cfc::{linear_add_bias, sigmoid};

pub const DEFAULT_V_MAX: f32 = 1.0;
pub const DEFAULT_FRO_CLIP_SCALE: f32 = 4.0;
pub const L2_NORM_EPS: f32 = 1e-6;
pub const FRO_NORM_EPS: f32 = 1e-8;

#[inline]
fn normalize_l2_in_place(v: &mut [f32]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    let denom = sq.sqrt().max(L2_NORM_EPS);
    let inv = 1.0 / denom;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Immutable FP32 weights matching `.w4cm` v2 tensors:
/// `fw.tau_mem [Nh]`, `fw.q_w/b [Nh*K, 2H]`, `fw.k_w/b [Nh*K, 2H]`,
/// `fw.v_w/b [Nh*V, 2H]`, `fw.eta_w/b [Nh, H+Nh+4]`, `fw.out_w/b [D_fw, Nh*V]`.
#[derive(Debug, Clone)]
pub struct FastWeightsWeights {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub key_dim: usize,
    pub val_dim: usize,
    pub out_dim: usize,
    pub v_max: f32,
    pub max_fro: f32,
    pub tau_mem: Vec<f32>,
    pub q_w: Vec<f32>,
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub k_b: Vec<f32>,
    pub v_w: Vec<f32>,
    pub v_b: Vec<f32>,
    pub eta_w: Vec<f32>,
    pub eta_b: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
}

impl FastWeightsWeights {
    pub fn validate(&self) -> Result<()> {
        let h = self.hidden_dim;
        let nh = self.num_heads;
        let k = self.key_dim;
        let v = self.val_dim;
        let d_out = self.out_dim;
        ensure!(h > 0 && nh > 0 && k > 0 && v > 0 && d_out > 0, "fw dims must be positive");
        ensure!(self.tau_mem.len() == nh && self.tau_mem.iter().all(|&t| t.is_finite() && t > 0.0), "fw.tau_mem invalid");
        ensure!(self.q_w.len() == nh * k * 2 * h && self.q_b.len() == nh * k, "fw.q shape mismatch");
        ensure!(self.k_w.len() == nh * k * 2 * h && self.k_b.len() == nh * k, "fw.k shape mismatch");
        ensure!(self.v_w.len() == nh * v * 2 * h && self.v_b.len() == nh * v, "fw.v shape mismatch");
        let eta_in = h + nh + 4;
        ensure!(self.eta_w.len() == nh * eta_in && self.eta_b.len() == nh, "fw.eta shape mismatch");
        ensure!(self.out_w.len() == d_out * nh * v && self.out_b.len() == d_out, "fw.out shape mismatch");
        ensure!(
            self.v_max.is_finite() && self.v_max > 0.0 && self.max_fro.is_finite() && self.max_fro > 0.0,
            "fw scalar bounds must be finite positive"
        );
        let all_finite = self.q_w.iter().all(|x| x.is_finite())
            && self.q_b.iter().all(|x| x.is_finite())
            && self.k_w.iter().all(|x| x.is_finite())
            && self.k_b.iter().all(|x| x.is_finite())
            && self.v_w.iter().all(|x| x.is_finite())
            && self.v_b.iter().all(|x| x.is_finite())
            && self.eta_w.iter().all(|x| x.is_finite())
            && self.eta_b.iter().all(|x| x.is_finite())
            && self.out_w.iter().all(|x| x.is_finite())
            && self.out_b.iter().all(|x| x.is_finite());
        ensure!(all_finite, "fw weights contain non-finite FP32 value");
        Ok(())
    }

    pub fn zero_initialized(
        hidden_dim: usize,
        num_heads: usize,
        key_dim: usize,
        val_dim: usize,
        out_dim: usize,
    ) -> Self {
        let mut tau_mem = Vec::with_capacity(num_heads);
        let log_min = 30.0f32.ln();
        let log_max = 7200.0f32.ln();
        for h_idx in 0..num_heads {
            let t = if num_heads <= 1 {
                30.0
            } else {
                let frac = h_idx as f32 / (num_heads - 1) as f32;
                (log_min + frac * (log_max - log_min)).exp()
            };
            tau_mem.push(t);
        }
        let eta_in = hidden_dim + num_heads + 4;
        Self {
            hidden_dim,
            num_heads,
            key_dim,
            val_dim,
            out_dim,
            v_max: DEFAULT_V_MAX,
            max_fro: DEFAULT_FRO_CLIP_SCALE * (val_dim as f32).sqrt(),
            tau_mem,
            q_w: vec![0.0; num_heads * key_dim * 2 * hidden_dim],
            q_b: vec![0.0; num_heads * key_dim],
            k_w: vec![0.0; num_heads * key_dim * 2 * hidden_dim],
            k_b: vec![0.0; num_heads * key_dim],
            v_w: vec![0.0; num_heads * val_dim * 2 * hidden_dim],
            v_b: vec![0.0; num_heads * val_dim],
            eta_w: vec![0.0; num_heads * eta_in],
            eta_b: vec![0.0; num_heads],
            out_w: vec![0.0; out_dim * num_heads * val_dim],
            out_b: vec![0.0; out_dim],
        }
    }
}

/// Preallocated scratch buffers so `read` and `write` perform zero heap allocations at 20Hz.
#[derive(Debug, Clone)]
pub struct FastWeightsScratch {
    pub qkv_in: Vec<f32>,   // [2H]
    pub q_buf: Vec<f32>,    // [Nh * K]
    pub r_buf: Vec<f32>,    // [Nh * V]
    pub k_buf: Vec<f32>,    // [Nh * K]
    pub v_buf: Vec<f32>,    // [Nh * V]
    pub err_buf: Vec<f32>,  // [Nh * V]
    pub err_norm: Vec<f32>, // [Nh]
    pub eta_in: Vec<f32>,   // [H + Nh + 4]
    pub eta_out: Vec<f32>,  // [Nh]
}

impl FastWeightsScratch {
    pub fn new(w: &FastWeightsWeights) -> Self {
        Self {
            qkv_in: vec![0.0; 2 * w.hidden_dim],
            q_buf: vec![0.0; w.num_heads * w.key_dim],
            r_buf: vec![0.0; w.num_heads * w.val_dim],
            k_buf: vec![0.0; w.num_heads * w.key_dim],
            v_buf: vec![0.0; w.num_heads * w.val_dim],
            err_buf: vec![0.0; w.num_heads * w.val_dim],
            err_norm: vec![0.0; w.num_heads],
            eta_in: vec![0.0; w.hidden_dim + w.num_heads + 4],
            eta_out: vec![0.0; w.num_heads],
        }
    }
}

/// Mutable per-character/session fast-weight associative state `M_t` (`[Nh, V, K]`).
#[derive(Debug, Clone)]
pub struct FastWeightsState {
    pub epoch: u64,
    pub num_heads: usize,
    pub val_dim: usize,
    pub key_dim: usize,
    pub matrices: Vec<f32>,
    pub peak_surprise: f32,
    pub last_confidence: f32,
    pub write_steps: u64,
}

impl FastWeightsState {
    pub fn new(epoch: u64, num_heads: usize, val_dim: usize, key_dim: usize) -> Self {
        Self {
            epoch,
            num_heads,
            val_dim,
            key_dim,
            matrices: vec![0.0; num_heads * val_dim * key_dim],
            peak_surprise: 0.0,
            last_confidence: 0.0,
            write_steps: 0,
        }
    }

    pub fn reset_for_epoch(&mut self, next_epoch: u64) {
        self.epoch = next_epoch;
        self.matrices.fill(0.0);
        self.peak_surprise = 0.0;
        self.last_confidence = 0.0;
        self.write_steps = 0;
    }

    pub fn head_frobenius_norm(&self, head: usize) -> f32 {
        let stride = self.val_dim * self.key_dim;
        let sl = &self.matrices[head * stride..(head + 1) * stride];
        let sq: f32 = sl.iter().map(|&v| v * v).sum();
        sq.sqrt()
    }

    pub fn total_frobenius_norm(&self) -> f32 {
        let sq: f32 = self.matrices.iter().map(|&v| v * v).sum();
        sq.sqrt()
    }

    pub fn active_head_count(&self) -> u32 {
        let mut count = 0u32;
        for h in 0..self.num_heads {
            if self.head_frobenius_norm(h) > 1e-4 {
                count += 1;
            }
        }
        count
    }
}

/// Inputs for `FastWeightsWeights::write` (bundled to obey `<=5` non-self params).
pub struct FastWeightWriteInput<'a> {
    pub h_post: &'a [f32],
    pub x_enc: &'a [f32],
    pub u_void: &'a [f32; 4],
    pub dt: f32,
    pub has_obs: f32,
}

impl FastWeightsWeights {
    /// Flow step (before read and jump): exact continuous exponential decay
    /// `M_pre = exp(-max(dt, 0) / tau_mem_h) * M_prev`.
    pub fn decay_in_place(&self, state: &mut FastWeightsState, dt: f32) {
        let dt_c = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        if dt_c == 0.0 {
            return;
        }
        let stride = self.val_dim * self.key_dim;
        for head in 0..self.num_heads {
            let lam = (-dt_c / self.tau_mem[head]).exp();
            let m_head = &mut state.matrices[head * stride..(head + 1) * stride];
            for v in m_head.iter_mut() {
                *v *= lam;
            }
        }
    }

    /// Query decayed `M_pre` with L2-normalized per-head keys BEFORE jump.
    /// Writes `out_readout[D_fw]` and returns retrieval `confidence = ||r_flat||_2 / sqrt(Nh)`.
    pub fn read_into(
        &self,
        state: &mut FastWeightsState,
        h_pre: &[f32],
        x_enc: &[f32],
        scratch: &mut FastWeightsScratch,
        out_readout: &mut [f32],
    ) -> f32 {
        let h = self.hidden_dim;
        scratch.qkv_in[..h].copy_from_slice(h_pre);
        scratch.qkv_in[h..].copy_from_slice(x_enc);
        linear_add_bias(&self.q_w, &self.q_b, &scratch.qkv_in, &mut scratch.q_buf);

        let k_dim = self.key_dim;
        let v_dim = self.val_dim;
        let stride = v_dim * k_dim;
        let mut r_sq_sum = 0.0f32;

        for head in 0..self.num_heads {
            let qh = &mut scratch.q_buf[head * k_dim..(head + 1) * k_dim];
            normalize_l2_in_place(qh);
            let m_head = &state.matrices[head * stride..(head + 1) * stride];
            let rh = &mut scratch.r_buf[head * v_dim..(head + 1) * v_dim];
            for row in 0..v_dim {
                let m_row = &m_head[row * k_dim..(row + 1) * k_dim];
                let mut acc = 0.0f32;
                for (&mv, &qv) in m_row.iter().zip(qh.iter()) {
                    acc += mv * qv;
                }
                rh[row] = acc;
                r_sq_sum += acc * acc;
            }
        }

        let conf = r_sq_sum.sqrt() / (self.num_heads as f32).sqrt();
        state.last_confidence = conf;
        linear_add_bias(&self.out_w, &self.out_b, &scratch.r_buf, out_readout);
        conf
    }

    /// Event-triggered Delta-Rule write on ALREADY-decayed `M_pre` (Flow-Then-Jump step 4):
    /// `eta_t = sigmoid(W_eta [h_post, err_norm, u_void]) * has_obs` (zero `lam` attenuation),
    /// `M_post = soft_fro_clip(M_pre + eta_t * (v_t - M_pre @ k_hat) @ k_hat^T)`.
    /// Returns mean prediction-error surprise scalar across heads.
    pub fn write_decayed(
        &self,
        state: &mut FastWeightsState,
        input: &FastWeightWriteInput<'_>,
        scratch: &mut FastWeightsScratch,
    ) -> f32 {
        let has_obs = if input.has_obs.is_finite() && input.has_obs > 0.0 {
            input.has_obs.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let h = self.hidden_dim;
        let nh = self.num_heads;
        let k_dim = self.key_dim;
        let v_dim = self.val_dim;
        let stride = v_dim * k_dim;

        // Prepare k_hat, v_t, pred_v = M_pre @ k_hat, err, err_norm.
        scratch.qkv_in[..h].copy_from_slice(input.h_post);
        scratch.qkv_in[h..].copy_from_slice(input.x_enc);
        linear_add_bias(&self.k_w, &self.k_b, &scratch.qkv_in, &mut scratch.k_buf);
        linear_add_bias(&self.v_w, &self.v_b, &scratch.qkv_in, &mut scratch.v_buf);

        let mut mean_err_norm = 0.0f32;
        for head in 0..nh {
            let kh = &mut scratch.k_buf[head * k_dim..(head + 1) * k_dim];
            normalize_l2_in_place(kh);
            let vh = &mut scratch.v_buf[head * v_dim..(head + 1) * v_dim];
            let eh = &mut scratch.err_buf[head * v_dim..(head + 1) * v_dim];
            let m_head = &state.matrices[head * stride..(head + 1) * stride];
            let mut sq = 0.0f32;
            for row in 0..v_dim {
                let target_v = self.v_max * vh[row].tanh();
                vh[row] = target_v;
                let m_row = &m_head[row * k_dim..(row + 1) * k_dim];
                let mut pred = 0.0f32;
                for (&mv, &kv) in m_row.iter().zip(kh.iter()) {
                    pred += mv * kv;
                }
                let e = target_v - pred;
                eh[row] = e;
                sq += e * e;
            }
            let en = sq.sqrt();
            scratch.err_norm[head] = en;
            mean_err_norm += en;
        }
        mean_err_norm /= nh as f32;

        // Event-triggered write gate WITHOUT lam attenuation: eta_h = sigmoid(...) * has_obs.
        scratch.eta_in[..h].copy_from_slice(input.h_post);
        scratch.eta_in[h..h + nh].copy_from_slice(&scratch.err_norm);
        scratch.eta_in[h + nh..h + nh + 4].copy_from_slice(input.u_void);
        linear_add_bias(&self.eta_w, &self.eta_b, &scratch.eta_in, &mut scratch.eta_out);

        for head in 0..nh {
            let eta = sigmoid(scratch.eta_out[head]) * has_obs;
            let kh = &scratch.k_buf[head * k_dim..(head + 1) * k_dim];
            let eh = &scratch.err_buf[head * v_dim..(head + 1) * v_dim];
            let m_head = &mut state.matrices[head * stride..(head + 1) * stride];

            let mut fro_sq = 0.0f32;
            for row in 0..v_dim {
                let e_scaled = eta * eh[row];
                let m_row = &mut m_head[row * k_dim..(row + 1) * k_dim];
                for col in 0..k_dim {
                    let val = m_row[col] + e_scaled * kh[col];
                    m_row[col] = val;
                    fro_sq += val * val;
                }
            }
            let fro = fro_sq.sqrt();
            let scale = (self.max_fro / (fro + FRO_NORM_EPS)).min(1.0);
            if scale < 1.0 {
                for v in m_head.iter_mut() {
                    *v *= scale;
                }
            }
        }

        if has_obs > 0.0 {
            state.write_steps = state.write_steps.saturating_add(1);
            let norm_surprise = (mean_err_norm / (v_dim as f32).sqrt().max(1.0)).clamp(0.0, 1.0);
            if norm_surprise > state.peak_surprise {
                state.peak_surprise = norm_surprise;
            }
        }

        mean_err_norm
    }

    /// Combined standalone Flow-Then-Jump decay + write helper (decays by `input.dt`, then writes).
    /// Callers using `decay_in_place` before `read_into` should invoke `write_decayed` directly.
    pub fn write(
        &self,
        state: &mut FastWeightsState,
        input: &FastWeightWriteInput<'_>,
        scratch: &mut FastWeightsScratch,
    ) -> f32 {
        self.decay_in_place(state, input.dt);
        self.write_decayed(state, input, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_weights_obey_zero_write_on_silence_frobenius_cap_and_epoch_reset() {
        let mut w = FastWeightsWeights::zero_initialized(16, 4, 8, 8, 16);
        // Set non-zero projections to stress write and Frobenius soft-clip.
        for i in 0..w.k_w.len() {
            w.k_w[i] = ((i % 7) as f32 - 3.0) * 0.4;
        }
        for i in 0..w.v_w.len() {
            w.v_w[i] = ((i % 5) as f32 - 2.0) * 1.5;
        }
        w.eta_b.fill(3.0);
        w.max_fro = 1.5;

        let mut st = FastWeightsState::new(1, 4, 8, 8);
        let mut sc = FastWeightsScratch::new(&w);
        let h_post = vec![0.5f32; 16];
        let x_enc = vec![0.8f32; 16];
        let u_void = [0.2f32; 4];

        // 1. Silent step on zero matrix must remain identically zero (zero write).
        let _ = w.write(
            &mut st,
            &FastWeightWriteInput {
                h_post: &h_post,
                x_enc: &x_enc,
                u_void: &u_void,
                dt: 1.0,
                has_obs: 0.0,
            },
            &mut sc,
        );
        assert_eq!(st.total_frobenius_norm(), 0.0);
        assert_eq!(st.write_steps, 0);

        // 2. Repeated active writes must stay strictly within per-head Frobenius bound.
        for _ in 0..50 {
            let _ = w.write(
                &mut st,
                &FastWeightWriteInput {
                    h_post: &h_post,
                    x_enc: &x_enc,
                    u_void: &u_void,
                    dt: 0.05,
                    has_obs: 1.0,
                },
                &mut sc,
            );
            for head in 0..4 {
                assert!(
                    st.head_frobenius_norm(head) <= w.max_fro + 1e-5,
                    "head {head} Frobenius norm exceeded cap"
                );
            }
        }
        assert!(st.total_frobenius_norm() > 0.0);

        // 3. Silent decay strictly shrinks matrix norm without writing.
        let before = st.total_frobenius_norm();
        let _ = w.write(
            &mut st,
            &FastWeightWriteInput {
                h_post: &h_post,
                x_enc: &x_enc,
                u_void: &u_void,
                dt: 60.0,
                has_obs: 0.0,
            },
            &mut sc,
        );
        assert!(st.total_frobenius_norm() < before);

        // 4. Epoch reset clears M_t completely.
        st.reset_for_epoch(2);
        assert_eq!(st.epoch, 2);
        assert_eq!(st.total_frobenius_norm(), 0.0);
        assert_eq!(st.write_steps, 0);
    }

    #[test]
    fn flow_then_jump_eliminates_post_silence_write_starvation() {
        let mut w = FastWeightsWeights::zero_initialized(16, 4, 8, 8, 16);
        for i in 0..w.k_w.len() {
            w.k_w[i] = ((i % 7) as f32 - 3.0) * 0.25;
        }
        for i in 0..w.v_w.len() {
            w.v_w[i] = ((i % 5) as f32 - 2.0) * 0.8;
        }
        for i in 0..w.q_w.len() {
            w.q_w[i] = ((i % 11) as f32 - 5.0) * 0.2;
        }
        w.eta_b.fill(1.5);

        let h_post = vec![0.35f32; 16];
        let x_enc = vec![-0.45f32; 16];
        let u_void = [0.2f32, 0.5, 0.1, 0.6];

        // Prime both states identically with an initial observation.
        let mut st_direct = FastWeightsState::new(1, 4, 8, 8);
        let mut sc_direct = FastWeightsScratch::new(&w);
        let _ = w.write(
            &mut st_direct,
            &FastWeightWriteInput {
                h_post: &h_post,
                x_enc: &x_enc,
                u_void: &u_void,
                dt: 0.05,
                has_obs: 1.0,
            },
            &mut sc_direct,
        );
        let mut st_split = st_direct.clone();
        let mut sc_split = FastWeightsScratch::new(&w);

        // Path A: single (dt=600s, obs=1) arrival after 10 minutes of silence.
        let h_new = vec![-0.6f32; 16];
        let x_new = vec![0.7f32; 16];
        let _ = w.write(
            &mut st_direct,
            &FastWeightWriteInput {
                h_post: &h_new,
                x_enc: &x_new,
                u_void: &u_void,
                dt: 600.0,
                has_obs: 1.0,
            },
            &mut sc_direct,
        );

        // Path B: (dt=600s, obs=0) silence followed immediately by (dt=0s, obs=1) arrival.
        let _ = w.write(
            &mut st_split,
            &FastWeightWriteInput {
                h_post: &h_new,
                x_enc: &x_new,
                u_void: &u_void,
                dt: 600.0,
                has_obs: 0.0,
            },
            &mut sc_split,
        );
        let _ = w.write(
            &mut st_split,
            &FastWeightWriteInput {
                h_post: &h_new,
                x_enc: &x_new,
                u_void: &u_void,
                dt: 0.0,
                has_obs: 1.0,
            },
            &mut sc_split,
        );

        let max_err = st_direct
            .matrices
            .iter()
            .zip(st_split.matrices.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "Flow-Then-Jump (dt=600,obs=1) vs (dt=600,obs=0)+(dt=0,obs=1) diverged: max_err={max_err}"
        );
        // Fast head 0 (tau_mem=30s) has exp(-600/30) ~ 2e-9, yet MUST still write strongly!
        assert!(
            st_direct.head_frobenius_norm(0) > 0.5,
            "head 0 starved after 600s silence: fro={}",
            st_direct.head_frobenius_norm(0)
        );
    }
}
