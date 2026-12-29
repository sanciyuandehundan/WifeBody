//! P1: Strict Semigroup Multi-Timescale CfC (`h(t)`) with exact exponential ZOH flow
//! across 8 log-spaced decay bands (`0.2s .. 28800s`) and bounded convex gated jump.

use anyhow::{ensure, Result};

use crate::manifest::{NUM_BANDS, TAU_BANDS_SECS};

#[inline]
pub(crate) fn linear_add_bias(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    debug_assert_eq!(out.len(), b.len());
    debug_assert_eq!(w.len(), out.len() * in_dim);
    for (row, dst) in out.iter_mut().enumerate() {
        let row_slice = &w[row * in_dim..(row + 1) * in_dim];
        let mut acc = b[row];
        for (&wi, &xi) in row_slice.iter().zip(x.iter()) {
            acc += wi * xi;
        }
        *dst = acc;
    }
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Immutable FP32 weights for `SemigroupMultiScaleCfC` matching `.w4cm` v1 tensors:
/// `cfc.void_w [H, 4]`, `cfc.void_b [H]`, `cfc.gate_w [H, J]`, `cfc.gate_b [H]`,
/// `cfc.cand_w [H, J]`, `cfc.cand_b [H]`.
#[derive(Debug, Clone)]
pub struct MsCfcWeights {
    pub hidden_dim: usize,
    pub jump_input_dim: usize,
    pub tau_vec: Vec<f32>,
    pub void_w: Vec<f32>,
    pub void_b: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub gate_b: Vec<f32>,
    pub cand_w: Vec<f32>,
    pub cand_b: Vec<f32>,
}

impl MsCfcWeights {
    pub fn build_tau_vec(hidden_dim: usize, tau_bands: [f32; NUM_BANDS]) -> Result<Vec<f32>> {
        ensure!(
            hidden_dim > 0 && hidden_dim % NUM_BANDS == 0,
            "hidden_dim {hidden_dim} must be positive and divisible by {NUM_BANDS}"
        );
        let band_w = hidden_dim / NUM_BANDS;
        let mut tau_vec = Vec::with_capacity(hidden_dim);
        for t in tau_bands {
            ensure!(t.is_finite() && t > 0.0, "tau band must be positive finite");
            for _ in 0..band_w {
                tau_vec.push(t);
            }
        }
        Ok(tau_vec)
    }

    pub fn validate(&self) -> Result<()> {
        let h = self.hidden_dim;
        let j = self.jump_input_dim;
        ensure!(h > 0 && h % NUM_BANDS == 0, "invalid hidden_dim {h}");
        ensure!(
            self.tau_vec.len() == h && self.tau_vec.iter().all(|v| v.is_finite() && *v > 0.0),
            "tau_vec invalid"
        );
        ensure!(
            self.void_w.len() == h * 4 && self.void_b.len() == h,
            "cfc.void shape mismatch"
        );
        ensure!(
            self.gate_w.len() == h * j && self.gate_b.len() == h,
            "cfc.gate shape mismatch"
        );
        ensure!(
            self.cand_w.len() == h * j && self.cand_b.len() == h,
            "cfc.cand shape mismatch"
        );
        let all_finite = self.void_w.iter().all(|v| v.is_finite())
            && self.void_b.iter().all(|v| v.is_finite())
            && self.gate_w.iter().all(|v| v.is_finite())
            && self.gate_b.iter().all(|v| v.is_finite())
            && self.cand_w.iter().all(|v| v.is_finite())
            && self.cand_b.iter().all(|v| v.is_finite());
        ensure!(all_finite, "cfc weights contain non-finite FP32 value");
        Ok(())
    }

    /// Zero-allocation exact semigroup autonomous flow using `expm1` to eliminate
    /// float32 cancellation when `dt << tau`:
    /// `decay = -(-dt / tau[i]).exp_m1(); h_pre[i] = h[i] + decay * (h_eq[i] - h[i])`.
    pub fn flow_into(&self, h: &[f32], dt: f32, u_void: &[f32; 4], out: &mut [f32]) {
        let dt_c = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        linear_add_bias(&self.void_w, &self.void_b, u_void, out);
        for i in 0..self.hidden_dim {
            let decay = -(-dt_c / self.tau_vec[i]).exp_m1();
            let h_eq = out[i].tanh();
            out[i] = h[i] + decay * (h_eq - h[i]);
        }
    }

    /// Zero-allocation bounded convex gated jump (strict identity when `has_obs <= 0.0` or non-finite):
    /// `h_post = h_pre + (clamp(has_obs, 0, 1) * sigmoid(gate)) * (tanh(cand) - h_pre)`.
    pub fn jump_into(
        &self,
        h_pre: &[f32],
        jump_in: &[f32],
        has_obs: f32,
        scratch_gate: &mut [f32],
        out: &mut [f32],
    ) {
        let mask = if has_obs.is_finite() && has_obs > 0.0 {
            has_obs.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if mask == 0.0 {
            out.copy_from_slice(h_pre);
            return;
        }
        linear_add_bias(&self.gate_w, &self.gate_b, jump_in, scratch_gate);
        linear_add_bias(&self.cand_w, &self.cand_b, jump_in, out);
        for i in 0..self.hidden_dim {
            let z = sigmoid(scratch_gate[i]);
            let cand = out[i].tanh();
            out[i] = h_pre[i] + (mask * z) * (cand - h_pre[i]);
        }
    }

    pub fn zero_initialized(hidden_dim: usize, jump_input_dim: usize) -> Result<Self> {
        let tau_vec = Self::build_tau_vec(hidden_dim, TAU_BANDS_SECS)?;
        Ok(Self {
            hidden_dim,
            jump_input_dim,
            tau_vec,
            void_w: vec![0.0; hidden_dim * 4],
            void_b: vec![0.0; hidden_dim],
            gate_w: vec![0.0; hidden_dim * jump_input_dim],
            gate_b: vec![0.0; hidden_dim],
            cand_w: vec![0.0; hidden_dim * jump_input_dim],
            cand_b: vec![0.0; hidden_dim],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ms_cfc_flow_satisfies_exact_semigroup_invariant() {
        let h_dim = 32;
        let mut w = MsCfcWeights::zero_initialized(h_dim, 85).unwrap();
        for i in 0..w.void_w.len() {
            w.void_w[i] = ((i % 13) as f32 - 6.0) * 0.09;
        }
        for i in 0..h_dim {
            w.void_b[i] = ((i % 7) as f32 - 3.0) * 0.12;
        }
        let h0: Vec<f32> = (0..h_dim).map(|i| ((i as f32) * 0.17).sin() * 0.8).collect();
        let u_void = [0.42f32, 0.65, 0.18, 0.31];

        let mut h_mid = vec![0.0f32; h_dim];
        let mut h_split = vec![0.0f32; h_dim];
        let mut h_direct = vec![0.0f32; h_dim];

        w.flow_into(&h0, 1.75, &u_void, &mut h_mid);
        w.flow_into(&h_mid, 12.25, &u_void, &mut h_split);
        w.flow_into(&h0, 14.0, &u_void, &mut h_direct);

        let max_err = h_split
            .iter()
            .zip(h_direct.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "semigroup violation max_err={max_err}");
    }

    #[test]
    fn ms_cfc_jump_is_strict_identity_on_zero_input() {
        let h_dim = 32;
        let w = MsCfcWeights::zero_initialized(h_dim, 85).unwrap();
        let h_pre: Vec<f32> = (0..h_dim).map(|i| (i as f32) * 0.01 - 0.15).collect();
        let jump_in = vec![1.0f32; 85];
        let mut gate = vec![0.0f32; h_dim];
        let mut out = vec![0.0f32; h_dim];
        w.jump_into(&h_pre, &jump_in, 0.0, &mut gate, &mut out);
        assert_eq!(out, h_pre);

        // NaN, +Inf, -Inf, and >1.0 has_obs must never poison state or break [-1, 1] convexity.
        for bad in [f32::NAN, f32::NEG_INFINITY, -2.0] {
            w.jump_into(&h_pre, &jump_in, bad, &mut gate, &mut out);
            assert_eq!(out, h_pre, "non-positive/NaN has_obs={bad} must be strict identity");
        }
        w.jump_into(&h_pre, &jump_in, f32::INFINITY, &mut gate, &mut out);
        assert_eq!(out, h_pre, "+Inf has_obs must fail closed to identity");
        w.jump_into(&h_pre, &jump_in, 5.0, &mut gate, &mut out);
        assert!(out.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }
}
