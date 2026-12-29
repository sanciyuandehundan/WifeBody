//! P2: 16-bin closed-form piecewise-constant Hazard/Survival time intuition with
//! exact cumulative hazard `Lambda(t)` and 4D zero-input void-drive feedback `u_void(t)`.

use anyhow::{ensure, Result};

use crate::cfc::{linear_add_bias, silu, softplus};
use crate::manifest::{HAZARD_BINS, HAZARD_BIN_EDGES_SECS, HAZARD_EDGE_COUNT};

pub const DEFAULT_MIN_HAZARD_RATE: f32 = 1e-6;
pub const INITIAL_NEUTRAL_HAZARD_RATE: f32 = 1.0 / 300.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HazardStepOutput {
    pub u_void: [f32; 4],
    pub cum_hazard: f32,
    pub survival_prob: f32,
    pub wait_elapsed_secs: f32,
    pub d_cum_hazard: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HazardState {
    pub wait_elapsed_secs: f32,
    pub hazard_rates: [f32; HAZARD_BINS],
}

impl Default for HazardState {
    fn default() -> Self {
        Self {
            wait_elapsed_secs: 0.0,
            hazard_rates: [INITIAL_NEUTRAL_HAZARD_RATE; HAZARD_BINS],
        }
    }
}

/// Immutable FP32 weights matching `.w4cm` v1 tensors:
/// `haz.w1 [D_haz, H]`, `haz.b1 [D_haz]`, `haz.w2 [16, D_haz]`, `haz.b2 [16]`.
#[derive(Debug, Clone)]
pub struct HazardHeadWeights {
    pub hidden_dim: usize,
    pub haz_hidden_dim: usize,
    pub min_rate: f32,
    pub edges: [f32; HAZARD_EDGE_COUNT],
    pub widths: [f32; HAZARD_BINS],
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl HazardHeadWeights {
    pub fn new(
        hidden_dim: usize,
        haz_hidden_dim: usize,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
    ) -> Result<Self> {
        ensure!(hidden_dim > 0 && haz_hidden_dim > 0, "hazard dims must be positive");
        ensure!(
            w1.len() == haz_hidden_dim * hidden_dim && b1.len() == haz_hidden_dim,
            "haz.w1/b1 shape mismatch"
        );
        ensure!(
            w2.len() == HAZARD_BINS * haz_hidden_dim && b2.len() == HAZARD_BINS,
            "haz.w2/b2 shape mismatch"
        );
        let edges = HAZARD_BIN_EDGES_SECS;
        let mut widths = [0.0f32; HAZARD_BINS];
        for j in 0..HAZARD_BINS {
            widths[j] = edges[j + 1] - edges[j];
        }
        Ok(Self {
            hidden_dim,
            haz_hidden_dim,
            min_rate: DEFAULT_MIN_HAZARD_RATE,
            edges,
            widths,
            w1,
            b1,
            w2,
            b2,
        })
    }

    /// Exact closed-form cumulative hazard `Lambda(t) = integral_0^t gamma(u) du`.
    /// First 15 bins are bounded by bin width; bin 15 extends as an open tail.
    #[inline]
    pub fn cumulative_hazard(&self, rates: &[f32; HAZARD_BINS], elapsed_sec: f32) -> f32 {
        let t = if elapsed_sec.is_finite() && elapsed_sec > 0.0 {
            elapsed_sec
        } else {
            0.0
        };
        let mut sum = 0.0f32;
        for j in 0..(HAZARD_BINS - 1) {
            let ov = (t - self.edges[j]).clamp(0.0, self.widths[j]);
            sum += rates[j] * ov;
        }
        let last = HAZARD_BINS - 1;
        let tail_ov = (t - self.edges[last]).max(0.0);
        sum += rates[last] * tail_ov;
        sum
    }

    /// Advance elapsed wait timer by `dt` and emit 4D void-drive vector `u_void(t)`:
    /// `[tanh(Lambda/4), 1 - S(t), tanh(dLambda), ln(1 + wait_now) * 0.1]`.
    pub fn compute_void_drive(&self, state: &HazardState, dt: f32) -> HazardStepOutput {
        let dt_c = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        let wait_prev = state.wait_elapsed_secs;
        let wait_now = wait_prev + dt_c;
        let lam_prev = self.cumulative_hazard(&state.hazard_rates, wait_prev);
        let lam_now = self.cumulative_hazard(&state.hazard_rates, wait_now);
        let d_lam = (lam_now - lam_prev).max(0.0);
        let surv_now = (-lam_now.min(40.0)).exp();
        let u_void = [
            (lam_now * 0.25).tanh(),
            1.0 - surv_now,
            d_lam.tanh(),
            wait_now.ln_1p() * 0.1,
        ];
        HazardStepOutput {
            u_void,
            cum_hazard: lam_now,
            survival_prob: surv_now,
            wait_elapsed_secs: wait_now,
            d_cum_hazard: d_lam,
        }
    }

    /// Predict strictly positive per-bin hazard rates `softplus(w2(silu(w1(h)))) + min_rate`.
    pub fn predict_rates_into(
        &self,
        h_post: &[f32],
        scratch_hid: &mut [f32],
        out_rates: &mut [f32; HAZARD_BINS],
    ) {
        linear_add_bias(&self.w1, &self.b1, h_post, scratch_hid);
        for v in scratch_hid.iter_mut() {
            *v = silu(*v);
        }
        linear_add_bias(&self.w2, &self.b2, scratch_hid, out_rates);
        for r in out_rates.iter_mut() {
            *r = softplus(*r) + self.min_rate;
        }
    }

    /// Update hazard state after jump: reset wait timer & refresh rates when `event_reset > 0.5`.
    pub fn update_state(
        &self,
        state: &mut HazardState,
        wait_now: f32,
        h_post: &[f32],
        event_reset: f32,
        scratch_hid: &mut [f32],
    ) {
        if event_reset > 0.5 {
            let mut next_rates = [0.0f32; HAZARD_BINS];
            self.predict_rates_into(h_post, scratch_hid, &mut next_rates);
            state.wait_elapsed_secs = 0.0;
            state.hazard_rates = next_rates;
        } else {
            state.wait_elapsed_secs = wait_now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_input_hazard_rises_under_expectation_and_stays_calm_under_farewell() {
        let hw = HazardHeadWeights::new(
            16,
            8,
            vec![0.0; 8 * 16],
            vec![0.0; 8],
            vec![0.0; HAZARD_BINS * 8],
            vec![0.0; HAZARD_BINS],
        )
        .unwrap();

        // Expected reply within seconds (high rate) vs farewell/sleep (tiny rate).
        let mut active_state = HazardState {
            wait_elapsed_secs: 0.0,
            hazard_rates: [0.25; HAZARD_BINS],
        };
        let mut farewell_state = HazardState {
            wait_elapsed_secs: 0.0,
            hazard_rates: [1e-4; HAZARD_BINS],
        };

        let out_active = hw.compute_void_drive(&active_state, 10.0);
        let out_farewell = hw.compute_void_drive(&farewell_state, 10.0);
        assert!(
            out_active.u_void[1] > 0.90,
            "unexpected silence must raise non-occurrence probability (1-S), got {}",
            out_active.u_void[1]
        );
        assert!(
            out_farewell.u_void[1] < 0.01,
            "farewell silence must stay calm, got {}",
            out_farewell.u_void[1]
        );

        // Cumulative hazard is strictly additive across irregular splits.
        let mut split_state = active_state;
        let s1 = hw.compute_void_drive(&split_state, 3.2);
        split_state.wait_elapsed_secs = s1.wait_elapsed_secs;
        let s2 = hw.compute_void_drive(&split_state, 6.8);
        assert!((s2.cum_hazard - out_active.cum_hazard).abs() < 1e-5);
        let _ = &mut active_state;
        let _ = &mut farewell_state;
    }
}
