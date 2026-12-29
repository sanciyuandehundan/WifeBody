//! P2: 16-bin closed-form piecewise-constant Hazard/Survival time intuition with
//! exact cumulative hazard `Lambda(t)` and 4D zero-input void-drive feedback `u_void(t)`.

use anyhow::{ensure, Result};

use crate::cfc::{linear_add_bias, silu, softplus};
use crate::manifest::{HAZARD_BINS, HAZARD_BIN_EDGES_SECS, HAZARD_EDGE_COUNT};

pub const DEFAULT_MIN_HAZARD_RATE: f32 = 1e-6;
pub const INITIAL_NEUTRAL_HAZARD_RATE: f32 = 1.0 / 300.0;
pub const MAX_WAIT_ELAPSED_SECS: f32 = 1e9;

/// Typed parameter bundle for `HazardHeadWeights::new` (strictly `<= 5` non-self params).
#[derive(Debug, Clone)]
pub struct HazardHeadParams {
    pub hidden_dim: usize,
    pub haz_hidden_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HazardStepOutput {
    pub u_void: [f32; 4],
    pub cum_hazard: f32,
    pub survival_prob: f32,
    pub wait_elapsed_secs: f32,
    pub d_cum_hazard: f32,
    pub inst_hazard_rate: f32,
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

/// Immutable FP32 weights matching `.w4cm` v2 tensors:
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
    pub fn new(params: HazardHeadParams) -> Result<Self> {
        let HazardHeadParams {
            hidden_dim,
            haz_hidden_dim,
            w1,
            b1,
            w2,
            b2,
        } = params;
        ensure!(hidden_dim > 0 && haz_hidden_dim > 0, "hazard dims must be positive");
        ensure!(
            w1.len() == haz_hidden_dim * hidden_dim && b1.len() == haz_hidden_dim,
            "haz.w1/b1 shape mismatch"
        );
        ensure!(
            w2.len() == HAZARD_BINS * haz_hidden_dim && b2.len() == HAZARD_BINS,
            "haz.w2/b2 shape mismatch"
        );
        let all_finite = w1.iter().all(|v| v.is_finite())
            && b1.iter().all(|v| v.is_finite())
            && w2.iter().all(|v| v.is_finite())
            && b2.iter().all(|v| v.is_finite());
        ensure!(all_finite, "hazard weights contain non-finite FP32 value");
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
            elapsed_sec.min(MAX_WAIT_ELAPSED_SECS)
        } else {
            0.0
        };
        let mut sum = 0.0f32;
        for j in 0..(HAZARD_BINS - 1) {
            let r = if rates[j].is_finite() && rates[j] > 0.0 {
                rates[j]
            } else {
                0.0
            };
            let ov = (t - self.edges[j]).clamp(0.0, self.widths[j]);
            sum += r * ov;
        }
        let last = HAZARD_BINS - 1;
        let r_last = if rates[last].is_finite() && rates[last] > 0.0 {
            rates[last]
        } else {
            0.0
        };
        let tail_ov = (t - self.edges[last]).max(0.0);
        sum += r_last * tail_ov;
        if sum.is_finite() { sum } else { MAX_WAIT_ELAPSED_SECS }
    }

    /// Step-size-invariant instantaneous piecewise-constant hazard rate `gamma_inst(t)`.
    /// Uses half-open bins `[edges[j], edges[j+1])` for `j = 0..14` and bin 15 for `t >= 9600.0`.
    #[inline]
    pub fn instantaneous_rate(&self, rates: &[f32; HAZARD_BINS], elapsed_sec: f32) -> f32 {
        let t = if elapsed_sec.is_finite() && elapsed_sec > 0.0 {
            elapsed_sec.min(MAX_WAIT_ELAPSED_SECS)
        } else {
            0.0
        };
        let mut bin = HAZARD_BINS - 1;
        for j in 0..(HAZARD_BINS - 1) {
            if t < self.edges[j + 1] {
                bin = j;
                break;
            }
        }
        let r = rates[bin];
        if r.is_finite() && r > 0.0 { r } else { 0.0 }
    }

    /// Advance elapsed wait timer by `dt` and emit step-size-invariant 4D void-drive vector `u_void(t)`:
    /// `[tanh(Lambda/4), 1 - S(t), tanh(gamma_inst(wait_now) * 10.0), ln(1 + wait_now) * 0.1]`.
    pub fn compute_void_drive(&self, state: &HazardState, dt: f32) -> HazardStepOutput {
        let dt_c = if dt.is_finite() && dt > 0.0 {
            dt.min(MAX_WAIT_ELAPSED_SECS)
        } else {
            0.0
        };
        let wait_prev = if state.wait_elapsed_secs.is_finite() && state.wait_elapsed_secs >= 0.0 {
            state.wait_elapsed_secs.min(MAX_WAIT_ELAPSED_SECS)
        } else {
            0.0
        };
        let wait_now = (wait_prev + dt_c).min(MAX_WAIT_ELAPSED_SECS);
        let lam_prev = self.cumulative_hazard(&state.hazard_rates, wait_prev);
        let lam_now = self.cumulative_hazard(&state.hazard_rates, wait_now);
        let d_lam = (lam_now - lam_prev).max(0.0);
        let gamma_inst = self.instantaneous_rate(&state.hazard_rates, wait_now);
        let surv_now = (-lam_now.min(40.0)).exp();
        let u_void = [
            (lam_now * 0.25).tanh(),
            1.0 - surv_now,
            (gamma_inst * 10.0).tanh(),
            wait_now.ln_1p() * 0.1,
        ];
        HazardStepOutput {
            u_void,
            cum_hazard: lam_now,
            survival_prob: surv_now,
            wait_elapsed_secs: wait_now,
            d_cum_hazard: d_lam,
            inst_hazard_rate: gamma_inst,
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
        let hw = HazardHeadWeights::new(HazardHeadParams {
            hidden_dim: 16,
            haz_hidden_dim: 8,
            w1: vec![0.0; 8 * 16],
            b1: vec![0.0; 8],
            w2: vec![0.0; HAZARD_BINS * 8],
            b2: vec![0.0; HAZARD_BINS],
        })
        .unwrap();

        let active_state = HazardState {
            wait_elapsed_secs: 0.0,
            hazard_rates: [0.25; HAZARD_BINS],
        };
        let farewell_state = HazardState {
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

        let mut split_state = active_state;
        let s1 = hw.compute_void_drive(&split_state, 3.2);
        split_state.wait_elapsed_secs = s1.wait_elapsed_secs;
        let s2 = hw.compute_void_drive(&split_state, 6.8);
        assert!((s2.cum_hazard - out_active.cum_hazard).abs() < 1e-5);
        for d in 0..4 {
            assert!(
                (s2.u_void[d] - out_active.u_void[d]).abs() < 1e-6,
                "u_void[{d}] must be step-size invariant"
            );
        }

        // Verify half-open bin boundaries: 600.0 -> bin 11 ([600, 1200)), >= 9600.0 -> bin 15.
        let mut distinct = [0.0f32; HAZARD_BINS];
        for (i, slot) in distinct.iter_mut().enumerate() {
            *slot = (i as f32 + 1.0) * 0.01;
        }
        assert!((hw.instantaneous_rate(&distinct, 0.0) - distinct[0]).abs() < 1e-7);
        assert!((hw.instantaneous_rate(&distinct, 0.5) - distinct[1]).abs() < 1e-7);
        assert!((hw.instantaneous_rate(&distinct, 599.99) - distinct[10]).abs() < 1e-7);
        assert!((hw.instantaneous_rate(&distinct, 600.0) - distinct[11]).abs() < 1e-7);
        assert!((hw.instantaneous_rate(&distinct, 9599.9) - distinct[14]).abs() < 1e-7);
        assert!((hw.instantaneous_rate(&distinct, 9600.0) - distinct[15]).abs() < 1e-7);
        assert!((hw.instantaneous_rate(&distinct, 20000.0) - distinct[15]).abs() < 1e-7);
    }

    #[test]
    fn hazard_stays_finite_and_monotone_under_nan_inf_negative_and_1e38_double_step_dt() {
        let hw = HazardHeadWeights::new(HazardHeadParams {
            hidden_dim: 16,
            haz_hidden_dim: 8,
            w1: vec![0.0; 8 * 16],
            b1: vec![0.0; 8],
            w2: vec![0.0; HAZARD_BINS * 8],
            b2: vec![0.0; HAZARD_BINS],
        })
        .unwrap();

        let mut st = HazardState::default();
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -50.0] {
            let out = hw.compute_void_drive(&st, bad_dt);
            assert!(out.u_void.iter().all(|v| v.is_finite()), "u_void NaN on dt={bad_dt}");
            assert!(out.cum_hazard.is_finite() && out.survival_prob.is_finite());
        }

        // Double 1e38 step must never overflow wait_now to +Inf or drop cum_hazard!
        let o1 = hw.compute_void_drive(&st, 1e38);
        st.wait_elapsed_secs = o1.wait_elapsed_secs;
        let o2 = hw.compute_void_drive(&st, 1e38);
        assert!(o1.wait_elapsed_secs.is_finite() && o2.wait_elapsed_secs.is_finite());
        assert!(o2.cum_hazard >= o1.cum_hazard);
        assert!(o2.u_void.iter().all(|v| v.is_finite()));
    }
}
