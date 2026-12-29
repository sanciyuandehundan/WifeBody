//! P4: Delay-aware 7-action mid-utterance expression policy head with Smith-predictor
//! lookahead `flow(h_post, d_audio, u_void)`, irrevocable-horizon feasibility masking,
//! and semi-Markov hysteresis with zero-lockout emergency `Stop`.

use anyhow::{ensure, Result};

use crate::cfc::{linear_add_bias, silu, MsCfcWeights};
use crate::manifest::{ExpressionAction, NUM_POLICY_ACTIONS};

pub const PLANT_VEC_DIM: usize = 12;
pub const INFEASIBLE_MASK_BIAS: f32 = -1e4;

/// Physical acoustic/actuation plant state for delay-aware full-duplex control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantContext {
    pub is_speaking: f32,
    pub audio_delay_ms: f32,
    pub dwell_ms: f32,
    pub rem_utt_frac: f32,
    pub barge_in_prob: f32,
    pub last_action: ExpressionAction,
    pub revise_feasible: f32,
}

impl Default for PlantContext {
    fn default() -> Self {
        Self {
            is_speaking: 0.0,
            audio_delay_ms: 0.0,
            dwell_ms: 0.0,
            rem_utt_frac: 0.0,
            barge_in_prob: 0.0,
            last_action: ExpressionAction::Continue,
            revise_feasible: 1.0,
        }
    }
}

#[inline]
fn sanitize_range(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        lo
    }
}

impl PlantContext {
    /// Pack into canonical 12D vector matching `expression_policy.py::build_plant_context`:
    /// `[is_speaking, ln(1 + audio_delay_ms * 0.01), ln(1 + dwell_ms * 0.01),
    ///   clamp(rem_utt_frac, 0, 1), clamp(barge_in_prob, 0, 1), onehot7(last_action)]`.
    pub fn to_vec12(&self) -> [f32; PLANT_VEC_DIM] {
        let mut v = [0.0f32; PLANT_VEC_DIM];
        v[0] = sanitize_range(self.is_speaking, 0.0, 1.0);
        v[1] = (sanitize_range(self.audio_delay_ms, 0.0, 1e6) * 0.01).ln_1p();
        v[2] = (sanitize_range(self.dwell_ms, 0.0, 1e9) * 0.01).ln_1p();
        v[3] = sanitize_range(self.rem_utt_frac, 0.0, 1.0);
        v[4] = sanitize_range(self.barge_in_prob, 0.0, 1.0);
        v[5 + self.last_action.index()] = 1.0;
        v
    }

    #[inline]
    pub fn audio_delay_secs(&self) -> f32 {
        sanitize_range(self.audio_delay_ms, 0.0, 1e6) * 0.001
    }
}

/// Immutable FP32 weights matching `.w4cm` v1 tensors:
/// `pol.w1 [D_pol, 2H + D_fw + 16]`, `pol.b1 [D_pol]`,
/// `pol.w2 [7, D_pol]`, `pol.b2 [7]`, `pol.stay_b [7]`.
#[derive(Debug, Clone)]
pub struct PolicyHeadWeights {
    pub hidden_dim: usize,
    pub fw_out_dim: usize,
    pub pol_hidden_dim: usize,
    pub infeasible_mask_bias: f32,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub stay_b: [f32; NUM_POLICY_ACTIONS],
}

/// Preallocated scratch buffers for zero-allocation policy evaluation.
#[derive(Debug, Clone)]
pub struct PolicyScratch {
    pub h_look: Vec<f32>,
    pub pol_in: Vec<f32>,
    pub pol_hid: Vec<f32>,
}

impl PolicyScratch {
    pub fn new(w: &PolicyHeadWeights) -> Self {
        let in_dim = 2 * w.hidden_dim + w.fw_out_dim + 4 + PLANT_VEC_DIM;
        Self {
            h_look: vec![0.0; w.hidden_dim],
            pol_in: vec![0.0; in_dim],
            pol_hid: vec![0.0; w.pol_hidden_dim],
        }
    }
}

/// Bundled policy forward inputs (obeying `<=5` non-self params).
pub struct PolicyForwardInput<'a> {
    pub h_post: &'a [f32],
    pub fw_out: &'a [f32],
    pub u_void: &'a [f32; 4],
    pub plant: &'a PlantContext,
    pub cfc: &'a MsCfcWeights,
}

impl PolicyHeadWeights {
    pub fn new(
        hidden_dim: usize,
        fw_out_dim: usize,
        pol_hidden_dim: usize,
        w1: Vec<f32>,
        b1: Vec<f32>,
    ) -> Result<Self> {
        let in_dim = 2 * hidden_dim + fw_out_dim + 4 + PLANT_VEC_DIM;
        ensure!(
            hidden_dim > 0 && fw_out_dim > 0 && pol_hidden_dim > 0,
            "policy dims must be positive"
        );
        ensure!(
            w1.len() == pol_hidden_dim * in_dim && b1.len() == pol_hidden_dim,
            "pol.w1/b1 shape mismatch"
        );
        ensure!(
            w1.iter().all(|v| v.is_finite()) && b1.iter().all(|v| v.is_finite()),
            "pol.w1/b1 contain non-finite FP32 value"
        );
        Ok(Self {
            hidden_dim,
            fw_out_dim,
            pol_hidden_dim,
            infeasible_mask_bias: INFEASIBLE_MASK_BIAS,
            w1,
            b1,
            w2: vec![0.0; NUM_POLICY_ACTIONS * pol_hidden_dim],
            b2: vec![0.0; NUM_POLICY_ACTIONS],
            stay_b: [0.0; NUM_POLICY_ACTIONS],
        })
    }

    pub fn with_head(
        mut self,
        w2: Vec<f32>,
        b2: Vec<f32>,
        stay_b: [f32; NUM_POLICY_ACTIONS],
    ) -> Result<Self> {
        ensure!(
            w2.len() == NUM_POLICY_ACTIONS * self.pol_hidden_dim
                && b2.len() == NUM_POLICY_ACTIONS,
            "pol.w2/b2 shape mismatch"
        );
        ensure!(
            w2.iter().all(|v| v.is_finite())
                && b2.iter().all(|v| v.is_finite())
                && stay_b.iter().all(|v| v.is_finite()),
            "pol.w2/b2/stay_b contain non-finite FP32 value"
        );
        self.w2 = w2;
        self.b2 = b2;
        self.stay_b = stay_b;
        Ok(self)
    }

    /// Evaluate delay-aware, hysteresis-stabilized, feasibility-masked 7-action logits.
    pub fn forward_logits(
        &self,
        input: &PolicyForwardInput<'_>,
        scratch: &mut PolicyScratch,
    ) -> [f32; NUM_POLICY_ACTIONS] {
        let h = self.hidden_dim;
        let d_fw = self.fw_out_dim;

        // Smith-predictor lookahead over physical audio ring latency.
        input
            .cfc
            .flow_into(input.h_post, input.plant.audio_delay_secs(), input.u_void, &mut scratch.h_look);

        let p_vec = input.plant.to_vec12();
        let mut off = 0usize;
        scratch.pol_in[off..off + h].copy_from_slice(input.h_post);
        off += h;
        scratch.pol_in[off..off + h].copy_from_slice(&scratch.h_look);
        off += h;
        scratch.pol_in[off..off + d_fw].copy_from_slice(input.fw_out);
        off += d_fw;
        scratch.pol_in[off..off + 4].copy_from_slice(input.u_void);
        off += 4;
        scratch.pol_in[off..off + PLANT_VEC_DIM].copy_from_slice(&p_vec);

        linear_add_bias(&self.w1, &self.b1, &scratch.pol_in, &mut scratch.pol_hid);
        for v in scratch.pol_hid.iter_mut() {
            *v = silu(*v);
        }
        let mut logits = [0.0f32; NUM_POLICY_ACTIONS];
        linear_add_bias(&self.w2, &self.b2, &scratch.pol_hid, &mut logits);

        // Semi-Markov stay bias: emergency Stop (idx 4) ALWAYS has zero stay bias so it never sticks.
        let last_idx = input.plant.last_action.index();
        if last_idx != ExpressionAction::Stop.index() {
            logits[last_idx] += self.stay_b[last_idx];
        }

        // Physical irrevocable-horizon feasibility mask on Revise (idx 3): fail-closed on NaN/Inf.
        if !(input.plant.revise_feasible.is_finite() && input.plant.revise_feasible >= 0.5) {
            logits[ExpressionAction::Revise.index()] += self.infeasible_mask_bias;
        }

        logits
    }

    pub fn select_action(logits: &[f32; NUM_POLICY_ACTIONS]) -> ExpressionAction {
        let mut best: Option<(usize, f32)> = None;
        for (idx, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if best.is_none_or(|(_, cur)| v > cur) {
                best = Some((idx, v));
            }
        }
        best.and_then(|(idx, _)| ExpressionAction::from_index(idx))
            .unwrap_or(ExpressionAction::Continue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_horizon_mask_blocks_revise_and_stop_never_has_stay_lockout() {
        let cfc = MsCfcWeights::zero_initialized(16, 53).unwrap();
        let in_dim = 2 * 16 + 16 + 4 + PLANT_VEC_DIM;
        let pol = PolicyHeadWeights::new(16, 16, 8, vec![0.0; 8 * in_dim], vec![0.0; 8])
            .unwrap()
            .with_head(
                vec![0.0; 7 * 8],
                vec![0.2, 0.1, 0.0, 2.5, 0.5, 0.0, 0.8],
                [0.5, 0.5, 0.5, 0.5, 99.0, 0.5, 0.5], // Stop stay_b intentionally huge -> must be ignored!
            )
            .unwrap();
        let mut sc = PolicyScratch::new(&pol);
        let h_post = [0.0f32; 16];
        let fw_out = [0.0f32; 16];
        let u_void = [0.0f32; 4];

        // When revise_feasible == 1.0, Revise (2.5) wins.
        let mut plant = PlantContext {
            is_speaking: 1.0,
            audio_delay_ms: 240.0,
            dwell_ms: 50.0,
            rem_utt_frac: 0.6,
            barge_in_prob: 0.2,
            last_action: ExpressionAction::Stop,
            revise_feasible: 1.0,
        };
        let logits_ok = pol.forward_logits(
            &PolicyForwardInput {
                h_post: &h_post,
                fw_out: &fw_out,
                u_void: &u_void,
                plant: &plant,
                cfc: &cfc,
            },
            &mut sc,
        );
        assert_eq!(PolicyHeadWeights::select_action(&logits_ok), ExpressionAction::Revise);
        // Stop (idx 4) must NOT receive stay_b=99.0!
        assert!((logits_ok[ExpressionAction::Stop.index()] - 0.5).abs() < 1e-5);

        // Once audio buffer crosses irrevocable horizon (revise_feasible == 0.0), Revise is masked!
        plant.revise_feasible = 0.0;
        let logits_masked = pol.forward_logits(
            &PolicyForwardInput {
                h_post: &h_post,
                fw_out: &fw_out,
                u_void: &u_void,
                plant: &plant,
                cfc: &cfc,
            },
            &mut sc,
        );
        assert!(logits_masked[ExpressionAction::Revise.index()] < -9000.0);
        assert_eq!(PolicyHeadWeights::select_action(&logits_masked), ExpressionAction::Replan);

        // NaN/Inf in PlantContext must sanitize cleanly and fail-close Revise (never fail-open).
        let bad_plant = PlantContext {
            is_speaking: f32::NAN,
            audio_delay_ms: f32::INFINITY,
            dwell_ms: f32::NEG_INFINITY,
            rem_utt_frac: f32::NAN,
            barge_in_prob: f32::INFINITY,
            last_action: ExpressionAction::Continue,
            revise_feasible: f32::NAN,
        };
        assert!(bad_plant.to_vec12().iter().all(|v| v.is_finite()));
        let logits_bad = pol.forward_logits(
            &PolicyForwardInput {
                h_post: &h_post,
                fw_out: &fw_out,
                u_void: &u_void,
                plant: &bad_plant,
                cfc: &cfc,
            },
            &mut sc,
        );
        assert!(logits_bad.iter().all(|v| v.is_finite()));
        assert!(
            logits_bad[ExpressionAction::Revise.index()] < -9000.0,
            "NaN revise_feasible must fail-closed"
        );

        // select_action must ignore NaN logits even when logits[0] is NaN.
        let nan_logits = [f32::NAN, -2.0, 0.75, f32::NAN, -1.0, 0.2, -3.0];
        assert_eq!(PolicyHeadWeights::select_action(&nan_logits), ExpressionAction::Pause);

        // Non-finite policy weights must be rejected by new/with_head.
        let mut bad_w1 = vec![0.0; 8 * in_dim];
        bad_w1[0] = f32::NAN;
        assert!(PolicyHeadWeights::new(16, 16, 8, bad_w1, vec![0.0; 8]).is_err());
        let ok_base = PolicyHeadWeights::new(16, 16, 8, vec![0.0; 8 * in_dim], vec![0.0; 8]).unwrap();
        assert!(ok_base.clone().with_head(vec![f32::INFINITY; 7 * 8], vec![0.0; 7], [0.0; 7]).is_err());
        assert!(ok_base.with_head(vec![0.0; 7 * 8], vec![0.0; 7], [f32::NAN; 7]).is_err());
    }
}
