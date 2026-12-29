//! Unified CPU-resident Arch-8 `ContinuousMindEngine` combining P0-P4 in `<0.5 ms/tick`
//! with zero heap allocations on the 20Hz hot path and 0 MiB VRAM footprint.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::cfc::{linear_add_bias, silu, MsCfcWeights};
use crate::fast_weights::{
    FastWeightWriteInput, FastWeightsScratch, FastWeightsState, FastWeightsWeights,
    DEFAULT_FRO_CLIP_SCALE, DEFAULT_V_MAX,
};
use crate::hazard::{HazardHeadParams, HazardHeadWeights, HazardState, HazardStepOutput};
use crate::kinematic::{
    ContinuousTimelineBuffer, KinematicConfig, KinematicFilterBank, TimelineFrame,
};
use crate::manifest::{
    ChannelManifest, ExpressionAction, HAZARD_BINS, INPUT_FEATURE_DIM, NUM_BANDS, NUM_CHANNELS,
    NUM_EMOTION_DIMS, NUM_POLICY_ACTIONS, TAU_BANDS_SECS,
};
use crate::policy::{
    PlantContext, PolicyForwardInput, PolicyHeadWeights, PolicyScratch, PLANT_VEC_DIM,
};
use crate::w4cm::{W4cmArchive, W4cmHeader, W4cmTensor, W4CM_VERSION};

pub const NUM_CVEC_DIMS: usize = 18;
pub const DEFAULT_CVEC_SCALE: f32 = 1.5;

/// Immutable FP32 parameter bundle loaded strictly from `.w4cm` v2.
#[derive(Debug, Clone)]
pub struct ContinuousMindWeights {
    pub hidden_dim: usize,
    pub fw_out_dim: usize,
    pub haz_hidden_dim: usize,
    pub pol_hidden_dim: usize,
    pub cvec_scale: f32,
    pub enc_w: Vec<f32>,
    pub enc_b: Vec<f32>,
    pub cfc: MsCfcWeights,
    pub fw: FastWeightsWeights,
    pub haz: HazardHeadWeights,
    pub pol: PolicyHeadWeights,
    pub cv_w: Vec<f32>,
    pub cv_b: Vec<f32>,
}

impl ContinuousMindWeights {
    /// Load and strictly validate all 30 canonical `.w4cm` v2 FP32 tensors (zero fallback).
    pub fn from_archive(archive: &W4cmArchive) -> Result<Self> {
        let hdr = &archive.header;
        hdr.validate(Some(ChannelManifest::locked_v1().fnv64))?;

        let h = hdr.hidden_dim as usize;
        let nh = hdr.fw_heads as usize;
        let k = hdr.fw_key_dim as usize;
        let v = hdr.fw_val_dim as usize;

        let fw_out_t = archive
            .tensors
            .get("fw.out_w")
            .context("missing required tensor 'fw.out_w'")?;
        ensure!(
            fw_out_t.shape.len() == 2 && fw_out_t.shape[1] == nh * v,
            "fw.out_w shape {:?} invalid for Nh*V={}",
            fw_out_t.shape,
            nh * v
        );
        let d_fw = fw_out_t.shape[0];

        let haz_w1_t = archive
            .tensors
            .get("haz.w1")
            .context("missing required tensor 'haz.w1'")?;
        ensure!(
            haz_w1_t.shape.len() == 2 && haz_w1_t.shape[1] == h,
            "haz.w1 shape {:?} invalid for H={h}",
            haz_w1_t.shape
        );
        let d_haz = haz_w1_t.shape[0];

        let pol_in_dim = 2 * h + d_fw + 4 + PLANT_VEC_DIM;
        let pol_w1_t = archive
            .tensors
            .get("pol.w1")
            .context("missing required tensor 'pol.w1'")?;
        ensure!(
            pol_w1_t.shape.len() == 2 && pol_w1_t.shape[1] == pol_in_dim,
            "pol.w1 shape {:?} invalid for in_dim={pol_in_dim}",
            pol_w1_t.shape
        );
        let d_pol = pol_w1_t.shape[0];

        let jump_in_dim = 2 * h + d_fw + 5;
        let enc_w = archive.get_tensor("enc.w", &[h, INPUT_FEATURE_DIM])?.to_vec();
        let enc_b = archive.get_tensor("enc.b", &[h])?.to_vec();

        let tau_vec = MsCfcWeights::build_tau_vec(h, TAU_BANDS_SECS)?;
        let cfc = MsCfcWeights {
            hidden_dim: h,
            jump_input_dim: jump_in_dim,
            tau_vec,
            void_w: archive.get_tensor("cfc.void_w", &[h, 4])?.to_vec(),
            void_b: archive.get_tensor("cfc.void_b", &[h])?.to_vec(),
            gate_w: archive.get_tensor("cfc.gate_w", &[h, jump_in_dim])?.to_vec(),
            gate_b: archive.get_tensor("cfc.gate_b", &[h])?.to_vec(),
            cand_w: archive.get_tensor("cfc.cand_w", &[h, jump_in_dim])?.to_vec(),
            cand_b: archive.get_tensor("cfc.cand_b", &[h])?.to_vec(),
        };
        cfc.validate()?;

        let eta_in = h + nh + 4;
        let fw = FastWeightsWeights {
            hidden_dim: h,
            num_heads: nh,
            key_dim: k,
            val_dim: v,
            out_dim: d_fw,
            v_max: DEFAULT_V_MAX,
            max_fro: DEFAULT_FRO_CLIP_SCALE * (v as f32).sqrt(),
            tau_mem: archive.get_tensor("fw.tau_mem", &[nh])?.to_vec(),
            q_w: archive.get_tensor("fw.q_w", &[nh * k, 2 * h])?.to_vec(),
            q_b: archive.get_tensor("fw.q_b", &[nh * k])?.to_vec(),
            k_w: archive.get_tensor("fw.k_w", &[nh * k, 2 * h])?.to_vec(),
            k_b: archive.get_tensor("fw.k_b", &[nh * k])?.to_vec(),
            v_w: archive.get_tensor("fw.v_w", &[nh * v, 2 * h])?.to_vec(),
            v_b: archive.get_tensor("fw.v_b", &[nh * v])?.to_vec(),
            eta_w: archive.get_tensor("fw.eta_w", &[nh, eta_in])?.to_vec(),
            eta_b: archive.get_tensor("fw.eta_b", &[nh])?.to_vec(),
            out_w: archive.get_tensor("fw.out_w", &[d_fw, nh * v])?.to_vec(),
            out_b: archive.get_tensor("fw.out_b", &[d_fw])?.to_vec(),
        };
        fw.validate()?;

        let haz = HazardHeadWeights::new(HazardHeadParams {
            hidden_dim: h,
            haz_hidden_dim: d_haz,
            w1: archive.get_tensor("haz.w1", &[d_haz, h])?.to_vec(),
            b1: archive.get_tensor("haz.b1", &[d_haz])?.to_vec(),
            w2: archive.get_tensor("haz.w2", &[HAZARD_BINS, d_haz])?.to_vec(),
            b2: archive.get_tensor("haz.b2", &[HAZARD_BINS])?.to_vec(),
        })?;

        let stay_slice = archive.get_tensor("pol.stay_b", &[NUM_POLICY_ACTIONS])?;
        let mut stay_b = [0.0f32; NUM_POLICY_ACTIONS];
        stay_b.copy_from_slice(stay_slice);
        let pol = PolicyHeadWeights::new(
            h,
            d_fw,
            d_pol,
            archive.get_tensor("pol.w1", &[d_pol, pol_in_dim])?.to_vec(),
            archive.get_tensor("pol.b1", &[d_pol])?.to_vec(),
        )?
        .with_head(
            archive.get_tensor("pol.w2", &[NUM_POLICY_ACTIONS, d_pol])?.to_vec(),
            archive.get_tensor("pol.b2", &[NUM_POLICY_ACTIONS])?.to_vec(),
            stay_b,
        )?;

        let cv_w = archive.get_tensor("cv.w", &[NUM_CVEC_DIMS, h])?.to_vec();
        let cv_b = archive.get_tensor("cv.b", &[NUM_CVEC_DIMS])?.to_vec();

        Ok(Self {
            hidden_dim: h,
            fw_out_dim: d_fw,
            haz_hidden_dim: d_haz,
            pol_hidden_dim: d_pol,
            cvec_scale: DEFAULT_CVEC_SCALE,
            enc_w,
            enc_b,
            cfc,
            fw,
            haz,
            pol,
            cv_w,
            cv_b,
        })
    }

    pub fn load_w4cm(path: impl AsRef<Path>) -> Result<Self> {
        let archive = W4cmArchive::load_file(path, true)?;
        Self::from_archive(&archive)
    }

    pub fn to_archive(&self) -> Result<W4cmArchive> {
        let h = self.hidden_dim;
        let nh = self.fw.num_heads;
        let k = self.fw.key_dim;
        let v = self.fw.val_dim;
        let d_fw = self.fw_out_dim;
        let d_haz = self.haz_hidden_dim;
        let d_pol = self.pol_hidden_dim;
        let jump_in = self.cfc.jump_input_dim;
        let pol_in = 2 * h + d_fw + 4 + PLANT_VEC_DIM;
        let eta_in = h + nh + 4;

        let mut tensors = BTreeMap::new();
        let mut ins = |name: &str, shape: Vec<usize>, data: &[f32]| -> Result<()> {
            tensors.insert(name.to_string(), W4cmTensor::new(name, shape, data.to_vec())?);
            Ok(())
        };
        ins("enc.w", vec![h, INPUT_FEATURE_DIM], &self.enc_w)?;
        ins("enc.b", vec![h], &self.enc_b)?;
        ins("cfc.void_w", vec![h, 4], &self.cfc.void_w)?;
        ins("cfc.void_b", vec![h], &self.cfc.void_b)?;
        ins("cfc.gate_w", vec![h, jump_in], &self.cfc.gate_w)?;
        ins("cfc.gate_b", vec![h], &self.cfc.gate_b)?;
        ins("cfc.cand_w", vec![h, jump_in], &self.cfc.cand_w)?;
        ins("cfc.cand_b", vec![h], &self.cfc.cand_b)?;
        ins("fw.tau_mem", vec![nh], &self.fw.tau_mem)?;
        ins("fw.q_w", vec![nh * k, 2 * h], &self.fw.q_w)?;
        ins("fw.q_b", vec![nh * k], &self.fw.q_b)?;
        ins("fw.k_w", vec![nh * k, 2 * h], &self.fw.k_w)?;
        ins("fw.k_b", vec![nh * k], &self.fw.k_b)?;
        ins("fw.v_w", vec![nh * v, 2 * h], &self.fw.v_w)?;
        ins("fw.v_b", vec![nh * v], &self.fw.v_b)?;
        ins("fw.eta_w", vec![nh, eta_in], &self.fw.eta_w)?;
        ins("fw.eta_b", vec![nh], &self.fw.eta_b)?;
        ins("fw.out_w", vec![d_fw, nh * v], &self.fw.out_w)?;
        ins("fw.out_b", vec![d_fw], &self.fw.out_b)?;
        ins("haz.w1", vec![d_haz, h], &self.haz.w1)?;
        ins("haz.b1", vec![d_haz], &self.haz.b1)?;
        ins("haz.w2", vec![HAZARD_BINS, d_haz], &self.haz.w2)?;
        ins("haz.b2", vec![HAZARD_BINS], &self.haz.b2)?;
        ins("pol.w1", vec![d_pol, pol_in], &self.pol.w1)?;
        ins("pol.b1", vec![d_pol], &self.pol.b1)?;
        ins("pol.w2", vec![NUM_POLICY_ACTIONS, d_pol], &self.pol.w2)?;
        ins("pol.b2", vec![NUM_POLICY_ACTIONS], &self.pol.b2)?;
        ins("pol.stay_b", vec![NUM_POLICY_ACTIONS], &self.pol.stay_b)?;
        ins("cv.w", vec![NUM_CVEC_DIMS, h], &self.cv_w)?;
        ins("cv.b", vec![NUM_CVEC_DIMS], &self.cv_b)?;

        let header = W4cmHeader {
            version: W4CM_VERSION,
            flags: 0,
            num_channels: NUM_CHANNELS as u32,
            hidden_dim: h as u32,
            num_bands: NUM_BANDS as u32,
            fw_heads: nh as u32,
            fw_key_dim: k as u32,
            fw_val_dim: v as u32,
            hazard_bins: HAZARD_BINS as u32,
            policy_actions: NUM_POLICY_ACTIONS as u32,
            num_tensors: tensors.len() as u32,
            manifest_fnv64: ChannelManifest::locked_v1().fnv64,
            reserved: 0,
        };
        Ok(W4cmArchive { header, tensors })
    }

    /// Deterministic seeded synthetic weights for CPU benchmarks & unit testing.
    pub fn deterministic_seeded(
        hidden_dim: usize,
        fw_heads: usize,
        fw_key_dim: usize,
        fw_val_dim: usize,
        seed: u64,
    ) -> Result<Self> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = |scale: f32| -> f32 {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let mut fill = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| next_f32(scale)).collect()
        };

        let d_fw = hidden_dim / 2;
        let d_haz = (hidden_dim / 2).max(16);
        let d_pol = (hidden_dim / 2).max(16);
        let jump_in = 2 * hidden_dim + d_fw + 5;
        let pol_in = 2 * hidden_dim + d_fw + 4 + PLANT_VEC_DIM;
        let eta_in = hidden_dim + fw_heads + 4;

        let tau_vec = MsCfcWeights::build_tau_vec(hidden_dim, TAU_BANDS_SECS)?;
        let cfc = MsCfcWeights {
            hidden_dim,
            jump_input_dim: jump_in,
            tau_vec,
            void_w: fill(hidden_dim * 4, 0.15),
            void_b: fill(hidden_dim, 0.05),
            gate_w: fill(hidden_dim * jump_in, 0.08),
            gate_b: fill(hidden_dim, 0.05),
            cand_w: fill(hidden_dim * jump_in, 0.08),
            cand_b: fill(hidden_dim, 0.05),
        };
        let mut fw = FastWeightsWeights::zero_initialized(
            hidden_dim,
            fw_heads,
            fw_key_dim,
            fw_val_dim,
            d_fw,
        );
        fw.q_w = fill(fw_heads * fw_key_dim * 2 * hidden_dim, 0.08);
        fw.q_b = fill(fw_heads * fw_key_dim, 0.04);
        fw.k_w = fill(fw_heads * fw_key_dim * 2 * hidden_dim, 0.08);
        fw.k_b = fill(fw_heads * fw_key_dim, 0.04);
        fw.v_w = fill(fw_heads * fw_val_dim * 2 * hidden_dim, 0.08);
        fw.v_b = fill(fw_heads * fw_val_dim, 0.04);
        fw.eta_w = fill(fw_heads * eta_in, 0.08);
        fw.eta_b = fill(fw_heads, 0.04);
        fw.out_w = fill(d_fw * fw_heads * fw_val_dim, 0.08);
        fw.out_b = fill(d_fw, 0.04);

        let haz = HazardHeadWeights::new(HazardHeadParams {
            hidden_dim,
            haz_hidden_dim: d_haz,
            w1: fill(d_haz * hidden_dim, 0.08),
            b1: fill(d_haz, 0.04),
            w2: fill(HAZARD_BINS * d_haz, 0.08),
            b2: fill(HAZARD_BINS, 0.04),
        })?;
        let stay_vec = fill(NUM_POLICY_ACTIONS, 0.15);
        let mut stay_b = [0.0f32; NUM_POLICY_ACTIONS];
        stay_b.copy_from_slice(&stay_vec);
        let pol = PolicyHeadWeights::new(
            hidden_dim,
            d_fw,
            d_pol,
            fill(d_pol * pol_in, 0.08),
            fill(d_pol, 0.04),
        )?
        .with_head(
            fill(NUM_POLICY_ACTIONS * d_pol, 0.08),
            fill(NUM_POLICY_ACTIONS, 0.04),
            stay_b,
        )?;

        Ok(Self {
            hidden_dim,
            fw_out_dim: d_fw,
            haz_hidden_dim: d_haz,
            pol_hidden_dim: d_pol,
            cvec_scale: DEFAULT_CVEC_SCALE,
            enc_w: fill(hidden_dim * INPUT_FEATURE_DIM, 0.08),
            enc_b: fill(hidden_dim, 0.04),
            cfc,
            fw,
            haz,
            pol,
            cv_w: fill(NUM_CVEC_DIMS * hidden_dim, 0.08),
            cv_b: fill(NUM_CVEC_DIMS, 0.04),
        })
    }
}

/// Input bundle for one continuous-time step of `ContinuousMindEngine`.
#[derive(Debug, Clone, Copy)]
pub struct ContinuousStepInput {
    pub x_obs: [f32; NUM_CHANNELS],
    pub obs_mask: [f32; NUM_CHANNELS],
    pub dt: f32,
    pub plant: PlantContext,
    pub event_reset: Option<f32>,
    pub mono_secs: f64,
    pub wall_unix_secs: f64,
}

impl Default for ContinuousStepInput {
    fn default() -> Self {
        Self {
            x_obs: [0.0; NUM_CHANNELS],
            obs_mask: [0.0; NUM_CHANNELS],
            dt: 0.05,
            plant: PlantContext::default(),
            event_reset: None,
            mono_secs: 0.0,
            wall_unix_secs: 0.0,
        }
    }
}

/// Lock-free exportable snapshot of the continuous neural state at the end of a tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousSnapshot {
    pub epoch: u64,
    pub tick_count: u64,
    pub action: ExpressionAction,
    pub action_logits: [f32; NUM_POLICY_ACTIONS],
    pub cvec_weights_18: [f32; NUM_CVEC_DIMS],
    pub live_emotions_16: [f32; NUM_EMOTION_DIMS],
    pub surprise_scalar: f32,
    pub fw_confidence: f32,
    pub fw_frobenius_norm: f32,
    pub fw_active_heads: u32,
    pub hazard: HazardStepOutput,
    pub hazard_rates: [f32; HAZARD_BINS],
}

impl Default for ContinuousSnapshot {
    fn default() -> Self {
        Self {
            epoch: 0,
            tick_count: 0,
            action: ExpressionAction::Continue,
            action_logits: [0.0; NUM_POLICY_ACTIONS],
            cvec_weights_18: [0.0; NUM_CVEC_DIMS],
            live_emotions_16: [0.0; NUM_EMOTION_DIMS],
            surprise_scalar: 0.0,
            fw_confidence: 0.0,
            fw_frobenius_norm: 0.0,
            fw_active_heads: 0,
            hazard: HazardStepOutput {
                u_void: [0.0; 4],
                cum_hazard: 0.0,
                survival_prob: 1.0,
                wait_elapsed_secs: 0.0,
                d_cum_hazard: 0.0,
                inst_hazard_rate: crate::hazard::INITIAL_NEUTRAL_HAZARD_RATE,
            },
            hazard_rates: [crate::hazard::INITIAL_NEUTRAL_HAZARD_RATE; HAZARD_BINS],
        }
    }
}

/// Extracted fast-weight consolidation payload ready for `wife-mind` Layer-0 DTO conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct FastWeightSummaryRecord {
    pub epoch: u64,
    pub peak_surprise: f32,
    pub frobenius_norm: f32,
    pub active_head_count: u32,
    pub write_steps: u64,
    pub live_emotions_16: [f32; NUM_EMOTION_DIMS],
}

struct EngineScratch {
    x_enc: Vec<f32>,
    h_pre: Vec<f32>,
    h_post: Vec<f32>,
    cfc_gate: Vec<f32>,
    jump_in: Vec<f32>,
    fw_out: Vec<f32>,
    haz_hid: Vec<f32>,
    fw: FastWeightsScratch,
    pol: PolicyScratch,
}

impl EngineScratch {
    fn new(w: &ContinuousMindWeights) -> Self {
        Self {
            x_enc: vec![0.0; w.hidden_dim],
            h_pre: vec![0.0; w.hidden_dim],
            h_post: vec![0.0; w.hidden_dim],
            cfc_gate: vec![0.0; w.hidden_dim],
            jump_in: vec![0.0; w.cfc.jump_input_dim],
            fw_out: vec![0.0; w.fw_out_dim],
            haz_hid: vec![0.0; w.haz_hidden_dim],
            fw: FastWeightsScratch::new(&w.fw),
            pol: PolicyScratch::new(&w.pol),
        }
    }
}

/// Unified Arch-8 CPU-resident continuous mind runtime (P0 + P1 + P2 + P3 + P4).
pub struct ContinuousMindEngine {
    weights: ContinuousMindWeights,
    kin: KinematicFilterBank,
    h: Vec<f32>,
    fw_state: FastWeightsState,
    haz_state: HazardState,
    timeline: ContinuousTimelineBuffer,
    scratch: EngineScratch,
    last_snapshot: ContinuousSnapshot,
    tick_count: u64,
}

impl ContinuousMindEngine {
    pub fn new(
        weights: ContinuousMindWeights,
        epoch: u64,
        timeline_capacity: usize,
    ) -> Self {
        let h_dim = weights.hidden_dim;
        let fw_state = FastWeightsState::new(
            epoch,
            weights.fw.num_heads,
            weights.fw.val_dim,
            weights.fw.key_dim,
        );
        let scratch = EngineScratch::new(&weights);
        let mut last_snapshot = ContinuousSnapshot::default();
        last_snapshot.epoch = epoch;
        Self {
            weights,
            kin: KinematicFilterBank::new(KinematicConfig::default()),
            h: vec![0.0; h_dim],
            fw_state,
            haz_state: HazardState::default(),
            timeline: ContinuousTimelineBuffer::with_capacity(timeline_capacity),
            scratch,
            last_snapshot,
            tick_count: 0,
        }
    }

    pub fn from_w4cm(path: impl AsRef<Path>, epoch: u64, timeline_capacity: usize) -> Result<Self> {
        let weights = ContinuousMindWeights::load_w4cm(path)?;
        Ok(Self::new(weights, epoch, timeline_capacity))
    }

    pub fn weights(&self) -> &ContinuousMindWeights {
        &self.weights
    }

    pub fn hidden_state(&self) -> &[f32] {
        &self.h
    }

    pub fn fast_weights_state(&self) -> &FastWeightsState {
        &self.fw_state
    }

    pub fn hazard_state(&self) -> &HazardState {
        &self.haz_state
    }

    pub fn timeline(&self) -> &ContinuousTimelineBuffer {
        &self.timeline
    }

    pub fn last_snapshot(&self) -> ContinuousSnapshot {
        self.last_snapshot
    }

    /// Epoch-scoped reset on character switch (zeroes `h`, `M_t`, `kin`, `hazard`, timeline).
    pub fn reset_for_epoch(&mut self, next_epoch: u64) {
        self.kin.reset();
        self.h.fill(0.0);
        self.fw_state.reset_for_epoch(next_epoch);
        self.haz_state = HazardState::default();
        self.timeline.clear();
        self.tick_count = 0;
        self.last_snapshot = ContinuousSnapshot::default();
        self.last_snapshot.epoch = next_epoch;
    }

    /// Immediately purge a single revoked sensory channel (zero privacy leak).
    pub fn clear_channel(&mut self, idx: usize) {
        self.kin.clear_channel(idx);
    }

    /// Extract current fast-weight summary for P5 sleep-time consolidation.
    pub fn extract_fast_weight_summary(&self) -> FastWeightSummaryRecord {
        FastWeightSummaryRecord {
            epoch: self.fw_state.epoch,
            peak_surprise: self.fw_state.peak_surprise,
            frobenius_norm: self.fw_state.total_frobenius_norm(),
            active_head_count: self.fw_state.active_head_count(),
            write_steps: self.fw_state.write_steps,
            live_emotions_16: self.last_snapshot.live_emotions_16,
        }
    }

    /// Execute one continuous-time step across P0 -> P2a -> P1a -> P3a -> P1b -> P3b -> P2b -> P4.
    /// Strictly zero heap allocations per call.
    pub fn step(&mut self, input: &ContinuousStepInput) -> ContinuousSnapshot {
        let h_dim = self.weights.hidden_dim;
        let d_fw = self.weights.fw_out_dim;

        // P0: Irregular-dt damped kinematic filter + ring buffer record (sanitized finite timestamps).
        let (kin_feat, obs_bits) =
            self.kin
                .step_float_mask(input.dt, &input.x_obs, &input.obs_mask);
        let safe_dt = if input.dt.is_finite() && input.dt >= 0.0 {
            input.dt
        } else {
            0.0
        };
        let safe_mono = if input.mono_secs.is_finite() {
            input.mono_secs
        } else {
            0.0
        };
        let safe_wall = if input.wall_unix_secs.is_finite() {
            input.wall_unix_secs
        } else {
            0.0
        };
        self.timeline.push(TimelineFrame {
            mono_secs: safe_mono,
            wall_unix_secs: safe_wall,
            dt: safe_dt,
            obs_mask: obs_bits,
            features: kin_feat,
        });

        let has_obs = if obs_bits != 0 { 1.0f32 } else { 0.0f32 };

        // Encoder: x_enc = silu(Linear(enc.w, enc.b)(kin_feat)).
        linear_add_bias(
            &self.weights.enc_w,
            &self.weights.enc_b,
            &kin_feat,
            &mut self.scratch.x_enc,
        );
        for v in self.scratch.x_enc.iter_mut() {
            *v = silu(*v);
        }

        // P2a: Advance wait timer & compute closed-form non-occurrence void drive u_void(t).
        let haz_out = self.weights.haz.compute_void_drive(&self.haz_state, input.dt);

        // P1a: Exact semigroup continuous-time autonomous flow.
        self.weights.cfc.flow_into(
            &self.h,
            input.dt,
            &haz_out.u_void,
            &mut self.scratch.h_pre,
        );

        // P3a: Flow-Then-Jump fast weights: decay M_prev -> M_pre first, then read r_t = M_pre @ q_hat.
        self.weights.fw.decay_in_place(&mut self.fw_state, input.dt);
        let fw_conf = self.weights.fw.read_into(
            &mut self.fw_state,
            &self.scratch.h_pre,
            &self.scratch.x_enc,
            &mut self.scratch.fw,
            &mut self.scratch.fw_out,
        );

        // P1b: Bounded convex gated jump (strict identity when has_obs == 0).
        let mut j_off = 0usize;
        self.scratch.jump_in[j_off..j_off + h_dim].copy_from_slice(&self.scratch.h_pre);
        j_off += h_dim;
        self.scratch.jump_in[j_off..j_off + h_dim].copy_from_slice(&self.scratch.x_enc);
        j_off += h_dim;
        self.scratch.jump_in[j_off..j_off + d_fw].copy_from_slice(&self.scratch.fw_out);
        j_off += d_fw;
        self.scratch.jump_in[j_off..j_off + 4].copy_from_slice(&haz_out.u_void);
        j_off += 4;
        self.scratch.jump_in[j_off] = fw_conf;

        self.weights.cfc.jump_into(
            &self.scratch.h_pre,
            &self.scratch.jump_in,
            has_obs,
            &mut self.scratch.cfc_gate,
            &mut self.scratch.h_post,
        );
        self.h.copy_from_slice(&self.scratch.h_post);

        // P3b: Event-triggered Delta-Rule write on M_pre (zero lam attenuation, zero write when silent).
        let surprise_err = self.weights.fw.write_decayed(
            &mut self.fw_state,
            &FastWeightWriteInput {
                h_post: &self.h,
                x_enc: &self.scratch.x_enc,
                u_void: &haz_out.u_void,
                dt: input.dt,
                has_obs,
            },
            &mut self.scratch.fw,
        );

        // P2b: Refresh hazard distribution on salient event reset.
        let ev_reset = input.event_reset.unwrap_or(has_obs);
        self.weights.haz.update_state(
            &mut self.haz_state,
            haz_out.wait_elapsed_secs,
            &self.h,
            ev_reset,
            &mut self.scratch.haz_hid,
        );

        // P4: Smith-predictor delay-aware 7-action policy + 18D .w4cv v2 readout.
        let action_logits = self.weights.pol.forward_logits(
            &PolicyForwardInput {
                h_post: &self.h,
                fw_out: &self.scratch.fw_out,
                u_void: &haz_out.u_void,
                plant: &input.plant,
                cfc: &self.weights.cfc,
            },
            &mut self.scratch.pol,
        );
        let action = PolicyHeadWeights::select_action(&action_logits);

        let mut cvec_weights_18 = [0.0f32; NUM_CVEC_DIMS];
        linear_add_bias(
            &self.weights.cv_w,
            &self.weights.cv_b,
            &self.h,
            &mut cvec_weights_18,
        );
        for v in cvec_weights_18.iter_mut() {
            *v = v.tanh() * self.weights.cvec_scale;
        }
        let mut live_emotions_16 = [0.0f32; NUM_EMOTION_DIMS];
        let inv_scale = 1.0 / self.weights.cvec_scale.max(1e-6);
        for i in 0..NUM_EMOTION_DIMS {
            live_emotions_16[i] = (cvec_weights_18[i] * inv_scale).clamp(0.0, 1.0);
        }

        self.tick_count = self.tick_count.saturating_add(1);
        let snap = ContinuousSnapshot {
            epoch: self.fw_state.epoch,
            tick_count: self.tick_count,
            action,
            action_logits,
            cvec_weights_18,
            live_emotions_16,
            surprise_scalar: surprise_err,
            fw_confidence: fw_conf,
            fw_frobenius_norm: self.fw_state.total_frobenius_norm(),
            fw_active_heads: self.fw_state.active_head_count(),
            hazard: haz_out,
            hazard_rates: self.haz_state.hazard_rates,
        };
        self.last_snapshot = snap;
        snap
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Instant;

    fn resolve_parity_artifacts_dir() -> PathBuf {
        if let Some(dir) = std::env::var_os("WIFE_ARCH8_PARITY_DIR") {
            return PathBuf::from(dir);
        }
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../arch8-brain/exp_arch8_continuous_mind/artifacts")
    }

    #[test]
    fn engine_w4cm_roundtrip_and_zero_dropout_spike_invariants() {
        let weights = ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261229).unwrap();
        let archive = weights.to_archive().unwrap();
        let bytes = archive.serialize_bytes().unwrap();
        let loaded = ContinuousMindWeights::from_archive(
            &W4cmArchive::parse_bytes(&bytes, Some(ChannelManifest::locked_v1().fnv64)).unwrap(),
        )
        .unwrap();

        let mut eng_a = ContinuousMindEngine::new(weights, 1, 64);
        let mut eng_b = ContinuousMindEngine::new(loaded, 1, 64);

        let mut inp = ContinuousStepInput::default();
        inp.dt = 0.05;
        inp.x_obs[0] = 0.85;
        inp.obs_mask[0] = 1.0;
        inp.plant.is_speaking = 1.0;
        inp.plant.audio_delay_ms = 240.0;
        inp.plant.revise_feasible = 1.0;

        let s_a = eng_a.step(&inp);
        let s_b = eng_b.step(&inp);
        for (a, b) in s_a.action_logits.iter().zip(s_b.action_logits.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in s_a.cvec_weights_18.iter().zip(s_b.cvec_weights_18.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Sensor dropout step (all mask=0): zero innovation spike & pure continuous evolution.
        let mut drop_inp = ContinuousStepInput::default();
        drop_inp.dt = 3.5;
        drop_inp.x_obs = [999.0; NUM_CHANNELS];
        drop_inp.obs_mask = [0.0; NUM_CHANNELS];
        let s_drop = eng_a.step(&drop_inp);
        assert!(s_drop.action_logits.iter().all(|v| v.is_finite()));
        assert!(s_drop.cvec_weights_18.iter().all(|v| v.is_finite()));
        let frame = eng_a.timeline().latest().unwrap();
        assert_eq!(frame.obs_mask, 0);
        for ch in 0..NUM_CHANNELS {
            assert_eq!(frame.features[3 * NUM_CHANNELS + ch], 0.0);
        }

        // Adversarial NaN / +Inf / -Inf / negative dt / double 1e38 dt must keep engine & timeline 100% finite.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 1e38, 1e38] {
            let mut adv = ContinuousStepInput::default();
            adv.dt = bad_dt;
            adv.mono_secs = f64::NAN;
            adv.wall_unix_secs = f64::INFINITY;
            adv.x_obs[0] = f32::NAN;
            adv.obs_mask[0] = f32::INFINITY;
            adv.plant.revise_feasible = f32::NAN;
            adv.plant.audio_delay_ms = f32::INFINITY;
            let s = eng_a.step(&adv);
            assert!(s.action_logits.iter().all(|v| v.is_finite()));
            assert!(s.cvec_weights_18.iter().all(|v| v.is_finite()));
            assert!(s.hazard.u_void.iter().all(|v| v.is_finite()));
            assert!(eng_a.hidden_state().iter().all(|v| v.is_finite()));
        }
        let frames = eng_a.timeline().snapshot_chronological();
        let bytes = crate::kinematic::encode_timeline_bytes(&frames, ChannelManifest::locked_v1().fnv64).unwrap();
        let decoded = crate::kinematic::decode_timeline_bytes(&bytes, Some(ChannelManifest::locked_v1().fnv64)).unwrap();
        assert_eq!(decoded.len(), frames.len());
    }

    #[test]
    fn cpu_20hz_throughput_benchmark_under_500us_per_tick() {
        let weights = ContinuousMindWeights::deterministic_seeded(128, 4, 16, 16, 777).unwrap();
        let mut engine = ContinuousMindEngine::new(weights, 1, 1200);
        let mut inp = ContinuousStepInput::default();
        inp.dt = 0.05;
        inp.x_obs[0] = 0.6;
        inp.x_obs[3] = 0.4;
        inp.obs_mask[0] = 1.0;
        inp.obs_mask[3] = 1.0;
        inp.plant.is_speaking = 1.0;
        inp.plant.audio_delay_ms = 240.0;

        for _ in 0..100 {
            let _ = engine.step(&inp);
        }

        let iters = 2000u64;
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for step in 0..iters {
            inp.mono_secs = step as f64 * 0.05;
            inp.obs_mask[0] = if step % 3 == 0 { 0.0 } else { 1.0 };
            let snap = engine.step(&inp);
            acc += snap.action_logits[0];
        }
        let elapsed = t0.elapsed();
        let us_per_tick = elapsed.as_secs_f64() * 1e6 / (iters as f64);
        assert!(acc.is_finite());
        println!(
            "[wife-continuous bench] H=128 Nh=4 K=16 V=16 iters={iters} total_ms={:.2} us_per_tick={us_per_tick:.2}",
            elapsed.as_secs_f64() * 1e3
        );
        #[cfg(not(debug_assertions))]
        assert!(
            us_per_tick < 500.0,
            "release 20Hz CPU budget exceeded: {us_per_tick:.2} us/tick"
        );
        #[cfg(debug_assertions)]
        assert!(
            us_per_tick < 10_000.0,
            "debug 20Hz CPU budget exceeded: {us_per_tick:.2} us/tick"
        );
    }

    fn verify_w4cm_parity_fixture(
        w4cm_path: &Path,
        fixture_path: &Path,
        atol: f32,
        rtol: f32,
    ) -> (f32, f32, f32) {
        let mut engine = ContinuousMindEngine::from_w4cm(w4cm_path, 1, 128).unwrap();
        let raw_json = std::fs::read_to_string(fixture_path).unwrap();
        let fx: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        let steps = fx["steps"]
            .as_array()
            .expect("parity fixture must contain steps array");
        assert!(!steps.is_empty());

        let mut worst_err = 0.0f32;
        let mut worst_rel = 0.0f32;
        let mut worst_tol_ratio = 0.0f32;
        let mut worst_desc = String::new();
        let mut worst_rel_desc = String::new();
        let mut worst_tol_desc = String::new();
        for (idx, step) in steps.iter().enumerate() {
            let step_name = step["name"].as_str().unwrap_or("unnamed");
            let inp_obj = &step["input"];
            let exp_obj = &step["expected"];

            let mut x_obs = [0.0f32; NUM_CHANNELS];
            let mut obs_mask = [0.0f32; NUM_CHANNELS];
            for c in 0..NUM_CHANNELS {
                x_obs[c] = inp_obj["x_obs"][c].as_f64().unwrap() as f32;
                obs_mask[c] = inp_obj["obs_mask"][c].as_f64().unwrap() as f32;
            }
            let dt = inp_obj["dt"].as_f64().unwrap() as f32;
            let event_reset = inp_obj
                .get("event_reset")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            let last_idx = inp_obj["last_action"].as_u64().unwrap_or(0) as usize;
            let plant = PlantContext {
                is_speaking: inp_obj["is_speaking"].as_f64().unwrap() as f32,
                audio_delay_ms: inp_obj["audio_delay_ms"].as_f64().unwrap() as f32,
                dwell_ms: inp_obj["dwell_ms"].as_f64().unwrap() as f32,
                rem_utt_frac: inp_obj["rem_utt_frac"].as_f64().unwrap() as f32,
                barge_in_prob: inp_obj["barge_in_prob"].as_f64().unwrap() as f32,
                last_action: ExpressionAction::from_index(last_idx).unwrap(),
                revise_feasible: inp_obj["revise_feasible"].as_f64().unwrap() as f32,
            };

            let snap = engine.step(&ContinuousStepInput {
                x_obs,
                obs_mask,
                dt,
                plant,
                event_reset,
                mono_secs: idx as f64 * 0.05,
                wall_unix_secs: 1_770_000_000.0 + idx as f64 * 0.05,
            });

            let mut step_max = 0.0f32;
            let mut step_lbl = String::new();
            let mut record = |label: &str, i_opt: Option<usize>, g: f32, e: f32| {
                assert!(
                    g.is_finite() && e.is_finite(),
                    "non-finite parity value at step {idx} ({step_name}) {label}: rust={g} py={e}"
                );
                let diff = (g - e).abs();
                let rel = diff / e.abs().max(1.0);
                let tol = atol + rtol * e.abs();
                let tol_ratio = diff / tol;
                let tag = match i_opt {
                    Some(i) => format!("{label}[{i}]"),
                    None => label.to_string(),
                };
                if diff > step_max {
                    step_max = diff;
                    step_lbl = format!("{tag} (rust={g} py={e})");
                }
                if diff > worst_err {
                    worst_err = diff;
                    worst_desc = format!("step {idx} ({step_name}) {tag} rust={g} py={e}");
                }
                if rel > worst_rel {
                    worst_rel = rel;
                    worst_rel_desc = format!("step {idx} ({step_name}) {tag} rust={g} py={e}");
                }
                if tol_ratio > worst_tol_ratio {
                    worst_tol_ratio = tol_ratio;
                    worst_tol_desc = format!(
                        "step {idx} ({step_name}) {tag} rust={g} py={e} diff={diff:.3e} tol={tol:.3e}"
                    );
                }
            };

            let vec_checks: [(&str, &[f32], &serde_json::Value); 6] = [
                (
                    "kin_feat",
                    &engine.timeline().latest().unwrap().features,
                    &exp_obj["kin_feat"],
                ),
                ("u_void", &snap.hazard.u_void, &exp_obj["u_void"]),
                ("h", engine.hidden_state(), &exp_obj["h"]),
                ("hazard_rates", &snap.hazard_rates, &exp_obj["hazard_rates"]),
                (
                    "action_logits",
                    &snap.action_logits,
                    &exp_obj["action_logits"],
                ),
                (
                    "cvec_weights_18",
                    &snap.cvec_weights_18,
                    &exp_obj["cvec_weights_18"],
                ),
            ];
            for (label, got, exp_val) in vec_checks {
                let exp = exp_val
                    .as_array()
                    .unwrap_or_else(|| panic!("missing expected '{label}' at step {idx}"));
                assert_eq!(got.len(), exp.len());
                for (i, (&g, ev)) in got.iter().zip(exp.iter()).enumerate() {
                    record(label, Some(i), g, ev.as_f64().unwrap() as f32);
                }
            }
            for (label, got, exp_val) in [
                (
                    "survival_prob",
                    snap.hazard.survival_prob,
                    &exp_obj["survival_prob"],
                ),
                ("cum_hazard", snap.hazard.cum_hazard, &exp_obj["cum_hazard"]),
                ("fw_confidence", snap.fw_confidence, &exp_obj["fw_confidence"]),
            ] {
                record(label, None, got, exp_val.as_f64().unwrap() as f32);
            }
            println!("[parity] step {idx} ({step_name}): max_abs={step_max:.3e} at {step_lbl}");
        }
        println!(
            "[parity] PyTorch <-> Rust .w4cm v2 across {} steps: worst_abs={worst_err:.3e} ({worst_desc}) | worst_rel={worst_rel:.3e} ({worst_rel_desc}) | worst_tol_ratio={worst_tol_ratio:.4} ({worst_tol_desc})",
            steps.len()
        );
        assert!(
            worst_tol_ratio <= 1.0,
            "parity exceeded atol+rtol*|py| (atol={atol:.1e}, rtol={rtol:.1e}): {worst_tol_desc}"
        );
        (worst_err, worst_rel, worst_tol_ratio)
    }

    #[test]
    fn cross_language_pytorch_w4cm_parity_within_1e5() {
        let artifacts_dir = resolve_parity_artifacts_dir();
        let w4cm_path = artifacts_dir.join("parity_tiny.w4cm");
        let fixture_path = artifacts_dir.join("parity_fixture.json");
        if !w4cm_path.is_file() || !fixture_path.is_file() {
            println!(
                "[parity] skipping external fixture (not yet generated at {})",
                w4cm_path.display()
            );
            return;
        }
        let (_worst_abs, worst_rel, _worst_tol_ratio) =
            verify_w4cm_parity_fixture(&w4cm_path, &fixture_path, 1e-5, 1e-5);
        assert!(
            worst_rel < 1e-5,
            "parity worst_rel={worst_rel:.3e} >= 1e-5"
        );
    }

    #[test]
    fn benchmark_trained_5m_and_30m_w4cm_if_present() {
        let Some(raw_path) = std::env::var_os("WIFE_ARCH8_BENCH_W4CM") else {
            println!("[bench-w4cm] skipping optional benchmark (WIFE_ARCH8_BENCH_W4CM unset)");
            return;
        };
        if raw_path.is_empty() {
            println!("[bench-w4cm] skipping optional benchmark (WIFE_ARCH8_BENCH_W4CM empty)");
            return;
        }
        let w4cm_path = PathBuf::from(raw_path);
        assert!(
            w4cm_path.is_file(),
            "WIFE_ARCH8_BENCH_W4CM path does not exist: {}",
            w4cm_path.display()
        );

        let archive = W4cmArchive::load_file(&w4cm_path, true).unwrap();
        let total_params: usize = archive.tensors.values().map(|t| t.data.len()).sum();
        let weights = ContinuousMindWeights::from_archive(&archive).unwrap();
        let h = weights.hidden_dim;
        let nh = weights.fw.num_heads;
        let k = weights.fw.key_dim;
        let v = weights.fw.val_dim;
        let d_fw = weights.fw_out_dim;
        let d_haz = weights.haz_hidden_dim;
        let d_pol = weights.pol_hidden_dim;

        if let Some(raw_parity) = std::env::var_os("WIFE_ARCH8_BENCH_PARITY") {
            if !raw_parity.is_empty() {
                let parity_path = PathBuf::from(raw_parity);
                assert!(
                    parity_path.is_file(),
                    "WIFE_ARCH8_BENCH_PARITY path does not exist: {}",
                    parity_path.display()
                );
                let (worst_abs, worst_rel, worst_tol_ratio) =
                    verify_w4cm_parity_fixture(&w4cm_path, &parity_path, 1e-5, 1e-5);
                println!(
                    "[bench-w4cm parity] file={} worst_abs={worst_abs:.3e} worst_rel={worst_rel:.3e} worst_tol_ratio={worst_tol_ratio:.4}",
                    w4cm_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown")
                );
            }
        }

        let mut engine = ContinuousMindEngine::new(weights, 1, 1200);
        let mut inp = ContinuousStepInput::default();
        inp.dt = 0.05;
        inp.x_obs[0] = 0.6;
        inp.x_obs[3] = 0.4;
        inp.obs_mask[0] = 1.0;
        inp.obs_mask[3] = 1.0;
        inp.plant.is_speaking = 1.0;
        inp.plant.audio_delay_ms = 240.0;
        inp.plant.revise_feasible = 1.0;

        for step in 0..20u64 {
            inp.mono_secs = step as f64 * 0.05;
            let _ = std::hint::black_box(engine.step(&inp));
        }

        let iters = 200u64;
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for step in 0..iters {
            inp.mono_secs = (step + 20) as f64 * 0.05;
            inp.obs_mask[0] = if step % 3 == 0 { 0.0 } else { 1.0 };
            let snap = engine.step(&inp);
            acc += snap.action_logits[0];
        }
        let elapsed = t0.elapsed();
        let acc = std::hint::black_box(acc);
        let total_ms = elapsed.as_secs_f64() * 1e3;
        let us_per_tick = elapsed.as_secs_f64() * 1e6 / (iters as f64);
        assert!(acc.is_finite());
        println!(
            "[bench-w4cm] file={} params={} ({:.2}M) H={h} Nh={nh} K={k} V={v} d_fw={d_fw} d_haz={d_haz} d_pol={d_pol} iters={iters} total_ms={total_ms:.2} us_per_tick={us_per_tick:.2} max_hz={:.1}",
            w4cm_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown"),
            total_params,
            (total_params as f64) / 1e6,
            1e6 / us_per_tick.max(1e-6),
        );
    }

    #[test]
    fn full_engine_silent_step_invariance_1x600s_vs_600x1s() {
        let mut weights = ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261230).unwrap();
        // Part A: Full weights (non-zero void_w): kinematic, hazard u_void (all 4 dims!),
        // and fast-weight matrices M_t must be strictly step-size invariant between 1x600s and 600x1s.
        let mut prime = ContinuousStepInput::default();
        prime.dt = 0.05;
        prime.x_obs[0] = 0.9;
        prime.obs_mask[0] = 1.0;
        prime.x_obs[3] = 0.6;
        prime.obs_mask[3] = 1.0;

        let mut eng_1 = ContinuousMindEngine::new(weights.clone(), 1, 64);
        let mut eng_600 = ContinuousMindEngine::new(weights.clone(), 1, 64);
        let _ = eng_1.step(&prime);
        let _ = eng_600.step(&prime);

        let mut silent_600 = ContinuousStepInput::default();
        silent_600.dt = 600.0;
        let snap_1 = eng_1.step(&silent_600);

        let mut silent_1 = ContinuousStepInput::default();
        silent_1.dt = 1.0;
        let mut snap_600 = ContinuousSnapshot::default();
        for _ in 0..600 {
            snap_600 = eng_600.step(&silent_1);
        }

        for d in 0..4 {
            assert!(
                (snap_1.hazard.u_void[d] - snap_600.hazard.u_void[d]).abs() < 1e-5,
                "u_void[{d}] not step-size invariant: 1x600={} vs 600x1={}",
                snap_1.hazard.u_void[d],
                snap_600.hazard.u_void[d]
            );
        }
        assert!((snap_1.hazard.cum_hazard - snap_600.hazard.cum_hazard).abs() < 1e-4);
        assert!((snap_1.hazard.survival_prob - snap_600.hazard.survival_prob).abs() < 1e-5);
        assert!((snap_1.hazard.wait_elapsed_secs - snap_600.hazard.wait_elapsed_secs).abs() < 1e-4);

        let fw_err = eng_1
            .fast_weights_state()
            .matrices
            .iter()
            .zip(eng_600.fast_weights_state().matrices.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(fw_err < 1e-5, "fast-weight M_t silent invariance error={fw_err}");

        let f1 = eng_1.timeline().latest().unwrap().features;
        let f600 = eng_600.timeline().latest().unwrap().features;
        let kin_err = f1
            .iter()
            .zip(f600.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(kin_err < 1e-4, "kinematic silent invariance error={kin_err}");

        // Part B: Autonomous semigroup (zero void_w): ENTIRE engine output (h, logits, cvec, fw_conf)
        // must match 1x600s vs 600x1s within 1e-5!
        weights.cfc.void_w.fill(0.0);
        let mut auto_1 = ContinuousMindEngine::new(weights.clone(), 1, 64);
        let mut auto_600 = ContinuousMindEngine::new(weights, 1, 64);
        let _ = auto_1.step(&prime);
        let _ = auto_600.step(&prime);

        let sa_1 = auto_1.step(&silent_600);
        let mut sa_600 = ContinuousSnapshot::default();
        for _ in 0..600 {
            sa_600 = auto_600.step(&silent_1);
        }
        let h_err = auto_1
            .hidden_state()
            .iter()
            .zip(auto_600.hidden_state().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let logit_err = sa_1
            .action_logits
            .iter()
            .zip(sa_600.action_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cvec_err = sa_1
            .cvec_weights_18
            .iter()
            .zip(sa_600.cvec_weights_18.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(h_err < 1e-5, "autonomous h(t) invariance error={h_err}");
        assert!(logit_err < 1e-5, "autonomous logits invariance error={logit_err}");
        assert!(cvec_err < 1e-5, "autonomous cvec invariance error={cvec_err}");
        assert!((sa_1.fw_confidence - sa_600.fw_confidence).abs() < 1e-5);
    }
}
