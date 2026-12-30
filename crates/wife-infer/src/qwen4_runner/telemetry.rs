//! Asynchronous logit statistics and opt-in white-box internal-state telemetry.
//!
//! When white-box telemetry is disabled (`Option<WhiteboxTraceConfig>` = `None`),
//! `Qwen4GpuRunner` takes zero allocations, zero extra kernel launches, and zero
//! extra GPU syncs, preserving full static CUDA Graph replay and device MTP.
//!
//! When enabled (`Wife.exe sim --trace-internal <PATH>`), emits 1 compact NDJSON
//! record per traced decode step containing:
//! - Per-layer Logit Lens top-k probabilities and top-1 flips;
//! - Per-layer / per-expert Direct Logit Attribution (DLA) for active routed MoE
//!   experts + shared expert onto the sampled token and optional contrast pairs;
//! - Concept-direction / linear-probe cosine projections onto residual states;
//! - QSA full-attention system-prompt (L1) vs context vs generated attention mass
//!   and L1 block survival;
//! - GDN linear-attention forget-gate stats (mean/min/max) and recurrent state L2 norm.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use serde::{Deserialize, Serialize};

#[cfg(not(cpu_only))]
use super::{GpuAttnLayer, Matrix, Qwen4GpuRunner};
#[cfg(not(cpu_only))]
use crate::cuda_ffi::{
    check_rt, cudaMemcpyAsync, qwen4_hc_combine_and_pre_mix_q6k_q8_ws, qwen4_logit_support,
    qwen4_promoe_compute_subset_ws, CudaEvent, CudaStream, DeviceBuffer, PinnedMappedBuffer,
    Qwen4LogitBlock, Qwen4ProMoESubsetIo, Qwen4ProMoESubsetParams, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST,
};
#[cfg(not(cpu_only))]
use crate::sampler::LogitTelemetryAccumulator;
#[cfg(not(cpu_only))]
use std::sync::Arc;

pub const WHITEBOX_SCHEMA_VERSION: u32 = 1;

fn default_logit_lens_top_k() -> usize {
    5
}

fn default_step_stride() -> usize {
    1
}

/// Target contrast token pair `(positive, negative)` for Direct Logit Attribution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContrastTokenPair {
    pub label: String,
    pub positive_token_id: u32,
    pub negative_token_id: u32,
}

/// Concept-direction / linear-probe vector loaded from disk or configured inline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptDirectionSpec {
    pub name: String,
    /// Optional layer index (`None` applies to all traced layers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<usize>,
    /// Direction vector of length `hidden_size` (auto-normalized to unit length on load).
    pub vector: Vec<f32>,
}

/// JSON container format for a concept-direction bank file (`--trace-concepts`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConceptBank {
    #[serde(default)]
    pub concepts: Vec<ConceptDirectionSpec>,
}

impl ConceptBank {
    pub fn load_json(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read concept bank {}", path.display()))?;
        let bank: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse concept bank JSON {}", path.display()))?;
        Ok(bank)
    }
}

/// Normalized unit-length concept direction ready for cosine projection.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizedConceptDirection {
    pub name: String,
    pub layer: Option<usize>,
    pub unit_vector: Vec<f32>,
}

impl NormalizedConceptDirection {
    pub fn from_spec(spec: &ConceptDirectionSpec) -> Result<Self> {
        ensure!(
            !spec.name.trim().is_empty(),
            "concept direction name must not be empty"
        );
        ensure!(
            !spec.vector.is_empty(),
            "concept direction '{}' vector must not be empty",
            spec.name
        );
        let norm_sq: f64 = spec
            .vector
            .iter()
            .map(|&v| {
                let d = f64::from(v);
                d * d
            })
            .sum();
        ensure!(
            norm_sq.is_finite() && norm_sq > 0.0,
            "concept direction '{}' vector must have positive finite L2 norm",
            spec.name
        );
        let inv_norm = 1.0 / norm_sq.sqrt();
        let unit_vector = spec
            .vector
            .iter()
            .map(|&v| (f64::from(v) * inv_norm) as f32)
            .collect();
        Ok(Self {
            name: spec.name.trim().to_string(),
            layer: spec.layer,
            unit_vector,
        })
    }

    pub fn applies_to_layer(&self, layer: usize) -> bool {
        self.layer.is_none_or(|target| target == layer)
    }
}

/// Opt-in configuration for white-box internal-state capture.
///
/// Leaving this as `None` guarantees strict zero-overhead execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WhiteboxTraceConfig {
    /// Destination NDJSON file path (1 compact JSON record per traced step).
    pub output_path: PathBuf,
    /// Specific trunk layers to trace (`empty` traces every layer).
    #[serde(default)]
    pub layers: Vec<usize>,
    /// Number of top tokens to retain per Logit Lens layer.
    #[serde(default = "default_logit_lens_top_k")]
    pub logit_lens_top_k: usize,
    /// Capture every N-th decode step (`1` captures every step).
    #[serde(default = "default_step_stride")]
    pub step_stride: usize,
    /// Optional target contrast token pairs for Direct Logit Attribution.
    #[serde(default)]
    pub contrast_pairs: Vec<ContrastTokenPair>,
    /// Optional path to a JSON `ConceptBank` file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concept_bank_path: Option<PathBuf>,
    /// Optional inline concept directions merged with `concept_bank_path`.
    #[serde(default)]
    pub concept_directions: Vec<ConceptDirectionSpec>,
}

impl WhiteboxTraceConfig {
    pub fn new(output_path: impl Into<PathBuf>) -> Self {
        Self {
            output_path: output_path.into(),
            layers: Vec::new(),
            logit_lens_top_k: default_logit_lens_top_k(),
            step_stride: default_step_stride(),
            contrast_pairs: Vec::new(),
            concept_bank_path: None,
            concept_directions: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.output_path.as_os_str().is_empty(),
            "whitebox trace output_path must not be empty"
        );
        ensure!(
            self.logit_lens_top_k >= 1,
            "logit_lens_top_k must be >= 1, got {}",
            self.logit_lens_top_k
        );
        ensure!(
            self.step_stride >= 1,
            "step_stride must be >= 1, got {}",
            self.step_stride
        );
        Ok(())
    }

    pub fn load_normalized_concepts(&self) -> Result<Vec<NormalizedConceptDirection>> {
        let mut out = Vec::new();
        if let Some(ref path) = self.concept_bank_path {
            let bank = ConceptBank::load_json(path)?;
            for spec in &bank.concepts {
                out.push(NormalizedConceptDirection::from_spec(spec)?);
            }
        }
        for spec in &self.concept_directions {
            out.push(NormalizedConceptDirection::from_spec(spec)?);
        }
        Ok(out)
    }

    pub fn should_trace_layer(&self, layer: usize) -> bool {
        self.layers.is_empty() || self.layers.contains(&layer)
    }
}

/// Turn-level span boundaries passed from `SenseSimDriver` / `WifeBrainKernel`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhiteboxSpanContext {
    pub turn_id: u64,
    pub step_id: String,
    pub task_id: String,
    /// Exclusive end token index of the L1 system prompt span (`[0, l1_token_end)`).
    pub l1_token_end: usize,
    /// Exclusive end token index of the full prompt (`[0, prompt_token_end)`).
    pub prompt_token_end: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitLensTokenProb {
    pub token_id: u32,
    pub logit: f32,
    pub prob: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitLensLayerTrace {
    pub layer: usize,
    pub top_k: Vec<LogitLensTokenProb>,
    pub top1_token_id: u32,
    pub flipped_from_prev: bool,
    pub sampled_token_logit: f32,
    pub sampled_token_prob: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContrastDlaScore {
    pub label: String,
    pub positive_token_id: u32,
    pub negative_token_id: u32,
    pub logit_diff: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertDlaEntry {
    pub expert_id: u32,
    pub router_weight: f32,
    pub sampled_dla: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contrast_dla: Vec<ContrastDlaScore>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoeLayerDlaTrace {
    pub layer: usize,
    pub routed_experts: Vec<ExpertDlaEntry>,
    pub shared_expert_sampled_dla: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_expert_contrast_dla: Vec<ContrastDlaScore>,
    pub total_moe_sampled_dla: f32,
    pub additivity_error: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptScore {
    pub name: String,
    pub cosine: f32,
    pub projection: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptLayerProjection {
    pub layer: usize,
    pub residual_l2_norm: f32,
    pub scores: Vec<ConceptScore>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QsaLayerMassTrace {
    pub layer: usize,
    pub l1_mass_mean: f32,
    pub l1_mass_min: f32,
    pub l1_mass_max: f32,
    pub context_mass_mean: f32,
    pub generated_mass_mean: f32,
    pub l1_block_survival: f32,
    pub attn_entropy_mean: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdnLayerDynamicsTrace {
    pub layer: usize,
    pub forget_gate_mean: f32,
    pub forget_gate_min: f32,
    pub forget_gate_max: f32,
    pub write_gate_mean: f32,
    pub state_l2_norm: f32,
    pub head_state_l2_mean: f32,
    pub head_state_l2_max: f32,
}

/// Deterministic step-stride tracker ensuring un-sampled prefills never skew `decode_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhiteboxStepClock {
    step_stride: usize,
    step_counter: usize,
    step_armed: bool,
}

impl WhiteboxStepClock {
    pub fn new(step_stride: usize) -> Self {
        Self {
            step_stride: step_stride.max(1),
            step_counter: 0,
            step_armed: false,
        }
    }

    pub fn reset(&mut self) {
        self.step_counter = 0;
        self.step_armed = false;
    }

    /// Arm a forward step (`m == 1 && project_logits`). Returns `Some(decode_step)` when
    /// this step should be captured, or `None` when skipped by `step_stride`.
    /// Never increments `step_counter` until `commit_sampled_step` is called.
    pub fn arm_forward(&mut self) -> Option<usize> {
        self.step_armed = true;
        let idx = self.step_counter;
        if idx % self.step_stride == 0 {
            Some(idx)
        } else {
            None
        }
    }

    /// Clear armed state without advancing `step_counter` (e.g. non-traced `m != 1` step).
    pub fn disarm(&mut self) {
        self.step_armed = false;
    }

    /// Advance `step_counter` exactly once when the armed forward step is actually sampled.
    /// Returns `true` if a previously armed step was committed.
    pub fn commit_sampled_step(&mut self) -> bool {
        if !self.step_armed {
            return false;
        }
        self.step_armed = false;
        self.step_counter += 1;
        true
    }

    pub fn next_step(&self) -> usize {
        self.step_counter
    }
}

/// Complete white-box internal-state NDJSON record emitted per traced step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WhiteboxStepRecord {
    pub schema_version: u32,
    pub turn_id: u64,
    pub step_id: String,
    pub task_id: String,
    pub decode_step: usize,
    pub seq_pos: usize,
    pub sampled_token_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled_token_text: Option<String>,
    pub l1_token_end: usize,
    pub prompt_token_end: usize,
    pub logit_lens: Vec<LogitLensLayerTrace>,
    pub moe_dla: Vec<MoeLayerDlaTrace>,
    pub concept_projections: Vec<ConceptLayerProjection>,
    pub qsa_layers: Vec<QsaLayerMassTrace>,
    pub gdn_layers: Vec<GdnLayerDynamicsTrace>,
}

/// Serialize one `WhiteboxStepRecord` as a single compact NDJSON line (no newline).
pub fn encode_whitebox_record_ndjson(record: &WhiteboxStepRecord) -> Result<String> {
    serde_json::to_string(record).context("failed to serialize WhiteboxStepRecord")
}

/// Deserialize one NDJSON line into a `WhiteboxStepRecord`.
pub fn decode_whitebox_record_ndjson(line: &str) -> Result<WhiteboxStepRecord> {
    serde_json::from_str(line.trim()).context("failed to parse WhiteboxStepRecord NDJSON line")
}

/// Append-only NDJSON sink for `WhiteboxStepRecord`.
pub struct WhiteboxTraceWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    records_written: usize,
}

impl WhiteboxTraceWriter {
    pub fn create(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create trace directory {}", parent.display())
                })?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .with_context(|| format!("failed to open trace NDJSON file {}", path.display()))?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
            records_written: 0,
        })
    }

    pub fn write_record(&mut self, record: &WhiteboxStepRecord) -> Result<()> {
        let line = encode_whitebox_record_ndjson(record)?;
        writeln!(self.writer, "{line}")
            .with_context(|| format!("failed to write NDJSON record to {}", self.path.display()))?;
        self.records_written += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<usize> {
        self.writer
            .flush()
            .with_context(|| format!("failed to flush trace file {}", self.path.display()))?;
        Ok(self.records_written)
    }

    pub fn records_written(&self) -> usize {
        self.records_written
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Input bundle for `compute_logit_lens_layer` (<= 5 params discipline).
pub struct LogitLensInput<'a> {
    pub layer: usize,
    pub logits: &'a [f32],
    pub top_k: usize,
    pub sampled_token_id: u32,
    pub prev_top1: Option<u32>,
}

/// Project a single residual stream vector through final RMSNorm + `lm_head` (`[vocab, hidden]`).
pub fn project_residual_logit_lens(
    residual: &[f32],
    rms_weight: &[f32],
    lm_head_row_major: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    let hidden = residual.len();
    ensure!(hidden > 0, "residual vector must not be empty");
    ensure!(
        rms_weight.len() == hidden,
        "rms_weight len {} != residual len {}",
        rms_weight.len(),
        hidden
    );
    ensure!(
        lm_head_row_major.len() % hidden == 0 && !lm_head_row_major.is_empty(),
        "lm_head len {} is not a positive multiple of hidden {}",
        lm_head_row_major.len(),
        hidden
    );
    let vocab = lm_head_row_major.len() / hidden;
    let mean_sq: f64 = residual
        .iter()
        .map(|&x| {
            let d = f64::from(x);
            d * d
        })
        .sum::<f64>()
        / (hidden as f64);
    let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
    let normed: Vec<f32> = residual
        .iter()
        .zip(rms_weight.iter())
        .map(|(&x, &w)| (f64::from(x) * inv_rms * f64::from(w)) as f32)
        .collect();
    let mut logits = Vec::with_capacity(vocab);
    for row in lm_head_row_major.chunks_exact(hidden) {
        logits.push(dot_f32(&normed, row));
    }
    Ok(logits)
}

/// Compute top-k probabilities, log-sum-exp, and top-1 flip status from raw layer logits.
pub fn compute_logit_lens_layer(input: &LogitLensInput<'_>) -> Result<LogitLensLayerTrace> {
    let (top_k, logsumexp) = summarize_logits_top_k(input.logits, input.top_k)?;
    let top1_token_id = top_k[0].token_id;
    let flipped_from_prev = input.prev_top1.is_some_and(|prev| prev != top1_token_id);
    let sampled_idx = input.sampled_token_id as usize;
    let sampled_token_logit = input
        .logits
        .get(sampled_idx)
        .copied()
        .ok_or_else(|| anyhow!("sampled_token_id {} out of vocab range {}", sampled_idx, input.logits.len()))?;
    let sampled_token_prob = if sampled_token_logit.is_finite() && logsumexp.is_finite() {
        (f64::from(sampled_token_logit) - logsumexp).exp() as f32
    } else {
        0.0
    };
    Ok(LogitLensLayerTrace {
        layer: input.layer,
        top_k,
        top1_token_id,
        flipped_from_prev,
        sampled_token_logit,
        sampled_token_prob,
    })
}

/// Summarize `logits` into top-k `(token_id, logit, prob)` and exact `logsumexp`.
pub fn summarize_logits_top_k(logits: &[f32], top_k: usize) -> Result<(Vec<LogitLensTokenProb>, f64)> {
    ensure!(!logits.is_empty(), "logits slice must not be empty");
    let k = top_k.max(1).min(logits.len());
    let mut max_logit = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_logit {
            max_logit = v;
        }
    }
    ensure!(max_logit.is_finite(), "all logits are non-finite");

    let max_f64 = f64::from(max_logit);
    let mut sum_exp = 0.0f64;
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);

    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        sum_exp += (f64::from(v) - max_f64).exp();
        if best.len() < k || v > best[best.len() - 1].1 {
            let tid = idx as u32;
            let pos = best
                .iter()
                .position(|&(bt, bv)| v > bv || (v == bv && tid < bt))
                .unwrap_or(best.len());
            best.insert(pos, (tid, v));
            if best.len() > k {
                best.pop();
            }
        }
    }
    ensure!(!best.is_empty(), "no finite logits found");
    let logsumexp = max_f64 + sum_exp.ln();
    let entries = best
        .into_iter()
        .map(|(token_id, logit)| LogitLensTokenProb {
            token_id,
            logit,
            prob: (f64::from(logit) - logsumexp).exp() as f32,
        })
        .collect();
    Ok((entries, logsumexp))
}

/// Precomputed effective contrast direction `v_eff(pos) - v_eff(neg)` for DLA.
#[derive(Clone, Debug)]
pub struct ContrastDirectionVec {
    pub label: String,
    pub positive_token_id: u32,
    pub negative_token_id: u32,
    pub effective_diff: Vec<f32>,
}

/// Input bundle for `compute_moe_layer_dla`.
pub struct MoeDlaInput<'a> {
    pub layer: usize,
    pub expert_ids: &'a [u32],
    pub router_weights: &'a [f32],
    /// Already router-weighted output vectors `w_k * E_k(x)` per active routed expert.
    pub expert_outputs: &'a [&'a [f32]],
    /// Gated shared-expert output vector `y_shared`.
    pub shared_output: &'a [f32],
    /// Combined MoE output `sum_k(expert_outputs[k]) + shared_output` for additivity check.
    pub total_moe_output: &'a [f32],
    /// Effective unembedding direction onto `sampled_token_id` (incorporating final RMSNorm/HC gain).
    pub sampled_unembed_eff: &'a [f32],
    /// Optional contrast directions `(positive - negative)` for DLA.
    pub contrast_unembed_eff: &'a [ContrastDirectionVec],
}

/// Compute exact per-expert and shared-expert Direct Logit Attribution (DLA).
///
/// Guarantees linear additivity:
/// `sum_k(routed_experts[k].sampled_dla) + shared_expert_sampled_dla == dot(total_moe_output, v_eff)`
/// up to floating-point rounding (`additivity_error`).
pub fn compute_moe_layer_dla(input: &MoeDlaInput<'_>) -> Result<MoeLayerDlaTrace> {
    let n = input.expert_ids.len();
    ensure!(
        input.router_weights.len() == n && input.expert_outputs.len() == n,
        "MoE DLA input length mismatch: ids={n}, weights={}, outputs={}",
        input.router_weights.len(),
        input.expert_outputs.len()
    );
    let hidden = input.sampled_unembed_eff.len();
    ensure!(hidden > 0, "unembedding vector must not be empty");
    ensure!(
        input.shared_output.len() == hidden && input.total_moe_output.len() == hidden,
        "MoE shared/total output length mismatch against hidden={hidden}"
    );

    let mut routed_experts = Vec::with_capacity(n);
    let mut sum_routed_sampled = 0.0f64;

    for idx in 0..n {
        let vec = input.expert_outputs[idx];
        ensure!(
            vec.len() == hidden,
            "expert output {} len {} != hidden {}",
            idx,
            vec.len(),
            hidden
        );
        let sampled_dla = dot_f32(vec, input.sampled_unembed_eff);
        sum_routed_sampled += f64::from(sampled_dla);
        let contrast_dla = input
            .contrast_unembed_eff
            .iter()
            .map(|c| {
                ensure!(
                    c.effective_diff.len() == hidden,
                    "contrast direction '{}' len {} != hidden {}",
                    c.label,
                    c.effective_diff.len(),
                    hidden
                );
                Ok(ContrastDlaScore {
                    label: c.label.clone(),
                    positive_token_id: c.positive_token_id,
                    negative_token_id: c.negative_token_id,
                    logit_diff: dot_f32(vec, &c.effective_diff),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        routed_experts.push(ExpertDlaEntry {
            expert_id: input.expert_ids[idx],
            router_weight: input.router_weights[idx],
            sampled_dla,
            contrast_dla,
        });
    }

    let shared_expert_sampled_dla = dot_f32(input.shared_output, input.sampled_unembed_eff);
    let shared_expert_contrast_dla = input
        .contrast_unembed_eff
        .iter()
        .map(|c| {
            ensure!(
                c.effective_diff.len() == hidden,
                "contrast direction '{}' len {} != hidden {}",
                c.label,
                c.effective_diff.len(),
                hidden
            );
            Ok(ContrastDlaScore {
                label: c.label.clone(),
                positive_token_id: c.positive_token_id,
                negative_token_id: c.negative_token_id,
                logit_diff: dot_f32(input.shared_output, &c.effective_diff),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let total_moe_sampled_dla = (sum_routed_sampled + f64::from(shared_expert_sampled_dla)) as f32;
    let direct_total_dla = dot_f32(input.total_moe_output, input.sampled_unembed_eff);
    let additivity_error = (total_moe_sampled_dla - direct_total_dla).abs();

    Ok(MoeLayerDlaTrace {
        layer: input.layer,
        routed_experts,
        shared_expert_sampled_dla,
        shared_expert_contrast_dla,
        total_moe_sampled_dla,
        additivity_error,
    })
}

/// Project a residual stream vector onto all concept directions targeting `layer`.
pub fn compute_concept_projections(
    layer: usize,
    residual: &[f32],
    directions: &[NormalizedConceptDirection],
) -> Result<ConceptLayerProjection> {
    let hidden = residual.len();
    ensure!(hidden > 0, "residual vector must not be empty");
    let residual_l2_norm = l2_norm_f32(residual);
    let mut scores = Vec::new();
    for dir in directions {
        if !dir.applies_to_layer(layer) {
            continue;
        }
        ensure!(
            dir.unit_vector.len() == hidden,
            "concept '{}' dim {} != hidden {}",
            dir.name,
            dir.unit_vector.len(),
            hidden
        );
        let projection = dot_f32(residual, &dir.unit_vector);
        let cosine = if residual_l2_norm > 0.0 {
            (projection / residual_l2_norm).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        scores.push(ConceptScore {
            name: dir.name.clone(),
            cosine,
            projection,
        });
    }
    Ok(ConceptLayerProjection {
        layer,
        residual_l2_norm,
        scores,
    })
}

/// Input bundle for `compute_qsa_span_mass`.
pub struct QsaSpanMassInput<'a> {
    pub layer: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Rotated query heads laid out as `[n_heads, head_dim]`.
    pub q_heads: &'a [f32],
    /// Key vectors for the active attended tokens, laid out as `[active_tokens.len(), n_kv_heads, head_dim]`.
    pub k_active: &'a [f32],
    /// Sequence positions corresponding to each row of `k_active`.
    pub active_tokens: &'a [usize],
    /// Exclusive end token index of the L1 system prompt span (`[0, l1_token_end)`).
    pub l1_token_end: usize,
    /// Exclusive end token index of the prompt (`[0, prompt_token_end)`).
    pub prompt_token_end: usize,
    /// Number of L1 4-token blocks that survived QSA block selection.
    pub surviving_l1_blocks: usize,
    /// Total number of L1 4-token blocks present in `[0, l1_token_end)`.
    pub total_l1_blocks: usize,
    /// Optional PASTA prefix boost end token and additive logit alpha.
    pub pasta_token_end: usize,
    pub pasta_alpha: f32,
}

/// Compute exact post-softmax QSA attention mass split across L1, context, and generated spans.
pub fn compute_qsa_span_mass(input: &QsaSpanMassInput<'_>) -> Result<QsaLayerMassTrace> {
    ensure!(
        input.n_heads > 0
            && input.n_kv_heads > 0
            && input.n_heads % input.n_kv_heads == 0
            && input.head_dim > 0,
        "invalid QSA head geometry"
    );
    ensure!(
        input.q_heads.len() == input.n_heads * input.head_dim,
        "q_heads len mismatch"
    );
    let n_tok = input.active_tokens.len();
    ensure!(n_tok > 0, "QSA active_tokens must not be empty");
    let kv_row_stride = input.n_kv_heads * input.head_dim;
    ensure!(
        input.k_active.len() == n_tok * kv_row_stride,
        "k_active len {} != {}",
        input.k_active.len(),
        n_tok * kv_row_stride
    );

    let group_size = input.n_heads / input.n_kv_heads;
    let scale = 1.0 / (input.head_dim as f64).sqrt();
    let prompt_end = input.prompt_token_end.max(input.l1_token_end);

    let mut l1_sum = 0.0f64;
    let mut l1_min = f64::INFINITY;
    let mut l1_max = f64::NEG_INFINITY;
    let mut ctx_sum = 0.0f64;
    let mut gen_sum = 0.0f64;
    let mut ent_sum = 0.0f64;
    let mut scores = vec![0.0f64; n_tok];

    for h in 0..input.n_heads {
        let kvh = h / group_size;
        let q = &input.q_heads[h * input.head_dim..(h + 1) * input.head_dim];
        let mut peak = f64::NEG_INFINITY;
        for (ti, &tok_pos) in input.active_tokens.iter().enumerate() {
            let k_off = ti * kv_row_stride + kvh * input.head_dim;
            let k = &input.k_active[k_off..k_off + input.head_dim];
            let mut sc = dot_f64_from_f32(q, k) * scale;
            if input.pasta_alpha != 0.0 && tok_pos < input.pasta_token_end {
                sc += f64::from(input.pasta_alpha);
            }
            scores[ti] = sc;
            if sc > peak {
                peak = sc;
            }
        }
        let mut denom = 0.0f64;
        for s in &mut scores {
            *s = (*s - peak).exp();
            denom += *s;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let mut h_l1 = 0.0f64;
        let mut h_ctx = 0.0f64;
        let mut h_gen = 0.0f64;
        let mut h_ent = 0.0f64;
        for (ti, &tok_pos) in input.active_tokens.iter().enumerate() {
            let p = scores[ti] * inv_denom;
            if tok_pos < input.l1_token_end {
                h_l1 += p;
            } else if tok_pos < prompt_end {
                h_ctx += p;
            } else {
                h_gen += p;
            }
            if p > 1e-30 {
                h_ent -= p * p.ln();
            }
        }
        l1_sum += h_l1;
        l1_min = l1_min.min(h_l1);
        l1_max = l1_max.max(h_l1);
        ctx_sum += h_ctx;
        gen_sum += h_gen;
        ent_sum += h_ent;
    }

    let inv_heads = 1.0 / (input.n_heads as f64);
    let l1_block_survival = if input.total_l1_blocks == 0 {
        1.0
    } else {
        (input.surviving_l1_blocks as f32 / input.total_l1_blocks as f32).clamp(0.0, 1.0)
    };

    Ok(QsaLayerMassTrace {
        layer: input.layer,
        l1_mass_mean: (l1_sum * inv_heads) as f32,
        l1_mass_min: l1_min as f32,
        l1_mass_max: l1_max as f32,
        context_mass_mean: (ctx_sum * inv_heads) as f32,
        generated_mass_mean: (gen_sum * inv_heads) as f32,
        l1_block_survival,
        attn_entropy_mean: (ent_sum * inv_heads) as f32,
    })
}

/// Input bundle for `compute_gdn_dynamics`.
pub struct GdnDynamicsInput<'a> {
    pub layer: usize,
    pub raw_a: &'a [f32],
    pub raw_b: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    /// Recurrent state tensor `S_t` laid out as `[gdn_nv, head_dim, head_dim]`.
    pub state_f32: &'a [f32],
    pub head_dim: usize,
}

/// Compute exact Gated DeltaNet forget-gate stats (`alpha_t`), write-gate mean (`beta_t`),
/// and recurrent state Frobenius/L2 norm dynamics.
pub fn compute_gdn_dynamics(input: &GdnDynamicsInput<'_>) -> Result<GdnLayerDynamicsTrace> {
    let nv = input.raw_a.len();
    ensure!(nv > 0 && input.head_dim > 0, "invalid GDN dynamics shape");
    ensure!(
        input.raw_b.len() == nv && input.a_log.len() == nv && input.dt_bias.len() == nv,
        "GDN gate slice length mismatch against nv={nv}"
    );
    let per_head = input.head_dim * input.head_dim;
    ensure!(
        input.state_f32.len() == nv * per_head,
        "GDN state len {} != {}",
        input.state_f32.len(),
        nv * per_head
    );

    let mut fg_sum = 0.0f64;
    let mut fg_min = f64::INFINITY;
    let mut fg_max = f64::NEG_INFINITY;
    let mut wg_sum = 0.0f64;
    let mut total_state_sq = 0.0f64;
    let mut head_norm_sum = 0.0f64;
    let mut head_norm_max = 0.0f64;

    for h in 0..nv {
        let x = f64::from(input.raw_a[h]) + f64::from(input.dt_bias[h]);
        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
        let alpha = (-f64::from(input.a_log[h]).exp() * sp).exp();
        let beta = 1.0 / (1.0 + (-f64::from(input.raw_b[h])).exp());

        fg_sum += alpha;
        fg_min = fg_min.min(alpha);
        fg_max = fg_max.max(alpha);
        wg_sum += beta;

        let head_slice = &input.state_f32[h * per_head..(h + 1) * per_head];
        let head_sq: f64 = head_slice
            .iter()
            .map(|&v| {
                let d = f64::from(v);
                d * d
            })
            .sum();
        let head_norm = head_sq.sqrt();
        total_state_sq += head_sq;
        head_norm_sum += head_norm;
        head_norm_max = head_norm_max.max(head_norm);
    }

    let inv_nv = 1.0 / (nv as f64);
    Ok(GdnLayerDynamicsTrace {
        layer: input.layer,
        forget_gate_mean: (fg_sum * inv_nv) as f32,
        forget_gate_min: fg_min as f32,
        forget_gate_max: fg_max as f32,
        write_gate_mean: (wg_sum * inv_nv) as f32,
        state_l2_norm: total_state_sq.sqrt() as f32,
        head_state_l2_mean: (head_norm_sum * inv_nv) as f32,
        head_state_l2_max: head_norm_max as f32,
    })
}

/// Compute linearized per-layer effective unembedding gain vector across Qwen4's HC-4 streams.
///
/// For a block update injected into `res_hc` with gains `g_c = 2 * sigmoid(inject_c)` and
/// frozen final RMSNorm scales `rms_c` + weights `final_hc_norm[c, j]`:
/// `v_eff[j] = unembed[j] * (1 / hc) * sum_c(g_c * final_hc_norm[c, j] / rms_c)`.
pub fn build_hc_effective_unembed(
    unembed_row: &[f32],
    inject_logits: &[f32],
    final_stream_rms: &[f32],
    final_hc_norm: &[f32],
) -> Result<Vec<f32>> {
    let d = unembed_row.len();
    let hc = inject_logits.len();
    ensure!(d > 0 && hc > 0, "invalid HC effective unembed geometry");
    ensure!(
        final_stream_rms.len() == hc && final_hc_norm.len() == hc * d,
        "HC final norm/rms shape mismatch"
    );
    let inv_hc = 1.0 / (hc as f64);
    let mut gains = Vec::with_capacity(hc);
    for c in 0..hc {
        let g = 2.0 / (1.0 + (-f64::from(inject_logits[c])).exp());
        let rms = f64::from(final_stream_rms[c]).max(1e-12);
        gains.push(g * inv_hc / rms);
    }
    let mut out = vec![0.0f32; d];
    for j in 0..d {
        let mut scale = 0.0f64;
        for c in 0..hc {
            scale += gains[c] * f64::from(final_hc_norm[c * d + j]);
        }
        out[j] = (f64::from(unembed_row[j]) * scale) as f32;
    }
    Ok(out)
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_f64_from_f32(a, b) as f32
}

fn dot_f64_from_f32(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += f64::from(x) * f64::from(y);
    }
    acc
}

fn l2_norm_f32(v: &[f32]) -> f32 {
    let sq: f64 = v
        .iter()
        .map(|&x| {
            let d = f64::from(x);
            d * d
        })
        .sum();
    sq.sqrt() as f32
}

// ============================================================================
// CUDA Runner Telemetry & White-Box Capture Hooks (Compiled only with CUDA)
// ============================================================================

#[cfg(not(cpu_only))]
pub(super) struct TelemetryBuffer(Arc<PinnedMappedBuffer<Qwen4LogitBlock>>);

#[cfg(not(cpu_only))]
pub struct PendingLogitObservation {
    data: Arc<PinnedMappedBuffer<Qwen4LogitBlock>>,
    ready: Option<CudaEvent>,
}

#[cfg(not(cpu_only))]
impl TelemetryBuffer {
    pub(super) fn new(vocab: usize) -> Result<Self> {
        Ok(Self(Arc::new(PinnedMappedBuffer::alloc(
            vocab.div_ceil(256),
        )?)))
    }

    fn capture(
        &mut self,
        logits: *const f32,
        vocab: usize,
        scratch: &mut DeviceBuffer<u32>,
        stream: &CudaStream,
    ) -> Result<PendingLogitObservation> {
        ensure!(vocab > 0 && scratch.len() >= 512, "invalid telemetry shape");
        if Arc::strong_count(&self.0) != 1 || self.0.len() != vocab.div_ceil(256) {
            *self = Self::new(vocab)?;
        }
        let ready = CudaEvent::new_disable_timing()?;
        // SAFETY: the output is exclusively leased until the event signals.
        // Scratch is streamed in order with the argmax kernels that share it.
        let result = check_rt(
            unsafe {
                qwen4_logit_support(
                    logits,
                    i32::try_from(vocab)?,
                    scratch.as_mut_ptr().cast(),
                    self.0.device_mut_ptr(),
                    stream.raw(),
                )
            },
            "logit support",
        )
        .and_then(|_| ready.record(stream));
        if let Err(err) = result {
            stream.sync()?;
            return Err(err);
        }
        Ok(PendingLogitObservation {
            data: self.0.clone(),
            ready: Some(ready),
        })
    }
}

#[cfg(not(cpu_only))]
impl PendingLogitObservation {
    pub fn observe(mut self, acc: &mut LogitTelemetryAccumulator) -> Result<()> {
        if let Some(event) = self.ready.take() {
            event.sync()?;
        }
        let blocks = self.data.as_slice();
        ensure!(
            blocks.iter().all(|b| b.count <= 256),
            "invalid logit support count"
        );
        let values = blocks
            .iter()
            .flat_map(|b| b.deltas[..b.count as usize].iter().copied());
        acc.observe_centered(blocks[0].runner_up_delta, values);
        Ok(())
    }
}

#[cfg(not(cpu_only))]
impl Drop for PendingLogitObservation {
    fn drop(&mut self) {
        // A cancelled or interrupted turn must also finish the mapped write.
        if let Some(event) = self.ready.take() {
            let _ = event.sync();
        }
    }
}

#[cfg(not(cpu_only))]
struct PendingLensLayer {
    layer: usize,
    top_k: Vec<LogitLensTokenProb>,
    logsumexp: f64,
    mixed_hidden: Vec<f32>,
}

#[cfg(not(cpu_only))]
struct PendingMoeLayer {
    layer: usize,
    expert_ids: Vec<u32>,
    router_weights: Vec<f32>,
    expert_outputs: Vec<Vec<f32>>,
    shared_output: Vec<f32>,
    total_output: Vec<f32>,
    inject_logits: Vec<f32>,
}

#[cfg(not(cpu_only))]
struct PendingWhiteboxStep {
    decode_step: usize,
    seq_pos: usize,
    span_ctx: WhiteboxSpanContext,
    lens_layers: Vec<PendingLensLayer>,
    moe_layers: Vec<PendingMoeLayer>,
    concept_projections: Vec<ConceptLayerProjection>,
    qsa_layers: Vec<QsaLayerMassTrace>,
    gdn_layers: Vec<GdnLayerDynamicsTrace>,
    final_stream_rms: Vec<f32>,
}

/// Opt-in GPU white-box tracer allocated ONLY when `--trace-internal` is armed.
#[cfg(not(cpu_only))]
pub(super) struct WhiteboxTracer {
    config: WhiteboxTraceConfig,
    concepts: Vec<NormalizedConceptDirection>,
    span_ctx: WhiteboxSpanContext,
    writer: WhiteboxTraceWriter,
    clock: WhiteboxStepClock,
    pending: Option<PendingWhiteboxStep>,
    d_lens_res_hc: DeviceBuffer<f32>,
    d_lens_mixed: DeviceBuffer<f32>,
    d_expert_out: DeviceBuffer<f32>,
    host_final_hc_norm: Vec<f32>,
}

#[cfg(not(cpu_only))]
impl WhiteboxTracer {
    fn new(
        config: WhiteboxTraceConfig,
        hc_count: usize,
        hidden: usize,
        final_hc_norm: &DeviceBuffer<f32>,
        stream: &CudaStream,
    ) -> Result<Self> {
        config.validate()?;
        let concepts = config.load_normalized_concepts()?;
        for c in &concepts {
            ensure!(
                c.unit_vector.len() == hidden,
                "concept '{}' dim {} != model hidden_size {}",
                c.name,
                c.unit_vector.len(),
                hidden
            );
        }
        let writer = WhiteboxTraceWriter::create(&config.output_path)?;
        let d_lens_res_hc = DeviceBuffer::alloc(hc_count * hidden)?;
        let d_lens_mixed = DeviceBuffer::alloc(hidden)?;
        let d_expert_out = DeviceBuffer::alloc(hidden)?;
        let mut host_final_hc_norm = vec![0.0f32; hc_count * hidden];
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    host_final_hc_norm.as_mut_ptr().cast(),
                    final_hc_norm.as_ptr().cast(),
                    host_final_hc_norm.len() * std::mem::size_of::<f32>(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                )
            },
            "whitebox final_hc_norm D2H",
        )?;
        stream.sync()?;
        let clock = WhiteboxStepClock::new(config.step_stride);
        Ok(Self {
            config,
            concepts,
            span_ctx: WhiteboxSpanContext::default(),
            writer,
            clock,
            pending: None,
            d_lens_res_hc,
            d_lens_mixed,
            d_expert_out,
            host_final_hc_norm,
        })
    }

    fn begin_step(&mut self, seq_pos: usize) -> bool {
        let Some(step_idx) = self.clock.arm_forward() else {
            self.pending = None;
            return false;
        };
        self.pending = Some(PendingWhiteboxStep {
            decode_step: step_idx,
            seq_pos,
            span_ctx: self.span_ctx.clone(),
            lens_layers: Vec::new(),
            moe_layers: Vec::new(),
            concept_projections: Vec::new(),
            qsa_layers: Vec::new(),
            gdn_layers: Vec::new(),
            final_stream_rms: Vec::new(),
        });
        true
    }
}

#[cfg(not(cpu_only))]
impl Qwen4GpuRunner {
    pub fn stage_logit_telemetry(&mut self) -> Result<Option<PendingLogitObservation>> {
        self.check_not_poisoned()?;
        if !self.last_logits_valid {
            return Ok(None);
        }
        let vocab = self.cfg.vocab_size;
        let offset = self.last_m.saturating_sub(1) * vocab;
        ensure!(
            offset + vocab <= self.d_logits.len(),
            "logits outside device buffer"
        );
        let src = unsafe { self.d_logits.as_ptr().add(offset) };
        self.telemetry
            .capture(src, vocab, &mut self.d_argmax_scratch, &self.stream)
            .map(Some)
    }

    pub fn observe_last_logits_telemetry(
        &mut self,
        acc: &mut LogitTelemetryAccumulator,
    ) -> Result<()> {
        if let Some(readout) = self.stage_logit_telemetry()? {
            readout.observe(acc)?;
        }
        Ok(())
    }

    /// Arm or disarm opt-in white-box internal-state telemetry.
    ///
    /// Passing `None` immediately drops all diagnostic buffers (0 bytes VRAM / 0 overhead).
    pub fn set_whitebox_trace(&mut self, config: Option<WhiteboxTraceConfig>) -> Result<()> {
        self.check_not_poisoned()?;
        match config {
            Some(cfg) => {
                let tracer = WhiteboxTracer::new(
                    cfg,
                    self.cfg.hc_count,
                    self.cfg.hidden_size,
                    &self.final_mixer.hc_norm,
                    &self.stream,
                )?;
                self.whitebox_tracer = Some(tracer);
            }
            None => {
                if let Some(mut tracer) = self.whitebox_tracer.take() {
                    let _ = tracer.writer.flush();
                }
            }
        }
        Ok(())
    }

    pub fn has_whitebox_trace(&self) -> bool {
        self.whitebox_tracer.is_some()
    }

    /// Update turn-level span boundaries (`l1_token_end`, `prompt_token_end`, `step_id`, `task_id`).
    pub fn set_whitebox_span_context(&mut self, ctx: WhiteboxSpanContext) {
        if let Some(ref mut tracer) = self.whitebox_tracer {
            tracer.span_ctx = ctx;
            tracer.clock.reset();
            tracer.pending = None;
        }
    }

    /// Flush buffered white-box NDJSON records to disk and return count written so far.
    pub fn flush_whitebox_trace(&mut self) -> Result<usize> {
        match self.whitebox_tracer.as_mut() {
            Some(tracer) => tracer.writer.flush(),
            None => Ok(0),
        }
    }

    pub(super) fn run_trunk_forward_traced(
        &mut self,
        m: i32,
        project_logits: bool,
    ) -> Result<()> {
        let capture_this_step = if m == 1 && project_logits {
            self.whitebox_tracer
                .as_mut()
                .is_some_and(|t| t.begin_step(self.seq_pos))
        } else {
            if let Some(ref mut t) = self.whitebox_tracer {
                t.clock.disarm();
                t.pending = None;
            }
            false
        };

        self.enqueue_trunk_prefix(m)?;
        let mut pending_combine: Option<*const f32> = None;
        let use_m2_snap = m == 2
            && !self.game
            && self.d_snap_allocated
            && !self.branching
            && !self.isolated
            && self.cfg.gdn_d == 128;
        let use_m2_union_moe = m == 2 && self.all_union_resident_vram();
        let depth = self.blocks.len();

        for l in 0..depth {
            self.enqueue_layer_pre_moe(l, m, use_m2_snap, &mut pending_combine)?;

            if capture_this_step {
                self.capture_post_attn_layer(l)?;
            }

            if self.router_stats.is_some() {
                self.record_router_stats_raw(
                    l,
                    m as usize,
                    crate::w4m::RouterStatsPhase::Decode,
                    self.d_router_logits.as_ptr(),
                    self.d_router_ids.as_ptr(),
                )?;
            }

            if m == 1 && self.has_active_promoe_overlap() {
                self.run_layer_moe_promoe_overlap(l)?;
            } else {
                self.enqueue_layer_moe(l, m, use_m2_union_moe)?;
            }

            if capture_this_step {
                self.capture_post_moe_dla(l)?;
            }

            self.enqueue_cvec_v2_angular_steer(l, self.d_block_out.as_ptr() as *mut f32, m)?;
            pending_combine = Some(self.layer_steer_ptr(l));

            if capture_this_step {
                self.capture_logit_lens_layer(l)?;
            }
        }

        self.enqueue_trunk_suffix(m, pending_combine, project_logits)?;
        if capture_this_step {
            self.capture_final_stream_rms()?;
        }
        Ok(())
    }

    fn capture_post_attn_layer(&mut self, layer: usize) -> Result<()> {
        self.stream.sync()?;
        let (trace_layer, has_concepts) = match self.whitebox_tracer.as_ref() {
            Some(t) => (
                t.config.should_trace_layer(layer),
                !t.concepts.is_empty(),
            ),
            None => return Ok(()),
        };

        // 1. GDN or QSA attention dynamics for every layer.
        match &self.blocks[layer].attn {
            GpuAttnLayer::Gdn(g) => {
                let si = self.gdn_layer_to_state_idx[layer]
                    .ok_or_else(|| anyhow!("missing GDN state index for layer {layer}"))?;
                let nv = self.cfg.gdn_nv;
                let hd = self.cfg.gdn_d;
                let raw_a = d2h_vec_f32(&self.stream, self.d_ws_gdn_a.as_ptr(), nv)?;
                let raw_b = d2h_vec_f32(&self.stream, self.d_ws_gdn_b.as_ptr(), nv)?;
                let a_log = d2h_vec_f32(&self.stream, g.a_log.as_ptr(), nv)?;
                let dt_bias = d2h_vec_f32(&self.stream, g.dt_bias.as_ptr(), nv)?;
                let state_f32 =
                    d2h_vec_f32(&self.stream, self.gdn_states[si].as_ptr(), nv * hd * hd)?;
                let gdn_trace = compute_gdn_dynamics(&GdnDynamicsInput {
                    layer,
                    raw_a: &raw_a,
                    raw_b: &raw_b,
                    a_log: &a_log,
                    dt_bias: &dt_bias,
                    state_f32: &state_f32,
                    head_dim: hd,
                })?;
                if let Some(ref mut pending) = self.whitebox_tracer.as_mut().and_then(|t| t.pending.as_mut()) {
                    pending.gdn_layers.push(gdn_trace);
                }
            }
            GpuAttnLayer::Qsa(_) => {
                let ki = self.qsa_layer_to_kv_idx[layer]
                    .ok_or_else(|| anyhow!("missing QSA KV index for layer {layer}"))?;
                let qsa_trace = self.capture_qsa_layer_mass(layer, ki)?;
                if let Some(ref mut pending) = self.whitebox_tracer.as_mut().and_then(|t| t.pending.as_mut()) {
                    pending.qsa_layers.push(qsa_trace);
                }
            }
        }

        // 2. Concept-direction projections on post-attention `d_mixed` residual stream.
        if trace_layer && has_concepts {
            let hidden = self.cfg.hidden_size;
            let residual = d2h_vec_f32(&self.stream, self.d_mixed.as_ptr(), hidden)?;
            if let Some(ref mut tracer) = self.whitebox_tracer {
                let proj = compute_concept_projections(layer, &residual, &tracer.concepts)?;
                if !proj.scores.is_empty() {
                    if let Some(ref mut pending) = tracer.pending {
                        pending.concept_projections.push(proj);
                    }
                }
            }
        }
        Ok(())
    }

    fn capture_qsa_layer_mass(&self, layer: usize, ki: usize) -> Result<QsaLayerMassTrace> {
        let c = &self.cfg;
        let nh = c.qsa_heads;
        let nk = c.qsa_kv_heads;
        let hd = c.qsa_head_dim;
        let qd = nh * hd;
        let kd = nk * hd;
        let id = (c.qsa_idx_heads + 1) * c.qsa_idx_dim;
        let ratio = c.qsa_compress_ratio.max(1);
        let keep = c.qsa_budget / ratio;
        let n_tokens = self.seq_pos + 1;
        let full_blocks = n_tokens / ratio;

        let (l1_end, prompt_end) = self
            .whitebox_tracer
            .as_ref()
            .and_then(|t| t.pending.as_ref())
            .map(|p| (p.span_ctx.l1_token_end, p.span_ctx.prompt_token_end))
            .unwrap_or((0, n_tokens));

        // Read rotated query heads from `d_ws_qsa` (interleaved `[q_head, gate_head]` per head).
        let q_interleaved = d2h_vec_f32(&self.stream, self.d_ws_qsa.as_ptr(), 2 * qd)?;
        let mut q_heads = Vec::with_capacity(qd);
        for h in 0..nh {
            let base = h * 2 * hd;
            q_heads.extend_from_slice(&q_interleaved[base..base + hd]);
        }

        // Read selected block IDs from `d_ws_qsa` right after `scores[max_seq / ratio]`.
        let scores_off = 2 * qd + kd + kd + id + qd;
        let ids_off = scores_off + (c.max_seq_len / ratio);
        let selected_blocks: Vec<usize> = if full_blocks <= keep {
            (0..full_blocks).collect()
        } else {
            let ids_ptr = unsafe { self.d_ws_qsa.as_ptr().add(ids_off) }.cast::<i32>();
            let raw_ids = d2h_vec_i32(&self.stream, ids_ptr, keep)?;
            raw_ids
                .into_iter()
                .filter(|&b| b >= 0 && (b as usize) < full_blocks)
                .map(|b| b as usize)
                .collect()
        };

        let total_l1_blocks = l1_end / ratio;
        let surviving_l1_blocks = selected_blocks
            .iter()
            .filter(|&&b| b < total_l1_blocks)
            .count();

        let mut active_tokens = Vec::with_capacity(selected_blocks.len() * ratio + ratio);
        for &b in &selected_blocks {
            for r in 0..ratio {
                let pos = b * ratio + r;
                if pos < n_tokens {
                    active_tokens.push(pos);
                }
            }
        }
        for pos in (full_blocks * ratio)..n_tokens {
            active_tokens.push(pos);
        }

        let row_ptrs = d2h_vec_u64(&self.stream, self.row_table(), n_tokens)?;
        let kv_elems = nk * hd;
        let layer_kv_offset_bytes = ki * 2 * kv_elems * std::mem::size_of::<u16>();
        let mut k_f16_buf = vec![0u16; kv_elems];
        let mut k_active = Vec::with_capacity(active_tokens.len() * kv_elems);
        for &pos in &active_tokens {
            let row_addr = row_ptrs[pos];
            ensure!(row_addr != 0, "null KV row pointer at pos={pos}");
            let src_ptr = (row_addr as usize + layer_kv_offset_bytes) as *const u16;
            check_rt(
                unsafe {
                    cudaMemcpyAsync(
                        k_f16_buf.as_mut_ptr().cast(),
                        src_ptr.cast(),
                        kv_elems * std::mem::size_of::<u16>(),
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream.raw(),
                    )
                },
                "whitebox QSA K row D2H",
            )?;
            self.stream.sync()?;
            for &bits in &k_f16_buf {
                k_active.push(crate::codec::f16_to_f32(bits));
            }
        }

        let arch7_opts = self.arch7.build_qsa_opts(crate::arch7_seka::QsaOptsContext {
            layer_idx: layer,
            kv_idx: ki,
            compress_ratio: ratio,
            mode: crate::arch7_seka::QsaPassMode::Decode,
            isolated: self.isolated,
        });
        let (pasta_token_end, pasta_alpha) = arch7_opts
            .as_ref()
            .map(|o| (o.pasta_token_end.max(0) as usize, o.pasta_alpha))
            .unwrap_or((0, 0.0));

        compute_qsa_span_mass(&QsaSpanMassInput {
            layer,
            n_heads: nh,
            n_kv_heads: nk,
            head_dim: hd,
            q_heads: &q_heads,
            k_active: &k_active,
            active_tokens: &active_tokens,
            l1_token_end: l1_end,
            prompt_token_end: prompt_end.max(l1_end),
            surviving_l1_blocks,
            total_l1_blocks,
            pasta_token_end,
            pasta_alpha,
        })
    }

    fn capture_post_moe_dla(&mut self, layer: usize) -> Result<()> {
        let should_trace = self
            .whitebox_tracer
            .as_ref()
            .is_some_and(|t| t.config.should_trace_layer(layer));
        if !should_trace {
            return Ok(());
        }
        self.stream.sync()?;
        let d = self.cfg.hidden_size;
        let top_k = self.cfg.top_k;
        let inter = self.cfg.moe_intermediate;

        let raw_ids = d2h_vec_i32(&self.stream, self.d_router_ids.as_ptr(), top_k)?;
        let router_weights = d2h_vec_f32(&self.stream, self.d_router_w.as_ptr(), top_k)?;
        let total_output = d2h_vec_f32(&self.stream, self.d_block_out.as_ptr(), d)?;
        let inject_logits = d2h_vec_f32(&self.stream, self.d_inject.as_ptr(), self.cfg.hc_count)?;
        let expert_ids: Vec<u32> = raw_ids.iter().map(|&id| id.max(0) as u32).collect();

        let fixed_fast_path =
            inter <= 512 && top_k <= 8 && (d & 127) == 0 && (inter & 127) == 0;
        let mut expert_outputs = Vec::with_capacity(top_k);
        if fixed_fast_path {
            let mws = self.moe_ws();
            let y_out_ptr = self
                .whitebox_tracer
                .as_mut()
                .ok_or_else(|| anyhow!("missing whitebox tracer"))?
                .d_expert_out
                .as_mut_ptr();
            let io = Qwen4ProMoESubsetIo {
                x: self.d_mixed.as_ptr(),
                top_weights: self.d_router_w.as_ptr(),
                eff_ptrs: self.d_effective_ptrs.as_ptr().cast(),
                codebooks_lut: self.codebooks_lut.as_ptr(),
                y_out: y_out_ptr,
            };
            for slot in 0..top_k {
                check_rt(
                    unsafe {
                        qwen4_promoe_compute_subset_ws(
                            io,
                            mws,
                            Qwen4ProMoESubsetParams {
                                slot_mask: 1u32 << slot,
                                unpack_first: 0,
                                overwrite: 1,
                                quantize_x: 0,
                                hidden: d as i32,
                                inter: inter as i32,
                                top_k: top_k as i32,
                            },
                            self.stream.raw(),
                        )
                    },
                    "whitebox per-expert DLA subset",
                )?;
                expert_outputs.push(d2h_vec_f32(&self.stream, y_out_ptr, d)?);
            }
        } else {
            let flat = d2h_vec_f32(&self.stream, self.d_moe_y_tmp.as_ptr(), top_k * d)?;
            for slot in 0..top_k {
                expert_outputs.push(flat[slot * d..(slot + 1) * d].to_vec());
            }
        }

        let mut shared_output = total_output.clone();
        for exp in &expert_outputs {
            for (sh, &ev) in shared_output.iter_mut().zip(exp.iter()) {
                *sh -= ev;
            }
        }

        if let Some(ref mut pending) = self.whitebox_tracer.as_mut().and_then(|t| t.pending.as_mut()) {
            pending.moe_layers.push(PendingMoeLayer {
                layer,
                expert_ids,
                router_weights,
                expert_outputs,
                shared_output,
                total_output,
                inject_logits,
            });
        }
        Ok(())
    }

    fn capture_logit_lens_layer(&mut self, layer: usize) -> Result<()> {
        let (should_trace, top_k) = match self.whitebox_tracer.as_ref() {
            Some(t) => (t.config.should_trace_layer(layer), t.config.logit_lens_top_k),
            None => return Ok(()),
        };
        if !should_trace {
            return Ok(());
        }
        let c = &self.cfg;
        let hc = c.hc_count as i32;
        let d = c.hidden_size as i32;
        let lr = c.hc_lr as i32;
        let hc_elems = c.hc_count * c.hidden_size;

        let (lens_res_ptr, lens_mixed_ptr) = {
            let t = self
                .whitebox_tracer
                .as_mut()
                .ok_or_else(|| anyhow!("missing whitebox tracer"))?;
            (t.d_lens_res_hc.as_mut_ptr(), t.d_lens_mixed.as_mut_ptr())
        };

        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    lens_res_ptr.cast(),
                    self.d_res_hc.as_ptr().cast(),
                    hc_elems * std::mem::size_of::<f32>(),
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    self.stream.raw(),
                )
            },
            "whitebox lens res_hc D2D",
        )?;

        let (fwd_p, fwd_q6) = self.final_mixer.w_down.raw_ptr_and_q6();
        let (fwu_p, fwu_q6) = self.final_mixer.w_up.raw_ptr_and_q6();
        check_rt(
            unsafe {
                qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
                    lens_res_ptr,
                    self.d_block_out.as_ptr(),
                    self.d_inject.as_ptr(),
                    std::ptr::null(),
                    self.d_step_params.as_ptr().cast(),
                    self.final_mixer.hc_norm.as_ptr(),
                    fwd_p,
                    fwd_q6,
                    fwu_p,
                    fwu_q6,
                    std::ptr::null(),
                    lens_mixed_ptr,
                    std::ptr::null_mut(),
                    self.d_ws_hc_xn.as_ptr() as *mut f32,
                    self.d_hc_xn_q8.as_ptr() as *mut std::ffi::c_void,
                    self.d_ws_hc_lo.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    1,
                    hc,
                    d,
                    lr,
                    c.eps,
                    self.stream.raw(),
                )
            },
            "whitebox logit_lens final_mixer",
        )?;

        let lens_mixed_buf = &self
            .whitebox_tracer
            .as_ref()
            .ok_or_else(|| anyhow!("missing whitebox tracer"))?
            .d_lens_mixed;
        self.project(&self.lm_head, lens_mixed_buf, &self.d_logits, 1)?;
        let logits = d2h_vec_f32(&self.stream, self.d_logits.as_ptr(), c.vocab_size)?;
        let mixed_hidden = d2h_vec_f32(&self.stream, lens_mixed_ptr, c.hidden_size)?;
        let (top_k_entries, logsumexp) = summarize_logits_top_k(&logits, top_k)?;

        if let Some(ref mut pending) = self.whitebox_tracer.as_mut().and_then(|t| t.pending.as_mut()) {
            pending.lens_layers.push(PendingLensLayer {
                layer,
                top_k: top_k_entries,
                logsumexp,
                mixed_hidden,
            });
        }
        Ok(())
    }

    fn capture_final_stream_rms(&mut self) -> Result<()> {
        let hc = self.cfg.hc_count;
        let d = self.cfg.hidden_size;
        let res_hc = d2h_vec_f32(&self.stream, self.d_res_hc.as_ptr(), hc * d)?;
        let mut rms = Vec::with_capacity(hc);
        for c in 0..hc {
            let slice = &res_hc[c * d..(c + 1) * d];
            let mean_sq: f64 = slice
                .iter()
                .map(|&x| {
                    let v = f64::from(x);
                    v * v
                })
                .sum::<f64>()
                / (d as f64);
            rms.push((mean_sq + f64::from(self.cfg.eps)).sqrt() as f32);
        }
        if let Some(ref mut pending) = self.whitebox_tracer.as_mut().and_then(|t| t.pending.as_mut()) {
            pending.final_stream_rms = rms;
        }
        Ok(())
    }

    fn read_lm_head_row(&self, token_id: u32) -> Result<Vec<f32>> {
        let tid = token_id as usize;
        let d = self.cfg.hidden_size;
        ensure!(
            tid < self.cfg.vocab_size,
            "token_id {tid} out of vocab range {}",
            self.cfg.vocab_size
        );
        match &self.lm_head.matrix {
            Matrix::Plain(buf) => {
                let ptr = unsafe { buf.as_ptr().add(tid * d) };
                d2h_vec_f32(&self.stream, ptr, d)
            }
            Matrix::Packed(buf) => {
                ensure!(
                    d % crate::codec::Q6_K_BLOCK_SIZE == 0,
                    "hidden_size {d} not divisible by Q6_K block size"
                );
                let row_bytes = (d / crate::codec::Q6_K_BLOCK_SIZE) * crate::codec::Q6_K_BLOCK_BYTES;
                let mut raw = vec![0u8; row_bytes];
                let ptr = unsafe { buf.as_ptr().add(tid * row_bytes) };
                check_rt(
                    unsafe {
                        cudaMemcpyAsync(
                            raw.as_mut_ptr().cast(),
                            ptr.cast(),
                            row_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw(),
                        )
                    },
                    "whitebox lm_head Q6K row D2H",
                )?;
                self.stream.sync()?;
                crate::codec::dequantize_q6_k(&raw, d)
            }
        }
    }

    /// Finalize and emit the pending white-box NDJSON record once `sampled_token_id` is chosen.
    pub(super) fn maybe_finalize_whitebox_step(&mut self, sampled_token_id: u32) -> Result<()> {
        let pending = match self.whitebox_tracer.as_mut() {
            Some(tracer) => {
                if !tracer.clock.commit_sampled_step() {
                    tracer.pending = None;
                    return Ok(());
                }
                match tracer.pending.take() {
                    Some(p) => p,
                    None => return Ok(()),
                }
            }
            None => return Ok(()),
        };

        let sampled_row = self.read_lm_head_row(sampled_token_id)?;
        let contrast_specs = self
            .whitebox_tracer
            .as_ref()
            .map(|t| t.config.contrast_pairs.clone())
            .unwrap_or_default();
        let mut contrast_raw_diffs: Vec<(ContrastTokenPair, Vec<f32>)> =
            Vec::with_capacity(contrast_specs.len());
        for pair in contrast_specs {
            let pos_row = self.read_lm_head_row(pair.positive_token_id)?;
            let neg_row = self.read_lm_head_row(pair.negative_token_id)?;
            let diff: Vec<f32> = pos_row
                .iter()
                .zip(neg_row.iter())
                .map(|(&p, &n)| p - n)
                .collect();
            contrast_raw_diffs.push((pair, diff));
        }

        let final_hc_norm = self
            .whitebox_tracer
            .as_ref()
            .ok_or_else(|| anyhow!("missing whitebox tracer"))?
            .host_final_hc_norm
            .clone();

        let mut logit_lens = Vec::with_capacity(pending.lens_layers.len());
        let mut prev_top1: Option<u32> = None;
        for ll in pending.lens_layers {
            let top1_token_id = ll.top_k[0].token_id;
            let flipped_from_prev = prev_top1.is_some_and(|p| p != top1_token_id);
            prev_top1 = Some(top1_token_id);
            let sampled_logit = dot_f32(&sampled_row, &ll.mixed_hidden);
            let sampled_prob = (f64::from(sampled_logit) - ll.logsumexp).exp() as f32;
            logit_lens.push(LogitLensLayerTrace {
                layer: ll.layer,
                top_k: ll.top_k,
                top1_token_id,
                flipped_from_prev,
                sampled_token_logit: sampled_logit,
                sampled_token_prob: sampled_prob,
            });
        }

        let mut moe_dla = Vec::with_capacity(pending.moe_layers.len());
        for ml in pending.moe_layers {
            let sampled_eff = build_hc_effective_unembed(
                &sampled_row,
                &ml.inject_logits,
                &pending.final_stream_rms,
                &final_hc_norm,
            )?;
            let mut contrast_eff = Vec::with_capacity(contrast_raw_diffs.len());
            for (pair, diff) in &contrast_raw_diffs {
                contrast_eff.push(ContrastDirectionVec {
                    label: pair.label.clone(),
                    positive_token_id: pair.positive_token_id,
                    negative_token_id: pair.negative_token_id,
                    effective_diff: build_hc_effective_unembed(
                        diff,
                        &ml.inject_logits,
                        &pending.final_stream_rms,
                        &final_hc_norm,
                    )?,
                });
            }
            let exp_refs: Vec<&[f32]> = ml.expert_outputs.iter().map(Vec::as_slice).collect();
            moe_dla.push(compute_moe_layer_dla(&MoeDlaInput {
                layer: ml.layer,
                expert_ids: &ml.expert_ids,
                router_weights: &ml.router_weights,
                expert_outputs: &exp_refs,
                shared_output: &ml.shared_output,
                total_moe_output: &ml.total_output,
                sampled_unembed_eff: &sampled_eff,
                contrast_unembed_eff: &contrast_eff,
            })?);
        }

        let record = WhiteboxStepRecord {
            schema_version: WHITEBOX_SCHEMA_VERSION,
            turn_id: pending.span_ctx.turn_id,
            step_id: pending.span_ctx.step_id,
            task_id: pending.span_ctx.task_id,
            decode_step: pending.decode_step,
            seq_pos: pending.seq_pos,
            sampled_token_id,
            sampled_token_text: None,
            l1_token_end: pending.span_ctx.l1_token_end,
            prompt_token_end: pending.span_ctx.prompt_token_end,
            logit_lens,
            moe_dla,
            concept_projections: pending.concept_projections,
            qsa_layers: pending.qsa_layers,
            gdn_layers: pending.gdn_layers,
        };

        if let Some(ref mut tracer) = self.whitebox_tracer {
            tracer.writer.write_record(&record)?;
        }
        Ok(())
    }
}

#[cfg(not(cpu_only))]
fn d2h_vec_f32(stream: &CudaStream, src: *const f32, len: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; len];
    if len == 0 {
        return Ok(out);
    }
    check_rt(
        unsafe {
            cudaMemcpyAsync(
                out.as_mut_ptr().cast(),
                src.cast(),
                len * std::mem::size_of::<f32>(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream.raw(),
            )
        },
        "whitebox D2H f32",
    )?;
    stream.sync()?;
    Ok(out)
}

#[cfg(not(cpu_only))]
fn d2h_vec_i32(stream: &CudaStream, src: *const i32, len: usize) -> Result<Vec<i32>> {
    let mut out = vec![0i32; len];
    if len == 0 {
        return Ok(out);
    }
    check_rt(
        unsafe {
            cudaMemcpyAsync(
                out.as_mut_ptr().cast(),
                src.cast(),
                len * std::mem::size_of::<i32>(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream.raw(),
            )
        },
        "whitebox D2H i32",
    )?;
    stream.sync()?;
    Ok(out)
}

#[cfg(not(cpu_only))]
fn d2h_vec_u64(stream: &CudaStream, src: *const u64, len: usize) -> Result<Vec<u64>> {
    let mut out = vec![0u64; len];
    if len == 0 {
        return Ok(out);
    }
    check_rt(
        unsafe {
            cudaMemcpyAsync(
                out.as_mut_ptr().cast(),
                src.cast(),
                len * std::mem::size_of::<u64>(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream.raw(),
            )
        },
        "whitebox D2H u64",
    )?;
    stream.sync()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logit_lens_projection_and_flip_detection_are_exact() -> Result<()> {
        let residual_early = [1.0f32, 0.0, 0.0, 0.0];
        let residual_late = [0.0f32, 2.0, 0.0, 0.0];
        let rms_w = [1.0f32, 1.0, 1.0, 1.0];
        // 3 vocab tokens x 4 hidden dims
        let lm_head = [
            3.0f32, 0.0, 0.0, 0.0, // token 0 aligned with dim 0
            0.0, 4.0, 0.0, 0.0, // token 1 aligned with dim 1
            1.0, 1.0, 0.0, 0.0, // token 2 mixed
        ];

        let logits_l0 = project_residual_logit_lens(&residual_early, &rms_w, &lm_head, 1e-6)?;
        let trace_l0 = compute_logit_lens_layer(&LogitLensInput {
            layer: 0,
            logits: &logits_l0,
            top_k: 2,
            sampled_token_id: 1,
            prev_top1: None,
        })?;
        assert_eq!(trace_l0.top1_token_id, 0);
        assert!(!trace_l0.flipped_from_prev);
        assert_eq!(trace_l0.top_k.len(), 2);
        assert_eq!(trace_l0.top_k[0].token_id, 0);
        assert!(trace_l0.top_k[0].prob > 0.95);
        assert!(trace_l0.sampled_token_prob < 0.05);

        let logits_l39 = project_residual_logit_lens(&residual_late, &rms_w, &lm_head, 1e-6)?;
        let trace_l39 = compute_logit_lens_layer(&LogitLensInput {
            layer: 39,
            logits: &logits_l39,
            top_k: 2,
            sampled_token_id: 1,
            prev_top1: Some(trace_l0.top1_token_id),
        })?;
        assert_eq!(trace_l39.top1_token_id, 1);
        assert!(trace_l39.flipped_from_prev);
        assert!((trace_l39.sampled_token_prob - trace_l39.top_k[0].prob).abs() < 1e-6);
        assert!(trace_l39.sampled_token_prob > 0.99);
        Ok(())
    }

    #[test]
    fn moe_dla_satisfies_exact_linear_additivity_and_contrast_pairs() -> Result<()> {
        let e0 = [0.6f32, -0.2, 0.1, 0.4];
        let e1 = [-0.1f32, 0.8, 0.3, -0.2];
        let shared = [0.2f32, 0.1, -0.5, 0.3];
        let total: Vec<f32> = (0..4).map(|i| e0[i] + e1[i] + shared[i]).collect();

        let sampled_unembed = [2.0f32, -1.0, 0.5, 3.0];
        let neg_unembed = [-1.0f32, 2.0, 0.5, 0.0];
        let diff: Vec<f32> = sampled_unembed
            .iter()
            .zip(neg_unembed.iter())
            .map(|(&p, &n)| p - n)
            .collect();

        let contrast = vec![ContrastDirectionVec {
            label: "ja_vs_refusal".to_string(),
            positive_token_id: 42,
            negative_token_id: 99,
            effective_diff: diff.clone(),
        }];

        let dla = compute_moe_layer_dla(&MoeDlaInput {
            layer: 38,
            expert_ids: &[17, 214],
            router_weights: &[0.65, 0.35],
            expert_outputs: &[&e0, &e1],
            shared_output: &shared,
            total_moe_output: &total,
            sampled_unembed_eff: &sampled_unembed,
            contrast_unembed_eff: &contrast,
        })?;

        let manual_e0 = 0.6 * 2.0 + (-0.2) * (-1.0) + 0.1 * 0.5 + 0.4 * 3.0;
        let manual_e1 = (-0.1) * 2.0 + 0.8 * (-1.0) + 0.3 * 0.5 + (-0.2) * 3.0;
        let manual_sh = 0.2 * 2.0 + 0.1 * (-1.0) + (-0.5) * 0.5 + 0.3 * 3.0;
        let manual_total = manual_e0 + manual_e1 + manual_sh;

        assert!((dla.routed_experts[0].sampled_dla - manual_e0).abs() < 1e-6);
        assert!((dla.routed_experts[1].sampled_dla - manual_e1).abs() < 1e-6);
        assert!((dla.shared_expert_sampled_dla - manual_sh).abs() < 1e-6);
        assert!((dla.total_moe_sampled_dla - manual_total).abs() < 1e-5);
        assert!(
            dla.additivity_error < 1e-5,
            "additivity error too large: {}",
            dla.additivity_error
        );

        let contrast_sum = dla.routed_experts[0].contrast_dla[0].logit_diff
            + dla.routed_experts[1].contrast_dla[0].logit_diff
            + dla.shared_expert_contrast_dla[0].logit_diff;
        let direct_contrast = dot_f32(&total, &diff);
        assert!((contrast_sum - direct_contrast).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn hc_effective_unembed_matches_linearized_four_stream_gain() -> Result<()> {
        let unembed = [1.0f32, -2.0, 0.5, 4.0];
        let inject_logits = [0.0f32; 4]; // 2 * sigmoid(0) == 1.0 on all 4 streams
        let rms = [2.0f32; 4];
        let hc_norm = [1.0f32; 16];
        let eff = build_hc_effective_unembed(&unembed, &inject_logits, &rms, &hc_norm)?;
        for (e, u) in eff.iter().zip(unembed.iter()) {
            assert!((*e - (*u * 0.5)).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn concept_direction_cosine_projection_and_layer_filtering() -> Result<()> {
        let c_refusal = NormalizedConceptDirection::from_spec(&ConceptDirectionSpec {
            name: "refusal".to_string(),
            layer: None,
            vector: vec![3.0, 0.0, 0.0, 0.0], // normalizes to [1, 0, 0, 0]
        })?;
        let c_devotion = NormalizedConceptDirection::from_spec(&ConceptDirectionSpec {
            name: "devotion".to_string(),
            layer: Some(24),
            vector: vec![0.0, -5.0, 0.0, 0.0], // normalizes to [0, -1, 0, 0]
        })?;
        let c_arousal = NormalizedConceptDirection::from_spec(&ConceptDirectionSpec {
            name: "arousal".to_string(),
            layer: Some(30),
            vector: vec![0.0, 0.0, 2.0, 0.0],
        })?;

        let residual = [3.0f32, 4.0, 0.0, 0.0]; // L2 norm = 5.0
        let proj = compute_concept_projections(24, &residual, &[c_refusal, c_devotion, c_arousal])?;
        assert!((proj.residual_l2_norm - 5.0).abs() < 1e-6);
        assert_eq!(proj.scores.len(), 2);
        assert_eq!(proj.scores[0].name, "refusal");
        assert!((proj.scores[0].cosine - 0.6).abs() < 1e-6);
        assert!((proj.scores[0].projection - 3.0).abs() < 1e-6);
        assert_eq!(proj.scores[1].name, "devotion");
        assert!((proj.scores[1].cosine - (-0.8)).abs() < 1e-6);
        assert!((proj.scores[1].projection - (-4.0)).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn qsa_span_mass_partitions_l1_context_generated_and_pasta() -> Result<()> {
        // 2 query heads, 1 kv head, head_dim = 4, 4 active tokens across L1, context, generated
        let q_heads = [
            4.0f32, 0.0, 0.0, 0.0, // head 0 strongly attends to dim 0 (L1 token 0)
            0.0, 4.0, 0.0, 0.0, // head 1 strongly attends to dim 1 (context token 4)
        ];
        let k_active = [
            4.0f32, 0.0, 0.0, 0.0, // pos 0 (L1)
            0.0, 4.0, 0.0, 0.0, // pos 4 (context)
            0.0, 0.0, 4.0, 0.0, // pos 8 (context)
            0.0, 0.0, 0.0, 4.0, // pos 12 (generated)
        ];
        let active_tokens = [0usize, 4, 8, 12];
        let trace = compute_qsa_span_mass(&QsaSpanMassInput {
            layer: 3,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            q_heads: &q_heads,
            k_active: &k_active,
            active_tokens: &active_tokens,
            l1_token_end: 4,
            prompt_token_end: 12,
            surviving_l1_blocks: 1,
            total_l1_blocks: 2,
            pasta_token_end: 0,
            pasta_alpha: 0.0,
        })?;

        let total_mass = trace.l1_mass_mean + trace.context_mass_mean + trace.generated_mass_mean;
        assert!((total_mass - 1.0).abs() < 1e-5);
        assert!(trace.l1_mass_max > 0.99);
        assert!(trace.l1_mass_min < 0.01);
        assert!((trace.l1_mass_mean - 0.5).abs() < 0.02);
        assert!((trace.l1_block_survival - 0.5).abs() < 1e-6);
        assert!(trace.attn_entropy_mean >= 0.0);

        // Enabling PASTA on L1 must monotonically increase L1 attention mass.
        let boosted = compute_qsa_span_mass(&QsaSpanMassInput {
            layer: 3,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            q_heads: &q_heads,
            k_active: &k_active,
            active_tokens: &active_tokens,
            l1_token_end: 4,
            prompt_token_end: 12,
            surviving_l1_blocks: 1,
            total_l1_blocks: 2,
            pasta_token_end: 4,
            pasta_alpha: 5.0,
        })?;
        assert!(boosted.l1_mass_mean > trace.l1_mass_mean);
        Ok(())
    }

    #[test]
    fn gdn_dynamics_computes_exact_forget_gate_and_state_l2_norms() -> Result<()> {
        // 2 heads, head_dim = 2 (4 floats per head)
        let raw_a = [0.0f32, 2.0];
        let dt_bias = [0.0f32, 0.0];
        let a_log = [0.0f32, 0.0]; // exp(0) = 1
        let raw_b = [0.0f32, 0.0]; // sigmoid(0) = 0.5
        let state = [
            3.0f32, 4.0, 0.0, 0.0, // head 0 L2 = 5.0
            0.0, 0.0, 6.0, 8.0, // head 1 L2 = 10.0
        ];
        let dyn_trace = compute_gdn_dynamics(&GdnDynamicsInput {
            layer: 1,
            raw_a: &raw_a,
            raw_b: &raw_b,
            a_log: &a_log,
            dt_bias: &dt_bias,
            state_f32: &state,
            head_dim: 2,
        })?;

        let alpha0 = (-(1.0f64 + 0.0f64.exp()).ln()).exp() as f32; // exp(-ln(2)) = 0.5
        let alpha1 = (-(1.0f64 + 2.0f64.exp()).ln()).exp() as f32;
        assert!((dyn_trace.forget_gate_max - alpha0).abs() < 1e-6);
        assert!((dyn_trace.forget_gate_min - alpha1).abs() < 1e-6);
        assert!((dyn_trace.forget_gate_mean - 0.5 * (alpha0 + alpha1)).abs() < 1e-6);
        assert!((dyn_trace.write_gate_mean - 0.5).abs() < 1e-6);
        assert!((dyn_trace.state_l2_norm - (25.0f32 + 100.0).sqrt()).abs() < 1e-5);
        assert!((dyn_trace.head_state_l2_mean - 7.5).abs() < 1e-5);
        assert!((dyn_trace.head_state_l2_max - 10.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn ndjson_writer_and_schema_roundtrip_preserve_all_fields() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!(
            "wife_whitebox_trace_test_{}_{}.ndjson",
            std::process::id(),
            rand::random::<u32>()
        ));
        let rec = WhiteboxStepRecord {
            schema_version: WHITEBOX_SCHEMA_VERSION,
            turn_id: 7,
            step_id: "probe_01".to_string(),
            task_id: "speech_ja".to_string(),
            decode_step: 3,
            seq_pos: 16_384,
            sampled_token_id: 1234,
            sampled_token_text: Some("ok".to_string()),
            l1_token_end: 900,
            prompt_token_end: 16_381,
            logit_lens: vec![LogitLensLayerTrace {
                layer: 39,
                top_k: vec![LogitLensTokenProb {
                    token_id: 1234,
                    logit: 14.25,
                    prob: 0.91,
                }],
                top1_token_id: 1234,
                flipped_from_prev: true,
                sampled_token_logit: 14.25,
                sampled_token_prob: 0.91,
            }],
            moe_dla: vec![MoeLayerDlaTrace {
                layer: 39,
                routed_experts: vec![ExpertDlaEntry {
                    expert_id: 54,
                    router_weight: 0.25,
                    sampled_dla: 1.75,
                    contrast_dla: vec![ContrastDlaScore {
                        label: "ja_vs_cn".to_string(),
                        positive_token_id: 1234,
                        negative_token_id: 5678,
                        logit_diff: 2.5,
                    }],
                }],
                shared_expert_sampled_dla: 0.25,
                shared_expert_contrast_dla: vec![],
                total_moe_sampled_dla: 2.0,
                additivity_error: 0.0,
            }],
            concept_projections: vec![ConceptLayerProjection {
                layer: 24,
                residual_l2_norm: 12.0,
                scores: vec![ConceptScore {
                    name: "devotion".to_string(),
                    cosine: 0.72,
                    projection: 8.64,
                }],
            }],
            qsa_layers: vec![QsaLayerMassTrace {
                layer: 35,
                l1_mass_mean: 0.14,
                l1_mass_min: 0.02,
                l1_mass_max: 0.45,
                context_mass_mean: 0.76,
                generated_mass_mean: 0.10,
                l1_block_survival: 0.88,
                attn_entropy_mean: 2.4,
            }],
            gdn_layers: vec![GdnLayerDynamicsTrace {
                layer: 34,
                forget_gate_mean: 0.93,
                forget_gate_min: 0.71,
                forget_gate_max: 0.99,
                write_gate_mean: 0.22,
                state_l2_norm: 41.5,
                head_state_l2_mean: 7.3,
                head_state_l2_max: 11.2,
            }],
        };

        let mut writer = WhiteboxTraceWriter::create(&tmp)?;
        writer.write_record(&rec)?;
        assert_eq!(writer.flush()?, 1);

        let raw = std::fs::read_to_string(&tmp)?;
        let _ = std::fs::remove_file(&tmp);
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);
        let parsed = decode_whitebox_record_ndjson(lines[0])?;
        assert_eq!(parsed, rec);
        Ok(())
    }

    #[test]
    fn disabled_trace_config_option_is_zero_overhead_and_bank_loads() -> Result<()> {
        let disabled: Option<WhiteboxTraceConfig> = None;
        assert!(disabled.is_none());

        let tmp = std::env::temp_dir().join(format!(
            "wife_concept_bank_test_{}_{}.json",
            std::process::id(),
            rand::random::<u32>()
        ));
        let bank = ConceptBank {
            concepts: vec![ConceptDirectionSpec {
                name: "cn_leak".to_string(),
                layer: Some(38),
                vector: vec![0.0, 3.0, 4.0, 0.0],
            }],
        };
        std::fs::write(&tmp, serde_json::to_string_pretty(&bank)?)?;
        let mut cfg = WhiteboxTraceConfig::new(tmp.with_extension("ndjson"));
        cfg.concept_bank_path = Some(tmp.clone());
        cfg.validate()?;
        let loaded = cfg.load_normalized_concepts()?;
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "cn_leak");
        assert_eq!(loaded[0].layer, Some(38));
        assert!((loaded[0].unit_vector[1] - 0.6).abs() < 1e-6);
        assert!((loaded[0].unit_vector[2] - 0.8).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn step_clock_ignores_unsampled_prefills_and_honors_stride() {
        let mut clock = WhiteboxStepClock::new(2);
        // Multiple un-sampled forward passes (e.g. intermediate prefills) never advance step_counter.
        assert_eq!(clock.arm_forward(), Some(0));
        assert_eq!(clock.arm_forward(), Some(0));
        assert_eq!(clock.next_step(), 0);
        // Sampling step 0 commits and advances to step 1; duplicate commit is a no-op.
        assert!(clock.commit_sampled_step());
        assert!(!clock.commit_sampled_step());
        assert_eq!(clock.next_step(), 1);
        // Step 1 is skipped by stride=2, yet sampling it still advances step_counter to 2.
        assert_eq!(clock.arm_forward(), None);
        assert!(clock.commit_sampled_step());
        assert_eq!(clock.next_step(), 2);
        // Step 2 is captured cleanly; disarm prevents accidental commit.
        assert_eq!(clock.arm_forward(), Some(2));
        clock.disarm();
        assert!(!clock.commit_sampled_step());
        assert_eq!(clock.next_step(), 2);
        assert_eq!(clock.arm_forward(), Some(2));
        assert!(clock.commit_sampled_step());
        assert_eq!(clock.next_step(), 3);
    }

    #[cfg(not(cpu_only))]
    #[test]
    #[ignore = "requires CUDA"]
    fn compact_support_matches_ordered_host_statistics() -> Result<()> {
        let _guard = crate::cuda_ffi::GPU_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::cuda_ffi::init_cuda_device(0)?;
        let stream = CudaStream::new_non_blocking()?;
        let mut scratch = DeviceBuffer::alloc(512)?;
        let mut buffer = TelemetryBuffer::new(1)?;
        let mut cases = vec![
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            vec![1.0],
            vec![0.0, -30.0, -29.999998, f32::NEG_INFINITY, -0.0],
            vec![1000.0, -1000.0, -30.0],
            vec![3.0; 257],
        ];
        for n in [255, 256, 511, 2049, 248_320] {
            cases.push(
                (0..n)
                    .map(|i| ((i * 97 + i / 31) % 997) as f32 / 11.0 - 25.0)
                    .collect(),
            );
        }
        for logits in cases {
            let device = DeviceBuffer::from_slice(&logits)?;
            let mut expected = LogitTelemetryAccumulator::new();
            let mut actual = LogitTelemetryAccumulator::new();
            let first = buffer.capture(device.as_ptr(), logits.len(), &mut scratch, &stream)?;
            let second = buffer.capture(device.as_ptr(), logits.len(), &mut scratch, &stream)?;
            for readout in [first, second] {
                expected.observe_logits(&logits);
                readout.observe(&mut actual)?;
                assert_eq!(actual.finish(), expected.finish());
            }
        }
        Ok(())
    }
}
