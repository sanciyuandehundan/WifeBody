//! Shared inference engine contracts and zero-overhead GPU branch helpers.
//!
//! Holds only lightweight control/state types (`VramMode`, `ContextLayer`,
//! `ContextStream`, `EmotionStateLink`, `ActiveLoraSlots`, `BranchProgress`,
//! `BranchAuxResult`) and direct `Qwen4GpuRunner` FSM branch execution with
//! zero CPU shadow copies of GPU recurrent or KV state.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use serde_json::Value;

#[cfg(not(cpu_only))]
use crate::grammar::JsonSchemaFsm;
#[cfg(not(cpu_only))]
use crate::qwen4_runner::Qwen4GpuRunner;
#[cfg(not(cpu_only))]
use crate::sampler::{SamplerRng, SamplingConfig};
#[cfg(not(cpu_only))]
use crate::tokenizer::Qwen4Tokenizer;
#[cfg(not(cpu_only))]
use crate::vision::EncodedVisionSpan;
#[cfg(not(cpu_only))]
use crate::w4m::TaskFamily;

pub const NUM_EMOTION_DIMS: usize = 16;
pub const MAX_ACTIVE_LORA_SLOTS: usize = 4;
pub const PLE_CONV_HIST_STEPS: usize = 9; // (kernel=4 - 1) * dilation=3
pub const GDN_CONV_HIST_STEPS: usize = 3; // kernel=4 - 1

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramMode {
    /// Daily 144K: full active union experts + `blk.40` MTP + resident ViT.
    Daily,
    /// Game 40K: disables `blk.40` MTP, unloads ViT to Pinned RAM, shrinks VMM pool.
    Game,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextLayer {
    L1Immutable = 0,
    L2Capability = 1,
    L3ProfileBridge = 2,
    L4History = 3,
    L5Sensory = 4,
}

/// Incremental token-level 5-layer context stream (zero string re-tokenization).
#[derive(Clone, Debug)]
pub struct ContextStream {
    pub layers: [Vec<u32>; 5],
}

impl Default for ContextStream {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextStream {
    pub fn new() -> Self {
        Self {
            layers: std::array::from_fn(|_| Vec::new()),
        }
    }

    pub fn append_segment(&mut self, layer: ContextLayer, tokens: &[u32]) {
        self.layers[layer as usize].extend_from_slice(tokens);
    }

    pub fn truncate_to(&mut self, total_tokens: usize) {
        let mut remaining = total_tokens;
        for seg in &mut self.layers {
            if seg.len() <= remaining {
                remaining -= seg.len();
            } else {
                seg.truncate(remaining);
                remaining = 0;
            }
        }
    }

    #[inline]
    pub fn exact_token_count(&self) -> usize {
        self.layers.iter().map(|s| s.len()).sum()
    }

    pub fn flattened_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.exact_token_count());
        for seg in &self.layers {
            out.extend_from_slice(seg);
        }
        out
    }
}

/// Lock-free 16-dim emotion state link shared directly with `wife-mind::Emotions`.
/// Each slot holds `f32::to_bits()`. Updated mid-turn with zero locking.
#[derive(Clone)]
pub struct EmotionStateLink {
    pub raw_bits: Arc<[AtomicU32; NUM_EMOTION_DIMS]>,
    pub total_l1_cap: f32,
}

impl EmotionStateLink {
    pub fn new(total_l1_cap: f32) -> Self {
        Self {
            raw_bits: Arc::new(std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits()))),
            total_l1_cap,
        }
    }

    pub fn with_shared(shared: Arc<[AtomicU32; NUM_EMOTION_DIMS]>, total_l1_cap: f32) -> Self {
        Self {
            raw_bits: shared,
            total_l1_cap,
        }
    }

    pub fn set_emotion(&self, idx: usize, val: f32) {
        if idx < NUM_EMOTION_DIMS {
            self.raw_bits[idx].store(val.to_bits(), Ordering::Release);
        }
    }

    /// Snapshot 16 scales with strict L1 cap enforcement (default `7.5`).
    pub fn snapshot_capped_scales(&self) -> [f32; NUM_EMOTION_DIMS] {
        let mut out = [0.0f32; NUM_EMOTION_DIMS];
        let mut l1 = 0.0f32;
        for (i, dst) in out.iter_mut().enumerate() {
            let v = f32::from_bits(self.raw_bits[i].load(Ordering::Acquire));
            let clean = if v.is_finite() { v } else { 0.0 };
            *dst = clean;
            l1 += clean.abs();
        }
        if l1 > self.total_l1_cap && l1 > 0.0 {
            let scale = self.total_l1_cap / l1;
            for v in &mut out {
                *v *= scale;
            }
        }
        out
    }
}

/// Active Multi-LoRA descriptor (up to 4 concurrent adapters, arbitrary `rank <= 64`).
#[derive(Clone, Debug)]
pub struct ActiveLoraSlot {
    pub name: String,
    pub rank: u16,
    pub scale: f32,
}

#[derive(Clone, Debug, Default)]
pub struct ActiveLoraSlots {
    pub slots: [Option<ActiveLoraSlot>; MAX_ACTIVE_LORA_SLOTS],
}

impl ActiveLoraSlots {
    pub fn set_slot(&mut self, idx: usize, slot: Option<ActiveLoraSlot>) -> Result<()> {
        if idx >= MAX_ACTIVE_LORA_SLOTS {
            bail!(
                "LoRA slot index {idx} out of range 0..{}",
                MAX_ACTIVE_LORA_SLOTS
            );
        }
        if let Some(ref s) = slot {
            if s.rank == 0 || s.rank > 64 {
                bail!("LoRA rank {} out of supported range 1..=64", s.rank);
            }
        }
        self.slots[idx] = slot;
        Ok(())
    }

    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

/// Output of an FSM-constrained auxiliary branch execution.
#[derive(Clone, Debug)]
pub struct BranchAuxResult {
    pub text: String,
    pub parsed: Value,
    pub generated_tokens: usize,
    pub forced_tokens: usize,
    pub preempted: bool,
    pub is_subtitle_non_preemptible: bool,
}

/// Host-owned across cooperative yields. A subtitle resumes with exactly the
/// same grammar state, sampler stream, and already emitted token IDs.
#[cfg(not(cpu_only))]
pub struct BranchProgress {
    fsm: JsonSchemaFsm,
    rng: SamplerRng,
    generated: Vec<u32>,
    forced: usize,
    repeat_breaker: crate::RepeatLoopBreaker,
}

#[cfg(not(cpu_only))]
impl BranchProgress {
    pub fn new(schema: &Value, seed: u64) -> Result<Self> {
        Ok(Self::from_program(JsonSchemaFsm::try_compile(schema)?, seed))
    }

    pub fn from_program(fsm: JsonSchemaFsm, seed: u64) -> Self {
        Self {
            fsm,
            rng: SamplerRng::new(seed),
            generated: Vec::new(),
            forced: 0,
            repeat_breaker: crate::RepeatLoopBreaker::new(),
        }
    }

    pub fn record_forced(&mut self, logical: &str, tokens: &[u32]) -> Result<()> {
        self.forced += tokens.len();
        self.generated.extend_from_slice(tokens);
        if self.repeat_breaker.push_slice(tokens) {
            bail!(
                "infinite repeat loop detected in branch generation (task={logical}, emitted={})",
                self.generated.len()
            );
        }
        Ok(())
    }

    pub fn record_sampled(&mut self, logical: &str, token: u32) -> Result<()> {
        self.generated.push(token);
        if self.repeat_breaker.push(token) {
            bail!(
                "infinite repeat loop detected in branch generation (task={logical}, emitted={})",
                self.generated.len()
            );
        }
        Ok(())
    }
}

/// Typed request for `run_fsm_branch_slice` (avoids wide positional parameter lists).
#[cfg(not(cpu_only))]
pub struct BranchSliceRequest<'a> {
    pub logical_task: &'a str,
    pub mask_task: &'a str,
    pub tokens: &'a [u32],
    pub schema: &'a Value,
    pub sampling: &'a SamplingConfig,
    pub isolated: bool,
    pub limit: usize,
    pub lora: &'a [f32; MAX_ACTIVE_LORA_SLOTS],
    pub image: Option<(usize, &'a EncodedVisionSpan)>,
}

/// Execute one resumable FSM-constrained auxiliary branch slice directly on `Qwen4GpuRunner`.
/// Preserves Forced-Token Fast-Forward, overlapped mask construction, plain-string greedy MTP,
/// and cooperative Route-B subtitle parking with zero CPU shadow buffers.
#[cfg(not(cpu_only))]
pub fn run_fsm_branch_slice(
    runner: &mut Qwen4GpuRunner,
    tokenizer: &Qwen4Tokenizer,
    req: &BranchSliceRequest<'_>,
    progress: &mut BranchProgress,
    pause: impl Fn() -> bool,
) -> Result<BranchAuxResult> {
    req.sampling.validate()?;
    let subtitle = TaskFamily::from_task_name(req.logical_task) == TaskFamily::Subtitle;
    let bytes = tokenizer.vocab_token_bytes(runner.vocab_size());
    let index = tokenizer.vocab_byte_index(runner.vocab_size());
    let cv = [0.0f32; NUM_EMOTION_DIMS];
    let cached = req.isolated && req.image.is_none();
    let input = if cached && !progress.generated.is_empty() {
        std::borrow::Cow::Owned([req.tokens, progress.generated.as_slice()].concat())
    } else {
        std::borrow::Cow::Borrowed(req.tokens)
    };
    let task = req.mask_task;
    let logical = req.logical_task;
    let lora = req.lora;
    let sampling = req.sampling;
    let tokens = req.tokens;
    let limit = req.limit;
    let image = req.image;

    let decode = |r: &mut Qwen4GpuRunner| -> Result<bool> {
        let mut text = tokens;
        if let Some((position, span)) = image {
            let (prefix, suffix) = tokens
                .split_at_checked(position)
                .ok_or_else(|| anyhow::anyhow!("invalid image insertion position"))?;
            if !r.prefill_interruptible(prefix, task, false, &cv, lora, &pause)?
                || !r.forward_image_interruptible(span, task, false, &cv, lora, &pause)?
            {
                return Ok(false);
            }
            text = suffix;
        }
        if !cached && !r.prefill_interruptible(text, task, false, &cv, lora, &pause)? {
            return Ok(false);
        }
        if !cached
            && !r.prefill_interruptible(&progress.generated, task, false, &cv, lora, &pause)?
        {
            return Ok(false);
        }
        if r.seq_pos == 0 {
            r.forward_tokens_graphed_noread(&[0], task, false, &cv, lora)?;
        }
        let budget =
            crate::generation_budget(limit, r.seq_pos - progress.generated.len(), r.context_limit());
        enum Prepared {
            Mask(Vec<u64>),
            Greedy(u32),
        }
        let greedy = sampling.temperature == 0.0 || sampling.top_k == 1;
        let mut prepared = None;
        while progress.generated.len() < budget && !progress.fsm.is_terminal() {
            if pause() {
                if subtitle {
                    r.park_task(tokens, &progress.generated);
                }
                return Ok(false);
            }
            let skeleton = progress.fsm.collect_forced_tokens_indexed(
                bytes,
                index,
                budget - progress.generated.len(),
            );
            if !skeleton.is_empty() {
                prepared = None;
                progress.record_forced(logical, &skeleton)?;
                if !r.prefill_interruptible(&skeleton, task, false, &cv, lora, &pause)? {
                    return Ok(false);
                }
                if progress.generated.len() == budget || progress.fsm.is_terminal() {
                    break;
                }
            }
            let choice = prepared.take().unwrap_or_else(|| {
                Prepared::Mask(progress.fsm.build_token_bitmask_indexed(
                    bytes,
                    index,
                    Some(tokenizer.special.im_end),
                ))
            });
            if pause() {
                if subtitle {
                    r.park_task(tokens, &progress.generated);
                }
                return Ok(false);
            }
            let next = match choice {
                Prepared::Mask(mask) => r.sample_last_logits_gpu(
                    sampling,
                    &mut progress.rng,
                    &progress.generated,
                    Some(&mask),
                )?,
                Prepared::Greedy(token) => token,
            };
            if progress.fsm.is_complete() && next == tokenizer.special.im_end {
                break;
            }
            if !progress.fsm.advance_bytes(&bytes[next as usize]) {
                bail!("FSM rejected sampled token {next}");
            }
            progress.record_sampled(logical, next)?;
            if !progress.fsm.is_terminal() {
                let mask = || {
                    progress.fsm.build_token_bitmask_indexed(
                        bytes,
                        index,
                        Some(tokenizer.special.im_end),
                    )
                };
                if progress.generated.len() == budget {
                    r.forward_tokens_graphed_noread(&[next], task, false, &cv, lora)?;
                } else if greedy && progress.fsm.supports_plain_string_mtp(index, 1) {
                    let id = r.advance_greedy_branch(
                        next,
                        task,
                        lora,
                        sampling,
                        &progress.generated,
                        mask,
                    )?;
                    prepared = Some(Prepared::Greedy(id));
                } else {
                    r.forward_token_overlapped(next, task, false, &cv, lora, || {
                        prepared = Some(Prepared::Mask(mask()));
                    })?;
                }
            }
        }
        anyhow::ensure!(progress.fsm.is_complete(), "incomplete structured generation");
        Ok(true)
    };

    let complete = if cached {
        let boundary = tokens
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, id)| **id == tokenizer.special.im_start)
            .nth(1)
            .map_or(0, |(i, _)| i);
        runner
            .with_task_branch(logical, task, lora, &input, boundary, &pause, decode)?
            .unwrap_or(false)
    } else {
        runner.with_branch(req.isolated, decode)?
    };
    let (text, parsed) = if complete {
        let text = String::from_utf8(
            progress
                .generated
                .iter()
                .flat_map(|&id| bytes[id as usize].iter().copied())
                .collect(),
        )?;
        let parsed = serde_json::from_str(&text)?;
        anyhow::ensure!(
            crate::grammar::validate_against_schema(&parsed, req.schema),
            "generated value violates schema"
        );
        (text, parsed)
    } else {
        (String::new(), Value::Null)
    };
    Ok(BranchAuxResult {
        text,
        parsed,
        generated_tokens: progress.generated.len(),
        forced_tokens: progress.forced,
        preempted: !complete,
        is_subtitle_non_preemptible: subtitle,
    })
}

#[cfg(all(test, not(cpu_only)))]
mod tests {
    use super::*;

    #[test]
    fn branch_progress_repeat_breaker_persists_across_yields_and_returns_err() {
        let schema = serde_json::json!({
            "type": "object",
            "required": ["subtitle"],
            "additionalProperties": false,
            "properties": { "subtitle": { "type": "string" } }
        });
        let mut progress = BranchProgress::new(&schema, 42).unwrap();
        progress.record_forced("subtitle", &[100, 101, 102]).unwrap();
        for i in 0..10u32 {
            for tok in [11, 22, 33, 44, 500 + i] {
                progress.record_sampled("subtitle", tok).unwrap();
            }
        }
        for i in 10..15u32 {
            for tok in [11, 22, 33, 44, 500 + i] {
                progress.record_sampled("subtitle", tok).unwrap();
            }
        }
        progress.record_sampled("subtitle", 11).unwrap();
        progress.record_sampled("subtitle", 22).unwrap();
        progress.record_sampled("subtitle", 33).unwrap();
        let err = progress
            .record_sampled("subtitle", 44)
            .expect_err("16th 4-gram occurrence across resumed slices must return Err");
        assert!(
            err.to_string().contains("infinite repeat loop"),
            "unexpected error: {err}"
        );

        let mut forced_prog = BranchProgress::new(&schema, 7).unwrap();
        let mut loop_tokens = Vec::new();
        for _ in 0..20 {
            loop_tokens.extend_from_slice(&[7, 8, 9, 10]);
        }
        let forced_err = forced_prog
            .record_forced("act", &loop_tokens)
            .expect_err("forced skeleton loop must trip repeat breaker with Err");
        assert!(forced_err.to_string().contains("infinite repeat loop"));
    }
}
