//! Branched auxiliary execution paths: JSON-Schema FSM branches, free-form aux
//! branches, non-preemptible Route B subtitle branches, and ViT image observations.

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::json;
use wife_infer::grammar::JsonSchemaFsm;
use wife_infer::sampler::{SamplerRng, SamplingConfig};
use wife_infer::types::{
    run_fsm_branch_slice, BranchProgress, BranchSliceRequest, VramMode, NUM_EMOTION_DIMS,
};
use wife_infer::w4m::TaskFamily;
use wife_infer::RepeatLoopBreaker;
use wife_mind::brain::AuxRequest;

use super::assets::resolve_mask_key;
use super::prompt_cache::{image_prompt, task_boundary};
use super::{now_seed, WifeBrainKernel};

impl WifeBrainKernel {
    pub fn describe_camera_rgb(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
        prompt: &str,
        schema: serde_json::Value,
    ) -> Result<String, String> {
        self.describe_observation(width, height, rgb, prompt, schema)
    }

    pub fn describe_observation(
        &self, width: u32, height: u32, rgb: &[u8], prompt: &str, schema: serde_json::Value,
    ) -> Result<String, String> {
        let guard = self.begin_background_preemptible()?;
        let owner = self.owner.load(Ordering::Acquire);
        let cancelled = || guard.flag.load(Ordering::Acquire) || owner != self.owner.load(Ordering::Acquire);
        let vit = self.vit_weights.read().clone().ok_or_else(|| {
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcNativeVisionUnavail).into_string()
        })?;
        let frame = wife_infer::RgbFrameView::new(width, height, rgb).map_err(|e| e.to_string())?;
        // ViT owns a separate stream and immutable weights. Never hold the
        // language runner while encoding the frame.
        if cancelled() { return Err("preempted by foreground turn".into()); }
        let span = self.vision_cache.lock().encode(
            &vit, frame, self.current_vram_mode() == VramMode::Daily, &cancelled,
        ).map_err(|e| e.to_string())?;
        if cancelled() { return Err("preempted by foreground turn".into()); }
        let mut core = self.brain.lock();
        if cancelled() { return Err("preempted by foreground turn".into()); }
        let tokenizer = core
            .tokenizer
            .as_ref()
            .cloned()
            .ok_or_else(|| "brain tokenizer not loaded".to_string())?;
        let (wire, position) = image_prompt(&tokenizer, &[("user".into(), prompt.into())])?;
        let task = resolve_mask_key(&core.union_plan, "vision",
            self.current_language().code(), self.his_language().code());
        let lora = self.lora_scales_for_task("vision", "vision");
        let sampling = SamplingConfig::greedy();
        let mut progress = BranchProgress::new(&schema, sampling.seed).map_err(|e| e.to_string())?;
        let runner = core.gpu_runner.as_mut().ok_or("missing GPU runner")?;
        let out = run_fsm_branch_slice(
            runner,
            &tokenizer,
            &BranchSliceRequest {
                logical_task: &task,
                mask_task: &task,
                tokens: &wire.ids,
                schema: &schema,
                sampling: &sampling,
                isolated: true,
                limit: wife_mind::brain::RUNAWAY_MAX_TOKENS,
                lora: &lora,
                image: Some((position, &span)),
            },
            &mut progress,
            cancelled,
        )
        .map_err(|e| e.to_string())?;
        if out.preempted || cancelled() { return Err("preempted by foreground turn".into()); }
        Ok(out.text)
    }

    pub(super) fn execute_aux_branch(
        &self,
        req: &AuxRequest,
        task_name: String,
        preemptible: bool,
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        let is_subtitle = TaskFamily::from_task_name(&task_name) == TaskFamily::Subtitle;
        let owner = self.owner.load(Ordering::Acquire);
        let _bg_guard = if preemptible && !is_subtitle {
            Some(self.begin_background_preemptible()?)
        } else {
            None
        };
        let preempt_flag = _bg_guard.as_ref().map(|g| g.flag.as_ref());

        let cancelled = || owner != self.owner.load(Ordering::Acquire)
            || cancel.load(Ordering::Acquire)
            || preempt_flag.is_some_and(|f| f.load(Ordering::Acquire));
        if cancelled() {
            return Err("preempted by foreground turn".into());
        }
        let seed = req.sampling.seed.unwrap_or_else(now_seed);
        let sampling = Self::sampling_cfg(&req.sampling, seed);
        let schema = req.schema.clone().unwrap_or_else(|| {
            json!({
                "type": "object",
                "required": ["text"],
                "additionalProperties": false,
                "properties": {
                    "text": { "type": "string" }
                }
            })
        });

        let program = JsonSchemaFsm::try_compile(&schema).map_err(|e| e.to_string())?;
        let mut progress = BranchProgress::from_program(program.clone(), seed);
        let pause = || cancelled() || (is_subtitle && self.queued.load(Ordering::Acquire) > 0);
        let mut core = self.brain.lock();
        let suffix_tokens = self.aux_prompt_cache.lock().encode(&core, &req.messages);
        let mut tier = core.vram_mode;
        loop {
            if tier != core.vram_mode {
                tier = core.vram_mode;
                progress = BranchProgress::from_program(program.clone(), seed);
            }
            if cancelled() { return Err("cancelled".into()); }
            let lora = self.lora_scales_aux(req, &task_name);
            let mask = resolve_mask_key(&core.union_plan, &task_name,
                self.current_language().code(), self.his_language().code());
            // Zero-Copy Prefix Branching (`with_branch(false)`): when a non-subtitle aux task
            // shares the exact live GPU consciousness-stream prefix, fork directly at `seq_pos`
            // and prefill ONLY the diverging suffix tokens with zero KV copy!
            let live_shared = if !is_subtitle && req.images.is_empty() {
                let committed_len = core
                    .asr_prefill_base_len()
                    .unwrap_or_else(|| core.stream.exact_token_count());
                let runner_ready = core.gpu_runner.as_ref().is_some_and(|r| {
                    committed_len > 0 && r.seq_pos == committed_len
                });
                if runner_ready && suffix_tokens.len() >= committed_len {
                    let live_tokens: Vec<u32> = core
                        .stream
                        .layers
                        .iter()
                        .flatten()
                        .take(committed_len)
                        .copied()
                        .collect();
                    if suffix_tokens[..committed_len] == live_tokens[..] {
                        Some(committed_len)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let (branch_tokens, isolated) = match live_shared {
                Some(prefix_len) => (&suffix_tokens[prefix_len..], false),
                None => (suffix_tokens.as_slice(), true),
            };
            let tokenizer = core
                .tokenizer
                .as_ref()
                .cloned()
                .ok_or_else(|| "brain tokenizer not loaded".to_string())?;
            let runner = core.gpu_runner.as_mut().ok_or("missing GPU runner")?;
            let res = run_fsm_branch_slice(
                runner,
                &tokenizer,
                &BranchSliceRequest {
                    logical_task: &task_name,
                    mask_task: &mask,
                    tokens: branch_tokens,
                    schema: &schema,
                    sampling: &sampling,
                    isolated,
                    limit: req.max_tokens,
                    lora: &lora,
                    image: None,
                },
                &mut progress,
                pause,
            )
            .map_err(|e| e.to_string())?;
            if cancelled() { return Err("cancelled".into()); }
            if !res.preempted { return Ok(res.text); }
            if !is_subtitle { return Err("preempted by foreground turn".into()); }
            parking_lot::MutexGuard::unlock_fair(core);
            core = self.brain.lock();
        }
    }

    pub(super) fn execute_aux_branch_free(
        &self,
        req: &AuxRequest,
        logical_task: String,
        preemptible: bool,
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        let owner = self.owner.load(Ordering::Acquire);
        let is_subtitle = TaskFamily::from_task_name(&logical_task) == TaskFamily::Subtitle;
        let eff_preemptible = if is_subtitle { false } else { preemptible };
        let _bg_guard = if eff_preemptible {
            Some(self.begin_background_preemptible()?)
        } else {
            None
        };
        let preempt_flag = _bg_guard.as_ref().map(|g| g.flag.as_ref());
        let cancelled = || owner != self.owner.load(Ordering::Acquire)
            || cancel.load(Ordering::Acquire) || preempt_flag.is_some_and(|f| f.load(Ordering::Acquire));
        if eff_preemptible && cancelled() {
            return Err("preempted by foreground turn".into());
        }
        let sampling = Self::sampling_cfg(&req.sampling, now_seed());
        sampling.validate().map_err(|e| e.to_string())?;
        let mut rng = SamplerRng::new(sampling.seed);
        let mut living = self.brain.lock();
        let suffix_tokens = self.aux_prompt_cache.lock().encode(&living, &req.messages);
        let lora = self.lora_scales_aux(req, &logical_task);
        let her = self.current_language().code();
        let his = self.his_language().code();
        let mask_key = resolve_mask_key(&living.union_plan, &logical_task, her, his);
        let tokenizer = living
            .tokenizer
            .as_ref()
            .cloned()
            .ok_or_else(|| "brain tokenizer not loaded".to_string())?;
        let mut decoder = tokenizer.new_stream_decoder();
        let zero_cvec = [0.0f32; NUM_EMOTION_DIMS];
        let live_shared = if !is_subtitle && req.images.is_empty() {
            let committed_len = living
                .asr_prefill_base_len()
                .unwrap_or_else(|| living.stream.exact_token_count());
            let runner_ready = living.gpu_runner.as_ref().is_some_and(|r| {
                committed_len > 0 && r.seq_pos == committed_len
            });
            if runner_ready && suffix_tokens.len() >= committed_len {
                let live_tokens: Vec<u32> = living
                    .stream
                    .layers
                    .iter()
                    .flatten()
                    .take(committed_len)
                    .copied()
                    .collect();
                if suffix_tokens[..committed_len] == live_tokens[..] {
                    Some(committed_len)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
        let mut out = String::new();
        let completed = if let Some(prefix_len) = live_shared {
            let tail = &suffix_tokens[prefix_len..];
            runner
                .with_branch(false, |r| {
                    if !tail.is_empty()
                        && !r.prefill_interruptible(tail, &mask_key, false, &zero_cvec, &lora, &cancelled)?
                    {
                        return Ok(false);
                    }
                    let mut generated_history: Vec<u32> = Vec::new();
                    let mut repeat_breaker = RepeatLoopBreaker::new();
                    let budget = wife_infer::generation_budget(req.max_tokens, r.seq_pos, r.context_limit());
                    if budget == 0 { anyhow::bail!("no generation context remains"); }
                    for _ in 0..budget {
                        if cancelled() { return Ok(false); }
                        let tok = r.sample_last_logits_gpu(&sampling, &mut rng, &generated_history, None)?;
                        if tok == tokenizer.special.im_end || tok == tokenizer.special.ple_eos {
                            break;
                        }
                        if repeat_breaker.push(tok) {
                            tracing::warn!(
                                emitted = generated_history.len(),
                                task = %logical_task,
                                "aux free-branch decode stopped by repeat loop circuit-breaker"
                            );
                            anyhow::bail!("infinite repeat loop detected in aux branch generation");
                        }
                        generated_history.push(tok);
                        let piece = decoder.push_token(&tokenizer, tok);
                        if !piece.is_empty() {
                            out.push_str(&piece);
                        }
                        if r.seq_pos < r.context_limit() {
                            r.forward_tokens_graphed_noread(&[tok], &mask_key, false, &zero_cvec, &lora)?;
                        } else {
                            break;
                        }
                    }
                    Ok(true)
                })
                .map(Some)
                .map_err(|e| e.to_string())?
        } else {
            let boundary = task_boundary(&suffix_tokens, tokenizer.special.im_start);
            runner
                .with_task_branch(&logical_task, &mask_key, &lora, &suffix_tokens, boundary, &cancelled, |r| {
                    let mut generated_history: Vec<u32> = Vec::new();
                    let mut repeat_breaker = RepeatLoopBreaker::new();
                    let budget = wife_infer::generation_budget(req.max_tokens, r.seq_pos, r.context_limit());
                    if budget == 0 { anyhow::bail!("no generation context remains"); }
                    for _ in 0..budget {
                        if cancelled() { return Ok(false); }
                        let tok = r.sample_last_logits_gpu(&sampling, &mut rng, &generated_history, None)?;
                        if tok == tokenizer.special.im_end || tok == tokenizer.special.ple_eos {
                            break;
                        }
                        if repeat_breaker.push(tok) {
                            tracing::warn!(
                                emitted = generated_history.len(),
                                task = %logical_task,
                                "aux free-branch decode stopped by repeat loop circuit-breaker"
                            );
                            anyhow::bail!("infinite repeat loop detected in aux branch generation");
                        }
                        generated_history.push(tok);
                        let piece = decoder.push_token(&tokenizer, tok);
                        if !piece.is_empty() {
                            out.push_str(&piece);
                        }
                        if r.seq_pos < r.context_limit() {
                            r.forward_tokens_graphed_noread(&[tok], &mask_key, false, &zero_cvec, &lora)?;
                        } else {
                            break;
                        }
                    }
                    Ok(true)
                })
                .map_err(|e| e.to_string())?
        };
        if completed != Some(true) {
            return Err("preempted by foreground turn".into());
        }
        Ok(out)
    }
}

pub(super) fn screen_schema() -> serde_json::Value {
    json!({
        "type": "object", "required": ["visible", "description"],
        "additionalProperties": false,
        "properties": { "visible": { "type": "boolean" }, "description": { "type": "string" } }
    })
}
