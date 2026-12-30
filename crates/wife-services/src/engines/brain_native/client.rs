//! `BrainClient`, `TextLlm`, `TextCondenser`, and `ImageSemantic` trait
//! implementations, including the foreground `stream_turn` prefill + MTP / FSM hotpath.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use wife_i18n::Lang;
use wife_infer::arch7_seka::{GdnDeltaSConfig, MemoryInceptionBank, SekaBundle, W4CvV2Bundle};
use wife_infer::engine::{ContextLayer, VramMode};
use wife_infer::grammar::JsonSchemaFsm;
use wife_infer::qwen4_runner::Qwen4GpuRunner;
use wife_infer::sampler::{LogitTelemetry, LogitTelemetryAccumulator, SamplerRng};
use wife_infer::vram_guard::{GAME_MAX_ACTIVE_TOKENS, GAME_SLOT_CTX};
use wife_mind::brain::{BrainClient, SamplingParams, TurnRequest};

use crate::engines::traits::{ImageSemantic, RgbFrame, TextCondenser, TextLlm};

use super::assets::{is_foreground_dialogue_task, resolve_mask_key};
use super::aux_branch::screen_schema;
use super::history;
use super::prompt_cache::{
    delivered_body, effective_assistant_prefill, image_prompt, Part, ASSISTANT_START,
};
use super::{now_seed, Anchors, Delivery, PrefixKeyInput, WifeBrainKernel};

const REPEAT_WINDOW: usize = 512;
const REPEAT_FOURGRAM_LIMIT: usize = 16;
const REPEAT_MAX_PERIOD: usize = 16;
const REPEAT_CYCLE_LIMIT: usize = 32;

/// O(1)-amortized infinite-repeat circuit-breaker matching `fsm_decode.py`:
/// stops generation if any 4-gram occurs >= 16 times within the latest 512 tokens
/// or any period in 1..=16 repeats >= 32 consecutive cycles.
#[derive(Debug, Default)]
pub(super) struct RepeatLoopBreaker {
    recent: VecDeque<u32>,
    fourgram_counts: HashMap<[u32; 4], usize>,
}

impl RepeatLoopBreaker {
    pub(super) fn push(&mut self, token: u32) -> bool {
        if self.recent.len() == REPEAT_WINDOW {
            let expired = [
                self.recent[0],
                self.recent[1],
                self.recent[2],
                self.recent[3],
            ];
            if let Some(count) = self.fourgram_counts.get_mut(&expired) {
                *count -= 1;
                if *count == 0 {
                    self.fourgram_counts.remove(&expired);
                }
            }
            self.recent.pop_front();
        }
        self.recent.push_back(token);
        let n = self.recent.len();
        if n >= 4 {
            let gram = [
                self.recent[n - 4],
                self.recent[n - 3],
                self.recent[n - 2],
                self.recent[n - 1],
            ];
            let hits = self.fourgram_counts.entry(gram).or_insert(0);
            *hits += 1;
            if *hits >= REPEAT_FOURGRAM_LIMIT {
                return true;
            }
        }
        self.has_exact_cycle()
    }

    pub(super) fn has_exact_cycle(&self) -> bool {
        let n = self.recent.len();
        if n < REPEAT_CYCLE_LIMIT {
            return false;
        }
        let last = self.recent[n - 1];
        let max_period = REPEAT_MAX_PERIOD.min(n / REPEAT_CYCLE_LIMIT);
        for period in 1..=max_period {
            if self.recent[n - 1 - period] != last || self.recent[n - 1 - 2 * period] != last {
                continue;
            }
            let total = period * REPEAT_CYCLE_LIMIT;
            let start = n - total;
            let tail_start = n - period;
            let mut matched = true;
            for offset in 0..(total - period) {
                if self.recent[start + offset] != self.recent[tail_start + (offset % period)] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Default)]
pub(super) struct DecodePath {
    steps: usize,
    useful: usize,
    elapsed: std::time::Duration,
}

impl DecodePath {
    pub(super) fn record(&mut self, useful: usize, elapsed: std::time::Duration) {
        self.steps += 1;
        self.useful += useful;
        self.elapsed += elapsed;
    }

    fn tokens_per_ms(&self) -> f64 {
        if self.elapsed.is_zero() { return 0.0; }
        self.useful as f64 / (1000.0 * self.elapsed.as_secs_f64())
    }
}

#[derive(Debug, Default)]
pub(super) struct DecodeCosts {
    pub(super) pair: DecodePath,
    pub(super) single: DecodePath,
    draft: std::time::Duration,
    accepted: std::time::Duration,
    rejected: std::time::Duration,
    kv: std::time::Duration,
    host: std::time::Duration,
    outside_support: usize,
    ratio_rejected: usize,
    other_rejected: usize,
    accepted_pairs: usize,
    device_pairs: usize,
    unavailable: usize,
}

impl DecodeCosts {
    // Compare cumulative useful output per wall time. Re-measure the
    // slower route logarithmically as the context grows.
    pub(super) fn choose_pair(&self) -> bool {
        let samples = self.pair.steps + self.single.steps;
        let probes = (samples + 1).ilog2() as usize;
        if self.pair.steps < probes { return true; }
        if self.single.steps < probes { return false; }
        self.pair.elapsed.as_nanos() * self.single.useful as u128
            <= self.single.elapsed.as_nanos() * self.pair.useful as u128
    }

    fn failure(&self, phase: &'static str, err: anyhow::Error) -> String {
        tracing::error!(phase, error = %err, costs = ?self, "native decode failed");
        err.to_string()
    }
}

impl BrainClient for WifeBrainKernel {
    fn speech_prefix_cache(&self) -> Option<&dyn wife_mind::brain::SpeechPrefixCache> {
        Some(self)
    }

    fn pending_episodic_spill(&self) -> Option<u64> {
        WifeBrainKernel::pending_episodic_spill(self)
    }
    fn acknowledge_episodic_spill(&self, ticket: u64) -> bool {
        WifeBrainKernel::acknowledge_episodic_spill(self, ticket)
    }

    fn feeling_enabled(&self) -> bool {
        true
    }

    fn is_native_kernel(&self) -> bool {
        true
    }

    fn has_vision(&self) -> bool {
        self.has_vision && self.vit_weights.read().is_some()
    }

    fn serves(&self, adapter: &str) -> bool {
        if matches!(
            adapter,
            "base"
                | "speech"
                | "hands"
                | "listen"
                | "act"
                | "subtitle"
                | "profile"
                | "reflect"
                | "episodic_bridge"
                | "vision"
                | "blind"
                | "calculator"
        ) {
            return true;
        }
        self.manifest
            .as_ref()
            .is_some_and(|m| m.adapters.iter().any(|a| a.name == adapter))
    }

    fn exact_token_count(&self) -> Option<usize> {
        Some(self.brain.lock().stream.exact_token_count())
    }

    fn slot_context(&self) -> Option<usize> {
        Some(self.slot_ctx.load(Ordering::Acquire))
    }

    fn append_context_segment(&self, layer: u8, text: &str) {
        if text.is_empty() {
            return;
        }
        let ctx_layer = match layer {
            0 => ContextLayer::L1Immutable,
            1 => ContextLayer::L2Capability,
            2 => ContextLayer::L3ProfileBridge,
            3 => ContextLayer::L4History,
            _ => ContextLayer::L5Sensory,
        };
        let mut living = self.brain.lock();
        self.last_prefix_key.lock().take();
        self.delivery.lock().take();
        let toks = living.tokenizer.encode(text);
        living.append_context_segment(ctx_layer, &toks);
    }

    fn speculative_prefill_asr(&self, text: &str) {
        // Never contend with an active foreground turn.
        if self.calls.lock().foreground > 0 {
            return;
        }
        let Some(mut living) = self.brain.try_lock() else {
            return;
        };
        let clean = text.trim();
        if clean.is_empty() {
            if living.asr_prefill_base_len().is_some() {
                living.speculative_prefill_asr(&[]);
                living.finalize_asr_prefill();
            }
            return;
        }
        let toks = living.tokenizer.encode(clean);
        living.speculative_prefill_asr(&toks);
    }

    fn set_live_emotion(&self, dim: usize, value: f32) {
        WifeBrainKernel::set_live_emotion(self, dim, value);
    }

    fn set_seka_bundle(&self, bundle: Option<&SekaBundle>) -> Result<(), String> {
        WifeBrainKernel::set_seka_bundle(self, bundle)
    }

    fn set_qsa_pin_prefix_tokens(&self, tokens: usize) -> Result<(), String> {
        WifeBrainKernel::set_qsa_pin_prefix_tokens(self, tokens)
    }

    fn set_gdn_deltas_config(&self, cfg: Option<GdnDeltaSConfig>) -> Result<(), String> {
        WifeBrainKernel::set_gdn_deltas_config(self, cfg)
    }

    fn set_memory_inception_bank(&self, bank: Option<&MemoryInceptionBank>) -> Result<(), String> {
        WifeBrainKernel::set_memory_inception_bank(self, bank)
    }

    fn set_cvec_v2_bundle(&self, bundle: Option<&W4CvV2Bundle>) -> Result<(), String> {
        WifeBrainKernel::set_cvec_v2_bundle(self, bundle)
    }

    fn set_cvec_v2_axis_weights(&self, weights: &HashMap<String, f32>) -> Result<(), String> {
        WifeBrainKernel::set_cvec_v2_axis_weights(self, weights)
    }

    fn has_cvec_v2_bundle(&self) -> bool {
        WifeBrainKernel::has_cvec_v2_bundle(self)
    }

    fn last_gdn_surprise_drift(&self) -> f32 {
        WifeBrainKernel::last_gdn_surprise_drift(self)
    }

    fn last_turn_logit_telemetry(&self) -> Option<LogitTelemetry> {
        *self.last_logit_telemetry.read()
    }

    fn commit_delivered_text(&self, full: &str, heard: &str) {
        if !full.starts_with(heard) { return; }
        let mut living = self.brain.lock();
        let mut delivery = self.delivery.lock();
        let Some(base) = delivery.as_ref() else { return };
        let mut anchors = self.anchors.lock();
        let generated: Vec<_> = living.stream.layers.iter().flatten()
            .skip(base.prompt_len).copied().collect();
        let wire_end = generated.last().is_some_and(|&t| t == living.tokenizer.special.im_end
            || t == living.tokenizer.special.ple_eos);
        let raw = living.tokenizer.published_prefix(&generated[..generated.len() - usize::from(wire_end)]);
        let Some(body) = delivered_body(&raw, full, heard, true) else {
            // An unrelated or incomplete callback cannot consume a newer turn.
            // Only a subsequent authoritative render can establish a match.
            anchors.live_uniform = false;
            return;
        };
        let tokens = if body.is_empty() { Vec::new() } else {
            let block = living.tokenizer.encode(&Part::Message("assistant", &body).render());
            let start = living.tokenizer.encode(ASSISTANT_START);
            let Some(tail) = block.strip_prefix(start.as_slice()) else { return };
            tail.to_vec()
        };
        // A tier change can outlive playback. Its old mask is no longer
        // installed, so commit the wire history and let the next prompt replay it.
        let Some(checkpoint) = anchors.prompt.as_ref() else {
            living.stream.truncate_to(base.prompt_len);
            living.stream.append_segment(ContextLayer::L5Sensory, &tokens);
            delivery.take();
            return;
        };
        if checkpoint.position() != base.prompt_len { return; }
        let complete = heard.trim_end() == full.trim_end();
        let replay = if !tokens.is_empty() && complete && anchors.system.is_some() {
            anchors.commit_history(&mut living, base, &tokens, &|| false)
        } else {
            let Some(r) = living.gpu_runner.as_mut() else { return };
            let reusable = base.uniform && r.seq_pos == base.prompt_len + generated.len()
                && tokens.starts_with(&generated);
            (|| -> Result<()> {
                let offset = if reusable { generated.len() } else {
                    r.rewind_checkpoint(checkpoint)?;
                    0
                };
                if offset < tokens.len() {
                    r.prefill_tokens_noread(&tokens[offset..], &base.task, true, &base.cvec, &base.lora)?;
                }
                Ok(())
            })()
        };
        living.stream.truncate_to(base.prompt_len);
        if let Err(err) = replay {
            self.last_prefix_key.lock().take();
            anchors.live_uniform = false;
            tracing::error!(%err, "delivery replay failed");
        } else {
            living.stream.append_segment(ContextLayer::L5Sensory, &tokens);
            anchors.live_uniform = true;
        }
        delivery.take();
    }

    fn switch_language(&self, lang: Lang) -> Result<(), String> {
        let his = *self.his_lang.read();
        self.switch_language_pair(lang, his)
    }

    fn tier_residency(&self) -> Option<wife_infer::vram_guard::TierResidency> {
        Some(self.brain.try_lock()?.gpu_runner.as_ref()?.tier_residency())
    }

    fn set_vram_mode(&self, game_mode: bool) -> Result<(), String> {
        let t0 = Instant::now();
        let target = if game_mode {
            VramMode::Game
        } else {
            VramMode::Daily
        };
        let _lease = self.speech.lock();
        let sizing = *self.vram_sizing.read();
        let mut living = self.brain.lock();
        let active_tokens=living.stream.exact_token_count();
        if living.cfg.vram_mode==target {return Ok(());}
        let mut vision_cache = self.vision_cache.lock();
        if game_mode { vision_cache.release_device(); }
        if let Some(r) = living.gpu_runner.as_mut() {
            r.set_game(game_mode).map_err(|e| e.to_string())?;
        } else if let Some(guard) = living.vram_guard.as_mut() {
            if game_mode {
                let game_exp = sizing.game_expert_bytes.min(guard.expert_pool.reserved_bytes());
                let game_kv = sizing.game_kv_bytes.min(guard.kv_pool.reserved_bytes());
                guard
                    .transition_daily_to_game(
                        game_exp,
                        game_kv,
                        active_tokens,
                        GAME_MAX_ACTIVE_TOKENS,
                        sizing.bytes_per_kv_tok,
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                let daily_exp = sizing.daily_expert_bytes.min(guard.expert_pool.reserved_bytes());
                let daily_kv = sizing.daily_kv_bytes.min(guard.kv_pool.reserved_bytes());
                guard
                    .transition_game_to_daily(daily_exp, daily_kv)
                    .map_err(|e| e.to_string())?;
            }
        }
        self.last_prefix_key.lock().take();
        let mut anchors = self.anchors.lock();
        *anchors = Anchors { epoch: anchors.epoch, ..Default::default() };
        living.set_vram_mode(target);
        *self.vram_mode.write() = target;
        let ctx = if game_mode {
            GAME_SLOT_CTX.min(self.daily_slot_ctx)
        } else {
            self.daily_slot_ctx
        };
        self.slot_ctx.store(ctx, Ordering::Release);
        *self.last_vram_transition_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
        let spill = if game_mode {
            match living.gpu_runner.as_ref() {
                Some(r) => Some((r.spill_tokens(), r.seq_pos.saturating_sub(r.spill_tokens()))),
                None => living.vram_guard.as_ref().and_then(|g| g.spilled_kv.as_ref())
                    .map(|s| (s.spilled_tokens, s.retained_tokens)),
            }
        } else { None };
        drop(anchors);
        drop(living);
        drop(_lease);
        let callback = self.on_spill.lock().clone();
        if let (Some(cb), Some((spilled, retained))) = (callback, spill.filter(|(n, _)| *n > 0)) {
            cb(spilled, retained);
        }
        Ok(())
    }

    fn describe_image_rgb(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
        prompt: &str,
    ) -> Result<String, String> {
        self.describe_observation(width, height, rgb, prompt, screen_schema())
    }

    fn register_foreground_guard(&self) -> Option<Box<dyn Send>> {
        Some(Box::new(self.begin_foreground()))
    }

    fn wait_for_foreground_idle(&self, deadline: Instant) -> bool {
        let mut st = self.calls.lock();
        while st.foreground > 0 {
            if self
                .foreground_idle
                .wait_until(&mut st, deadline)
                .timed_out()
            {
                return false;
            }
        }
        true
    }

    fn stream_turn(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        let _fg = self.begin_foreground();
        let logical_task = self.resolve_task_name(req, "speech");
        if !is_foreground_dialogue_task(&logical_task) {
            let result = if req.schema.is_some() {
                self.execute_aux_branch(req, logical_task, false, cancel)?
            } else {
                self.execute_aux_branch_free(req, logical_task, false, cancel)?
            };
            on_piece(&result);
            return Ok(());
        }
        crate::engines::timing::model_stage("native_queued");
        let queued_at = Instant::now();
        let _lease=self.speech.lock();
        let mut living = self.lock_foreground();
        crate::engines::timing::model_stage("native_acquired");
        tracing::debug!(foreground_queue_us = queued_at.elapsed().as_micros() as u64, "native speech");
        if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
        let lora=self.lora_scales(req,&logical_task);
        let sampling=Self::sampling_cfg(&req.sampling,now_seed());
        sampling.validate().map_err(|e|e.to_string())?;
        let mut rng=SamplerRng::new(sampling.seed);
        self.sync_control_vectors(&req.control_vectors);
        let mask_task = resolve_mask_key(&living.union_plan, &logical_task, self.current_language().code(), self.his_language().code());
        let cv = self.emotions.snapshot_capped_scales();
        let cur_prefix_key = self.prefix_key(
            &living,
            PrefixKeyInput {
                task: &logical_task,
                mask: &mask_task,
                adapter: &req.adapter,
                lora: &lora,
                cv: &cv,
            },
        );
        let tokenizer=Arc::clone(&living.tokenizer);
        let mut decoder=tokenizer.new_stream_decoder();
        let (prompt, image_position) = if req.images.is_empty() {
            (self.prompt_cache.lock().encode(&living, &req.messages), 0)
        } else {
            image_prompt(&tokenizer, &req.messages)?
        };
        if let Some(base) = living.asr_prefill_base_len() {
            living.stream.truncate_to(base);
            living.finalize_asr_prefill();
        }
        let mut history = prompt.ids;
        let old_len = living.stream.exact_token_count();
        let common = living.stream.layers.iter().flatten().zip(&history)
            .take_while(|(a, b)| a == b).count();
        let mut spans=Vec::new();
        if !req.images.is_empty() {
            let vit=self.vit_weights.read().clone().ok_or("missing ViT")?;
            let daily_mode = living.cfg.vram_mode == VramMode::Daily;
            if req.images.len() == 2
                && req.images[0].width == req.images[1].width
                && req.images[0].height == req.images[1].height
            {
                // True 2-frame temporal delta patching (`temporal_patch_size = 2`) into one
                // fused temporal span instead of duplicating each frame statically.
                if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
                let v0 = wife_infer::RgbFrameView::new(
                    req.images[0].width, req.images[0].height, &req.images[0].rgb,
                ).map_err(|e| e.to_string())?;
                let v1 = wife_infer::RgbFrameView::new(
                    req.images[1].width, req.images[1].height, &req.images[1].rgb,
                ).map_err(|e| e.to_string())?;
                spans.push(self.vision_cache.lock().encode_pair(
                    &vit, v0, v1, daily_mode, &|| cancel.load(Ordering::Acquire),
                ).map_err(|e| e.to_string())?);
            } else {
                for img in &req.images {
                    if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
                    let view=wife_infer::RgbFrameView::new(img.width,img.height,&img.rgb).map_err(|e|e.to_string())?;
                    spans.push(self.vision_cache.lock().encode(
                        &vit, view, daily_mode, &|| cancel.load(Ordering::Acquire),
                    ).map_err(|e|e.to_string())?);
                }
            }
        }
        let runner=living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
        self.flush_pending_cvec_v2_weights(runner);
        let assistant_prefill = effective_assistant_prefill(req, &logical_task);
        let prefill_ids: Vec<u32> = assistant_prefill
            .map(|prefix| tokenizer.encode(prefix))
            .unwrap_or_default();
        let vision_len:usize=spans.iter().map(|s|s.num_tokens()+2).sum();
        let prompt_len = history.len().saturating_add(vision_len);
        let total_prefill_len = prompt_len.saturating_add(prefill_ids.len());
        let cancelled = || cancel.load(Ordering::Acquire);
        if cancelled() { return Err("cancelled".into()); }
        let mut anchors = self.anchors.lock();
        let key = self.last_prefix_key.lock().take();
        let change = if !spans.is_empty() { "image" }
            else if anchors.epoch != req.epoch_checkpoint_id { "epoch" }
            else if runner.seq_pos != old_len { "position" }
            else { key.as_ref().map_or("cold", |k| k.change(&cur_prefix_key)) };
        let compatible = key.as_ref() == Some(&cur_prefix_key) && spans.is_empty()
            && anchors.epoch == req.epoch_checkpoint_id && runner.seq_pos == old_len;
        let boundary = history::history_boundary(prompt.system, prompt.history, runner.prefill_tile_tokens());
        let prepared = anchors.prepared.take().filter(|saved| {
            old_len == 0 && spans.is_empty() && runner.can_prime()
                && saved.matches(&history[..prompt.system], &cur_prefix_key,
                    req.epoch_checkpoint_id, self.owner.load(Ordering::Acquire))
        });
        let checkpoint = compatible.then(|| {
            anchors.best(common, prompt.system, prompt.history, prompt_len, boundary)
        }).flatten();
        let reuse_live = anchors.live_uniform && checkpoint.is_some_and(|p| p.position() == old_len);
        let can_reuse = checkpoint.is_some() || prepared.is_some();
        let budget = runner.prepare_prompt(total_prefill_len, req.max_tokens, can_reuse)
            .map_err(|e| e.to_string())?;
        let system_end_planned = if prompt.system > image_position {
            prompt.system + vision_len
        } else {
            prompt.system
        };
        let pin_tokens = self.resolve_dialogue_l1_pin_tokens(system_end_planned, prompt_len);
        let l1_pin = if wife_infer::w4m::TaskFamily::is_dialogue(&logical_task) && pin_tokens > 0 {
            wife_infer::L1PrefixPinConfig::new(pin_tokens)
        } else {
            wife_infer::L1PrefixPinConfig::disabled()
        };
        runner.set_l1_prefix_pin(l1_pin);
        if !reuse_live && runner.seq_pos != 0 {
            if let Some(saved) = checkpoint {
                runner.rewind_checkpoint(saved).map_err(|e| e.to_string())?;
            }
        }
        if let Some(saved) = prepared {
            if let Some(system) = runner.install_system(saved.gpu).map_err(|e| e.to_string())? {
                anchors.system = Some(system);
                crate::engines::timing::model_stage("native_system_hit");
            }
        }
        let prefix = runner.seq_pos;
        crate::engines::timing::model_stage("native_prefill");
        self.delivery.lock().take();
        let mut image_ids = Vec::with_capacity(vision_len);
        if !spans.is_empty() && !runner.prefill_interruptible(
            &history[..image_position], &mask_task, true, &cv, &lora, &cancelled,
        ).map_err(|e| e.to_string())? { return Err("cancelled".into()); }
        for span in &spans {
            if !runner.forward_image_interruptible(span, &mask_task, true, &cv, &lora, &cancelled)
                .map_err(|e| e.to_string())? { return Err("cancelled".into()); }
            image_ids.push(tokenizer.special.vision_start);
            image_ids.extend(std::iter::repeat_n(tokenizer.special.image_pad,span.num_tokens()));
            image_ids.push(tokenizer.special.vision_end);
        }
        history.splice(image_position..image_position, image_ids);
        let after_images = |end: usize| if end > image_position { end + vision_len } else { end };
        let system_end = after_images(prompt.system);
        let history_end = after_images(prompt.history);
        let advance = |runner: &mut Qwen4GpuRunner, end: usize| -> Result<(), String> {
            if runner.seq_pos < end && !runner.prefill_interruptible(
                &history[runner.seq_pos..end], &mask_task, true, &cv, &lora, &cancelled,
            ).map_err(|e| e.to_string())? {
                return Err("cancelled".into());
            }
            Ok(())
        };
        let history_anchor = if history_end == system_end { 0 } else { history_end };
        let tile_anchor = if boundary > system_end && boundary < history_end { boundary } else { 0 };
        let Anchors { system, tiles, history: prior_history, .. } = &mut *anchors;
        for (end, slot) in [(system_end, system), (tile_anchor, tiles), (history_anchor, prior_history)] {
            if vision_len > 0 || end == 0 || end >= prompt_len {
                *slot = None;
            } else if end > prefix {
                advance(runner, end)?;
                runner.save_checkpoint(slot).map_err(|e| e.to_string())?;
            } else if slot.as_ref().is_some_and(|p| p.position() != end) {
                *slot = None;
            }
        }
        if vision_len == 0 && history_anchor != 0 && boundary == history_end {
            anchors.tiles = anchors.history.clone();
        }
        advance(runner, prompt_len)?;
        if cancelled() { return Err("cancelled".into()); }
        runner.save_checkpoint(&mut anchors.prompt).map_err(|e| e.to_string())?;
        if !prefill_ids.is_empty() {
            if !runner
                .prefill_interruptible(&prefill_ids, &mask_task, true, &cv, &lora, &cancelled)
                .map_err(|e| e.to_string())?
            {
                return Err("cancelled".into());
            }
            history.extend_from_slice(&prefill_ids);
        }
        crate::engines::timing::model_stage("native_ready");
        anchors.epoch = req.epoch_checkpoint_id;
        anchors.live_uniform = false;
        drop(anchors);
        tracing::debug!(token_cache_hits = prompt.hits, kv_hits = prefix, key_change = change,
            replay_tokens = prompt_len - prefix, discarded_tokens = old_len.saturating_sub(prefix),
            budget, spill = runner.spill_tokens(), "native prompt");
        #[cfg(test)]
        self.reused_prompt_tokens.store(prefix, Ordering::Relaxed);
        let has_penalties = sampling.dry_multiplier > 0.0
            || sampling.presence_penalty != 0.0
            || sampling.repeat_penalty != 1.0;
        let is_greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        let use_mtp = req.schema.is_none() && runner.has_mtp();
        let vocab_size = runner.vocab_size();
        // Queue the exact uncertainty sample in stream order, before the
        // next graph overwrites logits. Defer its CPU reduction until delivery.
        let prompt_observation = runner.stage_logit_telemetry().map_err(|e| e.to_string())?;
        *self.delivery.lock()=Some(Delivery{uniform: true,task:mask_task.clone(),lora,cvec:cv,prompt_len});
        if spans.is_empty() { *self.last_prefix_key.lock() = Some(cur_prefix_key); }
        living.stream = Default::default();
        let header = after_images(prompt.header);
        living.stream.append_segment(ContextLayer::L1Immutable, &history[..header]);
        living.stream.append_segment(ContextLayer::L3ProfileBridge, &history[header..system_end]);
        living.stream.append_segment(ContextLayer::L4History, &history[system_end..history_end]);
        living.stream.append_segment(ContextLayer::L5Sensory, &history[history_end..]);
        let first = if use_mtp {
            let r = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
            Some(r.sample_last_logits_gpu(&sampling, &mut rng, &history[prompt_len..], None).map_err(|e| e.to_string())?)
        } else { None };
        drop(living);
        if let Some(prefix) = assistant_prefill {
            if cancel.load(Ordering::Acquire) {
                return Err("cancelled".into());
            }
            on_piece(prefix);
        }
        if let Some(mut cur_tok) = first {
            let mut emitted = 0usize;
            let mut costs = DecodeCosts::default();
            let mut repeat_breaker = RepeatLoopBreaker::default();
            let eos = |t| t == tokenizer.special.im_end || t == tokenizer.special.ple_eos;
            while emitted < budget {
                if cancel.load(Ordering::Acquire) { return Err("cancelled".into()); }
                if cur_tok == tokenizer.special.im_end || cur_tok == tokenizer.special.ple_eos {
                    break;
                }
                if repeat_breaker.push(cur_tok) {
                    tracing::warn!(
                        emitted,
                        task = %logical_task,
                        "native MTP decode stopped by repeat loop circuit-breaker"
                    );
                    break;
                }
                let rem_budget = budget.saturating_sub(emitted);
                if rem_budget == 1 {
                    let mut living = self.lock_foreground();
                    if cancel.load(Ordering::Acquire) || self.delivery.lock().is_none() { return Err("cancelled".into()); }
                    let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
                    self.flush_pending_cvec_v2_weights(runner);
                    let cv = self.decode_scales();
                    if runner.seq_pos < runner.context_limit() {
                        runner.prefill_tokens_noread(&[cur_tok], &mask_task, true, &cv, &lora).map_err(|e| e.to_string())?;
                        living.stream.append_segment(ContextLayer::L5Sensory, &[cur_tok]);
                    }
                    drop(living);
                    history.push(cur_tok);
                    let piece = decoder.push_token(&tokenizer, cur_tok);
                    if !piece.is_empty() { on_piece(&piece); }
                    break;
                }
                let started = Instant::now();
                history.push(cur_tok);
                emitted += 1;
                let piece = decoder.push_token(&tokenizer, cur_tok);
                if !piece.is_empty() { on_piece(&piece); }

                let mut living = self.lock_foreground();
                if cancel.load(Ordering::Acquire) || self.delivery.lock().is_none() { return Err("cancelled".into()); }
                let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
                self.flush_pending_cvec_v2_weights(runner);
                let cv = self.decode_scales();
                let ctx_left = runner.context_limit().saturating_sub(runner.seq_pos);
                if ctx_left == 0 { return Err("context length exceeded".into()); }
                let aligned = runner.mtp_can_draft();
                let eligible = aligned && ctx_left >= 2;
                let pair = eligible && costs.choose_pair();
                let generated = &history[prompt_len..];
                let compute = Instant::now();
                let mut extra_accepted: Vec<u32> = Vec::new();
                let next = if pair && is_greedy && !has_penalties && rem_budget >= 3 && ctx_left >= 3 {
                    // M=3 greedy MTP drafting via blk.40 two-step self-draft + M=3 parallel verify.
                    let [d1, d2] = runner
                        .mtp_draft_two_tokens(cur_tok, &mask_task)
                        .map_err(|e| costs.failure("draft M=3", e))?;
                    costs.draft += compute.elapsed();
                    let verify = Instant::now();
                    let verify_toks: Vec<u32> = if eos(d1) {
                        vec![cur_tok, d1]
                    } else {
                        vec![cur_tok, d1, d2]
                    };
                    let (accepted, next, rejected) = runner
                        .mtp_verify_step_gpu(&verify_toks, &mask_task, true, &cv, &lora)
                        .map_err(|e| costs.failure("verify M=3", e))?;
                    if accepted.len() > 1 {
                        costs.accepted_pairs += 1;
                        costs.accepted += verify.elapsed();
                        extra_accepted.extend_from_slice(&accepted[1..]);
                    } else if rejected {
                        costs.other_rejected += 1;
                        costs.rejected += verify.elapsed();
                    }
                    next
                } else if pair && runner.can_sample_mtp_device(&sampling) {
                    use wife_infer::qwen4_runner::DraftDecision;
                    let step = runner.mtp_step_device(
                        cur_tok, &mask_task, true, &cv, &lora, &sampling, &mut rng, generated,
                    ).map_err(|e| costs.failure("device MTP", e))?;
                    costs.device_pairs += 1;
                    costs.draft += step.draft_time;
                    match step.decision {
                        DraftDecision::Accepted => {
                            costs.accepted += step.verify_time;
                            costs.accepted_pairs += 1;
                        }
                        reason => {
                            costs.rejected += step.verify_time;
                            if reason == DraftDecision::OutsideSupport { costs.outside_support += 1; }
                            else { costs.ratio_rejected += 1; }
                        }
                    }
                    if step.committed == 2 {
                        extra_accepted.push(step.tokens[1]);
                    }
                    step.next
                } else if pair {
                    let (draft, probs) = if is_greedy {
                        runner.mtp_draft_next_token(cur_tok, &mask_task).map(|id| (id, Vec::new()))
                    } else {
                        runner.mtp_draft_next_token_with_sampling(cur_tok, &mask_task, &sampling, &mut rng, generated)
                    }.map_err(|e| costs.failure("draft", e))?;
                    costs.draft += compute.elapsed();
                    let verify = Instant::now();
                    let tokens = [cur_tok, draft];
                    let prefix = &generated[..generated.len() - 1];
                    let (accepted, next, rejected) = if !is_greedy {
                        runner.mtp_verify_step_stochastic(
                            &tokens, &probs, &mask_task, true, &cv, &lora, &sampling, &mut rng, prefix,
                        )
                    } else if has_penalties {
                        runner.mtp_verify_step_gpu_with_sampling(
                            &tokens, &mask_task, true, &cv, &lora, &sampling, prefix,
                        )
                    } else {
                        runner.mtp_verify_step_gpu(&tokens, &mask_task, true, &cv, &lora)
                    }.map_err(|e| costs.failure("verify", e))?;
                    if rejected {
                        costs.other_rejected += 1;
                        costs.rejected += verify.elapsed();
                    } else {
                        costs.accepted_pairs += 1;
                        costs.accepted += verify.elapsed();
                    }
                    if let Some(&id) = accepted.get(1) {
                        extra_accepted.push(id);
                    }
                    next
                } else {
                    if !eligible { costs.unavailable += 1; }
                    if aligned {
                        let (next, kv) = runner.mtp_advance_and_sample(
                            cur_tok, &mask_task, &cv, &lora, &sampling, &mut rng, generated,
                        ).map_err(|e| costs.failure("KV advance and single step", e))?;
                        costs.kv += kv;
                        next
                    } else {
                        runner.forward_tokens_graphed_sample(
                            &[cur_tok], &mask_task, true, &cv, &lora, &sampling, &mut rng, generated, None,
                        ).map_err(|e| costs.failure("single step", e))?
                    }
                };
                let compute_time = compute.elapsed();
                let mut committed = Vec::with_capacity(1 + extra_accepted.len());
                committed.push(cur_tok);
                committed.extend_from_slice(&extra_accepted);
                living.stream.append_segment(ContextLayer::L5Sensory, &committed);
                drop(living);
                let mut hit_eos = false;
                let mut hit_repeat = false;
                let mut visible_extra = 0usize;
                for id in extra_accepted {
                    if eos(id) {
                        hit_eos = true;
                        break;
                    }
                    history.push(id);
                    emitted += 1;
                    visible_extra += 1;
                    let piece = decoder.push_token(&tokenizer, id);
                    if !piece.is_empty() { on_piece(&piece); }
                    if repeat_breaker.push(id) {
                        hit_repeat = true;
                    }
                }
                let elapsed = started.elapsed();
                costs.host += elapsed.saturating_sub(compute_time);
                let path = if pair { &mut costs.pair } else { &mut costs.single };
                path.record(1 + visible_extra, elapsed);
                if hit_repeat {
                    tracing::warn!(
                        emitted,
                        task = %logical_task,
                        "native MTP decode stopped by repeat loop circuit-breaker"
                    );
                    break;
                }
                if hit_eos { break; }
                cur_tok = next;
            }
            tracing::debug!(?costs, pair_tokens_ms = costs.pair.tokens_per_ms(),
                single_tokens_ms = costs.single.tokens_per_ms(), "native MTP");
        } else {
            let mut fsm = req
                .schema
                .as_ref()
                .map(JsonSchemaFsm::try_compile)
                .transpose()
                .map_err(|e| e.to_string())?;
            let vocab_bytes = tokenizer.vocab_token_bytes(vocab_size);
            let vocab_index = tokenizer.vocab_byte_index(vocab_size);
            let build_mask = |f: &JsonSchemaFsm| {
                f.build_token_bitmask_indexed(vocab_bytes, vocab_index, Some(tokenizer.special.im_end))
            };
            let mut mask = fsm.as_ref().map(build_mask);
            let mut index = 0usize;
            let mut repeat_breaker = RepeatLoopBreaker::default();
            while index < budget {
                if cancel.load(Ordering::Acquire){return Err("cancelled".into());}
                let emitted_toks: Vec<u32> = {
                    let mut living = self.lock_foreground();
                    if cancel.load(Ordering::Acquire) || self.delivery.lock().is_none() { return Err("cancelled".into()); }
                    let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
                    self.flush_pending_cvec_v2_weights(runner);
                    let tok = runner.sample_last_logits_gpu(&sampling, &mut rng, &history[prompt_len..], mask.as_deref()).map_err(|e| e.to_string())?;
                    if tok == tokenizer.special.im_end || tok == tokenizer.special.ple_eos { break; }
                    if let Some(f) = fsm.as_mut() {
                        if !f.advance_bytes(&vocab_bytes[tok as usize]) {
                            return Err(format!("FSM rejected sampled token {tok}"));
                        }
                    }
                    let rem = budget.saturating_sub(index + 1);
                    let ctx_left = runner.context_limit().saturating_sub(runner.seq_pos);
                    let plain_mtp_steps = if runner.has_mtp()
                        && is_greedy
                        && !has_penalties
                        && runner.mtp_can_draft()
                        && rem >= 1
                        && ctx_left >= 2
                        && fsm.as_ref().is_some_and(|f| !f.is_terminal() && f.supports_plain_string_mtp(vocab_index, 1))
                    {
                        if rem >= 2
                            && ctx_left >= 3
                            && fsm.as_ref().is_some_and(|f| f.supports_plain_string_mtp(vocab_index, 2))
                        {
                            2usize
                        } else {
                            1usize
                        }
                    } else {
                        0usize
                    };
                    if plain_mtp_steps > 0 {
                        let drafts: Vec<u32> = if plain_mtp_steps == 2 {
                            let [d1, d2] = runner.mtp_draft_two_tokens(tok, &mask_task).map_err(|e| e.to_string())?;
                            if d1 != tokenizer.special.im_end
                                && d1 != tokenizer.special.ple_eos
                                && vocab_index.is_plain_string_token(d1)
                            {
                                if d2 != tokenizer.special.im_end
                                    && d2 != tokenizer.special.ple_eos
                                    && vocab_index.is_plain_string_token(d2)
                                {
                                    vec![tok, d1, d2]
                                } else {
                                    vec![tok, d1]
                                }
                            } else {
                                vec![tok]
                            }
                        } else {
                            let d1 = runner.mtp_draft_next_token(tok, &mask_task).map_err(|e| e.to_string())?;
                            if d1 != tokenizer.special.im_end
                                && d1 != tokenizer.special.ple_eos
                                && vocab_index.is_plain_string_token(d1)
                            {
                                vec![tok, d1]
                            } else {
                                vec![tok]
                            }
                        };
                        if drafts.len() >= 2 {
                            let (accepted, _next, _rej) = runner
                                .mtp_verify_step_gpu(&drafts, &mask_task, true, &self.decode_scales(), &lora)
                                .map_err(|e| e.to_string())?;
                            if let Some(f) = fsm.as_mut() {
                                for &extra in &accepted[1..] {
                                    if !f.advance_bytes(&vocab_bytes[extra as usize]) {
                                        return Err(format!("FSM rejected plain-string MTP token {extra}"));
                                    }
                                }
                            }
                            if !cancel.load(Ordering::Acquire) {
                                mask = fsm.as_ref().filter(|f| !f.is_terminal()).map(build_mask);
                            }
                            living.stream.append_segment(ContextLayer::L5Sensory, &accepted);
                            accepted
                        } else {
                            let needs_mask = index + 1 < budget && runner.seq_pos + 1 < runner.context_limit();
                            runner.forward_token_overlapped(tok, &mask_task, true, &self.decode_scales(), &lora, || {
                                if needs_mask && !cancel.load(Ordering::Acquire) {
                                    mask = fsm.as_ref().filter(|f| !f.is_terminal()).map(build_mask);
                                }
                            }).map_err(|e| e.to_string())?;
                            living.stream.append_segment(ContextLayer::L5Sensory, &[tok]);
                            vec![tok]
                        }
                    } else {
                        let needs_mask = index + 1 < budget && runner.seq_pos + 1 < runner.context_limit();
                        runner.forward_token_overlapped(tok, &mask_task, true, &self.decode_scales(), &lora, || {
                            if needs_mask && !cancel.load(Ordering::Acquire) {
                                mask = fsm.as_ref().filter(|f| !f.is_terminal()).map(build_mask);
                            }
                        }).map_err(|e| e.to_string())?;
                        living.stream.append_segment(ContextLayer::L5Sensory, &[tok]);
                        vec![tok]
                    }
                };
                let mut hit_repeat = false;
                for tok in emitted_toks {
                    history.push(tok);
                    index += 1;
                    let piece = decoder.push_token(&tokenizer, tok);
                    if !piece.is_empty() { on_piece(&piece); }
                    if repeat_breaker.push(tok) {
                        hit_repeat = true;
                    }
                }
                if hit_repeat {
                    tracing::warn!(
                        emitted = index,
                        task = %logical_task,
                        "native decode stopped by repeat loop circuit-breaker"
                    );
                    break;
                }
                if fsm.as_ref().is_some_and(JsonSchemaFsm::is_terminal) { break; }
                if self.brain.lock().gpu_runner.as_ref().is_some_and(|r| r.seq_pos >= r.context_limit()) { break; }
            }
        }
        let mut logit_telemetry_acc = LogitTelemetryAccumulator::default();
        if let Some(observation) = prompt_observation {
            observation.observe(&mut logit_telemetry_acc).map_err(|e| e.to_string())?;
        }
        let mut living = self.brain.lock();
        if let Some(runner) = living.gpu_runner.as_mut() {
            runner.observe_last_logits_telemetry(&mut logit_telemetry_acc).map_err(|e| e.to_string())?;
        }
        *self.last_logit_telemetry.write() = logit_telemetry_acc.finish();
        if let Some(delivery) = self.delivery.lock().as_ref() {
            self.anchors.lock().live_uniform = delivery.uniform;
        }
        Ok(())
    }

    fn adapter_call(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String, String> {
        let task_name = self.resolve_task_name(req, if req.adapter == "speech" { "speech" } else { "act" });
        if req.schema.is_some() {
            return self.execute_aux_branch(req, task_name, true, cancel);
        }
        let mut clean_req = req.clone();
        clean_req.control_vectors.clear();
        self.execute_aux_branch_free(&clean_req, task_name, true, cancel)
    }

    fn base_call(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String, String> {
        let task_name = self.resolve_task_name(req, "act");
        self.execute_aux_branch(req, task_name, true, cancel)
    }

    /// Route B real-time subtitle translation: hard-routed to non-preemptible (`preemptible = false`)
    /// `subtitle` micro-branch so foreground Speech never kills or starves subtitle delivery.
    fn subtitle_call(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String, String> {
        self.execute_aux_branch(req, "subtitle".to_string(), false, cancel)
    }
}

impl TextLlm for WifeBrainKernel {
    fn stream_generate(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<()> {
        self.stream_turn(req, cancel, on_piece)
            .map_err(|e| anyhow::anyhow!(e))
    }

    fn generate_text(&self, req: &TurnRequest, cancel: &AtomicBool) -> anyhow::Result<String> {
        self.base_call(req, cancel)
            .map_err(|e| anyhow::anyhow!(e))
    }
}

impl TextCondenser for WifeBrainKernel {
    fn condense(
        &self,
        existing_gist: &str,
        new_lines: &[String],
        char_budget: usize,
        cancel: &AtomicBool,
    ) -> anyhow::Result<String> {
        let joined = new_lines.join("\n");
        let lang = *self.current_lang.read();
        let her = wife_i18n::global().for_lang(lang);
        let budget = char_budget.min(u32::MAX as usize) as u32;
        let sys = her.fmt_condense_system(budget).into_string();
        let usr = if existing_gist.trim().is_empty() {
            joined
        } else {
            her.fmt_condense_input_with_prev(&joined, existing_gist)
                .into_string()
        };
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("system".into(), sys), ("user".into(), usr)],
            schema: None,
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams::greedy(),
            adapter: String::new(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = self.base_call(&req, cancel).map_err(|e| anyhow::anyhow!(e))?;
        Ok(raw.trim().to_string())
    }

    fn analyze_json_with_schema(
        &self,
        prompt: &str,
        schema: serde_json::Value,
        cancel: &AtomicBool,
    ) -> anyhow::Result<String> {
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("user".into(), prompt.to_string())],
            schema: Some(schema),
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams::greedy(),
            adapter: String::new(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = self.base_call(&req, cancel).map_err(|e| anyhow::anyhow!(e))?;
        Ok(raw.trim().to_string())
    }
}

impl ImageSemantic for WifeBrainKernel {
    fn describe_rgb(&self, frame: &Arc<RgbFrame>, prompt: &str) -> anyhow::Result<String> {
        self.describe_image_rgb(frame.width, frame.height, &frame.rgb, prompt)
            .map_err(|e| anyhow::anyhow!(e))
    }

    fn describe_rgb_with_schema(
        &self,
        frame: &Arc<RgbFrame>,
        prompt: &str,
        schema: serde_json::Value,
    ) -> anyhow::Result<String> {
        self.describe_observation(frame.width, frame.height, &frame.rgb, prompt, schema)
            .map_err(|e| anyhow::anyhow!(e))
    }
}

#[cfg(test)]
mod repeat_breaker_tests {
    use super::*;

    #[test]
    fn fourgram_triggers_at_16_within_512_window_and_expires_old_entries() {
        let mut breaker = RepeatLoopBreaker::default();
        // 15 separated occurrences of [1, 2, 3, 4] inside window must not trigger.
        for i in 0..15u32 {
            for tok in [1, 2, 3, 4, 100 + i] {
                assert!(!breaker.push(tok), "unexpected trigger at occurrence {i}");
            }
        }
        // Push 512 unique tokens to evict all earlier occurrences from the 512-token window.
        for tok in 1000..1512u32 {
            assert!(!breaker.push(tok));
        }
        // Another 15 occurrences still must not trigger because earlier ones expired.
        for i in 0..15u32 {
            for tok in [1, 2, 3, 4, 2000 + i] {
                assert!(!breaker.push(tok), "expired window falsely triggered at {i}");
            }
        }
        // The 16th occurrence within the active 512-token window MUST trigger on its 4th token.
        assert!(!breaker.push(1));
        assert!(!breaker.push(2));
        assert!(!breaker.push(3));
        assert!(breaker.push(4));
    }

    #[test]
    fn periodic_cycle_breaker_triggers_on_period_2_and_period_5() {
        // Period-2 cycle via push() stops cleanly well before runaway.
        let mut p2 = RepeatLoopBreaker::default();
        let mut stopped_at = None;
        for step in 0..128u32 {
            let tok = if step % 2 == 0 { 10 } else { 20 };
            if p2.push(tok) {
                stopped_at = Some(step);
                break;
            }
        }
        assert!(stopped_at.is_some(), "period-2 loop must trip breaker");

        // Direct exact-cycle check for period-2: false at 31 cycles, true at 32 cycles.
        let mut p2_exact = RepeatLoopBreaker::default();
        for _ in 0..31 {
            p2_exact.recent.push_back(10);
            p2_exact.recent.push_back(20);
        }
        assert!(!p2_exact.has_exact_cycle());
        p2_exact.recent.push_back(10);
        assert!(!p2_exact.has_exact_cycle());
        p2_exact.recent.push_back(20);
        assert!(p2_exact.has_exact_cycle());

        // Period-5 cycle via push() stops cleanly.
        let mut p5 = RepeatLoopBreaker::default();
        let pattern = [7u32, 8, 9, 11, 13];
        let mut p5_stopped = None;
        for step in 0..256usize {
            if p5.push(pattern[step % pattern.len()]) {
                p5_stopped = Some(step);
                break;
            }
        }
        assert!(p5_stopped.is_some(), "period-5 loop must trip breaker");

        // Direct exact-cycle check for period-5: false at 31 cycles, true at 32 cycles.
        let mut p5_exact = RepeatLoopBreaker::default();
        for _ in 0..31 {
            for &tok in &pattern {
                p5_exact.recent.push_back(tok);
            }
        }
        assert!(!p5_exact.has_exact_cycle());
        for &tok in &pattern[..4] {
            p5_exact.recent.push_back(tok);
            assert!(!p5_exact.has_exact_cycle());
        }
        p5_exact.recent.push_back(pattern[4]);
        assert!(p5_exact.has_exact_cycle());
    }

    #[test]
    fn zero_false_positives_on_normal_non_repeating_sequence() {
        let mut breaker = RepeatLoopBreaker::default();
        // 2,000 varied tokens with occasional short repeats (< 16 occurrences).
        for step in 0..2000u32 {
            let tok = if step % 97 == 0 {
                42
            } else {
                10_000 + step
            };
            assert!(
                !breaker.push(tok),
                "normal sequence must never false-positive at step {step}"
            );
        }
    }
}
