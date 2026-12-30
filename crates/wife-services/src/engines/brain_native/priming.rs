//! Prime system or confirmed history without staging the pending utterance.
//! The foreground must revalidate the entire execution identity.

use super::{resolve_mask_key, ContextLayer, EmotionStateLink, LivingBrain, Ordering, Part,
    PrefixCacheKey, PrefixKeyInput, WifeBrainKernel, ASSISTANT_START};
use wife_infer::qwen4_runner::PrimedPrefix;
use wife_mind::brain::{SpeechPrefix, SpeechPrefixCache};

pub(super) struct PreparedSystem {
    tokens: Vec<u32>,
    key: PrefixCacheKey,
    epoch: u64,
    owner: usize,
    pub(super) gpu: PrimedPrefix,
}

impl PreparedSystem {
    pub(super) fn matches(
        &self, tokens: &[u32], key: &PrefixCacheKey, epoch: Option<u64>, owner: usize,
    ) -> bool {
        self.owner == owner && epoch == Some(self.epoch) && self.key == *key && self.tokens == tokens
    }
}

impl WifeBrainKernel {
    /// Rebuild only the incomplete history tile during the next utterance.
    /// Preserve pending ASR tokens separately from the confirmed stream.
    fn stage_history(
        &self, living: &mut LivingBrain, raw: &str, system: &[u32], epoch: u64,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let Some(end) = living.asr_prefill_base_len() else { return Ok(()) };
        let mut delivery = self.delivery.lock();
        let Some(base) = delivery.as_ref() else { return Ok(()) };
        let mut anchors = self.anchors.lock();
        if end < base.prompt_len || anchors.epoch != Some(epoch)
            || anchors.system.as_ref().map(|s| s.position()) != Some(system.len())
            || anchors.prompt.as_ref().map(|s| s.position()) != Some(base.prompt_len)
            || !living.stream.layers.iter().flatten().take(system.len()).eq(system)
        {
            return Ok(());
        }

        let mut generated: Vec<_> = living.stream.layers.iter().flatten()
            .skip(base.prompt_len).take(end - base.prompt_len).copied().collect();
        let Some(tokenizer) = living.tokenizer.as_ref().cloned() else {
            return Ok(());
        };
        let special = &tokenizer.special;
        if generated.last().is_some_and(|&id| id == special.im_end || id == special.ple_eos) {
            generated.pop();
        }
        if raw.is_empty() || tokenizer.published_prefix(&generated) != raw { return Ok(()); }
        let wire = tokenizer.encode(&Part::Message("assistant", raw.trim()).render());
        let header = tokenizer.encode(ASSISTANT_START);
        let Some(assistant) = wire.strip_prefix(header.as_slice()) else { return Ok(()) };
        let partial: Vec<_> = living.stream.layers.iter().flatten().skip(end).copied().collect();
        if cancelled() { return Ok(()); }
        if let Err(err) = anchors.commit_history(living, base, assistant, cancelled) {
            self.last_prefix_key.lock().take();
            anchors.live_uniform = false;
            return Err(err.to_string());
        }
        living.finalize_asr_prefill();
        living.stream.truncate_to(base.prompt_len);
        living.stream.append_segment(ContextLayer::L5Sensory, assistant);
        living.speculative_prefill_asr(&partial);
        anchors.live_uniform = true;
        delivery.take();
        Ok(())
    }

    fn pending_history(&self, living: &LivingBrain) -> bool {
        living.asr_prefill_base_len().is_some_and(|committed| committed != 0)
            && self.delivery.try_lock().is_some_and(|d| d.is_some())
            && self.anchors.try_lock().is_some_and(|a| a.system.is_some() && a.prompt.is_some())
    }

    fn cold_start(&self, living: &LivingBrain) -> bool {
        living.asr_prefill_base_len().unwrap_or_else(|| living.stream.exact_token_count()) == 0
            && living.gpu_runner.as_ref().is_some_and(|runner| runner.can_prime())
            && self.anchors.try_lock().is_some_and(|a| a.prepared.is_none())
            && self.delivery.try_lock().is_some_and(|d| d.is_none())
    }
}

impl SpeechPrefixCache for WifeBrainKernel {
    fn needs_prefix(&self) -> bool {
        self.brain.try_lock().is_some_and(|living| {
            self.cold_start(&living) || self.pending_history(&living)
        })
    }

    fn prepare(&self, prefix: SpeechPrefix) -> Result<(), String> {
        let guard = self.begin_background_preemptible()?;
        let owner = self.owner.load(Ordering::Acquire);
        let cancelled = || guard.flag.load(Ordering::Acquire) || self.owner.load(Ordering::Acquire) != owner;
        let Some(_lease) = self.speech.try_lock() else { return Ok(()) };
        let Some(mut living) = self.brain.try_lock() else { return Ok(()) };
        if cancelled() { return Ok(()); }
        let cold = self.cold_start(&living);
        if !cold && !self.pending_history(&living) { return Ok(()); }
        let mut prompt = self.prompt_cache.lock().encode(&living, &[("system".into(), prefix.system)]);
        if prompt.system == 0 { return Ok(()); }
        prompt.ids.truncate(prompt.system);
        let mask = resolve_mask_key(&living.union_plan, &prefix.task,
            self.current_language().code(), self.his_language().code());
        let lora = self.lora_scales_for_task("speech", &prefix.task);
        // Predict the scales locally without altering the live emotion link.
        let controls = EmotionStateLink::new(self.emotions.total_l1_cap);
        self.write_control_vectors(&controls, &prefix.control_vectors);
        let cv = controls.snapshot_capped_scales();
        let key = self.prefix_key(
            &living,
            PrefixKeyInput {
                task: &prefix.task,
                mask: &mask,
                adapter: "speech",
                lora: &lora,
                cv: &cv,
            },
        );
        if !cold {
            if let Some(raw) = prefix.previous_reply {
                if self.last_prefix_key.lock().as_ref() == Some(&key) && !cancelled() {
                    self.stage_history(&mut living, &raw, &prompt.ids, prefix.epoch, &cancelled)?;
                }
            }
            return Ok(());
        }
        let runner = living.gpu_runner.as_mut().ok_or("missing GPU runner")?;
        let pin_tokens = self.resolve_dialogue_l1_pin_tokens(prompt.system, prompt.ids.len());
        let l1_pin = if pin_tokens > 0 {
            wife_infer::L1PrefixPinConfig::new(pin_tokens)
        } else {
            wife_infer::L1PrefixPinConfig::disabled()
        };
        runner.set_l1_prefix_pin(l1_pin);
        let gpu = runner.prime_system(&prompt.ids, &mask, &cv, &lora, &cancelled)
            .map_err(|err| err.to_string())?;
        if let Some(gpu) = gpu.filter(|_| !cancelled()) {
            self.anchors.lock().prepared = Some(PreparedSystem {
                tokens: prompt.ids, key, epoch: prefix.epoch, owner, gpu,
            });
        }
        Ok(())
    }
}
