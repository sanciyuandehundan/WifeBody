//! Opt-in Arch-7 and I2b pass-through controls on `WifeBrainKernel`:
//! SEKA prefix key edit, QSA L1 prefix pinning, GDN DeltaS surprise drift,
//! Memory Inception bank, and non-blocking epoch-guarded `.w4cv v2` steering.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use wife_infer::arch7_seka::{GdnDeltaSConfig, MemoryInceptionBank, SekaBundle, W4CvV2Bundle};
use wife_infer::qwen4_runner::Qwen4GpuRunner;

use super::{Anchors, AuxPromptCache, PromptCache, WifeBrainKernel};

#[derive(Default)]
pub(super) struct PendingCvecV2State {
    pub(super) epoch: u64,
    pub(super) installed: bool,
    pub(super) weights: Option<HashMap<String, f32>>,
}

impl WifeBrainKernel {
    /// Lock-free read of the latest bounded GDN `DeltaS` surprise drift scalar in `[0.0, 1.0]`.
    pub fn last_gdn_surprise_drift(&self) -> f32 {
        let v = f32::from_bits(self.gdn_surprise_drift_bits.load(Ordering::Acquire));
        if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
    }

    pub fn has_cvec_v2_bundle(&self) -> bool {
        self.cvec_v2_installed.load(Ordering::Acquire)
    }

    pub(super) fn invalidate_prefix_caches_for_arch7(&self) {
        *self.anchors.lock() = Anchors::default();
        *self.prompt_cache.lock() = PromptCache::default();
        *self.aux_prompt_cache.lock() = AuxPromptCache::default();
        self.delivery.lock().take();
        *self.last_prefix_key.lock() = None;
    }

    pub(super) fn reset_cvec_v2_epoch_and_clear_pending(&self, installed: bool) {
        let mut st = self.pending_cvec_v2.lock();
        st.epoch = st.epoch.wrapping_add(1);
        st.installed = installed;
        st.weights = None;
        self.cvec_v2_installed.store(installed, Ordering::Release);
    }

    pub(super) fn flush_pending_cvec_v2_weights(&self, runner: &mut Qwen4GpuRunner) {
        if runner.is_branch_in_use() || !runner.has_cvec_v2() {
            return;
        }
        let pending = {
            let mut st = self.pending_cvec_v2.lock();
            if st.installed {
                st.weights.take()
            } else {
                st.weights = None;
                None
            }
        };
        if let Some(weights) = pending {
            if let Err(err) = runner.set_cvec_v2_axis_weights(&weights) {
                tracing::warn!(%err, "deferred .w4cv v2 axis weight upload failed");
            }
        }
    }

    /// Opt-in Arch-7 pass-through: install or clear a `.w4seka` bundle on the live GPU runner.
    pub fn set_seka_bundle(&self, bundle: Option<&SekaBundle>) -> Result<(), String> {
        if let Some(b) = bundle {
            b.validate().map_err(|e| e.to_string())?;
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if bundle.is_none() {
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner.set_seka_bundle(bundle).map_err(|e| e.to_string())?;
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: pin the first `tokens` L1 prefix tokens in QSA sparse selection.
    /// `tokens > 0` sets an explicit dialogue pin override (with PASTA `+0.5`); `tokens == 0`
    /// clears the explicit override back to automatic exact system-prompt L1 boundary detection.
    pub fn set_qsa_pin_prefix_tokens(&self, tokens: usize) -> Result<(), String> {
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if tokens == 0 {
                self.qsa_pin_override.store(0, Ordering::Release);
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        if runner.is_branch_in_use() {
            return Err("cannot change QSA pin prefix tokens inside an active branch".into());
        }
        self.qsa_pin_override.store(tokens, Ordering::Release);
        runner.set_qsa_pin_prefix_tokens(tokens);
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    pub(super) fn resolve_dialogue_l1_pin_tokens(&self, system_end: usize, limit: usize) -> usize {
        let explicit = self.qsa_pin_override.load(Ordering::Acquire);
        if explicit > 0 {
            explicit.min(limit)
        } else {
            system_end.min(limit)
        }
    }

    /// Opt-in Arch-7 pass-through: enable or disable 30L GDN 64K DeltaS/DASC surprise prior.
    pub fn set_gdn_deltas_config(&self, cfg: Option<GdnDeltaSConfig>) -> Result<(), String> {
        if let Some(ref c) = cfg {
            if c.enabled {
                c.validate().map_err(|e| e.to_string())?;
            }
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            let disable = cfg.as_ref().is_none_or(|c| !c.enabled);
            if disable {
                self.gdn_surprise_drift_bits
                    .store(0.0f32.to_bits(), Ordering::Release);
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner
            .set_gdn_deltas_config(cfg)
            .map_err(|e| e.to_string())?;
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: install or clear a `< 2 MiB` `.w4mem` Memory Inception bank.
    pub fn set_memory_inception_bank(
        &self,
        bank: Option<&MemoryInceptionBank>,
    ) -> Result<(), String> {
        if let Some(b) = bank {
            b.validate().map_err(|e| e.to_string())?;
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if bank.is_none() {
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner
            .set_memory_inception_bank(bank)
            .map_err(|e| e.to_string())?;
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: install or clear a unified `.w4cv` v1/v2 bundle.
    pub fn set_cvec_v2_bundle(&self, bundle: Option<&W4CvV2Bundle>) -> Result<(), String> {
        if let Some(b) = bundle {
            let expected = (b.header.num_layers as usize)
                .checked_mul(b.header.num_channels as usize)
                .and_then(|v| v.checked_mul(b.header.hidden_size as usize));
            if b.axis_names.len() != b.header.num_channels as usize
                || expected != Some(b.vectors.len())
                || !b.vectors.iter().all(|v| v.is_finite())
            {
                return Err("invalid .w4cv v2 bundle shape or non-finite vectors".into());
            }
        }
        let mut living = self.brain.lock();
        let Some(runner) = living.gpu_runner.as_mut() else {
            if bundle.is_none() {
                self.reset_cvec_v2_epoch_and_clear_pending(false);
                self.invalidate_prefix_caches_for_arch7();
                return Ok(());
            }
            return Err("native GPU runner is not attached".into());
        };
        runner
            .set_cvec_v2_bundle(bundle)
            .map_err(|e| e.to_string())?;
        let installed = runner.has_cvec_v2();
        self.reset_cvec_v2_epoch_and_clear_pending(installed);
        self.invalidate_prefix_caches_for_arch7();
        Ok(())
    }

    /// Opt-in Arch-7 pass-through: update functional `.w4cv v2` axis weights without blocking
    /// active foreground decode or recapturing CUDA Graphs. Guarded by `PendingCvecV2State::epoch`
    /// so stale updates never overwrite a newly installed bundle or survive language/character switches.
    pub fn set_cvec_v2_axis_weights(&self, weights: &HashMap<String, f32>) -> Result<(), String> {
        for (name, &w) in weights {
            if !w.is_finite() {
                return Err(format!("non-finite .w4cv v2 axis weight for '{name}'"));
            }
        }
        let observed_epoch = {
            let st = self.pending_cvec_v2.lock();
            if !st.installed {
                return Err("no .w4cv v2 bundle installed".into());
            }
            st.epoch
        };
        self.apply_or_buffer_cvec_v2_axis_weights(weights, observed_epoch)
    }

    pub(super) fn apply_or_buffer_cvec_v2_axis_weights(
        &self,
        weights: &HashMap<String, f32>,
        expected_epoch: u64,
    ) -> Result<(), String> {
        if let Some(mut living) = self.brain.try_lock() {
            if let Some(runner) = living.gpu_runner.as_mut() {
                if !runner.is_branch_in_use() {
                    let merged = {
                        let mut st = self.pending_cvec_v2.lock();
                        if !st.installed || st.epoch != expected_epoch {
                            return Ok(());
                        }
                        let mut m = st.weights.take().unwrap_or_default();
                        for (k, &v) in weights {
                            m.insert(k.clone(), v);
                        }
                        m
                    };
                    return runner
                        .set_cvec_v2_axis_weights(&merged)
                        .map_err(|e| e.to_string());
                }
            }
        }
        let mut st = self.pending_cvec_v2.lock();
        if !st.installed || st.epoch != expected_epoch {
            return Ok(());
        }
        let map = st.weights.get_or_insert_with(HashMap::new);
        for (k, &v) in weights {
            map.insert(k.clone(), v);
        }
        Ok(())
    }
}
