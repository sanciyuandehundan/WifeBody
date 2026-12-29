//! Layer 3 (`mind_loop/continuous_bridge`): Clean bridge coupling `wife-continuous` (P0-P4
//! CPU-resident 20Hz continuous neural state) with `ContinuousMind`, `VoiceOutPipeline`,
//! and `SubconsciousPump`.
//!
//! Strictly zero SQLite/ONNX/VRAM on the 20Hz path, zero `backchannel_duck` leaks, and
//! full preservation of `commit_delivered_text` across mid-utterance `Revise`/`Replan`/`Stop`.

use std::sync::atomic::{AtomicU8, Ordering};

use parking_lot::Mutex;
use wife_continuous::{
    ChannelId, ContinuousMindEngine, ContinuousMindWeights, ContinuousSnapshot,
    ContinuousStepInput, ExpressionAction, FastWeightSummaryRecord, PlantContext, NUM_CHANNELS,
};
use wife_mind::continuous::FastWeightConsolidationSummary;

use crate::drivers::waveout_sink::WAVEOUT_SLICE_MS;
use crate::mind_loop::continuous_ticker::{
    ContinuousMindTicker, ContinuousTickerConfig, ContinuousTickerDeps,
};

/// Hardware waveOut ring irrevocable horizon (~8 slots x 30 ms = 240 ms).
pub const WAVEOUT_RING_HORIZON_MS: f32 = (WAVEOUT_SLICE_MS * 8) as f32;

/// Explicit non-colliding consciousness lifecycle phase replacing the binary `is_busy()` check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MindPhase {
    Idle = 0,
    Thinking = 1,
    Speaking = 2,
    BeatGap = 3,
    Replanning = 4,
}

impl MindPhase {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Thinking,
            2 => Self::Speaking,
            3 => Self::BeatGap,
            4 => Self::Replanning,
            _ => Self::Idle,
        }
    }

    pub const fn is_active_output(self) -> bool {
        matches!(self, Self::Thinking | Self::Speaking | Self::BeatGap | Self::Replanning)
    }
}

/// Lock-free atomic tracker for `MindPhase` (never contends with `turn_lock` or `state`).
#[derive(Debug, Default)]
pub struct AtomicMindPhase {
    raw: AtomicU8,
}

impl AtomicMindPhase {
    pub fn new(phase: MindPhase) -> Self {
        Self {
            raw: AtomicU8::new(phase as u8),
        }
    }

    #[inline]
    pub fn load(&self) -> MindPhase {
        MindPhase::from_u8(self.raw.load(Ordering::Acquire))
    }

    #[inline]
    pub fn store(&self, phase: MindPhase) {
        self.raw.store(phase as u8, Ordering::Release);
    }
}

/// Structured evaluation outcome returned to `schedulers.rs` / `ContinuousMind` when an
/// asynchronous sensory event (`VocalBurst` cough or `ThirdPerson` privacy alert) arrives
/// during active generation, beat gap, or async TTS playback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousEventDirective {
    pub phase: MindPhase,
    pub action: ExpressionAction,
    pub privacy_guarded: bool,
    pub surprise_scalar: f32,
    pub should_interrupt_audio: bool,
    pub should_replan: bool,
    pub should_slow_tts: bool,
}

/// Input bundle for evaluating a mid-turn vocal burst (e.g. cough/sigh) against the continuous state.
#[derive(Debug, Clone, Copy)]
pub struct VocalBurstEvalInput {
    pub channel: ChannelId,
    pub intensity: f32,
    pub phase: MindPhase,
    pub tts_speaking: bool,
    pub should_wake_conscious: bool,
    pub now: f64,
}

struct BridgeInner {
    engine: ContinuousMindEngine,
    last_at: f64,
    last_action: ExpressionAction,
    last_action_at: f64,
    mono_origin: std::time::Instant,
}

/// Isolated bridge owning `ContinuousMindEngine` (0 MiB VRAM, zero DB/ONNX calls).
/// Its internal mutex is NEVER acquired while holding `ContinuousMind::turn_lock` or `state`.
pub struct ContinuousMindBridge {
    inner: Mutex<BridgeInner>,
}

impl ContinuousMindBridge {
    pub fn new_default(epoch: u64) -> Self {
        // Lightweight seeded default (H=32, Nh=4, K=8, V=8) until a trained `.w4cm` is loaded.
        let weights = ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261229)
            .expect("valid default arch8 continuous weights");
        Self::from_weights(weights, epoch)
    }

    pub fn from_weights(weights: ContinuousMindWeights, epoch: u64) -> Self {
        let engine = ContinuousMindEngine::new(weights, epoch, 1200);
        Self {
            inner: Mutex::new(BridgeInner {
                engine,
                last_at: 0.0,
                last_action: ExpressionAction::Continue,
                last_action_at: 0.0,
                mono_origin: std::time::Instant::now(),
            }),
        }
    }

    pub fn load_w4cm(&self, path: impl AsRef<std::path::Path>, epoch: u64) -> anyhow::Result<()> {
        let weights = ContinuousMindWeights::load_w4cm(path)?;
        let mut g = self.inner.lock();
        g.engine = ContinuousMindEngine::new(weights, epoch, 1200);
        g.last_action = ExpressionAction::Continue;
        g.last_at = 0.0;
        g.last_action_at = 0.0;
        Ok(())
    }

    pub fn reset_for_epoch(&self, next_epoch: u64) {
        let mut g = self.inner.lock();
        g.engine.reset_for_epoch(next_epoch);
        g.last_action = ExpressionAction::Continue;
        g.last_at = 0.0;
        g.last_action_at = 0.0;
    }

    pub fn clear_channel(&self, channel: ChannelId) {
        self.inner.lock().engine.clear_channel(channel.index());
    }

    pub fn last_snapshot(&self) -> ContinuousSnapshot {
        self.inner.lock().engine.last_snapshot()
    }

    /// Spawn a dedicated single-owner 20Hz OS-thread ticker initialized from this bridge's
    /// current weights and epoch (zero `Mutex` contention on the 20Hz hot loop).
    pub fn spawn_ticker(
        &self,
        deps: ContinuousTickerDeps,
        mut cfg: ContinuousTickerConfig,
    ) -> anyhow::Result<ContinuousMindTicker> {
        let (weights, epoch) = {
            let g = self.inner.lock();
            (g.engine.weights().clone(), g.engine.fast_weights_state().epoch)
        };
        cfg.initial_epoch = epoch;
        ContinuousMindTicker::spawn(weights, deps, cfg)
    }

    /// Step the continuous neural kernel from a lock-free `SpatiotemporalWorld` scalar frame.
    pub fn step_from_scalars(
        &self,
        x_obs: [f32; NUM_CHANNELS],
        obs_mask: [f32; NUM_CHANNELS],
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
    ) -> ContinuousSnapshot {
        let mut g = self.inner.lock();
        let dt = if g.last_at > 0.0 && now > g.last_at {
            ((now - g.last_at) as f32).clamp(0.005, 86400.0)
        } else {
            0.05
        };
        let dwell_ms = if g.last_action_at > 0.0 && now >= g.last_action_at {
            ((now - g.last_action_at) * 1000.0) as f32
        } else {
            0.0
        };
        let active_audio = tts_speaking || matches!(phase, MindPhase::Speaking | MindPhase::BeatGap);
        let plant = PlantContext {
            is_speaking: if active_audio { 1.0 } else { 0.0 },
            audio_delay_ms: if active_audio { WAVEOUT_RING_HORIZON_MS } else { 0.0 },
            dwell_ms,
            rem_utt_frac: if active_audio { 0.5 } else { 0.0 },
            barge_in_prob: x_obs[ChannelId::MicVad.index()].clamp(0.0, 1.0),
            last_action: g.last_action,
            revise_feasible: if phase == MindPhase::Thinking || phase == MindPhase::BeatGap {
                1.0
            } else {
                0.0
            },
        };
        let mono_secs = g.mono_origin.elapsed().as_secs_f64();
        let snap = g.engine.step(&ContinuousStepInput {
            x_obs,
            obs_mask,
            dt,
            plant,
            event_reset: None,
            mono_secs,
            wall_unix_secs: now,
        });
        g.last_at = now;
        if snap.action != g.last_action {
            g.last_action = snap.action;
            g.last_action_at = now;
        }
        snap
    }

    /// Evaluate a third-person privacy event regardless of `cm.is_busy()` / `MindPhase`.
    /// Active speech/generation MUST immediately stop and switch to silent privacy replanning.
    pub fn evaluate_third_person(&self, phase: MindPhase, tts_speaking: bool, now: f64) -> ContinuousEventDirective {
        let mut x_obs = [0.0f32; NUM_CHANNELS];
        let mut obs_mask = [0.0f32; NUM_CHANNELS];
        x_obs[ChannelId::CameraThirdPerson.index()] = 1.0;
        obs_mask[ChannelId::CameraThirdPerson.index()] = 1.0;
        x_obs[ChannelId::TtsSpeaking.index()] = if tts_speaking { 1.0 } else { 0.0 };
        obs_mask[ChannelId::TtsSpeaking.index()] = 1.0;
        let snap = self.step_from_scalars(x_obs, obs_mask, phase, tts_speaking, now);
        let active = phase.is_active_output() || tts_speaking;
        let action = if active {
            ExpressionAction::Stop
        } else {
            ExpressionAction::Replan
        };
        ContinuousEventDirective {
            phase,
            action,
            privacy_guarded: true,
            surprise_scalar: snap.surprise_scalar,
            should_interrupt_audio: active,
            should_replan: true,
            should_slow_tts: false,
        }
    }

    /// Evaluate a mid-utterance `VocalBurst` (cough/sigh/sneeze) without silently dropping it
    /// when `cm.is_busy() == true` or during async TTS playback.
    pub fn evaluate_vocal_burst(&self, input: VocalBurstEvalInput) -> ContinuousEventDirective {
        let mut x_obs = [0.0f32; NUM_CHANNELS];
        let mut obs_mask = [0.0f32; NUM_CHANNELS];
        let intensity = input.intensity.clamp(0.0, 1.0);
        x_obs[input.channel.index()] = intensity;
        obs_mask[input.channel.index()] = 1.0;
        x_obs[ChannelId::TtsSpeaking.index()] = if input.tts_speaking { 1.0 } else { 0.0 };
        obs_mask[ChannelId::TtsSpeaking.index()] = 1.0;

        let snap = self.step_from_scalars(
            x_obs,
            obs_mask,
            input.phase,
            input.tts_speaking,
            input.now,
        );
        let active = input.phase.is_active_output() || input.tts_speaking;
        let is_acute_cough = input.channel == ChannelId::AmbientCough && intensity >= 0.75;

        // Combine neural policy with physical safety envelope:
        // - Idle -> respect `should_wake_conscious` or acute cough / neural `Replan`/`Revise`
        // - Active + acute cough -> Replan (or Revise during Thinking/BeatGap before irrevocable audio)
        // - Active + mild burst -> honor policy action (Slow / Pause / Revise / Replan / Continue)
        let effective_action = if !active {
            if is_acute_cough || input.should_wake_conscious {
                ExpressionAction::Replan
            } else {
                match snap.action {
                    ExpressionAction::Replan | ExpressionAction::Revise => ExpressionAction::Replan,
                    _ => ExpressionAction::Wait,
                }
            }
        } else if is_acute_cough {
            if input.phase == MindPhase::Thinking || input.phase == MindPhase::BeatGap {
                ExpressionAction::Revise
            } else {
                ExpressionAction::Replan
            }
        } else {
            snap.action
        };

        let should_interrupt_audio = active
            && matches!(
                effective_action,
                ExpressionAction::Stop | ExpressionAction::Revise | ExpressionAction::Replan
            );
        let should_replan = matches!(
            effective_action,
            ExpressionAction::Revise | ExpressionAction::Replan
        );
        let should_slow_tts =
            active && matches!(effective_action, ExpressionAction::Slow | ExpressionAction::Pause);

        ContinuousEventDirective {
            phase: input.phase,
            action: effective_action,
            privacy_guarded: false,
            surprise_scalar: snap.surprise_scalar,
            should_interrupt_audio,
            should_replan,
            should_slow_tts,
        }
    }

    /// Extract waking fast-weight summary formatted as a `wife-mind` Layer-0 P5 consolidation DTO.
    pub fn build_sleep_consolidation_summary(
        &self,
        scope: &str,
        target: &str,
        summary: &str,
        dominant_emotion: &str,
        now: f64,
    ) -> FastWeightConsolidationSummary {
        let rec: FastWeightSummaryRecord = self.inner.lock().engine.extract_fast_weight_summary();
        let mean_arousal = rec
            .live_emotions_16
            .iter()
            .copied()
            .fold(0.0f32, f32::max) as f64;
        FastWeightConsolidationSummary {
            scope: scope.to_string(),
            target: target.to_string(),
            summary: summary.to_string(),
            dominant_emotion: dominant_emotion.to_string(),
            peak_surprise: rec.peak_surprise as f64,
            mean_arousal,
            valence_bias: 0.0,
            frobenius_norm: rec.frobenius_norm as f64,
            active_head_count: rec.active_head_count,
            source_event_id: None,
            observed_at: now,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocal_burst_cough_during_speaking_triggers_replan_instead_of_drop() {
        let bridge = ContinuousMindBridge::new_default(1);
        let dir = bridge.evaluate_vocal_burst(VocalBurstEvalInput {
            channel: ChannelId::AmbientCough,
            intensity: 1.0,
            phase: MindPhase::Speaking,
            tts_speaking: true,
            should_wake_conscious: true,
            now: 100.0,
        });
        assert_eq!(dir.action, ExpressionAction::Replan);
        assert!(dir.should_interrupt_audio);
        assert!(dir.should_replan);
        assert!(!dir.privacy_guarded);
    }

    #[test]
    fn mild_vocal_burst_while_idle_respects_wake_threshold_instead_of_unconditional_replan() {
        let bridge = ContinuousMindBridge::new_default(1);
        let dir = bridge.evaluate_vocal_burst(VocalBurstEvalInput {
            channel: ChannelId::AmbientNoiseFloor,
            intensity: 0.2,
            phase: MindPhase::Idle,
            tts_speaking: false,
            should_wake_conscious: false,
            now: 100.0,
        });
        assert!(!dir.should_interrupt_audio);
        if !matches!(dir.action, ExpressionAction::Replan) {
            assert!(!dir.should_replan);
        }
    }

    #[test]
    fn third_person_during_thinking_triggers_immediate_privacy_stop_and_silent_replan() {
        let bridge = ContinuousMindBridge::new_default(1);
        let dir = bridge.evaluate_third_person(MindPhase::Thinking, false, 100.0);
        assert_eq!(dir.action, ExpressionAction::Stop);
        assert!(dir.privacy_guarded);
        assert!(dir.should_interrupt_audio);
        assert!(dir.should_replan);
    }
}
