//! Voice-Light Stage-1 speculative prefill, speech prefix caching, and interrupted-thought continuation.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar as StdCondvar, Mutex as StdMutex};
use std::time::Duration;

use anyhow::Result;
use wife_i18n::LocaleContext;
use wife_mind::brain::{Turn, TurnRoute};
use wife_mind::capability::TurnInputPresence;
use wife_mind::cognition::input_assembler::{BrainSystemInput, InputAssembler};
use wife_mind::context_epoch::ContextEpochState;
use wife_mind::slots::SenseSlotId;
use wife_mind::snapshot::BeatMode;

use crate::mind_loop::proactive_arbiter::{WakeCandidate, WakeSource};
use crate::senses::mic_voice::DuplexVoiceSpec;
use crate::senses::world_state::{Activation, FrameSource};

use super::turn_prepare::{AssembleTurnInput, AssembledTurnRequest, SpeechBackground, VisualInput};
use super::{unix_now, ContinuousMind, TurnOutcome};

/// Observable counters for Voice-Light speculative prefill reuse & atomic rollback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativePrefillMetrics {
    pub started: u64,
    pub reused: u64,
    pub rolled_back: u64,
    pub expired: u64,
    pub hot_recall_hits: u64,
}

/// Structured continuation context captured when a genuine barge-in interrupts her mid-utterance.
#[derive(Debug, Clone, PartialEq)]
pub struct InterruptedThoughtContext {
    pub turn_id: i64,
    pub spoken_prefix: String,
    pub unspoken_remainder: String,
    pub recorded_at: f64,
    pub remaining_turns: u8,
}

pub(super) struct SpeculativeAssembled {
    pub(super) assembled: AssembledTurnRequest,
    pub(super) epoch_after: ContextEpochState,
}

enum SpeculativePrefillState {
    Pending,
    Ready(Box<SpeculativeAssembled>),
    Cancelled,
}

pub(super) struct SpeculativePrefillHandle {
    utterance_id: Option<u64>,
    owner_epoch: u64,
    character_id: String,
    normalized_text: String,
    base_epoch_mutation_seq: u64,
    beat_mode: BeatMode,
    route: TurnRoute,
    created_at: f64,
    cancel: Arc<AtomicBool>,
    state: Arc<(StdMutex<SpeculativePrefillState>, StdCondvar)>,
}

impl SpeculativePrefillHandle {
    fn mark_cancelled(&self) {
        self.cancel.store(true, Ordering::Release);
        let (lock, cv) = &*self.state;
        if let Ok(mut guard) = lock.lock() {
            *guard = SpeculativePrefillState::Cancelled;
            cv.notify_all();
        }
    }
}

#[derive(Default)]
pub(super) struct SpeculativeMetricsCounters {
    pub(super) started: AtomicU64,
    pub(super) reused: AtomicU64,
    pub(super) rolled_back: AtomicU64,
    pub(super) expired: AtomicU64,
    pub(super) hot_recall_hits: AtomicU64,
}

impl SpeculativeMetricsCounters {
    pub(super) fn snapshot(&self) -> SpeculativePrefillMetrics {
        SpeculativePrefillMetrics {
            started: self.started.load(Ordering::Acquire),
            reused: self.reused.load(Ordering::Acquire),
            rolled_back: self.rolled_back.load(Ordering::Acquire),
            expired: self.expired.load(Ordering::Acquire),
            hot_recall_hits: self.hot_recall_hits.load(Ordering::Acquire),
        }
    }
}

fn normalize_speculative_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) struct SpeculativeConsumeInput<'a> {
    pub(super) owner: &'a Activation,
    pub(super) text: &'a str,
    pub(super) beat_mode: BeatMode,
    pub(super) route: &'a TurnRoute,
    pub(super) now: f64,
}

impl ContinuousMind {
    pub fn speculative_prefill_asr(self: &Arc<Self>, partial: &str) {
        self.speculative_prefill_asr_for(None, partial);
    }

    /// Voice-Light Stage-1 cancellable speculative prefill triggered at 80-100 ms silence:
    /// pre-fetches read-only memory recall + `ExternalAttention` + 5-layer prompt assembly +
    /// engine prompt prefix WITHOUT writing DB, mutating `epoch`, bumping `epoch_mutation_seq`,
    /// or emitting any visible output.
    pub fn speculative_prefill_asr_for(
        self: &Arc<Self>,
        utterance_id: Option<u64>,
        partial: &str,
    ) {
        let normalized = normalize_speculative_text(partial);
        if normalized.is_empty() {
            self.cancel_speculative_prefill(utterance_id);
            return;
        }
        if self.is_busy() {
            return;
        }

        let Some((owner, base_seq, route)) = ({
            let st = self.state.try_lock();
            st.and_then(|g| {
                if g.active_turn_id.is_some() || g.archiving || !g.owner.is_current() {
                    None
                } else {
                    Some((Arc::clone(&g.owner), g.epoch_mutation_seq, g.route.clone()))
                }
            })
        }) else {
            return;
        };

        let brain = self.brain();
        let beat_mode = BeatMode::Double;
        let now = unix_now();
        let handle = {
            let mut slot = self.speculative_prefill.lock();
            if let Some(existing) = slot.as_ref() {
                if !existing.cancel.load(Ordering::Acquire)
                    && existing.owner_epoch == owner.character_activation_epoch
                    && existing.character_id == owner.character_id
                    && existing.normalized_text == normalized
                    && existing.base_epoch_mutation_seq == base_seq
                    && existing.beat_mode == beat_mode
                    && existing.route == route
                {
                    return;
                }
                existing.mark_cancelled();
                self.speculative_metrics
                    .rolled_back
                    .fetch_add(1, Ordering::AcqRel);
            }
            let h = Arc::new(SpeculativePrefillHandle {
                utterance_id,
                owner_epoch: owner.character_activation_epoch,
                character_id: owner.character_id.clone(),
                normalized_text: normalized.clone(),
                base_epoch_mutation_seq: base_seq,
                beat_mode,
                route: route.clone(),
                created_at: now,
                cancel: Arc::new(AtomicBool::new(false)),
                state: Arc::new((
                    StdMutex::new(SpeculativePrefillState::Pending),
                    StdCondvar::new(),
                )),
            });
            *slot = Some(Arc::clone(&h));
            self.speculative_metrics
                .started
                .fetch_add(1, Ordering::AcqRel);
            h
        };
        // Only warm the underlying engine KV speculative prefix after all busy/lock/active-turn
        // early-return checks pass and a tracked rollback handle is installed.
        brain.speculative_prefill_asr(&normalized);

        // Also stage engine KV speech prefix cache if needed (read-only).
        if brain
            .speech_prefix_cache()
            .is_some_and(|cache| cache.needs_prefix())
            && !self.preparing_voice.swap(true, Ordering::AcqRel)
        {
            let cm_prefix = Arc::clone(self);
            let owner_prefix = Arc::clone(&owner);
            let brain_prefix = Arc::clone(&brain);
            self.post_turn.spawn_blocking(move || {
                struct Done<'a>(&'a AtomicBool);
                impl Drop for Done<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _done = Done(&cm_prefix.preparing_voice);
                if !owner_prefix.is_current()
                    || !Arc::ptr_eq(&cm_prefix.brain(), &brain_prefix)
                    || cm_prefix.is_busy()
                {
                    return;
                }
                let Some(cache) = brain_prefix.speech_prefix_cache() else {
                    return;
                };
                let Some(request) = cm_prefix.voice_prefix() else {
                    return;
                };
                if !owner_prefix.is_current() {
                    return;
                }
                if let Err(err) = cache.prepare(request) {
                    tracing::debug!(%err, "initial speech context not staged");
                }
            });
        }

        let cm = Arc::clone(self);
        let owner_bg = Arc::clone(&owner);
        self.post_turn.spawn_blocking(move || {
            let abort_handle = || {
                handle.mark_cancelled();
            };
            if handle.cancel.load(Ordering::Acquire) || !owner_bg.is_current() || cm.is_busy() {
                abort_handle();
                return;
            }
            let Ok(mut snap) = cm.take_turn_snapshot(&owner_bg) else {
                abort_handle();
                return;
            };
            if snap.base_epoch_mutation_seq != handle.base_epoch_mutation_seq
                || handle.cancel.load(Ordering::Acquire)
            {
                abort_handle();
                return;
            }
            let mut turn = Turn::new("user", &handle.normalized_text);
            turn.input_is_text = false;
            turn.voice = true;
            turn.set_route(&handle.route);
            let visual = VisualInput {
                photos: Vec::new(),
                camera: false,
                screen: false,
                requested: false,
                seen: Vec::new(),
            };
            let assembled = cm.assemble_turn_request(
                &mut snap,
                AssembleTurnInput {
                    turn: &turn,
                    beat_mode: handle.beat_mode,
                    trigger_note: None,
                    visual: &visual,
                    images: Vec::new(),
                    read_only_speculative: true,
                },
            );
            if handle.cancel.load(Ordering::Acquire)
                || !owner_bg.is_current()
                || cm.epoch_mutation_seq() != handle.base_epoch_mutation_seq
            {
                abort_handle();
                return;
            }
            let (lock, cv) = &*handle.state;
            if let Ok(mut guard) = lock.lock() {
                if !handle.cancel.load(Ordering::Acquire) {
                    *guard = SpeculativePrefillState::Ready(Box::new(SpeculativeAssembled {
                        assembled,
                        epoch_after: snap.epoch,
                    }));
                } else {
                    *guard = SpeculativePrefillState::Cancelled;
                }
                cv.notify_all();
            }
        });
    }

    /// Atomically cancel and discard any pending/ready speculative prefill handle without
    /// mutating DB, epoch state, or `epoch_mutation_seq`, and clear the engine's speculative KV prefix.
    pub fn cancel_speculative_prefill(&self, utterance_id: Option<u64>) -> bool {
        let taken = {
            let mut slot = self.speculative_prefill.lock();
            match slot.as_ref() {
                Some(h) if utterance_id.is_none() || h.utterance_id == utterance_id => slot.take(),
                _ => None,
            }
        };
        if let Some(handle) = taken {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .rolled_back
                .fetch_add(1, Ordering::AcqRel);
            true
        } else {
            if utterance_id.is_none() {
                self.brain().speculative_prefill_asr("");
            }
            false
        }
    }

    pub(super) fn try_consume_speculative_prefill(
        &self,
        input: SpeculativeConsumeInput<'_>,
        base_epoch_mutation_seq: u64,
    ) -> Option<SpeculativeAssembled> {
        let handle = self.speculative_prefill.lock().take()?;
        let normalized = normalize_speculative_text(input.text);
        let ttl_secs = DuplexVoiceSpec::global().speculative_ttl_ms as f64 * 0.001;
        if input.now - handle.created_at > ttl_secs {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .expired
                .fetch_add(1, Ordering::AcqRel);
            return None;
        }
        let matches = !handle.cancel.load(Ordering::Acquire)
            && handle.owner_epoch == input.owner.character_activation_epoch
            && handle.character_id == input.owner.character_id
            && handle.normalized_text == normalized
            && handle.beat_mode == input.beat_mode
            && handle.route == *input.route
            && handle.base_epoch_mutation_seq == base_epoch_mutation_seq;
        if !matches {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .rolled_back
                .fetch_add(1, Ordering::AcqRel);
            return None;
        }

        let (lock, cv) = &*handle.state;
        let Ok(mut guard) = lock.lock() else {
            handle.mark_cancelled();
            self.brain().speculative_prefill_asr("");
            self.speculative_metrics
                .rolled_back
                .fetch_add(1, Ordering::AcqRel);
            return None;
        };
        if matches!(*guard, SpeculativePrefillState::Pending) {
            let wait_res = cv.wait_timeout_while(
                guard,
                Duration::from_millis(120),
                |st| {
                    matches!(*st, SpeculativePrefillState::Pending)
                        && !handle.cancel.load(Ordering::Acquire)
                },
            );
            guard = match wait_res {
                Ok((g, _)) => g,
                Err(e) => e.into_inner().0,
            };
        }
        let state = std::mem::replace(&mut *guard, SpeculativePrefillState::Cancelled);
        drop(guard);
        match state {
            SpeculativePrefillState::Ready(payload)
                if !handle.cancel.load(Ordering::Acquire)
                    && self.epoch_mutation_seq() == base_epoch_mutation_seq =>
            {
                self.speculative_metrics
                    .reused
                    .fetch_add(1, Ordering::AcqRel);
                Some(*payload)
            }
            _ => {
                handle.mark_cancelled();
                self.brain().speculative_prefill_asr("");
                self.speculative_metrics
                    .rolled_back
                    .fetch_add(1, Ordering::AcqRel);
                None
            }
        }
    }

    pub(super) fn record_interrupted_thought(
        &self,
        owner: &Arc<Activation>,
        turn_id: i64,
        spoken: String,
        unspoken: String,
        now: f64,
    ) {
        let trimmed = unspoken.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.world.record_interrupted_unsaid(trimmed.clone(), now);
        let mut st = self.state.lock();
        if Arc::ptr_eq(&st.owner, owner) {
            st.interrupted_thought = Some(InterruptedThoughtContext {
                turn_id,
                spoken_prefix: spoken.trim().to_string(),
                unspoken_remainder: trimmed,
                recorded_at: now,
                remaining_turns: DuplexVoiceSpec::global().interrupted_thought_ttl_turns,
            });
        }
    }

    /// Continue an interrupted utterance cleanly via `BeatMode::Continue` routed through `ProactiveArbiter`.
    pub fn continue_interrupted_thought(
        &self,
        route: Option<TurnRoute>,
    ) -> Result<Option<TurnOutcome>> {
        let pending = self.state.lock().interrupted_thought.clone();
        let Some(ctx) = pending else {
            return Ok(None);
        };
        let now = unix_now();
        self.world
            .record_interrupted_unsaid(ctx.unspoken_remainder.clone(), now);
        let mut candidate = WakeCandidate::new(WakeSource::GoingOn, String::new(), 0.90);
        candidate.beat_mode = BeatMode::Continue;
        candidate.reason = "continue_interrupted".into();
        candidate.route = route;
        candidate.priority = 90;
        let local_hour = self.local_hour_at(now);
        let Some(outcome) =
            self.proactive_arbiter
                .dispatch_with_outcome(self, candidate, local_hour, now)?
        else {
            return Ok(None);
        };
        if !outcome.interrupted {
            self.state.lock().interrupted_thought = None;
            self.world.clear_sense_slot(SenseSlotId::InterruptedUnsaid);
        }
        Ok(Some(outcome))
    }

    fn voice_prefix(&self) -> Option<wife_mind::brain::SpeechPrefix> {
        let (mind, epoch, bridge, previous_reply) = {
            let st = self.state.try_lock()?;
            if st.active_turn_id.is_some() || st.archiving {
                return None;
            }
            let prior = st
                .epoch
                .turns
                .last()
                .map(|turn| turn.assistant_raw_json.clone());
            (
                Arc::clone(&st.mind),
                self.epoch_counter.load(Ordering::Acquire),
                st.epoch.episodic_bridge.clone(),
                prior,
            )
        };
        let now = unix_now();
        let locale = LocaleContext::new(self.his_lang());
        let her = locale.her();
        let policy = &self.policy.snapshot().preferences;
        let inputs = TurnInputPresence {
            photo_now: false,
            screen_now: self.world.live_frame(FrameSource::Screen, now).is_some(),
        };
        let persistent_caps = self.derive_capability_set(
            &mind,
            policy,
            TurnInputPresence::default(),
            now,
            true,
        );
        let caps = persistent_caps.with_turn_inputs(inputs);
        let mut slots = self.world.snapshot_sense_slots();
        if !self.world.has_applied_capabilities() {
            slots.apply_capabilities(&persistent_caps);
        }
        if inputs.screen_now {
            slots.set_turn_scoped_on(SenseSlotId::ScreenVision, 0);
        }
        let bg = SpeechBackground::read(&mind, policy, &her);
        let system = InputAssembler::render_system(&BrainSystemInput {
            her: &her,
            caps: &caps,
            slots: &slots,
            episodic_bridge: &bridge,
            card: &bg.card,
            user_understanding: &bg.user_understanding,
            requirements_her_text: &bg.requirements_her_text,
            relationship_stage: bg.stage,
            lived_attitudes: &bg.lived_attitudes,
            self_narrative: &bg.self_narrative,
        });
        if self.is_busy() || !Arc::ptr_eq(&mind, &self.active_mind()) {
            return None;
        }
        Some(wife_mind::brain::SpeechPrefix {
            system: system.message,
            previous_reply,
            task: "speech_ja".into(),
            epoch,
        })
    }
}
