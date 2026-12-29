//! Layer 3 (`mind_loop/schedulers`): Real bounded background scheduler tasks & live `SubconsciousPump`.
//!
//! Replaces the hollow `SchedulerGate` no-ops with live, interruptible background tasks:
//! - `SubconsciousPump`: subscribes to `LiveWorld::subscribe()`, feeds EVERY `SensoryPulse` into
//!   `SubconsciousAttention::absorb_pulse()`, triggers `ContinuousMind::interrupt_active_turn` on
//!   `SensoryPulse::BargeIn`, routes `SensoryPulse::UserVoice` to `ContinuousMind::handle_user_input`,
//!   and wakes `ContinuousMind::run_proactive_turn` on organic salience!
//! - `ThinkingScheduler`: responds genuinely to `wake(kind, reason, urgent)` (including `"first_meet"`),
//!   periodic bedtime ticks, and proactive inner-life checks.
//! - `GoingOnScheduler`: bounded follow-up continuation scheduler gated by `enabled` + silence window.
//! - `EarlyScheduler`: bounded speculative warm-up / early-readiness gate.
//! - `OfflineMemoryScheduler`: periodic `reflection`, `profile`, `consolidation`, and `life` scheduler.
//!
//! Strictly Layer 3: imports ONLY `engines/`, `drivers/`, `senses/`, `outputs/`, and sibling `mind_loop/`.
//! ZERO `bootstrap` imports. Every function has <= 5 non-self params and zero adjacent positional bools.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::{Condvar, Mutex};
use serde_json::json;
use tokio::sync::{mpsc, Notify};
use wife_continuous::ChannelId;
use wife_core::bus::Topic;
use wife_mind::daily_slices;
use wife_mind::life;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::snapshot::BeatMode;

use crate::engines::traits::VocalEventKind;
use crate::mind_loop::continuous_bridge::VocalBurstEvalInput;
use crate::mind_loop::continuous_mind::{
    ContinuousMind, InputKind, ProactiveTurnRequest, UserInputOptions,
};
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::senses::spatiotemporal::SenseDomain;
use crate::senses::world_state::{Activation, FrameSource, LiveWorld, OwnedPulse, SensoryPulse};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone)]
struct WakeItem {
    owner: Option<Arc<Activation>>,
    kind: String,
    reason: String,
    urgent: bool,
}

struct PendingProactive {
    owner: Arc<Activation>,
    req: ProactiveTurnRequest,
    relax_factor: f32,
}

#[derive(Default)]
struct CoalescedProactiveSlot {
    pending: Mutex<Option<PendingProactive>>,
    notify: Notify,
}

impl CoalescedProactiveSlot {
    fn push(&self, item: PendingProactive) {
        *self.pending.lock() = Some(item);
        self.notify.notify_one();
    }

    fn take(&self) -> Option<PendingProactive> {
        self.pending.lock().take()
    }
}

/// Live `SubconsciousAttention` event-loop pump subscribed to `LiveWorld`:
/// - `world.subscribe_voice()`: dedicated bounded reliable queue for finalized `UserVoice`
///   with observable backpressure (never displaced by proactive wakes or broadcast lag!).
/// - `world.subscribe_owned()`: low-latency broadcast stream for `BargeIn`, `PartialAsr`,
///   `RefinedAsr`, privacy pulses, and sensory absorption.
/// - `CoalescedProactiveSlot`: coalesces proactive wakes cleanly so they never starve voice.
pub struct SubconsciousPump {
    stop: Arc<AtomicBool>,
    world: Arc<LiveWorld>,
    mind_loop: Arc<ContinuousMind>,
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    voice_worker: Mutex<Option<JoinHandle<()>>>,
}

impl SubconsciousPump {
    pub fn start(
        world: Arc<LiveWorld>,
        subconscious: Arc<SubconsciousAttention>,
        mind_loop: Arc<ContinuousMind>,
        rt_handle: &tokio::runtime::Handle,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let proactive_slot = Arc::new(CoalescedProactiveSlot::default());
        let (absorb_tx, mut absorb_rx) = mpsc::channel::<OwnedPulse>(64);

        // 1. Dedicated reliable final-user-voice worker bound to `world.subscribe_voice()`.
        let voice_rx = world.subscribe_voice();
        let stop_voice = Arc::clone(&stop);
        let cm_voice = Arc::clone(&mind_loop);
        let voice_worker = std::thread::Builder::new()
            .name("wife-final-voice-worker".into())
            .spawn(move || {
                while let Ok(owned) = voice_rx.recv() {
                    if stop_voice.load(Ordering::Acquire) {
                        break;
                    }
                    if !owned.owner.is_current() {
                        continue;
                    }
                    let SensoryPulse::UserVoice {
                        timing,
                        text,
                        alt_hint,
                        prosody,
                        route,
                        ..
                    } = owned.pulse
                    else {
                        continue;
                    };
                    if text.trim().is_empty() {
                        continue;
                    }
                    let _ = cm_voice.voice_out().publish_voice_subtitle(
                        &text,
                        None,
                        true,
                        &owned.owner.character_id,
                    );
                    let mut opts = UserInputOptions {
                        route,
                        voice: true,
                        input_kind: InputKind::Voice,
                        voice_timing: timing,
                        alt_hint,
                        prosody,
                        recipient: Some(owned.owner.character_id.clone()),
                        character_activation_epoch: Some(owned.owner.character_activation_epoch),
                        ..Default::default()
                    };
                    if cm_voice.voice_out().requires_voice_confirm(false) {
                        cm_voice.stage_pending_voice(text, opts);
                    } else {
                        opts.attach_camera = true;
                        let _ = cm_voice.handle_user_input(&text, opts);
                    }
                }
            })
            .ok();

        // 2. Coalesced proactive turn worker (never starves or blocks finalized user speech).
        let stop_proactive = Arc::clone(&stop);
        let cm_proactive = Arc::clone(&mind_loop);
        let sub_proactive = Arc::clone(&subconscious);
        let slot_proactive = Arc::clone(&proactive_slot);
        let proactive_task = rt_handle.spawn(async move {
            while !stop_proactive.load(Ordering::Acquire) {
                slot_proactive.notify.notified().await;
                while let Some(work) = slot_proactive.take() {
                    if stop_proactive.load(Ordering::Acquire) {
                        break;
                    }
                    if !work.owner.is_current() {
                        continue;
                    }
                    let cm = Arc::clone(&cm_proactive);
                    let sub = Arc::clone(&sub_proactive);
                    let _ = tokio::task::spawn_blocking(move || {
                        let mut req = work.req;
                        req.expected_owner = Some(work.owner);
                        if cm.run_proactive_turn(req).is_ok() {
                            sub.relax_tension(work.relax_factor);
                        }
                    })
                    .await;
                }
            }
        });

        // 3. Dedicated subconscious absorption worker: runs embeddings/recall without stalling BargeIn!
        let stop_abs = Arc::clone(&stop);
        let sub_abs = Arc::clone(&subconscious);
        let cm_abs = Arc::clone(&mind_loop);
        let slot_abs = Arc::clone(&proactive_slot);
        let absorb_task = rt_handle.spawn(async move {
            while !stop_abs.load(Ordering::Acquire) {
                let Some(owned) = absorb_rx.recv().await else {
                    break;
                };
                if stop_abs.load(Ordering::Acquire) {
                    break;
                }
                if !owned.owner.is_current() {
                    continue;
                }
                let sub = Arc::clone(&sub_abs);
                let cm = Arc::clone(&cm_abs);
                let slot = Arc::clone(&slot_abs);
                let _ = tokio::task::spawn_blocking(move || {
                    absorb_and_maybe_wake(&sub, &cm, owned, &slot);
                })
                .await;
            }
        });

        // 4. Non-blocking `<1 ms` pulse pump loop: NEVER `.await`s blocking turns or embeddings!
        let stop_pump = Arc::clone(&stop);
        let cm_pump = Arc::clone(&mind_loop);
        let mut rx = world.subscribe_owned();
        let pump_task = rt_handle.spawn(async move {
            while !stop_pump.load(Ordering::Acquire) {
                match rx.recv().await {
                    Ok(owned) => {
                        if stop_pump.load(Ordering::Acquire) {
                            break;
                        }
                        if !owned.owner.is_current() {
                            continue;
                        }
                        handle_pulse_nonblocking(
                            &subconscious,
                            &cm_pump,
                            owned,
                            &proactive_slot,
                            &absorb_tx,
                        );
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                        tracing::debug!(skipped, "subconscious pulse pump lagged");
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        Self {
            stop,
            world,
            mind_loop,
            tasks: Mutex::new(vec![pump_task, absorb_task, proactive_task]),
            voice_worker: Mutex::new(voice_worker),
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.mind_loop.close_continuous_ticker();
        self.world.close_voice_queue();
        for h in self.tasks.lock().drain(..) {
            h.abort();
        }
        if let Some(h) = self.voice_worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for SubconsciousPump {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_pulse_nonblocking(
    sub: &SubconsciousAttention,
    cm: &Arc<ContinuousMind>,
    owned: OwnedPulse,
    proactive_slot: &CoalescedProactiveSlot,
    absorb_tx: &mpsc::Sender<OwnedPulse>,
) {
    if !owned.owner.is_current() {
        return;
    }
    let now = unix_now();
    match &owned.pulse {
        SensoryPulse::BargeIn { .. } => {
            cm.world()
                .spatiotemporal()
                .publish_continuous_scalar(ChannelId::MicVad, 1.0, now);
            let _ = cm.interrupt_active_turn(None);
            let _ = sub.absorb_pulse(&owned.pulse, None, None, now);
            return;
        }
        SensoryPulse::PartialAsr {
            utterance_id, text, ..
        } => {
            if !owned.owner.is_current() {
                return;
            }
            if text.trim().is_empty() {
                cm.cancel_speculative_prefill(Some(*utterance_id));
            } else {
                let _ = cm.voice_out().publish_voice_subtitle(
                    text,
                    Some(*utterance_id as i64),
                    false,
                    &owned.owner.character_id,
                );
                cm.speculative_prefill_asr_for(Some(*utterance_id), text);
            }
            return;
        }
        SensoryPulse::RefinedAsr {
            draft_text,
            refined_text,
            ..
        } => {
            if let Ok(_commit) = owned.owner.commit() {
                let (cur_owner, active) = cm.active_snapshot();
                if Arc::ptr_eq(&cur_owner, &owned.owner) {
                    if let Err(e) = active
                        .db
                        .repair_recent_user_event_text(draft_text, refined_text)
                    {
                        tracing::debug!("RefinedAsr DB repair skipped: {e}");
                    }
                }
            }
            return;
        }
        SensoryPulse::VoiceprintEnrolled {
            slot_index,
            sample_count,
            ok,
            ..
        } => {
            if *ok && owned.owner.is_current() {
                cm.bus().post(
                    Topic::Notify,
                    json!({
                        "kind": "voiceprint_enrolled",
                        "slot_index": slot_index,
                        "sample_count": sample_count,
                        "character_id": owned.owner.character_id,
                    }),
                );
            }
            return;
        }
        SensoryPulse::ThirdPersonVisual { .. }
        | SensoryPulse::ThirdPersonAudio { .. }
        | SensoryPulse::CameraFrame {
            third_person_detected: true,
            ..
        } => {
            if let SensoryPulse::CameraFrame { frame, at, .. } = &owned.pulse {
                if !cm
                    .world()
                    .accepts_frame_pulse(FrameSource::Camera, frame, *at, now)
                {
                    return;
                }
            }
            let snap = sub.absorb_pulse(&owned.pulse, None, None, now);
            if snap.privacy_guarded
                && cm.world().third_person_present(now)
                && owned.owner.is_current()
            {
                let reason = if !snap.third_person_reason.is_empty() {
                    snap.third_person_reason.clone()
                } else {
                    pulse_reason(&owned.pulse)
                };
                let phase = cm.mind_phase();
                let tts_speaking = cm.voice_out().is_speaking();
                let directive = cm
                    .continuous_bridge()
                    .evaluate_third_person(phase, tts_speaking, now);
                let should_replan = cm.apply_continuous_directive(directive, &reason);
                if (should_replan || snap.should_wake_conscious()) && owned.owner.is_current() {
                    proactive_slot.push(PendingProactive {
                        owner: Arc::clone(&owned.owner),
                        req: ProactiveTurnRequest {
                            beat_mode: BeatMode::Silent,
                            trigger_note: reason.clone(),
                            reason,
                            attach_camera: false,
                            attach_screen: false,
                            route: None,
                            voice: false,
                            ..Default::default()
                        },
                        relax_factor: 0.25,
                    });
                }
            }
            return;
        }
        SensoryPulse::UserVoice { .. } => {
            // Final UserVoice turn execution is owned reliably by `world.subscribe_voice()`;
            // broadcast pump only forwards to subconscious absorption.
            let _ = absorb_tx.try_send(owned);
            return;
        }
        _ => {}
    }

    let _ = absorb_tx.try_send(owned);
}

fn absorb_and_maybe_wake(
    sub: &SubconsciousAttention,
    cm: &ContinuousMind,
    owned: OwnedPulse,
    proactive_slot: &CoalescedProactiveSlot,
) {
    if !owned.owner.is_current() {
        return;
    }
    let now = unix_now();
    let (cur_owner, active) = cm.active_snapshot();
    if !Arc::ptr_eq(&cur_owner, &owned.owner) {
        return;
    }
    let is_user_voice = matches!(owned.pulse, SensoryPulse::UserVoice { .. });
    let snap = sub.absorb_pulse(&owned.pulse, Some(&active.db), Some(&active.memory), now);
    if is_user_voice || !owned.owner.is_current() {
        return;
    }
    // Route VocalBurst (e.g. cough/sigh) through the continuous Arch-8 policy head even while
    // `cm.is_busy()` or async TTS playback is active, instead of silently dropping it.
    if let SensoryPulse::VocalBurst {
        ref description,
        kind,
        ..
    } = owned.pulse
    {
        let (channel, intensity) = match kind {
            VocalEventKind::Cough | VocalEventKind::Sneeze => (ChannelId::AmbientCough, 1.0),
            VocalEventKind::ThroatClear => (ChannelId::AmbientCough, 0.70),
            VocalEventKind::LongSigh | VocalEventKind::Sob => (ChannelId::AmbientSigh, 0.90),
            VocalEventKind::Sigh | VocalEventKind::Yawn | VocalEventKind::Sniff => {
                (ChannelId::AmbientSigh, 0.65)
            }
            _ => (ChannelId::AmbientNoiseFloor, 0.45),
        };
        let phase = cm.mind_phase();
        let tts_speaking = cm.voice_out().is_speaking();
        let directive = cm.continuous_bridge().evaluate_vocal_burst(VocalBurstEvalInput {
            channel,
            intensity,
            phase,
            tts_speaking,
            should_wake_conscious: snap.should_wake_conscious(),
            now,
        });
        let reason = format!("vocal: {description}");
        let should_replan = cm.apply_continuous_directive(directive, &reason);
        if should_replan && owned.owner.is_current() {
            let beat_mode = if snap.privacy_guarded {
                BeatMode::Silent
            } else if directive.should_interrupt_audio {
                BeatMode::Continue
            } else {
                BeatMode::Proactive
            };
            proactive_slot.push(PendingProactive {
                owner: Arc::clone(&owned.owner),
                req: ProactiveTurnRequest {
                    beat_mode,
                    trigger_note: reason.clone(),
                    reason,
                    attach_camera: false,
                    attach_screen: false,
                    route: None,
                    voice: !snap.privacy_guarded,
                    ..Default::default()
                },
                relax_factor: 0.25,
            });
        }
        return;
    }
    if snap.should_wake_conscious() && !cm.is_busy() {
        let is_st_pulse = matches!(owned.pulse, SensoryPulse::SpatiotemporalChange { .. });
        if is_st_pulse {
            let selection = cm.evaluate_proactive_attention(now);
            if selection.proactive_wake.should_wake {
                let wake = selection.proactive_wake;
                proactive_slot.push(PendingProactive {
                    owner: Arc::clone(&owned.owner),
                    req: ProactiveTurnRequest {
                        beat_mode: wake.beat_mode,
                        trigger_note: wake.trigger_note,
                        reason: wake.reason,
                        attach_camera: wake.attach_camera,
                        attach_screen: wake.attach_screen,
                        route: None,
                        voice: wake.beat_mode != BeatMode::Silent,
                        ..Default::default()
                    },
                    relax_factor: 0.25,
                });
            }
            return;
        }
        let reason = if snap.privacy_guarded && !snap.third_person_reason.is_empty() {
            snap.third_person_reason.clone()
        } else if let Some(hit) = snap.last_proust_hit.clone() {
            format!("memory_flash: {hit}")
        } else {
            pulse_reason(&owned.pulse)
        };
        let beat_mode = if snap.privacy_guarded {
            BeatMode::Silent
        } else {
            BeatMode::Proactive
        };
        proactive_slot.push(PendingProactive {
            owner: Arc::clone(&owned.owner),
            req: ProactiveTurnRequest {
                beat_mode,
                trigger_note: reason.clone(),
                reason,
                attach_camera: matches!(
                    owned.pulse,
                    SensoryPulse::CameraFrame { .. } | SensoryPulse::CameraGlance { .. }
                ),
                attach_screen: matches!(
                    owned.pulse,
                    SensoryPulse::ScreenFrame { .. } | SensoryPulse::ScreenChanged { .. }
                ),
                route: None,
                voice: !snap.privacy_guarded,
                ..Default::default()
            },
            relax_factor: 0.25,
        });
    }
}

fn pulse_reason(pulse: &SensoryPulse) -> String {
    match pulse {
        SensoryPulse::CameraFrame { description, .. }
        | SensoryPulse::CameraGlance { description, .. } => format!("camera: {description}"),
        SensoryPulse::ScreenFrame { process, title, .. }
        | SensoryPulse::ScreenChanged { process, title, .. } => format!("screen: {process} {title}"),
        SensoryPulse::GameWorldDelta { addon_id, delta, .. } => format!("game({addon_id}): {delta}"),
        SensoryPulse::VocalBurst { description, .. } => format!("vocal: {description}"),
        SensoryPulse::PcAudioGist { gist, .. } => format!("audio: {gist}"),
        SensoryPulse::SpatiotemporalChange {
            domain,
            kind,
            observation,
            ..
        } => {
            let tag = match domain {
                SenseDomain::Camera => "camera",
                SenseDomain::Screen => "screen",
                SenseDomain::PcAudio => "pc_audio",
                SenseDomain::Ambient => "ambient",
                SenseDomain::MicVoice => "mic_voice",
                SenseDomain::DesktopOs => "desktop_os",
                SenseDomain::Mobile => "mobile",
                SenseDomain::GameWorld => "game_world",
            };
            format!("spatiotemporal({tag}/{}): {observation}", kind.as_str())
        }
        _ => "sensory_salience".into(),
    }
}

/// Real bounded proactive/thinking scheduler responding to `wake(kind, reason, urgent)`,
/// bedtime checks, and periodic inner life.
pub struct ThinkingScheduler {
    mind_loop: Arc<ContinuousMind>,
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    queue: Arc<(Mutex<VecDeque<WakeItem>>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ThinkingScheduler {
    pub fn start(mind_loop: Arc<ContinuousMind>, initial_enabled: bool) -> Self {
        let enabled = Arc::new(AtomicBool::new(initial_enabled));
        let stop = Arc::new(AtomicBool::new(false));
        let queue = Arc::new((Mutex::new(VecDeque::<WakeItem>::new()), Condvar::new()));

        let mind_w = Arc::clone(&mind_loop);
        let enabled_c = Arc::clone(&enabled);
        let stop_c = Arc::clone(&stop);
        let queue_c = Arc::clone(&queue);
        let worker = std::thread::Builder::new()
            .name("wife-thinking-scheduler".into())
            .spawn(move || {
                let tick = Duration::from_secs(15);
                let mut last_bedtime = 0.0f64;
                while !stop_c.load(Ordering::Acquire) {
                    let item = {
                        let (lock, cv) = &*queue_c;
                        let mut q = lock.lock();
                        if q.is_empty() {
                            let _ = cv.wait_for(&mut q, tick);
                        }
                        q.pop_front()
                    };
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    if !enabled_c.load(Ordering::Acquire) {
                        continue;
                    }
                    let now = unix_now();
                    if now - last_bedtime >= 30.0 {
                        last_bedtime = now;
                        let _ = mind_w.bedtime_tick(now);
                    }
                    if let Some(wake) = item {
                        if wake.owner.as_ref().is_some_and(|o| !o.is_current()) {
                            continue;
                        }
                        if wake.urgent || !mind_w.is_busy() {
                            let trigger = format!("[{}] {}", wake.kind, wake.reason);
                            let _ = mind_w.run_proactive_turn(ProactiveTurnRequest {
                                beat_mode: BeatMode::Proactive,
                                trigger_note: trigger,
                                reason: wake.kind,
                                attach_camera: false,
                                attach_screen: false,
                                route: None,
                                voice: true,
                                expected_owner: wake.owner,
                                ..Default::default()
                            });
                        }
                    } else {
                        // Check due threads / pinned care / own-life offers organically when idle.
                        let (owner, active) = mind_w.active_snapshot();
                        let policy = PreferencePolicy::from_db(&active.db);
                        let local_hour = mind_w.local_hour_at(now);
                        let user_state = mind_w.world().active_user_state();
                        if !mind_w.is_busy() && now - mind_w.last_turn_at() >= 60.0 {
                            let due = active.threads.due(Some(now), true);
                            if let Some(th) = due.first() {
                                let note = life::due_trigger(th);
                                let _ = mind_w.run_proactive_turn(ProactiveTurnRequest {
                                    beat_mode: BeatMode::Proactive,
                                    trigger_note: note,
                                    reason: "due_thread".into(),
                                    attach_camera: false,
                                    attach_screen: false,
                                    route: None,
                                    voice: true,
                                    pending_care: None,
                                    due_thread_id: Some(th.id),
                                    expected_owner: Some(Arc::clone(&owner)),
                                });
                            } else if policy.allows_proactive(&user_state, local_hour) {
                                let tz_offset = active.tz.local_minus_utc();
                                if let Some(care) = daily_slices::peek_pending_care_followup(
                                    &active.db,
                                    now,
                                    tz_offset,
                                    2700,
                                ) {
                                    let _ = mind_w.run_proactive_turn(ProactiveTurnRequest {
                                        beat_mode: BeatMode::Proactive,
                                        trigger_note: care.text.clone(),
                                        reason: "pinned_care".into(),
                                        attach_camera: false,
                                        attach_screen: false,
                                        route: None,
                                        voice: true,
                                        pending_care: Some(care),
                                        expected_owner: Some(Arc::clone(&owner)),
                                        ..Default::default()
                                    });
                                } else if let Some(offer) =
                                    life::PersonalActivity::pending(&active.db, now, policy.her_life_enabled)
                                {
                                    if offer.available(now) {
                                        if let Ok(_commit) = owner.commit() {
                                            offer.considered(&active.db, now);
                                        }
                                        let _ = mind_w.run_proactive_turn(ProactiveTurnRequest {
                                            beat_mode: BeatMode::Proactive,
                                            trigger_note: offer.describe(),
                                            reason: "her_life".into(),
                                            attach_camera: false,
                                            attach_screen: false,
                                            route: None,
                                            voice: true,
                                            expected_owner: Some(Arc::clone(&owner)),
                                            ..Default::default()
                                        });
                                    }
                                } else {
                                    let selection = mind_w.evaluate_proactive_attention(now);
                                    if selection.proactive_wake.should_wake {
                                        let wake = selection.proactive_wake;
                                        let _ = mind_w.run_proactive_turn(ProactiveTurnRequest {
                                            beat_mode: wake.beat_mode,
                                            trigger_note: wake.trigger_note,
                                            reason: wake.reason,
                                            attach_camera: wake.attach_camera,
                                            attach_screen: wake.attach_screen,
                                            route: None,
                                            voice: wake.beat_mode != BeatMode::Silent,
                                            expected_owner: Some(owner),
                                            ..Default::default()
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            })
            .ok();

        Self {
            mind_loop,
            enabled,
            stop,
            queue,
            worker: Mutex::new(worker),
        }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
        self.queue.1.notify_all();
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn wake(&self, kind: &str, reason: &str, urgent: bool) {
        let owner = self.mind_loop.activation();
        let mut q = self.queue.0.lock();
        if q.len() >= 16 {
            q.pop_front();
        }
        q.push_back(WakeItem {
            owner: Some(owner),
            kind: kind.to_string(),
            reason: reason.to_string(),
            urgent,
        });
        drop(q);
        self.queue.1.notify_one();
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.enabled.store(false, Ordering::Release);
        self.queue.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for ThinkingScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Real bounded background scheduler for `going_on` continuations and `early` speculative checks.
pub struct BoundedLoopScheduler {
    mind_loop: Arc<ContinuousMind>,
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    queue: Arc<(Mutex<VecDeque<WakeItem>>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl BoundedLoopScheduler {
    pub fn start_going_on(mind_loop: Arc<ContinuousMind>, initial_enabled: bool) -> Self {
        let cm = Arc::clone(&mind_loop);
        Self::spawn_worker(
            mind_loop,
            "wife-going-on-scheduler",
            initial_enabled,
            Duration::from_secs(20),
            move |wake| {
                let Some(item) = wake else {
                    return;
                };
                if item.owner.as_ref().is_some_and(|o| !o.is_current()) || cm.is_busy() {
                    return;
                }
                let _ = cm.run_proactive_turn(ProactiveTurnRequest {
                    beat_mode: BeatMode::Continue,
                    trigger_note: item.reason,
                    reason: item.kind,
                    attach_camera: false,
                    attach_screen: false,
                    route: None,
                    voice: true,
                    expected_owner: item.owner,
                    ..Default::default()
                });
            },
        )
    }

    pub fn start_early(mind_loop: Arc<ContinuousMind>, initial_enabled: bool) -> Self {
        let cm = Arc::clone(&mind_loop);
        Self::spawn_worker(
            mind_loop,
            "wife-early-scheduler",
            initial_enabled,
            Duration::from_secs(30),
            move |wake| {
                if let Some(item) = wake {
                    if item.owner.as_ref().is_some_and(|o| !o.is_current()) {
                        return;
                    }
                    if !item.reason.trim().is_empty() && !cm.is_busy() {
                        cm.speculative_prefill_asr(&item.reason);
                    }
                }
            },
        )
    }

    fn spawn_worker<F>(
        mind_loop: Arc<ContinuousMind>,
        name: &str,
        initial_enabled: bool,
        tick: Duration,
        mut handler: F,
    ) -> Self
    where
        F: FnMut(Option<WakeItem>) + Send + 'static,
    {
        let enabled = Arc::new(AtomicBool::new(initial_enabled));
        let stop = Arc::new(AtomicBool::new(false));
        let queue = Arc::new((Mutex::new(VecDeque::<WakeItem>::new()), Condvar::new()));

        let enabled_c = Arc::clone(&enabled);
        let stop_c = Arc::clone(&stop);
        let queue_c = Arc::clone(&queue);
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while !stop_c.load(Ordering::Acquire) {
                    let item = {
                        let (lock, cv) = &*queue_c;
                        let mut q = lock.lock();
                        if q.is_empty() {
                            let _ = cv.wait_for(&mut q, tick);
                        }
                        q.pop_front()
                    };
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    if !enabled_c.load(Ordering::Acquire) {
                        continue;
                    }
                    handler(item);
                }
            })
            .ok();

        Self {
            mind_loop,
            enabled,
            stop,
            queue,
            worker: Mutex::new(worker),
        }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
        self.queue.1.notify_all();
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn wake(&self, kind: &str, reason: &str, urgent: bool) {
        let owner = self.mind_loop.activation();
        let mut q = self.queue.0.lock();
        if q.len() >= 8 {
            q.pop_front();
        }
        q.push_back(WakeItem {
            owner: Some(owner),
            kind: kind.to_string(),
            reason: reason.to_string(),
            urgent,
        });
        drop(q);
        self.queue.1.notify_one();
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.enabled.store(false, Ordering::Release);
        self.queue.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for BoundedLoopScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Periodic offline memory maintenance worker (`reflection` + `profile` + CLS `consolidation`)
/// running strictly when `ContinuousMind` is idle.
pub struct OfflineMemoryScheduler {
    stop: Arc<AtomicBool>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl OfflineMemoryScheduler {
    pub fn start(mind_loop: Arc<ContinuousMind>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_c = Arc::clone(&stop);
        let wake_c = Arc::clone(&wake);
        let worker = std::thread::Builder::new()
            .name("wife-offline-memory-scheduler".into())
            .spawn(move || {
                let tick = Duration::from_secs(120);
                while !stop_c.load(Ordering::Acquire) {
                    {
                        let (lock, cv) = &*wake_c;
                        let mut triggered = lock.lock();
                        if !*triggered {
                            let _ = cv.wait_for(&mut triggered, tick);
                        }
                        *triggered = false;
                    }
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                    if mind_loop.is_busy() {
                        continue;
                    }
                    let now = unix_now();
                    if now - mind_loop.last_turn_at() < 45.0 {
                        continue;
                    }
                    let _ = mind_loop.run_reflection_pass(now);
                    let _ = mind_loop.run_profile_pass(now);
                    let _ = mind_loop.run_consolidation_pass(now, false);
                }
            })
            .ok();

        Self {
            stop,
            wake,
            worker: Mutex::new(worker),
        }
    }

    pub fn trigger_now(&self) {
        *self.wake.0.lock() = true;
        self.wake.1.notify_one();
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.wake.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for OfflineMemoryScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::waveout_sink::NullAudioSink;
    use crate::engines::rgb_frame::RgbFrame;
    use crate::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
    use chrono::FixedOffset;
    use wife_core::bus::Bus;
    use wife_core::character::Character;
    use wife_mind::brain::{BrainClient, Mind, TurnRequest};
    use wife_mind::db::Database;
    use wife_mind::emotions::{Emotions, Leanings};
    use wife_mind::memory::Memory;
    use wife_mind::threads::Threads;

    struct DummyBrain;
    impl BrainClient for DummyBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    #[test]
    fn arch8_stale_or_disabled_camera_third_person_frame_never_interrupts_active_tts() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "wife_arch8_stale_cam_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let db = Arc::new(Database::open(&tmp.join("wife.db")).unwrap());
        let tz = FixedOffset::east_opt(0).unwrap();
        let mind = Arc::new(Mind {
            character: Character {
                id: "char_a".into(),
                name: "Aoi".into(),
                address: "you".into(),
                initial_address: "you".into(),
                intimate_address: "you".into(),
                profile: serde_json::json!({}),
                profile_path: tmp.join("character_profile.json"),
                state_dir: tmp.clone(),
                voice_dir: tmp.join("voice"),
                primary_language: "ja".into(),
            },
            db: Arc::clone(&db),
            memory: Arc::new(Memory::new(Arc::clone(&db), None, true)),
            emotions: Arc::new(Emotions::new(
                Arc::clone(&db),
                Arc::new(|| false),
                Arc::new(Leanings::default),
            )),
            threads: Arc::new(Threads::new(db, 0)),
            tz,
        });
        let bus = Bus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        }));
        let brain: Arc<dyn BrainClient> = Arc::new(DummyBrain);
        let cm = Arc::new(ContinuousMind::with_client(
            mind,
            brain,
            Arc::clone(&voice_out),
            bus.clone(),
            rt.handle().clone(),
        ));
        let owner = cm.activation();
        let sub = cm.subconscious();
        let proactive_slot = CoalescedProactiveSlot::default();
        let (absorb_tx, _absorb_rx) = mpsc::channel::<OwnedPulse>(8);

        // Disable camera source and publish a CameraFrame with third_person_detected=true.
        cm.world().set_source_enabled(FrameSource::Camera, false);
        let frame = Arc::new(RgbFrame::from_solid(16, 16, [120, 120, 120]));
        let now = unix_now();
        let owned_disabled = OwnedPulse {
            owner: Arc::clone(&owner),
            pulse: SensoryPulse::CameraFrame {
                frame: Arc::clone(&frame),
                description: "stale third person".into(),
                third_person_detected: true,
                at: now,
            },
        };
        handle_pulse_nonblocking(sub, &cm, owned_disabled, &proactive_slot, &absorb_tx);
        assert!(
            proactive_slot.take().is_none(),
            "disabled camera third-person frame must not trigger interrupt or replan"
        );
        assert!(!sub.snapshot().privacy_guarded);
        assert!(!cm.world().third_person_present(now));

        // Re-enable camera, store frame, then send a stale frame timestamp -> must also be rejected!
        cm.world().set_source_enabled(FrameSource::Camera, true);
        let stamp = cm.world().start_capture(FrameSource::Camera);
        cm.world().store_frame(stamp, Arc::clone(&frame), now - 999.0);
        let owned_stale = OwnedPulse {
            owner: Arc::clone(&owner),
            pulse: SensoryPulse::CameraFrame {
                frame,
                description: "ancient third person".into(),
                third_person_detected: true,
                at: now - 999.0,
            },
        };
        handle_pulse_nonblocking(sub, &cm, owned_stale, &proactive_slot, &absorb_tx);
        assert!(
            proactive_slot.take().is_none(),
            "stale camera third-person frame must not trigger interrupt or replan"
        );
        assert!(!sub.snapshot().privacy_guarded);

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
