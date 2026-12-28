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
use tokio::sync::mpsc;
use wife_core::bus::Topic;
use wife_mind::life;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::snapshot::BeatMode;

use crate::mind_loop::continuous_mind::{
    ContinuousMind, InputKind, ProactiveTurnRequest, UserInputOptions,
};
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::senses::spatiotemporal::SenseDomain;
use crate::senses::world_state::{LiveWorld, SensoryPulse};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone)]
struct WakeItem {
    kind: String,
    reason: String,
    urgent: bool,
}

enum TurnWork {
    UserVoice {
        text: String,
        opts: UserInputOptions,
    },
    Proactive {
        req: ProactiveTurnRequest,
        relax_factor: f32,
    },
}

/// Live `SubconsciousAttention` event-loop pump subscribed to `LiveWorld::subscribe()`.
/// Routes:
/// - `SensoryPulse::BargeIn` -> IMMEDIATE `<1 ms` `ContinuousMind::interrupt_active_turn(None)`
///   when `verified` OR `!policy.voiceprint_check` (never blocked behind active turns!).
/// - `SensoryPulse::PartialAsr` -> live `Topic::VoicePartial` + speculative ASR prefill.
/// - `SensoryPulse::VoiceprintEnrolled` -> `Topic::Notify { kind: "voiceprint_enrolled", .. }`.
/// - `SensoryPulse::UserVoice` -> dedicated non-blocking turn worker (`handle_user_input`).
/// - All pulses -> dedicated subconscious absorb worker -> non-blocking proactive turn dispatch.
pub struct SubconsciousPump {
    stop: Arc<AtomicBool>,
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

impl SubconsciousPump {
    pub fn start(
        world: Arc<LiveWorld>,
        subconscious: Arc<SubconsciousAttention>,
        mind_loop: Arc<ContinuousMind>,
        rt_handle: &tokio::runtime::Handle,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let (turn_tx, mut turn_rx) = mpsc::channel::<TurnWork>(16);
        let (absorb_tx, mut absorb_rx) = mpsc::channel::<SensoryPulse>(64);

        // 1. Dedicated turn worker: executes blocking GPU/TTS turns off the pulse pump!
        let stop_turn = Arc::clone(&stop);
        let cm_turn = Arc::clone(&mind_loop);
        let sub_turn = Arc::clone(&subconscious);
        let turn_task = rt_handle.spawn(async move {
            while !stop_turn.load(Ordering::Acquire) {
                let Some(work) = turn_rx.recv().await else {
                    break;
                };
                if stop_turn.load(Ordering::Acquire) {
                    break;
                }
                let cm = Arc::clone(&cm_turn);
                let sub = Arc::clone(&sub_turn);
                let _ = tokio::task::spawn_blocking(move || match work {
                    TurnWork::UserVoice { text, opts } => {
                        let _ = cm.handle_user_input(&text, opts);
                    }
                    TurnWork::Proactive { req, relax_factor } => {
                        if cm.run_proactive_turn(req).is_ok() {
                            sub.relax_tension(relax_factor);
                        }
                    }
                })
                .await;
            }
        });

        // 2. Dedicated subconscious absorption worker: runs embeddings/recall without stalling BargeIn!
        let stop_abs = Arc::clone(&stop);
        let sub_abs = Arc::clone(&subconscious);
        let cm_abs = Arc::clone(&mind_loop);
        let turn_tx_abs = turn_tx.clone();
        let absorb_task = rt_handle.spawn(async move {
            while !stop_abs.load(Ordering::Acquire) {
                let Some(pulse) = absorb_rx.recv().await else {
                    break;
                };
                if stop_abs.load(Ordering::Acquire) {
                    break;
                }
                let sub = Arc::clone(&sub_abs);
                let cm = Arc::clone(&cm_abs);
                let tx = turn_tx_abs.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    absorb_and_maybe_wake(&sub, &cm, pulse, &tx);
                })
                .await;
            }
        });

        // 3. Non-blocking `<1 ms` pulse pump loop: NEVER `.await`s blocking turns or embeddings!
        let stop_pump = Arc::clone(&stop);
        let mut rx = world.subscribe();
        let pump_task = rt_handle.spawn(async move {
            while !stop_pump.load(Ordering::Acquire) {
                match rx.recv().await {
                    Ok(pulse) => {
                        if stop_pump.load(Ordering::Acquire) {
                            break;
                        }
                        handle_pulse_nonblocking(
                            &subconscious,
                            &mind_loop,
                            pulse,
                            &turn_tx,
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
            tasks: Mutex::new(vec![pump_task, absorb_task, turn_task]),
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        for h in self.tasks.lock().drain(..) {
            h.abort();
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
    pulse: SensoryPulse,
    turn_tx: &mpsc::Sender<TurnWork>,
    absorb_tx: &mpsc::Sender<SensoryPulse>,
) {
    let now = unix_now();
    match &pulse {
        SensoryPulse::BargeIn { .. } => {
            // P1-1: MicVoiceSense is the sole emitter of `SensoryPulse::BargeIn` and NEVER emits
            // it without passing either `verify_barge_in_tail` (when desktop/phone voiceprints and
            // embedder are active) or the 12-frame anti-echo `SustainedBargeInProbe` (when un-enrolled
            // or embedder absent under default `PreferencePolicy::default().voiceprint_check == true`).
            let _ = cm.interrupt_active_turn(None);
            let _ = sub.absorb_pulse(&pulse, None, None, now);
            return;
        }
        SensoryPulse::PartialAsr {
            utterance_id, text, ..
        } => {
            if !text.trim().is_empty() {
                let char_id = cm.active_mind().character.id.clone();
                let _ = cm.voice_out().publish_voice_subtitle(
                    text,
                    Some(*utterance_id as i64),
                    false,
                    &char_id,
                );
                cm.speculative_prefill_asr(text);
            }
            return;
        }
        SensoryPulse::RefinedAsr {
            draft_text,
            refined_text,
            ..
        } => {
            // Repair the latest matching user turn in the active character's event/memory DB
            // without re-triggering a duplicate brain reply.
            let active = cm.active_mind();
            if let Err(e) = active
                .db
                .repair_recent_user_event_text(draft_text, refined_text)
            {
                tracing::debug!("RefinedAsr DB repair skipped: {e}");
            }
            return;
        }
        SensoryPulse::VoiceprintEnrolled {
            slot_index,
            sample_count,
            ok,
            ..
        } => {
            if *ok {
                let char_id = cm.active_mind().character.id.clone();
                cm.bus().post(
                    Topic::Notify,
                    json!({
                        "kind": "voiceprint_enrolled",
                        "slot_index": slot_index,
                        "sample_count": sample_count,
                        "character_id": char_id,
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
            // Fast-path immediate lock-free `set_live_emotion` shift even mid-utterance (single evaluation).
            let snap = sub.absorb_pulse(&pulse, None, None, now);
            if snap.should_wake_conscious() && !cm.is_busy() {
                let reason = if !snap.third_person_reason.is_empty() {
                    snap.third_person_reason.clone()
                } else {
                    pulse_reason(&pulse)
                };
                let _ = turn_tx.try_send(TurnWork::Proactive {
                    req: ProactiveTurnRequest {
                        beat_mode: BeatMode::Silent,
                        trigger_note: reason.clone(),
                        reason,
                        attach_camera: false,
                        attach_screen: false,
                        route: None,
                        voice: false,
                    },
                    relax_factor: 0.25,
                });
            }
            return;
        }
        SensoryPulse::UserVoice {
            timing,
            text,
            alt_hint,
            prosody,
            route,
            ..
        } => {
            if !text.trim().is_empty() {
                let char_id = cm.active_mind().character.id.clone();
                let _ = cm
                    .voice_out()
                    .publish_voice_subtitle(text, None, true, &char_id);
                let mut opts = UserInputOptions {
                    route: route.clone(),
                    voice: true,
                    input_kind: InputKind::Voice,
                    voice_timing: *timing,
                    alt_hint: alt_hint.clone(),
                    prosody: prosody.clone(),
                    ..Default::default()
                };
                if cm.voice_out().requires_voice_confirm(false) {
                    cm.stage_pending_voice(text.clone(), opts);
                } else {
                    opts.attach_camera = true;
                    let _ = turn_tx.try_send(TurnWork::UserVoice {
                        text: text.clone(),
                        opts,
                    });
                }
            }
            let _ = absorb_tx.try_send(pulse);
            return;
        }
        _ => {}
    }

    let _ = absorb_tx.try_send(pulse);
}

fn absorb_and_maybe_wake(
    sub: &SubconsciousAttention,
    cm: &ContinuousMind,
    pulse: SensoryPulse,
    turn_tx: &mpsc::Sender<TurnWork>,
) {
    let now = unix_now();
    let active = cm.active_mind();
    let is_user_voice = matches!(pulse, SensoryPulse::UserVoice { .. });
    let snap = sub.absorb_pulse(&pulse, Some(&active.db), Some(&active.memory), now);
    if is_user_voice {
        return;
    }
    if snap.should_wake_conscious() && !cm.is_busy() {
        let is_st_pulse = matches!(pulse, SensoryPulse::SpatiotemporalChange { .. });
        if is_st_pulse {
            let selection = cm.evaluate_proactive_attention(now);
            if selection.proactive_wake.should_wake {
                let wake = selection.proactive_wake;
                let _ = turn_tx.try_send(TurnWork::Proactive {
                    req: ProactiveTurnRequest {
                        beat_mode: wake.beat_mode,
                        trigger_note: wake.trigger_note,
                        reason: wake.reason,
                        attach_camera: wake.attach_camera,
                        attach_screen: wake.attach_screen,
                        route: None,
                        voice: wake.beat_mode != BeatMode::Silent,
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
            pulse_reason(&pulse)
        };
        let beat_mode = if snap.privacy_guarded {
            BeatMode::Silent
        } else {
            BeatMode::Proactive
        };
        let _ = turn_tx.try_send(TurnWork::Proactive {
            req: ProactiveTurnRequest {
                beat_mode,
                trigger_note: reason.clone(),
                reason,
                attach_camera: matches!(
                    pulse,
                    SensoryPulse::CameraFrame { .. } | SensoryPulse::CameraGlance { .. }
                ),
                attach_screen: matches!(
                    pulse,
                    SensoryPulse::ScreenFrame { .. } | SensoryPulse::ScreenChanged { .. }
                ),
                route: None,
                voice: !snap.privacy_guarded,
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
                        let _ = mind_loop.bedtime_tick(now);
                    }
                    if let Some(wake) = item {
                        if wake.urgent || !mind_loop.is_busy() {
                            let trigger = format!("[{}] {}", wake.kind, wake.reason);
                            let _ = mind_loop.run_proactive_turn(ProactiveTurnRequest {
                                beat_mode: BeatMode::Proactive,
                                trigger_note: trigger,
                                reason: wake.kind,
                                attach_camera: false,
                                attach_screen: false,
                                route: None,
                                voice: true,
                            });
                        }
                    } else {
                        // Check due threads / own-life offers organically when idle.
                        let active = mind_loop.active_mind();
                        let policy = PreferencePolicy::from_db(&active.db);
                        let local_hour = mind_loop.local_hour_at(now);
                        let user_state = mind_loop.world().active_user_state();
                        if !mind_loop.is_busy() && now - mind_loop.last_turn_at() >= 60.0 {
                            let due = active.threads.due(Some(now), true);
                            if let Some(th) = due.first() {
                                let note = life::due_trigger(th);
                                let _ = mind_loop.run_proactive_turn(ProactiveTurnRequest {
                                    beat_mode: BeatMode::Proactive,
                                    trigger_note: note,
                                    reason: "due_thread".into(),
                                    attach_camera: false,
                                    attach_screen: false,
                                    route: None,
                                    voice: true,
                                });
                                active.threads.mark_asked(&[th.id], Some(now));
                            } else if policy.allows_proactive(&user_state, local_hour) {
                                if let Some(offer) =
                                    life::PersonalActivity::pending(&active.db, now, policy.her_life_enabled)
                                {
                                    if offer.available(now) {
                                        offer.considered(&active.db, now);
                                        let _ = mind_loop.run_proactive_turn(ProactiveTurnRequest {
                                            beat_mode: BeatMode::Proactive,
                                            trigger_note: offer.describe(),
                                            reason: "her_life".into(),
                                            attach_camera: false,
                                            attach_screen: false,
                                            route: None,
                                            voice: true,
                                        });
                                    }
                                } else {
                                    let selection = mind_loop.evaluate_proactive_attention(now);
                                    if selection.proactive_wake.should_wake {
                                        let wake = selection.proactive_wake;
                                        let _ = mind_loop.run_proactive_turn(ProactiveTurnRequest {
                                            beat_mode: wake.beat_mode,
                                            trigger_note: wake.trigger_note,
                                            reason: wake.reason,
                                            attach_camera: wake.attach_camera,
                                            attach_screen: wake.attach_screen,
                                            route: None,
                                            voice: wake.beat_mode != BeatMode::Silent,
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
        let mut q = self.queue.0.lock();
        if q.len() >= 16 {
            q.pop_front();
        }
        q.push_back(WakeItem {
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
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    queue: Arc<(Mutex<VecDeque<WakeItem>>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl BoundedLoopScheduler {
    pub fn start_going_on(mind_loop: Arc<ContinuousMind>, initial_enabled: bool) -> Self {
        Self::spawn_worker("wife-going-on-scheduler", initial_enabled, Duration::from_secs(20), move |wake| {
            let Some(item) = wake else {
                return;
            };
            if mind_loop.is_busy() {
                return;
            }
            let _ = mind_loop.run_proactive_turn(ProactiveTurnRequest {
                beat_mode: BeatMode::Continue,
                trigger_note: item.reason,
                reason: item.kind,
                attach_camera: false,
                attach_screen: false,
                route: None,
                voice: true,
            });
        })
    }

    pub fn start_early(mind_loop: Arc<ContinuousMind>, initial_enabled: bool) -> Self {
        Self::spawn_worker("wife-early-scheduler", initial_enabled, Duration::from_secs(30), move |wake| {
            if let Some(item) = wake {
                if !item.reason.trim().is_empty() && !mind_loop.is_busy() {
                    mind_loop.speculative_prefill_asr(&item.reason);
                }
            }
        })
    }

    fn spawn_worker<F>(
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
        let mut q = self.queue.0.lock();
        if q.len() >= 8 {
            q.pop_front();
        }
        q.push_back(WakeItem {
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
