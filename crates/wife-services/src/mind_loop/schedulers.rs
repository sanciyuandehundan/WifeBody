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

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::{Condvar, Mutex};
use serde_json::json;
use tokio::sync::{mpsc, Notify};
use wife_continuous::ChannelId;
use wife_core::output_bus::OutputEvent;
use wife_i18n::PromptKey;
use wife_mind::daily_slices;
use wife_mind::emotion_constants::FeelingId;
use wife_mind::emotions::{SomaticState, SpontaneousArousalRequest};
use wife_mind::life;
use wife_mind::relationship::RelationshipState;
use wife_mind::snapshot::BeatMode;
use wife_mind::thinking::{quiet_reason, QuietReasonRequest};

use crate::mind_loop::continuous_mind::{
    ContinuousMind, InputKind, ProactiveTurnRequest, UserInputOptions,
};
use crate::mind_loop::proactive_arbiter::{WakeCandidate, WakeSource, WakeVerdict};
use crate::mind_loop::subconscious::SubconsciousAttention;
use crate::models::traits::VocalEventKind;
use crate::outputs::voice::companionship_beds::is_clinging_breath_pose;
use crate::senses::cerebellum::VocalBurstEvalInput;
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
                        let now = unix_now();
                        let local_hour = cm.local_hour_at(now);
                        let source = if work.req.reason == "first_meet" {
                            WakeSource::FirstMeet
                        } else if work.req.reason == "due_thread" {
                            WakeSource::DueThread
                        } else {
                            WakeSource::Subconscious
                        };
                        let mut candidate =
                            WakeCandidate::new(source, work.req.trigger_note, 0.75);
                        candidate.reason = work.req.reason;
                        candidate.beat_mode = work.req.beat_mode;
                        candidate.attach_camera = work.req.attach_camera;
                        candidate.attach_screen = work.req.attach_screen;
                        candidate.route = work.req.route;
                        candidate.voice = work.req.voice;
                        candidate.pending_care = work.req.pending_care;
                        candidate.due_thread_id = work.req.due_thread_id;
                        candidate.expected_owner = Some(work.owner);
                        if cm
                            .proactive_arbiter()
                            .try_dispatch(&cm, candidate, local_hour, now)
                            == WakeVerdict::Approved
                        {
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
                cm.output_bus().post(OutputEvent::Notify {
                    notice: "voiceprint_enrolled".into(),
                    payload: json!({
                        "kind": "voiceprint_enrolled",
                        "slot_index": slot_index,
                        "sample_count": sample_count,
                        "character_id": owned.owner.character_id,
                    }),
                });
            }
            return;
        }
        SensoryPulse::ThirdPersonVisual { .. }
        | SensoryPulse::ThirdPersonAudio { .. }
        | SensoryPulse::CameraFrame {
            third_person_detected: true,
            ..
        }
        | SensoryPulse::CameraGlance {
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
                let trigger_note = snap.third_person_trigger_note();
                let phase = cm.mind_phase();
                let tts_speaking = cm.voice_out().is_speaking();
                let directive = cm
                    .cerebellum()
                    .evaluate_third_person(phase, tts_speaking, now);
                let should_replan = cm.apply_continuous_directive(directive, &reason);
                if (should_replan || snap.should_wake_conscious()) && owned.owner.is_current() {
                    proactive_slot.push(PendingProactive {
                        owner: Arc::clone(&owned.owner),
                        req: ProactiveTurnRequest {
                            beat_mode: BeatMode::Silent,
                            trigger_note,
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
        let directive = cm.cerebellum().evaluate_vocal_burst(VocalBurstEvalInput {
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
            let post_interrupt_now = unix_now();
            let has_interrupted_unsaid = cm
                .world()
                .get_sense_value(wife_mind::slots::SenseSlotId::InterruptedUnsaid, post_interrupt_now)
                .is_some();
            let beat_mode = if snap.privacy_guarded {
                BeatMode::Silent
            } else if directive.should_interrupt_audio && has_interrupted_unsaid {
                BeatMode::Continue
            } else {
                BeatMode::Proactive
            };
            let trigger_note = if snap.privacy_guarded {
                snap.third_person_trigger_note()
            } else {
                vocal_burst_trigger_note(kind)
            };
            proactive_slot.push(PendingProactive {
                owner: Arc::clone(&owned.owner),
                req: ProactiveTurnRequest {
                    beat_mode,
                    trigger_note,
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
        let (reason, trigger_note) = if snap.privacy_guarded && !snap.third_person_reason.is_empty() {
            (
                snap.third_person_reason.clone(),
                snap.third_person_trigger_note(),
            )
        } else if let Some(hit) = snap.last_proust_hit.clone() {
            let note = crate::mind_loop::subconscious::localize_memory_flash_trigger(&hit);
            (format!("memory_flash: {hit}"), note)
        } else {
            (pulse_reason(&owned.pulse), pulse_trigger_note(&owned.pulse))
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
                trigger_note,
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

pub(crate) fn vocal_burst_trigger_note(kind: VocalEventKind) -> String {
    let her = wife_i18n::global().her();
    let event_key = match kind {
        VocalEventKind::Laugh => PromptKey::VocalLaugh,
        VocalEventKind::Chuckle => PromptKey::VocalChuckle,
        VocalEventKind::Sigh => PromptKey::VocalSigh,
        VocalEventKind::LongSigh => PromptKey::VocalLongSigh,
        VocalEventKind::Cough => PromptKey::VocalCough,
        VocalEventKind::Sneeze => PromptKey::VocalSneeze,
        VocalEventKind::Sob => PromptKey::VocalSob,
        VocalEventKind::Sniff => PromptKey::VocalSniff,
        VocalEventKind::ThroatClear => PromptKey::VocalThroatClear,
        VocalEventKind::Yawn => PromptKey::VocalYawn,
        VocalEventKind::Gasp => PromptKey::VocalGasp,
    };
    let event_ja = her.text(event_key);
    her.fmt_proactive_trigger_kind_vocal_burst(event_ja.as_str())
        .into_string()
}

pub(crate) fn pulse_trigger_note(pulse: &SensoryPulse) -> String {
    let her = wife_i18n::global().her();
    match pulse {
        SensoryPulse::CameraFrame {
            third_person_detected: true,
            ..
        }
        | SensoryPulse::CameraGlance {
            third_person_detected: true,
            ..
        }
        | SensoryPulse::ThirdPersonVisual { .. } => her
            .text(PromptKey::ProactiveTriggerKindThirdPersonVisual)
            .into_string(),
        SensoryPulse::ThirdPersonAudio { .. } => her
            .text(PromptKey::ProactiveTriggerKindThirdPersonAudio)
            .into_string(),
        SensoryPulse::CameraFrame { .. } | SensoryPulse::CameraGlance { .. } => her
            .text(PromptKey::ProactiveTriggerKindCameraChange)
            .into_string(),
        SensoryPulse::ScreenFrame { .. } | SensoryPulse::ScreenChanged { .. } => her
            .text(PromptKey::ProactiveTriggerKindScreenChange)
            .into_string(),
        SensoryPulse::GameWorldDelta { .. } => her
            .text(PromptKey::ProactiveTriggerKindGameWorldChange)
            .into_string(),
        SensoryPulse::VocalBurst { kind, .. } => vocal_burst_trigger_note(*kind),
        SensoryPulse::PcAudioGist { .. } => her
            .text(PromptKey::ProactiveTriggerKindPcAudioChange)
            .into_string(),
        SensoryPulse::AmbientShift { .. } => her
            .text(PromptKey::ProactiveTriggerKindAmbientChange)
            .into_string(),
        SensoryPulse::SpatiotemporalChange { .. } => String::new(),
        _ => her
            .text(PromptKey::ProactiveTriggerKindSensorySalience)
            .into_string(),
    }
}

pub(crate) fn localize_manual_wake_trigger(kind: &str, reason: &str) -> String {
    let her = wife_i18n::global().her();
    if kind == "first_meet" {
        return her
            .text(PromptKey::ProactiveTriggerKindFirstMeet)
            .into_string();
    }
    let trimmed = reason.trim();
    if !trimmed.is_empty() && !trimmed.chars().any(|c| c.is_ascii_alphabetic()) {
        return trimmed.to_string();
    }
    her.text(PromptKey::ProactiveTriggerKindManualWake)
        .into_string()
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

struct WakeWorkerConfig {
    name: &'static str,
    initial_enabled: bool,
    tick: Duration,
    max_queue: usize,
}

struct WakeQueueState {
    items: VecDeque<WakeItem>,
    enabled: bool,
    stopped: bool,
}

/// Unified bounded background wake worker shared by `ThinkingScheduler` and `BoundedLoopScheduler`.
/// Preserves queued `WakeItem`s while disabled instead of dropping them before checking `enabled`.
struct WakeWorker {
    mind_loop: Arc<ContinuousMind>,
    max_queue: usize,
    state: Arc<(Mutex<WakeQueueState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl WakeWorker {
    fn start<F>(mind_loop: Arc<ContinuousMind>, cfg: WakeWorkerConfig, mut handler: F) -> Self
    where
        F: FnMut(Option<WakeItem>) + Send + 'static,
    {
        let max_queue = cfg.max_queue.max(1);
        let state = Arc::new((
            Mutex::new(WakeQueueState {
                items: VecDeque::new(),
                enabled: cfg.initial_enabled,
                stopped: false,
            }),
            Condvar::new(),
        ));
        let state_c = Arc::clone(&state);
        let tick = cfg.tick;
        let worker = std::thread::Builder::new()
            .name(cfg.name.into())
            .spawn(move || {
                let (lock, cv) = &*state_c;
                loop {
                    let next_item = {
                        let mut st = lock.lock();
                        let mut deadline = Instant::now() + tick;
                        loop {
                            if st.stopped {
                                return;
                            }
                            if !st.enabled {
                                cv.wait(&mut st);
                                deadline = Instant::now() + tick;
                                continue;
                            }
                            if let Some(item) = st.items.pop_front() {
                                break Some(item);
                            }
                            if Instant::now() >= deadline {
                                break None;
                            }
                            if cv.wait_until(&mut st, deadline).timed_out() {
                                if st.stopped {
                                    return;
                                }
                                if !st.enabled {
                                    deadline = Instant::now() + tick;
                                    continue;
                                }
                                break st.items.pop_front();
                            }
                        }
                    };
                    handler(next_item);
                }
            })
            .ok();

        Self {
            mind_loop,
            max_queue,
            state,
            worker: Mutex::new(worker),
        }
    }

    fn set_enabled(&self, enabled: bool) {
        let mut st = self.state.0.lock();
        if st.stopped || st.enabled == enabled {
            return;
        }
        st.enabled = enabled;
        drop(st);
        self.state.1.notify_all();
    }

    fn is_enabled(&self) -> bool {
        self.state.0.lock().enabled
    }

    fn wake(&self, kind: &str, reason: &str, urgent: bool) {
        let owner = self.mind_loop.activation();
        let mut st = self.state.0.lock();
        if st.stopped {
            return;
        }
        if st.items.len() >= self.max_queue {
            st.items.pop_front();
        }
        st.items.push_back(WakeItem {
            owner: Some(owner),
            kind: kind.to_string(),
            reason: reason.to_string(),
            urgent,
        });
        let notify = st.enabled;
        drop(st);
        if notify {
            self.state.1.notify_one();
        }
    }

    fn stop(&self) {
        {
            let mut st = self.state.0.lock();
            st.stopped = true;
            st.enabled = false;
        }
        self.state.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
    }
}

impl Drop for WakeWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Persisted `wife.db` kv timestamp of the most recent autonomous `her_life` errand trigger.
pub const HER_LIFE_LAST_ERRAND_KV: &str = "her_life_last_errand_at";
/// Minimum idle silence window (seconds) before triggering an organic `her_life` errand at PC.
pub const HER_LIFE_IDLE_MIN_SECS: f64 = 180.0;
/// Minimum idle silence window (seconds) when user is explicitly away/busy or inactive.
pub const HER_LIFE_AWAY_MIN_SECS: f64 = 60.0;
/// Persisted cooldown (seconds) between autonomous `her_life` errand ticks.
pub const HER_LIFE_COOLDOWN_SECS: f64 = 900.0;

/// Persisted `wife.db` kv timestamp of the most recent `SpontaneousTease` proactive trigger.
pub const SPONTANEOUS_TEASE_LAST_AT_KV: &str = "spontaneous_tease_last_at";
/// Persisted cooldown (seconds) between `SpontaneousTease` proactive dispatches.
pub const SPONTANEOUS_TEASE_COOLDOWN_SECS: f64 = 600.0;
/// Arousal threshold for organic her-initiated proactive teasing (`WakeSource::SpontaneousTease`).
pub const SPONTANEOUS_TEASE_AROUSED_THRESHOLD: f64 = 0.42;
/// Afterglow threshold for clinging/evening proactive teasing (`WakeSource::SpontaneousTease`).
pub const SPONTANEOUS_TEASE_AFTERGLOW_THRESHOLD: f64 = 0.30;

/// Nudges spontaneous arousal using live `effective_stage` (honoring `relationship_stage_override`)
/// and dispatches `WakeSource::SpontaneousTease` through `ProactiveArbiter` whenever arousal or
/// evening/clinging afterglow crosses threshold and the persisted cooldown has elapsed.
pub fn try_trigger_spontaneous_tease(mind_w: &ContinuousMind, now: f64) -> WakeVerdict {
    if mind_w.is_busy() {
        return WakeVerdict::Rejected("mind_busy");
    }
    let (owner, active) = mind_w.active_snapshot();
    if !owner.is_current() {
        return WakeVerdict::Rejected("stale_activation_owner");
    }
    let eff = mind_w.policy_authority().snapshot();
    let rel = RelationshipState::load(&active.db);
    let stage = rel.effective_stage(eff.preferences.relationship_stage_override);
    let tz_offset = active.tz.local_minus_utc();

    let cur_vals = active
        .emotions
        .values_for_stage_with_tz(stage, Some(now), tz_offset);
    let not_upset = cur_vals
        .get(FeelingId::Angry.as_str())
        .copied()
        .unwrap_or(0.0)
        < 0.25
        && cur_vals
            .get(FeelingId::Aggrieved.as_str())
            .copied()
            .unwrap_or(0.0)
            < 0.25;
    let pose_clinging = is_clinging_breath_pose(&mind_w.clinging_breath_context().pose);
    let clinging = not_upset && (pose_clinging || rel.is_climate_warm(now));
    let mind_aroused = active
        .emotions
        .spontaneous_arousal_nudge(&SpontaneousArousalRequest {
            stage,
            clinging,
            is_auto_turn: true,
            now: Some(now),
            tz_offset_secs: Some(tz_offset),
            allows: None,
        });
    let live_aroused = f64::from(
        mind_w.affective().snapshot()[crate::mind_loop::affective_kernel::DIM_AROUSED],
    );
    let aroused = mind_aroused.max(live_aroused);

    let mut somatic = SomaticState::load(&active.db);
    somatic.decay_with_tz(now, tz_offset);
    let afterglow = somatic.afterglow.clamp(0.0, 1.0);
    let local_hour = mind_w.local_hour_at(now);
    let evening_or_night = local_hour >= 19 || local_hour < 5;
    let quiet_gap = (now - mind_w.last_turn_at()) >= 60.0;
    let afterglow_ready = afterglow >= SPONTANEOUS_TEASE_AFTERGLOW_THRESHOLD
        && (evening_or_night || quiet_gap || clinging);
    if aroused < SPONTANEOUS_TEASE_AROUSED_THRESHOLD && !afterglow_ready {
        return WakeVerdict::Rejected("arousal_below_threshold");
    }

    let last_tease_at = active
        .db
        .get_kv(SPONTANEOUS_TEASE_LAST_AT_KV)
        .and_then(|v| v.as_f64())
        .unwrap_or(f64::NEG_INFINITY);
    if (now - last_tease_at) < SPONTANEOUS_TEASE_COOLDOWN_SECS {
        return WakeVerdict::Rejected("spontaneous_tease_cooldown");
    }

    let her = wife_i18n::global().her();
    let trigger_key = if mind_w.world().third_person_present(now) {
        PromptKey::ProactiveTriggerKindSecretHeadphoneTease
    } else if aroused >= SPONTANEOUS_TEASE_AROUSED_THRESHOLD {
        PromptKey::ProactiveTriggerKindSpontaneousArousalTease
    } else {
        PromptKey::ProactiveTriggerKindAfterglowClingingTease
    };
    let trigger_text = her.text(trigger_key).into_string();
    let salience = aroused.max(afterglow).clamp(0.50, 0.98) as f32;
    let mut candidate = WakeCandidate::new(WakeSource::SpontaneousTease, trigger_text, salience);
    candidate.expected_owner = Some(Arc::clone(&owner));
    let verdict = mind_w
        .proactive_arbiter()
        .try_dispatch(mind_w, candidate, local_hour, now);
    if verdict == WakeVerdict::Approved && owner.commit().is_ok() {
        active
            .db
            .set_kv(SPONTANEOUS_TEASE_LAST_AT_KV, &json!(now));
    }
    verdict
}

/// Persisted `wife.db` kv timestamp of the most recent organic `quiet_reason` proactive call-out.
pub const QUIET_REASON_LAST_AT_KV: &str = "quiet_reason_last_at";
/// Persisted cooldown (seconds) between `quiet_reason` proactive call-outs.
pub const QUIET_REASON_COOLDOWN_SECS: f64 = 900.0;

/// Evaluates `wife_mind::thinking::quiet_reason` (prolonged absence, longing, meal/late-night)
/// and dispatches a pure-JA proactive call-out strictly through `ProactiveArbiter`.
pub fn try_trigger_quiet_reason(mind_w: &ContinuousMind, now: f64) -> WakeVerdict {
    if mind_w.is_busy() {
        return WakeVerdict::Rejected("mind_busy");
    }
    let (owner, active) = mind_w.active_snapshot();
    if !owner.is_current() {
        return WakeVerdict::Rejected("stale_activation_owner");
    }
    let last_at = active
        .db
        .get_kv(QUIET_REASON_LAST_AT_KV)
        .and_then(|v| v.as_f64())
        .unwrap_or(f64::NEG_INFINITY);
    if (now - last_at) < QUIET_REASON_COOLDOWN_SECS {
        return WakeVerdict::Rejected("quiet_reason_cooldown");
    }

    let eff = mind_w.policy_authority().snapshot();
    let rel = RelationshipState::load(&active.db);
    let stage = rel.effective_stage(eff.preferences.relationship_stage_override);
    let tz_offset = active.tz.local_minus_utc();
    let mood: BTreeMap<String, String> = active
        .emotions
        .mood_for_stage_with_tz(stage, Some(now), tz_offset)
        .into_iter()
        .collect();
    let world = mind_w.world();
    let activity = world.active_user_state();
    let away = activity == "away" || !world.is_user_active(now);
    let quiet = (now - mind_w.last_turn_at()).max(0.0);
    let idle = wife_mind::thinking::idle_seconds();
    let mobile = mind_w.current_route().is_mobile();

    let (reason, _late_night) = quiet_reason(&QuietReasonRequest {
        db: &active.db,
        policy: &eff,
        threads: &active.threads,
        now,
        tz: active.tz,
        activity: &activity,
        idle,
        quiet,
        mood: &mood,
        away,
        mobile,
    });
    if reason.trim().is_empty() {
        return WakeVerdict::Rejected("no_quiet_reason");
    }

    let local_hour = mind_w.local_hour_at(now);
    let mut candidate = WakeCandidate::new(WakeSource::ThinkingScheduler, reason, 0.72);
    candidate.reason = "quiet_reason".into();
    candidate.expected_owner = Some(Arc::clone(&owner));
    let verdict = mind_w
        .proactive_arbiter()
        .try_dispatch(mind_w, candidate, local_hour, now);
    if verdict == WakeVerdict::Approved && owner.commit().is_ok() {
        active.db.set_kv(QUIET_REASON_LAST_AT_KV, &json!(now));
    }
    verdict
}

/// Evaluates organic idle/away/busy `her_life` autonomy and runs
/// `ContinuousMind::run_autonomous_errand_tick` when all live policy, privacy,
/// sleep-companion, quiet-gap, and persisted DB cooldown gates pass.
///
/// Returns `Some(prompt_desc)` when triggered, or `None` when suppressed.
pub fn try_trigger_organic_her_life_errand(
    mind_w: &ContinuousMind,
    now: f64,
) -> Option<String> {
    if mind_w.is_busy() {
        return None;
    }
    let (owner, active) = mind_w.active_snapshot();
    if !owner.is_current() {
        return None;
    }
    let eff = mind_w.policy_authority().snapshot();
    let policy = &eff.preferences;
    if !policy.her_life_enabled {
        return None;
    }
    let local_hour = mind_w.local_hour_at(now);
    if policy.is_dnd_at(local_hour) {
        return None;
    }
    let world = mind_w.world();
    if world.third_person_present(now) {
        return None;
    }
    if world
        .get_sense_value(wife_mind::slots::SenseSlotId::SleepCompanion, now)
        .is_some()
    {
        return None;
    }
    let user_state = world.active_user_state();
    let is_away_or_busy =
        matches!(user_state.as_str(), "away" | "busy") || !world.is_user_active(now);
    let quiet_secs = now - mind_w.last_turn_at();
    let idle_ready = if is_away_or_busy {
        quiet_secs >= HER_LIFE_AWAY_MIN_SECS
    } else {
        quiet_secs >= HER_LIFE_IDLE_MIN_SECS
    };
    if !idle_ready {
        return None;
    }
    let last_errand_at = active
        .db
        .get_kv(HER_LIFE_LAST_ERRAND_KV)
        .and_then(|v| v.as_f64())
        .unwrap_or(f64::NEG_INFINITY);
    if (now - last_errand_at) < HER_LIFE_COOLDOWN_SECS {
        return None;
    }
    if owner.commit().is_err() {
        return None;
    }
    active.db.set_kv(HER_LIFE_LAST_ERRAND_KV, &json!(now));
    let reason_tag = match user_state.as_str() {
        "away" => life::OWN_TIME_AWAY,
        "busy" => life::OWN_TIME_BUSY,
        _ => life::OWN_TIME,
    };
    let prompt_desc = format!(
        "[{reason_tag}] user_state={} quiet_secs={}",
        life::his_state(&user_state),
        quiet_secs.max(0.0) as u64
    );
    mind_w.run_autonomous_errand_tick(&prompt_desc, now);
    Some(prompt_desc)
}

/// Real bounded proactive/thinking scheduler responding to `wake(kind, reason, urgent)`,
/// bedtime checks, and periodic inner life.
pub struct ThinkingScheduler {
    worker: WakeWorker,
}

impl ThinkingScheduler {
    pub fn start(mind_loop: Arc<ContinuousMind>, initial_enabled: bool) -> Self {
        let mind_w = Arc::clone(&mind_loop);
        let mut last_bedtime = 0.0f64;
        let mut last_arousal_tick = 0.0f64;
        let worker = WakeWorker::start(
            mind_loop,
            WakeWorkerConfig {
                name: "wife-thinking-scheduler",
                initial_enabled,
                tick: Duration::from_secs(15),
                max_queue: 16,
            },
            move |item| {
                let now = unix_now();
                if now - last_bedtime >= 30.0 {
                    last_bedtime = now;
                    let _ = mind_w.bedtime_tick(now);
                }
                if let Some(wake) = item {
                    if wake.owner.as_ref().is_some_and(|o| !o.is_current()) {
                        return;
                    }
                    if wake.urgent || !mind_w.is_busy() {
                        let source = if wake.kind == "first_meet" {
                            WakeSource::FirstMeet
                        } else {
                            WakeSource::ThinkingScheduler
                        };
                        let trigger = localize_manual_wake_trigger(&wake.kind, &wake.reason);
                        let mut candidate = WakeCandidate::new(source, trigger, 0.80);
                        candidate.reason = wake.kind;
                        candidate.beat_mode = BeatMode::Proactive;
                        candidate.expected_owner = wake.owner;
                        let local_hour = mind_w.local_hour_at(now);
                        let _ = mind_w
                            .proactive_arbiter()
                            .try_dispatch(&mind_w, candidate, local_hour, now);
                    }
                } else {
                    // Check due threads / pinned care / organic her_life errands when idle.
                    // ALL proactive speaks flow strictly through `ProactiveArbiter` (enforcing DND even on DueThread!).
                    let (owner, active) = mind_w.active_snapshot();
                    let local_hour = mind_w.local_hour_at(now);
                    if !mind_w.is_busy()
                        && mind_w
                            .proactive_arbiter()
                            .dispatch_pending(&mind_w, local_hour, now)
                            > 0
                    {
                        return;
                    }
                    if !mind_w.is_busy() && now - mind_w.last_turn_at() >= 60.0 {
                        let due = active.threads.due(Some(now), true);
                        if let Some(th) = due.first() {
                            let note = life::due_trigger(th);
                            let mut candidate =
                                WakeCandidate::new(WakeSource::DueThread, note, 0.85);
                            candidate.reason = "due_thread".into();
                            candidate.due_thread_id = Some(th.id);
                            candidate.expected_owner = Some(Arc::clone(&owner));
                            let _ = mind_w.proactive_arbiter().try_dispatch(
                                &mind_w,
                                candidate,
                                local_hour,
                                now,
                            );
                        } else {
                            let tz_offset = active.tz.local_minus_utc();
                            if let Some(care) = daily_slices::peek_pending_care_followup(
                                &active.db,
                                now,
                                tz_offset,
                                2700,
                            ) {
                                let mut candidate = WakeCandidate::new(
                                    WakeSource::ThinkingScheduler,
                                    care.text.clone(),
                                    0.78,
                                );
                                candidate.reason = "pinned_care".into();
                                candidate.pending_care = Some(care);
                                candidate.expected_owner = Some(Arc::clone(&owner));
                                let _ = mind_w.proactive_arbiter().try_dispatch(
                                    &mind_w,
                                    candidate,
                                    local_hour,
                                    now,
                                );
                            } else if now - last_arousal_tick >= 120.0
                                && {
                                    last_arousal_tick = now;
                                    try_trigger_spontaneous_tease(&mind_w, now)
                                        == WakeVerdict::Approved
                                }
                            {
                                // Organic her-initiated proactive teasing dispatched through ProactiveArbiter.
                            } else if try_trigger_quiet_reason(&mind_w, now)
                                == WakeVerdict::Approved
                            {
                                // Organic absence/meal/late-night quiet_reason call-out dispatched.
                            } else if try_trigger_organic_her_life_errand(&mind_w, now).is_some() {
                                // Autonomous `her_life` idle/away/busy errand tick executed
                                // (and forwarded any `share == true` result via ProactiveArbiter).
                            } else {
                                let selection = mind_w.evaluate_proactive_attention(now);
                                if selection.proactive_wake.should_wake {
                                    let wake = selection.proactive_wake;
                                    let mut candidate = WakeCandidate::new(
                                        WakeSource::ExternalAttention,
                                        wake.trigger_note,
                                        wake.salience,
                                    );
                                    candidate.beat_mode = wake.beat_mode;
                                    candidate.reason = wake.reason;
                                    candidate.attach_camera = wake.attach_camera;
                                    candidate.attach_screen = wake.attach_screen;
                                    candidate.voice = wake.beat_mode != BeatMode::Silent;
                                    candidate.expected_owner = Some(owner);
                                    let _ = mind_w.proactive_arbiter().try_dispatch(
                                        &mind_w,
                                        candidate,
                                        local_hour,
                                        now,
                                    );
                                }
                            }
                        }
                    }
                }
            },
        );
        Self { worker }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.worker.set_enabled(enabled);
    }

    pub fn is_enabled(&self) -> bool {
        self.worker.is_enabled()
    }

    pub fn wake(&self, kind: &str, reason: &str, urgent: bool) {
        self.worker.wake(kind, reason, urgent);
    }

    pub fn stop(&self) {
        self.worker.stop();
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
                    let _ = mind_loop.run_offline_memory_cycle(now);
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
    use crate::models::rgb_frame::RgbFrame;
    use crate::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
    use chrono::FixedOffset;
    use wife_core::output_bus::OutputBus;
    use wife_core::character::Character;
    use wife_mind::brain::{AuxRequest, BrainClient, Mind, TurnRequest};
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
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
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
            policy: Arc::new(wife_mind::policy::PolicyAuthority::default()),
            memory: Arc::new(Memory::new(Arc::clone(&db), None, true)),
            emotions: Arc::new(Emotions::new(
                Arc::clone(&db),
                Arc::new(|| false),
                Arc::new(Leanings::default),
            )),
            threads: Arc::new(Threads::new(db, 0)),
            tz,
        });
        let bus = OutputBus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            output_bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: None,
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

    struct BlockingTurnBrain {
        started: Arc<(Mutex<bool>, Condvar)>,
        saw_cancel: Arc<AtomicBool>,
    }

    impl BrainClient for BlockingTurnBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            cancel: &AtomicBool,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            {
                let mut started = self.started.0.lock();
                *started = true;
            }
            self.started.1.notify_all();
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if cancel.load(Ordering::Acquire) {
                    self.saw_cancel.store(true, Ordering::Release);
                    return Err("cancelled".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    fn make_test_cm(
        label: &str,
        brain: Arc<dyn BrainClient>,
        rt_handle: tokio::runtime::Handle,
    ) -> (Arc<ContinuousMind>, OutputBus, std::path::PathBuf) {
        let tmp = std::env::temp_dir().join(format!(
            "wife_sched_{label}_{}_{}",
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
            policy: Arc::new(wife_mind::policy::PolicyAuthority::default()),
            memory: Arc::new(Memory::new(Arc::clone(&db), None, true)),
            emotions: Arc::new(Emotions::new(
                Arc::clone(&db),
                Arc::new(|| false),
                Arc::new(Leanings::default),
            )),
            threads: Arc::new(Threads::new(db, 0)),
            tz,
        });
        let bus = OutputBus::new();
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            output_bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: None,
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt_handle.clone(),
        }));
        let cm = Arc::new(ContinuousMind::with_client(
            mind,
            brain,
            voice_out,
            bus.clone(),
            rt_handle,
        ));
        (cm, bus, tmp)
    }

    #[test]
    fn camera_glance_third_person_fast_path_interrupts_active_turn_immediately() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let started = Arc::new((Mutex::new(false), Condvar::new()));
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let brain: Arc<dyn BrainClient> = Arc::new(BlockingTurnBrain {
            started: Arc::clone(&started),
            saw_cancel: Arc::clone(&saw_cancel),
        });
        let (cm, bus, tmp) = make_test_cm("glance_tp", brain, rt.handle().clone());

        let cm_turn = Arc::clone(&cm);
        let turn_handle = std::thread::spawn(move || {
            let _ = cm_turn.handle_user_input("hello", UserInputOptions::default());
        });
        {
            let mut s = started.0.lock();
            if !*s {
                let _ = started.1.wait_for(&mut s, Duration::from_secs(2));
            }
            assert!(*s, "active turn never started streaming");
        }

        let owner = cm.activation();
        let sub = cm.subconscious();
        let proactive_slot = CoalescedProactiveSlot::default();
        let (absorb_tx, mut absorb_rx) = mpsc::channel::<OwnedPulse>(8);
        let now = unix_now();
        let owned = OwnedPulse {
            owner: Arc::clone(&owner),
            pulse: SensoryPulse::CameraGlance {
                description: "second person walked behind desk".into(),
                third_person_detected: true,
                at: now,
            },
        };
        handle_pulse_nonblocking(sub, &cm, owned, &proactive_slot, &absorb_tx);

        turn_handle.join().unwrap();
        assert!(
            saw_cancel.load(Ordering::Acquire),
            "CameraGlance third-person fast path must interrupt active turn immediately"
        );
        assert!(
            absorb_rx.try_recv().is_err(),
            "CameraGlance third-person must stay on fast path and not fall through to absorb_tx"
        );
        assert!(sub.snapshot().privacy_guarded);
        assert!(cm.world().third_person_present(now));
        let replan = proactive_slot
            .take()
            .expect("CameraGlance third-person must enqueue silent replan");
        assert_eq!(replan.req.beat_mode, BeatMode::Silent);
        assert!(!replan.req.voice);

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wake_worker_preserves_queued_items_while_disabled_until_enabled() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let brain: Arc<dyn BrainClient> = Arc::new(DummyBrain);
        let (cm, bus, tmp) = make_test_cm("wake_worker", brain, rt.handle().clone());

        let delivered = Arc::new((Mutex::new(Vec::<(String, String)>::new()), Condvar::new()));
        let delivered_c = Arc::clone(&delivered);
        let worker = WakeWorker::start(
            Arc::clone(&cm),
            WakeWorkerConfig {
                name: "wife-test-wake-worker",
                initial_enabled: false,
                tick: Duration::from_secs(60),
                max_queue: 2,
            },
            move |item| {
                if let Some(w) = item {
                    let mut list = delivered_c.0.lock();
                    list.push((w.kind, w.reason));
                    delivered_c.1.notify_all();
                }
            },
        );

        assert!(!worker.is_enabled());
        // Queue three items while disabled (max_queue=2 evicts oldest, preserves newest two).
        worker.wake("evicted", "old", false);
        worker.wake("first_meet", "greeting", true);
        worker.wake("followup", "check", false);

        // Give worker thread time to prove it neither runs nor drops items while disabled.
        std::thread::sleep(Duration::from_millis(60));
        assert!(delivered.0.lock().is_empty());

        // Enable worker and verify preserved FIFO delivery.
        worker.set_enabled(true);
        assert!(worker.is_enabled());
        {
            let mut list = delivered.0.lock();
            let deadline = Instant::now() + Duration::from_secs(2);
            while list.len() < 2 {
                if delivered.1.wait_until(&mut list, deadline).timed_out() {
                    break;
                }
            }
            assert_eq!(
                *list,
                vec![
                    ("first_meet".to_string(), "greeting".to_string()),
                    ("followup".to_string(), "check".to_string()),
                ]
            );
        }

        worker.stop();
        assert!(!worker.is_enabled());
        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn spontaneous_tease_triggers_via_nudge_stage_override_and_secret_headphone_near_bystanders() {
        use std::sync::atomic::AtomicUsize;
        use wife_mind::policy::{CharacterPolicyOverrides, PreferenceRow, Settings, SettingsState};
        use wife_mind::slots::{EarbudStateKind, SenseSlotId, SlotValue};

        struct CountingProactiveBrain {
            turns: Arc<AtomicUsize>,
        }
        impl BrainClient for CountingProactiveBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_chunk: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                self.turns.fetch_add(1, Ordering::SeqCst);
                on_chunk(
                    r#"{"interpretation":"alone together at night","inner_thought":"wanting to tease him","body":{"tone":"aroused","mood":"aroused"},"voice":"hey come closer"}"#,
                );
                Ok(())
            }
            fn adapter_call(
                &self,
                _req: &AuxRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
            fn base_call(
                &self,
                _req: &AuxRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let turns = Arc::new(AtomicUsize::new(0));
        let brain: Arc<dyn BrainClient> = Arc::new(CountingProactiveBrain {
            turns: Arc::clone(&turns),
        });
        let (cm, bus, tmp) = make_test_cm("spont_tease", brain, rt.handle().clone());

        // Override relationship stage to 2 on a fresh stage=0 DB and enable proactive wakes.
        let pref_row = PreferenceRow {
            id: 1,
            kind: "preference".into(),
            content: "stage2".into(),
            her_text: String::new(),
            active: true,
            settings: Some(
                Settings::parse(json!({
                    "proactive_enabled": true,
                    "relationship_stage_override": 2
                }))
                .unwrap(),
            ),
            proposal: None,
            source_ids: vec![],
            settings_state: SettingsState::Ready,
            settings_at: None,
            created_at: 1.0,
            source_event_id: None,
        };
        cm.policy_authority()
            .update_overrides(CharacterPolicyOverrides::from_rows(vec![pref_row]));

        // Pick an upcoming evening UTC timestamp (22:00 UTC >= unix_now) so wall-clock proactive
        // turn commits stay monotonic with `t0`.
        let now_i = unix_now().ceil() as i64;
        let day_start = now_i - now_i.rem_euclid(86_400);
        let candidate_22 = day_start + 22 * 3600;
        let t0 = if candidate_22 > now_i + 60 {
            candidate_22 as f64
        } else {
            (candidate_22 + 86_400) as f64
        };
        assert_eq!(RelationshipState::load(&cm.active_mind().db).stage, 0);

        // Repeated organic ticks build arousal above 0.42 and dispatch SpontaneousTease.
        let mut fired_at = None;
        for step in 0..6 {
            let ts = t0 + (step as f64) * 30.0;
            if try_trigger_spontaneous_tease(&cm, ts) == WakeVerdict::Approved {
                fired_at = Some(ts);
                break;
            }
        }
        let fired = fired_at.expect("spontaneous_arousal_nudge must trigger SpontaneousTease organically");
        assert_eq!(turns.load(Ordering::SeqCst), 1);

        // Persisted 600s cooldown blocks immediate re-trigger.
        assert_eq!(
            try_trigger_spontaneous_tease(&cm, fired + 120.0),
            WakeVerdict::Rejected("spontaneous_tease_cooldown")
        );

        // After cooldown with third person present: speaker-out is blocked, Earbud::Connected allows S3 tease!
        let later = fired + SPONTANEOUS_TEASE_COOLDOWN_SECS + 10.0;
        cm.world().mark_third_person_present(120.0, later);
        assert_eq!(
            try_trigger_spontaneous_tease(&cm, later + 5.0),
            WakeVerdict::Rejected("third_person_privacy")
        );
        cm.world().set_sense_power(
            SenseSlotId::Earbud,
            wife_mind::slots::SlotPowerState::On,
        );
        cm.world().set_sense_value(
            SenseSlotId::Earbud,
            SlotValue::Earbud(EarbudStateKind::Connected),
            unix_now(),
        );
        assert_eq!(
            try_trigger_spontaneous_tease(&cm, later + 10.0),
            WakeVerdict::Approved
        );
        assert_eq!(turns.load(Ordering::SeqCst), 2);

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn day1_stage0_spontaneous_tease_and_quiet_reason_emit_pure_ja_triggers() {
        use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
        use wife_mind::slots::SenseSlotId;
        use wife_mind::slots::SlotValue;

        struct RecordingBrain {
            prompts: Arc<Mutex<Vec<String>>>,
        }
        impl BrainClient for RecordingBrain {
            fn stream_turn(
                &self,
                req: &TurnRequest,
                _cancel: &AtomicBool,
                on_chunk: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                let joined = req
                    .messages()
                    .iter()
                    .map(|(_, c)| c.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                self.prompts.lock().push(joined);
                on_chunk(
                    r#"{"interpretation":"alone at night","inner_thought":"missing him","body":{"tone":"aroused","mood":"aroused"},"voice":"hey"}"#,
                );
                Ok(())
            }
            fn adapter_call(
                &self,
                _req: &AuxRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
            fn base_call(
                &self,
                _req: &AuxRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let brain: Arc<dyn BrainClient> = Arc::new(RecordingBrain {
            prompts: Arc::clone(&prompts),
        });
        let (cm, bus, tmp) = make_test_cm("day1_ja_triggers", brain, rt.handle().clone());

        // Zero affinity grind: raw stage == 0 with NO stage override must still trigger SpontaneousTease!
        assert_eq!(RelationshipState::load(&cm.active_mind().db).stage, 0);
        let now_i = unix_now().ceil() as i64;
        let day_start = now_i - now_i.rem_euclid(86_400);
        let candidate_22 = day_start + 22 * 3600;
        let t0 = if candidate_22 > now_i + 60 {
            candidate_22 as f64
        } else {
            (candidate_22 + 86_400) as f64
        };
        let mut fired_at = None;
        for step in 0..6 {
            let ts = t0 + (step as f64) * 30.0;
            if try_trigger_spontaneous_tease(&cm, ts) == WakeVerdict::Approved {
                fired_at = Some(ts);
                break;
            }
        }
        let fired = fired_at.expect("Day-1 stage 0 must trigger SpontaneousTease without grind");
        match cm.world().get_sense_value(SenseSlotId::ProactiveTrigger, fired + 1.0) {
            Some(SlotValue::ProactiveTrigger { reason }) => {
                assert!(!reason.is_empty());
                assert!(
                    !reason.contains("spontaneous_arousal_tease")
                        && !reason.contains("secret_headphone_tease")
                        && !reason.contains("afterglow_clinging_tease"),
                    "ProactiveTrigger must be pure JA, got: {reason}"
                );
                assert!(reason.chars().all(|c| !c.is_ascii_alphabetic()), "zero ASCII letters in trigger: {reason}");
            }
            other => panic!("expected ProactiveTrigger slot, got {other:?}"),
        }

        // Now wire quiet_reason absence calling: after quiet absence > 30m with longing,
        // try_trigger_quiet_reason fires a pure-JA call-out through ProactiveArbiter!
        let quiet_ts = fired + 2400.0;
        cm.active_mind()
            .emotions
            .on_event(&wife_mind::emotions::EmotionEvent {
                kind: "user",
                event_id: None,
                now: Some(quiet_ts - 8.0 * 3600.0),
                stage_override: None,
                allows: None,
            });
        cm.world().set_active_user_state("away");
        cm.world().record_user_activity(false, quiet_ts - 2400.0);
        let verdict = try_trigger_quiet_reason(&cm, quiet_ts);
        assert_eq!(
            verdict,
            WakeVerdict::Approved,
            "prolonged quiet absence must trigger quiet_reason through ProactiveArbiter"
        );
        match cm.world().get_sense_value(SenseSlotId::ProactiveTrigger, quiet_ts + 1.0) {
            Some(SlotValue::ProactiveTrigger { reason }) => {
                assert!(!reason.is_empty());
                assert!(
                    !reason.contains("quiet_mins") && !reason.contains("feeling:"),
                    "quiet_reason ProactiveTrigger must be pure JA, got: {reason}"
                );
                assert!(reason.chars().any(|c| !c.is_ascii()), "must be Japanese: {reason}");
            }
            other => panic!("expected quiet_reason ProactiveTrigger slot, got {other:?}"),
        }

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn r11_all_proactive_trigger_paths_emit_pure_ja_zero_ascii_letters() {
        use wife_mind::slots::{SenseSlotId, SlotValue};
        use crate::mind_loop::affective_kernel::AffectiveKernel;
        use crate::mind_loop::external_attention::{AttentionSelectRequest, ExternalAttention};
        use crate::mind_loop::subconscious::{
            localize_memory_flash_trigger, SubconsciousAttention,
        };
        use crate::senses::spatiotemporal::{SenseDomain, SpatiotemporalKind};
        use crate::senses::world_state::{LiveWorld, SensoryPulse};

        let her = wife_i18n::global().her();
        let assert_pure_ja_trigger = |label: &str, trigger: &str| {
            assert!(!trigger.is_empty(), "{label}: trigger must not be empty");
            let rendered = her.fmt_slot_proactive_trigger(trigger).into_string();
            assert!(
                !rendered.chars().any(|c| c.is_ascii_alphabetic()),
                "{label}: rendered ProactiveTrigger leaked ASCII letters: {rendered}"
            );
            assert!(
                rendered.chars().any(|c| !c.is_ascii()),
                "{label}: rendered ProactiveTrigger must contain Japanese text: {rendered}"
            );
        };

        // 1. CerebellumOverdue (on_overdue_silence callback)
        struct SilentJsonBrain;
        impl BrainClient for SilentJsonBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                on_chunk: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                on_chunk(r#"{"interpretation":"quiet","inner_thought":"watching quietly"}"#);
                Ok(())
            }
            fn adapter_call(
                &self,
                _req: &AuxRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
            fn base_call(
                &self,
                _req: &AuxRequest,
                _cancel: &AtomicBool,
            ) -> std::result::Result<String, String> {
                Ok("{}".into())
            }
        }
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (cm, bus, tmp) = make_test_cm(
            "r11_pure_ja_triggers",
            Arc::new(SilentJsonBrain),
            rt.handle().clone(),
        );
        let on_overdue = cm
            .ticker_live_handles()
            .callbacks
            .on_overdue_silence
            .expect("on_overdue_silence callback wired");
        on_overdue(crate::senses::cerebellum::OverdueSilenceEvent {
            epoch: 1,
            tick_count: 42,
            wait_elapsed_secs: 18.4,
            survival_prob: 0.10,
            overdue_surprise: 0.85,
            gdn_surprise_drift: 0.15,
        });
        let overdue_cand = cm
            .proactive_arbiter()
            .pop_pending()
            .expect("CerebellumOverdue candidate queued");
        assert!(overdue_cand.reason.contains("overdue_silence:18.4s"));
        assert_pure_ja_trigger("CerebellumOverdue", &overdue_cand.trigger_text);

        // 2. VocalBurst (all 11 VocalEventKind variants)
        for kind in [
            VocalEventKind::Laugh,
            VocalEventKind::Chuckle,
            VocalEventKind::Sigh,
            VocalEventKind::LongSigh,
            VocalEventKind::Cough,
            VocalEventKind::Sneeze,
            VocalEventKind::Sob,
            VocalEventKind::Sniff,
            VocalEventKind::ThroatClear,
            VocalEventKind::Yawn,
            VocalEventKind::Gasp,
        ] {
            let note = vocal_burst_trigger_note(kind);
            assert_pure_ja_trigger(&format!("VocalBurst::{kind:?}"), &note);
        }

        // 3. absorb_and_maybe_wake / pulse_trigger_note across all pulse variants
        let sample_frame = Arc::new(crate::models::rgb_frame::RgbFrame {
            width: 2,
            height: 2,
            rgb: Arc::new(vec![0u8; 12]),
        });
        let pulses: Vec<(&str, SensoryPulse, bool)> = vec![
            (
                "CameraFrame",
                SensoryPulse::CameraFrame {
                    frame: Arc::clone(&sample_frame),
                    description: "user leaning back".into(),
                    third_person_detected: false,
                    at: 100.0,
                },
                false,
            ),
            (
                "CameraGlance",
                SensoryPulse::CameraGlance {
                    description: "desk lamp turned off".into(),
                    third_person_detected: false,
                    at: 101.0,
                },
                false,
            ),
            (
                "ScreenFrame",
                SensoryPulse::ScreenFrame {
                    frame: Arc::clone(&sample_frame),
                    process: "code.exe".into(),
                    title: "main.rs".into(),
                    ocr: "error E0308".into(),
                    at: 102.0,
                },
                false,
            ),
            (
                "ScreenChanged",
                SensoryPulse::ScreenChanged {
                    process: "chrome.exe".into(),
                    title: "docs".into(),
                    switched: true,
                    at: 103.0,
                },
                false,
            ),
            (
                "GameWorldDelta",
                SensoryPulse::GameWorldDelta {
                    addon_id: "minecraft".into(),
                    delta: "creeper nearby".into(),
                    at: 104.0,
                },
                false,
            ),
            (
                "VocalBurstPulse",
                SensoryPulse::VocalBurst {
                    description: "cough x2".into(),
                    kind: VocalEventKind::Cough,
                    at: 105.0,
                },
                false,
            ),
            (
                "PcAudioGist",
                SensoryPulse::PcAudioGist {
                    generation: 1,
                    gist: "boss music playing".into(),
                    kind: wife_mind::slots::AudioKind::Music,
                    at: 106.0,
                },
                false,
            ),
            (
                "AmbientShift",
                SensoryPulse::AmbientShift {
                    description: "ambient_detected".into(),
                    at: 107.0,
                },
                false,
            ),
            (
                "ThirdPersonVisual",
                SensoryPulse::ThirdPersonVisual {
                    description: "guest behind desk".into(),
                    at: 108.0,
                },
                false,
            ),
            (
                "ThirdPersonAudio",
                SensoryPulse::ThirdPersonAudio {
                    speaker_cluster: "roommate_1".into(),
                    at: 109.0,
                },
                false,
            ),
            (
                "SpatiotemporalChange",
                SensoryPulse::SpatiotemporalChange {
                    domain: SenseDomain::Screen,
                    kind: SpatiotemporalKind::ScreenStagnation,
                    subject_key: "screen:main".into(),
                    observation: "screen frozen".into(),
                    elapsed_secs: 600.0,
                    salience: 0.80,
                    at: 110.0,
                },
                true,
            ),
            (
                "FallbackSalience",
                SensoryPulse::DesktopWindowDwell {
                    app: "editor.exe".into(),
                    title: "notes".into(),
                    at: 111.0,
                },
                false,
            ),
        ];
        for (label, pulse, expect_empty) in &pulses {
            let note = pulse_trigger_note(pulse);
            if *expect_empty {
                assert!(note.is_empty(), "{label}: expected empty trigger_note, got: {note}");
            } else {
                assert_pure_ja_trigger(label, &note);
            }
        }

        // 4. Memory flash (both ASCII hit fallback and pure-JA hit preservation)
        let ascii_flash = localize_memory_flash_trigger("old vacation photo");
        assert_pure_ja_trigger("MemoryFlash::AsciiFallback", &ascii_flash);
        let ja_sample = her.text(PromptKey::ProactiveTriggerKindMealLunch).into_string();
        let ja_flash = localize_memory_flash_trigger(&ja_sample);
        assert!(ja_flash.contains(&ja_sample));
        assert_pure_ja_trigger("MemoryFlash::PureJa", &ja_flash);

        // 5. ThinkingScheduler manual wake (first_meet, generic ASCII reason, pure-JA reason)
        let fm_note = localize_manual_wake_trigger("first_meet", "first meet greeting");
        assert_pure_ja_trigger("ManualWake::FirstMeet", &fm_note);
        let ascii_manual = localize_manual_wake_trigger("check", "manual ascii reason");
        assert_pure_ja_trigger("ManualWake::AsciiReason", &ascii_manual);
        let ja_manual = localize_manual_wake_trigger("check", &ja_sample);
        assert_eq!(ja_manual, ja_sample);
        assert_pure_ja_trigger("ManualWake::PureJaReason", &ja_manual);

        // 6. ThirdPersonAudio & ThirdPersonVisual through SubconsciousAttention + ExternalAttention
        let world = Arc::new(LiveWorld::new());
        let affective = Arc::new(AffectiveKernel::new(Arc::clone(&world), Arc::new(DummyBrain)));
        let sub = SubconsciousAttention::new(Arc::clone(&world), affective, None, None);
        let attn = ExternalAttention::new(Arc::clone(&world), None, None);
        let t0 = 1_750_000_000.0;

        let s_audio = sub.absorb_pulse(
            &SensoryPulse::ThirdPersonAudio {
                speaker_cluster: "roommate_1".into(),
                at: t0,
            },
            None,
            None,
            t0,
        );
        assert!(s_audio.privacy_guarded);
        assert_eq!(s_audio.third_person_reason, "third_person_voice:roommate_1");
        assert_pure_ja_trigger("ThirdPersonAudio::Subconscious", &s_audio.third_person_trigger_note());

        let mut high_tension_audio = s_audio.clone();
        high_tension_audio.attention_tension = 0.95;
        let slots = world.snapshot_sense_slots();
        let sel_audio = attn.select(&AttentionSelectRequest {
            her: &her,
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &high_tension_audio,
            policy: None,
            local_hour: 14,
            db: None,
            now: t0 + 1.0,
        });
        assert!(sel_audio.proactive_wake.should_wake);
        assert_eq!(sel_audio.proactive_wake.beat_mode, BeatMode::Silent);
        assert_pure_ja_trigger("ThirdPersonAudio::ExternalAttention", &sel_audio.proactive_wake.trigger_note);

        let s_visual = sub.absorb_pulse(
            &SensoryPulse::ThirdPersonVisual {
                description: "someone walked in".into(),
                at: t0 + 2.0,
            },
            None,
            None,
            t0 + 2.0,
        );
        assert_pure_ja_trigger("ThirdPersonVisual::Subconscious", &s_visual.third_person_trigger_note());

        // 7. DueThread trigger (zero "due_thread T{id}:" ASCII prefix leak)
        let thread = wife_mind::threads::ThreadRecord {
            id: 7,
            subject: "plan".into(),
            owner: "her".into(),
            summary: ja_sample.clone(),
            status: "open".into(),
            weight: 1.0,
            follow_up_at: Some(t0),
            follow_up_until: None,
            due_at: Some(t0),
            created_at: t0,
            updated_at: t0,
            asked_at: None,
            source_event_id: None,
            wake: String::new(),
        };
        let due_text = life::due_trigger(&thread);
        let due_rendered = her.fmt_slot_due_thread(&due_text).into_string();
        assert!(
            !due_rendered.chars().any(|c| c.is_ascii_alphabetic()),
            "DueThread rendered slot leaked ASCII letters: {due_rendered}"
        );

        // 8. SleepCompanion snapshot line rendered in ProactiveTrigger
        let sleep_snap = crate::outputs::voice::sleep_ambience_dsp::SleepCompanionSnapshot {
            active: true,
            phase: crate::outputs::voice::sleep_ambience_dsp::SleepCompanionPhase::Phase1,
            elapsed_mins: 5,
            sleep_story_memo: String::new(),
            recent_segments: Vec::new(),
            voice_silenced: false,
        };
        assert_pure_ja_trigger("SleepCompanion", &sleep_snap.format_snapshot_line());

        // 9. Live handle_subconscious_wake with raw ASCII reason writes pure-JA ProactiveTrigger
        let live_now = unix_now();
        cm.subconscious().absorb_pulse(
            &SensoryPulse::ThirdPersonAudio {
                speaker_cluster: "guest_9".into(),
                at: live_now,
            },
            None,
            None,
            live_now,
        );
        cm.subconscious().absorb_pulse(
            &SensoryPulse::VocalBurst {
                description: "cough".into(),
                kind: VocalEventKind::Cough,
                at: live_now + 0.1,
            },
            None,
            None,
            live_now + 0.1,
        );
        let sub_out = cm
            .handle_subconscious_wake("raw_ascii_subconscious_tag")
            .unwrap();
        assert!(sub_out.is_some(), "expected privacy-guarded silent wake to execute");
        if let Some(SlotValue::ProactiveTrigger { reason }) =
            cm.world().get_sense_value(SenseSlotId::ProactiveTrigger, live_now + 1.0)
        {
            assert_pure_ja_trigger("LiveHandleSubconsciousWake", &reason);
        } else {
            panic!("expected stored ProactiveTrigger slot after handle_subconscious_wake");
        }

        bus.stop();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
