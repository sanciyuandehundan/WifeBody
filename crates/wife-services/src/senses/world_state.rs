//! Layer 2a (`senses/world_state`): Shared sensory world state backed by the canonical 47-slot
//! `SenseSlotStore` + cross-modal `SpatiotemporalWorld`.
//!
//! - Holds ALL 47 `SenseSlotId`s in fixed `SENSE_LIST` order (including the 8 per-domain `*Trend`
//!   slots and `PcControlGate`), where each slot owns its own ON/OFF anti-hallucination semantics.
//! - Tracks explicit `CapabilityHealth::{Active, DisabledByUser, Unavailable(reason)}` for every
//!   engine/sense/output and broadcasts zero-copy `SensoryPulse` events to Layer 3.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::RwLock;
use tokio::sync::broadcast;
use wife_mind::brain::TurnRoute;
use wife_mind::capability::CapabilitySet;
use wife_mind::emotion_constants::FeelingId;
use wife_mind::slots::{
    AddonActionReceipt, AddonEventItem, AddonStateEntry, AudioKind, Degree, ExperienceLevel,
    InputKind, IntimacyPhaseKind, OffReason, PostureKind, SensePayload, SenseSlotId,
    SenseSlotStore, SleepPhaseKind, SleepVoiceMode, SlotPowerState, SlotValue, SomaticKind,
    SpatiotemporalCue,
};

use crate::models::traits::{CapabilityHealth, RgbFrame, ServicesSpec, VocalEventKind};
use crate::senses::spatiotemporal::{
    SenseDomain, SpatiotemporalKind, SpatiotemporalObservation, SpatiotemporalWorld,
};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Maps each of the 8 sensory domains to its canonical `*Trend` `SenseSlotId`.
pub const fn trend_slot_for_domain(domain: SenseDomain) -> SenseSlotId {
    match domain {
        SenseDomain::Screen => SenseSlotId::ScreenTrend,
        SenseDomain::PcAudio => SenseSlotId::PcAudioTrend,
        SenseDomain::DesktopOs => SenseSlotId::DesktopTrend,
        SenseDomain::Ambient => SenseSlotId::AmbientTrend,
        SenseDomain::MicVoice => SenseSlotId::MicVoiceTrend,
        SenseDomain::Camera => SenseSlotId::CameraTrend,
        SenseDomain::Mobile => SenseSlotId::MobileTrend,
        SenseDomain::GameWorld => SenseSlotId::GameWorldTrend,
    }
}

/// Zero-copy sensory event broadcast from Layer-2a `senses/` to Layer-3 `subconscious` / `continuous_mind`.
#[derive(Debug, Clone)]
pub enum SensoryPulse {
    ScreenFrame {
        frame: Arc<RgbFrame>,
        process: String,
        title: String,
        ocr: String,
        at: f64,
    },
    CameraFrame {
        frame: Arc<RgbFrame>,
        description: String,
        third_person_detected: bool,
        at: f64,
    },
    ThirdPersonVisual {
        description: String,
        at: f64,
    },
    ThirdPersonAudio {
        speaker_cluster: String,
        at: f64,
    },
    UserVoice {
        timing: Option<crate::models::timing::VoiceTiming>,
        text: String,
        alt_hint: String,
        prosody: String,
        route: TurnRoute,
        at: f64,
    },
    BargeIn {
        source: String,
        verified: bool,
        at: f64,
    },
    PartialAsr {
        utterance_id: u64,
        text: String,
        at: f64,
    },
    RefinedAsr {
        generation: u64,
        draft_text: String,
        refined_text: String,
        language: Option<String>,
        at: f64,
    },
    VoiceprintEnrolled {
        slot_index: Option<usize>,
        sample_count: usize,
        ok: bool,
        at: f64,
    },
    SpeakerChanged {
        role: String,
        similarity: f32,
        is_master: bool,
        at: f64,
    },
    ScreenChanged {
        process: String,
        title: String,
        switched: bool,
        at: f64,
    },
    CameraGlance {
        description: String,
        third_person_detected: bool,
        at: f64,
    },
    PcAudioGist {
        generation: u64,
        gist: String,
        kind: AudioKind,
        at: f64,
    },
    VocalBurst {
        description: String,
        kind: VocalEventKind,
        at: f64,
    },
    AmbientShift {
        description: String,
        at: f64,
    },
    DesktopWindowDwell {
        app: String,
        title: String,
        at: f64,
    },
    GameWorldDelta {
        addon_id: String,
        delta: String,
        at: f64,
    },
    MobileTelemetry {
        slot: SenseSlotId,
        at: f64,
    },
    SlotUpdated {
        id: SenseSlotId,
        revision: u64,
        at: f64,
    },
    SpatiotemporalChange {
        domain: SenseDomain,
        kind: SpatiotemporalKind,
        subject_key: String,
        observation: String,
        elapsed_secs: f64,
        salience: f32,
        at: f64,
    },
}

/// Typed input for recording desktop/mobile earbud wear state (replaces adjacent positional bools).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarbudObservation {
    pub left_in_ear: bool,
    pub right_in_ear: bool,
    pub connected: bool,
    pub at: f64,
}

/// Typed input for recording sleep companion state into `SenseSlotId::SleepCompanion`.
#[derive(Debug, Clone, Copy)]
pub struct SleepCompanionState {
    pub mins: u32,
    pub sound: SleepVoiceMode,
    pub phase: SleepPhaseKind,
    pub at: f64,
}

/// Typed input for recording her body posture into `SenseSlotId::HerBody`.
#[derive(Debug, Clone)]
pub struct HerBodyStateInput {
    pub posture: PostureKind,
    pub pose: String,
    pub at: f64,
}

/// Generation-guarded off-hot-path high-accuracy transcript refinement (e.g. `Qwen3-ASR-0.6B`).
#[derive(Debug, Clone, PartialEq)]
pub struct RefinedUserTranscript {
    pub generation: u64,
    pub draft_text: String,
    pub refined_text: String,
    pub language: Option<String>,
    pub at: f64,
}

/// A lease lasts exactly one activation, independent of context compaction,
/// card reloads, session handoff, and the identity of the database handle.
#[derive(Debug)]
pub struct Activation {
    pub character_id: String,
    pub character_activation_epoch: u64,
    pub(crate) cancelled: AtomicBool,
    commits: RwLock<()>,
}

impl Activation {
    fn new(character_id: &str, epoch: u64) -> Self {
        Self {
            character_id: character_id.into(),
            character_activation_epoch: epoch,
            cancelled: AtomicBool::new(false),
            commits: RwLock::new(()),
        }
    }

    pub fn is_current(&self) -> bool {
        !self.cancelled.load(Ordering::Acquire)
    }

    pub fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.is_current(), "stale character activation");
        Ok(())
    }

    /// Hold only over a commit. Never span inference or an external tool call.
    pub(crate) fn commit(&self) -> anyhow::Result<parking_lot::RwLockReadGuard<'_, ()>> {
        let permit = self.commits.read_recursive();
        self.check()?;
        Ok(permit)
    }

    pub(crate) fn retire(&self) {
        self.cancelled.store(true, Ordering::Release);
        drop(self.commits.write());
    }
}

#[derive(Clone)]
pub(crate) struct OwnedPulse {
    pub owner: Arc<Activation>,
    pub pulse: SensoryPulse,
}

pub struct PulseReceiver(broadcast::Receiver<OwnedPulse>);

impl PulseReceiver {
    pub async fn recv(&mut self) -> Result<SensoryPulse, broadcast::error::RecvError> {
        self.0.recv().await.map(|p| p.pulse)
    }

    pub fn try_recv(&mut self) -> Result<SensoryPulse, broadcast::error::TryRecvError> {
        self.0.try_recv().map(|p| p.pulse)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameSource {
    Camera,
    Screen,
}

/// Origin tag distinguishing desktop captures from paired mobile peer captures so disconnecting
/// a mobile peer NEVER wipes a live desktop webcam or screen frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameOrigin {
    Desktop,
    Mobile(u64),
}

#[derive(Debug, Clone)]
pub struct CaptureStamp {
    source: FrameSource,
    owner: Arc<Activation>,
    permission_revision: u64,
}

#[derive(Clone)]
struct LiveFrame {
    capture: CaptureStamp,
    origin: FrameOrigin,
    frame: Arc<RgbFrame>,
    at: f64,
}

struct FrameSlot {
    enabled: bool,
    revision: u64,
    latest: Option<LiveFrame>,
}

impl FrameSlot {
    fn open() -> Self {
        Self {
            enabled: true,
            revision: 0,
            latest: None,
        }
    }

    fn invalidate(&mut self) {
        self.revision += 1;
        self.latest = None;
    }
}

struct CaptureState {
    owner: Arc<Activation>,
    slots: [FrameSlot; 2],
}

impl CaptureState {
    fn valid(&self, stamp: &CaptureStamp) -> bool {
        let slot = &self.slots[stamp.source as usize];
        slot.enabled
            && stamp.permission_revision == slot.revision
            && stamp.owner.is_current()
            && Arc::ptr_eq(&self.owner, &stamp.owner)
    }
}

/// Shared living world state holding all 47 `SenseSlotId`s in `SenseSlotStore`,
/// zero-copy visual frame refs, explicit `CapabilityHealth` registry, and the `SensoryPulse` bus.
pub struct LiveWorld {
    slots: RwLock<SenseSlotStore>,
    capabilities_applied: AtomicBool,
    spatiotemporal: Arc<SpatiotemporalWorld>,
    health: RwLock<HashMap<String, CapabilityHealth>>,
    capture: RwLock<CaptureState>,
    voice_sender: RwLock<Option<SyncSender<OwnedPulse>>>,
    voice_backpressure: AtomicU64,
    latest_refined_asr: RwLock<Option<RefinedUserTranscript>>,
    third_person_until: RwLock<f64>,
    last_user_active_at: RwLock<Option<(bool, f64)>>,
    active_user_state: RwLock<String>,
    watching_video: AtomicBool,
    screen_drift: parking_lot::Mutex<crate::senses::screen::FrameDriftDetector>,
    pulses: broadcast::Sender<OwnedPulse>,
}

impl Default for LiveWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveWorld {
    pub fn new() -> Self {
        let (pulses, _) = broadcast::channel(256);
        Self {
            slots: RwLock::new(SenseSlotStore::new()),
            capabilities_applied: AtomicBool::new(false),
            spatiotemporal: Arc::new(SpatiotemporalWorld::new()),
            health: RwLock::new(HashMap::new()),
            capture: RwLock::new(CaptureState {
                owner: Arc::new(Activation::new("", 0)),
                slots: [FrameSlot::open(), FrameSlot::open()],
            }),
            voice_sender: RwLock::new(None),
            voice_backpressure: AtomicU64::new(0),
            latest_refined_asr: RwLock::new(None),
            third_person_until: RwLock::new(0.0),
            last_user_active_at: RwLock::new(None),
            active_user_state: RwLock::new("work".to_string()),
            watching_video: AtomicBool::new(false),
            screen_drift: parking_lot::Mutex::new(crate::senses::screen::FrameDriftDetector::default()),
            pulses,
        }
    }

    pub fn spatiotemporal(&self) -> &Arc<SpatiotemporalWorld> {
        &self.spatiotemporal
    }

    /// Writes triggered spatiotemporal observations into their owning `*Trend` slots in
    /// `SenseSlotStore` and broadcasts `SensoryPulse::SpatiotemporalChange`.
    pub fn emit_spatiotemporal_observations(&self, observations: Vec<SpatiotemporalObservation>) {
        let her = wife_i18n::global().her();
        for obs in observations {
            let trend_id = trend_slot_for_domain(obs.domain);
            let _ = self.set_sense_payload(
                trend_id,
                SensePayload::Trend(obs.cue.clone()),
                obs.detected_at,
            );
            let rendered = obs.render_for_her(&her);
            self.emit_pulse(SensoryPulse::SpatiotemporalChange {
                domain: obs.domain,
                kind: obs.kind,
                subject_key: obs.subject_key,
                observation: rendered,
                elapsed_secs: obs.elapsed_secs,
                salience: obs.salience,
                at: obs.detected_at,
            });
        }
    }

    /// Synchronizes all active spatiotemporal observations at `now` into their owning `*Trend`
    /// slots in `SenseSlotStore` and returns the active observations snapshot.
    pub fn tick_spatiotemporal(&self, now: f64) -> Vec<SpatiotemporalObservation> {
        self.sync_active_spatiotemporal_trends(now);
        self.spatiotemporal.active_observations(now)
    }

    /// Synchronizes all 8 `*Trend` slots in `SenseSlotStore` with active `SpatiotemporalWorld`
    /// observations at `now` (highest salience observation per domain wins; cleared when expired).
    pub fn sync_active_spatiotemporal_trends(&self, now: f64) {
        let active = self.spatiotemporal.active_observations(now);
        let mut best_per_domain: HashMap<SenseDomain, &SpatiotemporalObservation> = HashMap::new();
        for obs in &active {
            best_per_domain
                .entry(obs.domain)
                .and_modify(|prev| {
                    if obs.salience > prev.salience {
                        *prev = obs;
                    }
                })
                .or_insert(obs);
        }
        let enforced = self.capabilities_applied.load(Ordering::Acquire);
        let mut store = self.slots.write();
        for domain in SenseDomain::ALL {
            let slot_id = trend_slot_for_domain(domain);
            if let Some(obs) = best_per_domain.get(&domain) {
                if !enforced && store.slot(slot_id).is_off() {
                    store.set_power(slot_id, SlotPowerState::On);
                }
                let _ = store.set_payload(
                    slot_id,
                    SensePayload::Trend(obs.cue.clone()),
                    obs.detected_at.max(now),
                );
            } else {
                store.clear_payload(slot_id);
            }
        }
    }

    pub fn record_user_activity(&self, active: bool, at: f64) {
        if at.is_finite() {
            *self.last_user_active_at.write() = Some((active, at));
        }
    }

    pub fn is_user_active(&self, now: f64) -> bool {
        let fresh_window = ServicesSpec::global().spatiotemporal.user_active_fresh_secs;
        match *self.last_user_active_at.read() {
            Some((active, at)) if now - at <= fresh_window => active,
            Some(_) => false,
            None => true,
        }
    }

    pub fn set_active_user_state(&self, state: &str) {
        let trimmed = state.trim();
        if !trimmed.is_empty() {
            *self.active_user_state.write() = trimmed.to_string();
        }
    }

    pub fn active_user_state(&self) -> String {
        self.active_user_state.read().clone()
    }

    pub fn set_watching_video(&self, watching: bool) {
        self.watching_video.store(watching, Ordering::Release);
    }

    pub fn is_watching_video(&self) -> bool {
        self.watching_video.load(Ordering::Acquire)
    }

    pub fn observe_screen_drift(&self, process: &str, title: &str, frame: &RgbFrame) {
        self.screen_drift.lock().observe(process, title, frame);
    }

    pub fn reset_screen_drift(&self) {
        self.screen_drift.lock().reset();
    }

    pub fn mark_screen_drift(&self, now: f64) -> Option<crate::senses::screen::ScreenMark> {
        let fg = match self.get_sense_value(SenseSlotId::FgWindow, now) {
            Some(SlotValue::FgWindow { app, title }) if !app.trim().is_empty() => {
                Some((app, title))
            }
            _ => None,
        };
        let guard = self.screen_drift.lock();
        if let Some((app, title)) = fg {
            Some(guard.mark(&app, &title))
        } else {
            guard.mark_latest()
        }
    }

    pub fn check_screen_drift(
        &self,
        mark: &crate::senses::screen::ScreenMark,
        now: f64,
    ) -> crate::senses::screen::DriftResult {
        let fg = match self.get_sense_value(SenseSlotId::FgWindow, now) {
            Some(SlotValue::FgWindow { app, title }) if !app.trim().is_empty() => {
                Some((app, title))
            }
            _ => None,
        };
        let guard = self.screen_drift.lock();
        if let Some((app, title)) = fg {
            guard.check_drift(mark, &app, &title)
        } else if let Some((app, title)) = guard.latest_window() {
            guard.check_drift(mark, app, title)
        } else {
            crate::senses::screen::DriftResult {
                kind: crate::senses::screen::DriftKind::None,
                diff: 0.0,
            }
        }
    }

    pub fn activation(&self) -> Arc<Activation> {
        self.capture.read().owner.clone()
    }

    pub(crate) fn activate(&self, id: &str) -> Arc<Activation> {
        static GLOBAL_ACTIVATION_EPOCH: AtomicU64 = AtomicU64::new(1);
        self.activation().retire();
        let mut state = self.capture.write();
        let epoch = GLOBAL_ACTIVATION_EPOCH
            .fetch_add(1, Ordering::AcqRel)
            .checked_add(1)
            .expect("activation exhausted");
        state.owner = Arc::new(Activation::new(id, epoch));
        for slot in &mut state.slots {
            slot.invalidate();
        }
        state.owner.clone()
    }

    pub fn subscribe(&self) -> PulseReceiver {
        PulseReceiver(self.pulses.subscribe())
    }

    pub(crate) fn subscribe_owned(&self) -> broadcast::Receiver<OwnedPulse> {
        self.pulses.subscribe()
    }

    pub(crate) fn subscribe_voice(&self) -> mpsc::Receiver<OwnedPulse> {
        let capacity = ServicesSpec::global().mind_loop.final_voice_capacity.max(1);
        let (sender, receiver) = mpsc::sync_channel(capacity);
        *self.voice_sender.write() = Some(sender);
        receiver
    }

    pub(crate) fn close_voice_queue(&self) {
        self.voice_sender.write().take();
    }

    pub fn voice_backpressure_count(&self) -> u64 {
        self.voice_backpressure.load(Ordering::Relaxed)
    }

    pub fn emit_pulse(&self, pulse: SensoryPulse) {
        self.emit_owned(self.activation(), pulse);
    }

    pub(crate) fn emit_owned(&self, owner: Arc<Activation>, pulse: SensoryPulse) {
        if !owner.is_current() {
            return;
        }
        let input = OwnedPulse { owner, pulse };
        if matches!(input.pulse, SensoryPulse::UserVoice { .. }) {
            let sender = self.voice_sender.read().clone();
            if let Some(sender) = sender {
                match sender.try_send(input.clone()) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Full(pending)) => {
                        let count = self.voice_backpressure.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(count, "Final voice queue full, applying backpressure");
                        if sender.send(pending).is_err() {
                            tracing::error!("Final voice receiver closed during backpressure");
                            return;
                        }
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        tracing::error!("Final voice receiver disconnected");
                        return;
                    }
                }
            }
        }
        let _ = self.pulses.send(input);
    }

    /// Record explicit runtime health for any sense, engine, or output capability.
    pub fn set_health(&self, key: impl Into<String>, status: CapabilityHealth) {
        let key = key.into();
        if !matches!(status, CapabilityHealth::Active) {
            let reason = match status {
                CapabilityHealth::DisabledByUser => OffReason::DisabledByUser,
                _ => OffReason::HardwareUnavailable,
            };
            match key.as_str() {
                "sense.camera" => {
                    self.clear_latest_camera_frame();
                    if self.capabilities_applied.load(Ordering::Acquire) {
                        self.set_sense_power(SenseSlotId::CameraScene, SlotPowerState::off(reason));
                        self.set_sense_power(SenseSlotId::MicroExpr, SlotPowerState::off(reason));
                        self.set_sense_power(SenseSlotId::CameraTrend, SlotPowerState::off(reason));
                    }
                }
                "sense.screen" => {
                    self.clear_latest_screen_frame();
                    if self.capabilities_applied.load(Ordering::Acquire) {
                        self.set_sense_power(
                            SenseSlotId::ScreenVision,
                            SlotPowerState::off(reason),
                        );
                        self.set_sense_power(SenseSlotId::ScreenDelta, SlotPowerState::off(reason));
                        self.set_sense_power(SenseSlotId::ScreenTrend, SlotPowerState::off(reason));
                    }
                }
                "sense.ambient" => {
                    if self.capabilities_applied.load(Ordering::Acquire) {
                        self.set_sense_power(
                            SenseSlotId::AmbientSound,
                            SlotPowerState::off(reason),
                        );
                        self.set_sense_power(
                            SenseSlotId::AmbientTrend,
                            SlotPowerState::off(reason),
                        );
                    }
                }
                _ => {}
            }
        }
        self.health.write().insert(key, status);
    }

    pub fn health_of(&self, key: &str) -> Option<CapabilityHealth> {
        self.health.read().get(key).cloned()
    }

    pub fn health_snapshot(&self) -> HashMap<String, CapabilityHealth> {
        self.health.read().clone()
    }

    // -- Canonical 47-slot `SenseSlotStore` API --

    /// Explicitly toggle power state (`On` / `Off` / `TurnScopedOn` / `CapabilityTurnScoped`)
    /// on any of the 47 canonical sense slots.
    pub fn set_sense_power(&self, id: SenseSlotId, power: SlotPowerState) -> u64 {
        self.capabilities_applied.store(true, Ordering::Release);
        let rev = self.slots.write().set_power(id, power);
        if power.is_off() {
            self.spatiotemporal.clear_slot(id);
        }
        rev
    }

    /// Temporarily enable a slot strictly for `turn_id` (e.g. one-shot phone photo/screen share).
    pub fn set_turn_scoped_on(&self, id: SenseSlotId, turn_id: u64) -> u64 {
        self.capabilities_applied.store(true, Ordering::Release);
        self.slots.write().set_turn_scoped_on(id, turn_id)
    }

    /// Revert all `TurnScopedOn { turn_id }` slots back to `Off(TurnInputEnded)`.
    pub fn end_turn_scoped(&self, turn_id: u64) -> Vec<SenseSlotId> {
        self.slots.write().end_turn(turn_id)
    }

    /// Write any typed `SensePayload` directly into the 47-slot `SenseSlotStore`.
    pub fn set_sense_payload(&self, id: SenseSlotId, payload: SensePayload, at: f64) -> u64 {
        let ts = if at.is_finite() && at > 0.0 {
            at
        } else {
            unix_now()
        };
        let st_events = match &payload {
            SensePayload::Value(v) => self.spatiotemporal.record_slot_update(id, v, ts),
            _ => Vec::new(),
        };
        let rev = {
            let mut store = self.slots.write();
            if !self.capabilities_applied.load(Ordering::Acquire) && store.slot(id).is_off() {
                store.set_power(id, SlotPowerState::On);
            }
            store.set_payload(id, payload, ts).unwrap_or(0)
        };
        if rev > 0 {
            self.emit_pulse(SensoryPulse::SlotUpdated {
                id,
                revision: rev,
                at: ts,
            });
        }
        if !st_events.is_empty() {
            self.emit_spatiotemporal_observations(st_events);
        }
        rev
    }

    /// Write a `SlotValue` into any canonical `SenseSlotId`.
    pub fn set_sense_value(&self, id: SenseSlotId, value: SlotValue, at: f64) -> u64 {
        self.set_sense_payload(id, SensePayload::Value(value), at)
    }

    /// Write a `SpatiotemporalCue` into any of the 8 `*Trend` slots.
    pub fn set_sense_trend(&self, id: SenseSlotId, cue: SpatiotemporalCue, at: f64) -> u64 {
        self.set_sense_payload(id, SensePayload::Trend(cue), at)
    }

    /// Write a `SlotValue` into a `SenseSlotId` only if permitted by `CapabilitySet`.
    pub fn set_sense_value_if_allowed(
        &self,
        id: SenseSlotId,
        value: SlotValue,
        caps: &CapabilitySet,
        at: f64,
    ) -> Option<u64> {
        let ts = if at.is_finite() && at > 0.0 {
            at
        } else {
            unix_now()
        };
        let allowed = id.spec().gate.is_none_or(|g| caps.is_enabled(g));
        if !allowed {
            self.clear_sense_slot(id);
            return None;
        }
        let st_events = self.spatiotemporal.record_slot_update(id, &value, ts);
        let rev = {
            let mut store = self.slots.write();
            if store.slot(id).is_off() {
                store.set_power(id, SlotPowerState::On);
            }
            store.set_payload(id, SensePayload::Value(value), ts)
        };
        if let Some(r) = rev {
            self.emit_pulse(SensoryPulse::SlotUpdated {
                id,
                revision: r,
                at: ts,
            });
            if !st_events.is_empty() {
                self.emit_spatiotemporal_observations(st_events);
            }
        }
        rev
    }

    pub fn clear_sense_slot(&self, id: SenseSlotId) {
        self.slots.write().clear_payload(id);
        self.spatiotemporal.clear_slot(id);
    }

    pub fn clear_all_sense_payloads(&self) {
        self.slots.write().clear_all_payloads();
    }

    pub fn apply_capabilities(&self, caps: &CapabilitySet) {
        self.capabilities_applied.store(true, Ordering::Release);
        self.slots.write().apply_capabilities(caps);
        self.spatiotemporal.apply_capabilities(caps);
    }

    pub fn has_applied_capabilities(&self) -> bool {
        self.capabilities_applied.load(Ordering::Acquire)
    }

    pub fn snapshot_sense_slots(&self) -> SenseSlotStore {
        self.slots.read().clone()
    }

    pub fn get_sense_payload(&self, id: SenseSlotId, now: f64) -> Option<SensePayload> {
        let store = self.slots.read();
        let slot = store.slot(id);
        slot.is_payload_valid(now)
            .then(|| slot.payload.clone())
            .flatten()
    }

    pub fn get_sense_value(&self, id: SenseSlotId, now: f64) -> Option<SlotValue> {
        match self.get_sense_payload(id, now)? {
            SensePayload::Value(v) => Some(v),
            _ => None,
        }
    }

    // -- Visual capture frames (RAM-only, permission-stamped) --

    pub fn set_source_enabled(&self, source: FrameSource, enabled: bool) {
        let mut state = self.capture.write();
        let slot = &mut state.slots[source as usize];
        if enabled != slot.enabled {
            slot.invalidate();
            slot.enabled = enabled;
        } else if !enabled && slot.latest.is_some() {
            slot.invalidate();
        }
    }

    pub fn start_capture(&self, source: FrameSource) -> CaptureStamp {
        let state = self.capture.read();
        CaptureStamp {
            source,
            owner: state.owner.clone(),
            permission_revision: state.slots[source as usize].revision,
        }
    }

    pub fn store_frame(&self, capture: CaptureStamp, frame: Arc<RgbFrame>, at: f64) -> bool {
        self.store_frame_with_origin(capture, FrameOrigin::Desktop, frame, at)
    }

    pub fn store_frame_with_origin(
        &self,
        capture: CaptureStamp,
        origin: FrameOrigin,
        frame: Arc<RgbFrame>,
        at: f64,
    ) -> bool {
        let mut state = self.capture.write();
        if !state.valid(&capture) || !at.is_finite() {
            return false;
        }
        let slot = &mut state.slots[capture.source as usize];
        if slot.latest.as_ref().is_some_and(|previous| previous.at > at) {
            return false;
        }
        slot.latest = Some(LiveFrame {
            capture,
            origin,
            frame,
            at,
        });
        true
    }

    /// Clears ONLY frames owned by `FrameOrigin::Mobile(peer_id)`, leaving desktop webcam/screen frames intact.
    pub fn clear_mobile_peer_frames(&self, peer_id: u64) {
        let mut state = self.capture.write();
        for slot in &mut state.slots {
            if slot
                .latest
                .as_ref()
                .is_some_and(|f| f.origin == FrameOrigin::Mobile(peer_id))
            {
                slot.invalidate();
            }
        }
    }

    pub fn live_frame(&self, source: FrameSource, now: f64) -> Option<Arc<RgbFrame>> {
        self.latest_frame(
            source,
            ServicesSpec::global().mind_loop.live_frame_max_age_secs,
            now,
        )
    }

    /// Validates whether a sensory frame pulse is fresh, permitted, and not superseded by a newer capture.
    pub fn accepts_frame_pulse(
        &self,
        source: FrameSource,
        frame: &Arc<RgbFrame>,
        at: f64,
        now: f64,
    ) -> bool {
        let max_age = ServicesSpec::global().mind_loop.live_frame_max_age_secs;
        if !at.is_finite() || !(0.0..=max_age).contains(&(now - at)) {
            return false;
        }
        let state = self.capture.read();
        let slot = &state.slots[source as usize];
        if !slot.enabled {
            return false;
        }
        match slot.latest.as_ref() {
            Some(latest) => {
                if Arc::ptr_eq(&latest.frame, frame) {
                    state.valid(&latest.capture)
                } else {
                    latest.at <= at
                }
            }
            None => true,
        }
    }

    fn latest_frame(&self, source: FrameSource, max_age: f64, now: f64) -> Option<Arc<RgbFrame>> {
        let state = self.capture.read();
        let latest = state.slots[source as usize].latest.as_ref()?;
        (state.valid(&latest.capture) && (0.0..=max_age).contains(&(now - latest.at)))
            .then(|| latest.frame.clone())
    }

    pub fn set_latest_screen_frame(&self, frame: Arc<RgbFrame>, at: f64) {
        self.store_frame(self.start_capture(FrameSource::Screen), frame, at);
    }

    pub fn clear_latest_screen_frame(&self) {
        self.capture.write().slots[FrameSource::Screen as usize].invalidate();
    }

    pub fn latest_screen_frame(&self, max_age_secs: f64, now: f64) -> Option<Arc<RgbFrame>> {
        self.latest_frame(FrameSource::Screen, max_age_secs, now)
    }

    pub fn set_latest_mobile_camera_frame(&self, peer_id: u64, frame: Arc<RgbFrame>, at: f64) {
        self.store_frame_with_origin(
            self.start_capture(FrameSource::Camera),
            FrameOrigin::Mobile(peer_id),
            frame,
            at,
        );
    }

    pub fn set_latest_camera_frame(&self, frame: Arc<RgbFrame>, at: f64) {
        self.store_frame(self.start_capture(FrameSource::Camera), frame, at);
    }

    pub fn clear_latest_camera_frame(&self) {
        self.capture.write().slots[FrameSource::Camera as usize].invalidate();
    }

    pub fn latest_camera_frame(&self, max_age_secs: f64, now: f64) -> Option<Arc<RgbFrame>> {
        self.latest_frame(FrameSource::Camera, max_age_secs, now)
    }

    pub fn mark_third_person_present(&self, hold_secs: f64, at: f64) {
        let until = at + hold_secs.max(1.0);
        let mut guard = self.third_person_until.write();
        if until > *guard {
            *guard = until;
        }
    }

    pub fn third_person_present(&self, now: f64) -> bool {
        now <= *self.third_person_until.read()
    }

    /// Record a generation-guarded off-hot-path high-accuracy ASR transcript refinement
    /// (drops stale older generations so newer turns are never clobbered) and broadcast
    /// `SensoryPulse::RefinedAsr`.
    pub fn record_refined_asr(&self, refined: RefinedUserTranscript) -> bool {
        let mut guard = self.latest_refined_asr.write();
        if let Some(ref prev) = *guard {
            if refined.generation < prev.generation {
                return false;
            }
        }
        self.emit_pulse(SensoryPulse::RefinedAsr {
            generation: refined.generation,
            draft_text: refined.draft_text.clone(),
            refined_text: refined.refined_text.clone(),
            language: refined.language.clone(),
            at: refined.at,
        });
        *guard = Some(refined);
        true
    }

    pub fn latest_refined_asr(&self) -> Option<RefinedUserTranscript> {
        self.latest_refined_asr.read().clone()
    }

    pub fn clear_latest_refined_asr(&self) {
        *self.latest_refined_asr.write() = None;
    }

    // -- Typed proprioception & interaction-slot writers (47-slot `SenseSlotId` canonical) --

    pub fn record_input_mode(&self, mode: InputKind, at: f64) -> u64 {
        self.set_sense_value(SenseSlotId::InputMode, SlotValue::InputMode(mode), at)
    }

    pub fn record_her_mood(&self, mood: Vec<(FeelingId, Degree)>, at: f64) -> u64 {
        self.set_sense_value(SenseSlotId::HerMood, SlotValue::HerMood(mood), at)
    }

    pub fn record_her_body(&self, input: HerBodyStateInput) -> u64 {
        self.set_sense_value(
            SenseSlotId::HerBody,
            SlotValue::HerBody {
                posture: input.posture,
                pose: input.pose,
            },
            input.at,
        )
    }

    pub fn record_her_somatic(&self, kind: SomaticKind, at: f64) -> u64 {
        self.set_sense_value(SenseSlotId::HerSomatic, SlotValue::HerSomatic(kind), at)
    }

    pub fn record_intimate_phase(
        &self,
        phase: IntimacyPhaseKind,
        experience: ExperienceLevel,
        at: f64,
    ) -> u64 {
        self.set_sense_value(
            SenseSlotId::IntimatePhase,
            SlotValue::IntimatePhase { phase, experience },
            at,
        )
    }

    pub fn record_intimacy_mutual_signal(&self, at: f64) -> u64 {
        self.set_sense_payload(
            SenseSlotId::IntimatePhase,
            SensePayload::IntimacyMutualSignal,
            at,
        )
    }

    pub fn record_climate_warm(&self, at: f64) -> u64 {
        self.set_sense_value(SenseSlotId::ClimateWarm, SlotValue::ClimateWarm, at)
    }

    pub fn record_sleep_companion(&self, state: SleepCompanionState) -> u64 {
        self.set_sense_value(
            SenseSlotId::SleepCompanion,
            SlotValue::SleepCompanion {
                mins: state.mins,
                sound: state.sound,
                phase: state.phase,
            },
            state.at,
        )
    }

    pub fn record_interrupted_unsaid(&self, words: impl Into<String>, at: f64) -> u64 {
        let w = words.into();
        if w.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::InterruptedUnsaid);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::InterruptedUnsaid,
            SlotValue::InterruptedUnsaid { words: w },
            at,
        )
    }

    pub fn record_her_activity(&self, summary: impl Into<String>, at: f64) -> u64 {
        let s = summary.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::HerActivity);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::HerActivity,
            SlotValue::HerActivity { summary: s },
            at,
        )
    }

    pub fn record_due_thread(&self, summary: impl Into<String>, at: f64) -> u64 {
        let s = summary.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::DueThread);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::DueThread,
            SlotValue::DueThread { summary: s },
            at,
        )
    }

    pub fn record_time_anchor(&self, anchor: impl Into<String>, at: f64) -> u64 {
        let s = anchor.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::TimeAnchor);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::TimeAnchor,
            SlotValue::TimeAnchor { anchor: s },
            at,
        )
    }

    pub fn record_proactive_trigger(&self, reason: impl Into<String>, at: f64) -> u64 {
        let s = reason.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::ProactiveTrigger);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::ProactiveTrigger,
            SlotValue::ProactiveTrigger { reason: s },
            at,
        )
    }

    pub fn record_visual_observation(&self, description: impl Into<String>, at: f64) -> u64 {
        let s = description.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::VisualObservation);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::VisualObservation,
            SlotValue::VisualObservation { description: s },
            at,
        )
    }

    pub fn record_calculation(&self, result: impl Into<String>, at: f64) -> u64 {
        let s = result.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::Calculation);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::Calculation,
            SlotValue::Calculation { result: s },
            at,
        )
    }

    pub fn record_superseded_fact(&self, summary: impl Into<String>, at: f64) -> u64 {
        let s = summary.into();
        if s.trim().is_empty() {
            self.clear_sense_slot(SenseSlotId::SupersededFact);
            return 0;
        }
        self.set_sense_value(
            SenseSlotId::SupersededFact,
            SlotValue::SupersededFact { summary: s },
            at,
        )
    }

    pub fn upsert_addon_state(&self, entry: AddonStateEntry, at: f64) -> u64 {
        let ts = if at.is_finite() && at > 0.0 {
            at
        } else {
            unix_now()
        };
        let rev = self.slots.write().upsert_addon_state(entry, ts).unwrap_or(0);
        if rev > 0 {
            self.emit_pulse(SensoryPulse::SlotUpdated {
                id: SenseSlotId::AddonState,
                revision: rev,
                at: ts,
            });
        }
        rev
    }

    pub fn remove_addon_state(&self, addon_id: &str, at: f64) -> u64 {
        let ts = if at.is_finite() && at > 0.0 {
            at
        } else {
            unix_now()
        };
        self.slots
            .write()
            .remove_addon_state(addon_id, ts)
            .unwrap_or(0)
    }

    pub fn push_addon_event(&self, event: AddonEventItem, at: f64) -> u64 {
        let ts = if at.is_finite() && at > 0.0 {
            at
        } else {
            unix_now()
        };
        let rev = self.slots.write().push_addon_event(event, ts).unwrap_or(0);
        if rev > 0 {
            self.emit_pulse(SensoryPulse::SlotUpdated {
                id: SenseSlotId::AddonEvents,
                revision: rev,
                at: ts,
            });
        }
        rev
    }

    pub fn push_addon_receipt(&self, receipt: AddonActionReceipt, at: f64) -> u64 {
        let ts = if at.is_finite() && at > 0.0 {
            at
        } else {
            unix_now()
        };
        let rev = self
            .slots
            .write()
            .push_addon_receipt(receipt, ts)
            .unwrap_or(0);
        if rev > 0 {
            self.emit_pulse(SensoryPulse::SlotUpdated {
                id: SenseSlotId::AddonActionReceipts,
                revision: rev,
                at: ts,
            });
        }
        rev
    }
}
