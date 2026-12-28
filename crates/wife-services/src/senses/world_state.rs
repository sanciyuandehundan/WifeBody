//! Layer 2a (`senses/world_state`) holds the shared sensory state.
//!
//! Holds ALL 38/38 `SlotId`s 1:1 in `SensorySlotStore`, tracks explicit
//! `CapabilityHealth::{Active, DisabledByUser, Unavailable(reason)}` for every engine/sense/output,
//! and broadcasts zero-copy `SensoryPulse` events to Layer 3 (`subconscious` & `continuous_mind`).
//!
//! Permanently eradicates legacy `compose_his_state_with_tz` (331L) and all positional bool runs.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::RwLock;
use tokio::sync::broadcast;
use wife_mind::brain::TurnRoute;
use wife_mind::capability::CapabilitySet;
use wife_mind::emotion_constants::FeelingId;
use wife_mind::slots::{
    AudioKind, Degree, ExperienceLevel, ExternalSourceKind, InputKind, IntimacyPhaseKind,
    PostureKind, SensorySlotStore, SleepPhaseKind, SleepVoiceMode, SlotId, SlotValue, SomaticKind,
};

use crate::engines::traits::{CapabilityHealth, RgbFrame, ServicesSpec, VocalEventKind};
use crate::senses::spatiotemporal::{
    SenseDomain, SpatiotemporalKind, SpatiotemporalObservation, SpatiotemporalWorld,
};

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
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
        timing: Option<crate::engines::timing::VoiceTiming>,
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
        slot: SlotId,
        at: f64,
    },
    SlotUpdated {
        id: SlotId,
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

/// Typed input for recording sleep companion state into `SlotId::SleepCompanion`.
#[derive(Debug, Clone, Copy)]
pub struct SleepCompanionState {
    pub mins: u32,
    pub sound: SleepVoiceMode,
    pub phase: SleepPhaseKind,
    pub at: f64,
}

/// Typed input for recording her body posture into `SlotId::HerBody`.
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

/// Shared living world state holding all 38/38 `SlotId`s, zero-copy visual frame refs,
/// explicit `CapabilityHealth` registry, and the `SensoryPulse` broadcast bus.
pub struct LiveWorld {
    slots: RwLock<SensorySlotStore>,
    spatiotemporal: Arc<SpatiotemporalWorld>,
    health: RwLock<HashMap<String, CapabilityHealth>>,
    latest_screen_frame: RwLock<Option<(Arc<RgbFrame>, f64)>>,
    latest_camera_frame: RwLock<Option<(Arc<RgbFrame>, f64)>>,
    latest_refined_asr: RwLock<Option<RefinedUserTranscript>>,
    third_person_until: RwLock<f64>,
    last_user_active_at: RwLock<Option<(bool, f64)>>,
    active_user_state: RwLock<String>,
    watching_video: AtomicBool,
    pulses: broadcast::Sender<SensoryPulse>,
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
            slots: RwLock::new(SensorySlotStore::new()),
            spatiotemporal: Arc::new(SpatiotemporalWorld::new()),
            health: RwLock::new(HashMap::new()),
            latest_screen_frame: RwLock::new(None),
            latest_camera_frame: RwLock::new(None),
            latest_refined_asr: RwLock::new(None),
            third_person_until: RwLock::new(0.0),
            last_user_active_at: RwLock::new(None),
            active_user_state: RwLock::new("work".to_string()),
            watching_video: AtomicBool::new(false),
            pulses,
        }
    }

    pub fn spatiotemporal(&self) -> &Arc<SpatiotemporalWorld> {
        &self.spatiotemporal
    }

    pub fn emit_spatiotemporal_observations(&self, observations: Vec<SpatiotemporalObservation>) {
        let her = wife_i18n::global().her();
        for obs in observations {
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

    pub fn subscribe(&self) -> broadcast::Receiver<SensoryPulse> {
        self.pulses.subscribe()
    }

    pub fn emit_pulse(&self, pulse: SensoryPulse) {
        let _ = self.pulses.send(pulse);
    }

    /// Record explicit runtime health for any sense, engine, or output capability.
    pub fn set_health(&self, key: impl Into<String>, status: CapabilityHealth) {
        self.health.write().insert(key.into(), status);
    }

    pub fn health_of(&self, key: &str) -> Option<CapabilityHealth> {
        self.health.read().get(key).cloned()
    }

    pub fn health_snapshot(&self) -> HashMap<String, CapabilityHealth> {
        self.health.read().clone()
    }

    /// Write any `SlotId` directly into the 38-slot `SensorySlotStore`, update cross-modal
    /// `SpatiotemporalWorld`, and emit `SlotUpdated` (+ `SpatiotemporalChange` when triggered).
    pub fn set_slot(&self, id: SlotId, value: SlotValue, at: f64) -> u64 {
        let ts = if at.is_finite() && at > 0.0 { at } else { unix_now() };
        let st_events = self.spatiotemporal.record_slot_update(id, &value, ts);
        let rev = self.slots.write().set(id, value, ts);
        self.emit_pulse(SensoryPulse::SlotUpdated {
            id,
            revision: rev,
            at: ts,
        });
        if !st_events.is_empty() {
            self.emit_spatiotemporal_observations(st_events);
        }
        rev
    }

    /// Write a `SlotId` only if permitted by `CapabilitySet`; clears the slot if disallowed.
    pub fn set_slot_if_allowed(
        &self,
        id: SlotId,
        value: SlotValue,
        caps: &CapabilitySet,
        at: f64,
    ) -> Option<u64> {
        let ts = if at.is_finite() && at > 0.0 { at } else { unix_now() };
        let st_val = value.clone();
        let rev = self.slots.write().set_if_allowed(id, value, caps, ts);
        if let Some(r) = rev {
            let st_events = self.spatiotemporal.record_slot_update(id, &st_val, ts);
            self.emit_pulse(SensoryPulse::SlotUpdated {
                id,
                revision: r,
                at: ts,
            });
            if !st_events.is_empty() {
                self.emit_spatiotemporal_observations(st_events);
            }
        } else {
            self.spatiotemporal.clear_slot(id);
        }
        rev
    }

    pub fn clear_slot(&self, id: SlotId) {
        self.slots.write().clear(id);
        self.spatiotemporal.clear_slot(id);
    }

    pub fn apply_capabilities(&self, caps: &CapabilitySet) {
        self.slots.write().apply_capabilities(caps);
        self.spatiotemporal.apply_capabilities(caps);
    }

    pub fn snapshot_slots(&self) -> SensorySlotStore {
        self.slots.read().clone()
    }

    pub fn get_slot(&self, id: SlotId, now: f64) -> Option<SlotValue> {
        self.slots.read().get(id, now).cloned()
    }

    pub fn set_latest_screen_frame(&self, frame: Arc<RgbFrame>, at: f64) {
        *self.latest_screen_frame.write() = Some((frame, at));
    }

    pub fn clear_latest_screen_frame(&self) {
        *self.latest_screen_frame.write() = None;
    }

    pub fn latest_screen_frame(&self, max_age_secs: f64, now: f64) -> Option<Arc<RgbFrame>> {
        let guard = self.latest_screen_frame.read();
        let (frame, at) = guard.as_ref()?;
        if now - *at <= max_age_secs {
            Some(Arc::clone(frame))
        } else {
            None
        }
    }

    pub fn set_latest_camera_frame(&self, frame: Arc<RgbFrame>, at: f64) {
        *self.latest_camera_frame.write() = Some((frame, at));
    }

    pub fn clear_latest_camera_frame(&self) {
        *self.latest_camera_frame.write() = None;
    }

    pub fn latest_camera_frame(&self, max_age_secs: f64, now: f64) -> Option<Arc<RgbFrame>> {
        let guard = self.latest_camera_frame.read();
        let (frame, at) = guard.as_ref()?;
        if now - *at <= max_age_secs {
            Some(Arc::clone(frame))
        } else {
            None
        }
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

    // -- Typed internal proprioception & interaction-slot writers (completing 38/38 SlotId coverage) --

    pub fn record_input_mode(&self, mode: InputKind, at: f64) -> u64 {
        self.set_slot(SlotId::InputMode, SlotValue::InputMode(mode), at)
    }

    pub fn record_her_mood(&self, mood: Vec<(FeelingId, Degree)>, at: f64) -> u64 {
        self.set_slot(SlotId::HerMood, SlotValue::HerMood(mood), at)
    }

    pub fn record_her_body(&self, input: HerBodyStateInput) -> u64 {
        self.set_slot(
            SlotId::HerBody,
            SlotValue::HerBody {
                posture: input.posture,
                pose: input.pose,
            },
            input.at,
        )
    }

    pub fn record_her_somatic(&self, kind: SomaticKind, at: f64) -> u64 {
        self.set_slot(SlotId::HerSomatic, SlotValue::HerSomatic(kind), at)
    }

    pub fn record_intimate_phase(
        &self,
        phase: IntimacyPhaseKind,
        experience: ExperienceLevel,
        at: f64,
    ) -> u64 {
        self.set_slot(
            SlotId::IntimatePhase,
            SlotValue::IntimatePhase { phase, experience },
            at,
        )
    }

    pub fn record_climate_warm(&self, at: f64) -> u64 {
        self.set_slot(SlotId::ClimateWarm, SlotValue::ClimateWarm, at)
    }

    pub fn record_sleep_companion(&self, state: SleepCompanionState) -> u64 {
        self.set_slot(
            SlotId::SleepCompanion,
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
            self.clear_slot(SlotId::InterruptedUnsaid);
            return 0;
        }
        self.set_slot(
            SlotId::InterruptedUnsaid,
            SlotValue::InterruptedUnsaid { words: w },
            at,
        )
    }

    pub fn record_external_context(
        &self,
        source: ExternalSourceKind,
        content: impl Into<String>,
        at: f64,
    ) -> u64 {
        self.set_slot(
            SlotId::ExternalContext,
            SlotValue::ExternalContext {
                source,
                content: content.into(),
            },
            at,
        )
    }
}
