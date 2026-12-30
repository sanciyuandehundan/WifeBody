//! Layer 2a (`senses/mobile`): Desktop-managed phone bridge + quantized mobile biometric/motion/head/
//! earbud/device telemetry sense -> writes ALL 15 mobile `SenseSlotId`s into `LiveWorld` + `ListenerHeadPose`.
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use anyhow::Result;
use parking_lot::RwLock;
use serde_json::Value;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use wife_core::config::SharedListenerHeadPose;
use wife_mind::policy::EffectivePolicy;
use wife_mind::slots::{
    EarbudStateKind, GestureKind, HrLevel, MicroMotionKind, MotionKind, OffReason, PhoneStateKind,
    PostureKind, SenseSlotId, SlotPowerState, SlotValue, StepsActivity, TurnKind, WorkoutKind,
};

use crate::models::traits::CapabilityHealth;
use crate::senses::world_state::{EarbudObservation, LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

/// Typed mobile biometric & health telemetry packet.
#[derive(Debug, Clone)]
pub enum MobileTelemetryEvent {
    HeartRate { bpm: f32, baseline_bpm: f32, at: f64 },
    SleepRest { hours: f32, at: f64 },
    Steps { steps: u32, active: bool, at: f64 },
    Workout { mins: u32, kind: WorkoutKind, at: f64 },
    AudioExposureLoud { at: f64 },
    Motion { kind: MotionKind, at: f64 },
    HeadPosture { posture: PostureKind, secs: u32, at: f64 },
    HeadGesture { gesture: GestureKind, at: f64 },
    HeadTurn { turn: TurnKind, at: f64 },
    HeadMicro { micro: MicroMotionKind, at: f64 },
    MovingAway { meters: f32, at: f64 },
    StairsClimbed { floors: u32, at: f64 },
    PhonePowerFocus { state: PhoneStateKind, at: f64 },
    Earbud(EarbudObservation),
    PhoneNight { state: PhoneStateKind, at: f64 },
    ListenerHeadPose { yaw_deg: f32, pitch_deg: f32, roll_deg: f32, at_ms: u64 },
}

/// Default heartbeat TTL (seconds) after which ephemeral mobile state slots
/// (`PhonePowerFocus`, `Earbud`, `PhoneNight`, `Motion`, `Hr`) expire automatically.
pub const DEFAULT_MOBILE_HEARTBEAT_TTL_SECS: f64 = 180.0;

/// Plug-and-play mobile telemetry sense writing all 15 mobile `SenseSlotId`s into `LiveWorld`
/// and updating shared `ListenerHeadPose` for binaural counter-rotation.
pub struct MobileSense {
    world: Arc<LiveWorld>,
    head_pose: RwLock<Option<Arc<SharedListenerHeadPose>>>,
    last_heartbeat_at: RwLock<Option<f64>>,
    peer_connected: AtomicBool,
    running: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl MobileSense {
    pub fn new(world: Arc<LiveWorld>, head_pose: Option<Arc<SharedListenerHeadPose>>) -> Self {
        let health = CapabilityHealth::unavailable("no mobile peer connected");
        world.set_health("sense.mobile", health.clone());
        Self {
            world,
            head_pose: RwLock::new(head_pose),
            last_heartbeat_at: RwLock::new(None),
            peer_connected: AtomicBool::new(false),
            running: AtomicBool::new(true),
            health: RwLock::new(health),
        }
    }

    pub fn set_peer_connected(&self, connected: bool) {
        self.peer_connected.store(connected, Ordering::Release);
        if !self.running.load(Ordering::Acquire) {
            return;
        }
        let next = if connected {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("no mobile peer connected")
        };
        *self.health.write() = next.clone();
        self.world.set_health("sense.mobile", next);
    }

    pub fn is_peer_connected(&self) -> bool {
        self.peer_connected.load(Ordering::Acquire)
    }

    pub fn record_heartbeat(&self, at: f64) {
        if at.is_finite() && at > 0.0 {
            *self.last_heartbeat_at.write() = Some(at);
            self.set_peer_connected(true);
        }
    }

    pub fn last_heartbeat_at(&self) -> Option<f64> {
        *self.last_heartbeat_at.read()
    }

    /// Clear ephemeral mobile presence/device slots (e.g. on disconnect or heartbeat TTL expiry)
    /// without ever touching desktop camera/screen/mic slots.
    pub fn clear_ephemeral_slots(&self) {
        for slot in [
            SenseSlotId::PhonePowerFocus,
            SenseSlotId::Earbud,
            SenseSlotId::PhoneNight,
            SenseSlotId::Motion,
            SenseSlotId::Hr,
            SenseSlotId::HeadPosture,
            SenseSlotId::HeadGesture,
            SenseSlotId::HeadTurn,
            SenseSlotId::HeadMicro,
        ] {
            self.world.clear_sense_slot(slot);
        }
        self.world.set_sense_power(
            SenseSlotId::Hr,
            SlotPowerState::off(OffReason::HardwareUnavailable),
        );
    }

    /// Clear only mobile-origin camera frames owned by `peer_id` without disconnecting remaining peers.
    pub fn clear_peer_frames(&self, peer_id: u64) {
        self.world.clear_mobile_peer_frames(peer_id);
    }

    /// Cleanly clear mobile slots AND mobile-origin camera frames for a disconnected peer
    /// while preserving desktop webcam frames untouched.
    pub fn on_peer_disconnected(&self, peer_id: u64) {
        self.clear_ephemeral_slots();
        self.world.clear_mobile_peer_frames(peer_id);
        *self.last_heartbeat_at.write() = None;
        self.set_peer_connected(false);
    }

    /// Expire stale mobile slots if no heartbeat/telemetry arrived within `ttl_secs`.
    pub fn expire_stale_slots(&self, now: f64, ttl_secs: f64) -> bool {
        let Some(last) = *self.last_heartbeat_at.read() else {
            return false;
        };
        if now - last >= ttl_secs.max(1.0) {
            self.clear_ephemeral_slots();
            *self.last_heartbeat_at.write() = None;
            self.set_peer_connected(false);
            return true;
        }
        false
    }

    /// Active revocation handler invoked whenever `PolicyAuthority` publishes a new policy.
    /// Immediately clears any revoked mobile slots from `LiveWorld`.
    pub fn on_policy_update(&self, eff: &EffectivePolicy) {
        let prefs = &eff.preferences;
        let revoke = |slot: SenseSlotId| {
            self.world.clear_sense_slot(slot);
            self.world
                .set_sense_power(slot, SlotPowerState::off(OffReason::DisabledByUser));
        };
        if !prefs.heart_rate_enabled {
            revoke(SenseSlotId::Hr);
        }
        if !prefs.health_sleep_enabled {
            for slot in [
                SenseSlotId::SleepRest,
                SenseSlotId::Steps,
                SenseSlotId::Workout,
                SenseSlotId::AudioExposureLoud,
            ] {
                revoke(slot);
            }
        }
        if !prefs.motion_activity_enabled {
            for slot in [
                SenseSlotId::Motion,
                SenseSlotId::HeadPosture,
                SenseSlotId::HeadGesture,
                SenseSlotId::HeadTurn,
                SenseSlotId::HeadMicro,
                SenseSlotId::StairsClimbed,
            ] {
                revoke(slot);
            }
        }
        if !prefs.location_enabled {
            revoke(SenseSlotId::MovingAway);
        }
        if !prefs.device_state_enabled {
            for slot in [
                SenseSlotId::PhonePowerFocus,
                SenseSlotId::Earbud,
                SenseSlotId::PhoneNight,
            ] {
                revoke(slot);
            }
        }
        if !prefs.camera_enabled {
            self.world.clear_sense_slot(SenseSlotId::CameraScene);
            self.world.clear_latest_camera_frame();
        }
        if !prefs.heart_rate_enabled
            && !prefs.health_sleep_enabled
            && !prefs.motion_activity_enabled
            && !prefs.location_enabled
            && !prefs.device_state_enabled
        {
            self.world.clear_sense_slot(SenseSlotId::MobileTrend);
            self.world
                .spatiotemporal()
                .clear_domain(crate::senses::spatiotemporal::SenseDomain::Mobile);
        }
    }

    fn record_slot(&self, slot: SenseSlotId, val: SlotValue, at: f64) {
        self.record_heartbeat(at);
        self.world.set_sense_power(slot, SlotPowerState::On);
        self.world.set_sense_value(slot, val, at);
        self.world
            .emit_pulse(SensoryPulse::MobileTelemetry { slot, at });
    }

    pub fn set_head_pose(&self, head_pose: Option<Arc<SharedListenerHeadPose>>) {
        *self.head_pose.write() = head_pose;
    }

    pub fn head_pose(&self) -> Option<Arc<SharedListenerHeadPose>> {
        self.head_pose.read().clone()
    }

    pub fn quantize_hr(bpm: f32, baseline_bpm: f32) -> HrLevel {
        let base = if baseline_bpm > 40.0 { baseline_bpm } else { 70.0 };
        let delta = bpm - base;
        if delta >= 35.0 || bpm >= 120.0 {
            HrLevel::Spike
        } else if delta >= 18.0 || bpm >= 98.0 {
            HrLevel::Elevated
        } else if bpm <= base - 8.0 {
            HrLevel::Calm
        } else {
            HrLevel::Steady
        }
    }

    /// Ingest one typed mobile telemetry event, quantizing values into `LiveWorld` slots.
    pub fn ingest(&self, event: MobileTelemetryEvent) -> Option<SenseSlotId> {
        if !self.running.load(Ordering::Acquire) {
            return None;
        }
        let (slot, val, at) = match event {
            MobileTelemetryEvent::HeartRate { bpm, baseline_bpm, at } => (
                SenseSlotId::Hr,
                SlotValue::Hr(Self::quantize_hr(bpm, baseline_bpm)),
                at,
            ),
            MobileTelemetryEvent::SleepRest { hours, at } => {
                (SenseSlotId::SleepRest, SlotValue::SleepRest { hours }, at)
            }
            MobileTelemetryEvent::Steps { steps, active, at } => (
                SenseSlotId::Steps,
                SlotValue::Steps {
                    steps,
                    activity: if active {
                        StepsActivity::Active
                    } else {
                        StepsActivity::Sedentary
                    },
                },
                at,
            ),
            MobileTelemetryEvent::Workout { mins, kind, at } => {
                (SenseSlotId::Workout, SlotValue::Workout { mins, kind }, at)
            }
            MobileTelemetryEvent::AudioExposureLoud { at } => {
                (SenseSlotId::AudioExposureLoud, SlotValue::AudioExposureLoud, at)
            }
            MobileTelemetryEvent::Motion { kind, at } => {
                (SenseSlotId::Motion, SlotValue::Motion(kind), at)
            }
            MobileTelemetryEvent::HeadPosture { posture, secs, at } => (
                SenseSlotId::HeadPosture,
                SlotValue::HeadPosture { posture, secs },
                at,
            ),
            MobileTelemetryEvent::HeadGesture { gesture, at } => {
                (SenseSlotId::HeadGesture, SlotValue::HeadGesture(gesture), at)
            }
            MobileTelemetryEvent::HeadTurn { turn, at } => {
                (SenseSlotId::HeadTurn, SlotValue::HeadTurn(turn), at)
            }
            MobileTelemetryEvent::HeadMicro { micro, at } => {
                (SenseSlotId::HeadMicro, SlotValue::HeadMicro(micro), at)
            }
            MobileTelemetryEvent::MovingAway { meters, at } => {
                (SenseSlotId::MovingAway, SlotValue::MovingAway { meters }, at)
            }
            MobileTelemetryEvent::StairsClimbed { floors, at } => {
                (SenseSlotId::StairsClimbed, SlotValue::StairsClimbed { floors }, at)
            }
            MobileTelemetryEvent::PhonePowerFocus { state, at } => (
                SenseSlotId::PhonePowerFocus,
                SlotValue::PhonePowerFocus(state),
                at,
            ),
            MobileTelemetryEvent::Earbud(obs) => {
                let state = if !obs.connected {
                    EarbudStateKind::Disconnected
                } else if obs.left_in_ear && obs.right_in_ear {
                    EarbudStateKind::Connected
                } else if obs.left_in_ear || obs.right_in_ear {
                    EarbudStateKind::SingleOff
                } else {
                    EarbudStateKind::Removed
                };
                (SenseSlotId::Earbud, SlotValue::Earbud(state), obs.at)
            }
            MobileTelemetryEvent::PhoneNight { state, at } => {
                (SenseSlotId::PhoneNight, SlotValue::PhoneNight(state), at)
            }
            MobileTelemetryEvent::ListenerHeadPose {
                yaw_deg,
                pitch_deg,
                roll_deg,
                at_ms,
            } => {
                if let Some(ref hp) = *self.head_pose.read() {
                    hp.update(yaw_deg, pitch_deg, roll_deg, at_ms);
                }
                return None;
            }
        };
        self.record_slot(slot, val, at);
        Some(slot)
    }

    /// Parse and ingest a mobile bridge telemetry JSON payload (`biometrics`, `health`,
    /// `life_state`, `motion`, `head`, `device`, `location`) writing ALL 15 mobile `SenseSlotId`s
    /// plus `SharedListenerHeadPose` without silently dropping any field.
    pub fn ingest_telemetry_json(&self, kind: &str, body: &Value, at: f64) -> Vec<SenseSlotId> {
        if !self.running.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut updated = Vec::new();
        let mut push_ev = |ev: MobileTelemetryEvent| {
            if let Some(slot) = self.ingest(ev) {
                updated.push(slot);
            }
        };

        let ts = body
            .get("timestamp")
            .or_else(|| body.get("ts"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(at);

        // 1. Heart rate (`biometrics` or top-level `bpm`)
        if let Some(bpm) = body.get("bpm").and_then(Value::as_f64) {
            let baseline = body
                .get("baseline_bpm")
                .and_then(Value::as_f64)
                .unwrap_or(70.0) as f32;
            push_ev(MobileTelemetryEvent::HeartRate {
                bpm: bpm as f32,
                baseline_bpm: baseline,
                at: ts,
            });
        }

        // 2. Sleep (`health.sleep`)
        if let Some(sleep) = body.get("sleep").and_then(Value::as_object) {
            let hours = sleep
                .get("hours")
                .and_then(Value::as_f64)
                .or_else(|| sleep.get("asleep_min").and_then(Value::as_f64).map(|m| m / 60.0))
                .or_else(|| sleep.get("in_bed_min").and_then(Value::as_f64).map(|m| m / 60.0));
            if let Some(h) = hours.filter(|v| v.is_finite() && *v > 0.0) {
                push_ev(MobileTelemetryEvent::SleepRest {
                    hours: h as f32,
                    at: ts,
                });
            }
        }

        // 3. Steps (`health.activity.steps` or `motion.steps` or top-level `steps`)
        let steps_opt = body
            .get("activity")
            .and_then(|a| a.get("steps"))
            .or_else(|| body.get("motion").and_then(|m| m.get("steps")))
            .or_else(|| body.get("steps"))
            .and_then(Value::as_u64);
        if let Some(steps) = steps_opt {
            let active = body
                .get("activity")
                .and_then(|a| a.get("active"))
                .or_else(|| body.get("active"))
                .and_then(Value::as_bool)
                .unwrap_or(steps >= 1000);
            push_ev(MobileTelemetryEvent::Steps {
                steps: steps as u32,
                active,
                at: ts,
            });
        }

        // 4. Workout (`health.workout`)
        if let Some(workout) = body.get("workout").and_then(Value::as_object) {
            if let Some(mins) = workout
                .get("duration_mins")
                .or_else(|| workout.get("mins"))
                .and_then(Value::as_u64)
            {
                let wkind = parse_workout_kind(
                    workout
                        .get("kind")
                        .or_else(|| workout.get("activity"))
                        .and_then(Value::as_str)
                        .unwrap_or("other"),
                );
                push_ev(MobileTelemetryEvent::Workout {
                    mins: mins as u32,
                    kind: wkind,
                    at: ts,
                });
            }
        }

        // 5. Audio Exposure Loud (`health.audio_exposure`)
        if let Some(ae) = body.get("audio_exposure").and_then(Value::as_object) {
            let loud = ae
                .get("loud")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| {
                    ae.get("db")
                        .or_else(|| ae.get("level_db"))
                        .and_then(Value::as_f64)
                        .is_some_and(|db| db >= 80.0)
                });
            if loud {
                push_ev(MobileTelemetryEvent::AudioExposureLoud { at: ts });
            }
        }

        // 6 & 12. Motion + Stairs (`motion` sub-object or root when kind == "motion")
        let motion_obj = body
            .get("motion")
            .and_then(Value::as_object)
            .or_else(|| (kind == "motion").then(|| body.as_object()).flatten());
        if let Some(motion) = motion_obj {
            if let Some(act) = motion
                .get("activity")
                .or_else(|| motion.get("kind"))
                .and_then(Value::as_str)
            {
                if let Some(mk) = parse_motion_kind(act) {
                    push_ev(MobileTelemetryEvent::Motion { kind: mk, at: ts });
                }
            }
            if let Some(floors) = motion
                .get("stairs_climbed_floors")
                .or_else(|| motion.get("floors"))
                .and_then(Value::as_u64)
                .filter(|&f| f > 0)
            {
                push_ev(MobileTelemetryEvent::StairsClimbed {
                    floors: floors as u32,
                    at: ts,
                });
            }
        }

        // 7-10 + ListenerHeadPose (`head` sub-object or root)
        let head_obj = body
            .get("head")
            .and_then(Value::as_object)
            .or_else(|| (kind == "head" || kind == "device").then(|| body.as_object()).flatten());
        if let Some(head) = head_obj {
            if let Some(p_str) = head.get("posture").and_then(Value::as_str) {
                let secs = head
                    .get("posture_secs")
                    .or_else(|| head.get("secs"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                push_ev(MobileTelemetryEvent::HeadPosture {
                    posture: parse_posture_kind(p_str),
                    secs,
                    at: ts,
                });
            }
            if let Some(g_str) = head.get("gesture").and_then(Value::as_str) {
                if let Some(g) = parse_gesture_kind(g_str) {
                    push_ev(MobileTelemetryEvent::HeadGesture { gesture: g, at: ts });
                }
            }
            if let Some(t_str) = head.get("turn").and_then(Value::as_str) {
                if let Some(t) = parse_turn_kind(t_str) {
                    push_ev(MobileTelemetryEvent::HeadTurn { turn: t, at: ts });
                }
            }
            if let Some(m_str) = head.get("micro_motion").and_then(Value::as_str) {
                if let Some(mm) = parse_micro_motion_kind(m_str) {
                    push_ev(MobileTelemetryEvent::HeadMicro { micro: mm, at: ts });
                }
            }
            if let (Some(yaw), Some(pitch), Some(roll)) = (
                head.get("yaw_deg").and_then(Value::as_f64),
                head.get("pitch_deg").and_then(Value::as_f64),
                head.get("roll_deg").and_then(Value::as_f64),
            ) {
                let at_ms = head
                    .get("at_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or((ts * 1000.0) as u64);
                self.ingest(MobileTelemetryEvent::ListenerHeadPose {
                    yaw_deg: yaw as f32,
                    pitch_deg: pitch as f32,
                    roll_deg: roll as f32,
                    at_ms,
                });
            }
        }

        // 11. Location / Moving away (`location` sub-object or root)
        let loc_obj = body
            .get("location")
            .and_then(Value::as_object)
            .or_else(|| (kind == "location").then(|| body.as_object()).flatten());
        if let Some(loc) = loc_obj {
            if let Some(dist_m) = loc
                .get("moving_away_m")
                .or_else(|| loc.get("distance_m"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
            {
                let hyst = crate::models::traits::ServicesSpec::global()
                    .mobile
                    .geofence_hysteresis_m;
                if dist_m >= hyst {
                    push_ev(MobileTelemetryEvent::MovingAway {
                        meters: dist_m as f32,
                        at: ts,
                    });
                }
            }
        }

        // 13-15. Device state: PhonePowerFocus, Earbud, PhoneNight, plus fallback HeadPose
        let dev_obj = body
            .get("device")
            .and_then(Value::as_object)
            .or_else(|| (kind == "device").then(|| body.as_object()).flatten());
        if let Some(dev) = dev_obj {
            if let Some(pf) = dev
                .get("power_focus")
                .and_then(Value::as_str)
                .and_then(parse_phone_state_kind)
            {
                push_ev(MobileTelemetryEvent::PhonePowerFocus { state: pf, at: ts });
            } else if dev.get("focus_mode").and_then(Value::as_bool) == Some(true) {
                push_ev(MobileTelemetryEvent::PhonePowerFocus {
                    state: PhoneStateKind::Focused,
                    at: ts,
                });
            } else if dev.get("charging").and_then(Value::as_bool) == Some(true) {
                push_ev(MobileTelemetryEvent::PhonePowerFocus {
                    state: PhoneStateKind::Charging,
                    at: ts,
                });
            }

            if dev.get("earbud_connected").is_some()
                || dev.get("single_earbud_off").is_some()
                || dev.get("left_in_ear").is_some()
                || dev.get("right_in_ear").is_some()
            {
                let connected = dev
                    .get("earbud_connected")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let single_off = dev
                    .get("single_earbud_off")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let removed = dev
                    .get("earbud_removed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let left_in_ear = dev
                    .get("left_in_ear")
                    .and_then(Value::as_bool)
                    .unwrap_or(connected && !removed);
                let right_in_ear = dev
                    .get("right_in_ear")
                    .and_then(Value::as_bool)
                    .unwrap_or(connected && !removed && !single_off);
                push_ev(MobileTelemetryEvent::Earbud(EarbudObservation {
                    left_in_ear,
                    right_in_ear,
                    connected,
                    at: ts,
                }));
            }

            if let Some(pn) = dev
                .get("phone_night")
                .and_then(Value::as_str)
                .and_then(parse_phone_state_kind)
            {
                push_ev(MobileTelemetryEvent::PhoneNight { state: pn, at: ts });
            } else if dev.get("bedtime_settled").and_then(Value::as_bool) == Some(true) {
                push_ev(MobileTelemetryEvent::PhoneNight {
                    state: PhoneStateKind::Settled,
                    at: ts,
                });
            } else if dev.get("dark_room").and_then(Value::as_bool) == Some(true) {
                push_ev(MobileTelemetryEvent::PhoneNight {
                    state: PhoneStateKind::DarkRoom,
                    at: ts,
                });
            } else if dev.get("above_face").and_then(Value::as_bool) == Some(true) {
                push_ev(MobileTelemetryEvent::PhoneNight {
                    state: PhoneStateKind::AboveFace,
                    at: ts,
                });
            } else if dev.get("late_wake").and_then(Value::as_bool) == Some(true) {
                push_ev(MobileTelemetryEvent::PhoneNight {
                    state: PhoneStateKind::LateWake,
                    at: ts,
                });
            }

            if let Some(hp) = dev.get("head_pose").and_then(Value::as_object) {
                if let (Some(yaw), Some(pitch), Some(roll)) = (
                    hp.get("yaw_deg").and_then(Value::as_f64),
                    hp.get("pitch_deg").and_then(Value::as_f64),
                    hp.get("roll_deg").and_then(Value::as_f64),
                ) {
                    let at_ms = hp
                        .get("at_ms")
                        .and_then(Value::as_u64)
                        .unwrap_or((ts * 1000.0) as u64);
                    self.ingest(MobileTelemetryEvent::ListenerHeadPose {
                        yaw_deg: yaw as f32,
                        pitch_deg: pitch as f32,
                        roll_deg: roll as f32,
                        at_ms,
                    });
                }
            }
        }

        updated
    }
}

fn parse_workout_kind(s: &str) -> WorkoutKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "running" | "run" => WorkoutKind::Running,
        "walking" | "walk" => WorkoutKind::Walking,
        "cycling" | "bike" => WorkoutKind::Cycling,
        "swimming" | "swim" => WorkoutKind::Swimming,
        "strength" | "weights" => WorkoutKind::Strength,
        "yoga" => WorkoutKind::Yoga,
        "hiit" => WorkoutKind::Hiit,
        "hiking" | "hike" => WorkoutKind::Hiking,
        "ball_sport" | "basketball" | "football" | "soccer" | "badminton" | "tennis" => {
            WorkoutKind::BallSport
        }
        _ => WorkoutKind::Other,
    }
}

fn parse_motion_kind(s: &str) -> Option<MotionKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "walking" | "walk" => Some(MotionKind::Walking),
        "running" | "run" => Some(MotionKind::Running),
        "cycling" | "bike" => Some(MotionKind::Cycling),
        "vehicle" | "automotive" | "driving" => Some(MotionKind::Vehicle),
        "stationary" | "still" => Some(MotionKind::Stationary),
        _ => None,
    }
}

fn parse_posture_kind(s: &str) -> PostureKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "sitting" | "sit" => PostureKind::Sitting,
        "standing" | "stand" => PostureKind::Standing,
        "lying" | "lie" => PostureKind::Lying,
        "head_down" => PostureKind::HeadDown,
        "lying_side" => PostureKind::LyingSide,
        "lying_back" => PostureKind::LyingBack,
        _ => PostureKind::Unknown,
    }
}

fn parse_gesture_kind(s: &str) -> Option<GestureKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nod" => Some(GestureKind::Nod),
        "shake" => Some(GestureKind::Shake),
        _ => None,
    }
}

fn parse_turn_kind(s: &str) -> Option<TurnKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "toward_her" | "toward" => Some(TurnKind::TowardHer),
        "away_from_her" | "away" => Some(TurnKind::AwayFromHer),
        "left" => Some(TurnKind::Left),
        "right" => Some(TurnKind::Right),
        _ => None,
    }
}

fn parse_micro_motion_kind(s: &str) -> Option<MicroMotionKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "bed_tossing" => Some(MicroMotionKind::BedTossing),
        "chair_lean_back" => Some(MicroMotionKind::ChairLeanBack),
        "desk_head_rest" => Some(MicroMotionKind::DeskHeadRest),
        "rhythmic_bob" => Some(MicroMotionKind::RhythmicBob),
        _ => None,
    }
}

fn parse_phone_state_kind(s: &str) -> Option<PhoneStateKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "charging" => Some(PhoneStateKind::Charging),
        "focused" => Some(PhoneStateKind::Focused),
        "settled" | "bedtime_settled" => Some(PhoneStateKind::Settled),
        "dark_room" => Some(PhoneStateKind::DarkRoom),
        "above_face" => Some(PhoneStateKind::AboveFace),
        "plugged_in" => Some(PhoneStateKind::PluggedIn),
        "late_wake" => Some(PhoneStateKind::LateWake),
        _ => None,
    }
}

impl SenseSocket for MobileSense {
    fn id(&self) -> SenseId {
        SenseId::Mobile
    }

    fn name(&self) -> &'static str {
        "sense.mobile"
    }

    fn health(&self) -> CapabilityHealth {
        self.health.read().clone()
    }

    fn start(&self) -> Result<()> {
        self.running.store(true, Ordering::Release);
        let health = if self.peer_connected.load(Ordering::Acquire) {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("no mobile peer connected")
        };
        *self.health.write() = health.clone();
        self.world.set_health("sense.mobile", health);
        Ok(())
    }

    fn stop(&self) {
        self.running.store(false, Ordering::Release);
        for slot in [
            SenseSlotId::Hr,
            SenseSlotId::SleepRest,
            SenseSlotId::Steps,
            SenseSlotId::Workout,
            SenseSlotId::AudioExposureLoud,
            SenseSlotId::Motion,
            SenseSlotId::HeadPosture,
            SenseSlotId::HeadGesture,
            SenseSlotId::HeadTurn,
            SenseSlotId::HeadMicro,
            SenseSlotId::MovingAway,
            SenseSlotId::StairsClimbed,
            SenseSlotId::PhonePowerFocus,
            SenseSlotId::Earbud,
            SenseSlotId::PhoneNight,
        ] {
            self.world.clear_sense_slot(slot);
        }
        self.world
            .spatiotemporal()
            .clear_domain(crate::senses::spatiotemporal::SenseDomain::Mobile);
        *self.health.write() = CapabilityHealth::DisabledByUser;
        self.world
            .set_health("sense.mobile", CapabilityHealth::DisabledByUser);
    }
}

pub mod service;
pub use service::{
    peer_id_from_session_hex, DirectMobileHostSink, HostSnapshotMeta, MobileClient,
    MobileRelayPolicy, MobileService, WasapiRelayCaptureFactory,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn mobile_sense_writes_all_15_telemetry_slots_and_head_pose() {
        let world = Arc::new(LiveWorld::new());
        let head_pose = Arc::new(SharedListenerHeadPose::default());
        let sense = MobileSense::new(Arc::clone(&world), Some(Arc::clone(&head_pose)));

        let now = 2000.0;
        let bio_slots = sense.ingest_telemetry_json(
            "biometrics",
            &json!({ "bpm": 106.0, "baseline_bpm": 68.0 }),
            now,
        );
        assert_eq!(bio_slots, vec![SenseSlotId::Hr]);

        let health_slots = sense.ingest_telemetry_json(
            "health",
            &json!({
                "sleep": { "in_bed_min": 420 },
                "activity": { "steps": 6500, "active": true },
                "workout": { "duration_mins": 35, "kind": "running" },
                "audio_exposure": { "level_db": 86.0 }
            }),
            now,
        );
        assert!(health_slots.contains(&SenseSlotId::SleepRest));
        assert!(health_slots.contains(&SenseSlotId::Steps));
        assert!(health_slots.contains(&SenseSlotId::Workout));
        assert!(health_slots.contains(&SenseSlotId::AudioExposureLoud));

        let life_slots = sense.ingest_telemetry_json(
            "life_state",
            &json!({
                "motion": { "activity": "walking", "stairs_climbed_floors": 4 },
                "head": {
                    "posture": "head_down",
                    "posture_secs": 320,
                    "gesture": "nod",
                    "turn": "toward_her",
                    "micro_motion": "desk_head_rest",
                    "yaw_deg": 18.5,
                    "pitch_deg": -7.0,
                    "roll_deg": 2.0,
                    "at_ms": 2_000_000u64
                },
                "location": { "moving_away_m": 85.0 },
                "device": {
                    "charging": true,
                    "earbud_connected": true,
                    "single_earbud_off": true,
                    "bedtime_settled": true
                }
            }),
            now,
        );

        let expected_all_15 = [
            SenseSlotId::Hr,
            SenseSlotId::SleepRest,
            SenseSlotId::Steps,
            SenseSlotId::Workout,
            SenseSlotId::AudioExposureLoud,
            SenseSlotId::Motion,
            SenseSlotId::HeadPosture,
            SenseSlotId::HeadGesture,
            SenseSlotId::HeadTurn,
            SenseSlotId::HeadMicro,
            SenseSlotId::MovingAway,
            SenseSlotId::StairsClimbed,
            SenseSlotId::PhonePowerFocus,
            SenseSlotId::Earbud,
            SenseSlotId::PhoneNight,
        ];
        assert_eq!(life_slots.len(), 10);
        for slot in expected_all_15 {
            assert!(
                world.get_sense_value(slot, now + 1.0).is_some(),
                "missing mobile telemetry slot {slot:?} in LiveWorld"
            );
        }
        assert_eq!(
            world.get_sense_value(SenseSlotId::Earbud, now + 1.0),
            Some(SlotValue::Earbud(EarbudStateKind::SingleOff))
        );

        let pose = head_pose.load().expect("head pose updated");
        assert!((pose.yaw_deg - 18.5).abs() < 1e-3);
        assert!((pose.pitch_deg + 7.0).abs() < 1e-3);
        assert!((pose.roll_deg - 2.0).abs() < 1e-3);
    }

    #[test]
    fn mobile_sense_stop_clears_persistent_phone_and_earbud_slots() {
        let world = Arc::new(LiveWorld::new());
        let sense = MobileSense::new(Arc::clone(&world), None);
        let now = 1000.0;
        let _ = sense.ingest(MobileTelemetryEvent::PhonePowerFocus {
            state: PhoneStateKind::Focused,
            at: now,
        });
        let _ = sense.ingest(MobileTelemetryEvent::Earbud(EarbudObservation {
            connected: true,
            left_in_ear: true,
            right_in_ear: true,
            at: now,
        }));
        let _ = sense.ingest(MobileTelemetryEvent::HeartRate {
            bpm: 95.0,
            baseline_bpm: 68.0,
            at: now,
        });
        assert_eq!(
            world.get_sense_value(SenseSlotId::PhonePowerFocus, now + 10.0),
            Some(SlotValue::PhonePowerFocus(PhoneStateKind::Focused))
        );
        assert_eq!(
            world.get_sense_value(SenseSlotId::Earbud, now + 10.0),
            Some(SlotValue::Earbud(EarbudStateKind::Connected))
        );

        sense.stop();
        assert!(
            world.get_sense_value(SenseSlotId::PhonePowerFocus, now + 20.0).is_none(),
            "MobileSense::stop must clear persistent PhonePowerFocus slot"
        );
        assert!(
            world.get_sense_value(SenseSlotId::Earbud, now + 20.0).is_none(),
            "MobileSense::stop must clear persistent Earbud slot"
        );
        assert!(world.get_sense_value(SenseSlotId::Hr, now + 20.0).is_none());
    }
}
