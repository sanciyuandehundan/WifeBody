//! Layer 2a (`senses/mobile`): Desktop-managed phone bridge + quantized mobile biometric/motion/head/
//! earbud/device telemetry sense -> writes ALL 15 mobile `SlotId`s into `LiveWorld` + `ListenerHeadPose`.
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use anyhow::{bail, ensure, Context, Result};
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Child,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, SystemTime},
};
use wife_core::{
    autostart::{AutoStartBackend, Win32RunRegistry},
    config::SharedListenerHeadPose,
    proc::{kill_tree, spawn_hidden},
};
use wife_mind::slots::{
    EarbudStateKind, GestureKind, HrLevel, MicroMotionKind, MotionKind, PhoneStateKind,
    PostureKind, SlotId, SlotValue, StepsActivity, TurnKind, WorkoutKind,
};

use crate::engines::traits::CapabilityHealth;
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

/// Plug-and-play mobile telemetry sense writing all 15 mobile `SlotId`s into `LiveWorld`
/// and updating shared `ListenerHeadPose` for binaural counter-rotation.
pub struct MobileSense {
    world: Arc<LiveWorld>,
    head_pose: RwLock<Option<Arc<SharedListenerHeadPose>>>,
    running: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl MobileSense {
    pub fn new(world: Arc<LiveWorld>, head_pose: Option<Arc<SharedListenerHeadPose>>) -> Self {
        let health = CapabilityHealth::Active;
        world.set_health("sense.mobile", health.clone());
        Self {
            world,
            head_pose: RwLock::new(head_pose),
            running: AtomicBool::new(true),
            health: RwLock::new(health),
        }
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
    pub fn ingest(&self, event: MobileTelemetryEvent) -> Option<SlotId> {
        if !self.running.load(Ordering::Acquire) {
            return None;
        }
        let (slot, val, at) = match event {
            MobileTelemetryEvent::HeartRate { bpm, baseline_bpm, at } => (
                SlotId::Hr,
                SlotValue::Hr(Self::quantize_hr(bpm, baseline_bpm)),
                at,
            ),
            MobileTelemetryEvent::SleepRest { hours, at } => {
                (SlotId::SleepRest, SlotValue::SleepRest { hours }, at)
            }
            MobileTelemetryEvent::Steps { steps, active, at } => (
                SlotId::Steps,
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
                (SlotId::Workout, SlotValue::Workout { mins, kind }, at)
            }
            MobileTelemetryEvent::AudioExposureLoud { at } => {
                (SlotId::AudioExposureLoud, SlotValue::AudioExposureLoud, at)
            }
            MobileTelemetryEvent::Motion { kind, at } => {
                (SlotId::Motion, SlotValue::Motion(kind), at)
            }
            MobileTelemetryEvent::HeadPosture { posture, secs, at } => (
                SlotId::HeadPosture,
                SlotValue::HeadPosture { posture, secs },
                at,
            ),
            MobileTelemetryEvent::HeadGesture { gesture, at } => {
                (SlotId::HeadGesture, SlotValue::HeadGesture(gesture), at)
            }
            MobileTelemetryEvent::HeadTurn { turn, at } => {
                (SlotId::HeadTurn, SlotValue::HeadTurn(turn), at)
            }
            MobileTelemetryEvent::HeadMicro { micro, at } => {
                (SlotId::HeadMicro, SlotValue::HeadMicro(micro), at)
            }
            MobileTelemetryEvent::MovingAway { meters, at } => {
                (SlotId::MovingAway, SlotValue::MovingAway { meters }, at)
            }
            MobileTelemetryEvent::StairsClimbed { floors, at } => {
                (SlotId::StairsClimbed, SlotValue::StairsClimbed { floors }, at)
            }
            MobileTelemetryEvent::PhonePowerFocus { state, at } => (
                SlotId::PhonePowerFocus,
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
                (SlotId::Earbud, SlotValue::Earbud(state), obs.at)
            }
            MobileTelemetryEvent::PhoneNight { state, at } => {
                (SlotId::PhoneNight, SlotValue::PhoneNight(state), at)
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
        self.world.set_slot(slot, val, at);
        self.world
            .emit_pulse(SensoryPulse::MobileTelemetry { slot, at });
        Some(slot)
    }

    /// Parse and ingest a mobile bridge telemetry JSON payload (`biometrics`, `health`,
    /// `life_state`, `motion`, `head`, `device`, `location`) writing ALL 15 mobile `SlotId`s
    /// plus `SharedListenerHeadPose` without silently dropping any field.
    pub fn ingest_telemetry_json(&self, kind: &str, body: &Value, at: f64) -> Vec<SlotId> {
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
                let hyst = crate::engines::traits::ServicesSpec::global()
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
        *self.health.write() = CapabilityHealth::Active;
        self.world
            .set_health("sense.mobile", CapabilityHealth::Active);
        Ok(())
    }

    fn stop(&self) {
        self.running.store(false, Ordering::Release);
        for slot in [
            SlotId::Hr,
            SlotId::SleepRest,
            SlotId::Steps,
            SlotId::Workout,
            SlotId::AudioExposureLoud,
            SlotId::Motion,
            SlotId::HeadPosture,
            SlotId::HeadGesture,
            SlotId::HeadTurn,
            SlotId::HeadMicro,
            SlotId::MovingAway,
            SlotId::StairsClimbed,
            SlotId::PhonePowerFocus,
            SlotId::Earbud,
            SlotId::PhoneNight,
        ] {
            self.world.clear_slot(slot);
        }
        self.world
            .spatiotemporal()
            .clear_domain(crate::senses::spatiotemporal::SenseDomain::Mobile);
        *self.health.write() = CapabilityHealth::DisabledByUser;
        self.world
            .set_health("sense.mobile", CapabilityHealth::DisabledByUser);
    }
}

#[derive(Deserialize)]
struct Control {
    port: u16,
    token: String,
    pid: u32,
}

#[derive(Clone)]
pub struct MobileClient {
    file: PathBuf,
    http: reqwest::Client,
    switch: mpsc::Sender<Option<bool>>,
}

impl MobileClient {
    fn control(&self) -> Result<Control> {
        Ok(serde_json::from_slice(&fs::read(&self.file).with_context(|| {
            wife_i18n::his()
                .error(wife_i18n::ErrKey::ErrorSvcMobileNotReady)
                .into_string()
        })?)?)
    }

    pub fn set_enabled(&self, enabled: bool) {
        let _ = self.switch.send(Some(enabled));
    }

    async fn request(&self, path: &str, body: Value) -> Result<Value> {
        let ctrl = self.control()?;
        let url = format!("http://127.0.0.1:{}/v1/{path}", ctrl.port);
        let req = if path == "status" {
            self.http.get(url)
        } else {
            self.http.post(url).json(&body)
        };
        let secs = match path {
            "shutdown" => 1,
            "mail" | "pan_guard" => 60,
            _ => 10,
        };
        let res = req
            .bearer_auth(ctrl.token)
            .timeout(Duration::from_secs(secs))
            .send()
            .await?;
        let status = res.status();
        let data: Value = res.json().await?;
        if !status.is_success() || data["ok"] == false {
            bail!(
                "{}",
                data["error"]
                    .as_str()
                    .or_else(|| data["message"].as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| wife_i18n::his()
                        .error(wife_i18n::ErrKey::ErrorSvcMobileReqFailed)
                        .into_string())
            );
        }
        Ok(data)
    }

    pub async fn status(&self) -> Result<Value> {
        self.request("status", Value::Null).await
    }
    pub async fn pair_begin(&self) -> Result<Value> {
        self.request("pair/begin", json!({})).await
    }
    pub async fn pair_cancel(&self) -> Result<Value> {
        self.request("pair/cancel", json!({})).await
    }
    pub async fn device_forget(&self, dev: &str) -> Result<Value> {
        self.request("device/forget", json!({"dev": dev})).await
    }
    pub async fn device_here_uri(&self, dev: &str) -> Result<Value> {
        self.request("device/here_uri", json!({"dev": dev})).await
    }
    pub async fn update_settings(&self, values: Value) -> Result<Value> {
        self.request("settings", values).await
    }
    pub async fn set_pan_guard(&self, enabled: bool) -> Result<Value> {
        self.request("pan_guard", json!({"enabled": enabled})).await
    }
    pub async fn save_mail(&self, config: Value) -> Result<Value> {
        self.request("mail", config).await
    }
    pub async fn clear_mail(&self) -> Result<Value> {
        self.request("mail/clear", json!({})).await
    }
}

pub struct MobileService {
    client: MobileClient,
    stop_flag: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

impl MobileService {
    pub fn start(root: &Path, port: u16, enabled: bool, rt: tokio::runtime::Handle) -> Result<Self> {
        let pc = root.join("mobile/pc");
        let (switch, rx) = mpsc::channel();
        let client = MobileClient {
            file: pc.join("data/ctrl.json"),
            http: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            switch,
        };
        let api = client.clone();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);
        let worker = thread::Builder::new().name("mobile".into()).spawn(move || {
            let mut process = None;
            while let Ok(command) = rx.recv() {
                if command == Some(true) {
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let running = match process.as_mut() {
                        Some(Process::Spawned(child)) => !matches!(child.try_wait(), Ok(Some(_))),
                        Some(Process::Adopted(pid)) => bridge_alive(*pid),
                        None => false,
                    };
                    if running {
                        continue;
                    }
                    match launch(&pc, port, &api, &rt, &stop_bg) {
                        Ok(p) => process = Some(p),
                        Err(e) => {
                            if !stop_bg.load(Ordering::Acquire) {
                                tracing::warn!("mobile service start failed: {e:#}");
                            }
                        }
                    }
                    continue;
                }
                if command == Some(false) {
                    if let Err(e) = Win32RunRegistry.delete("WifeBodyMobile") {
                        tracing::warn!("cancel mobile boot wait failed: {e}");
                    }
                }
                if let Some(p) = process.take() {
                    shutdown(&api, &rt, p);
                }
                if command.is_none() || stop_bg.load(Ordering::Acquire) {
                    break;
                }
            }
            if let Some(p) = process.take() {
                shutdown(&api, &rt, p);
            }
        })?;
        if enabled {
            client.set_enabled(true);
        }
        Ok(Self {
            client,
            stop_flag,
            worker: Some(worker),
        })
    }

    pub fn client(&self) -> MobileClient {
        self.client.clone()
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            let _ = self.client.switch.send(None);
            let _ = worker.join();
        }
    }
}

impl Drop for MobileService {
    fn drop(&mut self) {
        self.stop();
    }
}

fn bridge_alive(pid: u32) -> bool {
    use windows_sys::Win32::{
        Foundation::{CloseHandle, WAIT_TIMEOUT},
        System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE},
    };
    unsafe {
        let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if handle.is_null() {
            return false;
        }
        let alive = WaitForSingleObject(handle, 0) == WAIT_TIMEOUT;
        CloseHandle(handle);
        alive
    }
}

enum Process {
    Spawned(Child),
    Adopted(u32),
}

fn launch(
    pc: &Path,
    port: u16,
    api: &MobileClient,
    rt: &tokio::runtime::Handle,
    stop: &AtomicBool,
) -> Result<Process> {
    if stop.load(Ordering::Acquire) {
        bail!("mobile service launch cancelled before start");
    }
    let python = pc.join(".venv/Scripts/python.exe");
    ensure!(
        python.is_file() && pc.join("main.py").is_file(),
        "{}",
        wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileMissingEnv)
    );
    let binding = json!({
        "schema_version": 1,
        "wife_root": pc.parent().unwrap().parent().unwrap(),
        "addon_port": port
    });
    fs::write(
        pc.join("wife-binding.json"),
        serde_json::to_vec_pretty(&binding)?,
    )?;
    if let Ok(ctrl) = api.control() {
        if rt.block_on(api.status()).is_ok() {
            if !bridge_is_stale(pc, &api.file) {
                return Ok(Process::Adopted(ctrl.pid));
            }
            tracing::warn!("mobile bridge process older than source; restarting");
            shutdown(api, rt, Process::Adopted(ctrl.pid));
        } else {
            ensure!(
                !bridge_alive(ctrl.pid),
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileBridgeBusy)
            );
            let _ = fs::remove_file(&api.file);
        }
    }
    if stop.load(Ordering::Acquire) {
        bail!("mobile service launch cancelled before spawn");
    }
    let child = spawn_hidden(
        &python.to_string_lossy(),
        &["-X", "utf8", "main.py", "--headless"],
        Some(pc),
        false,
    )?;
    wait_for_bridge_ready(child, api, rt, stop)
}

fn wait_for_bridge_ready(
    mut child: Child,
    api: &MobileClient,
    rt: &tokio::runtime::Handle,
    stop: &AtomicBool,
) -> Result<Process> {
    for _ in 0..100 {
        if stop.load(Ordering::Acquire) {
            kill_tree(child.id());
            let _ = child.try_wait();
            bail!("mobile service launch cancelled during readiness wait");
        }
        ensure!(
            child.try_wait()?.is_none(),
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileBridgeExited)
        );
        if api.file.exists() && rt.block_on(api.status()).is_ok() {
            return Ok(Process::Spawned(child));
        }
        thread::sleep(Duration::from_millis(100));
    }
    kill_tree(child.id());
    let _ = child.try_wait();
    bail!(
        "{}",
        wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileBridgeNotReady)
    )
}

fn bridge_is_stale(pc: &Path, ctrl_file: &Path) -> bool {
    let modified = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
    let sources = fs::read_dir(pc.join("mobile"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .chain(std::iter::once(pc.join("main.py")))
        .filter(|p| p.extension().is_some_and(|e| e == "py"))
        .filter_map(|p| modified(&p));
    let newest: Option<SystemTime> = sources.max();
    matches!((modified(ctrl_file), newest), (Some(started), Some(newest)) if newest > started)
}

fn shutdown(api: &MobileClient, rt: &tokio::runtime::Handle, mut process: Process) {
    let mut sent = false;
    for _ in 0..20 {
        if !sent && api.file.exists() {
            let _ = rt.block_on(api.request("shutdown", json!({})));
            sent = true;
        }
        let done = match &mut process {
            Process::Spawned(p) => matches!(p.try_wait(), Ok(Some(_))),
            Process::Adopted(_) => !api.file.exists(),
        };
        if done {
            let _ = fs::remove_file(&api.file);
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    match process {
        Process::Spawned(mut p) => {
            kill_tree(p.id());
            let _ = p.try_wait();
        }
        Process::Adopted(pid) => {
            if api.control().is_ok_and(|c| c.pid == pid) {
                kill_tree(pid);
            }
        }
    }
    let _ = fs::remove_file(&api.file);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_bridge_process_is_detected_when_sources_are_newer() {
        let root = std::env::temp_dir().join(format!("wife_bridge_stale_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("mobile")).unwrap();
        fs::create_dir_all(root.join("data")).unwrap();
        let (main, her, ctrl) = (
            root.join("main.py"),
            root.join("mobile/her.py"),
            root.join("data/ctrl.json"),
        );
        for f in [&main, &her, &ctrl] {
            fs::write(f, "x").unwrap();
        }
        let at = |secs: u64| SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000 + secs);
        let touch = |f: &Path, t: SystemTime| {
            fs::File::options()
                .write(true)
                .open(f)
                .unwrap()
                .set_modified(t)
                .unwrap()
        };
        touch(&main, at(0));
        touch(&her, at(10));
        touch(&ctrl, at(100));
        assert!(!bridge_is_stale(&root, &ctrl));
        touch(&her, at(200));
        assert!(bridge_is_stale(&root, &ctrl));
        touch(&her, at(10));
        touch(&main, at(300));
        assert!(bridge_is_stale(&root, &ctrl));
        assert!(!bridge_is_stale(&root, &root.join("data/none.json")));
        let _ = fs::remove_dir_all(&root);
    }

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
        assert_eq!(bio_slots, vec![SlotId::Hr]);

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
        assert!(health_slots.contains(&SlotId::SleepRest));
        assert!(health_slots.contains(&SlotId::Steps));
        assert!(health_slots.contains(&SlotId::Workout));
        assert!(health_slots.contains(&SlotId::AudioExposureLoud));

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
            SlotId::Hr,
            SlotId::SleepRest,
            SlotId::Steps,
            SlotId::Workout,
            SlotId::AudioExposureLoud,
            SlotId::Motion,
            SlotId::HeadPosture,
            SlotId::HeadGesture,
            SlotId::HeadTurn,
            SlotId::HeadMicro,
            SlotId::MovingAway,
            SlotId::StairsClimbed,
            SlotId::PhonePowerFocus,
            SlotId::Earbud,
            SlotId::PhoneNight,
        ];
        assert_eq!(life_slots.len(), 10);
        for slot in expected_all_15 {
            assert!(
                world.get_slot(slot, now + 1.0).is_some(),
                "missing mobile telemetry slot {slot:?} in LiveWorld"
            );
        }
        assert_eq!(
            world.get_slot(SlotId::Earbud, now + 1.0),
            Some(SlotValue::Earbud(EarbudStateKind::SingleOff))
        );

        let pose = head_pose.load().expect("head pose updated");
        assert!((pose.yaw_deg - 18.5).abs() < 1e-3);
        assert!((pose.pitch_deg + 7.0).abs() < 1e-3);
        assert!((pose.roll_deg - 2.0).abs() < 1e-3);
    }

    #[cfg(windows)]
    #[test]
    fn wait_for_bridge_ready_aborts_immediately_and_kills_child_on_stop_flag() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (switch, _rx) = mpsc::channel();
        let tmp = std::env::temp_dir().join(format!("wife_mob_cancel_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let api = MobileClient {
            file: tmp.join("never_created_ctrl.json"),
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            switch,
        };
        let child = spawn_hidden(
            "cmd.exe",
            &["/C", "ping -n 30 127.0.0.1 >nul"],
            None,
            false,
        )
        .expect("spawn dummy long-lived child");
        let pid = child.id();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let canceler = thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            stop_bg.store(true, Ordering::SeqCst);
        });
        let started = std::time::Instant::now();
        let res = wait_for_bridge_ready(child, &api, rt.handle(), &stop);
        let elapsed = started.elapsed();
        canceler.join().unwrap();
        assert!(res.is_err(), "cancelled launch must return Err");
        assert!(
            elapsed < Duration::from_secs(2),
            "launch poll loop must abort promptly on stop flag, took {:?}",
            elapsed
        );
        // Give OS a brief tick to finalize handle teardown and verify child is terminated.
        thread::sleep(Duration::from_millis(50));
        assert!(!bridge_alive(pid), "cancelled launch child pid={pid} must be terminated");
        let _ = fs::remove_dir_all(&tmp);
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
            world.get_slot(SlotId::PhonePowerFocus, now + 10.0),
            Some(SlotValue::PhonePowerFocus(PhoneStateKind::Focused))
        );
        assert_eq!(
            world.get_slot(SlotId::Earbud, now + 10.0),
            Some(SlotValue::Earbud(EarbudStateKind::Connected))
        );

        sense.stop();
        assert!(
            world.get_slot(SlotId::PhonePowerFocus, now + 20.0).is_none(),
            "MobileSense::stop must clear persistent PhonePowerFocus slot"
        );
        assert!(
            world.get_slot(SlotId::Earbud, now + 20.0).is_none(),
            "MobileSense::stop must clear persistent Earbud slot"
        );
        assert!(world.get_slot(SlotId::Hr, now + 20.0).is_none());
    }
}
