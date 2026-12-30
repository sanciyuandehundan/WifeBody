//! Layer 2a (`senses/camera`): Desktop/mobile camera observation, dark-frame check,
//! `MicroExpressionGate`, and third-person presence detection -> writes `SlotId::{CameraScene, MicroExpr}`.
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use anyhow::{bail, Result};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority, PreferencePolicy};
use wife_mind::slots::{ExpressionKind, SenseSlotId, SlotPowerState, SlotValue};

use crate::models::rgb_frame::RgbFrame;
use crate::models::traits::{is_dark_image_bytes, CapabilityHealth, ImageSemantic, ServicesSpec};
use crate::senses::spatiotemporal::{
    CameraPhysicalInput, CameraSemanticCheckpointInput, SenseDomain,
};
use crate::senses::text_sanitize::{clean_sensor_line, sanitize_sensor_output};
use crate::senses::world_state::{CaptureStamp, FrameOrigin, FrameSource, LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicroExpressionKind {
    SilentSmile,
    Frown,
    SilentSigh,
}

impl MicroExpressionKind {
    /// Natural-language description for mind context.
    pub fn label(self) -> String {
        match self {
            Self::SilentSmile => wife_i18n::global().her().text(wife_i18n::PromptKey::VisionCueSmile).into_string(),
            Self::Frown => wife_i18n::global().her().text(wife_i18n::PromptKey::VisionCueFrown).into_string(),
            Self::SilentSigh => wife_i18n::global().her().text(wife_i18n::PromptKey::VisionCueSigh).into_string(),
        }
    }
}

/// Micro-expression cue parsed from a single frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroExpressionCue {
    pub kind: MicroExpressionKind,
    pub confidence: f32,
}

/// Single source of truth JSON Schema for camera VLM observations (`AuxVlmCamera` / `VisionCueCameraJson`).
pub fn camera_observation_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "required": ["visible", "description", "speaking", "occluded", "expression", "confidence"],
        "additionalProperties": false,
        "properties": {
            "visible": { "type": "boolean" },
            "description": { "type": "string", "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS },
            "speaking": { "type": "boolean" },
            "occluded": { "type": "boolean" },
            "expression": { "type": "string", "enum": ["none", "smile", "frown", "sigh"] },
            "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
        }
    })
}

pub fn observation_format() -> String { wife_i18n::global().her().text(wife_i18n::PromptKey::VisionCueCameraJson).into_string() }
pub fn camera_format() -> String { wife_i18n::global().her().text(wife_i18n::PromptKey::VisionCueCameraFmt).into_string() }

pub struct Observation {
    pub description: String,
    pub cue: Option<MicroExpressionCue>,
}

pub fn observation(raw: &str) -> Option<Observation> {
    let v = wife_mind::protocol::sensor_object(raw)?;
    if v["visible"] != true {
        return None;
    }
    let description = sanitize_sensor_output(v["description"].as_str()?)?;
    let cue = parse_micro_expression_cue(&v);
    Some(Observation { description, cue })
}

fn parse_micro_expression_cue(v: &serde_json::Value) -> Option<MicroExpressionCue> {
    if v["speaking"] != false || v["occluded"] != false {
        return None;
    }
    let kind = match v["expression"].as_str()? {
        "smile" => MicroExpressionKind::SilentSmile,
        "frown" => MicroExpressionKind::Frown,
        "sigh" => MicroExpressionKind::SilentSigh,
        _ => return None,
    };
    let confidence = v["confidence"].as_f64()? as f32;
    if !(0.0..=1.0).contains(&confidence) {
        return None;
    }
    Some(MicroExpressionCue { kind, confidence })
}

/// Micro-expression gate parameters: consecutive-frame confirmation + cooldown deduplication to ignore blinks or lighting flicker.
#[derive(Debug, Clone)]
pub struct MicroExpressionGateConfig {
    pub min_confidence: f32,
    pub min_consecutive_frames: usize,
    pub cooldown: Duration,
}

impl Default for MicroExpressionGateConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.72,
            min_consecutive_frames: 2,
            cooldown: Duration::from_secs(20),
        }
    }
}

/// False-positive gate active only when `PreferencePolicy::camera_enabled == true`.
pub struct MicroExpressionGate {
    config: MicroExpressionGateConfig,
    pending_kind: Option<MicroExpressionKind>,
    streak: usize,
    last_emitted: Option<(MicroExpressionKind, Instant)>,
}

impl Default for MicroExpressionGate {
    fn default() -> Self {
        Self::new(MicroExpressionGateConfig::default())
    }
}

impl MicroExpressionGate {
    pub fn new(config: MicroExpressionGateConfig) -> Self {
        Self {
            config,
            pending_kind: None,
            streak: 0,
            last_emitted: None,
        }
    }

    pub fn reset(&mut self) {
        self.pending_kind = None;
        self.streak = 0;
    }

    /// Evaluates one frame output; passes only when camera is enabled, confidence meets threshold, consecutive frames agree, and cooldown has elapsed.
    pub fn observe(
        &mut self,
        policy: &PreferencePolicy,
        observed: Option<MicroExpressionCue>,
        now: Instant,
    ) -> Option<MicroExpressionCue> {
        if !policy.camera_enabled {
            self.reset();
            return None;
        }
        let Some(cue) = observed else {
            self.reset();
            return None;
        };
        if cue.confidence < self.config.min_confidence {
            self.reset();
            return None;
        }

        if self.pending_kind == Some(cue.kind) {
            self.streak += 1;
        } else {
            self.pending_kind = Some(cue.kind);
            self.streak = 1;
        }

        if self.streak < self.config.min_consecutive_frames.max(1) {
            return None;
        }

        if let Some((prev_kind, prev_at)) = self.last_emitted {
            if prev_kind == cue.kind && now.saturating_duration_since(prev_at) < self.config.cooldown
            {
                return None;
            }
        }

        self.last_emitted = Some((cue.kind, now));
        self.streak = 0;
        Some(cue)
    }
}



fn camera_unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Optional webcam / camera hardware frame provider for periodic `CameraSense` polling.
pub trait CameraFrameSource: Send + Sync {
    fn capture_frame(&self) -> Result<Option<Arc<RgbFrame>>>;
}

/// Optional third-person-behind-him visual detector hook evaluated on each camera frame.
pub type ThirdPersonVisualHook = Arc<dyn Fn(&RgbFrame, &str) -> bool + Send + Sync>;

/// Typed configuration for `CameraSense::with_config` (<= 5 fields, zero positional bools).
pub struct CameraSenseConfig {
    pub policy: Option<Arc<PolicyAuthority>>,
    pub frame_source: Option<Arc<dyn CameraFrameSource>>,
    pub poll_interval: Duration,
    pub is_busy: Option<Arc<AtomicBool>>,
    pub third_person_detector: Option<ThirdPersonVisualHook>,
}

impl Default for CameraSenseConfig {
    fn default() -> Self {
        Self {
            policy: None,
            frame_source: None,
            poll_interval: Duration::from_secs(3),
            is_busy: None,
            third_person_detector: None,
        }
    }
}

/// Typed observation input for `CameraSense::observe_frame` (<= 5 params).
pub struct CameraFrameInput {
    pub frame: Arc<RgbFrame>,
    pub raw_vlm_json: Option<String>,
    pub third_person_detected: bool,
    pub at: f64,
    pub origin: FrameOrigin,
}

impl CameraFrameInput {
    pub fn desktop(frame: Arc<RgbFrame>, raw_vlm_json: Option<String>, third_person_detected: bool, at: f64) -> Self {
        Self {
            frame,
            raw_vlm_json,
            third_person_detected,
            at,
            origin: FrameOrigin::Desktop,
        }
    }

    pub fn mobile(peer_id: u64, frame: Arc<RgbFrame>, raw_vlm_json: Option<String>, at: f64) -> Self {
        Self {
            frame,
            raw_vlm_json,
            third_person_detected: false,
            at,
            origin: FrameOrigin::Mobile(peer_id),
        }
    }
}

struct CameraQueueState {
    pending: Option<(CaptureStamp, CameraFrameInput)>,
    explicit_poll: bool,
}

struct CameraCore {
    world: Arc<LiveWorld>,
    vlm: Option<Arc<dyn ImageSemantic>>,
    policy: Arc<PolicyAuthority>,
    frame_source: Option<Arc<dyn CameraFrameSource>>,
    is_busy: Option<Arc<AtomicBool>>,
    third_person_detector: Option<ThirdPersonVisualHook>,
    poll_interval: Duration,
    gate: Mutex<MicroExpressionGate>,
    running: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl CameraCore {
    fn clear_stale_camera_state(&self) {
        self.gate.lock().reset();
        self.world.clear_sense_slot(SenseSlotId::CameraScene);
        self.world.clear_sense_slot(SenseSlotId::MicroExpr);
        self.world.clear_sense_slot(SenseSlotId::CameraTrend);
        self.world.clear_latest_camera_frame();
        self.world.spatiotemporal().clear_domain(SenseDomain::Camera);
    }

    fn camera_allowed(&self) -> bool {
        self.policy.snapshot().preferences.camera_enabled
    }

    fn on_policy_update(&self, effective: &EffectivePolicy) {
        self.world
            .set_source_enabled(FrameSource::Camera, effective.preferences.camera_enabled);
        if !effective.preferences.camera_enabled {
            self.clear_stale_camera_state();
        }
    }

    fn observe_frame(&self, stamp: CaptureStamp, input: CameraFrameInput) -> Result<Option<Observation>> {
        if !self.running.load(Ordering::Acquire) {
            bail!("camera sense stopped");
        }
        if !self.camera_allowed() {
            self.clear_stale_camera_state();
            return Ok(None);
        }
        if CameraSense::is_dark_rgb_frame(&input.frame) {
            self.clear_stale_camera_state();
            return Ok(None);
        }
        let raw_json = match input.raw_vlm_json {
            Some(raw) => raw,
            None => {
                let Some(ref vlm) = self.vlm else {
                    let reason = "camera ImageSemantic VLM unavailable";
                    *self.health.write() = CapabilityHealth::unavailable(reason);
                    self.world
                        .set_health("sense.camera", CapabilityHealth::unavailable(reason));
                    bail!("{reason}");
                };
                vlm.describe_rgb(&input.frame, &camera_format())?
            }
        };
        let explicit_visible = wife_mind::protocol::sensor_object(&raw_json)
            .and_then(|v| v.get("visible").and_then(|b| b.as_bool()));
        let obs = observation(&raw_json);
        let desc = if explicit_visible == Some(false) {
            String::new()
        } else {
            obs.as_ref()
                .map(|o| o.description.clone())
                .or_else(|| clean_sensor_line(&raw_json))
                .unwrap_or_default()
        };
        let person_visible = match explicit_visible {
            Some(v) => v,
            None => obs.is_some() || !desc.is_empty(),
        };

        let third_person = input.third_person_detected
            || self
                .third_person_detector
                .as_ref()
                .is_some_and(|det| det(&input.frame, &desc));

        if !self.camera_allowed()
            || !self
                .world
                .store_frame_with_origin(stamp, input.origin, Arc::clone(&input.frame), input.at)
        {
            return Ok(None);
        }
        if !desc.is_empty() {
            self.world
                .set_sense_power(SenseSlotId::CameraScene, SlotPowerState::On);
            self.world.set_sense_value(
                SenseSlotId::CameraScene,
                SlotValue::CameraScene {
                    description: desc.clone(),
                },
                input.at,
            );
        }
        if let Some(ref o) = obs {
            let cam_policy = self.policy.snapshot();
            if let Some(cue) = self.gate.lock().observe(
                &cam_policy.preferences,
                o.cue.clone(),
                Instant::now(),
            ) {
                let kind = match cue.kind {
                    MicroExpressionKind::SilentSmile => ExpressionKind::SilentSmile,
                    MicroExpressionKind::Frown => ExpressionKind::Frown,
                    MicroExpressionKind::SilentSigh => ExpressionKind::SilentSigh,
                };
                self.world
                    .set_sense_power(SenseSlotId::MicroExpr, SlotPowerState::On);
                self.world
                    .set_sense_value(SenseSlotId::MicroExpr, SlotValue::MicroExpr(kind), input.at);
            }
        }
        if third_person {
            let hold = ServicesSpec::global().camera.person_behind_cooldown_secs;
            self.world.mark_third_person_present(hold, input.at);
        }
        // Update cross-modal spatiotemporal camera tracking (luminance/CCT, posture stillness,
        // and low-frequency in-memory semantic checkpoint comparisons). Zero disk persistence.
        let posture_hint = match self.world.get_sense_value(SenseSlotId::HeadPosture, input.at) {
            Some(SlotValue::HeadPosture { posture, .. }) => Some(posture),
            _ => None,
        };
        let mut st_events = self
            .world
            .spatiotemporal()
            .observe_camera_frame(&CameraPhysicalInput {
                frame: &input.frame,
                person_visible,
                user_active: self.world.is_user_active(input.at),
                posture_hint,
                at: input.at,
            });
        if let Some(ref vlm) = self.vlm {
            if !desc.is_empty() {
                match self
                    .world
                    .spatiotemporal()
                    .evaluate_camera_semantic_checkpoint(&CameraSemanticCheckpointInput {
                        frame: &input.frame,
                        current_description: &desc,
                        vlm: vlm.as_ref(),
                        at: input.at,
                    }) {
                    Ok(Some(sem_obs)) => st_events.push(sem_obs),
                    Ok(None) => {}
                    Err(e) => {
                        tracing::debug!("camera semantic checkpoint skipped: {e:#}");
                    }
                }
            }
        }
        if !st_events.is_empty() {
            self.world.emit_spatiotemporal_observations(st_events);
        }
        // Single authoritative pulse per capture (carries frame, description, and third_person_detected).
        self.world.emit_pulse(SensoryPulse::CameraFrame {
            frame: input.frame,
            description: desc,
            third_person_detected: third_person,
            at: input.at,
        });
        if self.frame_source.is_some() {
            *self.health.write() = CapabilityHealth::Active;
            self.world
                .set_health("sense.camera", CapabilityHealth::Active);
        }
        Ok(obs)
    }

    fn poll_source_once(&self, explicit: bool) {
        if !self.camera_allowed() {
            self.clear_stale_camera_state();
            return;
        }
        if !explicit
            && self
                .is_busy
                .as_ref()
                .is_some_and(|b| b.load(Ordering::Acquire))
        {
            return;
        }
        let Some(ref src) = self.frame_source else {
            return;
        };
        let stamp = self.world.start_capture(FrameSource::Camera);
        let at = camera_unix_now();
        match src.capture_frame() {
            Ok(Some(frame)) => {
                if let Err(e) = self.observe_frame(stamp, CameraFrameInput::desktop(frame, None, false, at)) {
                    tracing::warn!("camera worker observe_frame failed: {e:#}");
                }
            }
            Ok(None) => self.clear_stale_camera_state(),
            Err(e) => {
                self.clear_stale_camera_state();
                tracing::warn!("camera frame capture failed: {e:#}");
            }
        }
    }
}

/// Plug-and-play camera sense writing `SlotId::{CameraScene, MicroExpr}` and broadcasting
/// `SensoryPulse::{CameraFrame, CameraGlance, ThirdPersonVisual}`.
pub struct CameraSense {
    core: Arc<CameraCore>,
    queue: Arc<(StdMutex<CameraQueueState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl CameraSense {
    pub fn new(world: Arc<LiveWorld>, vlm: Option<Arc<dyn ImageSemantic>>) -> Self {
        Self::with_config(world, vlm, CameraSenseConfig::default())
    }

    /// Construct `CameraSense` with policy, optional periodic webcam source, busy guard, and third-person hook.
    pub fn with_config(
        world: Arc<LiveWorld>,
        vlm: Option<Arc<dyn ImageSemantic>>,
        config: CameraSenseConfig,
    ) -> Self {
        let spec = &ServicesSpec::global().camera;
        let cfg = MicroExpressionGateConfig {
            cooldown: Duration::from_secs_f64(spec.micro_expr_cooldown_secs),
            min_confidence: spec.micro_expr_min_confidence as f32,
            ..Default::default()
        };
        let health = match (&vlm, &config.frame_source) {
            (None, _) => CapabilityHealth::unavailable("no vision model loaded"),
            (Some(_), None) => CapabilityHealth::unavailable("no camera source attached"),
            (Some(_), Some(_)) => CapabilityHealth::Active,
        };
        world.set_health("sense.camera", health.clone());
        let core = Arc::new(CameraCore {
            world,
            vlm,
            policy: config
                .policy
                .unwrap_or_else(|| Arc::new(PolicyAuthority::default())),
            frame_source: config.frame_source,
            is_busy: config.is_busy,
            third_person_detector: config.third_person_detector,
            poll_interval: config.poll_interval.max(Duration::from_millis(20)),
            gate: Mutex::new(MicroExpressionGate::new(cfg)),
            running: AtomicBool::new(true),
            health: RwLock::new(health),
        });
        Self {
            core,
            queue: Arc::new((
                StdMutex::new(CameraQueueState {
                    pending: None,
                    explicit_poll: false,
                }),
                Condvar::new(),
            )),
            worker: Mutex::new(None),
        }
    }

    /// Active revocation handler invoked whenever `PolicyAuthority` publishes a new policy.
    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        self.core.on_policy_update(effective);
    }

    /// Physical dark-frame check on encoded JPEG/PNG bytes (genuine hardware reality).
    pub fn is_dark_encoded_frame(bytes: &[u8]) -> bool {
        is_dark_image_bytes(bytes)
    }

    /// Physical dark-frame check on packed RGB24 frame.
    pub fn is_dark_rgb_frame(frame: &RgbFrame) -> bool {
        if frame.rgb.len() < 3 {
            return true;
        }
        let step = (frame.rgb.len() / 3 / 1024).max(1);
        let mut sum = 0.0f64;
        let mut count = 0u64;
        let mut i = 0usize;
        while i + 2 < frame.rgb.len() {
            let r = frame.rgb[i] as f64;
            let g = frame.rgb[i + 1] as f64;
            let b = frame.rgb[i + 2] as f64;
            sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            count += 1;
            i += step * 3;
        }
        if count == 0 {
            return true;
        }
        (sum / count as f64) <= ServicesSpec::global().camera.dark_luma_threshold
    }

    /// Enqueue a mobile/desktop camera frame for asynchronous observation by the worker thread.
    pub fn submit_frame(&self, input: CameraFrameInput) {
        if let Ok(mut q) = self.queue.0.lock() {
            if q.pending.as_ref().is_some_and(|(_, prev)| prev.at > input.at) {
                return;
            }
            q.pending = Some((self.core.world.start_capture(FrameSource::Camera), input));
            self.queue.1.notify_all();
        }
    }

    /// Wake the background camera worker immediately for an on-demand webcam glance.
    pub fn request_glance(&self) {
        if let Ok(mut q) = self.queue.0.lock() {
            q.explicit_poll = true;
            self.queue.1.notify_all();
        }
    }

    /// Ingest a camera RGB frame; updates `LiveWorld` (`CameraScene`, `MicroExpr`, third-person hold)
    /// and emits zero-copy `SensoryPulse::CameraFrame` (and `ThirdPersonVisual` if another person is behind him).
    pub fn observe_frame(&self, input: CameraFrameInput) -> Result<Option<Observation>> {
        self.observe_captured(self.core.world.start_capture(FrameSource::Camera), input)
    }

    pub(crate) fn observe_captured(&self, stamp: CaptureStamp, input: CameraFrameInput) -> Result<Option<Observation>> {
        self.core.observe_frame(stamp, input)
    }
}

impl SenseSocket for CameraSense {
    fn id(&self) -> SenseId {
        SenseId::Camera
    }

    fn name(&self) -> &'static str {
        "sense.camera"
    }

    fn health(&self) -> CapabilityHealth {
        self.core.health.read().clone()
    }

    fn start(&self) -> Result<()> {
        if self.core.vlm.is_none() {
            let reason = "no vision model loaded";
            *self.core.health.write() = CapabilityHealth::unavailable(reason);
            self.core
                .world
                .set_health("sense.camera", CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        let mut guard = self.worker.lock();
        if guard.is_some() && self.core.running.load(Ordering::Acquire) {
            return Ok(());
        }
        self.core.running.store(true, Ordering::Release);
        let core = Arc::clone(&self.core);
        let queue = Arc::clone(&self.queue);
        let handle = std::thread::Builder::new()
            .name("camera-vision-worker".into())
            .spawn(move || {
                while core.running.load(Ordering::Acquire) {
                    let (queued, explicit) = {
                        let Ok(mut st) = queue.0.lock() else {
                            break;
                        };
                        if st.pending.is_none() && !st.explicit_poll {
                            let Ok((next, _)) = queue.1.wait_timeout_while(
                                st,
                                core.poll_interval,
                                |s| {
                                    core.running.load(Ordering::Acquire)
                                        && s.pending.is_none()
                                        && !s.explicit_poll
                                },
                            ) else {
                                break;
                            };
                            st = next;
                        }
                        if !core.running.load(Ordering::Acquire) {
                            break;
                        }
                        (st.pending.take(), std::mem::take(&mut st.explicit_poll))
                    };
                    if let Some((stamp, frame_in)) = queued {
                        if let Err(e) = core.observe_frame(stamp, frame_in) {
                            tracing::warn!("camera queued frame observation failed: {e:#}");
                        }
                    } else {
                        core.poll_source_once(explicit);
                    }
                }
            })?;
        *guard = Some(handle);
        let health = if self.core.vlm.is_some() && self.core.frame_source.is_some() {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("no camera source attached")
        };
        *self.core.health.write() = health.clone();
        self.core.world.set_health("sense.camera", health);
        Ok(())
    }

    fn stop(&self) {
        self.core.running.store(false, Ordering::Release);
        if let Ok(mut st) = self.queue.0.lock() {
            st.pending = None;
            st.explicit_poll = false;
        }
        self.queue.1.notify_all();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        self.core.clear_stale_camera_state();
        *self.core.health.write() = CapabilityHealth::DisabledByUser;
        self.core
            .world
            .set_health("sense.camera", CapabilityHealth::DisabledByUser);
    }
}

impl Drop for CameraSense {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeCamVlm;
    impl ImageSemantic for FakeCamVlm {
        fn describe_rgb(&self, _frame: &Arc<RgbFrame>, _prompt: &str) -> Result<String> {
            Ok(r#"{"visible":true,"description":"sitting at desk with someone walking past behind","speaking":false,"occluded":false,"expression":"none","confidence":0.2}"#.into())
        }
    }

    struct FakeCamSource {
        frame: Arc<RgbFrame>,
    }
    impl CameraFrameSource for FakeCamSource {
        fn capture_frame(&self) -> Result<Option<Arc<RgbFrame>>> {
            Ok(Some(Arc::clone(&self.frame)))
        }
    }

    #[test]
    fn camera_sense_worker_observes_frames_and_clears_on_privacy_disable() {
        let world = Arc::new(LiveWorld::new());
        let policy = Arc::new(PolicyAuthority::default());
        let bright = Arc::new(RgbFrame::new(32, 24, vec![160u8; 32 * 24 * 3]).unwrap());

        let sense = CameraSense::with_config(
            Arc::clone(&world),
            Some(Arc::new(FakeCamVlm)),
            CameraSenseConfig {
                policy: Some(Arc::clone(&policy)),
                frame_source: Some(Arc::new(FakeCamSource {
                    frame: Arc::clone(&bright),
                })),
                poll_interval: Duration::from_millis(30),
                is_busy: None,
                third_person_detector: Some(Arc::new(|_f, desc| desc.contains("behind"))),
            },
        );
        sense.start().expect("camera worker starts");
        sense.request_glance();

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let now = camera_unix_now();
            if world.get_sense_value(SenseSlotId::CameraScene, now).is_some() && world.third_person_present(now)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let now = camera_unix_now();
        assert!(world.get_sense_value(SenseSlotId::CameraScene, now).is_some());
        assert!(world.third_person_present(now));
        assert!(world.latest_camera_frame(10.0, now).is_some());

        // Disable camera permission -> clears stale slots and frame cleanly.
        let mut hw = policy.snapshot().hardware.clone();
        hw.camera = false;
        policy.update_hardware(hw);
        sense.on_policy_update(&policy.snapshot());
        sense.request_glance();
        let deadline2 = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline2 {
            let t = camera_unix_now();
            if world.get_sense_value(SenseSlotId::CameraScene, t).is_none()
                && world.latest_camera_frame(10.0, t).is_none()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let t = camera_unix_now();
        assert!(world.get_sense_value(SenseSlotId::CameraScene, t).is_none());
        assert!(world.latest_camera_frame(10.0, t).is_none());
        assert!(world.spatiotemporal().active_observations(t).is_empty());
        sense.stop();
        assert_eq!(sense.health(), CapabilityHealth::DisabledByUser);
    }

    #[test]
    fn camera_sense_spatiotemporal_darkening_emits_pulse_and_respects_camera_disabled() {
        let world = Arc::new(LiveWorld::new());
        let mut rx = world.subscribe();
        let policy = Arc::new(PolicyAuthority::default());

        let sense = CameraSense::with_config(
            Arc::clone(&world),
            Some(Arc::new(FakeCamVlm)),
            CameraSenseConfig {
                policy: Some(Arc::clone(&policy)),
                frame_source: None,
                poll_interval: Duration::from_millis(50),
                is_busy: None,
                third_person_detector: None,
            },
        );
        let raw = r#"{"visible":true,"description":"sitting at desk","speaking":false,"occluded":false,"expression":"none","confidence":0.1}"#;
        let bright = Arc::new(RgbFrame::from_solid(64, 36, [130, 125, 115]));
        let dim = Arc::new(RgbFrame::from_solid(64, 36, [36, 40, 48]));

        // Bright baseline then sustained dim frames while active -> emits SpatiotemporalChange.
        sense
            .observe_frame(CameraFrameInput::desktop(bright, Some(raw.into()), false, 1000.0))
            .unwrap();
        sense
            .observe_frame(CameraFrameInput::desktop(Arc::clone(&dim), Some(raw.into()), false, 1100.0))
            .unwrap();
        sense
            .observe_frame(CameraFrameInput::desktop(Arc::clone(&dim), Some(raw.into()), false, 2500.0))
            .unwrap();

        let mut saw_st_pulse = false;
        while let Ok(pulse) = rx.try_recv() {
            if matches!(pulse, SensoryPulse::SpatiotemporalChange { .. }) {
                saw_st_pulse = true;
            }
        }
        assert!(saw_st_pulse, "expected SpatiotemporalChange pulse on camera darkening");
        assert!(!world.spatiotemporal().active_observations(2500.0).is_empty());

        // Disabling camera privacy gate purges spatiotemporal state and emits zero triggers.
        let mut hw_off = wife_mind::policy::HardwareMasterPolicy::default();
        hw_off.camera = false;
        let eff_off = policy.update_hardware(hw_off);
        sense.on_policy_update(&eff_off);
        let res = sense
            .observe_frame(CameraFrameInput::desktop(dim, Some(raw.into()), false, 2600.0))
            .unwrap();
        assert!(res.is_none());
        assert!(world.spatiotemporal().active_observations(2600.0).is_empty());
    }

    #[test]
    fn camera_explicit_visible_false_resets_sedentary_posture_bout() {
        let world = Arc::new(LiveWorld::new());
        let sense = CameraSense::new(Arc::clone(&world), None);
        let frame = Arc::new(RgbFrame::from_solid(64, 36, [120, 120, 120]));
        let seated_json = r#"{"visible":true,"description":"sitting at desk","speaking":false,"occluded":false,"expression":"none","confidence":0.2}"#;
        let absent_json = r#"{"visible":false,"description":"","speaking":false,"occluded":false,"expression":"none","confidence":0.0}"#;

        for step in 0..=30 {
            let t = (step * 60) as f64;
            let _ = sense
                .observe_frame(CameraFrameInput::desktop(Arc::clone(&frame), Some(seated_json.into()), false, t))
                .unwrap();
        }
        assert!(world.spatiotemporal().camera_seated_secs(1800.0) >= 1700.0);

        // User walks away -> VLM returns explicit visible=false with empty description.
        // Consecutive absent frames (>= posture_reset_min_samples) reset the sedentary bout
        // and must NOT write raw JSON into CameraScene.
        for t in [1860.0, 1920.0, 1980.0] {
            let _ = sense
                .observe_frame(CameraFrameInput::desktop(Arc::clone(&frame), Some(absent_json.into()), false, t))
                .unwrap();
        }
        assert!(
            world.spatiotemporal().camera_seated_secs(1980.0) < 1.0,
            "explicit visible=false must reset sedentary posture bout"
        );
        if let Some(SlotValue::CameraScene { description }) = world.get_sense_value(SenseSlotId::CameraScene, 1980.0) {
            assert!(
                !description.contains("\"visible\":false"),
                "raw JSON must never leak into CameraScene description: {description}"
            );
        }
    }

    #[test]
    fn camera_health_active_only_when_vlm_and_frame_source_attached() {
        // 1. VLM present, no local camera source -> Unavailable both at init and after start().
        let world_no_src = Arc::new(LiveWorld::new());
        let sense_no_src = CameraSense::with_config(
            Arc::clone(&world_no_src),
            Some(Arc::new(FakeCamVlm)),
            CameraSenseConfig {
                frame_source: None,
                ..Default::default()
            },
        );
        assert_eq!(
            sense_no_src.health(),
            CapabilityHealth::unavailable("no camera source attached")
        );
        assert_eq!(
            world_no_src.health_of("sense.camera"),
            Some(CapabilityHealth::unavailable("no camera source attached"))
        );
        sense_no_src.start().expect("worker starts for inbound mobile frames");
        assert_eq!(
            sense_no_src.health(),
            CapabilityHealth::unavailable("no camera source attached"),
            "start() must NEVER mark sense.camera Active without a local frame_source"
        );
        sense_no_src.stop();

        // 2. No VLM -> Unavailable("no vision model loaded") and start() fails closed.
        let world_no_vlm = Arc::new(LiveWorld::new());
        let bright = Arc::new(RgbFrame::from_solid(16, 16, [120, 120, 120]));
        let sense_no_vlm = CameraSense::with_config(
            Arc::clone(&world_no_vlm),
            None,
            CameraSenseConfig {
                frame_source: Some(Arc::new(FakeCamSource {
                    frame: Arc::clone(&bright),
                })),
                ..Default::default()
            },
        );
        assert_eq!(
            sense_no_vlm.health(),
            CapabilityHealth::unavailable("no vision model loaded")
        );
        assert!(sense_no_vlm.start().is_err());

        // 3. Both VLM and local frame_source -> Active at init and after start().
        let world_ok = Arc::new(LiveWorld::new());
        let sense_ok = CameraSense::with_config(
            Arc::clone(&world_ok),
            Some(Arc::new(FakeCamVlm)),
            CameraSenseConfig {
                frame_source: Some(Arc::new(FakeCamSource { frame: bright })),
                ..Default::default()
            },
        );
        assert_eq!(sense_ok.health(), CapabilityHealth::Active);
        sense_ok.start().unwrap();
        assert_eq!(sense_ok.health(), CapabilityHealth::Active);
        sense_ok.stop();
    }
}
