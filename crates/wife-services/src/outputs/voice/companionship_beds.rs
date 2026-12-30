//! Layer 2b (`outputs/voice/companionship_beds`): Acoustic companionship background engines:
//! - `SleepAmbienceRunner` (background rain/noise ambience streaming with speech ducking)
//! - `SustainedActionBed` (sustained tactile & oral ASMR audio loops with live voice sidechain)
//! - `ClingingBreathPlayer` (near-ear binaural presence breathing + decoupled body SFX + room tone)
//! - `SilenceKeeper` (Bluetooth A2DP stereo keep-alive preventing HFP hands-free drops)
//!
//! Strictly Layer 2b: imports ONLY `drivers/*`, `engines/*`, and sibling `outputs/voice/*`.
//! ZERO cross-output imports, ZERO `senses/*`, ZERO `mind_loop/*`, ZERO `bootstrap`.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::Mutex;

use wife_mind::brain::TurnRoute;

use crate::drivers::waveout_sink::{AudioSink, Delivery, WaveOutPlayer};
use crate::models::traits::{stereo_f32_block_to_pcm16, AudioChunk};
use crate::outputs::voice::binaural_physics::{
    HeadsetSplLock, RoomToneGenerator, VoiceSidechainBus, HEADSET_NOMINAL_FULLSCALE_SPL_DB,
};
use crate::outputs::voice::foley::FoleyAssetPool;
use crate::outputs::voice::sleep_ambience_dsp::{
    SleepAmbience, SleepAmbienceStream, SleepSoundKind, SLEEP_SR,
};
use crate::outputs::voice::spatial_presence::{
    is_sustained_oral, render_scene, MotionPlan, PresenceBed, SceneRenderRequest, AROUSED_ORAL,
};

// -----------------------------------------------------------------------------
// Background Sleep Ambience Runner
// -----------------------------------------------------------------------------

/// Background sleep-ambience player: pulls `SleepAmbienceStream`, applies envelope fades and
/// speech ducking via `SleepAmbience`, then writes stereo PCM frames to `AudioSink`.
pub struct SleepAmbienceRunner {
    pub ambience: Arc<SleepAmbience>,
    sink: Arc<dyn AudioSink>,
    kind: Mutex<SleepSoundKind>,
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
    on_state_change: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl SleepAmbienceRunner {
    pub fn new(ambience: Arc<SleepAmbience>, sink: Arc<dyn AudioSink>) -> Self {
        Self {
            ambience,
            sink,
            kind: Mutex::new(SleepSoundKind::Rain),
            running: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
            on_state_change: Mutex::new(None),
        }
    }

    pub fn set_kind(&self, kind: SleepSoundKind) {
        *self.kind.lock() = kind;
    }

    /// Registers a callback for ambience playback exit (e.g. notifying mobile on fade-out stop).
    pub fn set_on_state_change(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        *self.on_state_change.lock() = Some(cb);
    }

    pub fn is_streaming(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn ensure_playing(self: &Arc<Self>) {
        if self.stop.load(Ordering::Relaxed) || !self.ambience.active() {
            return;
        }
        if self.running.swap(true, Ordering::SeqCst) {
            return;
        }
        let me = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("sleep-ambience".into())
            .spawn(move || {
                loop {
                    let kind = *me.kind.lock();
                    let mut stream = SleepAmbienceStream::new(kind, SLEEP_SR, 12.0, 2.0, 2026);
                    let step = (SLEEP_SR / 20) as usize;
                    let mut next = std::time::Instant::now();
                    while !me.stop.load(Ordering::Relaxed) {
                        let Some(block) = me.ambience.next_block(&mut stream, step) else {
                            break;
                        };
                        let chunk = AudioChunk {
                            pcm: stereo_f32_block_to_pcm16(&block),
                            sample_rate: SLEEP_SR,
                            channels: 2,
                            spatial: None,
                            scene: None,
                        };
                        if !me.sink.play_chunk(&chunk, &me.stop).unwrap_or(false) {
                            break;
                        }
                        next += Duration::from_secs_f64(block.len() as f64 / SLEEP_SR as f64);
                        let now = std::time::Instant::now();
                        if next > now {
                            std::thread::sleep(next - now);
                        } else {
                            next = now;
                        }
                    }
                    me.sink.stop();
                    me.running.store(false, Ordering::SeqCst);
                    if me.stop.load(Ordering::Relaxed) || !me.ambience.active() {
                        if let Some(cb) = me.on_state_change.lock().clone() {
                            cb();
                        }
                        break;
                    }
                    if me.running.swap(true, Ordering::SeqCst) {
                        break;
                    }
                }
            })
            .ok();
        *self.worker.lock() = handle;
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.ambience.close();
        self.sink.stop();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        self.running.store(false, Ordering::SeqCst);
    }
}

impl Drop for SleepAmbienceRunner {
    fn drop(&mut self) {
        self.stop();
    }
}

// -----------------------------------------------------------------------------
// Near-Ear Clinging Breath & Sustained Action / ASMR Bed
// -----------------------------------------------------------------------------

pub const CLINGING_BREATH_SR: u32 = 44_100;
pub const CLINGING_BREATH_CLOSENESS_MIN: f64 = 0.62;
pub const CLINGING_BREATH_DUCK_ATTACK_SECS: f64 = 0.12;
pub const CLINGING_BREATH_DUCK_HOLD_SECS: f64 = 0.45;
pub const CLINGING_BREATH_DUCK_RELEASE_SECS: f64 = 0.35;

/// Returns whether the current proximity posture is within near-ear ambient breathing range.
pub fn is_clinging_breath_pose(pose: &str) -> bool {
    matches!(
        pose.trim().to_ascii_lowercase().as_str(),
        "ear"
            | "embrace_back"
            | "behind_close"
            | "leaning"
            | "chest_hug"
            | "lap_pillow"
            | "front_close"
            | "lie_beside"
    )
}

#[derive(Debug, Clone)]
pub struct ClingingBreathContext {
    pub pose: String,
    pub side: String,
    pub spot: String,
    pub hand: String,
    pub hand_action: String,
    pub oral: String,
    pub contact: String,
    pub emotion: String,
    pub voice: String,
    pub voice_dir: Option<PathBuf>,
    pub closeness: f64,
    pub speaking: bool,
    pub enabled: bool,
    pub action_enabled: bool,
    pub doll_carrier: bool,
    pub route: TurnRoute,
}

impl Default for ClingingBreathContext {
    fn default() -> Self {
        Self {
            pose: "embrace_back".into(),
            side: "right".into(),
            spot: "back_diag".into(),
            hand: "none".into(),
            hand_action: "none".into(),
            oral: "none".into(),
            contact: "none".into(),
            emotion: "general".into(),
            voice: "normal".into(),
            voice_dir: None,
            closeness: 0.85,
            speaking: false,
            enabled: true,
            action_enabled: true,
            doll_carrier: false,
            route: TurnRoute::default(),
        }
    }
}

/// Standalone non-dialogue body/ASMR SFX job queued into `ClingingBreathPlayer` without upward coupling.
#[derive(Debug, Clone)]
pub struct PendingBodySfx {
    pub motion: MotionPlan,
    pub voice_dir: Option<PathBuf>,
    pub route: TurnRoute,
    pub generation: u64,
}

#[derive(Debug, Clone)]
struct ClingingBreathDucking {
    gain: f64,
    silence_after_speech_secs: f64,
}

impl Default for ClingingBreathDucking {
    fn default() -> Self {
        Self {
            gain: 0.0,
            silence_after_speech_secs: CLINGING_BREATH_DUCK_HOLD_SECS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DuckSignal {
    Speaking,
    Active,
    Inactive,
}

impl ClingingBreathDucking {
    fn step_sample(&mut self, dt: f64, signal: DuckSignal) -> f64 {
        match signal {
            DuckSignal::Speaking => {
                self.silence_after_speech_secs = 0.0;
                self.gain = (self.gain - dt / CLINGING_BREATH_DUCK_ATTACK_SECS).max(0.0);
            }
            DuckSignal::Inactive => {
                self.gain = (self.gain - dt / CLINGING_BREATH_DUCK_ATTACK_SECS).max(0.0);
            }
            DuckSignal::Active => {
                self.silence_after_speech_secs =
                    (self.silence_after_speech_secs + dt).min(CLINGING_BREATH_DUCK_HOLD_SECS + 1.0);
                if self.silence_after_speech_secs >= CLINGING_BREATH_DUCK_HOLD_SECS {
                    self.gain = (self.gain + dt / CLINGING_BREATH_DUCK_RELEASE_SECS).min(1.0);
                } else {
                    self.gain = (self.gain - dt / CLINGING_BREATH_DUCK_ATTACK_SECS).max(0.0);
                }
            }
        }
        self.gain
    }
}

/// Loop engine for sustained body-contact and near-ear ASMR audio:
/// - Continues sustained tactile actions (patting, stroking, hugging, heartbeat, skin rub) and
///   sustained oral ASMR (puff, ear_lick, ear_bite, pant, soft_moan, deep_kiss) after speech ends;
/// - Tactile contact ducks under live speech RMS sidechain (~28%); oral ASMR yields during speech
///   and resumes ~0.35s after silence.
pub struct SustainedActionBed {
    sr: u32,
    assets: FoleyAssetPool,
    sidechain: Option<Arc<VoiceSidechainBus>>,
    seed: u32,
    tactile_key: String,
    tactile_buf: Vec<[f32; 2]>,
    tactile_pos: usize,
    tactile_gain: f64,
    oral_key: String,
    oral_buf: Vec<[f32; 2]>,
    oral_pos: usize,
    oral_gain: f64,
    oral_silence_after_speech: f64,
}

impl SustainedActionBed {
    pub fn new(sr: u32, assets: FoleyAssetPool) -> Self {
        Self {
            sr,
            assets,
            sidechain: None,
            seed: 9101,
            tactile_key: String::new(),
            tactile_buf: Vec::new(),
            tactile_pos: 0,
            tactile_gain: 0.0,
            oral_key: String::new(),
            oral_buf: Vec::new(),
            oral_pos: 0,
            oral_gain: 0.0,
            oral_silence_after_speech: 1.0,
        }
    }

    pub fn with_sidechain(mut self, bus: Arc<VoiceSidechainBus>) -> Self {
        self.sidechain = Some(bus);
        self
    }

    pub fn set_sidechain(&mut self, bus: Option<Arc<VoiceSidechainBus>>) {
        self.sidechain = bus;
    }

    fn next_seed(&mut self) -> u32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.seed.max(1)
    }

    fn build_tactile_plan(ctx: &ClingingBreathContext, seed: u32) -> (MotionPlan, bool) {
        let mut actions = Vec::new();
        let has_ha = matches!(ctx.hand_action.as_str(), "headpat" | "caress" | "hug_tight");
        if has_ha {
            actions.push(ctx.hand_action.clone());
        }
        let has_hb = matches!(ctx.contact.as_str(), "heartbeat" | "chest_press");
        if has_hb {
            actions.push("heartbeat".into());
        }
        if ctx.contact == "skin_rub" {
            actions.push("skin_rub".into());
        }
        let live_emotion = {
            let trimmed = ctx.emotion.trim();
            if trimmed.is_empty() {
                "general"
            } else {
                trimmed
            }
        };
        let live_voice = {
            let trimmed = ctx.voice.trim();
            if !trimmed.is_empty() {
                trimmed
            } else if live_emotion.eq_ignore_ascii_case("aroused") {
                "aroused"
            } else {
                "normal"
            }
        };
        let plan = MotionPlan {
            from: ctx.pose.clone(),
            from_side: ctx.side.clone(),
            from_spot: ctx.spot.clone(),
            to: ctx.pose.clone(),
            head: ctx.pose.clone(),
            side: ctx.side.clone(),
            spot: ctx.spot.clone(),
            hand: ctx.hand.clone(),
            from_hand: ctx.hand.clone(),
            hand_action: if has_ha {
                ctx.hand_action.clone()
            } else {
                "none".into()
            },
            oral: "none".into(),
            contact: ctx.contact.clone(),
            voice: live_voice.into(),
            mood: None,
            pace: None,
            whisper_tail: None,
            actions,
            kiss: String::new(),
            seed,
            utterance: seed,
            hold: true,
            adjusted: false,
            from_xyz: None,
            emotion: Some(live_emotion.into()),
            heartbeat_intensity: None,
            heartbeat_bpm: None,
            heartbeat_seconds: has_hb.then_some(3.0),
            pursue: Some("stay".into()),
            doll_carrier: ctx.doll_carrier,
        };
        (plan, has_hb)
    }

    fn refill_tactile(&mut self, ctx: &ClingingBreathContext) {
        let seed = self.next_seed();
        let (plan, has_hb) = Self::build_tactile_plan(ctx, seed);
        let (mut pcm, _) = render_scene(
            &SceneRenderRequest {
                mono: &[],
                sr: self.sr,
                motion: &plan,
                voice_dir: ctx.voice_dir.as_deref(),
                normalize: false,
                ear_pressure: None,
            },
            &self.assets,
        );
        if !has_hb {
            let pause_s = 0.35 + ((seed % 40) as f64) * 0.01;
            pcm.resize(
                pcm.len() + (self.sr as f64 * pause_s).round() as usize,
                [0.0, 0.0],
            );
        }
        if pcm.is_empty() {
            pcm = vec![[0.0, 0.0]; self.sr as usize];
        }
        self.tactile_buf = pcm;
        self.tactile_pos = 0;
    }

    fn refill_oral(&mut self, ctx: &ClingingBreathContext) {
        let seed = self.next_seed();
        let voice_style = if AROUSED_ORAL.contains(&ctx.oral.as_str())
            || ctx.emotion.eq_ignore_ascii_case("aroused")
            || ctx.voice.eq_ignore_ascii_case("aroused")
        {
            "aroused"
        } else {
            "whisper"
        };
        let oral_emotion = if voice_style == "aroused" {
            "aroused".to_string()
        } else if !ctx.emotion.trim().is_empty() {
            ctx.emotion.clone()
        } else {
            "languid".to_string()
        };
        let plan = MotionPlan {
            from: ctx.pose.clone(),
            from_side: ctx.side.clone(),
            from_spot: ctx.spot.clone(),
            to: ctx.pose.clone(),
            head: ctx.pose.clone(),
            side: ctx.side.clone(),
            spot: ctx.spot.clone(),
            hand: "none".into(),
            from_hand: "none".into(),
            hand_action: if ctx.hand_action == "cup_ear" {
                "cup_ear".into()
            } else {
                "none".into()
            },
            oral: ctx.oral.clone(),
            contact: "none".into(),
            voice: voice_style.into(),
            mood: None,
            pace: None,
            whisper_tail: None,
            actions: vec![ctx.oral.clone()],
            kiss: if ctx.oral == "deep_kiss" {
                "deep".into()
            } else {
                String::new()
            },
            seed,
            utterance: seed,
            hold: true,
            adjusted: false,
            from_xyz: None,
            emotion: Some(oral_emotion),
            heartbeat_intensity: None,
            heartbeat_bpm: None,
            heartbeat_seconds: None,
            pursue: Some("stay".into()),
            doll_carrier: ctx.doll_carrier,
        };
        let (mut pcm, _) = render_scene(
            &SceneRenderRequest {
                mono: &[],
                sr: self.sr,
                motion: &plan,
                voice_dir: ctx.voice_dir.as_deref(),
                normalize: false,
                ear_pressure: None,
            },
            &self.assets,
        );
        let has_audio = pcm.iter().any(|&[l, r]| l.abs() > 1e-7 || r.abs() > 1e-7);
        if !has_audio {
            self.oral_buf = vec![[0.0, 0.0]; self.sr as usize];
            self.oral_pos = 0;
            return;
        }
        let gap_s = match ctx.oral.as_str() {
            "pant" => 0.30 + ((seed % 35) as f64) * 0.01,
            "ear_lick" | "ear_bite" | "deep_kiss" => 0.40 + ((seed % 50) as f64) * 0.01,
            _ => 0.55 + ((seed % 65) as f64) * 0.01,
        };
        pcm.resize(
            pcm.len() + (self.sr as f64 * gap_s).round() as usize,
            [0.0, 0.0],
        );
        self.oral_buf = pcm;
        self.oral_pos = 0;
    }

    pub fn read(&mut self, frames: usize, ctx: &ClingingBreathContext) -> (Vec<[f32; 2]>, bool) {
        if frames == 0 {
            return (Vec::new(), false);
        }
        let dt = 1.0 / self.sr as f64;
        let tactile_active = ctx.action_enabled
            && (matches!(ctx.hand_action.as_str(), "headpat" | "caress" | "hug_tight")
                || matches!(ctx.contact.as_str(), "heartbeat" | "chest_press" | "skin_rub"));
        let next_tactile_key = if tactile_active {
            format!(
                "{}|{}|{}|{}|{}|{}|{}",
                ctx.pose, ctx.side, ctx.hand, ctx.hand_action, ctx.contact, ctx.emotion, ctx.voice
            )
        } else {
            String::new()
        };
        if next_tactile_key != self.tactile_key {
            self.tactile_key = next_tactile_key;
            self.tactile_buf.clear();
            self.tactile_pos = 0;
        }

        let oral_wanted = ctx.action_enabled && is_sustained_oral(&ctx.oral);
        let next_oral_key = if oral_wanted {
            format!("{}|{}|{}|{}", ctx.pose, ctx.side, ctx.oral, ctx.hand_action)
        } else {
            String::new()
        };
        if next_oral_key != self.oral_key {
            self.oral_key = next_oral_key;
            self.oral_buf.clear();
            self.oral_pos = 0;
        }

        let mut out = vec![[0.0f32; 2]; frames];
        let mut oral_dominant = false;
        let ramp_step = dt / 0.14;

        let sc_duck_tactile = self
            .sidechain
            .as_ref()
            .map(|b| b.duck_gain(0.28) as f64)
            .unwrap_or(1.0);
        let sc_voice_active = self.sidechain.as_ref().is_some_and(|b| b.is_active());
        let speaking_now = ctx.speaking || sc_voice_active;

        for i in 0..frames {
            let target_t = if tactile_active {
                if ctx.speaking {
                    0.28_f64.min(sc_duck_tactile)
                } else {
                    sc_duck_tactile
                }
            } else {
                0.0
            };
            if self.tactile_gain < target_t {
                self.tactile_gain = (self.tactile_gain + ramp_step).min(target_t);
            } else if self.tactile_gain > target_t {
                self.tactile_gain = (self.tactile_gain - ramp_step).max(target_t);
            }
            if self.tactile_gain > 1e-6 && tactile_active {
                if self.tactile_pos >= self.tactile_buf.len() {
                    self.refill_tactile(ctx);
                }
                let s = self.tactile_buf[self.tactile_pos];
                self.tactile_pos += 1;
                let g = self.tactile_gain as f32;
                out[i][0] += s[0] * g;
                out[i][1] += s[1] * g;
            }

            let target_o = if !oral_wanted {
                0.0
            } else if speaking_now {
                self.oral_silence_after_speech = 0.0;
                0.0
            } else {
                self.oral_silence_after_speech = (self.oral_silence_after_speech + dt).min(1.0);
                if self.oral_silence_after_speech >= 0.35 {
                    1.0
                } else {
                    0.0
                }
            };
            if self.oral_gain < target_o {
                self.oral_gain = (self.oral_gain + ramp_step).min(target_o);
            } else if self.oral_gain > target_o {
                self.oral_gain = (self.oral_gain - ramp_step).max(target_o);
            }
            if self.oral_gain > 1e-6 && oral_wanted {
                oral_dominant = true;
                if self.oral_pos >= self.oral_buf.len() {
                    self.refill_oral(ctx);
                }
                let s = self.oral_buf[self.oral_pos];
                self.oral_pos += 1;
                let g = self.oral_gain as f32;
                out[i][0] += s[0] * g;
                out[i][1] += s[1] * g;
            }
        }
        (out, oral_dominant)
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingSfxSpeechGuardInput {
    speaking: bool,
    is_oral: bool,
    duck_gain: f32,
    fade_frames: usize,
}

/// Applies speech-collision protection to a pending pre-utterance body SFX block:
/// - Oral foley smoothly fades out over `fade_frames` and returns `true` (`stop_after`) once muted,
///   because a living speaker cannot kiss/lick and talk simultaneously.
/// - Non-oral foley ducks smoothly to `duck_gain` while speech is active so it never blasts over voice.
fn apply_pending_sfx_speech_guard(
    block: &mut [[f32; 2]],
    input: PendingSfxSpeechGuardInput,
    fade_remaining: &mut Option<usize>,
) -> bool {
    if !input.speaking {
        return false;
    }
    if input.is_oral {
        let total = input.fade_frames.max(1);
        let start_rem = *fade_remaining.get_or_insert(total);
        for (i, sample) in block.iter_mut().enumerate() {
            let rem = start_rem.saturating_sub(i);
            let g = (rem as f32) / (total as f32);
            sample[0] *= g;
            sample[1] *= g;
        }
        let next_rem = start_rem.saturating_sub(block.len());
        *fade_remaining = Some(next_rem);
        return next_rem == 0;
    }
    let duck = input.duck_gain.clamp(0.0, 1.0);
    for sample in block.iter_mut() {
        sample[0] *= duck;
        sample[1] *= duck;
    }
    false
}

/// Construction-time configuration for `ClingingBreathPlayer` (zero post-init setter patches).
pub struct ClingingBreathConfig {
    pub sink: Arc<dyn AudioSink>,
    pub assets: FoleyAssetPool,
    pub state_provider: Arc<dyn Fn() -> ClingingBreathContext + Send + Sync>,
    pub sidechain: Option<Arc<VoiceSidechainBus>>,
    pub room_tone_enabled: bool,
}

/// Background player for near-ear presence breathing and decoupled action/ASMR audio.
pub struct ClingingBreathPlayer {
    sink: Arc<dyn AudioSink>,
    assets: FoleyAssetPool,
    state_provider: Arc<dyn Fn() -> ClingingBreathContext + Send + Sync>,
    pending_sfx: Mutex<VecDeque<PendingBodySfx>>,
    sfx_generation: AtomicU64,
    sidechain: Mutex<Option<Arc<VoiceSidechainBus>>>,
    room_tone_enabled: AtomicBool,
    room_tone: Mutex<RoomToneGenerator>,
    spl_lock: HeadsetSplLock,
    ducking: Mutex<ClingingBreathDucking>,
    running: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ClingingBreathPlayer {
    pub fn new(cfg: ClingingBreathConfig) -> Self {
        Self {
            sink: cfg.sink,
            assets: cfg.assets,
            state_provider: cfg.state_provider,
            pending_sfx: Mutex::new(VecDeque::new()),
            sfx_generation: AtomicU64::new(1),
            sidechain: Mutex::new(cfg.sidechain),
            room_tone_enabled: AtomicBool::new(cfg.room_tone_enabled),
            room_tone: Mutex::new(RoomToneGenerator::default_45dbfs(CLINGING_BREATH_SR)),
            spl_lock: HeadsetSplLock {
                limit_spl_db: 52.0,
                peak_spl_db: 62.0,
                fullscale_spl_db: HEADSET_NOMINAL_FULLSCALE_SPL_DB,
                ceiling_linear: 0.35,
                ..HeadsetSplLock::default()
            },
            ducking: Mutex::new(ClingingBreathDucking::default()),
            running: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        }
    }

    /// Enqueue a standalone body/ASMR SFX motion plan, returning its generation token.
    pub fn enqueue_body_sfx(
        &self,
        motion: MotionPlan,
        voice_dir: Option<PathBuf>,
        route: TurnRoute,
    ) -> u64 {
        let gen = self.sfx_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let mut q = self.pending_sfx.lock();
        if q.len() >= 8 {
            q.pop_front();
        }
        q.push_back(PendingBodySfx {
            motion,
            voice_dir,
            route,
            generation: gen,
        });
        gen
    }

    /// Cancel queued/in-flight standalone body SFX by advancing the generation fence.
    pub fn cancel_body_sfx(&self) {
        self.sfx_generation.fetch_add(1, Ordering::AcqRel);
        self.pending_sfx.lock().clear();
    }

    pub fn is_streaming(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn current_duck_gain(&self) -> f64 {
        self.ducking.lock().gain
    }

    /// Renders one binaural near-ear breathing frame (returns silence if WAV assets are absent).
    pub fn render_block(
        &self,
        bed: &mut PresenceBed,
        frames: usize,
        ctx: &ClingingBreathContext,
    ) -> Vec<[f32; 2]> {
        if frames == 0 {
            return Vec::new();
        }
        let sc_bus = self.sidechain.lock().clone();
        let sc_active = sc_bus.as_ref().is_some_and(|b| b.is_active());
        let sc_breath_gain = sc_bus
            .as_ref()
            .map(|b| b.duck_gain(0.08) as f64)
            .unwrap_or(1.0);
        let speaking_eff = ctx.speaking || sc_active;
        let active = ctx.enabled
            && !speaking_eff
            && ctx.closeness >= CLINGING_BREATH_CLOSENESS_MIN
            && is_clinging_breath_pose(&ctx.pose);

        let signal = if speaking_eff {
            DuckSignal::Speaking
        } else if active {
            DuckSignal::Active
        } else {
            DuckSignal::Inactive
        };
        let dt = 1.0 / CLINGING_BREATH_SR as f64;
        let mut gains = Vec::with_capacity(frames);
        let mut max_g = 0.0f64;
        {
            let mut duck = self.ducking.lock();
            for _ in 0..frames {
                let g = duck.step_sample(dt, signal) * sc_breath_gain;
                max_g = max_g.max(g);
                gains.push(g);
            }
        }
        if max_g <= 1e-6 {
            return vec![[0.0, 0.0]; frames];
        }

        let raw = bed.read(frames, &ctx.pose, &ctx.side, &ctx.spot);
        let mut has_signal = false;
        let mut shaped: Vec<[f64; 2]> = Vec::with_capacity(frames);
        let prox_scale = ((ctx.closeness - 0.45) / 0.55).clamp(0.45, 1.0);
        for (i, &[l, r]) in raw.iter().enumerate() {
            let g = gains[i] * prox_scale;
            let sl = (l as f64) * g;
            let sr = (r as f64) * g;
            if sl.abs() > 1e-9 || sr.abs() > 1e-9 {
                has_signal = true;
            }
            shaped.push([sl, sr]);
        }
        if !has_signal {
            return vec![[0.0, 0.0]; frames];
        }
        self.spl_lock.apply(&shaped, CLINGING_BREATH_SR)
    }

    /// Renders one mixed frame: sustained action/ASMR plus near-ear breathing plus bedroom room tone.
    pub fn render_block_with_actions(
        &self,
        bed: &mut PresenceBed,
        actions: &mut SustainedActionBed,
        frames: usize,
        ctx: &ClingingBreathContext,
    ) -> Vec<[f32; 2]> {
        if frames == 0 {
            return Vec::new();
        }
        let (mut action_mix, oral_dominant) = actions.read(frames, ctx);
        let breath_ctx = if oral_dominant {
            let mut suppressed = ctx.clone();
            suppressed.enabled = false;
            suppressed
        } else {
            ctx.clone()
        };
        let breath = self.render_block(bed, frames, &breath_ctx);
        for (dst, &[bl, br]) in action_mix.iter_mut().zip(breath.iter()) {
            dst[0] = (dst[0] + bl).clamp(-0.92, 0.92);
            dst[1] = (dst[1] + br).clamp(-0.92, 0.92);
        }
        if self.room_tone_enabled.load(Ordering::Acquire) && ctx.enabled {
            let rt_duck = self
                .sidechain
                .lock()
                .as_ref()
                .map(|b| b.duck_gain(0.35))
                .unwrap_or(1.0);
            let tone = self.room_tone.lock().read_frames(frames);
            for (dst, &[tl, tr]) in action_mix.iter_mut().zip(tone.iter()) {
                dst[0] = (dst[0] + tl * rt_duck).clamp(-0.92, 0.92);
                dst[1] = (dst[1] + tr * rt_duck).clamp(-0.92, 0.92);
            }
        }
        action_mix
    }

    pub fn start(self: &Arc<Self>) {
        if self.stop.load(Ordering::Relaxed) {
            return;
        }
        if self.running.swap(true, Ordering::SeqCst) {
            return;
        }
        let me = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("clinging-breath".into())
            .spawn(move || {
                let mut bed = PresenceBed::new(CLINGING_BREATH_SR, 20261210, me.assets.clone());
                let mut action_bed =
                    SustainedActionBed::new(CLINGING_BREATH_SR, me.assets.clone());
                action_bed.set_sidechain(me.sidechain.lock().clone());
                let step = (CLINGING_BREATH_SR / 20) as usize;
                while !me.stop.load(Ordering::Relaxed) {
                    let ctx = (me.state_provider)();

                    if let Some(job) = me.pending_sfx.lock().pop_front() {
                        if ctx.action_enabled {
                            let (pcm, _) = render_scene(
                                &SceneRenderRequest {
                                    mono: &[],
                                    sr: CLINGING_BREATH_SR,
                                    motion: &job.motion,
                                    voice_dir: job.voice_dir.as_deref(),
                                    normalize: false,
                                    ear_pressure: None,
                                },
                                &me.assets,
                            );
                            let is_oral = job.motion.oral != "none";
                            let fade_frames = (CLINGING_BREATH_SR as usize / 25).max(1);
                            let mut speech_fade_remaining: Option<usize> = None;
                            for slice in pcm.chunks(step) {
                                let live = (me.state_provider)();
                                if me.stop.load(Ordering::Relaxed)
                                    || !live.action_enabled
                                    || me.sfx_generation.load(Ordering::Acquire) != job.generation
                                {
                                    break;
                                }
                                let sc_bus = me.sidechain.lock().clone();
                                let sc_active = sc_bus.as_ref().is_some_and(|b| b.is_active());
                                let speaking_now = live.speaking || sc_active;
                                let mut owned = slice.to_vec();
                                let stop_after = apply_pending_sfx_speech_guard(
                                    &mut owned,
                                    PendingSfxSpeechGuardInput {
                                        speaking: speaking_now,
                                        is_oral,
                                        duck_gain: sc_bus
                                            .as_ref()
                                            .map(|b| b.duck_gain(0.20))
                                            .unwrap_or(0.20),
                                        fade_frames,
                                    },
                                    &mut speech_fade_remaining,
                                );
                                let chunk = AudioChunk {
                                    pcm: stereo_f32_block_to_pcm16(&owned),
                                    sample_rate: CLINGING_BREATH_SR,
                                    channels: 2,
                                    spatial: None,
                                    scene: None,
                                };
                                if !matches!(
                                    me.sink.play_for(&chunk, &me.stop, 0, &job.route),
                                    Ok(Delivery::Played | Delivery::Forwarded)
                                ) || stop_after
                                {
                                    break;
                                }
                            }
                        }
                        continue;
                    }

                    let block = me.render_block_with_actions(&mut bed, &mut action_bed, step, &ctx);
                    let any_sound = block.iter().any(|&[l, r]| l.abs() > 1e-7 || r.abs() > 1e-7);
                    if !any_sound {
                        std::thread::sleep(Duration::from_millis(40));
                        continue;
                    }
                    let chunk = AudioChunk {
                        pcm: stereo_f32_block_to_pcm16(&block),
                        sample_rate: CLINGING_BREATH_SR,
                        channels: 2,
                        spatial: None,
                        scene: None,
                    };
                    if !matches!(
                        me.sink.play_for(&chunk, &me.stop, 0, &ctx.route),
                        Ok(Delivery::Played | Delivery::Forwarded)
                    ) {
                        std::thread::sleep(Duration::from_millis(40));
                    }
                }
                me.sink.stop();
                me.running.store(false, Ordering::SeqCst);
            })
            .ok();
        *self.worker.lock() = handle;
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.cancel_body_sfx();
        self.sink.stop();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        self.running.store(false, Ordering::SeqCst);
    }
}

impl Drop for ClingingBreathPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

// -----------------------------------------------------------------------------
// Bluetooth A2DP Keep-Alive (`SilenceKeeper`)
// -----------------------------------------------------------------------------

/// Streams silent PCM frames continuously to keep Bluetooth headsets (e.g. AirPods Pro 3)
/// locked in stereo A2DP playback mode and prevent Windows from toggling HFP hands-free mode.
pub struct SilenceKeeper {
    sink: Arc<dyn AudioSink>,
    sample_rate: u32,
    channels: u16,
    frame_ms: u64,
    stop: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl SilenceKeeper {
    pub fn for_device(device_id: Option<String>) -> Self {
        let player = match device_id {
            Some(id) if !id.trim().is_empty() => WaveOutPlayer::with_device(id),
            _ => WaveOutPlayer::new(),
        };
        Self::with_sink(Arc::new(player), 44100, 2, 100)
    }

    pub fn with_sink(
        sink: Arc<dyn AudioSink>,
        sample_rate: u32,
        channels: u16,
        frame_ms: u64,
    ) -> Self {
        Self {
            sink,
            sample_rate: sample_rate.max(8000),
            channels: channels.max(1),
            frame_ms: frame_ms.clamp(10, 500),
            stop: Arc::new(AtomicBool::new(false)),
            running: Arc::new(AtomicBool::new(false)),
            thread: Mutex::new(None),
        }
    }

    pub fn start(&self) {
        let mut guard = self.thread.lock();
        if guard.is_some() {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        self.running.store(true, Ordering::SeqCst);

        let sink = Arc::clone(&self.sink);
        let stop = Arc::clone(&self.stop);
        let running = Arc::clone(&self.running);
        let sr = self.sample_rate;
        let ch = self.channels;
        let ms = self.frame_ms;

        let handle = std::thread::Builder::new()
            .name("wife-silence-keeper".into())
            .spawn(move || {
                let frames = ((sr as u64 * ms) / 1000).max(1) as usize;
                let silence = AudioChunk {
                    pcm: vec![0u8; frames * (ch as usize) * 2],
                    sample_rate: sr,
                    channels: ch,
                    spatial: None,
                    scene: None,
                };
                while !stop.load(Ordering::Relaxed) {
                    if sink.play_chunk(&silence, &stop).is_err() {
                        std::thread::sleep(Duration::from_millis(250));
                    } else if ms >= 10 {
                        std::thread::sleep(Duration::from_millis(ms.min(20)));
                    }
                }
                running.store(false, Ordering::SeqCst);
            })
            .ok();
        *guard = handle;
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.sink.stop();
        if let Some(h) = self.thread.lock().take() {
            let _ = h.join();
        }
        self.running.store(false, Ordering::SeqCst);
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }
}

impl Drop for SilenceKeeper {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct CountingSink {
        chunks: AtomicUsize,
    }

    impl CountingSink {
        fn new() -> Self {
            Self {
                chunks: AtomicUsize::new(0),
            }
        }
    }

    impl AudioSink for CountingSink {
        fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            if cancel.load(Ordering::Acquire) {
                return Ok(false);
            }
            self.chunks.fetch_add(1, Ordering::Relaxed);
            Ok(true)
        }
        fn stop(&self) {}
    }

    #[test]
    fn silence_keeper_streams_and_stops_cleanly() {
        let sink = Arc::new(CountingSink::new());
        let keeper = SilenceKeeper::with_sink(Arc::clone(&sink) as Arc<dyn AudioSink>, 44100, 2, 20);
        keeper.start();
        std::thread::sleep(Duration::from_millis(70));
        assert!(keeper.is_running());
        assert!(sink.chunks.load(Ordering::Relaxed) >= 1);
        keeper.stop();
        assert!(!keeper.is_running());
    }

    #[test]
    fn sustained_action_bed_and_room_tone_duck_under_voice_sidechain() {
        let bus = Arc::new(VoiceSidechainBus::new());
        let sink = Arc::new(CountingSink::new());
        let player = ClingingBreathPlayer::new(ClingingBreathConfig {
            sink,
            assets: FoleyAssetPool::empty(),
            state_provider: Arc::new(ClingingBreathContext::default),
            sidechain: Some(Arc::clone(&bus)),
            room_tone_enabled: true,
        });

        let mut bed = PresenceBed::new(CLINGING_BREATH_SR, 42, FoleyAssetPool::empty());
        let mut actions = SustainedActionBed::new(CLINGING_BREATH_SR, FoleyAssetPool::empty())
            .with_sidechain(Arc::clone(&bus));
        let ctx = ClingingBreathContext::default();

        let idle_block = player.render_block_with_actions(&mut bed, &mut actions, 2048, &ctx);
        let idle_rms: f64 = (idle_block
            .iter()
            .map(|&[l, r]| (l as f64).powi(2) + (r as f64).powi(2))
            .sum::<f64>()
            / (idle_block.len() as f64 * 2.0))
            .sqrt();

        // Drive loud voice sidechain signal so room tone ducks cleanly.
        let loud = vec![[0.6f32, 0.6f32]; 2048];
        bus.publish_f32(&loud);
        let ducked_block = player.render_block_with_actions(&mut bed, &mut actions, 2048, &ctx);
        let ducked_rms: f64 = (ducked_block
            .iter()
            .map(|&[l, r]| (l as f64).powi(2) + (r as f64).powi(2))
            .sum::<f64>()
            / (ducked_block.len() as f64 * 2.0))
            .sqrt();

        assert!(idle_rms > 0.0, "room tone should produce non-zero idle RMS");
        assert!(
            ducked_rms < idle_rms,
            "voice sidechain must duck background bed: idle={idle_rms} ducked={ducked_rms}"
        );
    }

    #[test]
    fn sleep_ambience_runner_streams_when_active_and_stops() {
        let sink = Arc::new(CountingSink::new());
        let ambience = Arc::new(SleepAmbience::new(true));
        ambience.user_intent(wife_mind::intuition::Immediate::Bedtime);
        let runner = Arc::new(SleepAmbienceRunner::new(
            Arc::clone(&ambience),
            Arc::clone(&sink) as Arc<dyn AudioSink>,
        ));
        runner.set_kind(SleepSoundKind::WhiteNoise);
        runner.ensure_playing();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while sink.chunks.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(sink.chunks.load(Ordering::Relaxed) >= 1);
        runner.stop();
        assert!(!runner.is_streaming());
    }

    #[test]
    fn pending_sfx_speech_guard_fades_oral_and_ducks_non_oral() {
        // 1. Oral foley fades smoothly to 0 and requests stop_after == true when speaking begins.
        let mut oral_block = vec![[0.8f32, -0.8f32]; 100];
        let mut rem = None;
        let stop = apply_pending_sfx_speech_guard(
            &mut oral_block,
            PendingSfxSpeechGuardInput {
                speaking: true,
                is_oral: true,
                duck_gain: 0.2,
                fade_frames: 40,
            },
            &mut rem,
        );
        assert!(stop, "oral SFX must fade out and stop once speech begins");
        assert!(oral_block[0][0].abs() > oral_block[20][0].abs());
        assert_eq!(oral_block[99], [0.0, 0.0]);

        // 2. Non-oral foley ducks cleanly to duck_gain without aborting mid-clip.
        let mut rustle_block = vec![[0.5f32, -0.5f32]; 32];
        let mut rem_non = None;
        let stop_non = apply_pending_sfx_speech_guard(
            &mut rustle_block,
            PendingSfxSpeechGuardInput {
                speaking: true,
                is_oral: false,
                duck_gain: 0.2,
                fade_frames: 40,
            },
            &mut rem_non,
        );
        assert!(!stop_non, "non-oral SFX should duck rather than hard-stop");
        assert!((rustle_block[0][0] - 0.1).abs() < 1e-6);
        assert!((rustle_block[0][1] + 0.1).abs() < 1e-6);
    }

    #[test]
    fn refill_tactile_passes_live_aroused_emotion_and_voice_never_gentle() {
        let ctx = ClingingBreathContext {
            pose: "chest_hug".into(),
            contact: "heartbeat".into(),
            emotion: "aroused".into(),
            voice: "aroused".into(),
            doll_carrier: true,
            ..ClingingBreathContext::default()
        };
        let (plan, has_hb) = SustainedActionBed::build_tactile_plan(&ctx, 77);
        assert!(has_hb);
        assert_eq!(plan.emotion.as_deref(), Some("aroused"));
        assert_eq!(plan.voice, "aroused");
        assert_ne!(plan.emotion.as_deref(), Some("gentle"));
    }
}
