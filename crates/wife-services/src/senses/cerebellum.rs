//! Layer 2a (`senses/cerebellum`): Single-owner 20Hz Arch-8 Cerebellum (`CerebellumRuntime`).
//!
//! Unifies the continuous neural engine, 20Hz OS-thread ticker, `.w4tl` binary timeline recorder,
//! `.w4cm` weight discovery, and deterministic fake-clock simulation stepping into ONE owner:
//! - Exactly ONE `ContinuousMindEngine` instance exists at all times (ZERO duplicate clone).
//! - When idle/simulating, the engine lives inline for deterministic fake-clock stepping and
//!   event evaluation (`evaluate_third_person`, `evaluate_vocal_burst`, `step_deterministic`).
//! - When the 20Hz OS thread is running, ownership of that SAME engine moves into the 20Hz thread
//!   (ZERO `Mutex` contention on the hot loop) and moves back on `stop()` / `close()`.
//! - Subscribes to typed `OutputBus` (`OutputEventKind::AiSpeaking`) with zero untyped `Bus`.
//! - Strictly zero SQLite/ONNX/VRAM on the 20Hz path, zero `backchannel_duck` leaks, and
//!   panic-isolated callbacks.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use chrono::Datelike;
use parking_lot::Mutex;
use wife_continuous::kinematic::{
    encode_timeline_bytes, TimelineFrame, W4TL_FOOTER_BYTES, W4TL_FRAME_BYTES, W4TL_HEADER_BYTES,
};
use wife_continuous::{
    ChannelId, ChannelManifest, ContinuousMindEngine, ContinuousMindWeights, ContinuousSnapshot,
    ContinuousStepInput, ExpressionAction, FastWeightSummaryRecord, PlantContext, NUM_CHANNELS,
    NUM_EMOTION_DIMS,
};
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent, OutputEventKind, OutputSubscriptionId};
use wife_infer::arch7_seka::{ANTI_ASSISTANT_AXIS, JA_LOCK_AXIS};
use wife_mind::brain::BrainClient;
use wife_mind::continuous::FastWeightConsolidationSummary;

use crate::drivers::waveout_sink::WAVEOUT_SLICE_MS;
use crate::senses::spatiotemporal::SpatiotemporalWorld;

/// Hardware waveOut ring irrevocable horizon (~8 slots x 30 ms = 240 ms).
pub const WAVEOUT_RING_HORIZON_MS: f32 = (WAVEOUT_SLICE_MS * 8) as f32;

pub const DEFAULT_TICK_INTERVAL_MS: u64 = 50;
pub const DEFAULT_W4TL_MAX_FILE_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_W4TL_MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_W4TL_MAX_ROLLING_FILES: usize = 512;
pub const DEFAULT_W4TL_CHANNEL_CAPACITY: usize = 512;
pub const DEFAULT_COMMAND_CHANNEL_CAPACITY: usize = 64;
pub const DEFAULT_W4TL_FILE_PREFIX: &str = "timeline";

pub const DEFAULT_W4CM_FILENAME: &str = "continuous_mind.w4cm";
pub const CONFIG_KEY_CONTINUOUS_MIND_ENABLED: &str = "continuous_mind_enabled";
pub const CONFIG_KEY_TIMELINE_RECORDING_ENABLED: &str = "continuous_timeline_recording_enabled";
pub const CONFIG_KEY_TIMELINE_MAX_MIB: &str = "continuous_timeline_max_mib";
pub const CONFIG_KEY_W4CM_PATH: &str = "continuous_w4cm_path";
pub const DEFAULT_W4TL_MAX_MIB: u64 = 256;
pub const MIN_W4TL_MAX_MIB: u64 = 16;
pub const MAX_W4TL_MAX_MIB: u64 = 4096;

fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn local_day_yyyymmdd() -> u32 {
    let d = chrono::Local::now().date_naive();
    (d.year().max(0) as u32) * 10_000 + d.month() * 100 + d.day()
}

fn sanitize_ascii_prefix(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(32)
        .collect();
    if clean.is_empty() {
        DEFAULT_W4TL_FILE_PREFIX.to_string()
    } else {
        clean
    }
}

/// Canonical portable directory for pure-scalar daily `.w4tl` recordings:
/// `<AppHome>/data/continuous_timelines`.
pub fn continuous_timelines_dir(home: &AppHome) -> PathBuf {
    home.data_dir().join("continuous_timelines")
}

/// Canonical portable directory for trained `.w4cm` weights:
/// `<AppHome>/models/continuous`.
pub fn continuous_models_dir(home: &AppHome) -> PathBuf {
    home.models_dir().join("continuous")
}

/// Idempotent Gate #1 portable directory bootstrap for Arch-8 `.w4tl` timelines and `.w4cm` weights.
pub fn bootstrap_continuous_dirs(home: &AppHome) -> Result<()> {
    for dir in [continuous_timelines_dir(home), continuous_models_dir(home)] {
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create continuous directory {}", dir.display()))?;
    }
    Ok(())
}

/// Resolve an optional `.w4cm` file path from explicit config or `<AppHome>/models/continuous/`
/// (plus read-only `extra_model_dirs` overlays). Returns `None` if no `.w4cm` file exists yet.
pub fn discover_w4cm_path(home: &AppHome, wife_cfg: &WifeConfig) -> Option<PathBuf> {
    let raw = wife_cfg.get_str(CONFIG_KEY_W4CM_PATH).trim();
    if !raw.is_empty() {
        let candidate = PathBuf::from(raw);
        if candidate.is_absolute() && candidate.is_file() {
            return Some(candidate);
        }
        let under_root = home.root().join(raw);
        if under_root.is_file() {
            return Some(under_root);
        }
        let under_models = continuous_models_dir(home).join(raw);
        if under_models.is_file() {
            return Some(under_models);
        }
    }

    let mut search_dirs = vec![continuous_models_dir(home)];
    for overlay in home.extra_model_dirs() {
        let cand = overlay.join("continuous");
        if !search_dirs.contains(&cand) {
            search_dirs.push(cand);
        }
    }
    for dir in search_dirs {
        let canonical = dir.join(DEFAULT_W4CM_FILENAME);
        if canonical.is_file() {
            return Some(canonical);
        }
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("w4cm"))
                })
                .collect();
            found.sort();
            if let Some(first) = found.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

/// Explicit non-colliding consciousness lifecycle phase replacing binary `is_busy()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MindPhase {
    Idle = 0,
    Thinking = 1,
    Speaking = 2,
    BeatGap = 3,
    Replanning = 4,
}

impl MindPhase {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Thinking,
            2 => Self::Speaking,
            3 => Self::BeatGap,
            4 => Self::Replanning,
            _ => Self::Idle,
        }
    }

    pub const fn is_active_output(self) -> bool {
        matches!(
            self,
            Self::Thinking | Self::Speaking | Self::BeatGap | Self::Replanning
        )
    }
}

/// Lock-free atomic tracker for `MindPhase` (never contends with `turn_lock` or `state`).
#[derive(Debug, Default)]
pub struct AtomicMindPhase {
    raw: AtomicU8,
}

impl AtomicMindPhase {
    pub fn new(phase: MindPhase) -> Self {
        Self {
            raw: AtomicU8::new(phase as u8),
        }
    }

    #[inline]
    pub fn load(&self) -> MindPhase {
        MindPhase::from_u8(self.raw.load(Ordering::Acquire))
    }

    #[inline]
    pub fn store(&self, phase: MindPhase) {
        self.raw.store(phase as u8, Ordering::Release);
    }
}

/// Structured evaluation outcome returned when an asynchronous sensory event (`VocalBurst` cough
/// or `ThirdPerson` privacy alert) arrives during active generation, beat gap, or async TTS.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousEventDirective {
    pub phase: MindPhase,
    pub action: ExpressionAction,
    pub privacy_guarded: bool,
    pub surprise_scalar: f32,
    pub should_interrupt_audio: bool,
    pub should_replan: bool,
    pub should_slow_tts: bool,
}

/// Input bundle for evaluating a mid-turn vocal burst (e.g. cough/sigh) against the continuous state.
#[derive(Debug, Clone, Copy)]
pub struct VocalBurstEvalInput {
    pub channel: ChannelId,
    pub intensity: f32,
    pub phase: MindPhase,
    pub tts_speaking: bool,
    pub should_wake_conscious: bool,
    pub now: f64,
}

/// Explicit deterministic step input for fake-clock simulation (`SenseSimDriver`).
#[derive(Debug, Clone, Copy)]
pub struct DeterministicStepInput {
    pub x_obs: [f32; NUM_CHANNELS],
    pub obs_mask: [f32; NUM_CHANNELS],
    pub dt_secs: f32,
    pub phase: MindPhase,
    pub tts_speaking: bool,
    pub event_reset: Option<f32>,
    pub mono_secs: f64,
    pub wall_unix_secs: f64,
}

/// Operating mode of the 20Hz cerebellum ticker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ContinuousTickerMode {
    #[default]
    TrainedNeural = 0,
    ScalarCaptureOnly = 1,
}

impl ContinuousTickerMode {
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::ScalarCaptureOnly,
            _ => Self::TrainedNeural,
        }
    }
}

/// Configuration for the dedicated background `.w4tl` binary timeline recorder.
#[derive(Debug, Clone)]
pub struct TimelineRecorderConfig {
    pub dir: PathBuf,
    pub file_prefix: String,
    pub max_file_bytes: usize,
    pub max_total_bytes: u64,
    pub max_rolling_files: usize,
    pub channel_capacity: usize,
}

impl TimelineRecorderConfig {
    pub fn with_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            file_prefix: DEFAULT_W4TL_FILE_PREFIX.to_string(),
            max_file_bytes: DEFAULT_W4TL_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_W4TL_MAX_TOTAL_BYTES,
            max_rolling_files: DEFAULT_W4TL_MAX_ROLLING_FILES,
            channel_capacity: DEFAULT_W4TL_CHANNEL_CAPACITY,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let min_bytes = W4TL_HEADER_BYTES + W4TL_FRAME_BYTES + W4TL_FOOTER_BYTES;
        ensure!(
            self.max_file_bytes >= min_bytes,
            "w4tl max_file_bytes ({}) must be >= {min_bytes} (1 frame + header/footer)",
            self.max_file_bytes
        );
        ensure!(
            self.max_total_bytes >= self.max_file_bytes as u64,
            "w4tl max_total_bytes ({}) must be >= max_file_bytes ({})",
            self.max_total_bytes,
            self.max_file_bytes
        );
        ensure!(
            self.max_rolling_files >= 1,
            "w4tl max_rolling_files must be >= 1"
        );
        ensure!(
            self.channel_capacity >= 1,
            "w4tl channel_capacity must be >= 1"
        );
        Ok(())
    }

    fn max_frames_per_file(&self) -> usize {
        let overhead = W4TL_HEADER_BYTES + W4TL_FOOTER_BYTES;
        (self.max_file_bytes.saturating_sub(overhead) / W4TL_FRAME_BYTES).max(1)
    }
}

/// Configuration for the 20Hz cerebellum loop.
#[derive(Debug, Clone)]
pub struct ContinuousTickerConfig {
    pub tick_interval: Duration,
    pub initial_epoch: u64,
    pub timeline_ring_capacity: usize,
    pub emotion_ema_alpha: f32,
    pub overdue_trigger_threshold: f32,
    pub overdue_reset_threshold: f32,
    pub overdue_cooldown: Duration,
    pub directive_min_dwell: Duration,
    pub mode: ContinuousTickerMode,
    pub recorder: Option<TimelineRecorderConfig>,
}

impl Default for ContinuousTickerConfig {
    fn default() -> Self {
        Self {
            tick_interval: Duration::from_millis(DEFAULT_TICK_INTERVAL_MS),
            initial_epoch: 1,
            timeline_ring_capacity: 1200,
            emotion_ema_alpha: 0.35,
            overdue_trigger_threshold: 0.85,
            overdue_reset_threshold: 0.40,
            overdue_cooldown: Duration::from_secs(60),
            directive_min_dwell: Duration::from_millis(200),
            mode: ContinuousTickerMode::TrainedNeural,
            recorder: None,
        }
    }
}

impl ContinuousTickerConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.tick_interval.is_zero(),
            "continuous ticker interval must be non-zero"
        );
        ensure!(
            self.emotion_ema_alpha.is_finite()
                && self.emotion_ema_alpha > 0.0
                && self.emotion_ema_alpha <= 1.0,
            "emotion_ema_alpha must be in (0.0, 1.0]"
        );
        ensure!(
            self.overdue_trigger_threshold.is_finite()
                && self.overdue_reset_threshold.is_finite()
                && self.overdue_reset_threshold <= self.overdue_trigger_threshold
                && self.overdue_trigger_threshold <= 1.0
                && self.overdue_reset_threshold >= 0.0,
            "invalid overdue hysteresis thresholds"
        );
        if let Some(ref rec) = self.recorder {
            rec.validate()?;
        }
        Ok(())
    }
}

/// Declarative runtime configuration parsed from `AppHome` + `WifeConfig` (`wife_config.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuousRuntimeConfig {
    pub enabled: bool,
    pub recording_enabled: bool,
    pub timelines_dir: PathBuf,
    pub max_total_bytes: u64,
    pub max_file_bytes: usize,
    pub max_rolling_files: usize,
    pub w4cm_path: Option<PathBuf>,
}

impl ContinuousRuntimeConfig {
    pub fn from_home_and_config(home: &AppHome, wife_cfg: &WifeConfig) -> Self {
        let enabled = wife_cfg.get_bool(CONFIG_KEY_CONTINUOUS_MIND_ENABLED, true);
        let recording_enabled = wife_cfg.get_bool(CONFIG_KEY_TIMELINE_RECORDING_ENABLED, true);
        let max_mib = wife_cfg
            .get_u64(CONFIG_KEY_TIMELINE_MAX_MIB, DEFAULT_W4TL_MAX_MIB)
            .clamp(MIN_W4TL_MAX_MIB, MAX_W4TL_MAX_MIB);
        let max_total_bytes = max_mib.saturating_mul(1024 * 1024);
        let max_file_bytes = (DEFAULT_W4TL_MAX_FILE_BYTES as u64).min(max_total_bytes) as usize;
        let w4cm_path = discover_w4cm_path(home, wife_cfg);
        Self {
            enabled,
            recording_enabled,
            timelines_dir: continuous_timelines_dir(home),
            max_total_bytes,
            max_file_bytes,
            max_rolling_files: DEFAULT_W4TL_MAX_ROLLING_FILES,
            w4cm_path,
        }
    }

    pub fn to_recorder_config(&self) -> Option<TimelineRecorderConfig> {
        if !self.recording_enabled {
            return None;
        }
        Some(TimelineRecorderConfig {
            dir: self.timelines_dir.clone(),
            file_prefix: DEFAULT_W4TL_FILE_PREFIX.to_string(),
            max_file_bytes: self.max_file_bytes,
            max_total_bytes: self.max_total_bytes,
            max_rolling_files: self.max_rolling_files,
            channel_capacity: DEFAULT_W4TL_CHANNEL_CAPACITY,
        })
    }
}

/// Event emitted when continuous hazard non-occurrence (`1 - S(t)`) crosses the overdue threshold
/// under hysteresis and cooldown protection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverdueSilenceEvent {
    pub epoch: u64,
    pub tick_count: u64,
    pub wait_elapsed_secs: f32,
    pub survival_prob: f32,
    pub overdue_surprise: f32,
    pub gdn_surprise_drift: f32,
}

/// Event emitted when the delay-aware 7-action expression policy selects a non-`Continue`
/// directive (with dwell hysteresis; emergency `Stop` fires with zero dwell delay).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpressionDirectiveEvent {
    pub epoch: u64,
    pub tick_count: u64,
    pub phase: MindPhase,
    pub action: ExpressionAction,
    pub surprise_scalar: f32,
    pub gdn_surprise_drift: f32,
    pub overdue_surprise: f32,
}

/// Optional callbacks invoked by the 20Hz ticker when hysteresis thresholds trigger
/// or when smoothed fast emotion deltas are ready for `AffectiveKernel`.
#[derive(Default, Clone)]
pub struct ContinuousTickerCallbacks {
    pub on_overdue_silence: Option<Arc<dyn Fn(OverdueSilenceEvent) + Send + Sync>>,
    pub on_expression_directive: Option<Arc<dyn Fn(ExpressionDirectiveEvent) + Send + Sync>>,
    /// Fast smoothed 16-dim cerebellum emotion output routed strictly into `AffectiveKernel`
    /// (CerebellumRuntime NEVER writes `BrainClient::set_live_emotion` directly!).
    pub on_emotion_delta: Option<Arc<dyn Fn(&[f32; NUM_EMOTION_DIMS]) + Send + Sync>>,
    /// Fast 20Hz cerebellum cvec v2 axis weights (`ja_lock`, `anti_assistant`) routed strictly
    /// into `AffectiveKernel` (CerebellumRuntime NEVER writes `BrainClient::set_cvec_v2_axis_weights` directly!).
    pub on_cvec_v2_axes: Option<Arc<dyn Fn(&HashMap<String, f32>) + Send + Sync>>,
}

/// External lock-free dependencies injected into the 20Hz cerebellum loop.
#[derive(Clone)]
pub struct ContinuousTickerDeps {
    pub world: Arc<SpatiotemporalWorld>,
    pub brain: Arc<dyn BrainClient>,
    pub phase: Arc<AtomicMindPhase>,
    pub tts_speaking: Arc<AtomicBool>,
    pub callbacks: ContinuousTickerCallbacks,
}

/// Runtime wiring bundle passed into `CerebellumRuntime::start_*`.
pub struct TickerLiveHandles {
    pub world: Arc<SpatiotemporalWorld>,
    pub brain: Arc<dyn BrainClient>,
    pub phase: Arc<AtomicMindPhase>,
    pub output_bus: OutputBus,
    pub initial_speaking: bool,
    pub initial_epoch: u64,
    pub callbacks: ContinuousTickerCallbacks,
}

/// Wait-free telemetry snapshot published atomically at the end of every 20Hz tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousTelemetrySnapshot {
    pub epoch: u64,
    pub tick_count: u64,
    pub action: ExpressionAction,
    pub hazard_survival: f32,
    pub overdue_surprise: f32,
    pub fast_weight_norm: f32,
    pub gdn_surprise_drift: f32,
    pub last_tick_us: u64,
    pub max_tick_us: u64,
    pub recorder_dropped_frames: u64,
}

impl Default for ContinuousTelemetrySnapshot {
    fn default() -> Self {
        Self {
            epoch: 0,
            tick_count: 0,
            action: ExpressionAction::Continue,
            hazard_survival: 1.0,
            overdue_surprise: 0.0,
            fast_weight_norm: 0.0,
            gdn_surprise_drift: 0.0,
            last_tick_us: 0,
            max_tick_us: 0,
            recorder_dropped_frames: 0,
        }
    }
}

struct AtomicContinuousTelemetry {
    epoch: AtomicU64,
    tick_count: AtomicU64,
    action: AtomicU8,
    hazard_survival_bits: AtomicU32,
    overdue_surprise_bits: AtomicU32,
    fast_weight_norm_bits: AtomicU32,
    gdn_surprise_drift_bits: AtomicU32,
    last_tick_us: AtomicU64,
    max_tick_us: AtomicU64,
    recorder_dropped_frames: AtomicU64,
}

impl AtomicContinuousTelemetry {
    fn new(epoch: u64) -> Self {
        Self {
            epoch: AtomicU64::new(epoch),
            tick_count: AtomicU64::new(0),
            action: AtomicU8::new(ExpressionAction::Continue.index() as u8),
            hazard_survival_bits: AtomicU32::new(1.0f32.to_bits()),
            overdue_surprise_bits: AtomicU32::new(0.0f32.to_bits()),
            fast_weight_norm_bits: AtomicU32::new(0.0f32.to_bits()),
            gdn_surprise_drift_bits: AtomicU32::new(0.0f32.to_bits()),
            last_tick_us: AtomicU64::new(0),
            max_tick_us: AtomicU64::new(0),
            recorder_dropped_frames: AtomicU64::new(0),
        }
    }

    fn store_tick(&self, snap: &ContinuousSnapshot, gdn_drift: f32, tick_us: u64) {
        self.epoch.store(snap.epoch, Ordering::Release);
        self.tick_count.store(snap.tick_count, Ordering::Release);
        self.action
            .store(snap.action.index() as u8, Ordering::Release);
        self.hazard_survival_bits
            .store(snap.hazard.survival_prob.to_bits(), Ordering::Release);
        let overdue = (1.0 - snap.hazard.survival_prob).clamp(0.0, 1.0);
        self.overdue_surprise_bits
            .store(overdue.to_bits(), Ordering::Release);
        self.fast_weight_norm_bits
            .store(snap.fw_frobenius_norm.to_bits(), Ordering::Release);
        self.gdn_surprise_drift_bits
            .store(gdn_drift.to_bits(), Ordering::Release);
        self.last_tick_us.store(tick_us, Ordering::Release);
        self.max_tick_us.fetch_max(tick_us, Ordering::AcqRel);
    }

    fn note_dropped_frame(&self) {
        self.recorder_dropped_frames.fetch_add(1, Ordering::Relaxed);
    }

    fn load(&self) -> ContinuousTelemetrySnapshot {
        let action_idx = self.action.load(Ordering::Acquire) as usize;
        ContinuousTelemetrySnapshot {
            epoch: self.epoch.load(Ordering::Acquire),
            tick_count: self.tick_count.load(Ordering::Acquire),
            action: ExpressionAction::from_index(action_idx)
                .unwrap_or(ExpressionAction::Continue),
            hazard_survival: f32::from_bits(self.hazard_survival_bits.load(Ordering::Acquire)),
            overdue_surprise: f32::from_bits(self.overdue_surprise_bits.load(Ordering::Acquire)),
            fast_weight_norm: f32::from_bits(self.fast_weight_norm_bits.load(Ordering::Acquire)),
            gdn_surprise_drift: f32::from_bits(
                self.gdn_surprise_drift_bits.load(Ordering::Acquire),
            ),
            last_tick_us: self.last_tick_us.load(Ordering::Acquire),
            max_tick_us: self.max_tick_us.load(Ordering::Acquire),
            recorder_dropped_frames: self.recorder_dropped_frames.load(Ordering::Acquire),
        }
    }
}

static RECORDER_PROBE_SEQ: AtomicU64 = AtomicU64::new(0);

fn probe_dir_writable(dir: &Path) -> Result<()> {
    let seq = RECORDER_PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe = dir.join(format!(
        ".wife_w4tl_probe_{}_{}.tmp",
        std::process::id(),
        seq
    ));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .with_context(|| {
            format!(
                "w4tl timeline recorder dir is not writable: {}",
                dir.display()
            )
        })?;
    drop(file);
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

enum RecorderMsg {
    Frame(TimelineFrame),
    Flush(Option<SyncSender<bool>>),
    Shutdown,
}

struct AsyncTimelineRecorderHandle {
    tx: Option<SyncSender<RecorderMsg>>,
    join: Option<JoinHandle<()>>,
}

impl AsyncTimelineRecorderHandle {
    fn spawn(cfg: TimelineRecorderConfig) -> Result<Self> {
        cfg.validate()?;
        std::fs::create_dir_all(&cfg.dir).with_context(|| {
            format!(
                "failed to create w4tl timeline recorder dir {}",
                cfg.dir.display()
            )
        })?;
        probe_dir_writable(&cfg.dir)?;
        let (tx, rx) = mpsc::sync_channel::<RecorderMsg>(cfg.channel_capacity);
        let join = thread::Builder::new()
            .name("wife-w4tl-recorder".to_string())
            .spawn(move || recorder_worker_loop(cfg, rx))
            .context("failed to spawn wife-w4tl-recorder thread")?;
        Ok(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    #[inline]
    fn try_send_frame(&self, frame: TimelineFrame) -> bool {
        let Some(ref tx) = self.tx else {
            return false;
        };
        match tx.try_send(RecorderMsg::Frame(frame)) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    fn flush_blocking(&self, timeout: Duration) -> bool {
        let Some(ref tx) = self.tx else {
            return false;
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel::<bool>(1);
        if tx.send(RecorderMsg::Flush(Some(ack_tx))).is_err() {
            return false;
        }
        ack_rx.recv_timeout(timeout).unwrap_or(false)
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.try_send(RecorderMsg::Shutdown);
            drop(tx);
        }
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AsyncTimelineRecorderHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Metadata for one persisted `.w4tl` timeline segment on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimelineSegmentEntry {
    pub day_yyyymmdd: u32,
    pub seq: u64,
    pub size_bytes: u64,
    pub path: PathBuf,
}

struct SegmentWriteTarget<'a> {
    dir: &'a Path,
    prefix: &'a str,
    day_yyyymmdd: u32,
    seq: u64,
}

fn recorder_worker_loop(cfg: TimelineRecorderConfig, rx: mpsc::Receiver<RecorderMsg>) {
    let prefix = sanitize_ascii_prefix(&cfg.file_prefix);
    let max_frames = cfg.max_frames_per_file();
    let manifest_hash = ChannelManifest::locked_v1().fnv64;
    prune_timeline_segments(
        &cfg.dir,
        &prefix,
        cfg.max_rolling_files,
        cfg.max_total_bytes,
    );
    let mut current_day = local_day_yyyymmdd();
    let mut seq: u64 = find_next_daily_seq(&cfg.dir, &prefix, current_day);
    let mut active_frames: Vec<TimelineFrame> = Vec::with_capacity(max_frames.min(4096));
    let mut dirty = false;

    while let Ok(msg) = rx.recv() {
        match msg {
            RecorderMsg::Frame(frame) => {
                let day_now = local_day_yyyymmdd();
                if day_now != current_day {
                    if dirty && !active_frames.is_empty() {
                        let target = SegmentWriteTarget {
                            dir: &cfg.dir,
                            prefix: &prefix,
                            day_yyyymmdd: current_day,
                            seq,
                        };
                        if let Err(err) =
                            write_segment_atomic(&target, &active_frames, manifest_hash)
                        {
                            tracing::warn!(%err, day = current_day, seq, "w4tl day rollover write failed");
                        } else {
                            prune_timeline_segments(
                                &cfg.dir,
                                &prefix,
                                cfg.max_rolling_files,
                                cfg.max_total_bytes,
                            );
                        }
                    }
                    active_frames.clear();
                    current_day = day_now;
                    seq = find_next_daily_seq(&cfg.dir, &prefix, current_day);
                }
                active_frames.push(frame);
                dirty = true;
                if active_frames.len() >= max_frames {
                    let target = SegmentWriteTarget {
                        dir: &cfg.dir,
                        prefix: &prefix,
                        day_yyyymmdd: current_day,
                        seq,
                    };
                    if let Err(err) = write_segment_atomic(&target, &active_frames, manifest_hash) {
                        tracing::warn!(%err, day = current_day, seq, "w4tl segment rotation write failed");
                    } else {
                        prune_timeline_segments(
                            &cfg.dir,
                            &prefix,
                            cfg.max_rolling_files,
                            cfg.max_total_bytes,
                        );
                        seq = seq.saturating_add(1);
                    }
                    active_frames.clear();
                    dirty = false;
                }
            }
            RecorderMsg::Flush(ack) => {
                let mut ok = true;
                if dirty && !active_frames.is_empty() {
                    let target = SegmentWriteTarget {
                        dir: &cfg.dir,
                        prefix: &prefix,
                        day_yyyymmdd: current_day,
                        seq,
                    };
                    if let Err(err) = write_segment_atomic(&target, &active_frames, manifest_hash) {
                        tracing::warn!(%err, day = current_day, seq, "w4tl explicit flush failed");
                        ok = false;
                    } else {
                        prune_timeline_segments(
                            &cfg.dir,
                            &prefix,
                            cfg.max_rolling_files,
                            cfg.max_total_bytes,
                        );
                        dirty = false;
                    }
                }
                if let Some(tx) = ack {
                    let _ = tx.send(ok);
                }
            }
            RecorderMsg::Shutdown => {
                break;
            }
        }
    }

    if dirty && !active_frames.is_empty() {
        let target = SegmentWriteTarget {
            dir: &cfg.dir,
            prefix: &prefix,
            day_yyyymmdd: current_day,
            seq,
        };
        if let Err(err) = write_segment_atomic(&target, &active_frames, manifest_hash) {
            tracing::warn!(%err, day = current_day, seq, "w4tl final flush failed");
        } else {
            prune_timeline_segments(
                &cfg.dir,
                &prefix,
                cfg.max_rolling_files,
                cfg.max_total_bytes,
            );
        }
    }
}

fn segment_file_path(target: &SegmentWriteTarget<'_>) -> PathBuf {
    target.dir.join(format!(
        "{}_{:08}_{:06}.w4tl",
        target.prefix, target.day_yyyymmdd, target.seq
    ))
}

fn write_segment_atomic(
    target: &SegmentWriteTarget<'_>,
    frames: &[TimelineFrame],
    manifest_hash: u64,
) -> Result<()> {
    let bytes = encode_timeline_bytes(frames, manifest_hash)?;
    let final_path = segment_file_path(target);
    let tmp_path = target.dir.join(format!(
        "{}_{:08}_{:06}.w4tl.tmp",
        target.prefix, target.day_yyyymmdd, target.seq
    ));
    std::fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp w4tl file {}", tmp_path.display()))?;
    if final_path.exists() {
        let _ = std::fs::remove_file(&final_path);
    }
    if let Err(err) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to rename temp w4tl {} -> {}",
                tmp_path.display(),
                final_path.display()
            )
        });
    }
    Ok(())
}

fn parse_segment_filename(name: &str, prefix: &str) -> Option<(u32, u64)> {
    let head = format!("{prefix}_");
    let rest = name.strip_prefix(&head)?.strip_suffix(".w4tl")?;
    if let Some((day_str, seq_str)) = rest.split_once('_') {
        if day_str.len() == 8
            && day_str.bytes().all(|b| b.is_ascii_digit())
            && !seq_str.is_empty()
            && seq_str.bytes().all(|b| b.is_ascii_digit())
        {
            let day = day_str.parse::<u32>().ok()?;
            let seq = seq_str.parse::<u64>().ok()?;
            return Some((day, seq));
        }
        return None;
    }
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        let seq = rest.parse::<u64>().ok()?;
        return Some((0, seq));
    }
    None
}

/// List all `.w4tl` timeline segments under `dir` matching `prefix`, sorted oldest-first
/// chronologically by `(day_yyyymmdd, seq)`.
pub fn list_timeline_segments(dir: &Path, prefix: &str) -> Vec<TimelineSegmentEntry> {
    let clean_prefix = sanitize_ascii_prefix(prefix);
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((day_yyyymmdd, seq)) = parse_segment_filename(name, &clean_prefix) else {
            continue;
        };
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        found.push(TimelineSegmentEntry {
            day_yyyymmdd,
            seq,
            size_bytes,
            path,
        });
    }
    found.sort_by_key(|s| (s.day_yyyymmdd, s.seq));
    found
}

fn find_next_daily_seq(dir: &Path, prefix: &str, day_yyyymmdd: u32) -> u64 {
    list_timeline_segments(dir, prefix)
        .into_iter()
        .filter(|s| s.day_yyyymmdd == day_yyyymmdd)
        .map(|s| s.seq)
        .max()
        .map_or(0, |seq| seq.saturating_add(1))
}

/// Prune oldest `.w4tl` segments so both `remaining <= max_files` and `total_bytes <= max_total_bytes`
/// hold while preserving at least the newest segment. Returns the number of removed files.
pub fn prune_timeline_segments(
    dir: &Path,
    prefix: &str,
    max_files: usize,
    max_total_bytes: u64,
) -> usize {
    let files = list_timeline_segments(dir, prefix);
    let effective_max_files = max_files.max(1);
    let mut remaining = files.len();
    let mut total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
    let prunable_count = files.len().saturating_sub(1);
    let mut removed = 0usize;
    for seg in files.into_iter().take(prunable_count) {
        let over_count = remaining > effective_max_files;
        let over_bytes = total_bytes > max_total_bytes && remaining > 1;
        if !over_count && !over_bytes {
            break;
        }
        match std::fs::remove_file(&seg.path) {
            Ok(()) => {
                remaining = remaining.saturating_sub(1);
                total_bytes = total_bytes.saturating_sub(seg.size_bytes);
                removed += 1;
            }
            Err(err) => {
                tracing::warn!(
                    path = %seg.path.display(),
                    %err,
                    "failed to prune oldest w4tl timeline segment"
                );
            }
        }
    }
    removed
}

/// Single-owner state holding the ONE `ContinuousMindEngine` instance.
/// Moved seamlessly between inline ownership and the 20Hz OS thread (zero cloning!).
struct CerebellumCore {
    engine: ContinuousMindEngine,
    mode: ContinuousTickerMode,
    mono_origin: Instant,
    last_tick: Instant,
    last_wall_at: f64,
    last_action: ExpressionAction,
    last_action_at_wall: f64,
    last_action_instant: Instant,
    last_emitted_directive: ExpressionAction,
    smoothed_emotions: [f32; NUM_EMOTION_DIMS],
    cvec_v2_axes: HashMap<String, f32>,
    overdue_latched: bool,
    last_overdue_at: Option<Instant>,
    pending_event_reset: bool,
    last_tts_speaking: Option<bool>,
}

impl CerebellumCore {
    fn new(
        weights: ContinuousMindWeights,
        epoch: u64,
        ring_capacity: usize,
        mode: ContinuousTickerMode,
    ) -> Self {
        let now = Instant::now();
        let mut cvec_v2_axes = HashMap::with_capacity(2);
        cvec_v2_axes.insert(JA_LOCK_AXIS.to_string(), 0.0);
        cvec_v2_axes.insert(ANTI_ASSISTANT_AXIS.to_string(), 0.0);
        Self {
            engine: ContinuousMindEngine::new(weights, epoch, ring_capacity),
            mode,
            mono_origin: now,
            last_tick: now,
            last_wall_at: 0.0,
            last_action: ExpressionAction::Continue,
            last_action_at_wall: 0.0,
            last_action_instant: now,
            last_emitted_directive: ExpressionAction::Continue,
            smoothed_emotions: [0.0; NUM_EMOTION_DIMS],
            cvec_v2_axes,
            overdue_latched: false,
            last_overdue_at: None,
            pending_event_reset: false,
            last_tts_speaking: None,
        }
    }

    fn reset_runtime_markers(&mut self) {
        let now = Instant::now();
        self.last_tick = now;
        self.last_wall_at = 0.0;
        self.last_action = ExpressionAction::Continue;
        self.last_action_at_wall = 0.0;
        self.last_action_instant = now;
        self.last_emitted_directive = ExpressionAction::Continue;
        self.smoothed_emotions = [0.0; NUM_EMOTION_DIMS];
        self.overdue_latched = false;
        self.last_overdue_at = None;
        self.pending_event_reset = false;
        self.last_tts_speaking = None;
    }

    fn step_from_scalars(
        &mut self,
        x_obs: [f32; NUM_CHANNELS],
        obs_mask: [f32; NUM_CHANNELS],
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
    ) -> ContinuousSnapshot {
        let dt = if self.last_wall_at > 0.0 && now > self.last_wall_at {
            ((now - self.last_wall_at) as f32).clamp(0.005, 86400.0)
        } else {
            0.05
        };
        let mono_secs = self.mono_origin.elapsed().as_secs_f64();
        self.step_deterministic(DeterministicStepInput {
            x_obs,
            obs_mask,
            dt_secs: dt,
            phase,
            tts_speaking,
            event_reset: None,
            mono_secs,
            wall_unix_secs: now,
        })
    }

    fn step_deterministic(&mut self, input: DeterministicStepInput) -> ContinuousSnapshot {
        let dwell_ms = if self.last_action_at_wall > 0.0
            && input.wall_unix_secs >= self.last_action_at_wall
        {
            ((input.wall_unix_secs - self.last_action_at_wall) * 1000.0) as f32
        } else {
            0.0
        };
        let active_audio =
            input.tts_speaking || matches!(input.phase, MindPhase::Speaking | MindPhase::BeatGap);
        let plant = PlantContext {
            is_speaking: if active_audio { 1.0 } else { 0.0 },
            audio_delay_ms: if active_audio {
                WAVEOUT_RING_HORIZON_MS
            } else {
                0.0
            },
            dwell_ms,
            rem_utt_frac: if active_audio { 0.5 } else { 0.0 },
            barge_in_prob: input.x_obs[ChannelId::MicVad.index()].clamp(0.0, 1.0),
            last_action: self.last_action,
            revise_feasible: if matches!(input.phase, MindPhase::Thinking | MindPhase::BeatGap) {
                1.0
            } else {
                0.0
            },
        };
        let snap = self.engine.step(&ContinuousStepInput {
            x_obs: input.x_obs,
            obs_mask: input.obs_mask,
            dt: input.dt_secs.clamp(1e-4, 86400.0),
            plant,
            event_reset: input.event_reset,
            mono_secs: input.mono_secs,
            wall_unix_secs: input.wall_unix_secs,
        });
        self.last_wall_at = input.wall_unix_secs;
        if snap.action != self.last_action {
            self.last_action = snap.action;
            self.last_action_at_wall = input.wall_unix_secs;
            self.last_action_instant = Instant::now();
        }
        snap
    }

    fn evaluate_third_person(
        &mut self,
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
    ) -> ContinuousEventDirective {
        let mut x_obs = [0.0f32; NUM_CHANNELS];
        let mut obs_mask = [0.0f32; NUM_CHANNELS];
        x_obs[ChannelId::CameraThirdPerson.index()] = 1.0;
        obs_mask[ChannelId::CameraThirdPerson.index()] = 1.0;
        x_obs[ChannelId::TtsSpeaking.index()] = if tts_speaking { 1.0 } else { 0.0 };
        obs_mask[ChannelId::TtsSpeaking.index()] = 1.0;
        let snap = self.step_from_scalars(x_obs, obs_mask, phase, tts_speaking, now);
        let active = phase.is_active_output() || tts_speaking;
        let action = if active {
            ExpressionAction::Stop
        } else {
            ExpressionAction::Replan
        };
        ContinuousEventDirective {
            phase,
            action,
            privacy_guarded: true,
            surprise_scalar: snap.surprise_scalar,
            should_interrupt_audio: active,
            should_replan: true,
            should_slow_tts: false,
        }
    }

    fn evaluate_vocal_burst(&mut self, input: VocalBurstEvalInput) -> ContinuousEventDirective {
        let mut x_obs = [0.0f32; NUM_CHANNELS];
        let mut obs_mask = [0.0f32; NUM_CHANNELS];
        let intensity = input.intensity.clamp(0.0, 1.0);
        x_obs[input.channel.index()] = intensity;
        obs_mask[input.channel.index()] = 1.0;
        x_obs[ChannelId::TtsSpeaking.index()] = if input.tts_speaking { 1.0 } else { 0.0 };
        obs_mask[ChannelId::TtsSpeaking.index()] = 1.0;

        let snap = self.step_from_scalars(
            x_obs,
            obs_mask,
            input.phase,
            input.tts_speaking,
            input.now,
        );
        let active = input.phase.is_active_output() || input.tts_speaking;
        let is_acute_cough = input.channel == ChannelId::AmbientCough && intensity >= 0.75;

        let effective_action = if !active {
            if is_acute_cough || input.should_wake_conscious {
                ExpressionAction::Replan
            } else {
                match snap.action {
                    ExpressionAction::Replan | ExpressionAction::Revise => ExpressionAction::Replan,
                    _ => ExpressionAction::Wait,
                }
            }
        } else if is_acute_cough {
            if input.phase == MindPhase::Thinking || input.phase == MindPhase::BeatGap {
                ExpressionAction::Revise
            } else {
                ExpressionAction::Replan
            }
        } else {
            snap.action
        };

        let should_interrupt_audio = active
            && matches!(
                effective_action,
                ExpressionAction::Stop | ExpressionAction::Revise | ExpressionAction::Replan
            );
        let should_replan = matches!(
            effective_action,
            ExpressionAction::Revise | ExpressionAction::Replan
        );
        let should_slow_tts =
            active && matches!(effective_action, ExpressionAction::Slow | ExpressionAction::Pause);

        ContinuousEventDirective {
            phase: input.phase,
            action: effective_action,
            privacy_guarded: false,
            surprise_scalar: snap.surprise_scalar,
            should_interrupt_audio,
            should_replan,
            should_slow_tts,
        }
    }
}

struct CerebellumThreadLaunch {
    core: Box<CerebellumCore>,
    deps: ContinuousTickerDeps,
    cfg: ContinuousTickerConfig,
    recorder: Option<AsyncTimelineRecorderHandle>,
    runtime_cfg: Option<ContinuousRuntimeConfig>,
    output_bus: Option<(OutputBus, OutputSubscriptionId)>,
    has_recorder: bool,
}

enum CerebellumCommand {
    ResetEpoch(u64),
    ReloadWeights {
        weights: Box<ContinuousMindWeights>,
        epoch: u64,
        mode: ContinuousTickerMode,
    },
    ClearChannel(ChannelId),
    NotifyUserEvent,
    LastSnapshot(SyncSender<ContinuousSnapshot>),
    StepDeterministic {
        input: Box<DeterministicStepInput>,
        reply: SyncSender<ContinuousSnapshot>,
    },
    StepFromScalars {
        x_obs: [f32; NUM_CHANNELS],
        obs_mask: [f32; NUM_CHANNELS],
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
        reply: SyncSender<ContinuousSnapshot>,
    },
    EvalThirdPerson {
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
        reply: SyncSender<ContinuousEventDirective>,
    },
    EvalVocalBurst {
        input: VocalBurstEvalInput,
        reply: SyncSender<ContinuousEventDirective>,
    },
    ExtractFastWeightSummary(SyncSender<FastWeightSummaryRecord>),
    FlushRecorder(SyncSender<bool>),
    Shutdown,
}

/// Lightweight clonable handle for flushing the async `.w4tl` recorder without holding caller locks.
#[derive(Clone)]
pub struct TickerFlushHandle {
    cmd_tx: SyncSender<CerebellumCommand>,
}

impl TickerFlushHandle {
    pub fn flush_blocking(&self, timeout: Duration) -> bool {
        let (tx, rx) = mpsc::sync_channel::<bool>(1);
        if self.cmd_tx.send(CerebellumCommand::FlushRecorder(tx)).is_err() {
            return false;
        }
        rx.recv_timeout(timeout).unwrap_or(false)
    }
}

struct RunningCerebellum {
    cmd_tx: SyncSender<CerebellumCommand>,
    stop_flag: Arc<AtomicBool>,
    mode_atomic: Arc<AtomicU8>,
    has_recorder: bool,
    telemetry: Arc<AtomicContinuousTelemetry>,
    join: Option<JoinHandle<Box<CerebellumCore>>>,
    runtime_cfg: Option<ContinuousRuntimeConfig>,
    output_bus: Option<(OutputBus, OutputSubscriptionId)>,
}

impl RunningCerebellum {
    fn shutdown(mut self) -> Option<Box<CerebellumCore>> {
        if let Some((bus, sub)) = self.output_bus.take() {
            bus.unsubscribe(sub);
        }
        self.stop_flag.store(true, Ordering::Release);
        let _ = self.cmd_tx.try_send(CerebellumCommand::Shutdown);
        self.join.take().and_then(|handle| handle.join().ok())
    }
}

enum EngineOwner {
    Inline(Box<CerebellumCore>),
    Running(RunningCerebellum),
}

struct TickerThreadContext {
    core: Box<CerebellumCore>,
    deps: ContinuousTickerDeps,
    cfg: ContinuousTickerConfig,
    cmd_rx: mpsc::Receiver<CerebellumCommand>,
    stop_flag: Arc<AtomicBool>,
    mode_atomic: Arc<AtomicU8>,
    telemetry: Arc<AtomicContinuousTelemetry>,
    recorder: Option<AsyncTimelineRecorderHandle>,
}

fn cerebellum_thread_main(ctx: TickerThreadContext) -> Box<CerebellumCore> {
    let TickerThreadContext {
        mut core,
        deps,
        cfg,
        cmd_rx,
        stop_flag,
        mode_atomic,
        telemetry,
        mut recorder,
    } = ctx;
    core.last_tick = Instant::now();
    let mut next_deadline = Instant::now() + cfg.tick_interval;

    loop {
        if stop_flag.load(Ordering::Acquire) {
            break;
        }
        let now = Instant::now();
        let wait = next_deadline.saturating_duration_since(now);
        match cmd_rx.recv_timeout(wait) {
            Ok(cmd) => {
                if handle_command(cmd, &mut core, &cfg, &mode_atomic, &mut recorder) {
                    break;
                }
                while !stop_flag.load(Ordering::Acquire) {
                    let Ok(more) = cmd_rx.try_recv() else {
                        break;
                    };
                    if handle_command(more, &mut core, &cfg, &mode_atomic, &mut recorder) {
                        stop_flag.store(true, Ordering::Release);
                        break;
                    }
                }
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                if Instant::now() < next_deadline {
                    continue;
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }

        while !stop_flag.load(Ordering::Acquire) {
            let Ok(cmd) = cmd_rx.try_recv() else {
                break;
            };
            if handle_command(cmd, &mut core, &cfg, &mode_atomic, &mut recorder) {
                stop_flag.store(true, Ordering::Release);
                break;
            }
        }
        if stop_flag.load(Ordering::Acquire) {
            break;
        }

        run_single_tick(&mut core, &deps, &cfg, &telemetry, recorder.as_ref());

        let after = Instant::now();
        next_deadline += cfg.tick_interval;
        if next_deadline < after {
            next_deadline = after + cfg.tick_interval;
        }
    }

    if let Some(mut rec) = recorder.take() {
        rec.shutdown();
    }
    core
}

fn handle_command(
    cmd: CerebellumCommand,
    core: &mut CerebellumCore,
    cfg: &ContinuousTickerConfig,
    mode_atomic: &AtomicU8,
    recorder: &mut Option<AsyncTimelineRecorderHandle>,
) -> bool {
    match cmd {
        CerebellumCommand::ResetEpoch(next_epoch) => {
            core.engine.reset_for_epoch(next_epoch);
            core.reset_runtime_markers();
            false
        }
        CerebellumCommand::ReloadWeights {
            weights,
            epoch,
            mode,
        } => {
            core.engine = ContinuousMindEngine::new(*weights, epoch, cfg.timeline_ring_capacity);
            core.mode = mode;
            mode_atomic.store(mode as u8, Ordering::Release);
            core.reset_runtime_markers();
            false
        }
        CerebellumCommand::ClearChannel(ch) => {
            core.engine.clear_channel(ch.index());
            false
        }
        CerebellumCommand::NotifyUserEvent => {
            core.pending_event_reset = true;
            false
        }
        CerebellumCommand::LastSnapshot(reply) => {
            let _ = reply.send(core.engine.last_snapshot());
            false
        }
        CerebellumCommand::StepDeterministic { input, reply } => {
            let snap = core.step_deterministic(*input);
            let _ = reply.send(snap);
            false
        }
        CerebellumCommand::StepFromScalars {
            x_obs,
            obs_mask,
            phase,
            tts_speaking,
            now,
            reply,
        } => {
            let snap = core.step_from_scalars(x_obs, obs_mask, phase, tts_speaking, now);
            let _ = reply.send(snap);
            false
        }
        CerebellumCommand::EvalThirdPerson {
            phase,
            tts_speaking,
            now,
            reply,
        } => {
            let dir = core.evaluate_third_person(phase, tts_speaking, now);
            let _ = reply.send(dir);
            false
        }
        CerebellumCommand::EvalVocalBurst { input, reply } => {
            let dir = core.evaluate_vocal_burst(input);
            let _ = reply.send(dir);
            false
        }
        CerebellumCommand::ExtractFastWeightSummary(reply) => {
            let _ = reply.send(core.engine.extract_fast_weight_summary());
            false
        }
        CerebellumCommand::FlushRecorder(reply) => {
            let ok = recorder
                .as_ref()
                .is_some_and(|r| r.flush_blocking(Duration::from_secs(2)));
            let _ = reply.send(ok);
            false
        }
        CerebellumCommand::Shutdown => true,
    }
}

fn run_single_tick(
    core: &mut CerebellumCore,
    deps: &ContinuousTickerDeps,
    cfg: &ContinuousTickerConfig,
    telemetry: &AtomicContinuousTelemetry,
    recorder: Option<&AsyncTimelineRecorderHandle>,
) {
    let tick_start = Instant::now();
    let dt = tick_start
        .saturating_duration_since(core.last_tick)
        .as_secs_f32()
        .clamp(1e-4, 86400.0);
    core.last_tick = tick_start;

    let mut scalars = deps.world.take_continuous_scalars();
    let gdn_drift = deps.brain.last_gdn_surprise_drift();
    let phase = deps.phase.load();
    let tts_speaking = deps.tts_speaking.load(Ordering::Acquire);
    if core.last_tts_speaking.is_some_and(|prev| prev != tts_speaking)
        && scalars.obs_mask[ChannelId::TtsSpeaking.index()] == 0.0
    {
        scalars.x_obs[ChannelId::TtsSpeaking.index()] = if tts_speaking { 1.0 } else { 0.0 };
        scalars.obs_mask[ChannelId::TtsSpeaking.index()] = 1.0;
    }
    core.last_tts_speaking = Some(tts_speaking);

    let active_audio = tts_speaking || matches!(phase, MindPhase::Speaking | MindPhase::BeatGap);
    let dwell_ms = tick_start
        .saturating_duration_since(core.last_action_instant)
        .as_secs_f32()
        * 1000.0;

    let plant = PlantContext {
        is_speaking: if active_audio { 1.0 } else { 0.0 },
        audio_delay_ms: if active_audio {
            WAVEOUT_RING_HORIZON_MS
        } else {
            0.0
        },
        dwell_ms,
        rem_utt_frac: if active_audio { 0.5 } else { 0.0 },
        barge_in_prob: scalars.x_obs[ChannelId::MicVad.index()].clamp(0.0, 1.0),
        last_action: core.last_action,
        revise_feasible: if matches!(phase, MindPhase::Thinking | MindPhase::BeatGap) {
            1.0
        } else {
            0.0
        },
    };

    let event_reset = if core.pending_event_reset {
        core.pending_event_reset = false;
        Some(1.0)
    } else {
        None
    };

    let wall_now = unix_now_secs();
    let snap = core.engine.step(&ContinuousStepInput {
        x_obs: scalars.x_obs,
        obs_mask: scalars.obs_mask,
        dt,
        plant,
        event_reset,
        mono_secs: core.mono_origin.elapsed().as_secs_f64(),
        wall_unix_secs: wall_now,
    });
    core.last_wall_at = wall_now;

    if snap.action != core.last_action {
        core.last_action = snap.action;
        core.last_action_at_wall = wall_now;
        core.last_action_instant = tick_start;
    }

    if core.mode == ContinuousTickerMode::TrainedNeural {
        let alpha = cfg.emotion_ema_alpha;
        for dim in 0..NUM_EMOTION_DIMS {
            let target = snap.live_emotions_16[dim];
            let next = core.smoothed_emotions[dim] + alpha * (target - core.smoothed_emotions[dim]);
            core.smoothed_emotions[dim] = next;
        }
        if let Some(ref on_delta) = deps.callbacks.on_emotion_delta {
            on_delta(&core.smoothed_emotions);
        }
        if let Some(ref on_axes) = deps.callbacks.on_cvec_v2_axes {
            if let Some(slot) = core.cvec_v2_axes.get_mut(JA_LOCK_AXIS) {
                *slot = snap.cvec_weights_18[16];
            }
            if let Some(slot) = core.cvec_v2_axes.get_mut(ANTI_ASSISTANT_AXIS) {
                *slot = snap.cvec_weights_18[17];
            }
            on_axes(&core.cvec_v2_axes);
        }
    }

    let tick_us = tick_start.elapsed().as_micros() as u64;
    telemetry.store_tick(&snap, gdn_drift, tick_us);

    if let Some(rec) = recorder {
        if let Some(&frame) = core.engine.timeline().latest() {
            if !rec.try_send_frame(frame) {
                telemetry.note_dropped_frame();
            }
        }
    }

    if core.mode != ContinuousTickerMode::TrainedNeural {
        return;
    }

    let overdue = (1.0 - snap.hazard.survival_prob).clamp(0.0, 1.0);
    if event_reset.is_some() {
        core.overdue_latched = false;
    } else if overdue <= cfg.overdue_reset_threshold {
        core.overdue_latched = false;
    } else if overdue >= cfg.overdue_trigger_threshold && !core.overdue_latched {
        let cooldown_ok = core
            .last_overdue_at
            .is_none_or(|prev| tick_start.saturating_duration_since(prev) >= cfg.overdue_cooldown);
        if cooldown_ok {
            core.overdue_latched = true;
            core.last_overdue_at = Some(tick_start);
            if let Some(ref cb) = deps.callbacks.on_overdue_silence {
                let ev = OverdueSilenceEvent {
                    epoch: snap.epoch,
                    tick_count: snap.tick_count,
                    wait_elapsed_secs: snap.hazard.wait_elapsed_secs,
                    survival_prob: snap.hazard.survival_prob,
                    overdue_surprise: overdue,
                    gdn_surprise_drift: gdn_drift,
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(ev))).is_err() {
                    tracing::error!(
                        epoch = snap.epoch,
                        tick_count = snap.tick_count,
                        "on_overdue_silence callback panicked; isolated from 20Hz cerebellum"
                    );
                }
            }
        }
    }

    if let Some(ref cb) = deps.callbacks.on_expression_directive {
        let action_dwell = tick_start.saturating_duration_since(core.last_action_instant);
        let should_emit = if snap.action == ExpressionAction::Stop {
            core.last_emitted_directive != ExpressionAction::Stop
        } else if snap.action == ExpressionAction::Continue {
            core.last_emitted_directive = ExpressionAction::Continue;
            false
        } else {
            snap.action != core.last_emitted_directive && action_dwell >= cfg.directive_min_dwell
        };
        if should_emit {
            core.last_emitted_directive = snap.action;
            let ev = ExpressionDirectiveEvent {
                epoch: snap.epoch,
                tick_count: snap.tick_count,
                phase,
                action: snap.action,
                surprise_scalar: snap.surprise_scalar,
                gdn_surprise_drift: gdn_drift,
                overdue_surprise: overdue,
            };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(ev))).is_err() {
                tracing::error!(
                    epoch = snap.epoch,
                    tick_count = snap.tick_count,
                    action = snap.action.as_str(),
                    "on_expression_directive callback panicked; isolated from 20Hz cerebellum"
                );
            }
        }
    }
}

fn ensure_models_dir(home: &AppHome) -> Result<()> {
    let dir = continuous_models_dir(home);
    std::fs::create_dir_all(&dir).with_context(|| {
        format!(
            "failed to create continuous models directory {}",
            dir.display()
        )
    })
}

fn default_weights() -> ContinuousMindWeights {
    ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261229)
        .expect("valid default arch8 continuous weights")
}

/// Single-owner 20Hz Arch-8 Cerebellum runtime.
///
/// Owns literally ONE `ContinuousMindEngine` (0 MiB VRAM, zero duplicate clones).
/// Moves that engine into a dedicated 20Hz OS thread when started, and moves it back
/// inline on `stop()` / `close()`. Supports deterministic fake-clock stepping when inline.
pub struct CerebellumRuntime {
    lifecycle_lock: Mutex<()>,
    closed: AtomicBool,
    owner: Mutex<EngineOwner>,
}

impl CerebellumRuntime {
    pub fn new_default(epoch: u64) -> Self {
        Self::from_weights(default_weights(), epoch)
    }

    pub fn from_weights(weights: ContinuousMindWeights, epoch: u64) -> Self {
        let core = CerebellumCore::new(
            weights,
            epoch.max(1),
            1200,
            ContinuousTickerMode::TrainedNeural,
        );
        Self {
            lifecycle_lock: Mutex::new(()),
            closed: AtomicBool::new(false),
            owner: Mutex::new(EngineOwner::Inline(Box::new(core))),
        }
    }

    /// Start the 20Hz background loop directly with explicit `ContinuousTickerDeps` & `ContinuousTickerConfig`,
    /// moving the single-owner engine into the 20Hz thread without cloning weights.
    pub fn start_with_deps(
        &self,
        deps: ContinuousTickerDeps,
        cfg: ContinuousTickerConfig,
    ) -> Result<bool> {
        let _life = self.lifecycle_lock.lock();
        if self.closed.load(Ordering::Acquire) {
            return Ok(false);
        }
        cfg.validate()?;
        self.stop_locked();
        let recorder = match cfg.recorder.clone() {
            Some(rec_cfg) => Some(AsyncTimelineRecorderHandle::spawn(rec_cfg)?),
            None => None,
        };
        let has_recorder = recorder.is_some();
        let mut guard = self.owner.lock();
        let mut core = match std::mem::replace(
            &mut *guard,
            EngineOwner::Inline(Box::new(CerebellumCore::new(
                default_weights(),
                cfg.initial_epoch.max(1),
                cfg.timeline_ring_capacity,
                cfg.mode,
            ))),
        ) {
            EngineOwner::Inline(c) => c,
            EngineOwner::Running(_) => unreachable!("stop_locked guarantees Inline"),
        };
        core.mode = cfg.mode;
        let running = Self::spawn_thread_from_core(CerebellumThreadLaunch {
            core,
            deps,
            cfg,
            recorder,
            runtime_cfg: None,
            output_bus: None,
            has_recorder,
        })?;
        *guard = EngineOwner::Running(running);
        Ok(true)
    }

    /// Start the 20Hz loop from `AppHome` + `WifeConfig` (discovers `.w4cm` if present,
    /// otherwise runs `ScalarCaptureOnly` with automatic daily `.w4tl` recording).
    pub fn start_for_home(
        &self,
        home: &AppHome,
        wife_cfg: &WifeConfig,
        handles: TickerLiveHandles,
    ) -> Result<bool> {
        let runtime_cfg = ContinuousRuntimeConfig::from_home_and_config(home, wife_cfg);
        let _life = self.lifecycle_lock.lock();
        if self.closed.load(Ordering::Acquire) {
            return Ok(false);
        }
        if !runtime_cfg.enabled {
            self.stop_locked();
            return Ok(false);
        }
        ensure_models_dir(home)?;
        self.apply_config_locked(runtime_cfg, handles)
    }

    pub fn start_with_config(
        &self,
        runtime_cfg: ContinuousRuntimeConfig,
        handles: TickerLiveHandles,
    ) -> Result<bool> {
        let _life = self.lifecycle_lock.lock();
        if self.closed.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.apply_config_locked(runtime_cfg, handles)
    }

    pub fn reconfigure_for_home(
        &self,
        home: &AppHome,
        wife_cfg: &WifeConfig,
        handles: TickerLiveHandles,
    ) -> Result<bool> {
        let next_cfg = ContinuousRuntimeConfig::from_home_and_config(home, wife_cfg);
        let _life = self.lifecycle_lock.lock();
        if self.closed.load(Ordering::Acquire) {
            return Ok(false);
        }
        let unchanged = {
            let guard = self.owner.lock();
            match (&*guard, next_cfg.enabled) {
                (EngineOwner::Running(running), true) => {
                    running.runtime_cfg.as_ref() == Some(&next_cfg)
                }
                (EngineOwner::Inline(_), false) => true,
                _ => false,
            }
        };
        if unchanged {
            return Ok(next_cfg.enabled);
        }
        if !next_cfg.enabled {
            self.stop_locked();
            return Ok(false);
        }
        ensure_models_dir(home)?;
        self.apply_config_locked(next_cfg, handles)
    }

    fn apply_config_locked(
        &self,
        runtime_cfg: ContinuousRuntimeConfig,
        handles: TickerLiveHandles,
    ) -> Result<bool> {
        self.stop_locked();
        if self.closed.load(Ordering::Acquire) || !runtime_cfg.enabled {
            return Ok(false);
        }

        let (weights, mode) = match runtime_cfg.w4cm_path.as_deref() {
            Some(path) => {
                let w = ContinuousMindWeights::load_w4cm(path).with_context(|| {
                    format!("failed to load .w4cm weights from {}", path.display())
                })?;
                tracing::info!(
                    path = %path.display(),
                    "arch8 cerebellum loaded trained .w4cm weights"
                );
                (w, ContinuousTickerMode::TrainedNeural)
            }
            None => {
                tracing::info!(
                    recording = runtime_cfg.recording_enabled,
                    dir = %runtime_cfg.timelines_dir.display(),
                    "no .w4cm weights present; starting arch8 20Hz cerebellum in scalar-only .w4tl capture mode"
                );
                (default_weights(), ContinuousTickerMode::ScalarCaptureOnly)
            }
        };

        let mut cfg = ContinuousTickerConfig::default();
        cfg.initial_epoch = handles.initial_epoch.max(1);
        cfg.mode = mode;
        cfg.recorder = runtime_cfg.to_recorder_config();
        cfg.validate()?;

        let recorder = match cfg.recorder.clone() {
            Some(rec_cfg) => Some(AsyncTimelineRecorderHandle::spawn(rec_cfg)?),
            None => None,
        };
        let has_recorder = recorder.is_some();

        let tts_speaking = Arc::new(AtomicBool::new(handles.initial_speaking));
        let tts_speaking_sub = Arc::clone(&tts_speaking);
        let ai_speaking_sub = handles.output_bus.subscribe_kinds(
            &[OutputEventKind::AiSpeaking],
            Arc::new(move |ev| {
                if let OutputEvent::AiSpeaking { speaking, .. } = ev {
                    tts_speaking_sub.store(*speaking, Ordering::Release);
                }
            }),
        );

        let deps = ContinuousTickerDeps {
            world: handles.world,
            brain: handles.brain,
            phase: handles.phase,
            tts_speaking,
            callbacks: handles.callbacks,
        };

        let core = Box::new(CerebellumCore::new(
            weights,
            cfg.initial_epoch,
            cfg.timeline_ring_capacity,
            mode,
        ));
        match Self::spawn_thread_from_core(CerebellumThreadLaunch {
            core,
            deps,
            cfg,
            recorder,
            runtime_cfg: Some(runtime_cfg),
            output_bus: Some((handles.output_bus.clone(), ai_speaking_sub)),
            has_recorder,
        }) {
            Ok(running) => {
                *self.owner.lock() = EngineOwner::Running(running);
                Ok(true)
            }
            Err(err) => {
                handles.output_bus.unsubscribe(ai_speaking_sub);
                Err(err)
            }
        }
    }

    fn spawn_thread_from_core(launch: CerebellumThreadLaunch) -> Result<RunningCerebellum> {
        let CerebellumThreadLaunch {
            core,
            deps,
            cfg,
            recorder,
            runtime_cfg,
            output_bus,
            has_recorder,
        } = launch;
        let (cmd_tx, cmd_rx) =
            mpsc::sync_channel::<CerebellumCommand>(DEFAULT_COMMAND_CHANNEL_CAPACITY);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mode_atomic = Arc::new(AtomicU8::new(cfg.mode as u8));
        let telemetry = Arc::new(AtomicContinuousTelemetry::new(cfg.initial_epoch));

        let ctx = TickerThreadContext {
            core,
            deps,
            cfg,
            cmd_rx,
            stop_flag: Arc::clone(&stop_flag),
            mode_atomic: Arc::clone(&mode_atomic),
            telemetry: Arc::clone(&telemetry),
            recorder,
        };
        let join = thread::Builder::new()
            .name("wife-arch8-cerebellum".to_string())
            .spawn(move || cerebellum_thread_main(ctx))
            .context("failed to spawn wife-arch8-cerebellum thread")?;

        Ok(RunningCerebellum {
            cmd_tx,
            stop_flag,
            mode_atomic,
            has_recorder,
            telemetry,
            join: Some(join),
            runtime_cfg,
            output_bus,
        })
    }

    fn stop_locked(&self) {
        let taken = {
            let mut guard = self.owner.lock();
            if matches!(*guard, EngineOwner::Running(_)) {
                let placeholder = EngineOwner::Inline(Box::new(CerebellumCore::new(
                    default_weights(),
                    1,
                    1200,
                    ContinuousTickerMode::TrainedNeural,
                )));
                match std::mem::replace(&mut *guard, placeholder) {
                    EngineOwner::Running(r) => Some(r),
                    EngineOwner::Inline(_) => None,
                }
            } else {
                None
            }
        };
        if let Some(running) = taken {
            if let Some(returned_core) = running.shutdown() {
                *self.owner.lock() = EngineOwner::Inline(returned_core);
            }
        }
    }

    /// Stop the 20Hz thread and return the single-owner engine inline (restartable until `close()`).
    pub fn stop(&self) {
        let _life = self.lifecycle_lock.lock();
        self.stop_locked();
    }

    /// Permanently close this runtime so post-teardown `start_*` / `reconfigure_*` calls cannot resurrect threads.
    pub fn close(&self) {
        let _life = self.lifecycle_lock.lock();
        self.closed.store(true, Ordering::Release);
        self.stop_locked();
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn is_running(&self) -> bool {
        matches!(&*self.owner.lock(), EngineOwner::Running(r) if !r.stop_flag.load(Ordering::Acquire) && r.join.is_some())
    }

    pub fn has_recorder(&self) -> bool {
        match &*self.owner.lock() {
            EngineOwner::Running(r) => r.has_recorder,
            EngineOwner::Inline(_) => false,
        }
    }

    pub fn mode(&self) -> Option<ContinuousTickerMode> {
        match &*self.owner.lock() {
            EngineOwner::Running(r) => {
                Some(ContinuousTickerMode::from_u8(r.mode_atomic.load(Ordering::Acquire)))
            }
            EngineOwner::Inline(_) => None,
        }
    }

    pub fn telemetry(&self) -> Option<ContinuousTelemetrySnapshot> {
        match &*self.owner.lock() {
            EngineOwner::Running(r) => Some(r.telemetry.load()),
            EngineOwner::Inline(_) => None,
        }
    }

    pub fn flush(&self, timeout: Duration) -> bool {
        let handle = match &*self.owner.lock() {
            EngineOwner::Running(r) => Some(TickerFlushHandle {
                cmd_tx: r.cmd_tx.clone(),
            }),
            EngineOwner::Inline(_) => None,
        };
        handle.is_some_and(|h| h.flush_blocking(timeout))
    }

    pub fn load_w4cm(&self, path: impl AsRef<Path>, epoch: u64) -> Result<()> {
        let weights = ContinuousMindWeights::load_w4cm(path)?;
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => {
                    core.engine = ContinuousMindEngine::new(weights, epoch.max(1), 1200);
                    core.mode = ContinuousTickerMode::TrainedNeural;
                    core.reset_runtime_markers();
                    return Ok(());
                }
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        tx.send(CerebellumCommand::ReloadWeights {
            weights: Box::new(weights),
            epoch: epoch.max(1),
            mode: ContinuousTickerMode::TrainedNeural,
        })
        .map_err(|_| anyhow::anyhow!("cerebellum thread is not running"))
    }

    pub fn reset_for_epoch(&self, next_epoch: u64) {
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => {
                    core.engine.reset_for_epoch(next_epoch);
                    core.reset_runtime_markers();
                    return;
                }
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let _ = tx.send(CerebellumCommand::ResetEpoch(next_epoch));
    }

    pub fn clear_channel(&self, channel: ChannelId) {
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => {
                    core.engine.clear_channel(channel.index());
                    return;
                }
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let _ = tx.send(CerebellumCommand::ClearChannel(channel));
    }

    pub fn notify_user_event(&self, world: &SpatiotemporalWorld, at: f64) {
        world.publish_continuous_scalar(ChannelId::UserPresence, 1.0, at);
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => {
                    core.pending_event_reset = true;
                    return;
                }
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let _ = tx.try_send(CerebellumCommand::NotifyUserEvent);
    }

    pub fn last_snapshot(&self) -> ContinuousSnapshot {
        let tx = {
            let guard = self.owner.lock();
            match &*guard {
                EngineOwner::Inline(core) => return core.engine.last_snapshot(),
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx.send(CerebellumCommand::LastSnapshot(reply_tx)).is_ok() {
            if let Ok(snap) = reply_rx.recv_timeout(Duration::from_secs(1)) {
                return snap;
            }
        }
        ContinuousMindEngine::new(default_weights(), 1, 16).last_snapshot()
    }

    /// Step deterministically with explicit fake-clock `dt_secs`, `mono_secs`, and `wall_unix_secs`
    /// (used by `SenseSimDriver` and deterministic CPU tests).
    pub fn step_deterministic(&self, input: DeterministicStepInput) -> ContinuousSnapshot {
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => return core.step_deterministic(input),
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(CerebellumCommand::StepDeterministic {
                input: Box::new(input),
                reply: reply_tx,
            })
            .is_ok()
        {
            if let Ok(snap) = reply_rx.recv_timeout(Duration::from_secs(1)) {
                return snap;
            }
        }
        self.last_snapshot()
    }

    /// Deterministically advance `CerebellumRuntime` over `delta_secs` at `hz` ticks/sec,
    /// consuming `SpatiotemporalWorld` scalar channels on the first tick and stepping pure silence
    /// thereafter with exact monotonic fake-clock increments.
    pub fn advance_clock_steps(
        &self,
        world: &SpatiotemporalWorld,
        delta_secs: f64,
        hz: u32,
        start_now: f64,
    ) -> ContinuousSnapshot {
        let clamped_hz = hz.clamp(1, 50) as f64;
        let step_dt = (1.0 / clamped_hz) as f32;
        let max_steps = ((delta_secs.max(0.0) * clamped_hz).round() as usize).clamp(1, 2000);
        let actual_dt = if max_steps == 2000 && delta_secs > 0.0 {
            (delta_secs / max_steps as f64) as f32
        } else {
            step_dt
        };
        let mut last = self.last_snapshot();
        for i in 0..max_steps {
            let scalars = world.take_continuous_scalars();
            let now = start_now + ((i + 1) as f64) * (actual_dt as f64);
            last = self.step_deterministic(DeterministicStepInput {
                x_obs: scalars.x_obs,
                obs_mask: scalars.obs_mask,
                dt_secs: actual_dt,
                phase: MindPhase::Idle,
                tts_speaking: false,
                event_reset: None,
                mono_secs: now,
                wall_unix_secs: now,
            });
        }
        last
    }

    pub fn step_from_scalars(
        &self,
        x_obs: [f32; NUM_CHANNELS],
        obs_mask: [f32; NUM_CHANNELS],
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
    ) -> ContinuousSnapshot {
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => {
                    return core.step_from_scalars(x_obs, obs_mask, phase, tts_speaking, now);
                }
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(CerebellumCommand::StepFromScalars {
                x_obs,
                obs_mask,
                phase,
                tts_speaking,
                now,
                reply: reply_tx,
            })
            .is_ok()
        {
            if let Ok(snap) = reply_rx.recv_timeout(Duration::from_secs(1)) {
                return snap;
            }
        }
        self.last_snapshot()
    }

    /// Evaluate a third-person privacy event regardless of `MindPhase`.
    pub fn evaluate_third_person(
        &self,
        phase: MindPhase,
        tts_speaking: bool,
        now: f64,
    ) -> ContinuousEventDirective {
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => {
                    return core.evaluate_third_person(phase, tts_speaking, now);
                }
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(CerebellumCommand::EvalThirdPerson {
                phase,
                tts_speaking,
                now,
                reply: reply_tx,
            })
            .is_ok()
        {
            if let Ok(dir) = reply_rx.recv_timeout(Duration::from_secs(1)) {
                return dir;
            }
        }
        let active = phase.is_active_output() || tts_speaking;
        ContinuousEventDirective {
            phase,
            action: if active {
                ExpressionAction::Stop
            } else {
                ExpressionAction::Replan
            },
            privacy_guarded: true,
            surprise_scalar: 1.0,
            should_interrupt_audio: active,
            should_replan: true,
            should_slow_tts: false,
        }
    }

    /// Evaluate a mid-utterance `VocalBurst` (cough/sigh/sneeze) without silently dropping it.
    pub fn evaluate_vocal_burst(&self, input: VocalBurstEvalInput) -> ContinuousEventDirective {
        let tx = {
            let mut guard = self.owner.lock();
            match &mut *guard {
                EngineOwner::Inline(core) => return core.evaluate_vocal_burst(input),
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(CerebellumCommand::EvalVocalBurst {
                input,
                reply: reply_tx,
            })
            .is_ok()
        {
            if let Ok(dir) = reply_rx.recv_timeout(Duration::from_secs(1)) {
                return dir;
            }
        }
        ContinuousEventDirective {
            phase: input.phase,
            action: ExpressionAction::Continue,
            privacy_guarded: false,
            surprise_scalar: 0.0,
            should_interrupt_audio: false,
            should_replan: false,
            should_slow_tts: false,
        }
    }

    /// Extract waking fast-weight summary formatted as a `wife-mind` Layer-0 P5 consolidation DTO.
    pub fn build_sleep_consolidation_summary(
        &self,
        scope: &str,
        target: &str,
        summary: &str,
        dominant_emotion: &str,
        now: f64,
    ) -> FastWeightConsolidationSummary {
        let rec = self.extract_fast_weight_summary(Duration::from_secs(1));
        let mean_arousal = rec
            .live_emotions_16
            .iter()
            .copied()
            .fold(0.0f32, f32::max) as f64;
        FastWeightConsolidationSummary {
            scope: scope.to_string(),
            target: target.to_string(),
            summary: summary.to_string(),
            dominant_emotion: dominant_emotion.to_string(),
            peak_surprise: rec.peak_surprise as f64,
            mean_arousal,
            valence_bias: 0.0,
            frobenius_norm: rec.frobenius_norm as f64,
            active_head_count: rec.active_head_count,
            source_event_id: None,
            observed_at: now,
        }
    }

    pub fn extract_fast_weight_summary(&self, timeout: Duration) -> FastWeightSummaryRecord {
        let tx = {
            let guard = self.owner.lock();
            match &*guard {
                EngineOwner::Inline(core) => return core.engine.extract_fast_weight_summary(),
                EngineOwner::Running(r) => r.cmd_tx.clone(),
            }
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(CerebellumCommand::ExtractFastWeightSummary(reply_tx))
            .is_ok()
        {
            if let Ok(rec) = reply_rx.recv_timeout(timeout) {
                return rec;
            }
        }
        ContinuousMindEngine::new(default_weights(), 1, 16).extract_fast_weight_summary()
    }
}

impl Drop for CerebellumRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use wife_continuous::kinematic::decode_timeline_bytes;
    use wife_mind::brain::TurnRequest;

    struct MockArch8Brain {
        emotions: [AtomicU32; NUM_EMOTION_DIMS],
        emotion_writes: AtomicUsize,
        cvec_v2_active: AtomicBool,
        cvec_v2_updates: AtomicUsize,
        last_axes: Mutex<HashMap<String, f32>>,
        gdn_drift_bits: AtomicU32,
    }

    impl MockArch8Brain {
        fn new(cvec_v2_active: bool, gdn_drift: f32) -> Self {
            Self {
                emotions: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
                emotion_writes: AtomicUsize::new(0),
                cvec_v2_active: AtomicBool::new(cvec_v2_active),
                cvec_v2_updates: AtomicUsize::new(0),
                last_axes: Mutex::new(HashMap::new()),
                gdn_drift_bits: AtomicU32::new(gdn_drift.to_bits()),
            }
        }
    }

    impl BrainClient for MockArch8Brain {
        fn set_live_emotion(&self, dim: usize, value: f32) {
            if dim < NUM_EMOTION_DIMS {
                self.emotions[dim].store(value.to_bits(), Ordering::Release);
                self.emotion_writes.fetch_add(1, Ordering::Relaxed);
            }
        }

        fn has_cvec_v2_bundle(&self) -> bool {
            self.cvec_v2_active.load(Ordering::Acquire)
        }

        fn set_cvec_v2_axis_weights(&self, weights: &HashMap<String, f32>) -> Result<(), String> {
            *self.last_axes.lock() = weights.clone();
            self.cvec_v2_updates.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn last_gdn_surprise_drift(&self) -> f32 {
            f32::from_bits(self.gdn_drift_bits.load(Ordering::Acquire))
        }

        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_piece: &mut dyn FnMut(&str),
        ) -> Result<(), String> {
            Ok(())
        }

        fn adapter_call(
            &self,
            _req: &wife_mind::brain::AuxRequest,
            _cancel: &AtomicBool,
        ) -> Result<String, String> {
            Ok(String::new())
        }

        fn base_call(
            &self,
            _req: &wife_mind::brain::AuxRequest,
            _cancel: &AtomicBool,
        ) -> Result<String, String> {
            Ok(String::new())
        }
    }

    #[test]
    fn vocal_burst_cough_during_speaking_triggers_replan_instead_of_drop() {
        let cb = CerebellumRuntime::new_default(1);
        let dir = cb.evaluate_vocal_burst(VocalBurstEvalInput {
            channel: ChannelId::AmbientCough,
            intensity: 1.0,
            phase: MindPhase::Speaking,
            tts_speaking: true,
            should_wake_conscious: true,
            now: 100.0,
        });
        assert_eq!(dir.action, ExpressionAction::Replan);
        assert!(dir.should_interrupt_audio);
        assert!(dir.should_replan);
        assert!(!dir.privacy_guarded);
    }

    #[test]
    fn third_person_during_thinking_triggers_immediate_privacy_stop_and_silent_replan() {
        let cb = CerebellumRuntime::new_default(1);
        let dir = cb.evaluate_third_person(MindPhase::Thinking, false, 100.0);
        assert_eq!(dir.action, ExpressionAction::Stop);
        assert!(dir.privacy_guarded);
        assert!(dir.should_interrupt_audio);
        assert!(dir.should_replan);
    }

    #[test]
    fn deterministic_fake_clock_stepping_is_reproducible() {
        let w1 = SpatiotemporalWorld::new();
        let w2 = SpatiotemporalWorld::new();
        w1.publish_continuous_scalar(ChannelId::MicVad, 0.85, 1000.0);
        w2.publish_continuous_scalar(ChannelId::MicVad, 0.85, 1000.0);

        let c1 = CerebellumRuntime::new_default(1);
        let c2 = CerebellumRuntime::new_default(1);
        let s1 = c1.advance_clock_steps(&w1, 2.0, 20, 1000.0);
        let s2 = c2.advance_clock_steps(&w2, 2.0, 20, 1000.0);

        assert_eq!(s1.tick_count, 40);
        assert_eq!(s1.tick_count, s2.tick_count);
        assert_eq!(s1.action, s2.action);
        assert!((s1.hazard.survival_prob - s2.hazard.survival_prob).abs() < 1e-6);
        assert!((s1.surprise_scalar - s2.surprise_scalar).abs() < 1e-6);
    }

    #[test]
    fn single_owner_20hz_ticker_preserves_state_across_start_stop_and_overdue_hysteresis() {
        let world = Arc::new(SpatiotemporalWorld::new());
        let brain = Arc::new(MockArch8Brain::new(true, 0.64));
        let phase = Arc::new(AtomicMindPhase::new(MindPhase::Idle));
        let tts = Arc::new(AtomicBool::new(false));
        let overdue_hits = Arc::new(AtomicUsize::new(0));
        let overdue_hits_cb = Arc::clone(&overdue_hits);

        let mut weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261231).unwrap();
        weights.haz.b2.fill(20.0);

        let cb = CerebellumRuntime::from_weights(weights, 1);

        let mut cfg = ContinuousTickerConfig::default();
        cfg.tick_interval = Duration::from_millis(15);
        cfg.overdue_trigger_threshold = 0.70;
        cfg.overdue_reset_threshold = 0.25;
        cfg.overdue_cooldown = Duration::from_millis(20);

        let emotion_delta_hits = Arc::new(AtomicUsize::new(0));
        let emotion_delta_hits_cb = Arc::clone(&emotion_delta_hits);
        let cvec_v2_axes_hits = Arc::new(AtomicUsize::new(0));
        let cvec_v2_axes_hits_cb = Arc::clone(&cvec_v2_axes_hits);
        assert!(cb
            .start_with_deps(
                ContinuousTickerDeps {
                    world: Arc::clone(&world),
                    brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
                    phase,
                    tts_speaking: tts,
                    callbacks: ContinuousTickerCallbacks {
                        on_overdue_silence: Some(Arc::new(move |_ev| {
                            overdue_hits_cb.fetch_add(1, Ordering::AcqRel);
                        })),
                        on_expression_directive: None,
                        on_emotion_delta: Some(Arc::new(move |vec| {
                            assert_eq!(vec.len(), NUM_EMOTION_DIMS);
                            emotion_delta_hits_cb.fetch_add(1, Ordering::AcqRel);
                        })),
                        on_cvec_v2_axes: Some(Arc::new(move |axes| {
                            assert!(axes.contains_key(JA_LOCK_AXIS));
                            assert!(axes.contains_key(ANTI_ASSISTANT_AXIS));
                            cvec_v2_axes_hits_cb.fetch_add(1, Ordering::AcqRel);
                        })),
                    },
                },
                cfg,
            )
            .unwrap());

        cb.notify_user_event(&world, 100.0);
        thread::sleep(Duration::from_millis(160));
        let tel = cb.telemetry().expect("telemetry while running");
        assert!(tel.tick_count >= 5, "expected >=5 ticks, got {}", tel.tick_count);
        assert!(tel.hazard_survival < 0.30);
        assert!((tel.gdn_surprise_drift - 0.64).abs() < 1e-6);
        assert_eq!(
            brain.emotion_writes.load(Ordering::Relaxed),
            0,
            "CerebellumRuntime must NEVER write BrainClient::set_live_emotion directly"
        );
        assert_eq!(
            brain.cvec_v2_updates.load(Ordering::Relaxed),
            0,
            "CerebellumRuntime must NEVER write BrainClient::set_cvec_v2_axis_weights directly"
        );
        assert!(emotion_delta_hits.load(Ordering::Acquire) >= 5);
        assert!(cvec_v2_axes_hits.load(Ordering::Acquire) >= 5);
        assert_eq!(overdue_hits.load(Ordering::Acquire), 1);

        // Stop moves the single engine BACK inline with its exact accumulated tick_count!
        cb.stop();
        assert!(!cb.is_running());
        let inline_snap = cb.last_snapshot();
        assert!(inline_snap.tick_count >= tel.tick_count);
    }

    #[test]
    fn async_w4tl_recorder_enforces_byte_cap_rotation_and_lossless_decode() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("wife_cerebellum_w4tl_test_{stamp}"));
        let _ = std::fs::remove_dir_all(&dir);

        let max_bytes = W4TL_HEADER_BYTES + 2 * W4TL_FRAME_BYTES + W4TL_FOOTER_BYTES + 32;
        let rec_cfg = TimelineRecorderConfig {
            dir: dir.clone(),
            file_prefix: "test_run".to_string(),
            max_file_bytes: max_bytes,
            max_total_bytes: (max_bytes * 3) as u64,
            max_rolling_files: 3,
            channel_capacity: 128,
        };

        let world = Arc::new(SpatiotemporalWorld::new());
        world.publish_continuous_scalar(ChannelId::MicRms, 0.42, 1.0);
        let brain = Arc::new(MockArch8Brain::new(false, 0.12));
        let weights =
            ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261232).unwrap();
        let cb = CerebellumRuntime::from_weights(weights, 1);

        let mut cfg = ContinuousTickerConfig::default();
        cfg.tick_interval = Duration::from_millis(10);
        cfg.recorder = Some(rec_cfg);

        cb.start_with_deps(
            ContinuousTickerDeps {
                world,
                brain,
                phase: Arc::new(AtomicMindPhase::new(MindPhase::Idle)),
                tts_speaking: Arc::new(AtomicBool::new(false)),
                callbacks: ContinuousTickerCallbacks::default(),
            },
            cfg,
        )
        .unwrap();

        thread::sleep(Duration::from_millis(160));
        assert!(cb.flush(Duration::from_secs(2)));
        let tel = cb.telemetry().unwrap();
        cb.stop();
        assert!(tel.tick_count >= 8);
        assert_eq!(tel.recorder_dropped_frames, 0);

        let segments = list_timeline_segments(&dir, "test_run");
        assert!(!segments.is_empty() && segments.len() <= 3);
        let manifest_hash = ChannelManifest::locked_v1().fnv64;
        for seg in &segments {
            let raw = std::fs::read(&seg.path).unwrap();
            assert!(raw.len() <= max_bytes);
            let frames = decode_timeline_bytes(&raw, Some(manifest_hash)).unwrap();
            assert!(!frames.is_empty() && frames.len() <= 2);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
