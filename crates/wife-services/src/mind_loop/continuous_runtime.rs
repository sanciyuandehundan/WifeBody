//! Layer 3 (`mind_loop/continuous_runtime`): Portable runtime configuration, `.w4cm` weight
//! discovery, Gate #1 directory bootstrap, and lifecycle slot for the 20Hz CPU
//! `ContinuousMindTicker` + automatic daily `.w4tl` recorder.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use parking_lot::Mutex;
use serde_json::Value;
use wife_continuous::{ChannelId, ContinuousMindWeights};
use wife_core::bus::{Bus, SubscriptionId, Topic};
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_mind::brain::BrainClient;

use crate::mind_loop::continuous_bridge::AtomicMindPhase;
use crate::mind_loop::continuous_ticker::{
    ContinuousMindTicker, ContinuousTelemetrySnapshot, ContinuousTickerCallbacks,
    ContinuousTickerConfig, ContinuousTickerDeps, ContinuousTickerMode, TimelineRecorderConfig,
    DEFAULT_W4TL_CHANNEL_CAPACITY, DEFAULT_W4TL_FILE_PREFIX, DEFAULT_W4TL_MAX_FILE_BYTES,
    DEFAULT_W4TL_MAX_ROLLING_FILES,
};
use crate::senses::spatiotemporal::SpatiotemporalWorld;

pub const DEFAULT_W4CM_FILENAME: &str = "continuous_mind.w4cm";
pub const CONFIG_KEY_CONTINUOUS_MIND_ENABLED: &str = "continuous_mind_enabled";
pub const CONFIG_KEY_TIMELINE_RECORDING_ENABLED: &str = "continuous_timeline_recording_enabled";
pub const CONFIG_KEY_TIMELINE_MAX_MIB: &str = "continuous_timeline_max_mib";
pub const CONFIG_KEY_W4CM_PATH: &str = "continuous_w4cm_path";
pub const DEFAULT_W4TL_MAX_MIB: u64 = 256;
pub const MIN_W4TL_MAX_MIB: u64 = 16;
pub const MAX_W4TL_MAX_MIB: u64 = 4096;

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
    /// Build portable runtime settings from `AppHome` and `WifeConfig` with safe defaults:
    /// enabled by default, daily `.w4tl` recording enabled by default, 256 MiB bounded disk cap.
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

/// Spawn the 20Hz CPU ticker using portable `ContinuousRuntimeConfig`: loads `.w4cm` weights if
/// present and valid (`TrainedNeural`), or cleanly falls back to lightweight deterministic
/// baseline (`ScalarCaptureOnly`) without failing startup so `.w4tl` recording starts immediately.
pub fn spawn_ticker_for_runtime(
    runtime_cfg: &ContinuousRuntimeConfig,
    deps: ContinuousTickerDeps,
    initial_epoch: u64,
) -> Result<ContinuousMindTicker> {
    let (weights, mode) = match runtime_cfg.w4cm_path.as_deref() {
        Some(path) => match ContinuousMindWeights::load_w4cm(path) {
            Ok(w) => {
                tracing::info!(
                    path = %path.display(),
                    "arch8 continuous ticker loaded trained .w4cm weights"
                );
                (w, ContinuousTickerMode::TrainedNeural)
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    %err,
                    "failed to load .w4cm weights; running arch8 ticker in scalar-only .w4tl capture mode"
                );
                (
                    ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261229)?,
                    ContinuousTickerMode::ScalarCaptureOnly,
                )
            }
        },
        None => {
            tracing::info!(
                recording = runtime_cfg.recording_enabled,
                dir = %runtime_cfg.timelines_dir.display(),
                "no .w4cm weights present; starting arch8 20Hz ticker in scalar-only .w4tl capture mode"
            );
            (
                ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261229)?,
                ContinuousTickerMode::ScalarCaptureOnly,
            )
        }
    };

    let mut cfg = ContinuousTickerConfig::default();
    cfg.initial_epoch = initial_epoch.max(1);
    cfg.mode = mode;

    if let Some(rec_cfg) = runtime_cfg.to_recorder_config() {
        let mut cfg_with_rec = cfg.clone();
        cfg_with_rec.recorder = Some(rec_cfg);
        match ContinuousMindTicker::spawn(weights.clone(), deps.clone(), cfg_with_rec) {
            Ok(ticker) => return Ok(ticker),
            Err(err) => {
                tracing::warn!(
                    dir = %runtime_cfg.timelines_dir.display(),
                    %err,
                    "failed to start .w4tl timeline recorder; degrading cleanly to recorder-off mode"
                );
            }
        }
    }
    cfg.recorder = None;
    ContinuousMindTicker::spawn(weights, deps, cfg)
}

fn ensure_models_dir_best_effort(home: &AppHome) {
    let dir = continuous_models_dir(home);
    if let Err(err) = std::fs::create_dir_all(&dir) {
        tracing::warn!(
            dir = %dir.display(),
            %err,
            "failed to create continuous models directory; continuing"
        );
    }
}

/// Runtime wiring bundle passed from `ContinuousMind` into `ContinuousTickerSlot`.
pub struct TickerLiveHandles {
    pub world: Arc<SpatiotemporalWorld>,
    pub brain: Arc<dyn BrainClient>,
    pub phase: Arc<AtomicMindPhase>,
    pub bus: Bus,
    pub initial_speaking: bool,
    pub initial_epoch: u64,
}

struct RunningContinuousTicker {
    ticker: ContinuousMindTicker,
    config: ContinuousRuntimeConfig,
    bus: Bus,
    ai_speaking_sub: SubscriptionId,
}

impl RunningContinuousTicker {
    fn shutdown(mut self) {
        self.bus.unsubscribe(self.ai_speaking_sub);
        self.ticker.stop();
    }
}

/// Self-contained lifecycle owner for a live `ContinuousMindTicker` attached to `ContinuousMind`.
/// Acyclic lock order: `lifecycle_lock` -> brief `inner` take/install; ticker thread never acquires either.
#[derive(Default)]
pub struct ContinuousTickerSlot {
    lifecycle_lock: Mutex<()>,
    closed: AtomicBool,
    inner: Mutex<Option<RunningContinuousTicker>>,
}

impl ContinuousTickerSlot {
    pub fn new() -> Self {
        Self::default()
    }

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
            if let Some(prev) = self.inner.lock().take() {
                prev.shutdown();
            }
            return Ok(false);
        }
        ensure_models_dir_best_effort(home);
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
            let guard = self.inner.lock();
            match (&*guard, next_cfg.enabled) {
                (Some(running), true) => running.config == next_cfg,
                (None, false) => true,
                _ => false,
            }
        };
        if unchanged {
            return Ok(next_cfg.enabled);
        }
        if !next_cfg.enabled {
            if let Some(prev) = self.inner.lock().take() {
                prev.shutdown();
            }
            return Ok(false);
        }
        ensure_models_dir_best_effort(home);
        self.apply_config_locked(next_cfg, handles)
    }

    fn apply_config_locked(
        &self,
        runtime_cfg: ContinuousRuntimeConfig,
        handles: TickerLiveHandles,
    ) -> Result<bool> {
        if let Some(prev) = self.inner.lock().take() {
            prev.shutdown();
        }
        if self.closed.load(Ordering::Acquire) || !runtime_cfg.enabled {
            return Ok(false);
        }

        let tts_speaking = Arc::new(AtomicBool::new(handles.initial_speaking));
        let tts_speaking_sub = Arc::clone(&tts_speaking);
        let ai_speaking_sub = handles.bus.subscribe(
            Topic::AiSpeaking,
            Arc::new(move |val| {
                if let Some(sp) = val.get("speaking").and_then(Value::as_bool) {
                    tts_speaking_sub.store(sp, Ordering::Release);
                }
            }),
        );

        let deps = ContinuousTickerDeps {
            world: handles.world,
            brain: handles.brain,
            phase: handles.phase,
            tts_speaking,
            callbacks: ContinuousTickerCallbacks::default(),
        };
        match spawn_ticker_for_runtime(&runtime_cfg, deps, handles.initial_epoch) {
            Ok(ticker) => {
                *self.inner.lock() = Some(RunningContinuousTicker {
                    ticker,
                    config: runtime_cfg,
                    bus: handles.bus,
                    ai_speaking_sub,
                });
                Ok(true)
            }
            Err(err) => {
                handles.bus.unsubscribe(ai_speaking_sub);
                Err(err)
            }
        }
    }

    /// Stop the current ticker (remains restartable until `close()` is called).
    pub fn stop(&self) {
        let _life = self.lifecycle_lock.lock();
        if let Some(running) = self.inner.lock().take() {
            running.shutdown();
        }
    }

    /// Permanently close this slot and stop any active ticker so concurrent `reconfigure_for_home`
    /// or `start_*` calls after runtime teardown can never resurrect threads or bus subscriptions.
    pub fn close(&self) {
        let _life = self.lifecycle_lock.lock();
        self.closed.store(true, Ordering::Release);
        if let Some(running) = self.inner.lock().take() {
            running.shutdown();
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Flush buffered `.w4tl` frames without holding `inner` or `lifecycle_lock` across disk I/O.
    pub fn flush(&self, timeout: Duration) -> bool {
        let handle = self.inner.lock().as_ref().map(|r| r.ticker.flush_handle());
        handle.is_some_and(|h| h.flush_blocking(timeout))
    }

    pub fn is_running(&self) -> bool {
        self.inner
            .lock()
            .as_ref()
            .is_some_and(|r| r.ticker.is_running())
    }

    pub fn has_recorder(&self) -> bool {
        self.inner
            .lock()
            .as_ref()
            .is_some_and(|r| r.ticker.has_recorder())
    }

    pub fn mode(&self) -> Option<ContinuousTickerMode> {
        self.inner.lock().as_ref().map(|r| r.ticker.mode())
    }

    pub fn telemetry(&self) -> Option<ContinuousTelemetrySnapshot> {
        self.inner.lock().as_ref().map(|r| r.ticker.telemetry())
    }

    pub fn reset_for_epoch(&self, next_epoch: u64) {
        if let Some(ref running) = *self.inner.lock() {
            let _ = running.ticker.reset_for_epoch(next_epoch);
        }
    }

    pub fn notify_user_event(&self, world: &SpatiotemporalWorld, at: f64) {
        world.publish_continuous_scalar(ChannelId::UserPresence, 1.0, at);
        if let Some(ref running) = *self.inner.lock() {
            let _ = running.ticker.try_notify_user_event();
        }
    }
}

impl Drop for ContinuousTickerSlot {
    fn drop(&mut self) {
        self.close();
    }
}
