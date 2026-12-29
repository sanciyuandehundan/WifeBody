//! Layer 2b (`outputs/voice/tts_manager`): Pure in-process `Zonos3-Mini` engine configuration
//! and lifecycle manager wiring `ZonosPresetPlanner` + `BinauralVoiceSpatializer`.

use anyhow::Result;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wife_infer::zonos3_tts::{
    discover_zonos3_model_dir, discover_zonos3_studio_bundle, Zonos3Config, Zonos3ExecutionMode,
    Zonos3Runtime,
};

use crate::engines::tts_zonos::TTSClient;
use crate::outputs::voice::spatial_presence::BinauralVoiceSpatializer;
use crate::outputs::voice::vocal_presets::ZonosPresetPlanner;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsManagerConfig {
    pub project_root: PathBuf,
    pub model_search_dirs: Vec<PathBuf>,
    pub voice_assets_dir: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
    /// Optional explicit CPU worker count override; `None` lets `ECoreThreadPool` / `available_parallelism()` decide.
    pub cpu_threads: Option<usize>,
    pub preload_all: bool,
    /// Execution mode policy: `"auto"`, `"cpu"`, or `"cuda"`.
    pub device: String,
    /// When `true`, forces strictly 0-VRAM pure CPU AVX2/FMA execution.
    pub game_coexist_mode: bool,
}

impl TtsManagerConfig {
    pub fn new(project_root: PathBuf) -> Self {
        let model_dir = std::env::var("ZONOS3_MODEL_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| PathBuf::from(s.trim()));
        let device = std::env::var("TTS_DEVICE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "auto".to_string());
        Self {
            project_root,
            model_search_dirs: Vec::new(),
            voice_assets_dir: None,
            model_dir,
            cpu_threads: None,
            preload_all: true,
            device,
            game_coexist_mode: false,
        }
    }

    pub fn resolved_model_dir(&self) -> PathBuf {
        self.resolve_under(
            &wife_core::home::AppHome::from_root(&self.project_root)
                .with_extra_model_dirs(self.model_search_dirs.clone()),
        )
    }

    fn resolve_under(&self, home: &wife_core::home::AppHome) -> PathBuf {
        if let Some(custom) = &self.model_dir {
            return custom.clone();
        }
        let catalog_rel = crate::engines::model_downloader::slot_rel_dir("tts_engine")
            .unwrap_or_else(|| PathBuf::from(wife_infer::zonos3_tts::zonos3_catalog_rel_dir()));
        let leaf = catalog_rel
            .file_name()
            .map(PathBuf::from)
            .filter(|l| l != &catalog_rel);
        // Test complete directories in priority order. An empty download directory
        // must not shadow an already installed read-only overlay.
        std::iter::once(home.models_dir())
            .chain(home.extra_model_dirs().iter().cloned())
            .flat_map(|root| {
                let rel_path = root.join(&catalog_rel);
                let leaf_path = leaf.as_ref().map(|l| root.join(l));
                std::iter::once(rel_path).chain(leaf_path)
            })
            .find_map(|dir| discover_zonos3_model_dir(Some(&dir)))
            .unwrap_or_else(|| home.models_dir().join(&catalog_rel))
    }

    fn runtime_config(&self, home: &wife_core::home::AppHome) -> Zonos3Config {
        let model = self.resolve_under(home);
        let steering = home.cache_dir().join("steering");
        let whisper = steering.join("whisper_ja.json");
        let cached_bundle = steering.join("studio_bundle.json");
        let bundle = discover_zonos3_studio_bundle(&model)
            .or_else(|| cached_bundle.is_file().then_some(cached_bundle))
            .or_else(|| home.find_model_path("tts/steering/studio_bundle.json"));
        Zonos3Config {
            model_dir: Some(model),
            whisper_ja_path: whisper.is_file().then_some(whisper),
            embedded_whisper_ja: Some(wife_core::embedded_assets::WHISPER_JA_STEERING_JSON),
            studio_bundle_path: bundle,
            execution_mode: self.execution_mode(),
            game_mode: self.game_coexist_mode,
            cpu_threads: self.cpu_threads.filter(|&n| n > 0),
            ..Default::default()
        }
    }

    pub fn execution_mode(&self) -> Zonos3ExecutionMode {
        if self.game_coexist_mode || self.device.eq_ignore_ascii_case("cpu") {
            Zonos3ExecutionMode::CpuAvx2
        } else if self.device.eq_ignore_ascii_case("cuda") {
            Zonos3ExecutionMode::CudaIfBudget
        } else {
            Zonos3ExecutionMode::Auto
        }
    }
}

/// Pure in-process `Zonos3-Mini` lifecycle manager (zero Python subprocess, zero HTTP).
pub struct TtsManager {
    pub config: TtsManagerConfig,
    pub runtime: Arc<Zonos3Runtime>,
    pub client: TTSClient,
    game_coexist_mode: AtomicBool,
    voice_assets_dir: Mutex<Option<PathBuf>>,
    started: Arc<AtomicBool>,
}

impl TtsManager {
    pub fn new(config: TtsManagerConfig) -> Self {
        let initial_coexist = config.game_coexist_mode;
        let initial_voice_dir = config.voice_assets_dir.clone();
        let discovery = Instant::now();
        let home = wife_core::home::AppHome::from_root(&config.project_root)
            .with_extra_model_dirs(config.model_search_dirs.clone());
        let rt_cfg = config.runtime_config(&home);
        tracing::debug!(
            discovery_ms = discovery.elapsed().as_secs_f64() * 1000.0,
            studio_bundle = rt_cfg.studio_bundle_path.is_some(),
            "Zonos3 model and steering discovery"
        );
        let runtime = Arc::new(Zonos3Runtime::new(rt_cfg));
        let client = TTSClient::in_process(Arc::clone(&runtime)).with_voice_hooks(
            Arc::new(ZonosPresetPlanner),
            Arc::new(BinauralVoiceSpatializer),
        );
        Self {
            config,
            runtime,
            client,
            game_coexist_mode: AtomicBool::new(initial_coexist),
            voice_assets_dir: Mutex::new(initial_voice_dir),
            started: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn engine(&self) -> &'static str {
        "zonos3-mini-rust-native"
    }

    pub fn voice_assets_dir(&self) -> Option<PathBuf> {
        self.voice_assets_dir.lock().clone()
    }

    pub fn set_voice_assets_dir(&self, dir: Option<PathBuf>) {
        self.client.invalidate_voice();
        *self.voice_assets_dir.lock() = dir;
    }

    pub fn is_game_coexist_mode(&self) -> bool {
        self.game_coexist_mode.load(Ordering::Acquire)
    }

    /// Instant lock-free elastic switch between daily mode and 0-VRAM pure CPU game mode
    /// (zero process restart, zero dropped state).
    pub fn set_game_coexist_mode(&self, enabled: bool, _stop: &AtomicBool) -> Result<()> {
        self.game_coexist_mode.store(enabled, Ordering::Release);
        self.runtime.set_game_mode(enabled);
        Ok(())
    }

    pub fn is_available(&self) -> bool {
        self.runtime.is_available() || self.runtime.is_loaded()
    }

    pub fn is_running(&self) -> bool {
        self.started.load(Ordering::Acquire) || self.runtime.is_loaded()
    }

    pub fn start(&self) -> Result<bool> {
        if !self.is_available() {
            return Ok(false);
        }
        if !self.started.swap(true, Ordering::AcqRel)
            && self.config.preload_all
            && !self.runtime.is_loaded()
        {
            let runtime = Arc::clone(&self.runtime);
            let started = Arc::clone(&self.started);
            if let Err(err) = std::thread::Builder::new().name("tts-load".into()).spawn(move || {
                if let Err(err) = runtime.ensure_loaded() {
                    started.store(false, Ordering::Release);
                    tracing::warn!("Zonos3 preload failed: {err:#}");
                }
            }) {
                self.started.store(false, Ordering::Release);
                return Err(err.into());
            }
        }
        Ok(true)
    }

    /// Eagerly load safetensors mmap + tokenizer + steering bank on demand.
    pub fn ensure_loaded(&self) -> Result<()> {
        self.runtime.ensure_loaded()?;
        self.started.store(true, Ordering::Release);
        Ok(())
    }

    /// Extract a 192-d speaker embedding directly in-process via MECT-B2.
    pub fn embed_speaker(&self, wav_mono: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
        self.runtime.embed_speaker(wav_mono, sample_rate)
    }

    pub async fn health(&self) -> Result<Value> {
        self.client.health().await
    }

    pub async fn wait_until_ready(&self, timeout: Duration) -> bool {
        if self.runtime.is_loaded() {
            return true;
        }
        if !self.is_available() {
            return false;
        }
        let runtime = Arc::clone(&self.runtime);
        let load = tokio::task::spawn_blocking(move || runtime.ensure_loaded());
        matches!(tokio::time::timeout(timeout, load).await, Ok(Ok(Ok(()))))
    }

    /// Synchronous wait helper with injectable health probe (for isolated tests).
    pub fn wait_until_ready_with(
        timeout: Duration,
        poll_interval: Duration,
        mut is_alive: impl FnMut() -> bool,
        mut probe_ready: impl FnMut() -> bool,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if !is_alive() {
                return false;
            }
            if probe_ready() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            if !poll_interval.is_zero() {
                std::thread::sleep(poll_interval);
            }
        }
    }

    pub fn stop(&self) -> bool {
        self.started.store(false, Ordering::Release);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_portable_discovery_requires_a_complete_root_and_respects_overrides() {
        let root = std::env::temp_dir().join(format!("tts-portable-{}", std::process::id()));
        let overlay = root.join("overlay");
        let home = wife_core::home::AppHome::from_root(&root)
            .with_extra_model_dirs(vec![overlay.clone()]);
        let local = home.models_tts_dir().join("zonos3-mini-hf");
        let alternate = overlay.join("zonos3-mini-hf");
        assert_ne!(std::env::current_dir().unwrap(), root);
        let mut cfg = TtsManagerConfig::new(root.clone());
        cfg.model_dir = None;
        cfg.preload_all = false;
        for dir in [&local, &alternate] {
            std::fs::create_dir_all(dir).unwrap();
            for file in ["config.json", "model.safetensors"] {
                std::fs::write(dir.join(file), [1]).unwrap();
            }
        }
        std::fs::write(local.join("tokenizer.json"), []).unwrap();
        std::fs::write(alternate.join("tokenizer.json"), [1]).unwrap();
        assert_eq!(cfg.resolve_under(&home), alternate);
        std::fs::write(local.join("tokenizer.json"), [1]).unwrap();
        std::fs::write(local.join("studio_bundle.json"), b"{}").unwrap();
        let runtime = cfg.runtime_config(&home);
        assert_eq!(runtime.model_dir.as_ref(), Some(&local));
        if std::env::var_os("ZONOS3_STUDIO_BUNDLE").is_none() {
            assert_eq!(
                runtime.studio_bundle_path,
                Some(local.join("studio_bundle.json"))
            );
        }
        let manager = TtsManager::new(cfg.clone());
        assert!(manager.start().unwrap());
        assert_eq!(manager.runtime.model_dir().unwrap(), local);
        assert!(!manager.runtime.is_loaded());
        assert!(!home.cache_dir().exists());
        cfg.model_dir = Some(alternate.clone());
        assert_eq!(cfg.resolved_model_dir(), alternate);
        cfg.model_dir = Some(root.join("absent"));
        assert!(!TtsManager::new(cfg).is_available());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn test_in_process_tts_manager_and_game_mode_toggle() {
        let root = std::env::temp_dir().join("wife_tts_manager_test");
        let mut cfg = TtsManagerConfig::new(root.clone());
        assert_eq!(cfg.execution_mode(), Zonos3ExecutionMode::Auto);
        assert_eq!(cfg.cpu_threads, None);
        let expected_rel = crate::engines::model_downloader::slot_rel_dir("tts_engine").unwrap();
        assert!(cfg.resolved_model_dir().ends_with(&expected_rel));
        let voice_dir = root.join(r"data\characters\Wife\voice");
        cfg.voice_assets_dir = Some(voice_dir.clone());

        let mgr = TtsManager::new(cfg);
        assert_eq!(mgr.engine(), "zonos3-mini-rust-native");
        assert_eq!(mgr.voice_assets_dir(), Some(voice_dir));
        assert!(!mgr.is_game_coexist_mode());

        let stop = AtomicBool::new(false);
        mgr.set_game_coexist_mode(true, &stop).unwrap();
        assert!(mgr.is_game_coexist_mode());
        assert!(mgr.runtime.is_game_mode());
        assert_eq!(mgr.runtime.stats().vram_bytes_used, 0);

        mgr.set_game_coexist_mode(false, &stop).unwrap();
        assert!(!mgr.is_game_coexist_mode());
        assert!(!mgr.runtime.is_game_mode());

        // Readiness probe succeeds on 3rd tick
        let mut ticks = 0;
        let ok = TtsManager::wait_until_ready_with(
            Duration::from_millis(50),
            Duration::ZERO,
            || true,
            || {
                ticks += 1;
                ticks >= 3
            },
        );
        assert!(ok);
        assert_eq!(ticks, 3);

        // Process died -> returns false immediately
        let dead = TtsManager::wait_until_ready_with(
            Duration::from_millis(50),
            Duration::ZERO,
            || false,
            || true,
        );
        assert!(!dead);
    }
}
