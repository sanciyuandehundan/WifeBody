//! Integration tests for Arch-8 live 20Hz CPU `ContinuousMindTicker` and automatic
//! pure-scalar daily `.w4tl` timeline recording lifecycle.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::json;
use wife_continuous::kinematic::{
    decode_timeline_bytes, encode_timeline_bytes, TimelineFrame, W4TL_FOOTER_BYTES,
    W4TL_FRAME_BYTES, W4TL_HEADER_BYTES,
};
use wife_continuous::{ChannelId, ChannelManifest, ContinuousMindWeights, INPUT_FEATURE_DIM};
use wife_core::character::CHARACTER_SCHEMA_VERSION;
use wife_core::config::{write_text_atomic, WifeConfig};
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent};
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
use wife_services::senses::cerebellum::{
    bootstrap_continuous_dirs, continuous_models_dir, continuous_timelines_dir, discover_w4cm_path,
    list_timeline_segments, prune_timeline_segments, ContinuousRuntimeConfig, ContinuousTickerMode,
    CONFIG_KEY_CONTINUOUS_MIND_ENABLED, CONFIG_KEY_TIMELINE_MAX_MIB,
    CONFIG_KEY_TIMELINE_RECORDING_ENABLED, CONFIG_KEY_W4CM_PATH, DEFAULT_W4CM_FILENAME,
    DEFAULT_W4TL_FILE_PREFIX, DEFAULT_W4TL_MAX_MIB, DEFAULT_W4TL_MAX_ROLLING_FILES,
};
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};

struct TempPortableHome {
    root: PathBuf,
}

impl TempPortableHome {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "wife_arch8_rt_{tag}_{}_{}",
            std::process::id(),
            stamp
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    fn app_home(&self) -> AppHome {
        AppHome::resolve(Some(&self.root)).unwrap()
    }
}

impl Drop for TempPortableHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

struct SpyBrain {
    emotion_writes: AtomicUsize,
    cvec_writes: AtomicUsize,
    cvec_active: AtomicBool,
}

impl SpyBrain {
    fn new(cvec_active: bool) -> Self {
        Self {
            emotion_writes: AtomicUsize::new(0),
            cvec_writes: AtomicUsize::new(0),
            cvec_active: AtomicBool::new(cvec_active),
        }
    }
}

impl BrainClient for SpyBrain {
    fn set_live_emotion(&self, _dim: usize, _value: f32) {
        self.emotion_writes.fetch_add(1, Ordering::Relaxed);
    }

    fn has_cvec_v2_bundle(&self) -> bool {
        self.cvec_active.load(Ordering::Acquire)
    }

    fn set_cvec_v2_axis_weights(&self, _weights: &HashMap<String, f32>) -> Result<(), String> {
        self.cvec_writes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn last_gdn_surprise_drift(&self) -> f32 {
        0.31
    }

    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<(), String> {
        on_piece(r#"{"inner_thought":"ok","voice":"hello"}"#);
        Ok(())
    }

    fn adapter_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> Result<String, String> {
        Ok(r#"{"inner_thought":"ok","voice":"hello"}"#.to_string())
    }

    fn base_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> Result<String, String> {
        Ok("ok".to_string())
    }
}

fn seed_test_character(home: &AppHome, id: &str, name: &str) -> PathBuf {
    let dir = home.characters_dir().join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let profile = json!({
        "schema_version": CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "runtime_persona": {
            "character_name": name,
            "husband_address": "you"
        }
    });
    let path = dir.join("character_profile.json");
    std::fs::write(&path, serde_json::to_string_pretty(&profile).unwrap()).unwrap();
    let mut cfg = WifeConfig::load(home.root(), None).unwrap();
    cfg.values.insert(
        "active_character_profile".into(),
        json!(format!("data/characters/{id}/character_profile.json")),
    );
    cfg.save().unwrap();
    path
}

fn boot_test_runtime(
    home: &AppHome,
    brain: Arc<dyn BrainClient>,
    rt_handle: tokio::runtime::Handle,
) -> Arc<WifeRuntime> {
    home.bootstrap().unwrap();
    bootstrap_continuous_dirs(home).unwrap();
    let _ = seed_test_character(home, "Wife", "Wife");
    let bus = OutputBus::new();
    bus.start();
    WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: home.root().to_path_buf(),
            character_id: None,
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle,
            output_bus: Some(bus),
        },
        Some(brain),
    )
    .unwrap()
}

#[test]
fn portable_empty_app_home_bootstraps_continuous_dirs_cleanly() {
    let tmp = TempPortableHome::new("gate1_empty");
    let home = tmp.app_home();
    home.bootstrap().unwrap();
    bootstrap_continuous_dirs(&home).unwrap();
    // Idempotent second call must also succeed with zero error.
    bootstrap_continuous_dirs(&home).unwrap();

    assert!(continuous_timelines_dir(&home).is_dir());
    assert!(continuous_models_dir(&home).is_dir());

    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    let rt_cfg = ContinuousRuntimeConfig::from_home_and_config(&home, &wife_cfg);
    assert!(rt_cfg.enabled);
    assert!(rt_cfg.recording_enabled);
    assert_eq!(rt_cfg.timelines_dir, continuous_timelines_dir(&home));
    assert_eq!(rt_cfg.max_total_bytes, DEFAULT_W4TL_MAX_MIB * 1024 * 1024);
    assert!(rt_cfg.w4cm_path.is_none());
    assert!(discover_w4cm_path(&home, &wife_cfg).is_none());
}

#[test]
fn startup_without_w4cm_records_valid_daily_w4tl_and_flushes_on_runtime_stop() {
    let tmp = TempPortableHome::new("no_w4cm");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(true));
    let runtime = boot_test_runtime(&home, Arc::clone(&brain) as Arc<dyn BrainClient>, tokio_rt.handle().clone());

    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    let emotion_writes_before_ticker = brain.emotion_writes.load(Ordering::Relaxed);
    let started = runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap();
    assert!(started);
    assert!(runtime.coordinator().is_continuous_ticker_running());
    assert_eq!(
        runtime.coordinator().continuous_ticker_mode(),
        Some(ContinuousTickerMode::ScalarCaptureOnly)
    );

    // Publish real physical scalar samples and an AiSpeaking state transition.
    runtime
        .world()
        .spatiotemporal()
        .publish_continuous_scalar(ChannelId::DesktopHidRate, 0.85, 100.0);
    runtime
        .world()
        .spatiotemporal()
        .publish_continuous_scalar(ChannelId::CameraLuma, 0.55, 100.1);
    runtime
        .output_bus()
        .post(OutputEvent::AiSpeaking {
            speaking: true,
            turn_id: None,
        });
    thread::sleep(Duration::from_millis(120));
    runtime
        .output_bus()
        .post(OutputEvent::AiSpeaking {
            speaking: false,
            turn_id: None,
        });
    thread::sleep(Duration::from_millis(160));

    let tel = runtime
        .coordinator()
        .continuous_ticker_telemetry()
        .expect("telemetry snapshot");
    assert!(tel.tick_count >= 3, "expected >=3 ticks, got {}", tel.tick_count);
    assert_eq!(tel.recorder_dropped_frames, 0);
    assert!((tel.gdn_surprise_drift - 0.31).abs() < 1e-6);

    // Graceful runtime stop MUST stop ticker via SubconsciousPump::stop() and flush .w4tl.
    runtime.stop();
    runtime.output_bus().stop();
    assert!(!runtime.coordinator().is_continuous_ticker_running());

    // Without .w4cm, untrained baseline must NEVER pollute BrainClient live emotions or .w4cv v2.
    assert_eq!(
        brain.emotion_writes.load(Ordering::Relaxed),
        emotion_writes_before_ticker
    );
    assert_eq!(brain.cvec_writes.load(Ordering::Relaxed), 0);

    let segments = list_timeline_segments(&continuous_timelines_dir(&home), DEFAULT_W4TL_FILE_PREFIX);
    assert_eq!(segments.len(), 1, "expected 1 flushed daily .w4tl segment");
    assert!(segments[0].day_yyyymmdd >= 20200101);
    assert_eq!(segments[0].seq, 0);

    let raw = std::fs::read(&segments[0].path).unwrap();
    let frames = decode_timeline_bytes(&raw, Some(ChannelManifest::locked_v1().fnv64)).unwrap();
    assert!(frames.len() >= 3, "expected >=3 decoded frames, got {}", frames.len());
    let mut prev_mono = -1.0f64;
    for f in &frames {
        assert!(f.mono_secs.is_finite() && f.mono_secs >= prev_mono);
        assert!(f.wall_unix_secs.is_finite() && f.wall_unix_secs > 0.0);
        assert!(f.dt.is_finite() && f.dt >= 0.0);
        assert!(f.features.iter().all(|v| v.is_finite()));
        prev_mono = f.mono_secs;
    }
}

#[test]
fn retention_cap_prunes_oldest_w4tl_files_and_restart_resumes_sequence_cleanly() {
    let tmp = TempPortableHome::new("retention_cap");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let runtime = boot_test_runtime(&home, Arc::clone(&brain) as Arc<dyn BrainClient>, tokio_rt.handle().clone());

    // Configure 2 frames per segment (~728 B) and a tight total cap of 2 segments (~1520 B).
    let max_file_bytes = W4TL_HEADER_BYTES + 2 * W4TL_FRAME_BYTES + W4TL_FOOTER_BYTES + 16;
    let max_total_bytes = (max_file_bytes as u64) * 2;
    let timelines_dir = continuous_timelines_dir(&home);
    let rt_cfg = ContinuousRuntimeConfig {
        enabled: true,
        recording_enabled: true,
        timelines_dir: timelines_dir.clone(),
        max_total_bytes,
        max_file_bytes,
        max_rolling_files: DEFAULT_W4TL_MAX_ROLLING_FILES,
        w4cm_path: None,
    };

    assert!(runtime
        .coordinator()
        .start_continuous_ticker_with_config(rt_cfg.clone())
        .unwrap());
    thread::sleep(Duration::from_millis(450));
    runtime.coordinator().stop_continuous_ticker();

    let after_run1 = list_timeline_segments(&timelines_dir, DEFAULT_W4TL_FILE_PREFIX);
    assert!(
        !after_run1.is_empty() && after_run1.len() <= 2,
        "expected 1..=2 segments under byte cap, got {}",
        after_run1.len()
    );
    let total_run1: u64 = after_run1.iter().map(|s| s.size_bytes).sum();
    assert!(
        total_run1 <= max_total_bytes,
        "disk usage {} exceeded cap {}",
        total_run1,
        max_total_bytes
    );
    let highest_seq_run1 = after_run1.last().unwrap().seq;
    assert!(
        highest_seq_run1 >= 2,
        "expected rotation to advance seq >= 2 and prune oldest, got seq={highest_seq_run1}"
    );
    assert!(
        after_run1[0].seq > 0,
        "oldest segment seq=0 should have been pruned; remaining={after_run1:?}"
    );

    // Restarting on the same day must resume at seq > highest_seq_run1 without clobbering.
    assert!(runtime
        .coordinator()
        .start_continuous_ticker_with_config(rt_cfg)
        .unwrap());
    thread::sleep(Duration::from_millis(220));
    runtime.stop();
    runtime.output_bus().stop();

    let after_run2 = list_timeline_segments(&timelines_dir, DEFAULT_W4TL_FILE_PREFIX);
    assert!(!after_run2.is_empty() && after_run2.len() <= 2);
    assert!(after_run2.last().unwrap().seq > highest_seq_run1);
    let manifest_hash = ChannelManifest::locked_v1().fnv64;
    for seg in &after_run2 {
        let raw = std::fs::read(&seg.path).unwrap();
        let frames = decode_timeline_bytes(&raw, Some(manifest_hash)).unwrap();
        assert!(!frames.is_empty());
    }
}

#[test]
fn config_toggle_and_live_reconfigure_control_recording_cleanly() {
    let tmp = TempPortableHome::new("config_toggle");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let runtime = boot_test_runtime(&home, Arc::clone(&brain) as Arc<dyn BrainClient>, tokio_rt.handle().clone());

    // 1. Disabled entirely via wife_config.json.
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_CONTINUOUS_MIND_ENABLED: false,
            CONFIG_KEY_TIMELINE_RECORDING_ENABLED: true,
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_off = WifeConfig::load(home.root(), None).unwrap();
    assert!(!runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &cfg_off)
        .unwrap());
    assert!(!runtime.coordinator().is_continuous_ticker_running());

    // 2. Enabled with recording disabled -> ticker runs, zero .w4tl files written.
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_CONTINUOUS_MIND_ENABLED: true,
            CONFIG_KEY_TIMELINE_RECORDING_ENABLED: false,
            CONFIG_KEY_TIMELINE_MAX_MIB: 64,
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_no_rec = WifeConfig::load(home.root(), None).unwrap();
    assert!(runtime
        .coordinator()
        .reconfigure_continuous_ticker_for_home(&home, &cfg_no_rec)
        .unwrap());
    thread::sleep(Duration::from_millis(160));
    assert!(runtime.coordinator().is_continuous_ticker_running());
    let ticks_before_noop = runtime
        .coordinator()
        .continuous_ticker_telemetry()
        .unwrap()
        .tick_count;
    assert!(ticks_before_noop >= 2);

    // Unrelated config change must NOT restart the running ticker (tick_count stays monotonic).
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_CONTINUOUS_MIND_ENABLED: true,
            CONFIG_KEY_TIMELINE_RECORDING_ENABLED: false,
            CONFIG_KEY_TIMELINE_MAX_MIB: 64,
            "ui_language": "en",
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_noop = WifeConfig::load(home.root(), None).unwrap();
    assert!(runtime
        .coordinator()
        .reconfigure_continuous_ticker_for_home(&home, &cfg_noop)
        .unwrap());
    thread::sleep(Duration::from_millis(80));
    assert!(
        runtime
            .coordinator()
            .continuous_ticker_telemetry()
            .unwrap()
            .tick_count
            >= ticks_before_noop
    );

    runtime.stop();
    runtime.output_bus().stop();
    let segments = list_timeline_segments(&continuous_timelines_dir(&home), DEFAULT_W4TL_FILE_PREFIX);
    assert!(segments.is_empty(), "recording disabled must write 0 .w4tl files");
}

#[test]
fn w4cm_discovery_loads_trained_mode_and_corrupt_w4cm_fails_closed() {
    let tmp = TempPortableHome::new("w4cm_discovery");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(true));
    let runtime = boot_test_runtime(&home, Arc::clone(&brain) as Arc<dyn BrainClient>, tokio_rt.handle().clone());

    let w4cm_path = continuous_models_dir(&home).join(DEFAULT_W4CM_FILENAME);
    let weights = ContinuousMindWeights::deterministic_seeded(32, 4, 8, 8, 20261230).unwrap();
    weights.to_archive().unwrap().save_file(&w4cm_path).unwrap();

    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    assert_eq!(discover_w4cm_path(&home, &wife_cfg), Some(w4cm_path.clone()));
    assert!(runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap());
    assert_eq!(
        runtime.coordinator().continuous_ticker_mode(),
        Some(ContinuousTickerMode::TrainedNeural)
    );
    thread::sleep(Duration::from_millis(160));
    assert!(
        brain.emotion_writes.load(Ordering::Relaxed) >= 16,
        "trained .w4cm mode must push 16D live emotions into BrainClient"
    );
    assert!(
        brain.cvec_writes.load(Ordering::Relaxed) >= 1,
        "trained .w4cm mode must push .w4cv v2 axis weights into BrainClient"
    );
    runtime.coordinator().stop_continuous_ticker();

    // Corrupt .w4cm file MUST fail closed instead of silently degrading.
    std::fs::write(&w4cm_path, b"CORRUPT_W4CM_BYTES").unwrap();
    assert!(runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .is_err());
    runtime.stop();
    runtime.output_bus().stop();
}

#[test]
fn multi_day_retention_prune_removes_oldest_days_first_and_preserves_newest() {
    let tmp = TempPortableHome::new("multiday_prune");
    let home = tmp.app_home();
    home.bootstrap().unwrap();
    bootstrap_continuous_dirs(&home).unwrap();
    let dir = continuous_timelines_dir(&home);

    let manifest_hash = ChannelManifest::locked_v1().fnv64;
    let frame = TimelineFrame {
        mono_secs: 1.0,
        wall_unix_secs: 1_770_000_000.0,
        dt: 0.05,
        obs_mask: 1,
        features: [0.0; INPUT_FEATURE_DIM],
    };
    let payload = encode_timeline_bytes(&[frame, frame], manifest_hash).unwrap();
    let single_size = payload.len() as u64;

    for (day, seq) in [
        (20261228u32, 0u64),
        (20261228u32, 1u64),
        (20261229u32, 0u64),
        (20261230u32, 0u64),
    ] {
        let name = format!("{DEFAULT_W4TL_FILE_PREFIX}_{day:08}_{seq:06}.w4tl");
        std::fs::write(dir.join(name), &payload).unwrap();
    }

    let before = list_timeline_segments(&dir, DEFAULT_W4TL_FILE_PREFIX);
    assert_eq!(before.len(), 4);
    let cap = single_size * 2 + 16;
    let removed = prune_timeline_segments(&dir, DEFAULT_W4TL_FILE_PREFIX, 64, cap);
    assert_eq!(removed, 2);

    let after = list_timeline_segments(&dir, DEFAULT_W4TL_FILE_PREFIX);
    assert_eq!(after.len(), 2);
    assert_eq!(after[0].day_yyyymmdd, 20261229);
    assert_eq!(after[1].day_yyyymmdd, 20261230);
    let total_after: u64 = after.iter().map(|s| s.size_bytes).sum();
    assert!(total_after <= cap);
}

#[test]
fn closed_slot_prevents_resurrection_after_runtime_stop() {
    let tmp = TempPortableHome::new("no_resurrect");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let runtime = boot_test_runtime(
        &home,
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        tokio_rt.handle().clone(),
    );

    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    assert!(runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap());
    assert!(runtime.coordinator().is_continuous_ticker_running());

    // Runtime teardown permanently closes the ticker slot via SubconsciousPump::stop().
    runtime.stop();
    runtime.output_bus().stop();
    assert!(runtime.coordinator().is_continuous_ticker_closed());
    assert!(!runtime.coordinator().is_continuous_ticker_running());

    // Racing policy reload or start attempts MUST return Ok(false) and spawn zero threads.
    assert!(!runtime
        .coordinator()
        .reconfigure_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap());
    assert!(!runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap());
    let explicit_cfg = ContinuousRuntimeConfig::from_home_and_config(&home, &wife_cfg);
    assert!(!runtime
        .coordinator()
        .start_continuous_ticker_with_config(explicit_cfg)
        .unwrap());
    assert!(!runtime.coordinator().is_continuous_ticker_running());
    assert!(runtime.coordinator().continuous_ticker_telemetry().is_none());
}

#[test]
fn disabled_config_touches_zero_disk_and_unwritable_timelines_degrades_cleanly() {
    let tmp = TempPortableHome::new("readonly_and_disabled");
    let home = tmp.app_home();
    home.bootstrap().unwrap();
    let _ = seed_test_character(&home, "Wife", "Wife");
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let bus = OutputBus::new();
    bus.start();
    let runtime = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: home.root().to_path_buf(),
            character_id: None,
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio_rt.handle().clone(),
            output_bus: Some(bus),
        },
        Some(brain),
    )
    .unwrap();

    // Part A: With continuous_mind_enabled = false, neither directory may be created on disk.
    assert!(!continuous_timelines_dir(&home).exists());
    assert!(!continuous_models_dir(&home).exists());
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_CONTINUOUS_MIND_ENABLED: false,
            CONFIG_KEY_TIMELINE_RECORDING_ENABLED: true,
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_off = WifeConfig::load(home.root(), None).unwrap();
    assert!(!runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &cfg_off)
        .unwrap());
    assert!(!runtime
        .coordinator()
        .reconfigure_continuous_ticker_for_home(&home, &cfg_off)
        .unwrap());
    assert!(!continuous_timelines_dir(&home).exists());
    assert!(!continuous_models_dir(&home).exists());

    // Part B: Block timelines_dir with a regular file so directory creation fails; startup MUST
    // still succeed with recorder degraded to None.
    std::fs::write(continuous_timelines_dir(&home), b"blocker-file").unwrap();
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_CONTINUOUS_MIND_ENABLED: true,
            CONFIG_KEY_TIMELINE_RECORDING_ENABLED: true,
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_on = WifeConfig::load(home.root(), None).unwrap();
    assert!(
        runtime
            .coordinator()
            .start_continuous_ticker_for_home(&home, &cfg_on)
            .is_err(),
        "unwritable timelines path must fail closed"
    );
    assert!(!runtime.coordinator().is_continuous_ticker_running());

    runtime.stop();
    runtime.output_bus().stop();
}

#[test]
fn prune_with_zero_max_files_preserves_newest_segment() {
    let tmp = TempPortableHome::new("prune_zero_floor");
    let home = tmp.app_home();
    home.bootstrap().unwrap();
    bootstrap_continuous_dirs(&home).unwrap();
    let dir = continuous_timelines_dir(&home);

    let manifest_hash = ChannelManifest::locked_v1().fnv64;
    let frame = TimelineFrame {
        mono_secs: 1.0,
        wall_unix_secs: 1_770_000_000.0,
        dt: 0.05,
        obs_mask: 1,
        features: [0.0; INPUT_FEATURE_DIM],
    };
    let payload = encode_timeline_bytes(&[frame], manifest_hash).unwrap();
    for seq in 0..3u64 {
        let name = format!("{DEFAULT_W4TL_FILE_PREFIX}_20261230_{seq:06}.w4tl");
        std::fs::write(dir.join(name), &payload).unwrap();
    }

    let removed = prune_timeline_segments(&dir, DEFAULT_W4TL_FILE_PREFIX, 0, u64::MAX);
    assert_eq!(removed, 2);
    let after = list_timeline_segments(&dir, DEFAULT_W4TL_FILE_PREFIX);
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].seq, 2);
}

#[test]
fn flush_continuous_timeline_operates_without_blocking_telemetry_reads() {
    let tmp = TempPortableHome::new("lockfree_flush");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let runtime = boot_test_runtime(
        &home,
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        tokio_rt.handle().clone(),
    );

    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    assert!(runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap());
    assert!(runtime.coordinator().has_continuous_timeline_recorder());
    thread::sleep(Duration::from_millis(140));

    assert!(runtime
        .coordinator()
        .flush_continuous_timeline(Duration::from_secs(2)));
    assert!(runtime.coordinator().continuous_ticker_telemetry().is_some());

    let segments = list_timeline_segments(&continuous_timelines_dir(&home), DEFAULT_W4TL_FILE_PREFIX);
    assert_eq!(segments.len(), 1);
    let raw = std::fs::read(&segments[0].path).unwrap();
    let frames = decode_timeline_bytes(&raw, Some(ChannelManifest::locked_v1().fnv64)).unwrap();
    assert!(!frames.is_empty());

    runtime.stop();
    runtime.output_bus().stop();
}

#[test]
fn flush_returns_false_when_recorder_write_fails_instead_of_fake_success() {
    let tmp = TempPortableHome::new("flush_error_prop");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let runtime = boot_test_runtime(
        &home,
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        tokio_rt.handle().clone(),
    );

    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    assert!(runtime
        .coordinator()
        .start_continuous_ticker_for_home(&home, &wife_cfg)
        .unwrap());
    assert!(runtime.coordinator().has_continuous_timeline_recorder());
    thread::sleep(Duration::from_millis(140));

    // Remove the empty timelines dir and replace it with a regular file so atomic segment write fails.
    let dir = continuous_timelines_dir(&home);
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::write(&dir, b"blocked").unwrap();

    assert!(
        !runtime
            .coordinator()
            .flush_continuous_timeline(Duration::from_secs(2)),
        "flush must return false when write_segment_atomic fails"
    );

    let _ = std::fs::remove_file(&dir);
    runtime.stop();
    runtime.output_bus().stop();
}

#[test]
fn locked_older_segment_never_causes_newest_segment_to_be_pruned() {
    let tmp = TempPortableHome::new("locked_oldest_prune");
    let home = tmp.app_home();
    home.bootstrap().unwrap();
    bootstrap_continuous_dirs(&home).unwrap();
    let dir = continuous_timelines_dir(&home);

    let manifest_hash = ChannelManifest::locked_v1().fnv64;
    let frame = TimelineFrame {
        mono_secs: 1.0,
        wall_unix_secs: 1_770_000_000.0,
        dt: 0.05,
        obs_mask: 1,
        features: [0.0; INPUT_FEATURE_DIM],
    };
    let payload = encode_timeline_bytes(&[frame], manifest_hash).unwrap();
    let oldest_path = dir.join(format!("{DEFAULT_W4TL_FILE_PREFIX}_20261230_000000.w4tl"));
    let newest_path = dir.join(format!("{DEFAULT_W4TL_FILE_PREFIX}_20261230_000001.w4tl"));
    std::fs::write(&oldest_path, &payload).unwrap();
    std::fs::write(&newest_path, &payload).unwrap();

    #[cfg(windows)]
    let _lock_guard = {
        use std::os::windows::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&oldest_path)
            .unwrap()
    };

    // Even under extreme caps (max_files=1, max_total_bytes=1) and a locked older file that
    // cannot be deleted, the newest segment MUST be structurally immune from deletion.
    let _ = prune_timeline_segments(&dir, DEFAULT_W4TL_FILE_PREFIX, 1, 1);
    assert!(
        newest_path.is_file(),
        "newest segment must never be deleted when older segment removal fails"
    );
}

#[test]
fn discover_w4cm_path_resolves_relative_config_against_home_not_cwd() {
    let tmp = TempPortableHome::new("rel_w4cm_cwd");
    let home = tmp.app_home();
    home.bootstrap().unwrap();
    bootstrap_continuous_dirs(&home).unwrap();

    // "Cargo.toml" exists in process CWD during cargo test, but NOT inside TempPortableHome.
    assert!(std::path::Path::new("Cargo.toml").is_file());
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_W4CM_PATH: "Cargo.toml",
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_cwd_trap = WifeConfig::load(home.root(), None).unwrap();
    assert_eq!(
        discover_w4cm_path(&home, &cfg_cwd_trap),
        None,
        "relative continuous_w4cm_path must never resolve against process CWD"
    );

    // Relative path under home.root() MUST resolve cleanly.
    let home_rel = home.root().join("custom.w4cm");
    std::fs::write(&home_rel, b"placeholder").unwrap();
    write_text_atomic(
        &home.config_file(),
        &serde_json::to_string_pretty(&json!({
            CONFIG_KEY_W4CM_PATH: "custom.w4cm",
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg_rel = WifeConfig::load(home.root(), None).unwrap();
    assert_eq!(discover_w4cm_path(&home, &cfg_rel), Some(home_rel));
}

#[cfg(windows)]
#[test]
fn existing_write_denied_timelines_dir_fails_probe_closed() {
    struct AclRestoreGuard {
        dir: PathBuf,
        user: String,
    }
    impl Drop for AclRestoreGuard {
        fn drop(&mut self) {
            let _ = std::process::Command::new("icacls")
                .arg(&self.dir)
                .arg("/remove:d")
                .arg(&self.user)
                .output();
        }
    }

    let tmp = TempPortableHome::new("write_denied_dir");
    let home = tmp.app_home();
    let tokio_rt = tokio::runtime::Runtime::new().unwrap();
    let brain = Arc::new(SpyBrain::new(false));
    let runtime = boot_test_runtime(
        &home,
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        tokio_rt.handle().clone(),
    );

    let dir = continuous_timelines_dir(&home);
    assert!(dir.is_dir());
    let Ok(user) = std::env::var("USERNAME") else {
        runtime.stop();
        runtime.output_bus().stop();
        return;
    };
    let deny_arg = format!("{user}:(W)");
    let status = std::process::Command::new("icacls")
        .arg(&dir)
        .arg("/deny")
        .arg(&deny_arg)
        .output()
        .expect("run icacls");
    assert!(status.status.success(), "icacls deny failed");
    let _restore = AclRestoreGuard {
        dir: dir.clone(),
        user,
    };

    // create_dir_all succeeds on the existing dir, so the write probe MUST catch the deny ACL
    // and fail closed instead of silently dropping recording.
    assert!(std::fs::create_dir_all(&dir).is_ok());
    let wife_cfg = WifeConfig::load(home.root(), None).unwrap();
    assert!(
        runtime
            .coordinator()
            .start_continuous_ticker_for_home(&home, &wife_cfg)
            .is_err(),
        "write-denied existing dir must fail write probe closed"
    );
    assert!(!runtime.coordinator().is_continuous_ticker_running());

    runtime.stop();
    runtime.output_bus().stop();
}

