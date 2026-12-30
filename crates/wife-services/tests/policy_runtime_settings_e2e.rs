//! End-to-end tests for live policy revocation (`VoiceInputGate::sync_policy`),
//! dynamic `her_own_feelings`, startup & `reload_policy` live hardware/runtime settings,
//! and live `MobileRelayOutputSink` `character_id` lifecycle across wake/switch/stop.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::OutputBus;
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
use wife_mind::context_epoch::ContextTier;
use wife_mind::policy::PreferencePolicy;
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::drivers::vram_nvml::{
    VramModeSetting, VramModeWatcher, VramSample, VramWatcherConfig,
};
use wife_services::drivers::wasapi_in::VoiceInputGate;

struct MinimalTestBrain {
    low_vram: AtomicBool,
}

impl MinimalTestBrain {
    fn new() -> Self {
        Self {
            low_vram: AtomicBool::new(false),
        }
    }
}

impl BrainClient for MinimalTestBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_chunk(r#"{"inner_thought":"ok","voice":"hi"}"#);
        Ok(())
    }

    fn adapter_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn set_vram_mode(&self, low_vram: bool) -> std::result::Result<(), String> {
        self.low_vram.store(low_vram, Ordering::Release);
        Ok(())
    }
}

fn setup_runtime_workspace(tag: &str, config_json: Value) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "wife_policy_live_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let char_a = root.join("data/characters/char_a");
    let char_b = root.join("data/characters/char_b");
    std::fs::create_dir_all(char_a.join("state")).unwrap();
    std::fs::create_dir_all(char_b.join("state")).unwrap();
    std::fs::create_dir_all(root.join("data/mobile")).unwrap();

    std::fs::write(
        char_a.join("character_profile.json"),
        serde_json::to_string_pretty(&json!({
            "id": "char_a",
            "name": "Aoi",
            "address": "darling",
            "her_lang": "ja",
            "runtime_persona": {}
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        char_b.join("character_profile.json"),
        serde_json::to_string_pretty(&json!({
            "id": "char_b",
            "name": "Ren",
            "address": "darling",
            "her_lang": "ja",
            "doll_height_cm": 162.0,
            "runtime_persona": {}
        }))
        .unwrap(),
    )
    .unwrap();

    let mut cfg = config_json;
    cfg["active_character_profile"] = json!("data/characters/char_a/character_profile.json");
    let cfg_path = AppHome::from_root(&root).config_file();
    if let Some(parent) = cfg_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(cfg_path, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
    root
}

#[test]
fn voice_input_gate_sync_policy_preserves_live_runtime_flags_across_revocation() {
    let mut pol = PreferencePolicy::default();
    pol.mic_enabled = true;
    let mut gate = VoiceInputGate::from_policy(&pol);
    gate.mic_enabled = false;
    gate.push_held = true;
    gate.half_duplex_held = true;
    gate.user_typing = true;
    assert!(gate.can_capture_mic(), "PTT overrides typing/half-duplex");

    // Revoke policy mic and add blocked process: live runtime flags must survive.
    pol.mic_enabled = false;
    pol.blocked_processes = vec!["keepass.exe".into()];
    gate.sync_policy(&pol);

    assert!(!gate.mic_enabled, "local mic toggle must survive sync_policy");
    assert!(gate.push_held, "push_held must survive sync_policy");
    assert!(
        gate.half_duplex_held,
        "half_duplex_held must survive sync_policy"
    );
    assert!(gate.user_typing, "user_typing must survive sync_policy");
    assert_eq!(gate.blocked_processes, vec!["keepass.exe".to_string()]);
    assert!(
        !gate.can_capture_mic(),
        "policy mic revocation must hard-block capture even while push_held is true"
    );

    // Restoring policy mic restores PTT capture because push_held was preserved.
    pol.mic_enabled = true;
    gate.sync_policy(&pol);
    assert!(gate.push_held);
    assert!(gate.can_capture_mic());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn startup_and_reload_policy_propagate_all_live_settings_and_revocation_preserves_gate() {
    let root = setup_runtime_workspace(
        "all_six",
        json!({
            "audio_output_device": "Headphones-Init",
            "tts_output_volume_percent": 65,
            "vram_mode": "full",
            "mobile_enabled": false,
            "user_height_cm": 180.0,
            "doll_height_cm": 158.0,
            "ui_language": "en"
        }),
    );

    let brain = Arc::new(MinimalTestBrain::new());
    let bus = OutputBus::new();
    bus.start();

    let rt = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: Some("char_a".into()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus),
        },
        Some(Arc::clone(&brain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap_with_brain succeeds");

    // 1. Verify ALL startup settings (including default her_own_feelings == true and live character_id).
    assert_eq!(rt.active_audio_output_device(), "Headphones-Init");
    assert!(
        (rt.host.configured_voice_sink.volume_gain() - 0.65).abs() < 1e-4,
        "startup volume_gain must honor tts_output_volume_percent"
    );
    assert_eq!(rt.vram_setting(), VramModeSetting::Full);
    assert!(!rt.mobile_enabled_active());
    assert!(rt.mobile_client().is_none());
    assert!((rt.coordinator().user_height_cm() - 180.0).abs() < 1e-4);
    assert!((rt.coordinator().doll_height_cm() - 158.0).abs() < 1e-4);
    assert!(
        (rt.coordinator().active_mind().emotions.own)(),
        "her_own_feelings must default to true per WifeConfig"
    );
    assert_eq!(rt.host.mobile_relay_sink.character_id(), "char_a");

    // 2. Verify live policy_revocation_task calls VoiceInputGate::sync_policy without clobbering flags.
    {
        let sess = rt.session();
        let mut gate = sess.voice_in_gate.write();
        gate.mic_enabled = false;
        gate.push_held = true;
        gate.half_duplex_held = true;
        gate.user_typing = true;
    }
    {
        let mut hw = rt.policy_authority().snapshot().hardware.clone();
        hw.microphone_enabled = false;
        hw.blocked_processes = vec!["vault.exe".into()];
        rt.policy_authority().update_hardware(hw);
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let seen = rt
            .session()
            .voice_in_gate
            .read()
            .blocked_processes
            .contains(&"vault.exe".to_string());
        if seen {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "policy_revocation_task did not update voice_in_gate in time"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    {
        let sess = rt.session();
        let gate = sess.voice_in_gate.read();
        assert!(!gate.mic_enabled);
        assert!(gate.push_held);
        assert!(gate.half_duplex_held);
        assert!(gate.user_typing);
        assert!(!gate.can_capture_mic());
    }

    // 3. Install a deterministic VramModeWatcher and mutate all 7 settings in config.json -> reload_policy().
    let low_flag = Arc::clone(&rt.host.low_vram);
    let coord_cb = rt.coordinator();
    let watcher = VramModeWatcher::start_with_config(VramWatcherConfig {
        brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
        setting: VramModeSetting::Full,
        is_busy: None,
        on_tier_changed: Some(Arc::new(move |low| {
            low_flag.store(low, Ordering::Release);
            coord_cb.apply_context_tier(low);
        })),
        sampler: Some(Arc::new(|| VramSample {
            free_mib: Some(12_000),
            total_mib: Some(16_376),
            own_mib: Some(4_000),
            in_game: false,
        })),
    });
    rt.install_vram_watcher(watcher);

    let mut disk_cfg = WifeConfig::load(&root, None).unwrap();
    disk_cfg
        .values
        .insert("audio_output_device".into(), json!("Speakers-Live"));
    disk_cfg
        .values
        .insert("tts_output_volume_percent".into(), json!(40));
    disk_cfg.values.insert("vram_mode".into(), json!("low"));
    disk_cfg.values.insert("mobile_enabled".into(), json!(true));
    disk_cfg
        .values
        .insert("user_height_cm".into(), json!(172.0));
    disk_cfg
        .values
        .insert("doll_height_cm".into(), json!(166.0));
    disk_cfg.save().unwrap();

    // `her_own_feelings` is a Class-C config key (preserved from disk, not overwritten by Class-B save).
    let cfg_path = AppHome::from_root(&root).config_file();
    let mut raw_disk: Value =
        serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
    raw_disk["her_own_feelings"] = json!(false);
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&raw_disk).unwrap()).unwrap();

    rt.reload_policy().expect("reload_policy succeeds");

    assert_eq!(rt.active_audio_output_device(), "Speakers-Live");
    assert!((rt.host.configured_voice_sink.volume_gain() - 0.40).abs() < 1e-4);
    assert_eq!(rt.vram_setting(), VramModeSetting::Low);
    assert!(rt.mobile_enabled_active());
    assert!(rt.mobile_client().is_some());
    assert!((rt.coordinator().user_height_cm() - 172.0).abs() < 1e-4);
    assert!((rt.coordinator().doll_height_cm() - 166.0).abs() < 1e-4);
    assert!(!(rt.coordinator().active_mind().emotions.own)());

    // Wait for VramModeWatcher woken by set_setting(Low) to commit Game32K tier.
    let vram_deadline = Instant::now() + Duration::from_secs(2);
    while !brain.low_vram.load(Ordering::Acquire) {
        assert!(
            Instant::now() < vram_deadline,
            "VramModeWatcher did not switch to low VRAM after reload_policy"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert_eq!(rt.coordinator().context_tier(), ContextTier::Game32K);

    // 4. Toggle mobile_enabled back to false while awake -> cleanly stops MobileService.
    disk_cfg.values.insert("mobile_enabled".into(), json!(false));
    disk_cfg.save().unwrap();
    rt.reload_policy().expect("reload_policy disable mobile");
    assert!(!rt.mobile_enabled_active());
    assert!(rt.mobile_client().is_none());

    // 5. Character switch updates MobileRelayOutputSink character_id, and stop() clears it.
    let switched = rt.switch_character("char_b").expect("switch_character");
    assert_eq!(switched.id, "char_b");
    assert_eq!(rt.host.mobile_relay_sink.character_id(), "char_b");

    rt.stop();
    assert_eq!(rt.host.mobile_relay_sink.character_id(), "");
    let _ = std::fs::remove_dir_all(&root);
}
