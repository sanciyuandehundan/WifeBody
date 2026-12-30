//! End-to-end spine verification tests for R9 #3, #4, and #6:
//! 1. `"health"` telemetry per-section gating (`activity`/`sleep`/`workout`/`audio_exposure` on
//!    `health_sleep_enabled`, `"vitals"` HRV on `heart_rate_enabled`, fail-closed when revoked).
//! 2. `DirectMobileHostSink::on_camera_frame` fail-closed when policy is unbound or `camera_enabled`
//!    is false; `BootstrapInboundSink::on_stt` and `on_mobile_voice` fail-closed (`403`) when
//!    `mic_enabled` is false regardless of caller; `on_mobile_photo` routes through
//!    `VerifiedOwnerUtterance::from_verified_mobile(MobileOwnerChannel::PairedPhoto, ...)`.
//! 3. `HostHardwareContext` caches a single shared `Arc<SpeechModels>` across `CharacterSession`
//!    switches (zero `SpeechModels::default()` recreation).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use wife_core::character::CHARACTER_SCHEMA_VERSION;
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::OutputBus;
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
use wife_mind::policy::{CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority};
use wife_mobile::{CameraFrameInput, MobileHostSink};
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::senses::inbound::{
    ExpressionSnapshot, InboundSenseSink, MobileAudioUplinkChunk, SpatialAudioMeta,
};
use wife_services::senses::mobile::{DirectMobileHostSink, MobileSense};
use wife_services::senses::world_state::LiveWorld;

struct StubBrain;

impl BrainClient for StubBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_piece(r#"{"inner_thought":"checking photo","voice":"looks nice"}"#);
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
}

struct CountingCameraInboundSink {
    camera_frames: AtomicUsize,
}

impl CountingCameraInboundSink {
    fn new() -> Self {
        Self {
            camera_frames: AtomicUsize::new(0),
        }
    }
}

impl InboundSenseSink for CountingCameraInboundSink {
    fn active_character_id(&self) -> String {
        "char_test".into()
    }

    fn character_info_snapshot(&self) -> Option<Value> {
        Some(json!({ "id": "char_test", "name": "Test" }))
    }

    fn expression_snapshot(&self) -> ExpressionSnapshot {
        ExpressionSnapshot::default()
    }

    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
        SpatialAudioMeta::from_context(channels, None)
    }

    fn on_user_message(&self, _addon_id: &str, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "accepted": true }))
    }

    fn on_addon_turn(&self, _addon_id: &str, _body: &Value) -> Result<Value, (u16, String)> {
        Err((503, "unused".into()))
    }

    fn on_mobile_photo(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }

    fn on_mobile_camera_frame(
        &self,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        self.camera_frames.fetch_add(1, Ordering::AcqRel);
        Ok(json!({ "persisted": false }))
    }

    fn on_mobile_voice(&self, _bytes: Vec<u8>, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "text": "" }))
    }

    fn on_mobile_voiceprint(
        &self,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "count": 0 }))
    }

    fn on_addon_state(&self, _addon_id: &str, _state: &Value) {}

    fn cancel_turn(&self, _turn_id: i64) -> bool {
        true
    }

    fn record_mobile_activity(&self, _activity: &str) {}

    fn sync_mobile_sleep(&self, _session: &str, _active: bool) {}

    fn query_history(&self, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "events": [] }))
    }

    fn on_stt(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "master": true, "text": "" }))
    }

    fn on_mobile_audio_uplink(&self, _chunk: MobileAudioUplinkChunk) {}
}

fn make_tiny_png() -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    let img = image::RgbImage::from_pixel(8, 8, image::Rgb([120, 140, 160]));
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}

fn make_policy(hw: HardwareMasterPolicy) -> Arc<PolicyAuthority> {
    Arc::new(PolicyAuthority::new(hw, CharacterPolicyOverrides::default()))
}

#[tokio::test]
async fn r9_health_telemetry_gates_activity_sleep_and_vitals_hrv_independently() {
    let world = Arc::new(LiveWorld::new());
    let mobile_sense = Arc::new(MobileSense::new(Arc::clone(&world), None));
    let mut hw = HardwareMasterPolicy::default();
    hw.health_sleep = true;
    hw.heart_rate = false;
    let policy = make_policy(hw);

    let sink = DirectMobileHostSink::new();
    sink.bind_session(None, Some(Arc::clone(&mobile_sense)), Some(Arc::clone(&policy)));

    // 1. health_sleep=true, heart_rate=false: vitals-only health payload fails closed.
    let hrv_only = json!({
        "ts": 1000.0,
        "vitals": { "hrv_rmssd_ms": 48.2 }
    });
    let res_hrv_denied = sink
        .on_telemetry("sess1".into(), "health", hrv_only.clone())
        .await
        .unwrap();
    assert_eq!(res_hrv_denied["accepted"], json!(false));
    assert_eq!(res_hrv_denied["reason"], json!("policy_disabled"));

    // 2. health_sleep=true, heart_rate=false: mixed payload keeps sleep/activity and strips vitals.
    let mixed = json!({
        "ts": 1001.0,
        "sleep": { "night_key": "2026-12-30", "asleep_min": 420 },
        "activity": { "steps": 7200, "active": true },
        "vitals": { "hrv_rmssd_ms": 51.0 }
    });
    let res_mixed = sink
        .on_telemetry("sess1".into(), "health", mixed.clone())
        .await
        .unwrap();
    assert_eq!(res_mixed["accepted"], json!(true));
    assert_eq!(res_mixed["sleep_accepted"], json!("2026-12-30"));

    // 3. Flip to health_sleep=false, heart_rate=true: activity/sleep-only fails closed,
    //    vitals-only is accepted, and mixed payload strips sleep (no sleep_accepted).
    let mut hw2 = HardwareMasterPolicy::default();
    hw2.health_sleep = false;
    hw2.heart_rate = true;
    policy.update_hardware(hw2);

    let sleep_activity_only = json!({
        "ts": 1002.0,
        "sleep": { "night_key": "2026-12-31", "asleep_min": 390 },
        "activity": { "steps": 8100 }
    });
    let res_sleep_denied = sink
        .on_telemetry("sess1".into(), "health", sleep_activity_only)
        .await
        .unwrap();
    assert_eq!(res_sleep_denied["accepted"], json!(false));
    assert_eq!(res_sleep_denied["reason"], json!("policy_disabled"));

    let res_hrv_allowed = sink
        .on_telemetry("sess1".into(), "health", hrv_only)
        .await
        .unwrap();
    assert_eq!(res_hrv_allowed["accepted"], json!(true));

    let res_mixed_vitals_only = sink
        .on_telemetry("sess1".into(), "health", mixed)
        .await
        .unwrap();
    assert_eq!(res_mixed_vitals_only["accepted"], json!(true));
    assert!(
        res_mixed_vitals_only.get("sleep_accepted").is_none(),
        "revoked sleep section must be stripped when health_sleep_enabled is false"
    );

    // 4. Both disabled: fails closed.
    let mut hw3 = HardwareMasterPolicy::default();
    hw3.health_sleep = false;
    hw3.heart_rate = false;
    policy.update_hardware(hw3);
    let res_all_off = sink
        .on_telemetry(
            "sess1".into(),
            "health",
            json!({
                "activity": { "steps": 100 },
                "vitals": { "hrv_rmssd_ms": 40.0 }
            }),
        )
        .await
        .unwrap();
    assert_eq!(res_all_off["accepted"], json!(false));
}

#[tokio::test]
async fn r9_camera_frame_fails_closed_when_policy_unbound_or_disabled() {
    let inbound = Arc::new(CountingCameraInboundSink::new());
    let sink = DirectMobileHostSink::new();
    let sample_frame = || CameraFrameInput {
        session_hex: "peer_cam".into(),
        character: "char_test".into(),
        ts_secs: 100.0,
        trigger: "manual".into(),
        facing: "front".into(),
        jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9],
    };

    // 1. Policy unbound + inbound bound -> MUST fail closed (0 camera frames forwarded).
    sink.bind_session(Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>), None, None);
    sink.on_camera_frame(sample_frame()).await.unwrap();
    assert_eq!(
        inbound.camera_frames.load(Ordering::Acquire),
        0,
        "unbound policy must fail closed for camera frames"
    );

    // 2. Policy bound with camera=false -> MUST fail closed (0 camera frames forwarded).
    let mut hw = HardwareMasterPolicy::default();
    hw.camera = false;
    let policy = make_policy(hw);
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        None,
        Some(Arc::clone(&policy)),
    );
    sink.on_camera_frame(sample_frame()).await.unwrap();
    assert_eq!(
        inbound.camera_frames.load(Ordering::Acquire),
        0,
        "camera_enabled=false must fail closed for camera frames"
    );

    // 3. Policy flipped to camera=true -> forwards to inbound sink.
    let mut hw_on = HardwareMasterPolicy::default();
    hw_on.camera = true;
    policy.update_hardware(hw_on);
    sink.on_camera_frame(sample_frame()).await.unwrap();
    assert_eq!(inbound.camera_frames.load(Ordering::Acquire), 1);
}

#[test]
fn r9_bootstrap_mic_policy_photo_provenance_and_shared_speech_models() {
    let ws = wife_core::TestWorkspace::new("r9_bootstrap_spine_e2e");
    let root = ws.path();
    let home = AppHome::from_root(&root);
    let write_test_char = |id: &str, name: &str| {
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
        std::fs::write(
            dir.join("character_profile.json"),
            serde_json::to_string_pretty(&profile).unwrap(),
        )
        .unwrap();
    };
    write_test_char("Wife", "Wife");
    let mut cfg = WifeConfig::load(&root, None).unwrap();
    cfg.values.insert(
        "active_character_profile".into(),
        json!("data/characters/Wife/character_profile.json"),
    );
    cfg.values.insert("mobile_enabled".into(), json!(false));
    cfg.save().unwrap();

    // Provision a second character for CharacterSession switch verification.
    write_test_char("Rina", "Rina");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let bus = OutputBus::new();
    bus.start();

    let runtime = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: root.clone(),
            character_id: None,
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: rt.handle().clone(),
            output_bus: Some(bus.clone()),
        },
        Some(Arc::new(StubBrain)),
    )
    .expect("bootstrap runtime with stub brain");

    let inbound = runtime
        .host
        .mobile_direct_sink
        .inbound_slot()
        .read()
        .clone()
        .expect("BootstrapInboundSink must be bound");

    // 1. Revoke mic_enabled -> BOTH on_stt (for phone & non-phone callers) AND on_mobile_voice
    //    (for both PCM and text bodies) MUST fail closed with 403.
    let mut hw = runtime.policy_authority().snapshot().hardware.clone();
    hw.microphone_enabled = false;
    runtime.policy_authority().update_hardware(hw);

    let err_stt_non_phone = inbound
        .on_stt("third-party-addon", vec![0u8; 64], &json!({}))
        .expect_err("non-phone on_stt must fail closed when mic_enabled=false");
    assert_eq!(err_stt_non_phone.0, 403);

    let err_stt_phone = inbound
        .on_stt(
            "wife-mobile",
            vec![0u8; 64],
            &json!({ "speaker": "phone", "verified_mobile": true }),
        )
        .expect_err("phone on_stt must fail closed when mic_enabled=false");
    assert_eq!(err_stt_phone.0, 403);

    let err_voice_pcm = inbound
        .on_mobile_voice(vec![0u8; 64], &json!({ "voiceprint_required": false }))
        .expect_err("on_mobile_voice PCM must fail closed when mic_enabled=false");
    assert_eq!(err_voice_pcm.0, 403);
    assert_eq!(err_voice_pcm.1, "mic_disabled");

    let err_voice_text = inbound
        .on_mobile_voice(Vec::new(), &json!({ "text": "spoofed transcript" }))
        .expect_err("on_mobile_voice text must fail closed when mic_enabled=false");
    assert_eq!(err_voice_text.0, 403);

    // 2. on_mobile_photo routes through VerifiedOwnerUtterance::from_verified_mobile(PairedPhoto)
    //    and rejects empty captions with 400 while succeeding on valid captioned photo.
    let png = make_tiny_png();
    let err_empty_caption = inbound
        .on_mobile_photo("wife-mobile", png.clone(), &json!({ "text": "   " }))
        .expect_err("empty caption photo must be rejected by VerifiedOwnerUtterance");
    assert_eq!(err_empty_caption.0, 400);

    let ok_photo = inbound
        .on_mobile_photo(
            "wife-mobile",
            png,
            &json!({ "text": "look at this sunset", "session": "dev_a", "verified_mobile": true }),
        )
        .expect("captioned mobile photo must succeed through handle_verified_owner_turn");
    assert_eq!(ok_photo["accepted"], json!(true));
    assert_eq!(ok_photo["reply"], json!("looks nice"));

    // 3. HostHardwareContext shares ONE Arc<SpeechModels> across CharacterSession switches.
    let models_before = Arc::clone(&runtime.host.speech_models);
    let session_before = runtime.session();
    let switched = runtime
        .switch_character("Rina")
        .expect("switch character to Rina");
    assert_eq!(switched.id, "Rina");
    let session_after = runtime.session();
    assert!(!Arc::ptr_eq(&session_before, &session_after));
    assert!(
        Arc::ptr_eq(&models_before, &runtime.host.speech_models),
        "HostHardwareContext must retain the exact same shared Arc<SpeechModels> across switches"
    );

    runtime.stop();
    bus.stop();
    rt.shutdown_timeout(Duration::from_secs(2));
}
