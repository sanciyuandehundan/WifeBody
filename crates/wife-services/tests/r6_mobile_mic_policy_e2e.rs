//! End-to-end tests for R6 #4: server-side `mic_enabled` policy gate on mobile call audio
//! uplink (`DirectMobileHostSink::on_call_audio_uplink`), mobile STT (`DirectMobileHostSink::on_stt`),
//! and active mobile uplink peer teardown (`MicVoiceSense::clear_all_mobile_uplink_peers` +
//! `bootstrap.rs` `policy_revocation_task`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};
use wife_core::character::CHARACTER_SCHEMA_VERSION;
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::OutputBus;
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest, TurnRoute};
use wife_mind::policy::{CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority};
use wife_mobile::MobileHostSink;
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::drivers::wasapi_in::AudioCaptureSource;
use wife_services::models::traits::AsrEngine;
use wife_services::senses::inbound::{
    ExpressionSnapshot, InboundSenseSink, MobileAudioUplinkChunk, SpatialAudioMeta,
};
use wife_services::senses::mic_voice::{
    AsrBackend, MicVoiceConfig, MicVoiceEngines, MicVoiceSense, MobileUplinkStreamChunk,
};
use wife_services::senses::mobile::{DirectMobileHostSink, HostSnapshotMeta};
use wife_services::senses::world_state::LiveWorld;
use wife_services::senses::SenseSocket;

struct RecordingMicInboundSink {
    uplink_chunks: Mutex<Vec<MobileAudioUplinkChunk>>,
    stt_calls: AtomicUsize,
}

impl RecordingMicInboundSink {
    fn new() -> Self {
        Self {
            uplink_chunks: Mutex::new(Vec::new()),
            stt_calls: AtomicUsize::new(0),
        }
    }
}

impl InboundSenseSink for RecordingMicInboundSink {
    fn active_character_id(&self) -> String {
        "char_aoi".into()
    }

    fn character_info_snapshot(&self) -> Option<Value> {
        Some(json!({ "id": "char_aoi", "name": "Aoi" }))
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

    fn on_addon_turn(
        &self,
        _addon_id: &str,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Err((503, "capability_unavailable: addon_turn".into()))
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
        Ok(json!({ "ok": true }))
    }

    fn on_mobile_voice(
        &self,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }

    fn on_mobile_voiceprint(
        &self,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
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
        self.stt_calls.fetch_add(1, Ordering::AcqRel);
        Ok(json!({
            "master": true,
            "text": "hello from phone",
            "reason": "ok",
        }))
    }

    fn on_mobile_audio_uplink(&self, chunk: MobileAudioUplinkChunk) {
        self.uplink_chunks.lock().push(chunk);
    }
}

struct CountingStubAsr {
    calls: Arc<AtomicUsize>,
}

impl AsrEngine for CountingStubAsr {
    fn transcribe_pcm16k(&self, _pcm16k: &[f32]) -> Result<String> {
        self.calls.fetch_add(1, Ordering::AcqRel);
        Ok("should not fire".into())
    }
}

struct IdleStubCapture;

impl AudioCaptureSource for IdleStubCapture {
    fn sample_rate(&self) -> u32 {
        16_000
    }

    fn channels(&self) -> u16 {
        1
    }

    fn device_name(&self) -> &str {
        "stub-mic"
    }

    fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
        std::thread::sleep(Duration::from_millis(15));
        Ok(None)
    }

    fn stop(&mut self) {}
}

struct MinimalBrain;

impl BrainClient for MinimalBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_piece("ok");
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

#[test]
fn direct_mobile_host_sink_call_audio_uplink_enforces_mic_policy_and_allows_eof_teardown() {
    let inbound = Arc::new(RecordingMicInboundSink::new());
    let sink = DirectMobileHostSink::new();
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        None,
        None,
    );

    // 1. Policy unbound -> fail-closed on non-empty PCM, allow 0-byte EOF teardown.
    sink.on_call_audio_uplink("peer_a", 1, vec![10, 20, 30, 40]);
    assert!(
        inbound.uplink_chunks.lock().is_empty(),
        "non-empty PCM must be dropped when policy is unbound"
    );
    sink.on_call_audio_uplink("peer_a", 1, Vec::new());
    assert_eq!(
        inbound.uplink_chunks.lock().len(),
        1,
        "0-byte EOF teardown must still pass when policy is unbound"
    );
    assert!(inbound.uplink_chunks.lock()[0].pcm.is_empty());

    // 2. Bind policy with mic_enabled = false -> reject non-empty PCM, allow 0-byte EOF.
    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy {
            microphone_enabled: false,
            ..Default::default()
        },
        CharacterPolicyOverrides::default(),
    ));
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        None,
        Some(Arc::clone(&policy)),
    );
    sink.on_call_audio_uplink("peer_a", 2, vec![1, 2, 3, 4]);
    assert_eq!(
        inbound.uplink_chunks.lock().len(),
        1,
        "non-empty PCM must be rejected when mic_enabled is false"
    );
    sink.on_call_audio_uplink("peer_a", 2, Vec::new());
    assert_eq!(
        inbound.uplink_chunks.lock().len(),
        2,
        "0-byte EOF teardown must pass when mic_enabled is false"
    );
    assert!(inbound.uplink_chunks.lock()[1].pcm.is_empty());

    // 3. Enable mic_enabled = true -> non-empty PCM frames are accepted.
    policy.update_hardware(HardwareMasterPolicy {
        microphone_enabled: true,
        ..Default::default()
    });
    sink.on_call_audio_uplink("peer_a", 3, vec![5, 6, 7, 8]);
    assert_eq!(inbound.uplink_chunks.lock().len(), 3);
    assert_eq!(inbound.uplink_chunks.lock()[2].pcm, vec![5, 6, 7, 8]);
}

#[tokio::test]
async fn direct_mobile_host_sink_stt_enforces_mic_policy_fail_closed() {
    let inbound = Arc::new(RecordingMicInboundSink::new());
    let sink = DirectMobileHostSink::new();
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        None,
        None,
    );

    // 1. Unbound policy -> rejected without invoking inbound sink.
    let err_unbound = sink
        .on_stt("peer_b".into(), "char_aoi".into(), vec![0u8; 64])
        .await
        .expect_err("STT must fail closed when policy is unbound");
    assert!(err_unbound.to_string().contains("mic disabled"));
    assert_eq!(inbound.stt_calls.load(Ordering::Acquire), 0);

    // 2. Policy bound with mic_enabled = false -> rejected without invoking inbound sink.
    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy {
            microphone_enabled: false,
            ..Default::default()
        },
        CharacterPolicyOverrides::default(),
    ));
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        None,
        Some(Arc::clone(&policy)),
    );
    let err_revoked = sink
        .on_stt("peer_b".into(), "char_aoi".into(), vec![0u8; 64])
        .await
        .expect_err("STT must fail closed when mic_enabled is false");
    assert!(err_revoked.to_string().contains("mic disabled"));
    assert_eq!(inbound.stt_calls.load(Ordering::Acquire), 0);

    // 3. Policy enabled -> STT succeeds and reaches inbound sink.
    policy.update_hardware(HardwareMasterPolicy {
        microphone_enabled: true,
        ..Default::default()
    });
    let stt_ok = sink
        .on_stt("peer_b".into(), "char_aoi".into(), vec![0u8; 64])
        .await
        .expect("STT must succeed when mic_enabled is true");
    assert!(stt_ok.master);
    assert_eq!(stt_ok.text, "hello from phone");
    assert_eq!(inbound.stt_calls.load(Ordering::Acquire), 1);

    // 4. Revoking mic_enabled again immediately blocks subsequent STT calls.
    policy.update_hardware(HardwareMasterPolicy {
        microphone_enabled: false,
        ..Default::default()
    });
    let err_after_revoke = sink
        .on_stt("peer_b".into(), "char_aoi".into(), vec![0u8; 64])
        .await
        .expect_err("STT must fail closed immediately after mic revocation");
    assert!(err_after_revoke.to_string().contains("mic disabled"));
    assert_eq!(inbound.stt_calls.load(Ordering::Acquire), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mic_voice_clear_all_mobile_uplink_peers_aborts_active_calls_on_policy_revocation() {
    let world = Arc::new(LiveWorld::new());
    let asr_calls = Arc::new(AtomicUsize::new(0));
    let sense = Arc::new(MicVoiceSense::with_config(
        world,
        MicVoiceEngines {
            asr: Some(AsrBackend::Generic(Arc::new(CountingStubAsr {
                calls: Arc::clone(&asr_calls),
            }))),
            ..Default::default()
        },
        MicVoiceConfig {
            source_factory: Some(Arc::new(|_dev| Ok(Box::new(IdleStubCapture)))),
            ..Default::default()
        },
    ));
    sense.start().expect("start MicVoiceSense with stub ASR");

    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy {
            microphone_enabled: true,
            ..Default::default()
        },
        CharacterPolicyOverrides::default(),
    ));
    let mut rx = policy.subscribe();
    let sense_rev = Arc::clone(&sense);
    let rev_task = tokio::spawn(async move {
        while rx.changed().await.is_ok() {
            let eff = Arc::clone(&*rx.borrow_and_update());
            if !eff.preferences.mic_enabled {
                sense_rev.clear_all_mobile_uplink_peers();
            }
        }
    });

    // Push voiced 16 kHz frames for two separate mobile peers so both open live uplink streams.
    let loud_frame = vec![0.25f32; 512];
    sense.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 101,
        stream_id: 1,
        pcm_16k: loud_frame.clone(),
        route: TurnRoute::new("wife-mobile", "peer_101"),
        voiceprint_required: false,
        at: 100.0,
    });
    sense.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 202,
        stream_id: 2,
        pcm_16k: loud_frame,
        route: TurnRoute::new("wife-mobile", "peer_202"),
        voiceprint_required: false,
        at: 100.1,
    });

    let open_deadline = Instant::now() + Duration::from_secs(2);
    while sense.active_mobile_uplink_streams() < 2 && Instant::now() < open_deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        sense.active_mobile_uplink_streams(),
        2,
        "both mobile call uplink streams must be active before revocation"
    );

    // Revoking mic_enabled must immediately clear ALL active mobile uplink peers.
    policy.update_hardware(HardwareMasterPolicy {
        microphone_enabled: false,
        ..Default::default()
    });
    let clear_deadline = Instant::now() + Duration::from_secs(2);
    while sense.active_mobile_uplink_streams() > 0 && Instant::now() < clear_deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        sense.active_mobile_uplink_streams(),
        0,
        "policy revocation must clear all active mobile uplink peers"
    );

    // Late 0-byte EOF teardowns after ClearAllPeers must NOT trigger ASR transcription.
    for (pid, sid) in [(101u64, 1u64), (202u64, 2u64)] {
        sense.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
            peer_id: pid,
            stream_id: sid,
            pcm_16k: Vec::new(),
            route: TurnRoute::new("wife-mobile", "late_eof"),
            voiceprint_required: false,
            at: 101.0,
        });
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        asr_calls.load(Ordering::Acquire),
        0,
        "cleared mobile uplink buffers must never flush to ASR on late EOF"
    );

    rev_task.abort();
    sense.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrap_policy_revocation_task_enforces_mic_gate_on_mobile_sink_and_voice_gate() {
    let ws = wife_core::TestWorkspace::new("r6_bootstrap_mic_revocation");
    let home = AppHome::from_root(&ws.path());
    home.bootstrap().expect("bootstrap home");
    let char_dir = home.characters_dir().join("Wife");
    std::fs::create_dir_all(&char_dir).expect("create test character dir");
    let profile_path = char_dir.join("character_profile.json");
    let profile = json!({
        "schema_version": CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "runtime_persona": {
            "character_name": "Wife",
            "husband_address": "you"
        }
    });
    std::fs::write(
        &profile_path,
        serde_json::to_string_pretty(&profile).expect("serialize profile"),
    )
    .expect("write test character profile");
    let char_id = profile_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("Wife")
        .to_string();

    let mut cfg = WifeConfig::load(home.root(), None).expect("load config");
    cfg.values.insert("mobile_enabled".into(), json!(false));
    cfg.save().expect("save config");

    let bus = OutputBus::new();
    bus.start();
    let runtime = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: home.root().to_path_buf(),
            character_id: Some(char_id.clone()),
            brain_manifest: None,
            enable_tts: false,
            addon_port: 0,
            rt_handle: tokio::runtime::Handle::current(),
            output_bus: Some(bus.clone()),
        },
        Some(Arc::new(MinimalBrain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap runtime");

    // Before revocation: mic gate is true; on_stt passes policy gate and reaches ASR layer.
    let meta = HostSnapshotMeta {
        name: char_id.clone(),
        character: char_id.clone(),
        session_epoch: 1,
        awake: true,
        her_lang: "ja".into(),
        ui_lang: "en".into(),
        ..Default::default()
    };
    assert_eq!(
        runtime
            .host
            .mobile_direct_sink
            .build_host_snapshot(&meta)
            .sensory_gates
            .get("mic"),
        Some(&true)
    );
    let err_no_asr = runtime
        .host
        .mobile_direct_sink
        .on_stt("peer_live".into(), char_id.clone(), vec![0u8; 64])
        .await
        .expect_err("without ONNX ASR, request reaches ASR layer");
    assert!(
        err_no_asr.to_string().contains("ASR engine unavailable"),
        "expected ASR-unavailable error when mic_enabled=true, got: {err_no_asr:#}"
    );

    // Revoke mic_enabled via PolicyAuthority -> policy_revocation_task updates voice_in_gate,
    // clears active mobile uplink peers on mic_voice, and updates DirectMobileHostSink snapshot.
    let mut hw = runtime.policy_authority().snapshot().hardware.clone();
    hw.microphone_enabled = false;
    runtime.policy_authority().update_hardware(hw);

    let deadline = Instant::now() + Duration::from_secs(2);
    while runtime.session().voice_in_gate.read().can_capture_mic() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        !runtime.session().voice_in_gate.read().can_capture_mic(),
        "policy_revocation_task must revoke voice_in_gate"
    );
    assert_eq!(
        runtime
            .host
            .mobile_direct_sink
            .build_host_snapshot(&meta)
            .sensory_gates
            .get("mic"),
        Some(&false)
    );
    assert_eq!(runtime.session().mic_voice.active_mobile_uplink_streams(), 0);

    // After revocation, mobile STT fails closed at DirectMobileHostSink before touching ASR.
    let err_blocked = runtime
        .host
        .mobile_direct_sink
        .on_stt("peer_live".into(), char_id, vec![0u8; 64])
        .await
        .expect_err("mobile STT must fail closed after mic revocation");
    assert!(
        err_blocked.to_string().contains("mic disabled"),
        "expected policy block error after revocation, got: {err_blocked:#}"
    );

    runtime.stop();
    bus.stop();
}
