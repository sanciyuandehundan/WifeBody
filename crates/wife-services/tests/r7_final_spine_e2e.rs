//! End-to-end verification tests for R7 Flaws 1-5:
//! 1. QSA L1 auto-pinning preserved & unchanged `set_his_language` is a strict no-op.
//! 2. Unenrolled owner never triggers `ThirdPersonAudio` & live voiceprint template sync.
//! 3. Disabled addon receives zero `ready` frame & live `on_policy_update` evicts peers cleanly.
//! 4. `PcAudioSense` loopback privacy gates enforce `blocked_processes` / private processes even when `system_audio_focus_only == false`.
//! 5. Single-source `mobile_enabled` defaults `true` & `HerPc` data dir is strictly per-character.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;
use wife_core::config::WifeConfig;
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent};
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
use wife_mind::policy::{HardwareMasterPolicy, PolicyAuthority, PreferencePolicy};
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::drivers::wasapi_in::{LoopbackMode, VoiceInputGate};
use wife_services::drivers::win32_window::ForegroundSnapshot;
use wife_services::models::speaker_campplus::SpeakerVerifier;
use wife_services::models::traits::{AsrEngine, SpeakerEmbedder};
use wife_services::outputs::addons::frame::{ADDON_PROTOCOL_VERSION, ADDON_WS_PATH};
use wife_services::outputs::addons::ws_server::AddonApiServer;
use wife_services::outputs::addons::InboundSenseSink;
use wife_services::senses::ambient::{
    AmbientSense, AmbientSenseConfig, AudioOrigin, DiarizationConfig, OnlineSpeakerDiarizer,
    SpeakerRole,
};
use wife_services::senses::inbound::{ExpressionSnapshot, SpatialAudioMeta};
use wife_services::senses::mic_voice::{
    AsrBackend, MicAmbientPacket, MicVoiceConfig, MicVoiceEngines, MicVoiceSense,
    MobileUplinkPcmRequest, SpeakerBackend,
};
use wife_services::senses::pc_audio::loopback_decision_for_window;
use wife_services::senses::world_state::{LiveWorld, SensoryPulse};

struct MinimalBrain;

impl BrainClient for MinimalBrain {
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
}

fn setup_two_char_workspace(tag: &str, cfg_value: Value) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "wife_r7_final_spine_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let home = AppHome::from_root(&root);
    home.bootstrap().expect("bootstrap home");
    let mut cfg = WifeConfig::load(&root, None).expect("load cfg");
    if let Value::Object(map) = cfg_value {
        for (k, v) in map {
            cfg.values.insert(k, v);
        }
    }
    for (id, name) in [("char_a", "Aoi"), ("char_b", "Hina")] {
        let dir = home.characters_dir().join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let profile = json!({
            "schema_version": wife_core::character::CHARACTER_SCHEMA_VERSION,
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
    }
    cfg.values.insert(
        "active_character_profile".into(),
        json!("data/characters/char_a/character_profile.json"),
    );
    cfg.save().expect("save cfg");
    root
}

#[cfg(not(cpu_only))]
#[test]
fn r7_flaw1_kernel_set_his_language_noop_and_reset_preserves_qsa_auto_pin() {
    use wife_i18n::Lang;
    use wife_infer::types::{ContextLayer, EmotionStateLink, VramMode};
    use wife_infer::w4m::{ActiveUnionPlan, TaskMaskTable};
    use wife_services::models::brain_qwen4::{BrainCore, WifeBrainKernel, DAILY_SLOT_CTX};
    use wife_services::models::native::NativeKernel;

    let plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja", "speech_ja")], None)
        .expect("union plan");
    let mut core = BrainCore::new("ja", VramMode::Daily, plan, EmotionStateLink::new(7.5));
    core.append_context_segment(ContextLayer::L5Sensory, &[10, 20, 30]);
    let kernel = WifeBrainKernel::from_core(core, DAILY_SLOT_CTX, None, Vec::new());
    let initial_his = NativeKernel::his_language(&kernel);

    assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);
    // Unchanged language call MUST be a strict no-op (zero stream/KV reset).
    NativeKernel::set_his_language(&kernel, initial_his).unwrap();
    assert_eq!(kernel.core().lock().stream.exact_token_count(), 3);
    assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);

    // Character session reset clears stream cleanly while preserving QSA_PIN_AUTO_SENTINEL.
    NativeKernel::reset_character_session(&kernel).unwrap();
    assert_eq!(kernel.core().lock().stream.exact_token_count(), 0);
    assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);

    // Switching language to a different his_lang also preserves QSA_PIN_AUTO_SENTINEL.
    let other_his = if initial_his == Lang::En {
        Lang::Zh
    } else {
        Lang::En
    };
    NativeKernel::set_his_language(&kernel, other_his).unwrap();
    assert_eq!(NativeKernel::his_language(&kernel), other_his);
    assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);
}

#[test]
fn r7_flaw2_unenrolled_diarizer_ambient_and_mic_voice_never_false_positive_third_person() {
    // 1. OnlineSpeakerDiarizer with empty templates MUST return Unknown and create 0 clusters.
    let mut diarizer = OnlineSpeakerDiarizer::new(DiarizationConfig::default(), Vec::new());
    let seg = diarizer.classify(&[1.0, 0.0, 0.0, 0.0], AudioOrigin::Mic, 1.5);
    assert_eq!(seg.role, SpeakerRole::Unknown);
    assert!(!seg.is_master);
    assert_eq!(diarizer.roommate_count(), 0);

    // 2. AmbientSense with empty master templates MUST NOT mark third_person_present or emit ThirdPersonAudio.
    let world = Arc::new(LiveWorld::new());
    let auth = Arc::new(PolicyAuthority::default());
    let mut pulse_rx = world.subscribe();
    let ambient = AmbientSense::with_config(Arc::clone(&world), None, AmbientSenseConfig::default())
        .with_policy(Arc::clone(&auth));
    let role_unenrolled = ambient.observe_speaker_embedding(&[1.0, 0.0, 0.0, 0.0], 1.5, 100.0);
    assert_eq!(role_unenrolled, SpeakerRole::Unknown);
    assert!(!world.third_person_present(100.5));
    assert!(pulse_rx.try_recv().is_err());

    // 3. Live template update enables master vs roommate separation cleanly.
    ambient.set_master_templates(vec![vec![1.0, 0.0, 0.0, 0.0]]);
    assert_eq!(
        ambient.observe_speaker_embedding(&[0.99, 0.05, 0.0, 0.0], 1.5, 101.0),
        SpeakerRole::Master
    );
    assert!(!world.third_person_present(101.5));

    let rm_role = ambient.observe_speaker_embedding(&[0.0, 1.0, 0.0, 0.0], 1.5, 102.0);
    assert_eq!(rm_role, SpeakerRole::Roommate(1));
    assert!(world.third_person_present(102.5));
    let mut saw_third_person = false;
    while let Ok(p) = pulse_rx.try_recv() {
        if matches!(p, SensoryPulse::ThirdPersonAudio { .. }) {
            saw_third_person = true;
        }
    }
    assert!(saw_third_person);

    // 4. Revoking ambient_audio_enabled blocks speaker embedding diarization at entry.
    let mut hw = HardwareMasterPolicy::default();
    hw.system_audio_enabled = false;
    let eff_off = auth.update_hardware(hw);
    ambient.on_policy_update(&eff_off);
    assert_eq!(
        ambient.observe_speaker_embedding(&[0.0, 0.0, 1.0, 0.0], 1.5, 500.0),
        SpeakerRole::Unknown
    );
    assert!(!world.third_person_present(500.5));

    // 5. MicVoiceSense with empty templates MUST NOT forward SpeakerEmbedding to ambient_sink.
    struct MockAsr;
    impl AsrEngine for MockAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
            Ok("hello world".into())
        }
    }
    struct MockSpeaker;
    impl SpeakerEmbedder for MockSpeaker {
        fn embed_speaker(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
            Ok(vec![1.0, 0.0, 0.0, 0.0])
        }
    }
    let forwarded_embeddings = Arc::new(AtomicUsize::new(0));
    let forwarded_c = Arc::clone(&forwarded_embeddings);
    let mic_world = Arc::new(LiveWorld::new());
    let mic = MicVoiceSense::with_config(
        Arc::clone(&mic_world),
        MicVoiceEngines {
            asr: Some(AsrBackend::Generic(Arc::new(MockAsr))),
            speaker: Some(SpeakerBackend::Generic(Arc::new(MockSpeaker))),
            ..MicVoiceEngines::default()
        },
        MicVoiceConfig {
            ambient_sink: Some(Arc::new(move |pkt| {
                if matches!(pkt, MicAmbientPacket::SpeakerEmbedding { .. }) {
                    forwarded_c.fetch_add(1, Ordering::AcqRel);
                }
            })),
            ..MicVoiceConfig::default()
        },
    );
    let text = mic
        .ingest_mobile_uplink_pcm(MobileUplinkPcmRequest {
            pcm_16k: vec![0.1; 16_000],
            route: wife_mind::brain::TurnRoute::desktop_only(),
            voiceprint_required: false,
            at: 200.0,
        })
        .unwrap();
    assert_eq!(text.as_deref(), Some("hello world"));
    assert_eq!(
        forwarded_embeddings.load(Ordering::Acquire),
        0,
        "unenrolled MicVoiceSense must never forward SpeakerEmbedding to ambient diarizer"
    );
}

struct RecordingAddonSink {
    disconnected: Mutex<Vec<String>>,
}

impl InboundSenseSink for RecordingAddonSink {
    fn active_character_id(&self) -> String {
        "char_a".into()
    }
    fn character_info_snapshot(&self) -> Option<Value> {
        Some(json!({ "id": "char_a", "name": "Aoi", "her_lang": "ja", "ui_lang": "en" }))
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
    fn on_mobile_voice(&self, _bytes: Vec<u8>, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_mobile_voiceprint(&self, _bytes: Vec<u8>, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_addon_state(&self, _addon_id: &str, _state: &Value) {}
    fn cancel_turn(&self, _turn_id: i64) -> bool {
        false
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
        Ok(json!({ "text": "" }))
    }
    fn on_see(
        &self,
        _addon_id: &str,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "text": "" }))
    }
    fn on_tts(&self, _addon_id: &str, _body: &Value) -> Result<Vec<u8>, (u16, String)> {
        Ok(Vec::new())
    }
    fn on_avatar(&self, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({}))
    }
    fn on_addon_events(
        &self,
        _addon_id: &str,
        _events: &[Value],
        _app_context: &Value,
    ) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_voice_bank(&self, _addon_id: &str, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "available": false }))
    }
    fn on_audio_result(&self, _addon_id: &str, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_context(&self, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "available": true }))
    }
    fn on_action_result(&self, _addon_id: &str, _body: &Value) -> Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }
    fn on_addon_disconnected(&self, addon_id: &str) {
        self.disconnected.lock().push(addon_id.to_string());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r7_flaw3_disabled_addon_receives_no_ready_and_policy_update_evicts_connected_peer() {
    let mut hw = HardwareMasterPolicy::default();
    hw.disabled_addons = vec!["banned-addon".into()];
    let policy = Arc::new(PolicyAuthority::new(hw, Default::default()));
    let bus = OutputBus::new();
    bus.start();
    let sink = Arc::new(RecordingAddonSink {
        disconnected: Mutex::new(Vec::new()),
    });
    let server = Arc::new(
        AddonApiServer::with_policy_authority(0, "loop-tok", Arc::clone(&policy))
            .with_output_bus(bus)
            .with_inbound_sink(Arc::clone(&sink) as Arc<dyn InboundSenseSink>, None),
    );
    server
        .auth()
        .register_addon_token("banned-addon", "ban-tok")
        .unwrap();
    server
        .auth()
        .register_addon_token("live-addon", "live-tok")
        .unwrap();
    let addr = server.start().await.expect("bind addon server");
    let url = format!("ws://{addr}{ADDON_WS_PATH}");

    // 1. Disabled addon over hello handshake (even with req_id) receives ZERO `ready` frame.
    let (mut banned_ws, _) = connect_async(&url).await.expect("connect");
    banned_ws
        .send(Message::Text(
            json!({
                "type": "hello",
                "id": "hello-1",
                "protocol_version": ADDON_PROTOCOL_VERSION,
                "addon_id": "banned-addon",
                "token": "ban-tok",
            })
            .to_string(),
        ))
        .await
        .unwrap();
    let first = tokio::time::timeout(Duration::from_secs(2), banned_ws.next())
        .await
        .expect("close frame timeout");
    match first {
        None | Some(Ok(Message::Close(_))) | Some(Err(_)) => {}
        Some(Ok(Message::Text(txt))) => {
            panic!("disabled addon must NEVER receive text/ready frame, got: {txt}")
        }
        Some(Ok(other)) => panic!("unexpected frame for disabled addon: {other:?}"),
    }

    // 2. Disabled addon over HTTP Bearer pre_id auth also receives ZERO `ready` frame.
    let mut req = url.clone().into_client_request().unwrap();
    req.headers_mut()
        .insert("authorization", "Bearer ban-tok".parse().unwrap());
    let (mut pre_ws, _) = connect_async(req).await.expect("connect pre_id");
    let first_pre = tokio::time::timeout(Duration::from_secs(2), pre_ws.next())
        .await
        .expect("pre_id close timeout");
    match first_pre {
        None | Some(Ok(Message::Close(_))) | Some(Err(_)) => {}
        Some(Ok(Message::Text(txt))) => {
            panic!("disabled pre_id addon must NEVER receive ready frame, got: {txt}")
        }
        Some(Ok(other)) => panic!("unexpected pre_id frame: {other:?}"),
    }

    // 3. Enabled addon connects, acquires ListenLease, hides desktop captions/transcripts,
    //    then gets immediately evicted when policy disables it!
    let (mut live_ws, _) = connect_async(&url).await.expect("connect live");
    live_ws
        .send(Message::Text(
            json!({
                "type": "hello",
                "protocol_version": ADDON_PROTOCOL_VERSION,
                "addon_id": "live-addon",
                "token": "live-tok",
            })
            .to_string(),
        ))
        .await
        .unwrap();
    let Message::Text(ready_txt) = live_ws.next().await.unwrap().unwrap() else {
        panic!("expected ready frame for enabled addon");
    };
    let ready_val: Value = serde_json::from_str(&ready_txt).unwrap();
    assert_eq!(ready_val["type"], "ready");

    live_ws
        .send(Message::Text(
            json!({
                "type": "request",
                "id": "sub-1",
                "method": "subscribe",
                "body": {
                    "hide_desktop_captions": true,
                    "hide_desktop_transcripts": true
                }
            })
            .to_string(),
        ))
        .await
        .unwrap();
    loop {
        let Message::Text(txt) = live_ws.next().await.unwrap().unwrap() else {
            continue;
        };
        let v: Value = serde_json::from_str(&txt).unwrap();
        if v.get("id").and_then(Value::as_str) == Some("sub-1") {
            assert_eq!(v["ok"], true);
            break;
        }
    }

    live_ws
        .send(Message::Text(
            json!({
                "type": "request",
                "id": "lis-1",
                "method": "listen",
                "body": { "connected": true, "listen": true, "has_target": true, "ttl_ms": 5000 }
            })
            .to_string(),
        ))
        .await
        .unwrap();
    loop {
        let Message::Text(txt) = live_ws.next().await.unwrap().unwrap() else {
            continue;
        };
        let v: Value = serde_json::from_str(&txt).unwrap();
        if v.get("id").and_then(Value::as_str) == Some("lis-1") {
            assert_eq!(v["body"]["granted"], true);
            break;
        }
    }
    assert!(server.listen().is_held());
    assert_eq!(server.desktop_presentation_flags(), (true, true));

    // Dynamically disable live-addon via PolicyAuthority + on_policy_update!
    let mut hw2 = policy.snapshot().hardware.clone();
    hw2.disabled_addons.push("live-addon".into());
    let eff = policy.update_hardware(hw2);
    server.on_policy_update(&eff);

    assert!(server.online_addons().is_empty());
    assert!(!server.listen().is_held(), "ListenLease must be released on eviction");
    assert_eq!(
        server.desktop_presentation_flags(),
        (false, false),
        "hide_desktop_* flags must clear on eviction"
    );
    assert!(
        sink.disconnected.lock().iter().any(|id| id == "live-addon"),
        "on_addon_disconnected must fire on eviction"
    );

    // Client stream must close promptly without receiving post-revocation events.
    let closed_frame = tokio::time::timeout(Duration::from_secs(2), live_ws.next())
        .await
        .expect("evicted peer must close promptly");
    assert!(
        matches!(closed_frame, None | Some(Ok(Message::Close(_))) | Some(Err(_))),
        "expected Close/EOF after eviction, got {closed_frame:?}"
    );
    server.stop();
}

#[test]
fn r7_flaw4_pc_audio_loopback_enforces_blocked_and_private_processes_when_focus_only_false() {
    let mut policy = PreferencePolicy::default();
    policy.ambient_audio_enabled = true;
    policy.system_audio_focus_only = false;
    policy.blocked_processes = vec!["keepassxc.exe".into(), "secret banking".into()];
    let gate = VoiceInputGate::from_policy(&policy);

    let blocked_proc = ForegroundSnapshot {
        pid: 4242,
        process: "KeePassXC.exe".into(),
        title: "Vault".into(),
        ..ForegroundSnapshot::default()
    };
    assert_eq!(
        loopback_decision_for_window(&policy, Some(&gate), &blocked_proc, 9999),
        (false, None),
        "blocked process MUST block loopback even when system_audio_focus_only == false"
    );

    let blocked_title = ForegroundSnapshot {
        pid: 4243,
        process: "chrome.exe".into(),
        title: "My Secret Banking Portal".into(),
        ..ForegroundSnapshot::default()
    };
    assert_eq!(
        loopback_decision_for_window(&policy, Some(&gate), &blocked_title, 9999),
        (false, None),
        "blocked window title MUST block loopback even when system_audio_focus_only == false"
    );

    let private_proc = ForegroundSnapshot {
        pid: 4244,
        process: "consent.exe".into(),
        title: "User Account Control".into(),
        ..ForegroundSnapshot::default()
    };
    assert_eq!(
        loopback_decision_for_window(&policy, Some(&gate), &private_proc, 9999),
        (false, None),
        "private OS process (consent.exe) MUST block loopback even when system_audio_focus_only == false"
    );

    let normal_proc = ForegroundSnapshot {
        pid: 5555,
        process: "vlc.exe".into(),
        title: "Movie".into(),
        ..ForegroundSnapshot::default()
    };
    let (allowed_all, cfg_all) =
        loopback_decision_for_window(&policy, Some(&gate), &normal_proc, 9999);
    assert!(allowed_all);
    assert_eq!(
        cfg_all.unwrap().mode,
        LoopbackMode::ExcludeProcessTree(9999)
    );

    policy.system_audio_focus_only = true;
    let (allowed_focus, cfg_focus) =
        loopback_decision_for_window(&policy, Some(&gate), &normal_proc, 9999);
    assert!(allowed_focus);
    assert_eq!(cfg_focus.unwrap().mode, LoopbackMode::IncludeProcessTree(5555));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn r7_flaw5_mobile_enabled_default_true_her_pc_per_character_and_voiceprint_sync() {
    // 1. PolicyAuthority defaults mobile_enabled to true.
    assert!(PolicyAuthority::default().snapshot().hardware.mobile_enabled);

    // 2. Omitting mobile_enabled from config starts MobileService by default AND scopes HerPc per character.
    let root = setup_two_char_workspace("flaw5_defaults", json!({}));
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
            output_bus: Some(bus.clone()),
        },
        Some(Arc::new(MinimalBrain) as Arc<dyn BrainClient>),
    )
    .expect("bootstrap_with_brain");

    assert!(
        rt.policy_authority().snapshot().hardware.mobile_enabled,
        "mobile_enabled must default to true via PolicyAuthority"
    );
    assert!(
        rt.mobile_enabled_active(),
        "MobileService must start by default when mobile_enabled is omitted"
    );

    let char_a_dir = rt.session().character.state_dir.join("her_pc");
    assert_eq!(rt.her_pc_dir(), char_a_dir);
    assert_ne!(rt.her_pc_dir(), rt.home().data_dir().join("her_pc"));

    // 3. Live voiceprint enrollment notification refreshes AmbientSense templates,
    //    and clear_voiceprint_templates clears AmbientSense immediately.
    let speaker_dir = &rt.host.asr_paths.speaker_dir;
    std::fs::create_dir_all(speaker_dir).unwrap();
    let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
    verifier
        .enroll_embedding(speaker_dir, "master", &[1.0, 0.0, 0.0, 0.0])
        .unwrap();
    bus.post(OutputEvent::Notify {
        notice: "voiceprint_enrolled".into(),
        payload: json!({ "kind": "voiceprint_enrolled", "sample_count": 1 }),
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let role = rt
            .session()
            .ambient_sense
            .observe_speaker_embedding(&[0.99, 0.05, 0.0, 0.0], 1.5, 10.0);
        if role == SpeakerRole::Master {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "AmbientSense did not refresh master templates on voiceprint_enrolled"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let removed = rt.clear_voiceprint_templates().unwrap();
    assert_eq!(removed, 1);
    assert_eq!(
        rt.session()
            .ambient_sense
            .observe_speaker_embedding(&[0.0, 1.0, 0.0, 0.0], 1.5, 20.0),
        SpeakerRole::Unknown,
        "clearing voiceprint templates must immediately clear AmbientSense diarizer templates"
    );

    // 4. Switching character isolates HerPc under Character B's state_dir/her_pc.
    rt.switch_character("char_b").expect("switch to char_b");
    let char_b_dir = rt.session().character.state_dir.join("her_pc");
    assert_eq!(rt.her_pc_dir(), char_b_dir);
    assert_ne!(char_a_dir, char_b_dir);
    assert!(Path::new(&char_b_dir)
        .to_string_lossy()
        .contains("char_b"));

    rt.stop();
    let _ = std::fs::remove_dir_all(&root);
}
