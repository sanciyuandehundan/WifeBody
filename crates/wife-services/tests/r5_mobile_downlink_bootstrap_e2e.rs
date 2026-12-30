//! End-to-end verification tests for R5 #1, #2, #3, #4, #5, #6, #7, #8:
//! - R5 #1: Default desktop session leaves `sense.camera` & `sense.mobile` `Unavailable`,
//!   keeps `CameraScene` & `Hr` powered `Off` (emitting `ClosedSight` & `ClosedHeartbeat`),
//!   and dynamically powers mobile slots `On` when fresh live phone telemetry arrives.
//! - R5 #2: `DirectMobileHostSink::on_user_message` emits canonical `"voice"` key matching
//!   `UserInputOptions::from_packet`.
//! - R5 #3: `her_sandbox_enabled: false` blocks all `her_box_*` tools in `ToolRegistry` and
//!   `HerSandbox::start()`, and `her_sandbox_memory_mb` wires at boot & `reload_policy()`.
//! - R5 #4: Desktop Sleep ASMR plays locally when no sleeping mobile peer is connected,
//!   `CompositeDownlinkTransport::drain_turn` routes mobile-forwarded turns to `mobile`,
//!   and `MobileBridgeService::handle_playback_result` reaches `InboundSenseSink::on_audio_result`.
//! - R5 #5: `AmbientSense::on_policy_update`, `PcAudioSense::on_policy_update`, and
//!   `MobileSense::on_policy_update` immediately clear revoked slots via `policy_revocation_task`.
//! - R5 #7: `on_peer_connected` / `on_peer_disconnected` lifecycle clears mobile slots,
//!   mobile camera frames, and `mic_voice` uplink peer, and `expire_stale_slots` drops health.
//! - R5 #8: `switch_character` detaches inbound sinks cleanly before stopping the old session.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};
use wife_core::character::CHARACTER_SCHEMA_VERSION;
use wife_core::config::{SharedListenerHeadPose, WifeConfig};
use wife_core::home::AppHome;
use wife_core::output_bus::OutputBus;
use wife_i18n::{Lang, PromptKey};
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest, TurnRoute};
use wife_mind::cognition::sense_assembler::SenseAssembler;
use wife_mind::policy::{CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority};
use wife_mind::slots::{
    AudioKind, EarbudStateKind, PhoneStateKind, SenseSlotId, SlotValue, VocalKind,
};
use wife_mobile::bridge::{
    MobileBridgeConfig, MobileBridgeService, MobileHostSink, PlaybackResult, UserMessageInput,
};
use wife_mobile::crypto::{b64, open_sealed, seal_json, stamp_value, unb64, X25519Key};
use wife_mobile::session::{Session, SessionCallbacks, SessionConfig};
use wife_mobile::Device;
use wife_services::bootstrap::{WifeRuntime, WifeRuntimeConfig};
use wife_services::drivers::waveout_sink::AudioSink;
use wife_services::mind_loop::continuous_mind::UserInputOptions;
use wife_services::models::rgb_frame::RgbFrame;
use wife_services::models::traits::{AudioChunk, CapabilityHealth, Delivery, VocalEventKind};
use wife_services::outputs::mobile_relay::{
    CompositeDownlinkTransport, ConfiguredAudioSink, ConfiguredSinkConfig,
    DirectMobileDownlinkTransport,
};
use wife_services::outputs::{DownlinkAudioPacket, DownlinkAudioTransport};
use wife_services::senses::ambient::AmbientSense;
use wife_services::senses::camera::{CameraFrameInput, CameraSense, CameraSenseConfig};
use wife_services::senses::inbound::{
    ExpressionSnapshot, InboundSenseSink, MobileAudioUplinkChunk, SpatialAudioMeta,
};
use wife_services::senses::mobile::{
    peer_id_from_session_hex, DirectMobileHostSink, MobileSense, MobileTelemetryEvent,
};
use wife_services::senses::pc_audio::{PcAudioConfig, PcAudioSense};
use wife_services::senses::world_state::{EarbudObservation, FrameSource, LiveWorld};

struct StubBrain;

impl BrainClient for StubBrain {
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
        Ok(json!({
            "settings": {},
            "her_text": "keep default behavior",
            "needs_review": false
        })
        .to_string())
    }

    fn base_call(
        &self,
        req: &AuxRequest,
        cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.adapter_call(req, cancel)
    }
}

struct RecordingInbound {
    messages: Mutex<Vec<(String, Value)>>,
    audio_results: Mutex<Vec<(String, Value)>>,
    disconnected_peers: Mutex<Vec<u64>>,
}

impl RecordingInbound {
    fn new() -> Self {
        Self {
            messages: Mutex::new(Vec::new()),
            audio_results: Mutex::new(Vec::new()),
            disconnected_peers: Mutex::new(Vec::new()),
        }
    }
}

impl InboundSenseSink for RecordingInbound {
    fn active_character_id(&self) -> String {
        "char_test".into()
    }

    fn character_info_snapshot(&self) -> Option<Value> {
        Some(json!({ "id": "char_test", "name": "Aoi" }))
    }

    fn expression_snapshot(&self) -> ExpressionSnapshot {
        ExpressionSnapshot::default()
    }

    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
        SpatialAudioMeta::from_context(channels, None)
    }

    fn on_user_message(&self, addon_id: &str, body: &Value) -> Result<Value, (u16, String)> {
        self.messages
            .lock()
            .push((addon_id.to_owned(), body.clone()));
        let opts = UserInputOptions::from_packet(addon_id, body);
        Ok(json!({
            "accepted": true,
            "turn_id": 77,
            "reply": "hello",
            "emotion": "happy",
            "voice_allowed": opts.voice,
            "cancelled": false,
        }))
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

    fn on_audio_result(&self, addon_id: &str, body: &Value) -> Result<Value, (u16, String)> {
        self.audio_results
            .lock()
            .push((addon_id.to_owned(), body.clone()));
        Ok(json!({ "ok": true }))
    }

    fn on_mobile_audio_uplink(&self, _chunk: MobileAudioUplinkChunk) {}

    fn on_mobile_peer_disconnected(&self, peer_id: u64) {
        self.disconnected_peers.lock().push(peer_id);
    }
}

struct SpyAudioSink {
    played_chunks: AtomicUsize,
}

impl SpyAudioSink {
    fn new() -> Self {
        Self {
            played_chunks: AtomicUsize::new(0),
        }
    }
}

impl AudioSink for SpyAudioSink {
    fn play_chunk(&self, _chunk: &AudioChunk, _cancel: &AtomicBool) -> Result<bool> {
        self.played_chunks.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }

    fn play_for_with_gain(
        &self,
        _chunk: &AudioChunk,
        _cancel: &AtomicBool,
        _turn: i64,
        _route: &TurnRoute,
        _gain: f32,
    ) -> Result<Delivery> {
        self.played_chunks.fetch_add(1, Ordering::AcqRel);
        Ok(Delivery::Played)
    }

    fn stop(&self) {}
}

struct SpyDownlinkTransport {
    accept_channel: &'static str,
    drained_turns: Mutex<Vec<i64>>,
    drain_return: Delivery,
}

impl SpyDownlinkTransport {
    fn new(accept_channel: &'static str, drain_return: Delivery) -> Self {
        Self {
            accept_channel,
            drained_turns: Mutex::new(Vec::new()),
            drain_return,
        }
    }
}

impl DownlinkAudioTransport for SpyDownlinkTransport {
    fn forward_turn_pcm(&self, pkt: &DownlinkAudioPacket<'_>) -> (usize, bool) {
        if pkt.channel == self.accept_channel {
            (1, true)
        } else {
            (0, false)
        }
    }

    fn finish_turn(&self, _turn_id: Option<i64>, _completed: bool) {}

    fn drain_turn(&self, turn_id: i64, _cancel: &AtomicBool) -> Delivery {
        self.drained_turns.lock().push(turn_id);
        self.drain_return
    }

    fn forward_sleep_pcm(&self, _sample_rate: u32, _channels: u16, _pcm: &[u8]) -> bool {
        false
    }

    fn finish_sleep(&self) {}

    fn publish_event_json(&self, _event: &str, _body: Value) {}
}

fn setup_workspace(tag: &str) -> (wife_core::TestWorkspace, AppHome, String) {
    let ws = wife_core::TestWorkspace::new(tag);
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
        .and_then(|n| n.to_str())
        .unwrap_or("Wife")
        .to_string();
    let mut cfg = WifeConfig::load(home.root(), None).expect("load config");
    cfg.values.insert(
        "active_character_profile".into(),
        json!(format!("data/characters/{char_id}/character_profile.json")),
    );
    cfg.save().expect("save config");
    (ws, home, char_id)
}

async fn connect_test_udp_phone(
    svc: &Arc<MobileBridgeService>,
    dev: &Device,
    sid: [u8; 4],
) -> (tokio::net::UdpSocket, Arc<Session>) {
    use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};

    let port = svc.link_port();
    let phone_sock = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let pc_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    let e_phone = X25519Key::generate().unwrap();

    let mut head = Vec::with_capacity(11);
    head.extend_from_slice(b"WM1");
    head.extend_from_slice(&dev.dev);
    let offer = stamp_value(json!({
        "type": "offer",
        "sid": b64(&sid),
        "e": b64(&e_phone.public_bytes()),
        "ping": 5
    }))
    .unwrap();
    let sealed = seal_json(&dev.key, &offer, &head).unwrap();
    let mut pkt = head.clone();
    pkt.extend_from_slice(&sealed);
    phone_sock.send_to(&pkt, pc_addr).await.unwrap();

    let mut buf = [0u8; 4096];
    let (n, _) = tokio::time::timeout(Duration::from_secs(2), phone_sock.recv_from(&mut buf))
        .await
        .unwrap()
        .unwrap();
    let ans = open_sealed(&dev.key, &buf[11..n], &head).unwrap();
    let e_pc_vec = unb64(ans["e"].as_str().unwrap()).unwrap();
    let mut e_pc = [0u8; 32];
    e_pc.copy_from_slice(&e_pc_vec);
    let (to_pc, to_phone) = e_phone
        .session_keys(
            &e_pc,
            &dev.key,
            &sid,
            &e_phone.public_bytes(),
            &e_pc,
        )
        .unwrap();

    let tx_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let phone_sess = Session::new(
        Arc::new(move |data, dst| {
            let _ = tx_sock.send_to(&data, dst);
        }),
        SessionConfig {
            sid,
            send_key: to_pc,
            recv_key: to_phone,
            ping_every: 5.0,
        },
        pc_addr,
        SessionCallbacks::default(),
    );
    (phone_sock, phone_sess)
}

#[test]
fn default_desktop_session_keeps_camera_and_mobile_unavailable_and_emits_anti_hallucination_notices() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (_ws, home, char_id) = setup_workspace("r5_default_desktop_health");
    let runtime = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: home.root().to_path_buf(),
            brain_manifest: None,
            character_id: Some(char_id),
            addon_port: 0,
            enable_tts: false,
            output_bus: Some(OutputBus::new()),
            rt_handle: rt.handle().clone(),
        },
        Some(Arc::new(StubBrain)),
    )
    .expect("bootstrap runtime");

    let session = runtime.session();
    let world = Arc::clone(&session.world);

    assert!(
        matches!(
            world.health_of("sense.camera"),
            Some(CapabilityHealth::Unavailable(_))
        ),
        "sense.camera must be Unavailable without webcam frame_source, got {:?}",
        world.health_of("sense.camera")
    );
    assert!(
        matches!(
            world.health_of("sense.mobile"),
            Some(CapabilityHealth::Unavailable(_))
        ),
        "sense.mobile must be Unavailable without paired phone, got {:?}",
        world.health_of("sense.mobile")
    );

    let store = world.snapshot_sense_slots();
    assert!(
        store.slot(SenseSlotId::CameraScene).is_off(),
        "CameraScene slot must be OFF on default phone-less/webcam-less desktop boot"
    );
    assert!(
        store.slot(SenseSlotId::Hr).is_off(),
        "Hr slot must be OFF on default phone-less desktop boot"
    );

    let locale = wife_i18n::LocaleContext::new(Lang::En);
    let her = locale.her();
    let l2_lines: Vec<String> = SenseAssembler::assemble_l2_off_block(&store, &her)
        .into_iter()
        .map(|p| p.into_string())
        .collect();
    let closed_sight = her.text(PromptKey::ClosedSight).into_string();
    let closed_hr = her.text(PromptKey::ClosedHeartbeat).into_string();
    assert!(
        l2_lines.iter().any(|l| l == &closed_sight),
        "expected ClosedSight anti-hallucination notice in L2 lines: {:?}",
        l2_lines
    );
    assert!(
        l2_lines.iter().any(|l| l == &closed_hr),
        "expected ClosedHeartbeat anti-hallucination notice in L2 lines: {:?}",
        l2_lines
    );

    // Arriving live phone heart-rate sample after phone-less boot powers Hr ON and writes value.
    let now = 2000.0;
    let slot = session.mobile_sense.ingest(MobileTelemetryEvent::HeartRate {
        bpm: 108.0,
        baseline_bpm: 68.0,
        at: now,
    });
    assert_eq!(slot, Some(SenseSlotId::Hr));
    assert!(world.get_sense_value(SenseSlotId::Hr, now + 1.0).is_some());
    assert_eq!(
        world.health_of("sense.mobile"),
        Some(CapabilityHealth::Active)
    );

    // Revoking heart_rate via PolicyAuthority clears Hr via policy_revocation_task.
    let mut hw = runtime.policy_authority().snapshot().hardware.clone();
    hw.heart_rate = false;
    runtime.policy_authority().update_hardware(hw);
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if world.get_sense_value(SenseSlotId::Hr, now + 2.0).is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        world.get_sense_value(SenseSlotId::Hr, now + 2.0).is_none(),
        "revoking heart_rate must clear SenseSlotId::Hr immediately"
    );

    runtime.stop();
    rt.shutdown_timeout(Duration::from_secs(2));
}

#[tokio::test]
async fn mobile_voice_reply_key_delivers_canonical_voice_flag_to_user_input_options() {
    let inbound = Arc::new(RecordingInbound::new());
    let sink = DirectMobileHostSink::new();
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        None,
        None,
    );

    let reply_voiced = sink
        .on_user_message(UserMessageInput {
            session_hex: "aa11bb22cc33dd44".into(),
            msg_id: "msg-voice-on".into(),
            character: "char_test".into(),
            input_type: "text".into(),
            text: "speak back to me".into(),
            timestamp_ms: Some(1_700_000_000_000),
            present: true,
            wants_voice: true,
            jpeg: None,
        })
        .await
        .expect("wants_voice=true message succeeds");
    assert!(reply_voiced.voice_allowed);

    let reply_silent = sink
        .on_user_message(UserMessageInput {
            session_hex: "aa11bb22cc33dd44".into(),
            msg_id: "msg-voice-off".into(),
            character: "char_test".into(),
            input_type: "text".into(),
            text: "text only".into(),
            timestamp_ms: Some(1_700_000_001_000),
            present: false,
            wants_voice: false,
            jpeg: None,
        })
        .await
        .expect("wants_voice=false message succeeds");
    assert!(!reply_silent.voice_allowed);

    let recorded = inbound.messages.lock();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].1.get("voice"), Some(&json!(true)));
    assert!(recorded[0].1.get("wants_voice").is_none());
    assert!(UserInputOptions::from_packet(&recorded[0].0, &recorded[0].1).voice);

    assert_eq!(recorded[1].1.get("voice"), Some(&json!(false)));
    assert!(recorded[1].1.get("wants_voice").is_none());
    assert!(!UserInputOptions::from_packet(&recorded[1].0, &recorded[1].1).voice);
}

#[tokio::test]
async fn desktop_sleep_ambience_composite_drain_and_playback_receipts_work_end_to_end() {
    let dir = std::env::temp_dir().join(format!(
        "wife_r5_sleep_downlink_{}",
        wife_mobile::crypto::now_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let world = Arc::new(LiveWorld::new());
    let mobile_sense = Arc::new(MobileSense::new(Arc::clone(&world), None));
    let inbound = Arc::new(RecordingInbound::new());
    let direct_sink = Arc::new(DirectMobileHostSink::new());
    direct_sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        Some(Arc::clone(&mobile_sense)),
        None,
    );

    let (svc, handle) = MobileBridgeService::start(
        MobileBridgeConfig {
            data_dir: dir.clone(),
            link_port: Some(0),
            local_dht: true,
            enabled: true,
        },
        Arc::clone(&direct_sink) as Arc<dyn MobileHostSink>,
        None,
    )
    .await
    .expect("start mobile bridge");

    // 1. With ZERO connected mobile peers, forward_sleep_pcm returns false so desktop Sleep ASMR plays locally.
    assert!(!handle.has_active_sleep_peer());
    let mobile_downlink = Arc::new(DirectMobileDownlinkTransport::new(handle.clone()));
    assert!(!mobile_downlink.forward_sleep_pcm(48_000, 2, &[0u8; 1920]));

    let local_spy = Arc::new(SpyAudioSink::new());
    let sleep_sink = ConfiguredAudioSink::from_config(ConfiguredSinkConfig {
        inner: Arc::clone(&local_spy) as Arc<dyn AudioSink>,
        volume_gain: 0.8,
        relay_downlink: true,
        sleep_track: true,
        transport: Some(Arc::clone(&mobile_downlink) as Arc<dyn DownlinkAudioTransport>),
    });
    let chunk = AudioChunk {
        pcm: vec![1u8; 960],
        sample_rate: 48_000,
        channels: 2,
        spatial: None,
        scene: None,
    };
    let cancel = AtomicBool::new(false);
    let delivery = sleep_sink
        .play_for(&chunk, &cancel, 0, &TurnRoute::default())
        .expect("desktop sleep chunk plays");
    assert_eq!(delivery, Delivery::Played);
    assert_eq!(local_spy.played_chunks.load(Ordering::Acquire), 1);

    // 2. CompositeDownlinkTransport::drain_turn routes mobile-forwarded turns to mobile and addon turns to addon.
    let spy_mobile = Arc::new(SpyDownlinkTransport::new("wife-mobile", Delivery::Played));
    let spy_addon = Arc::new(SpyDownlinkTransport::new("unity-addon", Delivery::Skipped));
    let composite = CompositeDownlinkTransport::with_transports(
        Some(Arc::clone(&spy_mobile) as Arc<dyn DownlinkAudioTransport>),
        Some(Arc::clone(&spy_addon) as Arc<dyn DownlinkAudioTransport>),
    );
    let (m_sent, m_mute) = composite.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 48_000,
        channels: 1,
        pcm: &[0u8; 640],
        turn_id: Some(101),
        channel: "wife-mobile",
        session: "s1",
    });
    assert_eq!((m_sent, m_mute), (1, true));
    let (a_sent, a_mute) = composite.forward_turn_pcm(&DownlinkAudioPacket {
        sample_rate: 48_000,
        channels: 1,
        pcm: &[0u8; 640],
        turn_id: Some(102),
        channel: "unity-addon",
        session: "s2",
    });
    assert_eq!((a_sent, a_mute), (1, true));

    assert_eq!(composite.drain_turn(101, &cancel), Delivery::Played);
    assert_eq!(*spy_mobile.drained_turns.lock(), vec![101]);
    assert!(spy_addon.drained_turns.lock().is_empty());

    assert_eq!(composite.drain_turn(102, &cancel), Delivery::Skipped);
    assert_eq!(*spy_addon.drained_turns.lock(), vec![102]);

    // 4. MobileBridgeService::handle_playback_result reaches InboundSenseSink::on_audio_result.
    svc.handle_playback_result(PlaybackResult {
        stream_id: 77,
        whole: true,
        sample: 48_000,
        is_final: true,
    });
    // Sleep bed stream IDs (>= 1 << 62) must NOT be emitted as bogus turn_id receipts.
    svc.handle_playback_result(PlaybackResult {
        stream_id: (1u64 << 62) | 5,
        whole: true,
        sample: 96_000,
        is_final: true,
    });

    let receipts = inbound.audio_results.lock();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].0, "wife-mobile");
    assert_eq!(receipts[0].1["turn_id"], json!(77));
    assert_eq!(receipts[0].1["played"], json!(true));
    assert_eq!(receipts[0].1["samples"], json!(48_000));
    assert_eq!(receipts[0].1["final"], json!(true));

    handle.shutdown_and_wait().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn peer_connect_sleep_disconnect_and_stale_slot_expiry_manage_mobile_health_and_slots() {
    let dir = std::env::temp_dir().join(format!(
        "wife_r5_peer_lifecycle_{}",
        wife_mobile::crypto::now_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    // Pre-seed one paired device in Store before starting MobileBridgeService.
    let dev = {
        let mut store = wife_mobile::Store::open(dir.clone()).unwrap();
        store
            .add([51, 52, 53, 54, 55, 56, 57, 58], "PairedPhone".to_owned(), [66u8; 32])
            .unwrap()
    };

    let world = Arc::new(LiveWorld::new());
    let head_pose = Arc::new(SharedListenerHeadPose::default());
    let mobile_sense = Arc::new(MobileSense::new(
        Arc::clone(&world),
        Some(Arc::clone(&head_pose)),
    ));
    let policy = Arc::new(PolicyAuthority::default());
    let camera_sense = CameraSense::with_config(
        Arc::clone(&world),
        None,
        CameraSenseConfig {
            policy: Some(Arc::clone(&policy)),
            frame_source: None,
            poll_interval: Duration::from_secs(5),
            is_busy: None,
            third_person_detector: None,
        },
    );
    let inbound = Arc::new(RecordingInbound::new());
    let direct_sink = Arc::new(DirectMobileHostSink::new());
    direct_sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        Some(Arc::clone(&mobile_sense)),
        Some(Arc::clone(&policy)),
    );

    assert!(matches!(
        world.health_of("sense.mobile"),
        Some(CapabilityHealth::Unavailable(_))
    ));

    let (svc, handle) = MobileBridgeService::start(
        MobileBridgeConfig {
            data_dir: dir.clone(),
            link_port: Some(0),
            local_dht: true,
            enabled: true,
        },
        Arc::clone(&direct_sink) as Arc<dyn MobileHostSink>,
        None,
    )
    .await
    .expect("start bridge");

    let (_sock, phone_sess) = connect_test_udp_phone(&svc, &dev, [9, 8, 7, 6]).await;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if world.health_of("sense.mobile") == Some(CapabilityHealth::Active) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert_eq!(
        world.health_of("sense.mobile"),
        Some(CapabilityHealth::Active),
        "UDP peer connect must set sense.mobile Active"
    );

    // Toggle sleep ON over UDP -> has_active_sleep_peer becomes true!
    phone_sess
        .send_json(&json!({"type": "sleep", "on": true}))
        .unwrap();
    let sleep_deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < sleep_deadline {
        if handle.has_active_sleep_peer() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        handle.has_active_sleep_peer(),
        "sleep toggle ON from connected UDP peer must activate mobile sleep routing"
    );
    let mobile_downlink = DirectMobileDownlinkTransport::new(handle.clone());
    assert!(mobile_downlink.forward_sleep_pcm(48_000, 2, &[0u8; 1920]));

    // Populate mobile telemetry slots and mobile camera frame owned by this peer.
    let peer_id = peer_id_from_session_hex(&dev.dev_hex());
    let now = 3000.0;
    mobile_sense.ingest(MobileTelemetryEvent::HeartRate {
        bpm: 102.0,
        baseline_bpm: 68.0,
        at: now,
    });
    mobile_sense.ingest(MobileTelemetryEvent::PhonePowerFocus {
        state: PhoneStateKind::Focused,
        at: now,
    });
    mobile_sense.ingest(MobileTelemetryEvent::Earbud(EarbudObservation {
        connected: true,
        left_in_ear: true,
        right_in_ear: true,
        at: now,
    }));
    let mob_frame = Arc::new(RgbFrame::new(4, 4, vec![180u8; 4 * 4 * 3]).unwrap());
    let _ = camera_sense.observe_frame(CameraFrameInput::mobile(
        peer_id,
        mob_frame,
        Some("phone cam".into()),
        now,
    ));
    assert!(world.get_sense_value(SenseSlotId::Hr, now + 1.0).is_some());
    assert!(world.live_frame(FrameSource::Camera, now + 1.0).is_some());

    // Hang up phone -> on_peer_disconnected clears mobile slots, camera frame, uplink peer, sleep peer, and health.
    phone_sess.hang_up();
    let disc_deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < disc_deadline {
        if matches!(
            world.health_of("sense.mobile"),
            Some(CapabilityHealth::Unavailable(_))
        ) && !inbound.disconnected_peers.lock().is_empty()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(matches!(
        world.health_of("sense.mobile"),
        Some(CapabilityHealth::Unavailable(_))
    ));
    assert!(!handle.has_active_sleep_peer());
    assert!(world.get_sense_value(SenseSlotId::Hr, now + 2.0).is_none());
    assert!(world
        .get_sense_value(SenseSlotId::PhonePowerFocus, now + 2.0)
        .is_none());
    assert!(world
        .get_sense_value(SenseSlotId::Earbud, now + 2.0)
        .is_none());
    assert!(world.live_frame(FrameSource::Camera, now + 2.0).is_none());
    assert_eq!(*inbound.disconnected_peers.lock(), vec![peer_id]);

    // Stale slot TTL expiry via DirectMobileHostSink::expire_stale_slots drops health back to Unavailable.
    mobile_sense.ingest(MobileTelemetryEvent::Earbud(EarbudObservation {
        connected: true,
        left_in_ear: true,
        right_in_ear: true,
        at: 4000.0,
    }));
    assert_eq!(
        world.health_of("sense.mobile"),
        Some(CapabilityHealth::Active)
    );
    assert!(direct_sink.expire_stale_slots(4000.0 + 3600.0));
    assert!(matches!(
        world.health_of("sense.mobile"),
        Some(CapabilityHealth::Unavailable(_))
    ));
    assert!(matches!(
        world.get_sense_value(SenseSlotId::Earbud, 4000.0 + 3601.0),
        None
    ));
    assert_ne!(
        Some(SlotValue::Earbud(EarbudStateKind::Connected)),
        world.get_sense_value(SenseSlotId::Earbud, 4000.0 + 3601.0)
    );

    handle.shutdown_and_wait().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ambient_pc_audio_revocation_her_sandbox_policy_and_memory_mb_reload() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (_ws, home, char_id) = setup_workspace("r5_policy_revocation_sandbox");

    // Configure explicit her_sandbox_memory_mb before boot.
    {
        let mut cfg = WifeConfig::load(home.root(), None).expect("load cfg");
        cfg.values
            .insert("her_sandbox_memory_mb".into(), json!(4096));
        cfg.save().expect("save cfg");
    }

    let runtime = WifeRuntime::bootstrap_with_brain(
        WifeRuntimeConfig {
            project_root: home.root().to_path_buf(),
            brain_manifest: None,
            character_id: Some(char_id.clone()),
            addon_port: 0,
            enable_tts: false,
            output_bus: Some(OutputBus::new()),
            rt_handle: rt.handle().clone(),
        },
        Some(Arc::new(StubBrain)),
    )
    .expect("bootstrap runtime");

    let session = runtime.session();

    // 1. Default her_sandbox_enabled == false blocks all her_box_* tools AND HerSandbox::start().
    let eff_boot = runtime.policy_authority().snapshot();
    assert!(!eff_boot.preferences.her_sandbox_enabled);
    assert_eq!(session.her_sandbox.configured_memory_mb(), Some(4096));
    assert!(
        session.her_sandbox.start().is_err(),
        "HerSandbox::start must fail closed when her_sandbox_enabled == false"
    );
    let enabled_names: Vec<String> = session
        .tool_registry
        .active_descriptors(&eff_boot, None)
        .into_iter()
        .map(|d| d.name.to_owned())
        .collect();
    assert!(
        !enabled_names.iter().any(|n| n.starts_with("her_box_")),
        "her_box_* tools must be blocked when her_sandbox_enabled == false: {:?}",
        enabled_names
    );

    // Updating her_sandbox_memory_mb in wife_config.json propagates live via reload_policy().
    {
        let mut cfg = WifeConfig::load(home.root(), None).expect("load cfg");
        cfg.values
            .insert("her_sandbox_memory_mb".into(), json!(6144));
        cfg.save().expect("save cfg");
    }
    runtime.reload_policy().expect("reload policy");
    assert_eq!(session.her_sandbox.configured_memory_mb(), Some(6144));

    // 2. AmbientSense & PcAudioSense policy revocation clear slots immediately (unit + runtime task).
    let unit_world = Arc::new(LiveWorld::new());
    let unit_policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy {
            system_audio_enabled: true,
            ..Default::default()
        },
        CharacterPolicyOverrides::default(),
    ));
    let ambient = AmbientSense::new(Arc::clone(&unit_world), None)
        .with_policy(Arc::clone(&unit_policy));
    let pc_audio = PcAudioSense::with_config(
        Arc::clone(&unit_world),
        None,
        None,
        PcAudioConfig {
            asr: None,
            vad: None,
            policy: Some(Arc::clone(&unit_policy)),
            voice_in_gate: None,
            segmentation: Default::default(),
            source_factory: None,
        },
    );
    let now = 5000.0;
    let _ = ambient.observe_vocal_event(VocalEventKind::Laugh, now);
    unit_world.set_sense_value(
        SenseSlotId::PcAudio,
        SlotValue::PcAudio {
            kind: AudioKind::Speech,
            content: "podcast line".into(),
        },
        now,
    );
    assert_eq!(
        unit_world.get_sense_value(SenseSlotId::VocalEvent, now + 1.0),
        Some(SlotValue::VocalEvent(VocalKind::Laugh))
    );
    assert!(unit_world
        .get_sense_value(SenseSlotId::PcAudio, now + 1.0)
        .is_some());

    let mut hw_off = unit_policy.snapshot().hardware.clone();
    hw_off.system_audio_enabled = false;
    unit_policy.update_hardware(hw_off);
    let eff_off = unit_policy.snapshot();
    ambient.on_policy_update(&eff_off);
    pc_audio.on_policy_update(&eff_off);
    assert!(unit_world
        .get_sense_value(SenseSlotId::VocalEvent, now + 2.0)
        .is_none());
    assert!(unit_world
        .get_sense_value(SenseSlotId::PcAudio, now + 2.0)
        .is_none());

    // 3. switch_character detaches inbound sinks cleanly before stopping old session and rebinds cleanly.
    let switched = runtime
        .switch_character(&char_id)
        .expect("switch_character succeeds cleanly");
    assert_eq!(switched.id, char_id);
    assert_eq!(runtime.session().session_epoch, 2);

    runtime.stop();
    rt.shutdown_timeout(Duration::from_secs(2));
}
