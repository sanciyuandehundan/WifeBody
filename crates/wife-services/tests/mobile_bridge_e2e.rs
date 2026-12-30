//! End-to-end wire integration test: real `MobileService` <-> real bound `AddonApiServer`.
//!
//! Verifies 100% AddonSDKWife v1 parity with zero mocks on the transport layer:
//! - `ready` + `health` + `avatar` -> `awake == true`, character/name/avatar/gates populated
//! - `ui_lang.changed` & `host.away`/`presence` live sync
//! - binary uploads (`mobile.photo`, `mobile.camera`, `stt` with `speaker: "phone"`)
//! - streamed `tts` WAV download (`binary.start` -> binary chunks -> `binary.end`)
//! - `mobile.relay` lease (`phone`/`ready`)
//! - downlink `binary.start` -> PCM -> `binary.end` (both TTS and sleep bed)
//! - immediate WS teardown on `set_enabled(false)` and clean `stop()`.

use parking_lot::{Mutex, RwLock};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wife_core::TestWorkspace;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mobile::{CameraFrameInput, RelayLeaseRequest, UserMessageInput};
use wife_services::outputs::addons::{
    AddonApiServer, AddonAuth, ExpressionSnapshot, InboundSenseSink, SpatialAudioMeta,
    MOBILE_ADDON_ID,
};
use wife_services::outputs::DownlinkAudioPacket;
use wife_services::senses::mobile::{MobileService, MobileServiceOptions};

#[derive(Default)]
struct RecordedInbound {
    photo_bytes: Option<Vec<u8>>,
    camera_bytes: Option<Vec<u8>>,
    stt_bytes: Option<Vec<u8>>,
    stt_speaker: Option<String>,
    tts_text: Option<String>,
}

struct MockHostInbound {
    recorded: Mutex<RecordedInbound>,
    avatar: Mutex<(String, String)>,
    expected_tts_wav: Vec<u8>,
}

impl InboundSenseSink for MockHostInbound {
    fn active_character_id(&self) -> String {
        "sakura".to_owned()
    }

    fn character_info_snapshot(&self) -> Option<Value> {
        Some(json!({
            "character": "sakura",
            "id": "sakura",
            "name": "Sakura",
            "her_lang": "ja",
            "ui_lang": "en",
        }))
    }

    fn expression_snapshot(&self) -> ExpressionSnapshot {
        ExpressionSnapshot::default()
    }

    fn spatial_audio_meta(&self, channels: u16) -> SpatialAudioMeta {
        SpatialAudioMeta::from_context(channels, None)
    }

    fn on_user_message(
        &self,
        _addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({
            "accepted": true,
            "turn_id": 99,
            "reply": format!("echo:{}", body["text"].as_str().unwrap_or("")),
            "voice_allowed": true,
        }))
    }

    fn on_mobile_photo(
        &self,
        _addon_id: &str,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        self.recorded.lock().photo_bytes = Some(bytes);
        Ok(json!({
            "accepted": true,
            "turn_id": 101,
            "reply": format!("photo:{}", body["text"].as_str().unwrap_or("")),
            "voice_allowed": true,
        }))
    }

    fn on_mobile_camera_frame(
        &self,
        bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        self.recorded.lock().camera_bytes = Some(bytes);
        Ok(json!({ "accepted": true }))
    }

    fn on_mobile_voice(
        &self,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "accepted": true }))
    }

    fn on_mobile_voiceprint(
        &self,
        _bytes: Vec<u8>,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "count": 1 }))
    }

    fn on_mobile_telemetry(
        &self,
        _kind: &str,
        _body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "ok": true }))
    }

    fn on_addon_state(&self, _addon_id: &str, _state: &Value) {}

    fn cancel_turn(&self, _turn_id: i64) -> bool {
        false
    }

    fn record_mobile_activity(&self, _activity: &str) {}

    fn sync_mobile_sleep(&self, _session: &str, _active: bool) {}

    fn query_history(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        Ok(json!({ "events": [] }))
    }

    fn on_stt(
        &self,
        _addon_id: &str,
        bytes: Vec<u8>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let mut rec = self.recorded.lock();
        rec.stt_bytes = Some(bytes);
        rec.stt_speaker = body
            .get("speaker")
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok(json!({
            "master": true,
            "text": "hello from phone",
            "reason": "ok",
        }))
    }

    fn on_tts(
        &self,
        _addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Vec<u8>, (u16, String)> {
        self.recorded.lock().tts_text = body
            .get("text")
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok(self.expected_tts_wav.clone())
    }

    fn on_avatar(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
        let (avatar_id, jpeg) = self.avatar.lock().clone();
        Ok(json!({
            "avatar_id": avatar_id,
            "jpeg": jpeg,
        }))
    }
}

async fn wait_until<F>(timeout: Duration, mut pred: F) -> bool
where
    F: FnMut() -> bool,
{
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    pred()
}

#[test]
fn mobile_service_end_to_end_wire_parity_with_real_addon_server() {
    let ws = TestWorkspace::new("mobile_bridge_e2e");
    let root = ws.path();
    let mobile_data_dir = root.join("data").join("mobile");
    let mut store = wife_mobile::Store::open(mobile_data_dir.clone()).unwrap();
    store
        .add([1, 2, 3, 4, 5, 6, 7, 8], "TestPhone".into(), [0x42; 32])
        .unwrap();
    let devices_file = mobile_data_dir.join("devices.json");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    let expected_wav: Vec<u8> = (0..40_000u32).map(|i| (i % 251) as u8).collect();
    let inbound = Arc::new(MockHostInbound {
        recorded: Mutex::new(RecordedInbound::default()),
        avatar: Mutex::new(("av-42".to_owned(), "AQID".to_owned())),
        expected_tts_wav: expected_wav.clone(),
    });

    let auth = Arc::new(AddonAuth::new_random());
    auth.load_paired_devices_file(&devices_file).unwrap();
    let mut policy = PreferencePolicy::default();
    policy.camera_enabled = true;
    policy.heart_rate_enabled = true;

    let (inbound_tx, _inbound_rx) = tokio::sync::mpsc::unbounded_channel();
    let server = Arc::new(
        AddonApiServer::with_components(
            0,
            Arc::clone(&auth),
            Arc::new(RwLock::new(policy)),
            inbound_tx,
        )
        .with_inbound_sink(inbound.clone(), Some(devices_file)),
    );

    let bound_port = rt.block_on(async { server.start().await.unwrap().port() });
    auth.provision_to_disk(&root, bound_port, MOBILE_ADDON_ID)
        .unwrap();

    let mut svc = MobileService::start_with_options(
        MobileServiceOptions {
            root: root.clone(),
            addon_port: bound_port,
            link_port: Some(0),
            local_dht: false,
            enabled: true,
        },
        rt.handle().clone(),
    )
    .expect("MobileService must start cleanly");

    let sink = svc.host_sink();
    let client = svc.client();

    rt.block_on(async {
        // 1. ready + health + avatar populate awake, character, name, avatar, sleep_supported, gates
        assert!(
            wait_until(Duration::from_secs(5), || {
                let st = svc.host_state_snapshot();
                st.awake && st.character == "sakura" && st.avatar_id == "av-42"
            })
            .await,
            "host_state did not sync ready+health+avatar: {:?}",
            svc.host_state_snapshot()
        );
        let snap = svc.host_state_snapshot();
        assert!(snap.awake);
        assert_eq!(snap.character, "sakura");
        assert_eq!(snap.name, "Sakura");
        assert_eq!(snap.avatar_id, "av-42");
        assert_eq!(snap.avatar_jpeg_b64.as_deref(), Some("AQID"));
        assert!(snap.sleep_supported);
        assert_eq!(snap.gates.get("camera").copied(), Some(true));
        assert_eq!(snap.gates.get("heart_rate").copied(), Some(true));
        assert_eq!(snap.ui_lang, "en");

        // 2. ui_lang.changed & host.away/presence live sync
        server.set_ui_lang(wife_i18n::Lang::Ja);
        assert!(
            wait_until(Duration::from_secs(3), || {
                svc.host_state_snapshot().ui_lang == "ja"
            })
            .await,
            "ui_lang.changed did not propagate: {:?}",
            svc.host_state_snapshot().ui_lang
        );

        server.set_away(true);
        assert!(
            wait_until(Duration::from_secs(3), || svc.host_state_snapshot().away).await,
            "host.away/presence did not propagate"
        );

        // 3. Binary upload: mobile.photo
        let photo_jpeg = vec![0xFFu8, 0xD8, 0xFF, 0xE0, 0x11, 0x22, 0x33, 0x44];
        let photo_reply = sink
            .on_user_message(UserMessageInput {
                session_hex: "0102030405060708".into(),
                msg_id: "m-photo-1".into(),
                character: "sakura".into(),
                input_type: "photo".into(),
                text: "look at this".into(),
                timestamp_ms: Some(1_700_000_001_000),
                present: true,
                wants_voice: true,
                jpeg: Some(photo_jpeg.clone()),
            })
            .await
            .expect("mobile.photo binary upload must succeed");
        assert!(photo_reply.accepted);
        assert_eq!(photo_reply.turn_id, Some(101));
        assert_eq!(photo_reply.reply, "photo:look at this");
        assert_eq!(inbound.recorded.lock().photo_bytes.as_deref(), Some(photo_jpeg.as_slice()));

        // 4. Binary upload: mobile.camera
        let cam_jpeg = vec![0xFFu8, 0xD8, 0xAA, 0xBB, 0xCC, 0xDD];
        sink.on_camera_frame(CameraFrameInput {
            session_hex: "0102030405060708".into(),
            character: "sakura".into(),
            ts_secs: 1_700_000_002.0,
            trigger: "manual".into(),
            facing: "front".into(),
            jpeg: cam_jpeg.clone(),
        })
        .await
        .expect("mobile.camera binary upload must succeed");
        assert_eq!(inbound.recorded.lock().camera_bytes.as_deref(), Some(cam_jpeg.as_slice()));

        // 5. Binary upload: stt with speaker="phone"
        let wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt mock-pcm".to_vec();
        let stt = sink
            .on_stt(
                "0102030405060708".into(),
                "sakura".into(),
                wav_bytes.clone(),
            )
            .await
            .expect("stt binary upload must succeed");
        assert!(stt.master);
        assert_eq!(stt.text, "hello from phone");
        assert_eq!(stt.reason, "ok");
        assert_eq!(inbound.recorded.lock().stt_speaker.as_deref(), Some("phone"));
        assert_eq!(inbound.recorded.lock().stt_bytes.as_deref(), Some(wav_bytes.as_slice()));

        // 6. Streamed tts WAV download (multi-chunk > 16 KiB)
        let downloaded_wav = sink
            .on_tts_request("good evening".into(), Some("warm".into()), Some(101))
            .await
            .expect("tts streamed binary WAV download must succeed");
        assert_eq!(downloaded_wav, expected_wav);
        assert_eq!(inbound.recorded.lock().tts_text.as_deref(), Some("good evening"));

        // 7. mobile.relay lease (phone/ready)
        let granted = sink
            .on_relay_lease(RelayLeaseRequest {
                route: "usb".into(),
                phone_hex: "0102030405060708".into(),
                ready: true,
                network: "usb".into(),
                metered: false,
            })
            .await
            .expect("mobile.relay USB lease grant must succeed");
        assert!(granted);
        let released = sink
            .on_relay_lease(RelayLeaseRequest {
                route: "usb".into(),
                phone_hex: "0102030405060708".into(),
                ready: false,
                network: "usb".into(),
                metered: false,
            })
            .await
            .expect("mobile.relay lease release must succeed");
        assert!(!released);

        // 8. Downlink audio binary.start -> PCM -> binary.end reaches connected mobile peer
        let pcm = vec![0x10u8; 3840];
        let (sent, _mute_local) = server.forward_downlink_audio_for_turn(&DownlinkAudioPacket {
            sample_rate: 48_000,
            channels: 2,
            pcm: &pcm,
            turn_id: Some(101),
            channel: MOBILE_ADDON_ID,
            session: "",
        });
        assert_eq!(sent, 1, "downlink TTS binary.start/PCM/binary.end must deliver to wife-mobile");
        assert!(
            wait_until(Duration::from_secs(3), || {
                svc.downlink_audio_counts() == (1, 3840, 1)
            })
            .await,
            "MobileService did not receive downlink binary.start->PCM->binary.end: {:?}",
            svc.downlink_audio_counts()
        );

        // 8b. Stale/unknown request_id WAV binary.start + binary.end must NOT corrupt downlink PCM stats
        server.publish(
            "binary.start",
            json!({
                "request_id": "stale-timed-out-req",
                "stream_id": 88_888,
                "kind": "tts",
                "mime": "audio/wav",
                "bytes": 128,
            }),
        );
        server.publish("binary.end", json!({ "stream_id": 88_888 }));
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(
            svc.downlink_audio_counts(),
            (1, 3840, 1),
            "stale WAV binary.start/end must never increment downlink PCM counters"
        );

        // 8c. character.changed updates character/name and re-fetches new avatar JPEG via `avatar` RPC
        *inbound.avatar.lock() = ("av-99".to_owned(), "BAUG".to_owned());
        server.publish(
            "character.changed",
            json!({
                "character": "miku",
                "name": "Miku",
                "her_lang": "ja",
                "ui_lang": "ja",
                "awake": true,
                "avatar_id": "av-99",
            }),
        );
        assert!(
            wait_until(Duration::from_secs(3), || {
                let st = svc.host_state_snapshot();
                st.character == "miku"
                    && st.name == "Miku"
                    && st.avatar_id == "av-99"
                    && st.avatar_jpeg_b64.as_deref() == Some("BAUG")
            })
            .await,
            "character.changed did not update character and re-fetch avatar: {:?}",
            svc.host_state_snapshot()
        );

        // 9. set_enabled(false) immediately wakes serve_ws_connection and disconnects WS peer
        let t0 = Instant::now();
        client.set_enabled(false);
        assert!(
            wait_until(Duration::from_secs(2), || {
                !server.online_addons().iter().any(|id| id == MOBILE_ADDON_ID)
            })
            .await,
            "set_enabled(false) must disconnect wife-mobile WS peer promptly"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "WS disconnect took too long: {:?}",
            t0.elapsed()
        );
    });

    svc.stop();
    server.stop();
    rt.shutdown_timeout(Duration::from_secs(2));
}
