//! End-to-end in-process tests for Mobile-Direct (`DirectMobileHostSink` + `MobileSense` +
//! `PolicyAuthority` + origin-tagged `LiveFrame` preservation + `MobileRelayPolicy`).
//!
//! Strictly ZERO localhost WebSocket loopback hops.

use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::{json, Value};
use wife_core::config::SharedListenerHeadPose;
use wife_mind::policy::{CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority};
use wife_mind::slots::{EarbudStateKind, PhoneStateKind, SenseSlotId, SlotValue};
use wife_mobile::MobileHostSink;
use wife_services::models::rgb_frame::RgbFrame;
use wife_services::senses::camera::{CameraFrameInput, CameraSense, CameraSenseConfig};
use wife_services::senses::inbound::{ExpressionSnapshot, InboundSenseSink, SpatialAudioMeta};
use wife_services::senses::mobile::{
    DirectMobileHostSink, HostSnapshotMeta, MobileRelayPolicy, MobileSense, MobileTelemetryEvent,
};
use wife_services::senses::world_state::{EarbudObservation, FrameSource, LiveWorld};

struct RecordingInboundSink {
    user_messages: Mutex<Vec<(String, Value)>>,
    mobile_events: Mutex<Vec<(String, Value)>>,
}

impl RecordingInboundSink {
    fn new() -> Self {
        Self {
            user_messages: Mutex::new(Vec::new()),
            mobile_events: Mutex::new(Vec::new()),
        }
    }
}

impl InboundSenseSink for RecordingInboundSink {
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

    fn tts_ready(&self) -> bool {
        true
    }

    fn llm_ready(&self) -> bool {
        true
    }

    fn on_user_message(&self, addon_id: &str, body: &Value) -> Result<Value, (u16, String)> {
        self.user_messages
            .lock()
            .push((addon_id.to_string(), body.clone()));
        Ok(json!({
            "accepted": true,
            "turn_id": 42,
            "reply": "direct_in_process_reply",
            "played": "text",
            "emotion": "happy",
            "cancelled": false,
            "voice_allowed": true,
            "subtitle_unavailable": false,
        }))
    }

    fn on_addon_turn(&self, _addon_id: &str, _body: &Value) -> Result<Value, (u16, String)> {
        Err((403, "mobile must not route through addon turn".into()))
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

    fn on_mobile_telemetry(&self, kind: &str, body: &Value) -> Result<Value, (u16, String)> {
        self.mobile_events
            .lock()
            .push((kind.to_string(), body.clone()));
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
}

#[tokio::test]
async fn direct_mobile_host_sink_routes_in_process_and_publishes_versioned_policy_gates() {
    let world = Arc::new(LiveWorld::new());
    let head_pose = Arc::new(SharedListenerHeadPose::default());
    let mobile_sense = Arc::new(MobileSense::new(
        Arc::clone(&world),
        Some(Arc::clone(&head_pose)),
    ));
    let policy = Arc::new(PolicyAuthority::new(
        HardwareMasterPolicy {
            camera: true,
            microphone_enabled: true,
            heart_rate: true,
            health_sleep: true,
            motion_activity: true,
            device_state: true,
            location_enabled: false,
            ui_language: wife_i18n::Lang::Zh,
            ..Default::default()
        },
        CharacterPolicyOverrides::default(),
    ));
    let inbound = Arc::new(RecordingInboundSink::new());
    let sink = Arc::new(DirectMobileHostSink::new());
    sink.bind_session(
        Some(Arc::clone(&inbound) as Arc<dyn InboundSenseSink>),
        Some(Arc::clone(&mobile_sense)),
        Some(Arc::clone(&policy)),
    );

    // 1. Versioned HostStateSnapshot contains session_epoch, policy_version, her_lang, ui_lang, and all 7 mobile sensory_gates.
    let meta = HostSnapshotMeta {
        name: "Aoi".into(),
        character: "char_aoi".into(),
        session_epoch: 3,
        awake: true,
        away: false,
        avatar_id: "av1".into(),
        avatar_jpeg_b64: None,
        sleep_supported: true,
        her_lang: "ja".into(),
        ui_lang: "zh".into(),
    };
    let snap1 = sink.build_host_snapshot(&meta);
    assert_eq!(snap1.session_epoch, 3);
    assert_eq!(snap1.policy_version, 1);
    assert_eq!(snap1.her_lang, "ja");
    assert_eq!(snap1.ui_lang, "zh");
    assert_eq!(snap1.sensory_gates.get("camera"), Some(&true));
    assert_eq!(snap1.sensory_gates.get("mic"), Some(&true));
    assert_eq!(snap1.sensory_gates.get("heart_rate"), Some(&true));
    assert_eq!(snap1.sensory_gates.get("health_sleep"), Some(&true));
    assert_eq!(snap1.sensory_gates.get("motion_activity"), Some(&true));
    assert_eq!(snap1.sensory_gates.get("device_state"), Some(&true));
    assert_eq!(snap1.sensory_gates.get("location"), Some(&false));

    // Mutating PolicyAuthority immediately bumps policy_version & flips the gate.
    let mut hw2 = policy.snapshot().hardware.clone();
    hw2.camera = false;
    hw2.microphone_enabled = false;
    policy.update_hardware(hw2);
    let snap2 = sink.build_host_snapshot(&meta);
    assert_eq!(snap2.policy_version, 2);
    assert_eq!(snap2.sensory_gates.get("camera"), Some(&false));
    assert_eq!(snap2.sensory_gates.get("mic"), Some(&false));

    // 2. Direct in-process user message forwarding (zero localhost WS hop).
    let reply = sink
        .on_user_message(wife_mobile::UserMessageInput {
            session_hex: "deadbeef01".into(),
            msg_id: "m-1".into(),
            character: "char_aoi".into(),
            input_type: "text".into(),
            text: "heading home now".into(),
            timestamp_ms: Some(1_700_000_000_000),
            present: true,
            wants_voice: true,
            jpeg: None,
        })
        .await
        .expect("direct user message must succeed without any WebSocket");
    assert_eq!(reply.reply, "direct_in_process_reply");
    assert_eq!(inbound.user_messages.lock().len(), 1);
    assert_eq!(
        inbound.user_messages.lock()[0].1["verified_mobile"],
        json!(true)
    );

    // 3. Direct telemetry & head-pose forwarding updates SharedListenerHeadPose and InboundSenseSink.
    sink.on_head_pose("deadbeef01".into(), 15.0, -5.0, 2.0, 1000);
    let pose = head_pose.load();
    assert!(pose.is_some());
    assert!((pose.unwrap().yaw_deg - 15.0).abs() < 1e-3);
}

#[test]
fn mobile_disconnect_clears_mobile_frames_without_touching_desktop_webcam_and_ttl_expires_slots() {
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
            policy: Some(policy),
            frame_source: None,
            poll_interval: std::time::Duration::from_secs(5),
            is_busy: None,
            third_person_detector: None,
        },
    );

    // 1. Desktop webcam publishes a Desktop-origin frame.
    let desk_frame = Arc::new(RgbFrame::new(4, 4, vec![120u8; 4 * 4 * 3]).unwrap());
    let _ = camera_sense.observe_frame(CameraFrameInput::desktop(
        Arc::clone(&desk_frame),
        Some("desk scene".into()),
        false,
        100.0,
    ));
    assert!(world.live_frame(FrameSource::Camera, 101.0).is_some());

    // Disconnecting a mobile peer MUST NOT clear Desktop webcam frame!
    world.clear_mobile_peer_frames(999);
    assert!(
        world.live_frame(FrameSource::Camera, 102.0).is_some(),
        "mobile disconnect must NEVER wipe desktop webcam frame"
    );

    // 2. Mobile peer publishes a Mobile(77)-origin frame, then disconnects -> cleared!
    let mob_frame = Arc::new(RgbFrame::new(4, 4, vec![200u8; 4 * 4 * 3]).unwrap());
    let _ = camera_sense.observe_frame(CameraFrameInput::mobile(
        77,
        Arc::clone(&mob_frame),
        Some("street view".into()),
        105.0,
    ));
    assert!(world.live_frame(FrameSource::Camera, 106.0).is_some());
    mobile_sense.on_peer_disconnected(77);
    assert!(
        world.live_frame(FrameSource::Camera, 107.0).is_none(),
        "mobile peer disconnect must clear that peer's mobile frame"
    );

    // 3. PhonePowerFocus & Earbud expire cleanly after TTL elapses.
    mobile_sense.ingest(MobileTelemetryEvent::PhonePowerFocus {
        state: PhoneStateKind::Charging,
        at: 200.0,
    });
    mobile_sense.ingest(MobileTelemetryEvent::Earbud(EarbudObservation {
        left_in_ear: true,
        right_in_ear: true,
        connected: true,
        at: 200.0,
    }));
    assert!(matches!(
        world.get_sense_value(SenseSlotId::PhonePowerFocus, 205.0),
        Some(SlotValue::PhonePowerFocus(PhoneStateKind::Charging))
    ));
    assert!(matches!(
        world.get_sense_value(SenseSlotId::Earbud, 205.0),
        Some(SlotValue::Earbud(
            EarbudStateKind::Connected | EarbudStateKind::JustConnected
        ))
    ));
    assert!(mobile_sense.expire_stale_slots(200.0 + 3600.0, 180.0));
    assert!(world
        .get_sense_value(SenseSlotId::PhonePowerFocus, 200.0 + 3600.0)
        .is_none());
    assert!(world
        .get_sense_value(SenseSlotId::Earbud, 200.0 + 3600.0)
        .is_none());
}

#[test]
fn mobile_relay_policy_honors_wifi_bluetooth_usb_and_metered_without_usb_hardcode() {
    let default_pol = MobileRelayPolicy::default();
    assert!(default_pol.allows("usb", false));
    assert!(default_pol.allows("wifi", false));
    assert!(default_pol.allows("bluetooth", false));
    assert!(!default_pol.allows("cellular", true));
    assert!(!default_pol.allows("wifi", true));

    let allow_cell = MobileRelayPolicy {
        allow_cellular: true,
        ..default_pol
    };
    assert!(allow_cell.allows("cellular", true));

    let usb_only = MobileRelayPolicy {
        allow_usb: true,
        allow_wifi: false,
        allow_bluetooth: false,
        allow_cellular: false,
    };
    assert!(usb_only.allows("usb", false));
    assert!(!usb_only.allows("wifi", false));
    assert!(!usb_only.allows("bluetooth", false));
}
