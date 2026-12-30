//! Phone bridge state machine, `MobileHostSink` trait, and in-process `MobileBridgeHandle`.

use crate::bt_pan;
use crate::crypto::{now_ms, now_secs_f64, unb64};
use crate::link::{qr_matrix, Link, LinkCallbacks};
use crate::mail_beacon::{encode_here_uri, infer_imap_host, BeaconHere, MAIL_PRESETS};
use crate::relay::{
    PathKind, Relay, RelayBoxFuture, RelayCaptureFactory, RelayHostCallbacks, RelayLeaseRequest,
};
use crate::relay_wire::{BleWire, UsbWire};
use crate::session::{Session, SessionDataCallbacks};
use crate::store::{item_id, make_device_summary, Device, MailConfig, Outbox, Store};
use crate::voice::{decode_his_recording, encode_her_wav, encode_wav_mono_s16, MicIn, VoiceOut, MIC_RATE};
use anyhow::{anyhow, bail, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Weak};
use tokio::sync::{mpsc, oneshot, watch};

pub const BLE_RETURN_AWAY_SECS: f64 = 900.0;
pub const BLE_RETURN_COOLDOWN_SECS: f64 = 300.0;
pub const MAX_TEXT_CHARS: usize = 8000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostStateSnapshot {
    pub name: String,
    pub character: String,
    pub session_epoch: u64,
    pub policy_version: u64,
    pub awake: bool,
    pub away: bool,
    pub avatar_id: String,
    pub avatar_jpeg_b64: Option<String>,
    pub sleep_supported: bool,
    pub sensory_gates: HashMap<String, bool>,
    pub her_lang: String,
    pub ui_lang: String,
}

impl Default for HostStateSnapshot {
    fn default() -> Self {
        let mut sensory_gates = HashMap::new();
        for k in [
            "camera",
            "heart_rate",
            "health_sleep",
            "motion_activity",
            "device_state",
            "location",
            "mic",
        ] {
            sensory_gates.insert(k.to_owned(), false);
        }
        Self {
            name: String::new(),
            character: String::new(),
            session_epoch: 0,
            policy_version: 0,
            awake: false,
            away: false,
            avatar_id: String::new(),
            avatar_jpeg_b64: None,
            sleep_supported: false,
            sensory_gates,
            her_lang: "ja".to_owned(),
            ui_lang: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct UserMessageInput {
    pub session_hex: String,
    pub msg_id: String,
    pub character: String,
    pub input_type: String,
    pub text: String,
    pub timestamp_ms: Option<i64>,
    pub present: bool,
    pub wants_voice: bool,
    pub jpeg: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Default)]
pub struct UserMessageReply {
    pub accepted: bool,
    pub turn_id: Option<i64>,
    pub reply: String,
    pub emotion: Option<String>,
    pub voice_allowed: bool,
    pub cancelled: bool,
    pub sleep_active: Option<bool>,
}

#[derive(Debug, Clone, Default)]
pub struct SttResult {
    pub master: bool,
    pub text: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct CameraFrameInput {
    pub session_hex: String,
    pub character: String,
    pub ts_secs: f64,
    pub trigger: String,
    pub facing: String,
    pub jpeg: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioEndpointInfo {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaybackResult {
    pub stream_id: u64,
    pub whole: bool,
    pub sample: u64,
    pub is_final: bool,
}

/// Host integration trait implemented by `wife-services` (zero localhost HTTP/WS hop!).
pub trait MobileHostSink: Send + Sync {
    fn on_user_message<'a>(&'a self, input: UserMessageInput) -> RelayBoxFuture<'a, Result<UserMessageReply>>;
    fn on_stt<'a>(&'a self, session_hex: String, character: String, wav_bytes: Vec<u8>) -> RelayBoxFuture<'a, Result<SttResult>>;
    fn on_camera_frame<'a>(&'a self, frame: CameraFrameInput) -> RelayBoxFuture<'a, Result<()>>;
    fn on_call_audio_uplink(&self, session_hex: &str, stream_id: u32, pcm_16k_mono_le: Vec<u8>);
    fn on_telemetry(&self, session_hex: String, kind: &'static str, payload: Value) -> RelayBoxFuture<'_, Result<Value>>;
    fn on_head_pose(&self, session_hex: String, yaw_deg: f32, pitch_deg: f32, roll_deg: f32, ts_ms: u64);
    fn on_sleep_toggle<'a>(&'a self, session_hex: String, on: bool) -> RelayBoxFuture<'a, Result<Value>>;
    fn on_relay_lease<'a>(&'a self, req: RelayLeaseRequest) -> RelayBoxFuture<'a, Result<bool>>;
    fn on_tts_request<'a>(&'a self, text: String, emotion: Option<String>, turn_id: Option<i64>) -> RelayBoxFuture<'a, Result<Vec<u8>>>;
    fn on_peer_connected(&self, _session_hex: &str) {}
    fn on_peer_disconnected(&self, _session_hex: &str) {}
    fn on_playback_result(&self, _result: PlaybackResult) {}
    fn list_audio_endpoints(&self) -> Vec<AudioEndpointInfo> {
        Vec::new()
    }
    fn autostart_enabled(&self) -> bool {
        false
    }
    fn set_autostart(&self, _enabled: bool) -> Result<()> {
        Ok(())
    }
    fn on_paired_devices_changed(&self, _devices: Vec<Device>) {}
}

struct PhoneState {
    device: Device,
    outbox: Outbox,
    usb: Option<Arc<UsbWire>>,
    session: Option<Arc<Session>>,
    bluetooth: Option<Arc<BleWire>>,
    supports_mail: bool,
    pending_mail_sync: bool,
    app: String,
    sleep: bool,
    voice_replies: bool,
    device_state: bool,
    avatar_id: Option<String>,
    ble_waiting: Option<String>,
    ble_disconnected_at: Option<f64>,
    ble_return_reported_at: f64,
    active_ids: HashSet<String>,
    peer_linked: bool,
}

impl PhoneState {
    fn usb_connected(&self) -> bool {
        self.usb
            .as_ref()
            .is_some_and(|w| !w.is_closed() && w.session_messages)
    }

    fn wireless(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| !s.is_closed() && s.stats().pkg > 0)
    }

    fn ble_connected(&self) -> bool {
        self.bluetooth.as_ref().is_some_and(|w| !w.is_closed())
    }

    fn connected(&self) -> bool {
        self.usb_connected() || self.wireless() || self.ble_connected()
    }

    fn has_any_link(&self) -> bool {
        self.usb_connected()
            || self.session.as_ref().is_some_and(|s| !s.is_closed())
            || self.ble_connected()
    }

    fn doing_label(&self) -> &'static str {
        if self.usb_connected() {
            "USB"
        } else if self.wireless() {
            "Wi-Fi"
        } else if self.ble_connected() {
            "BLE"
        } else {
            "idle"
        }
    }

    /// Strict transport priority: USB > Wireless > BLE.
    fn send(&self, msg: &Value) -> bool {
        if let Some(ref usb) = self.usb {
            if !usb.is_closed() && usb.session_messages && usb.send_message_json(msg) {
                return true;
            }
        }
        if let Some(ref sess) = self.session {
            if !sess.is_closed() && (sess.stats().pkg > 0 || !self.ble_connected()) {
                return sess.send_json(msg).is_ok();
            }
        }
        if let Some(ref ble) = self.bluetooth {
            if !ble.is_closed() {
                return ble.send_message_json(msg);
            }
        }
        false
    }
}

struct ActiveCall {
    dev: [u8; 8],
    near: bool,
    voice: Arc<VoiceOut>,
    mic: Mutex<MicIn>,
    stream_id: u32,
    voice_task: tokio::task::JoinHandle<()>,
}

struct ActiveBed {
    dev: [u8; 8],
    voice: Arc<VoiceOut>,
    task: Option<tokio::task::JoinHandle<()>>,
    bed_stream: Option<u64>,
}

struct UplinkItemCtx {
    dev: [u8; 8],
    dev_hex: String,
    host_name: String,
    host_char: String,
    msg_id: String,
    msg: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioTarget {
    Relay,
    Call,
    Bed,
}

struct BridgeState {
    host: HostStateSnapshot,
    phones: HashMap<[u8; 8], PhoneState>,
    bt_pan_protected: Option<bool>,
    mail_note: String,
    call: Option<ActiveCall>,
    bed: Option<ActiveBed>,
    audio_targets: HashMap<u64, AudioTarget>,
    enabled: bool,
}

enum BridgeCmd {
    Status(oneshot::Sender<Result<Value>>),
    PairBegin(oneshot::Sender<Result<Value>>),
    PairCancel(oneshot::Sender<Result<Value>>),
    DeviceForget(String, oneshot::Sender<Result<Value>>),
    DeviceHereUri(String, oneshot::Sender<Result<Value>>),
    UpdateSettings(Value, oneshot::Sender<Result<Value>>),
    SetPanGuard(bool, oneshot::Sender<Result<Value>>),
    SaveMail(Value, oneshot::Sender<Result<Value>>),
    ClearMail(oneshot::Sender<Result<Value>>),
    SetEnabled(bool),
    PushHostState(HostStateSnapshot),
    PushReplyDelta {
        turn: i64,
        text: String,
        character: String,
        follow_beat: bool,
    },
    PushReplyFinal {
        turn: i64,
        text: String,
        character: String,
        voiced: bool,
    },
    PushReplyCancel {
        turn: i64,
    },
    PushAudioStart {
        stream_id: u64,
        sample_rate: u32,
        channels: usize,
        is_bed: bool,
        bed_share: f32,
    },
    PushAudioChunk {
        stream_id: u64,
        pcm: Vec<u8>,
    },
    PushAudioEnd {
        stream_id: u64,
        whole: bool,
    },
    Shutdown,
}

/// Async in-process handle matching all 9 `MobilePanel` calls + downlink host notifications.
#[derive(Clone)]
pub struct MobileBridgeHandle {
    tx: mpsc::Sender<BridgeCmd>,
    shutdown_tx: Arc<watch::Sender<bool>>,
    done_rx: watch::Receiver<bool>,
    service: Weak<MobileBridgeService>,
}

impl MobileBridgeHandle {
    async fn call<F>(&self, build: F) -> Result<Value>
    where
        F: FnOnce(oneshot::Sender<Result<Value>>) -> BridgeCmd,
    {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(build(tx))
            .await
            .map_err(|_| anyhow!("mobile bridge stopped"))?;
        rx.await.map_err(|_| anyhow!("mobile bridge dropped reply"))?
    }

    pub async fn status(&self) -> Result<Value> {
        self.call(BridgeCmd::Status).await
    }

    pub async fn pair_begin(&self) -> Result<Value> {
        self.call(BridgeCmd::PairBegin).await
    }

    pub async fn pair_cancel(&self) -> Result<Value> {
        self.call(BridgeCmd::PairCancel).await
    }

    pub async fn device_forget(&self, dev: &str) -> Result<Value> {
        let d = dev.to_owned();
        self.call(|tx| BridgeCmd::DeviceForget(d, tx)).await
    }

    pub async fn device_here_uri(&self, dev: &str) -> Result<Value> {
        let d = dev.to_owned();
        self.call(|tx| BridgeCmd::DeviceHereUri(d, tx)).await
    }

    pub async fn update_settings(&self, values: Value) -> Result<Value> {
        self.call(|tx| BridgeCmd::UpdateSettings(values, tx)).await
    }

    pub async fn set_pan_guard(&self, enabled: bool) -> Result<Value> {
        self.call(|tx| BridgeCmd::SetPanGuard(enabled, tx)).await
    }

    pub async fn save_mail(&self, config: Value) -> Result<Value> {
        self.call(|tx| BridgeCmd::SaveMail(config, tx)).await
    }

    pub async fn clear_mail(&self) -> Result<Value> {
        self.call(BridgeCmd::ClearMail).await
    }

    pub fn set_enabled(&self, enabled: bool) {
        let _ = self.tx.try_send(BridgeCmd::SetEnabled(enabled));
    }

    pub fn push_host_state(&self, snapshot: HostStateSnapshot) {
        let _ = self.tx.try_send(BridgeCmd::PushHostState(snapshot));
    }

    pub fn push_reply_delta(&self, turn: i64, text: String, character: String, follow_beat: bool) {
        let _ = self.tx.try_send(BridgeCmd::PushReplyDelta {
            turn,
            text,
            character,
            follow_beat,
        });
    }

    pub fn push_reply_final(&self, turn: i64, text: String, character: String, voiced: bool) {
        let _ = self.tx.try_send(BridgeCmd::PushReplyFinal {
            turn,
            text,
            character,
            voiced,
        });
    }

    pub fn push_reply_cancel(&self, turn: i64) {
        let _ = self.tx.try_send(BridgeCmd::PushReplyCancel { turn });
    }

    pub fn push_audio_start(
        &self,
        stream_id: u64,
        sample_rate: u32,
        channels: usize,
        is_bed: bool,
        bed_share: f32,
    ) {
        let _ = self.tx.try_send(BridgeCmd::PushAudioStart {
            stream_id,
            sample_rate,
            channels,
            is_bed,
            bed_share,
        });
    }

    pub fn push_audio_chunk(&self, stream_id: u64, pcm: Vec<u8>) {
        let _ = self
            .tx
            .try_send(BridgeCmd::PushAudioChunk { stream_id, pcm });
    }

    pub fn push_audio_end(&self, stream_id: u64, whole: bool) {
        let _ = self
            .tx
            .try_send(BridgeCmd::PushAudioEnd { stream_id, whole });
    }

    pub fn has_active_sleep_peer(&self) -> bool {
        self.service
            .upgrade()
            .is_some_and(|svc| svc.has_active_sleep_peer())
    }

    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.tx.try_send(BridgeCmd::Shutdown);
    }

    pub async fn shutdown_and_wait(&self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.tx.try_send(BridgeCmd::Shutdown);
        let mut done = self.done_rx.clone();
        while !*done.borrow() {
            if done.changed().await.is_err() {
                break;
            }
        }
    }
}

pub struct MobileBridgeService {
    data_dir: PathBuf,
    store: Arc<Mutex<Store>>,
    sink: Arc<dyn MobileHostSink>,
    link: Mutex<Option<Arc<Link>>>,
    relay: Mutex<Option<Arc<Relay>>>,
    state: Mutex<BridgeState>,
}

struct RelayCallbacksAdapter {
    service: Arc<MobileBridgeService>,
}

impl RelayHostCallbacks for RelayCallbacksAdapter {
    fn on_usb_chat(&self, wire: Arc<UsbWire>, connected: bool) {
        self.service.handle_usb_chat(wire, connected);
    }

    fn on_ble_chat(&self, wire: Arc<BleWire>, connected: bool) {
        self.service.handle_ble_chat(wire, connected);
    }

    fn on_wire_message(&self, dev: [u8; 8], kind: PathKind, message: Value) {
        self.service.handle_phone_message(dev, message, kind);
    }

    fn on_head_pose(&self, dev: [u8; 8], payload: Value) {
        self.service.forward_head_pose(dev, &payload);
    }

    fn on_relay_lease<'a>(&'a self, req: RelayLeaseRequest) -> RelayBoxFuture<'a, Result<bool>> {
        self.service.sink.on_relay_lease(req)
    }

    fn on_sleep_request<'a>(&'a self, dev_hex: String, on: bool) -> RelayBoxFuture<'a, bool> {
        Box::pin(async move {
            self.service
                .sink
                .on_sleep_toggle(dev_hex, on)
                .await
                .ok()
                .and_then(|v| v.get("active").and_then(Value::as_bool))
                .unwrap_or(false)
        })
    }

    fn on_playback_result(&self, stream_id: u64, whole: bool, sample: u64, is_final: bool) {
        self.service.handle_playback_result(PlaybackResult {
            stream_id,
            whole,
            sample,
            is_final,
        });
    }
}

pub struct MobileBridgeConfig {
    pub data_dir: PathBuf,
    pub link_port: Option<u16>,
    pub local_dht: bool,
    pub enabled: bool,
}

impl MobileBridgeService {
    pub async fn start(
        cfg: MobileBridgeConfig,
        sink: Arc<dyn MobileHostSink>,
        capture_factory: Option<Arc<dyn RelayCaptureFactory>>,
    ) -> Result<(Arc<Self>, MobileBridgeHandle)> {
        let store = Arc::new(Mutex::new(Store::open(cfg.data_dir.clone())?));
        let initial_devices: Vec<Device> = store.lock().devices.values().cloned().collect();

        let service = Arc::new(Self {
            data_dir: cfg.data_dir.clone(),
            store: Arc::clone(&store),
            sink: Arc::clone(&sink),
            link: Mutex::new(None),
            relay: Mutex::new(None),
            state: Mutex::new(BridgeState {
                host: HostStateSnapshot::default(),
                phones: HashMap::new(),
                bt_pan_protected: None,
                mail_note: String::new(),
                call: None,
                bed: None,
                audio_targets: HashMap::new(),
                enabled: cfg.enabled,
            }),
        });

        for dev in &initial_devices {
            service.ensure_phone(dev);
        }
        sink.on_paired_devices_changed(initial_devices.clone());

        let relay = Relay::new(
            Arc::clone(&store),
            capture_factory,
            Arc::new(RelayCallbacksAdapter {
                service: Arc::clone(&service),
            }),
        );
        *service.relay.lock() = Some(Arc::clone(&relay));

        let svc_sess = Arc::clone(&service);
        let svc_end = Arc::clone(&service);
        let svc_pair = Arc::clone(&service);
        let svc_here = Arc::clone(&service);
        let svc_pan = Arc::clone(&service);
        let svc_mail = Arc::clone(&service);

        let link = Link::new(
            Arc::clone(&store),
            cfg.link_port,
            cfg.local_dht,
            LinkCallbacks {
                on_session: Some(Arc::new(move |sess, dev| {
                    svc_sess.handle_udp_session(sess, dev);
                })),
                on_ended: Some(Arc::new(move |sess, dev| {
                    svc_end.handle_udp_ended(sess, dev);
                })),
                on_paired: Some(Arc::new(move |dev| {
                    svc_pair.handle_paired(dev);
                })),
                on_here: Some(Arc::new(move |msg| {
                    svc_here.handle_here_changed(msg);
                })),
                on_pan: Some(Arc::new(move |prot| {
                    svc_pan.state.lock().bt_pan_protected = prot;
                })),
                on_mail_note: Some(Arc::new(move |note| {
                    svc_mail.state.lock().mail_note = note;
                })),
            },
        );
        *service.link.lock() = Some(Arc::clone(&link));

        if cfg.enabled {
            link.start().await?;
            relay.start();
        }

        let (tx, rx) = mpsc::channel(256);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (done_tx, done_rx) = watch::channel(false);
        let svc_loop = Arc::clone(&service);
        tokio::spawn(async move {
            svc_loop.cmd_loop(rx, shutdown_rx, done_tx).await;
        });

        for dev in &initial_devices {
            service.drain_incoming_for_phone(dev.dev);
        }

        let weak_service = Arc::downgrade(&service);
        Ok((
            service,
            MobileBridgeHandle {
                tx,
                shutdown_tx: Arc::new(shutdown_tx),
                done_rx,
                service: weak_service,
            },
        ))
    }

    pub fn link_port(&self) -> u16 {
        self.link.lock().as_ref().map(|l| l.port()).unwrap_or(0)
    }

    pub fn host_state_snapshot(&self) -> HostStateSnapshot {
        self.state.lock().host.clone()
    }

    /// Returns true ONLY when a paired mobile peer is actually connected AND in active sleep/relay
    /// audio routing (never true when zero peers are connected).
    pub fn has_active_sleep_peer(&self) -> bool {
        let relay_dev = self.relay.lock().as_ref().and_then(|r| r.active_device());
        let st = self.state.lock();
        if let Some(ref bed) = st.bed {
            if st.phones.get(&bed.dev).is_some_and(PhoneState::has_any_link) {
                return true;
            }
        }
        if let Some(dev) = relay_dev {
            if st.phones.get(&dev).is_some_and(PhoneState::has_any_link) {
                return true;
            }
        }
        false
    }

    pub fn handle_playback_result(&self, result: PlaybackResult) {
        self.sink.on_playback_result(result);
    }

    fn ensure_phone(&self, device: &Device) {
        let mut st = self.state.lock();
        if !st.phones.contains_key(&device.dev) {
            let folder = self.data_dir.join("chat").join(device.dev_hex());
            if let Ok(outbox) = Outbox::open(folder) {
                st.phones.insert(
                    device.dev,
                    PhoneState {
                        device: device.clone(),
                        outbox,
                        usb: None,
                        session: None,
                        bluetooth: None,
                        supports_mail: false,
                        pending_mail_sync: false,
                        app: "standby".to_owned(),
                        sleep: false,
                        voice_replies: false,
                        device_state: false,
                        avatar_id: None,
                        ble_waiting: None,
                        ble_disconnected_at: None,
                        ble_return_reported_at: 0.0,
                        active_ids: HashSet::new(),
                        peer_linked: false,
                    },
                );
            }
        }
    }

    fn state_message_locked(st: &BridgeState) -> Value {
        let mut sensory_gates = Map::new();
        for k in [
            "camera",
            "heart_rate",
            "health_sleep",
            "motion_activity",
            "device_state",
            "location",
            "mic",
        ] {
            let allow = st.host.awake && st.host.sensory_gates.get(k).copied().unwrap_or(false);
            sensory_gates.insert(k.to_owned(), Value::from(allow));
        }
        let mut obj = Map::new();
        obj.insert("type".to_owned(), Value::from("state"));
        obj.insert("name".to_owned(), Value::from(st.host.name.clone()));
        obj.insert("character".to_owned(), Value::from(st.host.character.clone()));
        obj.insert("session_epoch".to_owned(), Value::from(st.host.session_epoch));
        obj.insert("policy_version".to_owned(), Value::from(st.host.policy_version));
        obj.insert("awake".to_owned(), Value::from(st.host.awake));
        obj.insert("away".to_owned(), Value::from(st.host.away));
        obj.insert("avatar_id".to_owned(), Value::from(st.host.avatar_id.clone()));
        obj.insert("voiceprint".to_owned(), Value::from(0));
        obj.insert("sleep".to_owned(), Value::from(st.host.sleep_supported));
        obj.insert("sensory_gates".to_owned(), Value::Object(sensory_gates));
        if !st.host.her_lang.is_empty() {
            obj.insert("her_lang".to_owned(), Value::from(st.host.her_lang.clone()));
        }
        if !st.host.ui_lang.is_empty() {
            obj.insert("ui_lang".to_owned(), Value::from(st.host.ui_lang.clone()));
        }
        if let Some(prot) = st.bt_pan_protected {
            obj.insert("bt_pan_protected".to_owned(), Value::from(prot));
        }
        Value::Object(obj)
    }

    fn send_state_and_avatar_locked(st: &mut BridgeState, dev: &[u8; 8]) {
        let state_msg = Self::state_message_locked(st);
        let avatar_id = st.host.avatar_id.clone();
        let avatar_jpeg = st.host.avatar_jpeg_b64.clone();
        if let Some(phone) = st.phones.get_mut(dev) {
            phone.send(&state_msg);
            if let Some(jpeg) = avatar_jpeg {
                if !avatar_id.is_empty()
                    && phone.avatar_id.as_deref() != Some(avatar_id.as_str())
                    && phone.send(&json!({"type": "avatar", "id": avatar_id, "jpeg": jpeg}))
                {
                    phone.avatar_id = Some(avatar_id);
                }
            }
        }
    }

    fn send_waiting_locked(phone: &mut PhoneState) {
        if phone.usb_connected() || phone.wireless() {
            for item in phone.outbox.waiting() {
                phone.send(&item);
            }
        } else if phone.ble_waiting.is_none() {
            for item in phone.outbox.waiting() {
                if let Some(id) = item.get("id").and_then(Value::as_str).map(str::to_owned) {
                    if phone.send(&item) {
                        phone.ble_waiting = Some(id);
                        break;
                    }
                }
            }
        }
    }

    fn resolved_mail_cfg(&self) -> Option<MailConfig> {
        let mut cfg = self.store.lock().mail_config().ok().flatten()?;
        cfg.user = cfg.user.trim().to_owned();
        cfg.host = cfg.host.trim().to_owned();
        if cfg.host.is_empty() && !cfg.user.is_empty() {
            if let Some((host, port)) = infer_imap_host(&cfg.user, true) {
                cfg.host = host;
                if cfg.port == 0 {
                    cfg.port = port;
                }
            }
        }
        if cfg.host.is_empty() || cfg.user.is_empty() || cfg.password.is_empty() {
            return None;
        }
        if cfg.port == 0 {
            cfg.port = 993;
        }
        Some(cfg)
    }

    fn handle_paired(&self, device: Device) {
        self.ensure_phone(&device);
        if self.resolved_mail_cfg().is_some() {
            if let Some(p) = self.state.lock().phones.get_mut(&device.dev) {
                p.pending_mail_sync = true;
            }
        }
        let all: Vec<Device> = self.store.lock().devices.values().cloned().collect();
        self.sink.on_paired_devices_changed(all);
    }

    fn handle_here_changed(&self, here: Value) {
        let st = self.state.lock();
        for phone in st.phones.values() {
            if (phone.usb_connected() || phone.ble_connected()) && !phone.wireless() {
                phone.send(&here);
            }
        }
    }

    fn handle_udp_session(self: &Arc<Self>, session: Arc<Session>, device: Device) {
        self.ensure_phone(&device);
        let dev = device.dev;
        let svc_msg = Arc::clone(self);
        let svc_aud = Arc::clone(self);
        let svc_rel = Arc::clone(self);
        let sid = session.sid;
        session.set_data_callbacks(SessionDataCallbacks {
            on_message: Some(Arc::new(move |msg| {
                svc_msg.handle_phone_message(dev, msg, PathKind::Wireless);
            })),
            on_audio: Some(Arc::new(move |seq, frame| {
                svc_aud.handle_call_audio(dev, seq, &frame);
            })),
            on_relay: Some(Arc::new(move |data| {
                if let Some(ref relay) = *svc_rel.relay.lock() {
                    relay.wireless_receive(sid, &data);
                }
            })),
            on_rtt: None,
        });
        let connected_hex = {
            let mut st = self.state.lock();
            let newly_connected = if let Some(phone) = st.phones.get_mut(&dev) {
                phone.session = Some(session);
                if !phone.peer_linked && phone.has_any_link() {
                    phone.peer_linked = true;
                    Some(phone.device.dev_hex())
                } else {
                    None
                }
            } else {
                None
            };
            Self::send_state_and_avatar_locked(&mut st, &dev);
            newly_connected
        };
        if let Some(dev_hex) = connected_hex {
            self.sink.on_peer_connected(&dev_hex);
        }
    }

    fn handle_udp_ended(&self, session: Arc<Session>, device: Device) {
        if let Some(ref relay) = *self.relay.lock() {
            relay.session_ended(session.sid);
        }
        let (ended_call, disconnected_hex) = {
            let mut st = self.state.lock();
            let mut disconnected_hex = None;
            if let Some(phone) = st.phones.get_mut(&device.dev) {
                if phone.session.as_ref().is_some_and(|s| s.sid == session.sid) {
                    phone.session = None;
                }
                if phone.peer_linked && !phone.has_any_link() {
                    phone.peer_linked = false;
                    disconnected_hex = Some(phone.device.dev_hex());
                }
            }
            if st.bed.as_ref().is_some_and(|b| b.dev == device.dev) {
                Self::drop_bed_locked(&mut st);
            }
            let call = if st.call.as_ref().is_some_and(|c| c.dev == device.dev) {
                Self::take_call_locked(&mut st)
            } else {
                None
            };
            (call, disconnected_hex)
        };
        if let Some(call) = ended_call {
            self.finish_call_uplink(call);
        }
        if let Some(dev_hex) = disconnected_hex {
            self.sink.on_peer_disconnected(&dev_hex);
        }
    }

    fn handle_usb_chat(&self, wire: Arc<UsbWire>, connected: bool) {
        let dev = wire.device.dev;
        if connected {
            self.ensure_phone(&wire.device);
            let here = self.link.lock().as_ref().map(|l| l.here(true));
            let connected_hex = {
                let mut st = self.state.lock();
                let newly_connected = if let Some(phone) = st.phones.get_mut(&dev) {
                    phone.usb = Some(Arc::clone(&wire));
                    phone.ble_waiting = None;
                    phone.ble_disconnected_at = None;
                    if let Some(ref h) = here {
                        wire.send_message_json(h);
                    }
                    Self::send_waiting_locked(phone);
                    if !phone.peer_linked && phone.has_any_link() {
                        phone.peer_linked = true;
                        Some(phone.device.dev_hex())
                    } else {
                        None
                    }
                } else {
                    None
                };
                Self::send_state_and_avatar_locked(&mut st, &dev);
                newly_connected
            };
            if let Some(dev_hex) = connected_hex {
                self.sink.on_peer_connected(&dev_hex);
            }
        } else {
            let disconnected_hex = {
                let mut st = self.state.lock();
                if let Some(phone) = st.phones.get_mut(&dev) {
                    if phone.usb.as_ref().is_some_and(|w| Arc::ptr_eq(w, &wire)) {
                        phone.usb = None;
                    }
                    if phone.peer_linked && !phone.has_any_link() {
                        phone.peer_linked = false;
                        Some(phone.device.dev_hex())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(dev_hex) = disconnected_hex {
                self.sink.on_peer_disconnected(&dev_hex);
            }
        }
    }

    fn handle_ble_chat(self: &Arc<Self>, wire: Arc<BleWire>, connected: bool) {
        let dev = wire.device.dev;
        let now = now_secs_f64();
        if connected {
            self.ensure_phone(&wire.device);
            let here = self.link.lock().as_ref().map(|l| l.here(true));
            let mut emit_away_mins: Option<i64> = None;
            let mut connected_hex: Option<String> = None;
            {
                let mut st = self.state.lock();
                let gate_on = st.host.awake
                    && st.host.sensory_gates.get("device_state").copied().unwrap_or(false);
                let send_init = if let Some(phone) = st.phones.get_mut(&dev) {
                    let prev_disc = phone.ble_disconnected_at.take();
                    phone.bluetooth = Some(Arc::clone(&wire));
                    phone.ble_waiting = None;
                    if !phone.peer_linked && phone.has_any_link() {
                        phone.peer_linked = true;
                        connected_hex = Some(phone.device.dev_hex());
                    }
                    if !phone.usb_connected() && phone.device_state && gate_on {
                        if let Some(disc_at) = prev_disc {
                            let elapsed = now - disc_at;
                            if elapsed >= BLE_RETURN_AWAY_SECS
                                && now - phone.ble_return_reported_at >= BLE_RETURN_COOLDOWN_SECS
                            {
                                phone.ble_return_reported_at = now;
                                emit_away_mins = Some(((elapsed / 60.0).round() as i64).max(1));
                            }
                        }
                    }
                    let ble_only = !phone.usb_connected() && !phone.wireless();
                    if ble_only {
                        if let Some(ref h) = here {
                            wire.send_message_json(h);
                        }
                    }
                    ble_only
                } else {
                    false
                };
                if send_init {
                    Self::send_state_and_avatar_locked(&mut st, &dev);
                }
            }
            if let Some(dev_hex) = connected_hex {
                self.sink.on_peer_connected(&dev_hex);
            }
            if let Some(away_minutes) = emit_away_mins {
                let sink = Arc::clone(&self.sink);
                let dev_hex = wire.device.dev_hex();
                tokio::spawn(async move {
                    let _ = sink
                        .on_telemetry(
                            dev_hex,
                            "life_state",
                            json!({
                                "ts": now,
                                "ble_returned_room": {"away_minutes": away_minutes}
                            }),
                        )
                        .await;
                });
            }
        } else {
            let disconnected_hex = {
                let mut st = self.state.lock();
                if let Some(phone) = st.phones.get_mut(&dev) {
                    if phone.bluetooth.as_ref().is_some_and(|w| Arc::ptr_eq(w, &wire)) {
                        phone.bluetooth = None;
                        phone.ble_waiting = None;
                        phone.ble_disconnected_at = if phone.usb_connected() {
                            None
                        } else {
                            Some(now)
                        };
                    }
                    if phone.peer_linked && !phone.has_any_link() {
                        phone.peer_linked = false;
                        Some(phone.device.dev_hex())
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(dev_hex) = disconnected_hex {
                self.sink.on_peer_disconnected(&dev_hex);
            }
        }
    }

    /// Central phone uplink message dispatcher (includes ALL 4 wire bug fixes!).
    pub fn handle_phone_message(self: &Arc<Self>, dev: [u8; 8], msg: Value, transport: PathKind) {
        let Some(kind) = msg.get("type").and_then(Value::as_str) else {
            return;
        };

        // Guard BLE / USB-only restrictions.
        if transport == PathKind::Bluetooth
            && matches!(kind, "relay" | "relay-listen" | "relay-record" | "pace" | "call")
        {
            if kind == "call" && msg.get("on").and_then(Value::as_bool) == Some(true) {
                if let Some(p) = self.state.lock().phones.get(&dev) {
                    p.send(&json!({"type": "call", "note": "call_requires_wifi"}));
                }
            }
            return;
        }
        if transport == PathKind::Usb && matches!(kind, "pace" | "call") {
            let wireless = self
                .state
                .lock()
                .phones
                .get(&dev)
                .is_some_and(PhoneState::wireless);
            if !wireless {
                if kind == "call" && msg.get("on").and_then(Value::as_bool) == Some(true) {
                    if let Some(p) = self.state.lock().phones.get(&dev) {
                        p.send(&json!({"type": "call", "note": "call_requires_wifi"}));
                    }
                }
                return;
            }
        }

        match kind {
            // Wire bug fix #1: accept BOTH `"relay"` AND `"relay-listen"`!
            "relay" | "relay-listen" => {
                let on = msg.get("on").and_then(Value::as_bool) == Some(true);
                let maybe = self.state.lock().phones.get(&dev).and_then(|p| {
                    if p.wireless() {
                        p.session.clone().map(|s| (p.device.clone(), s))
                    } else {
                        None
                    }
                });
                if let (Some((device, session)), Some(ref relay)) = (maybe, &*self.relay.lock()) {
                    relay.wireless_listen(device, session, on);
                }
            }
            "relay-retry" => {
                if let Some(ref relay) = *self.relay.lock() {
                    relay.retry();
                }
            }
            "relay-record" => {
                if let Some(b64_data) = msg.get("data").and_then(Value::as_str) {
                    if let Ok(raw) = unb64(b64_data) {
                        let sid = self
                            .state
                            .lock()
                            .phones
                            .get(&dev)
                            .and_then(|p| p.session.as_ref().map(|s| s.sid));
                        if let (Some(sid), Some(ref relay)) = (sid, &*self.relay.lock()) {
                            relay.wireless_receive(sid, &raw);
                        }
                    }
                }
            }
            "bt-pan" => {
                if let Some(on) = msg.get("on").and_then(Value::as_bool) {
                    let svc = Arc::clone(self);
                    tokio::spawn(async move {
                        let (_ok, st) = tokio::task::spawn_blocking(move || bt_pan::set_protected(on))
                            .await
                            .unwrap_or((false, bt_pan::PanStatus::default()));
                        let mut guard = svc.state.lock();
                        guard.bt_pan_protected = st.available.then_some(st.protected);
                        let state_msg = Self::state_message_locked(&guard);
                        for p in guard.phones.values() {
                            p.send(&state_msg);
                        }
                    });
                }
            }
            "hello" => {
                let here = self.link.lock().as_ref().map(|l| l.here(true));
                let mail_cfg = self.resolved_mail_cfg();
                let mut st = self.state.lock();
                let skip = transport == PathKind::Bluetooth
                    && st
                        .phones
                        .get(&dev)
                        .is_some_and(|p| p.usb_connected() || p.wireless());
                if skip {
                    return;
                }
                if let Some(phone) = st.phones.get_mut(&dev) {
                    let need_mail = msg.get("need_mail").and_then(Value::as_bool);
                    phone.supports_mail = need_mail.is_some();
                    if need_mail == Some(true) || phone.pending_mail_sync {
                        if let Some(cfg) = mail_cfg {
                            phone.send(&json!({
                                "type": "mail_cfg",
                                "host": cfg.host,
                                "port": cfg.port,
                                "user": cfg.user,
                                "password": cfg.password,
                                "force": false,
                            }));
                            phone.pending_mail_sync = false;
                        }
                    }
                    if let Some(ref h) = here {
                        phone.send(h);
                    }
                    phone.app = msg
                        .get("app")
                        .and_then(Value::as_str)
                        .unwrap_or("open")
                        .to_owned();
                    phone.sleep = msg.get("sleep").and_then(Value::as_bool).unwrap_or(false);
                    phone.voice_replies =
                        msg.get("voice_replies").and_then(Value::as_bool) == Some(true);
                    phone.device_state =
                        msg.get("device_state").and_then(Value::as_bool) == Some(true);
                    phone.avatar_id = Some(
                        msg.get("avatar_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                    );
                    Self::send_waiting_locked(phone);
                }
                Self::send_state_and_avatar_locked(&mut st, &dev);
                drop(st);
                self.drain_incoming_for_phone(dev);
            }
            "state" => {
                let mut st = self.state.lock();
                if let Some(phone) = st.phones.get_mut(&dev) {
                    phone.avatar_id = Some(
                        msg.get("avatar_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                    );
                }
                Self::send_state_and_avatar_locked(&mut st, &dev);
            }
            "prefs" => {
                let mut st = self.state.lock();
                if let Some(phone) = st.phones.get_mut(&dev) {
                    phone.voice_replies =
                        msg.get("voice_replies").and_then(Value::as_bool) == Some(true);
                    phone.device_state =
                        msg.get("device_state").and_then(Value::as_bool) == Some(true);
                }
            }
            "pace" => {
                let ping = msg.get("ping").and_then(Value::as_f64).unwrap_or(5.0);
                if let Some(sess) = self
                    .state
                    .lock()
                    .phones
                    .get(&dev)
                    .and_then(|p| p.session.clone())
                {
                    sess.set_ping_every(ping);
                }
            }
            "got" => {
                let ids = msg
                    .get("ids")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut st = self.state.lock();
                if let Some(phone) = st.phones.get_mut(&dev) {
                    phone.outbox.got(&ids);
                    let acked: HashSet<String> = ids
                        .iter()
                        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_owned))
                        .collect();
                    if phone
                        .ble_waiting
                        .as_ref()
                        .is_some_and(|w| acked.contains(w))
                    {
                        phone.ble_waiting = None;
                        if phone.ble_connected() && !phone.usb_connected() && !phone.wireless() {
                            Self::send_waiting_locked(phone);
                        }
                    }
                }
            }
            "say" | "voice" | "photo" => {
                self.handle_uplink_dialogue(dev, msg);
            }
            "call" => {
                let on = msg.get("on").and_then(Value::as_bool).unwrap_or(false);
                let near = msg.get("near").and_then(Value::as_bool).unwrap_or(true);
                let ended_call = {
                    let mut st = self.state.lock();
                    if on {
                        if let Some(ref mut c) = st.call {
                            if c.dev == dev {
                                c.near = near;
                                return;
                            }
                        }
                        let prev = Self::take_call_locked(&mut st);
                        Self::drop_bed_locked(&mut st);
                        if let Some(sess) = st.phones.get(&dev).and_then(|p| p.session.clone()) {
                            let send_s = Arc::clone(&sess);
                            let svc_weak = Arc::downgrade(self);
                            if let (Ok(voice), Ok(mic)) = (
                                VoiceOut::new(
                                    Arc::new(move |pkt| send_s.send_audio(&pkt)),
                                    Arc::new(move |sid| {
                                        if let Some(svc) = svc_weak.upgrade() {
                                            svc.handle_playback_result(PlaybackResult {
                                                stream_id: sid,
                                                whole: true,
                                                sample: 0,
                                                is_final: true,
                                            });
                                        }
                                    }),
                                    2,
                                ),
                                MicIn::new(),
                            ) {
                                let run_v = Arc::clone(&voice);
                                let voice_task = tokio::spawn(async move { run_v.run().await });
                                let stream_id = ((now_ms() as u32) & 0x7fff_ffff).max(1);
                                st.call = Some(ActiveCall {
                                    dev,
                                    near,
                                    voice,
                                    mic: Mutex::new(mic),
                                    stream_id,
                                    voice_task,
                                });
                            }
                        }
                        prev
                    } else if st.call.as_ref().is_some_and(|c| c.dev == dev) {
                        Self::take_call_locked(&mut st)
                    } else {
                        None
                    }
                };
                if let Some(call) = ended_call {
                    self.finish_call_uplink(call);
                }
            }
            "sleep" => {
                let on = msg.get("on").and_then(Value::as_bool).unwrap_or(false);
                let svc = Arc::clone(self);
                tokio::spawn(async move {
                    svc.handle_sleep_toggle(dev, on).await;
                });
            }
            "camera_frame" => {
                self.handle_camera_frame(dev, msg);
            }
            "biometrics" => {
                self.handle_biometrics(dev, &msg);
            }
            "health" => {
                self.handle_health(dev, &msg);
            }
            "life_state" => {
                self.handle_life_state(dev, &msg);
            }
            // Wire bug fix #3: normalize Android flat telemetry messages!
            "heart_rate" => {
                self.handle_android_heart_rate(dev, &msg);
            }
            "location" => {
                self.handle_android_location(dev, &msg);
            }
            "head_pose" => {
                self.forward_head_pose(dev, &msg);
            }
            "spatial_state" => {
                self.handle_android_spatial_state(dev, &msg);
            }
            _ => {}
        }
    }

    fn handle_uplink_dialogue(self: &Arc<Self>, dev: [u8; 8], msg: Value) {
        let Some(msg_id) = msg.get("id").and_then(Value::as_str).map(str::trim) else {
            return;
        };
        let Some(char_id) = msg.get("character").and_then(Value::as_str).map(str::trim) else {
            return;
        };
        if msg_id.is_empty() || char_id.is_empty() {
            return;
        }
        let msg_id = msg_id.to_owned();
        let char_id = char_id.to_owned();

        let (dev_hex, host_name, host_char, should_process) = {
            let mut st = self.state.lock();
            let host_name = st.host.name.clone();
            let host_char = st.host.character.clone();
            let awake = st.host.awake;
            let Some(phone) = st.phones.get_mut(&dev) else {
                return;
            };
            let receipt = json!({
                "type": "got",
                "ids": [msg_id],
                "her": host_name,
                "character": char_id,
            });
            if phone.outbox.seen(&msg_id) || phone.active_ids.contains(&msg_id) {
                phone.send(&receipt);
                return;
            }
            if !awake || host_char != char_id {
                return;
            }
            let added = phone.outbox.enqueue(&msg).unwrap_or(false);
            phone.send(&receipt);
            if !added {
                return;
            }
            phone.active_ids.insert(msg_id.clone());
            (phone.device.dev_hex(), host_name, host_char, true)
        };
        if !should_process {
            return;
        }

        let ctx = UplinkItemCtx {
            dev,
            dev_hex,
            host_name,
            host_char,
            msg_id,
            msg,
        };
        let svc = Arc::clone(self);
        tokio::spawn(async move {
            svc.process_uplink_item(ctx).await;
        });
    }

    async fn process_uplink_item(self: Arc<Self>, ctx: UplinkItemCtx) {
        let UplinkItemCtx {
            dev,
            dev_hex,
            host_name,
            host_char,
            msg_id,
            msg,
        } = ctx;
        let kind = msg.get("type").and_then(Value::as_str).unwrap_or("say");
        let mut jpeg_bytes: Option<Vec<u8>> = None;
        let text: String = match kind {
            "voice" => {
                let Some(opus_b64) = msg.get("opus").and_then(Value::as_str) else {
                    self.finish_incoming(dev, &msg_id);
                    return;
                };
                let Ok(pcm) = decode_his_recording(opus_b64) else {
                    self.finish_incoming(dev, &msg_id);
                    return;
                };
                let wav = encode_wav_mono_s16(&pcm, MIC_RATE);
                let Ok(stt) = self.sink.on_stt(dev_hex.clone(), host_char.clone(), wav).await else {
                    self.send_to_phone(
                        dev,
                        &json!({"type": "input_wait", "id": msg_id, "waiting": true, "reason": "stt", "her": host_name, "character": host_char}),
                    );
                    self.clear_active_id(dev, &msg_id);
                    return;
                };
                let ok = stt.master && !stt.text.trim().is_empty();
                let mut heard = json!({
                    "type": "heard",
                    "id": msg_id,
                    "text": stt.text,
                    "ok": ok,
                    "her": host_name,
                    "character": host_char,
                });
                if !stt.reason.is_empty() {
                    heard["reason"] = Value::from(stt.reason);
                }
                self.send_to_phone(dev, &heard);
                if !ok {
                    self.finish_incoming(dev, &msg_id);
                    return;
                }
                stt.text
            }
            "photo" => {
                let Some(jb64) = msg.get("jpeg").and_then(Value::as_str) else {
                    self.finish_incoming(dev, &msg_id);
                    return;
                };
                let Ok(bytes) = unb64(jb64) else {
                    self.finish_incoming(dev, &msg_id);
                    return;
                };
                jpeg_bytes = Some(bytes);
                msg.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_owned()
            }
            _ => msg
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned(),
        };

        if text.chars().count() > MAX_TEXT_CHARS {
            self.send_to_phone(
                dev,
                &json!({
                    "type": "input_error",
                    "id": msg_id,
                    "reason": "too_long",
                    "message": "message_too_long",
                    "her": host_name,
                    "character": host_char,
                }),
            );
            self.finish_incoming(dev, &msg_id);
            return;
        }

        let relayed = self
            .relay
            .lock()
            .as_ref()
            .and_then(|r| r.active_device())
            == Some(dev);
        let (bed_live, voice_replies) = {
            let st = self.state.lock();
            let bed = st.bed.as_ref().is_some_and(|b| b.dev == dev);
            let vr = st.phones.get(&dev).is_some_and(|p| p.voice_replies);
            (bed, vr)
        };
        let wants_voice = bed_live
            || kind == "voice"
            || msg.get("voice").and_then(Value::as_bool) == Some(true)
            || (relayed && voice_replies);
        let present = bed_live || (relayed && wants_voice);

        let res = self
            .sink
            .on_user_message(UserMessageInput {
                session_hex: dev_hex,
                msg_id: msg_id.clone(),
                character: host_char.clone(),
                input_type: if kind == "voice" || kind == "photo" {
                    kind.to_owned()
                } else {
                    "text".to_owned()
                },
                text,
                timestamp_ms: msg.get("t").and_then(Value::as_i64),
                present,
                wants_voice,
                jpeg: jpeg_bytes,
            })
            .await;

        let Ok(reply) = res else {
            self.clear_active_id(dev, &msg_id);
            return;
        };
        if !reply.accepted {
            self.clear_active_id(dev, &msg_id);
            return;
        }
        self.finish_incoming(dev, &msg_id);

        if reply.cancelled || reply.reply.trim().is_empty() {
            return;
        }
        let Ok(her_id) = item_id() else {
            return;
        };
        let voiced = wants_voice && reply.voice_allowed;
        let mut item = json!({
            "type": "her",
            "id": her_id,
            "t": now_ms(),
            "rev": 1,
            "text": reply.reply,
            "her": host_name,
            "character": host_char,
            "voiced": voiced,
        });
        if let Some(tid) = reply.turn_id {
            item["turn"] = Value::from(tid);
        }
        self.store_and_send_her(dev, item.clone());

        if voiced && !present {
            if let Ok(wav_bytes) = self
                .sink
                .on_tts_request(reply.reply, reply.emotion, reply.turn_id)
                .await
            {
                if let Ok((opus_b64, ms)) = encode_her_wav(&wav_bytes) {
                    item["opus"] = Value::from(opus_b64);
                    item["ms"] = Value::from(ms);
                    item["rev"] = Value::from(2);
                    self.store_and_send_her(dev, item);
                }
            }
        }
    }

    fn store_and_send_her(&self, dev: [u8; 8], item: Value) {
        let mut st = self.state.lock();
        if let Some(phone) = st.phones.get_mut(&dev) {
            let _ = phone.outbox.put(item.clone());
            if phone.usb_connected() || phone.wireless() {
                phone.send(&item);
            } else if phone.ble_connected() && phone.ble_waiting.is_none() {
                if let Some(id) = item.get("id").and_then(Value::as_str).map(str::to_owned) {
                    if phone.send(&item) {
                        phone.ble_waiting = Some(id);
                    }
                }
            }
        }
    }

    fn finish_incoming(&self, dev: [u8; 8], msg_id: &str) {
        let mut st = self.state.lock();
        if let Some(phone) = st.phones.get_mut(&dev) {
            let _ = phone.outbox.remember(msg_id);
            phone.active_ids.remove(msg_id);
        }
    }

    fn clear_active_id(&self, dev: [u8; 8], msg_id: &str) {
        let mut st = self.state.lock();
        if let Some(phone) = st.phones.get_mut(&dev) {
            phone.active_ids.remove(msg_id);
        }
    }

    fn send_to_phone(&self, dev: [u8; 8], msg: &Value) {
        if let Some(phone) = self.state.lock().phones.get(&dev) {
            phone.send(msg);
        }
    }

    fn handle_call_audio(&self, dev: [u8; 8], seq: u16, opus_frame: &[u8]) {
        let payload = {
            let st = self.state.lock();
            let Some(ref call) = st.call else {
                return;
            };
            if call.dev != dev {
                return;
            }
            let pcm = call.mic.lock().frame(seq, opus_frame);
            if pcm.is_empty() {
                None
            } else {
                let session_hex = st
                    .phones
                    .get(&dev)
                    .map(|p| p.device.dev_hex())
                    .unwrap_or_else(|| dev_bytes_hex(dev));
                Some((session_hex, call.stream_id, pcm))
            }
        };
        if let Some((session_hex, stream_id, pcm)) = payload {
            self.sink.on_call_audio_uplink(&session_hex, stream_id, pcm);
        }
    }

    fn drain_incoming_for_phone(self: &Arc<Self>, dev: [u8; 8]) {
        let to_process: Vec<UplinkItemCtx> = {
            let mut st = self.state.lock();
            if !st.host.awake || st.host.character.is_empty() {
                return;
            }
            let host_name = st.host.name.clone();
            let host_char = st.host.character.clone();
            let Some(phone) = st.phones.get_mut(&dev) else {
                return;
            };
            let dev_hex = phone.device.dev_hex();
            let pending = phone.outbox.incoming();
            let mut out = Vec::new();
            for item in pending {
                let Some(msg_id) = item
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let target_char = item.get("character").and_then(Value::as_str).unwrap_or("");
                if target_char != host_char
                    || phone.outbox.seen(msg_id)
                    || phone.active_ids.contains(msg_id)
                {
                    continue;
                }
                phone.active_ids.insert(msg_id.to_owned());
                out.push(UplinkItemCtx {
                    dev,
                    dev_hex: dev_hex.clone(),
                    host_name: host_name.clone(),
                    host_char: host_char.clone(),
                    msg_id: msg_id.to_owned(),
                    msg: item,
                });
            }
            out
        };
        for ctx in to_process {
            let svc = Arc::clone(self);
            tokio::spawn(async move {
                svc.process_uplink_item(ctx).await;
            });
        }
    }

    fn take_call_locked(st: &mut BridgeState) -> Option<ActiveCall> {
        let call = st.call.take()?;
        call.voice.stop();
        call.voice_task.abort();
        Some(call)
    }

    fn finish_call_uplink(&self, call: ActiveCall) {
        let session_hex = self
            .phone_hex(&call.dev)
            .unwrap_or_else(|| dev_bytes_hex(call.dev));
        let tail = call.mic.lock().finish();
        if !tail.is_empty() {
            self.sink
                .on_call_audio_uplink(&session_hex, call.stream_id, tail);
        }
        // Always emit 0-byte EOF chunk so the host closes the call uplink ASR stream.
        self.sink
            .on_call_audio_uplink(&session_hex, call.stream_id, Vec::new());
    }

    fn drop_bed_locked(st: &mut BridgeState) {
        if let Some(bed) = st.bed.take() {
            if let Some(task) = bed.task {
                task.abort();
                bed.voice.stop();
            }
            if let Some(sid) = bed.bed_stream {
                bed.voice.end_bed(sid);
            }
            if let Some(phone) = st.phones.get(&bed.dev) {
                phone.send(&json!({"type": "sleep", "on": false}));
            }
        }
    }

    async fn handle_sleep_toggle(self: Arc<Self>, dev: [u8; 8], on: bool) {
        let (dev_hex, wireless, sess) = {
            let st = self.state.lock();
            let Some(phone) = st.phones.get(&dev) else {
                return;
            };
            (phone.device.dev_hex(), phone.wireless(), phone.session.clone())
        };
        let Ok(res) = self.sink.on_sleep_toggle(dev_hex, on).await else {
            return;
        };
        let active = res.get("active").and_then(Value::as_bool).unwrap_or(false);
        let relayed = self.relay.lock().as_ref().and_then(|r| r.active_device()) == Some(dev);
        let mut st = self.state.lock();
        if active && wireless && !relayed {
            if st.bed.is_none() {
                if let Some(s) = sess {
                    let send_s = Arc::clone(&s);
                    let svc_weak = Arc::downgrade(&self);
                    if let Ok(voice) = VoiceOut::new(
                        Arc::new(move |pkt| send_s.send_audio(&pkt)),
                        Arc::new(move |sid| {
                            if let Some(svc) = svc_weak.upgrade() {
                                svc.handle_playback_result(PlaybackResult {
                                    stream_id: sid,
                                    whole: true,
                                    sample: 0,
                                    is_final: true,
                                });
                            }
                        }),
                        2,
                    ) {
                        let run_v = Arc::clone(&voice);
                        let task = tokio::spawn(async move { run_v.run().await });
                        st.bed = Some(ActiveBed {
                            dev,
                            voice,
                            task: Some(task),
                            bed_stream: None,
                        });
                        if let Some(phone) = st.phones.get(&dev) {
                            phone.send(&json!({"type": "sleep", "on": true}));
                        }
                    }
                }
            }
        } else if !active {
            Self::drop_bed_locked(&mut st);
        }
    }

    // --- Telemetry Sanitization & All Wire Bug Fixes ---

    fn handle_camera_frame(self: &Arc<Self>, dev: [u8; 8], msg: Value) {
        let Some(jpeg_b64) = msg.get("jpeg").and_then(Value::as_str) else {
            return;
        };
        let Some(raw_ts) = msg.get("ts").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0) else {
            return;
        };
        let Some(trigger) = msg.get("trigger").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let Some(facing) = msg.get("facing").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let Ok(jpeg) = unb64(jpeg_b64) else {
            return;
        };
        if jpeg.is_empty() {
            return;
        }
        let (dev_hex, character) = {
            let st = self.state.lock();
            let Some(p) = st.phones.get(&dev) else {
                return;
            };
            (p.device.dev_hex(), st.host.character.clone())
        };
        let frame = CameraFrameInput {
            session_hex: dev_hex,
            character,
            ts_secs: raw_ts / 1000.0,
            trigger: trigger.to_owned(),
            facing: facing.to_owned(),
            jpeg,
        };
        let sink = Arc::clone(&self.sink);
        tokio::spawn(async move {
            let _ = sink.on_camera_frame(frame).await;
        });
    }

    fn handle_biometrics(self: &Arc<Self>, dev: [u8; 8], msg: &Value) {
        let Some(source) = msg.get("source").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let Some(trend) = msg.get("trend").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let Some(quality) = msg.get("quality").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let (Some(bpm), Some(base), Some(delta), Some(ts_ms)) = (
            msg.get("bpm").and_then(Value::as_f64).filter(|v| v.is_finite()),
            msg.get("baseline_bpm").and_then(Value::as_f64).filter(|v| v.is_finite()),
            msg.get("delta_bpm").and_then(Value::as_f64).filter(|v| v.is_finite()),
            msg.get("ts_ms").and_then(Value::as_i64).filter(|&v| v > 0),
        ) else {
            return;
        };
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        let payload = json!({
            "source": source,
            "bpm": bpm,
            "baseline_bpm": base,
            "delta_bpm": delta,
            "trend": trend,
            "quality": quality,
            "timestamp": ts_ms as f64 / 1000.0,
        });
        let sink = Arc::clone(&self.sink);
        tokio::spawn(async move {
            let _ = sink.on_telemetry(dev_hex, "biometrics", payload).await;
        });
    }

    fn handle_android_heart_rate(self: &Arc<Self>, dev: [u8; 8], msg: &Value) {
        let Some(bpm) = msg.get("bpm").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0) else {
            return;
        };
        let ts_ms = msg
            .get("ts_ms")
            .and_then(Value::as_i64)
            .filter(|&v| v > 0)
            .unwrap_or_else(now_ms);
        let source = msg
            .get("source")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("android_health_connect");
        let quality = msg
            .get("quality")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("good");
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        let payload = json!({
            "source": source,
            "bpm": bpm,
            "baseline_bpm": bpm,
            "delta_bpm": 0.0,
            "trend": "steady",
            "quality": quality,
            "timestamp": ts_ms as f64 / 1000.0,
        });
        let sink = Arc::clone(&self.sink);
        tokio::spawn(async move {
            let _ = sink.on_telemetry(dev_hex, "biometrics", payload).await;
        });
    }

    fn handle_health(self: &Arc<Self>, dev: [u8; 8], msg: &Value) {
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        let mut body = Map::new();
        if let Some(ts) = msg.get("ts").and_then(Value::as_f64).filter(|v| v.is_finite()) {
            body.insert("ts".to_owned(), Value::from(ts));
        }
        let mut has_section = false;
        // Include Android `vitals` (HRV RMSSD) alongside iOS sleep/activity/workout/audio_exposure!
        for key in ["sleep", "activity", "workout", "audio_exposure", "vitals"] {
            if let Some(section) = msg.get(key).and_then(Value::as_object) {
                if !section.is_empty() {
                    let mut clean = Map::new();
                    for (k, v) in section {
                        if k != "avg_hr" {
                            clean.insert(k.clone(), v.clone());
                        }
                    }
                    if !clean.is_empty() {
                        body.insert(key.to_owned(), Value::Object(clean));
                        has_section = true;
                    }
                }
            }
        }
        if !has_section {
            return;
        }
        let night_key = body
            .get("sleep")
            .and_then(|s| s.get("night_key"))
            .and_then(Value::as_str)
            .map(str::to_owned);

        let svc = Arc::clone(self);
        tokio::spawn(async move {
            if let Ok(res) = svc
                .sink
                .on_telemetry(dev_hex, "health", Value::Object(body))
                .await
            {
                if let Some(nk) = night_key {
                    if res.get("accepted").and_then(Value::as_bool) == Some(true)
                        && res.get("sleep_accepted").and_then(Value::as_str) == Some(nk.as_str())
                    {
                        svc.send_to_phone(dev, &json!({"type": "health_ack", "night_key": nk, "ok": true}));
                    }
                }
            }
        });
    }

    fn handle_life_state(self: &Arc<Self>, dev: [u8; 8], msg: &Value) {
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        let Some(cleaned) = sanitize_life_state(msg) else {
            return;
        };
        let sink = Arc::clone(&self.sink);
        tokio::spawn(async move {
            let _ = sink.on_telemetry(dev_hex, "life_state", cleaned).await;
        });
    }

    fn handle_android_location(self: &Arc<Self>, dev: [u8; 8], msg: &Value) {
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        let Some(loc) = sanitize_location(msg) else {
            return;
        };
        let payload = json!({"ts": now_secs_f64(), "location": loc});
        let sink = Arc::clone(&self.sink);
        tokio::spawn(async move {
            let _ = sink.on_telemetry(dev_hex, "life_state", payload).await;
        });
    }

    fn handle_android_spatial_state(self: &Arc<Self>, dev: [u8; 8], msg: &Value) {
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        let payload = json!({
            "ts": msg.get("ts").and_then(Value::as_f64).unwrap_or_else(now_secs_f64),
            "head": {
                "spatial_enabled": msg.get("enabled").and_then(Value::as_bool).unwrap_or(false),
                "spatializer_available": msg.get("spatializer_available").and_then(Value::as_bool).unwrap_or(false),
                "head_tracker_available": msg.get("head_tracker_available").and_then(Value::as_bool).unwrap_or(false),
            }
        });
        let sink = Arc::clone(&self.sink);
        tokio::spawn(async move {
            let _ = sink.on_telemetry(dev_hex, "life_state", payload).await;
        });
    }

    fn forward_head_pose(&self, dev: [u8; 8], msg: &Value) {
        let (Some(yaw), Some(pitch), Some(roll)) = (
            msg.get("yaw_deg").and_then(Value::as_f64).filter(|v| v.is_finite()),
            msg.get("pitch_deg").and_then(Value::as_f64).filter(|v| v.is_finite()),
            msg.get("roll_deg").and_then(Value::as_f64).filter(|v| v.is_finite()),
        ) else {
            return;
        };
        let ts_ms = msg
            .get("ts_ms")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| now_ms().max(0) as u64);
        let Some(dev_hex) = self.phone_hex(&dev) else {
            return;
        };
        self.sink
            .on_head_pose(dev_hex, yaw as f32, pitch as f32, roll as f32, ts_ms);
    }

    fn phone_hex(&self, dev: &[u8; 8]) -> Option<String> {
        self.state
            .lock()
            .phones
            .get(dev)
            .map(|p| p.device.dev_hex())
    }
}

fn dev_bytes_hex(dev: [u8; 8]) -> String {
    let mut out = String::with_capacity(16);
    for b in dev {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

impl MobileBridgeService {

    async fn perform_shutdown(&self) {
        let maybe_link = self.link.lock().take();
        let maybe_relay = self.relay.lock().take();
        if let Some(link) = maybe_link {
            link.shutdown();
        }
        if let Some(relay) = maybe_relay {
            relay.stop().await;
        }
        let (ended_call, disconnected_hexes) = {
            let mut st = self.state.lock();
            st.audio_targets.clear();
            Self::drop_bed_locked(&mut st);
            let call = Self::take_call_locked(&mut st);
            let hexes: Vec<String> = st
                .phones
                .values()
                .filter(|p| p.peer_linked || p.has_any_link())
                .map(|p| p.device.dev_hex())
                .collect();
            st.phones.clear();
            (call, hexes)
        };
        if let Some(call) = ended_call {
            self.finish_call_uplink(call);
        }
        for dev_hex in disconnected_hexes {
            self.sink.on_peer_disconnected(&dev_hex);
        }
    }

    // --- Command Loop (9 MobilePanel Controls + Downlink Host Events) ---

    async fn cmd_loop(
        self: Arc<Self>,
        mut rx: mpsc::Receiver<BridgeCmd>,
        mut shutdown_rx: watch::Receiver<bool>,
        done_tx: watch::Sender<bool>,
    ) {
        loop {
            let cmd = tokio::select! {
                biased;
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        self.perform_shutdown().await;
                        break;
                    }
                    continue;
                }
                maybe_cmd = rx.recv() => {
                    match maybe_cmd {
                        Some(c) => c,
                        None => {
                            self.perform_shutdown().await;
                            break;
                        }
                    }
                }
            };
            match cmd {
                BridgeCmd::Status(tx) => {
                    let _ = tx.send(Ok(self.build_status_json()));
                }
                BridgeCmd::PairBegin(tx) => {
                    let res = self.cmd_pair_begin();
                    let _ = tx.send(res);
                }
                BridgeCmd::PairCancel(tx) => {
                    if let Some(ref link) = *self.link.lock() {
                        link.end_pairing();
                    }
                    let _ = tx.send(Ok(json!({"ok": true})));
                }
                BridgeCmd::DeviceForget(dev_b64, tx) => {
                    let res = self.cmd_device_forget(&dev_b64);
                    let _ = tx.send(res);
                }
                BridgeCmd::DeviceHereUri(dev_b64, tx) => {
                    let res = self.cmd_device_here_uri(&dev_b64);
                    let _ = tx.send(res);
                }
                BridgeCmd::UpdateSettings(values, tx) => {
                    let res = self.cmd_update_settings(values);
                    let _ = tx.send(res);
                }
                BridgeCmd::SetPanGuard(enabled, tx) => {
                    let res = self.cmd_set_pan_guard(enabled).await;
                    let _ = tx.send(res);
                }
                BridgeCmd::SaveMail(cfg_val, tx) => {
                    let res = self.cmd_save_mail(cfg_val).await;
                    let _ = tx.send(res);
                }
                BridgeCmd::ClearMail(tx) => {
                    let res = self.cmd_clear_mail().await;
                    let _ = tx.send(res);
                }
                BridgeCmd::SetEnabled(enabled) => {
                    let prev = {
                        let mut st = self.state.lock();
                        let p = st.enabled;
                        st.enabled = enabled;
                        p
                    };
                    if enabled != prev {
                        let maybe_link = self.link.lock().clone();
                        let maybe_relay = self.relay.lock().clone();
                        if enabled {
                            if let Some(link) = maybe_link {
                                let _ = link.start().await;
                            }
                            if let Some(relay) = maybe_relay {
                                relay.start();
                            }
                        } else {
                            if let Some(link) = maybe_link {
                                link.stop();
                            }
                            if let Some(relay) = maybe_relay {
                                relay.stop().await;
                            }
                        }
                    }
                }
                BridgeCmd::PushHostState(snapshot) => {
                    let devs: Vec<[u8; 8]> = {
                        let mut st = self.state.lock();
                        st.host = snapshot;
                        let devs: Vec<[u8; 8]> = st.phones.keys().copied().collect();
                        for d in &devs {
                            Self::send_state_and_avatar_locked(&mut st, d);
                        }
                        devs
                    };
                    for d in devs {
                        self.drain_incoming_for_phone(d);
                    }
                }
                BridgeCmd::PushReplyDelta {
                    turn,
                    text,
                    character,
                    follow_beat,
                } => {
                    let msg = json!({
                        "type": "reply",
                        "turn": turn,
                        "text": text,
                        "final": false,
                        "character": character,
                        "follow_beat": follow_beat,
                    });
                    for p in self.state.lock().phones.values() {
                        p.send(&msg);
                    }
                }
                BridgeCmd::PushReplyFinal {
                    turn,
                    text,
                    character,
                    voiced,
                } => {
                    let msg = json!({
                        "type": "reply",
                        "turn": turn,
                        "text": text,
                        "final": true,
                        "character": character,
                        "voiced": voiced,
                    });
                    for p in self.state.lock().phones.values() {
                        p.send(&msg);
                    }
                }
                BridgeCmd::PushReplyCancel { turn } => {
                    let msg = json!({"type": "cancel", "turn": turn});
                    for p in self.state.lock().phones.values() {
                        p.send(&msg);
                    }
                }
                BridgeCmd::PushAudioStart {
                    stream_id,
                    sample_rate,
                    channels,
                    is_bed,
                    bed_share,
                } => {
                    let routed_relay = self.relay.lock().as_ref().is_some_and(|r| {
                        r.active_device().is_some()
                            && r.audio_start(stream_id, sample_rate, channels, is_bed)
                    });
                    let mut st = self.state.lock();
                    if routed_relay {
                        st.audio_targets.insert(stream_id, AudioTarget::Relay);
                    } else if is_bed {
                        if let Some(ref mut bed) = st.bed {
                            bed.voice
                                .start_bed(stream_id, sample_rate, channels, bed_share);
                            bed.bed_stream = Some(stream_id);
                            st.audio_targets.insert(stream_id, AudioTarget::Bed);
                        }
                    } else if let Some(ref call) = st.call {
                        call.voice.start_stream(stream_id, sample_rate, channels);
                        st.audio_targets.insert(stream_id, AudioTarget::Call);
                    } else if let Some(ref bed) = st.bed {
                        bed.voice.start_stream(stream_id, sample_rate, channels);
                        st.audio_targets.insert(stream_id, AudioTarget::Bed);
                    }
                }
                BridgeCmd::PushAudioChunk { stream_id, pcm } => {
                    let target = self.state.lock().audio_targets.get(&stream_id).copied();
                    match target {
                        Some(AudioTarget::Relay) => {
                            if let Some(ref relay) = *self.relay.lock() {
                                relay.audio_chunk(stream_id, &pcm);
                            }
                        }
                        Some(AudioTarget::Call) => {
                            if let Some(ref call) = self.state.lock().call {
                                call.voice.push_chunk(stream_id, &pcm);
                            }
                        }
                        Some(AudioTarget::Bed) => {
                            if let Some(ref bed) = self.state.lock().bed {
                                bed.voice.push_chunk(stream_id, &pcm);
                            }
                        }
                        None => {}
                    }
                }
                BridgeCmd::PushAudioEnd { stream_id, whole } => {
                    let target = self.state.lock().audio_targets.remove(&stream_id);
                    match target {
                        Some(AudioTarget::Relay) => {
                            if let Some(ref relay) = *self.relay.lock() {
                                relay.audio_end(stream_id, whole);
                            }
                        }
                        Some(AudioTarget::Call) => {
                            if let Some(ref call) = self.state.lock().call {
                                if whole {
                                    call.voice.end_stream(stream_id);
                                } else {
                                    call.voice.cancel_stream(stream_id);
                                }
                            }
                        }
                        Some(AudioTarget::Bed) => {
                            if let Some(ref mut bed) = self.state.lock().bed {
                                if bed.bed_stream == Some(stream_id) {
                                    bed.voice.end_bed(stream_id);
                                    bed.bed_stream = None;
                                } else if whole {
                                    bed.voice.end_stream(stream_id);
                                } else {
                                    bed.voice.cancel_stream(stream_id);
                                }
                            }
                        }
                        None => {}
                    }
                }
                BridgeCmd::Shutdown => {
                    self.perform_shutdown().await;
                    break;
                }
            }
        }
        let _ = done_tx.send(true);
    }

    fn build_status_json(&self) -> Value {
        let store = self.store.lock();
        let devices: Vec<Value> = store.devices.values().map(make_device_summary).collect();
        let find = store.find().to_owned();
        let mapped_ipv4 = store
            .settings
            .get("mapped_ipv4")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let relay_endpoint = store
            .settings
            .get("relay_endpoint")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let relay_bluetooth = store
            .settings
            .get("relay_bluetooth")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let relay_remote = store
            .settings
            .get("relay_remote")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let bt_pan_guard = store
            .settings
            .get("bt_pan_guard")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mail_cfg = store.mail_config().ok().flatten();
        drop(store);

        let st = self.state.lock();
        let phones: Vec<Value> = st
            .phones
            .values()
            .filter(|p| p.connected())
            .map(|p| json!({"name": p.device.name, "doing": p.doing_label()}))
            .collect();
        let mail_note = st.mail_note.clone();
        let bt_pan_prot = st.bt_pan_protected;
        drop(st);

        let (away, pairing) = match self.link.lock().as_ref() {
            Some(l) => {
                let h = l.here(false);
                (
                    h.get("away").cloned().unwrap_or_else(|| json!([])),
                    l.pairing_status(),
                )
            }
            None => (json!([]), json!({"active": false, "uri": "", "expires_at": 0.0})),
        };

        let presets: Map<String, Value> = MAIL_PRESETS
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Value::from(*v)))
            .collect();
        let mail_config_json = match mail_cfg {
            Some(c) => {
                let provider = MAIL_PRESETS
                    .iter()
                    .find(|(_, h)| !h.is_empty() && h.eq_ignore_ascii_case(&c.host))
                    .map(|(name, _)| *name)
                    .unwrap_or("Custom IMAP");
                json!({
                    "host": c.host,
                    "port": c.port,
                    "user": c.user,
                    "has_password": !c.password.is_empty(),
                    "provider": provider,
                })
            }
            None => json!({
                "host": "",
                "port": 993,
                "user": "",
                "has_password": false,
                "provider": "",
            }),
        };

        json!({
            "phones": phones,
            "devices": devices,
            "away": away,
            "find": find,
            "mapped_ipv4": mapped_ipv4,
            "relay_endpoint": relay_endpoint,
            "relay_bluetooth": relay_bluetooth,
            "relay_remote": relay_remote,
            "bt_pan_available": bt_pan_prot.is_some(),
            "bt_pan_protected": bt_pan_prot.unwrap_or(false),
            "bt_pan_guard": bt_pan_guard,
            "endpoints": self.sink.list_audio_endpoints(),
            "starts_with_windows": self.sink.autostart_enabled(),
            "mail_presets": Value::Object(presets),
            "mail_config": mail_config_json,
            "mail_note": mail_note,
            "pairing": pairing,
        })
    }

    fn cmd_pair_begin(&self) -> Result<Value> {
        let link = self
            .link
            .lock()
            .clone()
            .ok_or_else(|| anyhow!("mobile link not initialized"))?;
        let (uri, expires_at, matrix) = link.begin_pairing()?;
        Ok(json!({
            "uri": uri,
            "expires_at": expires_at,
            "qr_matrix": matrix,
        }))
    }

    fn cmd_device_forget(&self, dev_b64: &str) -> Result<Value> {
        let raw = unb64(dev_b64)?;
        if raw.len() != 8 {
            bail!("invalid device id");
        }
        let mut dev = [0u8; 8];
        dev.copy_from_slice(&raw);
        let _ = self.store.lock().forget(&dev)?;
        if let Some(ref link) = *self.link.lock() {
            link.forget_device(&dev);
        }
        if let Some(ref relay) = *self.relay.lock() {
            relay.forget_device(&dev);
        }
        let (ended_call, disconnected_hex) = {
            let mut st = self.state.lock();
            if st.bed.as_ref().is_some_and(|b| b.dev == dev) {
                Self::drop_bed_locked(&mut st);
            }
            let call = if st.call.as_ref().is_some_and(|c| c.dev == dev) {
                Self::take_call_locked(&mut st)
            } else {
                None
            };
            let disc_hex = st
                .phones
                .remove(&dev)
                .filter(|p| p.peer_linked || p.has_any_link())
                .map(|p| p.device.dev_hex());
            (call, disc_hex)
        };
        if let Some(call) = ended_call {
            self.finish_call_uplink(call);
        }
        if let Some(dev_hex) = disconnected_hex {
            self.sink.on_peer_disconnected(&dev_hex);
        }
        let remaining: Vec<Device> = self.store.lock().devices.values().cloned().collect();
        self.sink.on_paired_devices_changed(remaining);
        Ok(json!({"ok": true}))
    }

    fn cmd_device_here_uri(&self, dev_b64: &str) -> Result<Value> {
        let raw = unb64(dev_b64)?;
        if raw.len() != 8 {
            bail!("invalid device id");
        }
        let mut dev = [0u8; 8];
        dev.copy_from_slice(&raw);
        let device = self
            .store
            .lock()
            .devices
            .get(&dev)
            .cloned()
            .ok_or_else(|| anyhow!("device not found"))?;
        let link = self
            .link
            .lock()
            .clone()
            .ok_or_else(|| anyhow!("mobile link not initialized"))?;
        let here_val = link.here(false);
        let beacon_here = BeaconHere::from_here_value(&here_val)?;
        let has_away = !beacon_here.away.is_empty();
        let uri = encode_here_uri(&device.key, &device.dev, &beacon_here)?;
        let matrix = qr_matrix(&uri)?;
        Ok(json!({
            "uri": uri,
            "has_away": has_away,
            "qr_matrix": matrix,
        }))
    }

    fn cmd_update_settings(&self, values: Value) -> Result<Value> {
        let Some(obj) = values.as_object() else {
            bail!("settings update must be a JSON object");
        };
        let mut allowed = Map::new();
        for key in [
            "relay_endpoint",
            "relay_bluetooth",
            "relay_remote",
            "find",
            "mapped_ipv4",
        ] {
            if let Some(v) = obj.get(key) {
                allowed.insert(key.to_owned(), v.clone());
            }
        }
        if let Some(sw) = obj.get("starts_with_windows").and_then(Value::as_bool) {
            self.sink.set_autostart(sw)?;
        }
        if !allowed.is_empty() {
            self.store.lock().update_settings(allowed)?;
        }
        Ok(json!({
            "ok": true,
            "status": self.build_status_json(),
        }))
    }

    async fn cmd_set_pan_guard(&self, enabled: bool) -> Result<Value> {
        let mut upd = Map::new();
        upd.insert("bt_pan_guard".to_owned(), Value::from(enabled));
        self.store.lock().update_settings(upd)?;
        let (ok, st) = tokio::task::spawn_blocking(move || bt_pan::set_protected(enabled))
            .await
            .unwrap_or((false, bt_pan::PanStatus::default()));
        self.state.lock().bt_pan_protected = st.available.then_some(st.protected);
        let message = if !st.available {
            "bt_pan_unavailable"
        } else if ok {
            if enabled {
                "bt_pan_enabled"
            } else {
                "bt_pan_disabled"
            }
        } else {
            "bt_pan_failed"
        };
        Ok(json!({
            "ok": ok,
            "available": st.available,
            "protected": st.protected,
            "message": message,
        }))
    }

    async fn cmd_save_mail(&self, cfg_val: Value) -> Result<Value> {
        let user = cfg_val
            .get("user")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let mut host = cfg_val
            .get("host")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let mut port: u16 = match cfg_val.get("port") {
            None | Some(Value::Null) => 0,
            Some(v) => {
                let raw = v
                    .as_u64()
                    .ok_or_else(|| anyhow!("mail port must be a valid integer"))?;
                u16::try_from(raw).map_err(|_| anyhow!("mail port out of range (0..=65535)"))?
            }
        };
        if host.is_empty() && !user.is_empty() {
            if let Some((inferred_host, inferred_port)) = infer_imap_host(&user, true) {
                host = inferred_host;
                if port == 0 {
                    port = inferred_port;
                }
            }
        }
        if port == 0 {
            port = 993;
        }
        let given_pw = cfg_val
            .get("password")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let password = if !given_pw.is_empty() {
            given_pw
        } else {
            self.store
                .lock()
                .mail_config()
                .ok()
                .flatten()
                .map(|c| c.password)
                .unwrap_or_default()
        };
        if user.is_empty() || password.is_empty() {
            bail!("mail user and password are required");
        }
        let cfg = MailConfig {
            host,
            port,
            user,
            password,
        };
        let test = cfg_val.get("test").and_then(Value::as_bool).unwrap_or(false);
        let link = self
            .link
            .lock()
            .clone()
            .ok_or_else(|| anyhow!("mobile link not initialized"))?;
        if test {
            if cfg.host.is_empty() {
                return Ok(json!({"ok": false, "message": "mail_host_required"}));
            }
            let ok = link.publish_mail(Some(cfg)).await;
            if !ok {
                return Ok(json!({"ok": false, "message": "mail_test_failed"}));
            }
            // publish_mail already persisted mail_dpapi, mail_published, and mail_due.
            return Ok(json!({"ok": true, "message": "mail_saved"}));
        }
        link.save_mail(Some(cfg)).await?;
        Ok(json!({"ok": true, "message": "mail_saved"}))
    }

    async fn cmd_clear_mail(&self) -> Result<Value> {
        let link = self
            .link
            .lock()
            .clone()
            .ok_or_else(|| anyhow!("mobile link not initialized"))?;
        link.save_mail(None).await?;
        Ok(json!({"ok": true}))
    }
}

/// Sanitizes `life_state` AND normalizes device night aliases (`dark_room_screen`/`dark_room`, `phone_above_face`/`above_face`).
pub fn sanitize_life_state(msg: &Value) -> Option<Value> {
    let obj = msg.as_object()?;
    let mut out = Map::new();
    if let Some(ts) = obj.get("ts").and_then(Value::as_f64).filter(|v| v.is_finite()) {
        out.insert("ts".to_owned(), Value::from(ts));
    }
    let mut has_section = false;
    for key in ["network", "motion", "head", "device"] {
        if let Some(sec) = obj.get(key).and_then(Value::as_object) {
            if !sec.is_empty() {
                let cleaned = sanitize_life_section(key, sec);
                if !cleaned.is_empty() {
                    out.insert(key.to_owned(), Value::Object(cleaned));
                    has_section = true;
                }
            }
        }
    }
    if let Some(br) = obj.get("ble_returned_room").and_then(Value::as_object) {
        if let Some(mins) = parse_positive_int(br.get("away_minutes")) {
            out.insert(
                "ble_returned_room".to_owned(),
                json!({"away_minutes": mins}),
            );
            has_section = true;
        }
    }
    if let Some(loc) = obj.get("location").and_then(sanitize_location) {
        out.insert("location".to_owned(), loc);
        has_section = true;
    }
    has_section.then_some(Value::Object(out))
}

fn sanitize_life_section(key: &str, section: &Map<String, Value>) -> Map<String, Value> {
    let mut clean = section.clone();
    match key {
        "head" => {
            if let Some(val) = clean.get("micro_motion").cloned() {
                match val.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(s) => {
                        clean.insert("micro_motion".to_owned(), Value::from(s));
                    }
                    None => {
                        clean.remove("micro_motion");
                    }
                }
            }
        }
        "device" => {
            for bkey in [
                "dark_room_screen",
                "dark_room",
                "single_earbud_off",
                "phone_above_face",
                "above_face",
                "earbud_connected",
                "earbud_just_connected",
                "focus_mode",
            ] {
                if clean.get(bkey).is_some_and(|v| !v.is_boolean()) {
                    clean.remove(bkey);
                }
            }
            // Wire bug fix #4: normalize `dark_room_screen`<->`dark_room` & `phone_above_face`<->`above_face`!
            if let Some(v) = clean
                .get("dark_room_screen")
                .or_else(|| clean.get("dark_room"))
                .and_then(Value::as_bool)
            {
                clean.insert("dark_room_screen".to_owned(), Value::from(v));
                clean.insert("dark_room".to_owned(), Value::from(v));
            }
            if let Some(v) = clean
                .get("phone_above_face")
                .or_else(|| clean.get("above_face"))
                .and_then(Value::as_bool)
            {
                clean.insert("phone_above_face".to_owned(), Value::from(v));
                clean.insert("above_face".to_owned(), Value::from(v));
            }
            if let Some(val) = clean.get("charger_event").cloned() {
                match val.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(s) => {
                        clean.insert("charger_event".to_owned(), Value::from(s));
                    }
                    None => {
                        clean.remove("charger_event");
                    }
                }
            }
        }
        "motion" => {
            if let Some(raw) = clean.get("stairs_climbed_floors").cloned() {
                if let Some(floors) = parse_positive_int(Some(&raw)) {
                    clean.insert("stairs_climbed_floors".to_owned(), Value::from(floors));
                } else {
                    clean.remove("stairs_climbed_floors");
                }
            }
        }
        _ => {}
    }
    clean
}

fn parse_positive_int(val: Option<&Value>) -> Option<i64> {
    let v = val?;
    if v.is_boolean() {
        return None;
    }
    let f = v.as_f64()?;
    if !f.is_finite() {
        return None;
    }
    let rounded = f.round() as i64;
    (rounded > 0).then_some(rounded)
}

pub fn sanitize_location(val: &Value) -> Option<Value> {
    let obj = val.as_object()?;
    let lat = obj.get("lat").and_then(Value::as_f64)?;
    let lon = obj.get("lon").and_then(Value::as_f64)?;
    if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
        return None;
    }
    let mut clean = Map::new();
    clean.insert("lat".to_owned(), Value::from(lat));
    clean.insert("lon".to_owned(), Value::from(lon));
    for key in ["city", "district", "admin_area", "country", "source", "event"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            let trimmed: String = s.trim().chars().take(64).collect();
            if !trimmed.is_empty() {
                clean.insert(key.to_owned(), Value::from(trimmed));
            }
        }
    }
    if let Some(raw_sample) = obj.get("sampled_at") {
        let s = raw_sample.as_f64().filter(|v| v.is_finite())?;
        clean.insert("sampled_at".to_owned(), Value::from(s));
    }
    if let Some(acc) = obj.get("accuracy_m").and_then(Value::as_f64) {
        if acc.is_finite() && acc > 0.0 {
            clean.insert("accuracy_m".to_owned(), Value::from(acc));
        }
    }
    Some(Value::Object(clean))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[derive(Default)]
    struct MockHostSink {
        telemetry: Mutex<Vec<(String, &'static str, Value)>>,
        head_poses: Mutex<Vec<(String, f32, f32, f32, u64)>>,
        messages: Mutex<Vec<UserMessageInput>>,
        call_uplink: Mutex<Vec<(u32, Vec<u8>)>>,
        connected_peers: Mutex<Vec<String>>,
        disconnected_peers: Mutex<Vec<String>>,
        playback_results: Mutex<Vec<PlaybackResult>>,
    }

    impl MobileHostSink for MockHostSink {
        fn on_user_message<'a>(&'a self, input: UserMessageInput) -> RelayBoxFuture<'a, Result<UserMessageReply>> {
            self.messages.lock().push(input);
            Box::pin(async {
                Ok(UserMessageReply {
                    accepted: true,
                    turn_id: Some(1),
                    reply: "hello back".to_owned(),
                    emotion: None,
                    voice_allowed: false,
                    cancelled: false,
                    sleep_active: None,
                })
            })
        }

        fn on_stt<'a>(&'a self, _: String, _: String, _: Vec<u8>) -> RelayBoxFuture<'a, Result<SttResult>> {
            Box::pin(async {
                Ok(SttResult {
                    master: true,
                    text: "spoken".to_owned(),
                    reason: String::new(),
                })
            })
        }

        fn on_camera_frame<'a>(&'a self, _: CameraFrameInput) -> RelayBoxFuture<'a, Result<()>> {
            Box::pin(async { Ok(()) })
        }

        fn on_call_audio_uplink(&self, _session_hex: &str, stream_id: u32, pcm: Vec<u8>) {
            self.call_uplink.lock().push((stream_id, pcm));
        }

        fn on_telemetry(&self, session_hex: String, kind: &'static str, payload: Value) -> RelayBoxFuture<'_, Result<Value>> {
            self.telemetry.lock().push((session_hex, kind, payload));
            Box::pin(async { Ok(json!({"accepted": true})) })
        }

        fn on_head_pose(&self, session_hex: String, yaw: f32, pitch: f32, roll: f32, ts_ms: u64) {
            self.head_poses.lock().push((session_hex, yaw, pitch, roll, ts_ms));
        }

        fn on_sleep_toggle<'a>(&'a self, _: String, on: bool) -> RelayBoxFuture<'a, Result<Value>> {
            Box::pin(async move { Ok(json!({"active": on, "enabled": true})) })
        }

        fn on_relay_lease<'a>(&'a self, _: RelayLeaseRequest) -> RelayBoxFuture<'a, Result<bool>> {
            Box::pin(async { Ok(true) })
        }

        fn on_tts_request<'a>(&'a self, _: String, _: Option<String>, _: Option<i64>) -> RelayBoxFuture<'a, Result<Vec<u8>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn on_peer_connected(&self, session_hex: &str) {
            self.connected_peers.lock().push(session_hex.to_owned());
        }

        fn on_peer_disconnected(&self, session_hex: &str) {
            self.disconnected_peers.lock().push(session_hex.to_owned());
        }

        fn on_playback_result(&self, result: PlaybackResult) {
            self.playback_results.lock().push(result);
        }
    }

    #[tokio::test]
    async fn wire_bug_regressions_all_four_fixes_and_panel_handles() {
        let dir = std::env::temp_dir().join(format!(
            "wife_mobile_bridge_{}",
            crate::crypto::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sink = Arc::new(MockHostSink::default());
        let (svc, handle) = MobileBridgeService::start(
            MobileBridgeConfig {
                data_dir: dir.clone(),
                link_port: Some(0),
                local_dht: true,
                enabled: true,
            },
            Arc::clone(&sink) as Arc<dyn MobileHostSink>,
            None,
        )
        .await
        .unwrap();

        let dev = svc
            .store
            .lock()
            .add([1, 2, 3, 4, 5, 6, 7, 8], "TestPhone".to_owned(), [7u8; 32])
            .unwrap();
        svc.ensure_phone(&dev);

        // Panel handle methods: status, pair_begin, pair_cancel, device_here_uri, update_settings.
        let status = handle.status().await.unwrap();
        assert_eq!(status["devices"].as_array().unwrap().len(), 1);
        let pair = handle.pair_begin().await.unwrap();
        assert!(pair["uri"].as_str().unwrap().starts_with("wife://pair?v=1&pc="));
        assert!(!pair["qr_matrix"].as_array().unwrap().is_empty());
        assert_eq!(handle.pair_cancel().await.unwrap()["ok"], true);
        let here = handle.device_here_uri(&dev.dev_b64()).await.unwrap();
        assert!(here["uri"].as_str().unwrap().starts_with("wife://here?v=1&d="));

        // Bug fix #1: `relay-listen` accepted identically to `relay` without panic/drop.
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "relay-listen", "on": true}),
            PathKind::Wireless,
        );

        // Bug fix #2: iOS/Android `head_pose` wired to MobileHostSink.
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "head_pose", "yaw_deg": 15.0, "pitch_deg": -2.5, "roll_deg": 1.0, "ts_ms": 1700000000123u64}),
            PathKind::Wireless,
        );
        assert_eq!(sink.head_poses.lock().len(), 1);
        assert_eq!(sink.head_poses.lock()[0].1, 15.0);

        // Bug fix #3: Android flat `heart_rate`, `location`, `spatial_state`, and `health.vitals`.
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "heart_rate", "source": "android_health_connect", "bpm": 74.0, "quality": "good", "ts_ms": 1700000000000i64}),
            PathKind::Wireless,
        );
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "location", "lat": 35.68, "lon": 139.76, "city": "Tokyo", "source": "android_gps", "sampled_at": 1700000000.0}),
            PathKind::Wireless,
        );
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "spatial_state", "enabled": true, "spatializer_available": true, "head_tracker_available": true}),
            PathKind::Wireless,
        );
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "health", "ts": 1700000000.0, "vitals": {"hrv_rmssd_ms": 48.2}}),
            PathKind::Wireless,
        );

        // Bug fix #4: `dark_room_screen` <-> `dark_room` and `phone_above_face` <-> `above_face`.
        svc.handle_phone_message(
            dev.dev,
            json!({"type": "life_state", "device": {"dark_room_screen": true, "phone_above_face": true}}),
            PathKind::Wireless,
        );

        tokio::time::sleep(Duration::from_millis(100)).await;
        let tele = sink.telemetry.lock();
        assert!(tele.iter().any(|(_, k, v)| *k == "biometrics" && v["bpm"] == 74.0));
        assert!(tele.iter().any(|(_, k, v)| *k == "health" && v["vitals"]["hrv_rmssd_ms"] == 48.2));
        assert!(tele.iter().any(|(_, k, v)| *k == "life_state" && v["location"]["city"] == "Tokyo"));
        assert!(tele.iter().any(|(_, k, v)| *k == "life_state" && v["head"]["spatial_enabled"] == true));
        assert!(tele.iter().any(|(_, k, v)| {
            *k == "life_state"
                && v["device"]["dark_room"] == true
                && v["device"]["dark_room_screen"] == true
                && v["device"]["above_face"] == true
                && v["device"]["phone_above_face"] == true
        }));

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn connect_test_udp_phone(
        svc: &Arc<MobileBridgeService>,
        dev: &Device,
        sid: [u8; 4],
    ) -> (tokio::net::UdpSocket, Arc<Session>) {
        use crate::crypto::{b64, open_sealed, seal_json, stamp_value, X25519Key};
        use crate::session::{SessionCallbacks, SessionConfig};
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
            .session_keys(&e_pc, &dev.key, &sid, &e_phone.public_bytes(), &e_pc)
            .unwrap();

        let std_sock = phone_sock.local_addr().unwrap();
        let tx_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let _ = std_sock;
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

    #[tokio::test]
    async fn p0_1_and_p0_3_bye_preserves_link_on_closed_and_flushes_call_eof() {
        let dir = std::env::temp_dir().join(format!("wife_mobile_p0_1_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        let sink = Arc::new(MockHostSink::default());
        let (svc, handle) = MobileBridgeService::start(
            MobileBridgeConfig {
                data_dir: dir.clone(),
                link_port: Some(0),
                local_dht: true,
                enabled: true,
            },
            Arc::clone(&sink) as Arc<dyn MobileHostSink>,
            None,
        )
        .await
        .unwrap();

        let dev = svc
            .store
            .lock()
            .add([11; 8], "PhoneOne".to_owned(), [22; 32])
            .unwrap();
        svc.ensure_phone(&dev);

        let (_sock, phone_sess) = connect_test_udp_phone(&svc, &dev, [1, 2, 3, 4]).await;
        assert_eq!(svc.link.lock().as_ref().unwrap().active_session_count(), 1);

        // Start call over UDP so call state is active, then send KIND_BYE from phone.
        phone_sess
            .send_json(&json!({"type": "call", "on": true, "near": true}))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(svc.state.lock().call.is_some());

        phone_sess.hang_up();
        tokio::time::sleep(Duration::from_millis(120)).await;

        assert_eq!(svc.link.lock().as_ref().unwrap().active_session_count(), 0);
        assert!(svc.state.lock().phones[&dev.dev].session.is_none());
        assert!(svc.state.lock().call.is_none());
        assert!(
            sink.call_uplink.lock().iter().any(|(_, pcm)| pcm.is_empty()),
            "expected 0-byte call uplink EOF on KIND_BYE disconnect"
        );

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn p0_2_device_forget_hangs_up_udp_and_flushes_call_eof() {
        let dir = std::env::temp_dir().join(format!("wife_mobile_p0_2_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        let sink = Arc::new(MockHostSink::default());
        let (svc, handle) = MobileBridgeService::start(
            MobileBridgeConfig {
                data_dir: dir.clone(),
                link_port: Some(0),
                local_dht: true,
                enabled: true,
            },
            Arc::clone(&sink) as Arc<dyn MobileHostSink>,
            None,
        )
        .await
        .unwrap();

        let dev = svc
            .store
            .lock()
            .add([12; 8], "PhoneTwo".to_owned(), [23; 32])
            .unwrap();
        svc.ensure_phone(&dev);
        let (_sock, phone_sess) = connect_test_udp_phone(&svc, &dev, [4, 3, 2, 1]).await;
        phone_sess
            .send_json(&json!({"type": "call", "on": true}))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(svc.state.lock().call.is_some());

        handle.device_forget(&dev.dev_b64()).await.unwrap();
        assert_eq!(svc.link.lock().as_ref().unwrap().active_session_count(), 0);
        assert!(svc.state.lock().call.is_none());
        assert!(!svc.state.lock().phones.contains_key(&dev.dev));
        assert!(
            sink.call_uplink.lock().iter().any(|(_, pcm)| pcm.is_empty()),
            "expected 0-byte call uplink EOF on device_forget"
        );

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn p0_3_incoming_drains_on_host_awake_and_p0_4_audio_target_and_p0_6_mail() {
        let dir = std::env::temp_dir().join(format!("wife_mobile_p0_346_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        let sink = Arc::new(MockHostSink::default());
        let (svc, handle) = MobileBridgeService::start(
            MobileBridgeConfig {
                data_dir: dir.clone(),
                link_port: Some(0),
                local_dht: true,
                enabled: true,
            },
            Arc::clone(&sink) as Arc<dyn MobileHostSink>,
            None,
        )
        .await
        .unwrap();

        let dev = svc
            .store
            .lock()
            .add([13; 8], "PhoneThree".to_owned(), [24; 32])
            .unwrap();
        svc.ensure_phone(&dev);

        // Stage an unconsumed incoming message while host is asleep.
        svc.state
            .lock()
            .phones
            .get(&dev.dev)
            .unwrap()
            .outbox
            .enqueue(&json!({
                "type": "say",
                "id": "staged-1",
                "t": 1700000000000i64,
                "character": "char_a",
                "text": "queued while sleeping"
            }))
            .unwrap();

        // Host wakes up -> PushHostState must drain incoming/ automatically!
        handle.push_host_state(HostStateSnapshot {
            name: "Her".to_owned(),
            character: "char_a".to_owned(),
            awake: true,
            ..Default::default()
        });
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(sink.messages.lock().len(), 1);
        assert_eq!(sink.messages.lock()[0].msg_id, "staged-1");
        assert!(svc.state.lock().phones[&dev.dev].outbox.seen("staged-1"));
        assert!(svc.state.lock().phones[&dev.dev].outbox.incoming().is_empty());

        // P0-4: Audio stream stays pinned to the start target across chunks and clears on end.
        let (_sock, phone_sess) = connect_test_udp_phone(&svc, &dev, [7, 7, 7, 7]).await;
        phone_sess
            .send_json(&json!({"type": "call", "on": true}))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        handle.push_audio_start(77, 48_000, 2, false, 0.0);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(
            svc.state.lock().audio_targets.get(&77).copied(),
            Some(AudioTarget::Call)
        );
        handle.push_audio_chunk(77, vec![0u8; 960 * 4]);
        handle.push_audio_end(77, true);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(!svc.state.lock().audio_targets.contains_key(&77));

        // P0-6: save_mail infers host from email when host is blank and defaults port to 993.
        let res = handle
            .save_mail(json!({
                "user": "alice@gmail.com",
                "host": "",
                "port": 0,
                "password": "app-password",
                "test": false
            }))
            .await
            .unwrap();
        assert_eq!(res["ok"], true);
        let saved = svc.store.lock().mail_config().unwrap().unwrap();
        assert_eq!(saved.host, "imap.gmail.com");
        assert_eq!(saved.port, 993);

        // P1-3: out-of-range mail port (>65535) must be rejected instead of truncated.
        let bad_port = handle
            .save_mail(json!({
                "user": "alice@gmail.com",
                "host": "imap.gmail.com",
                "port": 70000,
                "password": "app-password",
                "test": false
            }))
            .await;
        assert!(bad_port.is_err());

        handle.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn p0_2_shutdown_breaks_mobile_bridge_service_arc_cycle() {
        let dir = std::env::temp_dir().join(format!("wife_mobile_p0_2_drop_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        let sink = Arc::new(MockHostSink::default());
        let (svc, handle) = MobileBridgeService::start(
            MobileBridgeConfig {
                data_dir: dir.clone(),
                link_port: Some(0),
                local_dht: true,
                enabled: true,
            },
            Arc::clone(&sink) as Arc<dyn MobileHostSink>,
            None,
        )
        .await
        .unwrap();

        let weak = Arc::downgrade(&svc);
        drop(svc);
        assert!(weak.upgrade().is_some());

        handle.shutdown();
        drop(handle);
        for _ in 0..40 {
            if weak.upgrade().is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            weak.upgrade().is_none(),
            "MobileBridgeService Arc cycle must break completely on Shutdown"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn peer_lifecycle_sleep_peer_and_playback_receipt_callbacks_fire() {
        let dir = std::env::temp_dir().join(format!("wife_mobile_r5_hooks_{}", now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        let sink = Arc::new(MockHostSink::default());
        let (svc, handle) = MobileBridgeService::start(
            MobileBridgeConfig {
                data_dir: dir.clone(),
                link_port: Some(0),
                local_dht: true,
                enabled: true,
            },
            Arc::clone(&sink) as Arc<dyn MobileHostSink>,
            None,
        )
        .await
        .unwrap();

        assert!(!handle.has_active_sleep_peer());
        let dev = svc
            .store
            .lock()
            .add([21; 8], "HookPhone".to_owned(), [33; 32])
            .unwrap();
        svc.ensure_phone(&dev);

        let (_sock, phone_sess) = connect_test_udp_phone(&svc, &dev, [5, 6, 7, 8]).await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(*sink.connected_peers.lock(), vec![dev.dev_hex()]);
        assert!(!handle.has_active_sleep_peer());

        phone_sess
            .send_json(&json!({"type": "sleep", "on": true}))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(handle.has_active_sleep_peer());

        svc.handle_playback_result(PlaybackResult {
            stream_id: 99,
            whole: true,
            sample: 24_000,
            is_final: true,
        });
        assert_eq!(
            *sink.playback_results.lock(),
            vec![PlaybackResult {
                stream_id: 99,
                whole: true,
                sample: 24_000,
                is_final: true,
            }]
        );

        phone_sess.hang_up();
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(!handle.has_active_sleep_peer());
        assert_eq!(*sink.disconnected_peers.lock(), vec![dev.dev_hex()]);

        handle.shutdown_and_wait().await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
