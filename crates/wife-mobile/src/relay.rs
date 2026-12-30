//! Desktop audio relay & transport arbiter (`USB > Wireless > BLE`) with pluggable loopback capture.

use crate::ble::{self, BleTransport};
use crate::config::TransportConfig;
use crate::crypto::random_bytes;
use crate::net::is_bt_pan_ipv4;
use crate::relay_wire::{
    encode_metadata, BleWire, RelayRecord, UsbWire, BLE_MEDIA_20MS_SIZE, HEADER_SIZE, TRACK_BED,
    TRACK_CONTROL, TRACK_MEDIA, TRACK_MESSAGE, TRACK_WIFE, TRACK_WIFE_STEREO,
};
use crate::session::Session;
use crate::store::{Device, Store};
use crate::usbmux;
use crate::voice::{bytes_le_to_i16, i16_to_bytes_le, RelayOpusEncoder, SincResampler, VOICE_RATE};
use anyhow::Result;
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

pub const CAPTURE_FRAME_SAMPLES: usize = 480; // 10 ms at 48 kHz
pub const CAPTURE_FRAME_BYTES: usize = CAPTURE_FRAME_SAMPLES * 2 * 2; // 48 kHz stereo s16le

pub type RelayBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Pluggable desktop loopback PCM source (`wife-services::drivers::wasapi_in::ProcessLoopbackCapture`).
pub trait RelayAudioSource: Send {
    fn read_pcm_exact<'a>(&'a mut self, byte_len: usize) -> RelayBoxFuture<'a, Result<Vec<u8>>>;
    fn stop(&mut self);
}

pub trait RelayCaptureFactory: Send + Sync {
    fn open_endpoint<'a>(
        &'a self,
        endpoint_id: &'a str,
    ) -> RelayBoxFuture<'a, Result<Box<dyn RelayAudioSource>>>;
}

/// Callback interface from Relay into `MobileBridgeService`.
pub trait RelayHostCallbacks: Send + Sync {
    fn on_usb_chat(&self, wire: Arc<UsbWire>, connected: bool);
    fn on_ble_chat(&self, wire: Arc<BleWire>, connected: bool);
    fn on_wire_message(&self, dev: [u8; 8], kind: PathKind, message: Value);
    fn on_head_pose(&self, dev: [u8; 8], payload: Value);
    fn on_relay_lease<'a>(
        &'a self,
        req: RelayLeaseRequest,
    ) -> RelayBoxFuture<'a, Result<bool>>;
    fn on_sleep_request<'a>(&'a self, dev_hex: String, on: bool) -> RelayBoxFuture<'a, bool>;
    fn on_playback_result(&self, stream_id: u64, whole: bool, sample: u64, is_final: bool);
}

#[derive(Debug, Clone)]
pub struct RelayLeaseRequest {
    pub route: String,
    pub phone_hex: String,
    pub ready: bool,
    pub network: String,
    pub metered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathKind {
    Usb,
    Wireless,
    Bluetooth,
}

impl PathKind {
    pub fn priority(self) -> u8 {
        match self {
            Self::Usb => 2,
            Self::Wireless => 1,
            Self::Bluetooth => 0,
        }
    }

    pub fn raw_pcm(self) -> bool {
        matches!(self, Self::Usb)
    }

    pub fn dedicated(self) -> bool {
        matches!(self, Self::Usb | Self::Bluetooth)
    }
}

pub enum PathWire {
    Usb(Arc<UsbWire>),
    Wireless {
        device: Device,
        session: Arc<Session>,
    },
    Bluetooth(Arc<BleWire>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryMode {
    BestEffort,
    Reliable,
}

impl PathWire {
    pub fn device(&self) -> &Device {
        match self {
            Self::Usb(w) => &w.device,
            Self::Wireless { device, .. } => device,
            Self::Bluetooth(w) => &w.device,
        }
    }

    pub fn wireless_allowed(&self, allow_remote: bool) -> bool {
        let Self::Wireless { session, .. } = self else {
            return true;
        };
        if session.is_closed() {
            return false;
        }
        match session.addr().ip() {
            IpAddr::V4(v4) => v4.is_private() || v4.is_loopback() || v4.is_link_local(),
            IpAddr::V6(v6) => {
                if let Some(v4) = v6.to_ipv4_mapped() {
                    v4.is_private() || v4.is_loopback() || v4.is_link_local()
                } else {
                    let is_ll = (v6.segments()[0] & 0xffc0) == 0xfe80;
                    let is_global = (v6.segments()[0] & 0xe000) == 0x2000;
                    is_ll || (is_global && allow_remote)
                }
            }
        }
    }

    pub fn send(&self, data: Vec<u8>, mode: DeliveryMode, allow_remote: bool) -> bool {
        let reliable = matches!(mode, DeliveryMode::Reliable);
        match self {
            Self::Usb(w) => w.send_record(data),
            Self::Bluetooth(w) => w.send_record(data, reliable),
            Self::Wireless { session, .. } => {
                if !self.wireless_allowed(allow_remote) {
                    return false;
                }
                if reliable {
                    session.send_relay_message(&data)
                } else {
                    session.send_relay_audio(&data)
                }
            }
        }
    }

    pub fn close_dedicated(&self) {
        match self {
            Self::Usb(w) => w.close(),
            Self::Bluetooth(w) => w.close(),
            Self::Wireless { .. } => {}
        }
    }
}

pub struct RelayPath {
    pub id: u64,
    pub wire: PathWire,
    pub kind: PathKind,
    pub route: u64,
    pub ready_at: Option<Instant>,
    pub fault: bool,
    pub chat: bool,
    pub media_gen: u64,
    pub media_ms: u32,
    pub rtt_ms: f64,
    pub loss_rate: f64,
}

impl RelayPath {
    pub fn quality_rank(&self) -> (u8, i64, i64) {
        // USB > Wireless > BLE, then lower loss, then lower RTT.
        let loss_milli = -(self.loss_rate * 1000.0).round() as i64;
        let rtt_deci = -(self.rtt_ms * 10.0).round() as i64;
        (self.kind.priority(), loss_milli, rtt_deci)
    }

    pub fn send_record(
        &self,
        rec: RelayRecord,
        mode: DeliveryMode,
        allow_remote: bool,
    ) -> bool {
        self.wire.send(rec.encode(), mode, allow_remote)
    }

    pub fn send_control(&self, stream: u64, sample: u64, body: Value, allow_remote: bool) -> bool {
        let Ok(payload) = encode_metadata(&body) else {
            return false;
        };
        self.send_record(
            RelayRecord {
                track: TRACK_CONTROL,
                route: self.route,
                stream,
                sample,
                payload,
            },
            DeliveryMode::Reliable,
            allow_remote,
        )
    }

    pub fn network_kind(&self) -> &'static str {
        match &self.wire {
            PathWire::Usb(_) => "usb",
            PathWire::Bluetooth(_) => "bluetooth",
            PathWire::Wireless { session, .. } => match session.addr().ip() {
                IpAddr::V4(v4) if is_bt_pan_ipv4(v4) => "bt_pan",
                IpAddr::V6(v6) => {
                    if let Some(v4) = v6.to_ipv4_mapped() {
                        if is_bt_pan_ipv4(v4) {
                            "bt_pan"
                        } else {
                            "wifi"
                        }
                    } else if (v6.segments()[0] & 0xe000) == 0x2000 {
                        "cellular"
                    } else {
                        "wifi"
                    }
                }
                _ => "wifi",
            },
        }
    }
}

struct RelayStream {
    path_id: u64,
    track: u8,
    channels: usize,
    resampler: Option<SincResampler>,
    opus: Option<RelayOpusEncoder>,
    rest: Vec<u8>,
    pending: Vec<u8>,
    sample: u64,
    total: u64,
}

struct RelayInner {
    next_path_id: u64,
    paths: Vec<Arc<Mutex<RelayPath>>>,
    active_id: Option<u64>,
    streams: HashMap<u64, RelayStream>,
    waiting: HashSet<u64>,
    capture_failed: bool,
    capture_task: Option<tokio::task::JoinHandle<()>>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

pub struct Relay {
    store: Arc<Mutex<Store>>,
    capture_factory: Option<Arc<dyn RelayCaptureFactory>>,
    callbacks: Arc<dyn RelayHostCallbacks>,
    changed: Notify,
    inner: Mutex<RelayInner>,
}

impl Relay {
    pub fn new(
        store: Arc<Mutex<Store>>,
        capture_factory: Option<Arc<dyn RelayCaptureFactory>>,
        callbacks: Arc<dyn RelayHostCallbacks>,
    ) -> Arc<Self> {
        Arc::new(Self {
            store,
            capture_factory,
            callbacks,
            changed: Notify::new(),
            inner: Mutex::new(RelayInner {
                next_path_id: 1,
                paths: Vec::new(),
                active_id: None,
                streams: HashMap::new(),
                waiting: HashSet::new(),
                capture_failed: false,
                capture_task: None,
                tasks: Vec::new(),
            }),
        })
    }

    pub fn start(self: &Arc<Self>) {
        let mut tasks = Vec::new();
        {
            let r = Arc::clone(self);
            tasks.push(tokio::spawn(async move { r.usb_loop().await }));
        }
        {
            let r = Arc::clone(self);
            tasks.push(tokio::spawn(async move { r.ble_loop().await }));
        }
        {
            let r = Arc::clone(self);
            tasks.push(tokio::spawn(async move { r.watch_loop().await }));
        }
        {
            let r = Arc::clone(self);
            tasks.push(tokio::spawn(async move { r.pulse_loop().await }));
        }
        self.inner.lock().tasks = tasks;
    }

    pub async fn stop(self: &Arc<Self>) {
        let tasks = std::mem::take(&mut self.inner.lock().tasks);
        for t in tasks {
            t.abort();
            let _ = t.await;
        }
        self.switch_active(None).await;
        let drained = std::mem::take(&mut self.inner.lock().paths);
        for path_arc in drained {
            let (usb_wire, ble_wire) = {
                let p = path_arc.lock();
                if p.kind.dedicated() {
                    p.wire.close_dedicated();
                }
                if p.chat {
                    match &p.wire {
                        PathWire::Usb(w) => (Some(Arc::clone(w)), None),
                        PathWire::Bluetooth(w) => (None, Some(Arc::clone(w))),
                        PathWire::Wireless { .. } => (None, None),
                    }
                } else {
                    (None, None)
                }
            };
            if let Some(w) = usb_wire {
                self.callbacks.on_usb_chat(w, false);
            }
            if let Some(w) = ble_wire {
                self.callbacks.on_ble_chat(w, false);
            }
        }
    }

    fn allow_remote(&self) -> bool {
        self.store
            .lock()
            .settings
            .get("relay_remote")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    fn relay_bluetooth_enabled(&self) -> bool {
        self.store
            .lock()
            .settings
            .get("relay_bluetooth")
            .and_then(Value::as_bool)
            .unwrap_or(true)
    }

    fn relay_endpoint(&self) -> String {
        self.store
            .lock()
            .settings
            .get("relay_endpoint")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned()
    }

    pub fn active_device(&self) -> Option<[u8; 8]> {
        let inner = self.inner.lock();
        let active_id = inner.active_id?;
        inner
            .paths
            .iter()
            .find(|p| p.lock().id == active_id)
            .map(|p| p.lock().wire.device().dev)
    }

    fn add_path(&self, wire: PathWire, kind: PathKind, chat: bool) -> Result<Arc<Mutex<RelayPath>>> {
        let rand8 = random_bytes::<8>()?;
        let mut inner = self.inner.lock();
        let id = inner.next_path_id;
        inner.next_path_id += 1;
        let route = u64::from_be_bytes(rand8) & ((1u64 << 52) - 1);
        let path = Arc::new(Mutex::new(RelayPath {
            id,
            wire,
            kind,
            route,
            ready_at: None,
            fault: false,
            chat,
            media_gen: 0,
            media_ms: 10,
            rtt_ms: 0.0,
            loss_rate: 0.0,
        }));
        inner.paths.push(Arc::clone(&path));
        Ok(path)
    }

    fn remove_path(&self, path_id: u64) {
        let removed = {
            let mut inner = self.inner.lock();
            if let Some(pos) = inner.paths.iter().position(|p| p.lock().id == path_id) {
                Some(inner.paths.remove(pos))
            } else {
                None
            }
        };
        if let Some(path_arc) = removed {
            let p = path_arc.lock();
            if p.chat {
                match &p.wire {
                    PathWire::Usb(w) => self.callbacks.on_usb_chat(Arc::clone(w), false),
                    PathWire::Bluetooth(w) => self.callbacks.on_ble_chat(Arc::clone(w), false),
                    PathWire::Wireless { .. } => {}
                }
            }
            self.changed.notify_one();
        }
    }

    pub fn wireless_listen(&self, device: Device, session: Arc<Session>, on: bool) {
        let sid = session.sid;
        let existing_id = {
            let inner = self.inner.lock();
            inner.paths.iter().find_map(|p| {
                let g = p.lock();
                if let PathWire::Wireless { session: ref s, .. } = g.wire {
                    if s.sid == sid {
                        return Some(g.id);
                    }
                }
                None
            })
        };
        if !on {
            if let Some(id) = existing_id {
                self.remove_path(id);
            }
            return;
        }
        let allow_remote = self.allow_remote();
        let path = if let Some(id) = existing_id {
            let inner = self.inner.lock();
            inner.paths.iter().find(|p| p.lock().id == id).cloned()
        } else {
            let wire = PathWire::Wireless { device, session };
            if !wire.wireless_allowed(allow_remote) {
                return;
            }
            self.add_path(wire, PathKind::Wireless, false).ok()
        };
        if let Some(p) = path {
            p.lock()
                .send_control(0, 0, json!({"action": "offer"}), allow_remote);
            self.changed.notify_one();
        }
    }

    pub fn wireless_receive(&self, session_sid: [u8; 4], data: &[u8]) {
        let path = {
            let inner = self.inner.lock();
            inner
                .paths
                .iter()
                .find(|p| {
                    matches!(
                        &p.lock().wire,
                        PathWire::Wireless { session, .. } if session.sid == session_sid
                    )
                })
                .cloned()
        };
        if let Some(p) = path {
            self.receive_record(&p, data);
        }
    }

    pub fn retry(&self) {
        let mut inner = self.inner.lock();
        inner.capture_failed = false;
        for p in &inner.paths {
            p.lock().fault = false;
        }
        drop(inner);
        self.changed.notify_one();
    }

    pub fn session_ended(&self, session_sid: [u8; 4]) {
        let ids: Vec<u64> = self
            .inner
            .lock()
            .paths
            .iter()
            .filter_map(|p| {
                let g = p.lock();
                match &g.wire {
                    PathWire::Wireless { session, .. } if session.sid == session_sid => Some(g.id),
                    _ => None,
                }
            })
            .collect();
        for id in ids {
            self.remove_path(id);
        }
    }

    pub fn forget_device(&self, dev: &[u8; 8]) {
        let matches: Vec<(u64, Arc<Mutex<RelayPath>>)> = self
            .inner
            .lock()
            .paths
            .iter()
            .filter(|p| p.lock().wire.device().dev == *dev)
            .map(|p| (p.lock().id, Arc::clone(p)))
            .collect();
        for (id, path) in matches {
            self.remove_path(id);
            let g = path.lock();
            if g.kind.dedicated() {
                g.wire.close_dedicated();
            }
        }
    }

    pub fn receive_record(&self, path_arc: &Arc<Mutex<RelayPath>>, data: &[u8]) {
        if data.len() < HEADER_SIZE {
            return;
        }
        let Ok(rec) = RelayRecord::decode(data) else {
            return;
        };
        if rec.track == TRACK_MESSAGE {
            let outcome = {
                let p = path_arc.lock();
                if !p.chat {
                    return;
                }
                let fed = match &p.wire {
                    PathWire::Usb(w) => w.feed_message_part(&rec),
                    PathWire::Bluetooth(w) => w.feed_message_part(&rec),
                    PathWire::Wireless { .. } => Ok(None),
                };
                (p.id, p.wire.device().dev, p.kind, fed)
            };
            match outcome.3 {
                Ok(Some(msg)) => {
                    self.callbacks.on_wire_message(outcome.1, outcome.2, msg);
                }
                Ok(None) => {}
                Err(_) => {
                    path_arc.lock().wire.close_dedicated();
                    self.remove_path(outcome.0);
                }
            }
            return;
        }
        if rec.track != TRACK_CONTROL || data.len() > 1169 {
            return;
        }
        let Ok(msg) = serde_json::from_slice::<Value>(&rec.payload) else {
            return;
        };
        if !msg.is_object() {
            return;
        }
        let action = msg.get("action").and_then(Value::as_str).unwrap_or("");
        let allow_remote = self.allow_remote();
        let bt_ok = self.relay_bluetooth_enabled();
        let endpoint = self.relay_endpoint();
        let (path_id, dev, is_active, capture_failed) = {
            let p = path_arc.lock();
            if rec.route != p.route {
                return;
            }
            let inner = self.inner.lock();
            (
                p.id,
                p.wire.device().dev,
                inner.active_id == Some(p.id),
                inner.capture_failed,
            )
        };

        match action {
            "ready" => {
                let mut notify = false;
                {
                    let mut p = path_arc.lock();
                    if p.kind == PathKind::Wireless && !p.wire.wireless_allowed(allow_remote) {
                        p.ready_at = None;
                        return;
                    }
                    if p.kind == PathKind::Bluetooth && !bt_ok {
                        p.ready_at = None;
                        return;
                    }
                    if let Some(rtt) = msg.get("rtt_ms").and_then(Value::as_f64) {
                        if rtt >= 0.0 && rtt.is_finite() {
                            p.rtt_ms = rtt;
                        }
                    }
                    if let Some(loss) = msg.get("loss").and_then(Value::as_f64) {
                        if (0.0..=1.0).contains(&loss) {
                            p.loss_rate = loss;
                        }
                    }
                    let was_ready = p.ready_at.is_some();
                    if msg.get("on").and_then(Value::as_bool) == Some(true) {
                        p.ready_at = Some(Instant::now());
                        if !was_ready {
                            if endpoint.is_empty() {
                                p.send_control(
                                    0,
                                    0,
                                    json!({"action": "error", "note": "select_relay_endpoint"}),
                                    allow_remote,
                                );
                            } else if capture_failed && !p.fault {
                                p.fault = true;
                                p.send_control(
                                    0,
                                    0,
                                    json!({"action": "error", "note": "capture_paused"}),
                                    allow_remote,
                                );
                            }
                            if !is_active {
                                notify = true;
                            }
                        }
                    } else {
                        p.ready_at = None;
                        if is_active {
                            notify = true;
                        }
                    }
                }
                if notify {
                    self.changed.notify_one();
                }
            }
            "head_pose" => {
                // Wire bug fix #2: forward iOS relay head_pose directly to MobileHostSink!
                self.callbacks.on_head_pose(dev, msg);
            }
            "bye" => {
                self.remove_path(path_id);
            }
            "ping" => {
                let mut p = path_arc.lock();
                if p.chat {
                    if let Some(rtt) = msg.get("rtt_ms").and_then(Value::as_f64) {
                        if rtt >= 0.0 && rtt.is_finite() {
                            p.rtt_ms = rtt;
                        }
                    }
                }
            }
            "sleep" if is_active => {
                let on = msg.get("on").and_then(Value::as_bool) == Some(true);
                let dev_hex = path_arc.lock().wire.device().dev_hex();
                let cbs = Arc::clone(&self.callbacks);
                let path_clone = Arc::clone(path_arc);
                tokio::spawn(async move {
                    let active = cbs.on_sleep_request(dev_hex, on).await;
                    path_clone
                        .lock()
                        .send_control(0, 0, json!({"action": "sleep", "on": active}), allow_remote);
                });
            }
            "played" | "progress" if is_active => {
                let is_final = action == "played";
                let in_waiting = {
                    let mut inner = self.inner.lock();
                    if is_final {
                        inner.waiting.remove(&rec.stream)
                    } else {
                        inner.waiting.contains(&rec.stream)
                    }
                };
                if in_waiting {
                    let whole = msg.get("whole").and_then(Value::as_bool) == Some(true);
                    self.callbacks
                        .on_playback_result(rec.stream, whole, rec.sample, is_final);
                }
            }
            _ => {}
        }
    }

    /// Selects the highest-priority healthy path (`USB > Wireless > BLE`, tie-broken by loss/RTT with hysteresis).
    pub fn choose_active(&self, now: Instant) -> Option<u64> {
        let allow_remote = self.allow_remote();
        let bt_ok = self.relay_bluetooth_enabled();
        let endpoint = self.relay_endpoint();
        let devices = self.store.lock().devices.clone();

        let inner = self.inner.lock();
        if inner.capture_failed || endpoint.is_empty() {
            return None;
        }
        let mut candidates: Vec<(u64, (u8, i64, i64), u8, f64, f64)> = Vec::new();
        for p_arc in &inner.paths {
            let p = p_arc.lock();
            if p.fault {
                continue;
            }
            let Some(ready_at) = p.ready_at else {
                continue;
            };
            if now.saturating_duration_since(ready_at) >= Duration::from_millis(2500) {
                continue;
            }
            if !devices.contains_key(&p.wire.device().dev) {
                continue;
            }
            if p.kind == PathKind::Wireless && !p.wire.wireless_allowed(allow_remote) {
                continue;
            }
            if p.kind == PathKind::Bluetooth && !bt_ok {
                continue;
            }
            candidates.push((p.id, p.quality_rank(), p.kind.priority(), p.loss_rate, p.rtt_ms));
        }
        let best = candidates.iter().max_by_key(|c| c.1).copied()?;
        if let Some(active_id) = inner.active_id {
            if active_id != best.0 {
                if let Some(&cur) = candidates.iter().find(|c| c.0 == active_id) {
                    if cur.2 == best.2
                        && (cur.3 - best.3) < 0.05
                        && (cur.4 - best.4) < 30.0
                    {
                        return Some(active_id);
                    }
                }
            }
        }
        Some(best.0)
    }

    async fn usb_loop(self: Arc<Self>) {
        loop {
            let (has_devices, cfg) = {
                let s = self.store.lock();
                (!s.devices.is_empty(), TransportConfig::from_settings(&s.settings_value()))
            };
            if has_devices {
                let ids = tokio::time::timeout(
                    Duration::from_secs(1),
                    usbmux::list_usb_devices(&cfg.usbmux_host, cfg.usbmux_port),
                )
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or_default();

                for dev_num in ids {
                    let Ok(Ok(stream)) = tokio::time::timeout(
                        Duration::from_secs(1),
                        usbmux::connect_usb_device(
                            &cfg.usbmux_host,
                            cfg.usbmux_port,
                            dev_num,
                            cfg.usb_phone_port,
                        ),
                    )
                    .await
                    else {
                        continue;
                    };
                    let (reader, writer) = stream.into_split();
                    let devices = self.store.lock().devices.clone();
                    let Ok(Ok(wire)) = tokio::time::timeout(
                        Duration::from_secs(2),
                        UsbWire::authenticate(reader, writer, &devices),
                    )
                    .await
                    else {
                        continue;
                    };
                    let chat = wire.session_messages;
                    let Ok(path) = self.add_path(PathWire::Usb(Arc::clone(&wire)), PathKind::Usb, chat) else {
                        wire.close();
                        continue;
                    };
                    let path_id = path.lock().id;
                    let offer = if chat {
                        json!({"action": "offer", "messages": true})
                    } else {
                        json!({"action": "offer"})
                    };
                    path.lock().send_control(0, 0, offer, true);
                    if chat {
                        self.callbacks.on_usb_chat(Arc::clone(&wire), true);
                    }
                    let recv_timeout = Duration::from_secs(if chat { 8 } else { 3 });
                    while !wire.is_closed() {
                        match tokio::time::timeout(recv_timeout, wire.receive()).await {
                            Ok(Ok(data)) => self.receive_record(&path, &data),
                            _ => break,
                        }
                    }
                    wire.close();
                    self.remove_path(path_id);
                }
            }
            tokio::time::sleep(Duration::from_millis(1500)).await;
        }
    }

    async fn ble_loop(self: Arc<Self>) {
        loop {
            let should_scan = self.relay_bluetooth_enabled()
                && !self.store.lock().devices.is_empty()
                && ble::ble_available();
            if should_scan {
                let addrs = ble::scan_devices(Duration::from_secs(2)).await;
                for addr in addrs {
                    if !self.relay_bluetooth_enabled() {
                        break;
                    }
                    let Ok(conn) = ble::connect_device(addr, Duration::from_secs(6)).await else {
                        continue;
                    };
                    self.run_ble_connection(conn).await;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    pub async fn run_ble_connection(&self, conn: Arc<dyn BleTransport>) {
        let devices = self.store.lock().devices.clone();
        let Ok(Ok(wire)) = tokio::time::timeout(
            Duration::from_secs(4),
            BleWire::authenticate(Arc::clone(&conn), &devices),
        )
        .await
        else {
            conn.close();
            return;
        };
        let chat = wire.session_messages;
        let Ok(path) = self.add_path(
            PathWire::Bluetooth(Arc::clone(&wire)),
            PathKind::Bluetooth,
            chat,
        ) else {
            wire.close();
            return;
        };
        let path_id = path.lock().id;
        path.lock()
            .send_control(0, 0, json!({"action": "offer", "messages": chat}), true);
        if chat {
            self.callbacks.on_ble_chat(Arc::clone(&wire), true);
        }
        let recv_timeout = Duration::from_secs(if chat { 8 } else { 3 });
        while self.relay_bluetooth_enabled() && !wire.is_closed() {
            match tokio::time::timeout(recv_timeout, wire.receive()).await {
                Ok(Ok(data)) => self.receive_record(&path, &data),
                _ => break,
            }
        }
        self.remove_path(path_id);
        wire.close();
    }

    async fn pulse_loop(self: Arc<Self>) {
        loop {
            let allow_remote = self.allow_remote();
            let paths: Vec<Arc<Mutex<RelayPath>>> = self.inner.lock().paths.clone();
            for p_arc in paths {
                let p = p_arc.lock();
                if p.chat {
                    p.send_control(0, 0, json!({"action": "pulse"}), allow_remote);
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    async fn watch_loop(self: Arc<Self>) {
        let mut last_endpoint: Option<String> = None;
        loop {
            let selected = self.relay_endpoint();
            let endpoint_changed = last_endpoint.as_deref() != Some(selected.as_str());
            last_endpoint = Some(selected.clone());
            if endpoint_changed {
                let allow_remote = self.allow_remote();
                let mut inner = self.inner.lock();
                inner.capture_failed = false;
                for p_arc in &inner.paths {
                    let mut p = p_arc.lock();
                    p.fault = false;
                    if selected.is_empty() && p.ready_at.is_some() {
                        p.send_control(
                            0,
                            0,
                            json!({"action": "error", "note": "select_relay_endpoint"}),
                            allow_remote,
                        );
                    }
                }
            }
            let wanted = self.choose_active(Instant::now());
            let current = self.inner.lock().active_id;
            if wanted != current || (wanted.is_some() && endpoint_changed) {
                self.switch_active(wanted).await;
            } else if let Some(active_id) = current {
                if let Some(path_arc) = self.find_path(active_id) {
                    let lease_req = build_lease(&path_arc, true);
                    let ok = self.callbacks.on_relay_lease(lease_req).await.unwrap_or(false);
                    if ok {
                        let allow_remote = self.allow_remote();
                        let p = path_arc.lock();
                        p.send_control(
                            p.media_gen,
                            0,
                            json!({"action": "active", "media_ms": p.media_ms}),
                            allow_remote,
                        );
                    } else {
                        path_arc.lock().fault = true;
                        self.switch_active(None).await;
                    }
                }
            }
            let _ = tokio::time::timeout(Duration::from_secs(1), self.changed.notified()).await;
        }
    }

    fn find_path(&self, id: u64) -> Option<Arc<Mutex<RelayPath>>> {
        self.inner
            .lock()
            .paths
            .iter()
            .find(|p| p.lock().id == id)
            .cloned()
    }

    async fn switch_active(self: &Arc<Self>, wanted_id: Option<u64>) {
        let (old_id, old_waiting) = {
            let mut inner = self.inner.lock();
            if let Some(task) = inner.capture_task.take() {
                task.abort();
            }
            let old = inner.active_id.take();
            inner.streams.clear();
            let w: Vec<u64> = inner.waiting.drain().collect();
            (old, w)
        };

        let allow_remote = self.allow_remote();
        if let Some(oid) = old_id {
            for sid in old_waiting {
                self.callbacks.on_playback_result(sid, false, 0, true);
            }
            if let Some(old_path) = self.find_path(oid) {
                if !old_path.lock().fault {
                    old_path
                        .lock()
                        .send_control(0, 0, json!({"action": "inactive"}), allow_remote);
                }
                if wanted_id != Some(oid) {
                    let _ = self
                        .callbacks
                        .on_relay_lease(build_lease(&old_path, false))
                        .await;
                }
            }
        }

        let Some(wid) = wanted_id else {
            return;
        };
        let Some(wanted_path) = self.find_path(wid) else {
            return;
        };
        let Some(ref factory) = self.capture_factory else {
            return;
        };

        self.inner.lock().active_id = Some(wid);
        let lease_ok = self
            .callbacks
            .on_relay_lease(build_lease(&wanted_path, true))
            .await
            .unwrap_or(false);
        if !lease_ok {
            wanted_path.lock().fault = true;
            self.inner.lock().active_id = None;
            return;
        }
        let endpoint = self.relay_endpoint();
        let mut source = match factory.open_endpoint(&endpoint).await {
            Ok(s) => s,
            Err(_) => {
                self.inner.lock().capture_failed = true;
                wanted_path.lock().fault = true;
                wanted_path.lock().send_control(
                    0,
                    0,
                    json!({"action": "error", "note": "capture_failed"}),
                    allow_remote,
                );
                self.inner.lock().active_id = None;
                let _ = self
                    .callbacks
                    .on_relay_lease(build_lease(&wanted_path, false))
                    .await;
                return;
            }
        };

        let (media_gen, media_ms, kind, activated) = {
            let mut p = wanted_path.lock();
            p.media_gen += 1;
            p.media_ms = match &p.wire {
                PathWire::Bluetooth(w)
                    if w.media_20ms && w.max_audio_size() >= BLE_MEDIA_20MS_SIZE =>
                {
                    20
                }
                _ => 10,
            };
            let ok = p.send_control(
                p.media_gen,
                0,
                json!({
                    "action": "active",
                    "media_ms": p.media_ms,
                    "wifi": p.kind == PathKind::Wireless,
                    "bluetooth": p.kind == PathKind::Bluetooth,
                }),
                allow_remote,
            );
            if !ok {
                p.fault = true;
            }
            (p.media_gen, p.media_ms, p.kind, ok)
        };
        if !activated {
            source.stop();
            self.inner.lock().active_id = None;
            let _ = self
                .callbacks
                .on_relay_lease(build_lease(&wanted_path, false))
                .await;
            return;
        }

        let relay_clone = Arc::clone(self);
        let path_clone = Arc::clone(&wanted_path);
        let task = tokio::spawn(async move {
            relay_clone
                .media_pump(path_clone, source, media_gen, media_ms, kind)
                .await;
        });
        self.inner.lock().capture_task = Some(task);
    }

    async fn media_pump(
        self: Arc<Self>,
        path_arc: Arc<Mutex<RelayPath>>,
        mut source: Box<dyn RelayAudioSource>,
        media_gen: u64,
        media_ms: u32,
        kind: PathKind,
    ) {
        let blocks = (media_ms / 10).max(1) as usize;
        let read_bytes = CAPTURE_FRAME_BYTES * blocks;
        let step_samples = (CAPTURE_FRAME_SAMPLES * blocks) as u64;
        let mut opus = if kind.raw_pcm() {
            None
        } else {
            RelayOpusEncoder::new(2, kind == PathKind::Bluetooth, media_ms).ok()
        };
        let mut sample = 0u64;
        loop {
            let pcm = match source.read_pcm_exact(read_bytes).await {
                Ok(buf) => buf,
                Err(_) => {
                    self.inner.lock().capture_failed = true;
                    let allow_remote = self.allow_remote();
                    path_arc.lock().send_control(
                        0,
                        0,
                        json!({"action": "error", "note": "endpoint_disconnected"}),
                        allow_remote,
                    );
                    break;
                }
            };
            let payload = match opus {
                Some(ref mut enc) => match enc.encode_pcm_le(&pcm) {
                    Ok(pkt) => pkt,
                    Err(_) => break,
                },
                None => pcm,
            };
            let allow_remote = self.allow_remote();
            let sent = {
                let p = path_arc.lock();
                p.send_record(
                    RelayRecord {
                        track: TRACK_MEDIA,
                        route: p.route,
                        stream: media_gen,
                        sample,
                        payload,
                    },
                    DeliveryMode::BestEffort,
                    allow_remote,
                )
            };
            if !sent {
                break;
            }
            sample += step_samples;
        }
        source.stop();
        path_arc.lock().fault = true;
        self.changed.notify_one();
    }

    // --- Downlink Wife / Sleep-Bed Audio over Relay ---

    pub fn audio_start(&self, stream_id: u64, sample_rate: u32, channels: usize, is_bed: bool) -> bool {
        let allow_remote = self.allow_remote();
        let active_id = {
            let inner = self.inner.lock();
            if inner.capture_task.is_none() || inner.streams.len() >= 4 || inner.waiting.len() >= 8 {
                None
            } else {
                inner.active_id
            }
        };
        let Some(path_id) = active_id else {
            self.callbacks.on_playback_result(stream_id, false, 0, true);
            return false;
        };
        let Some(path_arc) = self.find_path(path_id) else {
            self.callbacks.on_playback_result(stream_id, false, 0, true);
            return false;
        };
        let ch = if channels == 2 { 2 } else { 1 };
        let track = if is_bed {
            TRACK_BED
        } else if ch == 1 {
            TRACK_WIFE
        } else {
            TRACK_WIFE_STEREO
        };
        let (ok, kind) = {
            let p = path_arc.lock();
            let sent = p.send_control(
                stream_id,
                0,
                json!({"action": "start", "track": track}),
                allow_remote,
            );
            if sent && is_bed {
                p.send_control(0, 0, json!({"action": "sleep", "on": true}), allow_remote);
            }
            (sent, p.kind)
        };
        if !ok {
            self.callbacks.on_playback_result(stream_id, false, 0, true);
            return false;
        }
        let opus = if kind.raw_pcm() {
            None
        } else {
            RelayOpusEncoder::new(ch, kind == PathKind::Bluetooth, 10).ok()
        };
        let resampler = if sample_rate != VOICE_RATE {
            Some(SincResampler::new(sample_rate, VOICE_RATE, ch))
        } else {
            None
        };
        let mut inner = self.inner.lock();
        inner.streams.insert(
            stream_id,
            RelayStream {
                path_id,
                track,
                channels: ch,
                resampler,
                opus,
                rest: Vec::new(),
                pending: Vec::new(),
                sample: 0,
                total: 0,
            },
        );
        if !is_bed {
            inner.waiting.insert(stream_id);
        }
        true
    }

    pub fn audio_chunk(&self, stream_id: u64, data: &[u8]) {
        if !self.feed_stream(stream_id, data, false) {
            self.audio_end(stream_id, false);
        }
    }

    pub fn audio_end(&self, stream_id: u64, whole: bool) {
        let flushed = whole && self.feed_stream(stream_id, &[], true);
        let stream = self.inner.lock().streams.remove(&stream_id);
        let allow_remote = self.allow_remote();
        if let Some(st) = stream {
            if let Some(path_arc) = self.find_path(st.path_id) {
                let p = path_arc.lock();
                if flushed {
                    if st.track == TRACK_BED {
                        p.send_control(0, 0, json!({"action": "sleep", "on": false}), allow_remote);
                    }
                    if p.send_control(stream_id, st.total, json!({"action": "end"}), allow_remote) {
                        return;
                    }
                }
                p.send_control(stream_id, 0, json!({"action": "cancel"}), allow_remote);
                if st.track == TRACK_BED {
                    p.send_control(0, 0, json!({"action": "sleep", "on": false}), allow_remote);
                }
            }
        }
        if self.inner.lock().waiting.remove(&stream_id) {
            self.callbacks.on_playback_result(stream_id, false, 0, true);
        }
    }

    fn feed_stream(&self, stream_id: u64, data: &[u8], last: bool) -> bool {
        let allow_remote = self.allow_remote();
        let (path_id, to_send) = {
            let mut inner = self.inner.lock();
            let Some(st) = inner.streams.get_mut(&stream_id) else {
                return false;
            };
            let mut combined = Vec::with_capacity(st.rest.len() + data.len());
            combined.extend_from_slice(&st.rest);
            st.rest.clear();
            combined.extend_from_slice(data);
            let frame_align = 2 * st.channels;
            let rem = combined.len() % frame_align;
            if rem > 0 {
                if last {
                    combined.resize(combined.len() + (frame_align - rem), 0);
                } else {
                    st.rest.extend_from_slice(&combined[combined.len() - rem..]);
                    combined.truncate(combined.len() - rem);
                }
            }
            let pcm_bytes = if let Some(ref mut r) = st.resampler {
                let samples = bytes_le_to_i16(&combined);
                let out = r.resample_chunk(&samples, last);
                i16_to_bytes_le(&out)
            } else {
                combined
            };
            st.total += (pcm_bytes.len() / (st.channels * 2)) as u64;
            st.pending.extend_from_slice(&pcm_bytes);
            let step = CAPTURE_FRAME_SAMPLES * st.channels * 2;
            if last && !st.pending.is_empty() {
                let pad = (step - (st.pending.len() % step)) % step;
                st.pending.resize(st.pending.len() + pad, 0);
            }
            let mut packets = Vec::new();
            while st.pending.len() >= step {
                let block: Vec<u8> = st.pending.drain(..step).collect();
                let payload = match st.opus {
                    Some(ref mut enc) => match enc.encode_pcm_le(&block) {
                        Ok(pkt) => pkt,
                        Err(_) => return false,
                    },
                    None => block,
                };
                packets.push((st.track, st.sample, payload));
                st.sample += CAPTURE_FRAME_SAMPLES as u64;
            }
            (st.path_id, packets)
        };
        let Some(path_arc) = self.find_path(path_id) else {
            return false;
        };
        let p = path_arc.lock();
        for (track, sample, payload) in to_send {
            if !p.send_record(
                RelayRecord {
                    track,
                    route: p.route,
                    stream: stream_id,
                    sample,
                    payload,
                },
                DeliveryMode::BestEffort,
                allow_remote,
            ) {
                return false;
            }
        }
        true
    }
}

fn build_lease(path_arc: &Arc<Mutex<RelayPath>>, ready: bool) -> RelayLeaseRequest {
    let p = path_arc.lock();
    let net = p.network_kind();
    RelayLeaseRequest {
        route: p.route.to_string(),
        phone_hex: p.wire.device().dev_hex(),
        ready,
        network: if net == "bt_pan" {
            "bluetooth".to_owned()
        } else {
            net.to_owned()
        },
        metered: net == "cellular",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{SessionCallbacks, SessionConfig};
    use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};

    struct TestRelayCallbacks {
        head_poses: Mutex<Vec<([u8; 8], Value)>>,
    }

    impl RelayHostCallbacks for TestRelayCallbacks {
        fn on_usb_chat(&self, _: Arc<UsbWire>, _: bool) {}
        fn on_ble_chat(&self, _: Arc<BleWire>, _: bool) {}
        fn on_wire_message(&self, _: [u8; 8], _: PathKind, _: Value) {}
        fn on_head_pose(&self, dev: [u8; 8], payload: Value) {
            self.head_poses.lock().push((dev, payload));
        }
        fn on_relay_lease<'a>(&'a self, _: RelayLeaseRequest) -> RelayBoxFuture<'a, Result<bool>> {
            Box::pin(async { Ok(true) })
        }
        fn on_sleep_request<'a>(&'a self, _: String, _: bool) -> RelayBoxFuture<'a, bool> {
            Box::pin(async { true })
        }
        fn on_playback_result(&self, _: u64, _: bool, _: u64, _: bool) {}
    }

    #[test]
    fn relay_forwards_ios_head_pose_and_enforces_priority_order() {
        let dir = std::env::temp_dir().join(format!(
            "wife_mobile_relay_{}",
            crate::crypto::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = Store::open(dir.clone()).unwrap();
        let dev = store.add([1; 8], "iPhone".to_owned(), [2; 32]).unwrap();
        let mut upd = serde_json::Map::new();
        upd.insert("relay_endpoint".to_owned(), Value::from("spk-1"));
        store.update_settings(upd).unwrap();
        let store = Arc::new(Mutex::new(store));

        let cbs = Arc::new(TestRelayCallbacks {
            head_poses: Mutex::new(Vec::new()),
        });
        let relay = Relay::new(Arc::clone(&store), None, Arc::clone(&cbs) as Arc<dyn RelayHostCallbacks>);

        let sess = Session::new(
            Arc::new(|_, _| {}),
            SessionConfig {
                sid: [1, 2, 3, 4],
                send_key: [3; 32],
                recv_key: [4; 32],
                ping_every: 5.0,
            },
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 50), 18766)),
            SessionCallbacks::default(),
        );
        relay.wireless_listen(dev.clone(), Arc::clone(&sess), true);
        let route = relay.inner.lock().paths[0].lock().route;
        let hp_rec = RelayRecord {
            track: TRACK_CONTROL,
            route,
            stream: 0,
            sample: 0,
            payload: serde_json::to_vec(&json!({
                "action": "head_pose",
                "yaw_deg": 12.5,
                "pitch_deg": -3.0,
                "roll_deg": 0.5,
                "ts_ms": 1700000000000i64
            }))
            .unwrap(),
        };
        relay.wireless_receive([1, 2, 3, 4], &hp_rec.encode());

        let poses = cbs.head_poses.lock();
        assert_eq!(poses.len(), 1);
        assert_eq!(poses[0].0, dev.dev);
        assert_eq!(poses[0].1["yaw_deg"], 12.5);

        assert!(PathKind::Usb.priority() > PathKind::Wireless.priority());
        assert!(PathKind::Wireless.priority() > PathKind::Bluetooth.priority());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn relay_stream_odd_byte_chunks_preserve_stereo_alignment() {
        let dir = std::env::temp_dir().join(format!(
            "wife_mobile_relay_align_{}",
            crate::crypto::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = Store::open(dir.clone()).unwrap();
        let dev = store.add([2; 8], "iPhone".to_owned(), [3; 32]).unwrap();
        let store = Arc::new(Mutex::new(store));

        let cbs = Arc::new(TestRelayCallbacks {
            head_poses: Mutex::new(Vec::new()),
        });
        let relay = Relay::new(
            Arc::clone(&store),
            None,
            Arc::clone(&cbs) as Arc<dyn RelayHostCallbacks>,
        );
        let sent_pkts: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let pkt_sink = Arc::clone(&sent_pkts);
        let sess = Session::new(
            Arc::new(move |pkt, _| pkt_sink.lock().push(pkt)),
            SessionConfig {
                sid: [5, 6, 7, 8],
                send_key: [4; 32],
                recv_key: [5; 32],
                ping_every: 5.0,
            },
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 18766)),
            SessionCallbacks::default(),
        );
        let path = relay
            .add_path(
                PathWire::Wireless {
                    device: dev,
                    session: sess,
                },
                PathKind::Wireless,
                false,
            )
            .unwrap();
        let path_id = path.lock().id;

        // Build 480 frames of 48kHz stereo where L = +1000, R = -1000, and feed in odd byte slices.
        let mut full_pcm = Vec::with_capacity(CAPTURE_FRAME_BYTES);
        for _ in 0..CAPTURE_FRAME_SAMPLES {
            full_pcm.extend_from_slice(&1000i16.to_le_bytes());
            full_pcm.extend_from_slice(&(-1000i16).to_le_bytes());
        }
        relay.inner.lock().streams.insert(
            99,
            RelayStream {
                path_id,
                track: TRACK_WIFE_STEREO,
                channels: 2,
                resampler: Some(SincResampler::new(48_000, 48_000, 2)),
                opus: Some(RelayOpusEncoder::new(2, false, 10).unwrap()),
                rest: Vec::new(),
                pending: Vec::new(),
                sample: 0,
                total: 0,
            },
        );
        // Split on odd byte offsets (3 bytes, then 5 bytes, then rest).
        assert!(relay.feed_stream(99, &full_pcm[..3], false));
        assert_eq!(relay.inner.lock().streams[&99].rest.len(), 3);
        assert!(relay.feed_stream(99, &full_pcm[3..8], false));
        assert!(relay.inner.lock().streams[&99].rest.is_empty());
        assert_eq!(relay.inner.lock().streams[&99].pending[..4], full_pcm[..4]);
        assert!(relay.feed_stream(99, &full_pcm[8..], true));
        assert_eq!(relay.inner.lock().streams[&99].total, CAPTURE_FRAME_SAMPLES as u64);
        assert!(relay.inner.lock().streams[&99].rest.is_empty());
        assert_eq!(sent_pkts.lock().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn relay_stop_drains_paths_and_closes_dedicated_usb_wire() {
        use crate::crypto::{b64, seal_json, X25519Key};
        use crate::relay_wire::{frame_be32, read_framed_record};
        use tokio::io::AsyncWriteExt;

        struct DisconnectSpy {
            usb_disconnects: Mutex<usize>,
        }
        impl RelayHostCallbacks for DisconnectSpy {
            fn on_usb_chat(&self, _: Arc<UsbWire>, connected: bool) {
                if !connected {
                    *self.usb_disconnects.lock() += 1;
                }
            }
            fn on_ble_chat(&self, _: Arc<BleWire>, _: bool) {}
            fn on_wire_message(&self, _: [u8; 8], _: PathKind, _: Value) {}
            fn on_head_pose(&self, _: [u8; 8], _: Value) {}
            fn on_relay_lease<'a>(&'a self, _: RelayLeaseRequest) -> RelayBoxFuture<'a, Result<bool>> {
                Box::pin(async { Ok(true) })
            }
            fn on_sleep_request<'a>(&'a self, _: String, _: bool) -> RelayBoxFuture<'a, bool> {
                Box::pin(async { true })
            }
            fn on_playback_result(&self, _: u64, _: bool, _: u64, _: bool) {}
        }

        let dir = std::env::temp_dir().join(format!(
            "wife_mobile_relay_stop_{}",
            crate::crypto::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut store = Store::open(dir.clone()).unwrap();
        let dev = store.add([8; 8], "iPhone".to_owned(), [9; 32]).unwrap();
        let devices = store.devices.clone();
        let store = Arc::new(Mutex::new(store));

        let (pc_side, mut phone_side) = tokio::io::duplex(4096);
        let phone_dev = dev.clone();
        let hold = tokio::spawn(async move {
            let hello = read_framed_record(&mut phone_side).await.unwrap();
            let phone_key = X25519Key::generate().unwrap();
            let mut aad = [0u8; 44];
            aad[..36].copy_from_slice(&hello);
            aad[36..44].copy_from_slice(&phone_dev.dev);
            let sealed = seal_json(
                &phone_dev.key,
                &json!({"e": b64(&phone_key.public_bytes()), "messages": true}),
                &aad,
            )
            .unwrap();
            let mut answer = Vec::with_capacity(8 + sealed.len());
            answer.extend_from_slice(&phone_dev.dev);
            answer.extend_from_slice(&sealed);
            phone_side.write_all(&frame_be32(&answer)).await.unwrap();
            phone_side.flush().await.unwrap();
            tokio::time::sleep(Duration::from_secs(30)).await;
        });

        let (r, w) = tokio::io::split(pc_side);
        let usb = UsbWire::authenticate(r, w, &devices).await.unwrap();
        let spy = Arc::new(DisconnectSpy {
            usb_disconnects: Mutex::new(0),
        });
        let relay = Relay::new(
            Arc::clone(&store),
            None,
            Arc::clone(&spy) as Arc<dyn RelayHostCallbacks>,
        );
        relay
            .add_path(PathWire::Usb(Arc::clone(&usb)), PathKind::Usb, true)
            .unwrap();
        assert_eq!(relay.inner.lock().paths.len(), 1);
        assert!(!usb.is_closed());

        relay.stop().await;
        assert!(relay.inner.lock().paths.is_empty());
        assert!(usb.is_closed());
        assert_eq!(*spy.usb_disconnects.lock(), 1);

        hold.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
