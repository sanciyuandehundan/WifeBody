//! Dual-stack UDP 18766 dispatcher (`d` DHT, `WP1` QR pairing, `WM1` handshake, `WC` sessions).

use crate::bt_pan;
use crate::config::TransportConfig;
use crate::crypto::{
    b64, day_number, dht_key, hk32, now_secs_f64, open_sealed, random_bytes, seal_json,
    stamp_value, unb64, Seen, X25519Key,
};
use crate::dht::{DhtNode, DhtOptions};
use crate::mail_beacon::{BeaconHere, MailBeaconClient};
use crate::net::{
    format_addr, global_ipv6, lan_interfaces, lan_ipv4, lan_route, set_ipv4_unicast_if,
    LanInterface,
};
use crate::session::{Session, SessionCallbacks, SessionConfig};
use crate::store::{Device, MailConfig, Store};
use anyhow::{anyhow, Result};
use parking_lot::Mutex;
use qrcode::{Color, QrCode};
use serde_json::{json, Map, Value};
use socket2::{Domain, Protocol, Socket, Type};
use std::collections::HashMap;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::UdpSocket;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use tracing::{info, warn};

pub const PAIRING_SECONDS: u64 = 300;
pub const PAIRING_RETRY_CACHE_SECONDS: u64 = 60;

#[derive(Default)]
pub struct LinkCallbacks {
    pub on_session: Option<Arc<dyn Fn(Arc<Session>, Device) + Send + Sync>>,
    pub on_ended: Option<Arc<dyn Fn(Arc<Session>, Device) + Send + Sync>>,
    pub on_paired: Option<Arc<dyn Fn(Device) + Send + Sync>>,
    pub on_here: Option<Arc<dyn Fn(Value) + Send + Sync>>,
    pub on_pan: Option<Arc<dyn Fn(Option<bool>) + Send + Sync>>,
    pub on_mail_note: Option<Arc<dyn Fn(String) + Send + Sync>>,
}

struct PairingState {
    secret: Option<[u8; 32]>,
    key: Option<X25519Key>,
    until: Instant,
    uri: String,
    expires_at: f64,
    answered: HashMap<[u8; 32], Vec<u8>>,
}

struct LinkInner {
    port: u16,
    transport: TransportConfig,
    sessions: HashMap<[u8; 4], (Arc<Session>, Device)>,
    pairing: Option<PairingState>,
    dht: Option<Arc<DhtNode>>,
    dht_upkeep: Option<JoinHandle<()>>,
    seen: Seen,
    interfaces: Vec<LanInterface>,
    current_if_index: u32,
    last_here: Option<Value>,
    dht_published_at: f64,
    mail_last: Option<Value>,
    mail_due: f64,
    tasks: Vec<JoinHandle<()>>,
}

pub struct Link {
    pub store: Arc<Mutex<Store>>,
    local: bool,
    callbacks: Mutex<LinkCallbacks>,
    v4_std: Mutex<Option<std::net::UdpSocket>>,
    v4_sock: Mutex<Option<Arc<UdpSocket>>>,
    v6_sock: Mutex<Option<Arc<UdpSocket>>>,
    mail_lock: AsyncMutex<()>,
    inner: Mutex<LinkInner>,
}

impl Link {
    pub fn new(store: Arc<Mutex<Store>>, port_override: Option<u16>, local: bool, callbacks: LinkCallbacks) -> Arc<Self> {
        let (transport, mail_last, mail_due) = {
            let s = store.lock();
            let t = TransportConfig::from_settings(&s.settings_value());
            let ml = s.settings.get("mail_published").cloned().filter(|v| !v.is_null());
            let md = s.settings.get("mail_due").and_then(Value::as_f64).unwrap_or(0.0);
            (t, ml, md)
        };
        let port = port_override.unwrap_or(transport.link_port);
        Arc::new(Self {
            store,
            local,
            callbacks: Mutex::new(callbacks),
            v4_std: Mutex::new(None),
            v4_sock: Mutex::new(None),
            v6_sock: Mutex::new(None),
            mail_lock: AsyncMutex::new(()),
            inner: Mutex::new(LinkInner {
                port,
                transport,
                sessions: HashMap::new(),
                pairing: None,
                dht: None,
                dht_upkeep: None,
                seen: Seen::new(),
                interfaces: Vec::new(),
                current_if_index: 0,
                last_here: None,
                dht_published_at: 0.0,
                mail_last,
                mail_due,
                tasks: Vec::new(),
            }),
        })
    }

    pub fn port(&self) -> u16 {
        self.inner.lock().port
    }

    pub fn host_name(&self) -> String {
        let configured = self
            .store
            .lock()
            .settings
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if !configured.is_empty() {
            return configured;
        }
        std::env::var("COMPUTERNAME")
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "WifePC".to_owned())
    }

    pub async fn start(self: &Arc<Self>) -> Result<()> {
        let bind_port = self.inner.lock().port;

        // Bind IPv4 socket with SO_BROADCAST=1 and a cloned handle for synchronous IP_UNICAST_IF egress.
        let s4 = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
        s4.set_broadcast(true)?;
        s4.bind(&SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, bind_port)).into())?;
        let std_v4: std::net::UdpSocket = s4.into();
        let actual_port = std_v4.local_addr()?.port();
        let egress_v4 = std_v4.try_clone()?;
        std_v4.set_nonblocking(true)?;
        let async_v4 = Arc::new(UdpSocket::from_std(std_v4)?);

        {
            *self.v4_std.lock() = Some(egress_v4);
            *self.v4_sock.lock() = Some(Arc::clone(&async_v4));
            self.inner.lock().port = actual_port;
        }
        self.refresh_interfaces();

        // Bind IPv6 socket with IPV6_V6ONLY=1 (optional if IPv6 disabled on host).
        let maybe_v6 = (|| -> Result<Arc<UdpSocket>> {
            let s6 = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))?;
            s6.set_only_v6(true)?;
            s6.bind(
                &SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, actual_port, 0, 0)).into(),
            )?;
            let std_v6: std::net::UdpSocket = s6.into();
            std_v6.set_nonblocking(true)?;
            Ok(Arc::new(UdpSocket::from_std(std_v6)?))
        })();

        let mut tasks = Vec::new();
        {
            let link = Arc::clone(self);
            let sock = Arc::clone(&async_v4);
            tasks.push(tokio::spawn(async move {
                link.recv_loop(sock).await;
            }));
        }
        if let Ok(async_v6) = maybe_v6 {
            *self.v6_sock.lock() = Some(Arc::clone(&async_v6));
            let link = Arc::clone(self);
            tasks.push(tokio::spawn(async move {
                link.recv_loop(async_v6).await;
            }));
        } else {
            info!("wife-mobile: IPv6 UDP listener unavailable; continuing IPv4-only");
        }
        {
            let link = Arc::clone(self);
            tasks.push(tokio::spawn(async move {
                link.watch_loop().await;
            }));
        }
        self.inner.lock().tasks.extend(tasks);
        Ok(())
    }

    pub fn stop(&self) {
        let sessions: Vec<Arc<Session>> = self
            .inner
            .lock()
            .sessions
            .values()
            .map(|(s, _)| Arc::clone(s))
            .collect();
        for s in sessions {
            s.hang_up();
        }
        let mut inner = self.inner.lock();
        for t in inner.tasks.drain(..) {
            t.abort();
        }
        if let Some(u) = inner.dht_upkeep.take() {
            u.abort();
        }
        if let Some(dht) = inner.dht.take() {
            dht.save();
        }
        *self.v4_std.lock() = None;
        *self.v4_sock.lock() = None;
        *self.v6_sock.lock() = None;
    }

    /// Stops all listeners and drops callbacks to break `Arc` reference cycles on final shutdown.
    pub fn shutdown(&self) {
        self.stop();
        *self.callbacks.lock() = LinkCallbacks::default();
    }

    async fn recv_loop(self: Arc<Self>, sock: Arc<UdpSocket>) {
        let mut buf = vec![0u8; 65536];
        loop {
            match sock.recv_from(&mut buf).await {
                Ok((n, addr)) if n > 0 => {
                    self.received(&buf[..n], addr);
                }
                Ok(_) => {}
                Err(e) => {
                    // Ignore Windows WSAECONNRESET (10054) ICMP port unreachable callbacks on UDP.
                    if e.raw_os_error() == Some(10054) {
                        continue;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        }
    }

    pub fn refresh_interfaces(&self) {
        match lan_interfaces() {
            Ok(list) => {
                let mut inner = self.inner.lock();
                if inner.interfaces != list {
                    inner.interfaces = list;
                }
            }
            Err(e) => {
                warn!("wife-mobile: failed to enumerate LAN adapters: {e}");
            }
        }
    }

    pub fn send(&self, data: &[u8], addr: SocketAddr) {
        match addr {
            SocketAddr::V4(v4) => {
                let std_guard = self.v4_std.lock();
                let Some(sock) = std_guard.as_ref() else {
                    return;
                };
                let target_index = {
                    let inner = self.inner.lock();
                    lan_route(&inner.interfaces, &v4.ip().to_string())
                        .map(|n| n.index)
                        .unwrap_or(0)
                };
                {
                    let mut inner = self.inner.lock();
                    if target_index != inner.current_if_index
                        && set_ipv4_unicast_if(sock, target_index).is_ok()
                    {
                        inner.current_if_index = target_index;
                    }
                }
                if let Err(e) = sock.send_to(data, addr) {
                    if data.starts_with(b"WM1") || data.starts_with(b"WP1") {
                        warn!("wife-mobile: UDP v4 send to {addr} failed: {e}");
                    }
                }
            }
            SocketAddr::V6(_) => {
                let Some(sock) = self.v6_sock.lock().clone() else {
                    return;
                };
                if let Err(e) = sock.try_send_to(data, addr) {
                    if data.starts_with(b"WM1") || data.starts_with(b"WP1") {
                        warn!("wife-mobile: UDP v6 send to {addr} failed: {e}");
                    }
                }
            }
        }
    }

    pub fn received(self: &Arc<Self>, data: &[u8], addr: SocketAddr) {
        if data.starts_with(b"d") {
            let dht = self.inner.lock().dht.clone();
            if let Some(node) = dht {
                node.received(data, addr);
            }
        } else if data.starts_with(b"WP1") {
            self.handle_pair(data, addr);
        } else if data.starts_with(b"WM1") {
            self.handle_handshake(data, addr);
        } else if data.starts_with(b"WC") && data.len() >= 6 {
            let sid = [data[2], data[3], data[4], data[5]];
            let entry = self.inner.lock().sessions.get(&sid).cloned();
            if let Some((session, device)) = entry {
                let first = session.stats().pkg == 0;
                let _ = session.received(data, addr);
                if first && session.stats().pkg > 0 {
                    info!(
                        "wife-mobile: {} connected ({addr}), first valid packet",
                        device.name
                    );
                }
            }
        }
    }

    pub fn here(&self, include_nodes: bool) -> Value {
        let (find, guard_bt_pan, mapped_ipv4) = {
            let store = self.store.lock();
            let find = store.find().to_owned();
            let guard = store
                .settings
                .get("bt_pan_guard")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let mapped = store
                .settings
                .get("mapped_ipv4")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            (find, guard, mapped)
        };
        let (port, transport, dht) = {
            let inner = self.inner.lock();
            (inner.port, inner.transport.clone(), inner.dht.clone())
        };

        let mut away: Vec<String> = global_ipv6(guard_bt_pan)
            .into_iter()
            .map(|ip| format_addr(&ip, port))
            .collect();
        if !mapped_ipv4.is_empty() {
            away.push(mapped_ipv4);
        }
        if find == "dht" {
            if let Some(ref node) = dht {
                if let Some(ext) = node.external() {
                    away.push(format_addr(&ext.ip().to_string(), ext.port()));
                }
            }
        }
        let lan: Vec<String> = lan_ipv4()
            .into_iter()
            .map(|ip| format_addr(&ip, port))
            .collect();

        let mut obj = Map::new();
        obj.insert("type".to_owned(), Value::from("here"));
        obj.insert("name".to_owned(), Value::from(self.host_name()));
        obj.insert("find".to_owned(), Value::from(find.clone()));
        obj.insert("lan".to_owned(), json!(lan));
        obj.insert("away".to_owned(), json!(away));
        obj.insert("transport".to_owned(), transport.to_pairing_value());
        if include_nodes && find == "dht" {
            if let Some(ref node) = dht {
                obj.insert("nodes".to_owned(), json!(node.good(32)));
            }
        }
        Value::Object(obj)
    }

    async fn watch_loop(self: Arc<Self>) {
        loop {
            self.refresh_interfaces();
            let on_pan = self.callbacks.lock().on_pan.clone();
            if let Some(cb) = on_pan {
                let wanted = self
                    .store
                    .lock()
                    .settings
                    .get("bt_pan_guard")
                    .and_then(Value::as_bool);
                let st = tokio::task::spawn_blocking(move || bt_pan::sync_preference(wanted))
                    .await
                    .unwrap_or_default();
                cb(st.available.then_some(st.protected));
            }
            self.follow_find().await;
            let here_no_nodes = self.here(false);
            let changed = {
                let mut inner = self.inner.lock();
                let ch = inner.last_here.as_ref() != Some(&here_no_nodes);
                inner.last_here = Some(here_no_nodes);
                ch
            };
            if changed {
                let update = self.here(true);
                let sessions: Vec<Arc<Session>> = self
                    .inner
                    .lock()
                    .sessions
                    .values()
                    .map(|(s, _)| Arc::clone(s))
                    .collect();
                for s in sessions {
                    let _ = s.send_json(&update);
                }
                let on_here = self.callbacks.lock().on_here.clone();
                if let Some(cb) = on_here {
                    cb(update);
                }
            }
            let mail_ready = {
                let s = self.store.lock();
                s.find() == "mail"
                    && s.settings
                        .get("mail_dpapi")
                        .and_then(Value::as_str)
                        .is_some_and(|v| !v.is_empty())
            };
            if mail_ready {
                let link = Arc::clone(&self);
                tokio::spawn(async move {
                    let _ = link.publish_mail(None).await;
                });
            }
            let should_dht_pub = {
                let inner = self.inner.lock();
                inner.dht.is_some()
                    && (changed || now_secs_f64() - inner.dht_published_at > 3600.0)
            };
            if should_dht_pub {
                self.publish_dht().await;
            }
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    }

    async fn follow_find(self: &Arc<Self>) {
        let (want_dht, dht_file) = {
            let s = self.store.lock();
            (s.find() == "dht", s.dht_file())
        };
        let has_dht = self.inner.lock().dht.is_some();
        if want_dht && !has_dht {
            let link = Arc::clone(self);
            let bootstrap = self.inner.lock().transport.dht_bootstrap.clone();
            let send = Arc::new(move |pkt: Vec<u8>, dst: SocketAddr| link.send(&pkt, dst));
            if let Ok(node) = DhtNode::new(
                send,
                DhtOptions {
                    cache: Some(dht_file),
                    read_only: false,
                    local: self.local,
                    bootstrap,
                },
            ) {
                let node = Arc::new(node);
                let upkeep_node = Arc::clone(&node);
                let upkeep = tokio::spawn(async move {
                    upkeep_node.maintain().await;
                });
                {
                    let mut inner = self.inner.lock();
                    inner.dht = Some(Arc::clone(&node));
                    inner.dht_upkeep = Some(upkeep);
                }
                let _ = node.join().await;
            }
        } else if !want_dht && has_dht {
            let (node, upkeep) = {
                let mut inner = self.inner.lock();
                (inner.dht.take(), inner.dht_upkeep.take())
            };
            if let Some(u) = upkeep {
                u.abort();
            }
            if let Some(n) = node {
                n.save();
            }
        }
    }

    pub async fn publish_dht(&self) {
        let Some(node) = self.inner.lock().dht.clone() else {
            return;
        };
        let here = self.here(false);
        let devices: Vec<Device> = self.store.lock().devices.values().cloned().collect();
        let mut any_stored = devices.is_empty();
        for device in devices {
            let Ok(dk) = dht_key(&device.key, day_number(None)) else {
                continue;
            };
            let Ok(stamped) = stamp_value(here.clone()) else {
                continue;
            };
            let Ok(sealed) = seal_json(&device.key, &stamped, b"pc") else {
                continue;
            };
            if let Ok(took) = node.put(&dk, b"pc", &sealed).await {
                if took > 0 {
                    any_stored = true;
                }
            }
        }
        if any_stored {
            self.inner.lock().dht_published_at = now_secs_f64();
        }
    }

    pub async fn save_mail(&self, cfg: Option<MailConfig>) -> Result<()> {
        let _guard = self.mail_lock.lock().await;
        {
            let mut store = self.store.lock();
            match cfg {
                Some(c) => store.save_mail(c, None, 0.0)?,
                None => store.clear_mail()?,
            }
        }
        {
            let mut inner = self.inner.lock();
            inner.mail_last = None;
            inner.mail_due = 0.0;
        }
        let on_mail_note = self.callbacks.lock().on_mail_note.clone();
        if let Some(cb) = on_mail_note {
            cb(if self.store.lock().mail_config().ok().flatten().is_none() {
                "mail_cleared".to_owned()
            } else {
                "mail_saved".to_owned()
            });
        }
        Ok(())
    }

    pub async fn publish_mail(&self, override_cfg: Option<MailConfig>) -> bool {
        let _guard = self.mail_lock.lock().await;
        let is_auto = override_cfg.is_none();
        let (find_mode, devices, stored_cfg) = {
            let s = self.store.lock();
            (
                s.find().to_owned(),
                s.devices.values().cloned().collect::<Vec<_>>(),
                s.mail_config().ok().flatten(),
            )
        };
        if is_auto && (find_mode != "mail" || stored_cfg.is_none()) {
            return false;
        }
        let here_val = self.here(false);
        let Ok(beacon_here) = BeaconHere::from_here_value(&here_val) else {
            return false;
        };
        let mut dev_ids: Vec<String> = devices.iter().map(Device::dev_b64).collect();
        dev_ids.sort();
        let sig = json!([beacon_here.away, dev_ids]);
        if is_auto {
            let inner = self.inner.lock();
            if devices.is_empty()
                || beacon_here.away.is_empty()
                || (inner.mail_last.as_ref() == Some(&sig) && now_secs_f64() < inner.mail_due)
            {
                return false;
            }
        }
        let Some(cfg) = override_cfg.or(stored_cfg) else {
            return false;
        };
        let client = MailBeaconClient::new(
            cfg.host.clone(),
            cfg.port,
            cfg.user.clone(),
            cfg.password.clone(),
        );
        match client.publish(&devices, &beacon_here).await {
            Ok(_) => {
                if is_auto && self.store.lock().find() != "mail" {
                    return false;
                }
                let due = now_secs_f64() + 6.0 * 3600.0;
                let _ = self.store.lock().save_mail(cfg, Some(sig.clone()), due);
                {
                    let mut inner = self.inner.lock();
                    inner.mail_last = Some(sig);
                    inner.mail_due = due;
                }
                let on_mail_note = self.callbacks.lock().on_mail_note.clone();
                if let Some(cb) = on_mail_note {
                    let note = if devices.is_empty() {
                        "mail_verified"
                    } else if beacon_here.away.is_empty() {
                        "mail_updated_no_away"
                    } else {
                        "mail_updated"
                    };
                    cb(note.to_owned());
                }
                true
            }
            Err(_) => {
                if is_auto {
                    let mut inner = self.inner.lock();
                    inner.mail_last = Some(sig);
                    inner.mail_due = now_secs_f64() + 300.0;
                }
                let on_mail_note = self.callbacks.lock().on_mail_note.clone();
                if let Some(cb) = on_mail_note {
                    cb("mail_sync_failed".to_owned());
                }
                false
            }
        }
    }

    // --- QR Pairing ---

    pub fn begin_pairing(&self) -> Result<(String, f64, Vec<Vec<bool>>)> {
        let key = X25519Key::generate()?;
        let secret = random_bytes::<32>()?;
        let port = self.port();
        let lan = lan_ipv4()
            .into_iter()
            .map(|ip| format_addr(&ip, port))
            .collect::<Vec<_>>()
            .join(",");
        let encoded_name = percent_encode_rfc3986(&self.host_name());
        let uri = format!(
            "wife://pair?v=1&pc={}&s={}&n={}&l={}",
            b64(&key.public_bytes()),
            b64(&secret),
            encoded_name,
            lan
        );
        let expires_at = now_secs_f64() + PAIRING_SECONDS as f64;
        let matrix = qr_matrix(&uri)?;
        self.inner.lock().pairing = Some(PairingState {
            secret: Some(secret),
            key: Some(key),
            until: Instant::now() + Duration::from_secs(PAIRING_SECONDS),
            uri: uri.clone(),
            expires_at,
            answered: HashMap::new(),
        });
        Ok((uri, expires_at, matrix))
    }

    pub fn pairing_status(&self) -> Value {
        let mut inner = self.inner.lock();
        if let Some(ref p) = inner.pairing {
            if Instant::now() > p.until {
                inner.pairing = None;
            } else if p.secret.is_some() {
                return json!({
                    "active": true,
                    "uri": p.uri,
                    "expires_at": p.expires_at,
                });
            }
        }
        json!({"active": false, "uri": "", "expires_at": 0.0})
    }

    pub fn end_pairing(&self) {
        let mut inner = self.inner.lock();
        if let Some(ref p) = inner.pairing {
            if !p.answered.is_empty() && Instant::now() <= p.until {
                return;
            }
        }
        inner.pairing = None;
    }

    fn handle_pair(&self, data: &[u8], addr: SocketAddr) {
        if data.len() < 35 + 28 {
            return;
        }
        let head = &data[..35];
        let mut phone_pub = [0u8; 32];
        phone_pub.copy_from_slice(&data[3..35]);
        self.refresh_interfaces();

        // Check cached retry reply or extract active secret/key.
        let (secret, key) = {
            let mut inner = self.inner.lock();
            let Some(ref pairing) = inner.pairing else {
                return;
            };
            if Instant::now() > pairing.until {
                inner.pairing = None;
                return;
            }
            if let Some(cached) = pairing.answered.get(&phone_pub).cloned() {
                drop(inner);
                self.send(&cached, addr);
                return;
            }
            let (Some(sec), Some(k)) = (pairing.secret, pairing.key.clone()) else {
                return;
            };
            (sec, k)
        };

        let Ok(pair_key) = hk32(&secret, b"pair") else {
            return;
        };
        let Ok(request) = open_sealed(&pair_key, &data[35..], head) else {
            return;
        };
        if !self.inner.lock().seen.fresh(&request) {
            return;
        }
        let Ok(link_key) = key.link_key_pc(&phone_pub, &secret) else {
            return;
        };
        let Ok(dev_id) = random_bytes::<8>() else {
            return;
        };
        let raw_name = request
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Phone");
        let name: String = raw_name.chars().take(40).collect();

        let Ok(device) = self.store.lock().add(dev_id, name, link_key) else {
            return;
        };
        let mut reply_body = match self.here(true) {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        reply_body.insert("type".to_owned(), Value::from("paired"));
        reply_body.insert("dev".to_owned(), Value::from(device.dev_b64()));
        let Ok(stamped) = stamp_value(Value::Object(reply_body)) else {
            return;
        };
        let Ok(sealed) = seal_json(&link_key, &stamped, head) else {
            return;
        };
        let mut reply = Vec::with_capacity(head.len() + sealed.len());
        reply.extend_from_slice(head);
        reply.extend_from_slice(&sealed);

        {
            let mut inner = self.inner.lock();
            if let Some(ref mut pairing) = inner.pairing {
                pairing.secret = None;
                pairing.key = None;
                pairing.uri.clear();
                pairing.until = Instant::now() + Duration::from_secs(PAIRING_RETRY_CACHE_SECONDS);
                pairing.answered.insert(phone_pub, reply.clone());
            }
        }
        self.send(&reply, addr);
        let on_paired = self.callbacks.lock().on_paired.clone();
        if let Some(cb) = on_paired {
            cb(device);
        }
    }

    // --- WM1 Handshake & `where` ---

    fn handle_handshake(self: &Arc<Self>, data: &[u8], addr: SocketAddr) {
        if data.len() < 11 + 28 {
            return;
        }
        let mut dev_id = [0u8; 8];
        dev_id.copy_from_slice(&data[3..11]);
        let Some(device) = self.store.lock().devices.get(&dev_id).cloned() else {
            return;
        };
        let head = &data[..11];
        let Ok(msg) = open_sealed(&device.key, &data[11..], head) else {
            return;
        };
        let kind = msg.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "offer" || kind == "where" {
            self.refresh_interfaces();
        }
        if kind == "offer" {
            if let (Some(sid_b64), Some(offer_id)) = (
                msg.get("sid").and_then(Value::as_str),
                msg.get("id").and_then(Value::as_str),
            ) {
                if let Ok(sid_vec) = unb64(sid_b64) {
                    if sid_vec.len() == 4 {
                        let sid = [sid_vec[0], sid_vec[1], sid_vec[2], sid_vec[3]];
                        let cached = self.inner.lock().sessions.get(&sid).and_then(|(s, d)| {
                            if d.dev == device.dev {
                                s.cached_answer_if_match(offer_id)
                            } else {
                                None
                            }
                        });
                        if let Some(ans) = cached {
                            self.send(&ans, addr);
                            return;
                        }
                    }
                }
            }
        }
        if !self.inner.lock().seen.fresh(&msg) {
            return;
        }
        if kind == "where" {
            if let Ok(stamped) = stamp_value(self.here(true)) {
                if let Ok(sealed) = seal_json(&device.key, &stamped, head) {
                    let mut reply = Vec::with_capacity(head.len() + sealed.len());
                    reply.extend_from_slice(head);
                    reply.extend_from_slice(&sealed);
                    self.send(&reply, addr);
                }
            }
        } else if kind == "offer" {
            self.answer_offer(device, &msg, head, addr);
        }
    }

    fn answer_offer(self: &Arc<Self>, device: Device, offer: &Value, head: &[u8], addr: SocketAddr) {
        let Some(sid_b64) = offer.get("sid").and_then(Value::as_str) else {
            return;
        };
        let Some(e_b64) = offer.get("e").and_then(Value::as_str) else {
            return;
        };
        let Some(offer_id) = offer.get("id").and_then(Value::as_str) else {
            return;
        };
        let Ok(sid_vec) = unb64(sid_b64) else {
            return;
        };
        let Ok(e_vec) = unb64(e_b64) else {
            return;
        };
        if sid_vec.len() != 4 || e_vec.len() != 32 {
            return;
        }
        let sid = [sid_vec[0], sid_vec[1], sid_vec[2], sid_vec[3]];
        let mut e_phone = [0u8; 32];
        e_phone.copy_from_slice(&e_vec);

        // Close any previous session belonging to the same device.
        let old_sessions: Vec<Arc<Session>> = {
            let inner = self.inner.lock();
            inner
                .sessions
                .values()
                .filter(|(_, owner)| owner.dev == device.dev)
                .map(|(s, _)| Arc::clone(s))
                .collect()
        };
        for old in old_sessions {
            old.close();
        }

        let Ok(pc_key) = X25519Key::generate() else {
            return;
        };
        let e_pc = pc_key.public_bytes();
        let Ok((to_pc, to_phone)) =
            pc_key.session_keys(&e_phone, &device.key, &sid, &e_phone, &e_pc)
        else {
            return;
        };
        let ping_every = offer.get("ping").and_then(Value::as_f64).unwrap_or(5.0);

        let link_send = Arc::clone(self);
        let send_fn = Arc::new(move |pkt: Vec<u8>, dst: SocketAddr| link_send.send(&pkt, dst));
        let session = Session::new(
            send_fn,
            SessionConfig {
                sid,
                send_key: to_phone,
                recv_key: to_pc,
                ping_every,
            },
            addr,
            SessionCallbacks::default(),
        );

        let Ok(stamped) = stamp_value(json!({
            "type": "answer",
            "sid": sid_b64,
            "re": offer_id,
            "e": b64(&e_pc),
        })) else {
            return;
        };
        let Ok(sealed) = seal_json(&device.key, &stamped, head) else {
            return;
        };
        let mut answer_pkt = Vec::with_capacity(head.len() + sealed.len());
        answer_pkt.extend_from_slice(head);
        answer_pkt.extend_from_slice(&sealed);
        session.set_answer_cache(offer_id.to_owned(), answer_pkt.clone());

        let link_end = Arc::clone(self);
        let sess_end = Arc::clone(&session);
        let dev_end = device.clone();
        session.set_on_closed(Arc::new(move || {
            link_end.inner.lock().sessions.remove(&sid);
            let on_ended = link_end.callbacks.lock().on_ended.clone();
            if let Some(cb) = on_ended {
                cb(Arc::clone(&sess_end), dev_end.clone());
            }
        }));

        self.inner
            .lock()
            .sessions
            .insert(sid, (Arc::clone(&session), device.clone()));
        self.send(&answer_pkt, addr);
        let on_session = self.callbacks.lock().on_session.clone();
        if let Some(cb) = on_session {
            cb(Arc::clone(&session), device);
        }
        let run_sess = Arc::clone(&session);
        let handle = tokio::spawn(async move {
            run_sess.run().await;
        });
        let mut inner = self.inner.lock();
        inner.tasks.retain(|t| !t.is_finished());
        inner.tasks.push(handle);
    }

    /// Hangs up and removes all active UDP sessions belonging to a forgotten device.
    pub fn forget_device(&self, dev: &[u8; 8]) {
        let matching: Vec<Arc<Session>> = {
            let mut inner = self.inner.lock();
            let sids: Vec<[u8; 4]> = inner
                .sessions
                .iter()
                .filter(|(_, (_, owner))| owner.dev == *dev)
                .map(|(sid, _)| *sid)
                .collect();
            let mut out = Vec::with_capacity(sids.len());
            for sid in sids {
                if let Some((sess, _)) = inner.sessions.remove(&sid) {
                    out.push(sess);
                }
            }
            out
        };
        for sess in matching {
            sess.hang_up();
        }
    }

    pub fn active_session_count(&self) -> usize {
        self.inner.lock().sessions.len()
    }
}

/// RFC 3986 percent-encoding (encodes spaces as `%20`, never `+`, matching iOS `URLComponents`).
pub fn percent_encode_rfc3986(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(*byte as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    out
}

/// Generates a 2D boolean QR code matrix (`true` = dark module) for `wife://pair` or `wife://here`.
pub fn qr_matrix(uri: &str) -> Result<Vec<Vec<bool>>> {
    let code = QrCode::new(uri.as_bytes()).map_err(|e| anyhow!("qr encode failed: {e}"))?;
    let width = code.width();
    let colors = code.to_colors();
    let mut rows = Vec::with_capacity(width);
    for r in 0..width {
        let mut row = Vec::with_capacity(width);
        for c in 0..width {
            row.push(colors[r * width + c] == Color::Dark);
        }
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{hk32, seal_json, stamp_value, X25519Key};
    use std::path::PathBuf;

    fn temp_store(tag: &str) -> (PathBuf, Arc<Mutex<Store>>) {
        let dir = std::env::temp_dir().join(format!(
            "wife_mobile_link_{tag}_{}",
            crate::crypto::now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = Arc::new(Mutex::new(Store::open(dir.clone()).unwrap()));
        (dir, store)
    }

    #[tokio::test]
    async fn udp_pair_and_handshake_end_to_end() {
        let (dir, store) = temp_store("e2e");
        let paired_dev: Arc<Mutex<Option<Device>>> = Arc::new(Mutex::new(None));
        let paired_sink = Arc::clone(&paired_dev);

        let link = Link::new(
            Arc::clone(&store),
            Some(0),
            true,
            LinkCallbacks {
                on_paired: Some(Arc::new(move |d| *paired_sink.lock() = Some(d))),
                ..Default::default()
            },
        );
        link.start().await.unwrap();
        let port = link.port();
        assert!(port > 0);

        let (uri, _exp, matrix) = link.begin_pairing().unwrap();
        assert!(uri.starts_with("wife://pair?v=1&pc="));
        assert!(!matrix.is_empty() && matrix.len() == matrix[0].len());

        // Parse pc pub and secret from QR URI like a real phone does.
        let parsed = url::Url::parse(&uri).unwrap();
        let params: HashMap<String, String> = parsed.query_pairs().into_owned().collect();
        let pc_pub_vec = unb64(&params["pc"]).unwrap();
        let secret_vec = unb64(&params["s"]).unwrap();
        let mut pc_pub = [0u8; 32];
        let mut secret = [0u8; 32];
        pc_pub.copy_from_slice(&pc_pub_vec);
        secret.copy_from_slice(&secret_vec);

        let phone_key = X25519Key::generate().unwrap();
        let expected_link = phone_key.link_key_phone(&pc_pub, &secret).unwrap();

        let phone_sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let pc_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));

        // Send WP1 pair request.
        let mut head = Vec::with_capacity(35);
        head.extend_from_slice(b"WP1");
        head.extend_from_slice(&phone_key.public_bytes());
        let pair_key = hk32(&secret, b"pair").unwrap();
        let req = seal_json(&pair_key, &stamp_value(json!({"name": "iPhone"})).unwrap(), &head).unwrap();
        let mut pkt = head.clone();
        pkt.extend_from_slice(&req);
        phone_sock.send_to(&pkt, pc_addr).await.unwrap();

        let mut buf = [0u8; 4096];
        let (n, _) = tokio::time::timeout(Duration::from_secs(2), phone_sock.recv_from(&mut buf))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(&buf[..35], head.as_slice());
        let reply = open_sealed(&expected_link, &buf[35..n], &head).unwrap();
        assert_eq!(reply["type"], "paired");
        let dev_vec = unb64(reply["dev"].as_str().unwrap()).unwrap();
        assert_eq!(dev_vec.len(), 8);
        assert_eq!(paired_dev.lock().as_ref().unwrap().key, expected_link);

        // Send WM1 offer and verify answer decrypts cleanly.
        let e_phone = X25519Key::generate().unwrap();
        let sid = [0xaa, 0xbb, 0xcc, 0xdd];
        let mut wm_head = Vec::with_capacity(11);
        wm_head.extend_from_slice(b"WM1");
        wm_head.extend_from_slice(&dev_vec);
        let offer_body = stamp_value(json!({
            "type": "offer",
            "sid": b64(&sid),
            "e": b64(&e_phone.public_bytes()),
            "ping": 5
        }))
        .unwrap();
        let offer_sealed = seal_json(&expected_link, &offer_body, &wm_head).unwrap();
        let mut offer_pkt = wm_head.clone();
        offer_pkt.extend_from_slice(&offer_sealed);
        phone_sock.send_to(&offer_pkt, pc_addr).await.unwrap();

        let (n2, _) = tokio::time::timeout(Duration::from_secs(2), phone_sock.recv_from(&mut buf))
            .await
            .unwrap()
            .unwrap();
        let ans = open_sealed(&expected_link, &buf[11..n2], &wm_head).unwrap();
        assert_eq!(ans["type"], "answer");
        assert_eq!(ans["sid"], b64(&sid));

        link.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qr_pairing_encodes_spaces_as_percent20() {
        assert_eq!(percent_encode_rfc3986("My Home PC"), "My%20Home%20PC");
        assert!(!percent_encode_rfc3986("A B").contains('+'));
    }
}
