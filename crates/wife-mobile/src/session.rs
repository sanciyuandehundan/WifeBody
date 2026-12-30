//! Encrypted UDP `WC` session: 64-pkt replay window, keepalive, Opus audio, reliable chunked messages, and roaming.

use crate::crypto::{b64, chacha_decrypt, chacha_encrypt, now_ms};
use anyhow::{bail, Result};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const KIND_PING: u8 = 1;
pub const KIND_PONG: u8 = 2;
pub const KIND_AUDIO: u8 = 3;
pub const KIND_MESSAGE: u8 = 4;
pub const KIND_ACK: u8 = 5;
pub const KIND_BYE: u8 = 6;
pub const KIND_RELAY: u8 = 7;

pub const DEAD_SECS: f64 = 20.0;
pub const RESEND_INTERVAL: Duration = Duration::from_millis(300);
pub const MESSAGE_PIECE: usize = 1000;
pub const MESSAGE_WINDOW: usize = 32;
pub const MAX_EARLY: usize = 256;
pub const MAX_JOINED: usize = 8 * 1024 * 1024;
pub const MAX_RELAY_AUDIO: usize = 1169;
pub const MAX_RELAY_MESSAGE: usize = 16368;

pub type UdpSendFn = Arc<dyn Fn(Vec<u8>, SocketAddr) + Send + Sync>;

#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    pub sid: [u8; 4],
    pub send_key: [u8; 32],
    pub recv_key: [u8; 32],
    pub ping_every: f64,
}

#[derive(Default)]
pub struct SessionDataCallbacks {
    pub on_message: Option<Arc<dyn Fn(Value) + Send + Sync>>,
    pub on_audio: Option<Arc<dyn Fn(u16, Vec<u8>) + Send + Sync>>,
    pub on_relay: Option<Arc<dyn Fn(Vec<u8>) + Send + Sync>>,
    pub on_rtt: Option<Arc<dyn Fn(u32) + Send + Sync>>,
}

#[derive(Default)]
pub struct SessionCallbacks {
    pub on_message: Option<Arc<dyn Fn(Value) + Send + Sync>>,
    pub on_audio: Option<Arc<dyn Fn(u16, Vec<u8>) + Send + Sync>>,
    pub on_relay: Option<Arc<dyn Fn(Vec<u8>) + Send + Sync>>,
    pub on_rtt: Option<Arc<dyn Fn(u32) + Send + Sync>>,
    pub on_closed: Option<Arc<dyn Fn() + Send + Sync>>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SessionStats {
    pub pkg: u64,
    pub audio: u64,
    pub msg: u64,
}

struct SessionInner {
    addr: SocketAddr,
    ping_every: f64,
    rtt_ms: Option<u32>,
    out_n: u64,
    top_in: u64,
    recent_mask: u64,
    next_out_seq: u32,
    unacked: BTreeMap<u32, (Vec<u8>, Instant)>,
    waiting: VecDeque<Vec<u8>>,
    next_in_seq: u32,
    early: HashMap<u32, Vec<u8>>,
    joined: Vec<u8>,
    audio_seq: u16,
    heard: Instant,
    stats: SessionStats,
    closed: bool,
    answer_id: Option<String>,
    answer_packet: Option<Vec<u8>>,
    callbacks: SessionCallbacks,
}

pub struct Session {
    send: UdpSendFn,
    pub sid: [u8; 4],
    send_key: [u8; 32],
    recv_key: [u8; 32],
    inner: Mutex<SessionInner>,
}

impl Session {
    pub fn new(
        send: UdpSendFn,
        cfg: SessionConfig,
        addr: SocketAddr,
        callbacks: SessionCallbacks,
    ) -> Arc<Self> {
        Arc::new(Self {
            send,
            sid: cfg.sid,
            send_key: cfg.send_key,
            recv_key: cfg.recv_key,
            inner: Mutex::new(SessionInner {
                addr,
                ping_every: if cfg.ping_every > 0.0 {
                    cfg.ping_every
                } else {
                    5.0
                },
                rtt_ms: None,
                out_n: 0,
                top_in: 0,
                recent_mask: 0,
                next_out_seq: 0,
                unacked: BTreeMap::new(),
                waiting: VecDeque::new(),
                next_in_seq: 1,
                early: HashMap::new(),
                joined: Vec::new(),
                audio_seq: 0,
                heard: Instant::now(),
                stats: SessionStats::default(),
                closed: false,
                answer_id: None,
                answer_packet: None,
                callbacks,
            }),
        })
    }

    /// Installs data callbacks without touching the lifecycle `on_closed` callback owned by `Link`.
    pub fn set_data_callbacks(&self, data: SessionDataCallbacks) {
        let mut inner = self.inner.lock();
        inner.callbacks.on_message = data.on_message;
        inner.callbacks.on_audio = data.on_audio;
        inner.callbacks.on_relay = data.on_relay;
        inner.callbacks.on_rtt = data.on_rtt;
    }

    pub fn set_on_closed(&self, on_closed: Arc<dyn Fn() + Send + Sync>) {
        self.inner.lock().callbacks.on_closed = Some(on_closed);
    }

    pub fn set_answer_cache(&self, offer_id: String, packet: Vec<u8>) {
        let mut inner = self.inner.lock();
        inner.answer_id = Some(offer_id);
        inner.answer_packet = Some(packet);
    }

    pub fn cached_answer_if_match(&self, offer_id: &str) -> Option<Vec<u8>> {
        let inner = self.inner.lock();
        if inner.answer_id.as_deref() == Some(offer_id) {
            inner.answer_packet.clone()
        } else {
            None
        }
    }

    pub fn addr(&self) -> SocketAddr {
        self.inner.lock().addr
    }

    pub fn is_closed(&self) -> bool {
        self.inner.lock().closed
    }

    pub fn stats(&self) -> SessionStats {
        self.inner.lock().stats
    }

    pub fn rtt_ms(&self) -> Option<u32> {
        self.inner.lock().rtt_ms
    }

    pub fn set_ping_every(&self, secs: f64) {
        if secs.is_finite() && secs >= 1.0 {
            self.inner.lock().ping_every = secs;
        }
    }

    pub fn dead_after(&self) -> Duration {
        let ping = self.inner.lock().ping_every;
        Duration::from_secs_f64(DEAD_SECS.max(4.0 * ping))
    }

    pub fn next_audio_seq(&self) -> u16 {
        self.inner.lock().audio_seq.wrapping_add(1)
    }

    fn build_packet_locked(&self, inner: &mut SessionInner, kind: u8, body: &[u8]) -> Option<(Vec<u8>, SocketAddr)> {
        if inner.closed {
            return None;
        }
        inner.out_n += 1;
        let mut header = [0u8; 14];
        header[0..2].copy_from_slice(b"WC");
        header[2..6].copy_from_slice(&self.sid);
        header[6..14].copy_from_slice(&inner.out_n.to_be_bytes());

        let mut nonce = [0u8; 12];
        nonce[4..12].copy_from_slice(&header[6..14]);

        let mut plain = Vec::with_capacity(1 + body.len());
        plain.push(kind);
        plain.extend_from_slice(body);
        let ct = chacha_encrypt(&self.send_key, &nonce, &plain, &header).ok()?;

        let mut pkt = Vec::with_capacity(14 + ct.len());
        pkt.extend_from_slice(&header);
        pkt.extend_from_slice(&ct);
        Some((pkt, inner.addr))
    }

    fn send_packet(&self, kind: u8, body: &[u8]) {
        let maybe = {
            let mut inner = self.inner.lock();
            self.build_packet_locked(&mut inner, kind, body)
        };
        if let Some((pkt, addr)) = maybe {
            (self.send)(pkt, addr);
        }
    }

    pub fn ping(&self) {
        let ms = now_ms() as u64;
        self.send_packet(KIND_PING, &ms.to_be_bytes());
    }

    pub fn send_audio(&self, opus_frame: &[u8]) {
        let maybe = {
            let mut inner = self.inner.lock();
            if inner.closed {
                return;
            }
            inner.audio_seq = inner.audio_seq.wrapping_add(1);
            let mut body = Vec::with_capacity(2 + opus_frame.len());
            body.extend_from_slice(&inner.audio_seq.to_be_bytes());
            body.extend_from_slice(opus_frame);
            self.build_packet_locked(&mut inner, KIND_AUDIO, &body)
        };
        if let Some((pkt, addr)) = maybe {
            (self.send)(pkt, addr);
        }
    }

    pub fn send_relay_audio(&self, data: &[u8]) -> bool {
        if data.len() > MAX_RELAY_AUDIO || self.is_closed() {
            return false;
        }
        self.send_packet(KIND_RELAY, data);
        true
    }

    pub fn send_relay_message(&self, data: &[u8]) -> bool {
        if data.len() > MAX_RELAY_MESSAGE {
            return false;
        }
        let allow = {
            let inner = self.inner.lock();
            !inner.closed && (inner.waiting.len() <= 64 || data.first() == Some(&0))
        };
        if !allow {
            return false;
        }
        self.send_json(&json!({"type": "relay-record", "data": b64(data)}))
            .is_ok()
    }

    pub fn send_json<T: Serialize>(&self, message: &T) -> Result<()> {
        let data = serde_json::to_vec(message)?;
        self.send_message_bytes(&data);
        Ok(())
    }

    pub fn send_message_bytes(&self, data: &[u8]) {
        let to_send = {
            let mut inner = self.inner.lock();
            if inner.closed {
                return;
            }
            let total_chunks = if data.is_empty() {
                1
            } else {
                data.len().div_ceil(MESSAGE_PIECE)
            };
            for i in 0..total_chunks {
                let start = i * MESSAGE_PIECE;
                let end = (start + MESSAGE_PIECE).min(data.len());
                let more = u8::from(i + 1 < total_chunks);
                inner.next_out_seq = inner.next_out_seq.wrapping_add(1);
                let mut piece = Vec::with_capacity(5 + (end - start));
                piece.extend_from_slice(&inner.next_out_seq.to_be_bytes());
                piece.push(more);
                piece.extend_from_slice(&data[start..end]);
                inner.waiting.push_back(piece);
            }
            self.flush_locked(&mut inner)
        };
        for (pkt, addr) in to_send {
            (self.send)(pkt, addr);
        }
    }

    fn flush_locked(&self, inner: &mut SessionInner) -> Vec<(Vec<u8>, SocketAddr)> {
        let mut out = Vec::new();
        let now = Instant::now();
        while inner.unacked.len() < MESSAGE_WINDOW {
            let Some(body) = inner.waiting.pop_front() else {
                break;
            };
            let seq = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
            if let Some(pkt) = self.build_packet_locked(inner, KIND_MESSAGE, &body) {
                inner.unacked.insert(seq, (body, now));
                out.push(pkt);
            }
        }
        out
    }

    pub fn hang_up(&self) {
        self.send_packet(KIND_BYE, &[]);
        self.close();
    }

    pub fn close(&self) {
        let cb = {
            let mut inner = self.inner.lock();
            if inner.closed {
                return;
            }
            inner.closed = true;
            std::mem::take(&mut inner.callbacks).on_closed
        };
        if let Some(cb) = cb {
            cb();
        }
    }

    fn fresh_locked(inner: &SessionInner, n: u64) -> bool {
        if n == 0 {
            return false;
        }
        if n > inner.top_in {
            return true;
        }
        let delta = inner.top_in - n;
        delta < 64 && (inner.recent_mask & (1u64 << delta)) == 0
    }

    fn accept_locked(inner: &mut SessionInner, n: u64) {
        if n > inner.top_in {
            let shift = n - inner.top_in;
            inner.recent_mask = if shift < 64 {
                (inner.recent_mask << shift) | 1
            } else {
                1
            };
            inner.top_in = n;
        } else {
            let delta = inner.top_in - n;
            if delta < 64 {
                inner.recent_mask |= 1u64 << delta;
            }
        }
    }

    pub fn received(&self, data: &[u8], addr: SocketAddr) -> Result<()> {
        if data.len() < 31 {
            bail!("short session packet");
        }
        let header = &data[..14];
        if &header[..2] != b"WC" || &header[2..6] != &self.sid {
            bail!("session header mismatch");
        }
        let n = u64::from_be_bytes([
            header[6], header[7], header[8], header[9], header[10], header[11], header[12],
            header[13],
        ]);
        {
            let inner = self.inner.lock();
            if inner.closed || !Self::fresh_locked(&inner, n) {
                return Ok(());
            }
        }
        let mut nonce = [0u8; 12];
        nonce[4..12].copy_from_slice(&header[6..14]);
        let plain = chacha_decrypt(&self.recv_key, &nonce, &data[14..], header)?;
        if plain.is_empty() {
            return Ok(());
        }
        let kind = plain[0];
        let body = &plain[1..];

        let mut outgoing: Vec<(Vec<u8>, SocketAddr)> = Vec::new();
        let mut delivered_msgs: Vec<Value> = Vec::new();
        let mut audio_event: Option<(u16, Vec<u8>)> = None;
        let mut relay_event: Option<Vec<u8>> = None;
        let mut rtt_event: Option<u32> = None;
        let mut close_now = false;
        let (on_msg, on_audio, on_relay, on_rtt) = {
            let mut inner = self.inner.lock();
            if inner.closed || !Self::fresh_locked(&inner, n) {
                return Ok(());
            }
            Self::accept_locked(&mut inner, n);
            // Seamless Wi-Fi <-> 5G roaming: update peer address on every authenticated packet.
            inner.addr = addr;
            inner.heard = Instant::now();
            inner.stats.pkg += 1;
            match kind {
                KIND_PING => {
                    if let Some(pkt) = self.build_packet_locked(&mut inner, KIND_PONG, body) {
                        outgoing.push(pkt);
                    }
                }
                KIND_PONG if body.len() >= 8 => {
                    let sent_ms = u64::from_be_bytes([
                        body[0], body[1], body[2], body[3], body[4], body[5], body[6], body[7],
                    ]) as i64;
                    let rtt = now_ms().saturating_sub(sent_ms);
                    if (0..=60_000).contains(&rtt) {
                        let rtt_u32 = rtt as u32;
                        inner.rtt_ms = Some(rtt_u32);
                        rtt_event = Some(rtt_u32);
                    }
                }
                KIND_AUDIO if body.len() >= 2 => {
                    inner.stats.audio += 1;
                    let seq = u16::from_be_bytes([body[0], body[1]]);
                    audio_event = Some((seq, body[2..].to_vec()));
                }
                KIND_RELAY if body.len() <= MAX_RELAY_AUDIO => {
                    relay_event = Some(body.to_vec());
                }
                KIND_MESSAGE if body.len() >= 5 => {
                    inner.stats.msg += 1;
                    let seq = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                    let piece = body[4..].to_vec();
                    if seq >= inner.next_in_seq
                        && (inner.early.contains_key(&seq) || inner.early.len() < MAX_EARLY)
                    {
                        inner.early.insert(seq, piece);
                    }
                    loop {
                        let next_seq = inner.next_in_seq;
                        let Some(chunk) = inner.early.remove(&next_seq) else {
                            break;
                        };
                        inner.next_in_seq = inner.next_in_seq.wrapping_add(1);
                        let payload = &chunk[1..];
                        if inner.joined.len() + payload.len() > MAX_JOINED {
                            inner.joined.clear();
                            close_now = true;
                            break;
                        }
                        inner.joined.extend_from_slice(payload);
                        if chunk[0] == 0 {
                            let full = std::mem::take(&mut inner.joined);
                            if let Ok(Value::Object(map)) = serde_json::from_slice::<Value>(&full) {
                                delivered_msgs.push(Value::Object(map));
                            }
                        }
                    }
                    if !close_now {
                        let ack_upto = inner.next_in_seq.wrapping_sub(1);
                        if let Some(pkt) =
                            self.build_packet_locked(&mut inner, KIND_ACK, &ack_upto.to_be_bytes())
                        {
                            outgoing.push(pkt);
                        }
                    }
                }
                KIND_ACK if body.len() >= 4 => {
                    let upto = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                    inner.unacked.retain(|&s, _| s > upto);
                    outgoing.extend(self.flush_locked(&mut inner));
                }
                KIND_BYE => {
                    close_now = true;
                }
                _ => {}
            }
            (
                inner.callbacks.on_message.clone(),
                inner.callbacks.on_audio.clone(),
                inner.callbacks.on_relay.clone(),
                inner.callbacks.on_rtt.clone(),
            )
        };

        for (pkt, dst) in outgoing {
            (self.send)(pkt, dst);
        }
        if close_now {
            self.close();
            return Ok(());
        }
        if let (Some(cb), Some(ms)) = (on_rtt, rtt_event) {
            cb(ms);
        }
        if let (Some(cb), Some((seq, frame))) = (on_audio, audio_event) {
            cb(seq, frame);
        }
        if let (Some(cb), Some(raw)) = (on_relay, relay_event) {
            cb(raw);
        }
        if let Some(cb) = on_msg {
            for msg in delivered_msgs {
                cb(msg);
            }
        }
        Ok(())
    }

    pub async fn run(self: Arc<Self>) {
        let mut last_ping: Option<Instant> = None;
        while !self.is_closed() {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let now = Instant::now();
            let (expired, resends, should_ping) = {
                let mut inner = self.inner.lock();
                if inner.closed {
                    return;
                }
                let dead = Duration::from_secs_f64(DEAD_SECS.max(4.0 * inner.ping_every));
                if now.duration_since(inner.heard) > dead {
                    (true, Vec::new(), false)
                } else {
                    let mut to_resend = Vec::new();
                    let due_seqs: Vec<u32> = inner
                        .unacked
                        .iter()
                        .filter(|(_, (_, at))| now.duration_since(*at) > RESEND_INTERVAL)
                        .map(|(&s, _)| s)
                        .collect();
                    for seq in due_seqs {
                        if let Some((body, at)) = inner.unacked.get_mut(&seq) {
                            let body_copy = body.clone();
                            *at = now;
                            if let Some(pkt) =
                                self.build_packet_locked(&mut inner, KIND_MESSAGE, &body_copy)
                            {
                                to_resend.push(pkt);
                            }
                        }
                    }
                    let ping_due = last_ping.is_none_or(|lp| {
                        now.duration_since(lp) >= Duration::from_secs_f64(inner.ping_every)
                    });
                    (false, to_resend, ping_due)
                }
            };
            if expired {
                self.close();
                return;
            }
            for (pkt, dst) in resends {
                (self.send)(pkt, dst);
            }
            if should_ping {
                last_ping = Some(now);
                self.ping();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{hex_decode, hex_encode, X25519Key};
    use std::net::{Ipv4Addr, SocketAddrV4};

    #[derive(Serialize)]
    struct SayHi {
        #[serde(rename = "type")]
        kind: &'static str,
        text: String,
    }

    #[test]
    fn golden_vector_session_keys_and_first_message_packet() {
        let pc = X25519Key::from_secret([1u8; 32]);
        let phone = X25519Key::from_secret([2u8; 32]);
        let mut secret = [0u8; 32];
        for (i, b) in secret.iter_mut().enumerate() {
            *b = i as u8;
        }
        let link = pc.link_key_pc(&phone.public_bytes(), &secret).unwrap();

        let e_phone = X25519Key::from_secret([3u8; 32]);
        let e_pc = X25519Key::from_secret([4u8; 32]);
        assert_eq!(
            hex_encode(&e_phone.public_bytes()),
            "5dfedd3b6bd47f6fa28ee15d969d5bb0ea53774d488bdaf9df1c6e0124b3ef22"
        );
        assert_eq!(
            hex_encode(&e_pc.public_bytes()),
            "ac01b2209e86354fb853237b5de0f4fab13c7fcbf433a61c019369617fecf10b"
        );

        let sid = [1, 2, 3, 4];
        let (to_pc_a, to_phone_a) = e_phone
            .session_keys(
                &e_pc.public_bytes(),
                &link,
                &sid,
                &e_phone.public_bytes(),
                &e_pc.public_bytes(),
            )
            .unwrap();
        let (to_pc_b, to_phone_b) = e_pc
            .session_keys(
                &e_phone.public_bytes(),
                &link,
                &sid,
                &e_phone.public_bytes(),
                &e_pc.public_bytes(),
            )
            .unwrap();
        assert_eq!((to_pc_a, to_phone_a), (to_pc_b, to_phone_b));
        assert_eq!(
            hex_encode(&to_pc_a),
            "899c30adb63f3da2681c73599e1ecf6392e425b294b8f699d4e656b4feff3c9e"
        );
        assert_eq!(
            hex_encode(&to_phone_a),
            "89924c4eace6938a4102b638075a7015cabd0e8a08f73890313ccc7ba98a714e"
        );

        let packets: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let pkt_sink = Arc::clone(&packets);
        let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 18766));
        let session = Session::new(
            Arc::new(move |pkt, _| pkt_sink.lock().push(pkt)),
            SessionConfig {
                sid,
                send_key: to_pc_a,
                recv_key: to_phone_a,
                ping_every: 5.0,
            },
            addr,
            SessionCallbacks::default(),
        );
        // Fixture `say_hi` UTF-8 bytes from `crates/wife-mobile/tests/fixtures/vectors_inputs.json`.
        let say_hi = String::from_utf8(hex_decode("e4bda0e5a5bd")).unwrap();
        session
            .send_json(&SayHi {
                kind: "say",
                text: say_hi,
            })
            .unwrap();
        let captured = packets.lock();
        assert_eq!(captured.len(), 1);
        assert_eq!(
            hex_encode(&captured[0]),
            "57430102030400000000000000014c98b19e4d8a34ffd80525a6eb5944b9e194e41e6e7aca3522b95325b802dc95d24748fbe03c1fbcc5783ef6bf6c248467615530"
        );
    }

    #[test]
    fn fragmentation_reordering_replay_and_roaming() {
        let sid = [9, 8, 7, 6];
        let k_ab = [0x11u8; 32];
        let k_ba = [0x22u8; 32];
        let addr_wifi = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 20), 50000));
        let addr_5g = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(100, 64, 1, 9), 51234));

        let wire_a_to_b: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let wire_b_to_a: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let received_b: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));

        let w_ab = Arc::clone(&wire_a_to_b);
        let sess_a = Session::new(
            Arc::new(move |pkt, _| w_ab.lock().push(pkt)),
            SessionConfig {
                sid,
                send_key: k_ab,
                recv_key: k_ba,
                ping_every: 5.0,
            },
            addr_wifi,
            SessionCallbacks::default(),
        );

        let w_ba = Arc::clone(&wire_b_to_a);
        let rb = Arc::clone(&received_b);
        let sess_b = Session::new(
            Arc::new(move |pkt, _| w_ba.lock().push(pkt)),
            SessionConfig {
                sid,
                send_key: k_ba,
                recv_key: k_ab,
                ping_every: 5.0,
            },
            addr_wifi,
            SessionCallbacks {
                on_message: Some(Arc::new(move |m| rb.lock().push(m))),
                ..Default::default()
            },
        );

        // Send a >3000 byte message (4 chunks of 1000 bytes).
        let big_text = "x".repeat(3200);
        sess_a
            .send_json(&json!({"type": "say", "text": big_text}))
            .unwrap();
        let chunks = std::mem::take(&mut *wire_a_to_b.lock());
        assert_eq!(chunks.len(), 4);

        // Deliver out of order: chunk 2, chunk 0 (from Wi-Fi), chunk 3 (roamed to 5G), chunk 1.
        sess_b.received(&chunks[2], addr_wifi).unwrap();
        sess_b.received(&chunks[0], addr_wifi).unwrap();
        // Replay chunk 0 must be ignored cleanly.
        sess_b.received(&chunks[0], addr_wifi).unwrap();
        assert!(received_b.lock().is_empty());

        sess_b.received(&chunks[3], addr_5g).unwrap();
        assert_eq!(sess_b.addr(), addr_5g);
        sess_b.received(&chunks[1], addr_5g).unwrap();

        let got = received_b.lock();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["text"].as_str().unwrap().len(), 3200);

        // Feed ACKs back to A so unacked clears.
        for ack in std::mem::take(&mut *wire_b_to_a.lock()) {
            sess_a.received(&ack, addr_5g).unwrap();
        }
        assert_eq!(sess_a.addr(), addr_5g);
    }

    #[test]
    fn session_close_breaks_arc_reference_cycle() {
        let sess = Session::new(
            Arc::new(|_, _| {}),
            SessionConfig {
                sid: [1, 2, 3, 4],
                send_key: [1; 32],
                recv_key: [2; 32],
                ping_every: 5.0,
            },
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 18766)),
            SessionCallbacks::default(),
        );
        let weak = Arc::downgrade(&sess);
        let captured = Arc::clone(&sess);
        sess.set_on_closed(Arc::new(move || {
            assert!(captured.is_closed());
        }));
        sess.close();
        drop(sess);
        assert!(weak.upgrade().is_none(), "Session::close must drop callbacks and break Arc cycle");
    }
}
