//! BitTorrent DHT (BEP 5, 42, 43, 44) active only when `find == "dht"`.

use crate::bencode::{decode, encode, BValue};
use crate::crypto::{ed25519_public, ed25519_verify, now_ms, now_secs_f64, random_bytes};
use anyhow::{anyhow, Result};
use parking_lot::Mutex;
use ring::signature::Ed25519KeyPair;
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::oneshot;

pub const K: usize = 8;
pub const ALPHA: usize = 8;
pub const QUERY_TIMEOUT: Duration = Duration::from_secs(2);
pub const ITEM_SECONDS: f64 = 2.0 * 3600.0;
pub const PEER_SECONDS: f64 = 30.0 * 60.0;
pub const MAX_ITEMS: usize = 2000;
pub const MAX_HASHES: usize = 2000;
pub const MAX_PERSIST_NODES: usize = 300;

pub type NodeId = [u8; 20];
pub type DhtSendFn = Arc<dyn Fn(Vec<u8>, SocketAddr) + Send + Sync>;

pub fn xor_distance(a: &NodeId, b: &NodeId) -> [u8; 20] {
    let mut out = [0u8; 20];
    for i in 0..20 {
        out[i] = a[i] ^ b[i];
    }
    out
}

fn bit_length_160(d: &[u8; 20]) -> usize {
    for (idx, &byte) in d.iter().enumerate() {
        if byte != 0 {
            let leading = byte.leading_zeros() as usize;
            return 160 - (idx * 8 + leading);
        }
    }
    0
}

pub fn compact_v4(addr: SocketAddrV4) -> [u8; 6] {
    let mut out = [0u8; 6];
    out[..4].copy_from_slice(&addr.ip().octets());
    out[4..6].copy_from_slice(&addr.port().to_be_bytes());
    out
}

pub fn uncompact_v4(data: &[u8]) -> Option<SocketAddrV4> {
    if data.len() < 6 {
        return None;
    }
    let ip = Ipv4Addr::new(data[0], data[1], data[2], data[3]);
    let port = u16::from_be_bytes([data[4], data[5]]);
    Some(SocketAddrV4::new(ip, port))
}

pub fn parse_nodes(data: &[u8]) -> Vec<(NodeId, SocketAddrV4)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 26 <= data.len() {
        let mut id = [0u8; 20];
        id.copy_from_slice(&data[i..i + 20]);
        if let Some(addr) = uncompact_v4(&data[i + 20..i + 26]) {
            out.push((id, addr));
        }
        i += 26;
    }
    out
}

pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0x82f6_3b78
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xffff_ffff
}

/// BEP 42 secure node ID derived from public IPv4 and random bytes.
pub fn secure_id(ip: Ipv4Addr, rand_bytes: &[u8; 20]) -> NodeId {
    let r = (rand_bytes[19] & 7) as u32;
    let masked = (u32::from(ip) & 0x030f_3fff) | (r << 29);
    let crc = crc32c(&masked.to_be_bytes());
    let mut out = *rand_bytes;
    out[0] = ((crc >> 24) & 0xff) as u8;
    out[1] = ((crc >> 16) & 0xff) as u8;
    out[2] = (((crc >> 8) & 0xf8) as u8) | (rand_bytes[2] & 7);
    out
}

pub fn is_secure(node_id: &NodeId, ip: Ipv4Addr) -> bool {
    if ip.is_private() || ip.is_loopback() {
        return true;
    }
    secure_id(ip, node_id)[..3] == node_id[..3]
}

/// BEP 44 canonical signed buffer for mutable item signature.
pub fn signed_payload(salt: &[u8], seq: i64, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if !salt.is_empty() {
        out.extend_from_slice(b"4:salt");
        out.extend_from_slice(&encode(&BValue::bytes(salt.to_vec())));
    }
    out.extend_from_slice(b"3:seq");
    out.extend_from_slice(&encode(&BValue::Int(seq)));
    out.extend_from_slice(b"1:v");
    out.extend_from_slice(&encode(&BValue::bytes(value.to_vec())));
    out
}

fn sha1_20(data: &[u8]) -> [u8; 20] {
    let digest = Sha1::digest(data);
    let mut out = [0u8; 20];
    out.copy_from_slice(&digest);
    out
}

fn is_global_v4(ip: Ipv4Addr) -> bool {
    !(ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_unspecified()
        || ip.is_multicast())
}

#[derive(Debug, Clone)]
struct TableEntry {
    addr: SocketAddrV4,
    last_seen: f64,
    failures: u32,
}

#[derive(Debug, Clone)]
struct StoredItem {
    value: BValue,
    key: Option<Vec<u8>>,
    sig: Option<Vec<u8>>,
    seq: Option<i64>,
    at: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedDht {
    id: String,
    nodes: Vec<(String, String, u16)>,
}

struct DhtInner {
    id: NodeId,
    table: HashMap<NodeId, TableEntry>,
    items: HashMap<[u8; 20], StoredItem>,
    peers: HashMap<[u8; 20], HashMap<[u8; 6], f64>>,
    votes: VecDeque<SocketAddrV4>,
    pending: HashMap<[u8; 2], oneshot::Sender<BValue>>,
    secrets: [[u8; 16]; 2],
}

pub struct DhtNode {
    send: DhtSendFn,
    cache: Option<PathBuf>,
    read_only: bool,
    local: bool,
    bootstrap: Vec<(String, u16)>,
    inner: Mutex<DhtInner>,
}

#[derive(Debug, Clone)]
pub struct DhtOptions {
    pub cache: Option<PathBuf>,
    pub read_only: bool,
    pub local: bool,
    pub bootstrap: Vec<(String, u16)>,
}

impl DhtNode {
    pub fn new(send: DhtSendFn, opts: DhtOptions) -> Result<Self> {
        let mut id = random_bytes::<20>()?;
        let mut table = HashMap::new();
        if let Some(ref path) = opts.cache {
            if path.is_file() {
                if let Ok(text) = std::fs::read_to_string(path) {
                    if let Ok(saved) = serde_json::from_str::<PersistedDht>(&text) {
                        if let Some(parsed_id) = hex_to_20(&saved.id) {
                            id = parsed_id;
                        }
                        for (nid_hex, host, port) in saved.nodes {
                            if let (Some(nid), Ok(ip)) = (hex_to_20(&nid_hex), host.parse::<Ipv4Addr>()) {
                                table.insert(
                                    nid,
                                    TableEntry {
                                        addr: SocketAddrV4::new(ip, port),
                                        last_seen: 0.0,
                                        failures: 0,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
        let secrets = [random_bytes::<16>()?, random_bytes::<16>()?];
        Ok(Self {
            send,
            cache: opts.cache,
            read_only: opts.read_only,
            local: opts.local,
            bootstrap: opts.bootstrap,
            inner: Mutex::new(DhtInner {
                id,
                table,
                items: HashMap::new(),
                peers: HashMap::new(),
                votes: VecDeque::with_capacity(16),
                pending: HashMap::new(),
                secrets,
            }),
        })
    }

    pub fn node_id(&self) -> NodeId {
        self.inner.lock().id
    }

    pub fn usable(&self, addr: SocketAddrV4) -> bool {
        if addr.port() == 0 {
            return false;
        }
        self.local || is_global_v4(*addr.ip())
    }

    pub fn external(&self) -> Option<SocketAddrV4> {
        let inner = self.inner.lock();
        if inner.votes.len() < 3 {
            return None;
        }
        let mut counts: HashMap<SocketAddrV4, usize> = HashMap::new();
        for &v in &inner.votes {
            *counts.entry(v).or_insert(0) += 1;
        }
        let (best, count) = counts.into_iter().max_by_key(|&(_, c)| c)?;
        if count * 2 > inner.votes.len() {
            Some(best)
        } else {
            None
        }
    }

    pub fn good(&self, limit: usize) -> Vec<String> {
        let inner = self.inner.lock();
        let mut items: Vec<_> = inner
            .table
            .values()
            .filter(|e| e.failures == 0 && e.last_seen > 0.0)
            .collect();
        items.sort_by(|a, b| b.last_seen.total_cmp(&a.last_seen));
        items
            .into_iter()
            .take(limit)
            .map(|e| format!("{}:{}", e.addr.ip(), e.addr.port()))
            .collect()
    }

    pub fn save(&self) {
        let Some(ref path) = self.cache else {
            return;
        };
        let inner = self.inner.lock();
        let nodes: Vec<(String, String, u16)> = inner
            .table
            .iter()
            .filter(|(_, e)| e.failures == 0)
            .take(MAX_PERSIST_NODES)
            .map(|(nid, e)| (bytes_to_hex(nid), e.addr.ip().to_string(), e.addr.port()))
            .collect();
        let persisted = PersistedDht {
            id: bytes_to_hex(&inner.id),
            nodes,
        };
        if let Ok(text) = serde_json::to_string(&persisted) {
            let _ = crate::store::write_atomic(path, &text);
        }
    }

    fn saw(&self, nid: &[u8], addr: SocketAddrV4) {
        if nid.len() != 20 || !self.usable(addr) {
            return;
        }
        let mut id = [0u8; 20];
        id.copy_from_slice(nid);
        let mut inner = self.inner.lock();
        if id == inner.id {
            return;
        }
        let now = now_secs_f64();
        if let Some(entry) = inner.table.get_mut(&id) {
            entry.addr = addr;
            entry.last_seen = now;
            entry.failures = 0;
            return;
        }
        let bucket = 160 - bit_length_160(&xor_distance(&inner.id, &id));
        let same: Vec<NodeId> = inner
            .table
            .keys()
            .copied()
            .filter(|n| 160 - bit_length_160(&xor_distance(&inner.id, n)) == bucket)
            .collect();
        if same.len() >= K {
            if let Some(worst) = same.into_iter().max_by(|a, b| {
                let ea = &inner.table[a];
                let eb = &inner.table[b];
                ea.failures
                    .cmp(&eb.failures)
                    .then_with(|| eb.last_seen.total_cmp(&ea.last_seen))
            }) {
                let ew = &inner.table[&worst];
                if ew.failures == 0 && now - ew.last_seen < 900.0 {
                    return;
                }
                inner.table.remove(&worst);
            }
        }
        inner.table.insert(
            id,
            TableEntry {
                addr,
                last_seen: now,
                failures: 0,
            },
        );
    }

    fn closest_nodes(&self, target: &NodeId, n: usize) -> Vec<(NodeId, SocketAddrV4)> {
        let inner = self.inner.lock();
        let mut list: Vec<(NodeId, SocketAddrV4)> = inner
            .table
            .iter()
            .map(|(nid, e)| (*nid, e.addr))
            .collect();
        list.sort_by_key(|(nid, _)| xor_distance(nid, target));
        list.truncate(n);
        list
    }

    fn compact_closest(&self, target: &NodeId) -> Vec<u8> {
        let mut out = Vec::new();
        for (nid, addr) in self.closest_nodes(target, K) {
            out.extend_from_slice(&nid);
            out.extend_from_slice(&compact_v4(addr));
        }
        out
    }

    pub fn received(&self, data: &[u8], from: SocketAddr) {
        let SocketAddr::V4(addr) = from else {
            return;
        };
        let Ok(msg) = decode(data) else {
            return;
        };
        let Some(dict) = msg.as_dict() else {
            return;
        };
        let Some(kind) = dict.get(b"y".as_slice()).and_then(BValue::as_bytes) else {
            return;
        };
        if kind == b"r" || kind == b"e" {
            let tid = dict.get(b"t".as_slice()).and_then(BValue::as_bytes);
            if let Some(tid_bytes) = tid {
                if tid_bytes.len() == 2 {
                    let key = [tid_bytes[0], tid_bytes[1]];
                    if let Some(tx) = self.inner.lock().pending.remove(&key) {
                        let _ = tx.send(msg.clone());
                    }
                }
            }
            if kind == b"r" {
                if let Some(r_dict) = dict.get(b"r".as_slice()).and_then(BValue::as_dict) {
                    if let Some(id_bytes) = r_dict.get(b"id".as_slice()).and_then(BValue::as_bytes) {
                        self.saw(id_bytes, addr);
                    }
                }
                if let Some(ip_bytes) = dict.get(b"ip".as_slice()).and_then(BValue::as_bytes) {
                    if let Some(voted) = uncompact_v4(ip_bytes) {
                        let mut inner = self.inner.lock();
                        if inner.votes.len() >= 16 {
                            inner.votes.pop_front();
                        }
                        inner.votes.push_back(voted);
                    }
                }
            }
        } else if kind == b"q" && !self.read_only {
            self.answer(dict, addr);
        }
    }

    fn send_reply(
        &self,
        tid: &[u8],
        addr: SocketAddrV4,
        body: Option<BTreeMap<Vec<u8>, BValue>>,
        error: Option<(i64, &str)>,
    ) {
        let mut root = BTreeMap::new();
        root.insert(b"t".to_vec(), BValue::bytes(tid.to_vec()));
        root.insert(b"ip".to_vec(), BValue::bytes(compact_v4(addr).to_vec()));
        if let Some((code, msg)) = error {
            root.insert(b"y".to_vec(), BValue::str_bytes("e"));
            root.insert(
                b"e".to_vec(),
                BValue::List(vec![BValue::Int(code), BValue::str_bytes(msg)]),
            );
        } else {
            root.insert(b"y".to_vec(), BValue::str_bytes("r"));
            let mut r = body.unwrap_or_default();
            r.insert(b"id".to_vec(), BValue::bytes(self.node_id().to_vec()));
            root.insert(b"r".to_vec(), BValue::Dict(r));
        }
        (self.send)(encode(&BValue::Dict(root)), SocketAddr::V4(addr));
    }

    fn token(&self, ip: Ipv4Addr, secret: &[u8; 16]) -> [u8; 8] {
        let mut input = Vec::with_capacity(32);
        input.extend_from_slice(secret);
        input.extend_from_slice(ip.to_string().as_bytes());
        let h = sha1_20(&input);
        let mut out = [0u8; 8];
        out.copy_from_slice(&h[..8]);
        out
    }

    fn valid_token(&self, token: &[u8], ip: Ipv4Addr) -> bool {
        let secrets = self.inner.lock().secrets;
        secrets.iter().any(|s| self.token(ip, s).as_slice() == token)
    }

    fn answer(&self, query: &BTreeMap<Vec<u8>, BValue>, addr: SocketAddrV4) {
        let tid = query
            .get(b"t".as_slice())
            .and_then(BValue::as_bytes)
            .unwrap_or(b"");
        let Some(method) = query.get(b"q".as_slice()).and_then(BValue::as_bytes) else {
            self.send_reply(tid, addr, None, Some((203, "protocol error")));
            return;
        };
        let Some(args) = query.get(b"a".as_slice()).and_then(BValue::as_dict) else {
            self.send_reply(tid, addr, None, Some((203, "protocol error")));
            return;
        };
        let ro = query
            .get(b"ro".as_slice())
            .and_then(BValue::as_int)
            .unwrap_or(0);
        if ro == 0 {
            if let Some(id_bytes) = args.get(b"id".as_slice()).and_then(BValue::as_bytes) {
                self.saw(id_bytes, addr);
            }
        }
        let secret0 = self.inner.lock().secrets[0];
        let tok = self.token(*addr.ip(), &secret0).to_vec();

        match method {
            b"ping" => self.send_reply(tid, addr, Some(BTreeMap::new()), None),
            b"find_node" => {
                let Some(target) = args
                    .get(b"target".as_slice())
                    .and_then(BValue::as_bytes)
                    .and_then(slice_to_20)
                else {
                    self.send_reply(tid, addr, None, Some((203, "protocol error")));
                    return;
                };
                let mut body = BTreeMap::new();
                body.insert(b"nodes".to_vec(), BValue::bytes(self.compact_closest(&target)));
                self.send_reply(tid, addr, Some(body), None);
            }
            b"get_peers" => {
                let Some(info_hash) = args
                    .get(b"info_hash".as_slice())
                    .and_then(BValue::as_bytes)
                    .and_then(slice_to_20)
                else {
                    self.send_reply(tid, addr, None, Some((203, "protocol error")));
                    return;
                };
                let mut body = BTreeMap::new();
                body.insert(b"token".to_vec(), BValue::bytes(tok));
                body.insert(
                    b"nodes".to_vec(),
                    BValue::bytes(self.compact_closest(&info_hash)),
                );
                let peers: Vec<BValue> = self
                    .inner
                    .lock()
                    .peers
                    .get(&info_hash)
                    .map(|m| m.keys().take(50).map(|p| BValue::bytes(p.to_vec())).collect())
                    .unwrap_or_default();
                if !peers.is_empty() {
                    body.insert(b"values".to_vec(), BValue::List(peers));
                }
                self.send_reply(tid, addr, Some(body), None);
            }
            b"announce_peer" => {
                let Some(given_tok) = args.get(b"token".as_slice()).and_then(BValue::as_bytes) else {
                    self.send_reply(tid, addr, None, Some((203, "bad token")));
                    return;
                };
                if !self.valid_token(given_tok, *addr.ip()) {
                    self.send_reply(tid, addr, None, Some((203, "bad token")));
                    return;
                }
                let Some(info_hash) = args
                    .get(b"info_hash".as_slice())
                    .and_then(BValue::as_bytes)
                    .and_then(slice_to_20)
                else {
                    self.send_reply(tid, addr, None, Some((203, "protocol error")));
                    return;
                };
                let implied = args
                    .get(b"implied_port".as_slice())
                    .and_then(BValue::as_int)
                    .unwrap_or(0)
                    != 0;
                let port = if implied {
                    addr.port()
                } else {
                    let Some(p) = args.get(b"port".as_slice()).and_then(BValue::as_int) else {
                        self.send_reply(tid, addr, None, Some((203, "protocol error")));
                        return;
                    };
                    if !(1..=65535).contains(&p) {
                        self.send_reply(tid, addr, None, Some((203, "protocol error")));
                        return;
                    }
                    p as u16
                };
                {
                    let mut inner = self.inner.lock();
                    let now = now_secs_f64();
                    let entry = inner.peers.entry(info_hash).or_default();
                    entry.insert(compact_v4(SocketAddrV4::new(*addr.ip(), port)), now);
                    if entry.len() > 100 {
                        if let Some(oldest) = entry
                            .iter()
                            .min_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(k, _)| *k)
                        {
                            entry.remove(&oldest);
                        }
                    }
                    if inner.peers.len() > MAX_HASHES {
                        if let Some(oldest_hash) = inner
                            .peers
                            .iter()
                            .min_by(|a, b| {
                                let ma = a.1.values().copied().fold(0.0f64, f64::max);
                                let mb = b.1.values().copied().fold(0.0f64, f64::max);
                                ma.total_cmp(&mb)
                            })
                            .map(|(h, _)| *h)
                        {
                            inner.peers.remove(&oldest_hash);
                        }
                    }
                }
                self.send_reply(tid, addr, Some(BTreeMap::new()), None);
            }
            b"get" => {
                let Some(target) = args
                    .get(b"target".as_slice())
                    .and_then(BValue::as_bytes)
                    .and_then(slice_to_20)
                else {
                    self.send_reply(tid, addr, None, Some((203, "protocol error")));
                    return;
                };
                let mut body = BTreeMap::new();
                body.insert(b"token".to_vec(), BValue::bytes(tok));
                body.insert(b"nodes".to_vec(), BValue::bytes(self.compact_closest(&target)));
                let req_seq = args.get(b"seq".as_slice()).and_then(BValue::as_int);
                let found = self.inner.lock().items.get(&target).cloned();
                if let Some(item) = found {
                    let newer = req_seq.is_none_or(|s| item.seq.unwrap_or(0) > s);
                    if newer {
                        body.insert(b"v".to_vec(), item.value);
                        if let Some(k) = item.key {
                            body.insert(b"k".to_vec(), BValue::bytes(k));
                        }
                        if let Some(sig) = item.sig {
                            body.insert(b"sig".to_vec(), BValue::bytes(sig));
                        }
                        if let Some(seq) = item.seq {
                            body.insert(b"seq".to_vec(), BValue::Int(seq));
                        }
                    } else if let Some(seq) = item.seq {
                        body.insert(b"seq".to_vec(), BValue::Int(seq));
                    }
                }
                self.send_reply(tid, addr, Some(body), None);
            }
            b"put" => self.handle_put(tid, args, addr),
            _ => self.send_reply(tid, addr, None, Some((204, "method unknown"))),
        }
    }

    fn handle_put(&self, tid: &[u8], args: &BTreeMap<Vec<u8>, BValue>, addr: SocketAddrV4) {
        let Some(given_tok) = args.get(b"token".as_slice()).and_then(BValue::as_bytes) else {
            self.send_reply(tid, addr, None, Some((203, "bad token")));
            return;
        };
        if !self.valid_token(given_tok, *addr.ip()) {
            self.send_reply(tid, addr, None, Some((203, "bad token")));
            return;
        }
        let Some(value) = args.get(b"v".as_slice()) else {
            self.send_reply(tid, addr, None, Some((203, "protocol error")));
            return;
        };
        let encoded_v = encode(value);
        if encoded_v.len() > 1000 {
            self.send_reply(tid, addr, None, Some((205, "message (v field) too big")));
            return;
        }
        let now = now_secs_f64();
        let Some(key) = args.get(b"k".as_slice()).and_then(BValue::as_bytes) else {
            let target = sha1_20(&encoded_v);
            {
                let mut inner = self.inner.lock();
                inner.items.insert(
                    target,
                    StoredItem {
                        value: value.clone(),
                        key: None,
                        sig: None,
                        seq: None,
                        at: now,
                    },
                );
                trim_items(&mut inner.items);
            }
            self.send_reply(tid, addr, Some(BTreeMap::new()), None);
            return;
        };
        let salt = args
            .get(b"salt".as_slice())
            .and_then(BValue::as_bytes)
            .unwrap_or(b"");
        if salt.len() > 64 {
            self.send_reply(tid, addr, None, Some((207, "salt (salt field) too big")));
            return;
        }
        let Some(seq) = args.get(b"seq".as_slice()).and_then(BValue::as_int) else {
            self.send_reply(tid, addr, None, Some((203, "protocol error")));
            return;
        };
        let Some(sig) = args.get(b"sig".as_slice()).and_then(BValue::as_bytes) else {
            self.send_reply(tid, addr, None, Some((203, "protocol error")));
            return;
        };
        let Some(v_bytes) = value.as_bytes() else {
            self.send_reply(tid, addr, None, Some((206, "invalid signature")));
            return;
        };
        if !ed25519_verify(key, &signed_payload(salt, seq, v_bytes), sig) {
            self.send_reply(tid, addr, None, Some((206, "invalid signature")));
            return;
        }
        let mut target_in = Vec::with_capacity(key.len() + salt.len());
        target_in.extend_from_slice(key);
        target_in.extend_from_slice(salt);
        let target = sha1_20(&target_in);
        let err_reply = {
            let mut inner = self.inner.lock();
            if let Some(old) = inner.items.get(&target) {
                if let Some(cas) = args.get(b"cas".as_slice()).and_then(BValue::as_int) {
                    if old.seq != Some(cas) {
                        Some((301, "CAS mismatch"))
                    } else if old.seq.unwrap_or(0) > seq {
                        Some((302, "sequence number less than current"))
                    } else {
                        None
                    }
                } else if old.seq.unwrap_or(0) > seq {
                    Some((302, "sequence number less than current"))
                } else {
                    None
                }
            } else {
                None
            }
            .or_else(|| {
                inner.items.insert(
                    target,
                    StoredItem {
                        value: value.clone(),
                        key: Some(key.to_vec()),
                        sig: Some(sig.to_vec()),
                        seq: Some(seq),
                        at: now,
                    },
                );
                trim_items(&mut inner.items);
                None
            })
        };
        if let Some(err) = err_reply {
            self.send_reply(tid, addr, None, Some(err));
        } else {
            self.send_reply(tid, addr, Some(BTreeMap::new()), None);
        }
    }

    pub async fn query(
        &self,
        addr: SocketAddrV4,
        method: &[u8],
        mut args: BTreeMap<Vec<u8>, BValue>,
    ) -> Option<BTreeMap<Vec<u8>, BValue>> {
        let (tid, rx) = {
            let mut inner = self.inner.lock();
            let mut tid = random_bytes::<2>().ok()?;
            while inner.pending.contains_key(&tid) {
                tid = random_bytes::<2>().ok()?;
            }
            let (tx, rx) = oneshot::channel();
            inner.pending.insert(tid, tx);
            (tid, rx)
        };
        args.insert(b"id".to_vec(), BValue::bytes(self.node_id().to_vec()));
        let mut root = BTreeMap::new();
        root.insert(b"t".to_vec(), BValue::bytes(tid.to_vec()));
        root.insert(b"y".to_vec(), BValue::str_bytes("q"));
        root.insert(b"q".to_vec(), BValue::bytes(method.to_vec()));
        root.insert(b"a".to_vec(), BValue::Dict(args));
        if self.read_only {
            root.insert(b"ro".to_vec(), BValue::Int(1));
        }
        (self.send)(encode(&BValue::Dict(root)), SocketAddr::V4(addr));

        let res = tokio::time::timeout(QUERY_TIMEOUT, rx).await;
        self.inner.lock().pending.remove(&tid);
        match res {
            Ok(Ok(reply)) => {
                let dict = reply.as_dict()?;
                if dict.get(b"y".as_slice()).and_then(BValue::as_bytes) == Some(b"r") {
                    dict.get(b"r".as_slice()).and_then(BValue::as_dict).cloned()
                } else {
                    None
                }
            }
            _ => {
                let mut inner = self.inner.lock();
                for entry in inner.table.values_mut() {
                    if entry.addr == addr {
                        entry.failures = entry.failures.saturating_add(1);
                    }
                }
                None
            }
        }
    }

    pub async fn lookup(
        self: &Arc<Self>,
        target: NodeId,
        method: &[u8],
        args: BTreeMap<Vec<u8>, BValue>,
        start: &[SocketAddrV4],
    ) -> Vec<(NodeId, SocketAddrV4, BTreeMap<Vec<u8>, BValue>)> {
        let mut known: HashMap<SocketAddrV4, NodeId> = self
            .closest_nodes(&target, 2 * K)
            .into_iter()
            .map(|(nid, a)| (a, nid))
            .collect();
        for &a in start {
            if !known.contains_key(&a) {
                if let Ok(rand_id) = random_bytes::<20>() {
                    known.insert(a, rand_id);
                }
            }
        }
        let mut asked: HashSet<SocketAddrV4> = HashSet::new();
        let mut failed: HashSet<SocketAddrV4> = HashSet::new();
        let mut answers: HashMap<SocketAddrV4, BTreeMap<Vec<u8>, BValue>> = HashMap::new();
        let mut join_set: tokio::task::JoinSet<(SocketAddrV4, Option<BTreeMap<Vec<u8>, BValue>>)> =
            tokio::task::JoinSet::new();

        loop {
            let mut ranked: Vec<SocketAddrV4> = known
                .keys()
                .copied()
                .filter(|a| !failed.contains(a))
                .collect();
            ranked.sort_by_key(|a| xor_distance(&known[a], &target));
            ranked.truncate(K);
            if !ranked.is_empty() && ranked.iter().all(|a| answers.contains_key(a)) {
                break;
            }
            let slots = ALPHA.saturating_sub(join_set.len());
            let batch: Vec<SocketAddrV4> = ranked
                .into_iter()
                .filter(|a| !asked.contains(a))
                .take(slots)
                .collect();
            for addr in batch {
                asked.insert(addr);
                let node = Arc::clone(self);
                let m = method.to_vec();
                let a = args.clone();
                join_set.spawn(async move { (addr, node.query(addr, &m, a).await) });
            }
            let Some(done) = join_set.join_next().await else {
                break;
            };
            let Ok((addr, maybe_reply)) = done else {
                continue;
            };
            let Some(reply) = maybe_reply else {
                failed.insert(addr);
                continue;
            };
            let Some(nid) = reply
                .get(b"id".as_slice())
                .and_then(BValue::as_bytes)
                .and_then(slice_to_20)
            else {
                failed.insert(addr);
                continue;
            };
            known.insert(addr, nid);
            if let Some(nodes_bytes) = reply.get(b"nodes".as_slice()).and_then(BValue::as_bytes) {
                let my_id = self.node_id();
                for (found_id, found_addr) in parse_nodes(nodes_bytes) {
                    if found_id != my_id && !known.contains_key(&found_addr) && self.usable(found_addr) {
                        known.insert(found_addr, found_id);
                    }
                }
            }
            answers.insert(addr, reply);
        }
        join_set.abort_all();

        let mut out: Vec<(NodeId, SocketAddrV4, BTreeMap<Vec<u8>, BValue>)> = answers
            .into_iter()
            .filter_map(|(a, r)| {
                let nid = r
                    .get(b"id".as_slice())
                    .and_then(BValue::as_bytes)
                    .and_then(slice_to_20)?;
                Some((nid, a, r))
            })
            .collect();
        out.sort_by_key(|(nid, _, _)| xor_distance(nid, &target));
        out
    }

    pub async fn join(self: &Arc<Self>) -> bool {
        let my_id = self.node_id();
        let mut args = BTreeMap::new();
        args.insert(b"target".to_vec(), BValue::bytes(my_id.to_vec()));
        if !self.inner.lock().table.is_empty()
            && !self.lookup(my_id, b"find_node", args.clone(), &[]).await.is_empty()
        {
            return true;
        }
        if self.read_only || self.bootstrap.is_empty() {
            return false;
        }
        let mut entry = Vec::new();
        for (host, port) in &self.bootstrap {
            if let Ok(addrs) = tokio::net::lookup_host((host.as_str(), *port)).await {
                for addr in addrs.filter_map(|a| match a {
                    SocketAddr::V4(v4) => Some(v4),
                    SocketAddr::V6(_) => None,
                }).take(2) {
                    entry.push(addr);
                }
            }
        }
        !self.lookup(my_id, b"find_node", args, &entry).await.is_empty()
    }

    pub async fn get(self: &Arc<Self>, pub_key: &[u8; 32], salt: &[u8]) -> Option<(i64, Vec<u8>)> {
        let mut target_in = Vec::with_capacity(32 + salt.len());
        target_in.extend_from_slice(pub_key);
        target_in.extend_from_slice(salt);
        let target = sha1_20(&target_in);
        let mut args = BTreeMap::new();
        args.insert(b"target".to_vec(), BValue::bytes(target.to_vec()));
        let mut best: Option<(i64, Vec<u8>)> = None;
        for (_, _, reply) in self.lookup(target, b"get", args, &[]).await {
            if reply.get(b"k".as_slice()).and_then(BValue::as_bytes) != Some(pub_key.as_slice()) {
                continue;
            }
            let Some(val) = reply.get(b"v".as_slice()).and_then(BValue::as_bytes) else {
                continue;
            };
            let Some(seq) = reply.get(b"seq".as_slice()).and_then(BValue::as_int) else {
                continue;
            };
            let Some(sig) = reply.get(b"sig".as_slice()).and_then(BValue::as_bytes) else {
                continue;
            };
            if !ed25519_verify(pub_key, &signed_payload(salt, seq, val), sig) {
                continue;
            }
            if best.as_ref().is_none_or(|(bseq, _)| seq > *bseq) {
                best = Some((seq, val.to_vec()));
            }
        }
        best
    }

    pub async fn put(
        self: &Arc<Self>,
        key: &Ed25519KeyPair,
        salt: &[u8],
        value: &[u8],
    ) -> Result<usize> {
        let pub_key = ed25519_public(key);
        let mut target_in = Vec::with_capacity(32 + salt.len());
        target_in.extend_from_slice(&pub_key);
        target_in.extend_from_slice(salt);
        let target = sha1_20(&target_in);
        let seq = now_ms();
        let sig = key.sign(&signed_payload(salt, seq, value));
        let mut get_args = BTreeMap::new();
        get_args.insert(b"target".to_vec(), BValue::bytes(target.to_vec()));
        let closest: Vec<(SocketAddrV4, Vec<u8>)> = self
            .lookup(target, b"get", get_args, &[])
            .await
            .into_iter()
            .filter_map(|(_, a, r)| {
                let tok = r.get(b"token".as_slice()).and_then(BValue::as_bytes)?;
                Some((a, tok.to_vec()))
            })
            .take(K)
            .collect();

        let mut base_args = BTreeMap::new();
        base_args.insert(b"k".to_vec(), BValue::bytes(pub_key.to_vec()));
        base_args.insert(b"seq".to_vec(), BValue::Int(seq));
        base_args.insert(b"sig".to_vec(), BValue::bytes(sig.as_ref().to_vec()));
        base_args.insert(b"v".to_vec(), BValue::bytes(value.to_vec()));
        if !salt.is_empty() {
            base_args.insert(b"salt".to_vec(), BValue::bytes(salt.to_vec()));
        }

        let mut set = tokio::task::JoinSet::new();
        for (addr, tok) in closest {
            let node = Arc::clone(self);
            let mut put_args = base_args.clone();
            put_args.insert(b"token".to_vec(), BValue::bytes(tok));
            set.spawn(async move { node.query(addr, b"put", put_args).await.is_some() });
        }
        let mut stored = 0usize;
        while let Some(res) = set.join_next().await {
            if matches!(res, Ok(true)) {
                stored += 1;
            }
        }
        Ok(stored)
    }

    pub async fn maintain(self: Arc<Self>) {
        loop {
            tokio::time::sleep(Duration::from_secs(300)).await;
            let now = now_secs_f64();
            let need_join = {
                let mut inner = self.inner.lock();
                if let Ok(fresh_secret) = random_bytes::<16>() {
                    inner.secrets = [fresh_secret, inner.secrets[0]];
                }
                inner.items.retain(|_, item| now - item.at < ITEM_SECONDS);
                inner.peers.retain(|_, peers| {
                    peers.retain(|_, at| now - *at < PEER_SECONDS);
                    !peers.is_empty()
                });
                inner.table.retain(|_, entry| entry.failures < 3);
                inner.table.len() < 4 * K
            };
            if let Some(ext) = self.external() {
                let current_id = self.node_id();
                if !is_secure(&current_id, *ext.ip()) {
                    if let Ok(rand_id) = random_bytes::<20>() {
                        self.inner.lock().id = secure_id(*ext.ip(), &rand_id);
                    }
                }
            }
            if need_join {
                let _ = self.join().await;
            } else if let Ok(random_target) = random_bytes::<20>() {
                let mut args = BTreeMap::new();
                args.insert(b"target".to_vec(), BValue::bytes(random_target.to_vec()));
                let _ = self.lookup(random_target, b"find_node", args, &[]).await;
            }
            self.save();
        }
    }

    pub fn inject_bootstrap_peer(&self, id: NodeId, addr: SocketAddrV4) {
        self.saw(&id, addr);
    }

    pub fn lookup_item_count(&self) -> usize {
        self.inner.lock().items.len()
    }

    pub fn ensure_external_vote(&self, addr: SocketAddrV4) {
        let mut inner = self.inner.lock();
        if inner.votes.len() >= 16 {
            inner.votes.pop_front();
        }
        inner.votes.push_back(addr);
    }
}

fn trim_items(items: &mut HashMap<[u8; 20], StoredItem>) {
    if items.len() > MAX_ITEMS {
        if let Some(oldest) = items
            .iter()
            .min_by(|a, b| a.1.at.total_cmp(&b.1.at))
            .map(|(k, _)| *k)
        {
            items.remove(&oldest);
        }
    }
}

fn slice_to_20(s: &[u8]) -> Option<[u8; 20]> {
    if s.len() != 20 {
        return None;
    }
    let mut out = [0u8; 20];
    out.copy_from_slice(s);
    Some(out)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_to_20(hex: &str) -> Option<[u8; 20]> {
    if hex.len() != 40 {
        return None;
    }
    let mut out = [0u8; 20];
    for i in 0..20 {
        out[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

pub fn make_ip_addr(ip: IpAddr, port: u16) -> Result<SocketAddrV4> {
    match ip {
        IpAddr::V4(v4) => Ok(SocketAddrV4::new(v4, port)),
        IpAddr::V6(_) => Err(anyhow!("dht supports ipv4 endpoints only")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{dht_key, hex_encode, X25519Key};

    #[test]
    fn golden_vector_dht_secure_id_and_signed() {
        let mut rand = [0u8; 20];
        rand[19] = 1;
        let sid = secure_id(Ipv4Addr::new(124, 31, 75, 21), &rand);
        assert_eq!(
            hex_encode(&sid),
            "5fbfb80000000000000000000000000000000001"
        );
        assert!(is_secure(&sid, Ipv4Addr::new(124, 31, 75, 21)));

        let signed = signed_payload(b"pc", 5, b"v");
        assert_eq!(
            hex_encode(&signed),
            "343a73616c74323a7063333a736571693565313a76313a76"
        );
    }

    #[tokio::test]
    async fn local_dht_mutable_put_and_get_roundtrip() {
        let a_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40001);
        let b_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40002);
        let router: Arc<Mutex<HashMap<SocketAddr, Arc<DhtNode>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let make_send = |src: SocketAddr, router: Arc<Mutex<HashMap<SocketAddr, Arc<DhtNode>>>>| {
            Arc::new(move |pkt: Vec<u8>, dst: SocketAddr| {
                let target = router.lock().get(&dst).cloned();
                if let Some(target) = target {
                    target.received(&pkt, src);
                }
            }) as DhtSendFn
        };

        let node_a = Arc::new(
            DhtNode::new(
                make_send(SocketAddr::V4(a_addr), Arc::clone(&router)),
                DhtOptions {
                    cache: None,
                    read_only: false,
                    local: true,
                    bootstrap: Vec::new(),
                },
            )
            .unwrap(),
        );
        let node_b = Arc::new(
            DhtNode::new(
                make_send(SocketAddr::V4(b_addr), Arc::clone(&router)),
                DhtOptions {
                    cache: None,
                    read_only: false,
                    local: true,
                    bootstrap: Vec::new(),
                },
            )
            .unwrap(),
        );
        router.lock().insert(SocketAddr::V4(a_addr), Arc::clone(&node_a));
        router.lock().insert(SocketAddr::V4(b_addr), Arc::clone(&node_b));
        node_a.inject_bootstrap_peer(node_b.node_id(), b_addr);
        node_b.inject_bootstrap_peer(node_a.node_id(), a_addr);

        let key = dht_key(&X25519Key::from_secret([9u8; 32]).public_bytes(), 20378).unwrap();
        let stored = node_a.put(&key, b"pc", b"sealed-here").await.unwrap();
        assert_eq!(stored, 1);

        // Read-only phone node (BEP 43 ro=1) fetches the signed BEP-44 item stored on node_b.
        let c_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40003);
        let phone_ro = Arc::new(
            DhtNode::new(
                make_send(SocketAddr::V4(c_addr), Arc::clone(&router)),
                DhtOptions {
                    cache: None,
                    read_only: true,
                    local: true,
                    bootstrap: Vec::new(),
                },
            )
            .unwrap(),
        );
        router
            .lock()
            .insert(SocketAddr::V4(c_addr), Arc::clone(&phone_ro));
        phone_ro.inject_bootstrap_peer(node_b.node_id(), b_addr);

        let fetched = phone_ro.get(&ed25519_public(&key), b"pc").await.unwrap();
        assert_eq!(fetched.1, b"sealed-here");
    }
}
