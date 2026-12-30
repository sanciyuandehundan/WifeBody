//! Layer 2b (`outputs/addons/ws_server`): Clean-room AddonSDKWife v1 WebSocket server.
//!
//! Strictly acyclic Layer 2b:
//! - Talks to Layer 2a/3 ONLY via `InboundSenseSink` (ZERO `Weak<ConversationCoordinator>`,
//!   ZERO `Weak<PerceptionWatcher>`, ZERO `runtime::*`, ZERO `vision::*`, ZERO `conversation::*`).
//! - Implements `DownlinkAudioTransport` and `AddonToolDelegate` for zero-cross-output relay.
//! - Full wire-compatible v1 handshake (`AddonAuth::authenticate_http_request` + mutable `hello`),
//!   multi-chunk binary uploads (`upload.start` -> N binary chunks -> `upload.end`), and complete
//!   RPC routing (`subscribe`, `listen`, `tools.register`, `tools.result`, `tts.cancel`,
//!   `mobile.life_state`, `mobile.relay`, `mobile.sleep`, `mobile.camera`, `mobile.photo`,
//!   `mobile.voice`, `mobile.voiceprint`, `mobile.biometrics`, `mobile.health`, `mobile.motion`,
//!   `mobile.device`, `user.message`, `mobile.text`, `health`, `state.update`, `character.info`,
//!   `history.get`).
//! - NEVER returns fake `{"accepted": true}` on unavailable/dropped RPCs: returns explicit `503`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use futures_util::{SinkExt, StreamExt};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::Message;
use wife_mind::preference_policy::PreferencePolicy;

use crate::models::traits::Delivery;
use crate::outputs::addons::actions::{
    ActionDispatchRequest, ActionResult, ActionStatus, AddonActions,
};
use crate::outputs::addons::auth::{AddonAuth, SpatialOrigin};
use crate::outputs::addons::frame::{
    analyze_pcm16_cue, encode_addon_event, encode_addon_response, encode_binary_frame,
    is_valid_addon_id, split_binary_frame, truncate_chars, AddonInboundTx, ExpressionSnapshot,
    SpatialAudioMeta, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH, DEFAULT_ADDON_HOST, MAX_UPLOAD_BYTES,
    MOBILE_ADDON_ID, PEER_OUTBOX_CAP, PROTOCOL_MAX_ABILITIES, PROTOCOL_MAX_IDENTIFIER_CHARS,
    PROTOCOL_MAX_METADATA_CHARS, PROTOCOL_MAX_TEXT_CHARS,
};
use crate::outputs::addons::lease::{LeaseOutcome, ListenLease};
use crate::outputs::addons::mobile_relay::MobileBridge;
use crate::outputs::addons::process_mgr::AddonProcessManager;
use crate::outputs::addons::InboundSenseSink;
use crate::outputs::{
    AddonToolDelegate, AddonToolOutcome, BusCapabilityHealth, DownlinkAudioPacket,
    DownlinkAudioTransport, OutputEvent, OutputId, OutputSink,
};

pub type AddonInboundRx = mpsc::UnboundedReceiver<(String, Value)>;

const UPLOAD_TIMEOUT_SECS: u64 = 60;
const HELLO_TIMEOUT_SECS: u64 = 5;

/// Events and routing flags subscribed to by a connected addon peer.
#[derive(Debug, Clone)]
pub struct PeerSubscription {
    pub events: HashSet<String>,
    pub wants_all: bool,
    pub audio: bool,
    pub has_target: bool,
    pub desktop_audio: bool,
    pub audio_owner: bool,
    pub hide_desktop_captions: bool,
    pub hide_desktop_transcripts: bool,
    pub mobile_call: String,
    pub context: Map<String, Value>,
}

impl Default for PeerSubscription {
    fn default() -> Self {
        Self {
            events: HashSet::new(),
            wants_all: false,
            audio: false,
            has_target: true,
            desktop_audio: false,
            audio_owner: false,
            hide_desktop_captions: false,
            hide_desktop_transcripts: false,
            mobile_call: String::new(),
            context: Map::new(),
        }
    }
}

impl PeerSubscription {
    pub fn matches(&self, event: &str) -> bool {
        self.wants_all
            || self.events.contains("*")
            || self.events.contains(event)
            || (event == "sensory.gates" && self.events.contains("sensory_gates"))
    }
}

/// Summary of connected presentation/companion surfaces.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PresentationState {
    pub online_addons: Vec<String>,
    pub mobile_connected: bool,
    pub mobile_call_active: bool,
    pub away: bool,
}

/// Typed expression-publish request keeping `publish_expression` <= 5 params.
pub struct ExpressionPublishRequest<'a> {
    pub event: &'a str,
    pub turn_id: Option<i64>,
    pub text: Option<&'a str>,
    pub emotion: &'a str,
    pub speaking: bool,
    pub route_channel: &'a str,
    pub route_session: &'a str,
}

/// Typed downlink audio request keeping `forward_downlink_audio_with_meta` <= 5 params.
pub struct DownlinkMetaPacket<'a> {
    pub sample_rate: u32,
    pub channels: u16,
    pub pcm: &'a [u8],
    pub turn_id: Option<i64>,
    pub channel: &'a str,
    pub session: &'a str,
    pub meta: Option<SpatialAudioMeta>,
    pub expression: Option<ExpressionSnapshot>,
}

struct BedStream {
    id: u64,
    session: String,
    relay: bool,
}

struct PeerEntry {
    peer_id: u64,
    addon_id: RwLock<String>,
    session: RwLock<String>,
    sleep_session: RwLock<Option<String>>,
    bed: Mutex<Option<BedStream>>,
    authenticated: AtomicBool,
    tx: mpsc::Sender<Message>,
    subs: RwLock<PeerSubscription>,
    app_state: RwLock<Option<Value>>,
    abilities: RwLock<Vec<String>>,
    capabilities: RwLock<Vec<String>>,
    pending_uploads: Mutex<HashMap<u64, PendingUpload>>,
}

impl PeerEntry {
    fn addon_id(&self) -> String {
        self.addon_id.read().clone()
    }

    fn session(&self) -> String {
        self.session.read().clone()
    }

    fn set_addon_id(&self, id: String) {
        *self.addon_id.write() = id;
    }

    fn set_session(&self, session: String) {
        *self.session.write() = session;
    }
}

struct PendingUpload {
    method: String,
    body: Value,
    req_id: String,
    bytes: Vec<u8>,
    started_at: Instant,
}

#[derive(Clone, Copy, Debug)]
struct RemoteRelayResult {
    turn_id: i64,
    stream_id: Option<u64>,
    played: bool,
    samples: u64,
    is_final: bool,
}

#[derive(Clone, Copy, Debug)]
struct RelaySettlement {
    delivery: Delivery,
    total_samples: u64,
    all_finalized: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RelayStreamState {
    peer_id: u64,
    delivery: Delivery,
    samples: u64,
    finalized: bool,
}

#[derive(Default)]
struct RelayTurnState {
    streams: HashMap<u64, RelayStreamState>,
    host_finished: bool,
    delivery: Option<Delivery>,
    samples_played: u64,
}

impl RelayTurnState {
    fn all_streams_finalized(&self) -> bool {
        !self.streams.is_empty() && self.streams.values().all(|s| s.finalized)
    }

    fn recompute_delivery(&mut self) -> RelaySettlement {
        if self.delivery == Some(Delivery::Played) {
            return RelaySettlement {
                delivery: Delivery::Played,
                total_samples: self.samples_played.max(1),
                all_finalized: true,
            };
        }
        if !self.streams.is_empty() {
            let all_final = self.all_streams_finalized();
            let all_played = self
                .streams
                .values()
                .all(|s| s.finalized && s.delivery == Delivery::Played);
            let any_played = self
                .streams
                .values()
                .any(|s| s.delivery == Delivery::Played || s.samples > 0);
            if self.host_finished && all_played {
                self.delivery = Some(Delivery::Played);
                return RelaySettlement {
                    delivery: Delivery::Played,
                    total_samples: self.samples_played.max(1),
                    all_finalized: true,
                };
            }
            if self.host_finished && all_final {
                let any_failed = self
                    .streams
                    .values()
                    .any(|s| matches!(s.delivery, Delivery::Failed | Delivery::Skipped));
                if any_failed {
                    self.delivery = Some(Delivery::Failed);
                    let reported_samples = if any_played {
                        self.samples_played.max(1)
                    } else {
                        self.samples_played
                    };
                    return RelaySettlement {
                        delivery: Delivery::Failed,
                        total_samples: reported_samples,
                        all_finalized: true,
                    };
                }
            }
            return RelaySettlement {
                delivery: Delivery::Forwarded,
                total_samples: self.samples_played,
                all_finalized: false,
            };
        }
        let delivery = self.delivery.unwrap_or(Delivery::Forwarded);
        RelaySettlement {
            delivery,
            total_samples: self.samples_played,
            all_finalized: self.host_finished && delivery != Delivery::Forwarded,
        }
    }
}

#[derive(Default)]
struct RelayPlayback {
    turns: Mutex<HashMap<i64, RelayTurnState>>,
}

impl RelayPlayback {
    fn mark_forwarded(&self, turn_id: i64, stream_id: u64, peer_id: u64) {
        let mut turns = self.turns.lock();
        let entry = turns.entry(turn_id).or_default();
        entry.streams.insert(
            stream_id,
            RelayStreamState {
                peer_id,
                delivery: Delivery::Forwarded,
                samples: 0,
                finalized: false,
            },
        );
        if entry.delivery.is_none() {
            entry.delivery = Some(Delivery::Forwarded);
        }
    }

    fn mark_host_finished(&self, turn_id: i64) -> Option<RelaySettlement> {
        let mut turns = self.turns.lock();
        let entry = turns.get_mut(&turn_id)?;
        entry.host_finished = true;
        let settlement = entry.recompute_delivery();
        Some(settlement)
    }

    fn record_result(&self, input: RemoteRelayResult) -> RelaySettlement {
        let mut turns = self.turns.lock();
        let entry = turns.entry(input.turn_id).or_default();
        entry.samples_played = entry.samples_played.max(input.samples);
        let next = if input.played {
            Delivery::Played
        } else if input.is_final {
            Delivery::Failed
        } else {
            Delivery::Forwarded
        };
        if let Some(sid) = input.stream_id {
            if let Some(st) = entry.streams.get_mut(&sid) {
                st.samples = st.samples.max(input.samples);
                if st.delivery != Delivery::Played {
                    st.delivery = next;
                }
                if input.is_final || input.played {
                    st.finalized = true;
                }
                if input.played && st.samples == 0 {
                    st.samples = 1;
                    entry.samples_played = entry.samples_played.max(1);
                }
            }
        } else if entry.delivery != Some(Delivery::Played) && (input.played || input.is_final) {
            if entry.streams.is_empty() && entry.host_finished {
                entry.delivery = Some(next);
            } else if !input.played && input.is_final {
                entry.delivery = Some(Delivery::Failed);
            }
        }
        let settlement = entry.recompute_delivery();
        if settlement.all_finalized && settlement.delivery != Delivery::Forwarded && turns.len() > 64 {
            turns.retain(|_, v| v.delivery == Some(Delivery::Forwarded));
        }
        settlement
    }

    fn disconnect_peer(&self, peer_id: u64) -> Vec<(i64, u64)> {
        let mut failed_turns = Vec::new();
        let mut turns = self.turns.lock();
        for (&turn_id, entry) in turns.iter_mut() {
            let mut touched = false;
            for st in entry.streams.values_mut() {
                if st.peer_id == peer_id && !st.finalized {
                    st.finalized = true;
                    if st.delivery != Delivery::Played {
                        st.delivery = Delivery::Failed;
                    }
                    touched = true;
                }
            }
            if touched && entry.delivery != Some(Delivery::Played) {
                let s = entry.recompute_delivery();
                if s.all_finalized && matches!(s.delivery, Delivery::Failed | Delivery::Skipped) {
                    failed_turns.push((turn_id, s.total_samples));
                }
            }
        }
        failed_turns
    }

    fn finish(&self, turn_id: i64, _cancel: &AtomicBool) -> Delivery {
        let turns = self.turns.lock();
        turns
            .get(&turn_id)
            .and_then(|t| t.delivery)
            .unwrap_or(Delivery::Forwarded)
    }

    fn cancel(&self, turn_id: i64) {
        self.turns.lock().remove(&turn_id);
    }
}

pub fn sensory_gates(p: &PreferencePolicy) -> Value {
    json!({
        "camera": p.camera_enabled,
        "ambient_audio": p.ambient_audio_enabled,
        "heart_rate": p.heart_rate_enabled,
        "health_sleep": p.health_sleep_enabled,
        "motion_activity": p.motion_activity_enabled,
        "device_state": p.device_state_enabled,
        "location": p.location_enabled,
    })
}

fn is_valid_geo_coords(lat: f64, lon: f64) -> bool {
    lat.is_finite()
        && lon.is_finite()
        && (-90.0..=90.0).contains(&lat)
        && (-180.0..=180.0).contains(&lon)
}

/// Clean-room AddonSDKWife v1 WebSocket server with zero `Weak<ConversationCoordinator>` coupling.
pub struct AddonApiServer {
    pub port: u16,
    auth: Arc<AddonAuth>,
    policy: Arc<RwLock<PreferencePolicy>>,
    actions: Arc<AddonActions>,
    listen: Arc<ListenLease>,
    mobile: Arc<MobileBridge>,
    processes: Arc<AddonProcessManager>,
    inbound_sink: RwLock<Option<Arc<dyn InboundSenseSink>>>,
    devices_path: RwLock<Option<PathBuf>>,
    peers: RwLock<HashMap<u64, Arc<PeerEntry>>>,
    next_peer_id: AtomicU64,
    next_stream_id: AtomicU64,
    _inbound_tx: AddonInboundTx,
    stream_turns: Mutex<HashMap<u64, (i64, u64)>>,
    tts_pending: Mutex<HashMap<(u64, String), oneshot::Sender<()>>>,
    relay_playback: RelayPlayback,
    last_sensory_gates: Mutex<Value>,
    last_ui_lang: Mutex<String>,
    away_state: RwLock<bool>,
    shutdown_flag: Arc<AtomicBool>,
    stop_tx: Mutex<Option<oneshot::Sender<()>>>,
    accept_task: Mutex<Option<JoinHandle<()>>>,
    listener_closed: Arc<(std::sync::Mutex<bool>, Condvar)>,
}

impl AddonApiServer {
    #[cfg(test)]
    pub fn new(port: u16, token: impl Into<String>, inbound_tx: AddonInboundTx) -> Self {
        let policy = Arc::new(RwLock::new(PreferencePolicy::default()));
        Self::with_policy(port, token, policy, inbound_tx)
    }

    pub fn with_policy(
        port: u16,
        token: impl Into<String>,
        policy: Arc<RwLock<PreferencePolicy>>,
        inbound_tx: AddonInboundTx,
    ) -> Self {
        let auth = Arc::new(AddonAuth::with_loopback_token(token));
        Self::with_components(port, auth, policy, inbound_tx)
    }

    pub fn with_components(
        port: u16,
        auth: Arc<AddonAuth>,
        policy: Arc<RwLock<PreferencePolicy>>,
        inbound_tx: AddonInboundTx,
    ) -> Self {
        let actions = Arc::new(AddonActions::new(Arc::clone(&policy)));
        let initial_gates = sensory_gates(&policy.read());
        let initial_ui_lang = wife_i18n::global().his().lang().code().to_string();
        Self {
            port,
            auth,
            policy,
            actions,
            listen: Arc::new(ListenLease::new()),
            mobile: Arc::new(MobileBridge::new()),
            processes: Arc::new(AddonProcessManager::default()),
            inbound_sink: RwLock::new(None),
            devices_path: RwLock::new(None),
            peers: RwLock::new(HashMap::new()),
            next_peer_id: AtomicU64::new(1),
            next_stream_id: AtomicU64::new(1),
            _inbound_tx: inbound_tx,
            stream_turns: Mutex::new(HashMap::new()),
            tts_pending: Mutex::new(HashMap::new()),
            relay_playback: RelayPlayback::default(),
            last_sensory_gates: Mutex::new(initial_gates),
            last_ui_lang: Mutex::new(initial_ui_lang),
            away_state: RwLock::new(false),
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            stop_tx: Mutex::new(None),
            accept_task: Mutex::new(None),
            listener_closed: Arc::new((std::sync::Mutex::new(true), Condvar::new())),
        }
    }

    /// Attach the narrow Layer-2b `InboundSenseSink` + paired-devices path during linear bootstrap.
    pub fn with_inbound_sink(
        self,
        sink: Arc<dyn InboundSenseSink>,
        devices_path: Option<PathBuf>,
    ) -> Self {
        *self.inbound_sink.write() = Some(sink);
        if let Some(ref p) = devices_path {
            if p.is_file() {
                let _ = self.auth.load_paired_devices_file(p);
            }
        }
        *self.devices_path.write() = devices_path;
        self
    }

    pub fn auth(&self) -> &Arc<AddonAuth> {
        &self.auth
    }

    pub fn actions(&self) -> &Arc<AddonActions> {
        &self.actions
    }

    pub fn listen(&self) -> &Arc<ListenLease> {
        &self.listen
    }

    pub fn mobile(&self) -> &Arc<MobileBridge> {
        &self.mobile
    }

    pub fn processes(&self) -> &Arc<AddonProcessManager> {
        &self.processes
    }

    pub fn policy(&self) -> PreferencePolicy {
        self.policy.read().clone()
    }

    pub fn set_policy(&self, policy: PreferencePolicy) {
        let new_gates = sensory_gates(&policy);
        *self.policy.write() = policy;
        let mut last = self.last_sensory_gates.lock();
        if *last != new_gates {
            *last = new_gates.clone();
            drop(last);
            self.publish("sensory.gates", new_gates);
        }
    }

    pub fn set_ui_lang(&self, lang: wife_i18n::Lang) {
        let code = lang.code().to_string();
        let mut last = self.last_ui_lang.lock();
        if *last != code {
            *last = code.clone();
            drop(last);
            self.publish("ui_lang.changed", json!({ "ui_lang": code }));
        }
    }

    pub fn set_away(&self, away: bool) {
        *self.away_state.write() = away;
        self.publish("host.away", json!({ "away": away }));
        self.publish("presence", json!({ "away": away }));
    }

    pub fn next_stream_id(&self) -> u64 {
        self.next_stream_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn turn_id_for_stream(&self, stream_id: u64) -> Option<i64> {
        self.stream_turns.lock().get(&stream_id).map(|(tid, _)| *tid)
    }

    pub fn active_stream_count(&self) -> usize {
        self.stream_turns.lock().len()
    }

    /// Registers an active per-request TTS cancellation hook fired by `"tts.cancel"`.
    pub fn register_tts_cancel(&self, peer_id: u64, request_id: String, cancel: oneshot::Sender<()>) {
        self.tts_pending.lock().insert((peer_id, request_id), cancel);
    }

    fn phone_paired(&self) -> bool {
        if self.auth.has_paired_phone() {
            return true;
        }
        if let Some(ref path) = *self.devices_path.read() {
            if path.is_file() {
                if let Ok(n) = self.auth.load_paired_devices_file(path) {
                    return n > 0;
                }
            }
        }
        false
    }

    pub fn online_addons(&self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .peers
            .read()
            .values()
            .map(|p| p.addon_id())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    pub fn active_applications(&self) -> Vec<(String, Value)> {
        self.peers
            .read()
            .values()
            .filter_map(|p| {
                p.app_state
                    .read()
                    .clone()
                    .map(|st| (p.addon_id(), st))
            })
            .collect()
    }

    pub fn active_abilities(&self) -> Vec<String> {
        let mut out = Vec::new();
        for p in self.peers.read().values() {
            for ab in p.abilities.read().iter() {
                if !out.contains(ab) && out.len() < PROTOCOL_MAX_ABILITIES {
                    out.push(ab.clone());
                }
            }
        }
        out
    }

    pub fn presentation_state(&self) -> PresentationState {
        let online = self.online_addons();
        let mobile_connected = online.iter().any(|id| id == MOBILE_ADDON_ID);
        let mobile_call_active = self.mobile.active_relay().is_some();
        PresentationState {
            online_addons: online,
            mobile_connected,
            mobile_call_active,
            away: *self.away_state.read(),
        }
    }

    pub fn publish(&self, event: &str, body: Value) {
        let _ = self.publish_count(event, body);
    }

    pub fn publish_count(&self, event: &str, body: Value) -> usize {
        let frame = encode_addon_event(event, body);
        let msg = Message::Text(frame);
        let peers: Vec<Arc<PeerEntry>> = self.peers.read().values().cloned().collect();
        let mut sent = 0usize;
        for peer in peers {
            if peer.subs.read().matches(event) && peer.tx.try_send(msg.clone()).is_ok() {
                sent += 1;
            }
        }
        sent
    }

    pub fn publish_expression(&self, req: &ExpressionPublishRequest<'_>) -> usize {
        let snap = self
            .inbound_sink
            .read()
            .as_ref()
            .map(|s| s.expression_snapshot())
            .unwrap_or_default();
        let body = json!({
            "turn_id": req.turn_id,
            "text": req.text,
            "emotion": req.emotion,
            "speaking": req.speaking,
            "channel": req.route_channel,
            "session": req.route_session,
            "expression": snap,
        });
        self.publish_count(req.event, body)
    }

    pub fn forward_sleep_audio(&self, rate: u32, channels: u16, pcm: &[u8]) -> bool {
        if pcm.is_empty() {
            return false;
        }
        let relay = self.mobile.active_relay();
        let peers: Vec<Arc<PeerEntry>> = self
            .peers
            .read()
            .values()
            .filter(|p| p.addon_id() == MOBILE_ADDON_ID)
            .cloned()
            .collect();
        if peers.is_empty() {
            return false;
        }
        let mut delivered = false;
        for peer in peers {
            let session = peer
                .sleep_session
                .read()
                .clone()
                .unwrap_or_else(|| peer.session());
            let state = self.mobile.sleep_state(&session);
            let (share, volume) = state
                .as_ref()
                .map(|s| (s.share, s.volume))
                .unwrap_or((1.0, 0.75));
            let via_relay = relay
                .as_ref()
                .is_some_and(|r| r.peer_id == peer.peer_id && r.phone_session == session);
            let mut bed = peer.bed.lock();
            if bed
                .as_ref()
                .is_some_and(|s| s.session != session || s.relay != via_relay)
            {
                if let Some(old) = bed.take() {
                    let _ = peer.tx.try_send(Message::Text(encode_addon_event(
                        "binary.end",
                        json!({ "stream_id": old.id }),
                    )));
                }
            }
            if bed.is_none() {
                let id = self.next_stream_id();
                let kind = if via_relay { "relay-bed" } else { "sleep" };
                let start = encode_addon_event(
                    "binary.start",
                    json!({
                        "stream_id": id,
                        "kind": kind,
                        "session": session,
                        "sample_rate": rate,
                        "channels": channels,
                        "share": share,
                        "volume": volume,
                        "mime": "audio/pcm",
                        "codec": "pcm_s16le",
                    }),
                );
                if peer.tx.try_send(Message::Text(start)).is_err() {
                    continue;
                }
                *bed = Some(BedStream {
                    id,
                    session,
                    relay: via_relay,
                });
            }
            let sid = bed.as_ref().unwrap().id;
            let mut ok = true;
            for chunk in pcm.chunks(16384) {
                if peer
                    .tx
                    .try_send(Message::Binary(encode_binary_frame(sid, chunk)))
                    .is_err()
                {
                    ok = false;
                    break;
                }
            }
            if ok {
                delivered = true;
            }
        }
        delivered
    }

    fn finish_bed_for_peer(peer: &PeerEntry) {
        if let Some(old) = peer.bed.lock().take() {
            let _ = peer.tx.try_send(Message::Text(encode_addon_event(
                "binary.end",
                json!({ "stream_id": old.id }),
            )));
        }
    }

    pub fn finish_sleep_audio(&self) {
        let peers: Vec<Arc<PeerEntry>> = self.peers.read().values().cloned().collect();
        for peer in peers {
            Self::finish_bed_for_peer(&peer);
        }
    }

    pub fn forward_downlink_audio_for_turn(
        &self,
        packet: &DownlinkAudioPacket<'_>,
    ) -> (usize, bool) {
        let meta = self
            .inbound_sink
            .read()
            .as_ref()
            .map(|s| s.spatial_audio_meta(packet.channels));
        let expr = self
            .inbound_sink
            .read()
            .as_ref()
            .map(|s| s.expression_snapshot());
        self.forward_downlink_audio_with_meta(&DownlinkMetaPacket {
            sample_rate: packet.sample_rate,
            channels: packet.channels,
            pcm: packet.pcm,
            turn_id: packet.turn_id,
            channel: packet.channel,
            session: packet.session,
            meta,
            expression: expr,
        })
    }

    pub fn forward_downlink_audio_with_meta(&self, pkt: &DownlinkMetaPacket<'_>) -> (usize, bool) {
        if pkt.pcm.is_empty() {
            return (0, false);
        }
        let route_source = if pkt.channel.trim().is_empty() {
            "desktop"
        } else {
            pkt.channel.trim()
        };
        let relay = self.mobile.active_relay();
        let num_chunks = pkt.pcm.chunks(16384).len();
        let needed_slots = 2 + num_chunks;
        let targets: Vec<Arc<PeerEntry>> = self
            .peers
            .read()
            .values()
            .filter(|p| {
                let sub = p.subs.read();
                let wants = sub.audio
                    || sub.audio_owner
                    || (p.addon_id() == MOBILE_ADDON_ID
                        && (pkt.session.is_empty() || p.session() == pkt.session));
                wants && (pkt.session.is_empty() || p.session() == pkt.session)
            })
            .cloned()
            .collect();
        if targets.is_empty() {
            return (
                0,
                relay.is_some() || route_source == MOBILE_ADDON_ID || route_source == "mobile",
            );
        }
        let audio_cue = analyze_pcm16_cue(pkt.pcm, pkt.channels);
        let expression = pkt.expression.clone().unwrap_or_default();
        let spatial = pkt
            .meta
            .clone()
            .unwrap_or_else(|| SpatialAudioMeta::from_context(pkt.channels, None));
        let mut sent = 0usize;
        let mut last_stream_id: Option<u64> = None;
        let mut mute_local =
            relay.is_some() || route_source == MOBILE_ADDON_ID || route_source == "mobile";

        for peer in targets {
            {
                let sub = peer.subs.read();
                if sub.audio_owner && !sub.desktop_audio {
                    mute_local = true;
                }
            }
            if peer.tx.capacity() < needed_slots {
                continue;
            }
            let sid = self.next_stream_id();
            let out_session = if !pkt.session.is_empty() {
                pkt.session.to_string()
            } else {
                peer.session()
            };
            let mut start_body = json!({
                "stream_id": sid,
                "kind": "tts",
                "mime": "audio/pcm",
                "codec": "pcm_s16le",
                "sample_rate": pkt.sample_rate,
                "channels": pkt.channels,
                "volume": 1.0,
                "source": route_source,
                "session": out_session,
                "expression": expression,
                "audio_cue": audio_cue,
                "spatial": spatial,
            });
            if let Some(tid) = pkt.turn_id {
                start_body["turn_id"] = json!(tid);
            }
            let start_msg = encode_addon_event("binary.start", start_body);
            if peer.tx.try_send(Message::Text(start_msg)).is_ok() {
                let mut ok = true;
                for chunk in pkt.pcm.chunks(16384) {
                    if peer
                        .tx
                        .try_send(Message::Binary(encode_binary_frame(sid, chunk)))
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                }
                let mut end_body = json!({ "stream_id": sid });
                if let Some(tid) = pkt.turn_id {
                    end_body["turn_id"] = json!(tid);
                }
                let end_ok = peer
                    .tx
                    .try_send(Message::Text(encode_addon_event("binary.end", end_body)))
                    .is_ok();
                if ok && end_ok {
                    sent += 1;
                    last_stream_id = Some(sid);
                    if let Some(tid) = pkt.turn_id {
                        self.stream_turns.lock().insert(sid, (tid, peer.peer_id));
                        self.relay_playback.mark_forwarded(tid, sid, peer.peer_id);
                    }
                }
            }
        }
        if sent > 0 {
            let meta_body = json!({
                "stream_id": last_stream_id,
                "turn_id": pkt.turn_id,
                "source": route_source,
                "session": pkt.session,
                "expression": expression,
                "audio_cue": audio_cue,
                "spatial": spatial,
            });
            self.publish("audio.meta", meta_body.clone());
            self.publish("expression.update", meta_body);
        }
        (sent, mute_local)
    }

    pub fn drain_relay_turn(&self, turn_id: i64, cancel: &AtomicBool) -> Delivery {
        self.relay_playback.finish(turn_id, cancel)
    }

    pub fn finish_relay_turn(&self, turn_id: Option<i64>, completed: bool) {
        let mut cancelled_streams = Vec::new();
        let mut settled_on_close: Option<(i64, RelaySettlement)> = None;
        if let Some(tid) = turn_id {
            if !completed {
                self.relay_playback.cancel(tid);
                let mut map = self.stream_turns.lock();
                map.retain(|&sid, (t, _)| {
                    if *t == tid {
                        cancelled_streams.push(sid);
                        false
                    } else {
                        true
                    }
                });
            } else if let Some(settlement) = self.relay_playback.mark_host_finished(tid) {
                if settlement.all_finalized && settlement.delivery != Delivery::Forwarded {
                    self.stream_turns.lock().retain(|_, (t, _)| *t != tid);
                    settled_on_close = Some((tid, settlement));
                }
            }
        }
        if let Some((tid, settlement)) = settled_on_close {
            if let Some(sink) = self.inbound_sink.read().clone() {
                let _ = sink.on_audio_result(
                    MOBILE_ADDON_ID,
                    &json!({
                        "turn_id": tid,
                        "played": settlement.delivery == Delivery::Played,
                        "samples": settlement.total_samples,
                        "final": true,
                    }),
                );
            }
        }
        if !completed {
            let peers: Vec<Arc<PeerEntry>> = self.peers.read().values().cloned().collect();
            for sid in cancelled_streams {
                let frame = encode_addon_event(
                    "binary.cancel",
                    json!({ "stream_id": sid, "turn_id": turn_id }),
                );
                for peer in &peers {
                    let wants = {
                        let sub = peer.subs.read();
                        sub.audio || sub.audio_owner || peer.addon_id() == MOBILE_ADDON_ID
                    };
                    if wants {
                        let _ = peer.tx.try_send(Message::Text(frame.clone()));
                    }
                }
            }
        } else if let Some(tid) = turn_id {
            self.publish(
                "reply.audio_done",
                json!({ "turn_id": tid, "played": true }),
            );
        }
    }

    pub async fn dispatch_tool_call(
        &self,
        addon_id: &str,
        tool_name: &str,
        arguments: Value,
        what: &str,
    ) -> ActionResult {
        let peer = self
            .peers
            .read()
            .values()
            .find(|p| p.addon_id() == addon_id)
            .cloned();
        let Some(peer) = peer else {
            return ActionResult::build(what, ActionStatus::Failed, "addon peer offline", "");
        };
        self.actions
            .dispatch(
                &peer.tx,
                ActionDispatchRequest {
                    peer_id: peer.peer_id,
                    tool_name,
                    arguments,
                    what,
                    timeout_override: None,
                },
            )
            .await
    }

    /// Bind and start the WebSocket listener on `127.0.0.1:<port>`, returning the bound `SocketAddr`
    /// and failing fast if the TCP bind fails.
    pub async fn start(self: &Arc<Self>) -> Result<SocketAddr> {
        let addr = format!("{DEFAULT_ADDON_HOST}:{}", self.port);
        let listener = TcpListener::bind(&addr).await?;
        let bound_addr = listener.local_addr()?;
        self.shutdown_flag.store(false, Ordering::Release);
        {
            let mut closed = self
                .listener_closed
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *closed = false;
        }
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        *self.stop_tx.lock() = Some(stop_tx);
        let me = Arc::clone(self);
        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    accept = listener.accept() => {
                        match accept {
                            Ok((stream, _addr)) => {
                                let srv = Arc::clone(&me);
                                tokio::spawn(async move {
                                    let _ = srv.handle_connection(stream).await;
                                });
                            }
                            Err(e) => {
                                tracing::warn!("addon ws accept error: {e}");
                                tokio::time::sleep(Duration::from_millis(50)).await;
                            }
                        }
                    }
                }
            }
            let mut closed = me
                .listener_closed
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *closed = true;
            me.listener_closed.1.notify_all();
        });
        *self.accept_task.lock() = Some(task);
        Ok(bound_addr)
    }

    pub fn stop(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        if let Some(tx) = self.stop_tx.lock().take() {
            let _ = tx.send(());
        }
        if let Some(task) = self.accept_task.lock().take() {
            task.abort();
        }
        self.processes.stop_all();
        self.peers.write().clear();
    }

    fn ready_frame_payload(&self) -> Value {
        let char_info = self
            .inbound_sink
            .read()
            .as_ref()
            .and_then(|s| s.character_info_snapshot());
        let ui_lang = char_info
            .as_ref()
            .and_then(|c| c.get("ui_lang"))
            .cloned()
            .unwrap_or_else(|| json!(wife_i18n::global().his().lang().code()));
        json!({
            "type": "ready",
            "version": ADDON_PROTOCOL_VERSION,
            "protocol_version": ADDON_PROTOCOL_VERSION,
            "character": char_info.as_ref().and_then(|c| c.get("character").or_else(|| c.get("id"))).cloned().unwrap_or(Value::Null),
            "name": char_info.as_ref().and_then(|c| c.get("name")).cloned().unwrap_or(Value::Null),
            "her_lang": char_info.as_ref().and_then(|c| c.get("her_lang")).cloned().unwrap_or(Value::Null),
            "ui_lang": ui_lang,
            "sensory_gates": sensory_gates(&self.policy.read()),
        })
    }

    fn apply_hello_fields(&self, peer: &Arc<PeerEntry>, src: &Value) {
        if let Some(sess) = src.get("session").and_then(Value::as_str) {
            let clean = truncate_chars(sess, PROTOCOL_MAX_IDENTIFIER_CHARS);
            if !clean.is_empty() {
                peer.set_session(clean);
            }
        }
        if let Some(arr) = src.get("abilities").and_then(Value::as_array) {
            let list: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .take(PROTOCOL_MAX_ABILITIES)
                .map(|s| truncate_chars(s, PROTOCOL_MAX_IDENTIFIER_CHARS))
                .collect();
            *peer.abilities.write() = list;
        }
        if let Some(arr) = src.get("capabilities").and_then(Value::as_array) {
            let list: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .take(PROTOCOL_MAX_ABILITIES)
                .map(|s| truncate_chars(s, PROTOCOL_MAX_IDENTIFIER_CHARS))
                .collect();
            *peer.capabilities.write() = list;
        }
        if let Some(topics) = src
            .get("topics")
            .or_else(|| src.get("subs"))
            .and_then(Value::as_array)
        {
            let mut sub = peer.subs.write();
            sub.events.clear();
            sub.wants_all = false;
            for item in topics.iter().filter_map(Value::as_str) {
                if item == "*" {
                    sub.wants_all = true;
                } else {
                    sub.events.insert(item.to_string());
                }
            }
        }
    }

    async fn handle_connection(self: Arc<Self>, stream: TcpStream) -> Result<()> {
        let _ = stream.set_nodelay(true);
        let auth = Arc::clone(&self.auth);
        let pre_authed: Arc<RwLock<Option<String>>> = Arc::new(RwLock::new(None));
        let pre_authed_cb = Arc::clone(&pre_authed);

        let ws = tokio_tungstenite::accept_hdr_async(stream, move |req: &Request, resp: Response| {
            if req.headers().contains_key("origin") {
                let err = tokio_tungstenite::tungstenite::http::Response::builder()
                    .status(tokio_tungstenite::tungstenite::http::StatusCode::FORBIDDEN)
                    .body(Some("forbidden".into()))
                    .unwrap();
                return Err(err);
            }
            let path = req.uri().path();
            if path != ADDON_WS_PATH && path != "/" {
                let err = tokio_tungstenite::tungstenite::http::Response::builder()
                    .status(tokio_tungstenite::tungstenite::http::StatusCode::NOT_FOUND)
                    .body(Some("not found".into()))
                    .unwrap();
                return Err(err);
            }
            let auth_hdr = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok());
            let query = req.uri().query();
            match auth.authenticate_http_request(auth_hdr, query) {
                Ok(Some(addon_id)) => {
                    *pre_authed_cb.write() = Some(addon_id);
                    Ok(resp)
                }
                Ok(None) => Ok(resp),
                Err(()) => {
                    let err = tokio_tungstenite::tungstenite::http::Response::builder()
                        .status(tokio_tungstenite::tungstenite::http::StatusCode::UNAUTHORIZED)
                        .body(Some("unauthorized".into()))
                        .unwrap();
                    Err(err)
                }
            }
        })
        .await
        .map_err(|e| anyhow!("ws handshake failed: {e}"))?;

        let (mut ws_tx, mut ws_rx) = ws.split();
        let pre_id = pre_authed.read().clone();
        let mut first_pending: Option<String> = None;
        let mut initial_hello_payload: Option<Value> = None;

        let initial_addon_id = if let Some(id) = pre_id {
            let ready = self.ready_frame_payload();
            ws_tx.send(Message::Text(ready.to_string())).await?;
            id
        } else {
            let first =
                tokio::time::timeout(Duration::from_secs(HELLO_TIMEOUT_SECS), ws_rx.next()).await;
            let Ok(Some(Ok(Message::Text(txt)))) = first else {
                let _ = ws_tx
                    .send(Message::Close(Some(CloseFrame {
                        code: CloseCode::Policy,
                        reason: Cow::Borrowed("invalid hello"),
                    })))
                    .await;
                return Ok(());
            };
            let parsed: Value = match serde_json::from_str(&txt) {
                Ok(v) => v,
                Err(_) => {
                    let _ = ws_tx
                        .send(Message::Close(Some(CloseFrame {
                            code: CloseCode::Policy,
                            reason: Cow::Borrowed("invalid hello"),
                        })))
                        .await;
                    return Ok(());
                }
            };
            if parsed.get("type").and_then(Value::as_str) == Some("hello") {
                let body = parsed.get("body").filter(|v| v.is_object()).unwrap_or(&parsed);
                let ver = parsed
                    .get("version")
                    .or_else(|| body.get("version"))
                    .and_then(Value::as_u64)
                    .unwrap_or(ADDON_PROTOCOL_VERSION as u64);
                let aid = parsed
                    .get("addon_id")
                    .or_else(|| body.get("addon_id"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let tok = parsed
                    .get("token")
                    .or_else(|| body.get("token"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if ver != ADDON_PROTOCOL_VERSION as u64 || !is_valid_addon_id(aid) {
                    let _ = ws_tx
                        .send(Message::Close(Some(CloseFrame {
                            code: CloseCode::Policy,
                            reason: Cow::Borrowed("invalid hello"),
                        })))
                        .await;
                    return Ok(());
                }
                if !self.auth.authenticate(aid, tok) {
                    let _ = ws_tx
                        .send(Message::Close(Some(CloseFrame {
                            code: CloseCode::Policy,
                            reason: Cow::Borrowed("add-on is not authorized"),
                        })))
                        .await;
                    return Ok(());
                }
                let ready = self.ready_frame_payload();
                ws_tx.send(Message::Text(ready.to_string())).await?;
                if let Some(req_id) = parsed.get("id").and_then(Value::as_str) {
                    if !req_id.is_empty() {
                        ws_tx
                            .send(Message::Text(encode_addon_response(req_id, true, ready)))
                            .await?;
                    }
                }
                initial_hello_payload = Some(body.clone());
                aid.to_string()
            } else if !self.auth.is_auth_required() {
                first_pending = Some(txt);
                let ready = self.ready_frame_payload();
                ws_tx.send(Message::Text(ready.to_string())).await?;
                "local-client".to_string()
            } else {
                let _ = ws_tx
                    .send(Message::Close(Some(CloseFrame {
                        code: CloseCode::Policy,
                        reason: Cow::Borrowed("add-on is not authorized"),
                    })))
                    .await;
                return Ok(());
            }
        };

        if initial_addon_id != MOBILE_ADDON_ID
            && self.policy().disabled_addons.contains(&initial_addon_id)
        {
            let _ = ws_tx.send(Message::Close(None)).await;
            return Ok(());
        }

        let (tx, mut rx) = mpsc::channel::<Message>(PEER_OUTBOX_CAP);
        let peer_id = self.next_peer_id.fetch_add(1, Ordering::Relaxed);
        let mut default_events: HashSet<String> = [
            "reply.delta".to_string(),
            "reply.final".to_string(),
            "message".to_string(),
        ]
        .into_iter()
        .collect();
        if initial_addon_id == MOBILE_ADDON_ID {
            default_events.insert("sleep.state".to_string());
            default_events.insert("ui_lang.changed".to_string());
        }
        let peer = Arc::new(PeerEntry {
            peer_id,
            addon_id: RwLock::new(initial_addon_id),
            session: RwLock::new(format!("sess-{peer_id}")),
            sleep_session: RwLock::new(None),
            bed: Mutex::new(None),
            authenticated: AtomicBool::new(true),
            tx,
            subs: RwLock::new(PeerSubscription {
                events: default_events,
                wants_all: true,
                ..PeerSubscription::default()
            }),
            app_state: RwLock::new(None),
            abilities: RwLock::new(Vec::new()),
            capabilities: RwLock::new(Vec::new()),
            pending_uploads: Mutex::new(HashMap::new()),
        });
        if let Some(ref hello_body) = initial_hello_payload {
            self.apply_hello_fields(&peer, hello_body);
        }
        self.peers.write().insert(peer_id, Arc::clone(&peer));

        let writer = tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if ws_tx.send(msg).await.is_err() {
                    break;
                }
            }
        });

        if let Some(txt) = first_pending {
            self.handle_text_frame(&peer, &txt);
        }

        while let Some(Ok(msg)) = ws_rx.next().await {
            let aid = peer.addon_id();
            if aid != MOBILE_ADDON_ID && self.policy.read().disabled_addons.contains(&aid) {
                break;
            }
            match msg {
                Message::Text(raw) => {
                    self.handle_text_frame(&peer, &raw);
                }
                Message::Binary(bin) => {
                    self.handle_binary_frame(&peer, &bin);
                }
                Message::Ping(p) => {
                    let _ = peer.tx.try_send(Message::Pong(p));
                }
                Message::Close(_) => break,
                _ => {}
            }
        }

        let disconnected_addon_id = {
            let addon_id = peer.addon_id();
            let mut peers = self.peers.write();
            peers.remove(&peer_id);
            let still_online = addon_id.is_empty()
                || addon_id == MOBILE_ADDON_ID
                || peers.values().any(|p| p.addon_id() == addon_id);
            (!still_online).then_some(addon_id)
        };
        let disconnected_turns = self.relay_playback.disconnect_peer(peer_id);
        self.stream_turns.lock().retain(|_, (_, pid)| *pid != peer_id);
        if let Some(sink) = self.inbound_sink.read().clone() {
            for (tid, samples) in disconnected_turns {
                let _ = sink.on_audio_result(
                    MOBILE_ADDON_ID,
                    &json!({
                        "turn_id": tid,
                        "played": false,
                        "samples": samples,
                        "final": true,
                        "disconnected": true,
                    }),
                );
            }
            sink.on_mobile_peer_disconnected(peer_id);
            if let Some(ref addon_id) = disconnected_addon_id {
                sink.on_addon_disconnected(addon_id);
            }
        }
        self.actions.disconnected(peer_id);
        self.listen.release(peer_id);
        self.mobile.release_relay_for_peer(peer_id);
        self.tts_pending
            .lock()
            .retain(|(pid, _), _| *pid != peer_id);
        writer.abort();
        Ok(())
    }

    fn purge_stale_uploads(peer: &Arc<PeerEntry>) {
        let timeout = Duration::from_secs(UPLOAD_TIMEOUT_SECS);
        let mut uploads = peer.pending_uploads.lock();
        let expired: Vec<String> = uploads
            .values()
            .filter(|up| up.started_at.elapsed() > timeout)
            .map(|up| up.req_id.clone())
            .collect();
        uploads.retain(|_, up| up.started_at.elapsed() <= timeout);
        drop(uploads);
        for req_id in expired {
            if !req_id.is_empty() {
                let _ = peer.tx.try_send(Message::Text(encode_addon_response(
                    &req_id,
                    false,
                    json!({ "status": 408, "error": "upload timed out" }),
                )));
            }
        }
    }

    fn send_rpc_result(
        peer: &Arc<PeerEntry>,
        req_id: &str,
        res: std::result::Result<Value, (u16, String)>,
    ) {
        if req_id.is_empty() {
            return;
        }
        let (ok, payload) = match res {
            Ok(v) => (true, v),
            Err((code, err)) => (false, json!({ "status": code, "error": err, "message": err })),
        };
        let _ = peer
            .tx
            .try_send(Message::Text(encode_addon_response(req_id, ok, payload)));
    }

    fn is_blocking_rpc(method: &str) -> bool {
        matches!(
            method,
            "input"
                | "user.message"
                | "mobile.text"
                | "mobile.photo"
                | "mobile.camera"
                | "mobile.voice"
                | "stt"
                | "see"
                | "voiceprint"
                | "mobile.voiceprint"
        )
    }

    fn dispatch_tts_async(self: &Arc<Self>, peer: &Arc<PeerEntry>, req_id: &str, body: Value) {
        let text = body
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() || text.chars().count() > PROTOCOL_MAX_TEXT_CHARS {
            Self::send_rpc_result(peer, req_id, Err((400, "empty or oversized text".into())));
            return;
        }
        if !self.policy.read().voice_reply_enabled {
            Self::send_rpc_result(peer, req_id, Err((503, "voice reply disabled".into())));
            return;
        }
        let Some(sink) = self.inbound_sink.read().clone() else {
            Self::send_rpc_result(peer, req_id, Err((503, "capability_unavailable: tts".into())));
            return;
        };
        let req_id_owned = req_id.to_string();
        let cancel_key_id = body
            .get("request_id")
            .and_then(Value::as_str)
            .unwrap_or(req_id)
            .to_string();
        let key = (peer.peer_id, cancel_key_id);
        let (cancel_tx, cancel_rx) = oneshot::channel();
        self.tts_pending.lock().insert(key.clone(), cancel_tx);

        let srv = Arc::clone(self);
        let peer_c = Arc::clone(peer);
        let aid = peer.addon_id();
        let sid = self.next_stream_id();
        tokio::spawn(async move {
            let work = tokio::task::spawn_blocking(move || sink.on_tts(&aid, &body));
            let outcome = tokio::select! {
                _ = cancel_rx => Err((499u16, "tts cancelled".to_string())),
                _ = peer_c.tx.closed() => Err((499u16, "peer disconnected".to_string())),
                res = work => match res {
                    Ok(inner) => inner,
                    Err(e) => Err((500, format!("tts worker failed: {e}"))),
                },
            };
            srv.tts_pending.lock().remove(&key);
            match outcome {
                Ok(wav) => {
                    let start = encode_addon_event(
                        "binary.start",
                        json!({
                            "request_id": req_id_owned,
                            "stream_id": sid,
                            "kind": "tts",
                            "mime": "audio/wav",
                            "bytes": wav.len(),
                        }),
                    );
                    if peer_c.tx.send(Message::Text(start)).await.is_err() {
                        return;
                    }
                    for chunk in wav.chunks(16384) {
                        if peer_c
                            .tx
                            .send(Message::Binary(encode_binary_frame(sid, chunk)))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    let end = encode_addon_event("binary.end", json!({ "stream_id": sid }));
                    let _ = peer_c.tx.send(Message::Text(end)).await;
                }
                Err((499, msg)) => {
                    if !peer_c.tx.is_closed() {
                        let cancel_ev = encode_addon_event(
                            "binary.cancel",
                            json!({
                                "stream_id": sid,
                                "request_id": req_id_owned,
                                "reason": msg,
                            }),
                        );
                        let _ = peer_c.tx.send(Message::Text(cancel_ev)).await;
                        if !req_id_owned.is_empty() {
                            let _ = peer_c
                                .tx
                                .send(Message::Text(encode_addon_response(
                                    &req_id_owned,
                                    false,
                                    json!({ "status": 499, "error": msg, "message": msg }),
                                )))
                                .await;
                        }
                    }
                }
                Err((code, msg)) => {
                    if !req_id_owned.is_empty() {
                        let _ = peer_c
                            .tx
                            .send(Message::Text(encode_addon_response(
                                &req_id_owned,
                                false,
                                json!({ "status": code, "error": msg, "message": msg }),
                            )))
                            .await;
                    }
                }
            }
        });
    }

    fn dispatch_rpc_frame(
        self: &Arc<Self>,
        peer: &Arc<PeerEntry>,
        req_id: &str,
        method: &str,
        body: Value,
        upload: Option<Vec<u8>>,
    ) {
        if method == "tts" {
            self.dispatch_tts_async(peer, req_id, body);
            return;
        }
        if Self::is_blocking_rpc(method) {
            let srv = Arc::clone(self);
            let peer_c = Arc::clone(peer);
            let req_id_owned = req_id.to_string();
            let method_owned = method.to_string();
            tokio::spawn(async move {
                let peer_for_work = Arc::clone(&peer_c);
                let res = tokio::task::spawn_blocking(move || {
                    srv.handle_rpc(&peer_for_work, &method_owned, &body, upload)
                })
                .await
                .unwrap_or_else(|e| Err((500, format!("rpc worker failed: {e}"))));
                if !req_id_owned.is_empty() {
                    let (ok, payload) = match res {
                        Ok(v) => (true, v),
                        Err((code, err)) => {
                            (false, json!({ "status": code, "error": err, "message": err }))
                        }
                    };
                    let _ = peer_c
                        .tx
                        .send(Message::Text(encode_addon_response(
                            &req_id_owned,
                            ok,
                            payload,
                        )))
                        .await;
                }
            });
            return;
        }
        let res = self.handle_rpc(peer, method, &body, upload);
        Self::send_rpc_result(peer, req_id, res);
    }

    fn handle_text_frame(self: &Arc<Self>, peer: &Arc<PeerEntry>, raw: &str) {
        let Ok(val) = serde_json::from_str::<Value>(raw) else {
            return;
        };
        let Some(obj) = val.as_object() else {
            return;
        };
        let frame_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        let req_id = obj
            .get("id")
            .and_then(|v| {
                v.as_str()
                    .map(String::from)
                    .or_else(|| (!v.is_null()).then(|| v.to_string()))
            })
            .unwrap_or_default();

        match frame_type {
            "upload.start" => {
                let method = obj
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let stream_id = obj.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
                let body = obj.get("body").cloned().unwrap_or_else(|| json!({}));
                if let Err(err) = self.begin_upload(peer, stream_id, &method, body, &req_id) {
                    Self::send_rpc_result(peer, &req_id, Err(err));
                }
            }
            "upload.end" => {
                let stream_id = obj.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
                self.finish_upload_async(peer, stream_id, &req_id);
            }
            "request" => {
                let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
                let body = obj.get("body").cloned().unwrap_or_else(|| json!({}));
                match method {
                    "upload.start" => {
                        let up_method = body
                            .get("method")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
                        let inner = body.get("body").cloned().unwrap_or_else(|| body.clone());
                        let res = self
                            .begin_upload(peer, stream_id, &up_method, inner, &req_id)
                            .map(|()| json!({ "started": true, "stream_id": stream_id }));
                        if res.is_err() {
                            Self::send_rpc_result(peer, &req_id, res);
                        }
                    }
                    "upload.end" => {
                        let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
                        self.finish_upload_async(peer, stream_id, &req_id);
                    }
                    _ => {
                        self.dispatch_rpc_frame(peer, &req_id, method, body, None);
                    }
                }
            }
            "hello" => {
                let body = obj
                    .get("body")
                    .filter(|v| v.is_object())
                    .unwrap_or(&val);
                let res = self.handle_rpc(peer, "hello", body, None);
                if req_id.is_empty() {
                    if let Ok(ready) = res {
                        let _ = peer.tx.try_send(Message::Text(ready.to_string()));
                    }
                } else {
                    Self::send_rpc_result(peer, &req_id, res);
                }
            }
            other if !other.is_empty() => {
                let body = obj.get("body").cloned().unwrap_or_else(|| json!({}));
                self.dispatch_rpc_frame(peer, &req_id, other, body, None);
            }
            _ => {}
        }
    }

    fn begin_upload(
        &self,
        peer: &Arc<PeerEntry>,
        stream_id: u64,
        method: &str,
        body: Value,
        req_id: &str,
    ) -> std::result::Result<(), (u16, String)> {
        Self::purge_stale_uploads(peer);
        if stream_id == 0 {
            return Err((400, "upload.start missing stream_id".into()));
        }
        if method.trim().is_empty() {
            return Err((400, "upload.start missing method".into()));
        }
        let mut uploads = peer.pending_uploads.lock();
        if uploads.len() >= 16 && !uploads.contains_key(&stream_id) {
            return Err((429, "too many concurrent pending uploads".into()));
        }
        uploads.insert(
            stream_id,
            PendingUpload {
                method: method.to_string(),
                body,
                req_id: req_id.to_string(),
                bytes: Vec::new(),
                started_at: Instant::now(),
            },
        );
        Ok(())
    }

    fn finish_upload_async(
        self: &Arc<Self>,
        peer: &Arc<PeerEntry>,
        stream_id: u64,
        fallback_req_id: &str,
    ) {
        let up = peer.pending_uploads.lock().remove(&stream_id);
        let Some(up) = up else {
            Self::send_rpc_result(
                peer,
                fallback_req_id,
                Err((404, format!("no pending upload for stream_id {stream_id}"))),
            );
            return;
        };
        let reply_id = if up.req_id.is_empty() {
            fallback_req_id.to_string()
        } else {
            up.req_id
        };
        if up.started_at.elapsed() > Duration::from_secs(UPLOAD_TIMEOUT_SECS) {
            Self::send_rpc_result(peer, &reply_id, Err((408, "upload timed out".into())));
            return;
        }
        self.dispatch_rpc_frame(peer, &reply_id, &up.method, up.body, Some(up.bytes));
    }

    fn handle_binary_frame(&self, peer: &Arc<PeerEntry>, bin: &[u8]) {
        let Some((stream_id, chunk)) = split_binary_frame(bin) else {
            return;
        };
        enum ChunkOutcome {
            Appended,
            TimedOut(String),
            TooLarge(String),
            NotAnUpload,
        }
        let outcome = {
            let mut uploads = peer.pending_uploads.lock();
            if let Some(up) = uploads.get_mut(&stream_id) {
                if up.started_at.elapsed() > Duration::from_secs(UPLOAD_TIMEOUT_SECS) {
                    let req_id = up.req_id.clone();
                    uploads.remove(&stream_id);
                    ChunkOutcome::TimedOut(req_id)
                } else if up.bytes.len().saturating_add(chunk.len()) > MAX_UPLOAD_BYTES {
                    let req_id = up.req_id.clone();
                    uploads.remove(&stream_id);
                    ChunkOutcome::TooLarge(req_id)
                } else {
                    up.bytes.extend_from_slice(chunk);
                    ChunkOutcome::Appended
                }
            } else {
                ChunkOutcome::NotAnUpload
            }
        };
        match outcome {
            ChunkOutcome::Appended => {}
            ChunkOutcome::TimedOut(req_id) => {
                Self::send_rpc_result(peer, &req_id, Err((408, "upload timed out".into())));
            }
            ChunkOutcome::TooLarge(req_id) => {
                Self::send_rpc_result(peer, &req_id, Err((413, "upload exceeds 32 MiB".into())));
            }
            ChunkOutcome::NotAnUpload => {
                // P0-1: Route binary PCM uplink in strict wire order through non-blocking
                // bounded channel into MicVoiceSense's per-stream VAD/endpointing worker
                // (NEVER spawn unserialized spawn_blocking per 20 ms chunk!).
                if let Some(sink) = self.inbound_sink.read().clone() {
                    sink.on_mobile_audio_uplink(crate::outputs::addons::MobileAudioUplinkChunk {
                        peer_id: peer.peer_id,
                        stream_id,
                        addon_id: peer.addon_id(),
                        session: peer.session(),
                        pcm: chunk.to_vec(),
                    });
                }
            }
        }
    }

    /// Strict RPC dispatcher for direct unit tests (zero fake `{"accepted": true}`).
    pub fn handle_rpc_for_test(
        &self,
        addon_id: &str,
        event: &str,
        body: &Value,
        upload: Option<Vec<u8>>,
    ) -> std::result::Result<Value, (u16, String)> {
        let (tx, _rx) = mpsc::channel(8);
        let peer = Arc::new(PeerEntry {
            peer_id: 0,
            addon_id: RwLock::new(addon_id.to_string()),
            session: RwLock::new("test".to_string()),
            sleep_session: RwLock::new(None),
            bed: Mutex::new(None),
            authenticated: AtomicBool::new(true),
            tx,
            subs: RwLock::new(PeerSubscription::default()),
            app_state: RwLock::new(None),
            abilities: RwLock::new(Vec::new()),
            capabilities: RwLock::new(Vec::new()),
            pending_uploads: Mutex::new(HashMap::new()),
        });
        self.handle_rpc(&peer, event, body, upload)
    }

    fn require_sink(
        &self,
        capability: &str,
    ) -> std::result::Result<Arc<dyn InboundSenseSink>, (u16, String)> {
        self.inbound_sink
            .read()
            .clone()
            .ok_or_else(|| (503, format!("capability_unavailable: {capability}")))
    }

    fn handle_subscribe(
        &self,
        peer: &Arc<PeerEntry>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let aid = peer.addon_id();
        let wants_presence = {
            let mut sub = peer.subs.write();
            if let Some(arr) = body.get("topics").and_then(Value::as_array) {
                sub.events.clear();
                sub.wants_all = false;
                for item in arr.iter().filter_map(Value::as_str) {
                    if item == "*" {
                        sub.wants_all = true;
                    } else {
                        sub.events.insert(item.to_string());
                    }
                }
            }
            if let Some(s) = body.get("session").and_then(Value::as_str) {
                let clean = truncate_chars(s, PROTOCOL_MAX_IDENTIFIER_CHARS);
                if !clean.is_empty() {
                    peer.set_session(clean);
                }
            }
            if let Some(v) = body.get("audio").and_then(Value::as_bool) {
                sub.audio = v;
            }
            if let Some(v) = body.get("has_target").and_then(Value::as_bool) {
                sub.has_target = v;
            }
            if let Some(v) = body.get("desktop_audio").and_then(Value::as_bool) {
                sub.desktop_audio = v;
            }
            if let Some(v) = body.get("audio_owner").and_then(Value::as_bool) {
                sub.audio_owner = v;
            }
            if let Some(v) = body.get("hide_desktop_captions").and_then(Value::as_bool) {
                sub.hide_desktop_captions = v;
            }
            if let Some(v) = body.get("hide_desktop_transcripts").and_then(Value::as_bool) {
                sub.hide_desktop_transcripts = v;
            }
            if aid == MOBILE_ADDON_ID {
                if let Some(s) = body.get("mobile_call").and_then(Value::as_str) {
                    sub.mobile_call = s.to_string();
                }
            }
            if let Some(ctx_val) = body.get("context") {
                if ctx_val.is_null() {
                    sub.context.clear();
                } else if let Some(ctx) = ctx_val.as_object() {
                    sub.context = ctx.clone();
                }
            }
            if let Some(arr) = body.get("abilities").and_then(Value::as_array) {
                *peer.abilities.write() = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|s| truncate_chars(s, PROTOCOL_MAX_METADATA_CHARS))
                    .filter(|s| !s.is_empty())
                    .take(PROTOCOL_MAX_ABILITIES)
                    .collect();
            }
            sub.wants_all || sub.events.contains("presence") || sub.events.contains("*")
        };
        if wants_presence {
            let away = *self.away_state.read();
            let _ = peer
                .tx
                .try_send(Message::Text(encode_addon_event("presence", json!({ "away": away }))));
        }
        Ok(json!({ "ok": true }))
    }

    fn handle_listen(
        &self,
        peer: &Arc<PeerEntry>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let aid = peer.addon_id();
        let connected = body.get("connected").and_then(Value::as_bool).unwrap_or(true);
        let listen = body.get("listen").and_then(Value::as_bool).unwrap_or(true);
        let has_target = body
            .get("has_target")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ttl_ms = body
            .get("ttl_ms")
            .and_then(Value::as_u64)
            .unwrap_or(2500)
            .clamp(50, 10_000);
        if connected && listen {
            let outcome = self.listen.acquire(
                peer.peer_id,
                &aid,
                Duration::from_millis(ttl_ms),
                has_target,
            );
            match outcome {
                LeaseOutcome::Acquired | LeaseOutcome::Renewed => {
                    Ok(json!({ "ok": true, "granted": true, "holder": aid }))
                }
                LeaseOutcome::Released => Ok(json!({ "ok": true, "granted": false })),
                LeaseOutcome::Denied {
                    holder_addon_id,
                    remaining_ms,
                } => Ok(json!({
                    "ok": true,
                    "granted": false,
                    "holder": holder_addon_id,
                    "remaining_ms": remaining_ms,
                })),
            }
        } else {
            self.listen.release(peer.peer_id);
            Ok(json!({ "ok": true, "granted": false }))
        }
    }

    fn handle_mobile_life_state(
        &self,
        peer: &Arc<PeerEntry>,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let aid = peer.addon_id();
        if aid != MOBILE_ADDON_ID {
            return Err((403, "mobile RPC requires wife-mobile peer".into()));
        }
        if !self.phone_paired() {
            return Err((403, "paired phone required".into()));
        }
        let p = self.policy.read().clone();
        let motion_on = p.motion_activity_enabled;
        let device_on = p.device_state_enabled;
        let location_on = p.location_enabled;
        if !motion_on && !device_on && !location_on {
            return Ok(json!({ "accepted": false, "ignored": true }));
        }
        let mut out = Map::new();
        let mut has_allowed = false;
        if motion_on {
            for section in ["motion", "head"] {
                if let Some(values) = body.get(section).and_then(Value::as_object) {
                    if !values.is_empty() {
                        out.insert(section.into(), Value::Object(values.clone()));
                        has_allowed = true;
                    }
                }
            }
        }
        if device_on {
            if let Some(device) = body.get("device").and_then(Value::as_object) {
                if !device.is_empty() {
                    out.insert("device".into(), Value::Object(device.clone()));
                    has_allowed = true;
                }
            }
            if let Some(minutes) = body
                .pointer("/ble_returned_room/away_minutes")
                .and_then(Value::as_u64)
                .and_then(|m| u32::try_from(m).ok())
                .filter(|m| *m > 0)
            {
                out.insert(
                    "ble_returned_room".into(),
                    json!({ "away_minutes": minutes }),
                );
                has_allowed = true;
            }
            if let Some(net) = body
                .get("network")
                .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
            {
                out.insert("network".into(), net.clone());
                has_allowed = true;
            }
        }
        if location_on {
            if let Some(loc) = body.get("location").and_then(Value::as_object) {
                if let (Some(lat), Some(lon)) = (
                    loc.get("lat").and_then(Value::as_f64),
                    loc.get("lon").and_then(Value::as_f64),
                ) {
                    if is_valid_geo_coords(lat, lon) {
                        out.insert("location".into(), Value::Object(loc.clone()));
                        has_allowed = true;
                    }
                }
            }
        }
        if !has_allowed {
            return Ok(json!({ "accepted": false, "ignored": true }));
        }
        let ts = body
            .get("ts")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v > 0.0);
        let session = truncate_chars(
            body.get("session")
                .and_then(Value::as_str)
                .unwrap_or(&peer.session()),
            PROTOCOL_MAX_IDENTIFIER_CHARS,
        );
        out.insert("space".into(), json!(SpatialOrigin::Mobile));
        out.insert("addon_id".into(), json!(aid));
        out.insert("session".into(), json!(session));
        if let Some(t) = ts {
            out.insert("ts".into(), json!(t));
        }
        out.insert("isolates_desktop".into(), json!(true));
        if let Some(ch) = body.get("character") {
            out.insert("character".into(), ch.clone());
        }
        let filtered = Value::Object(out);
        let sink = self.require_sink("mobile_life_state")?;
        sink.on_mobile_telemetry("life_state", &filtered)?;
        Ok(json!({
            "accepted": true,
            "space": SpatialOrigin::Mobile,
        }))
    }

    fn handle_rpc(
        &self,
        peer: &Arc<PeerEntry>,
        event: &str,
        body: &Value,
        upload: Option<Vec<u8>>,
    ) -> std::result::Result<Value, (u16, String)> {
        let current_aid = peer.addon_id();
        if event.starts_with("mobile.") && current_aid != MOBILE_ADDON_ID {
            return Err((403, "mobile RPC requires wife-mobile peer".into()));
        }
        match event {
            "hello" => {
                let requested_aid = body
                    .get("addon_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| current_aid.clone());
                if !is_valid_addon_id(&requested_aid) {
                    return Err((400, "invalid addon_id".into()));
                }
                if requested_aid != current_aid || !peer.authenticated.load(Ordering::Acquire) {
                    let tok = body.get("token").and_then(Value::as_str).unwrap_or("");
                    if self.auth.is_auth_required() && !self.auth.authenticate(&requested_aid, tok)
                    {
                        return Err((401, "unauthorized addon_id".into()));
                    }
                    peer.set_addon_id(requested_aid.clone());
                    peer.authenticated.store(true, Ordering::Release);
                }
                self.apply_hello_fields(peer, body);
                let mut ready = self.ready_frame_payload();
                if let Some(obj) = ready.as_object_mut() {
                    obj.insert("addon_id".into(), json!(peer.addon_id()));
                    obj.insert("session".into(), json!(peer.session()));
                }
                Ok(ready)
            }
            "health" => {
                let sink = self.inbound_sink.read().clone();
                let mut res = sink
                    .as_ref()
                    .and_then(|s| s.character_info_snapshot())
                    .unwrap_or_else(|| json!({}));
                let expr = sink
                    .as_ref()
                    .map(|s| s.expression_snapshot())
                    .unwrap_or_default();
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("ok".into(), json!(true));
                    obj.insert("awake".into(), json!(sink.is_some()));
                    obj.insert("llm_ready".into(), json!(sink.is_some()));
                    obj.insert("mobile_sleep".into(), json!(true));
                    obj.entry("ui_lang")
                        .or_insert_with(|| json!(wife_i18n::global().his().lang().code()));
                    obj.insert("expression".into(), json!(expr));
                    obj.insert(
                        "sensory_gates".into(),
                        sensory_gates(&self.policy.read()),
                    );
                }
                Ok(res)
            }
            "avatar" => {
                let sink = self.require_sink("avatar")?;
                sink.on_avatar(body)
            }
            "context" => {
                let sink = self.require_sink("context")?;
                let mut ctx = sink.on_context(body)?;
                if let Some(obj) = ctx.as_object_mut() {
                    let voice_active = obj
                        .get("voice_active")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                        || self.listen.is_held();
                    obj.insert("voice_active".into(), json!(voice_active));
                }
                Ok(ctx)
            }
            "events" => {
                let sink = self.require_sink("events")?;
                let items: Vec<Value> = body
                    .get("events")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter(|e| {
                                e.get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(|s| !s.trim().is_empty())
                            })
                            .take(20)
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                let app_ctx = body
                    .get("app_context")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if let Some(ctx_obj) = app_ctx.as_object() {
                    if !ctx_obj.is_empty() {
                        let mut sub = peer.subs.write();
                        for (k, v) in ctx_obj {
                            sub.context.insert(k.clone(), v.clone());
                        }
                    }
                }
                sink.on_addon_events(&current_aid, &items, &app_ctx)
            }
            "voice-bank" => {
                let sink = self.require_sink("voice_bank")?;
                sink.on_voice_bank(&current_aid, body)
            }
            "audio-result" => {
                let stream_id = body.get("id").and_then(Value::as_u64);
                let played = body.get("played").and_then(Value::as_bool).unwrap_or(false);
                let samples = body.get("samples").and_then(Value::as_u64).unwrap_or(0);
                let is_final = body.get("final").and_then(Value::as_bool).unwrap_or(true);
                let turn_id = body
                    .get("turn_id")
                    .and_then(Value::as_i64)
                    .or_else(|| stream_id.and_then(|sid| self.turn_id_for_stream(sid)));
                let mut effective_played = played;
                let mut effective_samples = samples;
                let mut effective_final = is_final;
                if let Some(tid) = turn_id {
                    let settlement = self.relay_playback.record_result(RemoteRelayResult {
                        turn_id: tid,
                        stream_id,
                        played,
                        samples,
                        is_final,
                    });
                    effective_played = settlement.delivery == Delivery::Played;
                    effective_samples = settlement.total_samples;
                    effective_final = settlement.all_finalized && settlement.delivery != Delivery::Forwarded;
                }
                if is_final || played {
                    if let Some(sid) = stream_id {
                        self.stream_turns.lock().remove(&sid);
                    }
                }
                let mut enriched = body.clone();
                if let Some(obj) = enriched.as_object_mut() {
                    if let Some(tid) = turn_id {
                        obj.insert("turn_id".into(), json!(tid));
                    }
                    obj.insert("played".into(), json!(effective_played));
                    obj.insert("samples".into(), json!(effective_samples));
                    obj.insert("final".into(), json!(effective_final));
                }
                if let Some(sink) = self.inbound_sink.read().clone() {
                    let _ = sink.on_audio_result(&current_aid, &enriched);
                }
                Ok(json!({ "ok": true, "turn_id": turn_id, "played": effective_played }))
            }
            "action-result" => {
                let sink = self.require_sink("action_result")?;
                sink.on_action_result(&current_aid, body)
            }
            "stt" => {
                let bytes = upload.unwrap_or_default();
                if bytes.is_empty() {
                    return Err((400, "empty audio".into()));
                }
                let is_phone = body.get("speaker").and_then(Value::as_str) == Some("phone");
                if is_phone
                    && (current_aid != MOBILE_ADDON_ID
                        || (self.auth.is_auth_required() && !self.phone_paired()))
                {
                    return Err((403, "paired phone required".into()));
                }
                let sink = self.require_sink("stt")?;
                sink.on_stt(&current_aid, bytes, body)
            }
            "see" => {
                if !self.policy.read().sees_screen {
                    return Err((403, "screen_vision_disabled_by_policy".into()));
                }
                let bytes = upload.unwrap_or_default();
                if bytes.is_empty() {
                    return Err((400, "empty image".into()));
                }
                let sink = self.require_sink("see")?;
                sink.on_see(&current_aid, bytes, body)
            }
            "offline" => {
                if current_aid != MOBILE_ADDON_ID {
                    Err((403, "mobile bridge only".into()))
                } else {
                    Err((501, "offline mode disabled".into()))
                }
            }
            "subscribe" => self.handle_subscribe(peer, body),
            "listen" => self.handle_listen(peer, body),
            "state.update" => {
                *peer.app_state.write() = Some(body.clone());
                let sink = self.require_sink("game_world")?;
                sink.on_addon_state(&current_aid, body);
                Ok(json!({ "stored": true }))
            }
            "tools.register" | "tool.declare" => {
                self.actions.register(peer.peer_id, &current_aid, body)
            }
            "tools.result" | "tool.result" => self.actions.complete_result(peer.peer_id, body),
            "tts.cancel" => {
                let request_id = body
                    .get("request_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let mut cancelled = false;
                if !request_id.is_empty() {
                    if let Some(tx) = self.tts_pending.lock().remove(&(peer.peer_id, request_id)) {
                        let _ = tx.send(());
                        cancelled = true;
                    }
                }
                if let Some(turn_id) = body.get("turn_id").and_then(Value::as_i64) {
                    if let Some(sink) = self.inbound_sink.read().clone() {
                        cancelled |= sink.cancel_turn(turn_id);
                    }
                }
                Ok(json!({ "cancelled": cancelled }))
            }
            "turn.cancel" | "cancel" => {
                let sink = self.require_sink("turn_cancel")?;
                let turn_id = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
                let cancelled = sink.cancel_turn(turn_id);
                Ok(json!({ "ok": true, "cancelled": cancelled }))
            }
            "character.info" => {
                let sink = self.require_sink("character_info")?;
                sink.character_info_snapshot()
                    .ok_or_else(|| (503, "capability_unavailable: active_character".into()))
            }
            "history.get" => {
                let sink = self.require_sink("history")?;
                sink.query_history(body)
            }
            "user.message" | "mobile.text" | "input" => {
                let sink = self.require_sink("user_message")?;
                if current_aid == MOBILE_ADDON_ID {
                    sink.record_mobile_activity("text");
                }
                let text = truncate_chars(
                    body.get("text").and_then(Value::as_str).unwrap_or(""),
                    PROTOCOL_MAX_TEXT_CHARS,
                );
                let mut payload = body.clone();
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("text".into(), json!(text));
                }
                sink.on_user_message(&current_aid, &payload)
            }
            "mobile.photo" => {
                let sink = self.require_sink("mobile_photo")?;
                let bytes = upload.unwrap_or_default();
                let mut meta = body.clone();
                if let Some(obj) = meta.as_object_mut() {
                    let cap = truncate_chars(
                        obj.get("text").and_then(Value::as_str).unwrap_or(""),
                        PROTOCOL_MAX_TEXT_CHARS,
                    );
                    let about = truncate_chars(
                        obj.get("about").and_then(Value::as_str).unwrap_or(""),
                        PROTOCOL_MAX_METADATA_CHARS,
                    );
                    obj.insert("text".into(), json!(cap));
                    obj.insert("about".into(), json!(about));
                }
                sink.on_mobile_photo(&current_aid, bytes, &meta)
            }
            "mobile.camera" => {
                if !self.policy.read().camera_enabled {
                    return Err((403, "camera_disabled_by_policy".into()));
                }
                let sink = self.require_sink("mobile_camera")?;
                if self.auth.is_auth_required() && !self.phone_paired() {
                    return Err((403, "paired phone required".into()));
                }
                let bytes = upload.unwrap_or_default();
                if bytes.is_empty() {
                    return Err((400, "empty camera frame".into()));
                }
                sink.on_mobile_camera_frame(bytes, body)
            }
            "mobile.voice" => {
                let sink = self.require_sink("mobile_voice")?;
                let bytes = upload.unwrap_or_default();
                let provided = body
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if bytes.is_empty() && provided.is_empty() {
                    return Err((400, "empty audio".into()));
                }
                sink.on_mobile_voice(bytes, body)
            }
            "mobile.voiceprint" | "voiceprint" => {
                let sink = self.require_sink("mobile_voiceprint")?;
                let bytes = upload.unwrap_or_default();
                let action = body
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or(if bytes.is_empty() { "count" } else { "add" });
                match action {
                    "add" => {
                        if bytes.is_empty() {
                            return Err((400, "empty voiceprint sample".into()));
                        }
                    }
                    "clear" | "count" => {}
                    _ => return Err((400, format!("unknown voiceprint action: {action}"))),
                }
                let mut enriched = body.clone();
                if let Some(obj) = enriched.as_object_mut() {
                    obj.insert("action".into(), json!(action));
                }
                sink.on_mobile_voiceprint(bytes, &enriched)
            }
            "mobile.biometrics" => {
                if !self.policy.read().heart_rate_enabled {
                    return Err((403, "heart_rate_disabled_by_policy".into()));
                }
                let sink = self.require_sink("mobile_biometrics")?;
                if self.auth.is_auth_required() && !self.phone_paired() {
                    return Err((403, "paired phone required".into()));
                }
                sink.on_mobile_telemetry("biometrics", body)
            }
            "mobile.health" => {
                if !self.policy.read().health_sleep_enabled {
                    return Err((403, "health_sleep_disabled_by_policy".into()));
                }
                let sink = self.require_sink("mobile_health")?;
                if self.auth.is_auth_required() && !self.phone_paired() {
                    return Err((403, "paired phone required".into()));
                }
                sink.on_mobile_telemetry("health", body)
            }
            "mobile.motion" => {
                if !self.policy.read().motion_activity_enabled {
                    return Err((403, "motion_activity_disabled_by_policy".into()));
                }
                let sink = self.require_sink("mobile_motion")?;
                sink.on_mobile_telemetry("motion", body)
            }
            "mobile.device" => {
                if !self.policy.read().device_state_enabled {
                    return Err((403, "device_state_disabled_by_policy".into()));
                }
                let sink = self.require_sink("mobile_device")?;
                sink.on_mobile_telemetry("device", body)
            }
            "mobile.life_state" => self.handle_mobile_life_state(peer, body),
            "mobile.relay" => {
                let has_paired = self.phone_paired();
                self.mobile
                    .handle_relay(peer.peer_id, &current_aid, body, has_paired)
            }
            "mobile.sleep" => {
                let (state, was_active) = self.mobile.handle_sleep(&current_aid, body)?;
                if state.active {
                    *peer.sleep_session.write() = Some(state.session.clone());
                } else if peer.sleep_session.read().as_deref() == Some(state.session.as_str()) {
                    *peer.sleep_session.write() = None;
                    Self::finish_bed_for_peer(peer);
                }
                if state.active != was_active {
                    if let Some(sink) = self.inbound_sink.read().clone() {
                        sink.sync_mobile_sleep(&state.session, state.active);
                    }
                }
                let enabled = self.policy.read().voice_reply_enabled;
                Ok(json!({
                    "active": state.active,
                    "was_active": was_active,
                    "enabled": enabled,
                    "session": state.session,
                    "volume": state.volume,
                    "scene": state.scene,
                    "share": state.share,
                    "relay": state.relay,
                }))
            }
            other => Err((404, format!("unknown rpc method: {other}"))),
        }
    }
}

impl DownlinkAudioTransport for AddonApiServer {
    fn forward_sleep_pcm(&self, sample_rate: u32, channels: u16, pcm: &[u8]) -> bool {
        self.forward_sleep_audio(sample_rate, channels, pcm)
    }

    fn forward_turn_pcm(&self, packet: &DownlinkAudioPacket<'_>) -> (usize, bool) {
        self.forward_downlink_audio_for_turn(packet)
    }

    fn drain_turn(&self, turn_id: i64, cancel: &AtomicBool) -> Delivery {
        self.drain_relay_turn(turn_id, cancel)
    }

    fn finish_turn(&self, turn_id: Option<i64>, completed: bool) {
        self.finish_relay_turn(turn_id, completed);
    }

    fn finish_sleep(&self) {
        self.finish_sleep_audio();
    }

    fn publish_event_json(&self, event: &str, body: Value) {
        self.publish(event, body);
    }
}

impl AddonToolDelegate for AddonApiServer {
    fn dispatch_addon_tool(
        &self,
        addon_id: &str,
        tool_name: &str,
        arguments: Value,
        what: &str,
    ) -> Pin<Box<dyn Future<Output = AddonToolOutcome> + Send + '_>> {
        let aid = addon_id.to_string();
        let tname = tool_name.to_string();
        let what_s = what.to_string();
        Box::pin(async move {
            let res = self.dispatch_tool_call(&aid, &tname, arguments, &what_s).await;
            let status = match res.status {
                ActionStatus::Succeeded => "succeeded",
                ActionStatus::Failed => "failed",
                ActionStatus::Cancelled => "cancelled",
                ActionStatus::Unknown => "unknown",
                ActionStatus::Denied => "denied",
            };
            AddonToolOutcome {
                ok: res.status == ActionStatus::Succeeded,
                status: status.into(),
                message: res.message,
                said: res.said,
                told: res.told,
            }
        })
    }

    fn has_declared_tool(&self, addon_id: &str, tool_name: &str) -> bool {
        self.actions
            .of_addon(addon_id)
            .iter()
            .any(|spec| spec.name == tool_name)
    }

    fn declared_tools(&self) -> Vec<Value> {
        self.actions
            .declared()
            .into_iter()
            .map(|d| {
                json!({
                    "name": d.full_name,
                    "description": d.spec.description,
                    "parameters": d.spec.parameters,
                })
            })
            .collect()
    }
}

struct DeferredAudioDone {
    delivered_text: String,
    status: String,
}

struct PendingAddonFinal {
    voiced: bool,
    emotion: String,
    proactive: bool,
    route_channel: String,
    route_session: String,
    deferred_audio_done: Option<DeferredAudioDone>,
}

/// Plug-and-play `OutputSink` adapter for `AddonApiServer`.
pub struct AddonOutputSink {
    server: Arc<AddonApiServer>,
    health: RwLock<BusCapabilityHealth>,
    turn_meta: Mutex<HashMap<i64, PendingAddonFinal>>,
    pending_finals: Mutex<HashMap<i64, PendingAddonFinal>>,
    finalized_routes: Mutex<HashMap<i64, (String, String)>>,
}

impl AddonOutputSink {
    pub fn new(server: Arc<AddonApiServer>) -> Self {
        Self {
            server,
            health: RwLock::new(BusCapabilityHealth::Active),
            turn_meta: Mutex::new(HashMap::new()),
            pending_finals: Mutex::new(HashMap::new()),
            finalized_routes: Mutex::new(HashMap::new()),
        }
    }

    fn publish_audio_done(
        &self,
        turn_id: i64,
        delivered_text: &str,
        status: &str,
        source: &str,
        session: &str,
    ) {
        let played = matches!(status, "full" | "partial");
        self.server.publish(
            "reply.audio_done",
            json!({
                "turn_id": turn_id,
                "played": played,
                "status": status,
                "delivered_text": delivered_text,
                "source": source,
                "session": session,
            }),
        );
    }

    fn remember_finalized_route(&self, turn_id: i64, source: String, session: String) {
        let mut routes = self.finalized_routes.lock();
        if routes.len() >= 128 {
            routes.clear();
        }
        routes.insert(turn_id, (source, session));
    }
}

impl OutputSink for AddonOutputSink {
    fn id(&self) -> OutputId {
        OutputId::Addons
    }

    fn health(&self) -> BusCapabilityHealth {
        self.health.read().clone()
    }

    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        match event {
            OutputEvent::TurnStarted { turn_id, control } => {
                self.turn_meta.lock().insert(
                    *turn_id,
                    PendingAddonFinal {
                        voiced: control.voiced,
                        emotion: control.emotion.clone(),
                        proactive: control.proactive,
                        route_channel: control.route.channel.clone(),
                        route_session: control.route.session.clone(),
                        deferred_audio_done: None,
                    },
                );
            }
            OutputEvent::VoiceDelta {
                turn_id,
                text,
                kana,
                follow_beat,
            } => {
                if kana.is_none() {
                    let voiced = self
                        .turn_meta
                        .lock()
                        .get(turn_id)
                        .is_some_and(|m| m.voiced);
                    self.server.publish(
                        "reply.delta",
                        json!({
                            "turn_id": turn_id,
                            "text": text,
                            "voiced": voiced,
                            "follow_beat": follow_beat,
                        }),
                    );
                }
            }
            OutputEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } => {
                if *is_final {
                    if let Some(meta) = self.pending_finals.lock().remove(turn_id) {
                        self.server.publish(
                            "reply.final",
                            json!({
                                "turn_id": turn_id,
                                "text": text,
                                "voiced": meta.voiced,
                                "emotion": meta.emotion,
                                "source": meta.route_channel,
                                "session": meta.route_session,
                                "proactive": meta.proactive,
                                "voice_allowed": true,
                            }),
                        );
                        if let Some(done) = meta.deferred_audio_done {
                            self.publish_audio_done(
                                *turn_id,
                                &done.delivered_text,
                                &done.status,
                                &meta.route_channel,
                                &meta.route_session,
                            );
                        } else {
                            self.remember_finalized_route(
                                *turn_id,
                                meta.route_channel,
                                meta.route_session,
                            );
                        }
                    } else {
                        self.server.publish(
                            "reply.final",
                            json!({
                                "turn_id": turn_id,
                                "text": text,
                                "voiced": voiced,
                            }),
                        );
                    }
                } else {
                    self.server.publish(
                        "reply.delta",
                        json!({
                            "turn_id": turn_id,
                            "text": text,
                            "voiced": voiced,
                        }),
                    );
                }
            }
            OutputEvent::TurnStreamEnded {
                turn_id,
                full_text,
                voiced,
                subtitle_pending,
            } => {
                let meta = self
                    .turn_meta
                    .lock()
                    .remove(turn_id)
                    .unwrap_or_else(|| PendingAddonFinal {
                        voiced: *voiced,
                        emotion: String::new(),
                        proactive: false,
                        route_channel: String::new(),
                        route_session: String::new(),
                        deferred_audio_done: None,
                    });
                if *subtitle_pending {
                    self.pending_finals.lock().insert(*turn_id, meta);
                } else {
                    self.pending_finals.lock().remove(turn_id);
                    self.server.publish(
                        "reply.final",
                        json!({
                            "turn_id": turn_id,
                            "text": full_text,
                            "voiced": voiced,
                            "emotion": meta.emotion,
                            "source": meta.route_channel,
                            "session": meta.route_session,
                            "proactive": meta.proactive,
                            "voice_allowed": true,
                        }),
                    );
                    self.remember_finalized_route(
                        *turn_id,
                        meta.route_channel,
                        meta.route_session,
                    );
                }
            }
            OutputEvent::ReplyAudioDone {
                turn_id,
                delivered_text,
                status,
            } => {
                if matches!(status.as_str(), "forwarded" | "pending" | "partial_pending") {
                    return Ok(());
                }
                {
                    let mut pending = self.pending_finals.lock();
                    if let Some(meta) = pending.get_mut(turn_id) {
                        meta.deferred_audio_done = Some(DeferredAudioDone {
                            delivered_text: delivered_text.clone(),
                            status: status.clone(),
                        });
                        return Ok(());
                    }
                }
                let (source, session) = self
                    .finalized_routes
                    .lock()
                    .remove(turn_id)
                    .or_else(|| {
                        self.turn_meta
                            .lock()
                            .get(turn_id)
                            .map(|m| (m.route_channel.clone(), m.route_session.clone()))
                    })
                    .unwrap_or_default();
                self.publish_audio_done(*turn_id, delivered_text, status, &source, &session);
            }
            OutputEvent::TurnAborted { turn_id, reason } => {
                self.turn_meta.lock().remove(turn_id);
                self.pending_finals.lock().remove(turn_id);
                self.finalized_routes.lock().remove(turn_id);
                self.server.publish(
                    "reply.cancel",
                    json!({ "turn_id": turn_id, "reason": reason }),
                );
                self.server.finish_relay_turn(Some(*turn_id), false);
            }
            OutputEvent::AuraShift { emotion, intensity } => {
                self.server.publish(
                    "expression.update",
                    json!({
                        "expression": {
                            "mood": emotion,
                            "intensity": intensity,
                        }
                    }),
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        self.turn_meta.lock().remove(&turn_id);
        self.pending_finals.lock().remove(&turn_id);
        self.finalized_routes.lock().remove(&turn_id);
        self.server.finish_relay_turn(Some(turn_id), false);
    }
}

/// Discover `wife-addon.json` manifests under `search_roots` and `registered`, and launch declared background entrypoints.
pub fn start_background_addons(
    server: &AddonApiServer,
    search_roots: &[PathBuf],
    registered: &[PathBuf],
) -> Vec<(String, Result<u32>)> {
    let discovered =
        crate::outputs::addons::process_mgr::discover_addons(search_roots, registered);
    server
        .processes()
        .start_background_addons(&discovered.addons)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_tungstenite::connect_async;

    struct RecordingSink {
        photos: Mutex<Vec<Vec<u8>>>,
        cameras: Mutex<Vec<Vec<u8>>>,
        voices: Mutex<Vec<Vec<u8>>>,
        voiceprints: Mutex<Vec<Vec<u8>>>,
        telemetries: Mutex<Vec<(String, Value)>>,
        sleep_syncs: Mutex<Vec<(String, bool)>>,
        cancelled_turns: Mutex<Vec<i64>>,
    }

    impl RecordingSink {
        fn new() -> Self {
            Self {
                photos: Mutex::new(Vec::new()),
                cameras: Mutex::new(Vec::new()),
                voices: Mutex::new(Vec::new()),
                voiceprints: Mutex::new(Vec::new()),
                telemetries: Mutex::new(Vec::new()),
                sleep_syncs: Mutex::new(Vec::new()),
                cancelled_turns: Mutex::new(Vec::new()),
            }
        }
    }

    impl InboundSenseSink for RecordingSink {
        fn active_character_id(&self) -> String {
            "c1".into()
        }
        fn character_info_snapshot(&self) -> Option<Value> {
            Some(json!({ "character": "c1", "name": "Hana", "her_lang": "zh" }))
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
            Ok(json!({ "echo": body["text"] }))
        }
        fn on_mobile_photo(
            &self,
            _addon_id: &str,
            bytes: Vec<u8>,
            _body: &Value,
        ) -> std::result::Result<Value, (u16, String)> {
            let len = bytes.len();
            self.photos.lock().push(bytes);
            Ok(json!({ "photo_bytes": len }))
        }
        fn on_mobile_camera_frame(
            &self,
            bytes: Vec<u8>,
            _body: &Value,
        ) -> std::result::Result<Value, (u16, String)> {
            let len = bytes.len();
            self.cameras.lock().push(bytes);
            Ok(json!({ "camera_bytes": len }))
        }
        fn on_mobile_voice(
            &self,
            bytes: Vec<u8>,
            _body: &Value,
        ) -> std::result::Result<Value, (u16, String)> {
            let len = bytes.len();
            self.voices.lock().push(bytes);
            Ok(json!({ "voice_bytes": len }))
        }
        fn on_mobile_voiceprint(
            &self,
            bytes: Vec<u8>,
            _body: &Value,
        ) -> std::result::Result<Value, (u16, String)> {
            let len = bytes.len();
            self.voiceprints.lock().push(bytes);
            Ok(json!({ "voiceprint_bytes": len }))
        }
        fn on_mobile_telemetry(
            &self,
            kind: &str,
            body: &Value,
        ) -> std::result::Result<Value, (u16, String)> {
            self.telemetries.lock().push((kind.to_string(), body.clone()));
            Ok(json!({ "recorded": kind }))
        }
        fn on_addon_state(&self, _addon_id: &str, _state: &Value) {}
        fn cancel_turn(&self, turn_id: i64) -> bool {
            self.cancelled_turns.lock().push(turn_id);
            true
        }
        fn record_mobile_activity(&self, _activity: &str) {}
        fn sync_mobile_sleep(&self, session: &str, active: bool) {
            self.sleep_syncs.lock().push((session.to_string(), active));
        }
        fn query_history(&self, _body: &Value) -> std::result::Result<Value, (u16, String)> {
            Ok(json!({ "items": [] }))
        }
    }

    async fn ws_connect_hello(
        addr: SocketAddr,
        addon_id: &str,
        token: &str,
    ) -> (
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        Value,
    ) {
        let url = format!("ws://{addr}{ADDON_WS_PATH}");
        let (mut ws, _) = connect_async(&url).await.expect("ws connect");
        let hello = json!({
            "type": "hello",
            "version": ADDON_PROTOCOL_VERSION,
            "addon_id": addon_id,
            "token": token,
            "session": "phone-sess-1",
            "capabilities": ["audio", "camera"],
        });
        ws.send(Message::Text(hello.to_string())).await.unwrap();
        let Message::Text(txt) = ws.next().await.unwrap().unwrap() else {
            panic!("expected ready text frame");
        };
        (ws, serde_json::from_str(&txt).unwrap())
    }

    async fn ws_request(
        ws: &mut tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        id: &str,
        method: &str,
        body: Value,
    ) -> Value {
        let req = json!({
            "type": "request",
            "id": id,
            "method": method,
            "body": body,
        });
        ws.send(Message::Text(req.to_string())).await.unwrap();
        loop {
            let msg = ws.next().await.expect("ws response").expect("ws ok");
            if let Message::Text(txt) = msg {
                let v: Value = serde_json::from_str(&txt).unwrap();
                if v.get("type").and_then(Value::as_str) == Some("response")
                    && v.get("id").and_then(Value::as_str) == Some(id)
                {
                    return v;
                }
            }
        }
    }

    #[tokio::test]
    async fn hello_identity_multi_chunk_uploads_mobile_relay_and_life_state() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let sink = Arc::new(RecordingSink::new());
        let mut policy = PreferencePolicy::default();
        policy.camera_enabled = true;
        policy.motion_activity_enabled = true;
        policy.device_state_enabled = true;
        policy.location_enabled = true;
        let server = Arc::new(
            AddonApiServer::with_policy(0, "loop-tok", Arc::new(RwLock::new(policy)), tx)
                .with_inbound_sink(Arc::clone(&sink) as Arc<dyn InboundSenseSink>, None),
        );
        let phone = server.auth().pair_phone("dev-1", "Phone", Some("pair-secret".into()));
        let addr = server.start().await.expect("bind");

        let (mut ws, ready) = ws_connect_hello(addr, MOBILE_ADDON_ID, &phone.pair_token).await;
        assert_eq!(ready["type"], "ready");
        assert_eq!(ready["character"], "c1");
        assert!(server.online_addons().contains(&MOBILE_ADDON_ID.to_string()));

        // Subscribe + mobile.relay + mobile.sleep
        let sub = ws_request(
            &mut ws,
            "sub-1",
            "subscribe",
            json!({ "topics": ["sensory_gates", "audio.downlink"], "session": "phone-sess-1" }),
        )
        .await;
        assert_eq!(sub["ok"], true);

        let relay = ws_request(
            &mut ws,
            "rel-1",
            "mobile.relay",
            json!({ "route": "usb", "phone": "phone-sess-1", "ready": true }),
        )
        .await;
        assert_eq!(relay["ok"], true, "mobile.relay failed: {relay}");
        assert_eq!(relay["body"]["ready"], true);

        let sleep = ws_request(
            &mut ws,
            "slp-1",
            "mobile.sleep",
            json!({ "session": "phone-sess-1", "on": true }),
        )
        .await;
        assert_eq!(sleep["ok"], true);
        assert_eq!(sleep["body"]["active"], true);
        assert_eq!(
            *sink.sleep_syncs.lock(),
            vec![("phone-sess-1".to_string(), true)]
        );

        // Multi-chunk binary uploads across ALL 4 mobile binary endpoints (never dropped on chunk 1!)
        for (sid, method) in [
            (7u64, "mobile.photo"),
            (8u64, "mobile.camera"),
            (9u64, "mobile.voice"),
            (10u64, "mobile.voiceprint"),
        ] {
            let req_id = format!("up-{sid}");
            ws.send(Message::Text(
                json!({
                    "type": "upload.start",
                    "id": req_id,
                    "method": method,
                    "stream_id": sid,
                    "body": { "text": "caption" },
                })
                .to_string(),
            ))
            .await
            .unwrap();
            ws.send(Message::Binary(encode_binary_frame(sid, b"chunk1-")))
                .await
                .unwrap();
            ws.send(Message::Binary(encode_binary_frame(sid, b"chunk2-")))
                .await
                .unwrap();
            ws.send(Message::Binary(encode_binary_frame(sid, b"chunk3")))
                .await
                .unwrap();
            ws.send(Message::Text(
                json!({ "type": "upload.end", "stream_id": sid }).to_string(),
            ))
            .await
            .unwrap();

            let resp = loop {
                let Message::Text(txt) = ws.next().await.unwrap().unwrap() else {
                    continue;
                };
                let v: Value = serde_json::from_str(&txt).unwrap();
                if v.get("type").and_then(Value::as_str) == Some("response")
                    && v.get("id").and_then(Value::as_str) == Some(req_id.as_str())
                {
                    break v;
                }
            };
            assert_eq!(resp["ok"], true, "{method} multi-chunk upload failed: {resp}");
        }
        let expected = b"chunk1-chunk2-chunk3".to_vec();
        assert_eq!(*sink.photos.lock(), vec![expected.clone()]);
        assert_eq!(*sink.cameras.lock(), vec![expected.clone()]);
        assert_eq!(*sink.voices.lock(), vec![expected.clone()]);
        assert_eq!(*sink.voiceprints.lock(), vec![expected]);

        // mobile.life_state & tts.cancel
        let ls = ws_request(
            &mut ws,
            "ls-1",
            "mobile.life_state",
            json!({
                "session": "phone-sess-1",
                "motion": { "walking": true },
                "device": { "battery": 82 },
                "location": { "lat": 35.68, "lon": 139.76 },
            }),
        )
        .await;
        assert_eq!(ls["ok"], true);
        assert_eq!(ls["body"]["accepted"], true);

        let cancel = ws_request(&mut ws, "c-1", "tts.cancel", json!({ "turn_id": 99 })).await;
        assert_eq!(cancel["ok"], true);
        assert_eq!(cancel["body"]["cancelled"], true);
        assert_eq!(*sink.cancelled_turns.lock(), vec![99]);

        // Downlink audio routes directly to the authenticated wife-mobile peer!
        let (sent, mute_local) = server.forward_downlink_audio_for_turn(&DownlinkAudioPacket {
            sample_rate: 44100,
            channels: 2,
            pcm: &[0u8; 64],
            turn_id: Some(55),
            channel: MOBILE_ADDON_ID,
            session: "phone-sess-1",
        });
        assert_eq!(sent, 1);
        assert!(mute_local);

        server.stop();
    }

    #[tokio::test]
    async fn tools_register_dispatch_and_tools_result_round_trip() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut policy = PreferencePolicy::default();
        policy.addons_acting_allowed = true;
        let server = Arc::new(AddonApiServer::with_policy(
            0,
            "loop-tok",
            Arc::new(RwLock::new(policy)),
            tx,
        ));
        server
            .auth()
            .register_addon_token("mc-maid", "maid-secret")
            .unwrap();
        let addr = server.start().await.expect("bind");

        let (mut ws, ready) = ws_connect_hello(addr, "mc-maid", "maid-secret").await;
        assert_eq!(ready["type"], "ready");

        let reg = ws_request(
            &mut ws,
            "reg-1",
            "tools.register",
            json!({
                "session": "world-1",
                "tools": [{
                    "name": "open_chest",
                    "description": "Open nearby chest",
                    "parameters": {
                        "type": "object",
                        "properties": { "x": { "type": "integer" } },
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }]
            }),
        )
        .await;
        assert_eq!(reg["ok"], true, "tools.register failed: {reg}");

        let srv_c = Arc::clone(&server);
        let dispatch_task = tokio::spawn(async move {
            srv_c
                .dispatch_tool_call("mc-maid", "open_chest", json!({ "x": 4 }), "open chest")
                .await
        });

        let call_frame = loop {
            let Message::Text(txt) = ws.next().await.unwrap().unwrap() else {
                continue;
            };
            let v: Value = serde_json::from_str(&txt).unwrap();
            if v.get("type").and_then(Value::as_str) == Some("tool.call") {
                break v;
            }
        };
        let call_id = call_frame["body"]["id"].as_str().unwrap().to_string();
        assert_eq!(call_frame["body"]["name"], "open_chest");

        let res_ack = ws_request(
            &mut ws,
            "res-1",
            "tools.result",
            json!({
                "id": call_id,
                "status": "succeeded",
                "result": { "message": "chest opened" }
            }),
        )
        .await;
        assert_eq!(res_ack["ok"], true);
        assert_eq!(res_ack["body"]["accepted"], true);

        let outcome = dispatch_task.await.unwrap();
        assert_eq!(outcome.status, ActionStatus::Succeeded);
        assert_eq!(outcome.said, "chest opened");

        server.stop();
    }

    #[tokio::test]
    async fn start_fails_fast_when_port_already_bound() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = occupied.local_addr().unwrap().port();
        let (tx, _rx) = mpsc::unbounded_channel();
        let server = Arc::new(AddonApiServer::new(port, "tok", tx));
        assert!(
            server.start().await.is_err(),
            "start() must fail fast when TCP port is already in use"
        );
    }

    #[tokio::test]
    async fn ui_lang_in_ready_health_and_live_change_broadcast() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let sink = Arc::new(RecordingSink::new());
        let server = Arc::new(
            AddonApiServer::with_policy(
                0,
                "loop-tok",
                Arc::new(RwLock::new(PreferencePolicy::default())),
                tx,
            )
            .with_inbound_sink(Arc::clone(&sink) as Arc<dyn InboundSenseSink>, None),
        );
        let phone = server
            .auth()
            .pair_phone("dev-lang", "Phone", Some("pair-lang-secret".into()));
        let addr = server.start().await.expect("bind");

        let (mut ws, ready) = ws_connect_hello(addr, MOBILE_ADDON_ID, &phone.pair_token).await;
        assert_eq!(ready["type"], "ready");
        let initial_lang = ready["ui_lang"].as_str().expect("ready ui_lang");
        assert!(matches!(initial_lang, "zh" | "ja" | "en"));

        let sub = ws_request(
            &mut ws,
            "sub-lang",
            "subscribe",
            json!({ "topics": ["ui_lang.changed"], "session": "phone-lang-1" }),
        )
        .await;
        assert_eq!(sub["ok"], true);

        let health = ws_request(&mut ws, "health-lang", "health", json!({})).await;
        assert_eq!(health["ok"], true);
        let health_lang = health["body"]["ui_lang"].as_str().expect("health ui_lang");
        assert!(matches!(health_lang, "zh" | "ja" | "en"));

        // Pick a target language guaranteed to differ from initial_lang so set_ui_lang broadcasts.
        let target = if initial_lang == "ja" {
            wife_i18n::Lang::En
        } else {
            wife_i18n::Lang::Ja
        };
        server.set_ui_lang(target);
        // Duplicate set_ui_lang must not emit a second event.
        server.set_ui_lang(target);

        let ev = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let Message::Text(txt) = ws.next().await.unwrap().unwrap() else {
                    continue;
                };
                let v: Value = serde_json::from_str(&txt).unwrap();
                if v.get("type").and_then(Value::as_str) == Some("ui_lang.changed") {
                    return v;
                }
            }
        })
        .await
        .expect("timed out waiting for ui_lang.changed");
        assert_eq!(ev["body"]["ui_lang"], target.code());

        server.stop();
    }

    #[test]
    fn relay_turn_state_waits_for_host_finished_before_settling_failed_stream() {
        let playback = RelayPlayback::default();
        playback.mark_forwarded(77, 1, 9);

        let before_host_done = playback.record_result(RemoteRelayResult {
            turn_id: 77,
            stream_id: Some(1),
            played: false,
            samples: 0,
            is_final: true,
        });
        assert_eq!(before_host_done.delivery, Delivery::Forwarded);
        assert!(!before_host_done.all_finalized);

        let after_host_done = playback
            .mark_host_finished(77)
            .expect("host finish settles failed stream");
        assert_eq!(after_host_done.delivery, Delivery::Failed);
        assert!(after_host_done.all_finalized);
    }
}
