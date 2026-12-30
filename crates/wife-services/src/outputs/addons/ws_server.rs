//! Layer 2b (`outputs/addons/ws_server`): Clean-room AddonSDKWife v2 WebSocket server (`/v2/addon`).
//!
//! Strictly acyclic Layer 2b:
//! - Serves ONLY `/v2/addon` (`protocol_version == 2`), rejecting legacy v1 paths/handshakes.
//! - Talks to Layer 2a/3 ONLY via `InboundSenseSink` (ZERO `Weak<ConversationCoordinator>`,
//!   ZERO `Weak<PerceptionWatcher>`, ZERO `runtime::*`, ZERO `MOBILE_ADDON_ID`).
//! - Implements `DownlinkAudioTransport` and `AddonToolDelegate` for zero-cross-output relay.
//! - Single v2 envelope (`request`, `response`, `event`), binary framing (`binary.start`/`end`/
//!   `cancel` + `upload.start`/`end`), and clean RPC routing (`state.set`, `event.emit`,
//!   `action.report`, `tools.register`, `tools.result`, `subscribe` with `PresentationState`,
//!   `listen` lease with `host_mic_blocked`, `turn.submit` as `AddonInteraction`, `turn.cancel`,
//!   `tts`, `tts.cancel`, `stt`, `see`, `voice.bank`, `audio.result`, `avatar`, `context`, `health`).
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
use serde_json::{json, Value};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, Notify};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::Message;
use wife_core::output_bus::OutputBus;
use wife_mind::policy::{EffectivePolicy, PolicyAuthority, PreferencePolicy};

use crate::models::traits::Delivery;
use crate::outputs::addons::actions::{
    ActionDispatchRequest, ActionResult, ActionStatus, AddonActions,
};
use crate::outputs::addons::auth::AddonAuth;
use crate::outputs::addons::frame::{
    analyze_pcm16_cue, encode_addon_event, encode_addon_response, encode_binary_control,
    encode_binary_frame, is_valid_addon_id, split_binary_frame, truncate_chars,
    ExpressionSnapshot, SpatialAudioMeta, ADDON_PROTOCOL_VERSION, ADDON_WS_PATH,
    DEFAULT_ADDON_HOST, MAX_UPLOAD_BYTES, PEER_OUTBOX_CAP, PROTOCOL_MAX_IDENTIFIER_CHARS,
    PROTOCOL_MAX_TEXT_CHARS,
};
use crate::outputs::addons::lease::{LeaseOutcome, ListenLease};
use crate::outputs::addons::process_mgr::AddonProcessManager;
use crate::outputs::addons::InboundSenseSink;
use crate::outputs::{
    AddonToolDelegate, AddonToolOutcome, BusCapabilityHealth, DownlinkAudioPacket,
    DownlinkAudioTransport, OutputEvent, OutputId, OutputSink,
};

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
        }
    }
}

impl PeerSubscription {
    pub fn matches(&self, event: &str) -> bool {
        self.wants_all || self.events.contains("*") || self.events.contains(event)
    }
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

struct PeerEntry {
    peer_id: u64,
    addon_id: RwLock<String>,
    session: RwLock<String>,
    authenticated: AtomicBool,
    revoked: AtomicBool,
    shutdown: Arc<Notify>,
    tx: mpsc::Sender<Message>,
    subs: RwLock<PeerSubscription>,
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

pub fn sensory_gates(p: &EffectivePolicy) -> Value {
    p.to_sensory_gates_json()
}

/// Clean-room Addon Wire Protocol v2 WebSocket server (`/v2/addon`, `protocol_version: 2`).
pub struct AddonApiServer {
    pub port: u16,
    auth: Arc<AddonAuth>,
    policy: Arc<PolicyAuthority>,
    actions: Arc<AddonActions>,
    listen: Arc<ListenLease>,
    processes: Arc<AddonProcessManager>,
    output_bus: RwLock<Option<OutputBus>>,
    inbound_sink: RwLock<Option<Arc<dyn InboundSenseSink>>>,
    peers: RwLock<HashMap<u64, Arc<PeerEntry>>>,
    next_peer_id: AtomicU64,
    next_stream_id: AtomicU64,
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
    pub fn new(port: u16, token: impl Into<String>) -> Self {
        Self::with_policy_authority(port, token, Arc::new(PolicyAuthority::default()))
    }

    pub fn with_policy_authority(
        port: u16,
        token: impl Into<String>,
        policy: Arc<PolicyAuthority>,
    ) -> Self {
        let auth = Arc::new(AddonAuth::with_loopback_token(token));
        Self::with_components(port, auth, policy)
    }

    pub fn with_components(
        port: u16,
        auth: Arc<AddonAuth>,
        policy: Arc<PolicyAuthority>,
    ) -> Self {
        let actions = Arc::new(AddonActions::new(Arc::clone(&policy)));
        let initial_gates = sensory_gates(&policy.snapshot());
        let initial_ui_lang = wife_i18n::global().his().lang().code().to_string();
        Self {
            port,
            auth,
            policy,
            actions,
            listen: Arc::new(ListenLease::new()),
            processes: Arc::new(AddonProcessManager::default()),
            output_bus: RwLock::new(None),
            inbound_sink: RwLock::new(None),
            peers: RwLock::new(HashMap::new()),
            next_peer_id: AtomicU64::new(1),
            next_stream_id: AtomicU64::new(1),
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

    /// Attach `OutputBus` so aggregate `hide_desktop_captions` / `hide_desktop_transcripts`
    /// propagate live to `wife-ui`.
    pub fn with_output_bus(self, bus: OutputBus) -> Self {
        *self.output_bus.write() = Some(bus);
        self
    }

    /// Attach the narrow Layer-2b `InboundSenseSink` during linear bootstrap or session swap.
    pub fn with_inbound_sink(
        self,
        sink: Arc<dyn InboundSenseSink>,
        devices_path: Option<PathBuf>,
    ) -> Self {
        self.set_inbound_sink(Some(sink));
        if let Some(ref p) = devices_path {
            if p.is_file() {
                let _ = self.auth.load_paired_devices_file(p);
            }
        }
        self
    }

    pub fn set_inbound_sink(&self, sink: Option<Arc<dyn InboundSenseSink>>) {
        *self.inbound_sink.write() = sink;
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

    pub fn processes(&self) -> &Arc<AddonProcessManager> {
        &self.processes
    }

    pub fn policy(&self) -> PreferencePolicy {
        self.policy.snapshot().preferences.clone()
    }

    pub fn effective_policy(&self) -> Arc<EffectivePolicy> {
        self.policy.snapshot()
    }

    /// Idempotently removes `peer_id` from active peers and runs full disconnect cleanup
    /// (relay audio settlement, inbound sink notification, action cleanup, listen lease release,
    /// desktop presentation flags sync, and pending TTS cancellation).
    fn evict_peer(&self, peer_id: u64) -> Option<Arc<PeerEntry>> {
        let (removed_peer, disconnected_addon_id) = {
            let mut peers = self.peers.write();
            let peer = peers.remove(&peer_id)?;
            let addon_id = peer.addon_id();
            let still_online =
                addon_id.is_empty() || peers.values().any(|p| p.addon_id() == addon_id);
            let disconnected = (!still_online).then_some(addon_id);
            (peer, disconnected)
        };
        let disconnected_turns = self.relay_playback.disconnect_peer(peer_id);
        self.stream_turns.lock().retain(|_, (_, pid)| *pid != peer_id);
        if let Some(sink) = self.inbound_sink.read().clone() {
            for (tid, samples) in disconnected_turns {
                let _ = sink.on_audio_result(
                    "addon",
                    &json!({
                        "turn_id": tid,
                        "played": false,
                        "samples": samples,
                        "final": true,
                        "disconnected": true,
                    }),
                );
            }
            if let Some(ref addon_id) = disconnected_addon_id {
                sink.on_addon_disconnected(addon_id);
            }
        }
        self.actions.disconnected(peer_id);
        self.listen.release(peer_id);
        self.sync_desktop_presentation_flags();
        self.tts_pending
            .lock()
            .retain(|(pid, _), _| *pid != peer_id);
        Some(removed_peer)
    }

    /// Stop every running addon child process whose `addon_id` is disabled by `effective`.
    pub fn stop_disabled_processes(&self, effective: &EffectivePolicy) -> Vec<String> {
        let running = self.processes.running_addons();
        let mut stopped = Vec::new();
        for addon_id in running {
            if effective.is_addon_disabled(&addon_id)
                && self.processes.stop_addon(&addon_id).unwrap_or(false)
            {
                stopped.push(addon_id);
            }
        }
        stopped
    }

    /// Called by `PolicyAuthority` watcher whenever effective policy changes.
    /// Immediately evicts & signals every connected peer disabled by `effective`,
    /// then broadcasts updated `sensory_gates` to remaining permitted peers.
    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        let disabled_peer_ids: Vec<u64> = self
            .peers
            .read()
            .values()
            .filter(|p| effective.is_addon_disabled(&p.addon_id()))
            .map(|p| p.peer_id)
            .collect();
        for peer_id in disabled_peer_ids {
            if let Some(peer) = self.evict_peer(peer_id) {
                let _ = peer.tx.try_send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Policy,
                    reason: Cow::Borrowed("add-on is disabled by policy"),
                })));
                peer.revoked.store(true, Ordering::Release);
                peer.shutdown.notify_one();
            }
        }
        let new_gates = sensory_gates(effective);
        let mut last = self.last_sensory_gates.lock();
        if *last != new_gates {
            *last = new_gates.clone();
            drop(last);
            self.publish("sensory_gates", new_gates);
        }
    }

    /// Publishes an ASR `voice.final` transcript strictly to the peer currently holding `ListenLease`.
    pub fn publish_voice_final(&self, text: &str, session: &str) -> bool {
        let Some(holder_peer_id) = self.listen.holder_peer_id() else {
            return false;
        };
        let peer = self.peers.read().get(&holder_peer_id).cloned();
        let Some(peer) = peer else {
            return false;
        };
        let frame = encode_addon_event(
            "voice.final",
            json!({
                "text": text,
                "session": session,
            }),
        );
        peer.tx.try_send(Message::Text(frame)).is_ok()
    }

    /// Returns aggregate `(hide_desktop_captions, hide_desktop_transcripts)` across all active peers.
    pub fn desktop_presentation_flags(&self) -> (bool, bool) {
        let peers = self.peers.read();
        let mut captions = false;
        let mut transcripts = false;
        for p in peers.values() {
            let s = p.subs.read();
            captions |= s.hide_desktop_captions;
            transcripts |= s.hide_desktop_transcripts;
        }
        (captions, transcripts)
    }

    /// Aggregates `hide_desktop_captions` / `hide_desktop_transcripts` across all active peers
    /// and emits `OutputEvent::PresentationState` onto `OutputBus`.
    fn sync_desktop_presentation_flags(&self) {
        let (hide_captions, hide_transcripts) = self.desktop_presentation_flags();
        if let Some(bus) = self.output_bus.read().clone() {
            bus.post(OutputEvent::PresentationState {
                payload: json!({
                    "hide_desktop_captions": hide_captions,
                    "hide_desktop_transcripts": hide_transcripts,
                }),
            });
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
        let num_chunks = pkt.pcm.chunks(16384).len();
        let needed_slots = 2 + num_chunks;
        let targets: Vec<Arc<PeerEntry>> = self
            .peers
            .read()
            .values()
            .filter(|p| {
                let sub = p.subs.read();
                let wants = sub.audio || sub.audio_owner;
                wants && (pkt.session.is_empty() || p.session() == pkt.session)
            })
            .cloned()
            .collect();
        if targets.is_empty() {
            return (0, false);
        }
        let audio_cue = analyze_pcm16_cue(pkt.pcm, pkt.channels);
        let expression = pkt.expression.clone().unwrap_or_default();
        let spatial = pkt
            .meta
            .clone()
            .unwrap_or_else(|| SpatialAudioMeta::from_context(pkt.channels, None));
        let mut sent = 0usize;
        let mut last_stream_id: Option<u64> = None;
        let mut mute_local = false;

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
            let start_msg = encode_binary_control("binary.start", start_body);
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
                    .try_send(Message::Text(encode_binary_control("binary.end", end_body)))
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
                    "addon",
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
                let frame = encode_binary_control(
                    "binary.cancel",
                    json!({ "stream_id": sid, "turn_id": turn_id }),
                );
                for peer in &peers {
                    let wants = {
                        let sub = peer.subs.read();
                        sub.audio || sub.audio_owner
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
        let sink = self.inbound_sink.read().clone();
        let char_info = sink.as_ref().and_then(|s| s.character_info_snapshot());
        let ui_lang = char_info
            .as_ref()
            .and_then(|c| c.get("ui_lang"))
            .cloned()
            .unwrap_or_else(|| json!(wife_i18n::global().his().lang().code()));
        let tts_ready = sink.as_ref().is_some_and(|s| s.tts_ready());
        let llm_ready = sink.as_ref().is_some_and(|s| s.llm_ready());
        let awake = sink.is_some();
        json!({
            "type": "ready",
            "protocol_version": ADDON_PROTOCOL_VERSION,
            "tts_ready": tts_ready,
            "llm_ready": llm_ready,
            "awake": awake,
            "character": char_info.as_ref().and_then(|c| c.get("character").or_else(|| c.get("id"))).cloned().unwrap_or(Value::Null),
            "name": char_info.as_ref().and_then(|c| c.get("name")).cloned().unwrap_or(Value::Null),
            "her_lang": char_info.as_ref().and_then(|c| c.get("her_lang")).cloned().unwrap_or(Value::Null),
            "ui_lang": ui_lang,
            "sensory_gates": sensory_gates(&self.policy.snapshot()),
        })
    }

    fn apply_hello_fields(&self, peer: &Arc<PeerEntry>, src: &Value) {
        if let Some(sess) = src.get("session").and_then(Value::as_str) {
            let clean = truncate_chars(sess, PROTOCOL_MAX_IDENTIFIER_CHARS);
            if !clean.is_empty() {
                peer.set_session(clean);
            }
        }
        if let Some(topics) = src.get("topics").and_then(Value::as_array) {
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
            if path != ADDON_WS_PATH {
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
        let mut initial_hello_req_id: Option<String> = None;

        let initial_addon_id = if let Some(id) = pre_id {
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
                // Strictly require v2 `protocol_version: 2` and reject legacy `version`.
                if parsed.get("version").is_some() || body.get("version").is_some() {
                    let _ = ws_tx
                        .send(Message::Close(Some(CloseFrame {
                            code: CloseCode::Policy,
                            reason: Cow::Borrowed("legacy v1 version field rejected; use protocol_version: 2"),
                        })))
                        .await;
                    return Ok(());
                }
                let ver = parsed
                    .get("protocol_version")
                    .or_else(|| body.get("protocol_version"))
                    .and_then(Value::as_u64);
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
                if ver != Some(ADDON_PROTOCOL_VERSION as u64) || !is_valid_addon_id(aid) {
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
                initial_hello_req_id = parsed
                    .get("id")
                    .and_then(|v| {
                        v.as_str()
                            .map(String::from)
                            .or_else(|| (!v.is_null()).then(|| v.to_string()))
                    })
                    .filter(|s| !s.is_empty());
                initial_hello_payload = Some(body.clone());
                aid.to_string()
            } else if !self.auth.is_auth_required() {
                first_pending = Some(txt);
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

        // Strictly enforce addon policy BEFORE sending any `ready` frame or `hello` response.
        if self.effective_policy().is_addon_disabled(&initial_addon_id) {
            let _ = ws_tx
                .send(Message::Close(Some(CloseFrame {
                    code: CloseCode::Policy,
                    reason: Cow::Borrowed("add-on is disabled by policy"),
                })))
                .await;
            return Ok(());
        }

        let ready = self.ready_frame_payload();
        ws_tx.send(Message::Text(ready.to_string())).await?;
        if let Some(ref req_id) = initial_hello_req_id {
            ws_tx
                .send(Message::Text(encode_addon_response(req_id, true, ready)))
                .await?;
        }

        let (tx, mut rx) = mpsc::channel::<Message>(PEER_OUTBOX_CAP);
        let peer_id = self.next_peer_id.fetch_add(1, Ordering::Relaxed);
        let default_events: HashSet<String> = [
            "reply.delta".to_string(),
            "reply.final".to_string(),
            "message".to_string(),
        ]
        .into_iter()
        .collect();
        let peer = Arc::new(PeerEntry {
            peer_id,
            addon_id: RwLock::new(initial_addon_id),
            session: RwLock::new(format!("sess-{peer_id}")),
            authenticated: AtomicBool::new(true),
            revoked: AtomicBool::new(false),
            shutdown: Arc::new(Notify::new()),
            tx,
            subs: RwLock::new(PeerSubscription {
                events: default_events,
                wants_all: true,
                ..PeerSubscription::default()
            }),
            pending_uploads: Mutex::new(HashMap::new()),
        });
        if let Some(ref hello_body) = initial_hello_payload {
            self.apply_hello_fields(&peer, hello_body);
        }
        self.peers.write().insert(peer_id, Arc::clone(&peer));

        let writer = tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                let is_close = matches!(msg, Message::Close(_));
                if ws_tx.send(msg).await.is_err() || is_close {
                    break;
                }
            }
        });

        if let Some(txt) = first_pending {
            self.handle_text_frame(&peer, &txt);
        }

        loop {
            if peer.revoked.load(Ordering::Acquire)
                || self.effective_policy().is_addon_disabled(&peer.addon_id())
            {
                break;
            }
            let next_msg = tokio::select! {
                biased;
                _ = peer.shutdown.notified() => {
                    if peer.revoked.load(Ordering::Acquire)
                        || self.effective_policy().is_addon_disabled(&peer.addon_id())
                    {
                        break;
                    }
                    continue;
                }
                msg = ws_rx.next() => msg,
            };
            let Some(Ok(msg)) = next_msg else {
                break;
            };
            let aid = peer.addon_id();
            if peer.revoked.load(Ordering::Acquire)
                || self.effective_policy().is_addon_disabled(&aid)
            {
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

        let _ = self.evict_peer(peer_id);
        drop(peer);
        let mut writer = writer;
        if tokio::time::timeout(Duration::from_millis(50), &mut writer)
            .await
            .is_err()
        {
            writer.abort();
        }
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
        matches!(method, "turn.submit" | "stt" | "see")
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
        if !self.policy.snapshot().preferences.voice_reply_enabled {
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
                    let start = encode_binary_control(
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
                    let end = encode_binary_control("binary.end", json!({ "stream_id": sid }));
                    let _ = peer_c.tx.send(Message::Text(end)).await;
                }
                Err((499, msg)) => {
                    if !peer_c.tx.is_closed() {
                        let cancel_ev = encode_binary_control(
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
            let addon_id = peer.addon_id();
            tracing::warn!(
                peer_id = peer.peer_id,
                %addon_id,
                bytes = bin.len(),
                "rejected malformed binary frame shorter than 8-byte stream header on /v2/addon"
            );
            let err_frame = json!({
                "type": "error",
                "code": 400,
                "error": "invalid_binary_frame",
                "message": "binary frame must include an 8-byte stream_id header",
            })
            .to_string();
            let _ = peer.tx.try_send(Message::Text(err_frame));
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
                let addon_id = peer.addon_id();
                tracing::warn!(
                    peer_id = peer.peer_id,
                    %addon_id,
                    stream_id,
                    bytes = chunk.len(),
                    "rejected untrusted non-upload binary frame on /v2/addon"
                );
                let err_frame = json!({
                    "type": "error",
                    "code": 400,
                    "stream_id": stream_id,
                    "error": "unexpected_binary_frame",
                    "message": "binary frames on /v2/addon require an active binary.start upload session",
                })
                .to_string();
                let _ = peer.tx.try_send(Message::Text(err_frame));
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
            authenticated: AtomicBool::new(true),
            revoked: AtomicBool::new(false),
            shutdown: Arc::new(Notify::new()),
            tx,
            subs: RwLock::new(PeerSubscription::default()),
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
        if body.get("context").is_some() || body.get("abilities").is_some() {
            return Err((
                400,
                "subscribe accepts output routing fields only; use state.set for context/abilities"
                    .into(),
            ));
        }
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
            sub.wants_all || sub.events.contains("presence") || sub.events.contains("*")
        };
        self.sync_desktop_presentation_flags();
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

    fn handle_rpc(
        &self,
        peer: &Arc<PeerEntry>,
        event: &str,
        body: &Value,
        upload: Option<Vec<u8>>,
    ) -> std::result::Result<Value, (u16, String)> {
        let current_aid = peer.addon_id();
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
                if self.effective_policy().is_addon_disabled(&requested_aid) {
                    return Err((403, "add-on is disabled by policy".into()));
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
                let tts_ready = sink.as_ref().is_some_and(|s| s.tts_ready());
                let llm_ready = sink.as_ref().is_some_and(|s| s.llm_ready());
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("ok".into(), json!(true));
                    obj.insert("protocol_version".into(), json!(ADDON_PROTOCOL_VERSION));
                    obj.insert("tts_ready".into(), json!(tts_ready));
                    obj.insert("llm_ready".into(), json!(llm_ready));
                    obj.insert("awake".into(), json!(sink.is_some()));
                    obj.entry("character").or_insert(Value::Null);
                    obj.entry("name").or_insert(Value::Null);
                    obj.entry("her_lang").or_insert(Value::Null);
                    obj.entry("avatar_id").or_insert_with(|| json!(""));
                    obj.entry("ui_lang")
                        .or_insert_with(|| json!(wife_i18n::global().his().lang().code()));
                    obj.insert("expression".into(), json!(expr));
                    obj.insert(
                        "sensory_gates".into(),
                        sensory_gates(&self.policy.snapshot()),
                    );
                }
                Ok(res)
            }
            "state.set" => {
                let sink = self.require_sink("state.set")?;
                sink.on_addon_state(&current_aid, body);
                Ok(json!({ "ok": true }))
            }
            "event.emit" => {
                let sink = self.require_sink("event.emit")?;
                let events = body
                    .get("events")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                sink.on_addon_events(&current_aid, &events, &Value::Null)
            }
            "action.report" => {
                let sink = self.require_sink("action.report")?;
                sink.on_action_result(&current_aid, body)
            }
            "turn.submit" => {
                let sink = self.require_sink("turn.submit")?;
                let mut merged = body.clone();
                if let Some(obj) = merged.as_object_mut() {
                    if !obj.contains_key("session") {
                        obj.insert("session".into(), json!(peer.session()));
                    }
                }
                sink.on_addon_turn(&current_aid, &merged)
            }
            "voice.bank" => {
                let sink = self.require_sink("voice.bank")?;
                sink.on_voice_bank(&current_aid, body)
            }
            "audio.result" => {
                let turn_id = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
                let stream_id = body.get("stream_id").and_then(Value::as_u64);
                let played = body.get("played").and_then(Value::as_bool).unwrap_or(false);
                let samples = body.get("samples").and_then(Value::as_u64).unwrap_or(0);
                let is_final = body.get("final").and_then(Value::as_bool).unwrap_or(true);
                if turn_id > 0 {
                    let settlement = self.relay_playback.record_result(RemoteRelayResult {
                        turn_id,
                        stream_id,
                        played,
                        samples,
                        is_final,
                    });
                    if settlement.all_finalized {
                        self.stream_turns.lock().retain(|_, (t, _)| *t != turn_id);
                    }
                }
                if let Some(sink) = self.inbound_sink.read().clone() {
                    sink.on_audio_result(&current_aid, body)
                } else {
                    Ok(json!({ "ok": true }))
                }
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
            "stt" => {
                if !self.effective_policy().preferences.mic_enabled {
                    return Err((403, "mic_disabled".into()));
                }
                let bytes = upload.unwrap_or_default();
                if bytes.is_empty() {
                    return Err((400, "empty audio".into()));
                }
                let sink = self.require_sink("stt")?;
                sink.on_stt(&current_aid, bytes, body)
            }
            "see" => {
                if !self.policy.snapshot().preferences.sees_screen {
                    return Err((403, "screen_vision_disabled_by_policy".into()));
                }
                let bytes = upload.unwrap_or_default();
                if bytes.is_empty() {
                    return Err((400, "empty image".into()));
                }
                let sink = self.require_sink("see")?;
                sink.on_see(&current_aid, bytes, body)
            }
            "subscribe" => self.handle_subscribe(peer, body),
            "listen" => self.handle_listen(peer, body),
            "tools.register" => self.actions.register(peer.peer_id, &current_aid, body),
            "tools.result" => self.actions.complete_result(peer.peer_id, body),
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
            "turn.cancel" => {
                let sink = self.require_sink("turn_cancel")?;
                let turn_id = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
                let cancelled = sink.cancel_turn(turn_id);
                Ok(json!({ "ok": true, "cancelled": cancelled }))
            }
            other => Err((404, format!("unknown rpc method: {other}"))),
        }
    }
}

impl DownlinkAudioTransport for AddonApiServer {
    fn forward_sleep_pcm(&self, _sample_rate: u32, _channels: u16, _pcm: &[u8]) -> bool {
        false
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

    fn finish_sleep(&self) {}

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
    let policy = server.effective_policy();
    server
        .processes()
        .start_background_addons(&discovered.addons, &policy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_tungstenite::connect_async;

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
            "protocol_version": ADDON_PROTOCOL_VERSION,
            "addon_id": addon_id,
            "token": token,
            "session": "phone-sess-1",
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
    async fn tools_register_dispatch_and_tools_result_round_trip() {
        let server = Arc::new(AddonApiServer::with_policy_authority(
            0,
            "loop-tok",
            Arc::new(PolicyAuthority::default()),
        ));
        server
            .auth()
            .register_addon_token("mc-maid", "maid-secret")
            .unwrap();
        let addr = server.start().await.expect("bind");

        let (mut ws, ready) = ws_connect_hello(addr, "mc-maid", "maid-secret").await;
        assert_eq!(ready["type"], "ready");
        assert_eq!(ready["protocol_version"], 2);
        assert!(ready.get("version").is_none());
        assert_eq!(ready["sensory_gates"]["addons_acting_allowed"], true);

        // subscribe MUST reject legacy context/abilities with 400
        let bad_sub = ws_request(&mut ws, "sub-bad", "subscribe", json!({"context": {}})).await;
        assert_eq!(bad_sub["ok"], false);
        assert_eq!(bad_sub["body"]["status"], 400);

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
            if v.get("type").and_then(Value::as_str) == Some("event")
                && v.get("event").and_then(Value::as_str) == Some("tool.call")
            {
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
        let server = Arc::new(AddonApiServer::new(port, "tok"));
        assert!(
            server.start().await.is_err(),
            "start() must fail fast when TCP port is already in use"
        );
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

    #[tokio::test]
    async fn stt_rpc_fails_closed_with_403_when_mic_disabled() {
        let mut hw = wife_mind::policy::HardwareMasterPolicy::default();
        hw.microphone_enabled = false;
        let policy = Arc::new(PolicyAuthority::new(hw, Default::default()));
        let server = Arc::new(AddonApiServer::with_policy_authority(
            0,
            "loop-tok",
            policy,
        ));
        server
            .auth()
            .register_addon_token("mc-maid", "maid-secret")
            .unwrap();
        let addr = server.start().await.expect("bind");

        let (mut ws, _ready) = ws_connect_hello(addr, "mc-maid", "maid-secret").await;
        let resp = ws_request(&mut ws, "stt-denied", "stt", json!({})).await;
        assert_eq!(resp["ok"], false);
        assert_eq!(resp["body"]["status"], 403);
        assert_eq!(resp["body"]["error"], "mic_disabled");

        server.stop();
    }
}
