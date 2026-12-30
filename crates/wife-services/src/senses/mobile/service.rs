//! In-process pure-Rust mobile bridge service (`wife-mobile` + native WASAPI loopback capture).
//!
//! Strictly Layer 2a: ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`, ZERO Python
//! subprocesses, ZERO `ctrl.json` / `wife-binding.json` polling.

use crate::drivers::wasapi_in::{
    AudioCaptureSource, LoopbackConfig, LoopbackMode, ProcessLoopbackCapture,
};
use crate::senses::inbound::{InboundSenseSink, MobileAudioUplinkChunk};
use crate::senses::mobile::{MobileSense, DEFAULT_MOBILE_HEARTBEAT_TTL_SECS};
use anyhow::{anyhow, bail, Result};
use parking_lot::RwLock;
use serde_json::{json, Value};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use wife_mind::policy::PolicyAuthority;
use wife_mobile::relay::{RelayBoxFuture, RelayLeaseRequest};
use wife_mobile::{
    CameraFrameInput, HostStateSnapshot, MobileBridgeConfig, MobileBridgeHandle,
    MobileBridgeService, MobileHostSink, PlaybackResult, RelayAudioSource, RelayCaptureFactory,
    SttResult, UserMessageInput, UserMessageReply,
};

const RELAY_SAMPLE_RATE: u32 = 48_000;
const RELAY_CHANNELS: u16 = 2;
const RELAY_SILENCE_HEARTBEAT_MS: u64 = 15;
const SHUTDOWN_WAIT_TIMEOUT_SECS: u64 = 2;
const MOBILE_CHANNEL_NAME: &str = "wife-mobile";
const SLEEP_STREAM_ID_BIT: u64 = 1u64 << 62;

fn service_unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn peer_id_from_session_hex(session_hex: &str) -> u64 {
    let mut h = DefaultHasher::new();
    session_hex.hash(&mut h);
    h.finish()
}

fn filter_telemetry_by_policy(
    kind: &str,
    payload: &Value,
    prefs: &wife_mind::policy::PreferencePolicy,
) -> Option<Value> {
    match kind {
        "biometrics" => prefs.heart_rate_enabled.then(|| payload.clone()),
        "health" => {
            let obj = payload.as_object()?;
            let mut out = serde_json::Map::new();
            for meta in ["ts", "timestamp"] {
                if let Some(v) = obj.get(meta) {
                    out.insert(meta.to_owned(), v.clone());
                }
            }
            let mut kept_sections = 0usize;
            if prefs.health_sleep_enabled {
                for key in ["sleep", "activity", "workout", "audio_exposure"] {
                    if let Some(v) = obj.get(key) {
                        out.insert(key.to_owned(), v.clone());
                        kept_sections += 1;
                    }
                }
            }
            if prefs.heart_rate_enabled {
                if let Some(v) = obj.get("vitals") {
                    out.insert("vitals".to_owned(), v.clone());
                    kept_sections += 1;
                }
            }
            (kept_sections > 0).then_some(Value::Object(out))
        }
        "motion" | "head" => prefs.motion_activity_enabled.then(|| payload.clone()),
        "location" => prefs.location_enabled.then(|| payload.clone()),
        "device" => {
            if !prefs.device_state_enabled {
                return None;
            }
            let mut obj = payload.as_object()?.clone();
            if !prefs.motion_activity_enabled {
                obj.remove("head_pose");
            }
            let has_data = obj.keys().any(|k| k != "ts" && k != "timestamp");
            has_data.then_some(Value::Object(obj))
        }
        "life_state" => {
            let obj = payload.as_object()?;
            let mut out = serde_json::Map::new();
            for meta in ["ts", "timestamp"] {
                if let Some(v) = obj.get(meta) {
                    out.insert(meta.to_owned(), v.clone());
                }
            }
            let mut kept_sections = 0usize;
            if prefs.motion_activity_enabled {
                for key in ["motion", "head"] {
                    if let Some(v) = obj.get(key) {
                        out.insert(key.to_owned(), v.clone());
                        kept_sections += 1;
                    }
                }
            }
            if prefs.device_state_enabled {
                if let Some(dev_val) = obj.get("device") {
                    if let Some(dev_obj) = dev_val.as_object() {
                        let mut dev_clean = dev_obj.clone();
                        if !prefs.motion_activity_enabled {
                            dev_clean.remove("head_pose");
                        }
                        if !dev_clean.is_empty() {
                            out.insert("device".to_owned(), Value::Object(dev_clean));
                            kept_sections += 1;
                        }
                    }
                }
                for key in ["network", "ble_returned_room"] {
                    if let Some(v) = obj.get(key) {
                        out.insert(key.to_owned(), v.clone());
                        kept_sections += 1;
                    }
                }
            }
            if prefs.location_enabled {
                if let Some(v) = obj.get("location") {
                    out.insert("location".to_owned(), v.clone());
                    kept_sections += 1;
                }
            }
            (kept_sections > 0).then_some(Value::Object(out))
        }
        _ => None,
    }
}

/// Transport admission policy for mobile audio relay leases (honors non-USB transports,
/// ZERO USB-only hardcode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MobileRelayPolicy {
    pub allow_usb: bool,
    pub allow_wifi: bool,
    pub allow_bluetooth: bool,
    pub allow_cellular: bool,
}

impl Default for MobileRelayPolicy {
    fn default() -> Self {
        Self {
            allow_usb: true,
            allow_wifi: true,
            allow_bluetooth: true,
            allow_cellular: false,
        }
    }
}

impl MobileRelayPolicy {
    pub fn allows(&self, network: &str, metered: bool) -> bool {
        let net = network.trim().to_ascii_lowercase();
        if metered && !self.allow_cellular {
            return false;
        }
        match net.as_str() {
            "usb" => self.allow_usb,
            "wifi" | "lan" | "wireless" => self.allow_wifi,
            "bluetooth" | "ble" | "bt" => self.allow_bluetooth,
            "cellular" | "wwan" | "4g" | "5g" => self.allow_cellular,
            "" => self.allow_usb || self.allow_wifi,
            _ => self.allow_wifi && !metered,
        }
    }
}

/// Metadata required to build a versioned `HostStateSnapshot` pushed to paired phones.
#[derive(Debug, Clone, Default)]
pub struct HostSnapshotMeta {
    pub name: String,
    pub character: String,
    pub session_epoch: u64,
    pub awake: bool,
    pub away: bool,
    pub avatar_id: String,
    pub avatar_jpeg_b64: Option<String>,
    pub sleep_supported: bool,
    pub her_lang: String,
    pub ui_lang: String,
}

/// Direct in-process `MobileHostSink` backed by `Arc<RwLock<Option<Arc<dyn InboundSenseSink>>>>`,
/// `MobileSense` (`SharedListenerHeadPose`), `PolicyAuthority`, and `MobileRelayPolicy`.
/// Eliminates 100% of localhost WebSocket loopback hops for mobile voice/camera/telemetry/chat.
pub struct DirectMobileHostSink {
    inbound: Arc<RwLock<Option<Arc<dyn InboundSenseSink>>>>,
    mobile_sense: RwLock<Option<Arc<MobileSense>>>,
    policy: RwLock<Option<Arc<PolicyAuthority>>>,
    relay_policy: RwLock<MobileRelayPolicy>,
    bridge_handle: RwLock<Option<MobileBridgeHandle>>,
    last_meta: RwLock<HostSnapshotMeta>,
    connected_peers: RwLock<HashSet<u64>>,
}

impl Default for DirectMobileHostSink {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectMobileHostSink {
    pub fn new() -> Self {
        Self {
            inbound: Arc::new(RwLock::new(None)),
            mobile_sense: RwLock::new(None),
            policy: RwLock::new(None),
            relay_policy: RwLock::new(MobileRelayPolicy::default()),
            bridge_handle: RwLock::new(None),
            last_meta: RwLock::new(HostSnapshotMeta::default()),
            connected_peers: RwLock::new(HashSet::new()),
        }
    }

    pub fn inbound_slot(&self) -> Arc<RwLock<Option<Arc<dyn InboundSenseSink>>>> {
        Arc::clone(&self.inbound)
    }

    pub fn bind_session(
        &self,
        inbound: Option<Arc<dyn InboundSenseSink>>,
        mobile_sense: Option<Arc<MobileSense>>,
        policy: Option<Arc<PolicyAuthority>>,
    ) {
        let has_peers = !self.connected_peers.read().is_empty();
        if let Some(ref sense) = mobile_sense {
            if has_peers {
                sense.set_peer_connected(true);
            }
        }
        *self.inbound.write() = inbound;
        *self.mobile_sense.write() = mobile_sense;
        *self.policy.write() = policy;
    }

    pub fn clear_session(&self) {
        *self.inbound.write() = None;
        *self.mobile_sense.write() = None;
        *self.policy.write() = None;
    }

    pub fn set_relay_policy(&self, policy: MobileRelayPolicy) {
        *self.relay_policy.write() = policy;
    }

    pub fn relay_policy(&self) -> MobileRelayPolicy {
        *self.relay_policy.read()
    }

    pub fn bind_bridge_handle(&self, handle: MobileBridgeHandle) {
        *self.bridge_handle.write() = Some(handle);
    }

    pub fn clear_bridge_handle(&self) {
        *self.bridge_handle.write() = None;
    }

    pub fn build_host_snapshot(&self, meta: &HostSnapshotMeta) -> HostStateSnapshot {
        let (policy_version, sensory_gates, ui_lang) = if let Some(ref pol) = *self.policy.read() {
            let eff = pol.snapshot();
            (
                eff.version,
                eff.to_sensory_gates_map().into_iter().collect(),
                eff.hardware.ui_language.code().to_owned(),
            )
        } else {
            let fallback_lang = if meta.ui_lang.is_empty() {
                wife_i18n::global().his().lang().code().to_owned()
            } else {
                meta.ui_lang.clone()
            };
            (0, HostStateSnapshot::default().sensory_gates, fallback_lang)
        };
        HostStateSnapshot {
            name: meta.name.clone(),
            character: meta.character.clone(),
            session_epoch: meta.session_epoch,
            policy_version,
            awake: meta.awake,
            away: meta.away,
            avatar_id: meta.avatar_id.clone(),
            avatar_jpeg_b64: meta.avatar_jpeg_b64.clone(),
            sleep_supported: meta.sleep_supported,
            sensory_gates,
            her_lang: if meta.her_lang.is_empty() {
                "ja".to_owned()
            } else {
                meta.her_lang.clone()
            },
            ui_lang,
        }
    }

    /// Push a fresh versioned `HostStateSnapshot` to all connected phones immediately.
    pub fn push_host_state(&self, meta: HostSnapshotMeta) -> HostStateSnapshot {
        let snap = self.build_host_snapshot(&meta);
        let mut stored = meta;
        stored.ui_lang = snap.ui_lang.clone();
        *self.last_meta.write() = stored;
        if let Some(ref handle) = *self.bridge_handle.read() {
            handle.push_host_state(snap.clone());
        }
        snap
    }

    /// Re-build and broadcast the latest `HostStateSnapshot` whenever `PolicyAuthority` changes.
    pub fn notify_policy_changed(&self) -> HostStateSnapshot {
        let meta = self.last_meta.read().clone();
        self.push_host_state(meta)
    }

    /// Mark a paired mobile peer connected and activate `sense.mobile` health.
    pub fn on_peer_connected(&self, session_hex: &str) {
        let peer_id = peer_id_from_session_hex(session_hex);
        self.connected_peers.write().insert(peer_id);
        if let Some(ref sense) = *self.mobile_sense.read() {
            sense.set_peer_connected(true);
        }
    }

    /// Cleanly clear mobile slots and mobile camera frames on peer disconnect (preserving desktop frames).
    pub fn on_peer_disconnected(&self, session_hex: &str) {
        let peer_id = peer_id_from_session_hex(session_hex);
        let remaining = {
            let mut peers = self.connected_peers.write();
            peers.remove(&peer_id);
            !peers.is_empty()
        };
        if let Some(ref sense) = *self.mobile_sense.read() {
            if remaining {
                sense.clear_peer_frames(peer_id);
            } else {
                sense.on_peer_disconnected(peer_id);
            }
        }
        if let Some(ref sink) = *self.inbound.read() {
            sink.on_mobile_peer_disconnected(peer_id);
        }
    }

    /// Forward mobile playback completion/cancellation receipts to `InboundSenseSink::on_audio_result`.
    pub fn on_playback_result(&self, result: PlaybackResult) {
        if result.stream_id == 0 || result.stream_id >= SLEEP_STREAM_ID_BIT {
            return;
        }
        if let Some(ref sink) = *self.inbound.read() {
            let body = json!({
                "turn_id": result.stream_id as i64,
                "played": result.whole,
                "samples": result.sample,
                "final": result.is_final,
            });
            let _ = sink.on_audio_result(MOBILE_CHANNEL_NAME, &body);
        }
    }

    /// Expire stale mobile telemetry slots past `DEFAULT_MOBILE_HEARTBEAT_TTL_SECS`.
    pub fn expire_stale_slots(&self, now: f64) -> bool {
        self.mobile_sense
            .read()
            .as_ref()
            .is_some_and(|s| s.expire_stale_slots(now, DEFAULT_MOBILE_HEARTBEAT_TTL_SECS))
    }

    fn require_inbound(&self) -> Result<Arc<dyn InboundSenseSink>> {
        self.inbound
            .read()
            .clone()
            .ok_or_else(|| anyhow!("mobile host session unavailable"))
    }
}

impl MobileHostSink for DirectMobileHostSink {
    fn on_user_message<'a>(
        &'a self,
        input: UserMessageInput,
    ) -> RelayBoxFuture<'a, Result<UserMessageReply>> {
        Box::pin(async move {
            let sink = self.require_inbound()?;
            let mut body = json!({
                "session": input.session_hex,
                "msg_id": input.msg_id,
                "character": input.character,
                "input_type": input.input_type,
                "text": input.text,
                "present": input.present,
                "voice": input.wants_voice,
                "verified_mobile": true,
            });
            if let Some(ts) = input.timestamp_ms {
                body["timestamp_ms"] = Value::from(ts);
            }
            let res = if let Some(jpeg) = input.jpeg {
                tokio::task::spawn_blocking(move || {
                    sink.on_mobile_photo(MOBILE_CHANNEL_NAME, jpeg, &body)
                })
                .await
                .map_err(|e| anyhow!("mobile photo task panicked: {e}"))?
            } else {
                tokio::task::spawn_blocking(move || sink.on_user_message(MOBILE_CHANNEL_NAME, &body))
                    .await
                    .map_err(|e| anyhow!("mobile message task panicked: {e}"))?
            };
            let val = res.map_err(|(code, msg)| anyhow!("mobile turn failed ({code}): {msg}"))?;
            Ok(UserMessageReply {
                accepted: val.get("accepted").and_then(Value::as_bool).unwrap_or(true),
                turn_id: val.get("turn_id").and_then(Value::as_i64),
                reply: val
                    .get("reply")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                emotion: val
                    .get("emotion")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                voice_allowed: val
                    .get("voice_allowed")
                    .and_then(Value::as_bool)
                    .unwrap_or(input.wants_voice),
                cancelled: val.get("cancelled").and_then(Value::as_bool).unwrap_or(false),
                sleep_active: val.get("sleep_active").and_then(Value::as_bool),
            })
        })
    }

    fn on_stt<'a>(
        &'a self,
        session_hex: String,
        character: String,
        wav_bytes: Vec<u8>,
    ) -> RelayBoxFuture<'a, Result<SttResult>> {
        Box::pin(async move {
            let mic_allowed = self
                .policy
                .read()
                .as_ref()
                .is_some_and(|pol| pol.snapshot().preferences.mic_enabled);
            if !mic_allowed {
                bail!("mobile stt blocked: mic disabled or policy unbound");
            }
            let sink = self.require_inbound()?;
            let body = json!({
                "session": session_hex,
                "character": character,
                "verified_mobile": true,
            });
            let res = tokio::task::spawn_blocking(move || {
                sink.on_stt(MOBILE_CHANNEL_NAME, wav_bytes, &body)
            })
            .await
            .map_err(|e| anyhow!("mobile stt task panicked: {e}"))?
            .map_err(|(code, msg)| anyhow!("mobile stt failed ({code}): {msg}"))?;
            Ok(SttResult {
                master: res.get("master").and_then(Value::as_bool).unwrap_or(true),
                text: res
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                reason: res
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            })
        })
    }

    fn on_camera_frame<'a>(
        &'a self,
        frame: CameraFrameInput,
    ) -> RelayBoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let allowed = self
                .policy
                .read()
                .as_ref()
                .is_some_and(|pol| pol.snapshot().preferences.camera_enabled);
            if !allowed {
                return Ok(());
            }
            let sink = self.require_inbound()?;
            let peer_id = peer_id_from_session_hex(&frame.session_hex);
            let body = json!({
                "session": frame.session_hex,
                "peer_id": peer_id,
                "character": frame.character,
                "timestamp": frame.ts_secs,
                "trigger": frame.trigger,
                "facing": frame.facing,
            });
            tokio::task::spawn_blocking(move || sink.on_mobile_camera_frame(frame.jpeg, &body))
                .await
                .map_err(|e| anyhow!("mobile camera task panicked: {e}"))?
                .map_err(|(code, msg)| anyhow!("mobile camera failed ({code}): {msg}"))?;
            Ok(())
        })
    }

    fn on_call_audio_uplink(&self, session_hex: &str, stream_id: u32, pcm_16k_mono_le: Vec<u8>) {
        // Fail closed on non-empty PCM frames whenever mic_enabled is false or policy is unbound;
        // always permit 0-byte EOF teardown so active streams close cleanly.
        if !pcm_16k_mono_le.is_empty() {
            let mic_allowed = self
                .policy
                .read()
                .as_ref()
                .is_some_and(|pol| pol.snapshot().preferences.mic_enabled);
            if !mic_allowed {
                return;
            }
        }
        if let Some(ref sink) = *self.inbound.read() {
            sink.on_mobile_audio_uplink(MobileAudioUplinkChunk {
                peer_id: peer_id_from_session_hex(session_hex),
                stream_id: stream_id as u64,
                addon_id: MOBILE_CHANNEL_NAME.to_owned(),
                session: session_hex.to_owned(),
                pcm: pcm_16k_mono_le,
            });
        }
    }

    fn on_telemetry(
        &self,
        _session_hex: String,
        kind: &'static str,
        payload: Value,
    ) -> RelayBoxFuture<'_, Result<Value>> {
        Box::pin(async move {
            let Some(pol) = self.policy.read().clone() else {
                return Ok(json!({ "ok": false, "accepted": false, "reason": "policy_unbound" }));
            };
            let Some(sense) = self.mobile_sense.read().clone() else {
                return Ok(json!({ "ok": false, "accepted": false, "reason": "session_unavailable" }));
            };
            let eff = pol.snapshot();
            let prefs = &eff.preferences;
            let filtered = match filter_telemetry_by_policy(kind, &payload, prefs) {
                Some(v) => v,
                None => {
                    return Ok(json!({
                        "ok": false,
                        "accepted": false,
                        "reason": "policy_disabled",
                    }));
                }
            };
            let now = service_unix_now();
            let _ = sense.ingest_telemetry_json(kind, &filtered, now);
            let mut resp = json!({ "ok": true, "accepted": true });
            if kind == "health" {
                if let Some(nk) = filtered
                    .get("sleep")
                    .and_then(|s| s.get("night_key"))
                    .and_then(Value::as_str)
                {
                    resp["sleep_accepted"] = Value::from(nk);
                }
            }
            Ok(resp)
        })
    }

    fn on_head_pose(
        &self,
        _session_hex: String,
        yaw_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        ts_ms: u64,
    ) {
        let Some(pol) = self.policy.read().clone() else {
            return;
        };
        if !pol.snapshot().preferences.motion_activity_enabled {
            return;
        }
        if let Some(ref sense) = *self.mobile_sense.read() {
            let _ = sense.ingest(crate::senses::mobile::MobileTelemetryEvent::ListenerHeadPose {
                yaw_deg,
                pitch_deg,
                roll_deg,
                at_ms: ts_ms,
            });
        }
    }

    fn on_sleep_toggle<'a>(
        &'a self,
        session_hex: String,
        on: bool,
    ) -> RelayBoxFuture<'a, Result<Value>> {
        Box::pin(async move {
            if let Some(ref sink) = *self.inbound.read() {
                sink.sync_mobile_sleep(&session_hex, on);
            }
            Ok(json!({ "ok": true, "active": on }))
        })
    }

    fn on_relay_lease<'a>(&'a self, req: RelayLeaseRequest) -> RelayBoxFuture<'a, Result<bool>> {
        Box::pin(async move {
            if !req.ready {
                return Ok(true);
            }
            let relay_pol = *self.relay_policy.read();
            Ok(relay_pol.allows(&req.network, req.metered))
        })
    }

    fn on_tts_request<'a>(
        &'a self,
        text: String,
        emotion: Option<String>,
        turn_id: Option<i64>,
    ) -> RelayBoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move {
            let sink = self.require_inbound()?;
            let body = json!({
                "text": text,
                "emotion": emotion,
                "turn_id": turn_id,
            });
            tokio::task::spawn_blocking(move || sink.on_tts(MOBILE_CHANNEL_NAME, &body))
                .await
                .map_err(|e| anyhow!("mobile tts task panicked: {e}"))?
                .map_err(|(code, msg)| anyhow!("mobile tts failed ({code}): {msg}"))
        })
    }

    fn on_peer_connected(&self, session_hex: &str) {
        DirectMobileHostSink::on_peer_connected(self, session_hex);
    }

    fn on_peer_disconnected(&self, session_hex: &str) {
        DirectMobileHostSink::on_peer_disconnected(self, session_hex);
    }

    fn on_playback_result(&self, result: PlaybackResult) {
        DirectMobileHostSink::on_playback_result(self, result);
    }
}

/// Direct in-process handle to the embedded `wife-mobile` bridge.
#[derive(Clone)]
pub struct MobileClient {
    handle: MobileBridgeHandle,
}

impl MobileClient {
    fn from_handle(handle: MobileBridgeHandle) -> Self {
        Self { handle }
    }

    pub fn handle(&self) -> &MobileBridgeHandle {
        &self.handle
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.handle.set_enabled(enabled);
    }

    pub async fn status(&self) -> Result<Value> {
        self.handle.status().await
    }

    pub async fn pair_begin(&self) -> Result<Value> {
        self.handle.pair_begin().await
    }

    pub async fn pair_cancel(&self) -> Result<Value> {
        self.handle.pair_cancel().await
    }

    pub async fn device_forget(&self, dev: &str) -> Result<Value> {
        self.handle.device_forget(dev).await
    }

    pub async fn device_here_uri(&self, dev: &str) -> Result<Value> {
        self.handle.device_here_uri(dev).await
    }

    pub async fn update_settings(&self, values: Value) -> Result<Value> {
        self.handle.update_settings(values).await
    }

    pub async fn set_pan_guard(&self, enabled: bool) -> Result<Value> {
        self.handle.set_pan_guard(enabled).await
    }

    pub async fn save_mail(&self, config: Value) -> Result<Value> {
        self.handle.save_mail(config).await
    }

    pub async fn clear_mail(&self) -> Result<Value> {
        self.handle.clear_mail().await
    }
}

/// Embedded pure-Rust mobile transport, discovery, and audio relay service.
pub struct MobileService {
    client: MobileClient,
    bridge: Arc<MobileBridgeService>,
    host_sink: Arc<dyn MobileHostSink>,
    stopped: AtomicBool,
    rt: tokio::runtime::Handle,
}

impl MobileService {
    pub fn start_with_sink(
        data_dir: PathBuf,
        link_port: Option<u16>,
        enabled: bool,
        sink: Arc<dyn MobileHostSink>,
        rt: tokio::runtime::Handle,
    ) -> Result<Self> {
        let capture: Arc<dyn RelayCaptureFactory> = Arc::new(WasapiRelayCaptureFactory);
        let cfg = MobileBridgeConfig {
            data_dir,
            link_port,
            local_dht: false,
            enabled,
        };
        let sink_for_start = Arc::clone(&sink);
        let (bridge, handle) = run_on_runtime(&rt, async move {
            MobileBridgeService::start(cfg, sink_for_start, Some(capture)).await
        })?;
        Ok(Self {
            client: MobileClient::from_handle(handle),
            bridge,
            host_sink: sink,
            stopped: AtomicBool::new(false),
            rt,
        })
    }

    /// Start `MobileService` directly with an in-process `DirectMobileHostSink` (ZERO localhost WS hop!)
    /// and bind the live `MobileBridgeHandle` into the sink for immediate `HostStateSnapshot` pushes.
    pub fn start_direct(
        data_dir: PathBuf,
        link_port: Option<u16>,
        enabled: bool,
        direct_sink: Arc<DirectMobileHostSink>,
        rt: tokio::runtime::Handle,
    ) -> Result<Self> {
        let svc = Self::start_with_sink(
            data_dir,
            link_port,
            enabled,
            Arc::clone(&direct_sink) as Arc<dyn MobileHostSink>,
            rt,
        )?;
        direct_sink.bind_bridge_handle(svc.client.handle().clone());
        Ok(svc)
    }

    pub fn push_host_state(&self, snapshot: HostStateSnapshot) {
        self.client.handle().push_host_state(snapshot);
    }

    pub fn client(&self) -> MobileClient {
        self.client.clone()
    }

    pub fn link_port(&self) -> u16 {
        self.bridge.link_port()
    }

    pub fn host_state_snapshot(&self) -> HostStateSnapshot {
        self.bridge.host_state_snapshot()
    }

    pub fn host_sink(&self) -> Arc<dyn MobileHostSink> {
        Arc::clone(&self.host_sink)
    }

    pub fn stop(&mut self) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        let handle = self.client.handle.clone();
        run_on_runtime(&self.rt, async move {
            let _ = tokio::time::timeout(
                Duration::from_secs(SHUTDOWN_WAIT_TIMEOUT_SECS),
                handle.shutdown_and_wait(),
            )
            .await;
        });
    }
}

impl Drop for MobileService {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_on_runtime<F, T>(rt: &tokio::runtime::Handle, fut: F) -> T
where
    F: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        let handle = rt.clone();
        thread::spawn(move || handle.block_on(fut))
            .join()
            .expect("mobile bridge runtime helper thread panicked")
    } else {
        rt.block_on(fut)
    }
}

// -----------------------------------------------------------------------------
// Native WASAPI Process-Loopback Capture Factory (48 kHz stereo s16le)
// -----------------------------------------------------------------------------

/// Opens native Windows WASAPI process-tree loopback excluding `Wife.exe` itself.
pub struct WasapiRelayCaptureFactory;

impl RelayCaptureFactory for WasapiRelayCaptureFactory {
    fn open_endpoint<'a>(
        &'a self,
        _endpoint_id: &'a str,
    ) -> RelayBoxFuture<'a, Result<Box<dyn RelayAudioSource>>> {
        Box::pin(async move {
            let source = tokio::task::spawn_blocking(WasapiRelayAudioSource::open)
                .await
                .map_err(|e| anyhow!("loopback capture opener panicked: {e}"))??;
            Ok(Box::new(source) as Box<dyn RelayAudioSource>)
        })
    }
}

struct WasapiRelayAudioSource {
    rx: mpsc::Receiver<Vec<u8>>,
    cancel: Arc<AtomicBool>,
    reader: Option<thread::JoinHandle<()>>,
    remainder: Vec<u8>,
}

impl WasapiRelayAudioSource {
    fn open() -> Result<Self> {
        let cfg = LoopbackConfig {
            mode: LoopbackMode::ExcludeProcessTree(std::process::id()),
            sample_rate: RELAY_SAMPLE_RATE,
            channels: RELAY_CHANNELS,
            activation_timeout_ms: 5_000,
        };
        // Open and drop ProcessLoopbackCapture on the exact same OS thread so COM
        // `CoInitializeEx` / `CoUninitialize` maintain strict thread affinity.
        Self::open_with_factory(move |cancel| ProcessLoopbackCapture::open_with_cancel(cfg, Some(cancel)))
    }

    fn open_with_factory<S, F>(open_capture: F) -> Result<Self>
    where
        S: AudioCaptureSource + 'static,
        F: FnOnce(Arc<AtomicBool>) -> Result<S> + Send + 'static,
    {
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel::<Vec<u8>>(64);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);
        let cancel_bg = Arc::clone(&cancel);
        let reader = thread::Builder::new()
            .name("mobile-wasapi-relay".into())
            .spawn(move || {
                let mut capture = match open_capture(Arc::clone(&cancel_bg)) {
                    Ok(cap) => {
                        let _ = ready_tx.send(Ok(()));
                        cap
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };
                while !cancel_bg.load(Ordering::Acquire) {
                    match capture.read_frame() {
                        Ok(Some(samples)) if !samples.is_empty() => {
                            let mut bytes = Vec::with_capacity(samples.len() * 2);
                            for s in samples {
                                bytes.extend_from_slice(&s.to_le_bytes());
                            }
                            if tx.blocking_send(bytes).is_err() {
                                break;
                            }
                        }
                        // `Ok(None)` is returned on every 50 ms silent WAIT_TIMEOUT and
                        // during hot-swap recovery: stay alive until cancelled.
                        Ok(Some(_)) | Ok(None) => continue,
                        Err(err) => {
                            tracing::warn!("mobile WASAPI loopback capture stopped: {err:#}");
                            break;
                        }
                    }
                }
                capture.stop();
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                rx,
                cancel,
                reader: Some(reader),
                remainder: Vec::with_capacity(8192),
            }),
            Ok(Err(err)) => {
                let _ = reader.join();
                Err(err)
            }
            Err(_) => {
                let _ = reader.join();
                bail!("mobile WASAPI loopback worker exited before initialization")
            }
        }
    }
}

impl RelayAudioSource for WasapiRelayAudioSource {
    fn read_pcm_exact<'a>(&'a mut self, byte_len: usize) -> RelayBoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move {
            if self.cancel.load(Ordering::Acquire) {
                bail!("loopback capture stopped");
            }
            if byte_len == 0 {
                return Ok(Vec::new());
            }
            let heartbeat = Duration::from_millis(RELAY_SILENCE_HEARTBEAT_MS);
            while self.remainder.len() < byte_len {
                match tokio::time::timeout(heartbeat, self.rx.recv()).await {
                    Ok(Some(chunk)) => self.remainder.extend_from_slice(&chunk),
                    Ok(None) => bail!("loopback capture closed"),
                    Err(_) => {
                        // Keep phone media clock alive with exact silence while desktop is quiet.
                        let missing = byte_len - self.remainder.len();
                        self.remainder.resize(self.remainder.len() + missing, 0);
                    }
                }
            }
            let rest = self.remainder.split_off(byte_len);
            let out = std::mem::replace(&mut self.remainder, rest);
            Ok(out)
        })
    }

    fn stop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.rx.close();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

impl Drop for WasapiRelayAudioSource {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct SilentThenSignalCapture {
        silent_ticks_remaining: usize,
        silent_ticks_seen: Arc<AtomicUsize>,
        opened_thread: thread::ThreadId,
        stopped_on_same_thread: Arc<AtomicBool>,
    }

    impl AudioCaptureSource for SilentThenSignalCapture {
        fn sample_rate(&self) -> u32 {
            RELAY_SAMPLE_RATE
        }

        fn channels(&self) -> u16 {
            RELAY_CHANNELS
        }

        fn device_name(&self) -> &str {
            "mock-silent-loopback"
        }

        fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
            assert_eq!(
                thread::current().id(),
                self.opened_thread,
                "read_frame must execute on the same thread that initialized COM"
            );
            if self.silent_ticks_remaining > 0 {
                self.silent_ticks_remaining -= 1;
                self.silent_ticks_seen.fetch_add(1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(45));
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(5));
            Ok(Some(vec![1234i16; 480]))
        }

        fn stop(&mut self) {
            if thread::current().id() == self.opened_thread {
                self.stopped_on_same_thread.store(true, Ordering::SeqCst);
            }
        }
    }

    #[test]
    fn wasapi_relay_audio_source_survives_silent_ok_none_ticks_and_preserves_thread_affinity() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let silent_seen = Arc::new(AtomicUsize::new(0));
        let same_thread_stop = Arc::new(AtomicBool::new(false));
        let seen_clone = Arc::clone(&silent_seen);
        let stop_clone = Arc::clone(&same_thread_stop);
        let caller_tid = thread::current().id();

        let mut source = WasapiRelayAudioSource::open_with_factory(move |_cancel| {
            let worker_tid = thread::current().id();
            assert_ne!(
                worker_tid, caller_tid,
                "capture open must run on dedicated worker thread for COM affinity"
            );
            Ok(SilentThenSignalCapture {
                silent_ticks_remaining: 4, // 4 * 45 ms = 180 ms (> 150 ms) of Ok(None) silence
                silent_ticks_seen: seen_clone,
                opened_thread: worker_tid,
                stopped_on_same_thread: stop_clone,
            })
        })
        .expect("open mock capture");

        let mut saw_silence = false;
        let mut saw_signal = false;
        rt.block_on(async {
            for _ in 0..40 {
                let pcm = source
                    .read_pcm_exact(960)
                    .await
                    .expect("source must remain open across >150ms Ok(None) ticks");
                assert_eq!(pcm.len(), 960);
                if pcm.iter().all(|&b| b == 0) {
                    saw_silence = true;
                } else {
                    let first = i16::from_le_bytes([pcm[0], pcm[1]]);
                    if first == 1234 {
                        saw_signal = true;
                        break;
                    }
                }
            }
        });
        assert!(
            silent_seen.load(Ordering::SeqCst) >= 4,
            "must survive all 4 silent Ok(None) ticks (>150 ms)"
        );
        assert!(saw_silence, "must emit silence heartbeat during quiet ticks");
        assert!(saw_signal, "must resume real PCM delivery after quiet ticks");

        source.stop();
        assert!(
            same_thread_stop.load(Ordering::SeqCst),
            "capture stop/drop must run on the exact worker thread that opened it"
        );
        rt.shutdown_timeout(Duration::from_secs(1));
    }

    #[test]
    fn direct_mobile_host_sink_reads_live_ui_lang_from_policy_authority() {
        let ws = wife_core::TestWorkspace::new("mobile_live_ui_lang");
        let mut cfg = wife_core::config::WifeConfig::load(&ws.path(), None).unwrap();
        cfg.set_ui_language(wife_i18n::Lang::En);
        let policy = Arc::new(PolicyAuthority::from_config(
            &cfg,
            wife_mind::policy::CharacterPolicyOverrides::default(),
        ));
        let sink = DirectMobileHostSink::new();
        sink.bind_session(None, None, Some(Arc::clone(&policy)));

        let initial = sink.push_host_state(HostSnapshotMeta {
            name: "Wife".into(),
            character: "Wife".into(),
            session_epoch: 1,
            awake: true,
            her_lang: "ja".into(),
            ui_lang: "en".into(),
            ..Default::default()
        });
        assert_eq!(initial.ui_lang, "en");

        cfg.set_ui_language(wife_i18n::Lang::Ja);
        policy.update_from_config(&cfg);
        let snap_ja = sink.notify_policy_changed();
        assert_eq!(snap_ja.ui_lang, "ja");

        cfg.set_ui_language(wife_i18n::Lang::Zh);
        policy.update_from_config(&cfg);
        let snap_zh = sink.notify_policy_changed();
        assert_eq!(snap_zh.ui_lang, "zh");
    }
}
