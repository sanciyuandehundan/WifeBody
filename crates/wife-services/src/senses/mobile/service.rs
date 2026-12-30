//! In-process pure-Rust mobile bridge service (`wife-mobile` + native WASAPI loopback capture).
//!
//! Strictly Layer 2a: ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`, ZERO Python
//! subprocesses, ZERO `ctrl.json` / `wife-binding.json` polling.

use crate::drivers::wasapi_endpoint::{enumerate_endpoints, EndpointDirection};
use crate::drivers::wasapi_in::{
    AudioCaptureSource, LoopbackConfig, LoopbackMode, ProcessLoopbackCapture,
};
use anyhow::{anyhow, bail, Result};
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;
use wife_core::autostart::{is_enabled_with, set_enabled_with, AutoStartBackend, Win32RunRegistry};
use wife_core::config::update_listener_head_pose;
use wife_mobile::relay::RelayBoxFuture;
use wife_mobile::{
    AudioEndpointInfo, CameraFrameInput, HostStateSnapshot, MobileBridgeConfig, MobileBridgeHandle,
    MobileBridgeService, MobileHostSink, RelayAudioSource, RelayCaptureFactory, RelayLeaseRequest,
    SttResult, UserMessageInput, UserMessageReply,
};

const RELAY_SAMPLE_RATE: u32 = 48_000;
const RELAY_CHANNELS: u16 = 2;
const RELAY_SILENCE_HEARTBEAT_MS: u64 = 15;
const ADDON_RPC_TIMEOUT_SECS: u64 = 30;
const MOBILE_ADDON_ID: &str = "wife-mobile";
const LEGACY_MOBILE_RUN_NAME: &str = "WifeBodyMobile";

/// Direct in-process handle to the embedded `wife-mobile` bridge.
#[derive(Clone)]
pub struct MobileClient {
    handle: MobileBridgeHandle,
    ws_enabled: Option<Arc<AtomicBool>>,
}

impl MobileClient {
    pub fn from_handle(handle: MobileBridgeHandle, ws_enabled: Option<Arc<AtomicBool>>) -> Self {
        Self { handle, ws_enabled }
    }

    pub fn handle(&self) -> &MobileBridgeHandle {
        &self.handle
    }

    pub fn set_enabled(&self, enabled: bool) {
        if let Some(ref flag) = self.ws_enabled {
            flag.store(enabled, Ordering::Release);
        }
        if !enabled {
            let _ = Win32RunRegistry.delete(LEGACY_MOBILE_RUN_NAME);
        }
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
    stop_flag: Arc<AtomicBool>,
    ws_task: Option<tokio::task::JoinHandle<()>>,
}

impl MobileService {
    pub fn start(
        root: &Path,
        addon_port: u16,
        enabled: bool,
        rt: tokio::runtime::Handle,
    ) -> Result<Self> {
        let data_dir = root.join("data").join("mobile");
        let stop_flag = Arc::new(AtomicBool::new(false));
        let ws_enabled = Arc::new(AtomicBool::new(enabled));
        let sink = Arc::new(AddonEndpointSink::new(
            root.to_path_buf(),
            addon_port,
            Arc::clone(&stop_flag),
            Arc::clone(&ws_enabled),
        ));
        let capture: Arc<dyn RelayCaptureFactory> = Arc::new(WasapiRelayCaptureFactory);
        let cfg = MobileBridgeConfig {
            data_dir,
            link_port: None,
            local_dht: true,
            enabled,
        };
        let sink_trait: Arc<dyn MobileHostSink> = sink.clone();
        let (bridge, handle) = run_on_runtime(&rt, async move {
            MobileBridgeService::start(cfg, sink_trait, Some(capture)).await
        })?;
        let ws_task = if addon_port > 0 {
            let ws_sink = Arc::clone(&sink);
            let ws_handle = handle.clone();
            Some(rt.spawn(async move {
                ws_sink.run_addon_ws_loop(ws_handle).await;
            }))
        } else {
            None
        };
        Ok(Self {
            client: MobileClient::from_handle(handle, Some(ws_enabled)),
            bridge,
            stop_flag,
            ws_task,
        })
    }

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
        let (bridge, handle) = run_on_runtime(&rt, async move {
            MobileBridgeService::start(cfg, sink, Some(capture)).await
        })?;
        Ok(Self {
            client: MobileClient::from_handle(handle, None),
            bridge,
            stop_flag: Arc::new(AtomicBool::new(false)),
            ws_task: None,
        })
    }

    pub fn client(&self) -> MobileClient {
        self.client.clone()
    }

    pub fn link_port(&self) -> u16 {
        self.bridge.link_port()
    }

    pub fn stop(&mut self) {
        if self.stop_flag.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Some(task) = self.ws_task.take() {
            task.abort();
        }
        self.client.handle.shutdown();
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
            .expect("mobile bridge runtime startup thread panicked")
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
        let cancel = Arc::new(AtomicBool::new(false));
        let cfg = LoopbackConfig {
            mode: LoopbackMode::ExcludeProcessTree(std::process::id()),
            sample_rate: RELAY_SAMPLE_RATE,
            channels: RELAY_CHANNELS,
            activation_timeout_ms: 5_000,
        };
        let mut capture = ProcessLoopbackCapture::open_with_cancel(cfg, Some(Arc::clone(&cancel)))?;
        let (tx, rx) = mpsc::channel::<Vec<u8>>(64);
        let cancel_bg = Arc::clone(&cancel);
        let reader = thread::Builder::new()
            .name("mobile-wasapi-relay".into())
            .spawn(move || {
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
                        Ok(Some(_)) => continue,
                        Ok(None) => break,
                        Err(err) => {
                            tracing::warn!("mobile WASAPI loopback capture stopped: {err:#}");
                            break;
                        }
                    }
                }
                capture.stop();
            })?;
        Ok(Self {
            rx,
            cancel,
            reader: Some(reader),
            remainder: Vec::with_capacity(8192),
        })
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

// -----------------------------------------------------------------------------
// Desktop Addon Endpoint Sink (in-process audio/autostart/head-pose + WS RPC)
// -----------------------------------------------------------------------------

enum WsOutbound {
    Rpc {
        id: String,
        frame: String,
        reply: oneshot::Sender<Result<Value>>,
    },
    Binary(Vec<u8>),
}

struct AddonEndpointSink {
    root: PathBuf,
    addon_port: u16,
    stop_flag: Arc<AtomicBool>,
    ws_enabled: Arc<AtomicBool>,
    ws_tx: Mutex<Option<mpsc::Sender<WsOutbound>>>,
    next_req_id: AtomicU64,
}

impl AddonEndpointSink {
    fn new(
        root: PathBuf,
        addon_port: u16,
        stop_flag: Arc<AtomicBool>,
        ws_enabled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            root,
            addon_port,
            stop_flag,
            ws_enabled,
            ws_tx: Mutex::new(None),
            next_req_id: AtomicU64::new(1),
        }
    }

    fn read_addon_token(&self) -> Option<String> {
        let path = self
            .root
            .join("addons")
            .join(self.addon_port.to_string())
            .join(format!("id-{MOBILE_ADDON_ID}.token"));
        let raw = std::fs::read_to_string(path).ok()?;
        let tok = raw.trim_start_matches('\u{feff}').trim();
        (!tok.is_empty()).then(|| tok.to_owned())
    }

    async fn rpc(&self, method: &str, body: Value) -> Result<Value> {
        let tx = self.ws_tx.lock().clone().ok_or_else(|| {
            anyhow!(
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileNotReady)
            )
        })?;
        let id = format!("m{}", self.next_req_id.fetch_add(1, Ordering::Relaxed));
        let frame = json!({ "type": method, "id": id, "body": body }).to_string();
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(WsOutbound::Rpc {
            id,
            frame,
            reply: reply_tx,
        })
        .await
        .map_err(|_| {
            anyhow!(
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileNotReady)
            )
        })?;
        tokio::time::timeout(Duration::from_secs(ADDON_RPC_TIMEOUT_SECS), reply_rx)
            .await
            .map_err(|_| anyhow!("desktop addon rpc `{method}` timed out"))?
            .map_err(|_| anyhow!("desktop addon rpc `{method}` interrupted"))?
    }

    async fn run_addon_ws_loop(self: Arc<Self>, handle: MobileBridgeHandle) {
        let mut backoff = Duration::from_millis(500);
        while !self.stop_flag.load(Ordering::Acquire) {
            if !self.ws_enabled.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(400)).await;
                continue;
            }
            let url = format!("ws://127.0.0.1:{}/v1/addon", self.addon_port);
            match tokio_tungstenite::connect_async(&url).await {
                Ok((ws, _)) => {
                    backoff = Duration::from_millis(500);
                    let _ = self.serve_ws_connection(ws, &handle).await;
                    *self.ws_tx.lock() = None;
                }
                Err(_) => {
                    *self.ws_tx.lock() = None;
                }
            }
            if self.stop_flag.load(Ordering::Acquire) {
                break;
            }
            tokio::time::sleep(backoff).await;
            backoff = (backoff * 2).min(Duration::from_secs(5));
        }
        *self.ws_tx.lock() = None;
    }

    async fn serve_ws_connection(
        &self,
        ws: tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        handle: &MobileBridgeHandle,
    ) -> Result<()> {
        let (mut sink, mut stream) = ws.split();
        let token = self.read_addon_token().unwrap_or_default();
        let hello = json!({
            "type": "hello",
            "id": "m-hello",
            "body": {
                "protocol_version": 1,
                "addon_id": MOBILE_ADDON_ID,
                "token": token,
            }
        });
        sink.send(Message::Text(hello.to_string().into())).await?;
        let sub = json!({
            "type": "subscribe",
            "id": "m-sub",
            "body": {
                "events": ["*"],
                "audio": true,
            }
        });
        sink.send(Message::Text(sub.to_string().into())).await?;

        let (out_tx, mut out_rx) = mpsc::channel::<WsOutbound>(128);
        *self.ws_tx.lock() = Some(out_tx);
        let mut pending: HashMap<String, oneshot::Sender<Result<Value>>> = HashMap::new();
        let mut host_state = HostStateSnapshot::default();

        loop {
            if self.stop_flag.load(Ordering::Acquire) || !self.ws_enabled.load(Ordering::Acquire) {
                let _ = sink.close().await;
                break;
            }
            tokio::select! {
                outbound = out_rx.recv() => {
                    match outbound {
                        Some(WsOutbound::Rpc { id, frame, reply }) => {
                            if sink.send(Message::Text(frame.into())).await.is_err() {
                                let _ = reply.send(Err(anyhow!("addon ws write failed")));
                                break;
                            }
                            pending.insert(id, reply);
                        }
                        Some(WsOutbound::Binary(bytes)) => {
                            if sink.send(Message::Binary(bytes.into())).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    }
                }
                inbound = stream.next() => {
                    match inbound {
                        Some(Ok(Message::Text(txt))) => {
                            if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                                dispatch_addon_text_frame(&val, &mut pending, &mut host_state, handle);
                            }
                        }
                        Some(Ok(Message::Binary(bin))) => {
                            if bin.len() >= 8 {
                                let mut hdr = [0u8; 8];
                                hdr.copy_from_slice(&bin[..8]);
                                let stream_id = u64::from_be_bytes(hdr);
                                handle.push_audio_chunk(stream_id, bin[8..].to_vec());
                            }
                        }
                        Some(Ok(Message::Ping(payload))) => {
                            let _ = sink.send(Message::Pong(payload)).await;
                        }
                        Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                        Some(Ok(_)) => {}
                    }
                }
            }
        }
        for (_, tx) in pending.drain() {
            let _ = tx.send(Err(anyhow!("desktop addon connection closed")));
        }
        Ok(())
    }
}

fn dispatch_addon_text_frame(
    frame: &Value,
    pending: &mut HashMap<String, oneshot::Sender<Result<Value>>>,
    host_state: &mut HostStateSnapshot,
    handle: &MobileBridgeHandle,
) {
    let kind = frame.get("type").and_then(Value::as_str).unwrap_or("");
    let body = frame.get("body").unwrap_or(&Value::Null);
    if kind == "response" {
        if let Some(id) = frame.get("id").and_then(Value::as_str) {
            if let Some(tx) = pending.remove(id) {
                let ok = frame.get("ok").and_then(Value::as_bool).unwrap_or(false);
                if ok {
                    let _ = tx.send(Ok(body.clone()));
                } else {
                    let msg = body
                        .get("error")
                        .or_else(|| body.get("message"))
                        .and_then(Value::as_str)
                        .unwrap_or("desktop addon rpc rejected");
                    let _ = tx.send(Err(anyhow!("{msg}")));
                }
            }
        }
        return;
    }

    match kind {
        "character.state" | "ready" => {
            apply_host_state_update(host_state, body);
            handle.push_host_state(host_state.clone());
        }
        "sensory.gates" | "sensory_gates" => {
            if let Some(map) = body.as_object() {
                for (k, v) in map {
                    if let Some(b) = v.as_bool() {
                        host_state.gates.insert(k.clone(), b);
                    }
                }
                handle.push_host_state(host_state.clone());
            }
        }
        "reply.delta" => {
            let turn = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
            let text = body.get("text").and_then(Value::as_str).unwrap_or("").to_owned();
            let character = body
                .get("character")
                .and_then(Value::as_str)
                .unwrap_or(&host_state.character)
                .to_owned();
            let follow_beat = body
                .get("follow_beat")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            handle.push_reply_delta(turn, text, character, follow_beat);
        }
        "reply.final" => {
            let turn = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
            let text = body.get("text").and_then(Value::as_str).unwrap_or("").to_owned();
            let character = body
                .get("character")
                .and_then(Value::as_str)
                .unwrap_or(&host_state.character)
                .to_owned();
            let voiced = body.get("voiced").and_then(Value::as_bool).unwrap_or(false);
            handle.push_reply_final(turn, text, character, voiced);
        }
        "reply.cancel" => {
            let turn = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
            handle.push_reply_cancel(turn);
        }
        "audio.start" => {
            let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
            let sample_rate = body
                .get("sample_rate")
                .and_then(Value::as_u64)
                .unwrap_or(48_000) as u32;
            let channels = body.get("channels").and_then(Value::as_u64).unwrap_or(2) as usize;
            let is_bed = body.get("is_bed").and_then(Value::as_bool).unwrap_or(false);
            let bed_share = body.get("bed_share").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            if stream_id > 0 {
                handle.push_audio_start(stream_id, sample_rate, channels, is_bed, bed_share);
            }
        }
        "audio.end" => {
            let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
            let whole = body.get("whole").and_then(Value::as_bool).unwrap_or(true);
            if stream_id > 0 {
                handle.push_audio_end(stream_id, whole);
            }
        }
        _ => {}
    }
}

fn apply_host_state_update(host: &mut HostStateSnapshot, body: &Value) {
    if let Some(name) = body.get("name").and_then(Value::as_str) {
        host.name = name.to_owned();
    }
    if let Some(character) = body
        .get("character")
        .or_else(|| body.get("character_id"))
        .and_then(Value::as_str)
    {
        host.character = character.to_owned();
    }
    if let Some(awake) = body.get("awake").and_then(Value::as_bool) {
        host.awake = awake;
    }
    if let Some(away) = body.get("away").and_then(Value::as_bool) {
        host.away = away;
    }
    if let Some(avatar_id) = body.get("avatar_id").and_then(Value::as_str) {
        host.avatar_id = avatar_id.to_owned();
    }
    if let Some(avatar) = body.get("avatar_jpeg_b64").and_then(Value::as_str) {
        host.avatar_jpeg_b64 = (!avatar.is_empty()).then(|| avatar.to_owned());
    }
    if let Some(sleep) = body.get("sleep_supported").and_then(Value::as_bool) {
        host.sleep_supported = sleep;
    }
    if let Some(lang) = body.get("ui_lang").and_then(Value::as_str) {
        host.ui_lang = lang.to_owned();
    }
    if let Some(gates) = body.get("gates").and_then(Value::as_object) {
        for (k, v) in gates {
            if let Some(b) = v.as_bool() {
                host.gates.insert(k.clone(), b);
            }
        }
    }
}

impl MobileHostSink for AddonEndpointSink {
    fn on_user_message<'a>(
        &'a self,
        input: UserMessageInput,
    ) -> RelayBoxFuture<'a, Result<UserMessageReply>> {
        Box::pin(async move {
            let (method, body) = if let Some(jpeg) = input.jpeg {
                let encoded = base64::engine::general_purpose::STANDARD.encode(jpeg);
                (
                    "mobile.photo",
                    json!({
                        "session": input.session_hex,
                        "msg_id": input.msg_id,
                        "character": input.character,
                        "text": input.text,
                        "jpeg": encoded,
                        "timestamp_ms": input.timestamp_ms,
                        "present": input.present,
                        "voice": input.wants_voice,
                    }),
                )
            } else {
                (
                    "user.message",
                    json!({
                        "session": input.session_hex,
                        "msg_id": input.msg_id,
                        "character": input.character,
                        "input_type": input.input_type,
                        "text": input.text,
                        "timestamp_ms": input.timestamp_ms,
                        "present": input.present,
                        "voice": input.wants_voice,
                    }),
                )
            };
            let res = self.rpc(method, body).await?;
            Ok(UserMessageReply {
                accepted: res.get("accepted").and_then(Value::as_bool).unwrap_or(true),
                turn_id: res.get("turn_id").and_then(Value::as_i64),
                reply: res
                    .get("reply")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                emotion: res
                    .get("emotion")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                voice_allowed: res
                    .get("voice_allowed")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                cancelled: res
                    .get("cancelled")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                sleep_active: res.get("sleep_active").and_then(Value::as_bool),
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
            let encoded = base64::engine::general_purpose::STANDARD.encode(wav_bytes);
            let res = self
                .rpc(
                    "mobile.voice",
                    json!({
                        "session": session_hex,
                        "character": character,
                        "wav": encoded,
                    }),
                )
                .await?;
            Ok(SttResult {
                master: res.get("master").and_then(Value::as_bool).unwrap_or(true),
                text: res
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                reason: res
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            })
        })
    }

    fn on_camera_frame<'a>(
        &'a self,
        frame: CameraFrameInput,
    ) -> RelayBoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let encoded = base64::engine::general_purpose::STANDARD.encode(frame.jpeg);
            let _ = self
                .rpc(
                    "mobile.camera",
                    json!({
                        "session": frame.session_hex,
                        "character": frame.character,
                        "ts": frame.ts_secs,
                        "trigger": frame.trigger,
                        "facing": frame.facing,
                        "jpeg": encoded,
                    }),
                )
                .await?;
            Ok(())
        })
    }

    fn on_call_audio_uplink(&self, stream_id: u32, pcm_16k_mono_le: Vec<u8>) {
        if let Some(tx) = self.ws_tx.lock().clone() {
            let mut framed = Vec::with_capacity(8 + pcm_16k_mono_le.len());
            framed.extend_from_slice(&u64::from(stream_id).to_be_bytes());
            framed.extend_from_slice(&pcm_16k_mono_le);
            let _ = tx.try_send(WsOutbound::Binary(framed));
        }
    }

    fn on_telemetry(
        &self,
        session_hex: String,
        kind: &'static str,
        payload: Value,
    ) -> RelayBoxFuture<'_, Result<Value>> {
        Box::pin(async move {
            let method = format!("mobile.{kind}");
            let mut body = match payload {
                Value::Object(map) => map,
                other => {
                    let mut m = serde_json::Map::new();
                    m.insert("payload".into(), other);
                    m
                }
            };
            body.insert("session".into(), Value::from(session_hex));
            self.rpc(&method, Value::Object(body)).await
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
        update_listener_head_pose(yaw_deg, pitch_deg, roll_deg, ts_ms);
    }

    fn on_sleep_toggle<'a>(
        &'a self,
        session_hex: String,
        on: bool,
    ) -> RelayBoxFuture<'a, Result<Value>> {
        Box::pin(async move {
            self.rpc("mobile.sleep", json!({ "session": session_hex, "on": on }))
                .await
        })
    }

    fn on_relay_lease<'a>(
        &'a self,
        req: RelayLeaseRequest,
    ) -> RelayBoxFuture<'a, Result<bool>> {
        Box::pin(async move {
            let res = self
                .rpc(
                    "mobile.relay",
                    json!({
                        "route": req.route,
                        "session": req.phone_hex,
                        "ready": req.ready,
                        "network": req.network,
                        "metered": req.metered,
                    }),
                )
                .await?;
            Ok(res.get("granted").and_then(Value::as_bool).unwrap_or(false))
        })
    }

    fn on_tts_request<'a>(
        &'a self,
        text: String,
        emotion: Option<String>,
        turn_id: Option<i64>,
    ) -> RelayBoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move {
            let res = self
                .rpc(
                    "tts.synthesize",
                    json!({ "text": text, "emotion": emotion, "turn_id": turn_id }),
                )
                .await?;
            let b64 = res
                .get("wav")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("missing wav in tts response"))?;
            Ok(base64::engine::general_purpose::STANDARD.decode(b64)?)
        })
    }

    fn list_audio_endpoints(&self) -> Vec<AudioEndpointInfo> {
        enumerate_endpoints(EndpointDirection::Output)
            .into_iter()
            .map(|ep| AudioEndpointInfo {
                id: ep.id,
                name: ep.name,
            })
            .collect()
    }

    fn autostart_enabled(&self) -> bool {
        let Ok(exe) = std::env::current_exe() else {
            return false;
        };
        is_enabled_with(&Win32RunRegistry, &exe)
    }

    fn set_autostart(&self, enabled: bool) -> Result<()> {
        let _ = Win32RunRegistry.delete(LEGACY_MOBILE_RUN_NAME);
        let exe = std::env::current_exe()?;
        set_enabled_with(&Win32RunRegistry, &exe, enabled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_rust_mobile_service_starts_in_process_and_serves_status_and_pairing() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let root = std::env::temp_dir().join(format!(
            "wife_mob_rust_svc_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&root).unwrap();

        let mut svc = MobileService::start(&root, 0, false, rt.handle().clone())
            .expect("in-process pure-Rust MobileService must start with zero Python");
        let client = svc.client();

        let status = rt
            .block_on(client.status())
            .expect("in-process status must succeed");
        assert!(status.get("devices").and_then(Value::as_array).is_some());
        assert!(status.get("phones").and_then(Value::as_array).is_some());
        assert!(status.get("find").and_then(Value::as_str).is_some());
        assert!(
            !root.join("mobile/pc").exists(),
            "pure-Rust mobile service must never create mobile/pc/"
        );

        let pair = rt
            .block_on(client.pair_begin())
            .expect("in-process pair_begin must succeed");
        assert!(pair["uri"]
            .as_str()
            .is_some_and(|u| u.starts_with("wife://pair?v=1&")));
        assert!(pair["qr_matrix"].as_array().is_some_and(|m| !m.is_empty()));

        let cancel = rt
            .block_on(client.pair_cancel())
            .expect("in-process pair_cancel must succeed");
        assert_eq!(cancel["ok"], true);

        svc.stop();
        rt.shutdown_timeout(Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(&root);
    }
}
