//! In-process pure-Rust mobile bridge service (`wife-mobile` + native WASAPI loopback capture).
//!
//! Strictly Layer 2a: ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`, ZERO Python
//! subprocesses, ZERO `ctrl.json` / `wife-binding.json` polling.

use crate::drivers::wasapi_endpoint::{enumerate_endpoints, EndpointDirection};
use crate::drivers::wasapi_in::{
    AudioCaptureSource, LoopbackConfig, LoopbackMode, ProcessLoopbackCapture,
};
use anyhow::{anyhow, bail, Result};
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, watch};
use tokio_tungstenite::tungstenite::Message;
use wife_core::autostart::{is_enabled_with, set_enabled_with, Win32RunRegistry};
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
const ADDON_UPLOAD_CHUNK_BYTES: usize = 16_384;
const SHUTDOWN_WAIT_TIMEOUT_SECS: u64 = 2;
const MOBILE_ADDON_ID: &str = "wife-mobile";
const UPLOAD_STREAM_ID_START: u64 = (1u64 << 32) + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WsControl {
    enabled: bool,
    stopped: bool,
}

/// Startup options for `MobileService::start_with_options`.
pub struct MobileServiceOptions {
    pub root: PathBuf,
    pub addon_port: u16,
    pub link_port: Option<u16>,
    pub local_dht: bool,
    pub enabled: bool,
}

/// Direct in-process handle to the embedded `wife-mobile` bridge.
#[derive(Clone)]
pub struct MobileClient {
    handle: MobileBridgeHandle,
    ctrl_tx: Option<Arc<watch::Sender<WsControl>>>,
}

impl MobileClient {
    fn from_handle(
        handle: MobileBridgeHandle,
        ctrl_tx: Option<Arc<watch::Sender<WsControl>>>,
    ) -> Self {
        Self { handle, ctrl_tx }
    }

    pub fn handle(&self) -> &MobileBridgeHandle {
        &self.handle
    }

    pub fn set_enabled(&self, enabled: bool) {
        if let Some(ref tx) = self.ctrl_tx {
            tx.send_modify(|c| c.enabled = enabled);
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
    host_sink: Arc<dyn MobileHostSink>,
    downlink_stats: Option<Arc<DownlinkAudioStats>>,
    stopped: AtomicBool,
    ctrl_tx: Option<Arc<watch::Sender<WsControl>>>,
    ws_task: Option<tokio::task::JoinHandle<()>>,
    rt: tokio::runtime::Handle,
}

impl MobileService {
    pub fn start(
        root: &Path,
        addon_port: u16,
        enabled: bool,
        rt: tokio::runtime::Handle,
    ) -> Result<Self> {
        Self::start_with_options(
            MobileServiceOptions {
                root: root.to_path_buf(),
                addon_port,
                link_port: None,
                local_dht: true,
                enabled,
            },
            rt,
        )
    }

    pub fn start_with_options(
        opts: MobileServiceOptions,
        rt: tokio::runtime::Handle,
    ) -> Result<Self> {
        let data_dir = opts.root.join("data").join("mobile");
        let (ctrl_tx, _ctrl_rx) = watch::channel(WsControl {
            enabled: opts.enabled,
            stopped: false,
        });
        let ctrl_tx = Arc::new(ctrl_tx);
        let sink = Arc::new(AddonEndpointSink::new(
            opts.root,
            opts.addon_port,
            Arc::clone(&ctrl_tx),
        ));
        let capture: Arc<dyn RelayCaptureFactory> = Arc::new(WasapiRelayCaptureFactory);
        let cfg = MobileBridgeConfig {
            data_dir,
            link_port: opts.link_port,
            local_dht: opts.local_dht,
            enabled: opts.enabled,
        };
        let downlink_stats = Arc::clone(&sink.downlink_stats);
        let sink_trait: Arc<dyn MobileHostSink> = sink.clone();
        let sink_for_start = Arc::clone(&sink_trait);
        let (bridge, handle) = run_on_runtime(&rt, async move {
            MobileBridgeService::start(cfg, sink_for_start, Some(capture)).await
        })?;
        let ws_task = if opts.addon_port > 0 {
            let ws_sink = Arc::clone(&sink);
            let ws_handle = handle.clone();
            Some(rt.spawn(async move {
                ws_sink.run_addon_ws_loop(ws_handle).await;
            }))
        } else {
            None
        };
        Ok(Self {
            client: MobileClient::from_handle(handle, Some(Arc::clone(&ctrl_tx))),
            bridge,
            host_sink: sink_trait,
            downlink_stats: Some(downlink_stats),
            stopped: AtomicBool::new(false),
            ctrl_tx: Some(ctrl_tx),
            ws_task,
            rt,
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
        let sink_for_start = Arc::clone(&sink);
        let (bridge, handle) = run_on_runtime(&rt, async move {
            MobileBridgeService::start(cfg, sink_for_start, Some(capture)).await
        })?;
        Ok(Self {
            client: MobileClient::from_handle(handle, None),
            bridge,
            host_sink: sink,
            downlink_stats: None,
            stopped: AtomicBool::new(false),
            ctrl_tx: None,
            ws_task: None,
            rt,
        })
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

    /// Returns `(starts, pcm_bytes, ends)` observed on downlink audio frames from `AddonApiServer`.
    pub fn downlink_audio_counts(&self) -> (u64, u64, u64) {
        self.downlink_stats
            .as_ref()
            .map(|s| {
                (
                    s.starts.load(Ordering::Acquire),
                    s.pcm_bytes.load(Ordering::Acquire),
                    s.ends.load(Ordering::Acquire),
                )
            })
            .unwrap_or((0, 0, 0))
    }

    pub fn stop(&mut self) {
        if self.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Some(ref tx) = self.ctrl_tx {
            tx.send_modify(|c| c.stopped = true);
        }
        let ws_task = self.ws_task.take();
        let handle = self.client.handle.clone();
        run_on_runtime(&self.rt, async move {
            if let Some(mut task) = ws_task {
                if tokio::time::timeout(Duration::from_millis(500), &mut task)
                    .await
                    .is_err()
                {
                    task.abort();
                    let _ = task.await;
                }
            }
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

// -----------------------------------------------------------------------------
// Desktop Addon Endpoint Sink (in-process audio/autostart/head-pose + WS RPC)
// -----------------------------------------------------------------------------

enum WsOutbound {
    Rpc {
        id: String,
        frame: String,
        reply: oneshot::Sender<Result<Value>>,
    },
    Upload {
        id: String,
        stream_id: u64,
        method: String,
        body: Value,
        bytes: Vec<u8>,
        reply: oneshot::Sender<Result<Value>>,
    },
    Tts {
        id: String,
        frame: String,
        reply: oneshot::Sender<Result<Vec<u8>>>,
    },
    Binary(Vec<u8>),
}

struct WsConnState {
    pending_rpc: HashMap<String, oneshot::Sender<Result<Value>>>,
    pending_tts: HashMap<String, oneshot::Sender<Result<Vec<u8>>>>,
    tts_streams: HashMap<u64, (String, Vec<u8>)>,
    active_downlink_streams: HashSet<u64>,
    host_state: HostStateSnapshot,
    sync_health_req_id: Option<String>,
    sync_avatar_req_id: Option<String>,
}

impl WsConnState {
    fn new() -> Self {
        Self {
            pending_rpc: HashMap::new(),
            pending_tts: HashMap::new(),
            tts_streams: HashMap::new(),
            active_downlink_streams: HashSet::new(),
            host_state: HostStateSnapshot::default(),
            sync_health_req_id: None,
            sync_avatar_req_id: None,
        }
    }

    fn prune_closed(&mut self) {
        self.pending_rpc.retain(|_, tx| !tx.is_closed());
        self.pending_tts.retain(|_, tx| !tx.is_closed());
    }

    fn fail_all_pending(&mut self, msg: &str) {
        for (_, tx) in self.pending_rpc.drain() {
            let _ = tx.send(Err(anyhow!("{msg}")));
        }
        for (_, tx) in self.pending_tts.drain() {
            let _ = tx.send(Err(anyhow!("{msg}")));
        }
        self.tts_streams.clear();
        self.active_downlink_streams.clear();
    }
}

#[derive(Default)]
struct DownlinkAudioStats {
    starts: AtomicU64,
    pcm_bytes: AtomicU64,
    ends: AtomicU64,
}

#[derive(Default)]
struct TextFrameFollowup {
    send_initial_sync: bool,
    fetch_avatar: bool,
}

struct AddonEndpointSink {
    root: PathBuf,
    addon_port: u16,
    ctrl_tx: Arc<watch::Sender<WsControl>>,
    ws_tx: Mutex<Option<mpsc::Sender<WsOutbound>>>,
    next_req_id: AtomicU64,
    next_upload_stream_id: AtomicU64,
    downlink_stats: Arc<DownlinkAudioStats>,
}

impl AddonEndpointSink {
    fn new(
        root: PathBuf,
        addon_port: u16,
        ctrl_tx: Arc<watch::Sender<WsControl>>,
    ) -> Self {
        Self {
            root,
            addon_port,
            ctrl_tx,
            ws_tx: Mutex::new(None),
            next_req_id: AtomicU64::new(1),
            next_upload_stream_id: AtomicU64::new(UPLOAD_STREAM_ID_START),
            downlink_stats: Arc::new(DownlinkAudioStats::default()),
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

    fn next_id(&self, prefix: &str) -> String {
        format!("{prefix}{}", self.next_req_id.fetch_add(1, Ordering::Relaxed))
    }

    fn require_ws_tx(&self) -> Result<mpsc::Sender<WsOutbound>> {
        self.ws_tx.lock().clone().ok_or_else(|| {
            anyhow!(
                "{}",
                wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcMobileNotReady)
            )
        })
    }

    async fn rpc(&self, method: &str, body: Value) -> Result<Value> {
        let tx = self.require_ws_tx()?;
        let id = self.next_id("m");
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

    async fn rpc_upload(&self, method: &str, body: Value, bytes: Vec<u8>) -> Result<Value> {
        let tx = self.require_ws_tx()?;
        let id = self.next_id("u");
        let stream_id = self.next_upload_stream_id.fetch_add(1, Ordering::Relaxed);
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(WsOutbound::Upload {
            id,
            stream_id,
            method: method.to_owned(),
            body,
            bytes,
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
            .map_err(|_| anyhow!("desktop addon upload `{method}` timed out"))?
            .map_err(|_| anyhow!("desktop addon upload `{method}` interrupted"))?
    }

    async fn rpc_tts(&self, body: Value) -> Result<Vec<u8>> {
        let tx = self.require_ws_tx()?;
        let id = self.next_id("t");
        let frame = json!({ "type": "tts", "id": id, "body": body }).to_string();
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(WsOutbound::Tts {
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
            .map_err(|_| anyhow!("desktop addon rpc `tts` timed out"))?
            .map_err(|_| anyhow!("desktop addon rpc `tts` interrupted"))?
    }

    async fn run_addon_ws_loop(self: Arc<Self>, handle: MobileBridgeHandle) {
        let mut ctrl_rx = self.ctrl_tx.subscribe();
        let mut backoff = Duration::from_millis(250);
        loop {
            let ctrl = *ctrl_rx.borrow_and_update();
            if ctrl.stopped {
                break;
            }
            if !ctrl.enabled {
                if ctrl_rx.changed().await.is_err() {
                    break;
                }
                continue;
            }
            let url = format!("ws://127.0.0.1:{}/v1/addon", self.addon_port);
            match tokio_tungstenite::connect_async(&url).await {
                Ok((ws, _)) => {
                    backoff = Duration::from_millis(250);
                    let _ = self.serve_ws_connection(ws, &handle, &mut ctrl_rx).await;
                    *self.ws_tx.lock() = None;
                }
                Err(_) => {
                    *self.ws_tx.lock() = None;
                }
            }
            let ctrl = *ctrl_rx.borrow_and_update();
            if ctrl.stopped {
                break;
            }
            if !ctrl.enabled {
                continue;
            }
            tokio::select! {
                biased;
                res = ctrl_rx.changed() => {
                    if res.is_err() {
                        break;
                    }
                }
                _ = tokio::time::sleep(backoff) => {}
            }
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
        ctrl_rx: &mut watch::Receiver<WsControl>,
    ) -> Result<()> {
        let (mut sink, mut stream) = ws.split();
        let token = self.read_addon_token().unwrap_or_default();
        let hello = json!({
            "type": "hello",
            "id": "m-hello",
            "body": {
                "version": 1,
                "protocol_version": 1,
                "addon_id": MOBILE_ADDON_ID,
                "token": token,
            }
        });
        sink.send(Message::Text(hello.to_string().into())).await?;

        let (out_tx, mut out_rx) = mpsc::channel::<WsOutbound>(128);
        *self.ws_tx.lock() = Some(out_tx);
        let mut conn = WsConnState::new();
        let mut synced_on_ready = false;

        loop {
            let ctrl = *ctrl_rx.borrow_and_update();
            if ctrl.stopped || !ctrl.enabled {
                let _ = sink.close().await;
                break;
            }
            tokio::select! {
                biased;
                res = ctrl_rx.changed() => {
                    let ctrl = *ctrl_rx.borrow_and_update();
                    if res.is_err() || ctrl.stopped || !ctrl.enabled {
                        let _ = sink.close().await;
                        break;
                    }
                }
                outbound = out_rx.recv() => {
                    match outbound {
                        Some(WsOutbound::Rpc { id, frame, reply }) => {
                            conn.prune_closed();
                            if sink.send(Message::Text(frame.into())).await.is_err() {
                                let _ = reply.send(Err(anyhow!("addon ws write failed")));
                                break;
                            }
                            conn.pending_rpc.insert(id, reply);
                        }
                        Some(WsOutbound::Upload { id, stream_id, method, body, bytes, reply }) => {
                            conn.prune_closed();
                            let spec = UploadFrameSpec {
                                req_id: &id,
                                stream_id,
                                method: &method,
                                body,
                                bytes: &bytes,
                            };
                            if send_upload_frames(&mut sink, spec).await.is_err() {
                                let _ = reply.send(Err(anyhow!("addon ws upload write failed")));
                                break;
                            }
                            conn.pending_rpc.insert(id, reply);
                        }
                        Some(WsOutbound::Tts { id, frame, reply }) => {
                            conn.prune_closed();
                            conn.pending_tts.insert(id.clone(), reply);
                            if sink.send(Message::Text(frame.into())).await.is_err() {
                                if let Some(tx) = conn.pending_tts.remove(&id) {
                                    let _ = tx.send(Err(anyhow!("addon ws tts write failed")));
                                }
                                break;
                            }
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
                                let followup = dispatch_addon_text_frame(
                                    &val,
                                    &mut conn,
                                    handle,
                                    &self.downlink_stats,
                                );
                                if followup.send_initial_sync && !synced_on_ready {
                                    synced_on_ready = true;
                                    if send_initial_sync_frames(&mut sink, &mut conn, self).await.is_err() {
                                        break;
                                    }
                                } else if followup.fetch_avatar
                                    && send_avatar_fetch_frame(&mut sink, &mut conn, self).await.is_err()
                                {
                                    break;
                                }
                            }
                        }
                        Some(Ok(Message::Binary(bin))) => {
                            handle_addon_binary_frame(
                                &bin,
                                &mut conn,
                                handle,
                                &self.downlink_stats,
                            );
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
        conn.fail_all_pending("desktop addon connection closed");
        Ok(())
    }
}

async fn send_avatar_fetch_frame<S>(
    sink: &mut S,
    conn: &mut WsConnState,
    endpoint: &AddonEndpointSink,
) -> Result<()>
where
    S: futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let avatar_id = endpoint.next_id("a");
    conn.sync_avatar_req_id = Some(avatar_id.clone());
    let avatar = json!({ "type": "avatar", "id": avatar_id, "body": {} });
    sink.send(Message::Text(avatar.to_string().into())).await?;
    Ok(())
}

async fn send_initial_sync_frames<S>(
    sink: &mut S,
    conn: &mut WsConnState,
    endpoint: &AddonEndpointSink,
) -> Result<()>
where
    S: futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let sub = json!({
        "type": "subscribe",
        "id": endpoint.next_id("s"),
        "body": {
            "topics": ["*"],
            "audio": true,
        }
    });
    sink.send(Message::Text(sub.to_string().into())).await?;

    let health_id = endpoint.next_id("h");
    conn.sync_health_req_id = Some(health_id.clone());
    let health = json!({ "type": "health", "id": health_id, "body": {} });
    sink.send(Message::Text(health.to_string().into())).await?;

    send_avatar_fetch_frame(sink, conn, endpoint).await
}

struct UploadFrameSpec<'a> {
    req_id: &'a str,
    stream_id: u64,
    method: &'a str,
    body: Value,
    bytes: &'a [u8],
}

async fn send_upload_frames<S>(sink: &mut S, spec: UploadFrameSpec<'_>) -> Result<()>
where
    S: futures_util::Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let start = json!({
        "type": "upload.start",
        "id": spec.req_id,
        "stream_id": spec.stream_id,
        "method": spec.method,
        "body": spec.body,
    });
    sink.send(Message::Text(start.to_string().into())).await?;
    for chunk in spec.bytes.chunks(ADDON_UPLOAD_CHUNK_BYTES) {
        let mut frame = Vec::with_capacity(8 + chunk.len());
        frame.extend_from_slice(&spec.stream_id.to_be_bytes());
        frame.extend_from_slice(chunk);
        sink.send(Message::Binary(frame.into())).await?;
    }
    let end = json!({
        "type": "upload.end",
        "id": spec.req_id,
        "stream_id": spec.stream_id,
    });
    sink.send(Message::Text(end.to_string().into())).await?;
    Ok(())
}

fn handle_addon_binary_frame(
    bin: &[u8],
    conn: &mut WsConnState,
    handle: &MobileBridgeHandle,
    stats: &DownlinkAudioStats,
) {
    if bin.len() < 8 {
        return;
    }
    let mut hdr = [0u8; 8];
    hdr.copy_from_slice(&bin[..8]);
    let stream_id = u64::from_be_bytes(hdr);
    let payload = &bin[8..];
    if let Some((_, buf)) = conn.tts_streams.get_mut(&stream_id) {
        buf.extend_from_slice(payload);
    } else if conn.active_downlink_streams.contains(&stream_id) {
        stats
            .pcm_bytes
            .fetch_add(payload.len() as u64, Ordering::Release);
        handle.push_audio_chunk(stream_id, payload.to_vec());
    }
}

fn dispatch_addon_text_frame(
    frame: &Value,
    conn: &mut WsConnState,
    handle: &MobileBridgeHandle,
    stats: &DownlinkAudioStats,
) -> TextFrameFollowup {
    let kind = frame.get("type").and_then(Value::as_str).unwrap_or("");
    let body = frame.get("body").unwrap_or(&Value::Null);
    let mut followup = TextFrameFollowup::default();

    if kind == "response" {
        handle_addon_response(frame, body, conn, handle);
        return followup;
    }

    match kind {
        "ready" => {
            // `AddonApiServer::ready_frame_payload()` places fields at top-level JSON (no `body`).
            apply_host_state_update(&mut conn.host_state, frame);
            handle.push_host_state(conn.host_state.clone());
            followup.send_initial_sync = true;
        }
        "character.changed" => {
            let prev_avatar_id = conn.host_state.avatar_id.clone();
            let prev_character = conn.host_state.character.clone();
            let has_inline_jpeg = body
                .get("jpeg")
                .or_else(|| body.get("avatar_jpeg_b64"))
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            apply_host_state_update(&mut conn.host_state, body);
            let avatar_changed = conn.host_state.avatar_id != prev_avatar_id
                || conn.host_state.character != prev_character;
            if avatar_changed && !has_inline_jpeg {
                conn.host_state.avatar_jpeg_b64 = None;
                followup.fetch_avatar = true;
            }
            handle.push_host_state(conn.host_state.clone());
        }
        "sensory.gates" | "sensory_gates" => {
            apply_gates_map(&mut conn.host_state, body);
            handle.push_host_state(conn.host_state.clone());
        }
        "ui_lang.changed" => {
            if let Some(lang) = body.get("ui_lang").and_then(Value::as_str) {
                conn.host_state.ui_lang = lang.to_owned();
                handle.push_host_state(conn.host_state.clone());
            }
        }
        "host.away" | "presence" => {
            if let Some(away) = body.get("away").and_then(Value::as_bool) {
                conn.host_state.away = away;
                handle.push_host_state(conn.host_state.clone());
            }
        }
        "reply.delta" => {
            let turn = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
            let text = body.get("text").and_then(Value::as_str).unwrap_or("").to_owned();
            let character = body
                .get("character")
                .and_then(Value::as_str)
                .unwrap_or(&conn.host_state.character)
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
                .unwrap_or(&conn.host_state.character)
                .to_owned();
            let voiced = body.get("voiced").and_then(Value::as_bool).unwrap_or(false);
            handle.push_reply_final(turn, text, character, voiced);
        }
        "reply.cancel" => {
            let turn = body.get("turn_id").and_then(Value::as_i64).unwrap_or(0);
            handle.push_reply_cancel(turn);
        }
        "binary.start" => handle_binary_start(body, conn, handle, stats),
        "binary.end" => handle_binary_end(body, conn, handle, stats),
        "binary.cancel" => handle_binary_cancel(body, conn, handle, stats),
        _ => {}
    }
    followup
}

fn handle_addon_response(
    frame: &Value,
    body: &Value,
    conn: &mut WsConnState,
    handle: &MobileBridgeHandle,
) {
    let Some(id) = frame.get("id").and_then(Value::as_str) else {
        return;
    };
    let ok = frame.get("ok").and_then(Value::as_bool).unwrap_or(false);

    if conn.sync_health_req_id.as_deref() == Some(id) {
        conn.sync_health_req_id = None;
        if ok {
            apply_host_state_update(&mut conn.host_state, body);
            handle.push_host_state(conn.host_state.clone());
        }
        return;
    }
    if conn.sync_avatar_req_id.as_deref() == Some(id) {
        conn.sync_avatar_req_id = None;
        if ok {
            apply_avatar_update(&mut conn.host_state, body);
            handle.push_host_state(conn.host_state.clone());
        }
        return;
    }
    if let Some(tx) = conn.pending_rpc.remove(id) {
        if ok {
            let _ = tx.send(Ok(body.clone()));
        } else {
            let msg = error_from_body(body, "desktop addon rpc rejected");
            let _ = tx.send(Err(anyhow!("{msg}")));
        }
        return;
    }
    if !ok {
        if let Some(tx) = conn.pending_tts.remove(id) {
            let msg = error_from_body(body, "desktop addon tts rejected");
            let _ = tx.send(Err(anyhow!("{msg}")));
        }
    }
}

fn handle_binary_start(
    body: &Value,
    conn: &mut WsConnState,
    handle: &MobileBridgeHandle,
    stats: &DownlinkAudioStats,
) {
    let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
    if stream_id == 0 {
        return;
    }
    let req_id_opt = body
        .get("request_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let is_wav = body.get("mime").and_then(Value::as_str) == Some("audio/wav");
    if req_id_opt.is_some() || is_wav {
        // Request-scoped or WAV responses must NEVER fall through into live downlink PCM.
        if let Some(req_id) = req_id_opt {
            let live = conn
                .pending_tts
                .get(req_id)
                .is_some_and(|tx| !tx.is_closed());
            if live {
                let expected = body.get("bytes").and_then(Value::as_u64).unwrap_or(0) as usize;
                conn.tts_streams
                    .insert(stream_id, (req_id.to_owned(), Vec::with_capacity(expected)));
            } else {
                conn.pending_tts.remove(req_id);
            }
        }
        return;
    }
    let stream_kind = body.get("kind").and_then(Value::as_str).unwrap_or("");
    if !matches!(stream_kind, "tts" | "sleep" | "relay-bed") {
        return;
    }
    let sample_rate = body
        .get("sample_rate")
        .and_then(Value::as_u64)
        .unwrap_or(48_000) as u32;
    let channels = body.get("channels").and_then(Value::as_u64).unwrap_or(2) as usize;
    let is_bed = matches!(stream_kind, "sleep" | "relay-bed");
    let bed_share = body.get("share").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    conn.active_downlink_streams.insert(stream_id);
    stats.starts.fetch_add(1, Ordering::Release);
    handle.push_audio_start(stream_id, sample_rate, channels, is_bed, bed_share);
}

fn handle_binary_end(
    body: &Value,
    conn: &mut WsConnState,
    handle: &MobileBridgeHandle,
    stats: &DownlinkAudioStats,
) {
    let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
    if stream_id == 0 {
        return;
    }
    if let Some((req_id, wav)) = conn.tts_streams.remove(&stream_id) {
        if let Some(tx) = conn.pending_tts.remove(&req_id) {
            let _ = tx.send(Ok(wav));
        }
        return;
    }
    if conn.active_downlink_streams.remove(&stream_id) {
        stats.ends.fetch_add(1, Ordering::Release);
        handle.push_audio_end(stream_id, true);
    }
}

fn handle_binary_cancel(
    body: &Value,
    conn: &mut WsConnState,
    handle: &MobileBridgeHandle,
    stats: &DownlinkAudioStats,
) {
    let stream_id = body.get("stream_id").and_then(Value::as_u64).unwrap_or(0);
    let reason = body
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("binary stream cancelled");
    if stream_id > 0 {
        if let Some((req_id, _)) = conn.tts_streams.remove(&stream_id) {
            if let Some(tx) = conn.pending_tts.remove(&req_id) {
                let _ = tx.send(Err(anyhow!("{reason}")));
            }
            return;
        }
    }
    if let Some(req_id) = body.get("request_id").and_then(Value::as_str) {
        if let Some(tx) = conn.pending_tts.remove(req_id) {
            let _ = tx.send(Err(anyhow!("{reason}")));
            return;
        }
    }
    if stream_id > 0 && conn.active_downlink_streams.remove(&stream_id) {
        stats.ends.fetch_add(1, Ordering::Release);
        handle.push_audio_end(stream_id, false);
    }
}

fn error_from_body<'a>(body: &'a Value, fallback: &'a str) -> &'a str {
    body.get("error")
        .or_else(|| body.get("message"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
}

fn apply_gates_map(host: &mut HostStateSnapshot, val: &Value) {
    if let Some(map) = val.as_object() {
        for (k, v) in map {
            if let Some(b) = v.as_bool() {
                host.gates.insert(k.clone(), b);
            }
        }
    }
}

fn apply_avatar_update(host: &mut HostStateSnapshot, body: &Value) {
    if let Some(avatar_id) = body.get("avatar_id").and_then(Value::as_str) {
        host.avatar_id = avatar_id.to_owned();
    }
    if let Some(jpeg) = body
        .get("jpeg")
        .or_else(|| body.get("avatar_jpeg_b64"))
        .and_then(Value::as_str)
    {
        host.avatar_jpeg_b64 = (!jpeg.is_empty()).then(|| jpeg.to_owned());
    }
}

fn apply_host_state_update(host: &mut HostStateSnapshot, src: &Value) {
    if let Some(name) = src.get("name").and_then(Value::as_str) {
        host.name = name.to_owned();
    }
    if let Some(character) = src
        .get("character")
        .or_else(|| src.get("character_id"))
        .or_else(|| src.get("id"))
        .and_then(Value::as_str)
    {
        host.character = character.to_owned();
    }
    if let Some(awake) = src.get("awake").and_then(Value::as_bool) {
        host.awake = awake;
    }
    if let Some(away) = src.get("away").and_then(Value::as_bool) {
        host.away = away;
    }
    if let Some(sleep) = src
        .get("mobile_sleep")
        .or_else(|| src.get("sleep_supported"))
        .and_then(Value::as_bool)
    {
        host.sleep_supported = sleep;
    }
    if let Some(lang) = src.get("ui_lang").and_then(Value::as_str) {
        host.ui_lang = lang.to_owned();
    }
    apply_avatar_update(host, src);
    if let Some(gates) = src.get("sensory_gates").or_else(|| src.get("gates")) {
        apply_gates_map(host, gates);
    }
}

impl MobileHostSink for AddonEndpointSink {
    fn on_user_message<'a>(
        &'a self,
        input: UserMessageInput,
    ) -> RelayBoxFuture<'a, Result<UserMessageReply>> {
        Box::pin(async move {
            let res = if let Some(jpeg) = input.jpeg {
                self.rpc_upload(
                    "mobile.photo",
                    json!({
                        "session": input.session_hex,
                        "msg_id": input.msg_id,
                        "character": input.character,
                        "text": input.text,
                        "timestamp_ms": input.timestamp_ms,
                        "present": input.present,
                        "voice": input.wants_voice,
                    }),
                    jpeg,
                )
                .await?
            } else {
                self.rpc(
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
                .await?
            };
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
            let res = self
                .rpc_upload(
                    "stt",
                    json!({
                        "speaker": "phone",
                        "session": session_hex,
                        "character": character,
                    }),
                    wav_bytes,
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
            let _ = self
                .rpc_upload(
                    "mobile.camera",
                    json!({
                        "session": frame.session_hex,
                        "character": frame.character,
                        "ts": frame.ts_secs,
                        "trigger": frame.trigger,
                        "facing": frame.facing,
                    }),
                    frame.jpeg,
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
                    let mut m = Map::new();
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
                        "phone": req.phone_hex,
                        "ready": req.ready,
                        "network": req.network,
                        "metered": req.metered,
                    }),
                )
                .await?;
            Ok(res.get("ready").and_then(Value::as_bool).unwrap_or(false))
        })
    }

    fn on_tts_request<'a>(
        &'a self,
        text: String,
        emotion: Option<String>,
        turn_id: Option<i64>,
    ) -> RelayBoxFuture<'a, Result<Vec<u8>>> {
        Box::pin(async move {
            self.rpc_tts(json!({
                "text": text,
                "emotion": emotion,
                "turn_id": turn_id,
            }))
            .await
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
        let exe = std::env::current_exe()?;
        set_enabled_with(&Win32RunRegistry, &exe, enabled)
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
    fn stale_wav_request_id_and_unknown_binary_streams_are_isolated_from_downlink_pcm() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let root = std::env::temp_dir().join(format!(
            "wife_mob_stream_iso_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&root).unwrap();

        let mut svc = MobileService::start(&root, 0, false, rt.handle().clone()).unwrap();
        let handle = svc.client().handle().clone();
        let mut conn = WsConnState::new();
        let stats = DownlinkAudioStats::default();

        // Register a closed (timed-out) TTS receiver and verify stale stream never falls through.
        let (closed_tx, closed_rx) = oneshot::channel::<Result<Vec<u8>>>();
        drop(closed_rx);
        conn.pending_tts.insert("stale-tts".to_owned(), closed_tx);

        dispatch_addon_text_frame(
            &json!({
                "type": "binary.start",
                "body": {
                    "request_id": "stale-tts",
                    "stream_id": 77_001,
                    "kind": "tts",
                    "mime": "audio/wav",
                    "bytes": 64
                }
            }),
            &mut conn,
            &handle,
            &stats,
        );
        assert!(
            !conn.pending_tts.contains_key("stale-tts"),
            "closed pending_tts sender must be pruned"
        );
        assert!(
            !conn.active_downlink_streams.contains(&77_001),
            "stale WAV stream must never enter active_downlink_streams"
        );

        let mut wav_chunk = Vec::with_capacity(8 + 64);
        wav_chunk.extend_from_slice(&77_001u64.to_be_bytes());
        wav_chunk.extend_from_slice(&[0x55u8; 64]);
        handle_addon_binary_frame(&wav_chunk, &mut conn, &handle, &stats);
        dispatch_addon_text_frame(
            &json!({ "type": "binary.end", "body": { "stream_id": 77_001 } }),
            &mut conn,
            &handle,
            &stats,
        );

        // Unknown request_id with WAV mime must also stay completely isolated.
        dispatch_addon_text_frame(
            &json!({
                "type": "binary.start",
                "body": {
                    "request_id": "unknown-req",
                    "stream_id": 77_002,
                    "kind": "tts",
                    "mime": "audio/wav"
                }
            }),
            &mut conn,
            &handle,
            &stats,
        );
        let mut stray_chunk = Vec::with_capacity(8 + 32);
        stray_chunk.extend_from_slice(&77_002u64.to_be_bytes());
        stray_chunk.extend_from_slice(&[0xAAu8; 32]);
        handle_addon_binary_frame(&stray_chunk, &mut conn, &handle, &stats);
        dispatch_addon_text_frame(
            &json!({ "type": "binary.end", "body": { "stream_id": 77_002 } }),
            &mut conn,
            &handle,
            &stats,
        );

        assert_eq!(stats.starts.load(Ordering::Acquire), 0);
        assert_eq!(stats.pcm_bytes.load(Ordering::Acquire), 0);
        assert_eq!(stats.ends.load(Ordering::Acquire), 0);

        svc.stop();
        rt.shutdown_timeout(Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(&root);
    }
}
