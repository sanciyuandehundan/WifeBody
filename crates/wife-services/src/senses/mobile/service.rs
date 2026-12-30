//! In-process pure-Rust mobile bridge service (`wife-mobile` + native WASAPI loopback capture).
//!
//! Strictly Layer 2a: ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`, ZERO Python
//! subprocesses, ZERO `ctrl.json` / `wife-binding.json` polling.

use crate::drivers::wasapi_in::{
    AudioCaptureSource, LoopbackConfig, LoopbackMode, ProcessLoopbackCapture,
};
use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tokio::sync::mpsc;
use wife_mobile::relay::RelayBoxFuture;
use wife_mobile::{
    HostStateSnapshot, MobileBridgeConfig, MobileBridgeHandle, MobileBridgeService, MobileHostSink,
    RelayAudioSource, RelayCaptureFactory,
};

const RELAY_SAMPLE_RATE: u32 = 48_000;
const RELAY_CHANNELS: u16 = 2;
const RELAY_SILENCE_HEARTBEAT_MS: u64 = 15;
const SHUTDOWN_WAIT_TIMEOUT_SECS: u64 = 2;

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
}
