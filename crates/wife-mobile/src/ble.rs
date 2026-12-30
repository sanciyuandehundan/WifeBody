//! Windows WinRT BLE GATT central transport (`7b5c9f10-3e4a-4b2c-9d61-57494645424c`) + `FrameBuffer`.

use crate::relay_wire::MAX_RECORD;
use anyhow::{anyhow, bail, Result};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::watch;

/// Separates level-triggered closed signaling (`watch`) from one-shot resource teardown (`AtomicBool`).
struct CloseGate {
    closed_tx: watch::Sender<bool>,
    closed_rx: watch::Receiver<bool>,
    resources_closed: AtomicBool,
}

impl CloseGate {
    fn new() -> Self {
        let (closed_tx, closed_rx) = watch::channel(false);
        Self {
            closed_tx,
            closed_rx,
            resources_closed: AtomicBool::new(false),
        }
    }

    fn signal_closed(&self) {
        let _ = self.closed_tx.send_replace(true);
    }

    fn is_closed(&self) -> bool {
        *self.closed_rx.borrow()
    }

    /// Always signals closed; returns `true` exactly once for the caller that must release resources.
    fn begin_teardown(&self) -> bool {
        self.signal_closed();
        !self.resources_closed.swap(true, Ordering::AcqRel)
    }
}

pub const SERVICE_UUID_STR: &str = "7b5c9f10-3e4a-4b2c-9d61-57494645424c";
pub const CTRL_RX_UUID_STR: &str = "7b5c9f11-3e4a-4b2c-9d61-57494645424c";
pub const CTRL_TX_UUID_STR: &str = "7b5c9f12-3e4a-4b2c-9d61-57494645424c";
pub const AUDIO_RX_UUID_STR: &str = "7b5c9f13-3e4a-4b2c-9d61-57494645424c";

pub const DEFAULT_CHUNK: usize = 20;
pub const MAX_CTRL_CHUNK: usize = 244;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Reassembles 4-byte big-endian length-prefixed frames from arbitrarily chunked BLE notifications.
#[derive(Debug)]
pub struct FrameBuffer {
    limit: usize,
    buf: Vec<u8>,
}

impl Default for FrameBuffer {
    fn default() -> Self {
        Self::new(MAX_RECORD)
    }
}

impl FrameBuffer {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            buf: Vec::new(),
        }
    }

    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<Vec<u8>>> {
        self.buf.extend_from_slice(chunk);
        let mut frames = Vec::new();
        while self.buf.len() >= 4 {
            let size = u32::from_be_bytes(self.buf[..4].try_into().unwrap()) as usize;
            if size == 0 || size > self.limit {
                bail!("invalid BLE frame length: {size}");
            }
            let total = 4 + size;
            if self.buf.len() < total {
                break;
            }
            frames.push(self.buf[4..total].to_vec());
            self.buf.drain(..total);
        }
        Ok(frames)
    }
}

/// Abstract BLE GATT connection trait (backed by WinRT on Windows, mockable in unit tests).
pub trait BleTransport: Send + Sync {
    fn max_audio_size(&self) -> usize;
    fn is_closed(&self) -> bool;
    fn write_ctrl<'a>(&'a self, data: &'a [u8]) -> BoxFuture<'a, Result<()>>;
    fn write_audio<'a>(&'a self, data: &'a [u8]) -> BoxFuture<'a, Result<()>>;
    fn read_frame<'a>(&'a self) -> BoxFuture<'a, Result<Vec<u8>>>;
    fn close(&self);
}

#[cfg(windows)]
mod winrt_impl {
    use super::*;
    use parking_lot::Mutex;
    use std::collections::HashSet;
    use std::time::Duration;
    use tokio::sync::mpsc;
    use windows::core::{GUID, Ref};
    use windows::Devices::Bluetooth::Advertisement::{
        BluetoothLEAdvertisementReceivedEventArgs, BluetoothLEAdvertisementWatcher,
    };
    use windows::Devices::Bluetooth::GenericAttributeProfile::{
        GattCharacteristic, GattClientCharacteristicConfigurationDescriptorValue,
        GattCommunicationStatus, GattDeviceService, GattValueChangedEventArgs, GattWriteOption,
    };
    use windows::Devices::Bluetooth::{BluetoothCacheMode, BluetoothLEDevice};
    use windows::Foundation::TypedEventHandler;
    use windows::Storage::Streams::{DataReader, DataWriter, IBuffer};

    const SERVICE_GUID: GUID = GUID::from_u128(0x7b5c9f10_3e4a_4b2c_9d61_57494645424c);
    const CTRL_RX_GUID: GUID = GUID::from_u128(0x7b5c9f11_3e4a_4b2c_9d61_57494645424c);
    const CTRL_TX_GUID: GUID = GUID::from_u128(0x7b5c9f12_3e4a_4b2c_9d61_57494645424c);
    const AUDIO_RX_GUID: GUID = GUID::from_u128(0x7b5c9f13_3e4a_4b2c_9d61_57494645424c);

    fn ibuffer_from_bytes(data: &[u8]) -> Result<IBuffer> {
        let writer = DataWriter::new()?;
        writer.WriteBytes(data)?;
        Ok(writer.DetachBuffer()?)
    }

    fn bytes_from_ibuffer(buf: &IBuffer) -> Result<Vec<u8>> {
        let len = buf.Length()? as usize;
        let reader = DataReader::FromBuffer(buf)?;
        let mut out = vec![0u8; len];
        reader.ReadBytes(&mut out)?;
        Ok(out)
    }

    pub async fn scan_devices(timeout: Duration) -> Vec<u64> {
        let Ok(result) = tokio::task::spawn_blocking(move || scan_blocking(timeout)).await else {
            return Vec::new();
        };
        result.unwrap_or_default()
    }

    fn scan_blocking(timeout: Duration) -> Result<Vec<u64>> {
        let watcher = BluetoothLEAdvertisementWatcher::new()?;
        let found: Arc<Mutex<HashSet<u64>>> = Arc::new(Mutex::new(HashSet::new()));
        let found_cb = Arc::clone(&found);
        let handler = TypedEventHandler::<
            BluetoothLEAdvertisementWatcher,
            BluetoothLEAdvertisementReceivedEventArgs,
        >::new(move |_sender, args: Ref<'_, BluetoothLEAdvertisementReceivedEventArgs>| {
            if let Some(a) = args.as_ref() {
                if let Ok(adv) = a.Advertisement() {
                    if let Ok(uuids) = adv.ServiceUuids() {
                        let count = uuids.Size().unwrap_or(0);
                        for i in 0..count {
                            if uuids.GetAt(i).ok() == Some(SERVICE_GUID) {
                                if let Ok(addr) = a.BluetoothAddress() {
                                    found_cb.lock().insert(addr);
                                }
                                break;
                            }
                        }
                    }
                }
            }
            Ok(())
        });
        let token = watcher.Received(&handler)?;
        watcher.Start()?;
        std::thread::sleep(timeout);
        let _ = watcher.Stop();
        let _ = watcher.RemoveReceived(token);
        let addrs: Vec<u64> = found.lock().iter().copied().collect();
        Ok(addrs)
    }

    struct WinRtBleConnection {
        device: BluetoothLEDevice,
        service: GattDeviceService,
        ctrl_rx: GattCharacteristic,
        ctrl_tx: GattCharacteristic,
        audio_rx: GattCharacteristic,
        max_audio: usize,
        gate: CloseGate,
        notify_token: Mutex<Option<i64>>,
        services_token: Mutex<Option<i64>>,
        rx: tokio::sync::Mutex<mpsc::Receiver<Vec<u8>>>,
        tx_drop: Mutex<Option<mpsc::Sender<Vec<u8>>>>,
    }

    // WinRT Agile COM pointers are safe to move across MTA threads.
    unsafe impl Send for WinRtBleConnection {}
    unsafe impl Sync for WinRtBleConnection {}

    impl WinRtBleConnection {
        fn connect_blocking(address: u64) -> Result<Arc<Self>> {
            let device = BluetoothLEDevice::FromBluetoothAddressAsync(address)?.join()?;
            let svc_res = device
                .GetGattServicesForUuidWithCacheModeAsync(SERVICE_GUID, BluetoothCacheMode::Uncached)?
                .join()?;
            if svc_res.Status()? != GattCommunicationStatus::Success {
                bail!("BLE service discovery failed");
            }
            let services = svc_res.Services()?;
            if services.Size()? == 0 {
                bail!("WifeLink BLE service not found");
            }
            let service = services.GetAt(0)?;
            let chars_res = service
                .GetCharacteristicsWithCacheModeAsync(BluetoothCacheMode::Uncached)?
                .join()?;
            if chars_res.Status()? != GattCommunicationStatus::Success {
                bail!("BLE characteristic discovery failed");
            }
            let chars = chars_res.Characteristics()?;
            let mut ctrl_rx = None;
            let mut ctrl_tx = None;
            let mut audio_rx = None;
            for i in 0..chars.Size()? {
                let ch = chars.GetAt(i)?;
                match ch.Uuid()? {
                    CTRL_RX_GUID => ctrl_rx = Some(ch),
                    CTRL_TX_GUID => ctrl_tx = Some(ch),
                    AUDIO_RX_GUID => audio_rx = Some(ch),
                    _ => {}
                }
            }
            let ctrl_rx = ctrl_rx.ok_or_else(|| anyhow!("missing CTRL_RX characteristic"))?;
            let ctrl_tx = ctrl_tx.ok_or_else(|| anyhow!("missing CTRL_TX characteristic"))?;
            let audio_rx = audio_rx.ok_or_else(|| anyhow!("missing AUDIO_RX characteristic"))?;

            let max_audio = DEFAULT_CHUNK.max(
                service
                    .Session()
                    .and_then(|s| s.MaxPduSize())
                    .map(|pdu| (pdu as usize).saturating_sub(3))
                    .unwrap_or(DEFAULT_CHUNK),
            );

            let (tx, rx) = mpsc::channel::<Vec<u8>>(512);
            let gate = CloseGate::new();
            let frame_buf = Arc::new(Mutex::new(FrameBuffer::default()));

            let closed_n = gate.closed_tx.clone();
            let closed_rx_n = gate.closed_rx.clone();
            let tx_n = tx.clone();
            let fb_n = Arc::clone(&frame_buf);
            let value_handler = TypedEventHandler::<GattCharacteristic, GattValueChangedEventArgs>::new(
                move |_sender, args: Ref<'_, GattValueChangedEventArgs>| {
                    if *closed_rx_n.borrow() {
                        return Ok(());
                    }
                    if let Some(a) = args.as_ref() {
                        if let Ok(val) = a.CharacteristicValue() {
                            if let Ok(chunk) = bytes_from_ibuffer(&val) {
                                match fb_n.lock().feed(&chunk) {
                                    Ok(frames) => {
                                        for f in frames {
                                            if tx_n.try_send(f).is_err() {
                                                let _ = closed_n.send_replace(true);
                                                break;
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        let _ = closed_n.send_replace(true);
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                },
            );
            let notify_token = ctrl_tx.ValueChanged(&value_handler)?;

            let status = ctrl_tx
                .WriteClientCharacteristicConfigurationDescriptorAsync(
                    GattClientCharacteristicConfigurationDescriptorValue::Notify,
                )?
                .join()?;
            if status != GattCommunicationStatus::Success {
                let _ = ctrl_tx.RemoveValueChanged(notify_token);
                bail!("BLE start notify failed");
            }

            // Watch GattServicesChanged so stale cached handles trigger immediate clean reconnect.
            let closed_s = gate.closed_tx.clone();
            let svc_handler = TypedEventHandler::<BluetoothLEDevice, windows::core::IInspectable>::new(
                move |_sender, _args| {
                    let _ = closed_s.send_replace(true);
                    Ok(())
                },
            );
            let services_token = device.GattServicesChanged(&svc_handler).ok();

            Ok(Arc::new(Self {
                device,
                service,
                ctrl_rx,
                ctrl_tx,
                audio_rx,
                max_audio,
                gate,
                notify_token: Mutex::new(Some(notify_token)),
                services_token: Mutex::new(services_token),
                rx: tokio::sync::Mutex::new(rx),
                tx_drop: Mutex::new(Some(tx)),
            }))
        }

        fn write_char_blocking(ch: &GattCharacteristic, data: &[u8], with_response: bool) -> Result<()> {
            let buf = ibuffer_from_bytes(data)?;
            let opt = if with_response {
                GattWriteOption::WriteWithResponse
            } else {
                GattWriteOption::WriteWithoutResponse
            };
            let status = ch.WriteValueWithOptionAsync(&buf, opt)?.join()?;
            if status != GattCommunicationStatus::Success {
                bail!("BLE gatt write failed");
            }
            Ok(())
        }
    }

    impl BleTransport for WinRtBleConnection {
        fn max_audio_size(&self) -> usize {
            self.max_audio
        }

        fn is_closed(&self) -> bool {
            self.gate.is_closed()
        }

        fn write_ctrl<'a>(&'a self, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
            let payload = data.to_vec();
            let step = self.max_audio.min(MAX_CTRL_CHUNK).max(DEFAULT_CHUNK);
            let ch = self.ctrl_rx.clone();
            let closed_tx = self.gate.closed_tx.clone();
            let closed_rx = self.gate.closed_rx.clone();
            Box::pin(async move {
                if *closed_rx.borrow() {
                    bail!("BLE connection closed");
                }
                let res = tokio::time::timeout(
                    Duration::from_secs(3),
                    tokio::task::spawn_blocking(move || {
                        for chunk in payload.chunks(step) {
                            Self::write_char_blocking(&ch, chunk, true)?;
                        }
                        Ok::<(), anyhow::Error>(())
                    }),
                )
                .await;
                match res {
                    Ok(Ok(Ok(()))) => Ok(()),
                    _ => {
                        let _ = closed_tx.send_replace(true);
                        bail!("BLE control write failed or timed out");
                    }
                }
            })
        }

        fn write_audio<'a>(&'a self, data: &'a [u8]) -> BoxFuture<'a, Result<()>> {
            let payload = data.to_vec();
            let ch = self.audio_rx.clone();
            let closed_tx = self.gate.closed_tx.clone();
            let closed_rx = self.gate.closed_rx.clone();
            Box::pin(async move {
                if *closed_rx.borrow() {
                    bail!("BLE connection closed");
                }
                let res = tokio::time::timeout(
                    Duration::from_secs(3),
                    tokio::task::spawn_blocking(move || {
                        Self::write_char_blocking(&ch, &payload, false)
                    }),
                )
                .await;
                match res {
                    Ok(Ok(Ok(()))) => Ok(()),
                    _ => {
                        let _ = closed_tx.send_replace(true);
                        bail!("BLE audio write failed or timed out");
                    }
                }
            })
        }

        fn read_frame<'a>(&'a self) -> BoxFuture<'a, Result<Vec<u8>>> {
            let mut closed_rx = self.gate.closed_rx.clone();
            Box::pin(async move {
                if *closed_rx.borrow() {
                    bail!("BLE connection closed");
                }
                let mut rx = self.rx.lock().await;
                tokio::select! {
                    biased;
                    _ = closed_rx.wait_for(|&c| c) => bail!("BLE connection closed"),
                    item = rx.recv() => item.ok_or_else(|| anyhow!("BLE notification stream ended")),
                }
            })
        }

        fn close(&self) {
            if !self.gate.begin_teardown() {
                return;
            }
            *self.tx_drop.lock() = None;
            if let Some(tok) = self.notify_token.lock().take() {
                let _ = self.ctrl_tx.RemoveValueChanged(tok);
            }
            if let Some(tok) = self.services_token.lock().take() {
                let _ = self.device.RemoveGattServicesChanged(tok);
            }
            let _ = self.service.Close();
            let _ = self.device.Close();
        }
    }

    impl Drop for WinRtBleConnection {
        fn drop(&mut self) {
            self.close();
        }
    }

    pub async fn connect_device(address: u64, timeout: Duration) -> Result<Arc<dyn BleTransport>> {
        let conn = tokio::time::timeout(
            timeout,
            tokio::task::spawn_blocking(move || WinRtBleConnection::connect_blocking(address)),
        )
        .await
        .map_err(|_| anyhow!("BLE connect timed out"))???;
        Ok(conn)
    }
}

pub fn ble_available() -> bool {
    cfg!(windows)
}

#[cfg(windows)]
pub async fn scan_devices(timeout: std::time::Duration) -> Vec<u64> {
    winrt_impl::scan_devices(timeout).await
}

#[cfg(not(windows))]
pub async fn scan_devices(_timeout: std::time::Duration) -> Vec<u64> {
    Vec::new()
}

#[cfg(windows)]
pub async fn connect_device(
    address: u64,
    timeout: std::time::Duration,
) -> Result<Arc<dyn BleTransport>> {
    winrt_impl::connect_device(address, timeout).await
}

#[cfg(not(windows))]
pub async fn connect_device(
    _address: u64,
    _timeout: std::time::Duration,
) -> Result<Arc<dyn BleTransport>> {
    bail!("BLE central requires Windows WinRT")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_buffer_reassembles_split_and_coalesced_chunks() {
        let mut fb = FrameBuffer::default();
        let mut stream = Vec::new();
        stream.extend_from_slice(&3u32.to_be_bytes());
        stream.extend_from_slice(b"abc");
        stream.extend_from_slice(&2u32.to_be_bytes());
        stream.extend_from_slice(b"xy");

        assert!(fb.feed(&stream[..2]).unwrap().is_empty());
        let f1 = fb.feed(&stream[2..8]).unwrap();
        assert_eq!(f1, vec![b"abc".to_vec()]);
        let f2 = fb.feed(&stream[8..]).unwrap();
        assert_eq!(f2, vec![b"xy".to_vec()]);
    }

    #[test]
    fn frame_buffer_rejects_oversized_or_zero_length() {
        let mut fb = FrameBuffer::new(16);
        assert!(fb.feed(&0u32.to_be_bytes()).is_err());
        assert!(fb.feed(&32u32.to_be_bytes()).is_err());
    }

    #[tokio::test]
    async fn close_gate_runs_teardown_once_even_after_prior_fault_signal() {
        let gate = CloseGate::new();
        let mut rx = gate.closed_rx.clone();
        assert!(!gate.is_closed());

        // Simulate a fault handler (e.g. GattServicesChanged or write timeout) signaling closed first.
        gate.signal_closed();
        assert!(gate.is_closed());
        assert!(rx.wait_for(|&c| c).await.is_ok());

        // Resource teardown MUST still execute on the first close(), then become a no-op.
        assert!(gate.begin_teardown());
        assert!(!gate.begin_teardown());
    }
}
