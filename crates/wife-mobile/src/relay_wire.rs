//! Shared relay record framing (`!BQQQ`), 512B message fragmentation, `ReplayWindow`, USB & BLE wire ciphers.

use crate::ble::BleTransport;
use crate::crypto::{chacha_decrypt, chacha_encrypt, open_sealed, unb64, X25519Key};
use crate::store::Device;
use anyhow::{anyhow, bail, Result};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{watch, Notify};

pub const TRACK_CONTROL: u8 = 0;
pub const TRACK_MEDIA: u8 = 1;
pub const TRACK_WIFE: u8 = 2;
pub const TRACK_BED: u8 = 3;
pub const TRACK_SCRIPT: u8 = 4;
pub const TRACK_WIFE_STEREO: u8 = 5;
pub const TRACK_MESSAGE: u8 = 6;

pub const HEADER_SIZE: usize = 25;
pub const BLE_OVERHEAD: usize = 8 + 16;
pub const BLE_MEDIA_20MS_SIZE: usize = HEADER_SIZE + BLE_OVERHEAD + 160;
pub const MAX_RECORD: usize = 16384;
pub const MAX_MESSAGE: usize = 4 * 1024 * 1024;
pub const MESSAGE_PIECE: usize = 512;

pub const USB_HELLO: &[u8; 4] = b"WMR1";
pub const BLE_HELLO: &[u8; 4] = b"WMB1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayRecord {
    pub track: u8,
    pub route: u64,
    pub stream: u64,
    pub sample: u64,
    pub payload: Vec<u8>,
}

impl RelayRecord {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_SIZE + self.payload.len());
        out.push(self.track);
        out.extend_from_slice(&self.route.to_be_bytes());
        out.extend_from_slice(&self.stream.to_be_bytes());
        out.extend_from_slice(&self.sample.to_be_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < HEADER_SIZE {
            bail!("relay record shorter than 25-byte header");
        }
        let track = data[0];
        let route = u64::from_be_bytes(data[1..9].try_into().unwrap());
        let stream = u64::from_be_bytes(data[9..17].try_into().unwrap());
        let sample = u64::from_be_bytes(data[17..25].try_into().unwrap());
        Ok(Self {
            track,
            route,
            stream,
            sample,
            payload: data[HEADER_SIZE..].to_vec(),
        })
    }
}

pub fn frame_be32(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(data);
    out
}

pub async fn read_framed_record<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let size = u32::from_be_bytes(len_buf) as usize;
    if size == 0 || size > MAX_RECORD {
        bail!("invalid framed record length: {size}");
    }
    let mut body = vec![0u8; size];
    reader.read_exact(&mut body).await?;
    Ok(body)
}

pub fn encode_metadata<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(value)?)
}

/// Reassembles 512-byte fragmented JSON messages (`TRACK_MESSAGE`) up to `MAX_MESSAGE`.
#[derive(Debug, Default)]
pub struct MessageParts {
    stream: u64,
    index: u64,
    data: Vec<u8>,
}

impl MessageParts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, rec: &RelayRecord) -> Result<Option<Value>> {
        let index = rec.sample >> 1;
        let is_last = (rec.sample & 1) != 0;
        let stream_ok = if index != 0 {
            rec.stream == self.stream
        } else {
            rec.stream > self.stream
        };
        if rec.route != 0
            || rec.stream == 0
            || rec.payload.is_empty()
            || rec.payload.len() > MESSAGE_PIECE
            || index != self.index
            || !stream_ok
            || self.data.len() + rec.payload.len() > MAX_MESSAGE
        {
            bail!("invalid relay message fragment");
        }
        self.stream = rec.stream;
        self.data.extend_from_slice(&rec.payload);
        if !is_last {
            self.index += 1;
            return Ok(None);
        }
        let raw = std::mem::take(&mut self.data);
        self.index = 0;
        let parsed: Value = serde_json::from_slice(&raw)?;
        if !parsed.is_object() {
            bail!("relay message is not a JSON object");
        }
        Ok(Some(parsed))
    }
}

/// 64-packet sliding anti-replay window.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReplayWindow {
    highest: u64,
    mask: u64,
}

impl ReplayWindow {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fresh(&self, seq: u64) -> bool {
        if seq == 0 {
            return false;
        }
        if seq > self.highest {
            return true;
        }
        let delta = self.highest - seq;
        delta < 64 && (self.mask & (1u64 << delta)) == 0
    }

    pub fn accept(&mut self, seq: u64) {
        if seq > self.highest {
            let shift = seq - self.highest;
            self.mask = if shift < 64 {
                (self.mask << shift) | 1
            } else {
                1
            };
            self.highest = seq;
        } else {
            let delta = self.highest - seq;
            if delta < 64 {
                self.mask |= 1u64 << delta;
            }
        }
    }
}

pub fn usb_keys(
    pc_key: &X25519Key,
    phone_pub: &[u8; 32],
    link_key: &[u8; 32],
    hello: &[u8],
) -> Result<([u8; 32], [u8; 32])> {
    pc_key.relay_keys(b"relay/usb/1", phone_pub, link_key, hello)
}

pub fn ble_keys(
    pc_key: &X25519Key,
    phone_pub: &[u8; 32],
    link_key: &[u8; 32],
    hello: &[u8],
) -> Result<([u8; 32], [u8; 32])> {
    pc_key.relay_keys(b"relay/ble/1", phone_pub, link_key, hello)
}

fn counter_nonce_u96(counter: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[4..12].copy_from_slice(&counter.to_be_bytes());
    nonce
}

// --- USB Encrypted Wire (WMR1) ---

struct UsbQueues {
    closed: bool,
    sent: u64,
    ctrl: VecDeque<Vec<u8>>,
    audio: VecDeque<Vec<u8>>,
    messages: VecDeque<(u64, Vec<u8>)>,
    message_bytes: usize,
    message_offset: usize,
    message_id: u64,
}

pub struct UsbWire {
    pub device: Device,
    pub session_messages: bool,
    out_key: [u8; 32],
    in_key: [u8; 32],
    queues: Mutex<UsbQueues>,
    wake: Notify,
    closed_tx: watch::Sender<bool>,
    closed_rx: watch::Receiver<bool>,
    reader_state: tokio::sync::Mutex<(Box<dyn AsyncRead + Unpin + Send>, u64)>,
    parts: Mutex<MessageParts>,
    writer_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl UsbWire {
    pub async fn authenticate<R, W>(
        mut reader: R,
        mut writer: W,
        devices: &HashMap<[u8; 8], Device>,
    ) -> Result<Arc<Self>>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let key = X25519Key::generate()?;
        let mut hello = [0u8; 36];
        hello[..4].copy_from_slice(USB_HELLO);
        hello[4..36].copy_from_slice(&key.public_bytes());
        writer.write_all(&frame_be32(&hello)).await?;
        writer.flush().await?;

        let answer = read_framed_record(&mut reader).await?;
        if answer.len() < 8 + 28 {
            bail!("short usb handshake answer");
        }
        let mut dev_id = [0u8; 8];
        dev_id.copy_from_slice(&answer[..8]);
        let device = devices
            .get(&dev_id)
            .cloned()
            .ok_or_else(|| anyhow!("unpaired usb phone"))?;
        let mut aad = [0u8; 44];
        aad[..36].copy_from_slice(&hello);
        aad[36..44].copy_from_slice(&device.dev);
        let sealed = open_sealed(&device.key, &answer[8..], &aad)?;
        let peer_vec = unb64(
            sealed
                .get("e")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("missing peer key in usb answer"))?,
        )?;
        if peer_vec.len() != 32 {
            bail!("invalid peer key length");
        }
        let mut peer_pub = [0u8; 32];
        peer_pub.copy_from_slice(&peer_vec);
        let (out_key, in_key) = usb_keys(&key, &peer_pub, &device.key, &hello)?;
        let session_messages = sealed.get("messages").and_then(Value::as_bool) == Some(true);

        let (closed_tx, closed_rx) = watch::channel(false);
        let wire = Arc::new(Self {
            device,
            session_messages,
            out_key,
            in_key,
            queues: Mutex::new(UsbQueues {
                closed: false,
                sent: 0,
                ctrl: VecDeque::new(),
                audio: VecDeque::new(),
                messages: VecDeque::new(),
                message_bytes: 0,
                message_offset: 0,
                message_id: 0,
            }),
            wake: Notify::new(),
            closed_tx,
            closed_rx,
            reader_state: tokio::sync::Mutex::new((Box::new(reader), 0)),
            parts: Mutex::new(MessageParts::new()),
            writer_handle: Mutex::new(None),
        });

        let pump_wire = Arc::clone(&wire);
        let handle = tokio::spawn(async move {
            pump_wire.pump_writer(writer).await;
        });
        *wire.writer_handle.lock() = Some(handle);
        Ok(wire)
    }

    pub fn is_closed(&self) -> bool {
        *self.closed_rx.borrow() || self.queues.lock().closed
    }

    pub fn send_record(&self, data: Vec<u8>) -> bool {
        if data.len() + 16 > MAX_RECORD {
            return false;
        }
        let overflow = {
            let mut q = self.queues.lock();
            if q.closed {
                return false;
            }
            if data.first() == Some(&TRACK_MEDIA) {
                if q.audio.len() >= 8 {
                    q.audio.pop_front();
                }
                q.audio.push_back(data);
                false
            } else if q.ctrl.len() >= 4096 {
                true
            } else {
                q.ctrl.push_back(data);
                false
            }
        };
        if overflow {
            self.close();
            return false;
        }
        self.wake.notify_one();
        true
    }

    pub fn send_message_json<T: Serialize>(&self, msg: &T) -> bool {
        if !self.session_messages || self.is_closed() {
            return false;
        }
        let Ok(bytes) = encode_metadata(msg) else {
            return false;
        };
        self.send_message_bytes(bytes)
    }

    pub fn send_message_bytes(&self, data: Vec<u8>) -> bool {
        if !self.session_messages || data.is_empty() || data.len() > MAX_MESSAGE {
            return false;
        }
        let overflow = {
            let mut q = self.queues.lock();
            if q.closed {
                return false;
            }
            if q.message_bytes + data.len() > 2 * MAX_MESSAGE {
                true
            } else {
                q.message_id += 1;
                let sid = q.message_id;
                q.message_bytes += data.len();
                q.messages.push_back((sid, data));
                false
            }
        };
        if overflow {
            self.close();
            return false;
        }
        self.wake.notify_one();
        true
    }

    pub fn feed_message_part(&self, rec: &RelayRecord) -> Result<Option<Value>> {
        self.parts.lock().feed(rec)
    }

    pub async fn receive(&self) -> Result<Vec<u8>> {
        let mut closed_rx = self.closed_rx.clone();
        if *closed_rx.borrow() {
            bail!("usb wire closed");
        }
        let mut state = self.reader_state.lock().await;
        let encrypted = tokio::select! {
            biased;
            _ = closed_rx.wait_for(|&c| c) => bail!("usb wire closed"),
            res = read_framed_record(&mut state.0) => res?,
        };
        state.1 += 1;
        let nonce = counter_nonce_u96(state.1);
        chacha_decrypt(&self.in_key, &nonce, &encrypted, USB_HELLO)
    }

    pub fn close(&self) {
        let mut q = self.queues.lock();
        q.closed = true;
        q.ctrl.clear();
        q.audio.clear();
        q.messages.clear();
        q.message_bytes = 0;
        q.message_offset = 0;
        drop(q);
        let _ = self.closed_tx.send_replace(true);
        self.wake.notify_one();
        if let Some(h) = self.writer_handle.lock().take() {
            h.abort();
        }
    }

    async fn pump_writer<W: AsyncWrite + Unpin>(&self, mut writer: W) {
        loop {
            let batch = {
                let mut guard = self.queues.lock();
                let q = &mut *guard;
                if q.closed {
                    return;
                }
                let mut out = Vec::new();
                for _ in 0..4 {
                    let next_plain = if let Some(a) = q.audio.pop_front() {
                        Some(a)
                    } else if let Some(c) = q.ctrl.pop_front() {
                        Some(c)
                    } else {
                        next_message_piece(&mut q.messages, &mut q.message_offset, &mut q.message_bytes)
                    };
                    let Some(plain) = next_plain else {
                        break;
                    };
                    q.sent += 1;
                    let nonce = counter_nonce_u96(q.sent);
                    if let Ok(enc) = chacha_encrypt(&self.out_key, &nonce, &plain, USB_HELLO) {
                        out.push(frame_be32(&enc));
                    }
                }
                out
            };
            if batch.is_empty() {
                self.wake.notified().await;
                continue;
            }
            for framed in batch {
                if writer.write_all(&framed).await.is_err() {
                    self.close();
                    return;
                }
            }
            if writer.flush().await.is_err() {
                self.close();
                return;
            }
        }
    }
}

fn next_message_piece(
    messages: &mut VecDeque<(u64, Vec<u8>)>,
    offset: &mut usize,
    total_bytes: &mut usize,
) -> Option<Vec<u8>> {
    let (sid, data) = messages.front()?;
    let start = *offset;
    let end = (start + MESSAGE_PIECE).min(data.len());
    let last = end >= data.len();
    let sample = ((start / MESSAGE_PIECE) as u64) * 2 + u64::from(last);
    let rec = RelayRecord {
        track: TRACK_MESSAGE,
        route: 0,
        stream: *sid,
        sample,
        payload: data[start..end].to_vec(),
    };
    if last {
        let (_, removed) = messages.pop_front().unwrap();
        *total_bytes = total_bytes.saturating_sub(removed.len());
        *offset = 0;
    } else {
        *offset = end;
    }
    Some(rec.encode())
}

// --- BLE Encrypted Wire (WMB1) ---

struct BleQueues {
    closed: bool,
    sent: u64,
    ctrl: VecDeque<Vec<u8>>,
    audio: VecDeque<Vec<u8>>,
    messages: VecDeque<(u64, Vec<u8>)>,
    message_bytes: usize,
    message_offset: usize,
    message_id: u64,
}

pub struct BleWire {
    pub device: Device,
    pub session_messages: bool,
    pub media_20ms: bool,
    conn: Arc<dyn BleTransport>,
    out_key: [u8; 32],
    in_key: [u8; 32],
    window: Mutex<ReplayWindow>,
    parts: Mutex<MessageParts>,
    queues: Mutex<BleQueues>,
    wake: Notify,
    writer_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl BleWire {
    pub async fn authenticate(
        conn: Arc<dyn BleTransport>,
        devices: &HashMap<[u8; 8], Device>,
    ) -> Result<Arc<Self>> {
        let key = X25519Key::generate()?;
        let mut hello = [0u8; 36];
        hello[..4].copy_from_slice(BLE_HELLO);
        hello[4..36].copy_from_slice(&key.public_bytes());
        conn.write_ctrl(&frame_be32(&hello)).await?;

        let answer = conn.read_frame().await?;
        if answer.len() < 8 + 28 {
            bail!("short ble handshake answer");
        }
        let mut dev_id = [0u8; 8];
        dev_id.copy_from_slice(&answer[..8]);
        let device = devices
            .get(&dev_id)
            .cloned()
            .ok_or_else(|| anyhow!("unpaired ble phone"))?;
        let mut aad = [0u8; 44];
        aad[..36].copy_from_slice(&hello);
        aad[36..44].copy_from_slice(&device.dev);
        let sealed = open_sealed(&device.key, &answer[8..], &aad)?;
        let peer_vec = unb64(
            sealed
                .get("e")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("missing peer key in ble answer"))?,
        )?;
        if peer_vec.len() != 32 {
            bail!("invalid peer key length");
        }
        let mut peer_pub = [0u8; 32];
        peer_pub.copy_from_slice(&peer_vec);
        let (out_key, in_key) = ble_keys(&key, &peer_pub, &device.key, &hello)?;
        let session_messages = sealed.get("messages").and_then(Value::as_bool) == Some(true);
        let media_20ms = sealed.get("media_20ms").and_then(Value::as_bool) == Some(true);

        let wire = Arc::new(Self {
            device,
            session_messages,
            media_20ms,
            conn,
            out_key,
            in_key,
            window: Mutex::new(ReplayWindow::new()),
            parts: Mutex::new(MessageParts::new()),
            queues: Mutex::new(BleQueues {
                closed: false,
                sent: 0,
                ctrl: VecDeque::new(),
                audio: VecDeque::new(),
                messages: VecDeque::new(),
                message_bytes: 0,
                message_offset: 0,
                message_id: 0,
            }),
            wake: Notify::new(),
            writer_handle: Mutex::new(None),
        });

        let drain_wire = Arc::clone(&wire);
        let handle = tokio::spawn(async move {
            drain_wire.drain_loop().await;
        });
        *wire.writer_handle.lock() = Some(handle);
        Ok(wire)
    }

    pub fn is_closed(&self) -> bool {
        self.queues.lock().closed || self.conn.is_closed()
    }

    pub fn max_audio_size(&self) -> usize {
        self.conn.max_audio_size()
    }

    pub fn send_record(&self, data: Vec<u8>, reliable: bool) -> bool {
        if data.len() + BLE_OVERHEAD > MAX_RECORD {
            return false;
        }
        let mut q = self.queues.lock();
        if q.closed || self.conn.is_closed() {
            return false;
        }
        if reliable {
            if q.ctrl.len() >= 64 {
                return false;
            }
            q.ctrl.push_back(data);
        } else {
            if q.audio.len() >= 8 {
                q.audio.pop_front();
            }
            q.audio.push_back(data);
        }
        drop(q);
        self.wake.notify_one();
        true
    }

    pub fn send_message_json<T: Serialize>(&self, msg: &T) -> bool {
        if !self.session_messages || self.is_closed() {
            return false;
        }
        let Ok(data) = encode_metadata(msg) else {
            return false;
        };
        if data.len() > MAX_MESSAGE {
            return false;
        }
        let mut q = self.queues.lock();
        if q.closed || q.message_bytes + data.len() > 2 * MAX_MESSAGE {
            return false;
        }
        q.message_id += 1;
        let sid = q.message_id;
        q.message_bytes += data.len();
        q.messages.push_back((sid, data));
        drop(q);
        self.wake.notify_one();
        true
    }

    pub fn feed_message_part(&self, rec: &RelayRecord) -> Result<Option<Value>> {
        self.parts.lock().feed(rec)
    }

    fn seal_packet(&self, seq: u64, plain: &[u8]) -> Result<Vec<u8>> {
        let seq_bytes = seq.to_be_bytes();
        let mut nonce = [0u8; 12];
        nonce[4..12].copy_from_slice(&seq_bytes);
        let mut aad = [0u8; 12];
        aad[..4].copy_from_slice(BLE_HELLO);
        aad[4..12].copy_from_slice(&seq_bytes);
        let ct = chacha_encrypt(&self.out_key, &nonce, plain, &aad)?;
        let mut out = Vec::with_capacity(8 + ct.len());
        out.extend_from_slice(&seq_bytes);
        out.extend_from_slice(&ct);
        Ok(out)
    }

    async fn flush_audio_datagrams(&self) -> Result<()> {
        let max_audio = self.conn.max_audio_size();
        loop {
            let next = {
                let mut q = self.queues.lock();
                if q.closed {
                    return Ok(());
                }
                let fits = q
                    .audio
                    .front()
                    .is_some_and(|a| a.len() + BLE_OVERHEAD <= max_audio);
                if fits {
                    let plain = q.audio.pop_front().unwrap();
                    q.sent += 1;
                    Some((q.sent, plain))
                } else {
                    None
                }
            };
            let Some((seq, plain)) = next else {
                break;
            };
            let sealed = self.seal_packet(seq, &plain)?;
            self.conn.write_audio(&sealed).await?;
        }
        Ok(())
    }

    async fn drain_loop(&self) {
        loop {
            if self.flush_audio_datagrams().await.is_err() {
                self.close();
                return;
            }
            let max_audio = self.conn.max_audio_size();
            let next = {
                let mut guard = self.queues.lock();
                let q = &mut *guard;
                if q.closed {
                    return;
                }
                let plain = if let Some(c) = q.ctrl.pop_front() {
                    Some(c)
                } else if q
                    .audio
                    .front()
                    .is_some_and(|a| a.len() + BLE_OVERHEAD > max_audio)
                {
                    q.audio.pop_front()
                } else {
                    next_message_piece(
                        &mut q.messages,
                        &mut q.message_offset,
                        &mut q.message_bytes,
                    )
                };
                if let Some(p) = plain {
                    q.sent += 1;
                    Some((q.sent, p))
                } else {
                    None
                }
            };
            let Some((seq, plain)) = next else {
                self.wake.notified().await;
                continue;
            };
            let Ok(sealed) = self.seal_packet(seq, &plain) else {
                self.close();
                return;
            };
            if self.conn.write_ctrl(&frame_be32(&sealed)).await.is_err() {
                self.close();
                return;
            }
        }
    }

    pub async fn receive(&self) -> Result<Vec<u8>> {
        loop {
            let packet = self.conn.read_frame().await?;
            if packet.len() < 8 + 16 {
                bail!("short ble encrypted packet");
            }
            let seq_bytes = &packet[..8];
            let seq = u64::from_be_bytes(seq_bytes.try_into().unwrap());
            if !self.window.lock().fresh(seq) {
                continue;
            }
            let mut nonce = [0u8; 12];
            nonce[4..12].copy_from_slice(seq_bytes);
            let mut aad = [0u8; 12];
            aad[..4].copy_from_slice(BLE_HELLO);
            aad[4..12].copy_from_slice(seq_bytes);
            let plain = chacha_decrypt(&self.in_key, &nonce, &packet[8..], &aad)?;
            self.window.lock().accept(seq);
            return Ok(plain);
        }
    }

    pub fn close(&self) {
        let mut q = self.queues.lock();
        if q.closed {
            return;
        }
        q.closed = true;
        q.ctrl.clear();
        q.audio.clear();
        q.messages.clear();
        drop(q);
        self.wake.notify_one();
        if let Some(h) = self.writer_handle.lock().take() {
            h.abort();
        }
        self.conn.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn relay_record_and_message_parts_roundtrip() {
        let rec = RelayRecord {
            track: TRACK_MEDIA,
            route: 42,
            stream: 7,
            sample: 960,
            payload: vec![1, 2, 3, 4],
        };
        let encoded = rec.encode();
        assert_eq!(encoded.len(), HEADER_SIZE + 4);
        assert_eq!(RelayRecord::decode(&encoded).unwrap(), rec);

        let full = serde_json::to_vec(&json!({"type": "say", "text": "a".repeat(1200)})).unwrap();
        let mut parts = MessageParts::new();
        let chunks: Vec<&[u8]> = full.chunks(MESSAGE_PIECE).collect();
        assert_eq!(chunks.len(), 3);
        let mut assembled = None;
        for (idx, chunk) in chunks.iter().enumerate() {
            let last = idx + 1 == chunks.len();
            let piece = RelayRecord {
                track: TRACK_MESSAGE,
                route: 0,
                stream: 1,
                sample: ((idx as u64) << 1) | u64::from(last),
                payload: chunk.to_vec(),
            };
            assembled = parts.feed(&piece).unwrap();
        }
        assert_eq!(assembled.unwrap()["text"].as_str().unwrap().len(), 1200);
    }

    #[test]
    fn replay_window_tracks_64_packet_horizon() {
        let mut w = ReplayWindow::new();
        assert!(!w.fresh(0));
        assert!(w.fresh(1));
        w.accept(1);
        assert!(!w.fresh(1));
        assert!(w.fresh(64));
        w.accept(64);
        assert!(w.fresh(2));
        w.accept(2);
        assert!(!w.fresh(2));
        w.accept(65);
        // Packet 1 is now 64 behind 65 -> outside window.
        assert!(!w.fresh(1));
        assert!(w.fresh(3));
    }

    #[tokio::test]
    async fn usb_wire_authenticates_and_exchanges_encrypted_records() {
        use crate::crypto::{b64, seal_json};
        use tokio::io::AsyncWriteExt;

        let (pc_side, mut phone_side) = tokio::io::duplex(64 * 1024);
        let dev = Device {
            dev: [1, 2, 3, 4, 5, 6, 7, 8],
            name: "iPhone".to_owned(),
            key: [0x55u8; 32],
            paired: 1.0,
        };
        let mut devices = HashMap::new();
        devices.insert(dev.dev, dev.clone());

        let phone_dev = dev.clone();
        let phone_task = tokio::spawn(async move {
            let hello = read_framed_record(&mut phone_side).await.unwrap();
            assert_eq!(&hello[..4], USB_HELLO);
            let mut pc_pub = [0u8; 32];
            pc_pub.copy_from_slice(&hello[4..36]);

            let phone_key = X25519Key::generate().unwrap();
            let mut aad = [0u8; 44];
            aad[..36].copy_from_slice(&hello);
            aad[36..44].copy_from_slice(&phone_dev.dev);
            let sealed = seal_json(
                &phone_dev.key,
                &json!({"e": b64(&phone_key.public_bytes()), "messages": true}),
                &aad,
            )
            .unwrap();
            let mut answer = Vec::with_capacity(8 + sealed.len());
            answer.extend_from_slice(&phone_dev.dev);
            answer.extend_from_slice(&sealed);
            phone_side.write_all(&frame_be32(&answer)).await.unwrap();
            phone_side.flush().await.unwrap();

            // Phone derives identical keys using info = b"relay/usb/1" || hello || phone_pub.
            let shared = phone_key.dh(&pc_pub).unwrap();
            let mut ikm = [0u8; 64];
            ikm[..32].copy_from_slice(&shared);
            ikm[32..].copy_from_slice(&phone_dev.key);
            let mut info = Vec::new();
            info.extend_from_slice(b"relay/usb/1");
            info.extend_from_slice(&hello);
            info.extend_from_slice(&phone_key.public_bytes());
            let (pc_out, pc_in) = crate::crypto::hk64(&ikm, &info).unwrap();

            // Receive one encrypted record sent by PC.
            let enc_from_pc = read_framed_record(&mut phone_side).await.unwrap();
            let plain = chacha_decrypt(&pc_out, &counter_nonce_u96(1), &enc_from_pc, USB_HELLO).unwrap();
            let rec = RelayRecord::decode(&plain).unwrap();
            assert_eq!(rec.track, TRACK_CONTROL);

            // Send one encrypted reply back to PC.
            let reply_rec = RelayRecord {
                track: TRACK_CONTROL,
                route: rec.route,
                stream: 0,
                sample: 0,
                payload: br#"{"action":"ready","on":true}"#.to_vec(),
            };
            let enc_reply =
                chacha_encrypt(&pc_in, &counter_nonce_u96(1), &reply_rec.encode(), USB_HELLO).unwrap();
            phone_side.write_all(&frame_be32(&enc_reply)).await.unwrap();
            phone_side.flush().await.unwrap();
        });

        let (r, w) = tokio::io::split(pc_side);
        let wire = UsbWire::authenticate(r, w, &devices).await.unwrap();
        assert!(wire.session_messages);
        let offer = RelayRecord {
            track: TRACK_CONTROL,
            route: 77,
            stream: 0,
            sample: 0,
            payload: br#"{"action":"offer"}"#.to_vec(),
        };
        assert!(wire.send_record(offer.encode()));
        let back = wire.receive().await.unwrap();
        let decoded = RelayRecord::decode(&back).unwrap();
        assert_eq!(decoded.route, 77);
        assert!(decoded.payload.starts_with(br#"{"action":"ready""#));
        wire.close();
        drop(wire);
        phone_task.await.unwrap();
    }

    #[test]
    fn message_parts_resets_after_corrupt_final_json() {
        let mut parts = MessageParts::new();
        let bad = RelayRecord {
            track: TRACK_MESSAGE,
            route: 0,
            stream: 1,
            sample: 1, // index 0, is_last = true
            payload: b"{not-valid-json".to_vec(),
        };
        assert!(parts.feed(&bad).is_err());

        // Subsequent valid stream must reassemble cleanly without leftover corrupt bytes.
        let good = RelayRecord {
            track: TRACK_MESSAGE,
            route: 0,
            stream: 2,
            sample: 1,
            payload: br#"{"type":"hello"}"#.to_vec(),
        };
        let parsed = parts.feed(&good).unwrap().unwrap();
        assert_eq!(parsed["type"], "hello");
    }

    #[tokio::test]
    async fn usb_wire_close_cancels_pending_receive_immediately() {
        use crate::crypto::{b64, seal_json};
        use tokio::io::AsyncWriteExt;

        let (pc_side, mut phone_side) = tokio::io::duplex(4096);
        let dev = Device {
            dev: [9; 8],
            name: "iPhone".to_owned(),
            key: [0x33u8; 32],
            paired: 1.0,
        };
        let mut devices = HashMap::new();
        devices.insert(dev.dev, dev.clone());

        let phone_dev = dev.clone();
        let _phone_hold = tokio::spawn(async move {
            let hello = read_framed_record(&mut phone_side).await.unwrap();
            let phone_key = X25519Key::generate().unwrap();
            let mut aad = [0u8; 44];
            aad[..36].copy_from_slice(&hello);
            aad[36..44].copy_from_slice(&phone_dev.dev);
            let sealed = seal_json(
                &phone_dev.key,
                &json!({"e": b64(&phone_key.public_bytes()), "messages": true}),
                &aad,
            )
            .unwrap();
            let mut answer = Vec::with_capacity(8 + sealed.len());
            answer.extend_from_slice(&phone_dev.dev);
            answer.extend_from_slice(&sealed);
            phone_side.write_all(&frame_be32(&answer)).await.unwrap();
            phone_side.flush().await.unwrap();
            // Keep socket open without sending anything to prove close() wakes receive().
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        });

        let (r, w) = tokio::io::split(pc_side);
        let wire = UsbWire::authenticate(r, w, &devices).await.unwrap();
        let w_close = Arc::clone(&wire);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            w_close.close();
        });
        let res = tokio::time::timeout(std::time::Duration::from_millis(500), wire.receive())
            .await
            .expect("receive must not block after close()");
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn usb_wire_close_before_first_poll_and_overflow_wakes_receive() {
        use crate::crypto::{b64, seal_json};
        use tokio::io::AsyncWriteExt;

        async fn open_stalled_wire() -> (Arc<UsbWire>, tokio::task::JoinHandle<()>) {
            let (pc_side, mut phone_side) = tokio::io::duplex(4096);
            let dev = Device {
                dev: [10; 8],
                name: "iPhone".to_owned(),
                key: [0x44u8; 32],
                paired: 1.0,
            };
            let mut devices = HashMap::new();
            devices.insert(dev.dev, dev.clone());
            let phone_dev = dev.clone();
            let hold = tokio::spawn(async move {
                let hello = read_framed_record(&mut phone_side).await.unwrap();
                let phone_key = X25519Key::generate().unwrap();
                let mut aad = [0u8; 44];
                aad[..36].copy_from_slice(&hello);
                aad[36..44].copy_from_slice(&phone_dev.dev);
                let sealed = seal_json(
                    &phone_dev.key,
                    &json!({"e": b64(&phone_key.public_bytes()), "messages": true}),
                    &aad,
                )
                .unwrap();
                let mut answer = Vec::with_capacity(8 + sealed.len());
                answer.extend_from_slice(&phone_dev.dev);
                answer.extend_from_slice(&sealed);
                phone_side.write_all(&frame_be32(&answer)).await.unwrap();
                phone_side.flush().await.unwrap();
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            });
            let (r, w) = tokio::io::split(pc_side);
            (UsbWire::authenticate(r, w, &devices).await.unwrap(), hold)
        }

        // Case 1: close() fires BEFORE the created receive() future is polled even once.
        let (wire1, hold1) = open_stalled_wire().await;
        let fut = wire1.receive();
        wire1.close();
        let res1 = tokio::time::timeout(std::time::Duration::from_millis(500), fut)
            .await
            .expect("level-triggered watch must never lose wakeup");
        assert!(res1.is_err());
        hold1.abort();

        // Case 2: message queue overflow triggers close() and wakes blocked receive().
        let (wire2, hold2) = open_stalled_wire().await;
        let w_over = Arc::clone(&wire2);
        let recv_task = tokio::spawn(async move { w_over.receive().await });
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let big = vec![b'a'; MAX_MESSAGE];
        assert!(wire2.send_message_bytes(big.clone()));
        assert!(wire2.send_message_bytes(big.clone()));
        assert!(!wire2.send_message_bytes(big));
        assert!(wire2.is_closed());
        let res2 = tokio::time::timeout(std::time::Duration::from_millis(500), recv_task)
            .await
            .expect("overflow must wake blocked receive()")
            .unwrap();
        assert!(res2.is_err());
        hold2.abort();
    }
}
