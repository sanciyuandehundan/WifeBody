//! Pure-Rust Opus codec (`opus2` + `mousiki`), windowed-sinc resampler, `MicIn`, and 20ms paced `VoiceOut` with sleep-bed ducking.

use crate::crypto::{b64, unb64};
use anyhow::{anyhow, bail, Result};
use opus2::{Application, Bitrate, Channels, Decoder, Encoder};
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const VOICE_RATE: u32 = 48_000;
pub const VOICE_FRAME_SAMPLES: usize = 960; // 20 ms at 48 kHz
pub const MIC_RATE: u32 = 16_000;
pub const MIC_FRAME_BYTES: usize = 640; // 20 ms of 16 kHz mono s16le
pub const TAIL_DELAY: Duration = Duration::from_millis(200);

pub const DUCK_SPEAKING: f32 = 0.22;
pub const DUCK_SILENT: f32 = 1.0;
pub const DUCK_ATTACK_SECS: f32 = 0.16;
pub const DUCK_RELEASE_SECS: f32 = 1.05;

pub fn pack_opus_frames(frames: &[Vec<u8>]) -> String {
    let total: usize = frames.iter().map(|f| 2 + f.len()).sum();
    let mut raw = Vec::with_capacity(total);
    for frame in frames {
        raw.extend_from_slice(&(frame.len() as u16).to_be_bytes());
        raw.extend_from_slice(frame);
    }
    b64(&raw)
}

pub fn unpack_opus_frames(text: &str) -> Result<Vec<Vec<u8>>> {
    let data = unb64(text)?;
    let mut frames = Vec::new();
    let mut at = 0usize;
    while at + 2 <= data.len() {
        let size = u16::from_be_bytes([data[at], data[at + 1]]) as usize;
        let end = at + 2 + size;
        if end > data.len() {
            break;
        }
        frames.push(data[at + 2..end].to_vec());
        at = end;
    }
    Ok(frames)
}

pub fn encode_wav_mono_s16(pcm_le: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = pcm_le.len() as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + pcm_le.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm_le);
    out
}

pub fn decode_wav_s16(wav_bytes: &[u8]) -> Result<(Vec<i16>, u32, usize)> {
    if wav_bytes.len() < 44 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header");
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0usize;
    let mut bits_per_sample = 0u16;
    let mut pcm_slice: Option<&[u8]> = None;

    while pos + 8 <= wav_bytes.len() {
        let id = &wav_bytes[pos..pos + 4];
        let size = u32::from_le_bytes(wav_bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = (body_start + size).min(wav_bytes.len());
        if id == b"fmt " && body_end - body_start >= 16 {
            channels = u16::from_le_bytes([wav_bytes[body_start + 2], wav_bytes[body_start + 3]]) as usize;
            sample_rate = u32::from_le_bytes(
                wav_bytes[body_start + 4..body_start + 8].try_into().unwrap(),
            );
            bits_per_sample =
                u16::from_le_bytes([wav_bytes[body_start + 14], wav_bytes[body_start + 15]]);
        } else if id == b"data" {
            pcm_slice = Some(&wav_bytes[body_start..body_end]);
            break;
        }
        pos = body_start + size + (size & 1);
    }
    if bits_per_sample != 16 || sample_rate == 0 || channels == 0 {
        bail!("unsupported WAV format (requires 16-bit PCM)");
    }
    let raw = pcm_slice.ok_or_else(|| anyhow!("missing WAV data chunk"))?;
    let samples = bytes_le_to_i16(raw);
    Ok((samples, sample_rate, channels))
}

pub fn bytes_le_to_i16(data: &[u8]) -> Vec<i16> {
    data.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub fn i16_to_bytes_le(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Streaming windowed-sinc resampler for interleaved multi-channel s16 PCM (zero external C deps).
pub struct SincResampler {
    in_rate: u32,
    out_rate: u32,
    channels: usize,
    ratio: f64,
    pos: f64,
    history: Vec<f32>,
}

const SINC_HALF_TAPS: isize = 8;

impl SincResampler {
    pub fn new(in_rate: u32, out_rate: u32, channels: usize) -> Self {
        let ratio = in_rate as f64 / out_rate as f64;
        Self {
            in_rate,
            out_rate,
            channels: channels.max(1),
            ratio,
            pos: SINC_HALF_TAPS as f64,
            history: vec![0.0; (SINC_HALF_TAPS as usize) * channels.max(1)],
        }
    }

    pub fn resample_chunk(&mut self, input: &[i16], last: bool) -> Vec<i16> {
        if self.in_rate == self.out_rate {
            return input.to_vec();
        }
        let ch = self.channels;
        for &s in input {
            self.history.push(s as f32);
        }
        if last {
            let pad = (SINC_HALF_TAPS as usize) * ch;
            self.history.resize(self.history.len() + pad, 0.0);
        }
        let total_frames = self.history.len() / ch;
        let limit = total_frames.saturating_sub(SINC_HALF_TAPS as usize) as f64;
        let cutoff = if self.ratio > 1.0 { 1.0 / self.ratio } else { 1.0 };
        let mut out = Vec::new();

        while self.pos < limit {
            let center = self.pos.floor() as isize;
            let frac = self.pos - center as f64;
            let mut acc = [0.0f64; 8];
            let mut norm = 0.0f64;
            for tap in -SINC_HALF_TAPS..=SINC_HALF_TAPS {
                let idx = center + tap;
                if idx < 0 || (idx as usize) >= total_frames {
                    continue;
                }
                let x = (tap as f64) - frac;
                let w = hann_sinc(x, cutoff, SINC_HALF_TAPS as f64);
                norm += w;
                let base = (idx as usize) * ch;
                for c in 0..ch.min(8) {
                    acc[c] += (self.history[base + c] as f64) * w;
                }
            }
            let inv = if norm.abs() > 1e-9 { 1.0 / norm } else { 1.0 };
            for c in 0..ch.min(8) {
                let v = (acc[c] * inv).round().clamp(-32768.0, 32767.0) as i16;
                out.push(v);
            }
            self.pos += self.ratio;
        }

        let consume = (self.pos.floor() as isize - SINC_HALF_TAPS).max(0) as usize;
        if consume > 0 && consume * ch <= self.history.len() {
            self.history.drain(..consume * ch);
            self.pos -= consume as f64;
        }
        out
    }
}

fn hann_sinc(x: f64, cutoff: f64, half_width: f64) -> f64 {
    if x.abs() >= half_width {
        return 0.0;
    }
    let window = 0.5 * (1.0 + (std::f64::consts::PI * x / half_width).cos());
    let sx = x * cutoff;
    let sinc = if sx.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * sx;
        px.sin() / px
    };
    sinc * cutoff * window
}

/// Low-delay Opus encoder for wireless/BLE desktop relay (48 kHz, 10ms/20ms, 64kbps stereo / 32kbps mono).
pub struct RelayOpusEncoder {
    encoder: Encoder,
    channels: usize,
    frame_samples: usize,
}

impl RelayOpusEncoder {
    pub fn new(channels: usize, bluetooth_cbr: bool, frame_ms: u32) -> Result<Self> {
        let ch = if channels == 1 {
            Channels::Mono
        } else {
            Channels::Stereo
        };
        let mut encoder = Encoder::new(VOICE_RATE, ch, Application::LowDelay)
            .map_err(|e| anyhow!("opus encoder init failed: {e}"))?;
        let bps = if channels == 1 { 32_000 } else { 64_000 };
        encoder
            .set_bitrate(Bitrate::Bits(bps))
            .map_err(|e| anyhow!("opus set_bitrate failed: {e}"))?;
        if bluetooth_cbr {
            encoder
                .set_vbr(false)
                .map_err(|e| anyhow!("opus set_vbr(false) failed: {e}"))?;
        }
        let frame_samples = ((VOICE_RATE as usize) * (frame_ms as usize)) / 1000;
        Ok(Self {
            encoder,
            channels: if channels == 1 { 1 } else { 2 },
            frame_samples,
        })
    }

    pub fn encode_pcm_le(&mut self, pcm_le: &[u8]) -> Result<Vec<u8>> {
        let samples = bytes_le_to_i16(pcm_le);
        if samples.len() != self.frame_samples * self.channels {
            bail!(
                "relay opus expected {} samples, got {}",
                self.frame_samples * self.channels,
                samples.len()
            );
        }
        let mut out = vec![0u8; 4000];
        let n = self
            .encoder
            .encode(&samples, &mut out)
            .map_err(|e| anyhow!("opus encode failed: {e}"))?;
        out.truncate(n);
        Ok(out)
    }
}

/// Decodes phone microphone Opus frames into 16 kHz mono s16le PCM (`640B` per 20ms).
pub struct MicIn {
    decoder: Decoder,
    resampler: SincResampler,
    next_seq: Option<u16>,
    decode_buf: Vec<i16>,
}

impl MicIn {
    pub fn new() -> Result<Self> {
        let decoder = Decoder::new(VOICE_RATE, Channels::Mono)
            .map_err(|e| anyhow!("opus decoder init failed: {e}"))?;
        Ok(Self {
            decoder,
            resampler: SincResampler::new(VOICE_RATE, MIC_RATE, 1),
            next_seq: None,
            decode_buf: vec![0i16; 5760],
        })
    }

    pub fn frame(&mut self, seq: u16, opus_packet: &[u8]) -> Vec<u8> {
        let mut silence_frames = 0usize;
        if let Some(expected) = self.next_seq {
            let gap = seq.wrapping_sub(expected);
            if gap >= 0x8000 {
                return Vec::new();
            }
            silence_frames = (gap as usize).min(5);
        }
        self.next_seq = Some(seq.wrapping_add(1));

        let mut out = vec![0u8; silence_frames * MIC_FRAME_BYTES];
        if let Ok(decoded_n) = self.decoder.decode(opus_packet, &mut self.decode_buf, false) {
            let resampled = self
                .resampler
                .resample_chunk(&self.decode_buf[..decoded_n], false);
            out.extend_from_slice(&i16_to_bytes_le(&resampled));
        }
        out
    }

    pub fn finish(&mut self) -> Vec<u8> {
        if self.next_seq.is_none() {
            return Vec::new();
        }
        let tail = self.resampler.resample_chunk(&[], true);
        i16_to_bytes_le(&tail)
    }
}

pub fn decode_his_recording(opus_b64: &str) -> Result<Vec<u8>> {
    let mut mic = MicIn::new()?;
    let frames = unpack_opus_frames(opus_b64)?;
    let mut pcm = Vec::new();
    for (seq, pkt) in frames.iter().enumerate() {
        pcm.extend_from_slice(&mic.frame(seq as u16, pkt));
    }
    pcm.extend_from_slice(&mic.finish());
    Ok(pcm)
}

pub fn encode_her_pcm(samples: &[i16], rate: u32, channels: usize) -> Result<(String, u64)> {
    let ch = channels.max(1);
    let stereo_48k: Vec<i16> = if ch == 2 {
        let trimmed_len = (samples.len() / 2) * 2;
        if rate != VOICE_RATE {
            let mut r = SincResampler::new(rate, VOICE_RATE, 2);
            r.resample_chunk(&samples[..trimmed_len], true)
        } else {
            samples[..trimmed_len].to_vec()
        }
    } else {
        let mono: Vec<i16> = if ch > 1 {
            samples
                .chunks_exact(ch)
                .map(|frame| {
                    let sum: i32 = frame.iter().map(|&s| s as i32).sum();
                    (sum / ch as i32) as i16
                })
                .collect()
        } else {
            samples.to_vec()
        };
        let mono_48k = if rate != VOICE_RATE {
            let mut r = SincResampler::new(rate, VOICE_RATE, 1);
            r.resample_chunk(&mono, true)
        } else {
            mono
        };
        let mut stereo = Vec::with_capacity(mono_48k.len() * 2);
        for s in mono_48k {
            stereo.push(s);
            stereo.push(s);
        }
        stereo
    };

    let mut encoder = Encoder::new(VOICE_RATE, Channels::Stereo, Application::Audio)
        .map_err(|e| anyhow!("opus encoder init failed: {e}"))?;
    encoder
        .set_bitrate(Bitrate::Bits(64_000))
        .map_err(|e| anyhow!("opus bitrate failed: {e}"))?;

    let frame_len = VOICE_FRAME_SAMPLES * 2;
    let mut frames = Vec::new();
    let mut pkt = vec![0u8; 4000];
    for chunk in stereo_48k.chunks(frame_len) {
        let mut buf = [0i16; VOICE_FRAME_SAMPLES * 2];
        buf[..chunk.len()].copy_from_slice(chunk);
        let n = encoder
            .encode(&buf, &mut pkt)
            .map_err(|e| anyhow!("opus encode failed: {e}"))?;
        frames.push(pkt[..n].to_vec());
    }
    let duration_ms = ((stereo_48k.len() / 2) as u64 * 1000) / (VOICE_RATE as u64);
    Ok((pack_opus_frames(&frames), duration_ms))
}

pub fn encode_her_wav(wav_bytes: &[u8]) -> Result<(String, u64)> {
    let (samples, rate, channels) = decode_wav_s16(wav_bytes)?;
    encode_her_pcm(&samples, rate, channels)
}

// --- 20ms Paced VoiceOut with Sleep-Bed Speech Ducking ---

pub type FrameSendFn = Arc<dyn Fn(Vec<u8>) + Send + Sync>;
pub type StreamPlayedFn = Arc<dyn Fn(u64) + Send + Sync>;
pub type CueCallback = Box<dyn FnOnce() + Send>;

struct StreamInput {
    resampler: Option<SincResampler>,
    in_channels: usize,
    rest: Vec<u8>,
}

struct VoiceOutState {
    channels: usize,
    frame_bytes: usize,
    delay_bytes: usize,
    pcm: Vec<u8>,
    cues: HashMap<u64, CueCallback>,
    spans: Vec<(u64, usize, usize)>,
    streams: HashMap<u64, StreamInput>,
    ends: Vec<(usize, u64)>,
    queued: usize,
    sent: usize,
    pending: HashSet<u64>,
    bed_sid: Option<u64>,
    bed_pcm: Vec<u8>,
    bed_primed: bool,
    bed_share: f32,
    duck: f32,
    stopped: bool,
}

pub struct VoiceOut {
    send_frame: FrameSendFn,
    on_played: StreamPlayedFn,
    encoder: Mutex<Encoder>,
    state: Mutex<VoiceOutState>,
}

impl VoiceOut {
    pub fn new(send_frame: FrameSendFn, on_played: StreamPlayedFn, channels: usize) -> Result<Arc<Self>> {
        let ch_count = if channels == 2 { 2 } else { 1 };
        let opus_ch = if ch_count == 2 {
            Channels::Stereo
        } else {
            Channels::Mono
        };
        let mut encoder = Encoder::new(VOICE_RATE, opus_ch, Application::Audio)
            .map_err(|e| anyhow!("voice_out opus init failed: {e}"))?;
        let bps = if ch_count == 2 { 64_000 } else { 32_000 };
        encoder
            .set_bitrate(Bitrate::Bits(bps))
            .map_err(|e| anyhow!("voice_out bitrate failed: {e}"))?;
        let lookahead = encoder
            .get_lookahead()
            .unwrap_or(VOICE_FRAME_SAMPLES as i32)
            .clamp(0, VOICE_FRAME_SAMPLES as i32) as usize;
        let frame_bytes = VOICE_FRAME_SAMPLES * 2 * ch_count;
        let delay_bytes = lookahead * 2 * ch_count;

        Ok(Arc::new(Self {
            send_frame,
            on_played,
            encoder: Mutex::new(encoder),
            state: Mutex::new(VoiceOutState {
                channels: ch_count,
                frame_bytes,
                delay_bytes,
                pcm: Vec::new(),
                cues: HashMap::new(),
                spans: Vec::new(),
                streams: HashMap::new(),
                ends: Vec::new(),
                queued: 0,
                sent: 0,
                pending: HashSet::new(),
                bed_sid: None,
                bed_pcm: Vec::new(),
                bed_primed: false,
                bed_share: 0.0,
                duck: DUCK_SILENT,
                stopped: false,
            }),
        }))
    }

    pub fn pending_streams(&self) -> Vec<u64> {
        self.state.lock().pending.iter().copied().collect()
    }

    pub fn has_pending(&self) -> bool {
        !self.state.lock().pending.is_empty()
    }

    pub fn on_first_frame(&self, stream_id: u64, cb: CueCallback) {
        self.state.lock().cues.insert(stream_id, cb);
    }

    pub fn start_stream(&self, stream_id: u64, rate: u32, in_channels: usize) {
        let mut st = self.state.lock();
        let resampler = if rate != VOICE_RATE {
            Some(SincResampler::new(rate, VOICE_RATE, st.channels))
        } else {
            None
        };
        st.streams.insert(
            stream_id,
            StreamInput {
                resampler,
                in_channels: in_channels.max(1),
                rest: Vec::new(),
            },
        );
        st.pending.insert(stream_id);
    }

    pub fn start_bed(&self, sid: u64, rate: u32, in_channels: usize, share: f32) {
        let mut st = self.state.lock();
        if let Some(old) = st.bed_sid.take() {
            st.streams.remove(&old);
        }
        st.bed_pcm.clear();
        st.bed_primed = false;
        st.bed_share = share.clamp(0.0, 1.0);
        st.duck = DUCK_SILENT;
        let resampler = if rate != VOICE_RATE {
            Some(SincResampler::new(rate, VOICE_RATE, st.channels))
        } else {
            None
        };
        st.streams.insert(
            sid,
            StreamInput {
                resampler,
                in_channels: in_channels.max(1),
                rest: Vec::new(),
            },
        );
        st.bed_sid = Some(sid);
    }

    pub fn end_bed(&self, sid: u64) -> f64 {
        let mut st = self.state.lock();
        if let Some(mut entry) = st.streams.remove(&sid) {
            if let Some(ref mut r) = entry.resampler {
                let tail = r.resample_chunk(&[], true);
                st.bed_pcm.extend_from_slice(&i16_to_bytes_le(&tail));
            }
        }
        st.bed_sid = None;
        st.bed_pcm.len() as f64 / (VOICE_RATE as f64 * st.channels as f64 * 2.0)
    }

    pub fn push_chunk(&self, stream_id: u64, raw: &[u8]) {
        let mut st = self.state.lock();
        let out_ch = st.channels;
        let is_bed = st.bed_sid == Some(stream_id);
        let Some(entry) = st.streams.get_mut(&stream_id) else {
            return;
        };
        let mut combined = Vec::with_capacity(entry.rest.len() + raw.len());
        combined.extend_from_slice(&entry.rest);
        entry.rest.clear();
        combined.extend_from_slice(raw);
        let align = 2 * entry.in_channels;
        let rem = combined.len() % align;
        if rem > 0 {
            entry.rest.extend_from_slice(&combined[combined.len() - rem..]);
            combined.truncate(combined.len() - rem);
        }
        if combined.is_empty() {
            return;
        }
        let samples = bytes_le_to_i16(&combined);
        let converted = convert_channels(&samples, entry.in_channels, out_ch);
        let pcm_samples = match entry.resampler {
            Some(ref mut r) => r.resample_chunk(&converted, false),
            None => converted,
        };
        let pcm_bytes = i16_to_bytes_le(&pcm_samples);
        if is_bed {
            let max_bed = 16 * st.frame_bytes;
            let keep_bed = 6 * st.frame_bytes;
            st.bed_pcm.extend_from_slice(&pcm_bytes);
            if st.bed_pcm.len() > max_bed {
                let drop_frames = (st.bed_pcm.len() / st.frame_bytes).saturating_sub(6);
                let drop_bytes = drop_frames * st.frame_bytes;
                let _ = keep_bed;
                st.bed_pcm.drain(..drop_bytes);
            }
        } else if !pcm_bytes.is_empty() {
            let start = st.queued;
            st.queued += pcm_bytes.len();
            let end = st.queued;
            st.spans.push((stream_id, start, end));
            st.pcm.extend_from_slice(&pcm_bytes);
        }
    }

    pub fn end_stream(&self, stream_id: u64) {
        let mut st = self.state.lock();
        let Some(mut entry) = st.streams.remove(&stream_id) else {
            return;
        };
        if let Some(ref mut r) = entry.resampler {
            let tail = r.resample_chunk(&[], true);
            let bytes = i16_to_bytes_le(&tail);
            if !bytes.is_empty() {
                let start = st.queued;
                st.queued += bytes.len();
                let end = st.queued;
                st.spans.push((stream_id, start, end));
                st.pcm.extend_from_slice(&bytes);
            }
        }
        let q = st.queued;
        st.ends.push((q, stream_id));
    }

    pub fn cancel_stream(&self, stream_id: u64) {
        let mut st = self.state.lock();
        st.streams.remove(&stream_id);
        st.pending.remove(&stream_id);
        st.cues.remove(&stream_id);
        let sent = st.sent;
        let removed: Vec<(usize, usize)> = st
            .spans
            .iter()
            .filter(|&&(sid, _, b)| sid == stream_id && b > sent)
            .map(|&(_, a, b)| (a.max(sent), b))
            .collect();
        for &(a, b) in removed.iter().rev() {
            let start = a - sent;
            let end = (b - sent).min(st.pcm.len());
            if start < end {
                st.pcm.drain(start..end);
            }
        }
        let shift = |pos: usize| -> usize {
            let delta: usize = removed
                .iter()
                .filter(|&&(_, b)| b <= pos)
                .map(|&(a, b)| b - a)
                .sum();
            pos.saturating_sub(delta)
        };
        st.queued = shift(st.queued);
        st.ends = st
            .ends
            .iter()
            .filter(|&&(_, sid)| sid != stream_id)
            .map(|&(pos, sid)| (shift(pos), sid))
            .collect();
        st.spans = st
            .spans
            .iter()
            .filter(|&&(sid, _, _)| sid != stream_id)
            .map(|&(sid, a, b)| (sid, shift(a), shift(b)))
            .collect();
    }

    pub fn stop(&self) {
        self.state.lock().stopped = true;
    }

    /// Produces one 20ms Opus frame if speech or primed sleep bed is queued.
    pub fn step_once(&self) -> Option<(Vec<u8>, Vec<u64>, Vec<CueCallback>)> {
        let (frame_pcm, completed, cues) = {
            let mut st = self.state.lock();
            if st.stopped {
                return None;
            }
            let size = st.frame_bytes;
            let speaking = st.pcm.len() >= size || !st.ends.is_empty();
            if st.bed_pcm.len() >= 5 * size {
                st.bed_primed = true;
            }
            let bed = !st.bed_pcm.is_empty() && (st.bed_primed || st.bed_sid.is_none());
            if !speaking && !bed {
                return None;
            }
            let take_len = if speaking { st.pcm.len().min(size) } else { 0 };
            let mut pcm: Vec<u8> = st.pcm.drain(..take_len).collect();

            let mut cues = Vec::new();
            if !pcm.is_empty() && !st.cues.is_empty() {
                let threshold = st.sent + pcm.len();
                let ready_sids: Vec<u64> = st
                    .spans
                    .iter()
                    .take_while(|&&(_, start, _)| start < threshold)
                    .map(|&(sid, _, _)| sid)
                    .collect();
                for sid in ready_sids {
                    if let Some(cb) = st.cues.remove(&sid) {
                        cues.push(cb);
                    }
                }
            }
            st.sent += pcm.len();
            let sent = st.sent;
            st.spans.retain(|&(_, _, end)| end > sent);
            let padded = size - pcm.len();
            pcm.resize(size, 0);

            if bed {
                let bg_take = st.bed_pcm.len().min(size);
                let mut bg: Vec<u8> = st.bed_pcm.drain(..bg_take).collect();
                bg.resize(size, 0);
                let target = if speaking { DUCK_SPEAKING } else { DUCK_SILENT };
                let step = 0.02 / if speaking { DUCK_ATTACK_SECS } else { DUCK_RELEASE_SECS };
                let start_duck = st.duck;
                let end_duck = (start_duck + step).min((start_duck - step).max(target));
                st.duck = end_duck;
                pcm = mix_voice_and_bed(
                    &pcm,
                    &bg,
                    st.channels,
                    st.bed_share,
                    (start_duck, end_duck),
                );
            }

            let encoded_through = (st.sent + padded).saturating_sub(st.delay_bytes);
            let mut completed = Vec::new();
            while st
                .ends
                .first()
                .is_some_and(|&(pos, _)| pos <= encoded_through)
            {
                completed.push(st.ends.remove(0).1);
            }
            (pcm, completed, cues)
        };

        let samples = bytes_le_to_i16(&frame_pcm);
        let mut pkt = vec![0u8; 4000];
        let n = self.encoder.lock().encode(&samples, &mut pkt).ok()?;
        pkt.truncate(n);
        Some((pkt, completed, cues))
    }

    pub async fn run(self: Arc<Self>) {
        let mut clock = Instant::now();
        let frame_dur = Duration::from_millis(20);
        while !self.state.lock().stopped {
            if let Some((packet, completed, cues)) = self.step_once() {
                for cb in cues {
                    cb();
                }
                (self.send_frame)(packet);
                if !completed.is_empty() {
                    let this = Arc::clone(&self);
                    tokio::spawn(async move {
                        tokio::time::sleep(TAIL_DELAY).await;
                        for sid in completed {
                            let should_fire = this.state.lock().pending.remove(&sid);
                            if should_fire {
                                (this.on_played)(sid);
                            }
                        }
                    });
                }
                let now = Instant::now();
                let next = clock + frame_dur;
                let min_clock = now.checked_sub(Duration::from_millis(60)).unwrap_or(now);
                clock = next.max(min_clock);
                if clock > now {
                    tokio::time::sleep(clock - now).await;
                }
            } else {
                clock = Instant::now();
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    }
}

fn convert_channels(samples: &[i16], in_ch: usize, out_ch: usize) -> Vec<i16> {
    if in_ch == out_ch {
        return samples.to_vec();
    }
    if in_ch > out_ch && out_ch == 1 {
        return samples
            .chunks_exact(in_ch)
            .map(|f| {
                let sum: i32 = f.iter().map(|&s| s as i32).sum();
                (sum / in_ch as i32) as i16
            })
            .collect();
    }
    if in_ch == 1 && out_ch == 2 {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.push(s);
            out.push(s);
        }
        return out;
    }
    samples.to_vec()
}

pub fn mix_voice_and_bed(
    voice_le: &[u8],
    bed_le: &[u8],
    channels: usize,
    bed_share: f32,
    duck_ramp: (f32, f32),
) -> Vec<u8> {
    let voice = bytes_le_to_i16(voice_le);
    let bed = bytes_le_to_i16(bed_le);
    let frames = voice.len() / channels.max(1);
    let voice_gain = 1.0 - bed_share;
    let mut out = Vec::with_capacity(voice.len());
    let denom = frames.saturating_sub(1).max(1) as f32;
    for f in 0..frames {
        let t = f as f32 / denom;
        let duck = duck_ramp.0 + (duck_ramp.1 - duck_ramp.0) * t;
        for c in 0..channels {
            let idx = f * channels + c;
            let v = voice[idx] as f32;
            let b = bed.get(idx).copied().unwrap_or(0) as f32;
            let mixed = (v * voice_gain + b * duck).round().clamp(-32768.0, 32767.0) as i16;
            out.push(mixed);
        }
    }
    i16_to_bytes_le(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_encode_decode_roundtrip_and_wav_framing() {
        let mut sine = Vec::with_capacity(16000 / 5);
        for i in 0..3200 {
            let v = ((i as f32 * 440.0 * 2.0 * std::f32::consts::PI / 16000.0).sin() * 12000.0) as i16;
            sine.push(v);
        }
        let (packed, ms) = encode_her_pcm(&sine, 16_000, 1).unwrap();
        assert!(ms >= 180 && ms <= 220);
        let frames = unpack_opus_frames(&packed).unwrap();
        assert!(!frames.is_empty());

        let decoded_16k = decode_his_recording(&packed).unwrap();
        assert!(!decoded_16k.is_empty());

        let wav = encode_wav_mono_s16(&decoded_16k, MIC_RATE);
        let (parsed_samples, rate, ch) = decode_wav_s16(&wav).unwrap();
        assert_eq!(rate, MIC_RATE);
        assert_eq!(ch, 1);
        assert_eq!(parsed_samples.len() * 2, decoded_16k.len());
    }

    #[test]
    fn relay_opus_10ms_cbr_and_duck_ramp_behavior() {
        let mut enc = RelayOpusEncoder::new(2, true, 10).unwrap();
        let pcm = vec![0u8; 480 * 2 * 2];
        let pkt = enc.encode_pcm_le(&pcm).unwrap();
        assert!(!pkt.is_empty() && pkt.len() <= 160);

        let voice = i16_to_bytes_le(&vec![10000i16; VOICE_FRAME_SAMPLES * 2]);
        let bed = i16_to_bytes_le(&vec![10000i16; VOICE_FRAME_SAMPLES * 2]);
        let mixed = mix_voice_and_bed(&voice, &bed, 2, 0.2, (1.0, DUCK_SPEAKING));
        let samples = bytes_le_to_i16(&mixed);
        // Start of frame has higher bed ducking gain than end of frame.
        assert!(samples[0] > samples[samples.len() - 1]);
    }
}
