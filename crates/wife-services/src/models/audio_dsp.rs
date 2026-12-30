//! Layer 0 (`models/audio_dsp`): Shared pure-CPU audio DSP primitives
//! (Kaldi 80-mel fbank, LFR, CMVN, RIFF/WAV 16kHz loader, adaptive voice trimmer,
//! NumPy `.npy` f32 I/O, and lightweight acoustic descriptors).

use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::models::traits::ASR_SAMPLE_RATE;
use crate::models::vad_firered::VAD_CHUNK_SAMPLES;

/// Default int16 amplitude scale matching `torchaudio.compliance.kaldi.fbank`.
pub const KALDI_INT16_SCALE: f32 = 32768.0;

#[derive(Debug, Clone)]
pub struct CmvnStats {
    pub add_shift: Vec<f32>,
    pub rescale: Vec<f32>,
}

impl CmvnStats {
    pub fn from_vecs(add_shift: Vec<f32>, rescale: Vec<f32>) -> Result<Self> {
        if add_shift.is_empty() || add_shift.len() != rescale.len() {
            bail!(
                "CMVN dimension mismatch: AddShift={} Rescale={}",
                add_shift.len(),
                rescale.len()
            );
        }
        Ok(Self { add_shift, rescale })
    }

    pub fn from_am_mvn(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("read am.mvn {}", path.as_ref().display()))?;
        let parse_tag = |tag: &str| -> Result<Vec<f32>> {
            let (_, after_tag) = raw
                .split_once(tag)
                .with_context(|| format!("missing {tag} in am.mvn"))?;
            let (_, after_lbr) = after_tag
                .split_once('[')
                .with_context(|| format!("missing '[' after {tag}"))?;
            let (inside, _) = after_lbr
                .split_once(']')
                .with_context(|| format!("missing ']' after {tag}"))?;
            let vals: Vec<f32> = inside
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if vals.is_empty() {
                bail!("empty vector for {tag}");
            }
            Ok(vals)
        };
        let add_shift = parse_tag("<AddShift>")?;
        let rescale = parse_tag("<Rescale>")?;
        Self::from_vecs(add_shift, rescale)
    }

    pub fn apply_in_place(&self, feats: &mut [f32]) {
        let d = self.add_shift.len();
        if d == 0 {
            return;
        }
        for row in feats.chunks_exact_mut(d) {
            for i in 0..d {
                row[i] = (row[i] + self.add_shift[i]) * self.rescale[i];
            }
        }
    }
}

/// Reusable workspace buffers for `KaldiFbankExtractor` (zero heap allocations per real-time frame).
#[derive(Debug, Clone)]
pub struct KaldiFbankScratch {
    re: Vec<f32>,
    im: Vec<f32>,
    spec: Vec<f32>,
}

impl KaldiFbankScratch {
    pub fn new(fft_size: usize) -> Self {
        Self {
            re: vec![0.0f32; fft_size],
            im: vec![0.0f32; fft_size],
            spec: vec![0.0f32; fft_size / 2 + 1],
        }
    }

    pub fn ensure(&mut self, fft_size: usize) {
        if self.re.len() != fft_size {
            self.re.resize(fft_size, 0.0);
        }
        if self.im.len() != fft_size {
            self.im.resize(fft_size, 0.0);
        }
        let n_bins = fft_size / 2 + 1;
        if self.spec.len() != n_bins {
            self.spec.resize(n_bins, 0.0);
        }
    }
}

/// Pure-Rust 16 kHz Kaldi 80-mel Fbank extractor (25ms frame / 10ms hop, preemph=0.97, Hamming, 512 FFT AVX2 SIMD).
///
/// By default scales normalized `[-1.0, 1.0]` float32 PCM by `32768.0` to match Kaldi's int16 amplitude
/// convention used by `SenseVoiceSmall` (`normalize_samples = 0`).
pub struct KaldiFbankExtractor {
    pub sample_rate: usize,
    pub frame_len: usize,
    pub frame_shift: usize,
    pub fft_size: usize,
    pub n_mels: usize,
    pub preemph: f32,
    pub sample_scale: f32,
    window: Vec<f32>,
    mel_bins: Vec<(usize, Vec<f32>)>,
    fft_plan: Arc<wife_infer::cpu_simd::FftPlanF32>,
}

impl Default for KaldiFbankExtractor {
    fn default() -> Self {
        Self::new(ASR_SAMPLE_RATE, 80)
    }
}

impl KaldiFbankExtractor {
    pub fn new(sample_rate: usize, n_mels: usize) -> Self {
        let frame_len = (sample_rate * 25) / 1000; // 400
        let frame_shift = (sample_rate * 10) / 1000; // 160
        let fft_size = 512usize;
        let window: Vec<f32> = (0..frame_len)
            .map(|n| 0.54 - 0.46 * (2.0 * PI * n as f32 / (frame_len as f32 - 1.0)).cos())
            .collect();

        let hz_to_mel = |hz: f32| -> f32 { 1127.0 * (1.0 + hz / 700.0).ln() };
        let mel_low = hz_to_mel(20.0);
        // Kaldi default high_freq = 0.0 -> Nyquist (sample_rate / 2)
        let mel_high = hz_to_mel(sample_rate as f32 * 0.5);
        let n_fft_bins = fft_size / 2 + 1;
        let bin_hz = sample_rate as f32 / fft_size as f32;

        let mut mel_bins = Vec::with_capacity(n_mels);
        let mel_step = (mel_high - mel_low) / (n_mels as f32 + 1.0);
        for m in 0..n_mels {
            let left = mel_low + (m as f32) * mel_step;
            let center = mel_low + ((m + 1) as f32) * mel_step;
            let right = mel_low + ((m + 2) as f32) * mel_step;
            let mut weights = Vec::new();
            let mut start_bin = None;
            for k in 0..n_fft_bins {
                let mel = hz_to_mel(k as f32 * bin_hz);
                let w = if mel <= left || mel >= right {
                    0.0
                } else if mel <= center {
                    (mel - left) / (center - left)
                } else {
                    (right - mel) / (right - center)
                };
                if w > 0.0 {
                    if start_bin.is_none() {
                        start_bin = Some(k);
                    }
                    weights.push(w);
                } else if start_bin.is_some() && mel >= right {
                    break;
                } else if start_bin.is_some() {
                    weights.push(0.0);
                }
            }
            mel_bins.push((start_bin.unwrap_or(0), weights));
        }

        Self {
            sample_rate,
            frame_len,
            frame_shift,
            fft_size,
            n_mels,
            preemph: 0.97,
            sample_scale: KALDI_INT16_SCALE,
            window,
            mel_bins,
            fft_plan: Arc::new(wife_infer::cpu_simd::FftPlanF32::new(fft_size)),
        }
    }

    pub fn with_sample_scale(mut self, scale: f32) -> Self {
        self.sample_scale = scale;
        self
    }

    /// Computes log-Mel Fbank from normalized `[-1.0, 1.0]` float32 PCM using `self.sample_scale` (default 32768.0).
    pub fn compute_fbank(&self, pcm_f32: &[f32]) -> (usize, Vec<f32>) {
        self.compute_fbank_with_scale(pcm_f32, self.sample_scale)
    }

    /// Computes log-Mel Fbank directly from int16 PCM samples without rescaling.
    pub fn compute_fbank_i16(&self, pcm_i16: &[i16]) -> (usize, Vec<f32>) {
        let scaled: Vec<f32> = pcm_i16.iter().map(|&s| s as f32).collect();
        self.compute_fbank_with_scale(&scaled, 1.0)
    }

    pub fn new_scratch(&self) -> KaldiFbankScratch {
        KaldiFbankScratch::new(self.fft_size)
    }

    /// Zero-allocation log-Mel Fbank extraction using reusable workspace buffers (AVX2 512-pt FFT + Mel dot products).
    pub fn compute_fbank_into(
        &self,
        pcm: &[f32],
        scale: f32,
        scratch: &mut KaldiFbankScratch,
        out: &mut Vec<f32>,
    ) -> usize {
        out.clear();
        self.append_fbank(pcm, scale, scratch, out, &|| false)
    }

    pub(crate) fn append_fbank(
        &self, pcm: &[f32], scale: f32, scratch: &mut KaldiFbankScratch,
        out: &mut Vec<f32>, cancelled: &dyn Fn() -> bool,
    ) -> usize {
        if pcm.len() < self.frame_len {
            return 0;
        }
        scratch.ensure(self.fft_size);
        let n_frames = 1 + (pcm.len() - self.frame_len) / self.frame_shift;
        out.reserve(n_frames * self.n_mels);
        // A cancelled span may publish its completed frames, but must
        // never expose an incomplete feature row to another capture.
        for t in 0..n_frames {
            if t % 16 == 0 && cancelled() { return t; }
            let off = t * self.frame_shift;
            let start = out.len();
            out.resize(start + self.n_mels, 0.0);
            self.frame(&pcm[off..off + self.frame_len], scale, scratch, &mut out[start..]);
        }
        n_frames
    }

    fn frame(&self, seg: &[f32], scale: f32, scratch: &mut KaldiFbankScratch, row: &mut [f32]) {
        let n_bins = self.fft_size / 2 + 1;
        let mean = (seg.iter().copied().sum::<f32>() * scale) / (self.frame_len as f32);
        scratch.re.fill(0.0);
        scratch.im.fill(0.0);
        let mut prev = seg[0] * scale - mean;
        for i in 0..self.frame_len {
            let cur = seg[i] * scale - mean;
            scratch.re[i] = (cur - self.preemph * prev) * self.window[i];
            prev = cur;
        }
        self.fft_plan.forward_inplace(&mut scratch.re, &mut scratch.im);
        wife_infer::cpu_simd::power_spectrum_f32_simd(
            &scratch.re[..n_bins],
            &scratch.im[..n_bins],
            &mut scratch.spec[..n_bins],
        );
        for (dst, (start_k, weights)) in row.iter_mut().zip(&self.mel_bins) {
            let avail = n_bins.saturating_sub(*start_k).min(weights.len());
            let e = wife_infer::cpu_simd::dot_f32_simd(
                &scratch.spec[*start_k..*start_k + avail],
                &weights[..avail],
            );
            *dst = e.max(f32::EPSILON).ln();
        }
    }

    // Only an aligned prefix leaves the current 25 ms windows unchanged.
    // The last prefix window still needs samples from the next utterance.
    pub(crate) fn with_context(&self, prefix: &[f32], current: &[f32], raw: &[f32]) -> (usize, Vec<f32>) {
        let aligned = prefix.len() % self.frame_shift == 0;
        let overlap = self.frame_len - self.frame_shift;
        let suffix = if aligned { &current[..overlap.min(current.len())] } else { current };
        let mut joined = Vec::with_capacity(prefix.len() + suffix.len());
        joined.extend_from_slice(prefix);
        joined.extend_from_slice(suffix);
        let (_, mut features) = self.compute_fbank(&joined);
        if aligned {
            features.extend_from_slice(raw);
        }
        (features.len() / self.n_mels, features)
    }

    fn compute_fbank_with_scale(&self, pcm: &[f32], scale: f32) -> (usize, Vec<f32>) {
        if pcm.len() < self.frame_len {
            return (0, Vec::new());
        }
        let frames = 1 + (pcm.len() - self.frame_len) / self.frame_shift;
        let mut out = vec![0.0; frames * self.n_mels];
        let extract = |start: usize, part: &mut [f32]| {
            let first = start / self.n_mels;
            let mut scratch = self.new_scratch();
            for (i, row) in part.chunks_exact_mut(self.n_mels).enumerate() {
                let offset = (first + i) * self.frame_shift;
                self.frame(&pcm[offset..offset + self.frame_len], scale, &mut scratch, row);
            }
        };
        // The rolling VAD ring stays on the capture thread. Longer clips
        // share the runtime workers, with independent per-job FFT scratch.
        if frames >= 64 {
            wife_infer::cpu_simd::ECoreThreadPool::global()
                .for_chunks_mut(&mut out, 16 * self.n_mels, extract);
        } else {
            extract(0, &mut out);
        }
        (frames, out)
    }

    /// Low-Frame-Rate splice (FunASR default `m=7, n=6`: 80 dims -> 560 dims).
    pub fn apply_lfr(
        &self,
        fbank: &[f32],
        n_frames: usize,
        lfr_m: usize,
        lfr_n: usize,
    ) -> (usize, Vec<f32>) {
        if n_frames == 0 || fbank.is_empty() {
            return (0, Vec::new());
        }
        let d = self.n_mels;
        let pad_left = (lfr_m - 1) / 2;
        let t_lfr = (n_frames + lfr_n - 1) / lfr_n;
        let out_dim = d * lfr_m;
        let mut out = Vec::with_capacity(t_lfr * out_dim);
        for t in 0..t_lfr {
            let center = t * lfr_n;
            for k in 0..lfr_m {
                let src_idx = if center + k < pad_left {
                    0
                } else {
                    (center + k - pad_left).min(n_frames - 1)
                };
                out.extend_from_slice(&fbank[src_idx * d..(src_idx + 1) * d]);
            }
        }
        (t_lfr, out)
    }
}

#[cfg(test)]
fn radix2_fft_scalar_ref(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f32);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len / 2;
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Pure-Rust RIFF/WAV 16-bit PCM reader with automatic mono mixdown and linear resampling to 16 kHz.
pub fn load_wav_mono_16k_f32(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("read WAV {}", path.as_ref().display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid RIFF/WAVE header in {}", path.as_ref().display());
    }
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut sample_rate = 16_000u32;
    let mut bits_per_sample = 16u16;
    let mut audio_format = 1u16;
    let mut data_slice: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(sz).min(bytes.len());
        if id == b"fmt " && payload_end >= payload_start + 16 {
            audio_format = u16::from_le_bytes([bytes[payload_start], bytes[payload_start + 1]]);
            channels = u16::from_le_bytes([bytes[payload_start + 2], bytes[payload_start + 3]]);
            sample_rate = u32::from_le_bytes(
                bytes[payload_start + 4..payload_start + 8].try_into().unwrap(),
            );
            bits_per_sample = u16::from_le_bytes([bytes[payload_start + 14], bytes[payload_start + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[payload_start..payload_end]);
            break;
        }
        pos = payload_start + sz + (sz & 1);
    }
    let raw = data_slice.context("WAV missing data chunk")?;
    let ch = channels.max(1) as usize;
    let mono: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            let n_frames = raw.len() / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 2;
                    let s = i16::from_le_bytes([raw[off], raw[off + 1]]);
                    acc += s as f32 / 32768.0;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            let n_frames = raw.len() / frame_bytes;
            let mut out = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = f * frame_bytes + c * 4;
                    acc += f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                }
                out.push(acc / ch as f32);
            }
            out
        }
        _ => bail!("unsupported WAV format={audio_format} bits={bits_per_sample}"),
    };
    if sample_rate == ASR_SAMPLE_RATE as u32 || mono.is_empty() {
        return Ok(mono);
    }
    let ratio = sample_rate as f64 / ASR_SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) * ratio;
        let idx = (src.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (src - idx as f64) as f32;
        resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    Ok(resampled)
}

/// Adaptive voice-activity trimmer for speaker embeddings.
/// Keeps voiced frames (+/- 100 ms context), normalizes RMS to -26 dBFS (peak <= 0.95), and returns `(trimmed, voiced_seconds)`.
pub fn trim_voice(samples: &[f32], sample_rate: usize) -> Result<(Vec<f32>, f32)> {
    if samples.is_empty() {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAsrTooShort));
    }
    let frame = (sample_rate * 25) / 1000; // 400
    let hop = (sample_rate * 10) / 1000; // 160
    if samples.len() < frame || frame == 0 || hop == 0 {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAsrTooShort));
    }
    let mean = samples.iter().copied().sum::<f32>() / samples.len() as f32;
    let centered: Vec<f32> = samples.iter().map(|&s| s - mean).collect();

    let mut levels = Vec::with_capacity(1 + (centered.len() - frame) / hop);
    let mut off = 0usize;
    while off + frame <= centered.len() {
        let rms = (centered[off..off + frame]
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / frame as f64)
            .sqrt() as f32;
        levels.push(20.0 * rms.max(1e-8).log10());
        off += hop;
    }

    let noise = percentile(&levels, 20.0);
    let speech = percentile(&levels, 90.0);
    if speech < -58.0 {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAsrTooQuiet));
    }
    let gate = (noise + ((speech - noise) * 0.45).clamp(6.0, 18.0))
        .min(speech - 3.0)
        .clamp(-58.0, -24.0);

    // Frame intervals arrive in order. Count and copy their union once, including
    // overlapping context, without allocating or repeatedly filling sample masks.
    let mut voiced_count = 0;
    let mut voiced_end = 0;
    let mut kept_end = 0;
    let mut prepared = Vec::with_capacity(centered.len());
    let ctx = (sample_rate * 100) / 1000;
    for (i, &lvl) in levels.iter().enumerate() {
        if lvl >= gate {
            let start = i * hop;
            voiced_count += start + frame - start.max(voiced_end);
            voiced_end = start + frame;
            let lo = start.saturating_sub(ctx).max(kept_end);
            kept_end = (voiced_end + ctx).min(centered.len());
            prepared.extend_from_slice(&centered[lo..kept_end]);
        }
    }
    if prepared.is_empty() {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAsrTooQuiet));
    }
    let rms = (prepared
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / prepared.len() as f64)
        .sqrt() as f32;
    let peak = prepared.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if rms > 1e-8 && peak > 1e-8 {
        let target_rms = 10.0f32.powf(-26.0 / 20.0);
        let gain = (target_rms / rms).min(0.95 / peak);
        for s in &mut prepared {
            *s = (*s * gain).clamp(-0.95, 0.95);
        }
    }
    Ok((prepared, voiced_count as f32 / sample_rate as f32))
}

fn percentile(vals: &[f32], p: f32) -> f32 {
    if vals.is_empty() {
        return -120.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = (p.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f32;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

pub(crate) fn fnv1a_f32(vals: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Writes a 1-D little-endian `float32` NumPy `.npy` v1.0 file (100% compatible with `numpy.load` & `read_npy_f32`).
pub fn write_npy_f32(path: impl AsRef<Path>, data: &[f32]) -> Result<()> {
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
        data.len()
    );
    // Pad header so (10 + header_len) is a multiple of 64 bytes per NumPy .npy v1.0 spec.
    let unpadded_total = 10 + dict.len() + 1;
    let pad = (64 - (unpadded_total % 64)) % 64;
    let mut hdr = String::with_capacity(dict.len() + pad + 1);
    hdr.push_str(&dict);
    for _ in 0..pad {
        hdr.push(' ');
    }
    hdr.push('\n');
    let hdr_bytes = hdr.as_bytes();
    if hdr_bytes.len() > u16::MAX as usize {
        bail!("npy header exceeds v1 limit");
    }

    let mut out = Vec::with_capacity(10 + hdr_bytes.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(hdr_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path.as_ref(), out)
        .with_context(|| format!("write npy {}", path.as_ref().display()))?;
    Ok(())
}

pub fn read_npy_f32(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let raw = std::fs::read(path.as_ref())?;
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        bail!("invalid npy magic in {}", path.as_ref().display());
    }
    let major = raw[6];
    anyhow::ensure!(major == 1 || raw.len() >= 12, "truncated npy header");
    let (hdr_len, data_off) = match major {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10usize),
        2 | 3 => (
            u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
            12usize,
        ),
        other => bail!("unsupported npy version {other}"),
    };
    let hdr_end = data_off + hdr_len;
    if raw.len() < hdr_end {
        bail!("truncated npy header");
    }
    let hdr = std::str::from_utf8(&raw[data_off..hdr_end])?;
    let payload = &raw[hdr_end..];
    if hdr.contains("'<f4'") || hdr.contains("\"<f4\"") {
        anyhow::ensure!(payload.len() % 4 == 0, "truncated f32 payload");
        Ok(payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    } else if hdr.contains("'<f8'") || hdr.contains("\"<f8\"") {
        anyhow::ensure!(payload.len() % 8 == 0, "truncated f64 payload");
        Ok(payload
            .chunks_exact(8)
            .map(|c| {
                f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
            })
            .collect())
    } else {
        bail!("unsupported npy dtype header: {hdr}");
    }
}

#[inline]
pub(crate) fn l2_normalize(v: &mut [f32]) {
    let _ = wife_infer::cpu_simd::l2_normalize_f32_inplace(v);
}

#[inline]
pub(crate) fn cosine_pre_normed(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return -1.0;
    }
    wife_infer::cpu_simd::dot_f32_simd(a, b)
}

/// Compact acoustic fingerprint for ambient/paralinguistic classification (0 VRAM).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticFeatures {
    pub rms_dbfs: f32,
    pub zcr: f32,
    pub energy_ratio_p90_p20: f32,
    pub high_freq_ratio: f32,
    pub steady_ambient: bool,
}

/// Extracts lightweight time/frequency descriptors from 16 kHz float32 PCM for ambient & system audio sensing.
pub fn extract_acoustic_features(pcm_f32: &[f32]) -> AcousticFeatures {
    if pcm_f32.is_empty() {
        return AcousticFeatures {
            rms_dbfs: -120.0,
            zcr: 0.0,
            energy_ratio_p90_p20: 1.0,
            high_freq_ratio: 0.0,
            steady_ambient: false,
        };
    }
    let rms = (pcm_f32
        .iter()
        .map(|&s| (s as f64) * (s as f64))
        .sum::<f64>()
        / pcm_f32.len() as f64)
        .sqrt() as f32;
    let rms_dbfs = (20.0 * rms.max(1e-8).log10()).max(-120.0);

    let mut crossings = 0usize;
    for w in pcm_f32.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            crossings += 1;
        }
    }
    let zcr = crossings as f32 / (pcm_f32.len().saturating_sub(1).max(1) as f32);

    // 32 ms frame energy steadiness.
    let mut frame_energies = Vec::new();
    for ch in pcm_f32.chunks_exact(VAD_CHUNK_SAMPLES) {
        let e = ch.iter().map(|&s| s * s).sum::<f32>() / VAD_CHUNK_SAMPLES as f32;
        frame_energies.push(e);
    }
    let p20 = percentile(&frame_energies, 20.0);
    let p90 = percentile(&frame_energies, 90.0);
    let ratio = if p20 > 1e-12 { p90 / p20 } else { 999.0 };
    let floor_power = 10.0f32.powf(-62.0 / 10.0);
    let steady_ambient =
        frame_energies.len() >= 10 && p20 >= floor_power && p90 <= p20 * 32.0;

    // Quick high-frequency ratio via first-difference energy (high-pass proxy, zero extra FFT cost).
    let mut diff_pow = 0.0f64;
    let mut sig_pow = 0.0f64;
    for w in pcm_f32.windows(2) {
        let d = (w[1] - w[0]) as f64;
        diff_pow += d * d;
        sig_pow += (w[0] as f64) * (w[0] as f64);
    }
    let high_freq_ratio = if sig_pow > 1e-12 {
        ((diff_pow / (4.0 * sig_pow)) as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    AcousticFeatures {
        rms_dbfs,
        zcr,
        energy_ratio_p90_p20: ratio,
        high_freq_ratio,
        steady_ambient,
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_filterbank_matches_incremental_rows_exactly() {
        let bank = KaldiFbankExtractor::default();
        let mut scratch = bank.new_scratch();
        let pcm: Vec<_> = (0..120_149).map(|i| ((i * 37) % 907) as f32 / 501.0 - 0.9).collect();
        for len in [399, 400, 4096, 10_639, 10_640, pcm.len()] {
            for scale in [1.0, KALDI_INT16_SCALE] {
                let mut reference = Vec::new();
                let n = bank.compute_fbank_into(&pcm[..len], scale, &mut scratch, &mut reference);
                let (actual, values) = bank.compute_fbank_with_scale(&pcm[..len], scale);
                assert_eq!(actual, n);
                assert!(values.iter().map(|v| v.to_bits()).eq(reference.iter().map(|v| v.to_bits())));
            }
        }
    }

    #[test]
    fn test_kaldi_fbank_int16_scale_matches_torchaudio_reference() {
        let ext = KaldiFbankExtractor::default();
        assert!((ext.sample_scale - 32768.0).abs() < 1e-6);

        let pcm_f32: Vec<f32> = (0..4800)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * (i as f32) / 16000.0).sin())
            .collect();
        let (n_frames, fb) = ext.compute_fbank(&pcm_f32);
        assert_eq!(n_frames, 28);
        assert_eq!(fb.len(), 28 * 80);

        // Golden values measured directly from `torchaudio.compliance.kaldi.fbank` (int16 scale, hamming, 80 mel).
        let expected_first5 = [10.5059f32, 11.5150, 11.7249, 11.0348, 10.3442];
        for (i, &exp) in expected_first5.iter().enumerate() {
            assert!(
                (fb[i] - exp).abs() < 0.03,
                "mel[{i}] mismatch: got {:.4}, expected {:.4}",
                fb[i],
                exp
            );
        }
        let expected_last3 = [10.7565f32, 10.7880, 10.8173];
        for (k, &exp) in expected_last3.iter().enumerate() {
            let got = fb[77 + k];
            assert!(
                (got - exp).abs() < 0.03,
                "mel[{}] mismatch: got {:.4}, expected {:.4}",
                77 + k,
                got,
                exp
            );
        }

        // Verify exact equivalence between normalized f32 (scaled by 32768) and raw i16 path
        let pcm_i16: Vec<i16> = pcm_f32.iter().map(|&s| (s * 32768.0).round() as i16).collect();
        let pcm_f32_from_i16: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32768.0).collect();
        let (n_f32, fb_f32) = ext.compute_fbank(&pcm_f32_from_i16);
        let (n_i16, fb_i16) = ext.compute_fbank_i16(&pcm_i16);
        assert_eq!(n_i16, n_f32);
        let max_diff = fb_f32
            .iter()
            .zip(fb_i16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "f32 vs i16 max diff {max_diff}");

        // Verify AVX2 512-pt FFT plan matches scalar reference (relative err <= 1e-5;
        // note FftPlanF32 precomputes twiddles in f64 so it eliminates f32 recurrence drift).
        let mut re_ref = vec![0.0f32; 512];
        let mut im_ref = vec![0.0f32; 512];
        for i in 0..400 {
            re_ref[i] = pcm_f32_from_i16[i];
        }
        let mut re_simd = re_ref.clone();
        let mut im_simd = im_ref.clone();
        radix2_fft_scalar_ref(&mut re_ref, &mut im_ref);
        ext.fft_plan.forward_inplace(&mut re_simd, &mut im_simd);
        let max_fft_diff = re_ref
            .iter()
            .zip(re_simd.iter())
            .chain(im_ref.iter().zip(im_simd.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_mag = re_ref
            .iter()
            .chain(im_ref.iter())
            .map(|a| a.abs())
            .fold(1.0f32, f32::max);
        let rel_fft_diff = max_fft_diff / max_mag;
        assert!(
            rel_fft_diff <= 1e-5,
            "KaldiFbank AVX2 512-pt FFT rel_diff={rel_fft_diff} > 1e-5 (abs={max_fft_diff}, max_mag={max_mag})"
        );
        // Also verify absolute error against exact f64 DFT on normalized signal is <= 1e-5
        let mut max_abs_f64 = 0.0f64;
        for k in (0..512).step_by(32) {
            let (mut sr, mut si) = (0.0f64, 0.0f64);
            for n in 0..400 {
                let ang = -2.0 * std::f64::consts::PI * (k as f64) * (n as f64) / 512.0;
                let v = pcm_f32_from_i16[n] as f64;
                sr += v * ang.cos();
                si += v * ang.sin();
            }
            max_abs_f64 = max_abs_f64
                .max((sr - re_simd[k] as f64).abs())
                .max((si - im_simd[k] as f64).abs());
        }
        assert!(
            max_abs_f64 <= 1e-5,
            "KaldiFbank AVX2 512-pt FFT vs exact f64 DFT max_abs_diff={max_abs_f64} > 1e-5"
        );
    }

}
