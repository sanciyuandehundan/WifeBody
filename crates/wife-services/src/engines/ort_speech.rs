use std::collections::VecDeque;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use wife_core::config::WifeConfig;
use wife_mind::intuition::{FeelingMatch, SensoryIntuition};
use wife_mind::preference_policy::PreferencePolicy;

use crate::engines::ort_native::{OrtInputTensor, OrtRuntime, OrtSession};
pub use crate::engines::traits::{AmbientKind, AudioSourceChannel, ASR_SAMPLE_RATE};
use crate::engines::traits::{
    AsrEngine, ServicesSpec, SpeakerEmbedder, TurnEndpointEngine, VadEngine,
};
/// 32 ms streaming VAD frame size at 16 kHz.
pub const VAD_CHUNK_SAMPLES: usize = 512;
/// Sliding audio context retained by `FireRedVadOrt` for smooth causal DFSMN inference (256 ms).
pub const FIRERED_VAD_CONTEXT_SAMPLES: usize = 4096;
/// Default int16 amplitude scale matching `torchaudio.compliance.kaldi.fbank`.
pub const KALDI_INT16_SCALE: f32 = 32768.0;
/// Maximum utterance tail inspected by TurnSense (last 8 s).
pub const TURNSENSE_MAX_SAMPLES: usize = 8 * ASR_SAMPLE_RATE;
/// WeSpeaker CAM++ speaker embedding dimension.
pub const SPEAKER_EMBED_DIM: usize = 192;
/// Filename prefix for auto-adapted voiceprint templates (manual anchors never use this prefix).
pub const AUTO_VOICEPRINT_PREFIX: &str = "auto_";
/// Filename prefix for guided multi-condition voiceprint slot samples.
pub const MULTI_CONDITION_SLOT_PREFIX: &str = "master_slot_";
/// Filename prefix for computed multi-condition clustered/averaged speaker centroids.
pub const MULTI_CONDITION_CLUSTER_PREFIX: &str = "master_cluster_";
/// Recommended number of multi-condition voiceprint enrollment prompts covering daily, whisper, quick, lively, and warm-close tones.
pub const VOICEPRINT_ENROLLMENT_PROMPTS: usize = 10;
/// Maximum number of auto-adapted voiceprint `.npy` templates retained via FIFO eviction.
pub const DEFAULT_MAX_AUTO_VOICEPRINTS: usize = 24;

/// Acoustic / prosodic enrollment condition for multi-condition voiceprint modeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceprintCondition {
    NormalDaily,
    LateNightWhisper,
    ShortQuick,
    LivelyLoud,
    WarmCloseTired,
}

impl VoiceprintCondition {
    pub const ALL: [Self; 5] = [
        Self::NormalDaily,
        Self::LateNightWhisper,
        Self::ShortQuick,
        Self::LivelyLoud,
        Self::WarmCloseTired,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::NormalDaily => "daily",
            Self::LateNightWhisper => "whisper",
            Self::ShortQuick => "quick",
            Self::LivelyLoud => "lively",
            Self::WarmCloseTired => "warm_tired",
        }
    }

    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "daily" | "normal_daily" => Some(Self::NormalDaily),
            "whisper" | "late_night_whisper" => Some(Self::LateNightWhisper),
            "quick" | "short_quick" => Some(Self::ShortQuick),
            "lively" | "lively_loud" => Some(Self::LivelyLoud),
            "warm_tired" | "warm_close_tired" => Some(Self::WarmCloseTired),
            _ => None,
        }
    }

    /// Maps each of the 10 guided enrollment slots (`0..10`) to its acoustic/prosodic condition:
    /// - 0..=1: Normal relaxed daily speech
    /// - 2..=3: Quiet late-night soft / whispered voice
    /// - 4..=5: Short quick greetings / single-breath commands
    /// - 6..=7: Lively / slightly louder / exclamatory tone
    /// - 8..=9: Tired / low-energy slow & intimate close-to-mic warm phrases
    pub const fn from_slot_index(slot: usize) -> Self {
        match slot {
            0 | 1 => Self::NormalDaily,
            2 | 3 => Self::LateNightWhisper,
            4 | 5 => Self::ShortQuick,
            6 | 7 => Self::LivelyLoud,
            _ => Self::WarmCloseTired,
        }
    }
}

/// Kaldi-compatible CMVN statistics loaded from FunASR `am.mvn` (`<AddShift>` + `<Rescale>`).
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

    fn append_fbank(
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
    fn with_context(&self, prefix: &[f32], current: &[f32], raw: &[f32]) -> (usize, Vec<f32>) {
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

struct FireRedVadRing {
    samples: Vec<f32>,
    max_samples: usize,
}

impl FireRedVadRing {
    fn new(max_samples: usize) -> Self {
        Self {
            samples: Vec::with_capacity(max_samples + VAD_CHUNK_SAMPLES),
            max_samples: max_samples.max(VAD_CHUNK_SAMPLES),
        }
    }

    fn reset(&mut self) {
        self.samples.clear();
    }

    fn push_chunk(&mut self, chunk: &[f32]) -> usize {
        let len = chunk.len().min(VAD_CHUNK_SAMPLES);
        self.samples.extend_from_slice(&chunk[..len]);
        if self.samples.len() > self.max_samples {
            let drop_n = self.samples.len() - self.max_samples;
            self.samples.drain(..drop_n);
        }
        len
    }

    fn as_slice(&self) -> &[f32] {
        &self.samples
    }
}

/// Stateful in-process `FireRedVAD` ONNX detector (`asr/firered-vad/model.onnx`, Apache 2.0, 0 VRAM).
///
/// Maintains a compact 256 ms sliding audio ring buffer so streaming 32 ms (512-sample) chunks
/// emit smooth, calibrated 10 ms frame speech probabilities with zero boundary stutter.
pub struct FireRedVadOrt {
    sess: Arc<OrtSession>,
    fbank: KaldiFbankExtractor,
    ring: FireRedVadRing,
}

impl FireRedVadOrt {
    pub fn load(rt: &Arc<OrtRuntime>, model_path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            sess: Arc::new(rt.create_session(model_path, 1)?),
            fbank: KaldiFbankExtractor::default(),
            ring: FireRedVadRing::new(FIRERED_VAD_CONTEXT_SAMPLES),
        })
    }

    pub fn reset(&mut self) {
        self.ring.reset();
    }

    /// Fork an isolated stateful VAD sharing the read-only ONNX session with a fresh sliding ring
    /// buffer (zero weight duplication).
    pub fn fork_state(&self) -> Self {
        Self {
            sess: Arc::clone(&self.sess),
            fbank: KaldiFbankExtractor::default(),
            ring: FireRedVadRing::new(FIRERED_VAD_CONTEXT_SAMPLES),
        }
    }

    /// Runs `FireRedVAD` over a full 16 kHz mono float32 waveform and returns 10 ms speech probabilities.
    pub fn predict_utterance(&self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let (n_frames, feats) = self.fbank.compute_fbank(pcm_16k);
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let f_shape = [1i64, n_frames as i64, self.fbank.n_mels as i64];
        let l_shape = [1i64];
        let lengths = [n_frames as i64];
        let outs = self.sess.run_f32_outputs(
            &[
                OrtInputTensor::SharedF32 {
                    name: "features",
                    data: Arc::new(feats),
                    shape: &f_shape,
                },
                OrtInputTensor::I64 {
                    name: "lengths",
                    data: &lengths,
                    shape: &l_shape,
                },
            ],
            &["probabilities"],
        )?;
        let probs = outs
            .into_iter()
            .next()
            .context("missing FireRedVAD probabilities output")?;
        if probs.is_empty() || !probs.iter().all(|v| v.is_finite()) {
            bail!("invalid FireRedVAD probabilities output");
        }
        Ok(probs)
    }

    /// Appends a 32 ms (512-sample) 16 kHz PCM chunk into the sliding context window and returns
    /// the calibrated speech probability for the newly arrived frames.
    pub fn process_chunk_512(&mut self, chunk_512: &[f32]) -> Result<f32> {
        let pushed = self.ring.push_chunk(chunk_512);
        if pushed == 0 {
            return Ok(0.0);
        }
        let probs = self.predict_utterance(self.ring.as_slice())?;
        if probs.is_empty() {
            return Ok(0.0);
        }
        let tail_frames = (pushed / self.fbank.frame_shift).max(1).min(probs.len());
        let tail = &probs[probs.len() - tail_frames..];
        let mean = tail.iter().copied().sum::<f32>() / (tail.len() as f32);
        Ok(mean.clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TurnPrediction {
    pub label: &'static str, // "complete" | "incomplete" | "invalid"
    pub probs: [f32; 3],
}

impl TurnPrediction {
    pub fn confidence(&self) -> f32 {
        match self.label {
            "complete" => self.probs[0],
            "incomplete" => self.probs[1],
            _ => self.probs[2],
        }
    }
}

/// In-process CPU TurnSense 1.1 semantic endpoint classifier (`turnsense-v1.1/model_int8.onnx`, 0 VRAM).
pub struct TurnSenseOrt {
    sess: OrtSession,
    cmvn: CmvnStats,
    fbank: KaldiFbankExtractor,
}

pub(crate) struct LocalTurn<'a> {
    pub previous: &'a PcmSpan,
    pub audio: &'a PcmSpan,
    pub speech: &'a SenseVoiceOrt,
    pub speaker: &'a CamPlusPlusOrt,
    pub language: &'a str,
    pub min_voiced: f32,
    pub incomplete_confidence: f32,
}

pub(crate) struct TurnReadout {
    pub prediction: TurnPrediction,
    pub speech: Result<SenseVoiceResult>,
    pub speaker: Result<(Vec<f32>, f32)>,
}

impl TurnSenseOrt {
    /// Each local graph borrows the same immutable clip. Only the caller
    /// decides whether to verify, publish or discard these results.
    pub(crate) fn analyze_turn(&self, turn: LocalTurn<'_>) -> Result<TurnReadout> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let samples = turn.audio.samples();
        let discard = AtomicBool::new(false);
        let cancelled = || discard.load(Ordering::Acquire);
        std::thread::scope(|scope| {
            let speaker = scope.spawn(|| {
                let (trimmed, voiced) = trim_voice(&samples, ASR_SAMPLE_RATE)?;
                turn.speaker.extract_trimmed(&trimmed, voiced, turn.min_voiced, &cancelled)
            });
            // Populate the utterance's stable raw frames once before both
            // consumers request their separately normalized LFR features.
            if samples.len() <= TURNSENSE_MAX_SAMPLES {
                turn.audio.raw_features(&self.fbank, &samples, &cancelled);
            }
            let speech = scope.spawn(|| {
                turn.speech.transcribe_span(&samples, turn.language, true, Some(turn.audio), &cancelled)
            });
            let prediction = self.predict_spans(turn.previous, turn.audio);
            let rejected = prediction.as_ref().map_or(true, |p| {
                p.label == "invalid" || (p.label == "incomplete" && p.confidence() >= turn.incomplete_confidence)
            });
            if rejected { discard.store(true, Ordering::Release); }
            Ok(TurnReadout {
                prediction: prediction?,
                speech: speech.join().expect("speech worker panicked"),
                speaker: speaker.join().expect("speaker worker panicked"),
            })
        })
    }

    pub fn load(
        rt: &Arc<OrtRuntime>,
        model_path: impl AsRef<Path>,
        mvn_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let sess = rt.create_session(model_path, 4)?;
        let cmvn = CmvnStats::from_am_mvn(mvn_path)?;
        Ok(Self {
            sess,
            cmvn,
            fbank: KaldiFbankExtractor::default(),
        })
    }

    /// Evaluates normalized float32 16 kHz PCM (last 8 s).
    pub fn predict(&self, pcm_f32: &[f32]) -> Result<TurnPrediction> {
        let tail = if pcm_f32.len() > TURNSENSE_MAX_SAMPLES {
            &pcm_f32[pcm_f32.len() - TURNSENSE_MAX_SAMPLES..]
        } else {
            pcm_f32
        };
        let (n_frames, raw_fb) = self.fbank.compute_fbank(tail);
        self.predict_from_fbank(n_frames, &raw_fb)
    }

    /// Evaluates raw int16 16 kHz PCM (last 8 s) with zero scaling drift.
    pub fn predict_i16(&self, pcm_i16: &[i16]) -> Result<TurnPrediction> {
        let tail = if pcm_i16.len() > TURNSENSE_MAX_SAMPLES {
            &pcm_i16[pcm_i16.len() - TURNSENSE_MAX_SAMPLES..]
        } else {
            pcm_i16
        };
        let (n_frames, raw_fb) = self.fbank.compute_fbank_i16(tail);
        self.predict_from_fbank(n_frames, &raw_fb)
    }

    /// Two-stage pause judgement: if the current utterance alone
    /// is uncertain and recent context exists, re-checks with `previous_pcm + current_pcm`.
    pub fn predict_with_context(
        &self,
        previous_pcm: &[f32],
        current_pcm: &[f32],
    ) -> Result<TurnPrediction> {
        let current = &current_pcm[current_pcm.len().saturating_sub(TURNSENSE_MAX_SAMPLES)..];
        let (_, raw) = self.fbank.compute_fbank(current);
        self.predict_context_features(previous_pcm, current, &raw)
    }

    pub fn predict_spans(&self, previous: &PcmSpan, current: &PcmSpan) -> Result<TurnPrediction> {
        if current.len > TURNSENSE_MAX_SAMPLES {
            return self.predict(&current.tail(TURNSENSE_MAX_SAMPLES));
        }
        let pcm = current.samples();
        let raw = current.raw_features(&self.fbank, &pcm, &|| false);
        let prefix = previous.tail(TURNSENSE_MAX_SAMPLES - pcm.len());
        self.predict_context_features(&prefix, &pcm, &raw)
    }

    fn predict_context_features(
        &self, previous_pcm: &[f32], current: &[f32], raw: &[f32],
    ) -> Result<TurnPrediction> {
        let first = self.predict_from_fbank(raw.len() / self.fbank.n_mels, raw)?;
        if previous_pcm.is_empty()
            || first.label == "invalid"
            || (first.label == "complete" && first.confidence() >= 0.65)
            || (first.label == "incomplete" && first.confidence() >= 0.90)
        {
            return Ok(first);
        }
        let prefix = &previous_pcm[previous_pcm.len().saturating_sub(TURNSENSE_MAX_SAMPLES - current.len())..];
        if prefix.is_empty() {
            return Ok(first);
        }
        let (frames, combined) = self.fbank.with_context(prefix, current, raw);
        let second = self.predict_from_fbank(frames, &combined)?;
        if (second.label == "complete" && second.confidence() >= 0.80)
            || (second.label == "incomplete" && second.confidence() >= 0.90)
        {
            return Ok(second);
        }
        Ok(first)
    }

    fn predict_from_fbank(&self, n_frames: usize, raw_fb: &[f32]) -> Result<TurnPrediction> {
        if n_frames == 0 {
            return Ok(TurnPrediction {
                label: "invalid",
                probs: [0.0, 0.0, 1.0],
            });
        }
        let (t_lfr, mut feats) = self.fbank.apply_lfr(raw_fb, n_frames, 7, 6);
        self.cmvn.apply_in_place(&mut feats);
        let lengths = [t_lfr as i64];
        let f_shape = [1i64, t_lfr as i64, 560];
        let l_shape = [1i64];
        let outs = self.sess.run_f32_outputs(
            &[
                OrtInputTensor::SharedF32 {
                    name: "feats",
                    data: Arc::new(feats),
                    shape: &f_shape,
                },
                OrtInputTensor::I64 {
                    name: "feat_lengths",
                    data: &lengths,
                    shape: &l_shape,
                },
            ],
            &["logits"],
        )?;
        let raw = &outs[0];
        if raw.len() < 3 {
            bail!("unexpected TurnSense output len {}", raw.len());
        }
        Ok(decode_turn_probs([raw[0], raw[1], raw[2]]))
    }
}

fn decode_turn_probs(raw: [f32; 3]) -> TurnPrediction {
    // TurnSense v1.1 ONNX exports already-softmaxed probabilities (`sum ~= 1.0`).
    // Handle both probability outputs and raw logit exports cleanly.
    let sum = raw[0] + raw[1] + raw[2];
    let already_probs =
        raw.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)) && (sum - 1.0).abs() < 0.02;
    let probs = if already_probs && sum > 1e-6 {
        [raw[0] / sum, raw[1] / sum, raw[2] / sum]
    } else {
        let m = raw[0].max(raw[1]).max(raw[2]);
        let e0 = (raw[0] - m).exp();
        let e1 = (raw[1] - m).exp();
        let e2 = (raw[2] - m).exp();
        let s = (e0 + e1 + e2).max(1e-12);
        [e0 / s, e1 / s, e2 / s]
    };
    let labels = ["complete", "incomplete", "invalid"];
    let best_idx = if probs[1] > probs[0] && probs[1] >= probs[2] {
        1
    } else if probs[2] > probs[0] && probs[2] > probs[1] {
        2
    } else {
        0
    };
    TurnPrediction {
        label: labels[best_idx],
        probs,
    }
}

/// Structured output parsed from SenseVoiceSmall CTC decoding (`<|zh|><|HAPPY|><|Speech|>...`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SenseVoiceResult {
    pub raw: String,
    pub text: String,
    pub language: String,
    pub emotion: String,
    pub audio_events: Vec<String>,
    pub music: bool,
    /// SenseVoice classified the clip as `<|nospeech|>` / `<|noise|>`: no speech detected.
    #[serde(default)]
    pub no_speech: bool,
    /// SenseVoice detected speech mixed with significant background noise (`<|Speech_Noise|>`, token 25015).
    #[serde(default)]
    pub speech_noise: bool,
    /// Low-confidence character candidates captured during CTC decoding (e.g. `A/B` pairs) at 0 ms extra inference cost.
    #[serde(default)]
    pub low_conf_candidates: Vec<String>,
}

/// Extracts SenseVoice tags (`<|...|>` or `<...>`) and returns `(tags, text_without_tags)`.
fn extract_sensevoice_tags(raw: &str) -> (Vec<String>, String) {
    let mut tags = Vec::new();
    let mut stripped = String::with_capacity(raw.len());
    let mut i = 0usize;
    let bytes = raw.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &raw[i..];
            if let Some(after) = rest.strip_prefix("<|") {
                if let Some(end) = after.find("|>") {
                    tags.push(after[..end].to_string());
                    i += 2 + end + 2;
                    continue;
                }
            } else if let Some(end) = rest[1..].find('>') {
                let inner = &rest[1..1 + end];
                if !inner.contains('<') {
                    tags.push(inner.to_string());
                    i += 1 + end + 1;
                    continue;
                }
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }
    (tags, stripped)
}

/// Parses SenseVoice special tags (`<|zh|>`, `<|HAPPY|>`, `<|Laughter|>`, `<|BGM|>`, `<|withitn|>`...)
/// into clean text, language, emotion, and non-speech audio events.
pub fn parse_sensevoice_output(raw: &str) -> SenseVoiceResult {
    let (raw_tags, stripped_tags) = extract_sensevoice_tags(raw);
    let mut language = "unknown".to_string();
    let mut emotion = String::new();
    let mut audio_events = Vec::new();
    let mut music = false;
    let mut speech_noise = false;

    for raw_tag in raw_tags {
        let tag = raw_tag.trim().to_ascii_uppercase();
        if tag.starts_with('/') {
            continue;
        }
        if language == "unknown" {
            let lang = match tag.as_str() {
                "ZH" => Some("chinese"),
                "EN" => Some("english"),
                "JA" => Some("japanese"),
                "KO" => Some("korean"),
                "YUE" => Some("cantonese"),
                "NOSPEECH" | "NOISE" => Some("noise"),
                _ => None,
            };
            if let Some(l) = lang {
                language = l.to_string();
                continue;
            }
        }
        let emo = match tag.as_str() {
            "HAPPY" => Some("happy"),
            "SAD" => Some("sad"),
            "ANGRY" => Some("angry"),
            "NEUTRAL" => Some("neutral"),
            "FEARFUL" => Some("fearful"),
            "DISGUSTED" => Some("disgusted"),
            "SURPRISED" => Some("surprised"),
            "EMO_UNKNOWN" => Some("unknown"),
            _ => None,
        };
        if let Some(e) = emo {
            if emotion.is_empty() {
                emotion = e.to_string();
            }
            continue;
        }
        if tag == "BGM" {
            music = true;
            continue;
        }
        if tag == "SPEECH_NOISE" {
            speech_noise = true;
            if !audio_events.iter().any(|x| x == "speech_noise") {
                audio_events.push("speech_noise".to_string());
            }
            continue;
        }
        let evt = match tag.as_str() {
            "LAUGH" | "LAUGHTER" => Some("laugh"),
            "SIGH" => Some("sigh"),
            "BREATH" => Some("breath"),
            "COUGH" => Some("cough"),
            "CLAP" | "APPLAUSE" => Some("clap"),
            "CRY" | "CRYING" => Some("cry"),
            "SNEEZE" => Some("sneeze"),
            "SING" => Some("sing"),
            _ => None,
        };
        if let Some(ev) = evt {
            if !audio_events.iter().any(|x| x == ev) {
                audio_events.push(ev.to_string());
            }
        }
    }

    // Rich-text output uses emoji event markers (music, applause, laugh, cry, sneeze/cough): bucket them as events and strip them from text
    // so a standalone emoji is not mistaken for spoken words.
    for c in raw.chars() {
        let ev = match c as u32 {
            0x1f3bc => {
                music = true;
                None
            }
            0x1f44f => Some("clap"),
            0x1f600 | 0x1f606 => Some("laugh"),
            0x1f62d => Some("cry"),
            0x1f927 => Some("sneeze"),
            0x1f637 => Some("cough"),
            _ => None,
        };
        if let Some(ev) = ev {
            if !audio_events.iter().any(|x| x == ev) {
                audio_events.push(ev.to_string());
            }
        }
    }
    let stripped = crate::engines::asr_guard::strip_pictographs(&stripped_tags);
    let text = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    SenseVoiceResult {
        raw: raw.to_string(),
        text,
        no_speech: language == "noise",
        speech_noise,
        language,
        emotion,
        audio_events,
        music,
        low_conf_candidates: Vec::new(),
    }
}

/// Maps language name/code to sherpa-onnx SenseVoice `language` input ID.
pub fn sensevoice_language_id(lang: &str) -> i32 {
    match lang.trim().to_ascii_lowercase().as_str() {
        "zh" | "chinese" | "cn" => 3,
        "en" | "english" => 4,
        "yue" | "cantonese" => 7,
        "ja" | "japanese" | "jp" => 11,
        "ko" | "korean" | "kr" => 12,
        "nospeech" | "noise" => 13,
        _ => 0, // auto
    }
}

/// Loads sherpa-onnx `tokens.txt` (`<token> <id>` per line) into an index-addressed table.
pub fn load_sensevoice_tokens(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path.as_ref())
        .with_context(|| format!("read tokens.txt {}", path.as_ref().display()))?;
    let mut pairs: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    for line in raw.lines() {
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            continue;
        }
        let Some((tok, id_str)) = line.rsplit_once(' ') else {
            continue;
        };
        if let Ok(id) = id_str.trim().parse::<usize>() {
            max_id = max_id.max(id);
            pairs.push((id, tok.to_string()));
        }
    }
    if pairs.is_empty() {
        bail!("no valid tokens parsed from {}", path.as_ref().display());
    }
    let mut table = vec![String::new(); max_id + 1];
    for (id, tok) in pairs {
        table[id] = tok;
    }
    Ok(table)
}

/// Greedy CTC decoder for SenseVoice logits `[T, vocab_size]` with `blank_id = 0`.
pub fn ctc_greedy_decode(logits: &[f32], vocab_size: usize, tokens: &[String]) -> String {
    if vocab_size == 0 || tokens.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let mut prev_id: Option<usize> = None;
    for frame in logits.chunks_exact(vocab_size) {
        let (best_id, _) = ctc_top_two(frame, false);
        if best_id != 0 && Some(best_id) != prev_id {
            if let Some(tok) = tokens.get(best_id) {
                out.push_str(tok);
            }
        }
        prev_id = Some(best_id);
    }
    out.replace(wife_infer::tokenizer::SPM_SPACE, " ")
}

// Strict comparison keeps the first index on ties. Once no candidate can be
// emitted, there is no reason to maintain a second maximum.
fn ctc_top_two(frame: &[f32], need_second: bool) -> (usize, usize) {
    let (mut best, mut next) = (0, 0);
    let (mut hi, mut lo) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in frame.iter().enumerate() {
        if v > hi {
            (next, lo) = (best, hi);
            (best, hi) = (i, v);
        } else if need_second && v > lo {
            (next, lo) = (i, v);
        }
    }
    (best, next)
}

fn low_ctc_confidence(frame: &[f32], peak: f32, threshold: f32) -> bool {
    // Preserve f32 reduction order and the strict threshold. A partial sum
    // already below the probability threshold cannot recover except via NaN.
    if !peak.is_finite() {
        return 1.0 < threshold;
    }
    let mut sum = 0.0f32;
    for (i, block) in frame.chunks(64).enumerate() {
        for &value in block {
            sum += (value - peak).exp();
        }
        if sum > 0.0 && 1.0 / sum < threshold {
            let rest = &frame[(64 * i + block.len())..];
            return 1.0 < threshold || !rest.iter().any(|v| v.is_nan());
        }
    }
    (if sum > 0.0 { 1.0 / sum } else { 1.0 }) < threshold
}

/// Greedy CTC decoder with low-confidence character candidate extraction (`0 ms`, reuses logits top-1/top-2 probabilities directly).
pub fn ctc_greedy_decode_with_candidates(
    logits: &[f32],
    vocab_size: usize,
    tokens: &[String],
    low_conf_threshold: f32,
) -> (String, Vec<String>) {
    decode_candidates(logits, vocab_size, tokens, low_conf_threshold, &|| false)
}

fn decode_candidates(
    logits: &[f32], vocab_size: usize, tokens: &[String], low_conf_threshold: f32,
    cancelled: &dyn Fn() -> bool,
) -> (String, Vec<String>) {
    if vocab_size == 0 || tokens.is_empty() {
        return (String::new(), Vec::new());
    }
    let mut out = String::new();
    let mut cands: Vec<String> = Vec::new();
    let mut prev_id: Option<usize> = None;

    for frame in logits.chunks_exact(vocab_size) {
        if cancelled() { return (String::new(), Vec::new()); }
        let (best_id, second_id) = ctc_top_two(frame, cands.len() < 3);
        if best_id != 0 && Some(best_id) != prev_id {
            if let Some(tok) = tokens.get(best_id) {
                out.push_str(tok);
                if cands.len() < 3 && !tok.starts_with("<|") && second_id != 0 {
                    if let Some(alt_tok) = tokens.get(second_id) {
                        if !alt_tok.starts_with("<|")
                            && low_ctc_confidence(frame, frame[best_id], low_conf_threshold)
                        {
                            let a = tok.replace(wife_infer::tokenizer::SPM_SPACE, "").trim().to_string();
                            let b = alt_tok.replace(wife_infer::tokenizer::SPM_SPACE, "").trim().to_string();
                            if !a.is_empty() && !b.is_empty() && !b.starts_with("<|") && a != b {
                                let pair = format!("{a}/{b}");
                                if !cands.contains(&pair) {
                                    cands.push(pair);
                                }
                            }
                        }
                    }
                }
            }
        }
        prev_id = Some(best_id);
    }
    (out.replace(wife_infer::tokenizer::SPM_SPACE, " "), cands)
}



/// Formats a `0 ms` dual-ASR disagreement hint (omits candidate clause when none exist).
pub fn format_asr_alt_hint(alt_text: &str, low_conf_candidates: &[String]) -> String {
    let alt = alt_text.trim();
    if alt.is_empty() {
        return String::new();
    }
    let cands: Vec<&str> = low_conf_candidates
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if cands.is_empty() {
        wife_i18n::global().her().fmt_asr_cue_alt(alt).into_string()
    } else {
        wife_i18n::global().her().fmt_asr_cue_alt_cands(alt, &cands.join(", ")).into_string()
    }
}

/// Native in-process CPU SenseVoiceSmall ONNX recognizer (`sensevoice-onnx/model.int8.onnx`, 0 VRAM).
pub struct SenseVoiceOrt {
    sess: OrtSession,
    tokens: Vec<String>,
    cmvn: Option<CmvnStats>,
    fbank: KaldiFbankExtractor,
}

impl SenseVoiceOrt {
    pub fn load(
        rt: &Arc<OrtRuntime>,
        model_path: impl AsRef<Path>,
        tokens_path: impl AsRef<Path>,
        mvn_path: Option<&Path>,
        threads: usize,
    ) -> Result<Self> {
        let sess = rt.create_session(model_path, threads.max(1))?;
        let tokens = load_sensevoice_tokens(tokens_path)?;
        let cmvn = match mvn_path {
            Some(p) if p.is_file() => Some(CmvnStats::from_am_mvn(p)?),
            _ => None,
        };
        Ok(Self {
            sess,
            tokens,
            cmvn,
            fbank: KaldiFbankExtractor::default(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Transcribes 16 kHz float32 `[-1.0, 1.0]` mono audio and parses language/emotion/event tags.
    pub fn transcribe(
        &self,
        pcm_f32: &[f32],
        language: &str,
        use_itn: bool,
    ) -> Result<SenseVoiceResult> {
        self.transcribe_span(pcm_f32, language, use_itn, None, &|| false)
    }

    pub(crate) fn transcribe_span(
        &self, pcm: &[f32], language: &str, use_itn: bool,
        span: Option<&PcmSpan>, cancelled: &dyn Fn() -> bool,
    ) -> Result<SenseVoiceResult> {
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let raw_fb = match span {
            Some(span) => span.raw_features(&self.fbank, pcm, cancelled),
            None => Arc::new(self.fbank.compute_fbank(pcm).1),
        };
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let n_frames = raw_fb.len() / self.fbank.n_mels;
        if n_frames == 0 {
            return Ok(SenseVoiceResult::default());
        }
        let (t_lfr, mut feats) = self.fbank.apply_lfr(&raw_fb, n_frames, 7, 6);
        if let Some(cmvn) = &self.cmvn {
            cmvn.apply_in_place(&mut feats);
        }
        let x_shape = [1i64, t_lfr as i64, 560];
        let x_len = [t_lfr as i32];
        let lang = [sensevoice_language_id(language)];
        let text_norm = [if use_itn { 14i32 } else { 15i32 }];
        let s1 = [1i64];
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let outs = self.sess.run_cancellable(
            &[
                OrtInputTensor::SharedF32 {
                    name: "x",
                    data: Arc::new(feats),
                    shape: &x_shape,
                },
                OrtInputTensor::I32 {
                    name: "x_length",
                    data: &x_len,
                    shape: &s1,
                },
                OrtInputTensor::I32 {
                    name: "language",
                    data: &lang,
                    shape: &s1,
                },
                OrtInputTensor::I32 {
                    name: "text_norm",
                    data: &text_norm,
                    shape: &s1,
                },
            ],
            &["logits"],
            cancelled,
        )?;
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let (raw, low_conf_candidates) =
            decode_candidates(&outs[0], self.tokens.len(), &self.tokens, 0.65, cancelled);
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let mut parsed = parse_sensevoice_output(&raw);
        parsed.low_conf_candidates = low_conf_candidates;
        Ok(parsed)
    }
}

/// Streaming VAD + TurnSense turn-endpoint tracker (pure state machine, mockable without real audio).
#[derive(Debug, Clone)]
pub struct TurnTrackerConfig {
    pub vad_strong: f32,
    pub vad_start: f32,
    pub vad_continue: f32,
    pub onset_frames: usize,
    pub pre_roll_frames: usize,
    pub pause_prepare_secs: f32,
    pub turn_check_secs: f32,
    pub silence_secs: f32,
    pub midsentence_hold_secs: f32,
    pub max_utterance_secs: f32,
    pub partial_stride_samples: usize,
    pub complete_confidence: f32,
    pub incomplete_confidence: f32,
    pub invalid_confidence: f32,
}

impl Default for TurnTrackerConfig {
    fn default() -> Self {
        Self {
            vad_strong: 0.50,
            vad_start: 0.35,
            vad_continue: 0.25,
            onset_frames: 2,
            pre_roll_frames: 8, // ~256 ms
            pause_prepare_secs: 0.16,
            turn_check_secs: 0.45,
            silence_secs: 1.0,
            midsentence_hold_secs: 0.8,
            max_utterance_secs: 30.0,
            partial_stride_samples: 10 * 960, // 600 ms
            complete_confidence: 0.65,
            incomplete_confidence: 0.90,
            invalid_confidence: 0.70,
        }
    }
}

impl TurnTrackerConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        let pause_prepare_secs = (cfg.get_f64("asr_pause_prepare_secs", d.pause_prepare_secs as f64) as f32)
            .clamp(0.06, 0.80);
        let turn_check_secs = (cfg.get_f64("asr_turn_check_secs", d.turn_check_secs as f64) as f32)
            .clamp(pause_prepare_secs + 0.06, 2.0);
        let silence_secs = (cfg.get_f64("asr_silence_secs", d.silence_secs as f64) as f32)
            .clamp(turn_check_secs + 0.10, 4.0);
        let midsentence_hold_secs = (cfg.get_f64("asr_midsentence_hold_secs", d.midsentence_hold_secs as f64) as f32)
            .clamp(0.20, 3.0);
        let max_utterance_secs = (cfg.get_f64("asr_max_utterance_secs", d.max_utterance_secs as f64) as f32)
            .clamp(5.0, 120.0);
        let partial_stride_ms = (cfg.get_u64("asr_partial_stride_ms", 600) as usize).clamp(160, 2000);
        Self {
            vad_strong: (cfg.get_f64("asr_vad_strong", d.vad_strong as f64) as f32).clamp(0.20, 0.95),
            vad_start: (cfg.get_f64("asr_vad_start", d.vad_start as f64) as f32).clamp(0.10, 0.90),
            vad_continue: (cfg.get_f64("asr_vad_continue", d.vad_continue as f64) as f32).clamp(0.05, 0.85),
            onset_frames: (cfg.get_u64("asr_vad_onset_frames", d.onset_frames as u64) as usize).clamp(1, 10),
            pre_roll_frames: (cfg.get_u64("asr_vad_pre_roll_frames", d.pre_roll_frames as u64) as usize).clamp(0, 24),
            pause_prepare_secs,
            turn_check_secs,
            silence_secs,
            midsentence_hold_secs,
            max_utterance_secs,
            partial_stride_samples: (ASR_SAMPLE_RATE * partial_stride_ms) / 1000,
            complete_confidence: (cfg.get_f64("asr_turn_complete_conf", d.complete_confidence as f64) as f32)
                .clamp(0.40, 0.98),
            incomplete_confidence: (cfg.get_f64("asr_turn_incomplete_conf", d.incomplete_confidence as f64) as f32)
                .clamp(0.50, 0.99),
            invalid_confidence: (cfg.get_f64("asr_turn_invalid_conf", d.invalid_confidence as f64) as f32)
                .clamp(0.45, 0.99),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointReason {
    TurnComplete,
    TurnInvalid,
    Silence,
    MaxDuration,
    ManualStop,
}

/// Snapshots share complete PCM blocks. Only the consumer that actually runs
/// inference needs contiguous input. Feature history belongs to one utterance.
#[derive(Debug, Clone, Default)]
pub struct PcmSpan {
    blocks: Vec<Arc<Vec<f32>>>,
    len: usize,
    features: Arc<parking_lot::Mutex<Arc<Vec<f32>>>>,
}

impl PartialEq for PcmSpan {
    fn eq(&self, other: &Self) -> bool {
        self.blocks == other.blocks
    }
}

impl From<Vec<f32>> for PcmSpan {
    fn from(samples: Vec<f32>) -> Self {
        Self { len: samples.len(), blocks: vec![Arc::new(samples)], ..Default::default() }
    }
}

impl PcmSpan {
    fn append(&mut self, samples: &[f32]) {
        if let Some(last) = self.blocks.last_mut().and_then(Arc::get_mut) {
            last.extend_from_slice(samples);
        } else {
            self.blocks.push(Arc::new(samples.to_vec()));
        }
        self.len += samples.len();
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn same_snapshot(&self, other: &Self) -> bool {
        self.len == other.len && self.blocks.len() == other.blocks.len()
            && self.blocks.iter().zip(&other.blocks).all(|(a, b)| Arc::ptr_eq(a, b))
    }

    pub fn samples(&self) -> std::borrow::Cow<'_, [f32]> {
        if let [block] = self.blocks.as_slice() {
            return std::borrow::Cow::Borrowed(block.as_slice());
        }
        std::borrow::Cow::Owned(self.tail(self.len))
    }

    pub(crate) fn tail(&self, count: usize) -> Vec<f32> {
        let mut start = self.len.saturating_sub(count);
        let mut samples = Vec::with_capacity(self.len - start);
        for block in &self.blocks {
            if start < block.len() {
                samples.extend_from_slice(&block[start..]);
            }
            start = start.saturating_sub(block.len());
        }
        samples
    }

    // Kaldi raw frames depend only on their own 400 samples. Recompute LFR
    // and CMVN because the former pads its right boundary on every extension.
    fn raw_features(
        &self, fbank: &KaldiFbankExtractor, pcm: &[f32], cancelled: &dyn Fn() -> bool,
    ) -> Arc<Vec<f32>> {
        let cached = self.features.lock().clone();
        let frames = pcm.len().checked_sub(fbank.frame_len).map_or(0, |n| n / fbank.frame_shift + 1);
        let ready = cached.len() / fbank.n_mels;
        if ready == frames {
            return cached;
        }
        if ready > frames {
            return Arc::new(cached[..frames * fbank.n_mels].to_vec());
        }
        let mut raw = Vec::with_capacity(frames * fbank.n_mels);
        raw.extend_from_slice(&cached);
        fbank.append_fbank(&pcm[ready * fbank.frame_shift..], fbank.sample_scale,
            &mut fbank.new_scratch(), &mut raw, cancelled);
        // Cancellation only cuts between frames, so the finished portion
        // remains reusable even if this request will not publish a transcript.
        let raw = Arc::new(raw);
        let mut slot = self.features.lock();
        if slot.len() < raw.len() {
            *slot = raw.clone();
        }
        raw
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TurnTrackerEvent {
    None,
    SpeechStarted { utterance_id: u64 },
    PartialReady { utterance_id: u64, audio: PcmSpan },
    PausePrepare { utterance_id: u64, audio: PcmSpan },
    PauseCheckNeeded { utterance_id: u64, audio: PcmSpan },
    SpeechEnded {
        utterance_id: u64,
        reason: EndpointReason,
        audio: PcmSpan,
    },
}

pub struct StreamingTurnTracker {
    cfg: TurnTrackerConfig,
    utterance_id: u64,
    speaking: bool,
    onset: usize,
    last_frame_voiced: bool,
    silence_secs: f32,
    hold_secs: f32,
    pause_prepared: bool,
    turn_checked: bool,
    last_partial_len: usize,
    pre_roll: VecDeque<Vec<f32>>,
    speech: PcmSpan,
    previous_utterance: PcmSpan,
}

impl StreamingTurnTracker {
    pub fn new(cfg: TurnTrackerConfig) -> Self {
        Self {
            cfg,
            utterance_id: 0,
            speaking: false,
            onset: 0,
            last_frame_voiced: false,
            silence_secs: 0.0,
            hold_secs: 0.0,
            pause_prepared: false,
            turn_checked: false,
            last_partial_len: 0,
            pre_roll: VecDeque::new(),
            speech: PcmSpan::default(),
            previous_utterance: PcmSpan::default(),
        }
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    pub fn last_frame_voiced(&self) -> bool {
        self.last_frame_voiced
    }

    pub fn previous_utterance(&self) -> &PcmSpan {
        &self.previous_utterance
    }

    pub fn utterance_len(&self) -> usize {
        self.speech.len
    }

    pub fn utterance_tail(&self, count: usize) -> Vec<f32> {
        self.speech.tail(count)
    }

    /// Feeds one 512-sample (32 ms) chunk alongside its VAD speech probability and SNR gate flag.
    pub fn push_frame(
        &mut self,
        chunk: &[f32],
        vad_prob: f32,
        soft_gate_ok: bool,
    ) -> TurnTrackerEvent {
        let frame_secs = chunk.len() as f32 / ASR_SAMPLE_RATE as f32;
        let strong = vad_prob >= self.cfg.vad_strong;
        let soft = soft_gate_ok && vad_prob >= self.cfg.vad_start;
        self.last_frame_voiced = strong || soft || (self.speaking && vad_prob >= self.cfg.vad_continue);

        if !self.speaking {
            self.onset = if strong {
                self.cfg.onset_frames
            } else if soft {
                self.onset + 1
            } else {
                0
            };
            if self.onset < self.cfg.onset_frames {
                if self.cfg.pre_roll_frames != 0 {
                    let mut frame = if self.pre_roll.len() == self.cfg.pre_roll_frames {
                        self.pre_roll.pop_front().expect("full pre-roll")
                    } else {
                        Vec::with_capacity(chunk.len())
                    };
                    frame.clear();
                    frame.extend_from_slice(chunk);
                    self.pre_roll.push_back(frame);
                }
                return TurnTrackerEvent::None;
            }
            self.utterance_id += 1;
            self.speaking = true;
            self.onset = 0;
            self.silence_secs = 0.0;
            self.hold_secs = 0.0;
            self.pause_prepared = false;
            self.turn_checked = false;
            self.last_partial_len = 0;
            while let Some(pre) = self.pre_roll.pop_front() {
                self.speech.append(&pre);
            }
            self.speech.append(chunk);
            return TurnTrackerEvent::SpeechStarted {
                utterance_id: self.utterance_id,
            };
        }

        self.speech.append(chunk);

        if self.last_frame_voiced {
            self.silence_secs = 0.0;
            self.hold_secs = 0.0;
            self.pause_prepared = false;
            self.turn_checked = false;
            if self.speech.len - self.last_partial_len >= self.cfg.partial_stride_samples {
                self.last_partial_len = self.speech.len;
                return TurnTrackerEvent::PartialReady {
                    utterance_id: self.utterance_id,
                    audio: self.speech.clone(),
                };
            }
        } else {
            self.silence_secs += frame_secs;
            if !self.pause_prepared
                && self.cfg.pause_prepare_secs > 0.0
                && self.cfg.pause_prepare_secs < self.cfg.turn_check_secs
                && self.silence_secs >= self.cfg.pause_prepare_secs
            {
                self.pause_prepared = true;
                return TurnTrackerEvent::PausePrepare {
                    utterance_id: self.utterance_id,
                    audio: self.speech.clone(),
                };
            }
            if !self.turn_checked && self.silence_secs >= self.cfg.turn_check_secs {
                self.turn_checked = true;
                return TurnTrackerEvent::PauseCheckNeeded {
                    utterance_id: self.utterance_id,
                    audio: self.speech.clone(),
                };
            }
            if self.silence_secs >= self.cfg.silence_secs + self.hold_secs {
                return self.finish(EndpointReason::Silence);
            }
        }

        if self.speech.len as f32 / ASR_SAMPLE_RATE as f32 >= self.cfg.max_utterance_secs {
            return self.finish(EndpointReason::MaxDuration);
        }

        TurnTrackerEvent::None
    }

    /// Applies a `TurnSenseOrt` prediction obtained after `PauseCheckNeeded`.
    pub fn apply_turn_prediction(&mut self, pred: &TurnPrediction) -> TurnTrackerEvent {
        if !self.speaking {
            return TurnTrackerEvent::None;
        }
        if pred.label == "complete" && pred.confidence() >= self.cfg.complete_confidence {
            return self.finish(EndpointReason::TurnComplete);
        }
        if pred.label == "invalid" && pred.confidence() >= self.cfg.invalid_confidence {
            return self.finish(EndpointReason::TurnInvalid);
        }
        if pred.label == "incomplete" && pred.confidence() >= self.cfg.incomplete_confidence {
            self.hold_secs = self.cfg.midsentence_hold_secs;
        }
        TurnTrackerEvent::None
    }

    pub fn stop_utterance(&mut self) -> TurnTrackerEvent {
        if !self.speaking {
            self.pre_roll.clear();
            return TurnTrackerEvent::None;
        }
        self.finish(EndpointReason::ManualStop)
    }

    fn finish(&mut self, reason: EndpointReason) -> TurnTrackerEvent {
        let audio = std::mem::take(&mut self.speech);
        self.previous_utterance = if audio.len > TURNSENSE_MAX_SAMPLES {
            PcmSpan::from(audio.tail(TURNSENSE_MAX_SAMPLES))
        } else {
            audio.clone()
        };
        self.speaking = false;
        self.onset = 0;
        self.silence_secs = 0.0;
        self.hold_secs = 0.0;
        self.pause_prepared = false;
        self.turn_checked = false;
        self.last_partial_len = 0;
        TurnTrackerEvent::SpeechEnded {
            utterance_id: self.utterance_id,
            reason,
            audio,
        }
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

/// Abstraction for speaker embedding extraction (implemented by `CamPlusPlusOrt` and mock tests).
pub trait VoiceprintExtractor: Send + Sync {
    fn extract_embedding(&self, pcm_f32: &[f32], min_voiced_secs: f32) -> Result<(Vec<f32>, f32)>;
}

/// Native CPU WeSpeaker CAM++ ONNX voiceprint extractor (`[1, T, 80]` Kaldi Fbank + utterance CMN -> 192-d L2 vector).
pub struct CamPlusPlusOrt {
    sess: OrtSession,
    fbank: KaldiFbankExtractor,
    input_name: String,
    output_name: String,
}

impl CamPlusPlusOrt {
    pub fn load(rt: &Arc<OrtRuntime>, model_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_io(rt, model_path, "input", "output")
    }

    pub fn load_with_io(
        rt: &Arc<OrtRuntime>,
        model_path: impl AsRef<Path>,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
    ) -> Result<Self> {
        let sess = rt.create_session(model_path, 2)?;
        // Feed unit-scale [-1, 1] float32 into kaldi.fbank + utterance CMN.
        let fbank = KaldiFbankExtractor::default().with_sample_scale(1.0);
        Ok(Self {
            sess,
            fbank,
            input_name: input_name.into(),
            output_name: output_name.into(),
        })
    }

    /// Computes `[T, 80]` utterance-CMN Fbank features for the speaker model.
    pub fn extract_fbank_cmn(&self, trimmed_pcm: &[f32]) -> (usize, Vec<f32>) {
        let (n_frames, mut fb) = self.fbank.compute_fbank(trimmed_pcm);
        if n_frames == 0 {
            return (0, fb);
        }
        let d = self.fbank.n_mels;
        let mut mean = vec![0.0f64; d];
        for row in fb.chunks_exact(d) {
            for i in 0..d {
                mean[i] += row[i] as f64;
            }
        }
        for m in &mut mean {
            *m /= n_frames as f64;
        }
        for row in fb.chunks_exact_mut(d) {
            for i in 0..d {
                row[i] -= mean[i] as f32;
            }
        }
        (n_frames, fb)
    }
}

impl VoiceprintExtractor for CamPlusPlusOrt {
    fn extract_embedding(&self, pcm_f32: &[f32], min_voiced_secs: f32) -> Result<(Vec<f32>, f32)> {
        let (trimmed, voiced) = trim_voice(pcm_f32, ASR_SAMPLE_RATE)?;
        self.extract_trimmed(&trimmed, voiced, min_voiced_secs, &|| false)
    }
}

impl CamPlusPlusOrt {
    pub(crate) fn extract_trimmed(
        &self, trimmed: &[f32], voiced: f32, min_voiced_secs: f32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, f32)> {
        anyhow::ensure!(!cancelled(), "obsolete speaker request");
        if voiced < min_voiced_secs {
            bail!("{}", wife_i18n::his().fmt_error_svc_asr_voiced_short(&format!("{voiced:.2}"), &format!("{min_voiced_secs:.2}")));
        }
        let (n_frames, feats) = self.extract_fbank_cmn(trimmed);
        if n_frames == 0 {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAsrFramesShort));
        }
        let shape = [1i64, n_frames as i64, self.fbank.n_mels as i64];
        let outs = self.sess.run_cancellable(
            &[OrtInputTensor::SharedF32 {
                name: &self.input_name,
                data: Arc::new(feats),
                shape: &shape,
            }],
            &[&self.output_name],
            cancelled,
        )?;
        let mut emb = outs
            .into_iter()
            .next()
            .context("WeSpeaker CAM++ returned empty output")?;
        if emb.len() != SPEAKER_EMBED_DIM || !valid_embedding(&emb) {
            bail!("invalid WeSpeaker CAM++ embedding");
        }
        l2_normalize(&mut emb);
        Ok((emb, voiced))
    }
}

fn valid_embedding(values: &[f32]) -> bool {
    let energy = values.iter().map(|x| x * x).sum::<f32>();
    energy.is_finite() && energy > 0.0
}

/// Single-source configuration for speaker verification & auto-collection guardrails.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeakerVerificationConfig {
    pub min_voiced_secs: f32,
    pub short_min_voiced_secs: f32,
    pub recent_window_secs: f64,
    pub recent_min_threshold: f32,
    pub recent_anchor_min_voiced_secs: f32,
    pub recent_anchor_margin: f32,
    pub auto_collect_min_voiced_secs: f32,
    pub auto_collect_margin: f32,
    pub auto_collect_solo_offset: f32,
    pub auto_collect_solo_floor: f32,
    pub auto_collect_dedup_sim: f32,
}

impl Default for SpeakerVerificationConfig {
    fn default() -> Self {
        Self {
            min_voiced_secs: 0.25,
            short_min_voiced_secs: 0.12,
            recent_window_secs: 30.0,
            recent_min_threshold: 0.65,
            recent_anchor_min_voiced_secs: 1.0,
            recent_anchor_margin: 0.10,
            auto_collect_min_voiced_secs: 1.2,
            auto_collect_margin: 0.08,
            auto_collect_solo_offset: 0.05,
            auto_collect_solo_floor: 0.35,
            auto_collect_dedup_sim: 0.88,
        }
    }
}

impl SpeakerVerificationConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        Self {
            min_voiced_secs: (cfg.get_f64("speaker_min_voiced_secs", d.min_voiced_secs as f64) as f32)
                .clamp(0.10, 1.0),
            short_min_voiced_secs: (cfg.get_f64("speaker_short_min_voiced_secs", d.short_min_voiced_secs as f64) as f32)
                .clamp(0.06, 0.50),
            recent_window_secs: cfg.get_f64("speaker_recent_window_secs", d.recent_window_secs).clamp(5.0, 120.0),
            recent_min_threshold: (cfg.get_f64("speaker_recent_min_threshold", d.recent_min_threshold as f64) as f32)
                .clamp(ServicesSpec::global().mic_voice.speaker_threshold_min, 0.90),
            recent_anchor_min_voiced_secs: (cfg.get_f64("speaker_recent_anchor_min_voiced_secs", d.recent_anchor_min_voiced_secs as f64) as f32)
                .clamp(0.4, 3.0),
            recent_anchor_margin: (cfg.get_f64("speaker_recent_anchor_margin", d.recent_anchor_margin as f64) as f32)
                .clamp(0.02, 0.30),
            auto_collect_min_voiced_secs: (cfg.get_f64("speaker_auto_collect_min_voiced_secs", d.auto_collect_min_voiced_secs as f64) as f32)
                .clamp(0.5, 4.0),
            auto_collect_margin: (cfg.get_f64("speaker_auto_collect_margin", d.auto_collect_margin as f64) as f32)
                .clamp(0.02, 0.25),
            auto_collect_solo_offset: (cfg.get_f64("speaker_auto_collect_solo_offset", d.auto_collect_solo_offset as f64) as f32)
                .clamp(0.0, 0.20),
            auto_collect_solo_floor: (cfg.get_f64("speaker_auto_collect_solo_floor", d.auto_collect_solo_floor as f64) as f32)
                .clamp(0.20, 0.65),
            auto_collect_dedup_sim: (cfg.get_f64("speaker_auto_collect_dedup_sim", d.auto_collect_dedup_sim as f64) as f32)
                .clamp(0.75, 0.98),
        }
    }
}

/// Rich speaker verification result preserving per-condition match scores and cosine drift.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerMatchDetail {
    pub accepted: bool,
    pub similarity: f32,
    pub source: &'static str,
    pub best_template: Option<String>,
    pub best_condition: Option<VoiceprintCondition>,
    pub condition_scores: Vec<(VoiceprintCondition, f32)>,
    pub recent_similarity: f32,
    /// Cosine drift relative to the recent-speaker anchor (or global cluster centroid when no recent anchor is active).
    pub cosine_drift: Option<f32>,
}

fn infer_template_condition(name: &str) -> Option<VoiceprintCondition> {
    if let Some(rest) = name.strip_prefix(MULTI_CONDITION_CLUSTER_PREFIX) {
        return VoiceprintCondition::from_code(rest);
    }
    if let Some(rest) = name.strip_prefix(MULTI_CONDITION_SLOT_PREFIX) {
        let mut parts = rest.splitn(2, '_');
        let slot_idx = parts.next().and_then(|s| s.parse::<usize>().ok());
        return parts
            .next()
            .and_then(VoiceprintCondition::from_code)
            .or_else(|| slot_idx.map(VoiceprintCondition::from_slot_index));
    }
    for cond in VoiceprintCondition::ALL {
        let suffix = format!("_{}", cond.code());
        if name.ends_with(&suffix) {
            return Some(cond);
        }
    }
    None
}

/// Pure-Rust NumPy `.npy` v1/v2 vector loader + L2-normalized WeSpeaker CAM++ voiceprint cosine verifier.
#[derive(Debug, Clone)]
pub struct SpeakerVerifier {
    pub prototypes: Vec<(String, Vec<f32>)>,
    recent: Option<(f64, Vec<f32>)>,
    config: SpeakerVerificationConfig,
}

impl SpeakerVerifier {
    pub fn with_config(mut self, config: SpeakerVerificationConfig) -> Self {
        self.config = config;
        self
    }

    pub fn set_config(&mut self, config: SpeakerVerificationConfig) {
        self.config = config;
    }

    pub fn config(&self) -> SpeakerVerificationConfig {
        self.config
    }

    pub fn forget_recent(&mut self) {
        self.recent = None;
    }

    pub fn minimum_voiced(&self, now: f64) -> f32 {
        if self
            .recent
            .as_ref()
            .is_some_and(|(at, _)| (0.0..=self.config.recent_window_secs).contains(&(now - at)))
        {
            self.config.short_min_voiced_secs
        } else {
            self.config.min_voiced_secs
        }
    }

    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let mut prototypes = Vec::new();
        let entries = match std::fs::read_dir(dir.as_ref()) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::from_vectors(Vec::new()));
            }
            Err(err) => return Err(err.into()),
        };
        let mut paths = Vec::new();
        for entry in entries {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy")) {
                paths.push(path);
            }
        }
        paths.sort();
        for path in paths {
            let mut vector = read_npy_f32(&path)?;
            anyhow::ensure!(valid_embedding(&vector), "invalid speaker template");
            l2_normalize(&mut vector);
            let name = path.file_stem().context("missing speaker template name")?;
            prototypes.push((name.to_string_lossy().into_owned(), vector));
        }
        Ok(Self {
            prototypes,
            recent: None,
            config: SpeakerVerificationConfig::default(),
        })
    }

    pub fn from_vectors(vecs: Vec<(String, Vec<f32>)>) -> Self {
        let normalized = vecs
            .into_iter()
            .map(|(n, mut v)| {
                l2_normalize(&mut v);
                (n, v)
            })
            .collect();
        Self {
            prototypes: normalized,
            recent: None,
            config: SpeakerVerificationConfig::default(),
        }
    }

    pub fn max_similarity(&self, probe: &[f32]) -> f32 {
        let mut norm_probe = probe.to_vec();
        l2_normalize(&mut norm_probe);
        self.prototypes
            .iter()
            .map(|(_, proto)| cosine_pre_normed(proto, &norm_probe))
            .fold(-1.0f32, f32::max)
    }

    pub fn verify(&self, probe: &[f32], threshold: f32) -> (bool, f32) {
        if self.prototypes.is_empty() {
            return (false, 0.0);
        }
        let sim = self.max_similarity(probe);
        (sim >= threshold, sim)
    }

    /// Detailed verification with short-reply recent-speaker confirmation, preserving per-condition
    /// (`daily`, `whisper`, `quick`, `lively`, `warm_tired`) scores and cosine drift metadata.
    pub fn verify_with_recent_detailed(
        &mut self,
        probe: &[f32],
        voiced_secs: f32,
        threshold: f32,
        now_secs: f64,
    ) -> SpeakerMatchDetail {
        if self.prototypes.is_empty() {
            return SpeakerMatchDetail {
                accepted: false,
                similarity: 0.0,
                source: "not_enrolled",
                best_template: None,
                best_condition: None,
                condition_scores: Vec::new(),
                recent_similarity: 0.0,
                cosine_drift: None,
            };
        }
        let mut norm_probe = probe.to_vec();
        l2_normalize(&mut norm_probe);
        let mut score = 0.0f32;
        let mut best_template: Option<String> = None;
        let mut best_condition: Option<VoiceprintCondition> = None;
        let mut cond_best: std::collections::BTreeMap<VoiceprintCondition, f32> =
            std::collections::BTreeMap::new();
        let mut global_centroid_sim: Option<f32> = None;
        let global_cluster_name = format!("{MULTI_CONDITION_CLUSTER_PREFIX}global");

        for (name, proto) in &self.prototypes {
            let sim = cosine_pre_normed(proto, &norm_probe);
            if name == &global_cluster_name {
                global_centroid_sim = Some(sim);
            }
            let cond = infer_template_condition(name);
            if let Some(c) = cond {
                let entry = cond_best.entry(c).or_insert(f32::NEG_INFINITY);
                if sim > *entry {
                    *entry = sim;
                }
            }
            if best_template.is_none() || sim > score {
                score = sim.max(0.0);
                best_template = Some(name.clone());
                best_condition = cond;
            }
        }
        if best_condition.is_none() {
            best_condition = cond_best
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&c, _)| c);
        }

        let recent_active = self
            .recent
            .as_ref()
            .filter(|(at, _)| (0.0..=self.config.recent_window_secs).contains(&(now_secs - *at)))
            .map(|(_, vec)| cosine_pre_normed(vec, &norm_probe));
        let recent_score = recent_active.unwrap_or(0.0);
        let cosine_drift = recent_active
            .map(|r| score - r)
            .or_else(|| global_centroid_sim.map(|g| score - g));

        let mut accepted = voiced_secs >= self.config.min_voiced_secs && score >= threshold;
        let mut source = "enrollment";
        if !accepted
            && (self.config.short_min_voiced_secs..1.5).contains(&voiced_secs)
            && recent_score >= threshold.max(self.config.recent_min_threshold)
        {
            accepted = true;
            source = "recent_confirmed";
        }
        if voiced_secs >= self.config.recent_anchor_min_voiced_secs {
            if score >= threshold + self.config.recent_anchor_margin {
                self.recent = Some((now_secs, norm_probe));
            } else {
                self.recent = None;
            }
        }
        let condition_scores: Vec<(VoiceprintCondition, f32)> = cond_best.into_iter().collect();
        SpeakerMatchDetail {
            accepted,
            similarity: score,
            source,
            best_template,
            best_condition,
            condition_scores,
            recent_similarity: recent_score,
            cosine_drift,
        }
    }

    /// Detailed verification with short-reply 30 s recent-speaker confirmation (`speaker_recognition.py:204`).
    pub fn verify_with_recent(
        &mut self,
        probe: &[f32],
        voiced_secs: f32,
        threshold: f32,
        now_secs: f64,
    ) -> (bool, f32, &'static str) {
        let d = self.verify_with_recent_detailed(probe, voiced_secs, threshold, now_secs);
        (d.accepted, d.similarity, d.source)
    }

    /// Saves a single L2-normalized embedding as standard `.npy` into `dir` and registers it in memory.
    pub fn enroll_embedding(
        &mut self,
        dir: impl AsRef<Path>,
        name: &str,
        embedding: &[f32],
    ) -> Result<PathBuf> {
        if !valid_embedding(embedding) {
            bail!("invalid speaker embedding");
        }
        let mut norm = embedding.to_vec();
        l2_normalize(&mut norm);
        std::fs::create_dir_all(dir.as_ref())?;
        let path = dir.as_ref().join(format!("{name}.npy"));
        write_npy_f32(&path, &norm)?;
        self.prototypes.retain(|(n, _)| n != name);
        self.prototypes.push((name.to_string(), norm));
        Ok(path)
    }

    /// Decides whether a voiceprint embedding should be auto-collected to improve recall
    /// across emotions and acoustic conditions without drifting on `recent_confirmed`.
    pub fn should_auto_collect(&self, input: &AutoCollectProbe<'_>) -> bool {
        if input.voiced_secs < self.config.auto_collect_min_voiced_secs
            || input.probe.is_empty()
            || !input.sim.is_finite()
            || !input.threshold.is_finite()
        {
            return false;
        }
        if !input.probe.iter().any(|&x| x.is_finite() && x.abs() > 1e-8) {
            return false;
        }
        let verified_ok = input.accepted
            && input.source == "enrollment"
            && input.sim >= input.threshold + self.config.auto_collect_margin;
        let solo_floor = (input.threshold - self.config.auto_collect_solo_offset)
            .max(self.config.auto_collect_solo_floor);
        let solo_ok = input.solo_confirmed && (self.prototypes.len() < 3 || input.sim >= solo_floor);
        if !verified_ok && !solo_ok {
            return false;
        }
        if self.prototypes.len() >= 3
            && self.max_similarity(input.probe) >= self.config.auto_collect_dedup_sim
        {
            return false;
        }
        true
    }

    /// Saves an auto-adapted `.npy` voiceprint template and enforces FIFO eviction strictly
    /// on `auto_*` templates (never touching manual `master_*` / `spk_*` / `phone_*` anchors).
    pub fn auto_collect_embedding(
        &mut self,
        dir: impl AsRef<Path>,
        embedding: &[f32],
        now_secs: u64,
        max_auto_templates: usize,
    ) -> Result<Option<PathBuf>> {
        if embedding.is_empty() {
            return Ok(None);
        }
        let mut norm = embedding.to_vec();
        l2_normalize(&mut norm);
        let name = format!(
            "{AUTO_VOICEPRINT_PREFIX}{now_secs}_{:08x}",
            fnv1a_f32(&norm) & 0xffff_ffff
        );
        let dir = dir.as_ref();
        let path = self.enroll_embedding(dir, &name, &norm)?;

        let limit = max_auto_templates.max(1);
        let mut auto_names: Vec<String> = self
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(AUTO_VOICEPRINT_PREFIX))
            .map(|(n, _)| n.clone())
            .collect();
        if auto_names.len() > limit {
            auto_names.sort_by(|a, b| {
                let ts = |s: &str| {
                    s.strip_prefix(AUTO_VOICEPRINT_PREFIX)
                        .and_then(|rest| rest.split('_').next())
                        .and_then(|t| t.parse::<u64>().ok())
                };
                ts(a).cmp(&ts(b)).then_with(|| a.cmp(b))
            });
            let excess = auto_names.len() - limit;
            let to_remove: std::collections::HashSet<String> =
                auto_names.into_iter().take(excess).collect();
            for old_name in &to_remove {
                let _ = std::fs::remove_file(dir.join(format!("{old_name}.npy")));
            }
            self.prototypes.retain(|(n, _)| !to_remove.contains(n));
        }
        Ok(Some(path))
    }

    /// Enrolls one or more audio clips via `extractor`, writing standard `.npy` files compatible with `load_dir`.
    pub fn enroll_clips<E: VoiceprintExtractor>(
        &mut self,
        extractor: &E,
        dir: impl AsRef<Path>,
        clips: &[&[f32]],
        min_voiced_secs: f32,
    ) -> Result<Vec<PathBuf>> {
        if clips.is_empty() {
            bail!("no audio clips provided for speaker enrollment");
        }
        let mut saved = Vec::with_capacity(clips.len());
        for (idx, clip) in clips.iter().enumerate() {
            let (emb, _voiced) = extractor.extract_embedding(clip, min_voiced_secs)?;
            let name = format!("spk_{:016x}_{idx}", fnv1a_f32(&emb));
            let path = self.enroll_embedding(dir.as_ref(), &name, &emb)?;
            saved.push(path);
        }
        Ok(saved)
    }

    /// Computes L2-normalized per-condition cluster centroids plus a global averaged centroid
    /// across all enrolled acoustic conditions. Pure deterministic math (zero randomness).
    pub fn compute_multi_condition_centroids(
        samples: &[(VoiceprintCondition, Vec<f32>)],
    ) -> Vec<(String, Vec<f32>)> {
        use std::collections::BTreeMap;
        let mut by_cond: BTreeMap<VoiceprintCondition, Vec<Vec<f32>>> = BTreeMap::new();
        let mut all_normed: Vec<Vec<f32>> = Vec::new();
        let mut dim: Option<usize> = None;

        for (cond, raw) in samples {
            if raw.is_empty() || !raw.iter().all(|x| x.is_finite()) {
                continue;
            }
            if let Some(d) = dim {
                if raw.len() != d {
                    continue;
                }
            } else {
                dim = Some(raw.len());
            }
            let mut v = raw.clone();
            l2_normalize(&mut v);
            by_cond.entry(*cond).or_default().push(v.clone());
            all_normed.push(v);
        }
        let Some(d) = dim else {
            return Vec::new();
        };

        let mean_unit = |vecs: &[Vec<f32>]| -> Vec<f32> {
            let mut acc = vec![0.0f32; d];
            for v in vecs {
                for (a, &x) in acc.iter_mut().zip(v.iter()) {
                    *a += x;
                }
            }
            let inv = 1.0 / (vecs.len().max(1) as f32);
            for a in &mut acc {
                *a *= inv;
            }
            l2_normalize(&mut acc);
            acc
        };

        let mut out = Vec::new();
        for (cond, vecs) in &by_cond {
            out.push((
                format!("{MULTI_CONDITION_CLUSTER_PREFIX}{}", cond.code()),
                mean_unit(vecs),
            ));
        }
        if !all_normed.is_empty() {
            out.push((
                format!("{MULTI_CONDITION_CLUSTER_PREFIX}global"),
                mean_unit(&all_normed),
            ));
        }
        out
    }

    /// Rebuilds all `master_cluster_*.npy` centroids from the currently stored `master_slot_*`
    /// prototypes on disk and in memory.
    pub fn rebuild_multi_condition_clusters(&mut self, dir: impl AsRef<Path>) -> Result<usize> {
        let dir = dir.as_ref();
        // Remove stale cluster files first
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        if stem.starts_with(MULTI_CONDITION_CLUSTER_PREFIX)
                            && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("npy"))
                        {
                            let _ = std::fs::remove_file(&p);
                        }
                    }
                }
            }
        }
        self.prototypes
            .retain(|(name, _)| !name.starts_with(MULTI_CONDITION_CLUSTER_PREFIX));

        let mut slot_samples: Vec<(VoiceprintCondition, Vec<f32>)> = Vec::new();
        for (name, vec) in &self.prototypes {
            if let Some(rest) = name.strip_prefix(MULTI_CONDITION_SLOT_PREFIX) {
                let mut parts = rest.splitn(2, '_');
                let slot_idx = parts.next().and_then(|s| s.parse::<usize>().ok());
                let cond = parts
                    .next()
                    .and_then(VoiceprintCondition::from_code)
                    .or_else(|| slot_idx.map(VoiceprintCondition::from_slot_index));
                if let Some(c) = cond {
                    slot_samples.push((c, vec.clone()));
                }
            }
        }
        let centroids = Self::compute_multi_condition_centroids(&slot_samples);
        let count = centroids.len();
        for (cname, cvec) in centroids {
            self.enroll_embedding(dir, &cname, &cvec)?;
        }
        Ok(count)
    }

    /// Enrolls or replaces a specific multi-condition voiceprint slot (`0..10`),
    /// saves `master_slot_<idx>_<cond>.npy`, and recomputes per-condition + global cluster centroids.
    pub fn enroll_multi_condition_slot(
        &mut self,
        dir: impl AsRef<Path>,
        slot_index: usize,
        condition: VoiceprintCondition,
        embedding: &[f32],
    ) -> Result<PathBuf> {
        anyhow::ensure!(valid_embedding(embedding), "invalid speaker embedding");
        self.recent = None;
        let dir = dir.as_ref();
        // Remove any previous sample recorded for this exact slot index (supports clean re-recording).
        let slot_prefix = format!("{MULTI_CONDITION_SLOT_PREFIX}{slot_index:02}_");
        self.prototypes.retain(|(n, _)| !n.starts_with(&slot_prefix));
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with(&slot_prefix))
                    {
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
        }
        let name = format!("{MULTI_CONDITION_SLOT_PREFIX}{slot_index:02}_{}", condition.code());
        let saved = self.enroll_embedding(dir, &name, embedding)?;
        let _ = self.rebuild_multi_condition_clusters(dir)?;
        Ok(saved)
    }

    /// Removes a specific multi-condition slot sample and recomputes remaining cluster centroids.
    pub fn remove_multi_condition_slot(
        &mut self,
        dir: impl AsRef<Path>,
        slot_index: usize,
    ) -> Result<bool> {
        let dir = dir.as_ref();
        let slot_prefix = format!("{MULTI_CONDITION_SLOT_PREFIX}{slot_index:02}_");
        let before = self.prototypes.len();
        self.prototypes.retain(|(n, _)| !n.starts_with(&slot_prefix));
        let mut removed_disk = false;
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with(&slot_prefix))
                    {
                        if std::fs::remove_file(&p).is_ok() {
                            removed_disk = true;
                        }
                    }
                }
            }
        }
        let removed = removed_disk || self.prototypes.len() < before;
        if removed {
            self.recent = None;
            let _ = self.rebuild_multi_condition_clusters(dir)?;
        }
        Ok(removed)
    }
}

fn fnv1a_f32(vals: &[f32]) -> u64 {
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
fn l2_normalize(v: &mut [f32]) {
    let _ = wife_infer::cpu_simd::l2_normalize_f32_inplace(v);
}

#[inline]
fn cosine_pre_normed(a: &[f32], b: &[f32]) -> f32 {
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

/// Typed probe for `SpeakerVerifier::should_auto_collect`.
#[derive(Debug, Clone, Copy)]
pub struct AutoCollectProbe<'a> {
    pub probe: &'a [f32],
    pub voiced_secs: f32,
    pub accepted: bool,
    pub sim: f32,
    pub source: &'a str,
    pub solo_confirmed: bool,
    pub threshold: f32,
}

/// Typed input for `AmbientSoundFrontend::classify`.
#[derive(Debug, Clone, Copy)]
pub struct AmbientClassifyInput<'a> {
    pub pcm_f32: &'a [f32],
    pub sv_events: &'a [String],
    pub sv_music: bool,
    pub source: AudioSourceChannel,
}

/// Typed input for `AmbientSoundFrontend::process_audio`.
#[derive(Debug, Clone, Copy)]
pub struct AmbientProcessInput<'a> {
    pub classify: AmbientClassifyInput<'a>,
    pub foreground: &'a str,
    pub now_secs: f64,
    pub policy: &'a PreferencePolicy,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AmbientTrigger {
    pub kind: AmbientKind,
    pub changed_from: Option<AmbientKind>,
    pub description: String,
    pub intuition: Option<FeelingMatch>,
    pub should_proactive: bool,
}

/// Ambient & paralinguistic auditory frontend connected to `wife_mind::intuition::SensoryIntuition`
///
/// Enforces:
/// - `PreferencePolicy::ambient_audio_enabled` hard gate (when false, completely silent zero output).
/// - Anti-spam rule: steady ambient sound triggers proactive remark only on category change.
/// - Independent 25s cooldown for paralinguistic bursts (routed into `SensoryIntuition`).
pub struct AmbientSoundFrontend {
    intuition: Option<Arc<SensoryIntuition>>,
    enabled: bool,
    current_ambient: Option<AmbientKind>,
    pending_ambient: Option<(AmbientKind, usize)>,
    confirm_frames: usize,
    paralinguistic_cooldown_secs: f64,
    last_paralinguistic_at: f64,
    ambient_change_cooldown_secs: f64,
    last_ambient_trigger_at: f64,
}

impl AmbientSoundFrontend {
    pub fn new(intuition: Option<Arc<SensoryIntuition>>) -> Self {
        Self {
            intuition,
            enabled: true,
            current_ambient: None,
            pending_ambient: None,
            confirm_frames: 1,
            paralinguistic_cooldown_secs: 25.0,
            last_paralinguistic_at: -1e9,
            ambient_change_cooldown_secs: 30.0,
            last_ambient_trigger_at: -1e9,
        }
    }

    pub fn sync_policy(&mut self, policy: &PreferencePolicy) {
        self.enabled = policy.ambient_audio_enabled;
        if !self.enabled {
            self.pending_ambient = None;
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.pending_ambient = None;
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn with_confirm_frames(mut self, frames: usize) -> Self {
        self.confirm_frames = frames.max(1);
        self
    }

    pub fn with_cooldowns(mut self, ambient_change_secs: f64, paralinguistic_secs: f64) -> Self {
        self.ambient_change_cooldown_secs = ambient_change_secs.max(0.0);
        self.paralinguistic_cooldown_secs = paralinguistic_secs.max(0.0);
        self
    }

    pub fn current_ambient(&self) -> Option<&AmbientKind> {
        self.current_ambient.as_ref()
    }

    /// Classifies a non-speech audio segment from SenseVoice tags and acoustic features.
    pub fn classify(input: &AmbientClassifyInput<'_>) -> AmbientKind {
        for ev in input.sv_events {
            match ev.as_str() {
                "laugh" => return AmbientKind::Laugh,
                "sigh" => return AmbientKind::Sigh,
                "breath" => return AmbientKind::BreathHeavy,
                "yawn" => return AmbientKind::Yawn,
                "cough" => return AmbientKind::Cough,
                "sneeze" => return AmbientKind::Sneeze,
                "cry" => return AmbientKind::Cry,
                _ => {}
            }
        }
        if input.sv_music {
            return AmbientKind::Music;
        }
        let feat = extract_acoustic_features(input.pcm_f32);
        if feat.rms_dbfs < -60.0 {
            return AmbientKind::Quiet;
        }
        if feat.steady_ambient {
            if feat.zcr >= 0.20 && feat.high_freq_ratio >= 0.18 {
                return AmbientKind::Rain;
            }
            if feat.zcr >= 0.05 && feat.zcr < 0.20 {
                return AmbientKind::Wind;
            }
        }
        match input.source {
            AudioSourceChannel::SystemLoopback => AmbientKind::SystemSound,
            AudioSourceChannel::Microphone => AmbientKind::Noise,
        }
    }

    /// End-to-end audio observation gated by `PreferencePolicy::ambient_audio_enabled`.
    pub fn process_audio(&mut self, input: &AmbientProcessInput<'_>) -> Option<AmbientTrigger> {
        self.sync_policy(input.policy);
        if !self.enabled {
            return None;
        }
        let kind = Self::classify(&input.classify);
        Some(self.observe(kind, input.foreground, input.now_secs, None))
    }

    /// Processes an observed ambient/paralinguistic event, routes it through `SensoryIntuition`,
    /// and determines whether a proactive remark should be triggered without spamming.
    pub fn observe(
        &mut self,
        kind: AmbientKind,
        foreground: &str,
        now_secs: f64,
        sound_vector: Option<&[f32]>,
    ) -> AmbientTrigger {
        if !self.enabled {
            return AmbientTrigger {
                kind,
                changed_from: None,
                description: String::new(),
                intuition: None,
                should_proactive: false,
            };
        }
        let description = kind.event_description();

        // 1. Paralinguistic bursts (sigh / laugh / cough / sneeze / cry / yawn / breath / room motion):
        //    independent 25s cooldown, outputs localized heard prefix through vector intuition, never overwrites room ambient.
        if kind.is_paralinguistic() {
            let can_fire = now_secs - self.last_paralinguistic_at >= self.paralinguistic_cooldown_secs;
            let intuition = if can_fire {
                self.last_paralinguistic_at = now_secs;
                self.route_intuition(&kind, foreground, now_secs, sound_vector, false)
            } else {
                None
            };
            return AmbientTrigger {
                kind,
                changed_from: None,
                description,
                intuition,
                should_proactive: can_fire,
            };
        }

        // 2. Sustained ambient sounds: require change from `current_ambient` (plus confirmation frames) to prevent spam.
        if self.current_ambient.as_ref() == Some(&kind) {
            self.pending_ambient = None;
            return AmbientTrigger {
                kind,
                changed_from: None,
                description,
                intuition: None,
                should_proactive: false,
            };
        }

        let count = match &mut self.pending_ambient {
            Some((pending_kind, n)) if *pending_kind == kind => {
                *n += 1;
                *n
            }
            _ => {
                self.pending_ambient = Some((kind.clone(), 1));
                1
            }
        };
        if count < self.confirm_frames {
            return AmbientTrigger {
                kind,
                changed_from: None,
                description,
                intuition: None,
                should_proactive: false,
            };
        }

        self.pending_ambient = None;
        let prev = self.current_ambient.replace(kind.clone());
        let meaningful = !matches!(kind, AmbientKind::Quiet | AmbientKind::Noise);
        let cooled_down =
            now_secs - self.last_ambient_trigger_at >= self.ambient_change_cooldown_secs;
        let should_proactive = meaningful && cooled_down;
        let intuition = if should_proactive {
            self.last_ambient_trigger_at = now_secs;
            self.route_intuition(&kind, foreground, now_secs, sound_vector, true)
        } else {
            None
        };

        AmbientTrigger {
            kind,
            changed_from: prev,
            description,
            intuition,
            should_proactive,
        }
    }

    fn route_intuition(
        &self,
        kind: &AmbientKind,
        foreground: &str,
        now_secs: f64,
        sound_vector: Option<&[f32]>,
        background: bool,
    ) -> Option<FeelingMatch> {
        let intui = self.intuition.as_deref()?;
        if let Some(vec) = sound_vector {
            if let Some(hit) = intui.match_sound_vector(vec, foreground) {
                return Some(hit);
            }
        }
        let phrase = kind.intuition_phrase();
        if phrase.is_empty() {
            return None;
        }
        if background {
            intui.react_background(&phrase, foreground, Some(now_secs), None, Some(now_secs))
        } else {
            intui.react(&phrase, foreground, Some(now_secs), None, Some(now_secs))
        }
    }
}

/// Dynamically resolved paths for all native CPU ONNX speech / VAD / turn / speaker / SER / tagging models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAsrPaths {
    pub firered_vad_onnx: PathBuf,
    pub turnsense_onnx: PathBuf,
    pub turnsense_mvn: PathBuf,
    pub livekit_turn_onnx: PathBuf,
    pub livekit_turn_tokenizer: PathBuf,
    pub livekit_turn_languages: PathBuf,
    pub sensevoice_onnx: PathBuf,
    pub sensevoice_tokens: PathBuf,
    pub sensevoice_mvn: PathBuf,
    pub qwen3_asr_dir: PathBuf,
    pub campplus_onnx: PathBuf,
    pub ced_audio_onnx: PathBuf,
    pub emotion2vec_onnx: PathBuf,
    pub speaker_dir: PathBuf,
    pub phone_speaker_dir: PathBuf,
}

fn env_override(var: &str, fallback: PathBuf) -> PathBuf {
    match std::env::var(var) {
        Ok(val) if !val.trim().is_empty() => PathBuf::from(val.trim()),
        _ => fallback,
    }
}

fn catalog_asset_path(
    catalog: &crate::engines::model_downloader::ModelCatalog,
    models_root: &Path,
    slot: &str,
    suffix: &str,
) -> Option<PathBuf> {
    let entry = catalog.entries.iter().find(|e| e.slot.0 == slot)?;
    let file = entry
        .files
        .iter()
        .find(|f| f.rel_path.ends_with(suffix))
        .or_else(|| entry.files.first())?;
    Some(models_root.join(&entry.rel_dir).join(&file.rel_path))
}

impl NativeAsrPaths {
    /// Resolves all model paths strictly from `model_downloader::embedded_catalog()` + `AppHome` (zero hardcoded model filenames/paths).
    pub fn from_base_dir(base_dir: impl AsRef<Path>) -> Self {
        let home = wife_core::home::AppHome::from_root(base_dir.as_ref());
        let models = home.models_dir();
        let speakers = home.speakers_dir().join("master");
        let catalog = crate::engines::model_downloader::embedded_catalog()
            .expect("embedded model_catalog.json must be valid");

        let firered_vad_onnx = catalog_asset_path(&catalog, &models, "asr_vad", ".onnx")
            .expect("catalog missing asr_vad ONNX");
        let turnsense_onnx = catalog_asset_path(&catalog, &models, "asr_turn", ".onnx")
            .expect("catalog missing asr_turn ONNX");
        let turnsense_mvn = catalog_asset_path(&catalog, &models, "asr_turn", ".mvn")
            .expect("catalog missing asr_turn MVN");
        let livekit_turn_onnx = catalog_asset_path(&catalog, &models, "asr_turn_semantic", ".onnx")
            .expect("catalog missing asr_turn_semantic ONNX");
        let livekit_turn_tokenizer = catalog_asset_path(&catalog, &models, "asr_turn_semantic", "tokenizer.json")
            .expect("catalog missing asr_turn_semantic tokenizer");
        let livekit_turn_languages = catalog_asset_path(&catalog, &models, "asr_turn_semantic", "languages.json")
            .expect("catalog missing asr_turn_semantic languages");
        let sensevoice_onnx = catalog_asset_path(&catalog, &models, "asr_streaming", ".onnx")
            .expect("catalog missing asr_streaming ONNX");
        let sensevoice_tokens = catalog_asset_path(&catalog, &models, "asr_streaming", ".txt")
            .expect("catalog missing asr_streaming tokens");
        // Optional SenseVoice MVN derives its directory from catalog slot `asr_streaming` and filename from `asr_turn`.
        let sensevoice_mvn = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "asr_streaming")
            .and_then(|e| {
                e.files
                    .iter()
                    .find(|f| f.rel_path.ends_with(".mvn"))
                    .map(|f| models.join(&e.rel_dir).join(&f.rel_path))
                    .or_else(|| {
                        turnsense_mvn
                            .file_name()
                            .map(|fname| models.join(&e.rel_dir).join(fname))
                    })
            })
            .expect("catalog missing asr_streaming entry");
        let qwen3_asr_dir = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == crate::engines::qwen3_asr::QWEN3_ASR_CATALOG_SLOT)
            .map(|e| models.join(&e.rel_dir))
            .expect("catalog missing asr_high_accuracy entry");
        let campplus_onnx = catalog_asset_path(&catalog, &models, "asr_speaker", ".onnx")
            .expect("catalog missing asr_speaker ONNX");
        let ced_audio_onnx =
            catalog_asset_path(&catalog, &models, crate::engines::ced_audio::CED_CATALOG_SLOT, ".onnx")
                .expect("catalog missing asr_audio_tagging ONNX");
        let emotion2vec_onnx = catalog_asset_path(
            &catalog,
            &models,
            crate::engines::emotion2vec::EMOTION2VEC_CATALOG_SLOT,
            ".onnx",
        )
        .expect("catalog missing asr_ser ONNX");
        let speaker_dir = speakers.join("campplus");
        let phone_speaker_dir = speakers.join("campplus-phone");

        Self {
            firered_vad_onnx,
            turnsense_onnx,
            turnsense_mvn,
            livekit_turn_onnx,
            livekit_turn_tokenizer,
            livekit_turn_languages,
            sensevoice_onnx,
            sensevoice_tokens,
            sensevoice_mvn,
            qwen3_asr_dir,
            campplus_onnx,
            ced_audio_onnx,
            emotion2vec_onnx,
            speaker_dir,
            phone_speaker_dir,
        }
    }

    /// Resolves paths from `base_dir`, honoring per-model `WIFE_*` environment overrides.
    pub fn from_env_or_base(base_dir: impl AsRef<Path>) -> Self {
        Self::from_home(&wife_core::home::AppHome::from_root(base_dir.as_ref()))
    }

    fn from_home(home: &wife_core::home::AppHome) -> Self {
        let mut p = Self::from_base_dir(home.root());
        let models = home.models_dir();
        if !home.extra_model_dirs().is_empty() {
            for asset in [
                &mut p.firered_vad_onnx,
                &mut p.turnsense_onnx,
                &mut p.turnsense_mvn,
                &mut p.livekit_turn_onnx,
                &mut p.livekit_turn_tokenizer,
                &mut p.livekit_turn_languages,
                &mut p.sensevoice_onnx,
                &mut p.sensevoice_tokens,
                &mut p.sensevoice_mvn,
                &mut p.campplus_onnx,
                &mut p.ced_audio_onnx,
                &mut p.emotion2vec_onnx,
            ] {
                if let Ok(relative) = asset.strip_prefix(&models) {
                    if let Some(found) = home.find_model_path(relative) {
                        *asset = found;
                    }
                }
            }
            if let Ok(rel_dir) = p.qwen3_asr_dir.strip_prefix(&models) {
                if let Some(found_cfg) = home.find_model_path(rel_dir.join("config.json")) {
                    if let Some(parent) = found_cfg.parent() {
                        p.qwen3_asr_dir = parent.to_path_buf();
                    }
                }
            }
        }
        p.firered_vad_onnx = env_override("WIFE_FIRERED_VAD_ONNX", p.firered_vad_onnx);
        p.turnsense_onnx = env_override("WIFE_TURNSENSE_ONNX", p.turnsense_onnx);
        p.turnsense_mvn = env_override("WIFE_TURNSENSE_MVN", p.turnsense_mvn);
        p.livekit_turn_onnx = env_override("WIFE_LIVEKIT_TURN_ONNX", p.livekit_turn_onnx);
        p.livekit_turn_tokenizer =
            env_override("WIFE_LIVEKIT_TURN_TOKENIZER", p.livekit_turn_tokenizer);
        p.livekit_turn_languages =
            env_override("WIFE_LIVEKIT_TURN_LANGUAGES", p.livekit_turn_languages);
        p.sensevoice_onnx = env_override("WIFE_SENSEVOICE_ONNX", p.sensevoice_onnx);
        p.sensevoice_tokens = env_override("WIFE_SENSEVOICE_TOKENS", p.sensevoice_tokens);
        p.sensevoice_mvn = env_override("WIFE_SENSEVOICE_MVN", p.sensevoice_mvn);
        p.qwen3_asr_dir = env_override("WIFE_QWEN3_ASR_DIR", p.qwen3_asr_dir);
        p.campplus_onnx = env_override("WIFE_CAMPPLUS_ONNX", p.campplus_onnx);
        p.ced_audio_onnx = env_override("WIFE_CED_AUDIO_ONNX", p.ced_audio_onnx);
        p.emotion2vec_onnx = env_override("WIFE_EMOTION2VEC_ONNX", p.emotion2vec_onnx);
        p.speaker_dir = env_override("WIFE_SPEAKER_DIR", p.speaker_dir);
        p.phone_speaker_dir = env_override("WIFE_PHONE_SPEAKER_DIR", p.phone_speaker_dir);
        p
    }
}

impl Default for NativeAsrPaths {
    fn default() -> Self {
        let root = ["WIFE_ASR_BASE_DIR", "WIFE_BASE_DIR"].into_iter().find_map(|key| {
            std::env::var(key).ok().filter(|s| !s.trim().is_empty()).map(|s| PathBuf::from(s.trim()))
        });
        let home = wife_core::home::AppHome::resolve(root.as_deref()).expect("portable application home");
        Self::from_home(&home)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AssetIdentity(Vec<(PathBuf, Option<(u64, std::time::SystemTime)>)>);

impl AssetIdentity {
    fn read(paths: &[&Path]) -> Self {
        Self(paths.iter().map(|path| {
            let metadata = path.metadata().ok().and_then(|m| Some((m.len(), m.modified().ok()?)));
            (path.to_path_buf(), metadata)
        }).collect())
    }
}

// NativeOnnxSession checks out private run storage. Only initialization and
// asset replacement require exclusion. Audio, recurrent state and templates
// belong to the caller, so a final and a partial can share all graph weights.
struct SpeechGraph<T> {
    loaded: parking_lot::Mutex<Option<(AssetIdentity, Arc<T>)>>,
}

impl<T> Default for SpeechGraph<T> {
    fn default() -> Self {
        Self { loaded: parking_lot::Mutex::default() }
    }
}

impl<T> SpeechGraph<T> {
    fn acquire(&self, paths: &[&Path], load: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let mut current = self.loaded.lock();
        let identity = AssetIdentity::read(paths);
        if let Some((key, graph)) = current.as_ref() {
            if *key == identity { return Ok(Arc::clone(graph)); }
        }
        *current = None;
        let graph = Arc::new(load()?);
        anyhow::ensure!(AssetIdentity::read(paths) == identity, "ASR assets changed during load");
        *current = Some((identity, Arc::clone(&graph)));
        Ok(graph)
    }
}

#[derive(Default)]
pub struct SpeechModels {
    overlays: parking_lot::RwLock<Vec<PathBuf>>,
    shared_rt: std::sync::OnceLock<Arc<OrtRuntime>>,
    vad: SpeechGraph<OrtSession>,
    turnsense: SpeechGraph<TurnSenseOrt>,
    livekit_turn: SpeechGraph<crate::engines::livekit_turn::LiveKitTurnOrt>,
    sensevoice: SpeechGraph<SenseVoiceOrt>,
    qwen3_asr: SpeechGraph<crate::engines::qwen3_asr::Qwen3AsrOnnx>,
    speaker: SpeechGraph<CamPlusPlusOrt>,
    ced: SpeechGraph<crate::engines::ced_audio::CedAudioTagger>,
    emotion2vec: SpeechGraph<crate::engines::emotion2vec::Emotion2VecOrt>,
}

impl SpeechModels {
    fn shared_runtime(&self) -> Result<&Arc<OrtRuntime>> {
        if let Some(rt) = self.shared_rt.get() {
            return Ok(rt);
        }
        let rt = OrtRuntime::load_global()?;
        let _ = self.shared_rt.set(rt);
        Ok(self.shared_rt.get().expect("shared OrtRuntime initialized"))
    }

    pub fn set_overlays(&self, paths: Vec<PathBuf>) {
        *self.overlays.write() = paths;
    }

    pub fn paths(&self, root: &Path) -> NativeAsrPaths {
        let home = wife_core::home::AppHome::from_root(root)
            .with_extra_model_dirs(self.overlays.read().clone());
        NativeAsrPaths::from_home(&home)
    }

    pub fn vad_session(&self, paths: &NativeAsrPaths) -> Result<Arc<OrtSession>> {
        self.vad.acquire(&[&paths.firered_vad_onnx], || {
            anyhow::ensure!(paths.firered_vad_onnx.is_file(), "FireRedVAD unavailable");
            // 1-thread VAD executes inline on caller thread (0 extra background OS threads).
            OrtRuntime::load_with_threads(1)?.create_session(&paths.firered_vad_onnx, 1)
        })
    }

    pub fn vad_instance(&self, paths: &NativeAsrPaths) -> Result<FireRedVadOrt> {
        Ok(FireRedVadOrt {
            sess: self.vad_session(paths)?,
            fbank: KaldiFbankExtractor::default(),
            ring: FireRedVadRing::new(FIRERED_VAD_CONTEXT_SAMPLES),
        })
    }

    pub fn turnsense(&self, paths: &NativeAsrPaths) -> Result<Arc<TurnSenseOrt>> {
        self.turnsense.acquire(&[&paths.turnsense_onnx, &paths.turnsense_mvn], || {
            anyhow::ensure!(paths.turnsense_onnx.is_file() && paths.turnsense_mvn.is_file(), "TurnSense unavailable");
            TurnSenseOrt::load(self.shared_runtime()?, &paths.turnsense_onnx, &paths.turnsense_mvn)
        })
    }

    pub fn livekit_turn(
        &self,
        paths: &NativeAsrPaths,
    ) -> Result<Arc<crate::engines::livekit_turn::LiveKitTurnOrt>> {
        self.livekit_turn.acquire(
            &[
                &paths.livekit_turn_onnx,
                &paths.livekit_turn_tokenizer,
                &paths.livekit_turn_languages,
            ],
            || {
                anyhow::ensure!(
                    paths.livekit_turn_onnx.is_file()
                        && paths.livekit_turn_tokenizer.is_file()
                        && paths.livekit_turn_languages.is_file(),
                    "LiveKit Turn unavailable"
                );
                let lk_paths = crate::engines::livekit_turn::LiveKitTurnPaths {
                    model_onnx: paths.livekit_turn_onnx.clone(),
                    tokenizer_json: paths.livekit_turn_tokenizer.clone(),
                    languages_json: paths.livekit_turn_languages.clone(),
                };
                let threads = wife_infer::cpu_simd::ECoreThreadPool::global().worker_count().max(2);
                crate::engines::livekit_turn::LiveKitTurnOrt::load(
                    self.shared_runtime()?,
                    &lk_paths,
                    threads,
                )
            },
        )
    }

    pub fn sensevoice(&self, paths: &NativeAsrPaths) -> Result<Arc<SenseVoiceOrt>> {
        self.sensevoice.acquire(&[&paths.sensevoice_onnx, &paths.sensevoice_tokens, &paths.sensevoice_mvn], || {
            anyhow::ensure!(paths.sensevoice_onnx.is_file() && paths.sensevoice_tokens.is_file(), "SenseVoice unavailable");
            let threads = wife_infer::cpu_simd::ECoreThreadPool::global().worker_count().max(2);
            SenseVoiceOrt::load(self.shared_runtime()?, &paths.sensevoice_onnx,
                &paths.sensevoice_tokens, Some(&paths.sensevoice_mvn), threads)
        })
    }

    pub fn qwen3_asr(
        &self,
        paths: &NativeAsrPaths,
    ) -> Result<Arc<crate::engines::qwen3_asr::Qwen3AsrOnnx>> {
        let q_paths = crate::engines::qwen3_asr::Qwen3AsrPaths::from_dir(&paths.qwen3_asr_dir);
        self.qwen3_asr.acquire(
            &[
                &q_paths.config_json,
                &q_paths.tokenizer_json,
                &q_paths.encoder_onnx,
                &q_paths.decoder_onnx,
                &q_paths.embed_tokens_bin,
            ],
            || {
                anyhow::ensure!(q_paths.is_complete(), "Qwen3-ASR-0.6B ONNX assets unavailable");
                let threads = wife_infer::cpu_simd::ECoreThreadPool::global().worker_count().max(2);
                crate::engines::qwen3_asr::Qwen3AsrOnnx::load(
                    self.shared_runtime()?,
                    &q_paths,
                    threads,
                )
            },
        )
    }

    pub fn speaker(&self, paths: &NativeAsrPaths) -> Result<Arc<CamPlusPlusOrt>> {
        self.speaker.acquire(&[&paths.campplus_onnx], || {
            anyhow::ensure!(paths.campplus_onnx.is_file(), "WeSpeaker CAM++ unavailable");
            CamPlusPlusOrt::load(self.shared_runtime()?, &paths.campplus_onnx)
        })
    }

    pub fn ced(&self, paths: &NativeAsrPaths) -> Result<Arc<crate::engines::ced_audio::CedAudioTagger>> {
        self.ced.acquire(&[&paths.ced_audio_onnx], || {
            anyhow::ensure!(paths.ced_audio_onnx.is_file(), "CED audio tagger unavailable");
            let threads = wife_infer::cpu_simd::ECoreThreadPool::global().worker_count().max(2);
            crate::engines::ced_audio::CedAudioTagger::load(self.shared_runtime()?, &paths.ced_audio_onnx, threads)
        })
    }

    pub fn emotion2vec(
        &self,
        paths: &NativeAsrPaths,
    ) -> Result<Arc<crate::engines::emotion2vec::Emotion2VecOrt>> {
        self.emotion2vec.acquire(&[&paths.emotion2vec_onnx], || {
            anyhow::ensure!(paths.emotion2vec_onnx.is_file(), "emotion2vec+ Large unavailable");
            let threads = wife_infer::cpu_simd::ECoreThreadPool::global().worker_count().max(2);
            crate::engines::emotion2vec::Emotion2VecOrt::load(
                self.shared_runtime()?,
                &paths.emotion2vec_onnx,
                threads,
            )
        })
    }
}

/// VAD state and turn history are local to each capture source.
pub struct NativeAsrPipeline {
    pub vad: parking_lot::Mutex<FireRedVadOrt>,
    pub turnsense: Arc<TurnSenseOrt>,
    pub models: Arc<SpeechModels>,
    pub paths: NativeAsrPaths,
}

impl NativeAsrPipeline {
    pub fn load_default() -> Result<Self> {
        Self::load_from_paths(&NativeAsrPaths::default())
    }

    pub fn load_from_base_dir(base_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_from_paths(&NativeAsrPaths::from_env_or_base(base_dir))
    }

    pub fn load_from_paths(paths: &NativeAsrPaths) -> Result<Self> {
        Self::load_with_models(paths, Arc::default())
    }

    pub(crate) fn load_with_models(paths: &NativeAsrPaths, models: Arc<SpeechModels>) -> Result<Self> {
        let vad = models.vad_instance(paths)?;
        let turnsense = models.turnsense(paths)?;
        Ok(Self { vad: parking_lot::Mutex::new(vad), turnsense, models, paths: paths.clone() })
    }
}

impl VadEngine for FireRedVadOrt {
    fn speech_probability(&mut self, frame_512: &[f32]) -> Result<f32> {
        self.process_chunk_512(frame_512)
    }

    fn reset_state(&mut self) {
        self.reset();
    }

    fn spawn_isolated(&self) -> Option<Box<dyn VadEngine>> {
        Some(Box::new(self.fork_state()))
    }
}

impl TurnEndpointEngine for TurnSenseOrt {
    fn completion_probability(&self, samples_16k: &[f32]) -> Result<f32> {
        Ok(self.predict(samples_16k)?.probs.first().copied().unwrap_or(0.0))
    }
}

impl AsrEngine for SenseVoiceOrt {
    fn transcribe_pcm16k(&self, samples: &[f32]) -> Result<String> {
        Ok(self.transcribe(samples, "auto", true)?.text)
    }
}

impl SpeakerEmbedder for CamPlusPlusOrt {
    fn embed_speaker(&self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        let (emb, _) = self.extract_embedding(samples_16k, 0.2)?;
        Ok(emb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::ort_native::OrtRuntime;
    use wife_mind::intuition::{unit, IntuitionEmbedder};

    struct FakeVoiceprintExtractor;

    impl VoiceprintExtractor for FakeVoiceprintExtractor {
        fn extract_embedding(&self, pcm_f32: &[f32], min_voiced_secs: f32) -> Result<(Vec<f32>, f32)> {
            let (trimmed, voiced) = trim_voice(pcm_f32, ASR_SAMPLE_RATE)?;
            if voiced < min_voiced_secs {
                bail!("too short");
            }
            // Deterministic frequency-sensitive fake 192-d embedding
            let feat = extract_acoustic_features(&trimmed);
            let mut emb = vec![0.0f32; SPEAKER_EMBED_DIM];
            let hi = (feat.zcr * 2.0).clamp(0.0, 1.0);
            emb[0] = hi;
            emb[1] = 1.0 - hi;
            l2_normalize(&mut emb);
            Ok((emb, voiced))
        }
    }

    struct FakeAmbientEmbedder;

    impl IntuitionEmbedder for FakeAmbientEmbedder {
        fn name(&self) -> &str {
            "fake-ambient"
        }

        fn embed_similarity(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let anchors: serde_json::Value =
                serde_json::from_str(wife_core::embedded_assets::INTUITION_ANCHORS_JSON)?;
            let proto_has = |name: &str, t: &str| {
                anchors["prototypes"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|p| p["name"] == name))
                    .and_then(|p| p["phrases"].as_array())
                    .is_some_and(|ps| ps.iter().any(|p| p.as_str() == Some(t)))
            };
            let rain_phrase = AmbientKind::Rain.intuition_phrase();
            let cough_phrase = AmbientKind::Cough.intuition_phrase();
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; 14];
                    if t == &rain_phrase || proto_has("calm_nature", t) {
                        v[4] = 1.0; // calm_nature -> relaxed
                    } else if proto_has("cozy_bed", t) {
                        v[3] = 1.0;
                    } else if t == &cough_phrase || proto_has("worry_sick", t) {
                        v[8] = 1.0; // worry_sick -> worried
                    } else if proto_has("warm_love", t) {
                        v[5] = 1.0; // warm_love -> happy
                    } else {
                        v[12] = 1.0; // neutral
                    }
                    unit(&v)
                })
                .collect())
        }
    }

    #[test]
    fn voicehost_empty_and_invalid_templates_cannot_verify() {
        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        assert!(!verifier.verify(&[1.0], 0.55).0);
        assert_eq!(verifier.verify_with_recent(&[1.0], 1.0, 0.55, 5.0), (false, 0.0, "not_enrolled"));
        let mut verifier = SpeakerVerifier::from_vectors(vec![("A".into(), vec![1.0, 0.0])]);
        assert!(!verifier.verify(&[1.0], 0.55).0);
        assert!(verifier.verify_with_recent(&[1.0, 0.0], 1.0, 0.55, 5.0).0);
        assert!(!verifier.verify_with_recent(&[1.0, 0.0], 0.15, 0.55, 4.0).0);
        assert!(verifier.verify_with_recent(&[1.0, 0.0], 0.15, 0.55, 6.0).0);
        verifier.forget_recent();
        assert!(!verifier.verify_with_recent(&[1.0, 0.0], 0.15, 0.55, 7.0).0);
        let workspace = wife_core::TestWorkspace::new("bad_voiceprint");
        let template = workspace.path().join("A.npy");
        std::fs::write(&template, b"\x93NUMPY\x02\x00\x00\x00").unwrap();
        assert!(SpeakerVerifier::load_dir(workspace.path()).is_err());
        write_npy_f32(&template, &[f32::NAN]).unwrap();
        assert!(SpeakerVerifier::load_dir(workspace.path()).is_err());
    }

    #[test]
    fn voicehost_firered_vad_ring_slides_and_resets_cleanly() {
        let mut ring = FireRedVadRing::new(1024);
        let c1: Vec<f32> = (0..512).map(|i| i as f32).collect();
        let c2: Vec<f32> = (512..1024).map(|i| i as f32).collect();
        let c3: Vec<f32> = (1024..1536).map(|i| i as f32).collect();
        assert_eq!(ring.push_chunk(&c1), 512);
        assert_eq!(ring.as_slice().len(), 512);
        ring.push_chunk(&c2);
        assert_eq!(ring.as_slice().len(), 1024);
        ring.push_chunk(&c3);
        assert_eq!(ring.as_slice().len(), 1024);
        assert_eq!(ring.as_slice()[0], 512.0);
        assert_eq!(*ring.as_slice().last().unwrap(), 1535.0);
        ring.reset();
        assert!(ring.as_slice().is_empty());
    }

    #[test]
    fn voicehost_spans_share_only_stable_raw_frames() {
        let fbank = KaldiFbankExtractor::default();
        let pcm: Vec<_> = (0..7103).map(|i| ((i * 37 % 97) as f32 - 48.0) / 48.0).collect();
        let mut audio = PcmSpan::from(pcm[..1024].to_vec());
        let partial = audio.clone();
        let first = partial.raw_features(&fbank, &partial.samples(), &|| false);
        audio.append(&pcm[1024..]);
        assert!(Arc::ptr_eq(&audio.blocks[0], &partial.blocks[0]));
        assert_eq!(partial.samples().as_ref(), &pcm[..1024]);
        assert_eq!(audio.tail(6500), pcm[603..]);
        let cancelled = audio.raw_features(&fbank, &audio.samples(), &|| true);
        assert_eq!(cancelled, first);
        let extended = audio.raw_features(&fbank, &audio.samples(), &|| false);
        assert_eq!(first.as_slice(), &extended[..first.len()]);
        assert_eq!(*extended, fbank.compute_fbank(&pcm).1);
        for offset in [159, 160, 512, 2560] {
            let current = &pcm[offset..];
            let raw = fbank.compute_fbank(current).1;
            let (frames, combined) = fbank.with_context(&pcm[..offset], current, &raw);
            assert_eq!(frames * 80, extended.len());
            assert_eq!(combined, *extended);
        }
    }

    #[test]
    fn voicehost_model_overlay_never_redirects_writable_templates() {
        let work = wife_core::TestWorkspace::new("asr_overlay");
        let local = work.path().join("home");
        let shelf = work.path().join("shelf");
        let path = shelf.join("asr/turnsense-v1.1/model_int8.onnx");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, [1]).unwrap();
        let models = SpeechModels::default();
        models.set_overlays(vec![shelf]);
        let assets = models.paths(&local);
        assert_eq!(assets.turnsense_onnx, path);
        assert!(assets.speaker_dir.starts_with(&local));
        assert!(assets.phone_speaker_dir.starts_with(&local));
        let owned = NativeAsrPaths::from_base_dir(&local).turnsense_onnx;
        std::fs::create_dir_all(owned.parent().unwrap()).unwrap();
        std::fs::write(&owned, [2]).unwrap();
        assert_eq!(models.paths(&local).turnsense_onnx, owned);
    }

    #[test]
    fn voicehost_graphs_coalesce_and_retry_asset_changes() {
        let workspace = wife_core::TestWorkspace::new("graph_pool");
        let path = workspace.path().join("identity");
        let pool = SpeechGraph::<u32>::default();
        assert!(pool.acquire(&[&path], || bail!("absent")).is_err());
        std::fs::write(&path, [1]).unwrap();
        let first = pool.acquire(&[&path], || Ok(1)).unwrap();
        std::thread::scope(|scope| {
            let second = scope.spawn(|| pool.acquire(&[&path], || panic!("duplicate model load")).unwrap());
            assert!(Arc::ptr_eq(&first, &second.join().unwrap()));
        });
        std::fs::write(&path, [2, 3]).unwrap();
        assert_eq!(*pool.acquire(&[&path], || Ok(3)).unwrap(), 3);
        assert_eq!(*first, 1);
        drop(first);
        assert_eq!(*pool.acquire(&[&path], || panic!("stale return")).unwrap(), 3);
        std::fs::write(&path, [1, 2, 3]).unwrap();
        assert!(pool.acquire(&[&path], || {
            std::fs::write(&path, [1, 2, 3, 4])?;
            Ok(4)
        }).is_err());
        assert_eq!(*pool.acquire(&[&path], || Ok(5)).unwrap(), 5);
    }

    #[test]
    #[ignore = "requires installed speech models and a synthetic PCM fixture"]
    fn real_shared_speech_graphs_keep_captures_independent() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("WIFE_TEST_MODEL_ROOT").context("asset root")?);
        let models = Arc::new(SpeechModels::default());
        let workspace = wife_core::TestWorkspace::new("speech_shared");
        models.set_overlays(vec![root]);
        let paths = models.paths(&workspace.path());
        let left = NativeAsrPipeline::load_with_models(&paths, models.clone())?;
        let right = NativeAsrPipeline::load_with_models(&paths, models.clone())?;
        assert!(Arc::ptr_eq(&left.turnsense, &right.turnsense));
        assert!(Arc::ptr_eq(&left.vad.lock().sess, &right.vad.lock().sess));
        let sv = models.sensevoice(&paths)?;
        let er = models.speaker(&paths)?;
        assert!(Arc::ptr_eq(&sv, &right.models.sensevoice(&paths)?));
        assert!(Arc::ptr_eq(&er, &right.models.speaker(&paths)?));

        let bytes = std::fs::read(std::env::var_os("WIFE_SYNTHETIC_TTS_F32").context("synthetic audio")?)?;
        let audio = bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        anyhow::ensure!(audio.len() >= 44100, "synthetic fixture too short");
        let pcm = (0..ASR_SAMPLE_RATE as usize).map(|i| audio[i * 44100 / ASR_SAMPLE_RATE as usize])
            .collect::<Vec<_>>();
        let reversed = pcm.iter().rev().copied().collect::<Vec<_>>();
        // Advance one recurrent state, then compare the untouched stream against
        // the reset reference. All other recognizers use private execution data.
        let expected = left.vad.lock().process_chunk_512(&pcm[..512])?;
        left.vad.lock().process_chunk_512(&pcm[512..1024])?;
        assert_eq!(right.vad.lock().process_chunk_512(&pcm[..512])?, expected);
        let run = |pipeline: &NativeAsrPipeline, samples: &[f32]| -> Result<_> {
            Ok((pipeline.turnsense.predict(samples)?, sv.transcribe(samples, "ja", true)?,
                er.extract_trimmed(samples, 1.0, 0.25, &|| false)?.0))
        };
        let a = run(&left, &pcm)?;
        let b = run(&right, &reversed)?;
        assert!(a.2.iter().all(|x| x.is_finite()) && a.2 != b.2);
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| run(&left, &pcm));
            let second = run(&right, &reversed)?;
            assert_eq!(a, worker.join().unwrap()?);
            assert_eq!(b, second);
            Ok(())
        })
    }

    #[test]
    fn voicehost_ctc_keeps_ties_tags_blank_resets_and_strict_confidence() {
        let tokens = ["", "A", "B", "<|Speech|>"].map(String::from);
        let tied = [0.0, 2.0, 2.0, 0.0];
        let blank = [3.0, 2.0, 1.0, 0.0];
        let tag = [0.0, 1.0, 2.0, 3.0];
        let frames = [tied, tied, blank, tied, tag].concat();
        let (text, candidates) = ctc_greedy_decode_with_candidates(&frames, 4, &tokens, 0.65);
        assert_eq!(text, "AA<|Speech|>");
        assert_eq!(text, ctc_greedy_decode(&frames, 4, &tokens));
        assert_eq!(candidates, ["A/B"]);
        let mut row = vec![-15.0f32; 513];
        row[1] = 0.0;
        row[2] = -0.6;
        let threshold = 1.0 / row.iter().map(|v| v.exp()).sum::<f32>();
        assert!(!low_ctc_confidence(&row, 0.0, threshold));
        assert!(low_ctc_confidence(&row, 0.0, f32::from_bits(threshold.to_bits() + 1)));
        row[512] = f32::NAN;
        assert!(!low_ctc_confidence(&row, 0.0, 0.95));
    }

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

    #[test]
    fn test_native_asr_paths_dynamic_base_dir_resolution() {
        let fake_root = PathBuf::from("base");
        let models = fake_root.join("models/asr");
        let ts_dir = models.join("turnsense-v1.1");
        let sv_dir = models.join("sensevoice-onnx");
        let paths = NativeAsrPaths::from_base_dir(&fake_root);
        assert_eq!(paths.firered_vad_onnx, models.join("firered-vad/model.onnx"));
        assert_eq!(paths.sensevoice_mvn, sv_dir.join("am.mvn"));
        assert_eq!(paths.turnsense_onnx, ts_dir.join("model_int8.onnx"));
        assert_eq!(paths.turnsense_mvn, ts_dir.join("am.mvn"));
        assert_eq!(paths.livekit_turn_onnx, models.join("livekit-turn/model_q8.onnx"));
        assert_eq!(paths.sensevoice_onnx, sv_dir.join("model.int8.onnx"));
        assert_eq!(paths.sensevoice_tokens, sv_dir.join("tokens.txt"));
        assert_eq!(paths.qwen3_asr_dir, models.join("qwen3-asr-0.6b-onnx"));
        assert_eq!(paths.speaker_dir, fake_root.join("speakers/master/campplus"));
        assert_eq!(paths.campplus_onnx, models.join("campplus/campplus.onnx"));
        assert_eq!(
            paths.emotion2vec_onnx,
            models.join("emotion2vec-plus-large/emotion2vec_plus_large.onnx")
        );

        // Verify 1:1 alignment with embedded model_catalog.json portable download layout.
        let catalog = crate::engines::model_downloader::embedded_catalog().unwrap();
        let catalog_file = |slot: &str, idx: usize| -> PathBuf {
            let entry = catalog.entries.iter().find(|e| e.slot.0 == slot).unwrap();
            fake_root
                .join("models")
                .join(&entry.rel_dir)
                .join(&entry.files[idx].rel_path)
        };
        assert_eq!(paths.firered_vad_onnx, catalog_file("asr_vad", 0));
        assert_eq!(paths.sensevoice_onnx, catalog_file("asr_streaming", 0));
        assert_eq!(paths.sensevoice_tokens, catalog_file("asr_streaming", 1));
        assert_eq!(paths.turnsense_onnx, catalog_file("asr_turn", 0));
        assert_eq!(paths.turnsense_mvn, catalog_file("asr_turn", 1));
        assert_eq!(paths.livekit_turn_onnx, catalog_file("asr_turn_semantic", 0));
        assert_eq!(paths.campplus_onnx, catalog_file("asr_speaker", 0));
        assert_eq!(paths.ced_audio_onnx, catalog_file("asr_audio_tagging", 0));
        assert_eq!(paths.emotion2vec_onnx, catalog_file("asr_ser", 0));
    }

    #[test]
    fn turn_tracker_fires_pause_prepare_and_fast_rejects_turn_invalid() {
        let cfg = TurnTrackerConfig {
            pause_prepare_secs: 0.16,
            turn_check_secs: 0.45,
            silence_secs: 1.0,
            ..TurnTrackerConfig::default()
        };
        let mut tracker = StreamingTurnTracker::new(cfg);
        let frame = [0.1f32; 512];
        assert!(matches!(
            tracker.push_frame(&frame, 0.80, true),
            TurnTrackerEvent::SpeechStarted { utterance_id: 1 }
        ));
        // 5 silent frames (160 ms) should fire PausePrepare before turn_check_secs (450 ms).
        let mut saw_prepare = false;
        let mut saw_check = false;
        for _ in 0..16 {
            match tracker.push_frame(&frame, 0.05, false) {
                TurnTrackerEvent::PausePrepare { utterance_id: 1, .. } => {
                    assert!(!saw_check, "PausePrepare must precede PauseCheckNeeded");
                    saw_prepare = true;
                }
                TurnTrackerEvent::PauseCheckNeeded { utterance_id: 1, .. } => {
                    saw_check = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_prepare, "expected PausePrepare at pause_prepare_secs");
        assert!(saw_check, "expected PauseCheckNeeded at turn_check_secs");

        // TurnSense `invalid` prediction immediately ends utterance with EndpointReason::TurnInvalid.
        let invalid = TurnPrediction {
            label: "invalid",
            probs: [0.05, 0.10, 0.85],
        };
        assert!(matches!(
            tracker.apply_turn_prediction(&invalid),
            TurnTrackerEvent::SpeechEnded {
                utterance_id: 1,
                reason: EndpointReason::TurnInvalid,
                ..
            }
        ));
        assert!(!tracker.is_speaking());
    }

    #[test]
    fn speaker_verifier_preserves_condition_scores_and_cosine_drift() {
        let ws = wife_core::TestWorkspace::new("vp_cond_drift");
        let mut ver = SpeakerVerifier::from_vectors(Vec::new());
        ver.enroll_multi_condition_slot(ws.path(), 0, VoiceprintCondition::NormalDaily, &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        ver.enroll_multi_condition_slot(ws.path(), 2, VoiceprintCondition::LateNightWhisper, &[0.0, 1.0, 0.0, 0.0])
            .unwrap();
        let d1 = ver.verify_with_recent_detailed(&[0.99, 0.14, 0.0, 0.0], 1.2, 0.55, 100.0);
        assert!(d1.accepted);
        assert_eq!(d1.best_condition, Some(VoiceprintCondition::NormalDaily));
        assert!(d1.condition_scores.iter().any(|(c, s)| *c == VoiceprintCondition::NormalDaily && *s > 0.95));
        assert!(d1.condition_scores.iter().any(|(c, _)| *c == VoiceprintCondition::LateNightWhisper));
        assert!(d1.cosine_drift.is_some());

        // Second probe closer to whisper condition reports LateNightWhisper and non-zero drift against recent anchor.
        let d2 = ver.verify_with_recent_detailed(&[0.10, 0.99, 0.0, 0.0], 1.2, 0.55, 105.0);
        assert!(d2.accepted);
        assert_eq!(d2.best_condition, Some(VoiceprintCondition::LateNightWhisper));
        assert!(d2.cosine_drift.is_some_and(|drift| drift > 0.5));
    }

    #[test]
    fn test_sensevoice_tag_parsing_and_ctc_decode() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/asr_native_cjk.json")).unwrap();
        assert_eq!(sensevoice_language_id("yue"), 7);
        assert_eq!(sensevoice_language_id("cantonese"), 7);
        let sn = parse_sensevoice_output("<|zh|><|SAD|><|Speech_Noise|><|withitn|>hello");
        assert!(sn.speech_noise);
        assert_eq!(sn.emotion, "sad");
        assert!(sn.audio_events.iter().any(|e| e == "speech_noise"));
        assert_eq!(parse_sensevoice_output(fx["sv_yue_input"].as_str().unwrap()).language, "cantonese");
        let parsed = parse_sensevoice_output(fx["sv_zh_input"].as_str().unwrap());
        assert_eq!(parsed.language, "chinese");
        assert_eq!(parsed.emotion, "happy");
        assert_eq!(parsed.audio_events, vec!["laugh"]);
        assert!(parsed.music);
        assert_eq!(parsed.text, fx["sv_zh_expected"].as_str().unwrap());

        // CTC greedy collapse test: blank=0, duplicates collapsed, SentencePiece 'SPM:' -> space
        let tokens = vec![
            "<unk>".to_string(),
            "<|en|>".to_string(),
            format!("{}hello", wife_infer::tokenizer::SPM_SPACE),
            format!("{}world", wife_infer::tokenizer::SPM_SPACE),
        ];
        // 5 frames: [1, 1, 0, 2, 3]
        let logits = vec![
            0.0, 5.0, 0.0, 0.0, // <|en|>
            0.0, 4.0, 0.0, 0.0, // dup <|en|>
            9.0, 0.0, 0.0, 0.0, // blank
            0.0, 0.0, 6.0, 0.0, // SPM:hello
            0.0, 0.0, 0.0, 7.0, // SPM:world
        ];
        let raw = ctc_greedy_decode(&logits, 4, &tokens);
        let decoded = parse_sensevoice_output(&raw);
        assert_eq!(decoded.language, "english");
        assert_eq!(decoded.text, "hello world");
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_sensevoice_ort_smoke() {
        // In-process CPU SenseVoice ONNX SIMD smoke (zero external DLL)
        let (onnx_path, tokens_path, mvn_path) = if let Ok(models_dir) = std::env::var("WIFE_BODY_MODELS_DIR") {
            let dir = PathBuf::from(models_dir).join(r"asr\sensevoice-onnx");
            (dir.join("model.int8.onnx"), dir.join("tokens.txt"), dir.join("am.mvn"))
        } else {
            let paths = NativeAsrPaths::default();
            (paths.sensevoice_onnx, paths.sensevoice_tokens, paths.sensevoice_mvn)
        };
        if !onnx_path.is_file() || !tokens_path.is_file() {
            return;
        }
        let rt = OrtRuntime::load_default().expect("load in-process ONNX SIMD");
        let sv = SenseVoiceOrt::load(
            &rt,
            &onnx_path,
            &tokens_path,
            mvn_path.is_file().then_some(mvn_path.as_path()),
            4,
        )
        .expect("load SenseVoiceOrt");
        let tone: Vec<f32> = (0..8000)
            .map(|i| 0.05 * (2.0 * PI * 300.0 * (i as f32) / 16000.0).sin())
            .collect();
        let res = sv.transcribe(&tone, "auto", true).expect("SenseVoice CPU run");
        assert!(!res.raw.is_empty());
    }

    #[test]
    fn test_turn_tracker_complete_and_incomplete_transitions() {
        let mut tracker = StreamingTurnTracker::new(TurnTrackerConfig::default());
        let chunk = vec![0.1f32; VAD_CHUNK_SAMPLES];
        // Two onset frames trigger SpeechStarted
        assert_eq!(tracker.push_frame(&chunk, 0.40, true), TurnTrackerEvent::None);
        assert!(matches!(
            tracker.push_frame(&chunk, 0.42, true),
            TurnTrackerEvent::SpeechStarted { utterance_id: 1 }
        ));
        assert!(tracker.is_speaking());

        // Feed silence frames until PauseCheckNeeded (~0.45s = 15 frames of 32ms)
        let mut pause_seen = false;
        for _ in 0..16 {
            if matches!(
                tracker.push_frame(&chunk, 0.05, false),
                TurnTrackerEvent::PauseCheckNeeded { .. }
            ) {
                pause_seen = true;
                break;
            }
        }
        assert!(pause_seen);

        // Confident incomplete extends hold, then confident complete ends immediately
        let pred_inc = decode_turn_probs([0.05, 0.92, 0.03]);
        assert_eq!(pred_inc.label, "incomplete");
        assert_eq!(tracker.apply_turn_prediction(&pred_inc), TurnTrackerEvent::None);
        assert!(tracker.is_speaking());

        let pred_done = decode_turn_probs([0.88, 0.08, 0.04]);
        assert_eq!(pred_done.label, "complete");
        assert!(matches!(
            tracker.apply_turn_prediction(&pred_done),
            TurnTrackerEvent::SpeechEnded {
                reason: EndpointReason::TurnComplete,
                ..
            }
        ));
        assert!(!tracker.is_speaking());
    }

    /// Measure the final streaming VAD chunk and the full feature, turn,
    /// speaker and CTC passes. LiveKit is timed separately because the
    /// live tracker requests it only for ambiguous acoustic endpoints.
    #[test]
    #[ignore = "requires WIFE_BODY_MODELS_DIR and WIFE_SPEECH_TEST_WAV"]
    fn real_speech_finalization_latency_and_parity() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("WIFE_BODY_MODELS_DIR").context("model root")?);
        let wave = PathBuf::from(std::env::var_os("WIFE_SPEECH_TEST_WAV").context("speech WAV")?);
        let pcm = load_wav_mono_16k_f32(&wave)?;
        anyhow::ensure!(pcm.len() >= FIRERED_VAD_CONTEXT_SAMPLES, "speech fixture too short");
        let models = SpeechModels::default();
        let workspace = wife_core::TestWorkspace::new("speech_finalization");
        models.set_overlays(vec![root]);
        let paths = models.paths(&workspace.path());
        let mut vad = models.vad_instance(&paths)?;
        let turn = models.turnsense(&paths)?;
        let speaker = models.speaker(&paths)?;
        let sv = models.sensevoice(&paths)?;
        let semantic = models.livekit_turn(&paths)?;
        let mut expected = None;
        let mut serial = Vec::new();
        let mut parallel = Vec::new();
        for trial in 0..6 {
            let span = PcmSpan::from(pcm.clone());
            let tail = &pcm[pcm.len() - FIRERED_VAD_CONTEXT_SAMPLES..];
            let (prefix, last) = tail.split_at(tail.len() - VAD_CHUNK_SAMPLES);
            vad.reset();
            for chunk in prefix.chunks_exact(VAD_CHUNK_SAMPLES) {
                vad.process_chunk_512(chunk)?;
            }
            let clock = std::time::Instant::now();
            let ms = || clock.elapsed().as_secs_f64() * 1e3;
            let prob = vad.process_chunk_512(last)?;
            let vad_end = ms();
            let prediction = turn.predict_spans(&PcmSpan::default(), &span)?;
            let turn_end = ms();
            let (embedding, voiced) = speaker.extract_embedding(&pcm, 0.2)?;
            let speaker_end = ms();
            let transcript = sv.transcribe_span(&pcm, "ja", true, Some(&span), &|| false)?;
            let asr_end = ms();
            let decision = semantic.predict(&transcript.text, "ja")?;
            let semantic_end = ms();
            assert!(!transcript.text.is_empty());
            assert!(prob.is_finite() && decision.probability.is_finite());
            assert!(valid_embedding(&embedding));
            let output = (prob.to_bits(), prediction.probs.map(f32::to_bits), voiced.to_bits(),
                embedding.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                transcript, decision.probability.to_bits());
            assert_eq!(&output, expected.get_or_insert_with(|| output.clone()));
            let fresh = PcmSpan::from(pcm.clone());
            vad.reset();
            for chunk in prefix.chunks_exact(VAD_CHUNK_SAMPLES) {
                vad.process_chunk_512(chunk)?;
            }
            let start = std::time::Instant::now();
            let final_vad = vad.process_chunk_512(last)?;
            let result = turn.analyze_turn(LocalTurn {
                previous: &PcmSpan::default(), audio: &fresh, speech: &sv, speaker: &speaker,
                language: "ja", min_voiced: 0.2,
                incomplete_confidence: TurnTrackerConfig::default().incomplete_confidence,
            })?;
            let concurrent = start.elapsed().as_secs_f64() * 1e3;
            let text = result.speech?;
            let (embedding, voiced) = result.speaker?;
            let semantic_result = semantic.predict(&text.text, "ja")?;
            let with_semantic = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(output, (final_vad.to_bits(), result.prediction.probs.map(f32::to_bits),
                voiced.to_bits(), embedding.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                text, semantic_result.probability.to_bits()));
            if trial != 0 {
                serial.push(asr_end);
                parallel.push(concurrent);
            }
            println!("[TURN] trial={trial} samples={} vad_ms={vad_end:.2} turn_ms={:.2} speaker_ms={:.2} asr_ms={:.2} serial_ms={asr_end:.2} serial_semantic_ms={semantic_end:.2} concurrent_ms={concurrent:.2} concurrent_semantic_ms={with_semantic:.2}",
                pcm.len(), turn_end - vad_end, speaker_end - turn_end, asr_end - speaker_end);
        }
        serial.sort_by(f64::total_cmp);
        parallel.sort_by(f64::total_cmp);
        println!("[TURN] serial_median_ms={:.2} parallel_median_ms={:.2}",
            serial[serial.len() / 2], parallel[parallel.len() / 2]);
        Ok(())
    }

    #[test]
    #[ignore = "requires staged FireRedVAD ONNX model and real WAV"]
    fn test_real_firered_vad_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let model_path = models_root.join("asr").join("firered-vad").join("model.onnx");
        anyhow::ensure!(model_path.is_file(), "missing {}", model_path.display());

        let wav_path = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV to a 16-bit PCM WAV file"))?,
        );
        let speech_pcm = load_wav_mono_16k_f32(&wav_path)?;
        let silence_pcm = vec![0.0f32; ASR_SAMPLE_RATE];

        let rt = OrtRuntime::load_with_threads(1)?;
        let t_load = std::time::Instant::now();
        let vad = FireRedVadOrt::load(&rt, &model_path)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t_sp = std::time::Instant::now();
        let sp_probs = vad.predict_utterance(&speech_pcm)?;
        let sp_ms = t_sp.elapsed().as_secs_f64() * 1000.0;
        let max_speech = sp_probs.iter().copied().fold(0.0f32, f32::max);

        let t_sil = std::time::Instant::now();
        let sil_probs = vad.predict_utterance(&silence_pcm)?;
        let sil_ms = t_sil.elapsed().as_secs_f64() * 1000.0;
        let max_silence = sil_probs.iter().copied().fold(0.0f32, f32::max);

        println!(
            "[SMOKE FireRedVAD] load={load_ms:.1}ms speech_max={max_speech:.4} ({sp_ms:.2}ms, frames={}) silence_max={max_silence:.4} ({sil_ms:.2}ms)",
            sp_probs.len()
        );
        assert!(max_speech > 0.7, "expected speech prob > 0.7, got {max_speech}");
        assert!(max_silence < 0.2, "expected silence prob < 0.2, got {max_silence}");
        Ok(())
    }

    #[test]
    #[ignore = "requires staged WeSpeaker CAM++ ONNX model and real WAVs"]
    fn test_real_campplus_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let model_path = models_root.join("asr").join("campplus").join("campplus.onnx");
        anyhow::ensure!(model_path.is_file(), "missing {}", model_path.display());

        let wav_a1 = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV to a 16-bit PCM WAV file"))?,
        );
        let wav_a2 = std::env::var_os("WIFE_SPEECH_TEST_WAV_A2")
            .map(PathBuf::from)
            .unwrap_or_else(|| wav_a1.clone());
        let wav_b = std::env::var_os("WIFE_SPEECH_TEST_WAV_B").map(PathBuf::from);
        let pcm_a1 = load_wav_mono_16k_f32(&wav_a1)?;
        let pcm_a2 = load_wav_mono_16k_f32(&wav_a2)?;
        let pcm_b = if let Some(ref p) = wav_b {
            if p.is_file() {
                load_wav_mono_16k_f32(p)?
            } else {
                (0..ASR_SAMPLE_RATE * 2)
                    .map(|i| 0.25 * (2.0 * PI * 180.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
                    .collect()
            }
        } else {
            (0..ASR_SAMPLE_RATE * 2)
                .map(|i| 0.25 * (2.0 * PI * 180.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
                .collect()
        };

        let rt = OrtRuntime::load_with_threads(2)?;
        let t_load = std::time::Instant::now();
        let spk = CamPlusPlusOrt::load(&rt, &model_path)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t0 = std::time::Instant::now();
        let (emb_a1, _) = spk.extract_embedding(&pcm_a1, 0.2)?;
        let ms_a1 = t0.elapsed().as_secs_f64() * 1000.0;
        let (emb_a2, _) = spk.extract_embedding(&pcm_a2, 0.2)?;
        let (emb_b, _) = spk.extract_embedding(&pcm_b, 0.2)?;

        assert_eq!(emb_a1.len(), SPEAKER_EMBED_DIM);
        assert!(emb_a1.iter().all(|v| v.is_finite()));
        let norm_a1: f32 = emb_a1.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_a1 - 1.0).abs() < 1e-3);

        let same_cos: f32 = emb_a1.iter().zip(&emb_a2).map(|(x, y)| x * y).sum();
        let diff_cos: f32 = emb_a1.iter().zip(&emb_b).map(|(x, y)| x * y).sum();
        println!(
            "[SMOKE WeSpeaker CAM++] load={load_ms:.1}ms infer={ms_a1:.1}ms dim={} norm={norm_a1:.4} same_cos={same_cos:.4} diff_cos={diff_cos:.4}",
            emb_a1.len()
        );
        assert!(
            same_cos > diff_cos,
            "expected same-speaker cos ({same_cos}) > diff-speaker cos ({diff_cos})"
        );
        Ok(())
    }

    #[test]
    fn test_voiceprint_npy_roundtrip_enroll_and_cosine_verify() {
        let dir = std::env::temp_dir().join("wife_re_p2b_spk_test");
        let _ = std::fs::remove_dir_all(&dir);

        // Synthesize 1.0 s 250 Hz voice clip (speaker A) and 1.0 s 3600 Hz clip (speaker B)
        let voice_a: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.2 * (2.0 * PI * 250.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
            .collect();
        let voice_b: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.2 * (2.0 * PI * 3600.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
            .collect();

        let ext = FakeVoiceprintExtractor;
        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        let saved = verifier
            .enroll_clips(&ext, &dir, &[voice_a.as_slice()], 0.5)
            .expect("enroll speaker");
        assert_eq!(saved.len(), 1);
        assert!(saved[0].is_file());

        // Reload from disk (.npy roundtrip) and verify cosine match / reject
        let mut reloaded = SpeakerVerifier::load_dir(&dir).expect("reload npy dir");
        assert_eq!(reloaded.prototypes.len(), 1);
        assert_eq!(reloaded.prototypes[0].1.len(), SPEAKER_EMBED_DIM);

        let (probe_a, voiced_a) = ext.extract_embedding(&voice_a, 0.25).unwrap();
        let (probe_b, voiced_b) = ext.extract_embedding(&voice_b, 0.25).unwrap();
        let (ok_a, sim_a, src_a) = reloaded.verify_with_recent(&probe_a, voiced_a, 0.90, 100.0);
        assert!(ok_a && sim_a > 0.99 && src_a == "enrollment");

        let (ok_b, sim_b, _) = reloaded.verify_with_recent(&probe_b, voiced_b, 0.95, 105.0);
        assert!(!ok_b && sim_b < 0.95);

        // Write/read direct .npy verification
        let direct = dir.join("direct.npy");
        let raw_vec = vec![0.25f32, -0.5, 0.75, 1.0];
        write_npy_f32(&direct, &raw_vec).unwrap();
        assert_eq!(read_npy_f32(&direct).unwrap(), raw_vec);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ambient_change_anti_spam_and_intuition_channel() {
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeAmbientEmbedder);
        let intui = Arc::new(SensoryIntuition::new(Some(emb), None));
        let mut frontend = AmbientSoundFrontend::new(Some(intui))
            .with_confirm_frames(1)
            .with_cooldowns(10.0, 20.0);

        // Transition into Rain triggers proactive + routes into SensoryIntuition (relaxed)
        let t1 = frontend.observe(AmbientKind::Rain, "Desktop", 100.0, None);
        assert!(t1.should_proactive);
        assert_eq!(t1.changed_from, None);
        assert_eq!(t1.intuition.as_ref().map(|m| m.feeling.as_str()), Some("relaxed"));

        // Repeated Rain does NOT re-trigger proactive (anti-spam!)
        let t2 = frontend.observe(AmbientKind::Rain, "Desktop", 130.0, None);
        assert!(!t2.should_proactive);
        assert!(t2.intuition.is_none());
        let t3 = frontend.observe(AmbientKind::Rain, "Desktop", 300.0, None);
        assert!(!t3.should_proactive);

        // Significant change to Music after cooldown DOES trigger proactive
        let t4 = frontend.observe(AmbientKind::Music, "Desktop", 320.0, None);
        assert!(t4.should_proactive);
        assert_eq!(t4.changed_from, Some(AmbientKind::Rain));

        // Paralinguistic event (Cough) fires once, then obeys its own cooldown without resetting ambient
        let c1 = frontend.observe(AmbientKind::Cough, "Desktop", 325.0, None);
        assert!(c1.should_proactive);
        let expected_cough = wife_i18n::global()
            .her()
            .fmt_asr_cue_heard(&AmbientKind::Cough.intuition_phrase());
        assert_eq!(c1.description, expected_cough.as_str());
        assert_eq!(c1.intuition.as_ref().map(|m| m.feeling.as_str()), Some("worried"));
        let c2 = frontend.observe(AmbientKind::Cough, "Desktop", 330.0, None);
        assert!(!c2.should_proactive);
        assert_eq!(frontend.current_ambient(), Some(&AmbientKind::Music));
    }

    #[test]
    fn test_ambient_policy_gate() {
        let mut policy = PreferencePolicy::default();
        policy.ambient_audio_enabled = false;
        let mut frontend = AmbientSoundFrontend::new(None);
        let tone_short: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.1 * (2.0 * PI * 440.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
            .collect();
        assert!(frontend
            .process_audio(&AmbientProcessInput {
                classify: AmbientClassifyInput {
                    pcm_f32: &tone_short,
                    sv_events: &["cough".to_string()],
                    sv_music: false,
                    source: AudioSourceChannel::Microphone,
                },
                foreground: "Desktop",
                now_secs: 10.0,
                policy: &policy,
            })
            .is_none());
    }

    #[test]
    fn test_dual_asr_preserves_alternative_and_low_conf_candidates() {

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/asr_native_cjk.json")).unwrap();
        let alt_text = fx["alt_text"].as_str().unwrap();
        let alt_cands: Vec<String> = fx["alt_candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        // Build 0 ms supplementary hint (with and without low-confidence character candidates).
        let her = wife_i18n::global().her();
        assert_eq!(
            format_asr_alt_hint(alt_text, &[]),
            her.fmt_asr_cue_alt(alt_text).as_str()
        );
        assert_eq!(
            format_asr_alt_hint(alt_text, &alt_cands),
            her.fmt_asr_cue_alt_cands(alt_text, &alt_cands.join(", ")).as_str()
        );

        // CTC low-confidence candidate extraction (vocab: [blank, tok1, tok2]).
        let tokens: Vec<String> = fx["ctc_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        // frame 0: logits [0.0, 2.0, 1.8] -> top-1 p1 ~= 0.51 < 0.65 -> emit top-1/top-2 candidate pair.
        let logits = vec![0.0f32, 2.0, 1.8];
        let (decoded, cands) = ctc_greedy_decode_with_candidates(&logits, 3, &tokens, 0.65);
        assert_eq!(decoded, fx["ctc_decoded"].as_str().unwrap());
        let expected_cands: Vec<String> = fx["ctc_cands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(cands, expected_cands);
    }

    #[test]
    fn test_speaker_auto_collect_gates_diversity_and_fifo_eviction() {
        let dir = std::env::temp_dir().join(format!(
            "wife_auto_vp_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        // 3 manual anchor templates along distinct axes
        verifier.enroll_embedding(&dir, "master_anchor_0", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        verifier.enroll_embedding(&dir, "spk_anchor_1", &[0.95, 0.31, 0.0, 0.0]).unwrap();
        verifier.enroll_embedding(&dir, "phone_anchor_2", &[0.95, 0.0, 0.31, 0.0]).unwrap();

        let threshold = 0.45f32;
        // Diverse probe (cosine ~0.70 with master_anchor_0, < 0.88 diversity cap)
        let diverse_probe = [0.70f32, 0.0, 0.0, 0.714];
        // Near-duplicate probe (cosine > 0.99 with master_anchor_0, >= 0.88 diversity cap)
        let dup_probe = [0.995f32, 0.05, 0.0, 0.05];

        // 1. Short voiced_secs (< 1.2s) rejected
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.1, accepted: true, sim: 0.70, source: "enrollment", solo_confirmed: false, threshold }));
        // 2. recent_confirmed strictly rejected (no chain drift)
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 2.0, accepted: true, sim: 0.75, source: "recent_confirmed", solo_confirmed: false, threshold }));
        // 3. enrollment below threshold + 0.08 rejected when not solo
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 2.0, accepted: true, sim: 0.50, source: "enrollment", solo_confirmed: false, threshold }));
        // 4. enrollment >= threshold + 0.08 with diversity accepted
        assert!(verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.5, accepted: true, sim: 0.60, source: "enrollment", solo_confirmed: false, threshold }));
        // 5. diversity gate rejects already-covered timbre (max_sim >= 0.88)
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &dup_probe, voiced_secs: 2.0, accepted: true, sim: 0.95, source: "enrollment", solo_confirmed: true, threshold }));
        // 6. solo_confirmed allows emotional/whisper variation above floor (threshold-0.05).max(0.35)=0.40
        assert!(verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.5, accepted: false, sim: 0.42, source: "enrollment", solo_confirmed: true, threshold }));
        // 7. solo_confirmed still rejects stranger below floor
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.5, accepted: false, sim: 0.30, source: "enrollment", solo_confirmed: true, threshold }));

        // 8. Cold start (< 3 prototypes) allows solo_confirmed directly even with high similarity
        let cold = SpeakerVerifier::from_vectors(vec![("master_0".into(), vec![1.0, 0.0, 0.0, 0.0])]);
        assert!(cold.should_auto_collect(&AutoCollectProbe { probe: &dup_probe, voiced_secs: 1.5, accepted: false, sim: 0.20, source: "enrollment", solo_confirmed: true, threshold }));

        // 9. FIFO eviction caps auto_* at DEFAULT_MAX_AUTO_VOICEPRINTS (24) and preserves all manual anchors
        for i in 0..(DEFAULT_MAX_AUTO_VOICEPRINTS + 4) {
            let angle = (i as f32) * 0.11;
            let emb = [angle.cos(), angle.sin(), 0.25, 0.1 * ((i % 5) as f32)];
            let saved = verifier
                .auto_collect_embedding(&dir, &emb, 1_700_000_000 + (i as u64) * 120, DEFAULT_MAX_AUTO_VOICEPRINTS)
                .unwrap();
            assert!(saved.is_some());
        }

        let auto_names: Vec<&str> = verifier
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(AUTO_VOICEPRINT_PREFIX))
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(auto_names.len(), DEFAULT_MAX_AUTO_VOICEPRINTS);
        // Oldest 4 timestamps (0..4) must be evicted; newest (4..28) retained
        assert!(!auto_names.iter().any(|n| n.starts_with("auto_1700000000_")));
        assert!(!auto_names.iter().any(|n| n.starts_with("auto_1700000360_")));
        assert!(auto_names.iter().any(|n| n.starts_with("auto_1700000480_")));
        assert!(auto_names.iter().any(|n| n.starts_with("auto_1700003240_")));

        // Manual anchors strictly preserved in memory and on disk
        for anchor in ["master_anchor_0", "spk_anchor_1", "phone_anchor_2"] {
            assert!(verifier.prototypes.iter().any(|(n, _)| n == anchor));
            assert!(dir.join(format!("{anchor}.npy")).is_file());
        }
        // Disk count matches memory count (3 manual + 24 auto = 27)
        let disk_npy_count = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("npy"))
            .count();
        assert_eq!(disk_npy_count, 3 + DEFAULT_MAX_AUTO_VOICEPRINTS);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_condition_10_slot_voiceprint_enrollment_and_clustering() {
        let dir = std::env::temp_dir().join(format!(
            "wife_vp_multi_cond_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        assert_eq!(VOICEPRINT_ENROLLMENT_PROMPTS, 10);

        // Enroll all 10 diverse slots across the 5 distinct acoustic/prosodic conditions.
        let condition_bases: [(VoiceprintCondition, [f32; 4]); 5] = [
            (VoiceprintCondition::NormalDaily, [1.0, 0.1, 0.0, 0.0]),
            (VoiceprintCondition::LateNightWhisper, [0.8, 0.6, 0.0, 0.0]),
            (VoiceprintCondition::ShortQuick, [0.9, 0.0, 0.4, 0.0]),
            (VoiceprintCondition::LivelyLoud, [0.85, 0.0, 0.0, 0.52]),
            (VoiceprintCondition::WarmCloseTired, [0.92, 0.25, 0.25, 0.1]),
        ];
        for slot in 0..VOICEPRINT_ENROLLMENT_PROMPTS {
            let cond = VoiceprintCondition::from_slot_index(slot);
            let base = condition_bases
                .iter()
                .find(|(c, _)| *c == cond)
                .unwrap()
                .1;
            let jitter = if slot % 2 == 0 { 0.02 } else { -0.02 };
            let emb = [base[0], base[1] + jitter, base[2] + jitter, base[3]];
            verifier
                .enroll_multi_condition_slot(&dir, slot, cond, &emb)
                .unwrap();
        }

        // Expect 10 individual slot samples + 5 per-condition centroids + 1 global mean centroid = 16
        let cluster_names: Vec<&str> = verifier
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(MULTI_CONDITION_CLUSTER_PREFIX))
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(cluster_names.len(), 6);
        assert!(cluster_names.contains(&"master_cluster_daily"));
        assert!(cluster_names.contains(&"master_cluster_whisper"));
        assert!(cluster_names.contains(&"master_cluster_quick"));
        assert!(cluster_names.contains(&"master_cluster_lively"));
        assert!(cluster_names.contains(&"master_cluster_warm_tired"));
        assert!(cluster_names.contains(&"master_cluster_global"));

        // Re-recording slot 2 replaces previous slot 2 without duplicating files
        verifier
            .enroll_multi_condition_slot(&dir, 2, VoiceprintCondition::LateNightWhisper, &[0.78, 0.62, 0.0, 0.0])
            .unwrap();
        let slot_count = verifier
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(MULTI_CONDITION_SLOT_PREFIX))
            .count();
        assert_eq!(slot_count, 10);

        // Removing/skipping slot 3 cleanly drops only slot 3 and preserves whisper cluster from slot 2
        assert!(verifier.remove_multi_condition_slot(&dir, 3).unwrap());
        assert_eq!(
            verifier
                .prototypes
                .iter()
                .filter(|(n, _)| n.starts_with(MULTI_CONDITION_SLOT_PREFIX))
                .count(),
            9
        );
        assert!(verifier
            .prototypes
            .iter()
            .any(|(n, _)| n == "master_cluster_whisper"));

        // Reloading from disk recovers all 9 slots + 6 clustered centroids cleanly
        let reloaded = SpeakerVerifier::load_dir(&dir).unwrap();
        assert_eq!(reloaded.prototypes.len(), 15);
        assert!(reloaded.verify(&[0.80, 0.60, 0.0, 0.0], 0.90).0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
