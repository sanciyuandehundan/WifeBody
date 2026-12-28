//! Native pure-Rust `CED-Mini` 527-class AudioSet audio tagger (`onnx_simd.rs`, CPU-only, 0 VRAM, <20 ms).
//!
//! Resolves `model.onnx` strictly via `model_downloader::embedded_catalog()` slot `"asr_audio_tagging"`
//! + `AppHome` (plus optional `WIFE_CED_AUDIO_ONNX` override), computes exact 64-mel `AmplitudeToDB`
//! spectrograms (`16 kHz`, `n_fft=512`, `win_len=512`, `hop=160`, HTK scale, periodic Hann, reflect center
//! padding, `top_db=120.0`), and runs inference directly through `OrtSession` (`wife_infer::onnx_simd`).
//!
//! Note: The `ced-mini` ONNX graph terminates with a `Sigmoid` node on its `"logits"` output tensor,
//! so the 527 output values are already calibrated multi-label probabilities in `[0.0, 1.0]`.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use wife_core::home::AppHome;

use crate::engines::model_downloader::embedded_catalog;
use crate::engines::ort_native::{OrtInputTensor, OrtRuntime, OrtSession};
use crate::engines::traits::{AmbientKind, AudioTagger, VocalEventKind, ASR_SAMPLE_RATE};

pub const CED_CATALOG_SLOT: &str = "asr_audio_tagging";
pub const CED_NUM_CLASSES: usize = 527;
pub const CED_NUM_MELS: usize = 64;
pub const CED_N_FFT: usize = 512;
pub const CED_HOP_LEN: usize = 160;
pub const CED_MIN_FRAMES: usize = 16; // 16x16 ViT patch minimum
pub const CED_TOP_DB: f32 = 120.0;

/// High-level companion-relevant audio event categories distilled from the 527 AudioSet classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CedEventKind {
    Speech,
    Whispering,
    Laugh,
    Chuckle,
    Crying,
    Sigh,
    Singing,
    Humming,
    Snoring,
    Gasp,
    Pant,
    Cough,
    ThroatClearing,
    Sneeze,
    Sniff,
    Chewing,
    StomachRumble,
    Hiccup,
    Cat,
    Dog,
    Rain,
    Thunder,
    Wind,
    Keyboard,
    Music,
    Silence,
}

impl CedEventKind {
    /// Maps a CED AudioSet event to a canonical E4B/SenseVoice hint token (pure ASCII) when applicable.
    pub const fn as_e4b_hint(self) -> Option<&'static str> {
        match self {
            Self::Laugh => Some("laugh"),
            Self::Chuckle => Some("chuckle"),
            Self::Crying => Some("sob"),
            Self::Sigh => Some("sigh"),
            Self::Gasp => Some("gasp"),
            Self::Pant => Some("pant"),
            Self::Cough => Some("cough"),
            Self::ThroatClearing => Some("throat_clearing"),
            Self::Sneeze => Some("sneeze"),
            Self::Sniff => Some("sniff"),
            Self::Rain => Some("rain"),
            Self::Thunder => Some("thunderstorm"),
            Self::Wind => Some("wind"),
            _ => None,
        }
    }

    /// Maps directly to `VocalEventKind` for burst aggregation and localized descriptions.
    pub const fn as_vocal_event(self) -> Option<VocalEventKind> {
        match self {
            Self::Laugh => Some(VocalEventKind::Laugh),
            Self::Chuckle => Some(VocalEventKind::Chuckle),
            Self::Crying => Some(VocalEventKind::Sob),
            Self::Sigh => Some(VocalEventKind::Sigh),
            Self::Gasp | Self::Pant => Some(VocalEventKind::Gasp),
            Self::Cough => Some(VocalEventKind::Cough),
            Self::ThroatClearing => Some(VocalEventKind::ThroatClear),
            Self::Sneeze => Some(VocalEventKind::Sneeze),
            Self::Sniff => Some(VocalEventKind::Sniff),
            _ => None,
        }
    }

    /// Maps to `AmbientKind` for `AmbientSoundFrontend` / `SensoryHub` routing.
    pub const fn as_ambient_kind(self) -> Option<AmbientKind> {
        match self {
            Self::Laugh | Self::Chuckle => Some(AmbientKind::Laugh),
            Self::Crying => Some(AmbientKind::Cry),
            Self::Sigh => Some(AmbientKind::Sigh),
            Self::Gasp | Self::Pant | Self::Snoring => Some(AmbientKind::BreathHeavy),
            Self::Cough => Some(AmbientKind::Cough),
            Self::Sneeze => Some(AmbientKind::Sneeze),
            Self::Rain | Self::Thunder => Some(AmbientKind::Rain),
            Self::Wind => Some(AmbientKind::Wind),
            Self::Keyboard => Some(AmbientKind::Typing),
            Self::Music | Self::Singing | Self::Humming => Some(AmbientKind::Music),
            Self::Silence => Some(AmbientKind::Quiet),
            _ => None,
        }
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::Speech => "speech",
            Self::Whispering => "whispering",
            Self::Laugh => "laugh",
            Self::Chuckle => "chuckle",
            Self::Crying => "crying",
            Self::Sigh => "sigh",
            Self::Singing => "singing",
            Self::Humming => "humming",
            Self::Snoring => "snoring",
            Self::Gasp => "gasp",
            Self::Pant => "pant",
            Self::Cough => "cough",
            Self::ThroatClearing => "throat_clearing",
            Self::Sneeze => "sneeze",
            Self::Sniff => "sniff",
            Self::Chewing => "chewing",
            Self::StomachRumble => "stomach_rumble",
            Self::Hiccup => "hiccup",
            Self::Cat => "cat",
            Self::Dog => "dog",
            Self::Rain => "rain",
            Self::Thunder => "thunder",
            Self::Wind => "wind",
            Self::Keyboard => "keyboard",
            Self::Music => "music",
            Self::Silence => "silence",
        }
    }
}

/// Maps a 0-based AudioSet 527 class ID to its companion `CedEventKind` when relevant.
pub fn audioset_class_to_event(class_id: usize) -> Option<CedEventKind> {
    match class_id {
        0..=7 => Some(CedEventKind::Speech),
        15 => Some(CedEventKind::Whispering),
        16 | 17 | 20 => Some(CedEventKind::Laugh),
        18 | 19 | 21 => Some(CedEventKind::Chuckle),
        22..=25 => Some(CedEventKind::Crying),
        26 => Some(CedEventKind::Sigh),
        27..=36 => Some(CedEventKind::Singing),
        37 => Some(CedEventKind::Humming),
        38 | 39 | 44 => Some(CedEventKind::Gasp),
        43 => Some(CedEventKind::Snoring),
        45 => Some(CedEventKind::Pant),
        46 | 50 => Some(CedEventKind::Sniff),
        47 => Some(CedEventKind::Cough),
        48 => Some(CedEventKind::ThroatClearing),
        49 => Some(CedEventKind::Sneeze),
        54 | 55 => Some(CedEventKind::Chewing),
        57 => Some(CedEventKind::StomachRumble),
        59 => Some(CedEventKind::Hiccup),
        74..=80 => Some(CedEventKind::Dog),
        81..=85 => Some(CedEventKind::Cat),
        137..=282 => Some(CedEventKind::Music),
        283..=285 => Some(CedEventKind::Wind),
        286 | 287 => Some(CedEventKind::Thunder),
        289..=291 => Some(CedEventKind::Rain),
        384..=386 => Some(CedEventKind::Keyboard),
        500 => Some(CedEventKind::Silence),
        _ => None,
    }
}

/// Single scored AudioSet tag emitted by `CedAudioTagger`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CedTag {
    pub class_id: usize,
    pub label: String,
    pub prob: f32,
    pub event: Option<CedEventKind>,
}

/// Structured output of a single CED-Mini forward pass.
#[derive(Debug, Clone, Default)]
pub struct CedTaggingResult {
    pub probs: Vec<f32>,
    pub top_tags: Vec<CedTag>,
    pub speech_prob: f32,
    pub music_prob: f32,
    pub silence_prob: f32,
    pub vocal_hints: Vec<&'static str>,
    pub ambient_hints: Vec<&'static str>,
    pub events: Vec<(CedEventKind, f32)>,
}

impl CedTaggingResult {
    /// Returns true when the clip is predominantly silence or background fan/static without speech, music, or events.
    pub fn is_likely_silence(&self) -> bool {
        self.silence_prob >= 0.45
            && self.speech_prob < 0.20
            && self.music_prob < 0.20
            && self.events.iter().all(|(e, p)| *e == CedEventKind::Silence || *p < 0.20)
    }

    /// Returns the strongest detected companion event (excluding Speech/Silence) above `min_prob`.
    pub fn strongest_non_speech_event(&self, min_prob: f32) -> Option<(CedEventKind, f32)> {
        self.events
            .iter()
            .copied()
            .filter(|(ev, p)| !matches!(ev, CedEventKind::Speech | CedEventKind::Silence) && *p >= min_prob)
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Returns the strongest detected vocal event above `min_prob`.
    pub fn strongest_vocal_event(&self, min_prob: f32) -> Option<(VocalEventKind, f32)> {
        self.events
            .iter()
            .filter_map(|&(ev, p)| (p >= min_prob).then(|| ev.as_vocal_event().map(|v| (v, p))).flatten())
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Collects all unique E4B/SenseVoice hint strings above `min_prob`.
    pub fn collect_e4b_hints(&self, min_prob: f32) -> Vec<&'static str> {
        let mut out = Vec::new();
        for &(ev, p) in &self.events {
            if p >= min_prob {
                if let Some(h) = ev.as_e4b_hint() {
                    if !out.contains(&h) {
                        out.push(h);
                    }
                }
            }
        }
        out
    }
}

/// Pure-Rust 64-mel log-mel (`AmplitudeToDB`, HTK scale) extractor matching `mispeech/ced-mini`.
pub struct CedMelExtractor {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_len: usize,
    pub n_mels: usize,
    window: Vec<f32>,
    mel_bins: Vec<(usize, Vec<f32>)>,
    fft_plan: Arc<wife_infer::cpu_simd::FftPlanF32>,
}

impl Default for CedMelExtractor {
    fn default() -> Self {
        Self::new(ASR_SAMPLE_RATE, CED_N_FFT, CED_HOP_LEN, CED_NUM_MELS)
    }
}

impl CedMelExtractor {
    pub fn new(sample_rate: usize, n_fft: usize, hop_len: usize, n_mels: usize) -> Self {
        // Periodic Hann window matching `torch.hann_window(n_fft, periodic=True)`.
        let window: Vec<f32> = (0..n_fft)
            .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / n_fft as f32).cos())
            .collect();

        // HTK mel filterbank spanning [0, sample_rate / 2] with triangular weights in Hz
        // matching `torchaudio.functional.melscale_fbanks(..., mel_scale="htk", norm=None)`.
        let hz_to_mel = |hz: f64| -> f64 { 2595.0 * (1.0 + hz / 700.0).log10() };
        let mel_to_hz = |mel: f64| -> f64 { 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0) };

        let mel_min = hz_to_mel(0.0);
        let mel_max = hz_to_mel(sample_rate as f64 * 0.5);
        let mut f_pts = Vec::with_capacity(n_mels + 2);
        for i in 0..=(n_mels + 1) {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
            f_pts.push(mel_to_hz(mel));
        }

        let n_bins = n_fft / 2 + 1;
        let bin_hz = sample_rate as f64 / n_fft as f64;
        let mut mel_bins = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let left = f_pts[m];
            let center = f_pts[m + 1];
            let right = f_pts[m + 2];
            let denom_l = (center - left).max(1e-12);
            let denom_r = (right - center).max(1e-12);
            let mut start_bin = None;
            let mut weights = Vec::new();
            for k in 0..n_bins {
                let f = k as f64 * bin_hz;
                let w = ((f - left) / denom_l).min((right - f) / denom_r).max(0.0);
                if w > 0.0 {
                    if start_bin.is_none() {
                        start_bin = Some(k);
                    }
                    weights.push(w as f32);
                } else if start_bin.is_some() && f >= right {
                    break;
                } else if start_bin.is_some() {
                    weights.push(0.0);
                }
            }
            mel_bins.push((start_bin.unwrap_or(0), weights));
        }

        Self {
            sample_rate,
            n_fft,
            hop_len,
            n_mels,
            window,
            mel_bins,
            fft_plan: Arc::new(wife_infer::cpu_simd::FftPlanF32::new(n_fft)),
        }
    }

    /// Computes `[n_mels, n_frames]` (mel-major) log-mel dB spectrogram matching `torchaudio` `AmplitudeToDB(top_db=120)`.
    /// Guarantees `n_frames >= CED_MIN_FRAMES` (zero-padding trailing frames if needed for 16x16 ViT patches).
    pub fn compute_mel_spec(&self, pcm_16k: &[f32]) -> Result<(usize, Vec<f32>)> {
        if pcm_16k.is_empty() {
            bail!("CED mel extractor received empty PCM");
        }
        if !pcm_16k.iter().all(|s| s.is_finite()) {
            bail!("CED mel extractor received non-finite PCM sample");
        }

        // Reflect-pad by n_fft / 2 on each side (matching `torch.stft(..., center=True, pad_mode="reflect")`).
        let pad = self.n_fft / 2;
        let padded_len = pcm_16k.len() + 2 * pad;
        let mut padded = vec![0.0f32; padded_len];
        let src_len = pcm_16k.len();
        let reflect_idx = |idx: isize| -> usize {
            if src_len <= 1 {
                return 0;
            }
            let period = (src_len - 1) as isize;
            let mut m = idx.abs();
            let q = m / period;
            let r = m % period;
            if q % 2 == 1 {
                m = period - r;
            } else {
                m = r;
            }
            m as usize
        };
        for i in 0..pad {
            padded[i] = pcm_16k[reflect_idx(pad as isize - i as isize)];
        }
        padded[pad..pad + src_len].copy_from_slice(pcm_16k);
        for i in 0..pad {
            padded[pad + src_len + i] = pcm_16k[reflect_idx((src_len as isize - 2) - i as isize)];
        }

        let raw_frames = 1 + (padded_len - self.n_fft) / self.hop_len;
        let n_frames = raw_frames.max(CED_MIN_FRAMES);
        let n_bins = self.n_fft / 2 + 1;

        let mut re = vec![0.0f32; self.n_fft];
        let mut im = vec![0.0f32; self.n_fft];
        let mut power = vec![0.0f32; n_bins];
        // Mel-major output `[n_mels, n_frames]` for ONNX input `mel_spec [1, 64, num_frames]`.
        let mut mel_db = vec![-100.0f32; self.n_mels * n_frames];
        let mut max_db = f32::NEG_INFINITY;

        for t in 0..raw_frames {
            let off = t * self.hop_len;
            let frame = &padded[off..off + self.n_fft];
            for i in 0..self.n_fft {
                re[i] = frame[i] * self.window[i];
                im[i] = 0.0;
            }
            self.fft_plan.forward_inplace(&mut re, &mut im);
            wife_infer::cpu_simd::power_spectrum_f32_simd(
                &re[..n_bins],
                &im[..n_bins],
                &mut power,
            );
            for (m, (start_k, weights)) in self.mel_bins.iter().enumerate() {
                let avail = n_bins.saturating_sub(*start_k).min(weights.len());
                let e = wife_infer::cpu_simd::dot_f32_simd(
                    &power[*start_k..*start_k + avail],
                    &weights[..avail],
                );
                let db = 10.0 * e.max(1e-10).log10();
                if db > max_db {
                    max_db = db;
                }
                mel_db[m * n_frames + t] = db;
            }
        }

        // Fill any short-clip padding columns with floor value and clamp to [max_db - top_db, max_db].
        let floor_db = if max_db.is_finite() {
            (max_db - CED_TOP_DB).max(-100.0)
        } else {
            -100.0
        };
        for m in 0..self.n_mels {
            let row = &mut mel_db[m * n_frames..(m + 1) * n_frames];
            for t in 0..raw_frames {
                if row[t] < floor_db {
                    row[t] = floor_db;
                }
            }
            for t in raw_frames..n_frames {
                row[t] = floor_db;
            }
        }

        Ok((n_frames, mel_db))
    }
}

/// Resolves the `CED-Mini` ONNX model path strictly via `embedded_catalog()` slot `"asr_audio_tagging"` + `AppHome`.
pub fn resolve_ced_model_path(home: &AppHome) -> Result<PathBuf> {
    if let Ok(val) = std::env::var("WIFE_CED_AUDIO_ONNX") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let catalog = embedded_catalog()?;
    let entry = catalog
        .entries
        .iter()
        .find(|e| e.slot.0 == CED_CATALOG_SLOT)
        .with_context(|| format!("missing catalog slot '{CED_CATALOG_SLOT}'"))?;
    let file = entry
        .files
        .iter()
        .find(|f| f.rel_path.ends_with(".onnx"))
        .or_else(|| entry.files.first())
        .context("missing ONNX file entry in asr_audio_tagging catalog slot")?;
    let rel = Path::new(&entry.rel_dir).join(&file.rel_path);
    if let Some(found) = home.find_model_path(&rel) {
        return Ok(found);
    }
    Ok(home.models_dir().join(rel))
}

/// Loads 527 AudioSet class labels from `vocab.json` or `tokens.txt` next to `model.onnx`.
fn load_ced_labels(model_path: &Path) -> Vec<String> {
    let mut labels: Vec<String> = (0..CED_NUM_CLASSES).map(|i| format!("class_{i}")).collect();
    let Some(dir) = model_path.parent() else {
        return labels;
    };
    let vocab_path = dir.join("vocab.json");
    if let Ok(raw) = std::fs::read_to_string(&vocab_path) {
        if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&raw) {
            for (k, v) in map {
                if let Ok(idx) = k.trim().parse::<usize>() {
                    if idx < labels.len() && !v.trim().is_empty() {
                        labels[idx] = v.trim().to_string();
                    }
                }
            }
            return labels;
        }
    }
    let tokens_path = dir.join("tokens.txt");
    if let Ok(raw) = std::fs::read_to_string(&tokens_path) {
        for (line_idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((idx_str, label)) = trimmed.split_once('\t').or_else(|| trimmed.split_once(' ')) {
                if let Ok(idx) = idx_str.trim().parse::<usize>() {
                    if idx < labels.len() && !label.trim().is_empty() {
                        labels[idx] = label.trim().to_string();
                        continue;
                    }
                }
            }
            if line_idx < labels.len() {
                labels[line_idx] = trimmed.to_string();
            }
        }
    }
    labels
}

/// Native pure-CPU AVX2/FMA `CED-Mini` 527-class AudioSet audio tagger (0 VRAM).
pub struct CedAudioTagger {
    sess: OrtSession,
    mel: CedMelExtractor,
    labels: Vec<String>,
}

impl CedAudioTagger {
    pub fn load(rt: &Arc<OrtRuntime>, model_path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let model_path = model_path.as_ref();
        let sess = rt.create_session(model_path, threads.max(1))?;
        let labels = load_ced_labels(model_path);
        Ok(Self {
            sess,
            mel: CedMelExtractor::default(),
            labels,
        })
    }

    pub fn load_from_home(home: &AppHome, threads: usize) -> Result<Self> {
        let model_path = resolve_ced_model_path(home)?;
        let rt = OrtRuntime::load_with_threads(threads.max(1))?;
        Self::load(&rt, &model_path, threads)
    }

    pub fn label_for(&self, class_id: usize) -> &str {
        self.labels.get(class_id).map(String::as_str).unwrap_or("unknown")
    }

    /// Runs CED-Mini on mono 16 kHz float32 PCM (`[-1.0, 1.0]`) and returns 527-class probabilities and companion events.
    pub fn tag_pcm(
        &self,
        pcm_16k: &[f32],
        top_k: usize,
        min_prob: f32,
    ) -> Result<CedTaggingResult> {
        self.tag_pcm_cancellable(pcm_16k, top_k, min_prob, &|| false)
    }

    pub fn tag_pcm_cancellable(
        &self,
        pcm_16k: &[f32],
        top_k: usize,
        min_prob: f32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<CedTaggingResult> {
        anyhow::ensure!(!cancelled(), "CED tagging cancelled");
        // Cap input to 10 seconds (CED ViT optimal window) from the most recent audio.
        let max_samples = ASR_SAMPLE_RATE * 10;
        let slice = if pcm_16k.len() > max_samples {
            &pcm_16k[pcm_16k.len() - max_samples..]
        } else {
            pcm_16k
        };
        let (n_frames, mel_spec) = self.mel.compute_mel_spec(slice)?;
        anyhow::ensure!(!cancelled(), "CED tagging cancelled");
        let shape = [1i64, CED_NUM_MELS as i64, n_frames as i64];
        let outs = self.sess.run_cancellable(
            &[OrtInputTensor::SharedF32 {
                name: "mel_spec",
                data: Arc::new(mel_spec),
                shape: &shape,
            }],
            &["logits"],
            cancelled,
        )?;
        let raw = outs.into_iter().next().context("CED returned empty output")?;
        anyhow::ensure!(
            raw.len() == CED_NUM_CLASSES,
            "unexpected CED output length {} (expected {CED_NUM_CLASSES})",
            raw.len()
        );
        let probs: Vec<f32> = raw
            .into_iter()
            .map(|p| if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 })
            .collect();
        Ok(self.summarize_probs(probs, top_k, min_prob))
    }

    fn summarize_probs(&self, probs: Vec<f32>, top_k: usize, min_prob: f32) -> CedTaggingResult {
        let mut speech_prob = 0.0f32;
        let mut music_prob = 0.0f32;
        let silence_prob = probs.get(500).copied().unwrap_or(0.0);

        let mut best_by_event: HashMap<CedEventKind, f32> = HashMap::new();
        for (idx, &p) in probs.iter().enumerate() {
            if let Some(ev) = audioset_class_to_event(idx) {
                match ev {
                    CedEventKind::Speech => speech_prob = speech_prob.max(p),
                    CedEventKind::Music => music_prob = music_prob.max(p),
                    _ => {}
                }
                let entry = best_by_event.entry(ev).or_insert(0.0);
                if p > *entry {
                    *entry = p;
                }
            }
        }

        let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_tags: Vec<CedTag> = ranked
            .into_iter()
            .take(top_k.max(1))
            .filter(|&(_, p)| p >= min_prob)
            .map(|(class_id, prob)| CedTag {
                class_id,
                label: self.label_for(class_id).to_string(),
                prob,
                event: audioset_class_to_event(class_id),
            })
            .collect();

        let mut events: Vec<(CedEventKind, f32)> = best_by_event
            .into_iter()
            .filter(|&(_, p)| p >= min_prob)
            .collect();
        events.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut vocal_hints = Vec::new();
        let mut ambient_hints = Vec::new();
        for &(ev, _) in &events {
            if let Some(hint) = ev.as_e4b_hint() {
                if ev.as_vocal_event().is_some() {
                    if !vocal_hints.contains(&hint) {
                        vocal_hints.push(hint);
                    }
                } else if !ambient_hints.contains(&hint) {
                    ambient_hints.push(hint);
                }
            }
        }

        CedTaggingResult {
            probs,
            top_tags,
            speech_prob,
            music_prob,
            silence_prob,
            vocal_hints,
            ambient_hints,
            events,
        }
    }
}

impl AudioTagger for CedAudioTagger {
    fn tag_pcm16k(&self, samples: &[f32]) -> Result<Vec<(String, f32)>> {
        let res = self.tag_pcm(samples, 12, 0.10)?;
        Ok(res
            .top_tags
            .into_iter()
            .map(|t| (t.label, t.prob))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ced_mel_extractor_shapes_and_finite_db_bounds() {
        let ext = CedMelExtractor::default();
        // Short clip (<160 ms) pads cleanly to CED_MIN_FRAMES (16).
        let short = vec![0.01f32; 800];
        let (frames_s, spec_s) = ext.compute_mel_spec(&short).unwrap();
        assert_eq!(frames_s, CED_MIN_FRAMES);
        assert_eq!(spec_s.len(), CED_NUM_MELS * CED_MIN_FRAMES);
        assert!(spec_s.iter().all(|v| v.is_finite()));

        // 1.0 s 440 Hz tone produces 101 frames (center reflect padding: 1 + 16000 / 160 = 101).
        let tone: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let (frames, spec) = ext.compute_mel_spec(&tone).unwrap();
        assert_eq!(frames, 101);
        assert_eq!(spec.len(), CED_NUM_MELS * frames);
        let max_db = spec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_db = spec.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_db.is_finite() && min_db.is_finite());
        assert!(max_db - min_db <= CED_TOP_DB + 1e-3);
        // Reject non-finite PCM cleanly.
        assert!(ext.compute_mel_spec(&[f32::NAN; 512]).is_err());
    }

    #[test]
    fn ced_audioset_mapping_covers_companion_classes() {
        assert_eq!(audioset_class_to_event(15), Some(CedEventKind::Whispering));
        assert_eq!(audioset_class_to_event(16), Some(CedEventKind::Laugh));
        assert_eq!(audioset_class_to_event(21), Some(CedEventKind::Chuckle));
        assert_eq!(audioset_class_to_event(22), Some(CedEventKind::Crying));
        assert_eq!(audioset_class_to_event(26), Some(CedEventKind::Sigh));
        assert_eq!(audioset_class_to_event(37), Some(CedEventKind::Humming));
        assert_eq!(audioset_class_to_event(43), Some(CedEventKind::Snoring));
        assert_eq!(audioset_class_to_event(44), Some(CedEventKind::Gasp));
        assert_eq!(audioset_class_to_event(45), Some(CedEventKind::Pant));
        assert_eq!(audioset_class_to_event(47), Some(CedEventKind::Cough));
        assert_eq!(audioset_class_to_event(48), Some(CedEventKind::ThroatClearing));
        assert_eq!(audioset_class_to_event(49), Some(CedEventKind::Sneeze));
        assert_eq!(audioset_class_to_event(50), Some(CedEventKind::Sniff));
        assert_eq!(audioset_class_to_event(54), Some(CedEventKind::Chewing));
        assert_eq!(audioset_class_to_event(57), Some(CedEventKind::StomachRumble));
        assert_eq!(audioset_class_to_event(59), Some(CedEventKind::Hiccup));
        assert_eq!(audioset_class_to_event(74), Some(CedEventKind::Dog));
        assert_eq!(audioset_class_to_event(81), Some(CedEventKind::Cat));
        assert_eq!(audioset_class_to_event(283), Some(CedEventKind::Wind));
        assert_eq!(audioset_class_to_event(287), Some(CedEventKind::Thunder));
        assert_eq!(audioset_class_to_event(289), Some(CedEventKind::Rain));
        assert_eq!(audioset_class_to_event(386), Some(CedEventKind::Keyboard));
        assert_eq!(audioset_class_to_event(137), Some(CedEventKind::Music));
        assert_eq!(audioset_class_to_event(500), Some(CedEventKind::Silence));
    }

    #[test]
    fn ced_catalog_resolution_uses_embedded_catalog_and_app_home() {
        let ws = wife_core::TestWorkspace::new("ced_catalog");
        let home = AppHome::from_root(ws.path());
        let resolved = resolve_ced_model_path(&home).expect("catalog must contain asr_audio_tagging");
        assert!(resolved.ends_with(Path::new("asr").join("ced-audio-tagging").join("model.onnx")));
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn ced_real_weights_inference_and_latency() {
        let candidate = std::env::var_os("WIFE_CED_AUDIO_ONNX")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("WIFE_BODY_MODELS_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"))
                    .join("asr")
                    .join("ced-audio-tagging")
                    .join("model.onnx")
            });
        if !candidate.is_file() {
            return;
        }
        let threads = wife_infer::cpu_simd::ECoreThreadPool::global().worker_count().max(1);
        let rt = OrtRuntime::load_with_threads(threads).expect("load OrtRuntime");
        let t_load = std::time::Instant::now();
        let tagger = CedAudioTagger::load(&rt, &candidate, threads).expect("load real CED-Mini ONNX");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        // 1.0 s 440 Hz musical sine wave + 1.0 s near-silence clip.
        let tone: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        // Warmup once to fill thread pool / caches.
        let warm = tagger.tag_pcm(&tone, 5, 0.05).expect("CED warmup");
        assert_eq!(warm.probs.len(), CED_NUM_CLASSES);
        assert!(warm.probs.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)));

        let mut times_ms = Vec::new();
        let mut last = warm;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            last = tagger.tag_pcm(&tone, 5, 0.05).expect("CED inference");
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(f64::total_cmp);
        let median_ms = times_ms[times_ms.len() / 2];

        let silence = vec![0.0f32; 16_000];
        let sil_res = tagger.tag_pcm(&silence, 5, 0.05).expect("CED silence inference");
        assert_eq!(sil_res.probs.len(), CED_NUM_CLASSES);
        assert!(sil_res.silence_prob > 0.1 || sil_res.speech_prob < 0.2);

        println!(
            "[CED-Mini Real] load={load_ms:.1} ms | median_1s={median_ms:.2} ms | tone_top={:?} | silence_prob={:.3}",
            last.top_tags.iter().map(|t| (&t.label, (t.prob * 1000.0).round() / 1000.0)).collect::<Vec<_>>(),
            sil_res.silence_prob
        );
    }
}
