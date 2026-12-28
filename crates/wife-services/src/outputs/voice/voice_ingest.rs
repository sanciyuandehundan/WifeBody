//! Layer 2b (`outputs/voice/voice_ingest`): Pure-Rust in-process Voice Reference Preprocessing
//! Pipeline for Zonos3 voice cloning.
//!
//! Replaces the retired external Python preprocessing workflow cleanly in-process using the
//! local ONNX models already shipped with `WifeBody`:
//! 1. Native WAV decoding (plus system `ffmpeg` pipe for FLAC/MP3/OGG when installed) +
//!    DSP cleanup (DC removal, 70 Hz 2nd-order Butterworth high-pass filter, gentle adaptive
//!    noise-gate cleanup, lossless leading/trailing silence trim, `-18 dBFS` RMS / `-1 dBFS`
//!    ceiling loudness normalization).
//! 2. Automatic speech slicing into clean `3.0-12.0 s` utterance clips via `FireRedVAD`
//!    (with deterministic energy-VAD fallback in weightless environments/tests).
//! 3. Pure-DSP clip audio health diagnostics (`ClipHealthReport`, SNR, clipping, silence bounds,
//!    sample-rate adequacy, quality score).
//! 4. Speaker consistency filtering via `WeSpeaker CAM++` (dominant speaker medoid/centroid
//!    clustering, rejecting NPC/background speaker outliers).
//! 5. Automatic Japanese reference transcription via `SenseVoiceSmall` / `Qwen3-ASR`.
//! 6. Real emotion classification & acoustic prosody mapping via `emotion2vec+ Large` +
//!    whisper/breathiness/energy/pitch features into the 16 canonical Wife emotion slots.
//!
//! Strictly Layer 2b: ZERO imports of `senses/`, `mind_loop/`, or `bootstrap`.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::drivers::wasapi_in::encode_wav_pcm16_mono;
use crate::engines::ort_speech::{NativeAsrPaths, SenseVoiceOrt, SpeechModels};
use crate::engines::traits::{
    AsrEngine, SpeakerEmbedder, SpeechEmotionRecognizer, VadEngine, VocalEmotionScore,
    ASR_SAMPLE_RATE,
};
use crate::outputs::voice::foley::load_wav_mono;

/// Target sample rate for stored Zonos3 reference clips (44.1 kHz mono PCM16).
pub const VOICE_INGEST_STORAGE_SR: u32 = 44_100;
/// Inference sample rate for VAD, speaker verification, ASR, and SER (16 kHz mono).
pub const VOICE_INGEST_MODEL_SR: u32 = ASR_SAMPLE_RATE as u32;

/// Canonical 16 Wife emotion slots in deterministic order.
pub const CANONICAL_EMOTION_SLOTS: [&str; 16] = [
    "general",
    "languid",
    "happy",
    "excited",
    "shy",
    "affectionate",
    "worried",
    "puzzled",
    "aggrieved",
    "sad",
    "frustrated",
    "scared",
    "angry",
    "determined",
    "asmr",
    "aroused",
];

// ---------------------------------------------------------------------------
// 1. Pure-DSP Voice Reference Audio Health Diagnostics
// ---------------------------------------------------------------------------

/// Sample rate adequacy tier for Zonos3 voice cloning reference clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleRateQuality {
    /// Below 16 kHz (narrowband; degrades speaker timbre cloning).
    Inadequate,
    /// 16 kHz to <24 kHz (usable baseline).
    Adequate,
    /// >= 24 kHz (full-band reference for Zonos3).
    Optimal,
}

/// Pure-DSP diagnostic flags surfaced on imported reference voice clips before Zonos3 encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipHealthIssue {
    EmptyOrSilent,
    TooShort,
    TooLong,
    Clipped,
    Noisy,
    LowLevel,
    ExcessiveLeadingSilence,
    ExcessiveTrailingSilence,
    LowSampleRate,
}

impl ClipHealthIssue {
    pub fn code(self) -> &'static str {
        match self {
            Self::EmptyOrSilent => "empty_or_silent",
            Self::TooShort => "too_short",
            Self::TooLong => "too_long",
            Self::Clipped => "clipped",
            Self::Noisy => "noisy",
            Self::LowLevel => "low_level",
            Self::ExcessiveLeadingSilence => "excessive_leading_silence",
            Self::ExcessiveTrailingSilence => "excessive_trailing_silence",
            Self::LowSampleRate => "low_sample_rate",
        }
    }
}

/// Overall severity classification for a reference voice clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipHealthSeverity {
    Clean,
    Warning,
    Error,
}

/// Pure-DSP audio health diagnostics for an imported voice reference clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipHealthReport {
    pub sample_rate_hz: u32,
    pub sample_rate_quality: SampleRateQuality,
    pub total_duration_ms: u64,
    pub rms_dbfs: f32,
    pub active_rms_dbfs: f32,
    pub noise_floor_dbfs: f32,
    pub snr_db: f32,
    pub clipping_ratio: f32,
    pub clipped_samples: usize,
    pub leading_silence_ms: u64,
    pub trailing_silence_ms: u64,
    pub active_speech_ms: u64,
    pub severity: ClipHealthSeverity,
    pub issues: Vec<ClipHealthIssue>,
    pub quality_score: f32,
}

impl ClipHealthReport {
    pub fn has_issue(&self, issue: ClipHealthIssue) -> bool {
        self.issues.contains(&issue)
    }

    pub fn issue_codes(&self) -> String {
        self.issues
            .iter()
            .map(|i| i.code())
            .collect::<Vec<_>>()
            .join(",")
    }
}

const CLIP_HEALTH_EPSILON: f64 = 1e-8;
const CLIP_HEALTH_CLIP_THRESHOLD: f32 = 0.999;
const CLIP_HEALTH_SILENCE_FLOOR_DBFS: f32 = -50.0;

fn rms_to_dbfs(rms: f64) -> f32 {
    (20.0 * rms.max(CLIP_HEALTH_EPSILON).log10()).max(-120.0) as f32
}

fn percentile_f32(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return -120.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = ((sorted.len() - 1) as f32) * q.clamp(0.0, 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f32;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Estimates additive broadband noise floor via 2nd-order linear prediction residual (Yule-Walker)
/// for pause-free continuous waveforms where frame-percentile silence floors are unavailable.
fn lpc2_residual_noise_dbfs(centered: &[f32]) -> f32 {
    if centered.len() < 4 {
        return -120.0;
    }
    let n = centered.len();
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    let mut r2 = 0.0f64;
    for i in 0..n {
        let x = centered[i] as f64;
        r0 += x * x;
        if i >= 1 {
            r1 += x * (centered[i - 1] as f64);
        }
        if i >= 2 {
            r2 += x * (centered[i - 2] as f64);
        }
    }
    r0 /= n as f64;
    r1 /= n as f64;
    r2 /= n as f64;
    if r0 <= CLIP_HEALTH_EPSILON * CLIP_HEALTH_EPSILON {
        return -120.0;
    }
    let k1 = (r1 / r0).clamp(-0.9999, 0.9999);
    let e1 = (r0 * (1.0 - k1 * k1)).max(1e-16);
    let k2 = ((r2 - k1 * r1) / e1).clamp(-0.9999, 0.9999);
    let residual_power = (e1 * (1.0 - k2 * k2)).max(0.0);
    rms_to_dbfs(residual_power.sqrt())
}

/// Pure-DSP voice reference clip quality diagnostics (zero NLP, zero external models).
pub fn analyze_voice_clip_health(samples: &[f32], sample_rate_hz: u32) -> ClipHealthReport {
    let sample_rate_quality = if sample_rate_hz < 16_000 {
        SampleRateQuality::Inadequate
    } else if sample_rate_hz < 24_000 {
        SampleRateQuality::Adequate
    } else {
        SampleRateQuality::Optimal
    };

    if samples.is_empty() || sample_rate_hz == 0 {
        let mut issues = vec![ClipHealthIssue::EmptyOrSilent];
        if sample_rate_quality == SampleRateQuality::Inadequate {
            issues.push(ClipHealthIssue::LowSampleRate);
        }
        return ClipHealthReport {
            sample_rate_hz,
            sample_rate_quality,
            total_duration_ms: 0,
            rms_dbfs: -120.0,
            active_rms_dbfs: -120.0,
            noise_floor_dbfs: -120.0,
            snr_db: 0.0,
            clipping_ratio: 0.0,
            clipped_samples: 0,
            leading_silence_ms: 0,
            trailing_silence_ms: 0,
            active_speech_ms: 0,
            severity: ClipHealthSeverity::Error,
            issues,
            quality_score: 0.0,
        };
    }

    let total_duration_ms = ((samples.len() as u64) * 1000) / (sample_rate_hz as u64);
    let mut clipped_samples = 0usize;
    let mut mean_acc = 0.0f64;
    for &s in samples {
        if !s.is_finite() || s.abs() >= CLIP_HEALTH_CLIP_THRESHOLD {
            clipped_samples += 1;
        }
        if s.is_finite() {
            mean_acc += s as f64;
        }
    }
    let clipping_ratio = clipped_samples as f32 / samples.len() as f32;
    let mean = (mean_acc / samples.len() as f64) as f32;
    let centered: Vec<f32> = samples
        .iter()
        .map(|&s| if s.is_finite() { s - mean } else { 0.0 })
        .collect();

    let total_sq: f64 = centered.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms_dbfs = rms_to_dbfs((total_sq / centered.len() as f64).sqrt());

    let frame_len = ((sample_rate_hz as usize) * 20 / 1000).max(1);
    let mut frame_rms_sq = Vec::new();
    let mut frame_db = Vec::new();
    for chunk in centered.chunks(frame_len) {
        if frame_rms_sq.is_empty() || chunk.len() >= frame_len / 2 {
            let sq = chunk
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                / chunk.len() as f64;
            frame_rms_sq.push(sq);
            frame_db.push(rms_to_dbfs(sq.sqrt()));
        }
    }

    let mut sorted_db = frame_db.clone();
    sorted_db.sort_by(f32::total_cmp);
    let peak_frame_db = *sorted_db.last().unwrap_or(&-120.0);
    let p05_db = percentile_f32(&sorted_db, 0.05);
    let p90_db = percentile_f32(&sorted_db, 0.90);

    let noise_floor_dbfs = if peak_frame_db < CLIP_HEALTH_SILENCE_FLOOR_DBFS {
        p05_db
    } else if (p90_db - p05_db) >= 8.0 {
        p05_db
    } else {
        lpc2_residual_noise_dbfs(&centered).min(rms_dbfs)
    };

    let (leading_silence_ms, trailing_silence_ms, active_speech_ms, active_rms_dbfs, snr_db) =
        if peak_frame_db < CLIP_HEALTH_SILENCE_FLOOR_DBFS {
            (total_duration_ms, 0, 0, -120.0, 0.0)
        } else {
            let active_thresh = (noise_floor_dbfs + 6.0)
                .max(CLIP_HEALTH_SILENCE_FLOOR_DBFS)
                .min(peak_frame_db - 2.0);
            let active_flags: Vec<bool> = frame_db.iter().map(|&db| db >= active_thresh).collect();
            let first_active = active_flags.iter().position(|&v| v);
            let last_active = active_flags.iter().rposition(|&v| v);
            if let (Some(first), Some(last)) = (first_active, last_active) {
                let mut active_count = 0usize;
                let mut active_sq = 0.0f64;
                for (i, &is_act) in active_flags.iter().enumerate() {
                    if is_act {
                        active_count += 1;
                        active_sq += frame_rms_sq[i];
                    }
                }
                let lead_ms = ((first as u64) * 20).min(total_duration_ms);
                let trail_ms = (((frame_db.len() - 1 - last) as u64) * 20).min(total_duration_ms);
                let act_ms = ((active_count as u64) * 20).min(total_duration_ms);
                let act_rms = rms_to_dbfs((active_sq / active_count.max(1) as f64).sqrt());
                let snr = (act_rms - noise_floor_dbfs).max(0.0);
                (lead_ms, trail_ms, act_ms, act_rms, snr)
            } else {
                let snr = (rms_dbfs - noise_floor_dbfs).max(0.0);
                (0, 0, 0, rms_dbfs, snr)
            }
        };

    let mut issues = Vec::new();
    let is_silent = peak_frame_db < CLIP_HEALTH_SILENCE_FLOOR_DBFS
        || (active_speech_ms < 200 && rms_dbfs < CLIP_HEALTH_SILENCE_FLOOR_DBFS);
    if is_silent {
        issues.push(ClipHealthIssue::EmptyOrSilent);
    } else {
        if active_speech_ms < 2_000 {
            issues.push(ClipHealthIssue::TooShort);
        }
        if total_duration_ms > 25_000 {
            issues.push(ClipHealthIssue::TooLong);
        }
        if clipping_ratio >= 0.001 {
            issues.push(ClipHealthIssue::Clipped);
        }
        if snr_db < 15.0 || noise_floor_dbfs > -38.0 {
            issues.push(ClipHealthIssue::Noisy);
        }
        if active_rms_dbfs < -36.0 {
            issues.push(ClipHealthIssue::LowLevel);
        }
        if leading_silence_ms > 1_000 {
            issues.push(ClipHealthIssue::ExcessiveLeadingSilence);
        }
        if trailing_silence_ms > 1_500 {
            issues.push(ClipHealthIssue::ExcessiveTrailingSilence);
        }
    }
    if sample_rate_quality == SampleRateQuality::Inadequate {
        issues.push(ClipHealthIssue::LowSampleRate);
    }

    let severe_clip = clipping_ratio >= 0.01;
    let severe_noise = !is_silent && snr_db < 8.0;
    let severity = if is_silent
        || severe_clip
        || severe_noise
        || sample_rate_quality == SampleRateQuality::Inadequate
    {
        ClipHealthSeverity::Error
    } else if !issues.is_empty() {
        ClipHealthSeverity::Warning
    } else {
        ClipHealthSeverity::Clean
    };

    let quality_score = if is_silent {
        0.0
    } else {
        let mut score = 1.0f32;
        if sample_rate_quality == SampleRateQuality::Inadequate {
            score -= 0.45;
        } else if sample_rate_quality == SampleRateQuality::Adequate {
            score -= 0.05;
        }
        if clipping_ratio >= 0.01 {
            score -= 0.50;
        } else if clipping_ratio >= 0.001 {
            score -= 0.25;
        }
        if snr_db < 8.0 {
            score -= 0.45;
        } else if snr_db < 15.0 {
            score -= 0.20;
        }
        if active_speech_ms < 2_000 {
            score -= 0.25;
        } else if total_duration_ms > 25_000 {
            score -= 0.15;
        }
        if leading_silence_ms > 1_000 {
            score -= 0.10;
        }
        if trailing_silence_ms > 1_500 {
            score -= 0.05;
        }
        if active_rms_dbfs < -36.0 {
            score -= 0.15;
        }
        score.clamp(0.0, 1.0)
    };

    ClipHealthReport {
        sample_rate_hz,
        sample_rate_quality,
        total_duration_ms,
        rms_dbfs: (rms_dbfs * 100.0).round() / 100.0,
        active_rms_dbfs: (active_rms_dbfs * 100.0).round() / 100.0,
        noise_floor_dbfs: (noise_floor_dbfs * 100.0).round() / 100.0,
        snr_db: (snr_db * 100.0).round() / 100.0,
        clipping_ratio,
        clipped_samples,
        leading_silence_ms,
        trailing_silence_ms,
        active_speech_ms,
        severity,
        issues,
        quality_score: (quality_score * 100.0).round() / 100.0,
    }
}

// ---------------------------------------------------------------------------
// 2. Native Audio Decoding, Resampling & Pure-DSP Cleanup
// ---------------------------------------------------------------------------

/// Decodes a WAV file preserving its native sample rate (mono downmixed), or falls back to
/// `foley::load_wav_mono` / system `ffmpeg` for FLAC/MP3/OGG/M4A formats.
pub fn decode_audio_native_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    if let Ok(bytes) = std::fs::read(path) {
        if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            let mut pos = 12usize;
            let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
            let mut data_slice: Option<&[u8]> = None;
            while pos + 8 <= bytes.len() {
                let id = &bytes[pos..pos + 4];
                let size = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]) as usize;
                let start = pos + 8;
                let end = start.saturating_add(size).min(bytes.len());
                if id == b"fmt " && end - start >= 16 {
                    let mut audio_fmt = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
                    let channels = u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]);
                    let sample_rate = u32::from_le_bytes([
                        bytes[start + 4],
                        bytes[start + 5],
                        bytes[start + 6],
                        bytes[start + 7],
                    ]);
                    let bits = u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]);
                    if audio_fmt == 0xFFFE && end - start >= 40 {
                        audio_fmt = u16::from_le_bytes([bytes[start + 24], bytes[start + 25]]);
                    }
                    fmt_info = Some((audio_fmt, channels, sample_rate, bits));
                } else if id == b"data" {
                    data_slice = Some(&bytes[start..end]);
                }
                pos = start.saturating_add(size + (size & 1));
            }
            if let (Some((fmt, ch, sr, bits)), Some(data)) = (fmt_info, data_slice) {
                let ch_u = ch.max(1) as usize;
                if sr > 0 {
                    if fmt == 1 && bits == 16 {
                        let frame_bytes = ch_u * 2;
                        let mut mono = Vec::with_capacity(data.len() / frame_bytes);
                        for f in data.chunks_exact(frame_bytes) {
                            let mut acc = 0.0f32;
                            for c in 0..ch_u {
                                let o = c * 2;
                                acc += i16::from_le_bytes([f[o], f[o + 1]]) as f32 / 32768.0;
                            }
                            mono.push(acc / ch_u as f32);
                        }
                        return Ok((mono, sr));
                    } else if fmt == 1 && bits == 24 {
                        let frame_bytes = ch_u * 3;
                        let mut mono = Vec::with_capacity(data.len() / frame_bytes);
                        for f in data.chunks_exact(frame_bytes) {
                            let mut acc = 0.0f32;
                            for c in 0..ch_u {
                                let o = c * 3;
                                let raw =
                                    i32::from_le_bytes([0, f[o], f[o + 1], f[o + 2]]) >> 8;
                                acc += raw as f32 / 8_388_608.0;
                            }
                            mono.push(acc / ch_u as f32);
                        }
                        return Ok((mono, sr));
                    } else if fmt == 3 && bits == 32 {
                        let frame_bytes = ch_u * 4;
                        let mut mono = Vec::with_capacity(data.len() / frame_bytes);
                        for f in data.chunks_exact(frame_bytes) {
                            let mut acc = 0.0f32;
                            for c in 0..ch_u {
                                let o = c * 4;
                                acc += f32::from_le_bytes([f[o], f[o + 1], f[o + 2], f[o + 3]]);
                            }
                            mono.push(acc / ch_u as f32);
                        }
                        return Ok((mono, sr));
                    }
                }
            }
        }
    }

    if let Ok(mono) = load_wav_mono(path, VOICE_INGEST_STORAGE_SR) {
        return Ok((
            mono.into_iter().map(|v| v as f32).collect(),
            VOICE_INGEST_STORAGE_SR,
        ));
    }

    // Fallback for compressed formats (FLAC/MP3/OGG/M4A) via standard `ffmpeg` if on PATH.
    let mut cmd = Command::new("ffmpeg");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let output = cmd
        .args([
            "-v",
            "error",
            "-i",
        ])
        .arg(path)
        .args([
            "-ac",
            "1",
            "-ar",
            "44100",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .output()
        .with_context(|| {
            format!(
                "unsupported non-WAV audio format and ffmpeg not available for {}",
                path.display()
            )
        })?;
    if !output.status.success() || output.stdout.len() < 4 {
        bail!(
            "failed to decode audio file {} via ffmpeg",
            path.display()
        );
    }
    let samples: Vec<f32> = output
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((samples, VOICE_INGEST_STORAGE_SR))
}

/// Runs pure-DSP audio health inspection on a voice reference audio file.
pub fn analyze_voice_clip_file(path: &Path) -> Result<ClipHealthReport> {
    let (samples, sr) = decode_audio_native_mono(path)?;
    Ok(analyze_voice_clip_health(&samples, sr))
}

/// Linearly resamples mono float32 PCM from `src_sr` to `dst_sr`.
pub fn resample_f32_mono(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 || src_sr == dst_sr || samples.len() < 2 {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as u64 * dst_sr as u64) / src_sr as u64).max(1) as usize;
    let ratio = src_sr as f64 / dst_sr as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[next] * frac);
    }
    out
}

/// Parameters for pure-DSP voice reference cleanup (`preprocess = true`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceCleanupConfig {
    pub highpass_hz: f32,
    pub target_rms_dbfs: f32,
    pub peak_ceiling_dbfs: f32,
    pub max_gain_db: f32,
    pub trim_lead_margin_ms: u32,
    pub trim_trail_margin_ms: u32,
    pub enable_noise_gate: bool,
}

impl Default for ReferenceCleanupConfig {
    fn default() -> Self {
        Self {
            highpass_hz: 70.0,
            target_rms_dbfs: -18.0,
            peak_ceiling_dbfs: -1.0,
            max_gain_db: 24.0,
            trim_lead_margin_ms: 120,
            trim_trail_margin_ms: 160,
            enable_noise_gate: true,
        }
    }
}

/// Applies a 2nd-order Butterworth high-pass biquad filter at `cutoff_hz` in place.
fn apply_butterworth_highpass(samples: &mut [f32], sample_rate_hz: u32, cutoff_hz: f32) {
    if samples.is_empty() || sample_rate_hz < 32 || cutoff_hz <= 0.0 {
        return;
    }
    let fc = (cutoff_hz as f64).clamp(10.0, sample_rate_hz as f64 * 0.45);
    let w0 = 2.0 * PI * fc / sample_rate_hz as f64;
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let alpha = sin_w0 / std::f64::consts::SQRT_2; // Q = 1 / sqrt(2)

    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = -(1.0 + cos_w0) / a0;
    let b2 = ((1.0 + cos_w0) * 0.5) / a0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let (mut z1, mut z2) = (0.0f64, 0.0f64);
    for s in samples.iter_mut() {
        let x = *s as f64;
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        *s = y as f32;
    }
}

/// Smooth soft-knee ceiling limiter above `ceiling` preventing hard digital clipping.
#[inline]
fn soft_ceiling(x: f32, ceiling: f32) -> f32 {
    let a = x.abs();
    let knee = ceiling * 0.94;
    if a <= knee {
        return x;
    }
    let head = (ceiling - knee).max(1e-4);
    let over = (a - knee) / head;
    let shaped = knee + head * (over / (1.0 + over));
    shaped.copysign(x)
}

/// Applies pure-DSP reference cleanup:
/// DC offset removal -> 70 Hz high-pass rumble filter -> gentle adaptive noise-gate cleanup ->
/// lossless leading/trailing silence trim with anti-click fades -> `-18 dBFS` RMS / `-1 dBFS` ceiling normalization.
pub fn cleanup_reference_audio(
    samples: &[f32],
    sample_rate_hz: u32,
    cfg: ReferenceCleanupConfig,
) -> Vec<f32> {
    if samples.is_empty() || sample_rate_hz == 0 {
        return Vec::new();
    }

    // 1. Remove DC offset and sanitize non-finite values.
    let mean = (samples
        .iter()
        .filter(|x| x.is_finite())
        .map(|&x| x as f64)
        .sum::<f64>()
        / samples.len() as f64) as f32;
    let mut work: Vec<f32> = samples
        .iter()
        .map(|&x| if x.is_finite() { x - mean } else { 0.0 })
        .collect();

    // 2. 70 Hz Butterworth high-pass rumble filter.
    apply_butterworth_highpass(&mut work, sample_rate_hz, cfg.highpass_hz);

    // 3. Measure 20 ms frame energies & noise floor for gentle noise-gate and silence trim.
    let frame_len = ((sample_rate_hz as usize) * 20 / 1000).max(1);
    let mut frame_db = Vec::with_capacity(work.len().div_ceil(frame_len));
    let mut frame_sq = Vec::with_capacity(work.len().div_ceil(frame_len));
    for ch in work.chunks(frame_len) {
        let sq = ch.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / ch.len() as f64;
        frame_sq.push(sq);
        frame_db.push(rms_to_dbfs(sq.sqrt()));
    }
    let mut sorted = frame_db.clone();
    sorted.sort_by(f32::total_cmp);
    let peak_db = *sorted.last().unwrap_or(&-120.0);
    if peak_db < CLIP_HEALTH_SILENCE_FLOOR_DBFS {
        return work;
    }
    let p05_db = percentile_f32(&sorted, 0.05);
    let p90_db = percentile_f32(&sorted, 0.90);
    let noise_floor_db = if (p90_db - p05_db) >= 8.0 {
        p05_db
    } else {
        lpc2_residual_noise_dbfs(&work).min(p05_db)
    };

    // 4. Gentle adaptive noise-gate cleanup on inter-word noise when elevated background noise is present.
    if cfg.enable_noise_gate && noise_floor_db > -52.0 && (p90_db - noise_floor_db) >= 6.0 {
        let gate_open_db = (noise_floor_db + 7.0).min(p90_db - 2.0);
        let floor_gain = 10.0f32.powf(-14.0 / 20.0); // smooth -14 dB attenuation in noise valleys
        let attack = 1.0 - (-1.0 / (0.012 * sample_rate_hz as f32)).exp();
        let release = 1.0 - (-1.0 / (0.060 * sample_rate_hz as f32)).exp();
        let mut gain = 1.0f32;
        for (f_idx, ch) in work.chunks_mut(frame_len).enumerate() {
            let db = frame_db[f_idx];
            let target = if db >= gate_open_db {
                1.0
            } else if db <= noise_floor_db + 1.5 {
                floor_gain
            } else {
                let frac = (db - (noise_floor_db + 1.5)) / (gate_open_db - (noise_floor_db + 1.5));
                floor_gain + (1.0 - floor_gain) * frac.clamp(0.0, 1.0)
            };
            for s in ch.iter_mut() {
                let coeff = if target > gain { attack } else { release };
                gain += coeff * (target - gain);
                *s *= gain;
            }
        }
    }

    // 5. Lossless leading & trailing silence trim (preserving natural breath margins).
    let trim_thresh = (noise_floor_db + 6.0)
        .max(CLIP_HEALTH_SILENCE_FLOOR_DBFS)
        .min(peak_db - 3.0);
    let first_f = frame_db.iter().position(|&db| db >= trim_thresh).unwrap_or(0);
    let last_f = frame_db
        .iter()
        .rposition(|&db| db >= trim_thresh)
        .unwrap_or(frame_db.len().saturating_sub(1));
    let lead_margin = ((sample_rate_hz as usize) * cfg.trim_lead_margin_ms as usize) / 1000;
    let trail_margin = ((sample_rate_hz as usize) * cfg.trim_trail_margin_ms as usize) / 1000;
    let start_idx = (first_f * frame_len).saturating_sub(lead_margin);
    let end_idx = ((last_f + 1) * frame_len + trail_margin).min(work.len());
    let mut trimmed = if start_idx < end_idx {
        work[start_idx..end_idx].to_vec()
    } else {
        work
    };

    // Apply 10 ms anti-click boundary fades.
    let fade_len = (((sample_rate_hz as usize) * 10) / 1000).min(trimmed.len() / 4);
    if fade_len >= 2 {
        let denom = (fade_len - 1) as f32;
        for i in 0..fade_len {
            let env = (0.5 * std::f32::consts::PI * (i as f32 / denom))
                .sin()
                .powi(2);
            trimmed[i] *= env;
            let tail = trimmed.len() - 1 - i;
            trimmed[tail] *= env;
        }
    }

    // 6. Active-frame RMS normalization toward `-18 dBFS` capped at `-1 dBFS` peak ceiling.
    let mut active_sq_sum = 0.0f64;
    let mut active_cnt = 0usize;
    let mut peak = 0.0f32;
    for ch in trimmed.chunks(frame_len) {
        let sq = ch.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / ch.len() as f64;
        if rms_to_dbfs(sq.sqrt()) >= trim_thresh {
            active_sq_sum += sq;
            active_cnt += 1;
        }
        for &s in ch {
            peak = peak.max(s.abs());
        }
    }
    let active_rms_db = if active_cnt > 0 {
        rms_to_dbfs((active_sq_sum / active_cnt as f64).sqrt())
    } else {
        let all_sq = trimmed
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / trimmed.len().max(1) as f64;
        rms_to_dbfs(all_sq.sqrt())
    };
    let ceiling_amp = 10.0f32.powf(cfg.peak_ceiling_dbfs.min(-0.1) / 20.0);
    let peak_safe_gain_db = if peak > 1e-6 {
        20.0 * (ceiling_amp / peak).log10()
    } else {
        0.0
    };
    let desired_gain_db = (cfg.target_rms_dbfs - active_rms_db)
        .clamp(-24.0, cfg.max_gain_db)
        .min(peak_safe_gain_db + 1.5); // allow slight soft-knee headroom while staying strictly <= ceiling
    let linear_gain = 10.0f32.powf(desired_gain_db / 20.0);
    for s in &mut trimmed {
        *s = soft_ceiling(*s * linear_gain, ceiling_amp);
    }
    trimmed
}

// ---------------------------------------------------------------------------
// 3. Automatic Speech Slicing (`FireRedVAD` + Deterministic Energy-VAD Fallback)
// ---------------------------------------------------------------------------

/// Speech slicing bounds for cutting long raw audio into clean Zonos3 reference clips.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechSliceConfig {
    pub min_clip_secs: f32,
    pub ideal_max_secs: f32,
    pub hard_max_secs: f32,
    pub pause_split_ms: u32,
    pub vad_threshold: f32,
    pub pad_ms: u32,
}

impl Default for SpeechSliceConfig {
    fn default() -> Self {
        Self {
            min_clip_secs: 3.0,
            ideal_max_secs: 9.0,
            hard_max_secs: 12.0,
            pause_split_ms: 350,
            vad_threshold: 0.45,
            pad_ms: 120,
        }
    }
}

/// A speech slice index range `(start_sample, end_sample)` in the source audio's native sample rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSliceSpan {
    pub start_sample: usize,
    pub end_sample: usize,
}

/// Computes per-frame (32 ms @ 16 kHz = 512 samples) speech probabilities using `FireRedVAD`
/// when available, or deterministic energy-vs-noise-floor probability when no ONNX VAD is loaded.
fn compute_vad_probs_16k(samples_16k: &[f32], vad: Option<&mut (dyn VadEngine + '_)>) -> Vec<f32> {
    const FRAME_512: usize = 512; // 32 ms @ 16 kHz
    if samples_16k.is_empty() {
        return Vec::new();
    }
    let n_frames = samples_16k.len().div_ceil(FRAME_512);
    if let Some(v) = vad {
        v.reset_state();
        let mut probs = Vec::with_capacity(n_frames);
        let mut pad = [0.0f32; FRAME_512];
        for chunk in samples_16k.chunks(FRAME_512) {
            let p = if chunk.len() == FRAME_512 {
                v.speech_probability(chunk).unwrap_or(0.0)
            } else {
                pad.fill(0.0);
                pad[..chunk.len()].copy_from_slice(chunk);
                v.speech_probability(&pad).unwrap_or(0.0)
            };
            probs.push(p.clamp(0.0, 1.0));
        }
        v.reset_state();
        return probs;
    }

    // Deterministic pure-DSP energy-VAD fallback for weightless environments & unit tests.
    let mut frame_db = Vec::with_capacity(n_frames);
    for chunk in samples_16k.chunks(FRAME_512) {
        let sq = chunk
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / chunk.len() as f64;
        frame_db.push(rms_to_dbfs(sq.sqrt()));
    }
    let mut sorted = frame_db.clone();
    sorted.sort_by(f32::total_cmp);
    let p10 = percentile_f32(&sorted, 0.10);
    let p90 = percentile_f32(&sorted, 0.90);
    let thresh = if (p90 - p10) >= 8.0 {
        (p10 + 8.0).max(-48.0).min(p90 - 3.0)
    } else {
        -46.0
    };
    frame_db
        .into_iter()
        .map(|db| {
            // Smooth logistic mapping around threshold so speech frames are ~0.9 and silence ~0.05.
            1.0 / (1.0 + (-((db - thresh) * 0.45)).exp())
        })
        .collect()
}

/// Slices a mono audio buffer into clean `3.0-12.0 s` speech spans on natural VAD pause boundaries.
/// Short files (`<= hard_max_secs` with active speech) stay intact unless they contain very long pauses.
pub fn slice_speech_spans(
    samples_native: &[f32],
    native_sr: u32,
    vad: Option<&mut (dyn VadEngine + '_)>,
    cfg: SpeechSliceConfig,
) -> Vec<SpeechSliceSpan> {
    if samples_native.is_empty() || native_sr == 0 {
        return Vec::new();
    }
    let total_secs = samples_native.len() as f32 / native_sr as f32;
    let samples_16k = resample_f32_mono(samples_native, native_sr, VOICE_INGEST_MODEL_SR);
    let probs = compute_vad_probs_16k(&samples_16k, vad);
    if probs.is_empty() {
        return Vec::new();
    }

    const FRAME_MS: f32 = 32.0;
    let pause_frames = ((cfg.pause_split_ms as f32) / FRAME_MS).ceil().max(2.0) as usize;
    let min_frames = ((cfg.min_clip_secs * 1000.0) / FRAME_MS).round().max(1.0) as usize;
    let ideal_frames = ((cfg.ideal_max_secs * 1000.0) / FRAME_MS).round().max(min_frames as f32) as usize;
    let hard_frames = ((cfg.hard_max_secs * 1000.0) / FRAME_MS).round().max(ideal_frames as f32) as usize;
    let pad_frames = ((cfg.pad_ms as f32) / FRAME_MS).round() as usize;

    // 1. Collect contiguous active speech islands separated by >= pause_frames quiet frames.
    let mut islands: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut last_voiced = 0usize;
    let mut quiet_run = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p >= cfg.vad_threshold {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
            last_voiced = idx;
            quiet_run = 0;
        } else if cur_start.is_some() {
            quiet_run += 1;
            if quiet_run >= pause_frames {
                if let Some(st) = cur_start.take() {
                    islands.push((st, last_voiced + 1));
                }
                quiet_run = 0;
            }
        }
    }
    if let Some(st) = cur_start.take() {
        islands.push((st, last_voiced + 1));
    }
    if islands.is_empty() {
        return Vec::new();
    }

    // 2. Merge adjacent short islands into `min_clip_secs..=hard_max_secs` clips, and split
    //    overly long islands (> hard_max_secs) at minimum-probability pause troughs.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    let mut acc: Option<(usize, usize)> = None;
    for (st, en) in islands {
        match acc {
            None => acc = Some((st, en)),
            Some((a_st, a_en)) => {
                let cur_len = a_en - a_st;
                let gap = st.saturating_sub(a_en);
                let combined_len = en - a_st;
                let should_merge = combined_len <= hard_frames
                    && (cur_len < min_frames || (combined_len <= ideal_frames && gap <= pause_frames * 3));
                if should_merge {
                    acc = Some((a_st, en));
                } else {
                    merged.push((a_st, a_en));
                    acc = Some((st, en));
                }
            }
        }
    }
    if let Some(last) = acc {
        merged.push(last);
    }

    // 3. Sub-split any span exceeding `hard_max_secs` at the quietest local frame.
    let mut final_frames: Vec<(usize, usize)> = Vec::new();
    for (mut st, en) in merged {
        while en - st > hard_frames {
            let search_lo = st + min_frames;
            let search_hi = (st + hard_frames).min(en.saturating_sub(1));
            let split_at = if search_lo < search_hi {
                (search_lo..=search_hi)
                    .min_by(|&a, &b| probs[a].total_cmp(&probs[b]))
                    .unwrap_or(st + ideal_frames)
            } else {
                st + hard_frames
            };
            final_frames.push((st, split_at));
            st = split_at;
        }
        if en > st {
            final_frames.push((st, en));
        }
    }

    // 4. Filter out tiny fragments when slicing multi-segment long recordings, while preserving
    //    short single-utterance user files (>= 0.5 s).
    let keep_min_frames = if total_secs <= cfg.hard_max_secs && final_frames.len() == 1 {
        ((500.0) / FRAME_MS).round() as usize
    } else {
        ((1_500.0) / FRAME_MS).round() as usize
    };
    let samples_per_frame = (native_sr as f64 * (FRAME_MS as f64 / 1000.0)).round() as usize;
    let mut spans = Vec::new();
    for (st, en) in final_frames {
        if en.saturating_sub(st) < keep_min_frames {
            continue;
        }
        let s_pad = st.saturating_sub(pad_frames);
        let e_pad = (en + pad_frames).min(probs.len());
        let start_sample = (s_pad * samples_per_frame).min(samples_native.len());
        let end_sample = (e_pad * samples_per_frame).min(samples_native.len());
        if end_sample > start_sample {
            spans.push(SpeechSliceSpan {
                start_sample,
                end_sample,
            });
        }
    }
    spans
}

// ---------------------------------------------------------------------------
// 4. Speaker Consistency Filtering (`WeSpeaker CAM++` Dominant Centroid)
// ---------------------------------------------------------------------------

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return vec![0.0; v.len()];
    }
    v.iter().map(|&x| (x as f64 / norm) as f32).collect()
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Speaker consistency clustering result for a batch of candidate embeddings.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerConsistencyResult {
    /// Cosine similarity of each input item to the dominant speaker centroid (`None` if no embedding).
    pub similarities: Vec<Option<f32>>,
    /// `true` if the clip belongs to the dominant target speaker, `false` if rejected as an outlier.
    pub accepted: Vec<bool>,
    pub rejected_count: usize,
}

/// Identifies the dominant target-speaker cluster across embeddings and flags outlier speakers.
pub fn evaluate_speaker_consistency(
    embeddings: &[Option<Vec<f32>>],
    min_similarity: f32,
) -> SpeakerConsistencyResult {
    let valid: Vec<(usize, Vec<f32>)> = embeddings
        .iter()
        .enumerate()
        .filter_map(|(i, e)| e.as_ref().filter(|v| !v.is_empty()).map(|v| (i, l2_normalize(v))))
        .collect();

    if valid.len() < 2 {
        return SpeakerConsistencyResult {
            similarities: embeddings
                .iter()
                .map(|e| e.as_ref().map(|_| 1.0))
                .collect(),
            accepted: vec![true; embeddings.len()],
            rejected_count: 0,
        };
    }

    let dim = valid[0].1.len();
    let cluster_thr = min_similarity.clamp(0.30, 0.90);

    // Find the medoid belonging to the largest/densest consistent speaker cluster.
    let mut best_medoid_pos = 0usize;
    let mut best_neighbors = 0usize;
    let mut best_sim_sum = f32::NEG_INFINITY;
    for (a_pos, (_, ea)) in valid.iter().enumerate() {
        let mut neighbors = 0usize;
        let mut sim_sum = 0.0f32;
        for (_, eb) in &valid {
            let sim = cosine_similarity(ea, eb);
            if sim >= cluster_thr {
                neighbors += 1;
                sim_sum += sim;
            }
        }
        if neighbors > best_neighbors || (neighbors == best_neighbors && sim_sum > best_sim_sum) {
            best_neighbors = neighbors;
            best_sim_sum = sim_sum;
            best_medoid_pos = a_pos;
        }
    }

    // Build L2-normalized centroid over all clips in the dominant cluster.
    let medoid = &valid[best_medoid_pos].1;
    let mut centroid = vec![0.0f32; dim];
    for (_, emb) in &valid {
        if emb.len() == dim && cosine_similarity(medoid, emb) >= cluster_thr {
            for (c, &v) in centroid.iter_mut().zip(emb.iter()) {
                *c += v;
            }
        }
    }
    let centroid = l2_normalize(&centroid);

    let mut similarities = vec![None; embeddings.len()];
    let mut accepted = vec![true; embeddings.len()];
    let mut rejected_count = 0usize;
    for (orig_idx, emb) in &valid {
        let sim = cosine_similarity(&centroid, emb);
        similarities[*orig_idx] = Some(sim);
        if sim < cluster_thr {
            accepted[*orig_idx] = false;
            rejected_count += 1;
        }
    }

    SpeakerConsistencyResult {
        similarities,
        accepted,
        rejected_count,
    }
}

// ---------------------------------------------------------------------------
// 5. Pure-DSP Acoustic Prosody & Real `emotion2vec+` -> 16-Slot Mapping
// ---------------------------------------------------------------------------

/// Pure-DSP acoustic prosody features extracted from a 16 kHz mono clip (zero NLP).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClipAcousticProsody {
    pub active_rms_dbfs: f32,
    pub dynamic_range_db: f32,
    pub hf_breathiness_ratio: f32,
    pub voicing_periodicity: f32,
    pub pitch_hz: Option<f32>,
    pub pause_ratio: f32,
}

/// Extracts acoustic whisper/breathiness/energy/pitch/pause features from 16 kHz mono PCM.
pub fn extract_clip_acoustic_prosody(samples_16k: &[f32]) -> ClipAcousticProsody {
    if samples_16k.len() < 320 {
        return ClipAcousticProsody {
            active_rms_dbfs: -120.0,
            dynamic_range_db: 0.0,
            hf_breathiness_ratio: 0.0,
            voicing_periodicity: 0.0,
            pitch_hz: None,
            pause_ratio: 1.0,
        };
    }

    let frame_len = 320usize; // 20 ms @ 16 kHz
    let mut frame_db = Vec::new();
    let mut frame_sq = Vec::new();
    for ch in samples_16k.chunks_exact(frame_len) {
        let sq = ch.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / frame_len as f64;
        frame_sq.push(sq);
        frame_db.push(rms_to_dbfs(sq.sqrt()));
    }
    let mut sorted = frame_db.clone();
    sorted.sort_by(f32::total_cmp);
    let peak_db = *sorted.last().unwrap_or(&-120.0);
    let active_thresh = (peak_db - 18.0).clamp(-52.0, -34.0);

    let mut active_dbs = Vec::new();
    let mut active_sq = 0.0f64;
    let first = frame_db.iter().position(|&d| d >= active_thresh);
    let last = frame_db.iter().rposition(|&d| d >= active_thresh);
    let pause_ratio = if let (Some(lo), Some(hi)) = (first, last) {
        let span = (hi - lo + 1).max(1);
        let mut quiet = 0usize;
        for i in lo..=hi {
            if frame_db[i] >= active_thresh {
                active_dbs.push(frame_db[i]);
                active_sq += frame_sq[i];
            } else {
                quiet += 1;
            }
        }
        quiet as f32 / span as f32
    } else {
        1.0
    };

    let active_rms_dbfs = if !active_dbs.is_empty() {
        rms_to_dbfs((active_sq / active_dbs.len() as f64).sqrt())
    } else {
        -120.0
    };
    active_dbs.sort_by(f32::total_cmp);
    let dynamic_range_db = if active_dbs.len() >= 4 {
        (percentile_f32(&active_dbs, 0.90) - percentile_f32(&active_dbs, 0.10)).max(0.0)
    } else {
        0.0
    };

    // High-frequency / breathiness ratio via first-difference energy vs signal energy.
    let mut total_e = 0.0f64;
    let mut diff_e = 0.0f64;
    for w in samples_16k.windows(2) {
        let a = w[0] as f64;
        let b = w[1] as f64;
        total_e += a * a;
        let d = b - a;
        diff_e += d * d;
    }
    let hf_breathiness_ratio = if total_e > 1e-10 {
        ((diff_e / total_e).sqrt() / 2.0).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    // Pitch-band normalized autocorrelation (lags 36..200 @ 16 kHz => 80..444 Hz) over representative active frames.
    let win_len = 640usize; // 40 ms
    let mut best_per_sum = 0.0f32;
    let mut pitch_sum = 0.0f32;
    let mut voiced_windows = 0usize;
    let mut total_windows = 0usize;
    let step = (samples_16k.len() / 12).max(win_len);
    let mut pos = 0usize;
    while pos + win_len <= samples_16k.len() && total_windows < 12 {
        let win = &samples_16k[pos..pos + win_len];
        let e0: f64 = win.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if rms_to_dbfs((e0 / win_len as f64).sqrt()) >= active_thresh {
            total_windows += 1;
            let mut corrs = [0.0f32; 201];
            let mut max_corr = 0.0f32;
            for lag in 36..=200 {
                let n = win_len - lag;
                let mut dot = 0.0f64;
                let mut ea = 0.0f64;
                let mut eb = 0.0f64;
                for i in 0..n {
                    let x = win[i] as f64;
                    let y = win[i + lag] as f64;
                    dot += x * y;
                    ea += x * x;
                    eb += y * y;
                }
                let denom = (ea * eb).sqrt();
                if denom > 1e-10 {
                    let c = (dot / denom) as f32;
                    corrs[lag] = c;
                    if c > max_corr {
                        max_corr = c;
                    }
                }
            }
            // Select the first strong local autocorrelation peak (smallest lag >= 0.85 * max_corr)
            // to resolve true fundamental pitch f0 without octave/subharmonic halving errors.
            let mut best_lag = 0usize;
            if max_corr >= 0.45 {
                let peak_floor = max_corr * 0.85;
                for lag in 37..=199 {
                    if corrs[lag] >= peak_floor
                        && corrs[lag] >= corrs[lag - 1]
                        && corrs[lag] >= corrs[lag + 1]
                    {
                        best_lag = lag;
                        break;
                    }
                }
                if best_lag == 0 {
                    best_lag = (36..=200)
                        .max_by(|&a, &b| corrs[a].total_cmp(&corrs[b]))
                        .unwrap_or(0);
                }
            }
            best_per_sum += max_corr;
            if max_corr >= 0.45 && best_lag > 0 {
                pitch_sum += VOICE_INGEST_MODEL_SR as f32 / best_lag as f32;
                voiced_windows += 1;
            }
        }
        pos += step;
    }

    let voicing_periodicity = if total_windows > 0 {
        (best_per_sum / total_windows as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pitch_hz = if voiced_windows > 0 {
        Some(pitch_sum / voiced_windows as f32)
    } else {
        None
    };

    ClipAcousticProsody {
        active_rms_dbfs,
        dynamic_range_db,
        hf_breathiness_ratio,
        voicing_periodicity,
        pitch_hz,
        pause_ratio,
    }
}

/// Real emotion slot classification output combining `emotion2vec+` posteriors and acoustic prosody.
#[derive(Debug, Clone, PartialEq)]
pub struct EmotionSlotClassification {
    pub slot: &'static str,
    pub confidence: f32,
    pub heard_tag: String,
}

/// Maps `emotion2vec+ Large` 9-class posteriors + pure-DSP acoustic prosody into one of the
/// 16 canonical Wife emotion slots (zero round-robin `idx % 16` assignment!).
pub fn classify_emotion_slot(
    ser: Option<&VocalEmotionScore>,
    prosody: &ClipAcousticProsody,
) -> EmotionSlotClassification {
    // Soft breathy whisper with low voicing periodicity maps directly to `asmr` unless strong anger/fear dominates.
    let is_whisper_asmr = prosody.active_rms_dbfs <= -27.5
        && prosody.voicing_periodicity < 0.48
        && prosody.hf_breathiness_ratio >= 0.30;

    if let Some(score) = ser {
        // Indices in EMOTION2VEC_LABELS:
        // 0: angry, 1: disgusted, 2: fearful, 3: happy, 4: neutral, 5: other, 6: sad, 7: surprised, 8: unk
        let p_angry = score.scores[0];
        let p_disgust = score.scores[1];
        let p_fear = score.scores[2];
        let p_happy = score.scores[3];
        let p_neutral = score.scores[4];
        let p_other = score.scores[5];
        let p_sad = score.scores[6];
        let p_surprised = score.scores[7];

        if is_whisper_asmr && p_angry < 0.35 && p_fear < 0.35 {
            let conf = (0.55 + 0.35 * (p_neutral + p_other).min(1.0)).clamp(0.0, 1.0);
            return EmotionSlotClassification {
                slot: "asmr",
                confidence: conf,
                heard_tag: format!("whisper/{}", score.label),
            };
        }

        let loud = prosody.active_rms_dbfs >= -17.0;
        let soft = prosody.active_rms_dbfs <= -24.0;
        let dynamic = prosody.dynamic_range_db >= 10.0;
        let steady = prosody.dynamic_range_db <= 6.5;
        let hesitant = prosody.pause_ratio >= 0.25;
        let high_pitch = prosody.pitch_hz.is_some_and(|f| f >= 265.0);

        let mut candidates: [(&'static str, f32); 16] = [
            ("general", p_neutral * 0.90 + p_other * 0.25),
            (
                "languid",
                (p_neutral * 0.55 + p_sad * 0.30)
                    + if soft && steady { 0.32 } else { 0.0 },
            ),
            ("happy", p_happy * 0.95 + if !loud { 0.05 } else { 0.0 }),
            (
                "excited",
                (p_happy * 0.72 + p_surprised * 0.52)
                    + if loud && dynamic { 0.28 } else { 0.0 },
            ),
            (
                "shy",
                (p_neutral * 0.35 + p_fear * 0.30 + p_happy * 0.25)
                    + if soft && hesitant { 0.38 } else { 0.0 },
            ),
            (
                "affectionate",
                (p_happy * 0.55 + p_neutral * 0.40)
                    + if !loud && prosody.voicing_periodicity >= 0.65 && !hesitant {
                        0.12
                    } else {
                        0.0
                    },
            ),
            (
                "worried",
                (p_fear * 0.55 + p_sad * 0.50) + if hesitant { 0.16 } else { 0.0 },
            ),
            (
                "puzzled",
                p_surprised * 0.92 + if !loud { 0.10 } else { 0.0 },
            ),
            ("aggrieved", p_sad * 0.60 + p_disgust * 0.55),
            ("sad", p_sad * 0.95 + if soft { 0.08 } else { 0.0 }),
            (
                "frustrated",
                p_disgust * 0.85 + p_angry * 0.45 + if !loud { 0.06 } else { 0.0 },
            ),
            (
                "scared",
                p_fear * 0.95 + if high_pitch || dynamic { 0.12 } else { 0.0 },
            ),
            ("angry", p_angry * 0.96 + if loud { 0.12 } else { 0.0 }),
            (
                "determined",
                (p_neutral * 0.45 + p_angry * 0.35)
                    + if loud && !hesitant && steady { 0.30 } else { 0.0 },
            ),
            (
                "asmr",
                if is_whisper_asmr {
                    0.85
                } else if soft && prosody.hf_breathiness_ratio >= 0.36 {
                    0.40 + p_neutral * 0.25
                } else {
                    0.0
                },
            ),
            (
                "aroused",
                if prosody.hf_breathiness_ratio >= 0.40 && dynamic && p_other >= 0.45 {
                    0.65
                } else {
                    0.0
                },
            ),
        ];

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (slot, raw_score) = candidates[0];
        return EmotionSlotClassification {
            slot,
            confidence: raw_score.clamp(0.0, 1.0),
            heard_tag: score.label.to_string(),
        };
    }

    // Weightless pure-DSP acoustic prosody fallback (zero round-robin `idx % 16`).
    if is_whisper_asmr {
        EmotionSlotClassification {
            slot: "asmr",
            confidence: 0.72,
            heard_tag: "acoustic_whisper".into(),
        }
    } else if prosody.active_rms_dbfs >= -15.5 && prosody.dynamic_range_db >= 10.0 {
        EmotionSlotClassification {
            slot: "excited",
            confidence: 0.62,
            heard_tag: "acoustic_energetic".into(),
        }
    } else if prosody.active_rms_dbfs <= -25.0 && prosody.pause_ratio >= 0.25 {
        EmotionSlotClassification {
            slot: "shy",
            confidence: 0.58,
            heard_tag: "acoustic_soft_hesitant".into(),
        }
    } else if prosody.active_rms_dbfs <= -24.5 && prosody.dynamic_range_db <= 6.0 {
        EmotionSlotClassification {
            slot: "languid",
            confidence: 0.58,
            heard_tag: "acoustic_soft_steady".into(),
        }
    } else {
        EmotionSlotClassification {
            slot: "general",
            confidence: 0.65,
            heard_tag: "acoustic_neutral".into(),
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Full In-Process Voice Reference Ingest Pipeline
// ---------------------------------------------------------------------------

/// Optional Japanese-capable ASR backend for reference transcription.
pub enum IngestAsrBackend {
    SenseVoice(Arc<SenseVoiceOrt>),
    Generic(Arc<dyn AsrEngine>),
}

impl IngestAsrBackend {
    fn transcribe_ja(&self, samples_16k: &[f32]) -> Result<String> {
        match self {
            Self::SenseVoice(sv) => Ok(sv.transcribe(samples_16k, "ja", true)?.text.trim().to_string()),
            Self::Generic(asr) => Ok(asr.transcribe_pcm16k(samples_16k)?.trim().to_string()),
        }
    }
}

/// Optional local ONNX engines used by [`run_voice_ingest`].
/// Missing engines degrade gracefully to deterministic DSP fallbacks without crashing.
#[derive(Default)]
pub struct VoiceIngestEngines {
    pub vad: Option<Mutex<Box<dyn VadEngine>>>,
    pub speaker: Option<Arc<dyn SpeakerEmbedder>>,
    pub asr: Option<IngestAsrBackend>,
    pub ser: Option<Arc<dyn SpeechEmotionRecognizer>>,
}

impl VoiceIngestEngines {
    /// Opportunistically loads locally installed ONNX speech/SER models under `AppHome` / `project_root`.
    pub fn load_from_root(root: &Path) -> Self {
        let models = SpeechModels::default();
        let paths = NativeAsrPaths::from_env_or_base(root);
        let vad = models
            .vad_instance(&paths)
            .ok()
            .map(|v| Mutex::new(Box::new(v) as Box<dyn VadEngine>));
        let speaker = models
            .speaker(&paths)
            .ok()
            .map(|s| s as Arc<dyn SpeakerEmbedder>);
        let asr = if let Ok(sv) = models.sensevoice(&paths) {
            Some(IngestAsrBackend::SenseVoice(sv))
        } else if let Ok(q3) = models.qwen3_asr(&paths) {
            Some(IngestAsrBackend::Generic(q3 as Arc<dyn AsrEngine>))
        } else {
            None
        };
        let ser = models
            .emotion2vec(&paths)
            .ok()
            .map(|s| s as Arc<dyn SpeechEmotionRecognizer>);
        Self {
            vad,
            speaker,
            asr,
            ser,
        }
    }
}

/// Configuration for [`run_voice_ingest`].
#[derive(Debug, Clone)]
pub struct VoiceIngestConfig {
    pub preprocess: bool,
    pub target_emotion: Option<String>,
    pub cleanup: ReferenceCleanupConfig,
    pub slicing: SpeechSliceConfig,
    pub min_speaker_similarity: f32,
}

impl Default for VoiceIngestConfig {
    fn default() -> Self {
        Self {
            preprocess: true,
            target_emotion: None,
            cleanup: ReferenceCleanupConfig::default(),
            slicing: SpeechSliceConfig::default(),
            min_speaker_similarity: 0.52,
        }
    }
}

/// A processed, health-checked, speaker-verified, transcribed, emotion-classified reference clip.
#[derive(Debug, Clone, PartialEq)]
pub struct IngestedVoiceCandidate {
    pub emotion: String,
    pub audio: PathBuf,
    pub source: String,
    pub text: String,
    pub seconds: f32,
    pub heard_tag: String,
    pub reason: String,
    pub score: f32,
    pub health: ClipHealthReport,
    pub speaker_similarity: Option<f32>,
    pub secondary_audio: Option<PathBuf>,
    pub secondary_source: Option<String>,
    pub secondary_text: Option<String>,
}

/// Output summary of a full voice reference ingest batch.
#[derive(Debug, Clone)]
pub struct VoiceIngestReport {
    pub candidates: Vec<IngestedVoiceCandidate>,
    pub total_slices_inspected: usize,
    pub speaker_outliers_rejected: usize,
    pub used_vad: bool,
    pub used_speaker_filter: bool,
    pub used_asr: bool,
    pub used_ser: bool,
}

fn duration_suitability_score(seconds: f32) -> f32 {
    if (3.0..=10.0).contains(&seconds) {
        1.0
    } else if (2.0..3.0).contains(&seconds) || (10.0..=12.5).contains(&seconds) {
        0.80
    } else if (1.0..2.0).contains(&seconds) || (12.5..=16.0).contains(&seconds) {
        0.55
    } else {
        0.25
    }
}

fn write_mono_f32_as_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let pcm_i16: Vec<i16> = samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let wav = encode_wav_pcm16_mono(&pcm_i16, sample_rate);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, wav)?;
    Ok(())
}

struct RawIngestSlice {
    audio: PathBuf,
    source: String,
    seconds: f32,
    health: ClipHealthReport,
    pcm_16k: Vec<f32>,
    embedding: Option<Vec<f32>>,
    text: String,
    classification: EmotionSlotClassification,
}

/// Runs the complete pure-Rust in-process Voice Reference Preprocessing Pipeline:
/// decode -> VAD slice -> optional DSP cleanup -> health report -> CAM++ speaker consistency ->
/// SenseVoice/Qwen3-ASR transcription -> emotion2vec+ + prosody slot classification -> per-slot ranking.
pub fn run_voice_ingest<F>(
    inputs: &[PathBuf],
    work_dir: &Path,
    cfg: &VoiceIngestConfig,
    engines: &VoiceIngestEngines,
    mut on_progress: F,
) -> Result<VoiceIngestReport>
where
    F: FnMut(f32) -> bool,
{
    if inputs.is_empty() {
        bail!("no audio inputs provided for voice ingest");
    }
    std::fs::create_dir_all(work_dir)?;

    let target_emo = cfg
        .target_emotion
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let mut raw_slices: Vec<RawIngestSlice> = Vec::new();
    let mut slice_counter = 0usize;
    let total_inputs = inputs.len().max(1);

    for (file_idx, path) in inputs.iter().enumerate() {
        if !on_progress((file_idx as f32 / total_inputs as f32) * 0.78) {
            bail!("voice ingest cancelled");
        }
        let Ok((native_samples, native_sr)) = decode_audio_native_mono(path) else {
            continue;
        };
        if native_samples.is_empty() || native_sr == 0 {
            continue;
        }
        let source_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("clip_{file_idx}.wav"));

        let spans = match &engines.vad {
            Some(m) => {
                let mut vad_guard = m.lock();
                slice_speech_spans(&native_samples, native_sr, Some(vad_guard.as_mut()), cfg.slicing)
            }
            None => slice_speech_spans(&native_samples, native_sr, None, cfg.slicing),
        };
        let effective_spans = if spans.is_empty() {
            // Preserve short or quiet user file so health diagnostics can explicitly inspect & flag it.
            vec![SpeechSliceSpan {
                start_sample: 0,
                end_sample: native_samples.len(),
            }]
        } else {
            spans
        };

        let is_wav = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
        let total_segs = effective_spans.len().max(1);
        let multi_slice = effective_spans.len() > 1;
        for (seg_idx, span) in effective_spans.into_iter().enumerate() {
            let file_base = file_idx as f32 / total_inputs as f32;
            let seg_frac = (seg_idx as f32 / total_segs as f32) / total_inputs as f32;
            if !on_progress(((file_base + seg_frac) * 0.78).clamp(0.0, 0.78)) {
                bail!("voice ingest cancelled");
            }
            let raw_seg = &native_samples[span.start_sample..span.end_sample];
            let seg_secs_raw = raw_seg.len() as f32 / native_sr as f32;
            if seg_secs_raw < 0.3 {
                continue;
            }

            let span_was_trimmed =
                span.start_sample > 0 || span.end_sample < native_samples.len();
            let (final_samples, final_sr, clip_path) =
                if cfg.preprocess || multi_slice || span_was_trimmed || !is_wav {
                    let resampled_44k =
                        resample_f32_mono(raw_seg, native_sr, VOICE_INGEST_STORAGE_SR);
                    let processed = if cfg.preprocess {
                        cleanup_reference_audio(&resampled_44k, VOICE_INGEST_STORAGE_SR, cfg.cleanup)
                    } else {
                        resampled_44k
                    };
                    if processed.is_empty() {
                        continue;
                    }
                    let out_path = work_dir.join(format!("slice_{slice_counter:04}.wav"));
                    write_mono_f32_as_wav_pcm16(&out_path, &processed, VOICE_INGEST_STORAGE_SR)?;
                    slice_counter += 1;
                    (processed, VOICE_INGEST_STORAGE_SR, out_path)
                } else {
                    (raw_seg.to_vec(), native_sr, path.clone())
                };

            let mut health = analyze_voice_clip_health(&final_samples, final_sr);
            // Preserve native sample-rate quality warning even after upsampling to 44.1 kHz.
            if native_sr < 16_000 && !health.has_issue(ClipHealthIssue::LowSampleRate) {
                health.sample_rate_hz = native_sr;
                health.sample_rate_quality = SampleRateQuality::Inadequate;
                health.issues.push(ClipHealthIssue::LowSampleRate);
                health.severity = ClipHealthSeverity::Error;
                health.quality_score = (health.quality_score - 0.45).max(0.0);
            }
            if health.has_issue(ClipHealthIssue::EmptyOrSilent) && multi_slice {
                continue;
            }

            let pcm_16k = resample_f32_mono(&final_samples, final_sr, VOICE_INGEST_MODEL_SR);
            let seconds = final_samples.len() as f32 / final_sr as f32;
            let embedding = engines
                .speaker
                .as_ref()
                .and_then(|spk| spk.embed_speaker(&pcm_16k).ok());
            let text = engines
                .asr
                .as_ref()
                .and_then(|asr| asr.transcribe_ja(&pcm_16k).ok())
                .unwrap_or_default();
            let ser_score = engines
                .ser
                .as_ref()
                .and_then(|ser| ser.recognize_emotion_pcm16k(&pcm_16k).ok());
            let prosody = extract_clip_acoustic_prosody(&pcm_16k);
            let classification = classify_emotion_slot(ser_score.as_ref(), &prosody);

            let label_src = if multi_slice {
                format!("{source_name}#{}", seg_idx + 1)
            } else {
                source_name.clone()
            };

            raw_slices.push(RawIngestSlice {
                audio: clip_path,
                source: label_src,
                seconds,
                health,
                pcm_16k,
                embedding,
                text,
                classification,
            });
        }
    }

    if !on_progress(0.80) {
        bail!("voice ingest cancelled");
    }

    let total_slices_inspected = raw_slices.len();
    if raw_slices.is_empty() {
        bail!("no valid speech slices extracted from input audio");
    }

    // Speaker consistency filtering across all extracted clips.
    let emb_list: Vec<Option<Vec<f32>>> = raw_slices.iter().map(|s| s.embedding.clone()).collect();
    let spk_consistency = evaluate_speaker_consistency(&emb_list, cfg.min_speaker_similarity);

    // Score and group surviving clips by emotion slot (or target_emotion if replacing one slot).
    let mut grouped: HashMap<String, Vec<IngestedVoiceCandidate>> = HashMap::new();
    for (idx, slice) in raw_slices.into_iter().enumerate() {
        if !spk_consistency.accepted[idx] {
            continue;
        }
        let spk_sim = spk_consistency.similarities[idx];
        let spk_term = spk_sim.unwrap_or(1.0).clamp(0.0, 1.0);
        let dur_term = duration_suitability_score(slice.seconds);
        let emo_conf = slice.classification.confidence.clamp(0.0, 1.0);
        let score = (0.45 * slice.health.quality_score
            + 0.25 * spk_term
            + 0.15 * dur_term
            + 0.15 * emo_conf)
            .clamp(0.0, 1.0);

        let slot = target_emo
            .clone()
            .unwrap_or_else(|| slice.classification.slot.to_string());

        let mut reasons = Vec::new();
        let issue_codes = slice.health.issue_codes();
        if !issue_codes.is_empty() {
            reasons.push(issue_codes);
        }
        if let Some(sim) = spk_sim {
            reasons.push(format!("spk={:.2}", sim));
        }
        reasons.push(format!("snr={:.1}dB", slice.health.snr_db));
        let _ = slice.pcm_16k;

        grouped
            .entry(slot.clone())
            .or_default()
            .push(IngestedVoiceCandidate {
                emotion: slot,
                audio: slice.audio,
                source: slice.source,
                text: slice.text,
                seconds: slice.seconds,
                heard_tag: slice.classification.heard_tag,
                reason: reasons.join(" "),
                score: (score * 1000.0).round() / 1000.0,
                health: slice.health,
                speaker_similarity: spk_sim,
                secondary_audio: None,
                secondary_source: None,
                secondary_text: None,
            });
    }

    // Rank within each emotion slot and attach best runner-up as secondary reference.
    let mut final_candidates = Vec::new();
    let slot_order: Vec<String> = if let Some(ref te) = target_emo {
        vec![te.clone()]
    } else {
        CANONICAL_EMOTION_SLOTS
            .iter()
            .map(|&s| s.to_string())
            .collect()
    };

    for slot in slot_order {
        if let Some(mut list) = grouped.remove(&slot) {
            list.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut primary = list.remove(0);
            if let Some(second) = list.into_iter().next() {
                primary.secondary_audio = Some(second.audio);
                primary.secondary_source = Some(second.source);
                primary.secondary_text = (!second.text.is_empty()).then_some(second.text);
            }
            final_candidates.push(primary);
        }
    }
    // Include any non-standard custom target slot if present.
    for (_, mut list) in grouped {
        list.sort_by(|a, b| b.score.total_cmp(&a.score));
        if let Some(primary) = list.into_iter().next() {
            final_candidates.push(primary);
        }
    }

    let _ = on_progress(1.0);
    Ok(VoiceIngestReport {
        candidates: final_candidates,
        total_slices_inspected,
        speaker_outliers_rejected: spk_consistency.rejected_count,
        used_vad: engines.vad.is_some(),
        used_speaker_filter: engines.speaker.is_some(),
        used_asr: engines.asr.is_some(),
        used_ser: engines.ser.is_some(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI as FPI;

    fn synth_voiced_clip(
        sr: u32,
        lead_ms: usize,
        speech_ms: usize,
        trail_ms: usize,
        amp: f32,
        freq_hz: f32,
        noise_amp: f32,
    ) -> Vec<f32> {
        let lead = (sr as usize * lead_ms) / 1000;
        let speech = (sr as usize * speech_ms) / 1000;
        let trail = (sr as usize * trail_ms) / 1000;
        let total = lead + speech + trail;
        let mut out = Vec::with_capacity(total);
        let mut state = 0x5EED_CAFE_1234_5678u64;
        for i in 0..total {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let white = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
            let sig = if i >= lead && i < lead + speech {
                let t = (i - lead) as f32 / sr as f32;
                let env = 0.72 + 0.28 * (2.0 * FPI * 3.8 * t).sin();
                amp * env
                    * (0.72 * (2.0 * FPI * freq_hz * t).sin()
                        + 0.28 * (2.0 * FPI * (freq_hz * 2.0) * t).sin())
            } else {
                0.0
            };
            out.push(sig + noise_amp * white);
        }
        out
    }

    #[test]
    fn dsp_cleanup_removes_dc_rumble_trims_silence_and_normalizes_without_clipping() {
        let sr = 44_100u32;
        // 2.0s leading silence + 3.5s quiet speech with DC offset + 35 Hz rumble + 2.0s trailing silence
        let mut raw = synth_voiced_clip(sr, 2_000, 3_500, 2_000, 0.03, 240.0, 0.0002);
        for (i, s) in raw.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s += 0.12 + 0.04 * (2.0 * FPI * 30.0 * t).sin();
        }
        let cleaned = cleanup_reference_audio(&raw, sr, ReferenceCleanupConfig::default());
        assert!(
            cleaned.len() < raw.len() * 7 / 10,
            "expected leading/trailing silence to be trimmed: {} vs {}",
            cleaned.len(),
            raw.len()
        );
        let mean = cleaned.iter().copied().sum::<f32>() / cleaned.len() as f32;
        assert!(mean.abs() < 0.01, "DC offset not removed: mean={mean}");
        let peak = cleaned.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(peak < 0.92, "cleaned peak exceeded -1 dBFS ceiling: {peak}");
        let rep = analyze_voice_clip_health(&cleaned, sr);
        assert_eq!(rep.clipped_samples, 0);
        assert!(
            rep.active_rms_dbfs >= -21.0 && rep.active_rms_dbfs <= -15.0,
            "expected active RMS near -18 dBFS: {:?}",
            rep
        );
        assert!(rep.leading_silence_ms <= 260, "{rep:?}");
    }

    #[test]
    fn long_recording_slices_into_clean_3_to_12s_clips_on_pause_boundaries() {
        let sr = 16_000u32;
        // Build a 22-second raw recording with 4 utterances separated by 700 ms pauses
        let mut long_audio = Vec::new();
        for k in 0..4 {
            let seg = synth_voiced_clip(sr, 0, 4_200, 700, 0.25, 220.0 + k as f32 * 25.0, 0.0002);
            long_audio.extend(seg);
        }
        let spans = slice_speech_spans(&long_audio, sr, None, SpeechSliceConfig::default());
        assert_eq!(spans.len(), 4, "expected 4 cleanly sliced clips, got {:?}", spans);
        for sp in &spans {
            let secs = (sp.end_sample - sp.start_sample) as f32 / sr as f32;
            assert!(
                (3.0..=12.0).contains(&secs),
                "slice duration out of 3.0..=12.0s range: {secs:.2}s"
            );
        }
    }

    #[test]
    fn speaker_consistency_rejects_npc_outlier_from_dominant_speaker_cluster() {
        // 3 clips from target speaker A + 1 outlier clip from NPC speaker B
        let embs = vec![
            Some(vec![1.0, 0.05, 0.0, 0.0]),
            Some(vec![0.98, 0.12, 0.02, 0.0]),
            Some(vec![0.0, 0.05, 1.0, 0.1]), // NPC outlier
            Some(vec![0.99, -0.04, 0.01, 0.0]),
        ];
        let res = evaluate_speaker_consistency(&embs, 0.55);
        assert_eq!(res.rejected_count, 1);
        assert_eq!(res.accepted, vec![true, true, false, true]);
        assert!(res.similarities[0].unwrap() > 0.95);
        assert!(res.similarities[2].unwrap() < 0.20);
    }

    #[test]
    fn full_voice_ingest_rejects_outliers_transcribes_and_maps_real_emotions_without_modulo_stub() {
        struct MockEmbedder;
        impl SpeakerEmbedder for MockEmbedder {
            fn embed_speaker(&self, samples_16k: &[f32]) -> Result<Vec<f32>> {
                // Distinguish clips by peak pitch (high-freq NPC at 410 Hz vs target speaker <= 320 Hz).
                let p = extract_clip_acoustic_prosody(samples_16k);
                if p.pitch_hz.is_some_and(|hz| hz > 360.0) {
                    Ok(vec![0.0, 1.0, 0.0, 0.0]) // NPC outlier
                } else {
                    Ok(vec![1.0, 0.0, 0.0, 0.0]) // Target speaker
                }
            }
        }

        struct MockAsr;
        impl AsrEngine for MockAsr {
            fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
                Ok("ohayou".into())
            }
        }

        struct MockSer;
        impl SpeechEmotionRecognizer for MockSer {
            fn recognize_emotion_pcm16k(&self, samples_16k: &[f32]) -> Result<VocalEmotionScore> {
                let p = extract_clip_acoustic_prosody(samples_16k);
                let mut scores = [0.0f32; 9];
                if p.pitch_hz.is_some_and(|hz| hz >= 270.0) {
                    // Index 3 = happy
                    scores[3] = 0.88;
                    scores[4] = 0.12;
                    Ok(VocalEmotionScore {
                        label: "happy",
                        confidence: 0.88,
                        scores,
                    })
                } else if p.pitch_hz.is_some_and(|hz| hz <= 185.0) {
                    // Index 6 = sad
                    scores[6] = 0.86;
                    scores[4] = 0.14;
                    Ok(VocalEmotionScore {
                        label: "sad",
                        confidence: 0.86,
                        scores,
                    })
                } else {
                    // Index 4 = neutral
                    scores[4] = 0.90;
                    scores[3] = 0.10;
                    Ok(VocalEmotionScore {
                        label: "neutral",
                        confidence: 0.90,
                        scores,
                    })
                }
            }
        }

        let tmp = std::env::temp_dir().join(format!("wife_voice_ingest_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let work = tmp.join("scratch");

        // Create 4 WAV inputs: 3 target speaker (neutral 220 Hz, sad 160 Hz, happy 300 Hz) + 1 NPC (410 Hz).
        // Notice their order does NOT match VOICES[0..4] (which would be general, languid, happy, excited).
        let specs = [
            ("clip_0_sad.wav", 160.0f32),
            ("clip_1_happy.wav", 300.0f32),
            ("clip_2_npc.wav", 410.0f32),
            ("clip_3_neutral.wav", 220.0f32),
        ];
        let mut inputs = Vec::new();
        for (name, hz) in specs {
            let p = tmp.join(name);
            let audio = synth_voiced_clip(24_000, 150, 3_600, 150, 0.25, hz, 0.0002);
            write_mono_f32_as_wav_pcm16(&p, &audio, 24_000).unwrap();
            inputs.push(p);
        }

        let engines = VoiceIngestEngines {
            vad: None,
            speaker: Some(Arc::new(MockEmbedder)),
            asr: Some(IngestAsrBackend::Generic(Arc::new(MockAsr))),
            ser: Some(Arc::new(MockSer)),
        };
        let report = run_voice_ingest(&inputs, &work, &VoiceIngestConfig::default(), &engines, |_| true)
            .expect("voice ingest succeeds");

        assert_eq!(report.total_slices_inspected, 4);
        assert_eq!(report.speaker_outliers_rejected, 1);
        assert_eq!(report.candidates.len(), 3);

        // Verify real SER-driven emotion slots (ZERO `idx % 16` fake labels!) and real ASR text!
        let by_source: HashMap<&str, &IngestedVoiceCandidate> = report
            .candidates
            .iter()
            .map(|c| (c.source.as_str(), c))
            .collect();
        assert_eq!(by_source["clip_0_sad.wav"].emotion, "sad");
        assert_eq!(by_source["clip_1_happy.wav"].emotion, "happy");
        assert_eq!(by_source["clip_3_neutral.wav"].emotion, "general");
        assert!(!by_source.contains_key("clip_2_npc.wav"));

        for c in &report.candidates {
            assert_eq!(c.text, "ohayou");
            assert!(c.score > 0.75, "expected high composite score: {c:?}");
            assert_eq!(c.health.severity, ClipHealthSeverity::Clean);
            assert!(c.speaker_similarity.unwrap() > 0.99);
            assert!(c.audio.is_file());
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn voice_ingest_materializes_trimmed_single_slice_checks_cancel_per_slice_and_guards_low_sr() {
        // 1. Guarded high-pass never panics on malformed very-low sample rate (< 32 Hz)
        let mut tiny = vec![0.1f32; 32];
        apply_butterworth_highpass(&mut tiny, 8, 70.0);
        assert!(tiny.iter().all(|v| v.is_finite()));

        let tmp = std::env::temp_dir().join(format!(
            "wife_voice_ingest_trim_cancel_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let work = tmp.join("scratch");

        // 2. preprocess = false on a single WAV with heavy leading/trailing silence trimmed by VAD
        //    must materialize a trimmed PCM16 WAV inside `work_dir` (never return raw untrimmed path)
        let src_wav = tmp.join("padded_single.wav");
        let padded = synth_voiced_clip(24_000, 2_000, 3_600, 2_000, 0.25, 230.0, 0.0001);
        write_mono_f32_as_wav_pcm16(&src_wav, &padded, 24_000).unwrap();

        let cfg = VoiceIngestConfig {
            preprocess: false,
            ..VoiceIngestConfig::default()
        };
        let rep = run_voice_ingest(
            &[src_wav.clone()],
            &work,
            &cfg,
            &VoiceIngestEngines::default(),
            |_| true,
        )
        .expect("single trimmed clip succeeds");
        assert_eq!(rep.candidates.len(), 1);
        assert_ne!(
            rep.candidates[0].audio, src_wav,
            "VAD-trimmed single slice must materialize trimmed WAV in work_dir"
        );
        assert!(rep.candidates[0].audio.starts_with(&work));
        assert!(rep.candidates[0].seconds < 5.5);

        // 3. Per-slice progress cancellation aborts inside a single multi-slice long file
        let long_wav = tmp.join("long_multi.wav");
        let mut long_audio = Vec::new();
        for k in 0..4 {
            long_audio.extend(synth_voiced_clip(
                16_000,
                0,
                4_000,
                700,
                0.25,
                220.0 + k as f32 * 20.0,
                0.0001,
            ));
        }
        write_mono_f32_as_wav_pcm16(&long_wav, &long_audio, 16_000).unwrap();
        let mut progress_calls = 0usize;
        let cancelled = run_voice_ingest(
            &[long_wav],
            &work,
            &VoiceIngestConfig::default(),
            &VoiceIngestEngines::default(),
            |_| {
                progress_calls += 1;
                progress_calls < 3 // abort on slice #2 inside single file!
            },
        );
        assert!(cancelled.is_err());
        assert_eq!(progress_calls, 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
