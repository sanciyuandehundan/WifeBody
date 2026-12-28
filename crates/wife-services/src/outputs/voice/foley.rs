//! Physical contact and spatial action foley, recorded/fine-tuned oral asset pool loading, and voice-synchronized mixing.
//!
//! Strict oral-foley rule: **never synthesize oral foley with filtered white noise**.
//! All oral/breath/moan actions (kiss, deep kiss, ear lick, ear bite, puff, swallow, lip smack, pant, soft moan)
//! load real recordings or ZONOS3-Mini / fine-tuned LoRA slices strictly from tier-isolated `voice_dir/{lora_oral,foley}/`,
//! global `{lora_oral,oral,.}/`, and physical breath pool `neural/` (`t1_sleep/`, `t2_soft/`, `t3_nsfw/`).
//! Missing assets silently return an empty slice; never fall back to white-noise oral synthesis.

use crate::outputs::voice::binaural_physics::{apply_biquads, interp_linear, randn_vec, resample_linear, Biquad};
use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Three-tier SFX intimacy levels (Wave 16B hard directory isolation and acoustic shaping anchors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SfxTier {
    SleepSoothing,
    SoftIntimate,
    ArousedNsfw,
}

/// Context snapshot used by `SfxTier::resolve` to pick the active interaction tier.
#[derive(Debug, Clone, Copy, Default)]
pub struct TierContext<'a> {
    pub head: &'a str,
    pub hand_action: &'a str,
    pub oral: &'a str,
    pub contact: &'a str,
    pub voice: &'a str,
    pub emotion: &'a str,
    pub sleep_mode: bool,
}

impl SfxTier {
    pub fn resolve(ctx: &TierContext<'_>) -> Self {
        let emo = ctx.emotion.trim().to_ascii_lowercase();
        let voice = ctx.voice.trim().to_ascii_lowercase();
        let head = ctx.head.trim().to_ascii_lowercase();
        let hand_action = ctx.hand_action.trim().to_ascii_lowercase();
        let oral = ctx.oral.trim().to_ascii_lowercase();

        let is_aroused = voice == "aroused"
            || matches!(
                emo.as_str(),
                "aroused" | "desirous" | "lust" | "nsfw" | "ecstatic" | "passionate"
            )
            || matches!(
                oral.as_str(),
                "deep_kiss" | "ear_lick" | "ear_bite" | "pant" | "soft_moan"
            );
        if is_aroused {
            return Self::ArousedNsfw;
        }

        let is_sleep_emotion = matches!(
            emo.as_str(),
            "sleep" | "sleepy" | "drowsy" | "calm" | "soothing" | "bedtime" | "lullaby" | "peaceful"
        );
        let is_sleep_posture = matches!(
            head.as_str(),
            "lie_beside" | "far_lie" | "ear" | "chest_hug" | "lap_pillow" | "embrace_back"
        ) && (oral.is_empty() || oral == "none")
            && (voice == "whisper" || matches!(hand_action.as_str(), "cup_ear" | "headpat"));
        if ctx.sleep_mode || is_sleep_emotion || is_sleep_posture {
            return Self::SleepSoothing;
        }

        Self::SoftIntimate
    }

    pub const fn dir_tag(self) -> &'static str {
        match self {
            Self::SleepSoothing => "t1_sleep",
            Self::SoftIntimate => "t2_soft",
            Self::ArousedNsfw => "t3_nsfw",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "t1_sleep" | "sleep" | "sleep_soothing" => Self::SleepSoothing,
            "t3_nsfw" | "nsfw" | "aroused" | "aroused_nsfw" => Self::ArousedNsfw,
            _ => Self::SoftIntimate,
        }
    }
}

fn is_breath_or_cloth_kind(kind: &str) -> bool {
    matches!(
        kind,
        "puff" | "puff_subtle" | "inhale" | "breath" | "cloth" | "rustle"
    )
}

fn is_aroused_oral_kind(kind: &str) -> bool {
    matches!(
        kind,
        "deep_kiss" | "ear_lick" | "ear_bite" | "pant" | "soft_moan" | "moan_soft" | "puff_intimate"
    )
}

/// Loads a WAV file (16/24/32-bit PCM, 32-bit IEEE Float, and `WAVE_FORMAT_EXTENSIBLE`)
/// as normalized mono `f64`, linearly resampling to `target_sr` when sample rates differ.
pub fn load_wav_mono(path: &Path, target_sr: u32) -> Result<Vec<f64>> {
    let raw = std::fs::read(path).with_context(|| {
        let p = path.display().to_string();
        wife_i18n::his().fmt_error_svc_foley_read_wav(&p).into_string()
    })?;
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        let p = path.display().to_string();
        bail!("{}", wife_i18n::his().fmt_error_svc_foley_bad_wav_header(&p));
    }
    let mut pos = 12usize;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= raw.len() {
        let id = &raw[pos..pos + 4];
        let size =
            u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        pos += 8;
        if id == b"data" {
            let end = pos.saturating_add(size).min(raw.len());
            data_slice = Some(&raw[pos..end]);
            if sample_rate != 0 {
                break;
            }
            pos = pos.saturating_add(size).saturating_add(size & 1);
            continue;
        }
        if pos + size > raw.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            audio_format = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
            channels = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]);
            sample_rate =
                u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([raw[pos + 14], raw[pos + 15]]);
            if audio_format == 0xFFFE && size >= 40 {
                audio_format = u16::from_le_bytes([raw[pos + 24], raw[pos + 25]]);
            }
            if data_slice.is_some() {
                break;
            }
        }
        pos = pos.saturating_add(size).saturating_add(size & 1);
    }

    if channels == 0 || sample_rate == 0 {
        let p = path.display().to_string();
        bail!("{}", wife_i18n::his().fmt_error_svc_foley_no_fmt(&p));
    }
    let bytes_per_sample = match (audio_format, bits_per_sample) {
        (1, 16) => 2usize,
        (1, 24) => 3usize,
        (1, 32) | (3, 32) => 4usize,
        _ => {
            let bits = bits_per_sample.to_string();
            let fmt = audio_format.to_string();
            let p = path.display().to_string();
            bail!("{}", wife_i18n::his().fmt_error_svc_foley_bad_fmt(&bits, &fmt, &p));
        }
    };
    let data = data_slice.with_context(|| {
        wife_i18n::his()
            .error(wife_i18n::ErrKey::ErrorSvcFoleyNoData)
            .into_string()
    })?;
    let frame_bytes = (channels as usize) * bytes_per_sample;
    let frames = data.len() / frame_bytes;
    if frames == 0 {
        let p = path.display().to_string();
        bail!("{}", wife_i18n::his().fmt_error_svc_foley_empty_wav(&p));
    }
    let ch_f = channels as f64;
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0;
        let base = f * frame_bytes;
        for c in 0..channels as usize {
            let off = base + c * bytes_per_sample;
            let s = match (audio_format, bits_per_sample) {
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f64 / 32768.0,
                (1, 24) => {
                    let sign = if data[off + 2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign]) as f64
                        / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                        as f64
                        / 2_147_483_648.0
                }
                (3, 32) => {
                    let v = f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]) as f64;
                    if v.is_finite() { v } else { 0.0 }
                }
                _ => unreachable!(),
            };
            sum += s;
        }
        mono.push(sum / ch_f);
    }
    Ok(if sample_rate != target_sr {
        resample_linear(&mono, sample_rate, target_sr)
    } else {
        mono
    })
}

/// Local WAV foley cache pool (tier-isolated `lora_oral/`, `oral/`, root, physical `neural/`, and character `voice_dir/lora_oral/`, `voice_dir/foley/`, with non-repeating shuffle-bag sampling).
#[derive(Default)]
pub struct FoleyAssetPool {
    root: Option<PathBuf>,
    cache: Mutex<HashMap<(PathBuf, String, u32), Arc<Vec<Vec<f64>>>>>,
    bags: Mutex<HashMap<(PathBuf, String), Vec<usize>>>,
    last_picked: Mutex<HashMap<(PathBuf, String), usize>>,
}

impl Clone for FoleyAssetPool {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            cache: Mutex::new(self.cache.lock().clone()),
            bags: Mutex::new(HashMap::new()),
            last_picked: Mutex::new(HashMap::new()),
        }
    }
}

impl FoleyAssetPool {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        Self {
            root: Some(root.into()),
            cache: Mutex::new(HashMap::new()),
            bags: Mutex::new(HashMap::new()),
            last_picked: Mutex::new(HashMap::new()),
        }
    }

    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    pub fn pool_in_dir(&self, dir: &Path, kind: &str, sr: u32) -> Arc<Vec<Vec<f64>>> {
        let key = (dir.to_path_buf(), kind.to_string(), sr);
        if let Some(hit) = self.cache.lock().get(&key) {
            return Arc::clone(hit);
        }
        let mut paths = collect_matching_wavs(dir, &format!("{kind}_"));
        let exact = dir.join(format!("{kind}.wav"));
        if exact.is_file() {
            paths.push(exact);
        }
        paths.sort();
        paths.dedup();
        let clips: Vec<Vec<f64>> = paths
            .into_iter()
            .filter_map(|p| load_wav_mono(&p, sr).ok())
            .filter(|pcm| usable_oral_take(pcm, sr, kind))
            .collect();
        let arc = Arc::new(clips);
        self.cache.lock().insert(key, Arc::clone(&arc));
        arc
    }

    pub fn pool(&self, sub_dir: &str, kind: &str, sr: u32) -> Arc<Vec<Vec<f64>>> {
        let Some(root) = &self.root else {
            return Arc::new(Vec::new());
        };
        let dir = if sub_dir.is_empty() {
            root.clone()
        } else {
            root.join(sub_dir)
        };
        self.pool_in_dir(&dir, kind, sr)
    }

    /// Draw a variant from the specified directory pool using a non-repeating shuffle-bag
    /// (cycles all 4-6+ variants without consecutive repeats, plus subtle acoustic variation).
    pub fn pick_dedup(&self, req: &FoleyPickRequest<'_>, rng: &mut StdRng) -> Option<Vec<f64>> {
        let FoleyPickRequest {
            dir,
            kind,
            sr,
            speed,
            gain,
        } = *req;
        let pool = self.pool_in_dir(dir, kind, sr);
        if pool.is_empty() {
            return None;
        }
        let idx = if pool.len() == 1 {
            0
        } else {
            let key = (dir.to_path_buf(), kind.to_string());
            let mut bags = self.bags.lock();
            let bag = bags.entry(key.clone()).or_default();
            bag.retain(|&i| i < pool.len());
            if bag.is_empty() {
                *bag = (0..pool.len()).collect();
                bag.shuffle(rng);
                if let Some(&prev) = self.last_picked.lock().get(&key) {
                    if bag.last() == Some(&prev) {
                        let last_pos = bag.len() - 1;
                        bag.swap(0, last_pos);
                    }
                }
            }
            let chosen = bag.pop().unwrap_or(0);
            self.last_picked.lock().insert(key, chosen);
            chosen
        };
        let mut varied = resample_single_clip(&pool[idx], rng, speed, gain);
        // Subtle acoustic spectral tilt (+/-1.2 dB) so repeated takes remain organic.
        if sr >= 16_000 && varied.len() >= 64 {
            let tilt_db: f64 = rng.gen_range(-1.2..1.2);
            if tilt_db.abs() > 0.15 {
                let shelf = Biquad::highshelf(sr, 2800.0, tilt_db, 0.707);
                shelf.process_in_place(&mut varied);
            }
        }
        Some(varied)
    }

    /// Load recorded or fine-tuned oral slices with strict three-tier directory isolation:
    /// - `t1_sleep` (`SleepSoothing`): searches only `t1_sleep`, never `t2_soft` / `t3_nsfw`;
    /// - `t2_soft` (`SoftIntimate`): prefers `t2_soft`, breath/cloth may fall down to `t1_sleep`, never up to `t3_nsfw`;
    /// - `t3_nsfw` (`ArousedNsfw`): prefers `t3_nsfw`, falls down to `t2_soft` when absent.
    ///
    /// Character assets must be tiered; bundled SFX limit eligible tiers by category.
    pub fn load_oral_sample(
        &self,
        sr: u32,
        rng: &mut StdRng,
        kind: &str,
        tier: SfxTier,
        voice_dir: Option<&Path>,
    ) -> Option<Vec<f64>> {
        if tier != SfxTier::ArousedNsfw && is_aroused_oral_kind(kind) {
            return None;
        }
        let single = [kind];
        let mapped_kinds: &[&str] = match kind {
            "soft_moan" => &["soft_moan", "moan_soft"],
            "puff" => match tier {
                SfxTier::SleepSoothing => &["puff_subtle", "puff"],
                SfxTier::SoftIntimate => &["puff", "puff_subtle"],
                SfxTier::ArousedNsfw => &["puff_intimate", "puff"],
            },
            _ => &single,
        };

        let try_tier_tag = |tag: &str, rng: &mut StdRng| -> Option<Vec<f64>> {
            if let Some(vdir) = voice_dir {
                for sub in ["lora_oral", "foley"] {
                    let dir = vdir.join(sub).join(tag);
                    for &k in mapped_kinds {
                        if let Some(clip) = self.pick_dedup(
                            &FoleyPickRequest {
                                dir: &dir,
                                kind: k,
                                sr,
                                speed: 0.02,
                                gain: 1.05,
                            },
                            rng,
                        ) {
                            return Some(clip);
                        }
                    }
                }
            }
            if let Some(root) = &self.root {
                for dir in [
                    root.join("lora_oral").join(tag),
                    root.join("oral").join(tag),
                    root.join(tag),
                ] {
                    for &k in mapped_kinds {
                        if let Some(clip) = self.pick_dedup(
                            &FoleyPickRequest {
                                dir: &dir,
                                kind: k,
                                sr,
                                speed: 0.025,
                                gain: 1.05,
                            },
                            rng,
                        ) {
                            return Some(clip);
                        }
                    }
                }
            }
            None
        };

        // 1. Prefer the active tier's dedicated directory.
        if let Some(clip) = try_tier_tag(tier.dir_tag(), rng) {
            return Some(clip);
        }

        // 2. Hard-isolated fallback: step downward only, never upward.
        let lower = match tier {
            SfxTier::SleepSoothing => None,
            SfxTier::SoftIntimate => {
                // t2_soft allows only breath/cloth categories to fall back to t1_sleep.
                if is_breath_or_cloth_kind(kind) {
                    try_tier_tag(SfxTier::SleepSoothing.dir_tag(), rng)
                } else {
                    None
                }
            }
            SfxTier::ArousedNsfw if !is_aroused_oral_kind(kind) => try_tier_tag(SfxTier::SoftIntimate.dir_tag(), rng),
            SfxTier::ArousedNsfw => None,
        };
        if lower.is_some() {
            return lower;
        }
        let bundled = match kind {
            "kiss_cheek" | "kiss_ear" => kind,
            "kiss_lips" | "lip_smack" | "swallow" if tier != SfxTier::SleepSoothing => kind,
            _ => return None,
        };
        let oral_dir = self.root.as_ref()?.join("oral");
        self.pick_dedup(
            &FoleyPickRequest {
                dir: &oral_dir,
                kind: bundled,
                sr,
                speed: 0.025,
                gain: 1.05,
            },
            rng,
        )
    }
}

fn collect_matching_wavs(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.starts_with(prefix) && name.ends_with(".wav") {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    files
}

fn usable_oral_take(pcm: &[f64], sr: u32, kind: &str) -> bool {
    if pcm.is_empty() || !pcm.iter().all(|v| v.is_finite()) {
        return false;
    }
    let energy: f64 = pcm.iter().map(|v| v * v).sum();
    if energy <= 1e-12 {
        return false;
    }
    if kind == "puff" {
        let len = pcm.len() as f64;
        return len >= 0.45 * sr as f64 && len <= 2.6 * sr as f64;
    }
    if kind == "kiss_ear" {
        let width = (0.030 * sr as f64).round() as usize;
        if pcm.len() <= width {
            return false;
        }
        let mut pref = Vec::with_capacity(pcm.len() + 1);
        pref.push(0.0);
        let mut acc = 0.0;
        for &v in pcm {
            acc += v * v;
            pref.push(acc);
        }
        let total = *pref.last().unwrap_or(&0.0);
        let max_win = (0..=pcm.len() - width)
            .map(|i| pref[i + width] - pref[i])
            .fold(0.0f64, f64::max);
        return max_win < 0.92 * total;
    }
    true
}

// -- DSP helpers (only for physical footsteps/cloth/mattress/bone-conduction envelopes) --

fn band(x: &[f64], sr: u32, lo: f64, hi: f64, order: usize) -> Vec<f64> {
    let mut filters = Vec::with_capacity(order * 2);
    for _ in 0..order {
        filters.push(Biquad::highpass(sr, lo, 0.70710678));
        filters.push(Biquad::lowpass(sr, hi, 0.70710678));
    }
    apply_biquads(x, &filters)
}

#[inline]
fn ease(x: f64) -> f64 {
    let u = x.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn envelope(t: f64, start: f64, rise: f64, fall: f64) -> f64 {
    ease((t - start) / rise.max(1e-6)) * ease((start + rise + fall - t) / fall.max(1e-6))
}

fn drift(t: &[f64], rng: &mut StdRng, spacing: f64, low: f64, high: f64) -> Vec<f64> {
    if t.is_empty() {
        return Vec::new();
    }
    let t_end = *t.last().unwrap();
    let n_seg = ((t_end / (0.55 * spacing).max(1e-6)) as usize) + 3;
    let mut knots = Vec::with_capacity(n_seg + 1);
    knots.push(0.0);
    let mut acc = 0.0;
    for _ in 0..n_seg {
        acc += rng.gen_range(0.55..1.45) * spacing;
        knots.push(acc);
    }
    let count = knots.partition_point(|&k| k <= t_end) + 1;
    let count = count.min(knots.len()).max(2);
    let values: Vec<f64> = (0..count + 1).map(|_| rng.gen_range(low..high)).collect();
    let idx_f: Vec<f64> = (0..count).map(|i| i as f64).collect();
    t.iter()
        .map(|&tv| {
            let phase = interp_linear(&knots[..count], &idx_f, tv);
            let i = (phase.floor() as usize).min(count - 1);
            let frac = phase - (i as f64);
            values[i] + (values[i + 1] - values[i]) * ease(frac)
        })
        .collect()
}

fn unit_rms(x: &[f64]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64)
        .sqrt()
        .max(1e-9);
    x.iter().map(|&v| v / rms).collect()
}

fn peak1(mut x: Vec<f64>, sr: u32, edge: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return x;
    }
    let fade = (n / 2).min((sr as f64 * edge) as usize);
    if fade > 1 {
        for i in 0..fade {
            let r = (i as f64) / ((fade - 1) as f64);
            x[i] *= r;
            x[n - 1 - i] *= r;
        }
    }
    let pk = x.iter().fold(0.0f64, |m, &v| m.max(v.abs())).max(1e-9);
    for v in &mut x {
        *v /= pk;
    }
    x
}

fn apply_edges(x: &[f64], sr: u32, rise: f64, fall: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let t_end = (n - 1) as f64 / sr as f64;
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let t = i as f64 / sr as f64;
            v * ease(t / rise.max(1e-6)) * ease((t_end - t) / fall.max(1e-6))
        })
        .collect()
}

fn fit_len(mut x: Vec<f64>, n: usize) -> Vec<f64> {
    x.resize(n, 0.0);
    x
}

fn resample_single_clip(clip: &[f64], rng: &mut StdRng, speed: f64, gain: f64) -> Vec<f64> {
    if clip.len() < 2 {
        return clip.to_vec();
    }
    let step = if speed > 0.0 {
        rng.gen_range((1.0 - speed)..(1.0 + speed))
    } else {
        1.0
    };
    let g = if (gain - 1.0).abs() > 1e-6 {
        rng.gen_range((1.0 / gain)..gain)
    } else {
        1.0
    };
    let max_pos = (clip.len() - 1) as f64;
    let out_len = ((max_pos / step).ceil() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    let mut pos = 0.0;
    while pos < max_pos {
        let i = (pos.floor() as usize).min(clip.len() - 2);
        let frac = pos - i as f64;
        out.push(g * (clip[i] + (clip[i + 1] - clip[i]) * frac));
        pos += step;
    }
    out
}

fn take_from_pool(pool: &[Vec<f64>], rng: &mut StdRng, speed: f64, gain: f64) -> Vec<f64> {
    let clip = &pool[rng.gen_range(0..pool.len())];
    resample_single_clip(clip, rng, speed, gain)
}

fn material_clip(
    assets: &FoleyAssetPool,
    sr: u32,
    rng: &mut StdRng,
    kind: &str,
    n: usize,
) -> Option<Vec<f64>> {
    let Some(root) = assets.root() else {
        return None;
    };
    let neural_dir = root.join("neural");
    let x = assets.pick_dedup(
        &FoleyPickRequest {
            dir: &neural_dir,
            kind,
            sr,
            speed: 0.03,
            gain: 1.12,
        },
        rng,
    )?;
    let slack = x.len().saturating_sub(n);
    let start = (rng.gen_range(0.1..0.4) * slack as f64) as usize;
    let end = (start + n).min(x.len());
    Some(fit_len(apply_edges(&x[start..end], sr, 0.040, 0.055), n))
}

/// Cosine start/end softening envelope (removes DC offset first, then applies half-cosine fades to eliminate loop-seam clicks).
fn apply_cosine_edges(x: &[f64], sr: u32, rise: f64, fall: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = x.iter().copied().sum::<f64>() / n as f64;
    let rise_n = ((rise.max(0.0) * sr as f64).round() as usize).min(n / 2);
    let fall_n = ((fall.max(0.0) * sr as f64).round() as usize).min(n / 2);
    let mut out = Vec::with_capacity(n);
    for (i, &v) in x.iter().enumerate() {
        let mut w = 1.0f64;
        if rise_n > 1 && i < rise_n {
            let u = i as f64 / (rise_n - 1) as f64;
            w *= 0.5 * (1.0 - (PI * u).cos());
        } else if rise_n == 1 && i == 0 {
            w = 0.0;
        }
        let rem = n - 1 - i;
        if fall_n > 1 && rem < fall_n {
            let u = rem as f64 / (fall_n - 1) as f64;
            w *= 0.5 * (1.0 - (PI * u).cos());
        } else if fall_n == 1 && rem == 0 {
            w = 0.0;
        }
        out.push((v - mean) * w);
    }
    out
}

fn breath_take(pool: &[Vec<f64>], sr: u32, rng: &mut StdRng, seconds: f64) -> Vec<f64> {
    let n = (seconds * sr as f64).round().max(1.0) as usize;
    let raw = take_from_pool(pool, rng, 0.035, 1.12);
    let clipped = &raw[..raw.len().min(n)];
    fit_len(apply_cosine_edges(clipped, sr, 0.035, 0.070), n)
}

// -- Physical movement and body-contact foley (footsteps, cloth, sofa/mattress, heartbeat, headpat bone conduction, caress) --

/// Wooden-floor footstep: heel impact -> wood modal resonance -> forefoot roll and light scuff.
pub fn footstep(sr: u32, rng: &mut StdRng, weight: f64) -> Vec<f64> {
    let n = (sr as f64 * 0.28).round().max(16.0) as usize;
    let board_n = (sr as f64 * 0.055).round().min(n as f64) as usize;
    let mut board = vec![0.0; board_n];
    for (lo, hi, g) in [
        (65.0, 89.0, 0.43),
        (95.0, 129.0, 0.58),
        (138.0, 173.0, 0.34),
        (183.0, 220.0, 0.18),
    ] {
        let f = rng.gen_range(lo..hi);
        let tau = rng.gen_range(0.006..0.014);
        for (i, b) in board.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            *b += g * (2.0 * PI * f * t).sin() * (-t / tau).exp();
        }
    }
    let heel_tau = rng.gen_range(0.002..0.0035);
    let noise = randn_vec(rng, n);
    let impact = unit_rms(&band(&noise, sr, 200.0, 3600.0, 2));
    let roll = ((sr as f64 * 0.012).round() as usize) % n;
    let mut x = vec![0.0; n];
    for i in 0..n {
        let t = i as f64 / sr as f64;
        let heel = ease(t / 0.00045) * (-t / heel_tau).exp() * ease((0.008 - t) / 0.002);
        x[i] = 0.67 * impact[(i + roll) % n] * heel;
    }
    let load = unit_rms(&band(&noise, sr, 65.0, 220.0, 2));
    for i in 0..board_n {
        let t = i as f64 / sr as f64;
        x[i] += (0.69 * load[i] * (-t / 0.012).exp() + board[i])
            * ease(t / 0.005)
            * ease((0.055 - t) / 0.012);
    }
    let toe_at = rng.gen_range(0.040..0.066);
    let scuff = rng.gen_range(0.039..0.062);
    let toe_band = unit_rms(&band(&noise, sr, 200.0, 2200.0, 2));
    let scuff_band = unit_rms(&band(&noise, sr, 1000.0, 4500.0, 2));
    for i in 0..n {
        let t = i as f64 / sr as f64;
        x[i] += 0.21 * toe_band[i] * envelope(t, toe_at, 0.003, 0.012);
        x[i] += 0.080 * scuff_band[i] * envelope(t, toe_at + 0.012, 0.004, scuff);
    }
    let scale = weight * rng.gen_range(0.83..1.07);
    peak1(x, sr, 0.0005).into_iter().map(|v| v * scale).collect()
}

pub fn rustle(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    assets: &FoleyAssetPool,
    procedural: bool,
) -> Vec<f64> {
    let n = ((seconds * sr as f64).round() as usize).max(16);
    if !procedural {
        if let Some(s) = material_clip(assets, sr, rng, "cloth", n) {
            return s;
        }
    }
    let t: Vec<f64> = (0..n).map(|i| i as f64 / sr as f64).collect();
    let noise = randn_vec(rng, n);
    let mut env = vec![0.0; n];
    let extra = rng.gen_range(1..5);
    let mut starts = vec![0.0];
    for _ in 0..extra {
        starts.push(rng.gen_range(0.07..0.91) * seconds);
    }
    starts.sort_by(|a, b| a.total_cmp(b));
    for st in starts {
        let width = rng.gen_range(0.12f64..0.38f64).min((seconds - st).max(0.02));
        let rise = width * rng.gen_range(0.26..0.58);
        let g = rng.gen_range(0.35..0.90);
        for i in 0..n {
            env[i] += g * envelope(t[i], st, rise, width - rise);
        }
    }
    let aperture = drift(&t, rng, 0.21, 0.0, 1.0);
    let fabric = band(&noise, sr, 140.0, 1080.0, 2);
    let f0 = apply_biquads(&fabric, &[Biquad::bandpass(sr, 310.0, 0.9)]);
    let f1 = apply_biquads(&fabric, &[Biquad::bandpass(sr, 620.0, 0.9)]);
    let f2 = apply_biquads(&fabric, &[Biquad::bandpass(sr, 930.0, 0.9)]);
    let grain = band(&noise, sr, 820.0, 1780.0, 2);
    let out: Vec<f64> = (0..n)
        .map(|i| {
            let a = aperture[i];
            let folds = f0[i] * (1.0 - (2.0 * a).abs()).max(0.0)
                + f1[i] * (1.0 - (2.0 * a - 1.0).abs()).max(0.0)
                + f2[i] * (1.0 - (2.0 * a - 2.0).abs()).max(0.0);
            env[i]
                * ease((seconds - t[i]) / 0.040)
                * (0.83 * fabric[i] + 0.48 * folds + 0.11 * grain[i])
        })
        .collect();
    peak1(out, sr, 0.002)
}

pub fn seat(
    sr: u32,
    rng: &mut StdRng,
    up: bool,
    assets: &FoleyAssetPool,
    procedural: bool,
) -> Vec<f64> {
    let n = (sr as f64 * 0.75).round() as usize;
    let scale = if up { 0.72 } else { 1.0 };
    if !procedural {
        if let Some(s) = material_clip(assets, sr, rng, "cushion", n) {
            return s.into_iter().map(|v| v * scale).collect();
        }
    }
    let noise = randn_vec(rng, n);
    let start = rng.gen_range(0.03..0.08);
    let fall = rng.gen_range(0.34..0.49);
    let low = unit_rms(&band(&noise, sr, 45.0, 160.0, 2));
    let frame_n = unit_rms(&band(&noise, sr, 145.0, 400.0, 2));
    let mut x = vec![0.0; n];
    for i in 0..n {
        let t = i as f64 / sr as f64;
        let press = envelope(t, 0.0, if up { 0.13 } else { 0.086 }, fall);
        let frame = envelope(t, start + 0.04, 0.035, 0.20);
        x[i] = (if up { 0.48 } else { 0.66 }) * low[i] * press + 0.045 * frame_n[i] * frame;
    }
    let fabric = rustle(sr, rng, 0.55, assets, procedural);
    let at = (start * sr as f64).round() as usize;
    for (i, &f) in fabric.iter().enumerate() {
        if at + i < n {
            x[at + i] += 0.30 * f;
        }
    }
    peak1(x, sr, 0.002).into_iter().map(|v| v * scale).collect()
}

pub fn lean_in(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    assets: &FoleyAssetPool,
) -> (Vec<f64>, Vec<f64>) {
    let n = ((sr as f64 * seconds).round() as usize).max(16);
    let at = (rng.gen_range(0.19..0.26) * n as f64).round() as usize;
    let tail_s = (n.saturating_sub(at)) as f64 / sr as f64;
    if let Some(p) = material_clip(assets, sr, rng, "cushion", n) {
        let mut slide = vec![0.0; n];
        let cloth = rustle(sr, rng, tail_s, assets, false);
        for (i, &c) in cloth.iter().enumerate() {
            if at + i < n {
                slide[at + i] = c;
            }
        }
        return (p, slide);
    }
    let t: Vec<f64> = (0..n).map(|i| i as f64 / sr as f64).collect();
    let rise = rng.gen_range(0.15..0.25) * seconds;
    let fall = rng.gen_range(0.54..0.70) * seconds;
    let dr = drift(&t, rng, 0.22, 0.65, 1.0);
    let raw = band(&randn_vec(rng, n), sr, 45.0, 160.0, 2);
    let pressure: Vec<f64> = (0..n)
        .map(|i| raw[i] * envelope(t[i], 0.0, rise, fall) * dr[i])
        .collect();
    let mut slide = vec![0.0; n];
    let cloth = rustle(sr, rng, tail_s, assets, false);
    for (i, &c) in cloth.iter().enumerate() {
        if at + i < n {
            slide[at + i] = c;
        }
    }
    (peak1(pressure, sr, 0.002), slide)
}

fn chest_doublet(sr: u32, rng: &mut StdRng) -> Vec<f64> {
    let sep = rng.gen_range(0.26..0.32);
    let n = (0.48 * sr as f64).round() as usize;
    let mut out = vec![0.0; n];
    let specs = [
        (0usize, 0.133, 0.81),
        (
            (sep * sr as f64).round() as usize,
            0.097,
            rng.gen_range(0.42..0.58),
        ),
    ];
    for (at, length, gain) in specs {
        let m = (sr as f64 * length).round() as usize;
        let center = rng.gen_range(0.030..0.041);
        let width = rng.gen_range(0.0038..0.006) * length / 0.133;
        let tissue = unit_rms(&band(&randn_vec(rng, m), sr, 27.0, 155.0, 1));
        let mut pulse = vec![0.0; m];
        for i in 0..m {
            let t = i as f64 / sr as f64;
            let u = (t - center) / (width * (1.0 + ease((t - center) / 0.020)));
            let pressure = (1.0 - u * u) * (-0.5 * u * u).exp();
            pulse[i] = 0.53 * pressure + 0.38 * tissue[i] * envelope(t, 0.0, center, length - center);
        }
        let pulse = peak1(
            apply_biquads(&pulse, &[Biquad::lowpass(sr, 175.0, 0.70710678)]),
            sr,
            0.012,
        );
        for (i, &v) in pulse.iter().enumerate() {
            if at + i < n {
                out[at + i] += gain * v;
            }
        }
    }
    out
}

pub fn heartbeat(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    bpm: Option<f64>,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let n = (seconds * sr as f64).round() as usize;
    if n == 0 {
        return Vec::new();
    }
    let pool = assets.pool("oral", "heartbeat", sr);
    let rate = bpm.unwrap_or_else(|| rng.gen_range(54.7..55.2));
    let cycle = rng.gen_range(6.5..8.5);
    let phase = rng.gen_range(0.0..2.0 * PI);
    let drift_a = rng.gen_range(0.04..0.05);
    let breath_w = 2.0 * PI / cycle;
    let tissue = unit_rms(&band(&randn_vec(rng, n), sr, 26.0, 105.0, 1));
    let mut out: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / sr as f64;
            0.009 * tissue[i] * (1.0 + 0.22 * (breath_w * t + phase).sin())
        })
        .collect();
    let mut beat = 0.10;
    let mut order: Vec<usize> = Vec::new();
    let mut last: isize = -1;
    loop {
        let at = (beat * sr as f64).round() as usize;
        if at >= n {
            break;
        }
        let pulse = if !pool.is_empty() {
            if order.is_empty() {
                order = (0..pool.len()).collect();
                order.shuffle(rng);
                if order.len() > 1 && *order.last().unwrap() as isize == last {
                    let len = order.len();
                    order.swap(0, len - 1);
                }
            }
            let idx = order.pop().unwrap();
            last = idx as isize;
            take_from_pool(&pool[idx..idx + 1], rng, 0.025, 1.0)
        } else {
            chest_doublet(sr, rng)
        };
        let gain = (1.0 + 0.06 * (breath_w * beat + phase).sin()) * rng.gen_range(0.98..1.02);
        let width = pulse.len().min(n - at);
        for i in 0..width {
            out[at + i] += gain * pulse[i];
        }
        beat += 60.0 / (rate * (1.0 + drift_a * (breath_w * beat + phase).sin()));
    }
    apply_edges(&out, sr, 0.8, 1.0)
}

// -- Oral and near-ear breath asset routing (zero white-noise synthesis) --

/// Physical breath slice loader (hard-isolated by `SfxTier`, real/model cache assets only).
/// Typed request for `FoleyAssetPool::pick_dedup` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct FoleyPickRequest<'a> {
    pub dir: &'a Path,
    pub kind: &'a str,
    pub sr: u32,
    pub speed: f64,
    pub gain: f64,
}

/// Typed options for `breath` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct BreathRenderSpec {
    pub sr: u32,
    pub seconds: f64,
    pub inhale: bool,
    pub tier: SfxTier,
}

pub fn breath(
    spec: BreathRenderSpec,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    breath_with_voice_dir(spec, None, rng, assets)
}

fn breath_with_voice_dir(
    spec: BreathRenderSpec,
    voice_dir: Option<&Path>,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let BreathRenderSpec {
        sr,
        seconds,
        inhale,
        tier,
    } = spec;
    if inhale {
        if let Some(clip) = assets.load_oral_sample(sr, rng, "inhale", tier, voice_dir) {
            return breath_take(&[clip], sr, rng, seconds);
        }
        let pool = assets.pool("neural", "inhale", sr);
        if !pool.is_empty() {
            return breath_take(&pool, sr, rng, seconds);
        }
        return Vec::new();
    }
    if let Some(clip) = assets.load_oral_sample(sr, rng, "puff", tier, voice_dir) {
        return breath_take(&[clip], sr, rng, seconds);
    }
    let subtle = assets.pool("neural", "puff_subtle", sr);
    if !subtle.is_empty() {
        return breath_take(&subtle, sr, rng, seconds);
    }
    Vec::new()
}

/// Fetches a trimmed, faded, tier-shaped oral action sample for `SfxTier` (supports all 11 non-empty `oral` kinds).
pub fn oral_take(
    sr: u32,
    rng: &mut StdRng,
    kind: &str,
    tier: SfxTier,
    assets: &FoleyAssetPool,
) -> Option<Vec<f64>> {
    oral_take_with_voice_dir(
        &OralActionSpec {
            sr,
            kind,
            tier,
            voice_dir: None,
        },
        rng,
        assets,
    )
}

fn oral_take_with_voice_dir(
    spec: &OralActionSpec<'_>,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Option<Vec<f64>> {
    let raw = assets.load_oral_sample(spec.sr, rng, spec.kind, spec.tier, spec.voice_dir)?;
    Some(shape_oral_clip(&raw, spec, rng, assets))
}

struct OralActionSpec<'a> {
    sr: u32,
    kind: &'a str,
    tier: SfxTier,
    voice_dir: Option<&'a Path>,
}

fn shape_oral_clip(
    raw: &[f64],
    spec: &OralActionSpec<'_>,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let OralActionSpec {
        sr,
        kind,
        tier,
        voice_dir,
    } = *spec;
    let mut sample = if matches!(
        kind,
        "puff" | "puff_intimate" | "puff_subtle" | "soft_moan" | "moan_soft" | "pant"
    ) {
        apply_edges(raw, sr, 0.020, 0.050)
    } else {
        let default_secs = match kind {
            "kiss_cheek" => 0.14,
            "kiss_ear" => 0.24,
            "kiss_lips" => 0.28,
            "deep_kiss" => 0.72,
            "lip_smack" => 0.12,
            "swallow" => 0.36,
            "ear_lick" => 0.68,
            "ear_bite" => 0.52,
            _ => (raw.len() as f64 / sr as f64).clamp(0.10, 1.50),
        };
        let at = (sr as f64
            * rng.gen_range(0.0..if kind == "kiss_cheek" { 0.008 } else { 0.015 }))
        .round() as usize;
        let n = ((sr as f64 * default_secs).round() as usize).max(raw.len().min(sr as usize * 2));
        let take_len = n.saturating_sub(at).min(raw.len());
        let body = apply_edges(&raw[..take_len], sr, 0.008, 0.024);
        let mut buf = vec![0.0; at + body.len()];
        buf[at..at + body.len()].copy_from_slice(&body);

        if tier == SfxTier::ArousedNsfw && (kind.starts_with("kiss_") || kind == "deep_kiss") {
            let air_tail = assets
                .load_oral_sample(sr, rng, "contact_air", tier, voice_dir)
                .map(|clip| vec![clip])
                .unwrap_or_else(|| assets.pool("oral", "contact_air", sr).as_ref().clone());
            if !air_tail.is_empty() && !buf.is_empty() {
                let width = buf.len().min((sr as f64 * 0.10).round() as usize);
                let tail = breath_take(&air_tail, sr, rng, width as f64 / sr as f64);
                let off = buf.len() - width;
                for i in 0..width {
                    buf[off + i] += 0.025 * tail[i];
                }
            }
        }
        buf
    };

    // Wave 16B: enforce 4.0 kHz 2nd-order low-pass on sleep tier to tame HF sibilance and sharp breath transients.
    if tier == SfxTier::SleepSoothing && !sample.is_empty() && sr > 8200 {
        sample = apply_biquads(&sample, &[Biquad::lowpass(sr, 4000.0, 0.70710678)]);
    }

    let scale: f64 = match tier {
        SfxTier::SleepSoothing => 0.72,
        SfxTier::SoftIntimate => 0.85,
        SfxTier::ArousedNsfw => 1.0,
    };
    if (scale - 1.0).abs() > 1e-6 {
        for v in &mut sample {
            *v *= scale;
        }
    }
    sample
}

pub fn puff(
    sr: u32,
    rng: &mut StdRng,
    tier: SfxTier,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    if let Some(s) = oral_take(sr, rng, "puff", tier, assets) {
        return s;
    }
    if tier == SfxTier::ArousedNsfw {
        if let Some(s) = oral_take(sr, rng, "puff_intimate", tier, assets) {
            return s;
        }
    }
    if let Some(root) = assets.root() {
        let neural_dir = root.join("neural");
        if let Some(clip) = assets.pick_dedup(
            &FoleyPickRequest {
                dir: &neural_dir,
                kind: "puff_subtle",
                sr,
                speed: 0.0,
                gain: 1.035,
            },
            rng,
        ) {
            return shape_oral_clip(
                &clip,
                &OralActionSpec {
                    sr,
                    kind: "puff_subtle",
                    tier,
                    voice_dir: None,
                },
                rng,
                assets,
            );
        }
    }
    Vec::new()
}

pub fn kiss(
    sr: u32,
    rng: &mut StdRng,
    spot: &str,
    tier: SfxTier,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let kind = if spot == "deep" {
        "deep_kiss".to_string()
    } else {
        format!("kiss_{spot}")
    };
    oral_take(sr, rng, &kind, tier, assets).unwrap_or_default()
}

pub fn lip_smack(
    sr: u32,
    rng: &mut StdRng,
    tier: SfxTier,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    oral_take(sr, rng, "lip_smack", tier, assets).unwrap_or_default()
}

pub fn swallow(
    sr: u32,
    rng: &mut StdRng,
    tier: SfxTier,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    oral_take(sr, rng, "swallow", tier, assets).unwrap_or_default()
}

/// Deep-kiss foley: prefers standalone `t3_nsfw/deep_kiss_*`, `lora_oral/deep_kiss_*`, or `oral/deep_kiss_*` clips;
/// when only recorded `kiss_lips_*` and `lip_smack_*` exist, stitches those naturally with zero white-noise synthesis.
pub fn deep_kiss(
    sr: u32,
    rng: &mut StdRng,
    tier: SfxTier,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    deep_kiss_with_voice_dir(sr, rng, tier, None, assets)
}

fn deep_kiss_with_voice_dir(
    sr: u32,
    rng: &mut StdRng,
    tier: SfxTier,
    voice_dir: Option<&Path>,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    if let Some(direct) = oral_take_with_voice_dir(
        &OralActionSpec {
            sr,
            kind: "deep_kiss",
            tier,
            voice_dir,
        },
        rng,
        assets,
    ) {
        return direct;
    }
    let k1 = oral_take_with_voice_dir(
        &OralActionSpec {
            sr,
            kind: "kiss_lips",
            tier,
            voice_dir,
        },
        rng,
        assets,
    )
    .unwrap_or_default();
    if k1.is_empty() {
        return Vec::new();
    }
    let sm = oral_take_with_voice_dir(
        &OralActionSpec {
            sr,
            kind: "lip_smack",
            tier,
            voice_dir,
        },
        rng,
        assets,
    )
    .unwrap_or_default();
    let k2 = oral_take_with_voice_dir(
        &OralActionSpec {
            sr,
            kind: "kiss_lips",
            tier,
            voice_dir,
        },
        rng,
        assets,
    )
    .unwrap_or_default();
    let gap1 = (rng.gen_range(0.055..0.110) * sr as f64).round() as usize;
    let gap2 = if sm.is_empty() {
        0
    } else {
        (rng.gen_range(0.045..0.090) * sr as f64).round() as usize
    };
    let total = k1.len() + gap1 + sm.len() + gap2 + k2.len();
    let mut out = vec![0.0; total];
    let g1 = rng.gen_range(0.92..1.04);
    for (i, &v) in k1.iter().enumerate() {
        out[i] += v * g1;
    }
    let p1 = k1.len() + gap1;
    for (i, &v) in sm.iter().enumerate() {
        out[p1 + i] += 0.72 * v;
    }
    let p2 = p1 + sm.len() + gap2;
    let g2 = rng.gen_range(0.85..0.98);
    for (i, &v) in k2.iter().enumerate() {
        out[p2 + i] += v * g2;
    }
    let air_tail = assets
        .load_oral_sample(sr, rng, "contact_air", tier, voice_dir)
        .map(|clip| vec![clip])
        .unwrap_or_else(|| assets.pool("oral", "contact_air", sr).as_ref().clone());
    if !air_tail.is_empty() && !out.is_empty() {
        let tail = breath_take(&air_tail, sr, rng, 0.14);
        let m = tail.len().min(out.len());
        let off = out.len() - m;
        for i in 0..m {
            out[off + i] += 0.032 * tail[i];
        }
    }
    peak1(out, sr, 0.012)
}

pub fn ear_lick(sr: u32, rng: &mut StdRng, assets: &FoleyAssetPool) -> Vec<f64> {
    oral_take(sr, rng, "ear_lick", SfxTier::ArousedNsfw, assets).unwrap_or_default()
}

pub fn ear_bite(sr: u32, rng: &mut StdRng, assets: &FoleyAssetPool) -> Vec<f64> {
    oral_take(sr, rng, "ear_bite", SfxTier::ArousedNsfw, assets).unwrap_or_default()
}

/// Continuous near-ear panting: stitches natural inhale/exhale rhythm only when cached breath clips exist; otherwise returns empty slice for ZONOS3.
pub fn pant(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    pant_with_voice_dir(sr, rng, seconds, None, assets)
}

fn pant_with_voice_dir(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    voice_dir: Option<&Path>,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    if let Some(direct) = assets.load_oral_sample(sr, rng, "pant", SfxTier::ArousedNsfw, voice_dir) {
        return shape_oral_clip(
            &direct,
            &OralActionSpec {
                sr,
                kind: "pant",
                tier: SfxTier::ArousedNsfw,
                voice_dir,
            },
            rng,
            assets,
        );
    }
    let n = ((seconds * sr as f64).round() as usize).max((0.45 * sr as f64).round() as usize);
    let mut out = vec![0.0; n];
    let mut at = 0usize;
    let mut inhale = true;
    let guard = (0.18 * sr as f64).round() as usize;
    while at + guard < n {
        let hi = if inhale { 0.44 } else { 0.56 };
        let dur = rng.gen_range(0.28f64..hi).min((n - at) as f64 / sr as f64);
        let mut seg = breath_with_voice_dir(
            BreathRenderSpec {
                sr,
                seconds: dur,
                inhale,
                tier: SfxTier::ArousedNsfw,
            },
            voice_dir,
            rng,
            assets,
        );
        if seg.is_empty() {
            seg = breath_with_voice_dir(
                BreathRenderSpec {
                    sr,
                    seconds: dur,
                    inhale: !inhale,
                    tier: SfxTier::ArousedNsfw,
                },
                voice_dir,
                rng,
                assets,
            );
        }
        if seg.is_empty() {
            break;
        }
        let g = rng.gen_range(0.76..1.0);
        let w = seg.len().min(n - at);
        for i in 0..w {
            out[at + i] += seg[i] * g;
        }
        at += w + (rng.gen_range(0.04..0.12) * sr as f64).round() as usize;
        inhale = !inhale;
    }
    if out.iter().all(|&v| v == 0.0) {
        return Vec::new();
    }
    let norm = peak1(out, sr, 0.012);
    apply_edges(&norm, sr, 0.025, 0.045)
        .into_iter()
        .map(|v| v * 0.65)
        .collect()
}

pub fn soft_moan(
    sr: u32,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    oral_take(sr, rng, "soft_moan", SfxTier::ArousedNsfw, assets).unwrap_or_default()
}

/// Unified scene oral-action dispatcher: tier-isolated, pulling real/fine-tuned clips from character `voice_dir` and global pools.
/// Typed input for `stage_oral_action` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct StageOralInput<'a> {
    pub sr: u32,
    pub kind: &'a str,
    pub tier: SfxTier,
    pub voice_dir: Option<&'a Path>,
}

pub fn stage_oral_action(
    input: StageOralInput<'_>,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let StageOralInput {
        sr,
        kind,
        tier,
        voice_dir,
    } = input;
    // Hard isolation guard: non-ArousedNsfw tiers never trigger aroused-only oral actions.
    if tier != SfxTier::ArousedNsfw && is_aroused_oral_kind(kind) {
        return Vec::new();
    }
    if let Some(raw) = assets.load_oral_sample(sr, rng, kind, tier, voice_dir) {
        return shape_oral_clip(
            &raw,
            &OralActionSpec {
                sr,
                kind,
                tier,
                voice_dir,
            },
            rng,
            assets,
        );
    }
    match kind {
        "puff" => puff(sr, rng, tier, assets),
        "deep_kiss" => deep_kiss_with_voice_dir(sr, rng, tier, voice_dir, assets),
        "ear_lick" => ear_lick(sr, rng, assets),
        "ear_bite" => ear_bite(sr, rng, assets),
        "pant" => pant_with_voice_dir(sr, rng, 1.15, voice_dir, assets),
        "soft_moan" => soft_moan(sr, rng, assets),
        "swallow" => swallow(sr, rng, tier, assets),
        "lip_smack" => lip_smack(sr, rng, tier, assets),
        other if other.starts_with("kiss_") => oral_take(sr, rng, other, tier, assets).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Returns `(hair, bone, progress, lat_drift)` for `headpat` and `caress`.
pub fn hair_stroke(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    assets: &FoleyAssetPool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = ((seconds * sr as f64) as usize).max(16);
    let t: Vec<f64> = (0..n).map(|i| i as f64 / sr as f64).collect();
    let mut progress = vec![0.0; n];
    let mut brush = vec![0.0; n];
    let mut pressure = vec![0.0; n];
    let mut at = 0usize;

    while at < n {
        let span = (rng.gen_range(0.75..1.60) * sr as f64).round().max(2.0) as usize;
        let pause = if rng.gen::<f64>() < 0.22 {
            (rng.gen_range(0.15..0.65) * sr as f64).round() as usize
        } else {
            0
        };
        let stroke = match rng.gen_range(0..3) {
            0 => "glide",
            1 => "linger",
            _ => "lift",
        };
        let len = span.min(n - at);
        let bend = rng.gen_range(0.52..0.79);
        let reach = rng.gen_range(0.65..1.0);
        let touch_s = sr as f64 * rng.gen_range(0.060..0.130);
        let force_base = rng.gen_range(0.59..1.0);
        let brushing = if stroke == "lift" || pause > 0 {
            0.16
        } else {
            rng.gen_range(0.38..0.75)
        };
        let mut travel = vec![0.0; len];
        let mut forward = vec![0.0; len];
        for j in 0..len {
            let v = j as f64 / span as f64;
            let fwd = ease(v / bend);
            let back = 1.0 - ease((v - bend) / (1.0 - bend));
            let mut tr = fwd * back;
            if stroke == "linger" {
                tr = 0.72 * ease(v / (0.60 * bend)) * back + 0.28 * tr;
            }
            forward[j] = fwd;
            travel[j] = tr;
            progress[at + j] = reach * tr;
        }
        for j in 0..len {
            let v = j as f64 / span as f64;
            let touch = ease(v * span as f64 / touch_s);
            let rel_div = if stroke == "lift" { 0.15 } else { 0.32 };
            let release = 1.0 - ease((v - bend + 0.09) / rel_div);
            let force = force_base * touch;
            let spd = if len > 1 {
                let d = if j == 0 {
                    travel[1] - travel[0]
                } else if j + 1 == len {
                    travel[len - 1] - travel[len - 2]
                } else {
                    0.5 * (travel[j + 1] - travel[j - 1])
                };
                d.abs() * span as f64
            } else {
                0.0
            };
            pressure[at + j] = force * release * (0.60 + 0.40 * forward[j]);
            brush[at + j] = force
                * (brushing + (1.0 - brushing) * release)
                * (0.68 + 0.22 * spd)
                * ease((1.0 - v) * span as f64 / (sr as f64 * 0.085));
        }
        at += span + pause;
    }

    let fade: Vec<f64> = t.iter().map(|&tv| ease((seconds - tv) / 0.24)).collect();
    let friction: Vec<f64> = drift(&t, rng, 0.071, 0.08, 1.0)
        .into_iter()
        .map(|v| v.powf(1.75))
        .collect();
    let lat_drift = drift(&t, rng, 0.45, -0.016, 0.016);
    let bone_raw = unit_rms(&band(&randn_vec(rng, n), sr, 40.0, 115.0, 3));
    let bone: Vec<f64> = (0..n)
        .map(|i| bone_raw[i] * pressure[i] * friction[i] * fade[i])
        .collect();

    let pool = assets.pool("neural", "hair", sr);
    if !pool.is_empty() {
        let mut hair = vec![0.0; n];
        let mut cursor = 0usize;
        let mut backlog: Vec<usize> = Vec::new();
        while cursor < n {
            if backlog.is_empty() {
                backlog = (0..pool.len()).collect();
                backlog.shuffle(rng);
            }
            let idx = backlog.pop().unwrap();
            let clip = take_from_pool(&pool[idx..idx + 1], rng, 0.03, 1.18);
            let width = clip
                .len()
                .min((sr as f64 * rng.gen_range(0.50..1.38)).round() as usize)
                .min(n - cursor)
                .max(1);
            let start = rng.gen_range(0..clip.len().saturating_sub(width).max(1));
            let seg = apply_edges(&clip[start..start + width], sr, 0.055, 0.055);
            for i in 0..width {
                hair[cursor + i] += seg[i];
            }
            if cursor + width < n {
                cursor += width.saturating_sub((sr as f64 * 0.05).round() as usize).max(1);
            } else {
                cursor += width;
            }
        }
        for i in 0..n {
            hair[i] *= brush[i] * fade[i];
        }
        return (hair, bone, progress, lat_drift);
    }

    let noise = randn_vec(rng, n);
    let smooth = unit_rms(&band(&noise, sr, 380.0, 2400.0, 2));
    let mut grain_env = vec![0.0; n];
    for _ in 0..(seconds * 11.0) as usize {
        let width = ((rng.gen_range(0.012..0.043) * sr as f64).round() as usize).max(2);
        let k = rng.gen_range(0..n.saturating_sub(width).max(1));
        let amp = rng.gen_range(0.10..0.28);
        let len = width.min(n - k);
        for j in 0..len {
            let hann =
                0.5 - 0.5 * (2.0 * PI * j as f64 / (len.saturating_sub(1).max(1) as f64)).cos();
            grain_env[k + j] += amp * hann;
        }
    }
    let grains = unit_rms(&band(&noise, sr, 1030.0, 2530.0, 2));
    let hair: Vec<f64> = (0..n)
        .map(|i| (smooth[i] + grains[i] * grain_env[i]) * brush[i] * friction[i] * fade[i])
        .collect();
    (peak1(hair, sr, 0.002), bone, progress, lat_drift)
}

pub fn skin_rub(sr: u32, rng: &mut StdRng, seconds: f64, assets: &FoleyAssetPool) -> Vec<f64> {
    let n = ((seconds * sr as f64).round() as usize).max((0.4 * sr as f64).round() as usize);
    if let Some(sample) = material_clip(assets, sr, rng, "cloth", n) {
        let shaped = apply_biquads(
            &sample,
            &[
                Biquad::highpass(sr, 120.0, 0.70710678),
                Biquad::lowpass(sr, 2600.0, 0.70710678),
            ],
        );
        let t: Vec<f64> = (0..n).map(|i| i as f64 / sr as f64).collect();
        let dr = drift(&t, rng, 0.28, 0.35, 1.0);
        return (0..n).map(|i| 0.72 * shaped[i] * dr[i]).collect();
    }
    rustle(sr, rng, seconds, assets, true)
        .into_iter()
        .map(|v| v * 0.65)
        .collect()
}

pub fn cloth_press(sr: u32, rng: &mut StdRng, seconds: f64, assets: &FoleyAssetPool) -> Vec<f64> {
    let n = ((seconds * sr as f64).round() as usize).max((0.4 * sr as f64).round() as usize);
    if let Some(sample) = material_clip(assets, sr, rng, "cushion", n) {
        return apply_biquads(
            &sample,
            &[
                Biquad::highpass(sr, 38.0, 0.70710678),
                Biquad::lowpass(sr, 1100.0, 0.70710678),
            ],
        )
        .into_iter()
        .map(|v| v * 0.75)
        .collect();
    }
    lean_in(sr, rng, seconds, assets)
        .0
        .into_iter()
        .map(|v| v * 0.70)
        .collect()
}


/// Helper reading palm-air coupling clips for cupped-hand ear covering (prefers `neural/cup_ear_air_*` / `cup_ear_*`).
pub fn cup_ear_air(
    sr: u32,
    rng: &mut StdRng,
    seconds: f64,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let n = ((sr as f64 * seconds.max(0.12)).round() as usize).max(16);
    for kind in ["cup_ear_air", "cup_ear", "palm_cup"] {
        if let Some(s) = material_clip(assets, sr, rng, kind, n) {
            return apply_cosine_edges(&s, sr, 0.04, 0.08);
        }
    }
    // Physical palm-cavity low-frequency air pocket coupling (75-420 Hz gentle enclosure airflow, not oral white noise).
    let t: Vec<f64> = (0..n).map(|i| i as f64 / sr as f64).collect();
    let dr = drift(&t, rng, 0.18, 0.65, 1.0);
    let raw = unit_rms(&band(&randn_vec(rng, n), sr, 75.0, 420.0, 2));
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let env = envelope(t[i], 0.0, 0.14 * seconds.max(0.12), 0.55 * seconds.max(0.12));
        out.push(0.28 * raw[i] * env * dr[i]);
    }
    apply_cosine_edges(&out, sr, 0.04, 0.08)
}

/// Helper reading physical mattress compression and fabric rustle clips for lying down (prefers `neural/lie_down_*` / `mattress_*` / `cushion_*`).
pub fn lie_down(
    sr: u32,
    rng: &mut StdRng,
    assets: &FoleyAssetPool,
) -> Vec<f64> {
    let seconds = 1.05;
    let n = (sr as f64 * seconds).round() as usize;
    for kind in ["lie_down", "bed_lie", "mattress", "cushion"] {
        if let Some(s) = material_clip(assets, sr, rng, kind, n) {
            return apply_cosine_edges(&s, sr, 0.035, 0.090);
        }
    }
    let cushion = seat(sr, rng, false, assets, true);
    let cloth = rustle(sr, rng, 0.72, assets, true);
    let mut out = vec![0.0; n];
    for (i, &v) in cushion.iter().enumerate() {
        if i < n {
            out[i] += 0.78 * v;
        }
    }
    let offset = (sr as f64 * 0.12).round() as usize;
    for (i, &v) in cloth.iter().enumerate() {
        if offset + i < n {
            out[offset + i] += 0.36 * v;
        }
    }
    apply_cosine_edges(&peak1(out, sr, 0.003), sr, 0.030, 0.090)
}

// -- Synchronous Voice + Foley Mixer ---------------------------------------

#[derive(Debug, Clone)]
pub struct FoleyMixEvent {
    pub at_seconds: f64,
    pub samples: Vec<[f64; 2]>,
    pub gain: f64,
}

/// Overlays scheduled stereo foley clips synchronously onto a stereo voice buffer.
pub fn mix_foley_over_voice(
    voice: &[[f64; 2]],
    sr: u32,
    events: &[FoleyMixEvent],
) -> Vec<[f64; 2]> {
    let mut total = voice.len();
    for ev in events {
        let start = (ev.at_seconds.max(0.0) * sr as f64).round() as usize;
        total = total.max(start + ev.samples.len());
    }
    let mut out = vec![[0.0; 2]; total];
    for (i, &s) in voice.iter().enumerate() {
        out[i] = s;
    }
    for ev in events {
        let start = (ev.at_seconds.max(0.0) * sr as f64).round() as usize;
        for (i, &s) in ev.samples.iter().enumerate() {
            if start + i < total {
                out[start + i][0] += s[0] * ev.gain;
                out[start + i][1] += s[1] * ev.gain;
            }
        }
    }
    soft_knee_limit_stereo(&mut out, -1.5);
    out
}

/// 4x oversampled Lanczos-8 sinc interpolator (AVX2/FMA 16-tap dot product + single-pass sliding window, zero clone).
fn true_peak_4x_envelope_stereo(buf: &[[f64; 2]]) -> Vec<f64> {
    let n = buf.len();
    let mut env = vec![0.0_f64; n];
    if n == 0 {
        return env;
    }
    const HALF: isize = 8;
    const TAPS: usize = 16;
    let mut kernels = [[0.0_f64; TAPS]; 3];
    let sinc_fn = |v: f64| -> f64 {
        if v.abs() < 1e-12 {
            1.0
        } else {
            let pv = std::f64::consts::PI * v;
            pv.sin() / pv
        }
    };
    for (p_idx, &frac) in [0.25_f64, 0.50, 0.75].iter().enumerate() {
        let mut sum = 0.0;
        for (k_idx, offset) in (-HALF + 1..=HALF).enumerate() {
            let x = (offset as f64) - frac;
            let tap = sinc_fn(x) * sinc_fn(x / (HALF as f64));
            kernels[p_idx][k_idx] = tap;
            sum += tap;
        }
        if sum.abs() > 1e-12 {
            for v in &mut kernels[p_idx] {
                *v /= sum;
            }
        }
    }
    let mut win_l = [0.0_f64; TAPS];
    let mut win_r = [0.0_f64; TAPS];
    let mut raw = vec![0.0_f64; n];
    for i in 0..n {
        let mut local = buf[i][0].abs().max(buf[i][1].abs());
        if i >= (HALF as usize - 1) && i + (HALF as usize) < n {
            let base = i + 1 - HALF as usize;
            for k in 0..TAPS {
                win_l[k] = buf[base + k][0];
                win_r[k] = buf[base + k][1];
            }
        } else {
            for (k, offset) in (-HALF + 1..=HALF).enumerate() {
                let j = i as isize + offset;
                if j >= 0 && (j as usize) < n {
                    win_l[k] = buf[j as usize][0];
                    win_r[k] = buf[j as usize][1];
                } else {
                    win_l[k] = 0.0;
                    win_r[k] = 0.0;
                }
            }
        }
        for kern in &kernels {
            let sl = wife_infer::cpu_simd::dot_f64_simd(&win_l, kern);
            let sr = wife_infer::cpu_simd::dot_f64_simd(&win_r, kern);
            local = local.max(sl.abs()).max(sr.abs());
        }
        raw[i] = local;
    }
    for i in 0..n {
        let lo = i.saturating_sub(1);
        let hi = (i + 1).min(n - 1);
        env[i] = raw[lo].max(raw[i]).max(raw[hi]);
    }
    env
}

/// Stereo-linked 4x oversampled soft-knee true-peak limiter (default ceiling `-1.5 dBTP`), preserving ILD/ITD image without inter-sample overshoots or hard clipping.
pub fn soft_knee_limit_stereo(buf: &mut [[f64; 2]], ceiling_db: f64) {
    if buf.is_empty() {
        return;
    }
    let ceiling = 10.0_f64.powf(ceiling_db / 20.0);
    let knee = ceiling * 0.75;
    let headroom = (ceiling - knee).max(1e-9);
    let env = true_peak_4x_envelope_stereo(buf);
    for (frame, &peak) in buf.iter_mut().zip(env.iter()) {
        if peak > knee {
            let excess = (peak - knee) / headroom;
            let limited = knee + headroom * excess.tanh();
            let g = limited / peak.max(1e-12);
            frame[0] *= g;
            frame[1] *= g;
        }
    }
    // Re-check 4x true peak so extreme intermodulation overshoots (e.g. periodic square waves) remain strictly <= ceiling.
    let post_env = true_peak_4x_envelope_stereo(buf);
    let max_tp = post_env.iter().copied().fold(0.0_f64, f64::max);
    if max_tp > ceiling && max_tp.is_finite() {
        let scale = ceiling / max_tp;
        for frame in buf.iter_mut() {
            frame[0] *= scale;
            frame[1] *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn write_test_wav_mono(path: &Path, sr: u32, samples: &[i16]) {
        let data_len = (samples.len() * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&sr.to_le_bytes());
        buf.extend_from_slice(&(sr * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn test_physical_body_foley_finite_and_oral_zero_white_noise_fallback() {
        let sr = 44100;
        let empty = FoleyAssetPool::empty();
        let mut rng = StdRng::seed_from_u64(42);

        // Physical body-contact and footstep foley stays finite and bounded.
        let physical_clips = [
            footstep(sr, &mut rng, 0.9),
            rustle(sr, &mut rng, 0.35, &empty, true),
            seat(sr, &mut rng, false, &empty, true),
            heartbeat(sr, &mut rng, 1.2, Some(64.0), &empty),
            skin_rub(sr, &mut rng, 0.8, &empty),
            cloth_press(sr, &mut rng, 0.8, &empty),
        ];
        for clip in &physical_clips {
            assert!(!clip.is_empty());
            assert!(clip.iter().all(|v| v.is_finite() && v.abs() <= 2.5));
        }
        let (hair, bone, prog, lat) = hair_stroke(sr, &mut rng, 0.8, &empty);
        assert_eq!(hair.len(), bone.len());
        assert_eq!(hair.len(), prog.len());
        assert_eq!(hair.len(), lat.len());
        assert!(hair.iter().all(|v| v.is_finite()) && bone.iter().all(|v| v.is_finite()));

        // Verify invariant: when real/fine-tuned oral assets are absent, never synthesize fake white-noise oral foley (must return empty slice).
        assert!(kiss(sr, &mut rng, "cheek", SfxTier::SleepSoothing, &empty).is_empty());
        assert!(deep_kiss(sr, &mut rng, SfxTier::ArousedNsfw, &empty).is_empty());
        assert!(ear_lick(sr, &mut rng, &empty).is_empty());
        assert!(ear_bite(sr, &mut rng, &empty).is_empty());
        assert!(lip_smack(sr, &mut rng, SfxTier::ArousedNsfw, &empty).is_empty());
        assert!(swallow(sr, &mut rng, SfxTier::ArousedNsfw, &empty).is_empty());
        assert!(puff(sr, &mut rng, SfxTier::ArousedNsfw, &empty).is_empty());
        assert!(pant(sr, &mut rng, 1.0, &empty).is_empty());
        assert!(soft_moan(sr, &mut rng, &empty).is_empty());
    }

    #[test]
    fn test_wav_pool_lora_priority_dedup_and_voice_sync_mix() {
        let tmp = std::env::temp_dir().join(format!("wife_re_foley_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let oral_dir = tmp.join("oral/t3_nsfw");
        let voice_lora_dir = tmp.join("char_voice/lora_oral/t3_nsfw");
        std::fs::create_dir_all(&oral_dir).unwrap();
        std::fs::create_dir_all(&voice_lora_dir).unwrap();

        let tone_low: Vec<i16> = (0..4410)
            .map(|i| ((2.0 * PI * 240.0 * i as f64 / 22050.0).sin() * 10000.0) as i16)
            .collect();
        let tone_hi: Vec<i16> = (0..6615)
            .map(|i| ((2.0 * PI * 420.0 * i as f64 / 44100.0).sin() * 14000.0) as i16)
            .collect();

        write_test_wav_mono(&oral_dir.join("moan_soft_01.wav"), 22050, &tone_low);
        write_test_wav_mono(&oral_dir.join("kiss_lips_01.wav"), 44100, &tone_hi);
        write_test_wav_mono(&oral_dir.join("lip_smack_01.wav"), 44100, &tone_hi[..2205]);
        write_test_wav_mono(&voice_lora_dir.join("ear_lick_01.wav"), 44100, &tone_hi);
        write_test_wav_mono(&voice_lora_dir.join("ear_lick_02.wav"), 44100, &tone_low);

        let pool = FoleyAssetPool::from_root(&tmp);
        let mut rng = StdRng::seed_from_u64(7);

        let loaded_moan = soft_moan(44100, &mut rng, &pool);
        assert!(loaded_moan.len() > 7000 && loaded_moan.len() < 10000);

        // Recorded kiss_lips + lip_smack automatically chain into deep_kiss.
        let dk = deep_kiss(44100, &mut rng, SfxTier::ArousedNsfw, &pool);
        assert!(dk.len() > 15000);

        // Character-exclusive lora_oral/ takes priority and consecutive draws deduplicate.
        let vdir = tmp.join("char_voice");
        let lick1 = stage_oral_action(StageOralInput { sr: 44100, kind: "ear_lick", tier: SfxTier::ArousedNsfw, voice_dir: Some(&vdir) }, &mut rng, &pool);
        let lick2 = stage_oral_action(StageOralInput { sr: 44100, kind: "ear_lick", tier: SfxTier::ArousedNsfw, voice_dir: Some(&vdir) }, &mut rng, &pool);
        assert!(!lick1.is_empty() && !lick2.is_empty());
        assert_ne!(lick1.len(), lick2.len(), "consecutive draws should rotate to a different slice");

        let voice = vec![[0.1, 0.1]; 4410];
        let ev = FoleyMixEvent {
            at_seconds: 0.05,
            samples: loaded_moan.iter().map(|&v| [v, v]).collect(),
            gain: 0.5,
        };
        let mixed = mix_foley_over_voice(&voice, 44100, &[ev]);
        assert!(mixed.len() >= voice.len());
        assert!(mixed.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

        // Verify cosine start/end smoothing on breath (no loop-seam click) plus cup_ear_air / lie_down physical clip helpers.
        let neural_dir = tmp.join("neural");
        std::fs::create_dir_all(&neural_dir).unwrap();
        let dc_biased: Vec<i16> = (0..22050)
            .map(|i| (4000.0 + 3000.0 * (2.0 * PI * 320.0 * i as f64 / 44100.0).sin()) as i16)
            .collect();
        write_test_wav_mono(&neural_dir.join("inhale_01.wav"), 44100, &dc_biased);
        let pool2 = FoleyAssetPool::from_root(&tmp);
        let br = breath(BreathRenderSpec { sr: 44100, seconds: 0.5, inhale: true, tier: SfxTier::SleepSoothing }, &mut rng, &pool2);
        assert!(!br.is_empty());
        assert!(br[0].abs() < 1e-6, "breath head should start smoothly at 0, got {}", br[0]);
        assert!(br.last().unwrap().abs() < 1e-6, "breath tail should end smoothly at 0");

        let cup = cup_ear_air(44100, &mut rng, 0.45, &pool2);
        let lie = lie_down(44100, &mut rng, &pool2);
        assert!(!cup.is_empty() && cup.iter().all(|v| v.is_finite() && v.abs() <= 1.5));
        assert!(!lie.is_empty() && lie.iter().all(|v| v.is_finite() && v.abs() <= 1.5));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sfx_tier_resolve_all_three_tiers() {
        let sleep_ctx = TierContext {
            head: "lie_beside",
            hand_action: "headpat",
            oral: "none",
            contact: "none",
            voice: "whisper",
            emotion: "general",
            sleep_mode: false,
        };
        assert_eq!(SfxTier::resolve(&sleep_ctx), SfxTier::SleepSoothing);
        assert_eq!(SfxTier::SleepSoothing.dir_tag(), "t1_sleep");

        let sleep_cup_ctx = TierContext {
            head: "ear",
            hand_action: "cup_ear",
            oral: "none",
            contact: "none",
            voice: "whisper",
            emotion: "calm",
            sleep_mode: true,
        };
        assert_eq!(SfxTier::resolve(&sleep_cup_ctx), SfxTier::SleepSoothing);

        let soft_ctx = TierContext {
            head: "ear",
            hand_action: "caress",
            oral: "kiss_cheek",
            contact: "none",
            voice: "breathy",
            emotion: "adoring",
            sleep_mode: false,
        };
        assert_eq!(SfxTier::resolve(&soft_ctx), SfxTier::SoftIntimate);
        assert_eq!(SfxTier::SoftIntimate.dir_tag(), "t2_soft");

        let aroused_ctx = TierContext {
            head: "front_close",
            hand_action: "caress",
            oral: "ear_lick",
            contact: "skin_rub",
            voice: "aroused",
            emotion: "aroused",
            sleep_mode: false,
        };
        assert_eq!(SfxTier::resolve(&aroused_ctx), SfxTier::ArousedNsfw);
        assert_eq!(SfxTier::ArousedNsfw.dir_tag(), "t3_nsfw");
    }

    #[test]
    fn test_sfx_tier_hard_directory_isolation_and_limiter() {
        let tmp = std::env::temp_dir().join(format!("wife_wave16b_tier_iso_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let t1_dir = tmp.join("t1_sleep");
        let t3_dir = tmp.join("t3_nsfw");
        let unclassified = tmp.join("oral");
        std::fs::create_dir_all(&t1_dir).unwrap();
        std::fs::create_dir_all(&t3_dir).unwrap();
        std::fs::create_dir_all(&unclassified).unwrap();

        let sr = 44100u32;
        let tone_puff: Vec<i16> = (0..30000)
            .map(|i| ((2.0 * PI * 360.0 * i as f64 / sr as f64).sin() * 12000.0) as i16)
            .collect();
        let tone_nsfw: Vec<i16> = (0..12000)
            .map(|i| ((2.0 * PI * 680.0 * i as f64 / sr as f64).sin() * 14000.0) as i16)
            .collect();

        write_test_wav_mono(&t1_dir.join("puff_01.wav"), sr, &tone_puff);
        write_test_wav_mono(&t3_dir.join("ear_lick_01.wav"), sr, &tone_nsfw);
        write_test_wav_mono(&unclassified.join("kiss_lips_01.wav"), sr, &tone_nsfw);

        let pool = FoleyAssetPool::from_root(&tmp);
        let mut rng = StdRng::seed_from_u64(16);

        // Sleep tier never uses high-intensity clips or lip-kiss recordings.
        assert!(pool.load_oral_sample(sr, &mut rng, "ear_lick", SfxTier::SleepSoothing, None).is_none());
        assert!(pool.load_oral_sample(sr, &mut rng, "kiss_lips", SfxTier::SleepSoothing, None).is_none());
        assert!(pool.load_oral_sample(sr, &mut rng, "puff", SfxTier::SleepSoothing, None).is_some());

        // t2_soft may step down to t1_sleep for breath clips, never up to t3_nsfw.
        assert!(pool.load_oral_sample(sr, &mut rng, "puff", SfxTier::SoftIntimate, None).is_some());
        assert!(pool.load_oral_sample(sr, &mut rng, "ear_lick", SfxTier::SoftIntimate, None).is_none());

        // Bundled kiss audio is available to both soft-intimate and aroused tiers.
        assert!(pool.load_oral_sample(sr, &mut rng, "ear_lick", SfxTier::ArousedNsfw, None).is_some());
        assert!(pool.load_oral_sample(sr, &mut rng, "kiss_lips", SfxTier::ArousedNsfw, None).is_some());
        assert!(pool.load_oral_sample(sr, &mut rng, "kiss_lips", SfxTier::SoftIntimate, None).is_some());

        // Soft-knee limiter check: overloaded sum stays strictly under -1.5 dBFS (<= 0.8414).
        let hot_voice = vec![[1.6, -1.8]; 2048];
        let hot_ev = FoleyMixEvent {
            at_seconds: 0.0,
            samples: vec![[1.2, -1.2]; 2048],
            gain: 1.0,
        };
        let limited = mix_foley_over_voice(&hot_voice, sr, &[hot_ev]);
        let ceiling = 10.0_f64.powf(-1.5 / 20.0);
        let max_pk = limited
            .iter()
            .fold(0.0f64, |m, f| m.max(f[0].abs()).max(f[1].abs()));
        assert!(max_pk <= ceiling + 1e-6, "expected peak <= {ceiling}, got {max_pk}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_p1_14_true_peak_limiter_suppresses_4x_intersample_overshoot() {
        // Periodic [1.8, 1.8, -1.8, -1.8] triggers sqrt(2) inter-sample overshoot in sample-only limiters
        let mut buf: Vec<[f64; 2]> = (0..64)
            .map(|i| {
                let s = if (i % 4) < 2 { 1.8 } else { -1.8 };
                [s, s * 0.5]
            })
            .collect();
        soft_knee_limit_stereo(&mut buf, -1.5);
        let ceiling = 10.0_f64.powf(-1.5 / 20.0);
        let tp_max = true_peak_4x_envelope_stereo(&buf)
            .into_iter()
            .fold(0.0_f64, f64::max);
        assert!(
            tp_max <= ceiling + 1e-4,
            "4x true peak {tp_max:.5} exceeded ceiling {ceiling:.5}"
        );
        // Stereo ILD ratio (L / R = 2.0) must remain preserved
        assert!((buf[16][0] / buf[16][1] - 2.0).abs() < 1e-6);
    }

    fn build_wav_bytes(
        fmt_chunk: &[u8],
        extra_chunks: &[(&[u8; 4], &[u8])],
        data: &[u8],
    ) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        body.extend_from_slice(b"fmt ");
        body.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
        body.extend_from_slice(fmt_chunk);
        if fmt_chunk.len() & 1 == 1 {
            body.push(0);
        }
        for (id, payload) in extra_chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() & 1 == 1 {
                body.push(0);
            }
        }
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn make_fmt_chunk(format_tag: u16, channels: u16, sr: u32, bits: u16) -> Vec<u8> {
        let block_align = channels * (bits / 8);
        let byte_rate = sr * block_align as u32;
        let mut fmt = Vec::with_capacity(16);
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sr.to_le_bytes());
        fmt.extend_from_slice(&byte_rate.to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt
    }

    #[test]
    fn test_load_wav_mono_pcm16_pcm24_pcm32_float32_extensible_and_list() {
        let tmp = std::env::temp_dir().join(format!("wife_wav_formats_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. 16-bit PCM mono
        let p16 = tmp.join("pcm16.wav");
        write_test_wav_mono(&p16, 44100, &[16384, -16384, 0, 32767]);
        let s16 = load_wav_mono(&p16, 44100).unwrap();
        assert_eq!(s16.len(), 4);
        assert!((s16[0] - 0.5).abs() < 1e-4);
        assert!((s16[1] + 0.5).abs() < 1e-4);
        assert!(s16.iter().all(|v| v.is_finite()));

        // 2. 24-bit PCM stereo + odd-length LIST metadata chunk (e.g., DAW reference.wav)
        let p24 = tmp.join("pcm24_list.wav");
        let mut d24 = Vec::new();
        // Frame 0: L = +0.5 (+4194304), R = -0.25 (-2097152) -> mono avg = +0.125
        // Frame 1: L = -1.0 (-8388608), R = -1.0 (-8388608) -> mono avg = -1.0
        for &v in &[4_194_304i32, -2_097_152i32, -8_388_608i32, -8_388_608i32] {
            let b = v.to_le_bytes();
            d24.extend_from_slice(&b[0..3]);
        }
        let wav24 = build_wav_bytes(
            &make_fmt_chunk(1, 2, 44100, 24),
            &[(b"LIST", b"INFOINAM\x05\x00\x00\x00test\x00")],
            &d24,
        );
        std::fs::write(&p24, wav24).unwrap();
        let s24 = load_wav_mono(&p24, 44100).unwrap();
        assert_eq!(s24.len(), 2);
        assert!((s24[0] - 0.125).abs() < 1e-6, "got {}", s24[0]);
        assert!((s24[1] + 1.0).abs() < 1e-6, "got {}", s24[1]);
        assert!(s24.iter().all(|v| v.is_finite()));

        // 3. 32-bit IEEE Float mono (including NaN / Inf sanitization)
        let pf32 = tmp.join("float32.wav");
        let mut df32 = Vec::new();
        for &v in &[0.75f32, -0.25f32, f32::NAN, f32::INFINITY] {
            df32.extend_from_slice(&v.to_le_bytes());
        }
        let wavf32 = build_wav_bytes(&make_fmt_chunk(3, 1, 44100, 32), &[], &df32);
        std::fs::write(&pf32, wavf32).unwrap();
        let sf32 = load_wav_mono(&pf32, 44100).unwrap();
        assert_eq!(sf32.len(), 4);
        assert!((sf32[0] - 0.75).abs() < 1e-6);
        assert!((sf32[1] + 0.25).abs() < 1e-6);
        assert_eq!(sf32[2], 0.0);
        assert_eq!(sf32[3], 0.0);
        assert!(sf32.iter().all(|v| v.is_finite()));

        // 4. WAVE_FORMAT_EXTENSIBLE (0xFFFE) wrapping 24-bit PCM
        let pext = tmp.join("extensible24.wav");
        let mut fmt_ext = make_fmt_chunk(0xFFFE, 1, 44100, 24);
        fmt_ext.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        fmt_ext.extend_from_slice(&24u16.to_le_bytes()); // wValidBitsPerSample
        fmt_ext.extend_from_slice(&4u32.to_le_bytes()); // dwChannelMask (FRONT_CENTER)
        let mut subformat = [0u8; 16];
        subformat[0..2].copy_from_slice(&1u16.to_le_bytes()); // KSDATAFORMAT_SUBTYPE_PCM
        fmt_ext.extend_from_slice(&subformat);
        let mut dext = Vec::new();
        for &v in &[2_097_152i32, -4_194_304i32] {
            dext.extend_from_slice(&v.to_le_bytes()[0..3]);
        }
        std::fs::write(&pext, build_wav_bytes(&fmt_ext, &[], &dext)).unwrap();
        let sext = load_wav_mono(&pext, 44100).unwrap();
        assert_eq!(sext.len(), 2);
        assert!((sext[0] - 0.25).abs() < 1e-6);
        assert!((sext[1] + 0.5).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tier1_foley_shuffle_bag_non_repeating_five_variants() {
        let tmp = std::env::temp_dir().join(format!("foley_bag_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let sr = 44100u32;
        for v in 1..=5 {
            let mut data = Vec::new();
            let amp = (v as f64) * 0.14;
            for i in 0..4096 {
                let s = (amp * (2.0 * PI * (300.0 + v as f64 * 120.0) * i as f64 / sr as f64).sin() * 32767.0)
                    .round() as i16;
                data.extend_from_slice(&s.to_le_bytes());
            }
            let wav = build_wav_bytes(&make_fmt_chunk(1, 1, sr, 16), &[], &data);
            std::fs::write(tmp.join(format!("rustle_{v:02}.wav")), wav).unwrap();
        }
        let pool = FoleyAssetPool::from_root(&tmp);
        let mut rng = StdRng::seed_from_u64(42);
        let mut peaks = Vec::new();
        for _ in 0..10 {
            let clip = pool.pick_dedup(&FoleyPickRequest { dir: &tmp, kind: "rustle", sr, speed: 0.0, gain: 1.0 }, &mut rng).unwrap();
            assert!(!clip.is_empty() && clip.iter().all(|x| x.is_finite()));
            let rms = (clip.iter().map(|x| x * x).sum::<f64>() / clip.len() as f64).sqrt();
            // Quantize RMS back to variant index (1..=5) since amplitudes are cleanly separated.
            let approx_v = ((rms * 2.0_f64.sqrt()) / 0.14).round() as i32;
            peaks.push(approx_v);
        }
        for w in peaks.windows(2) {
            assert_ne!(w[0], w[1], "foley shuffle-bag must avoid consecutive repeats: {peaks:?}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_public_foley_pack_clean_routing_and_character_voice_dir_isolation() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let foley_root = repo_root.join("resources").join("foley");
        let assets = FoleyAssetPool::from_root(&foley_root);
        let sr = 44100u32;
        let mut rng = StdRng::seed_from_u64(2026);

        // Public non-character CC0, TangoFlux material, and physical breath clips load cleanly.
        assert!(!kiss(sr, &mut rng, "cheek", SfxTier::SleepSoothing, &assets).is_empty());
        assert!(!kiss(sr, &mut rng, "ear", SfxTier::SoftIntimate, &assets).is_empty());
        assert!(!kiss(sr, &mut rng, "lips", SfxTier::SoftIntimate, &assets).is_empty());
        assert!(!lip_smack(sr, &mut rng, SfxTier::SoftIntimate, &assets).is_empty());
        assert!(!swallow(sr, &mut rng, SfxTier::SoftIntimate, &assets).is_empty());
        assert!(!deep_kiss(sr, &mut rng, SfxTier::ArousedNsfw, &assets).is_empty());
        assert!(!heartbeat(sr, &mut rng, 1.0, Some(60.0), &assets).is_empty());
        assert!(!breath(
            BreathRenderSpec {
                sr,
                seconds: 0.45,
                inhale: true,
                tier: SfxTier::SleepSoothing,
            },
            &mut rng,
            &assets,
        )
        .is_empty());

        // Removed private-character voice clips must cleanly return empty slices (never white noise).
        assert!(soft_moan(sr, &mut rng, &assets).is_empty());
        assert!(ear_lick(sr, &mut rng, &assets).is_empty());
        assert!(ear_bite(sr, &mut rng, &assets).is_empty());
        for tier in [
            SfxTier::SleepSoothing,
            SfxTier::SoftIntimate,
            SfxTier::ArousedNsfw,
        ] {
            assert!(
                puff(sr, &mut rng, tier, &assets).is_empty(),
                "public foley pack must not bundle private-character puff clips for {tier:?}"
            );
        }
        assert!(breath(
            BreathRenderSpec {
                sr,
                seconds: 0.45,
                inhale: false,
                tier: SfxTier::SleepSoothing,
            },
            &mut rng,
            &assets,
        )
        .is_empty());
        // Physical breath pool supports rhythmic panting without white-noise synthesis.
        let p = pant(sr, &mut rng, 0.9, &assets);
        assert!(!p.is_empty() && p.iter().all(|v| v.is_finite()));

        // Per-character voice_dir/{lora_oral,foley}/{t1_sleep,t2_soft,t3_nsfw}/ stays cleanly wired.
        let tmp = std::env::temp_dir().join(format!(
            "wife_c09_char_oral_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let t1 = tmp.join("foley").join("t1_sleep");
        let t3 = tmp.join("lora_oral").join("t3_nsfw");
        std::fs::create_dir_all(&t1).unwrap();
        std::fs::create_dir_all(&t3).unwrap();
        let tone: Vec<i16> = (0..26_000)
            .map(|i| ((2.0 * PI * 330.0 * i as f64 / sr as f64).sin() * 10_000.0) as i16)
            .collect();
        write_test_wav_mono(&t1.join("puff_subtle_01.wav"), sr, &tone);
        for name in [
            "ear_lick_01.wav",
            "ear_bite_01.wav",
            "deep_kiss_01.wav",
            "pant_01.wav",
            "soft_moan_01.wav",
            "puff_intimate_01.wav",
        ] {
            write_test_wav_mono(&t3.join(name), sr, &tone);
        }

        for kind in ["ear_lick", "ear_bite", "deep_kiss", "pant", "soft_moan", "puff"] {
            let clip = stage_oral_action(
                StageOralInput {
                    sr,
                    kind,
                    tier: SfxTier::ArousedNsfw,
                    voice_dir: Some(&tmp),
                },
                &mut rng,
                &assets,
            );
            assert!(!clip.is_empty(), "per-character t3_nsfw {kind} must load");
            assert!(clip.iter().all(|v| v.is_finite()));
        }
        let sleep_puff = stage_oral_action(
            StageOralInput {
                sr,
                kind: "puff",
                tier: SfxTier::SleepSoothing,
                voice_dir: Some(&tmp),
            },
            &mut rng,
            &assets,
        );
        assert!(!sleep_puff.is_empty(), "per-character t1_sleep puff_subtle must load");
        assert!(
            stage_oral_action(
                StageOralInput {
                    sr,
                    kind: "soft_moan",
                    tier: SfxTier::SleepSoothing,
                    voice_dir: Some(&tmp),
                },
                &mut rng,
                &assets,
            )
            .is_empty(),
            "t1_sleep must never leak t3_nsfw soft_moan"
        );

        // Composite deep_kiss fallback forwards voice_dir when standalone deep_kiss_* is absent.
        let tmp_dk = tmp.join("composite_dk");
        let dk_t3 = tmp_dk.join("foley").join("t3_nsfw");
        std::fs::create_dir_all(&dk_t3).unwrap();
        write_test_wav_mono(&dk_t3.join("kiss_lips_01.wav"), sr, &tone[..12_000]);
        write_test_wav_mono(&dk_t3.join("lip_smack_01.wav"), sr, &tone[..4_000]);
        write_test_wav_mono(&dk_t3.join("contact_air_01.wav"), sr, &tone[..6_000]);
        let empty_global = FoleyAssetPool::empty();
        let composite_dk = stage_oral_action(
            StageOralInput {
                sr,
                kind: "deep_kiss",
                tier: SfxTier::ArousedNsfw,
                voice_dir: Some(&tmp_dk),
            },
            &mut rng,
            &empty_global,
        );
        assert!(
            composite_dk.len() > 20_000 && composite_dk.iter().all(|v| v.is_finite()),
            "deep_kiss fallback must stitch voice_dir kiss_lips + lip_smack + contact_air"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
