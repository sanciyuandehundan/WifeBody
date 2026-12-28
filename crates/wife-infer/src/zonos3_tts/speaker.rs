//! MECT convolutions over channel-major frequency and time planes, plus deterministic
//! speaker reference leading-silence trimming.
//! The reference uses non-fused products in input-channel and tap order.

use std::f32::consts::PI;

use crate::cpu_simd::{project_channels, ECoreThreadPool};

/// Configuration for lossless, deterministic leading-silence trimming on speaker reference audio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceSilenceTrimConfig {
    /// Master enable switch (`false` opts out completely for exact waveform parity tests).
    pub enabled: bool,
    /// Absolute RMS onset threshold in dBFS (default `-42.0` dBFS).
    pub threshold_dbfs: f32,
    /// Sliding RMS analysis window in milliseconds (default `10.0` ms).
    pub window_ms: f32,
    /// Sliding RMS analysis hop in milliseconds (default `5.0` ms).
    pub hop_ms: f32,
    /// Safety pre-roll preserved strictly before detected speech onset (default `12.0` ms).
    pub preroll_ms: f32,
    /// Raised-cosine safety fade-in duration strictly inside the pre-roll (default `10.0` ms).
    pub fade_in_ms: f32,
}

impl Default for ReferenceSilenceTrimConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold_dbfs: -42.0,
            window_ms: 10.0,
            hop_ms: 5.0,
            preroll_ms: 12.0,
            fade_in_ms: 10.0,
        }
    }
}

impl ReferenceSilenceTrimConfig {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            threshold_dbfs: -42.0,
            window_ms: 10.0,
            hop_ms: 5.0,
            preroll_ms: 12.0,
            fade_in_ms: 10.0,
        }
    }
}

/// Deterministic output of [`trim_leading_silence`].
#[derive(Clone, Debug, PartialEq)]
pub struct TrimSilenceOutcome {
    pub samples: Vec<f32>,
    pub trimmed_samples: usize,
    pub onset_sample: usize,
    pub fade_samples: usize,
}

#[inline]
fn window_rms(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let energy: f32 = slice.iter().map(|&s| s * s).sum();
    (energy / slice.len() as f32).sqrt()
}

/// Deterministic RMS/energy leading-silence trimmer with a short raised-cosine safety fade-in
/// confined strictly inside the pre-roll before detected speech onset.
///
/// Guarantees:
/// - Opting out (`cfg.enabled == false`) or audio that already starts with speech returns a
///   bit-identical copy of `wav`.
/// - Pure-silence or non-finite inputs are returned untouched (never returns empty audio).
/// - Speech samples at or after the detected onset window are never attenuated or clipped.
pub fn trim_leading_silence(
    wav: &[f32],
    sample_rate: u32,
    cfg: ReferenceSilenceTrimConfig,
) -> TrimSilenceOutcome {
    let unchanged = || TrimSilenceOutcome {
        samples: wav.to_vec(),
        trimmed_samples: 0,
        onset_sample: 0,
        fade_samples: 0,
    };
    if !cfg.enabled
        || wav.is_empty()
        || sample_rate == 0
        || !wav.iter().all(|s| s.is_finite())
    {
        return unchanged();
    }
    let sr = sample_rate as f32;
    let defaults = ReferenceSilenceTrimConfig::default();
    let win_ms = if cfg.window_ms.is_finite() {
        cfg.window_ms.clamp(1.0, 500.0)
    } else {
        defaults.window_ms
    };
    let hop_ms = if cfg.hop_ms.is_finite() {
        cfg.hop_ms.clamp(1.0, 500.0)
    } else {
        defaults.hop_ms
    };
    let threshold_dbfs = if cfg.threshold_dbfs.is_finite() {
        cfg.threshold_dbfs.clamp(-96.0, 0.0)
    } else {
        defaults.threshold_dbfs
    };
    let preroll_ms = if cfg.preroll_ms.is_finite() {
        cfg.preroll_ms.clamp(0.0, 50.0)
    } else {
        defaults.preroll_ms
    };
    let fade_ms = if cfg.fade_in_ms.is_finite() {
        cfg.fade_in_ms.clamp(0.0, preroll_ms)
    } else {
        defaults.fade_in_ms.min(preroll_ms)
    };
    let win = ((sr * win_ms / 1000.0).round() as usize)
        .max(1)
        .min(wav.len());
    let hop = ((sr * hop_ms / 1000.0).round() as usize)
        .max(1)
        .min(wav.len());

    let mut max_rms = 0.0f32;
    let mut pos = 0usize;
    while pos + win <= wav.len() {
        let rms = window_rms(&wav[pos..pos + win]);
        if rms > max_rms {
            max_rms = rms;
        }
        pos = pos.saturating_add(hop);
    }
    if wav.len() >= win {
        let tail_rms = window_rms(&wav[wav.len() - win..]);
        if tail_rms > max_rms {
            max_rms = tail_rms;
        }
    }
    // Effectively pure silence: preserve untouched to avoid stripping valid quiet buffers.
    if max_rms < 1e-5 {
        return unchanged();
    }

    let abs_threshold = 10.0f32.powf(threshold_dbfs / 20.0);
    // Peak-adaptive guard ensures quiet whispered references never lose speech onset.
    let threshold = abs_threshold.min(max_rms * 0.10);

    let mut onset_sample = 0usize;
    let mut found = false;
    pos = 0;
    while pos + win <= wav.len() {
        if window_rms(&wav[pos..pos + win]) >= threshold {
            onset_sample = pos;
            found = true;
            break;
        }
        pos = pos.saturating_add(hop);
    }
    if !found {
        return unchanged();
    }

    let preroll = (sr * preroll_ms / 1000.0).round() as usize;
    let trim_start = onset_sample.saturating_sub(preroll);
    if trim_start == 0 {
        return TrimSilenceOutcome {
            samples: wav.to_vec(),
            trimmed_samples: 0,
            onset_sample,
            fade_samples: 0,
        };
    }

    let mut out = wav[trim_start..].to_vec();
    let available_preroll = onset_sample - trim_start;
    let fade_samples = ((sr * fade_ms / 1000.0).round() as usize)
        .min(available_preroll)
        .min(out.len());
    if fade_samples > 1 {
        let denom = (fade_samples - 1) as f32;
        for (i, sample) in out[..fade_samples].iter_mut().enumerate() {
            let gain = 0.5 * (1.0 - (PI * i as f32 / denom).cos());
            *sample *= gain;
        }
    } else if fade_samples == 1 {
        out[0] = 0.0;
    }

    TrimSilenceOutcome {
        samples: out,
        trimmed_samples: trim_start,
        onset_sample,
        fade_samples,
    }
}

pub(super) struct FeatureMap<'a> {
    pub channels: usize,
    pub freq: usize,
    pub time: usize,
    pub pool: &'a ECoreThreadPool,
}

impl FeatureMap<'_> {
    pub fn spatial(
        &self, x: &[f32], weights: &[f32], groups: usize, stride: (usize, usize),
    ) -> (Vec<f32>, usize, usize) {
        let (sf, st) = stride;
        let freq = self.freq.div_ceil(sf);
        let time = self.time.div_ceil(st);
        let channels = self.channels / groups;
        let outputs = weights.len() / (channels * 9);
        let per_group = outputs / groups;
        let mut out = vec![0.0; outputs * freq * time];
        let plane = freq * time;
        self.pool.for_chunks_mut(&mut out, plane, |start, dst| {
            for (r, map) in dst.chunks_exact_mut(plane).enumerate() {
                let oc = start / plane + r;
                let base = oc / per_group * channels;
                for c in 0..channels {
                    let src = &x[(base + c) * self.freq * self.time..];
                    let taps = &weights[(oc * channels + c) * 9..];
                    for (fo, row) in map.chunks_exact_mut(time).enumerate() {
                        for kf in 0..3 {
                            let fi = (fo * sf + kf).wrapping_sub(1);
                            if fi >= self.freq { continue; }
                            let input = &src[fi * self.time..(fi + 1) * self.time];
                            for kt in 0..3 {
                                let first = usize::from(kt == 0);
                                let end = (self.time + 1 - kt).div_ceil(st).min(time);
                                if first >= end { continue; }
                                let offset = first * st + kt - 1;
                                let w = taps[kf * 3 + kt];
                                let dest = &mut row[first..end];
                                if st == 1 {
                                    for (y, &v) in dest.iter_mut().zip(&input[offset..]) { *y += v * w; }
                                } else {
                                    for (y, &v) in dest.iter_mut().zip(input[offset..].iter().step_by(st)) {
                                        *y += v * w;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
        (out, freq, time)
    }

    pub fn shortcut(&self, x: &[f32], weights: &[f32], stride: (usize, usize)) -> Vec<f32> {
        let (sf, st) = stride;
        let samples = self.freq.div_ceil(sf) * self.time.div_ceil(st);
        if stride == (1, 1) {
            return project_channels(x, weights, None, samples, self.pool);
        }
        // A strided residual sees the same sample locations in every row.
        // Gather them once before the channel projection.
        let mut gathered = Vec::with_capacity(self.channels * samples);
        for src in x.chunks_exact(self.freq * self.time) {
            for row in src.chunks_exact(self.time).step_by(sf) {
                gathered.extend(row.iter().step_by(st).copied());
            }
        }
        project_channels(&gathered, weights, None, samples, self.pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 817 + i / 17) % 1147) as f32 / 371.0 - 1.62).collect()
    }

    #[test]
    fn grouped_filters_and_strided_residuals_match_scalar_speaker() {
        let pool = ECoreThreadPool::new(Some(4));
        for (cin, cout, groups, f, t, sf, st) in [
            (1, 32, 1, 80, 15, 1, 1), (8, 8, 8, 5, 17, 2, 1),
            (8, 16, 2, 11, 37, 2, 2), (32, 64, 16, 7, 89, 1, 2),
            (3, 3, 3, 1, 1, 1, 2),
        ] {
            let map = FeatureMap { channels: cin, freq: f, time: t, pool: &pool };
            let x = data(cin * f * t);
            let w = data(cout * cin / groups * 9);
            let (out, height, width) = map.spatial(&x, &w, groups, (sf, st));
            let shortcut = data(cout * cin);
            let skip = map.shortcut(&x, &shortcut, (sf, st));
            for o in 0..cout {
                for y in 0..height {
                    for z in 0..width {
                        let mut expected = 0.0f32;
                        let mut residual = 0.0f32;
                        for c in 0..cin {
                            residual += x[(c * f + y * sf) * t + z * st] * shortcut[o * cin + c];
                        }
                        for c in 0..cin / groups {
                            let src = (o / (cout / groups)) * (cin / groups) + c;
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let iy = (y * sf + ky).wrapping_sub(1);
                                    let ix = (z * st + kx).wrapping_sub(1);
                                    if iy < f && ix < t {
                                        expected += x[(src * f + iy) * t + ix]
                                            * w[(o * (cin / groups) + c) * 9 + ky * 3 + kx];
                                    }
                                }
                            }
                        }
                        let i = (o * height + y) * width + z;
                        assert_eq!(out[i].to_bits(), expected.to_bits());
                        assert_eq!(skip[i].to_bits(), residual.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn leading_silence_trimmer_removes_330ms_dead_air_losslessly_and_honors_opt_out() {
        let sr = 16_000u32;
        let dead_air_samples = (sr as usize * 330) / 1000; // 5,280 samples (330 ms)
        let speech_samples = (sr as usize * 400) / 1000;
        let mut wav = vec![0.0f32; dead_air_samples + speech_samples];
        for i in 0..speech_samples {
            wav[dead_air_samples + i] =
                0.25 * (2.0 * PI * 220.0 * i as f32 / sr as f32).sin();
        }

        let cfg = ReferenceSilenceTrimConfig::default();
        let trimmed = trim_leading_silence(&wav, sr, cfg);
        // Should remove ~318 ms (330 ms dead air minus 12 ms safety pre-roll).
        assert!(
            trimmed.trimmed_samples >= (sr as usize * 300) / 1000
                && trimmed.trimmed_samples <= dead_air_samples,
            "unexpected trimmed_samples={}",
            trimmed.trimmed_samples
        );
        assert!(trimmed.fade_samples > 0);
        // Every sample from speech onset onward must remain bit-exact (zero onset clipping!).
        let speech_offset_in_trimmed = dead_air_samples - trimmed.trimmed_samples;
        assert!(trimmed.fade_samples <= speech_offset_in_trimmed);
        for i in 0..speech_samples {
            assert_eq!(
                trimmed.samples[speech_offset_in_trimmed + i].to_bits(),
                wav[dead_air_samples + i].to_bits(),
                "speech sample {i} was modified by leading silence trimmer"
            );
        }

        // Opt-out produces bit-identical output for exact waveform parity tests.
        let opt_out = trim_leading_silence(&wav, sr, ReferenceSilenceTrimConfig::disabled());
        assert_eq!(opt_out.trimmed_samples, 0);
        assert_eq!(opt_out.samples.len(), wav.len());
        assert!(opt_out
            .samples
            .iter()
            .zip(&wav)
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        // Immediate-onset speech is returned bit-identically untouched.
        let immediate = &wav[dead_air_samples..];
        let imm_out = trim_leading_silence(immediate, sr, cfg);
        assert_eq!(imm_out.trimmed_samples, 0);
        assert!(imm_out
            .samples
            .iter()
            .zip(immediate)
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        // Very quiet whispered speech (-48 dBFS peak) is never clipped or dropped.
        let mut whisper = vec![0.0f32; dead_air_samples + speech_samples];
        for i in 0..speech_samples {
            whisper[dead_air_samples + i] =
                0.004 * (2.0 * PI * 300.0 * i as f32 / sr as f32).sin();
        }
        let w_out = trim_leading_silence(&whisper, sr, cfg);
        assert!(w_out.trimmed_samples >= (sr as usize * 300) / 1000);
        let w_speech_off = dead_air_samples - w_out.trimmed_samples;
        assert_eq!(
            w_out.samples[w_speech_off..],
            whisper[dead_air_samples..]
        );

        // Pure silence is returned untouched (never empty).
        let silent = vec![0.0f32; 4_000];
        let s_out = trim_leading_silence(&silent, sr, cfg);
        assert_eq!(s_out.trimmed_samples, 0);
        assert_eq!(s_out.samples.len(), silent.len());

        // Non-finite values across all 5 float config fields never panic or overflow.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_cfg = ReferenceSilenceTrimConfig {
                enabled: true,
                threshold_dbfs: bad,
                window_ms: bad,
                hop_ms: bad,
                preroll_ms: bad,
                fade_in_ms: bad,
            };
            let bad_out = trim_leading_silence(&wav, sr, bad_cfg);
            assert!(!bad_out.samples.is_empty());
            assert!(bad_out.samples.iter().all(|s| s.is_finite()));
            assert_eq!(bad_out.trimmed_samples, trimmed.trimmed_samples);
        }
    }
}
