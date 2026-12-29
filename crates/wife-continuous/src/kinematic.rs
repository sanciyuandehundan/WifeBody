//! P0: Irregular-`dt` damped constant-acceleration kinematic filter bank, fixed-capacity
//! zero-allocation ring buffer `ContinuousTimelineBuffer`, and compact binary recorder/replayer.
//!
//! Produces native 5-tuple `(x_hat, v_hat, a_hat, innovation, reliability)` across all 16
//! sensory channels in locked feature-major layout `[x[16], v[16], a[16], innov[16], rel[16]]`.
//! Stores scalars only (zero camera pixels, zero PII text).

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::manifest::{fnv1a64, ChannelManifest, INPUT_FEATURE_DIM, NUM_CHANNELS};

pub const W4TL_MAGIC: [u8; 4] = *b"W4TL";
pub const W4TL_VERSION: u32 = 1;
pub const W4TL_HEADER_BYTES: usize = 32;
pub const W4TL_FRAME_BYTES: usize = 8 + 8 + 4 + 2 + 2 + INPUT_FEATURE_DIM * 4; // 344 bytes
pub const W4TL_FOOTER_BYTES: usize = 8;

/// Shared irregular-`dt` damped kinematic filter hyperparameters (locked to `.w4cm` v1 parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KinematicConfig {
    pub tau_v_sec: f32,
    pub tau_a_sec: f32,
    pub tau_stale_sec: f32,
    pub tau_obs_sec: f32,
    pub gain_v: f32,
    pub gain_a: f32,
    pub dt_min_sec: f32,
    pub v_clip: f32,
    pub a_clip: f32,
}

impl Default for KinematicConfig {
    fn default() -> Self {
        Self {
            tau_v_sec: 1.0,
            tau_a_sec: 0.5,
            tau_stale_sec: 5.0,
            tau_obs_sec: 0.15,
            gain_v: 0.45,
            gain_a: 0.15,
            dt_min_sec: 0.02,
            v_clip: 20.0,
            a_clip: 50.0,
        }
    }
}

/// Live filtered kinematic state across all 16 sensory channels (zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinematicState {
    pub x_hat: [f32; NUM_CHANNELS],
    pub v_hat: [f32; NUM_CHANNELS],
    pub a_hat: [f32; NUM_CHANNELS],
    pub reliability: [f32; NUM_CHANNELS],
}

impl Default for KinematicState {
    fn default() -> Self {
        Self {
            x_hat: [0.0; NUM_CHANNELS],
            v_hat: [0.0; NUM_CHANNELS],
            a_hat: [0.0; NUM_CHANNELS],
            reliability: [0.0; NUM_CHANNELS],
        }
    }
}

/// 16-channel irregular-`dt` damped kinematic filter bank (zero heap allocation per step).
#[derive(Debug, Clone)]
pub struct KinematicFilterBank {
    pub cfg: KinematicConfig,
    pub state: KinematicState,
}

impl Default for KinematicFilterBank {
    fn default() -> Self {
        Self::new(KinematicConfig::default())
    }
}

impl KinematicConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.tau_v_sec.is_finite() && self.tau_v_sec > 0.0,
            "kinematic tau_v_sec must be finite positive"
        );
        ensure!(
            self.tau_a_sec.is_finite() && self.tau_a_sec > 0.0,
            "kinematic tau_a_sec must be finite positive"
        );
        ensure!(
            (self.tau_v_sec - self.tau_a_sec).abs() > 1e-6,
            "kinematic tau_v_sec and tau_a_sec must be distinct"
        );
        ensure!(
            self.tau_stale_sec.is_finite()
                && self.tau_stale_sec > 0.0
                && self.tau_obs_sec.is_finite()
                && self.tau_obs_sec > 0.0
                && self.gain_v.is_finite()
                && self.gain_v >= 0.0
                && self.gain_a.is_finite()
                && self.gain_a >= 0.0
                && self.dt_min_sec.is_finite()
                && self.dt_min_sec > 0.0
                && self.v_clip.is_finite()
                && self.v_clip > 0.0
                && self.a_clip.is_finite()
                && self.a_clip > 0.0,
            "kinematic time constants, gains, and clips must be finite valid numbers"
        );
        Ok(())
    }
}

impl KinematicFilterBank {
    pub fn try_new(cfg: KinematicConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            state: KinematicState::default(),
        })
    }

    pub fn new(cfg: KinematicConfig) -> Self {
        Self::try_new(cfg).expect("valid KinematicConfig required")
    }

    pub fn reset(&mut self) {
        self.state = KinematicState::default();
    }

    /// Clear a single channel immediately when its capability is revoked (zero privacy leak).
    pub fn clear_channel(&mut self, idx: usize) {
        if idx < NUM_CHANNELS {
            self.state.x_hat[idx] = 0.0;
            self.state.v_hat[idx] = 0.0;
            self.state.a_hat[idx] = 0.0;
            self.state.reliability[idx] = 0.0;
        }
    }

    /// Advance all 16 channels by irregular physical interval `dt` and assimilate masked
    /// observations `obs_mask[c] in [0.0, 1.0]`.
    ///
    /// Returns locked 80D feature-major layout `[x_new[16], v_new[16], a_new[16], innov[16], r_new[16]]`
    /// plus the 16-bit observation mask (`obs_mask[c] > 0.0`).
    pub fn step_float_mask(
        &mut self,
        dt: f32,
        x_obs: &[f32; NUM_CHANNELS],
        obs_mask: &[f32; NUM_CHANNELS],
    ) -> ([f32; INPUT_FEATURE_DIM], u16) {
        let c = self.cfg;
        let dt_c = if dt.is_finite() {
            dt.clamp(1e-6, 1e6)
        } else {
            1e-6
        };
        let rho_v = (-dt_c / c.tau_v_sec).exp();
        let rho_a = (-dt_c / c.tau_a_sec).exp();
        let inv_diff = (c.tau_a_sec * c.tau_v_sec) / (c.tau_v_sec - c.tau_a_sec);
        let i_v = c.tau_v_sec * (1.0 - rho_v);
        let k_va = inv_diff * (rho_v - rho_a);
        let i_a = inv_diff * (c.tau_v_sec * (1.0 - rho_v) - c.tau_a_sec * (1.0 - rho_a));
        let rel_decay = (-dt_c / c.tau_stale_sec).exp();
        let obs_gain_base = 1.0 - (-dt_c / c.tau_obs_sec).exp();
        let dt_eff = dt_c.max(c.dt_min_sec);
        let inv_dt = 1.0 / dt_eff;
        let inv_dt2 = inv_dt * inv_dt;

        let mut feat = [0.0f32; INPUT_FEATURE_DIM];
        let mut bits = 0u16;

        for ch in 0..NUM_CHANNELS {
            let m_raw = if obs_mask[ch].is_finite() && x_obs[ch].is_finite() {
                obs_mask[ch].clamp(0.0, 1.0)
            } else {
                0.0
            };
            if m_raw > 0.0 {
                bits |= 1u16 << ch;
            }
            let x = if x_obs[ch].is_finite() { x_obs[ch] } else { 0.0 };

            let xh = self.state.x_hat[ch];
            let vh = self.state.v_hat[ch];
            let ah = self.state.a_hat[ch];
            let rel = self.state.reliability[ch];

            let x_pred = xh + vh * i_v + ah * i_a;
            let v_pred = vh * rho_v + ah * k_va;
            let a_pred = ah * rho_a;
            let r_pred = rel * rel_decay;

            let innov = m_raw * (x - x_pred);
            let kx = m_raw * obs_gain_base;
            let kv = kx * (c.gain_v * inv_dt);
            let ka = (kx * kx) * (c.gain_a * inv_dt2);

            let x_new = x_pred + kx * innov;
            let v_new = (v_pred + kv * innov).clamp(-c.v_clip, c.v_clip);
            let a_new = (a_pred + ka * innov).clamp(-c.a_clip, c.a_clip);
            let r_new = (r_pred + m_raw * (1.0 - r_pred)).clamp(0.0, 1.0);

            self.state.x_hat[ch] = x_new;
            self.state.v_hat[ch] = v_new;
            self.state.a_hat[ch] = a_new;
            self.state.reliability[ch] = r_new;

            feat[ch] = x_new;
            feat[NUM_CHANNELS + ch] = v_new;
            feat[2 * NUM_CHANNELS + ch] = a_new;
            feat[3 * NUM_CHANNELS + ch] = innov;
            feat[4 * NUM_CHANNELS + ch] = r_new;
        }

        (feat, bits)
    }

    pub fn step_options(
        &mut self,
        dt: f32,
        obs: &[Option<f32>; NUM_CHANNELS],
    ) -> ([f32; INPUT_FEATURE_DIM], u16) {
        let mut vals = [0.0f32; NUM_CHANNELS];
        let mut mask = [0.0f32; NUM_CHANNELS];
        for c in 0..NUM_CHANNELS {
            if let Some(v) = obs[c] {
                if v.is_finite() {
                    vals[c] = v;
                    mask[c] = 1.0;
                }
            }
        }
        self.step_float_mask(dt, &vals, &mask)
    }
}

/// One physical-clock frame stored in `ContinuousTimelineBuffer` and `.w4tl` recordings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimelineFrame {
    pub mono_secs: f64,
    pub wall_unix_secs: f64,
    pub dt: f32,
    pub obs_mask: u16,
    pub features: [f32; INPUT_FEATURE_DIM],
}

impl Default for TimelineFrame {
    fn default() -> Self {
        Self {
            mono_secs: 0.0,
            wall_unix_secs: 0.0,
            dt: 0.0,
            obs_mask: 0,
            features: [0.0f32; INPUT_FEATURE_DIM],
        }
    }
}

impl TimelineFrame {
    pub fn to_le_bytes(&self) -> [u8; W4TL_FRAME_BYTES] {
        let mut out = [0u8; W4TL_FRAME_BYTES];
        out[0..8].copy_from_slice(&self.mono_secs.to_le_bytes());
        out[8..16].copy_from_slice(&self.wall_unix_secs.to_le_bytes());
        out[16..20].copy_from_slice(&self.dt.to_le_bytes());
        out[20..22].copy_from_slice(&self.obs_mask.to_le_bytes());
        out[22..24].copy_from_slice(&0u16.to_le_bytes());
        for (i, &v) in self.features.iter().enumerate() {
            let off = 24 + i * 4;
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn from_le_bytes(buf: &[u8]) -> Result<Self> {
        ensure!(
            buf.len() >= W4TL_FRAME_BYTES,
            "timeline frame too short ({} < {})",
            buf.len(),
            W4TL_FRAME_BYTES
        );
        let mono_secs = f64::from_le_bytes(buf[0..8].try_into().unwrap());
        let wall_unix_secs = f64::from_le_bytes(buf[8..16].try_into().unwrap());
        let dt = f32::from_le_bytes(buf[16..20].try_into().unwrap());
        let obs_mask = u16::from_le_bytes([buf[20], buf[21]]);
        let mut features = [0.0f32; INPUT_FEATURE_DIM];
        for (i, dst) in features.iter_mut().enumerate() {
            let off = 24 + i * 4;
            let v = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            ensure!(v.is_finite(), "non-finite timeline feature at index {i}");
            *dst = v;
        }
        ensure!(
            mono_secs.is_finite() && wall_unix_secs.is_finite() && dt.is_finite() && dt >= 0.0,
            "non-finite or negative timestamp in timeline frame"
        );
        Ok(Self {
            mono_secs,
            wall_unix_secs,
            dt,
            obs_mask,
            features,
        })
    }
}

/// Fixed-capacity preallocated ring buffer (zero heap allocations on push in the 20Hz loop).
#[derive(Debug, Clone)]
pub struct ContinuousTimelineBuffer {
    slots: Vec<TimelineFrame>,
    write_pos: usize,
    len: usize,
    total_written: u64,
}

impl ContinuousTimelineBuffer {
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: vec![TimelineFrame::default(); cap],
            write_pos: 0,
            len: 0,
            total_written: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn total_written(&self) -> u64 {
        self.total_written
    }

    pub fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, frame: TimelineFrame) {
        let cap = self.slots.len();
        self.slots[self.write_pos] = frame;
        self.write_pos = (self.write_pos + 1) % cap;
        if self.len < cap {
            self.len += 1;
        }
        self.total_written = self.total_written.saturating_add(1);
    }

    pub fn latest(&self) -> Option<&TimelineFrame> {
        if self.len == 0 {
            return None;
        }
        let cap = self.slots.len();
        let idx = (self.write_pos + cap - 1) % cap;
        Some(&self.slots[idx])
    }

    /// Chronological copy of all buffered frames (oldest -> newest).
    pub fn snapshot_chronological(&self) -> Vec<TimelineFrame> {
        let cap = self.slots.len();
        let start = if self.len < cap { 0 } else { self.write_pos };
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            out.push(self.slots[(start + i) % cap]);
        }
        out
    }
}

/// Compact binary timeline serializer (`.w4tl` v1) for offline training & deterministic replay.
pub fn encode_timeline_bytes(frames: &[TimelineFrame], manifest_fnv64: u64) -> Result<Vec<u8>> {
    let frame_count_u32 = u32::try_from(frames.len())
        .context("w4tl frame count exceeds u32 range")?;
    let payload_bytes = frames
        .len()
        .checked_mul(W4TL_FRAME_BYTES)
        .context("w4tl payload size overflow")?;
    let total_bytes = W4TL_HEADER_BYTES
        .checked_add(payload_bytes)
        .and_then(|n| n.checked_add(W4TL_FOOTER_BYTES))
        .context("w4tl total size overflow")?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&W4TL_MAGIC);
    out.extend_from_slice(&W4TL_VERSION.to_le_bytes());
    out.extend_from_slice(&(NUM_CHANNELS as u32).to_le_bytes());
    out.extend_from_slice(&frame_count_u32.to_le_bytes());
    out.extend_from_slice(&manifest_fnv64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    for f in frames {
        out.extend_from_slice(&f.to_le_bytes());
    }
    let checksum = fnv1a64(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Ok(out)
}

/// Strict binary timeline decoder with checksum and manifest verification.
pub fn decode_timeline_bytes(
    raw: &[u8],
    expected_manifest_fnv64: Option<u64>,
) -> Result<Vec<TimelineFrame>> {
    ensure!(
        raw.len() >= W4TL_HEADER_BYTES + W4TL_FOOTER_BYTES,
        "w4tl timeline buffer truncated"
    );
    let body_len = raw.len() - W4TL_FOOTER_BYTES;
    let stored = u64::from_le_bytes(raw[body_len..].try_into().unwrap());
    let computed = fnv1a64(&raw[..body_len]);
    ensure!(
        stored == computed,
        "w4tl checksum mismatch: stored={stored:#018x}, computed={computed:#018x}"
    );
    ensure!(raw[0..4] == W4TL_MAGIC, "invalid w4tl magic");
    let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    ensure!(version == W4TL_VERSION, "unsupported w4tl version {version}");
    let num_channels = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    ensure!(num_channels == NUM_CHANNELS, "w4tl channel count mismatch");
    let frame_count = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let manifest_fnv64 = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    if let Some(exp) = expected_manifest_fnv64 {
        ensure!(
            manifest_fnv64 == exp,
            "w4tl manifest hash mismatch: file={manifest_fnv64:#018x}, expected={exp:#018x}"
        );
    }
    let expected_body = frame_count
        .checked_mul(W4TL_FRAME_BYTES)
        .and_then(|n| W4TL_HEADER_BYTES.checked_add(n))
        .context("w4tl frame count overflow")?;
    ensure!(
        body_len == expected_body,
        "w4tl body size mismatch ({body_len} != {expected_body})"
    );
    let mut frames = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        let off = W4TL_HEADER_BYTES + i * W4TL_FRAME_BYTES;
        frames.push(TimelineFrame::from_le_bytes(&raw[off..off + W4TL_FRAME_BYTES])?);
    }
    Ok(frames)
}

pub fn save_timeline_file(path: impl AsRef<Path>, frames: &[TimelineFrame]) -> Result<()> {
    let bytes = encode_timeline_bytes(frames, ChannelManifest::locked_v1().fnv64)?;
    std::fs::write(path.as_ref(), bytes)
        .with_context(|| format!("failed to write w4tl file {}", path.as_ref().display()))
}

pub fn load_timeline_file(path: impl AsRef<Path>) -> Result<Vec<TimelineFrame>> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("failed to read w4tl file {}", path.as_ref().display()))?;
    decode_timeline_bytes(&bytes, Some(ChannelManifest::locked_v1().fnv64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinematic_filter_tracks_ramp_and_decays_reliability_on_dropout() {
        let mut bank = KinematicFilterBank::default();
        let mut vals = [0.0f32; NUM_CHANNELS];
        let mut mask = [0.0f32; NUM_CHANNELS];
        mask[0] = 1.0;

        for step in 1..=10 {
            vals[0] = step as f32 * 0.1;
            let (feat, bits) = bank.step_float_mask(0.05, &vals, &mask);
            assert_eq!(bits, 1);
            assert!(
                (feat[4 * NUM_CHANNELS] - 1.0).abs() < 1e-6,
                "observed channel reliability must be 1.0"
            );
            if step >= 3 {
                assert!(feat[NUM_CHANNELS] > 0.0, "velocity estimate must track positive ramp");
            }
        }

        // Sensor dropout for 5 seconds (1x tau_stale): innovation == 0, reliability == exp(-1).
        mask[0] = 0.0;
        let (feat_drop, bits_drop) = bank.step_float_mask(5.0, &vals, &mask);
        assert_eq!(bits_drop, 0);
        assert_eq!(feat_drop[3 * NUM_CHANNELS], 0.0, "dropout innovation must be strictly 0.0");
        assert!((feat_drop[4 * NUM_CHANNELS] - (-1.0f32).exp()).abs() < 1e-5);
        assert!(feat_drop.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ring_buffer_and_binary_timeline_roundtrip() {
        let mut ring = ContinuousTimelineBuffer::with_capacity(4);
        for i in 0..6u32 {
            let mut f = TimelineFrame::default();
            f.mono_secs = i as f64 * 0.05;
            f.wall_unix_secs = 1_770_000_000.0 + f.mono_secs;
            f.dt = 0.05;
            f.obs_mask = (i & 0xFFFF) as u16;
            f.features[0] = i as f32 * 0.25;
            ring.push(f);
        }
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.total_written(), 6);
        let snap = ring.snapshot_chronological();
        assert_eq!(snap.len(), 4);
        assert!((snap[0].features[0] - 0.5).abs() < 1e-6);
        assert!((snap[3].features[0] - 1.25).abs() < 1e-6);

        let manifest_hash = ChannelManifest::locked_v1().fnv64;
        let encoded = encode_timeline_bytes(&snap, manifest_hash).unwrap();
        let decoded = decode_timeline_bytes(&encoded, Some(manifest_hash)).unwrap();
        assert_eq!(decoded, snap);

        // Equal tau_v and tau_a must be rejected by KinematicFilterBank::try_new.
        let mut bad_cfg = KinematicConfig::default();
        bad_cfg.tau_a_sec = bad_cfg.tau_v_sec;
        assert!(KinematicFilterBank::try_new(bad_cfg).is_err());

        // Non-finite gains must be rejected by KinematicConfig::validate.
        let mut nan_gain = KinematicConfig::default();
        nan_gain.gain_v = f32::NAN;
        assert!(nan_gain.validate().is_err());
        let mut inf_gain = KinematicConfig::default();
        inf_gain.gain_a = f32::INFINITY;
        assert!(inf_gain.validate().is_err());
    }
}
