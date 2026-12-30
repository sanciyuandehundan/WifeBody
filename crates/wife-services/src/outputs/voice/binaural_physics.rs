//! AirPods Pro 3 in-ear binaural spatial acoustic rendering, pinna compensation and externalization, 2cm NSFW ASMR near-field coupling,
//! unified SPL safety lock (`AirPodsSplLock`), and click-free single-stream stitcher (`ContinuousStreamStitcher`).
//!
//! Coordinate frame centered at listener head center (meters): `+x` right, `+y` forward, `+z` up.
//! Core acoustic chain:
//! - Woodworth spherical-head fractional delay (ITD) and `1/r` spherical spreading
//! - Brown & Duda frequency-dependent head shadow (ILD) plus `<30 cm` near-field contralateral shadowing
//! - Diffuse-field equalized Iida pinna notches + Blauert front/back and elevation bands
//! - AirPods Pro 3 silicone-tip concha bypass compensation (1.65 kHz / 3.55 kHz externalization lift + 8 kHz sibilance suppression)
//! - Extreme-near-field cross-ear micro-diffraction externalization (eliminates dead-vacuum in-head collapse on single-ear whispers)
//! - Open sound field centered at head origin: preserves head diffraction with no room reflections
//! - Unified SPL safety lock and equal-power/cos^2 cross-sentence stitching (zero sample discontinuities, zero clicks)

use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
pub use crate::engines::traits::SpatialTrack;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub const HEAD_RADIUS_M: f64 = 0.0875;
pub const SPEED_OF_SOUND: f64 = 343.0;
pub const MOUTH_APERTURE_M: f64 = 0.032;
pub const REF_SPL: f64 = 60.0;
pub const REF_DIST: f64 = 0.5;
/// Real-time and offline hosts embed the same calibration data; the voice service renders from the same resource.
#[derive(Debug, serde::Deserialize)]
pub struct PosturePhysics {
    pub mouth: [f64; 3],
    pub chest: Option<[f64; 3]>,
    pub contact: Option<[f64; 3]>,
    pub voice: String,
    pub hb: bool,
    pub no_kiss_lips: bool,
}

#[derive(serde::Deserialize)]
pub(crate) struct SpatialCalibration {
    pub spots: HashMap<String, [f64; 3]>,
    pub postures: HashMap<String, PosturePhysics>,
    pub hands: HashMap<String, [f64; 3]>,
    pub kisses: HashMap<String, [f64; 3]>,
    pub scenes: HashMap<String, [f64; 4]>,
    pub chest_voice: [f64; 3],
    pub distant_level: f64,
    pub voice_levels: HashMap<String, f64>,
    pub foley_levels: HashMap<String, f64>,
    pub heartbeat: HashMap<String, (f64, f64, f64)>,
}

pub(crate) static SPACE: std::sync::LazyLock<SpatialCalibration> = std::sync::LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../../resources/spatial.json"))
        .expect("invalid spatial calibration json")
});

pub const LEVEL_DB: f64 = 1.7;
pub const TAIL_SECONDS: f64 = 0.22;
pub const CUE_ENHANCE: f64 = 1.35;

/// Maximum freshness window (ms) for live mobile headphone head-pose telemetry before falling back to 0 deg.
pub const HEAD_POSE_MAX_AGE_MS: u64 = 1_500;

/// Counter-rotate a world-frame source position `[x, y, z]` (`+x` right, `+y` forward, `+z` up)
/// into the listener's head frame given horizontal yaw in degrees (`+yaw` = listener turns right).
/// Zero or non-finite yaw returns `pos` verbatim (bit-exact identity).
#[inline]
pub fn apply_listener_head_yaw(pos: [f64; 3], yaw_deg: f64) -> [f64; 3] {
    if !yaw_deg.is_finite() || yaw_deg.abs() <= 1e-6 {
        return pos;
    }
    let rad = yaw_deg.to_radians();
    let (s, c) = rad.sin_cos();
    [pos[0] * c - pos[1] * s, pos[0] * s + pos[1] * c, pos[2]]
}

/// Read the current fresh listener yaw (degrees) from `wife_core::config::current_listener_head_pose`,
/// returning `0.0` when absent or stale.
#[inline]
pub fn live_listener_yaw_deg() -> f64 {
    wife_core::config::current_listener_head_pose(HEAD_POSE_MAX_AGE_MS)
        .map(|p| f64::from(p.yaw_deg))
        .filter(|y| y.is_finite())
        .unwrap_or(0.0)
}

pub const DEFAULT_MAX_LISTENING_SPL_DB: f64 = 72.0;
pub const HEADSET_NOMINAL_FULLSCALE_SPL_DB: f64 = 88.0;

pub const HOP: usize = 512;
pub const WIN: usize = 1024;
pub const NFFT: usize = 2048;
pub const OFF: usize = 256;

/// Near-ear oral and soft-breath categories using direct near-field rendering (no early room reflections, no secondary pressure muffling).
pub const CLOSE_ORAL: &[&str] = &[
    "kiss_cheek",
    "kiss_ear",
    "puff",
    "kiss_lips",
    "deep_kiss",
    "ear_lick",
    "ear_bite",
    "lip_smack",
    "swallow",
    "pant",
    "soft_moan",
];

const N1_ANGLES: [f64; 12] = [
    -90.0, -45.0, 0.0, 20.0, 40.0, 60.0, 90.0, 120.0, 150.0, 180.0, 225.0, 270.0,
];
const N1_KHZ: [f64; 12] = [
    7.2, 7.8, 8.6, 9.2, 10.0, 10.8, 11.6, 11.0, 9.6, 8.6, 7.8, 7.2,
];
const N1_DEPTH_DB: [f64; 12] = [
    -8.0, -15.0, -18.0, -15.0, -11.0, -8.0, -5.0, -7.0, -11.0, -13.0, -12.0, -8.0,
];
const MOUTH_LOG2_F: [f64; 7] = [
    6.965784284662087,  // log2(125)
    7.965784284662087,  // log2(250)
    9.965784284662087,  // log2(1000)
    10.965784284662087, // log2(2000)
    11.965784284662087, // log2(4000)
    12.965784284662087, // log2(8000)
    13.965784284662087, // log2(16000)
];
const MOUTH_DB: [f64; 7] = [0.5, 1.5, 4.0, 7.0, 10.0, 13.0, 14.0];

#[derive(Debug, Clone, PartialEq)]
pub struct BinauralScene {
    pub name: String,
    pub source_pos: [f64; 3],
    pub voice_spl_db: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderProfile {
    Voice,
    Oral,
    Contact,
    Foley,
}

pub fn nsfw_2cm_scene(side: &str) -> BinauralScene {
    named_scene(if side.eq_ignore_ascii_case("left") { "asmr_nsfw_2cm_left" } else { "asmr_nsfw_2cm_right" })
}

pub fn named_scene(name: &str) -> BinauralScene {
    let (key, side) = name.rsplit_once('_').unwrap_or(("", ""));
    let (chosen, [x, y, z, spl]) = match (SPACE.scenes.get(key), side) {
        (Some(pos), "left" | "right") => (name, *pos),
        _ => ("everyday_beside_right", SPACE.scenes["everyday_beside"]),
    };
    BinauralScene {
        name: chosen.to_owned(),
        source_pos: [if chosen.ends_with("_left") { -x } else { x }, y, z],
        voice_spl_db: spl,
    }
}

/// Smooth interpolation across beside, leaning, ear, and 2 cm control points.
pub fn dynamic_scene(closeness: f64, side: &str) -> BinauralScene {
    let c = closeness.clamp(0., 1.);
    let left = side.trim().eq_ignore_ascii_case("left");
    let sign = if left { -1. } else { 1. };
    let (a, b, t) = if c <= 0.5 {
        ("everyday_beside", "lean", c / 0.5)
    } else if c <= 0.92 {
        ("lean", "asmr_ear", (c - 0.5) / 0.42)
    } else {
        ("asmr_ear", "asmr_nsfw_2cm", (c - 0.92) / 0.08)
    };
    let (lo, hi) = (SPACE.scenes[a], SPACE.scenes[b]);

    let ax = lo[0] + (hi[0] - lo[0]) * t;
    let ay = lo[1] + (hi[1] - lo[1]) * t;
    let az = lo[2] + (hi[2] - lo[2]) * t;
    let spl = lo[3] + (hi[3] - lo[3]) * t;
    BinauralScene {
        name: format!(
            "dynamic_{}_{}",
            if left { "left" } else { "right" },
            (c * 100.0).round() as i32
        ),
        source_pos: [sign * ax, ay, az],
        voice_spl_db: spl,
    }
}

// -- Minimal Complex + Radix-2 FFT -----------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[cfg(test)]
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    #[inline]
    pub fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im + 1e-30;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sqr().sqrt()
    }
}

#[derive(Clone, Copy, PartialEq)]
struct ResponseKey {
    position: [f64; 3],
    spl: f64,
    size: f64,
    mouth: f64,
    voice: bool,
    profile: RenderProfile,
}

/// Reusable FFT, response and overlap-add buffers.
pub struct BinauralScratch {
    sr: u32,
    fft_plan: Arc<wife_infer::cpu_simd::FftPlanF64>,
    window: Vec<f64>,
    w_bins: Vec<f64>,
    shoulder_lp: Vec<f64>,
    padded: Vec<f64>,
    fft_re: Vec<f64>,
    fft_im: Vec<f64>,
    spec_re: Vec<f64>,
    spec_im: Vec<f64>,
    response: Option<ResponseKey>,
    h_re: [Vec<f64>; 2],
    h_im: [Vec<f64>; 2],
    ear_re: Vec<f64>,
    ear_im: Vec<f64>,
    acc_l: Vec<f64>,
    acc_r: Vec<f64>,
}

impl BinauralScratch {
    pub fn new(sr: u32) -> Self {
        let g = freq_grid(sr);
        let n_bins = NFFT / 2 + 1;
        let window: Vec<f64> = (0..WIN)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / (WIN as f64)).cos())
            .collect();
        let w_bins: Vec<f64> = g.f.iter().map(|&fk| 2.0 * PI * fk).collect();
        let shoulder_lp: Vec<f64> = g
            .f
            .iter()
            .map(|&fk| 1.0 / (1.0 + (fk / 2500.0).powi(2)).sqrt())
            .collect();
        Self {
            sr,
            fft_plan: Arc::new(wife_infer::cpu_simd::FftPlanF64::new(NFFT)),
            window,
            w_bins,
            shoulder_lp,
            padded: Vec::new(),
            fft_re: vec![0.0f64; NFFT],
            fft_im: vec![0.0f64; NFFT],
            spec_re: vec![0.0f64; n_bins],
            spec_im: vec![0.0f64; n_bins],
            response: None,
            h_re: std::array::from_fn(|_| vec![0.0; n_bins]),
            h_im: std::array::from_fn(|_| vec![0.0; n_bins]),
            ear_re: vec![0.0f64; NFFT],
            ear_im: vec![0.0f64; NFFT],
            acc_l: Vec::new(),
            acc_r: Vec::new(),
        }
    }

    pub fn ensure_sr(&mut self, sr: u32) {
        if self.sr != sr {
            *self = Self::new(sr);
        }
    }

    fn prepare_buffers(&mut self, padded_len: usize, total_out: usize) {
        if self.padded.len() < padded_len {
            self.padded.resize(padded_len, 0.0);
        }
        self.padded[..padded_len].fill(0.0);
        if self.acc_l.len() < total_out {
            self.acc_l.resize(total_out, 0.0);
        }
        self.acc_l[..total_out].fill(0.0);
        if self.acc_r.len() < total_out {
            self.acc_r.resize(total_out, 0.0);
        }
        self.acc_r[..total_out].fill(0.0);
    }
}

#[cfg(test)]
fn fft_in_place_scalar_ref(buf: &mut [C64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen = C64::new(ang.cos(), ang.sin());
        let half = len >> 1;
        for chunk in buf.chunks_exact_mut(len) {
            let mut w = C64::new(1.0, 0.0);
            for k in 0..half {
                let u = chunk[k];
                let v = chunk[k + half].mul(w);
                chunk[k] = u.add(v);
                chunk[k + half] = u.sub(v);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv;
            c.im *= inv;
        }
    }
}

// -- Biquad Filters --------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    pub b: [f64; 3],
    pub a: [f64; 3],
}

impl Biquad {
    fn normalized(b: [f64; 3], a: [f64; 3]) -> Self {
        let d = a[0];
        Self {
            b: [b[0] / d, b[1] / d, b[2] / d],
            a: [1.0, a[1] / d, a[2] / d],
        }
    }

    pub fn lowshelf(sr: u32, freq: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq.min(sr as f64 * 0.45) / (sr as f64);
        let (cw, sw) = (w0.cos(), w0.sin());
        let sq = 2.0 * a.sqrt() * sw / (2.0 * q);
        Self::normalized(
            [
                a * ((a + 1.0) - (a - 1.0) * cw + sq),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cw),
                a * ((a + 1.0) - (a - 1.0) * cw - sq),
            ],
            [
                (a + 1.0) + (a - 1.0) * cw + sq,
                -2.0 * ((a - 1.0) + (a + 1.0) * cw),
                (a + 1.0) + (a - 1.0) * cw - sq,
            ],
        )
    }

    pub fn highshelf(sr: u32, freq: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq.min(sr as f64 * 0.45) / (sr as f64);
        let (cw, sw) = (w0.cos(), w0.sin());
        let sq = 2.0 * a.sqrt() * sw / (2.0 * q);
        Self::normalized(
            [
                a * ((a + 1.0) + (a - 1.0) * cw + sq),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cw),
                a * ((a + 1.0) + (a - 1.0) * cw - sq),
            ],
            [
                (a + 1.0) - (a - 1.0) * cw + sq,
                2.0 * ((a - 1.0) - (a + 1.0) * cw),
                (a + 1.0) - (a - 1.0) * cw - sq,
            ],
        )
    }

    pub fn peak(sr: u32, freq: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq.min(sr as f64 * 0.45) / (sr as f64);
        let (cw, alpha) = (w0.cos(), w0.sin() / (2.0 * q));
        Self::normalized(
            [1.0 + alpha * a, -2.0 * cw, 1.0 - alpha * a],
            [1.0 + alpha / a, -2.0 * cw, 1.0 - alpha / a],
        )
    }

    pub fn highpass(sr: u32, freq: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq.min(sr as f64 * 0.45) / (sr as f64);
        let (cw, alpha) = (w0.cos(), w0.sin() / (2.0 * q));
        Self::normalized(
            [(1.0 + cw) * 0.5, -(1.0 + cw), (1.0 + cw) * 0.5],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    pub fn lowpass(sr: u32, freq: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq.min(sr as f64 * 0.45) / (sr as f64);
        let (cw, alpha) = (w0.cos(), w0.sin() / (2.0 * q));
        Self::normalized(
            [(1.0 - cw) * 0.5, 1.0 - cw, (1.0 - cw) * 0.5],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    pub fn bandpass(sr: u32, freq: f64, q: f64) -> Self {
        let w = 2.0 * PI * freq.min(sr as f64 * 0.45) / (sr as f64);
        let g = 1.0 / (1.0 + (w / (2.0 * q)).tan());
        Self {
            b: [1.0 - g, 0.0, -(1.0 - g)],
            a: [1.0, -2.0 * g * w.cos(), 2.0 * g - 1.0],
        }
    }

    pub(crate) fn response(&self, z_inv: C64) -> C64 {
        let z2 = z_inv.mul(z_inv);
        let num = C64::new(self.b[0], 0.0)
            .add(z_inv.scale(self.b[1]))
            .add(z2.scale(self.b[2]));
        let den = C64::new(self.a[0], 0.0)
            .add(z_inv.scale(self.a[1]))
            .add(z2.scale(self.a[2]));
        num.div(den)
    }

    pub fn process_in_place(&self, x: &mut [f64]) {
        self.process_stream(x, &mut [0.0; 2]);
    }

    pub(crate) fn process_stream(&self, x: &mut [f64], state: &mut [f64; 2]) {
        let [mut z1, mut z2] = *state;
        let [b0, b1, b2] = self.b;
        let [_, a1, a2] = self.a;
        for s in x.iter_mut() {
            let inp = *s;
            let y = b0 * inp + z1;
            z1 = b1 * inp - a1 * y + z2;
            z2 = b2 * inp - a2 * y;
            *s = y;
        }
        *state = [z1, z2];
    }
}

pub fn apply_biquads(x: &[f64], filters: &[Biquad]) -> Vec<f64> {
    let mut y = x.to_vec();
    for f in filters {
        f.process_in_place(&mut y);
    }
    y
}

pub fn apply_biquads_zero_phase(x: &[f64], filters: &[Biquad]) -> Vec<f64> {
    let mut y = apply_biquads(x, filters);
    y.reverse();
    let mut y = apply_biquads(&y, filters);
    y.reverse();
    y
}

pub(crate) fn moving_average_same(x: &[f64], win: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || win <= 1 {
        return x.to_vec();
    }
    let w = win.min(n);
    let mut pref = Vec::with_capacity(n + 1);
    pref.push(0.0);
    let mut acc = 0.0;
    for &v in x {
        acc += v;
        pref.push(acc);
    }
    let half_lo = w / 2;
    let half_hi = w - half_lo;
    let inv = 1.0 / (w as f64);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = i.saturating_sub(half_lo);
        let hi = (i + half_hi).min(n);
        out.push((pref[hi] - pref[lo]) * inv);
    }
    out
}

pub(crate) fn interp_linear(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() || ys.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let idx = xs.partition_point(|&v| v < x).saturating_sub(1).min(last - 1);
    let span = xs[idx + 1] - xs[idx];
    if span <= 0.0 {
        return ys[idx];
    }
    let t = (x - xs[idx]) / span;
    ys[idx] + (ys[idx + 1] - ys[idx]) * t
}

/// Linearly resample a mono signal from `from_sr` to `to_sr`.
pub fn resample_linear(x: &[f64], from_sr: u32, to_sr: u32) -> Vec<f64> {
    if x.is_empty() || from_sr == 0 || to_sr == 0 || from_sr == to_sr {
        return x.to_vec();
    }
    let out_len = ((x.len() as f64) * (to_sr as f64) / (from_sr as f64)).round().max(1.0) as usize;
    let ratio = (from_sr as f64) / (to_sr as f64);
    let max_i = x.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(max_i);
        let frac = pos - (idx as f64);
        let v0 = x[idx];
        let v1 = x[(idx + 1).min(max_i)];
        out.push(v0 + (v1 - v0) * frac);
    }
    out
}

pub(crate) fn randn_vec(rng: &mut StdRng, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1: f64 = rng.gen::<f64>().max(1e-12);
        let u2: f64 = rng.gen::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out
}

// -- Speech Pre-shaping ----------------------------------------------------

/// Gently tames harsh close-ear sibilance (>8.2 kHz) while keeping breath & lip detail intact.
pub fn tame_breath_sibilance(mono: &[f64], sr: u32) -> Vec<f64> {
    if mono.is_empty() {
        return Vec::new();
    }
    let filters = [
        Biquad::highpass(sr, 8200.0, 0.5412),
        Biquad::highpass(sr, 8200.0, 1.3066),
    ];
    let high = apply_biquads_zero_phase(mono, &filters);
    let rms_win = ((sr as f64 * 0.012).round() as usize).clamp(1, mono.len());
    let sm_win = ((sr as f64 * 0.008).round() as usize).clamp(1, mono.len());
    let sq: Vec<f64> = high.iter().map(|v| v * v).collect();
    let power = moving_average_same(&sq, rms_win);
    let inv_gain: Vec<f64> = power
        .iter()
        .map(|&p| 1.0 - (0.022 / p.max(1e-10).sqrt()).min(1.0))
        .collect();
    let reduction = moving_average_same(&inv_gain, sm_win);
    mono.iter()
        .zip(high.iter().zip(reduction.iter()))
        .map(|(&m, (&h, &r))| m - h * r)
        .collect()
}

fn micro_dynamics_breath_lift(x: &[f64], sr: u32, lift_max_db: f64, lift_slope: f64) -> Vec<f64> {
    if x.is_empty() || lift_max_db <= 0.1 {
        return x.to_vec();
    }
    let peak = x.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let thresh = peak * 0.03 + 1e-9;
    let mut act_sum = 0.0;
    let mut act_cnt = 0usize;
    let mut all_sum = 0.0;
    for &v in x {
        all_sum += v * v;
        if v.abs() > thresh {
            act_sum += v * v;
            act_cnt += 1;
        }
    }
    let rms = if act_cnt > 50 {
        (act_sum / act_cnt as f64).sqrt() + 1e-9
    } else {
        (all_sum / x.len() as f64).sqrt() + 1e-9
    };
    let scale = 0.12 / rms;
    let ys: Vec<f64> = x.iter().map(|&v| v * scale).collect();
    let win = ((sr as f64 * 0.018) as usize).max(1);
    let sq: Vec<f64> = ys.iter().map(|v| v * v).collect();
    let env_sq = moving_average_same(&sq, win);
    let mut gain_db = Vec::with_capacity(x.len());
    for &es in &env_sq {
        let env = (es + 1e-10).sqrt();
        let db = 20.0 * (env + 1e-10).log10();
        let g = if db > -50.0 && db < -21.0 {
            ((-21.0 - db) * lift_slope).min(lift_max_db)
        } else if db > -15.5 {
            -(db + 15.5) * 0.45
        } else {
            0.0
        };
        gain_db.push(g);
    }
    let sm = ((sr as f64 * 0.012) as usize).max(1);
    let smooth_db = moving_average_same(&gain_db, sm);
    ys.iter()
        .zip(smooth_db.iter())
        .map(|(&s, &gdb)| (s * 10.0f64.powf(gdb / 20.0)) / scale)
        .collect()
}

// -- Spherical Head Geometry & Pinna/Shadow Cues ---------------------------

#[inline]
pub(crate) fn norm3(p: [f64; 3]) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

/// Woodworth path lengths to left & right ears, aperture-adjusted distances, and angles to each ear axis.
pub fn ear_paths(p: [f64; 3], size: f64) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let a = HEAD_RADIUS_M;
    let r = norm3(p).max(a * 1.05);
    let tangent = (a / r).clamp(-1.0, 1.0).acos();
    let mut d = [0.0; 2];
    let mut d_eff = [0.0; 2];
    let mut theta = [0.0; 2];
    for (e, sign) in [-1.0f64, 1.0].into_iter().enumerate() {
        let cos_th = (sign * p[0] / r).clamp(-1.0, 1.0);
        let th = cos_th.acos();
        let straight = (r * r + a * a - 2.0 * r * a * cos_th).max(1e-8).sqrt();
        let wrapped = (r * r - a * a).max(0.0).sqrt() + a * (th - tangent);
        d[e] = if th <= tangent { straight } else { wrapped };
        d_eff[e] = (d[e] * d[e] + size * size).sqrt();
        theta[e] = th;
    }
    (d, d_eff, theta)
}

fn shadow_db_at(freq: f64, theta: f64, r: f64) -> f64 {
    let near = ((0.30 - r) / 0.18).clamp(0.0, 1.0);
    let alpha_min = 0.22 - 0.13 * near;
    let th_min = 150.0f64.to_radians();
    let t = theta.min(PI);
    let alpha = if t <= th_min {
        (1.0 + alpha_min * 0.5) + (1.0 - alpha_min * 0.5) * (t / th_min * PI).cos()
    } else {
        alpha_min + 0.04 * (1.0 - ((t - th_min) / (PI - th_min) * PI).cos())
    };
    let w2 = (2.0 * PI * freq).powi(2);
    let beta2 = (2.0 * SPEED_OF_SOUND / HEAD_RADIUS_M).powi(2);
    let mut db = 10.0 * ((alpha * alpha * w2 + beta2) / (w2 + beta2)).log10();
    if theta > 125.0f64.to_radians() && near > 0.25 {
        let f_cut = 3000.0 - 1100.0 * near;
        let order = 2.0 * (0.55 + 0.75 * near);
        db -= 10.0 * (1.0 + (freq / f_cut).powf(order)).log10();
    }
    db
}

#[inline]
fn bell(lf: f64, fc: f64, octaves: f64) -> f64 {
    let z = (lf - fc.log2()) / octaves;
    (-0.5 * z * z).exp()
}

#[inline]
fn shelf(lf: f64, fc: f64, octaves: f64) -> f64 {
    1.0 / (1.0 + (-(lf - fc.log2()) / octaves).exp())
}

fn pinna_db_at(lf: f64, polar_deg: f64, weight: f64) -> f64 {
    let b = if polar_deg < -90.0 {
        polar_deg + 360.0
    } else {
        polar_deg
    };
    let n1 = interp_linear(&N1_ANGLES, &N1_KHZ, b) * 1000.0;
    let depth = interp_linear(&N1_ANGLES, &N1_DEPTH_DB, b);
    let rad = polar_deg.to_radians();
    let up = rad.sin().clamp(0.0, 1.0);
    let down = (-rad.sin()).clamp(0.0, 1.0);
    let front = rad.cos().clamp(0.0, 1.0);
    let back = (-rad.cos()).clamp(0.0, 1.0);
    let n2 = (n1 * (1.45 + 0.2 * up)).min(18000.0);
    let db = depth * bell(lf, n1, 0.10)
        + 0.6 * depth * bell(lf, n2, 0.12)
        + 3.0 * front * bell(lf, 4300.0, 0.45)
        + 5.0 * up * bell(lf, 7200.0 + 1000.0 * up, 0.12)
        - 2.5 * up * bell(lf, 5400.0, 0.30)
        - 7.0 * back * shelf(lf, 3500.0, 0.35)
        + 2.5 * back * bell(lf, 1100.0, 0.5)
        + 2.0 * back * bell(lf, 11000.0, 0.2)
        - 5.0 * down * shelf(lf, 1800.0, 0.5);
    db * weight
}

#[inline]
fn cue_weight(p: [f64; 3], r: f64, ear: usize) -> f64 {
    let lateral = (p[0] / r).clamp(-1.0, 1.0);
    let away = ((if ear == 0 { 1.0 } else { -1.0 }) * lateral).max(0.0);
    (1.0 - 0.4 * away) * (0.4 + 0.6 * (1.0 - lateral * lateral).max(0.0).sqrt())
}

#[inline]
fn polar_deg(p: [f64; 3]) -> f64 {
    p[2].atan2(p[1]).to_degrees()
}

pub(crate) fn level_db(spl: f64, r: f64) -> f64 {
    let lvl = spl - REF_SPL - 20.0 * (r.max(1e-3) / REF_DIST).log10();
    LEVEL_DB + if lvl > 0.0 { 0.6 * lvl } else { 0.9 * lvl }
}

struct FreqGrid {
    f: Vec<f64>,
    lf: Vec<f64>,
    head_df: Vec<f64>,
    pinna_df: Vec<f64>,
    close: Vec<f64>,
    mouth: Vec<f64>,
    air: Vec<f64>,
}

fn freq_grid(sr: u32) -> Arc<FreqGrid> {
    static CACHE: OnceLock<Mutex<HashMap<u32, Arc<FreqGrid>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(g) = map.lock().get(&sr) {
        return Arc::clone(g);
    }

    let n_bins = NFFT / 2 + 1;
    let mut f = Vec::with_capacity(n_bins);
    let mut lf = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        let fk = (k as f64) * (sr as f64) / (NFFT as f64);
        f.push(fk);
        lf.push(fk.max(20.0).log2());
    }

    // 600-point Fibonacci sphere at 1.5 m for diffuse-field head & pinna averages.
    let n_pts = 600usize;
    let golden = PI * (1.0 + 5.0f64.sqrt());
    let mut head_pow = vec![0.0f64; n_bins];
    let mut pinna_pow = vec![0.0f64; n_bins];
    for idx in 0..n_pts {
        let i = idx as f64 + 0.5;
        let z = 1.0 - 2.0 * i / (n_pts as f64);
        let ring = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * i;
        let p = [1.5 * ring * phi.cos(), 1.5 * ring * phi.sin(), 1.5 * z];
        let r = 1.5;
        let (_, _, theta) = ear_paths(p, 0.0);
        let pol = polar_deg(p);
        let w = cue_weight(p, r, 0);
        for k in 0..n_bins {
            let sdb = shadow_db_at(f[k], theta[0], r);
            let pdb = pinna_db_at(lf[k], pol, w);
            head_pow[k] += 10.0f64.powf(sdb / 10.0);
            pinna_pow[k] += 10.0f64.powf(pdb / 10.0);
        }
    }
    let inv_n = 1.0 / (n_pts as f64);
    let head_df: Vec<f64> = head_pow.iter().map(|&p| 10.0 * (p * inv_n).log10()).collect();
    let pinna_df: Vec<f64> = pinna_pow.iter().map(|&p| 10.0 * (p * inv_n).log10()).collect();

    let close_filters = [
        Biquad::lowshelf(sr, 175.0, 5.5, 0.707),
        Biquad::peak(sr, 430.0, -4.5, 0.95),
        Biquad::peak(sr, 3100.0, 1.8, 1.3),
        Biquad::highshelf(sr, (sr as f64 * 0.25).min(4800.0), 3.0, 0.707),
    ];
    let mut close = Vec::with_capacity(n_bins);
    let mut mouth = Vec::with_capacity(n_bins);
    let mut air = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        let z_inv = C64::from_polar(1.0, -2.0 * PI * f[k] / (sr as f64));
        let mut cdb = 0.0;
        for bq in &close_filters {
            cdb += 20.0 * (bq.response(z_inv).norm() + 1e-12).log10();
        }
        close.push(cdb);
        mouth.push(interp_linear(&MOUTH_LOG2_F, &MOUTH_DB, lf[k]));
        air.push(1.0e-9 * f[k] * f[k] + 3.0e-6 * f[k]);
    }

    let grid = Arc::new(FreqGrid {
        f,
        lf,
        head_df,
        pinna_df,
        close,
        mouth,
        air,
    });
    map.lock().insert(sr, Arc::clone(&grid));
    grid
}

// -- Close-Ear Pressure & Contact Renderers --------------------------------

/// Cupped-hand ASMR acoustic coupling (applied only to the ipsilateral near ear; contralateral ear stays naturally open):
/// - Primary palm-ear Helmholtz / quarter-wave cavity warmth peak: `~460 Hz`, `Q ~= 2.1`, `+4.2 dB * cup`
/// - Secondary cavity resonance peak: `~1.28 kHz`, `Q ~= 2.4`, `+2.3 dB * cup`
/// - Palm occlusion HF roll-off: `>3.1 kHz` highshelf `-5.5 dB * cup`
/// - Ultra-short internal palm-cavity micro-coupling echoes: `7.4 ms @ -14.5 dB * cup` and `13.2 ms @ -18.5 dB * cup` (low-passed, never room reverb).
pub fn apply_ear_cavity_resonance(
    stereo: &[[f64; 2]],
    sr: u32,
    where_fn: impl Fn(f64) -> [f64; 3],
    strength: Option<f64>,
) -> Vec<[f64; 2]> {
    if stereo.is_empty() || strength == Some(0.0) {
        return stereo.to_vec();
    }
    let n = stereo.len();
    let k_count = n / HOP + 2;
    let ears = [[-HEAD_RADIUS_M, 0.0, 0.0], [HEAD_RADIUS_M, 0.0, 0.0]];
    let mut centers = Vec::with_capacity(k_count);
    let mut cup_k = [Vec::with_capacity(k_count), Vec::with_capacity(k_count)];
    let mut max_cup = [0.0f64; 2];

    for k in 0..k_count {
        let c = (k * HOP) as f64;
        centers.push(c);
        let pos = where_fn(c / sr as f64);
        let d0 = norm3([pos[0] - ears[0][0], pos[1] - ears[0][1], pos[2] - ears[0][2]]);
        let d1 = norm3([pos[0] - ears[1][0], pos[1] - ears[1][1], pos[2] - ears[1][2]]);
        let (near_e, d_near) = if d0 <= d1 { (0usize, d0) } else { (1usize, d1) };
        let prox_raw = ((0.14 - d_near) / 0.11).clamp(0.0, 1.0);
        let prox = prox_raw * prox_raw * (3.0 - 2.0 * prox_raw);

        let cup = match strength {
            Some(s) => {
                let s = s.clamp(0.0, 1.0);
                if d_near < 0.14 {
                    s
                } else {
                    let far_scale = ((0.30 - d_near) / 0.16).clamp(0.35, 1.0);
                    s * far_scale
                }
            }
            None => {
                if d_near < 0.14 {
                    0.42 * prox
                } else {
                    0.0
                }
            }
        };

        let mut ch = [0.0f64; 2];
        if (d0 - d1).abs() < 1e-4 {
            ch[0] = cup * 0.5;
            ch[1] = cup * 0.5;
        } else {
            ch[near_e] = cup;
        }
        for e in 0..2 {
            max_cup[e] = max_cup[e].max(ch[e]);
            cup_k[e].push(ch[e]);
        }
    }

    if max_cup[0] <= 1e-6 && max_cup[1] <= 1e-6 {
        return stereo.to_vec();
    }

    let mut out = stereo.to_vec();
    let d1_samp = ((0.0074 * sr as f64).round() as usize).max(1);
    let d2_samp = ((0.0132 * sr as f64).round() as usize).max(d1_samp + 1);
    let g1 = 10.0f64.powf(-14.5 / 20.0);
    let g2 = 10.0f64.powf(-18.5 / 20.0);
    let refl_lp = [
        Biquad::highpass(sr, 140.0, 0.70710678),
        Biquad::lowpass(sr, 2200.0, 0.70710678),
    ];

    for e in 0..2 {
        let ref_cup = max_cup[e];
        if ref_cup <= 1e-6 {
            continue;
        }
        let dry: Vec<f64> = stereo.iter().map(|s| s[e]).collect();
        let cavity_eq = [
            Biquad::peak(sr, 460.0, 4.2 * ref_cup, 2.1),
            Biquad::peak(sr, 1280.0, 2.3 * ref_cup, 2.4),
            Biquad::highshelf(sr, 3100.0, -5.5 * ref_cup, 0.707),
        ];
        let eq_sig = apply_biquads(&dry, &cavity_eq);
        let soft_refl = apply_biquads(&eq_sig, &refl_lp);

        for i in 0..n {
            let cup_i = interp_linear(&centers, &cup_k[e], i as f64).clamp(0.0, 1.0);
            let mix = (cup_i / ref_cup).clamp(0.0, 1.0);
            let mut y = dry[i] + mix * (eq_sig[i] - dry[i]);
            if i >= d1_samp {
                y += cup_i * g1 * soft_refl[i - d1_samp];
            }
            if i >= d2_samp {
                y += cup_i * g2 * soft_refl[i - d2_samp];
            }
            out[i][e] = y;
        }
    }
    out
}

/// Default (`strength: None`) applies gentle `< 0.14m` ear-cavity warmth + near-ear bass lift & peak safety;
/// explicit `Some(s)` applies ipsilateral palm-cupped ASMR ear-cavity resonance while keeping the contralateral ear open.
pub fn apply_ear_pressure(
    stereo: &[[f64; 2]],
    sr: u32,
    where_fn: impl Fn(f64) -> [f64; 3],
    strength: Option<f64>,
) -> Vec<[f64; 2]> {
    if stereo.is_empty() || strength == Some(0.0) {
        return stereo.to_vec();
    }
    let mut out = apply_ear_cavity_resonance(stereo, sr, &where_fn, strength);
    let n = out.len();
    let k_count = n / HOP + 2;
    let ears = [[-HEAD_RADIUS_M, 0.0, 0.0], [HEAD_RADIUS_M, 0.0, 0.0]];
    let mut centers = Vec::with_capacity(k_count);
    let mut grip = [Vec::with_capacity(k_count), Vec::with_capacity(k_count)];
    let mut any_grip = false;
    let amount = strength.unwrap_or(0.55).clamp(0.0, 1.0);

    for k in 0..k_count {
        let c = (k * HOP) as f64;
        centers.push(c);
        let pos = where_fn(c / sr as f64);
        for e in 0..2 {
            let d = norm3([
                pos[0] - ears[e][0],
                pos[1] - ears[e][1],
                pos[2] - ears[e][2],
            ]);
            let g = ((0.085 - d) / 0.052).clamp(0.0, 1.0);
            if g > 0.0 {
                any_grip = true;
            }
            grip[e].push(amount * g * g * (3.0 - 2.0 * g));
        }
    }

    if strength.is_none() && any_grip {
        let dry0: Vec<f64> = out.iter().map(|s| s[0]).collect();
        let dry1: Vec<f64> = out.iter().map(|s| s[1]).collect();
        let warm_f = [Biquad::lowshelf(sr, 220.0, 3.2, 0.707)];
        let w0 = apply_biquads(&dry0, &warm_f);
        let w1 = apply_biquads(&dry1, &warm_f);
        for i in 0..n {
            let t = i as f64;
            let wet0 = interp_linear(&centers, &grip[0], t);
            let wet1 = interp_linear(&centers, &grip[1], t);
            out[i][0] = dry0[i] + wet0 * (w0[i] - dry0[i]);
            out[i][1] = dry1[i] + wet1 * (w1[i] - dry1[i]);
        }
    }

    // Gentle peak safety ceiling for close-ear signals
    let mut gains = vec![1.0f64; n];
    let mut any_sharp = false;
    for i in 0..n {
        let peak = out[i][0].abs().max(out[i][1].abs());
        let ceiling = 0.88;
        if peak > ceiling {
            gains[i] = ceiling / peak;
            any_sharp = true;
        }
    }
    if any_sharp {
        let step = ((sr as f64 * 0.010).round() as usize).max(1);
        let nb = (n + step - 1) / step;
        let mut bmin = vec![1.0f64; nb];
        for b in 0..nb {
            let lo = b * step;
            let hi = (lo + step).min(n);
            let mut m = 1.0f64;
            for &g in &gains[lo..hi] {
                if g < m {
                    m = g;
                }
            }
            bmin[b] = m;
        }
        let mut starts = Vec::with_capacity(nb);
        let mut sm = Vec::with_capacity(nb);
        for b in 0..nb {
            starts.push((b * step) as f64);
            let prev = bmin[b.saturating_sub(1)];
            let cur = bmin[b];
            let next = bmin[(b + 1).min(nb - 1)];
            sm.push(prev.min(cur).min(next));
        }
        for i in 0..n {
            let g = interp_linear(&starts, &sm, i as f64);
            out[i][0] *= g;
            out[i][1] *= g;
        }
    }
    out
}

pub fn render_heartbeat(mono: &[f64], sr: u32, pos: [f64; 3], spl: f64) -> Vec<[f64; 2]> {
    if mono.is_empty() {
        return Vec::new();
    }
    let gain = 10.0f64.powf(level_db(spl, norm3(pos)) / 20.0);
    if pos[0].abs() < 0.05 && pos[1] > 0.0 {
        let bone = apply_biquads(mono, &[Biquad::lowpass(sr, 155.0, 0.70710678)]);
        let cloth = apply_biquads_zero_phase(
            &bone,
            &[
                Biquad::highpass(sr, 70.0, 0.70710678),
                Biquad::lowpass(sr, 185.0, 0.70710678),
            ],
        );
        let sign = if pos[0] > 0.0 { 1.0 } else if pos[0] < 0.0 { -1.0 } else { 0.0 };
        let bias = 10.0f64.powf(sign * 0.75 / 40.0);
        return bone
            .iter()
            .zip(cloth.iter())
            .map(|(&b, &c)| {
                let s = 0.62 * gain * (b + 0.10 * c);
                [s / bias, s * bias]
            })
            .collect();
    }
    if pos[1] < -0.05 {
        let bone = apply_biquads(mono, &[Biquad::lowpass(sr, 130.0, 0.70710678)]);
        let cloth = apply_biquads_zero_phase(
            &bone,
            &[
                Biquad::highpass(sr, 60.0, 0.70710678),
                Biquad::lowpass(sr, 165.0, 0.70710678),
            ],
        );
        let sign = if pos[0] > 0.0 { 1.0 } else if pos[0] < 0.0 { -1.0 } else { 0.0 };
        let bias = 10.0f64.powf(sign * 0.6 / 40.0);
        return bone
            .iter()
            .zip(cloth.iter())
            .map(|(&b, &c)| {
                let s = 0.44 * gain * (b + 0.14 * c);
                [s / bias, s * bias]
            })
            .collect();
    }
    let near = apply_biquads(mono, &[Biquad::lowpass(sr, 185.0, 0.70710678)]);
    let far = apply_biquads(&near, &[Biquad::highshelf(sr, 95.0, -4.0, 0.707)]);
    let left = pos[0] < 0.0;
    near.iter()
        .zip(far.iter())
        .map(|(&n, &f)| {
            if left {
                [gain * n, gain * 0.72 * f]
            } else {
                [gain * 0.72 * f, gain * n]
            }
        })
        .collect()
}

/// Render close-up oral and 2cm ear-whispered breaths (kiss, puff, ear lick, ear bite, swallow, lip smack, pant, soft moan).
pub fn render_close_oral(
    mono: &[f64],
    sr: u32,
    pos: [f64; 3],
    spl: f64,
    kind: &str,
) -> Vec<[f64; 2]> {
    if mono.is_empty() {
        return Vec::new();
    }
    let n = mono.len();
    let left = pos[0] < 0.0;
    let gain = 10.0f64.powf(level_db(spl, norm3(pos)) / 20.0);

    let (d, _, _) = ear_paths([pos[0].abs().max(0.02), pos[1], pos[2]], 0.015);
    let mut out = if kind == "puff" {
        let air = apply_biquads(
            mono,
            &[
                Biquad::highpass(sr, 35.0, 0.70710678),
                Biquad::lowpass(sr, 11000.0, 0.70710678),
                Biquad::peak(sr, 2800.0, -5.0, 0.85),
            ],
        );
        let far = apply_biquads(&air, &[Biquad::lowpass(sr, 2400.0, 0.70710678)]);
        let delay = ((d[0] - d[1]).abs() / SPEED_OF_SOUND * sr as f64).round() as usize;
        let sq: Vec<f64> = mono.iter().map(|v| v * v).collect();
        let half_w = ((sr as f64 * 0.045).round() as usize).max(1);
        let rms: Vec<f64> = moving_average_same(&sq, half_w)
            .into_iter()
            .map(|v| v.max(0.0).sqrt())
            .collect();
        let mut rng = StdRng::seed_from_u64(232);
        let nf = [
            Biquad::highpass(sr, 55.0, 0.70710678),
            Biquad::lowpass(sr, 210.0, 0.70710678),
            Biquad::highpass(sr, 55.0, 0.70710678),
            Biquad::lowpass(sr, 210.0, 0.70710678),
        ];
        let noise = apply_biquads(&randn_vec(&mut rng, n), &nf);
        let n_rms = (noise.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt().max(1e-9);
        (0..n)
            .map(|i| {
                let l_air = if i >= delay { far[i - delay] } else { 0.0 };
                let warm = 0.16 * rms[i] * noise[i] / n_rms;
                [0.64 * 0.42 * l_air + 0.10 * warm, air[i] + warm]
            })
            .collect::<Vec<[f64; 2]>>()
    } else if matches!(kind, "pant" | "soft_moan") {
        // 2cm near-ear breath/moan: keep 85-7200 Hz warm vocal airflow without room wall reflections.
        let near = apply_biquads(
            mono,
            &[
                Biquad::highpass(sr, 85.0, 0.70710678),
                Biquad::lowshelf(sr, 210.0, 3.2, 0.707),
                Biquad::lowpass(sr, 7200.0, 0.70710678),
            ],
        );
        let far = apply_biquads(&near, &[Biquad::lowpass(sr, 2600.0, 0.70710678)]);
        let centered = pos[0].abs() < 0.035;
        let delay = ((d[0] - d[1]).abs() / SPEED_OF_SOUND * sr as f64).round() as usize;
        let far_gain = if centered { 0.90 } else { 0.36 };
        (0..n)
            .map(|i| {
                if centered {
                    let m = 0.94 * near[i];
                    [m, m]
                } else {
                    let l = if i >= delay { far_gain * far[i - delay] } else { 0.0 };
                    [l, near[i]]
                }
            })
            .collect()
    } else {
        let centered = matches!(kind, "kiss_lips" | "deep_kiss");
        let far_lp = if matches!(kind, "kiss_cheek" | "kiss_lips" | "deep_kiss") {
            4200.0
        } else {
            2100.0
        };
        let far = apply_biquads(mono, &[Biquad::lowpass(sr, far_lp, 0.70710678)]);
        let delay = ((d[0] - d[1]).abs() / SPEED_OF_SOUND * sr as f64).round() as usize;
        let far_gain = if centered {
            0.92
        } else if matches!(kind, "kiss_cheek") {
            0.58
        } else {
            0.34
        };
        (0..n)
            .map(|i| {
                let l = if centered {
                    mono[i]
                } else if i >= delay {
                    far_gain * far[i - delay]
                } else {
                    0.0
                };
                let r = mono[i];
                if centered {
                    let m = 0.5 * (l + r);
                    [m, m]
                } else {
                    [l, r]
                }
            })
            .collect()
    };

    if kind == "kiss_cheek" {
        let contact = apply_biquads(
            mono,
            &[
                Biquad::highpass(sr, 150.0, 0.70710678),
                Biquad::lowpass(sr, 650.0, 0.70710678),
            ],
        );
        for (o, &c) in out.iter_mut().zip(contact.iter()) {
            o[0] += c * 0.04;
            o[1] += c * 0.065;
        }
    } else if matches!(kind, "deep_kiss" | "ear_lick" | "ear_bite") {
        let contact = apply_biquads(
            mono,
            &[
                Biquad::highpass(sr, 140.0, 0.70710678),
                Biquad::lowpass(sr, 620.0, 0.70710678),
            ],
        );
        let (wl, wr) = if kind == "deep_kiss" {
            (0.07, 0.07)
        } else {
            (0.04, 0.065)
        };
        for (o, &c) in out.iter_mut().zip(contact.iter()) {
            o[0] += c * wl;
            o[1] += c * wr;
        }
    }

    for o in &mut out {
        if left {
            o.swap(0, 1);
        }
        o[0] *= gain;
        o[1] *= gain;
    }
    out
}

// -- Main Path Renderer ----------------------------------------------------

/// Typed render options for `render_path` / `render_path_with_scratch` / `render_path_inner` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct PathRenderParams {
    pub sr: u32,
    pub size: f64,
    pub voice: bool,
    pub profile: RenderProfile,
    pub voice_air: bool,
}

/// Reusable scratch & output buffers for zero-allocation hot-path binaural rendering.
pub struct PathRenderBuffers<'a> {
    pub scratch: &'a mut BinauralScratch,
    pub out: &'a mut Vec<[f64; 2]>,
}

/// Streaming context passed to `render_path_inner` (<= 5 params).
pub(crate) struct PathRenderCtx<'a> {
    pub scratch: &'a mut BinauralScratch,
    pub out: &'a mut Vec<[f64; 2]>,
    pub stream: Option<RenderWindow<'a>>,
}

/// Renders a mono signal moving along `where_fn(t_sec) -> [x, y, z]` into stereo `Vec<[f64; 2]>`.
/// Uses preallocated `BinauralScratch` + AVX2/FMA FFT/HRTF convolution/OLA kernels (zero hot-path heap allocs when reused).
pub fn render_path(
    mono: &[f64],
    params: PathRenderParams,
    where_fn: impl Fn(f64) -> [f64; 3],
    spl_fn: impl Fn(f64) -> f64,
) -> Vec<[f64; 2]> {
    let mut scratch = BinauralScratch::new(params.sr);
    let mut out = vec![[0.0f64; 2]; mono.len()];
    render_path_with_scratch(
        mono,
        params,
        where_fn,
        spl_fn,
        PathRenderBuffers {
            scratch: &mut scratch,
            out: &mut out,
        },
    );
    out
}

/// Zero-allocation hot-path binaural render entry (caller reuses `BinauralScratch` and `out` buffer).
pub fn render_path_with_scratch(
    mono: &[f64],
    params: PathRenderParams,
    where_fn: impl Fn(f64) -> [f64; 3],
    spl_fn: impl Fn(f64) -> f64,
    bufs: PathRenderBuffers<'_>,
) {
    render_path_inner(
        mono,
        params,
        where_fn,
        spl_fn,
        PathRenderCtx {
            scratch: bufs.scratch,
            out: bufs.out,
            stream: None,
        },
    );
}

pub(crate) struct RenderWindow<'a> {
    pub cancel: &'a std::sync::atomic::AtomicBool,
    pub offset: usize,
    pub whisper_start: &'a mut Option<usize>,
    pub advance: usize,
    pub noise: &'a mut StdRng,
}

pub(crate) fn render_path_inner(
    mono: &[f64],
    params: PathRenderParams,
    where_fn: impl Fn(f64) -> [f64; 3],
    spl_fn: impl Fn(f64) -> f64,
    ctx: PathRenderCtx<'_>,
) {
    let PathRenderParams {
        sr,
        size,
        voice,
        profile,
        voice_air,
    } = params;
    let PathRenderCtx {
        scratch,
        out,
        mut stream,
    } = ctx;
    let n = mono.len();
    out.resize(n, [0.0f64; 2]);
    if n == 0 {
        return;
    }
    scratch.ensure_sr(sr);
    let g = freq_grid(sr);
    let n_bins = g.f.len();
    let k_count = n / HOP + 2;

    let mut centers = Vec::with_capacity(k_count);
    let mut t_k = Vec::with_capacity(k_count);
    let mut p = Vec::with_capacity(k_count);
    let mut spl_k = Vec::with_capacity(k_count);
    let mut r = Vec::with_capacity(k_count);
    let mut gain = Vec::with_capacity(k_count);
    let mut d = Vec::with_capacity(k_count);
    let mut d_eff = Vec::with_capacity(k_count);
    let mut theta = Vec::with_capacity(k_count);
    let mut toward = Vec::with_capacity(k_count);

    for k in 0..k_count {
        let c = (k * HOP) as f64;
        let tk = c / (sr as f64);
        let pk = where_fn(tk);
        let sk = spl_fn(tk);
        let rk = norm3(pk).max(HEAD_RADIUS_M * 1.05);
        let (dk, dek, thk) = ear_paths(pk, size);
        centers.push(c);
        t_k.push(tk);
        p.push(pk);
        spl_k.push(sk);
        r.push(rk);
        gain.push(10.0f64.powf(level_db(sk, rk) / 20.0));
        d.push(dk);
        d_eff.push(dek);
        theta.push(thk);
        toward.push([-pk[0] / rk, -pk[1] / rk, -pk[2] / rk]);
    }

    let mut facing = toward.clone();
    if voice && k_count > 1 {
        for k in 0..k_count {
            let (p0, p1, dt) = if k == 0 {
                (p[0], p[1], (t_k[1] - t_k[0]).max(1e-6))
            } else if k + 1 == k_count {
                (p[k - 1], p[k], (t_k[k] - t_k[k - 1]).max(1e-6))
            } else {
                (p[k - 1], p[k + 1], (t_k[k + 1] - t_k[k - 1]).max(1e-6))
            };
            let vel = [(p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt, (p1[2] - p0[2]) / dt];
            let spd = norm3(vel);
            let blend = (spd / 0.5).clamp(0.0, 1.0) * 0.9 / spd.max(1e-6);
            let f = [
                toward[k][0] + vel[0] * blend,
                toward[k][1] + vel[1] * blend,
                toward[k][2] + vel[2] * blend,
            ];
            let fnm = norm3(f).max(1e-9);
            facing[k] = [f[0] / fnm, f[1] / fnm, f[2] / fnm];
        }
    }

    let oral = profile == RenderProfile::Oral;
    let contact = profile == RenderProfile::Contact;
    let mut soft = vec![0.0; k_count];
    let mut whisper = vec![[0.0; 2]; k_count];
    let mut soft_max = 0.0f64;
    let mut whisper_max = 0.0f64;
    for k in 0..k_count {
        let s = if voice && !oral {
            ((REF_SPL - spl_k[k]) / 22.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        soft[k] = s;
        soft_max = soft_max.max(s);
        for e in 0..2 {
            let w = s * ((0.14 - d[k][e]) / 0.11).clamp(0.0, 1.0);
            whisper[k][e] = w;
            whisper_max = whisper_max.max(w);
        }
    }

    let x_owned: Option<Vec<f64>>;
    let x: &[f64] = if soft_max > 0.1 || whisper_max > 0.5 {
        let mut xv = mono.to_vec();
        if soft_max > 0.1 {
            let lifted = micro_dynamics_breath_lift(&xv, sr, 8.5, 0.34);
            let lift_k: Vec<f64> = (0..k_count)
                .map(|k| whisper[k][0].max(whisper[k][1]).max(0.35 * soft[k]))
                .collect();
            for i in 0..n {
                let lf = interp_linear(&centers, &lift_k, i as f64);
                xv[i] += (lifted[i] - xv[i]) * lf;
            }
        }
        if whisper_max > 0.5 {
            // One absolute onset per utterance, including samples re-rendered
            // as overlap. A wholly silent packet cannot establish an onset.
            let offset = stream.as_ref().map_or(0, |s| s.offset);
            let mut local_start = None;
            let onset = stream.as_mut().map_or(&mut local_start, |s| &mut *s.whisper_start);
            if onset.is_none() {
                let peak = xv.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
                if peak > 0.0 {
                    let first = xv.iter().position(|&v| v.abs() >= 0.01 * peak).unwrap_or(0);
                    *onset = Some((offset + first).saturating_sub((sr as f64 * 0.003).round() as usize));
                }
            }
            if let Some(start) = *onset {
                let span = (sr as f64 * 0.090).round() as usize;
                let span = if stream.is_some() { span } else { span.min(n - start) };
                let end = (start + span).saturating_sub(offset).min(n);
                for (i, v) in xv[..end].iter_mut().enumerate() {
                    if offset + i < start {
                        *v = 0.0;
                    } else if span > 1 {
                        let t = (offset + i - start) as f64 / (span - 1) as f64;
                        let s = (0.5 * PI * t).sin();
                        *v *= s * s;
                    }
                }
            }
        }
        x_owned = Some(xv);
        x_owned.as_deref().unwrap()
    } else {
        mono
    };

    // Direct sound: AVX2 Hann-windowed overlap-add with precomputed FftPlanF64 & zero-alloc scratch
    let padded_len = WIN / 2 + n + k_count * HOP + WIN;
    let total_out = (k_count + NFFT / HOP) * HOP;
    scratch.prepare_buffers(padded_len, total_out);
    scratch.padded[WIN / 2..WIN / 2 + n].copy_from_slice(x);
    let half = NFFT / 2;

    for k in 0..k_count {
        if stream.as_ref().is_some_and(|s| s.cancel.load(std::sync::atomic::Ordering::Acquire)) {
            out.clear();
            return;
        }
        let c = k * HOP;
        scratch.fft_re.fill(0.0);
        scratch.fft_im.fill(0.0);
        wife_infer::cpu_simd::window_mul_f64_simd(
            &scratch.padded[c..c + WIN],
            &scratch.window,
            &mut scratch.fft_re[OFF..OFF + WIN],
        );
        scratch
            .fft_plan
            .forward_inplace(&mut scratch.fft_re, &mut scratch.fft_im);
        scratch.spec_re.copy_from_slice(&scratch.fft_re[..n_bins]);
        scratch.spec_im.copy_from_slice(&scratch.fft_im[..n_bins]);

        let pk = p[k];
        let rk = r[k];
        let el = (pk[2] / rk).clamp(-1.0, 1.0).asin();
        let sh_delay = 0.175 * (1.0 + el.sin()) / SPEED_OF_SOUND;
        let sh_gain = if oral || contact {
            0.0
        } else {
            0.28 * ((el.to_degrees() + 30.0) / 60.0).clamp(0.0, 1.0)
        };
        let mouth_k = if voice {
            let dot = facing[k][0] * toward[k][0]
                + facing[k][1] * toward[k][1]
                + facing[k][2] * toward[k][2];
            (1.0 - dot) * 0.5
        } else {
            0.0
        };
        let key = ResponseKey { position: pk, spl: spl_k[k], size, mouth: mouth_k, voice, profile };
        let reuse = scratch.response == Some(key);
        let pol = polar_deg(pk);
        let overhead = ((pol - 65.0) / 25.0).clamp(0.0, 1.0);
        let up = pol.to_radians().sin().clamp(0.0, 1.0);
        let sin_el_pos = el.sin().max(0.0);

        for e in 0..2 {
            if !reuse {
                let weight = cue_weight(pk, rk, e);
                let far_factor = ((d[k][e] - 0.55) / 1.25).clamp(0.0, 1.0) * 1.2;
                let amp = gain[k] * rk / d_eff[k][e];
                let away = ((if e == 0 { 1.0 } else { -1.0 }) * pk[0] / rk).max(0.0);
                let sg_ear = sh_gain * (1.0 - 0.5 * away);
                let delay_s = d[k][e] / SPEED_OF_SOUND;

                for b in 0..n_bins {
                    let fk = g.f[b];
                    let lfk = g.lf[b];
                    let mut db = shadow_db_at(fk, theta[k][e], rk) - g.head_df[b]
                        + CUE_ENHANCE * (pinna_db_at(lfk, pol, weight) - weight * g.pinna_df[b])
                        - mouth_k * g.mouth[b]
                        - d[k][e] * g.air[b]
                        - far_factor * shelf(lfk, 4800.0, 0.60)
                        + whisper[k][e] * g.close[b];
                    if overhead > 0.0 {
                        let oh_db = weight
                            * overhead
                            * up
                            * (1.4 * bell(lfk, 7200.0 + 1000.0 * up, 0.12)
                                - 1.0 * bell(lfk, 5400.0, 0.30));
                        db += CUE_ENHANCE * oh_db;
                    }
                    if contact {
                        let z = (fk - 8100.0) / 1050.0;
                        db -= 4.0 * sin_el_pos * (-0.5 * z * z).exp();
                    }
                    let mag = amp * 10.0f64.powf(db / 20.0);
                    let (s_ph, c_ph) = (-scratch.w_bins[b] * delay_s).sin_cos();
                    let ph_re = mag * c_ph;
                    let ph_im = mag * s_ph;
                    if sg_ear > 0.0 {
                        let rmag = sg_ear * scratch.shoulder_lp[b];
                        let (sr_v, cr_v) = (-scratch.w_bins[b] * sh_delay).sin_cos();
                        let base_re = 1.0 + rmag * cr_v;
                        let base_im = rmag * sr_v;
                        scratch.h_re[e][b] = base_re * ph_re - base_im * ph_im;
                        scratch.h_im[e][b] = base_re * ph_im + base_im * ph_re;
                    } else {
                        scratch.h_re[e][b] = ph_re;
                        scratch.h_im[e][b] = ph_im;
                    }
                }
            }

            wife_infer::cpu_simd::complex_mul_f64_simd(
                &scratch.spec_re,
                &scratch.spec_im,
                &scratch.h_re[e],
                &scratch.h_im[e],
                &mut scratch.ear_re[..n_bins],
                &mut scratch.ear_im[..n_bins],
            );
            scratch.ear_im[0] = 0.0;
            scratch.ear_im[half] = 0.0;
            for b in 1..half {
                scratch.ear_re[NFFT - b] = scratch.ear_re[b];
                scratch.ear_im[NFFT - b] = -scratch.ear_im[b];
            }
            scratch
                .fft_plan
                .inverse_inplace(&mut scratch.ear_re, &mut scratch.ear_im);
            let base = k * HOP;
            if e == 0 {
                wife_infer::cpu_simd::ola_add_f64_simd(
                    &mut scratch.acc_l[base..base + NFFT],
                    &scratch.ear_re,
                );
            } else {
                wife_infer::cpu_simd::ola_add_f64_simd(
                    &mut scratch.acc_r[base..base + NFFT],
                    &scratch.ear_re,
                );
            }
        }
        scratch.response = Some(key);
    }

    let skip = WIN / 2 + OFF;
    for i in 0..n {
        out[i] = [scratch.acc_l[skip + i], scratch.acc_r[skip + i]];
    }
    if oral || contact {
        return;
    }

    // Warm near-field breath air right at the listener's ear.
    let mut puff_k = [Vec::with_capacity(k_count), Vec::with_capacity(k_count)];
    let mut puff_max = 0.0f64;
    for k in 0..k_count {
        let s3 = (soft[k] * 3.0).clamp(0.0, 1.0);
        for e in 0..2 {
            let pk = 1.75 * whisper[k][e] + 0.3 * ((0.30 - d[k][e]) / 0.16).clamp(0.0, 1.0) * s3;
            puff_max = puff_max.max(pk);
            puff_k[e].push(pk * gain[k] * r[k] / d_eff[k][e]);
        }
    }
    if voice_air && puff_max > 0.05 {
        let air = apply_biquads(
            x,
            &[
                Biquad::highpass(sr, (sr as f64 * 0.30).min(3800.0), 0.70710678),
                Biquad::lowpass(sr, (sr as f64 * 0.45).min(11500.0), 0.70710678),
            ],
        );
        let win_air = ((sr as f64 * 0.025) as usize).max(1);
        let sq: Vec<f64> = air.iter().map(|v| v * v).collect();
        let air_env: Vec<f64> = moving_average_same(&sq, win_air)
            .into_iter()
            .map(|v| (v + 1e-12).sqrt())
            .collect();
        // A retained overlap starts on an even hop. Save the exact Box-Muller
        // generator state at that boundary instead of restarting the air noise.
        let random = if let Some(window) = stream {
            let mut values = randn_vec(window.noise, window.advance);
            values.extend(randn_vec(&mut window.noise.clone(), n - window.advance));
            values
        } else {
            randn_vec(&mut StdRng::seed_from_u64(12345), n)
        };
        let noise = apply_biquads(
            &random,
            &[
                Biquad::highpass(sr, 65.0, 0.70710678),
                Biquad::lowpass(sr, 175.0, 0.70710678),
            ],
        );
        for i in 0..n {
            let fi = i as f64;
            let base = noise[i] * air_env[i];
            out[i][0] += base * interp_linear(&centers, &puff_k[0], fi);
            out[i][1] += base * interp_linear(&centers, &puff_k[1], fi);
        }
    }
}

// -- AirPods Pro 3 pinna compensation, externalization, SPL lock, and single-stream stitcher --

/// Acoustic compensation profile for binaural headphone playback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HeadphoneAcousticProfile {
    /// Flat passthrough for studio/open-back/generic headphones.
    Neutral,
    /// Concha bypass and ear-canal standing-wave compensation for sealed in-ear silicone tips.
    #[default]
    InEarSilicon,
}

/// Sealed in-ear silicone tip concha-bypass compensation and standing-wave EQ.
pub fn in_ear_silicon_pinna_eq(sr: u32) -> [Biquad; 4] {
    [
        Biquad::peak(sr, 1650.0, 1.1, 1.05),
        Biquad::peak(sr, 3550.0, 1.4, 1.25),
        Biquad::peak(sr, 8000.0, -1.8, 1.45),
        Biquad::highshelf(sr, (sr as f64 * 0.26).min(11200.0), 0.8, 0.707),
    ]
}

/// Cross-ear micro-diffraction externalization: injects `-21.5 dB`, `0.42 ms` delayed, `160-2400 Hz` band-limited head diffraction into the contralateral ear
/// to avoid dead-vacuum in-head collapse on single-ear whispers while preserving `> 2.0x` interaural pressure ratio.
pub fn apply_externalization_cues(stereo: &[[f64; 2]], sr: u32) -> Vec<[f64; 2]> {
    if stereo.is_empty() {
        return Vec::new();
    }
    let n = stereo.len();
    let delay = ((0.00042 * sr as f64).round() as usize).max(1);
    let xfeed_filters = [
        Biquad::highpass(sr, 160.0, 0.70710678),
        Biquad::lowpass(sr, 2400.0, 0.70710678),
    ];
    let c0: Vec<f64> = stereo.iter().map(|s| if s[0].is_finite() { s[0] } else { 0.0 }).collect();
    let c1: Vec<f64> = stereo.iter().map(|s| if s[1].is_finite() { s[1] } else { 0.0 }).collect();
    let xf0 = apply_biquads(&c0, &xfeed_filters);
    let xf1 = apply_biquads(&c1, &xfeed_filters);
    let k = 0.084; // -21.5 dB
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let cross_from_r = if i >= delay { k * xf1[i - delay] } else { 0.0 };
        let cross_from_l = if i >= delay { k * xf0[i - delay] } else { 0.0 };
        out.push([c0[i] + cross_from_r, c1[i] + cross_from_l]);
    }
    out
}

#[inline]
fn soft_knee_ceiling(x: f64, knee: f64, ceiling: f64) -> f64 {
    let a = x.abs();
    if a <= knee {
        return x;
    }
    let span = (ceiling - knee).max(1e-4);
    let over = (a - knee) / span;
    (knee + span * (over / (1.0 + over))).copysign(x)
}

/// Pure-DSP headphone SPL safety lock (no hardware calls).
#[derive(Debug, Clone, Copy)]
pub struct HeadsetSplLock {
    pub limit_spl_db: f64,
    pub peak_spl_db: f64,
    pub fullscale_spl_db: f64,
    pub ceiling_linear: f64,
    pub profile: HeadphoneAcousticProfile,
}

impl Default for HeadsetSplLock {
    fn default() -> Self {
        Self {
            limit_spl_db: DEFAULT_MAX_LISTENING_SPL_DB,
            peak_spl_db: DEFAULT_MAX_LISTENING_SPL_DB + 10.0,
            fullscale_spl_db: HEADSET_NOMINAL_FULLSCALE_SPL_DB,
            ceiling_linear: 0.88,
            profile: HeadphoneAcousticProfile::default(),
        }
    }
}

impl HeadsetSplLock {
    pub fn with_endpoint_attenuation(limit_spl_db: f64, ref_spl_db: f64, attenuation_db: f64) -> Self {
        Self {
            limit_spl_db,
            peak_spl_db: limit_spl_db + 10.0,
            fullscale_spl_db: ref_spl_db + attenuation_db,
            ceiling_linear: 0.88,
            profile: HeadphoneAcousticProfile::default(),
        }
    }

    /// Compute loudest-ear 350 ms sliding `(rms_dbfs, peak_dbfs)` on stereo input.
    pub fn measure_dbfs(stereo: &[[f64; 2]], sr: u32) -> (f64, f64) {
        if stereo.is_empty() {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        let win = ((sr as f64 * 0.35).round() as usize).max(1);
        let mut peak = 0.0f64;
        for &[l, r] in stereo {
            peak = peak.max(l.abs()).max(r.abs());
        }
        let max_pow = if stereo.len() <= win {
            let (mut s0, mut s1) = (0.0, 0.0);
            for &[l, r] in stereo {
                s0 += l * l;
                s1 += r * r;
            }
            let inv = 1.0 / (stereo.len() as f64);
            (s0 * inv).max(s1 * inv)
        } else {
            // The two prefix cursors advance in the same order as full
            // cumulative arrays, retaining identical floating-point sums.
            let (mut a0, mut a1) = (0.0, 0.0);
            let (mut prev0, mut prev1) = (0.0, 0.0);
            let inv = 1.0 / (win as f64);
            let mut mp = 0.0f64;
            for (i, &[l, r]) in stereo.iter().enumerate() {
                a0 += l * l;
                a1 += r * r;
                if i >= win {
                    let [left, right] = stereo[i - win];
                    prev0 += left * left;
                    prev1 += right * right;
                }
                if i + 1 >= win {
                    mp = mp.max((a0 - prev0) * inv).max((a1 - prev1) * inv);
                }
            }
            mp
        };
        let to_db = |amp: f64| {
            if amp > 1e-12 {
                20.0 * amp.log10()
            } else {
                f64::NEG_INFINITY
            }
        };
        (to_db(max_pow.sqrt()), to_db(peak))
    }

    pub fn compute_gain(&self, stereo: &[[f64; 2]], sr: u32) -> f64 {
        if stereo.is_empty() || self.limit_spl_db <= 0.0 {
            return 1.0;
        }
        let (rms_dbfs, peak_dbfs) = Self::measure_dbfs(stereo, sr);
        let rms_spl = self.fullscale_spl_db + rms_dbfs;
        let peak_spl = self.fullscale_spl_db + peak_dbfs;
        let ceiling_dbfs = 20.0 * self.ceiling_linear.max(0.05).log10();
        let over_db = (rms_spl - self.limit_spl_db)
            .max(peak_spl - self.peak_spl_db)
            .max(peak_dbfs - ceiling_dbfs)
            .max(0.0);
        10.0f64.powf(-over_db / 20.0)
    }

    pub fn apply(&self, stereo: &[[f64; 2]], sr: u32) -> Vec<[f32; 2]> {
        if stereo.is_empty() {
            return Vec::new();
        }
        let gain = self.compute_gain(stereo, sr);
        let knee = (self.ceiling_linear * 0.92).min(0.82);
        stereo
            .iter()
            .map(|&[l, r]| {
                let sl = soft_knee_ceiling(l * gain, knee, self.ceiling_linear);
                let sr_v = soft_knee_ceiling(r * gain, knee, self.ceiling_linear);
                [sl as f32, sr_v as f32]
            })
            .collect()
    }
}

/// Applies externalization cues, optional acoustic profile EQ, and the SPL peak safety lock.
pub fn finish_with_spl_lock(stereo: &[[f64; 2]], sr: u32, lock: &HeadsetSplLock) -> Vec<[f32; 2]> {
    finish_window(stereo, sr, lock, 0..stereo.len())
}

pub(crate) fn finish_window(
    stereo: &[[f64; 2]],
    sr: u32,
    lock: &HeadsetSplLock,
    range: std::ops::Range<usize>,
) -> Vec<[f32; 2]> {
    finish_window_with_reflections(stereo, sr, lock, range, None)
}

pub(crate) fn finish_window_with_reflections(
    stereo: &[[f64; 2]],
    sr: u32,
    lock: &HeadsetSplLock,
    range: std::ops::Range<usize>,
    reflections: Option<&mut BedroomEarlyReflections>,
) -> Vec<[f32; 2]> {
    if stereo.is_empty() {
        return Vec::new();
    }
    let ext = apply_externalization_cues(stereo, sr);
    let shaped: Vec<[f64; 2]> = match lock.profile {
        HeadphoneAcousticProfile::Neutral => ext,
        HeadphoneAcousticProfile::InEarSilicon => {
            let eq = in_ear_silicon_pinna_eq(sr);
            let c0: Vec<f64> = ext.iter().map(|s| s[0]).collect();
            let c1: Vec<f64> = ext.iter().map(|s| s[1]).collect();
            let f0 = apply_biquads(&c0, &eq);
            let f1 = apply_biquads(&c1, &eq);
            f0.into_iter().zip(f1).map(|(a, b)| [a, b]).collect()
        }
    };
    let mut window = shaped[range].to_vec();
    if let Some(rir) = reflections {
        rir.process_stream_in_place(&mut window);
    }
    lock.apply(&window, sr)
}

/// Default binaural output finisher using `HeadsetSplLock::default()`.
pub fn finish(stereo: &[[f64; 2]], sr: u32) -> Vec<[f32; 2]> {
    finish_with_spl_lock(stereo, sr, &HeadsetSplLock::default())
}

/// Click-free continuous single-stream stitcher:
/// Seamlessly joins sentence speech, breath bed, and foley slices in one 44.1 kHz stereo stream:
/// 1. Keeps first-order 20 Hz DC blocker state continuous across blocks to eliminate DC steps;
/// 2. Automatically softens abrupt `> 3.0 dB` loudness jumps across sentence boundaries;
/// 3. Uses `sin^2`/`cos^2` crossfades (default 14 ms) and tail fade-out for zero clicks/pops.
pub struct ContinuousStreamStitcher {
    sr: u32,
    crossfade_frames: usize,
    lock: HeadsetSplLock,
    dc_r: f64,
    dc_x_prev: [f64; 2],
    dc_y_prev: [f64; 2],
    tail_hold: Vec<[f32; 2]>,
    prev_active_db: Option<f64>,
}

impl ContinuousStreamStitcher {
    pub fn new(sr: u32, crossfade_ms: f64, lock: HeadsetSplLock) -> Self {
        let cf = ((sr as f64 * (crossfade_ms.max(2.0) / 1000.0)).round() as usize).max(16);
        let dc_r = (-2.0 * PI * 20.0 / (sr.max(8000) as f64)).exp();
        Self {
            sr,
            crossfade_frames: cf,
            lock,
            dc_r,
            dc_x_prev: [0.0; 2],
            dc_y_prev: [0.0; 2],
            tail_hold: Vec::new(),
            prev_active_db: None,
        }
    }

    pub fn default_44k1() -> Self {
        Self::new(44100, 14.0, HeadsetSplLock::default())
    }

    fn active_edge_db(samples: &[[f32; 2]], take_head: bool, window: usize) -> Option<f64> {
        if samples.is_empty() {
            return None;
        }
        let slice = if samples.len() <= window {
            samples
        } else if take_head {
            &samples[..window]
        } else {
            &samples[samples.len() - window..]
        };
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for &[l, r] in slice {
            let p = 0.5 * ((l as f64).powi(2) + (r as f64).powi(2));
            if p > 1e-8 {
                sum += p;
                cnt += 1;
            }
        }
        if cnt < 16 {
            None
        } else {
            Some(10.0 * (sum / cnt as f64).log10())
        }
    }

    /// Push the next stereo segment and return immediately playable click-free frames (holding tail `crossfade_frames` for the next overlap).
    pub fn push_segment(&mut self, segment: &[[f32; 2]]) -> Vec<[f32; 2]> {
        self.push_chunk(segment, true)
    }

    /// Push a continuation PCM packet for the same clause (lossless direct append without re-crossfading).
    pub fn append_continuation(&mut self, chunk: &[[f32; 2]]) -> Vec<[f32; 2]> {
        self.push_chunk(chunk, false)
    }

    /// Unified push entry distinguishing new-clause starts (crossfade + loudness smoothing) from same-clause continuation packets (zero-overlap concat);
    /// final SPL/peak safety lock runs after onset leveling and crossfade so makeup gain can never breach the ceiling.
    pub fn push_chunk(&mut self, segment: &[[f32; 2]], is_new_segment: bool) -> Vec<[f32; 2]> {
        if segment.is_empty() {
            return Vec::new();
        }
        // 1. Continuous DC blocker + pre-limiter (baseline for onset loudness probe).
        let mut dc_clean = Vec::with_capacity(segment.len());
        for &[l, r] in segment {
            let inp = [
                if l.is_finite() { l as f64 } else { 0.0 },
                if r.is_finite() { r as f64 } else { 0.0 },
            ];
            let mut y = [0.0; 2];
            for ch in 0..2 {
                y[ch] = inp[ch] - self.dc_x_prev[ch] + self.dc_r * self.dc_y_prev[ch];
                self.dc_x_prev[ch] = inp[ch];
                self.dc_y_prev[ch] = y[ch];
            }
            dc_clean.push(y);
        }
        let mut locked = self.lock.apply(&dc_clean, self.sr);

        // 2. Apply cross-sentence onset loudness smoothing only at new clause starts (clamped within +/-1.5 dB, 220 ms cosine recovery).
        let probe_w = ((self.sr as f64 * 0.12).round() as usize).max(32);
        if is_new_segment {
            if let (Some(prev_db), Some(head_db)) = (
                self.prev_active_db,
                Self::active_edge_db(&locked, true, probe_w),
            ) {
                let jump = head_db - prev_db;
                let adj_db = (jump.clamp(-1.5, 1.5) - jump).clamp(-4.5, 3.0);
                if adj_db.abs() > 0.15 {
                    let ramp = ((self.sr as f64 * 0.22).round() as usize).min(locked.len()).max(2);
                    for (i, frame) in locked[..ramp].iter_mut().enumerate() {
                        let w = (0.5 * PI * (i as f64) / ((ramp - 1) as f64)).cos().powi(2);
                        let g = 10.0f64.powf((adj_db * w) / 20.0) as f32;
                        frame[0] *= g;
                        frame[1] *= g;
                    }
                }
            }
        }

        // 3. Apply initial micro fade-in or crossfade on new clauses; concat same-clause packets directly with zero overlap.
        let mut combined_f64 = Vec::with_capacity(self.tail_hold.len() + locked.len());
        if !is_new_segment {
            for &[l, r] in &self.tail_hold {
                combined_f64.push([l as f64, r as f64]);
            }
            for &[l, r] in &locked {
                combined_f64.push([l as f64, r as f64]);
            }
        } else if self.tail_hold.is_empty() {
            let edge = ((self.sr as f64 * 0.004).round() as usize)
                .min(locked.len() / 2)
                .max(1);
            if edge > 1 {
                for (i, f) in locked[..edge].iter_mut().enumerate() {
                    let w = (0.5 * PI * (i as f64) / ((edge - 1) as f64)).sin().powi(2) as f32;
                    f[0] *= w;
                    f[1] *= w;
                }
            }
            for &[l, r] in &locked {
                combined_f64.push([l as f64, r as f64]);
            }
        } else {
            let ov = self.tail_hold.len().min(locked.len()).min(self.crossfade_frames);
            let pre_keep = self.tail_hold.len() - ov;
            for &[l, r] in &self.tail_hold[..pre_keep] {
                combined_f64.push([l as f64, r as f64]);
            }
            for i in 0..ov {
                let phase = 0.5 * PI * ((i + 1) as f64) / ((ov + 1) as f64);
                let w_out = phase.cos().powi(2);
                let w_in = phase.sin().powi(2);
                let a = self.tail_hold[pre_keep + i];
                let b = locked[i];
                combined_f64.push([
                    a[0] as f64 * w_out + b[0] as f64 * w_in,
                    a[1] as f64 * w_out + b[1] as f64 * w_in,
                ]);
            }
            for &[l, r] in &locked[ov..] {
                combined_f64.push([l as f64, r as f64]);
            }
        }

        // 4. Final SPL / peak safety lock (after onset compensation and crossfade so output strictly honors SPL and peak ceilings).
        let mut combined = self.lock.apply(&combined_f64, self.sr);
        if let Some(tail_db) = Self::active_edge_db(&combined, false, probe_w) {
            self.prev_active_db = Some(tail_db);
        }

        // Hold tail `crossfade_frames` for seamless blending with the next clause (continuation packets restore them losslessly).
        let hold = self.crossfade_frames.min(combined.len() / 2);
        let emit_len = combined.len() - hold;
        self.tail_hold.clear();
        self.tail_hold.extend_from_slice(&combined[emit_len..]);
        combined.truncate(emit_len);
        combined
    }

    /// Flush held tail frames with a smooth `cos^2` fade-out to zero, closing the continuous stream.
    pub fn flush(&mut self) -> Vec<[f32; 2]> {
        if self.tail_hold.is_empty() {
            return Vec::new();
        }
        let mut tail = std::mem::take(&mut self.tail_hold);
        let fade = ((self.sr as f64 * 0.010).round() as usize)
            .min(tail.len())
            .max(1);
        if fade > 1 {
            let start = tail.len() - fade;
            for i in 0..fade {
                let w = (0.5 * PI * (i as f64) / ((fade - 1) as f64)).cos().powi(2) as f32;
                tail[start + i][0] *= w;
                tail[start + i][1] *= w;
            }
        }
        self.prev_active_db = None;
        tail
    }
}

/// Normalizes dry voice to active RMS -20 dBFS (0.1 linear) so spatial distance sets loudness.
pub fn normalize_voice(mono: &[f64]) -> Vec<f64> {
    if mono.is_empty() {
        return Vec::new();
    }
    let mean = mono.iter().sum::<f64>() / (mono.len() as f64);
    let mut x: Vec<f64> = mono.iter().map(|&v| v - mean).collect();
    let peak = x.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let thresh = peak * 0.03;
    let mut act_sum = 0.0;
    let mut act_cnt = 0usize;
    let mut all_sum = 0.0;
    for &v in &x {
        all_sum += v * v;
        if v.abs() > thresh {
            act_sum += v * v;
            act_cnt += 1;
        }
    }
    let rms = if act_cnt > 50 {
        (act_sum / act_cnt as f64).sqrt()
    } else {
        (all_sum / x.len() as f64 + 1e-12).sqrt()
    };
    let scale = 0.1 / rms.max(1e-9);
    for v in &mut x {
        *v *= scale;
    }
    x
}

/// Static binaural render of a mono clip with bedroom tail appended.
/// Typed options for `render_binaural` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct BinauralRenderOptions {
    pub sr: u32,
    pub normalize: bool,
    pub ear_pressure: Option<f64>,
    pub voice_air: bool,
}

pub fn render_binaural(
    mono: &[f64],
    scene: &BinauralScene,
    opts: BinauralRenderOptions,
) -> Vec<[f32; 2]> {
    let BinauralRenderOptions {
        sr,
        normalize,
        ear_pressure,
        voice_air,
    } = opts;
    if mono.is_empty() {
        return Vec::new();
    }
    let mut x = if normalize {
        normalize_voice(mono)
    } else {
        mono.to_vec()
    };
    x.resize(x.len() + (sr as f64 * TAIL_SECONDS) as usize, 0.0);
    let x = apply_biquads(&x, &[Biquad::highpass(sr, 50.0, 0.70710678)]);
    let pos = scene.source_pos;
    let stereo = render_path(
        &x,
        PathRenderParams {
            sr,
            size: MOUTH_APERTURE_M,
            voice: true,
            profile: RenderProfile::Voice,
            voice_air,
        },
        |_| pos,
        |_| scene.voice_spl_db,
    );
    let shaped = apply_ear_pressure(&stereo, sr, |_| pos, ear_pressure);
    finish(&shaped, sr)
}

/// Convert interleaved stereo `[[f32; 2]]` to packed 16-bit little-endian PCM bytes.
pub fn stereo_f32_to_pcm16(stereo: &[[f32; 2]]) -> Vec<u8> {
    let mut out = Vec::new();
    write_stereo_pcm16(stereo, &mut out);
    out
}

pub(crate) fn write_stereo_pcm16(stereo: &[[f32; 2]], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(stereo.len() * 4);
    for &[l, r] in stereo {
        let li = (l.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
}

/// Collect ordered candidate foley directories for `base` plus `extra_dirs`.
pub fn foley_candidate_dirs(
    base: &Path,
    extra_dirs: &[std::path::PathBuf],
) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut push = |p: std::path::PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    push(base.to_path_buf());
    push(base.join("models").join("foley"));
    push(base.join("resources").join("foley"));
    for extra in extra_dirs {
        push(extra.join("foley"));
        push(extra.join("models").join("foley"));
        push(extra.join("resources").join("foley"));
        push(extra.clone());
    }
    out
}

/// Locate a complete, coherent `foley_pack` directory under `home` (`models/foley`,
/// `resources/foley`, `WIFE_EXTRA_MODEL_DIRS`, and `wife_config.json` `model_search_dirs`).
/// Partial or interrupted directories never shadow a complete foley bundle.
pub fn resolve_foley_dir_for_home(
    home: &wife_core::home::AppHome,
) -> Option<std::path::PathBuf> {
    let mut extra_dirs = home.extra_model_dirs().to_vec();
    if let Ok(cfg) = wife_core::config::WifeConfig::load(home.root(), None) {
        for dir in cfg.model_search_dirs() {
            if !extra_dirs.contains(&dir) {
                extra_dirs.push(dir);
            }
        }
    }
    foley_candidate_dirs(home.root(), &extra_dirs)
        .into_iter()
        .find(|cand| crate::engines::model_downloader::is_complete_foley_dir(cand))
}

/// Locate a complete, coherent `foley_pack` directory under an explicit foley dir or AppHome root
/// (including `WIFE_EXTRA_MODEL_DIRS` and `wife_config.json` `model_search_dirs`).
/// Partial or interrupted directories never shadow a complete foley bundle.
pub fn resolve_foley_dir(base: Option<&Path>) -> Option<std::path::PathBuf> {
    let p = base?;
    let home = wife_core::home::AppHome::from_root(p);
    resolve_foley_dir_for_home(&home)
}

// -- Tier 1 Acoustic DSP: 5-Distance EQ, Split-Band De-Esser, Room Tone, Bedroom Early Reflections, Atomic Sidechain Bus --

/// Five discrete distance-based causal EQ profiles matching the host posture taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceEqProfile {
    /// Distant room seating/lying (`far_seat`, `far_lie`, `>= 1.0 m`): gentle HF air roll-off & distance body trim.
    Far,
    /// Rear/elevated/kneeling (`behind`, `above`, `kneel`, `~0.55..1.0 m`): subtle rear/overhead clarity shaping.
    MidRearElevated,
    /// Standard beside/leaning (`beside`, `leaning`, `lie_beside`, `~0.25..0.55 m`): transparent flat passthrough.
    Beside,
    /// Intimate body hold (`chest_hug`, `lap_pillow`, `embrace_back`, `front_close`, `behind_close`, `~0.11..0.25 m`): warm chest proximity.
    IntimateHold,
    /// Extreme near-ear (`ear`, `<= 0.10 m`): intimate proximity warmth without muddiness.
    NearEar,
}

impl DistanceEqProfile {
    pub fn from_pose_and_distance(pose: &str, dist_m: f64) -> Self {
        match pose.trim().to_ascii_lowercase().as_str() {
            "far_seat" | "far_lie" => Self::Far,
            "behind" | "above" | "kneel" => Self::MidRearElevated,
            "chest_hug" | "lap_pillow" | "embrace_back" | "front_close" | "behind_close" => {
                Self::IntimateHold
            }
            "ear" => Self::NearEar,
            "beside" | "leaning" | "lie_beside" => Self::Beside,
            _ => {
                if dist_m <= 0.10 {
                    Self::NearEar
                } else if dist_m <= 0.25 {
                    Self::IntimateHold
                } else if dist_m >= 1.00 {
                    Self::Far
                } else if dist_m >= 0.58 {
                    Self::MidRearElevated
                } else {
                    Self::Beside
                }
            }
        }
    }
}

/// Causal streaming mono EQ maintaining persistent filter state across packet boundaries (`<= 1` LSB parity).
pub struct StreamingDistanceEq {
    profile: DistanceEqProfile,
    filters: Vec<(Biquad, [f64; 2])>,
}

impl StreamingDistanceEq {
    pub fn new(sr: u32, profile: DistanceEqProfile) -> Self {
        let biquads: Vec<Biquad> = match profile {
            DistanceEqProfile::Far => vec![
                Biquad::lowshelf(sr, 220.0, -1.4, 0.707),
                Biquad::highshelf(sr, 6200.0, -2.6, 0.707),
            ],
            DistanceEqProfile::MidRearElevated => vec![
                Biquad::peak(sr, 1100.0, 1.1, 1.0),
                Biquad::peak(sr, 3300.0, -1.6, 1.2),
                Biquad::highshelf(sr, 7500.0, -1.0, 0.707),
            ],
            DistanceEqProfile::Beside => Vec::new(),
            DistanceEqProfile::IntimateHold => vec![
                Biquad::lowshelf(sr, 195.0, 2.0, 0.707),
                Biquad::peak(sr, 5200.0, -1.2, 1.1),
            ],
            DistanceEqProfile::NearEar => vec![
                Biquad::lowshelf(sr, 180.0, 1.5, 0.707),
                Biquad::peak(sr, 420.0, -1.3, 1.0),
            ],
        };
        Self {
            profile,
            filters: biquads.into_iter().map(|b| (b, [0.0; 2])).collect(),
        }
    }

    pub fn profile(&self) -> DistanceEqProfile {
        self.profile
    }

    pub fn process_stream(&mut self, x: &mut [f64]) {
        for (bq, st) in &mut self.filters {
            bq.process_stream(x, st);
        }
    }
}

/// Causal streaming 6.0-8.5 kHz split-band de-esser (zero lookahead, preserves `<= 1` LSB chunk-boundary parity).
pub struct StreamingDeEsser {
    enabled: bool,
    hp: Biquad,
    lp: Biquad,
    hp_state: [f64; 2],
    lp_state: [f64; 2],
    env_sq: f64,
    atk_alpha: f64,
    rel_alpha: f64,
    threshold: f64,
    max_reduction_linear: f64,
}

impl StreamingDeEsser {
    pub fn new(sr: u32, enabled: bool) -> Self {
        let fs = sr.max(8000) as f64;
        Self {
            enabled,
            hp: Biquad::highpass(sr, 6000.0, 0.70710678),
            lp: Biquad::lowpass(sr, 8500.0, 0.70710678),
            hp_state: [0.0; 2],
            lp_state: [0.0; 2],
            env_sq: 0.0,
            atk_alpha: 1.0 - (-1.0 / (0.0015 * fs)).exp(),
            rel_alpha: 1.0 - (-1.0 / (0.045 * fs)).exp(),
            threshold: 0.018,
            max_reduction_linear: 10.0f64.powf(-7.5 / 20.0),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn process_stream(&mut self, x: &mut [f64]) {
        if !self.enabled || x.is_empty() {
            return;
        }
        let [hb0, hb1, hb2] = self.hp.b;
        let [_, ha1, ha2] = self.hp.a;
        let [lb0, lb1, lb2] = self.lp.b;
        let [_, la1, la2] = self.lp.a;
        let [mut hz1, mut hz2] = self.hp_state;
        let [mut lz1, mut lz2] = self.lp_state;
        let mut env_sq = self.env_sq;
        let thr = self.threshold;
        let floor_g = self.max_reduction_linear;

        for s in x.iter_mut() {
            let inp = *s;
            let h = hb0 * inp + hz1;
            hz1 = hb1 * inp - ha1 * h + hz2;
            hz2 = hb2 * inp - ha2 * h;

            let band = lb0 * h + lz1;
            lz1 = lb1 * h - la1 * band + lz2;
            lz2 = lb2 * h - la2 * band;

            let p = band * band;
            let alpha = if p > env_sq { self.atk_alpha } else { self.rel_alpha };
            env_sq += alpha * (p - env_sq);
            let rms = env_sq.max(1e-14).sqrt();
            let band_gain = if rms > thr {
                let ratio = thr / rms;
                // Smooth 3:1 soft compression on the 6-8.5 kHz band only, floored at -7.5 dB.
                ratio.powf(0.68).max(floor_g)
            } else {
                1.0
            };
            // Subtract only the excess sibilance energy inside 6-8.5 kHz.
            *s = inp - band * (1.0 - band_gain);
        }

        self.hp_state = [hz1, hz2];
        self.lp_state = [lz1, lz2];
        self.env_sq = env_sq;
    }
}

/// Continuous subtle `-45 dBFS` warm decorrelated stereo bedroom room-tone bed.
pub struct RoomToneGenerator {
    rng: StdRng,
    hp: Biquad,
    lp: Biquad,
    tilt: Biquad,
    hp_st: [[f64; 2]; 2],
    lp_st: [[f64; 2]; 2],
    tilt_st: [[f64; 2]; 2],
    target_rms: f64,
}

impl RoomToneGenerator {
    pub fn new(sr: u32, seed: u64, level_dbfs: f64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            hp: Biquad::highpass(sr, 42.0, 0.70710678),
            lp: Biquad::lowpass(sr, 1650.0, 0.70710678),
            tilt: Biquad::highshelf(sr, 360.0, -6.0, 0.707),
            hp_st: [[0.0; 2]; 2],
            lp_st: [[0.0; 2]; 2],
            tilt_st: [[0.0; 2]; 2],
            target_rms: 10.0f64.powf(level_dbfs.clamp(-65.0, -35.0) / 20.0),
        }
    }

    pub fn default_45dbfs(sr: u32) -> Self {
        Self::new(sr, 0x524F_4F4D_544F_4E45, -45.0)
    }

    pub fn read_frames(&mut self, frames: usize) -> Vec<[f32; 2]> {
        if frames == 0 {
            return Vec::new();
        }
        let mut ch0 = randn_vec(&mut self.rng, frames);
        let mut ch1 = randn_vec(&mut self.rng, frames);
        self.hp.process_stream(&mut ch0, &mut self.hp_st[0]);
        self.lp.process_stream(&mut ch0, &mut self.lp_st[0]);
        self.tilt.process_stream(&mut ch0, &mut self.tilt_st[0]);
        self.hp.process_stream(&mut ch1, &mut self.hp_st[1]);
        self.lp.process_stream(&mut ch1, &mut self.lp_st[1]);
        self.tilt.process_stream(&mut ch1, &mut self.tilt_st[1]);

        // Calibrated constant gain for 42-1650 Hz pink-tilted Gaussian noise (~0.175 unit RMS -> target_rms).
        let gain = self.target_rms / 0.175;
        let mut out = Vec::with_capacity(frames);
        for i in 0..frames {
            // Slight 12% natural room-air cross-correlation between ears.
            let l = (0.94 * ch0[i] + 0.12 * ch1[i]) * gain;
            let r = (0.94 * ch1[i] + 0.12 * ch0[i]) * gain;
            out.push([l as f32, r as f32]);
        }
        out
    }
}

/// Optional shared `0.25-0.45 s` bedroom early-reflection causal post-stage.
/// Strictly dry (`wet == 0.0`) at `<= 0.10 m` near-ear distance; runs only on finalized output slices,
/// never inside `render_path`, preserving blank-space dry rendering and `<= 1` LSB streaming parity.
pub struct BedroomEarlyReflections {
    wet: f64,
    delay_l: Vec<f64>,
    delay_r: Vec<f64>,
    pos: usize,
    taps_l: [(usize, f64); 6],
    taps_r: [(usize, f64); 6],
    fb_delay_l: usize,
    fb_delay_r: usize,
    fb_gain: f64,
    lp: Biquad,
    lp_st: [[f64; 2]; 2],
}

impl BedroomEarlyReflections {
    pub fn new(sr: u32, rt60_s: f64, distance_m: f64, enabled: bool) -> Self {
        let fs = sr.max(8000) as f64;
        // Strictly dry at <= 10 cm near-ear (0.10 m).
        let wet = if !enabled || distance_m <= 0.10 {
            0.0
        } else {
            let prox = ((distance_m - 0.10) / 0.80).clamp(0.0, 1.0);
            0.05 + 0.13 * prox
        };
        let rt60 = rt60_s.clamp(0.25, 0.45);
        let to_samp = |ms: f64| ((ms * 0.001 * fs).round() as usize).max(1);
        let taps_l = [
            (to_samp(9.2), 0.34),
            (to_samp(14.7), -0.26),
            (to_samp(19.8), 0.21),
            (to_samp(25.1), -0.17),
            (to_samp(30.6), 0.13),
            (to_samp(35.9), -0.10),
        ];
        let taps_r = [
            (to_samp(10.1), 0.33),
            (to_samp(15.6), -0.25),
            (to_samp(21.3), 0.20),
            (to_samp(26.4), -0.16),
            (to_samp(31.8), 0.12),
            (to_samp(37.2), -0.09),
        ];
        let fb_delay_l = to_samp(41.7);
        let fb_delay_r = to_samp(46.3);
        let fb_t = 0.044;
        // g^(rt60 / fb_t) = 10^(-3) => g = 10^(-3 * fb_t / rt60)
        let fb_gain = 10.0f64.powf(-3.0 * fb_t / rt60).clamp(0.15, 0.58);
        let max_d = fb_delay_r.max(taps_r[5].0) + 4;
        Self {
            wet,
            delay_l: vec![0.0; max_d],
            delay_r: vec![0.0; max_d],
            pos: 0,
            taps_l,
            taps_r,
            fb_delay_l,
            fb_delay_r,
            fb_gain,
            lp: Biquad::lowpass(sr, 2800.0, 0.70710678),
            lp_st: [[0.0; 2]; 2],
        }
    }

    pub fn wet_mix(&self) -> f64 {
        self.wet
    }

    pub fn process_stream_in_place(&mut self, stereo: &mut [[f64; 2]]) {
        if self.wet <= 1e-9 || stereo.is_empty() {
            return;
        }
        let len = self.delay_l.len();
        let [lb0, lb1, lb2] = self.lp.b;
        let [_, la1, la2] = self.lp.a;
        let [mut lz1_l, mut lz2_l] = self.lp_st[0];
        let [mut lz1_r, mut lz2_r] = self.lp_st[1];
        let wet = self.wet;
        let fbg = self.fb_gain;

        for frame in stereo.iter_mut() {
            let in_l = frame[0];
            let in_r = frame[1];
            let p = self.pos;

            let mut er_l = 0.0;
            for &(d, g) in &self.taps_l {
                er_l += g * self.delay_l[(p + len - d) % len];
            }
            let mut er_r = 0.0;
            for &(d, g) in &self.taps_r {
                er_r += g * self.delay_r[(p + len - d) % len];
            }
            // Cross-coupled bedroom diffusion tail.
            let fb_l = self.delay_r[(p + len - self.fb_delay_l) % len];
            let fb_r = self.delay_l[(p + len - self.fb_delay_r) % len];

            let raw_l = in_l + fbg * fb_l;
            let filt_l = lb0 * raw_l + lz1_l;
            lz1_l = lb1 * raw_l - la1 * filt_l + lz2_l;
            lz2_l = lb2 * raw_l - la2 * filt_l;

            let raw_r = in_r + fbg * fb_r;
            let filt_r = lb0 * raw_r + lz1_r;
            lz1_r = lb1 * raw_r - la1 * filt_r + lz2_r;
            lz2_r = lb2 * raw_r - la2 * filt_r;

            self.delay_l[p] = filt_l;
            self.delay_r[p] = filt_r;
            self.pos = (p + 1) % len;

            frame[0] = in_l + wet * (er_l + 0.35 * fb_l);
            frame[1] = in_r + wet * (er_r + 0.35 * fb_r);
        }
        self.lp_st[0] = [lz1_l, lz2_l];
        self.lp_st[1] = [lz1_r, lz2_r];
    }
}

/// Lock-free atomic voice-RMS envelope bus for cross-layer sidechain ducking
/// across `VoiceOutPipeline`, `ClingingBreathPlayer`, `SustainedActionBed`, and `SleepAmbience`.
pub struct VoiceSidechainBus {
    rms_bits: std::sync::atomic::AtomicU32,
    active: std::sync::atomic::AtomicBool,
    last_update_ms: std::sync::atomic::AtomicU64,
}

impl Default for VoiceSidechainBus {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceSidechainBus {
    pub fn new() -> Self {
        Self {
            rms_bits: std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
            active: std::sync::atomic::AtomicBool::new(false),
            last_update_ms: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn now_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    pub fn publish_rms(&self, rms: f32) {
        let clamped = if rms.is_finite() { rms.clamp(0.0, 2.0) } else { 0.0 };
        let prev = f32::from_bits(self.rms_bits.load(std::sync::atomic::Ordering::Relaxed));
        // Fast attack (0.65), gentle release (0.25) so sidechain envelope breathes smoothly.
        let alpha = if clamped > prev { 0.65 } else { 0.25 };
        let next = prev + alpha * (clamped - prev);
        self.rms_bits.store(next.to_bits(), std::sync::atomic::Ordering::Release);
        self.active.store(next > 0.004, std::sync::atomic::Ordering::Release);
        self.last_update_ms.store(Self::now_ms(), std::sync::atomic::Ordering::Release);
    }

    pub fn publish_pcm16(&self, pcm: &[u8]) {
        if pcm.len() < 2 {
            return;
        }
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for c in pcm.chunks_exact(2) {
            let s = i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0;
            sum_sq += s * s;
            count += 1;
        }
        if count > 0 {
            self.publish_rms((sum_sq / count as f64).sqrt() as f32);
        }
    }

    pub fn publish_f32(&self, frames: &[[f32; 2]]) {
        if frames.is_empty() {
            return;
        }
        let mut sum_sq = 0.0f64;
        for &[l, r] in frames {
            sum_sq += 0.5 * ((l as f64) * (l as f64) + (r as f64) * (r as f64));
        }
        self.publish_rms((sum_sq / frames.len() as f64).sqrt() as f32);
    }

    pub fn clear(&self) {
        self.rms_bits.store(0.0f32.to_bits(), std::sync::atomic::Ordering::Release);
        self.active.store(false, std::sync::atomic::Ordering::Release);
        self.last_update_ms.store(0, std::sync::atomic::Ordering::Release);
    }

    pub fn current_rms(&self) -> f32 {
        let last = self.last_update_ms.load(std::sync::atomic::Ordering::Acquire);
        if last == 0 || Self::now_ms().saturating_sub(last) > 350 {
            return 0.0;
        }
        f32::from_bits(self.rms_bits.load(std::sync::atomic::Ordering::Acquire))
    }

    pub fn is_active(&self) -> bool {
        self.active.load(std::sync::atomic::Ordering::Acquire) && self.current_rms() > 0.004
    }

    /// Maps live voice RMS into a smooth sidechain ducking gain in `[floor, 1.0]`.
    pub fn duck_gain(&self, floor: f32) -> f32 {
        let floor = floor.clamp(0.0, 1.0);
        let rms = self.current_rms();
        if rms <= 0.004 {
            return 1.0;
        }
        // Threshold ~ -48 dBFS (0.004) to full duck ~ -22 dBFS (0.08).
        let t = ((rms - 0.004) / 0.076).clamp(0.0, 1.0);
        1.0 - t * (1.0 - floor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pulse_and_tone(sr: u32, seconds: f64) -> Vec<f64> {
        let n = (sr as f64 * seconds) as usize;
        let mut x = vec![0.0; n];
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let env = (t / 0.02).min(1.0) * ((seconds - t) / 0.02).clamp(0.0, 1.0);
            x[i] = env
                * (0.45 * (2.0 * PI * 300.0 * t).sin()
                    + 0.35 * (2.0 * PI * 1800.0 * t).sin()
                    + 0.25 * (2.0 * PI * 5200.0 * t).sin());
        }
        x
    }

    #[test]
    fn tts_response_reuse_is_scoped_to_geometry_level_profile_and_rate() {
        let mut scratch = BinauralScratch::new(44100);
        let mut actual = Vec::new();
        for (sr, x, spl, profile) in [
            (44100, -0.2, 60.0, RenderProfile::Voice),
            (44100, 0.2, 60.0, RenderProfile::Voice),
            (44100, 0.2, 58.0, RenderProfile::Voice),
            (44100, 0.2, 58.0, RenderProfile::Contact),
            (48000, 0.2, 58.0, RenderProfile::Voice),
        ] {
            let input = test_pulse_and_tone(sr, 0.06);
            let pos = [x, 0.14, -0.06];
            let params = PathRenderParams {
                sr,
                size: MOUTH_APERTURE_M,
                voice: true,
                profile,
                voice_air: false,
            };
            let expected = render_path(&input, params, |_| pos, |_| spl);
            render_path_with_scratch(
                &input,
                params,
                |_| pos,
                |_| spl,
                PathRenderBuffers {
                    scratch: &mut scratch,
                    out: &mut actual,
                },
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_binaural_itd_ild_left_right_symmetry_and_no_nan() {
        let sr = 44100;
        let mono = test_pulse_and_tone(sr, 0.25);

        let right_scene = named_scene("asmr_ear_right");
        let left_scene = named_scene("asmr_ear_left");

        let out_r = render_binaural(&mono, &right_scene, BinauralRenderOptions { sr, normalize: true, ear_pressure: None, voice_air: true });
        let out_l = render_binaural(&mono, &left_scene, BinauralRenderOptions { sr, normalize: true, ear_pressure: None, voice_air: true });
        assert!(!out_r.is_empty());
        assert_eq!(out_r.len(), out_l.len());

        for &[l, r] in out_r.iter().chain(out_l.iter()) {
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() <= 0.90 && r.abs() <= 0.90);
        }

        let rms = |s: &[[f32; 2]], ch: usize| -> f64 {
            (s.iter().map(|f| (f[ch] as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt()
        };
        let (r_l, r_r) = (rms(&out_r, 0), rms(&out_r, 1));
        let (l_l, l_r) = (rms(&out_l, 0), rms(&out_l, 1));
        assert!(r_r > r_l * 1.8, "expected right ear louder for right source: L={r_l} R={r_r}");
        assert!(l_l > l_r * 1.8, "expected left ear louder for left source: L={l_l} R={l_r}");

        let (d, _, _) = ear_paths(right_scene.source_pos, MOUTH_APERTURE_M);
        let itd_us = (d[0] - d[1]) / SPEED_OF_SOUND * 1e6;
        assert!(itd_us > 500.0 && itd_us < 1000.0, "unexpected ITD {itd_us} us");
    }

    #[test]
    fn test_nsfw_2cm_externalization_and_spl_lock() {
        let sr = 44100;
        let mono = test_pulse_and_tone(sr, 0.30);

        // 1. Verify 2cm geometry: ~2.0 cm from right ear canal; contralateral ear externalized (non-vacuum) with clear lateral ratio.
        let s2cm = named_scene("asmr_nsfw_2cm_right");
        let dist_from_ear = ((s2cm.source_pos[0] - HEAD_RADIUS_M).powi(2)
            + s2cm.source_pos[1].powi(2)
            + s2cm.source_pos[2].powi(2))
        .sqrt();
        assert!(
            (dist_from_ear - 0.020).abs() < 0.005,
            "expected ~2cm from ear, got {dist_from_ear}m"
        );
        let rendered = render_binaural(&mono, &s2cm, BinauralRenderOptions { sr, normalize: true, ear_pressure: None, voice_air: false });
        let rms_l = (rendered.iter().map(|f| (f[0] as f64).powi(2)).sum::<f64>()
            / rendered.len() as f64)
            .sqrt();
        let rms_r = (rendered.iter().map(|f| (f[1] as f64).powi(2)).sum::<f64>()
            / rendered.len() as f64)
            .sqrt();
        assert!(rms_l > 1e-4, "contralateral ear must not be dead vacuum (prevents in-head collapse)");
        assert!(rms_r > rms_l * 2.0, "2cm near-ear must preserve strong interaural level ratio");

        // 2. Verify unified SPL safety lock: overloaded input pulled back under 72 dB SPL and <= 0.88 peak.
        let hot: Vec<[f64; 2]> = (0..sr as usize / 2)
            .map(|i| {
                let s = 1.6 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin();
                [s, s]
            })
            .collect();
        let lock = HeadsetSplLock::default();
        let safe = finish_with_spl_lock(&hot, sr, &lock);
        let safe_f64: Vec<[f64; 2]> = safe.iter().map(|&[l, r]| [l as f64, r as f64]).collect();
        let (rms_dbfs, peak_dbfs) = HeadsetSplLock::measure_dbfs(&safe_f64, sr);
        assert!(
            lock.fullscale_spl_db + rms_dbfs <= lock.limit_spl_db + 0.5,
            "SPL lock exceeded: {} dB SPL",
            lock.fullscale_spl_db + rms_dbfs
        );
        assert!(peak_dbfs <= 0.0 && safe.iter().all(|f| f[0].abs() <= 0.885 && f[1].abs() <= 0.885));
    }

    #[test]
    fn test_continuous_stream_stitcher_zero_pop_on_abrupt_join() {
        let sr = 44100;
        let mut stitcher = ContinuousStreamStitcher::default_44k1();

        // Construct two segments with intentional DC offset, inverted phase, and 8 dB level jump (raw concat would pop > 0.8).
        let seg_a: Vec<[f32; 2]> = (0..8820)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let v = (0.18 + 0.22 * (2.0 * PI * 320.0 * t).cos()) as f32;
                [v, v]
            })
            .collect();
        let seg_b: Vec<[f32; 2]> = (0..8820)
            .map(|i| {
                let t = i as f64 / sr as f64;
                let v = (-0.15 - 0.52 * (2.0 * PI * 320.0 * t).cos()) as f32;
                [v, v]
            })
            .collect();

        let mut stream = Vec::new();
        stream.extend(stitcher.push_segment(&seg_a));
        stream.extend(stitcher.push_segment(&seg_b));
        stream.extend(stitcher.flush());
        assert!(stream.len() > 15000);

        let mut max_step = 0.0f32;
        for w in stream.windows(2) {
            for ch in 0..2 {
                assert!(w[0][ch].is_finite() && w[1][ch].is_finite());
                max_step = max_step.max((w[1][ch] - w[0][ch]).abs());
            }
        }
        assert!(
            max_step < 0.08,
            "continuous stream stitcher emitted pop step: max_step={max_step}"
        );
        assert!(stream.last().unwrap()[0].abs() < 1e-4);
    }

    #[test]
    fn test_moving_source_smooth_no_pop() {
        let sr = 44100;
        let mono = test_pulse_and_tone(sr, 0.35);
        let st = render_path(
            &mono,
            PathRenderParams {
                sr,
                size: MOUTH_APERTURE_M,
                voice: true,
                profile: RenderProfile::Voice,
                voice_air: true,
            },
            |t| {
                let u = (t / 0.35).clamp(0.0, 1.0);
                let x = -0.35 + 0.70 * u;
                [x, 0.25, 0.0]
            },
            |_| 58.0,
        );
        let fin = finish(&st, sr);
        assert_eq!(fin.len(), mono.len());
        let mut max_step = 0.0f32;
        for w in fin.windows(2) {
            for ch in 0..2 {
                assert!(w[0][ch].is_finite() && w[1][ch].is_finite());
                max_step = max_step.max((w[1][ch] - w[0][ch]).abs());
            }
        }
        assert!(max_step < 0.35, "detected click/pop step={max_step}");
    }

    #[test]
    fn test_ear_pressure_heartbeat_and_close_oral() {
        let sr = 44100;
        let mono = test_pulse_and_tone(sr, 0.15);
        let hb = render_heartbeat(&mono, sr, [0.018, 0.105, 0.0], 55.6);
        assert_eq!(hb.len(), mono.len());
        assert!(hb.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

        let kiss = render_close_oral(&mono, sr, [0.083, 0.054, -0.061], 46.0, "kiss_cheek");
        assert_eq!(kiss.len(), mono.len());
        assert!(kiss.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

        let pant = render_close_oral(&mono, sr, nsfw_2cm_scene("right").source_pos, 41.0, "pant");
        assert_eq!(pant.len(), mono.len());
        assert!(pant.iter().all(|f| f[0].is_finite() && f[1].is_finite()));

        let cupped = apply_ear_pressure(&kiss, sr, |_| [0.114, 0.018, -0.005], Some(0.8));
        assert_eq!(cupped.len(), mono.len());
        assert!(cupped.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
    }

    #[test]
    fn test_blank_space_no_room_reflections_and_near_ear_externalization() {
        let sr = 44100;
        // Short 20ms burst followed by 180ms silence: with no room walls/RT60 tail, energy after 80ms must be near zero
        let n = (sr as f64 * 0.20) as usize;
        let mut burst = vec![0.0; n];
        for i in 0..(sr as usize / 50) {
            let t = i as f64 / sr as f64;
            burst[i] = 0.5 * (2.0 * PI * 900.0 * t).sin();
        }
        let st = render_path(
            &burst,
            PathRenderParams {
                sr,
                size: MOUTH_APERTURE_M,
                voice: true,
                profile: RenderProfile::Voice,
                voice_air: false,
            },
            |_| [0.24, 0.48, 0.02],
            |_| 60.0,
        );
        let tail_start = (sr as f64 * 0.09) as usize;
        let tail_rms = (st[tail_start..]
            .iter()
            .map(|f| f[0] * f[0] + f[1] * f[1])
            .sum::<f64>()
            / ((st.len() - tail_start) * 2) as f64)
            .sqrt();
        assert!(tail_rms < 1e-4, "blank space must have zero room reverb tail, got tail_rms={tail_rms}");
    }

    #[test]
    fn test_ear_cavity_resonance_ipsilateral_peak_rolloff_and_contralateral_open() {
        let sr = 44100;
        let n = (sr as f64 * 0.25) as usize;
        let right_pos = [0.114, 0.018, -0.005];

        // 460 Hz primary palm-cavity resonance test
        let tone_460: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let s = 0.25 * (2.0 * PI * 460.0 * i as f64 / sr as f64).sin();
                [s, s]
            })
            .collect();
        let res_460 = apply_ear_cavity_resonance(&tone_460, sr, |_| right_pos, Some(0.85));
        let rms = |buf: &[[f64; 2]], ch: usize| -> f64 {
            let start = n / 4;
            (buf[start..].iter().map(|f| f[ch] * f[ch]).sum::<f64>() / (n - start) as f64).sqrt()
        };
        let dry_r_460 = rms(&tone_460, 1);
        let wet_r_460 = rms(&res_460, 1);
        let dry_l_460 = rms(&tone_460, 0);
        let wet_l_460 = rms(&res_460, 0);
        assert!(
            wet_r_460 > dry_r_460 * 1.25,
            "ipsilateral right ear should exhibit 460Hz cavity boost: dry={dry_r_460}, wet={wet_r_460}"
        );
        assert!(
            (wet_l_460 - dry_l_460).abs() < 1e-9,
            "contralateral left ear must stay open and untouched: dry={dry_l_460}, wet={wet_l_460}"
        );

        // 6000 Hz external air rolloff test (> 3.1 kHz highshelf -5.5 dB * cup)
        let tone_6k: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let s = 0.25 * (2.0 * PI * 6000.0 * i as f64 / sr as f64).sin();
                [s, s]
            })
            .collect();
        let res_6k = apply_ear_cavity_resonance(&tone_6k, sr, |_| right_pos, Some(0.85));
        let dry_r_6k = rms(&tone_6k, 1);
        let wet_r_6k = rms(&res_6k, 1);
        assert!(
            wet_r_6k < dry_r_6k * 0.72,
            "ipsilateral right ear should attenuate >3.1kHz air: dry={dry_r_6k}, wet={wet_r_6k}"
        );
    }

    #[test]
    fn test_p1_11_same_clause_packet_chunking_preserves_exact_frame_count() {
        let sr = 44100;
        let total_frames = 44100usize;
        let signal: Vec<[f32; 2]> = (0..total_frames)
            .map(|i| {
                let v = 0.08 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32;
                [v, v * 0.8]
            })
            .collect();
        for &pkt in &[44100usize, 4410, 2205, 441] {
            let mut st = ContinuousStreamStitcher::default_44k1();
            let mut out = Vec::new();
            for (idx, chunk) in signal.chunks(pkt).enumerate() {
                out.extend(st.push_chunk(chunk, idx == 0));
            }
            out.extend(st.flush());
            assert_eq!(
                out.len(),
                total_frames,
                "same-clause streaming with packet size {pkt} must preserve exact frame count"
            );
        }
    }

    #[test]
    fn test_p1_14_post_attack_compensation_never_exceeds_spl_peak_limit() {
        let sr = 44100;
        let lock = HeadsetSplLock::default();
        let target_peak = 10.0f64.powf((lock.peak_spl_db - lock.fullscale_spl_db) / 20.0);
        let mut st = ContinuousStreamStitcher::new(sr, 14.0, lock);
        // 100 ms loud segment followed by quiet segment with an isolated spike at frame 720
        let loud: Vec<[f32; 2]> = (0..4410)
            .map(|i| {
                let v = 0.45 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() as f32;
                [v, v]
            })
            .collect();
        let mut quiet: Vec<[f32; 2]> = (0..4410)
            .map(|i| {
                let v = 0.03 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() as f32;
                [v, v]
            })
            .collect();
        quiet[720] = [0.65, 0.65];

        let mut out = st.push_segment(&loud);
        out.extend(st.push_segment(&quiet));
        out.extend(st.flush());
        let max_peak = out
            .iter()
            .fold(0.0f64, |m, &[l, r]| m.max((l as f64).abs()).max((r as f64).abs()));
        assert!(
            max_peak <= target_peak + 1e-3,
            "post-attack-compensation peak {max_peak:.6} exceeded SPL lock ceiling {target_peak:.6}"
        );
    }

    #[test]
    fn test_binaural_avx2_vs_scalar_fft_and_scratch_zero_alloc_bench() {
        use std::time::Instant;
        // 1. 2048-pt FFT/IFFT accuracy parity and speedup benchmark.
        let orig: Vec<f64> = (0..NFFT)
            .map(|i| 0.5 * (2.0 * PI * i as f64 / 37.0).sin() + 0.3 * (2.0 * PI * i as f64 / 113.0).cos())
            .collect();
        let mut buf_ref: Vec<C64> = orig.iter().map(|&v| C64::new(v, 0.0)).collect();
        let mut re_simd = orig.clone();
        let mut im_simd = vec![0.0f64; NFFT];
        let plan = wife_infer::cpu_simd::FftPlanF64::new(NFFT);

        fft_in_place_scalar_ref(&mut buf_ref, false);
        plan.forward_inplace(&mut re_simd, &mut im_simd);

        let mut max_diff = 0.0f64;
        for k in 0..NFFT {
            max_diff = max_diff.max((buf_ref[k].re - re_simd[k]).abs());
            max_diff = max_diff.max((buf_ref[k].im - im_simd[k]).abs());
        }
        assert!(
            max_diff <= 1e-4,
            "T7 FFT AVX2 vs scalar max_abs_diff={max_diff} > 1e-4"
        );

        let iters = 200usize;
        let t_scalar = Instant::now();
        for _ in 0..iters {
            let mut b: Vec<C64> = orig.iter().map(|&v| C64::new(v, 0.0)).collect();
            fft_in_place_scalar_ref(&mut b, false);
            fft_in_place_scalar_ref(&mut b, true);
            std::hint::black_box(b[0].re);
        }
        let scalar_ms = t_scalar.elapsed().as_secs_f64() * 1000.0;

        let mut re_b = vec![0.0f64; NFFT];
        let mut im_b = vec![0.0f64; NFFT];
        let t_simd = Instant::now();
        for _ in 0..iters {
            re_b.copy_from_slice(&orig);
            im_b.fill(0.0);
            plan.forward_inplace(&mut re_b, &mut im_b);
            plan.inverse_inplace(&mut re_b, &mut im_b);
            std::hint::black_box(re_b[0]);
        }
        let simd_ms = t_simd.elapsed().as_secs_f64() * 1000.0;
        let speedup = scalar_ms / simd_ms.max(1e-6);
        println!(
            "[T7 FFT 2048-pt x{iters}] max_abs_diff={max_diff:.3e} scalar={scalar_ms:.2}ms avx2={simd_ms:.2}ms speedup={speedup:.2}x"
        );

        // 2. render_path_with_scratch repeated-reuse output consistency.
        let sr = 44100;
        let mono = test_pulse_and_tone(sr, 0.25);
        let mut scratch = BinauralScratch::new(sr);
        let mut out_a = Vec::new();
        let mut out_b = Vec::new();
        let pos = [0.114, 0.018, -0.005];
        let rp_params = PathRenderParams {
            sr,
            size: MOUTH_APERTURE_M,
            voice: true,
            profile: RenderProfile::Voice,
            voice_air: false,
        };
        render_path_with_scratch(
            &mono,
            rp_params,
            |_| pos,
            |_| 58.0,
            PathRenderBuffers {
                scratch: &mut scratch,
                out: &mut out_a,
            },
        );
        render_path_with_scratch(
            &mono,
            rp_params,
            |_| pos,
            |_| 58.0,
            PathRenderBuffers {
                scratch: &mut scratch,
                out: &mut out_b,
            },
        );
        assert_eq!(out_a.len(), out_b.len());
        let max_rp_diff = out_a
            .iter()
            .zip(out_b.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            .fold(0.0f64, f64::max);
        assert!(max_rp_diff < 1e-12);
    }

    #[test]
    fn tier1_streaming_deesser_distance_eq_room_tone_rir_and_sidechain() {
        let sr = 44100u32;

        // 1. StreamingDeEsser: attenuates 7.2 kHz sibilance, preserves 350 Hz vowel body,
        //    and maintains bit-exact chunked streaming parity.
        let n = 12_000usize;
        let sib: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.25 * (2.0 * PI * 7200.0 * t).sin()
            })
            .collect();
        let vowel: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.25 * (2.0 * PI * 350.0 * t).sin()
            })
            .collect();
        let mut whole_sib = sib.clone();
        StreamingDeEsser::new(sr, true).process_stream(&mut whole_sib);
        let mut chunked_sib = sib.clone();
        let mut de = StreamingDeEsser::new(sr, true);
        de.process_stream(&mut chunked_sib[..3333]);
        de.process_stream(&mut chunked_sib[3333..7777]);
        de.process_stream(&mut chunked_sib[7777..]);
        let max_de_diff = whole_sib
            .iter()
            .zip(&chunked_sib)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_de_diff < 1e-12, "de-esser chunk drift={max_de_diff}");
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
        assert!(
            rms(&whole_sib[2000..]) < rms(&sib[2000..]) * 0.72,
            "de-esser must attenuate 7.2 kHz sibilance"
        );
        let mut whole_vowel = vowel.clone();
        StreamingDeEsser::new(sr, true).process_stream(&mut whole_vowel);
        assert!(
            (rms(&whole_vowel[2000..]) - rms(&vowel[2000..])).abs() < 0.01,
            "de-esser must preserve low/mid vowel body"
        );

        // 2. 5-Distance EQ profiles: distinct taxonomy + exact streaming continuity.
        assert_eq!(DistanceEqProfile::from_pose_and_distance("far_seat", 1.3), DistanceEqProfile::Far);
        assert_eq!(DistanceEqProfile::from_pose_and_distance("behind", 0.7), DistanceEqProfile::MidRearElevated);
        assert_eq!(DistanceEqProfile::from_pose_and_distance("beside", 0.35), DistanceEqProfile::Beside);
        assert_eq!(DistanceEqProfile::from_pose_and_distance("chest_hug", 0.16), DistanceEqProfile::IntimateHold);
        assert_eq!(DistanceEqProfile::from_pose_and_distance("ear", 0.04), DistanceEqProfile::NearEar);
        let mut eq_whole = vowel.clone();
        StreamingDistanceEq::new(sr, DistanceEqProfile::IntimateHold).process_stream(&mut eq_whole);
        let mut eq_chunked = vowel.clone();
        let mut eq = StreamingDistanceEq::new(sr, DistanceEqProfile::IntimateHold);
        eq.process_stream(&mut eq_chunked[..4096]);
        eq.process_stream(&mut eq_chunked[4096..]);
        assert!(eq_whole.iter().zip(&eq_chunked).all(|(a, b)| (a - b).abs() < 1e-12));

        // 3. RoomToneGenerator: continuous ~ -45 dBFS warm stereo floor.
        let mut rt = RoomToneGenerator::default_45dbfs(sr);
        let tone_blk = rt.read_frames(sr as usize);
        let tone_rms = (tone_blk
            .iter()
            .map(|&[l, r]| 0.5 * ((l as f64).powi(2) + (r as f64).powi(2)))
            .sum::<f64>()
            / tone_blk.len() as f64)
            .sqrt();
        let tone_db = 20.0 * tone_rms.max(1e-12).log10();
        assert!(
            (-52.0..=-38.0).contains(&tone_db),
            "expected ~ -45 dBFS room tone, got {tone_db:.2} dBFS"
        );

        // 4. BedroomEarlyReflections: strictly dry at <= 10 cm, audible subtle tail at 0.55 m, exact streaming parity.
        let mut rir_near = BedroomEarlyReflections::new(sr, 0.34, 0.08, true);
        assert_eq!(rir_near.wet_mix(), 0.0);
        let mut near_buf = vec![[0.25, 0.25]; 2048];
        let near_orig = near_buf.clone();
        rir_near.process_stream_in_place(&mut near_buf);
        assert_eq!(near_buf, near_orig, "RIR must be strictly dry at <= 10 cm");

        let mut impulse = vec![[0.0f64; 2]; sr as usize / 2];
        for i in 0..400 {
            let s = 0.35 * (2.0 * PI * 900.0 * i as f64 / sr as f64).sin();
            impulse[i] = [s, s];
        }
        let mut rir_whole = impulse.clone();
        BedroomEarlyReflections::new(sr, 0.35, 0.55, true).process_stream_in_place(&mut rir_whole);
        let mut rir_chunked = impulse.clone();
        let mut rir = BedroomEarlyReflections::new(sr, 0.35, 0.55, true);
        rir.process_stream_in_place(&mut rir_chunked[..5000]);
        rir.process_stream_in_place(&mut rir_chunked[5000..]);
        assert!(rir_whole.iter().zip(&rir_chunked).all(|(a, b)| (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12));
        let er_energy: f64 = rir_whole[400..4000].iter().map(|&[l, r]| l * l + r * r).sum();
        assert!(er_energy > 1e-4, "expected subtle early reflections at 0.55 m");

        // 5. VoiceSidechainBus: atomic RMS envelope ducking & clean reset.
        let bus = VoiceSidechainBus::new();
        assert!(!bus.is_active());
        assert_eq!(bus.duck_gain(0.22), 1.0);
        let loud: Vec<[f32; 2]> = vec![[0.12, 0.12]; 512];
        bus.publish_f32(&loud);
        bus.publish_f32(&loud);
        assert!(bus.is_active());
        let g = bus.duck_gain(0.22);
        assert!(g < 0.45 && g >= 0.22, "expected sidechain ducking near floor, got {g}");
        bus.clear();
        assert!(!bus.is_active());
        assert_eq!(bus.duck_gain(0.22), 1.0);
    }

    #[test]
    fn listener_head_yaw_counter_rotates_world_source_azimuth() {
        // Zero / non-finite yaw is bit-exact identity.
        let ahead = [0.0, 1.0, 0.15];
        assert_eq!(apply_listener_head_yaw(ahead, 0.0), ahead);
        assert_eq!(apply_listener_head_yaw(ahead, f64::NAN), ahead);

        // Turning head RIGHT (+90 deg) moves a world-ahead source to listener LEFT (-x).
        let rot_r = apply_listener_head_yaw(ahead, 90.0);
        assert!((rot_r[0] + 1.0).abs() < 1e-9 && rot_r[1].abs() < 1e-9 && (rot_r[2] - 0.15).abs() < 1e-9);

        // Turning head RIGHT (+90 deg) brings a world-right source directly ahead (+y).
        let world_right = [0.55, 0.0, -0.05];
        let rot_facing = apply_listener_head_yaw(world_right, 90.0);
        assert!(rot_facing[0].abs() < 1e-9 && (rot_facing[1] - 0.55).abs() < 1e-9 && (rot_facing[2] + 0.05).abs() < 1e-9);

        // Turning head LEFT (-90 deg) moves a world-ahead source to listener RIGHT (+x).
        let rot_l = apply_listener_head_yaw(ahead, -90.0);
        assert!((rot_l[0] - 1.0).abs() < 1e-9 && rot_l[1].abs() < 1e-9);
    }
}
