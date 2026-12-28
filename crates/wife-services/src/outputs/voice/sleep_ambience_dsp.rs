//! Bedtime ambience (rain, pink/white noise, soft ASMR textures) with seamless crossfade looping,
//! smooth fade-in/fade-out, and automatic speech ducking.
//!
//! Faithful pure-Rust port of `WifeBody/services/sleep_ambience.py` & `sleep_sounds.py`.

use crate::drivers::waveout_sink::AudioSink;
use crate::outputs::voice::binaural_physics::{apply_biquads, randn_vec, stereo_f32_to_pcm16, Biquad, VoiceSidechainBus};
use crate::outputs::voice::foley::load_wav_mono;
use crate::engines::tts_zonos::AudioChunk;
use anyhow::Result;
use parking_lot::Mutex;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use wife_mind::intuition::Immediate;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::collections::VecDeque;
use std::sync::Arc;

pub const SLEEP_SR: u32 = 44100;
pub const BACKGROUND_SHARE: f64 = 0.14;
pub const BACKGROUND_GAIN: f32 = 0.32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SleepSoundKind {
    Rain,
    WhiteNoise,
    PinkNoise,
    Air,
    Pulse,
    Brush,
    Grains,
    Droplets,
    Auto,
}



// -- Fade-In / Fade-Out & Speech Ducking Envelope --------------------------

#[derive(Debug, Clone)]
pub struct AmbienceEnvelope {
    pub level: f32,
    pub duck: f32,
    pub fade_in_s: f32,
    pub fade_out_s: f32,
    pub duck_down_s: f32,
    pub duck_up_s: f32,
    pub duck_floor: f32,
}

impl Default for AmbienceEnvelope {
    fn default() -> Self {
        Self {
            level: 0.0,
            duck: 1.0,
            fade_in_s: 0.45,
            fade_out_s: 0.85,
            duck_down_s: 0.16,
            duck_up_s: 1.05,
            duck_floor: 0.22,
        }
    }
}

/// Playback & speech-ducking state for `AmbienceEnvelope::apply` (0 adjacent bools).
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeState {
    pub playing: bool,
    pub speaking: bool,
}

impl AmbienceEnvelope {
    /// Applies smooth fade-in / fade-out and speech ducking in-place.
        pub fn apply(&mut self, block: &mut [[f32; 2]], sr: u32, state: EnvelopeState) {
        let playing = state.playing;
        let speaking = state.speaking;
        let n = block.len();
        if n == 0 {
            return;
        }
        let target_lvl = if playing { 1.0 } else { 0.0 };
        let lvl_s = if playing { self.fade_in_s } else { self.fade_out_s }.max(1e-4);
        let d_lvl = (n as f32) / (sr as f32 * lvl_s);
        let end_lvl = (self.level + d_lvl).min((self.level - d_lvl).max(target_lvl));

        let target_duck = if speaking { self.duck_floor } else { 1.0 };
        let duck_s = if speaking { self.duck_down_s } else { self.duck_up_s }.max(1e-4);
        let d_duck = (n as f32) / (sr as f32 * duck_s);
        let end_duck = (self.duck + d_duck).min((self.duck - d_duck).max(target_duck));

        let denom = (n.saturating_sub(1)).max(1) as f32;
        for (i, frame) in block.iter_mut().enumerate() {
            let u = i as f32 / denom;
            let lvl = self.level + (end_lvl - self.level) * u;
            let dk = self.duck + (end_duck - self.duck) * u;
            let g = lvl * dk;
            frame[0] *= g;
            frame[1] *= g;
        }
        self.level = end_lvl;
        self.duck = end_duck;
    }
}

// -- Seamless Looping Stereo Sleep Sound Generator -------------------------

fn band_noise(rng: &mut StdRng, n: usize, sr: u32, lo: f64, hi: f64) -> Vec<f64> {
    let x = apply_biquads(
        &randn_vec(rng, n),
        &[
            Biquad::highpass(sr, lo, 0.70710678),
            Biquad::lowpass(sr, hi, 0.70710678),
        ],
    );
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / n.max(1) as f64).sqrt().max(1e-9);
    x.into_iter().map(|v| v / rms).collect()
}

#[derive(Debug, Clone, Copy)]
struct SlowModSpec {
    n: usize,
    sr: u32,
    step_s: f64,
    lo: f64,
    hi: f64,
}

fn slow_mod(rng: &mut StdRng, spec: SlowModSpec) -> Vec<f64> {
    let SlowModSpec { n, sr, step_s, lo, hi } = spec;
    let step_n = (step_s * sr as f64).max(1.0);
    let pts = (n as f64 / step_n).ceil() as usize + 2;
    let vals: Vec<f64> = (0..pts).map(|_| rng.gen_range(lo..hi)).collect();
    (0..n)
        .map(|i| {
            let t = i as f64 / step_n;
            let idx = (t.floor() as usize).min(pts - 2);
            let frac = t - idx as f64;
            let w = 0.5 * (1.0 - (PI * frac).cos());
            vals[idx] * (1.0 - w) + vals[idx + 1] * w
        })
        .collect()
}

fn render_rain_section(rng: &mut StdRng, frames: usize, sr: u32) -> Vec<[f32; 2]> {
    let mut out = vec![[0.0f32; 2]; frames];
    let swell_l = slow_mod(rng, SlowModSpec { n: frames, sr, step_s: 0.42, lo: 0.55, hi: 1.12 });
    let swell_r = slow_mod(rng, SlowModSpec { n: frames, sr, step_s: 0.46, lo: 0.55, hi: 1.12 });
    let bed_l = band_noise(rng, frames, sr, 420.0, 5800.0);
    let bed_r = band_noise(rng, frames, sr, 420.0, 5800.0);
    let warm_l = band_noise(rng, frames, sr, 120.0, 750.0);
    let warm_r = band_noise(rng, frames, sr, 120.0, 750.0);
    for i in 0..frames {
        let l = (0.042 * bed_l[i] + 0.025 * warm_l[i]) * swell_l[i];
        let r = (0.042 * bed_r[i] + 0.025 * warm_r[i]) * swell_r[i];
        out[i] = [l as f32, r as f32];
    }
    // Gentle scattered soft rain droplets
    let secs = frames as f64 / sr as f64;
    let rate = rng.gen_range(16.0..38.0);
    let mut at = 0.05;
    while at < secs - 0.08 {
        let len = (rng.gen_range(0.008..0.024) * sr as f64).round() as usize;
        let hz = rng.gen_range(520.0..1450.0);
        let tau = rng.gen_range(0.006..0.014);
        let amp = rng.gen_range(0.008..0.026);
        let pan = rng.gen_range(-0.75..0.75);
        let gl = ((1.0 - 0.5 * pan) * amp) as f32;
        let gr = ((1.0 + 0.5 * pan) * amp) as f32;
        let start = (at * sr as f64).round() as usize;
        let mut phase = 0.0;
        for j in 0..len {
            if start + j >= frames {
                break;
            }
            let t = j as f64 / sr as f64;
            let f = hz * (1.0 - 0.25 * (-t / 0.010).exp());
            phase += 2.0 * PI * f / sr as f64;
            let env = (-t / tau).exp() * (t / 0.002).min(1.0);
            let s = (phase.sin() * env) as f32;
            out[start + j][0] += s * gl;
            out[start + j][1] += s * gr;
        }
        let u: f64 = rng.gen::<f64>().max(1e-6);
        at += -u.ln() / rate;
    }
    out
}

fn render_noise_section(rng: &mut StdRng, frames: usize, sr: u32, pink: bool) -> Vec<[f32; 2]> {
    let (lo, hi) = if pink { (60.0, 2200.0) } else { (120.0, 6200.0) };
    let mut l = band_noise(rng, frames, sr, lo, hi);
    let mut r = band_noise(rng, frames, sr, lo, hi);
    if pink {
        let tilt = [Biquad::highshelf(sr, 450.0, -7.5, 0.707)];
        l = apply_biquads(&l, &tilt);
        r = apply_biquads(&r, &tilt);
    }
    let swell = slow_mod(rng, SlowModSpec { n: frames, sr, step_s: 0.65, lo: 0.80, hi: 1.05 });
    (0..frames)
        .map(|i| {
            let g = 0.055 * swell[i];
            [(l[i] * g) as f32, (r[i] * g) as f32]
        })
        .collect()
}

fn render_air_section(rng: &mut StdRng, frames: usize, sr: u32) -> Vec<[f32; 2]> {
    let l_lo = band_noise(rng, frames, sr, 28.0, 90.0);
    let r_lo = band_noise(rng, frames, sr, 28.0, 90.0);
    let l_soft = band_noise(rng, frames, sr, 90.0, 480.0);
    let r_soft = band_noise(rng, frames, sr, 90.0, 480.0);
    let m_l = slow_mod(rng, SlowModSpec { n: frames, sr, step_s: 0.35, lo: 0.35, hi: 1.10 });
    let m_r = slow_mod(rng, SlowModSpec { n: frames, sr, step_s: 0.38, lo: 0.35, hi: 1.10 });
    (0..frames)
        .map(|i| {
            let l = (0.045 * l_lo[i] + 0.015 * l_soft[i]) * m_l[i];
            let r = (0.045 * r_lo[i] + 0.015 * r_soft[i]) * m_r[i];
            [l as f32, r as f32]
        })
        .collect()
}

fn render_pulse_section(rng: &mut StdRng, frames: usize, sr: u32) -> Vec<[f32; 2]> {
    let mut out = render_air_section(rng, frames, sr);
    for f in &mut out {
        f[0] *= 0.25;
        f[1] *= 0.25;
    }
    let pulse_n = (0.17 * sr as f64).round() as usize;
    let sides = if rng.gen::<f64>() < 0.35 {
        [rng.gen_range(0.01..0.05), 1.0]
    } else {
        [1.0, rng.gen_range(0.01..0.05)]
    };
    let target = rng.gen_range(0.50..0.62);
    let mut interval = target;
    let mut at = 0.12;
    let secs = frames as f64 / sr as f64;
    while at < secs - 0.2 {
        interval = (0.89 * interval + 0.11 * target + rng.gen_range(-0.02f64..0.02f64)).clamp(0.40, 0.75);
        let pair = rng.gen_range(0.39..0.47) * interval;
        let base = rng.gen_range(34.0..45.0);
        for (off, strength) in [(0.0, 1.0), (pair, rng.gen_range(0.59..0.95))] {
            let tau = rng.gen_range(0.018..0.032);
            let start = ((at + off) * sr as f64).round() as usize;
            for j in 0..pulse_n {
                if start + j >= frames {
                    break;
                }
                let t = j as f64 / sr as f64;
                let env = (t / tau) * (1.0 - t / tau).exp();
                let phase = 2.0 * PI * ((base + 8.0) * t - 36.0 * t * t);
                let s = (0.14 * strength * phase.sin() * env) as f32;
                out[start + j][0] += s * sides[0];
                out[start + j][1] += s * sides[1];
            }
        }
        at += interval;
    }
    out
}

/// Crossfades the tail `overlap` frames into the head `overlap` frames of a buffer for seamless looping.
pub fn crossfade_loop_in_place(buf: &mut Vec<[f32; 2]>, overlap: usize) {
    if buf.len() <= overlap * 2 || overlap == 0 {
        return;
    }
    let body_len = buf.len() - overlap;
    for i in 0..overlap {
        let u = (i as f32) / (overlap.saturating_sub(1).max(1) as f32);
        let fade_in = (0.5 * std::f32::consts::PI * u).sin().powi(2);
        let fade_out = 1.0 - fade_in;
        let tail = buf[body_len + i];
        let head = buf[i];
        buf[i] = [
            tail[0] * fade_out + head[0] * fade_in,
            tail[1] * fade_out + head[1] * fade_in,
        ];
    }
    buf.truncate(body_len);
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    0.29 * (x / 0.29).tanh()
}

/// Seamless crossfading stereo sleep-ambience block generator.
pub struct SleepAmbienceStream {
    sr: u32,
    kind: SleepSoundKind,
    rng: StdRng,
    section_frames: usize,
    overlap_frames: usize,
    current: Vec<[f32; 2]>,
    tail: Option<Vec<[f32; 2]>>,
    cursor: usize,
    fixed_loop: Option<Vec<[f32; 2]>>,
}

impl SleepAmbienceStream {
    pub fn new(kind: SleepSoundKind, sr: u32, section_seconds: f64, overlap_seconds: f64, seed: u64) -> Self {
        let section_frames = ((section_seconds * sr as f64).round() as usize).max(sr as usize / 4);
        let overlap_frames = ((overlap_seconds * sr as f64).round() as usize)
            .min(section_frames / 2)
            .max(1);
        let mut s = Self {
            sr,
            kind,
            rng: StdRng::seed_from_u64(seed),
            section_frames,
            overlap_frames,
            current: Vec::new(),
            tail: None,
            cursor: 0,
            fixed_loop: None,
        };
        s.generate_next_section();
        s
    }

    /// Loads a local WAV file and prepares a seamlessly crossfaded stereo loop buffer.
    pub fn from_wav(path: &Path, sr: u32, overlap_seconds: f64) -> Result<Self> {
        let mono = load_wav_mono(path, sr)?;
        let mut stereo: Vec<[f32; 2]> = mono.into_iter().map(|v| [v as f32, v as f32]).collect();
        let ov = ((overlap_seconds * sr as f64).round() as usize).min(stereo.len() / 3);
        crossfade_loop_in_place(&mut stereo, ov);
        Ok(Self {
            sr,
            kind: SleepSoundKind::Auto,
            rng: StdRng::seed_from_u64(1),
            section_frames: stereo.len().max(1),
            overlap_frames: ov,
            current: Vec::new(),
            tail: None,
            cursor: 0,
            fixed_loop: Some(stereo),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sr
    }

    fn generate_next_section(&mut self) {
        let total = self.section_frames + self.overlap_frames;
        let kind = match self.kind {
            SleepSoundKind::Auto => match self.rng.gen_range(0..4) {
                0 => SleepSoundKind::Rain,
                1 => SleepSoundKind::PinkNoise,
                2 => SleepSoundKind::Air,
                _ => SleepSoundKind::Pulse,
            },
            k => k,
        };
        let mut audio = match kind {
            SleepSoundKind::Rain | SleepSoundKind::Droplets => {
                render_rain_section(&mut self.rng, total, self.sr)
            }
            SleepSoundKind::WhiteNoise | SleepSoundKind::Grains => {
                render_noise_section(&mut self.rng, total, self.sr, false)
            }
            SleepSoundKind::PinkNoise | SleepSoundKind::Brush => {
                render_noise_section(&mut self.rng, total, self.sr, true)
            }
            SleepSoundKind::Air => render_air_section(&mut self.rng, total, self.sr),
            SleepSoundKind::Pulse => render_pulse_section(&mut self.rng, total, self.sr),
            SleepSoundKind::Auto => render_rain_section(&mut self.rng, total, self.sr),
        };

        // Crossfade previous section's tail into this section's head using sin^2 equal-power ramp.
        if let Some(ref prev_tail) = self.tail {
            let ov = self.overlap_frames.min(prev_tail.len()).min(audio.len());
            let denom = (ov.saturating_sub(1)).max(1) as f32;
            for i in 0..ov {
                let ramp = (0.5 * std::f32::consts::PI * (i as f32 / denom)).sin().powi(2);
                audio[i][0] = prev_tail[i][0] * (1.0 - ramp) + audio[i][0] * ramp;
                audio[i][1] = prev_tail[i][1] * (1.0 - ramp) + audio[i][1] * ramp;
            }
        }
        let next_tail = audio[self.section_frames..].to_vec();
        audio.truncate(self.section_frames);
        self.tail = Some(next_tail);
        self.current = audio;
        self.cursor = 0;
    }

    /// Reads `frames` continuous stereo samples, seamlessly crossing section/loop boundaries.
    pub fn read_frames(&mut self, frames: usize) -> Vec<[f32; 2]> {
        let mut out = Vec::with_capacity(frames);
        if let Some(ref buf) = self.fixed_loop {
            if buf.is_empty() {
                return vec![[0.0; 2]; frames];
            }
            for _ in 0..frames {
                let f = buf[self.cursor];
                out.push([soft_limit(f[0]), soft_limit(f[1])]);
                self.cursor = (self.cursor + 1) % buf.len();
            }
            return out;
        }
        while out.len() < frames {
            if self.cursor >= self.current.len() {
                self.generate_next_section();
            }
            let avail = (self.current.len() - self.cursor).min(frames - out.len());
            for i in 0..avail {
                let f = self.current[self.cursor + i];
                out.push([soft_limit(f[0]), soft_limit(f[1])]);
            }
            self.cursor += avail;
        }
        out
    }
}

// -- SleepAmbience State Controller ----------------------------------------

struct AmbienceState {
    enabled: bool,
    requested: bool,
    closed: bool,
    voices: usize,
    envelope: AmbienceEnvelope,
}

#[derive(Clone)]
pub struct SleepAmbience {
    state: Arc<Mutex<AmbienceState>>,
    stop_flag: Arc<AtomicBool>,
    sidechain: Arc<Mutex<Option<Arc<VoiceSidechainBus>>>>,
}

/// RAII guard for active speech while sleep ambience is running (triggers ducking + share reservation).
pub struct SpeechShareGuard {
    state: Arc<Mutex<AmbienceState>>,
    pub voice_share: f64,
}

impl Drop for SpeechShareGuard {
    fn drop(&mut self) {
        let mut s = self.state.lock();
        s.voices = s.voices.saturating_sub(1);
    }
}

impl SleepAmbience {
    pub fn new(enabled: bool) -> Self {
        Self {
            state: Arc::new(Mutex::new(AmbienceState {
                enabled,
                requested: false,
                closed: false,
                voices: 0,
                envelope: AmbienceEnvelope::default(),
            })),
            stop_flag: Arc::new(AtomicBool::new(false)),
            sidechain: Arc::new(Mutex::new(None)),
        }
    }

    pub fn set_sidechain(&self, bus: Arc<VoiceSidechainBus>) {
        *self.sidechain.lock() = Some(bus);
    }

    pub fn with_sidechain(self, bus: Arc<VoiceSidechainBus>) -> Self {
        self.set_sidechain(bus);
        self
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.state.lock().enabled = enabled;
    }

    pub fn active(&self) -> bool {
        let s = self.state.lock();
        s.requested && s.enabled && !s.closed
    }

    pub fn user_intent(&self, cue:Immediate) {
        match cue {
            Immediate::Bedtime | Immediate::ContinueBedtime => self.set_playing(true),
            Immediate::Acknowledge | Immediate::Sleepy | Immediate::Settled => (),
            _ => self.set_playing(false),
        }
    }

    pub fn set_playing(&self, on: bool) {
        let mut s = self.state.lock();
        s.envelope.fade_out_s = 0.85;
        if on && !s.closed && s.enabled {
            s.requested = true;
        } else {
            s.requested = false;
        }
    }

    /// Trigger a smooth fade-in over `duration_secs` (e.g., 8 s ramp from 0 to target volume).
    pub fn fade_in_over(&self, duration_secs: f32) {
        let mut s = self.state.lock();
        s.envelope.fade_in_s = duration_secs.max(0.1);
        s.envelope.fade_out_s = 0.85;
        if !s.closed && s.enabled {
            s.requested = true;
        }
    }

    /// Return the configured fade-in duration in seconds.
    pub fn fade_in_secs(&self) -> f32 {
        self.state.lock().envelope.fade_in_s
    }

    /// Trigger a smooth fade-out over `duration_secs` (e.g., 600 s slow rain fade after sleep detection).
    pub fn fade_out_over(&self, duration_secs: f32) {
        let mut s = self.state.lock();
        s.envelope.fade_out_s = duration_secs.max(0.1);
        s.requested = false;
    }

    /// Return the configured fade-out duration in seconds.
    pub fn fade_out_secs(&self) -> f32 {
        self.state.lock().envelope.fade_out_s
    }



    pub fn begin_speech(&self) -> SpeechShareGuard {
        let mut s = self.state.lock();
        let reserve = s.requested && s.enabled && !s.closed;
        s.voices += 1;
        SpeechShareGuard {
            state: Arc::clone(&self.state),
            voice_share: if reserve { 1.0 - BACKGROUND_SHARE } else { 1.0 },
        }
    }

    pub fn close(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let mut s = self.state.lock();
        s.closed = true;
        s.requested = false;
    }

    /// Produces the next envelope-shaped stereo block (`None` once stopped and faded to 0.0).
    pub fn next_block(
        &self,
        stream: &mut SleepAmbienceStream,
        frames: usize,
    ) -> Option<Vec<[f32; 2]>> {
        let mut block = stream.read_frames(frames);
        for f in &mut block {
            f[0] *= BACKGROUND_GAIN;
            f[1] *= BACKGROUND_GAIN;
        }
        let sidechain_bus = self.sidechain.lock().clone();
        let sc_active = sidechain_bus.as_ref().is_some_and(|b| b.is_active());
        let mut s = self.state.lock();
        let playing = s.requested && s.enabled && !s.closed;
        let speaking = s.voices > 0 || sc_active;
        if !playing && s.envelope.level <= 1e-6 {
            return None;
        }
        s.envelope.apply(&mut block, stream.sample_rate(), EnvelopeState { playing, speaking });
        if let Some(ref bus) = sidechain_bus {
            let sc_gain = bus.duck_gain(s.envelope.duck_floor);
            if sc_gain < 0.999 && s.voices == 0 {
                for f in &mut block {
                    f[0] *= sc_gain;
                    f[1] *= sc_gain;
                }
            }
        }
        Some(block)
    }

    /// Runs a background ambience loop into any `AudioSink` until faded out or cancelled.
    pub fn run_into_sink(
        &self,
        sink: Arc<dyn AudioSink>,
        kind: SleepSoundKind,
        cancel: Arc<AtomicBool>,
    ) {
        let mut stream = SleepAmbienceStream::new(kind, SLEEP_SR, 12.0, 2.0, 2026);
        let step = (SLEEP_SR / 20) as usize; // 50 ms blocks
        while !cancel.load(Ordering::Relaxed) && !self.stop_flag.load(Ordering::Relaxed) {
            let Some(block) = self.next_block(&mut stream, step) else {
                break;
            };
            let chunk = AudioChunk {
                pcm: stereo_f32_to_pcm16(&block),
                sample_rate: SLEEP_SR,
                channels: 2,
                spatial: None,
                scene: None,
            };
            if !sink.play_chunk(&chunk, &cancel).unwrap_or(false) {
                break;
            }
        }
    }
}

// -- 1-2 hour persistent sleep-companion ASMR state machine (SleepCompanionLoop) --

/// Maximum continuous persistent bedtime-companion duration (120 minutes = 7200 s).
pub const SLEEP_COMPANION_MAX_SECS: f64 = 120.0 * 60.0;
/// Maximum character count for the sliding bedtime story memo.
pub const SLEEP_STORY_MEMO_MAX_CHARS: usize = 150;
/// Retain only the most recent 4 segments to prevent repetition and context bloat.
pub const SLEEP_RECENT_SEGMENTS_MAX: usize = 4;
/// Smooth fade-out duration for rain/white noise after sleep is detected (10 min = 600 s).
pub const ASLEEP_RAIN_FADE_OUT_SECS: f32 = 600.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepCompanionPhase {
    /// Phase 1 (0-25 min): ongoing story / soft whispers, 4-8 s pause between segments.
    Phase1,
    /// Phase 2 (25-60 min): slower short phrases / gentle breathing cues, 10-30 s pause, no waking questions.
    Phase2,
    /// Phase 3 (60-120 min): very soft half-asleep murmurs, 45-90 s pause between segments.
    Phase3,
}

impl SleepCompanionPhase {
    pub fn from_elapsed_secs(elapsed_secs: f64) -> Self {
        let e = elapsed_secs.max(0.0);
        if e < 25.0 * 60.0 {
            Self::Phase1
        } else if e < 60.0 * 60.0 {
            Self::Phase2
        } else {
            Self::Phase3
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Self::Phase1 => 1,
            Self::Phase2 => 2,
            Self::Phase3 => 3,
        }
    }

    /// Return the inter-segment pause range `(min_secs, max_secs)` for this phase.
    pub fn pause_range_secs(self) -> (f64, f64) {
        match self {
            Self::Phase1 => (4.0, 8.0),
            Self::Phase2 => (10.0, 30.0),
            Self::Phase3 => (45.0, 90.0),
        }
    }

    /// Return the localized phase pacing hint inserted into the active bedtime snapshot.
    pub fn pacing_hint(self) -> String {
        let key = match self {
            Self::Phase1 => wife_i18n::PromptKey::SleepPhase1,
            Self::Phase2 => wife_i18n::PromptKey::SleepPhase2,
            Self::Phase3 => wife_i18n::PromptKey::SleepPhase3,
        };
        wife_i18n::global().her().text(key).into_string()
    }
}

/// Combined sensor signals for sleep detection (AirPods stillness / phone lock / resting heart rate).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SleepSignals {
    /// Duration in seconds that AirPods head pose has been still (>= 600 s treated as long stillness).
    pub headset_still_secs: Option<f64>,
    /// Whether the phone screen is locked.
    pub phone_locked: Option<bool>,
    /// Resting heart rate in bpm (populated only when heart-rate sensing is enabled).
    pub resting_hr_bpm: Option<f64>,
    /// Optional historical resting heart-rate baseline in bpm.
    pub hr_baseline_bpm: Option<f64>,
}

impl SleepSignals {
    /// Determine whether the user has fallen asleep from AirPods stillness, phone lock, and optional resting HR.
    pub fn asleep_detected(&self) -> bool {
        // Explicitly unlocked means the user is still awake.
        if self.phone_locked == Some(false) {
            return false;
        }
        let still = self.headset_still_secs.map(|s| s >= 600.0).unwrap_or(false);
        let locked = self.phone_locked.unwrap_or(false);

        if let Some(bpm) = self.resting_hr_bpm {
            let hr_calm = match self.hr_baseline_bpm {
                Some(base) => bpm <= (base - 3.0).max(52.0) || bpm <= 62.0,
                None => bpm <= 62.0,
            };
            hr_calm && (still || locked)
        } else {
            still && locked
        }
    }
}

/// Read-only view of bedtime companion state for snapshots and offline rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SleepCompanionSnapshot {
    pub active: bool,
    pub elapsed_mins: u32,
    pub phase: SleepCompanionPhase,
    pub sleep_story_memo: String,
    pub recent_segments: Vec<String>,
    pub voice_silenced: bool,
}

impl SleepCompanionSnapshot {
    /// Format the active bedtime snapshot line; empty when inactive or voice-silenced.
    pub fn format_snapshot_line(&self) -> String {
        if !self.active || self.voice_silenced {
            return String::new();
        }
        let head = wife_i18n::global().her().fmt_sleep_status(&self.phase.pacing_hint(), self.elapsed_mins as u32, &self.phase.number().to_string()).into_string();
        let memo = self.sleep_story_memo.trim();
        if memo.is_empty() {
            head
        } else {
            wife_i18n::global().her().fmt_sleep_status_memo(&head, memo).into_string()
        }
    }
}

fn trim_to_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = s.chars().take(keep).collect();
    out.push(wife_core::text::ELLIPSIS);
    out
}

fn build_sliding_story_memo(segments: &VecDeque<String>) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(segments.len());
    for seg in segments {
        let cleaned = seg.split_whitespace().collect::<Vec<_>>().join(" ");
        let cleaned = cleaned.trim();
        if !cleaned.is_empty() {
            parts.push(cleaned.to_string());
        }
    }
    if parts.is_empty() {
        return String::new();
    }
    let joined = parts.join("; ");
    if joined.chars().count() <= SLEEP_STORY_MEMO_MAX_CHARS {
        return joined;
    }
    // Keep a tail sliding window favoring the newest segments, strictly <= 150 chars.
    let chars: Vec<char> = joined.chars().collect();
    let tail_start = chars.len().saturating_sub(SLEEP_STORY_MEMO_MAX_CHARS - 1);
    let tail: String = chars[tail_start..].iter().collect();
    format!("{}{tail}", wife_core::text::ELLIPSIS)
}

struct SleepCompanionState {
    active: bool,
    expired: bool,
    started_at: f64,
    last_spoke_at: f64,
    voice_silenced: bool,
    fade_triggered: bool,
    sleep_story_memo: String,
    recent_segments: VecDeque<String>,
    segments_spoken: usize,
    pause_override_secs: Option<f64>,
}

impl Default for SleepCompanionState {
    fn default() -> Self {
        Self {
            active: false,
            expired: false,
            started_at: 0.0,
            last_spoke_at: 0.0,
            voice_silenced: false,
            fade_triggered: false,
            sleep_story_memo: String::new(),
            recent_segments: VecDeque::with_capacity(SLEEP_RECENT_SEGMENTS_MAX),
            segments_spoken: 0,
            pause_override_secs: None,
        }
    }
}

impl SleepCompanionState {
    fn pause_after(&self, at: f64) -> f64 {
        if let Some(seconds) = self.pause_override_secs {
            return seconds;
        }
        let phase = SleepCompanionPhase::from_elapsed_secs((at - self.started_at).max(0.0));
        let (lo, hi) = phase.pause_range_secs();
        let frac = (self.segments_spoken % 5) as f64 / 4.0;
        lo + (hi - lo) * frac
    }
}

/// 60-120 min continuous sleep-companion state machine: lifts the 2-sentence `go_on` cap,
/// paces pauses across 3 phases, maintains a <=150-char sliding memo and last 4 segments,
/// silences voice with a 10-min rain fade on sleep detection, and allows soft interruption.
#[derive(Clone, Default)]
pub struct SleepCompanionLoop {
    state: Arc<Mutex<SleepCompanionState>>,
}

impl SleepCompanionLoop {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start persistent bedtime companion mode (or restart a fresh 120-min round).
    pub fn start(&self, now: f64) {
        let mut s = self.state.lock();
        s.active = true;
        s.expired = false;
        s.started_at = now;
        s.last_spoke_at = now;
        s.voice_silenced = false;
        s.fade_triggered = false;
        s.sleep_story_memo.clear();
        s.recent_segments.clear();
        s.segments_spoken = 0;
    }

    /// Exit persistent bedtime companion mode.
    pub fn stop(&self) {
        let mut s = self.state.lock();
        s.active = false;
        s.expired = false;
        s.voice_silenced = false;
        s.fade_triggered = false;
    }

    pub fn is_active(&self) -> bool {
        self.state.lock().active
    }

    pub fn is_expired(&self) -> bool {
        self.state.lock().expired
    }

    pub fn is_voice_silenced(&self) -> bool {
        self.state.lock().voice_silenced
    }

    pub fn segments_spoken(&self) -> usize {
        self.state.lock().segments_spoken
    }

    pub fn sleep_story_memo(&self) -> String {
        self.state.lock().sleep_story_memo.clone()
    }

    pub fn recent_segments(&self) -> Vec<String> {
        self.state.lock().recent_segments.iter().cloned().collect()
    }

    /// Return the companion phase at timestamp `now`.
    pub fn phase_at(&self, now: f64) -> SleepCompanionPhase {
        let s = self.state.lock();
        SleepCompanionPhase::from_elapsed_secs((now - s.started_at).max(0.0))
    }

    /// Override the inter-segment pause seconds (test-only helper; `None` in production).
    pub fn set_pause_override_secs(&self, secs: Option<f64>) {
        self.state.lock().pause_override_secs = secs.map(|v| v.max(0.0));
    }

    /// Compute the pause before the next utterance (strictly within the phase range).
    pub fn next_pause_secs(&self, now: f64) -> f64 {
        self.state.lock().pause_after(now)
    }

    /// Return whether it is time to speak the next companion segment (uncapped by `go_on`).
    pub fn should_speak_next(&self, now: f64) -> bool {
        let s = self.state.lock();
        if !s.active || s.voice_silenced {
            return false;
        }
        let elapsed = (now - s.started_at).max(0.0);
        if elapsed >= SLEEP_COMPANION_MAX_SECS {
            return false;
        }
        // Crossing a phase boundary must not extend an already-scheduled pause; new pacing starts next segment.
        (now - s.last_spoke_at) >= s.pause_after(s.last_spoke_at)
    }

    /// Advance the pause clock when mobile relay only confirmed forwarding, without appending unconfirmed text to the memo.
    pub fn note_phone_dispatch(&self, now: f64) {
        let mut s = self.state.lock();
        if s.active && !s.voice_silenced && now >= s.started_at {
            s.last_spoke_at = s.last_spoke_at.max(now);
        }
    }

    /// Record a spoken bedtime segment: keep only the latest 4 and refresh the <=150-char sliding memo.
    pub fn record_segment(&self, text: &str, now: f64) {
        let cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let cleaned = cleaned.trim();
        if cleaned.is_empty() {
            return;
        }
        let mut s = self.state.lock();
        if !s.active {
            return;
        }
        s.recent_segments.push_back(cleaned.to_string());
        while s.recent_segments.len() > SLEEP_RECENT_SEGMENTS_MAX {
            s.recent_segments.pop_front();
        }
        s.sleep_story_memo = build_sliding_story_memo(&s.recent_segments);
        s.last_spoke_at = now;
        s.segments_spoken += 1;
    }

    /// Evaluate sleep signals or the 120-min cap; silences voice and triggers a 600 s ambience fade-out.
    /// Returns `true` on the transition from awake to silenced/expired.
    pub fn evaluate_sleep_signals(
        &self,
        signals: &SleepSignals,
        now: f64,
        ambience: Option<&SleepAmbience>,
    ) -> bool {
        let mut trigger_fade = false;
        {
            let mut s = self.state.lock();
            if !s.active || s.voice_silenced {
                return false;
            }
            let elapsed = (now - s.started_at).max(0.0);
            if elapsed >= SLEEP_COMPANION_MAX_SECS {
                // End the round at the 120-min cap (distinct from sensor silence) so a fresh request can restart.
                s.active = false;
                s.expired = true;
                s.voice_silenced = true;
                if !s.fade_triggered {
                    s.fade_triggered = true;
                    trigger_fade = true;
                }
            } else if signals.asleep_detected() {
                s.voice_silenced = true;
                if !s.fade_triggered {
                    s.fade_triggered = true;
                    trigger_fade = true;
                }
            } else {
                return false;
            }
        }
        if trigger_fade {
            if let Some(amb) = ambience {
                amb.fade_out_over(ASLEEP_RAIN_FADE_OUT_SECS);
            }
        }
        true
    }

    /// Handle user interruption at any time: explicit cancel stops bedtime mode; otherwise un-silences and resumes.
    pub fn on_user_interrupt(
        &self,
        user_text: &str,
        cue: Immediate,
        now: f64,
        ambience: Option<&SleepAmbience>,
    ) {
        if cue == Immediate::CancelBedtime {
            self.stop();
            if let Some(amb) = ambience {
                amb.set_playing(false);
            }
            return;
        }
        if cue.bedtime() {
            let need_restart = {
                let s = self.state.lock();
                !s.active || s.expired || (now - s.started_at).max(0.0) >= SLEEP_COMPANION_MAX_SECS
            };
            if need_restart {
                self.start(now);
                if let Some(amb) = ambience {
                    amb.set_playing(true);
                }
                return;
            }
        }
        let mut resumed_active = false;
        {
            let mut s = self.state.lock();
            if s.active {
                s.voice_silenced = false;
                s.fade_triggered = false;
                s.last_spoke_at = now;
                let cleaned = user_text.trim();
                if !cleaned.is_empty() && cue!=Immediate::Acknowledge {
                    let cue = wife_i18n::global().her().fmt_sleep_whisper_cue(&trim_to_chars(cleaned, 32)).into_string();
                    s.recent_segments.push_back(cue);
                    while s.recent_segments.len() > SLEEP_RECENT_SEGMENTS_MAX {
                        s.recent_segments.pop_front();
                    }
                    s.sleep_story_memo = build_sliding_story_memo(&s.recent_segments);
                }
                resumed_active = true;
            }
        }
        if resumed_active {
            if let Some(amb) = ambience {
                amb.set_playing(true);
            }
        }
    }

    /// Export a read-only bedtime companion snapshot at `now`.
    pub fn snapshot_at(&self, now: f64) -> SleepCompanionSnapshot {
        let s = self.state.lock();
        let elapsed = if s.active {
            (now - s.started_at).max(0.0)
        } else {
            0.0
        };
        SleepCompanionSnapshot {
            active: s.active,
            elapsed_mins: (elapsed / 60.0).floor() as u32,
            phase: SleepCompanionPhase::from_elapsed_secs(elapsed),
            sleep_story_memo: s.sleep_story_memo.clone(),
            recent_segments: s.recent_segments.iter().cloned().collect(),
            voice_silenced: s.voice_silenced,
        }
    }

    /// Render the active bedtime snapshot line directly (empty when inactive or silenced).
    pub fn snapshot_line_at(&self, now: f64) -> String {
        self.snapshot_at(now).format_snapshot_line()
    }
}

// -- Multi-signal bedtime prelude state machine (BedtimePhase / evaluate_bedtime_readiness) --

/// Cooldown duration after the user declines or interrupts bedtime prelude (45 minutes).
pub const BEDTIME_COOLDOWN_SECS: f64 = 45.0 * 60.0;
/// Natural fade-in duration for bedtime ambience (8 s ramp from 0 to target volume).
pub const BEDTIME_FADE_IN_SECS: f32 = 8.0;
/// Prelude offer prompt hint (handed to the mind for natural phrasing, never read verbatim).
pub fn bedtime_prelude_prompt() -> String {
    wife_i18n::global().her().text(wife_i18n::PromptKey::SleepInviteLate).into_string()
}
/// Settling-in confirmation prompt hint.
pub fn bedtime_settling_prompt() -> String {
    wife_i18n::global().her().text(wife_i18n::PromptKey::SleepInviteSleepy).into_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedtimePhase {
    #[default]
    Awake,
    PreludeOffer,
    SettlingIn,
    Accompanying,
    AsleepQuiet,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct BedtimeSignals {
    pub current_phase: BedtimePhase,
    pub in_cooldown: bool,
    /// Current local hour (0..=23).
    pub hour: u8,
    /// Seconds the phone has rested flat and still.
    pub lying_still_secs: f64,
    /// Late-night dark / low-light environment.
    pub dark_room: bool,
    /// Phone is plugged in and charging.
    pub charging: bool,
    /// Low screen activity (locked / screen off / bedtime_settled / prolonged desktop idle).
    pub low_screen_activity: bool,
    /// Heart rate calming down (`Some(true)` when enabled and falling; `None` when disabled, never penalized).
    pub hr_calming: Option<bool>,
    /// Structured intent from local embedding model or explicit device event (never guessed from raw text).
    pub user_intent: Immediate,

    /// Current activity label (e.g. `"game"` / `"coding"` / `"work"` / `"video"` / `"idle"` / `"mobile"`).
    pub current_activity: String,
    /// Explicit cancel/awake signal sent from the mobile client.
    pub user_cancelled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BedtimeReadiness {
    pub score: f32,
    pub next_phase: BedtimePhase,
    pub should_offer_prelude: bool,
    pub should_start_accompanying: bool,
    pub should_cancel_with_cooldown: bool,
    pub prompt_hint: String,
    pub reason: &'static str,
}

/// Structured intent and authorized sensing jointly decide bedtime prelude state.

pub fn evaluate_bedtime_readiness(signals: &BedtimeSignals) -> BedtimeReadiness {
    let declined=signals.user_cancelled || signals.user_intent==Immediate::CancelBedtime;

    if declined {
        return BedtimeReadiness {
            score: 0.0,
            next_phase: BedtimePhase::Awake,
            should_offer_prelude: false,
            should_start_accompanying: false,
            should_cancel_with_cooldown: true,
            prompt_hint: String::new(),
            reason: "user_declined",
        };
    }

    let explicit_bedtime_req=signals.user_intent.bedtime();
    let explicit_settled=signals.user_intent==Immediate::Settled;
    let explicit_sleepy=signals.user_intent==Immediate::Sleepy;
    let gentle_ack=signals.user_intent==Immediate::Acknowledge;

    let has_explicit_intent = explicit_bedtime_req || explicit_settled || explicit_sleepy;

    let act = signals.current_activity.trim().to_ascii_lowercase();
    let active_engaged = matches!(act.as_str(), "game" | "coding" | "video")
        || (act == "work" && !signals.low_screen_activity && signals.lying_still_secs < 60.0);
    if active_engaged && !has_explicit_intent {
        let was_active_phase = !matches!(signals.current_phase, BedtimePhase::Awake);
        return BedtimeReadiness {
            score: 0.0,
            next_phase: BedtimePhase::Awake,
            should_offer_prelude: false,
            should_start_accompanying: false,
            should_cancel_with_cooldown: was_active_phase,
            prompt_hint: String::new(),
            reason: "active_engagement",
        };
    }

    if signals.in_cooldown && !has_explicit_intent {
        return BedtimeReadiness {
            score: 0.0,
            next_phase: BedtimePhase::Awake,
            should_offer_prelude: false,
            should_start_accompanying: false,
            should_cancel_with_cooldown: false,
            prompt_hint: String::new(),
            reason: "cooldown",
        };
    }

    let hour = signals.hour % 24;
    let is_late_night = hour >= 22 || hour <= 5;

    let mut score: f32 = 0.0;
    if is_late_night {
        score += 0.30;
    }
    if signals.lying_still_secs >= 300.0 {
        score += 0.35;
    } else if signals.lying_still_secs >= 120.0 {
        score += 0.25;
    } else if signals.lying_still_secs >= 45.0 {
        score += 0.15;
    }
    if signals.dark_room {
        score += 0.15;
    }
    if signals.charging {
        score += 0.12;
    }
    if signals.low_screen_activity {
        score += 0.18;
    }
    if signals.hr_calming == Some(true) {
        score += 0.15;
    }
    if explicit_bedtime_req {
        score += 0.55;
    }
    if explicit_settled {
        score += 0.55;
    }
    if explicit_sleepy {
        score += 0.45;
    }
    if gentle_ack && matches!(signals.current_phase, BedtimePhase::PreludeOffer | BedtimePhase::SettlingIn) {
        score += 0.40;
    }
    score = score.clamp(0.0, 1.0);

    // During daytime, advance only on explicit sleepy/bedtime/settled intent or when already in flow.
    if !is_late_night && signals.current_phase == BedtimePhase::Awake && !has_explicit_intent {
        return BedtimeReadiness {
            score: (score * 0.4).min(0.45),
            next_phase: BedtimePhase::Awake,
            should_offer_prelude: false,
            should_start_accompanying: false,
            should_cancel_with_cooldown: false,
            prompt_hint: String::new(),
            reason: "daytime_no_explicit_cue",
        };
    }

    match signals.current_phase {
        BedtimePhase::Awake => {
            if explicit_bedtime_req && explicit_settled {
                BedtimeReadiness {
                    score: score.max(0.95),
                    next_phase: BedtimePhase::Accompanying,
                    should_offer_prelude: false,
                    should_start_accompanying: true,
                    should_cancel_with_cooldown: false,
                    prompt_hint: String::new(),
                    reason: "explicit_settled_and_requested",
                }
            } else if explicit_bedtime_req {
                BedtimeReadiness {
                    score: score.max(0.85),
                    next_phase: BedtimePhase::SettlingIn,
                    should_offer_prelude: true,
                    should_start_accompanying: false,
                    should_cancel_with_cooldown: false,
                    prompt_hint: bedtime_settling_prompt(),
                    reason: "explicit_bedtime_request",
                }
            } else if explicit_sleepy || explicit_settled || (is_late_night && score >= 0.70) {
                BedtimeReadiness {
                    score,
                    next_phase: BedtimePhase::PreludeOffer,
                    should_offer_prelude: true,
                    should_start_accompanying: false,
                    should_cancel_with_cooldown: false,
                    prompt_hint: bedtime_prelude_prompt(),
                    reason: if explicit_sleepy || explicit_settled {
                        "explicit_sleepy_cue"
                    } else {
                        "multi_signal_late_night"
                    },
                }
            } else {
                BedtimeReadiness {
                    score,
                    next_phase: BedtimePhase::Awake,
                    should_offer_prelude: false,
                    should_start_accompanying: false,
                    should_cancel_with_cooldown: false,
                    prompt_hint: String::new(),
                    reason: "below_threshold",
                }
            }
        }
        BedtimePhase::PreludeOffer => {
            if explicit_settled || explicit_bedtime_req {
                BedtimeReadiness {
                    score: score.max(0.92),
                    next_phase: BedtimePhase::Accompanying,
                    should_offer_prelude: false,
                    should_start_accompanying: true,
                    should_cancel_with_cooldown: false,
                    prompt_hint: String::new(),
                    reason: "prelude_confirmed_settled",
                }
            } else if gentle_ack || explicit_sleepy {
                BedtimeReadiness {
                    score: score.max(0.80),
                    next_phase: BedtimePhase::SettlingIn,
                    should_offer_prelude: true,
                    should_start_accompanying: false,
                    should_cancel_with_cooldown: false,
                    prompt_hint: bedtime_settling_prompt(),
                    reason: "prelude_accepted_settling",
                }
            } else {
                BedtimeReadiness {
                    score,
                    next_phase: BedtimePhase::PreludeOffer,
                    should_offer_prelude: false,
                    should_start_accompanying: false,
                    should_cancel_with_cooldown: false,
                    prompt_hint: String::new(),
                    reason: "awaiting_prelude_reply",
                }
            }
        }
        BedtimePhase::SettlingIn => {
            if explicit_settled || explicit_bedtime_req || gentle_ack {
                BedtimeReadiness {
                    score: score.max(0.95),
                    next_phase: BedtimePhase::Accompanying,
                    should_offer_prelude: false,
                    should_start_accompanying: true,
                    should_cancel_with_cooldown: false,
                    prompt_hint: String::new(),
                    reason: "settled_start_accompanying",
                }
            } else {
                BedtimeReadiness {
                    score,
                    next_phase: BedtimePhase::SettlingIn,
                    should_offer_prelude: false,
                    should_start_accompanying: false,
                    should_cancel_with_cooldown: false,
                    prompt_hint: String::new(),
                    reason: "awaiting_settle",
                }
            }
        }
        BedtimePhase::Accompanying => BedtimeReadiness {
            score: 1.0,
            next_phase: BedtimePhase::Accompanying,
            should_offer_prelude: false,
            should_start_accompanying: false,
            should_cancel_with_cooldown: false,
            prompt_hint: String::new(),
            reason: "accompanying",
        },
        BedtimePhase::AsleepQuiet => BedtimeReadiness {
            score: 1.0,
            next_phase: BedtimePhase::AsleepQuiet,
            should_offer_prelude: false,
            should_start_accompanying: false,
            should_cancel_with_cooldown: false,
            prompt_hint: String::new(),
            reason: "asleep_quiet",
        },
    }
}

#[derive(Debug, Default)]
struct BedtimeMachineInner {
    phase: BedtimePhase,
    cooldown_until: f64,
    phase_entered_at: f64,
}

/// Thread-safe multi-signal bedtime prelude state machine tracking phase transitions and 45-min decline cooldown.
#[derive(Clone, Default)]
pub struct BedtimeStateMachine {
    inner: Arc<Mutex<BedtimeMachineInner>>,
}

impl BedtimeStateMachine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn phase(&self) -> BedtimePhase {
        self.inner.lock().phase
    }

    pub fn cooldown_until(&self) -> f64 {
        self.inner.lock().cooldown_until
    }

    pub fn in_cooldown(&self, now: f64) -> bool {
        now < self.inner.lock().cooldown_until
    }

    pub fn evaluate_and_step(&self, base_signals: &BedtimeSignals, now: f64) -> BedtimeReadiness {
        let mut st = self.inner.lock();
        let mut sig = base_signals.clone();
        sig.current_phase = st.phase;
        sig.in_cooldown = now < st.cooldown_until;
        let res = evaluate_bedtime_readiness(&sig);
        if res.should_cancel_with_cooldown {
            st.phase = BedtimePhase::Awake;
            st.cooldown_until = now + BEDTIME_COOLDOWN_SECS;
            st.phase_entered_at = now;
        } else if res.next_phase != st.phase {
            st.phase = res.next_phase;
            st.phase_entered_at = now;
            if matches!(res.next_phase, BedtimePhase::PreludeOffer | BedtimePhase::SettlingIn | BedtimePhase::Accompanying) {
                st.cooldown_until = 0.0;
            }
        }
        res
    }

    pub fn enter_accompanying(&self, now: f64) {
        let mut st = self.inner.lock();
        st.phase = BedtimePhase::Accompanying;
        st.cooldown_until = 0.0;
        st.phase_entered_at = now;
    }

    pub fn mark_asleep(&self, now: f64) {
        let mut st = self.inner.lock();
        st.phase = BedtimePhase::AsleepQuiet;
        st.phase_entered_at = now;
    }

    pub fn cancel(&self, now: f64) {
        let mut st = self.inner.lock();
        st.phase = BedtimePhase::Awake;
        st.cooldown_until = now + BEDTIME_COOLDOWN_SECS;
        st.phase_entered_at = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fx(key: &str) -> &'static str {
        static DATA: std::sync::OnceLock<std::collections::HashMap<String, String>> =
            std::sync::OnceLock::new();
        DATA.get_or_init(|| {
            serde_json::from_str(include_str!("../../../tests/fixtures/sleep_ambience_cjk.json"))
                .expect("valid sleep_ambience_cjk.json")
        })
        .get(key)
        .map(String::as_str)
        .unwrap_or_else(|| panic!("missing fixture key: {key}"))
    }

    #[test]
    fn structured_sleep_cues_respect_cancellation() {
        let ambience=SleepAmbience::new(true);
        ambience.user_intent(Immediate::Bedtime);
        assert!(ambience.active());
        ambience.user_intent(Immediate::Acknowledge);
        assert!(ambience.active());
        ambience.user_intent(Immediate::CancelBedtime);
        assert!(!ambience.active());
        ambience.user_intent(Immediate::Other);
        assert!(!ambience.active());
    }

    #[test]
    fn test_ambience_seamless_crossfade_loop_and_fade_envelope() {
        // Short 0.5 s sections with 0.15 s crossfade -> reading 1.2 s crosses 2+ section boundaries
        let mut stream = SleepAmbienceStream::new(SleepSoundKind::Rain, SLEEP_SR, 0.5, 0.15, 99);
        let amb = SleepAmbience::new(true);
        amb.set_playing(true);
        assert!(amb.active());

        let block_frames = (SLEEP_SR / 20) as usize; // 50 ms
        let mut rms_hist = Vec::new();
        // Fade-in phase (0.6 s = 12 blocks)
        for _ in 0..12 {
            let blk = amb.next_block(&mut stream, block_frames).expect("active block");
            assert!(blk.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
            let rms = (blk.iter().map(|f| (f[0] * f[0] + f[1] * f[1]) as f64).sum::<f64>()
                / (2.0 * blk.len() as f64))
                .sqrt();
            rms_hist.push(rms);
        }
        // Fade-in should rise smoothly (late blocks noticeably louder than first block)
        assert!(rms_hist[11] > rms_hist[0] * 1.5);

        // Verify speech ducking lowers level
        let pre_duck = amb.state.lock().envelope.duck;
        {
            let guard = amb.begin_speech();
            assert!((guard.voice_share - (1.0 - BACKGROUND_SHARE)).abs() < 1e-6);
            for _ in 0..6 {
                let _ = amb.next_block(&mut stream, block_frames).unwrap();
            }
            let ducked = amb.state.lock().envelope.duck;
            assert!(ducked < pre_duck * 0.5, "expected speech ducking: {ducked} vs {pre_duck}");
        }

        // Fade-out phase -> stops cleanly (returns None) once envelope reaches 0
        amb.set_playing(false);
        let mut faded_out = false;
        let mut last_blk = Vec::new();
        for _ in 0..30 {
            if let Some(blk) = amb.next_block(&mut stream, block_frames) {
                last_blk = blk;
            } else {
                faded_out = true;
                break;
            }
        }
        assert!(faded_out, "ambience must fade out to None after stop");
        assert!(!last_blk.is_empty());
        // Last sample of final fade-out block must be ~0 (no abrupt pop)
        let tail_end = last_blk.last().unwrap();
        assert!(tail_end[0].abs() < 1e-3 && tail_end[1].abs() < 1e-3);
    }

    #[test]
    fn test_crossfade_loop_boundary_continuity() {
        // Construct a synthetic non-zero ramp whose head (0.0) and tail (1.0) differ wildly
        let mut buf: Vec<[f32; 2]> = (0..1000)
            .map(|i| {
                let v = i as f32 / 1000.0;
                [v, v]
            })
            .collect();
        crossfade_loop_in_place(&mut buf, 200);
        assert_eq!(buf.len(), 800);
        // After crossfade, end-to-start jump must be smooth (no 1.0 -> 0.0 cliff)
        let jump = (buf[0][0] - buf[buf.len() - 1][0]).abs();
        assert!(jump < 0.02, "expected seamless loop boundary, got jump={jump}");
    }

    #[test]
    fn a_pause_crossing_a_phase_boundary_preserves_its_original_deadline() {
        for (boundary, delay, next) in [(1500., 5., 20.), (3600., 15., 67.5)] {
            let companion = SleepCompanionLoop::new();
            let start = 1_770_000_000.;
            let last = start + boundary - 2.;
            companion.start(start);
            companion.record_segment("1", last);
            assert_eq!(companion.next_pause_secs(last), delay);
            assert!(!companion.should_speak_next(last + delay - 0.1));
            assert!(companion.should_speak_next(last + delay));
            companion.record_segment("2", last + delay);
            assert_eq!(companion.next_pause_secs(last + delay), next);
            assert!(!companion.should_speak_next(last + delay + 1.));
            assert!(companion.should_speak_next(last + delay + next));
            companion.stop();
            assert!(!companion.should_speak_next(last + delay + next + 1.));
        }
    }

    #[test]
    fn test_sleep_companion_loop_phases_memo_asleep_fade_and_interrupt() {
        let loop_ctl = SleepCompanionLoop::new();
        let amb = SleepAmbience::new(true);
        let t0 = 1_770_000_000.0;

        assert!(!loop_ctl.is_active());
        assert!(loop_ctl.snapshot_line_at(t0).is_empty());

        loop_ctl.start(t0);
        amb.set_playing(true);
        assert!(loop_ctl.is_active());
        assert_eq!(loop_ctl.phase_at(t0 + 60.0), SleepCompanionPhase::Phase1);
        assert_eq!(loop_ctl.phase_at(t0 + 25.0 * 60.0), SleepCompanionPhase::Phase2);
        assert_eq!(loop_ctl.phase_at(t0 + 60.0 * 60.0), SleepCompanionPhase::Phase3);

        // Record 6 consecutive segments (beyond go_on 2-sentence cap); keep latest 4 and memo <= 150 chars.
        for i in 1..=6 {
            let seg = fx("story_seg_tpl").replace("{i}", &i.to_string());
            loop_ctl.record_segment(&seg, t0 + (i as f64) * 15.0);
        }
        assert_eq!(loop_ctl.segments_spoken(), 6);
        assert_eq!(loop_ctl.recent_segments().len(), SLEEP_RECENT_SEGMENTS_MAX);
        assert!(
            loop_ctl.sleep_story_memo().chars().count() <= SLEEP_STORY_MEMO_MAX_CHARS,
            "memo chars={}",
            loop_ctl.sleep_story_memo().chars().count()
        );

        // Check inter-segment pause ranges across all 3 phases and phase-2 no-question hint.
        let p1_pause = loop_ctl.next_pause_secs(t0 + 300.0);
        assert!((4.0..=8.0).contains(&p1_pause), "p1_pause={p1_pause}");
        let p2_pause = loop_ctl.next_pause_secs(t0 + 30.0 * 60.0);
        assert!((10.0..=30.0).contains(&p2_pause), "p2_pause={p2_pause}");
        let p3_pause = loop_ctl.next_pause_secs(t0 + 75.0 * 60.0);
        assert!((45.0..=90.0).contains(&p3_pause), "p3_pause={p3_pause}");

        let her = wife_i18n::global().her();
        let expected_head = her.fmt_sleep_status(
            &SleepCompanionPhase::Phase2.pacing_hint(),
            32,
            &SleepCompanionPhase::Phase2.number().to_string(),
        );
        let story_memo = loop_ctl.sleep_story_memo();
        let expected_p2 = her.fmt_sleep_status_memo(expected_head.as_str(), &story_memo);
        let p2_line = loop_ctl.snapshot_line_at(t0 + 32.0 * 60.0);
        assert!(!story_memo.is_empty());
        assert_eq!(p2_line, expected_p2.as_str());

        // Sleep detected from AirPods stillness + locked phone + resting HR -> silence voice and fade rain over 600 s.
        let awake_sig = SleepSignals {
            headset_still_secs: Some(700.0),
            phone_locked: Some(true),
            resting_hr_bpm: Some(78.0),
            hr_baseline_bpm: Some(64.0),
        };
        assert!(!loop_ctl.evaluate_sleep_signals(&awake_sig, t0 + 40.0 * 60.0, Some(&amb)));
        assert!(!loop_ctl.is_voice_silenced());

        let asleep_sig = SleepSignals {
            headset_still_secs: Some(720.0),
            phone_locked: Some(true),
            resting_hr_bpm: Some(58.0),
            hr_baseline_bpm: Some(64.0),
        };
        assert!(loop_ctl.evaluate_sleep_signals(&asleep_sig, t0 + 42.0 * 60.0, Some(&amb)));
        assert!(loop_ctl.is_voice_silenced());
        assert!(!loop_ctl.should_speak_next(t0 + 45.0 * 60.0));
        assert!((amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3);
        assert!(!amb.active());

        // Soft user interruption -> immediately un-silence voice and resume ambience.
        loop_ctl.on_user_interrupt(fx("interrupt_continue"), Immediate::ContinueBedtime, t0 + 43.0 * 60.0, Some(&amb));
        assert!(!loop_ctl.is_voice_silenced());
        assert!(amb.active());
        assert!(loop_ctl.sleep_story_memo().contains(fx("memo_harbor")));

        // Explicit stop -> exit bedtime companion mode and turn off ambience.
        loop_ctl.on_user_interrupt(fx("interrupt_cancel_1"), Immediate::CancelBedtime, t0 + 44.0 * 60.0, Some(&amb));
        assert!(!loop_ctl.is_active());
        assert!(!amb.active());
    }

    #[test]
    fn test_offer_resets_fade_out_secs_after_asleep_fade() {
        let amb = SleepAmbience::new(true);
        amb.fade_out_over(ASLEEP_RAIN_FADE_OUT_SECS);
        assert!((amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3);
        {
            let mut s = amb.state.lock();
            s.requested = false;
        }
        amb.user_intent(Immediate::Bedtime);
        assert!(amb.active());
        assert!((amb.fade_out_secs() - 0.85).abs() < 1e-4);
    }

    #[test]
    fn test_asleep_slow_fade_resets_to_fast_fade_on_user_stop_and_set_playing_false() {
        let mut stream = SleepAmbienceStream::new(SleepSoundKind::Rain, SLEEP_SR, 0.5, 0.15, 77);
        let amb = SleepAmbience::new(true);
        let block_frames = (SLEEP_SR / 20) as usize; // 50 ms

        // 1. Start normally and fade in to steady state, then trigger 600 s asleep slow fade-out.
        amb.set_playing(true);
        for _ in 0..12 {
            let _ = amb.next_block(&mut stream, block_frames).expect("active block");
        }
        assert!(amb.state.lock().envelope.level > 0.9);
        amb.fade_out_over(ASLEEP_RAIN_FADE_OUT_SECS);
        assert!((amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3);
        assert!(!amb.active());

        // 2. User cancels -> immediately restore 0.85 s fast fade-out instead of lingering for 10 min.
        amb.user_intent(Immediate::CancelBedtime);
        assert!((amb.fade_out_secs() - 0.85).abs() < 1e-4);
        assert!(!amb.active());
        let mut faded_out = false;
        for _ in 0..30 {
            if amb.next_block(&mut stream, block_frames).is_none() {
                faded_out = true;
                break;
            }
        }
        assert!(faded_out, "user_text stop must quickly fade out ambience within ~1s");

        // 3. After re-entering 600 s slow fade, set_playing(false) restores 0.85 s fast fade.
        amb.set_playing(true);
        for _ in 0..12 {
            let _ = amb.next_block(&mut stream, block_frames).expect("active block");
        }
        amb.fade_out_over(ASLEEP_RAIN_FADE_OUT_SECS);
        assert!((amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3);
        amb.set_playing(false);
        assert!((amb.fade_out_secs() - 0.85).abs() < 1e-4);
        let mut faded_out_2 = false;
        for _ in 0..30 {
            if amb.next_block(&mut stream, block_frames).is_none() {
                faded_out_2 = true;
                break;
            }
        }
        assert!(faded_out_2, "set_playing(false) must quickly fade out ambience within ~1s");

        // 4. Switching to an unrelated topic during 600 s slow fade also restores 0.85 s.
        amb.fade_out_over(ASLEEP_RAIN_FADE_OUT_SECS);
        assert!((amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3);
        amb.user_intent(Immediate::Other);
        assert!((amb.fade_out_secs() - 0.85).abs() < 1e-4);

        // 5. SleepCompanionLoop::on_user_interrupt cancel path also resets fade-out to 0.85 s.
        let loop_ctl = SleepCompanionLoop::new();
        let t0 = 1_770_000_000.0;
        loop_ctl.start(t0);
        amb.set_playing(true);
        let asleep_sig = SleepSignals {
            headset_still_secs: Some(720.0),
            phone_locked: Some(true),
            resting_hr_bpm: Some(58.0),
            hr_baseline_bpm: Some(64.0),
        };
        assert!(loop_ctl.evaluate_sleep_signals(&asleep_sig, t0 + 1800.0, Some(&amb)));
        assert!((amb.fade_out_secs() - ASLEEP_RAIN_FADE_OUT_SECS).abs() < 1e-3);
        loop_ctl.on_user_interrupt(fx("interrupt_cancel_2"), Immediate::CancelBedtime, t0 + 1810.0, Some(&amb));
        assert!((amb.fade_out_secs() - 0.85).abs() < 1e-4);
    }

    #[test]
    fn test_p2_10_120min_expiry_distinguished_from_sensor_silence_and_restartable() {
        let loop_ctl = SleepCompanionLoop::new();
        let amb = SleepAmbience::new(true);
        let t0 = 1_770_000_000.0;
        loop_ctl.start(t0);
        amb.set_playing(true);

        // At 7200s (120 min), expiry ends the active round cleanly and fades out ambience
        let awake = SleepSignals::default();
        assert!(loop_ctl.evaluate_sleep_signals(&awake, t0 + 7200.0, Some(&amb)));
        assert!(!loop_ctl.is_active(), "120-min expiry must end active state");
        assert!(loop_ctl.is_expired());
        assert!(loop_ctl.is_voice_silenced());
        assert!(!amb.active());

        // At 7300s, explicit bedtime request restarts a fresh round with reset started_at
        loop_ctl.on_user_interrupt(fx("interrupt_restart"), Immediate::Bedtime, t0 + 7300.0, Some(&amb));
        assert!(loop_ctl.is_active());
        assert!(!loop_ctl.is_expired());
        assert!(!loop_ctl.is_voice_silenced());
        assert!(amb.active());
        assert_eq!(loop_ctl.phase_at(t0 + 7360.0), SleepCompanionPhase::Phase1);

        // At 7450s (150s into new round), should_speak_next is true and evaluate_sleep_signals does NOT immediately silence
        assert!(loop_ctl.should_speak_next(t0 + 7450.0));
        assert!(!loop_ctl.evaluate_sleep_signals(&awake, t0 + 7450.0, Some(&amb)));
        assert!(loop_ctl.is_active());
        assert!(!loop_ctl.is_voice_silenced());
    }

    #[test]
    fn test_evaluate_bedtime_readiness_multi_signal_flow_and_decline_cooldown() {
        let machine = BedtimeStateMachine::new();
        let t0 = 1_770_000_000.0;

        // 1. Daytime stillness without explicit sleepy intent does not trigger prelude.
        let daytime_still = BedtimeSignals {
            hour: 15,
            lying_still_secs: 400.0,
            dark_room: true,
            charging: true,
            low_screen_activity: true,
            ..Default::default()
        };
        let r_day = machine.evaluate_and_step(&daytime_still, t0);
        assert_eq!(r_day.next_phase, BedtimePhase::Awake);
        assert!(!r_day.should_offer_prelude);

        // 2. Late night + lying still + dark + charging + low screen activity (HR=None unpenalized) -> PreludeOffer.
        let late_night = BedtimeSignals {
            hour: 23,
            lying_still_secs: 200.0,
            dark_room: true,
            charging: true,
            low_screen_activity: true,
            hr_calming: None,
            current_activity: "mobile".into(),
            ..Default::default()
        };
        let r_pre = machine.evaluate_and_step(&late_night, t0 + 60.0);
        assert_eq!(r_pre.next_phase, BedtimePhase::PreludeOffer);
        assert!(r_pre.should_offer_prelude);
        assert!(!r_pre.prompt_hint.is_empty());

        // 3. Soft acknowledgement -> transition to SettlingIn.
        let ack_sig = BedtimeSignals {
            hour: 23,
            user_intent:Immediate::Acknowledge,
            current_activity: "mobile".into(),
            ..Default::default()
        };
        let r_settle = machine.evaluate_and_step(&ack_sig, t0 + 90.0);
        assert_eq!(r_settle.next_phase, BedtimePhase::SettlingIn);
        assert!(r_settle.should_offer_prelude);

        // 4. Settled signal -> transition to Accompanying and trigger 8 s fade-in.
        let settled_sig = BedtimeSignals {
            hour: 23,
            user_intent:Immediate::Settled,
            current_activity: "mobile".into(),
            ..Default::default()
        };
        let r_acc = machine.evaluate_and_step(&settled_sig, t0 + 110.0);
        assert_eq!(r_acc.next_phase, BedtimePhase::Accompanying);
        assert!(r_acc.should_start_accompanying);

        let amb = SleepAmbience::new(true);
        amb.fade_in_over(BEDTIME_FADE_IN_SECS);
        assert!(amb.active());
        assert!((amb.fade_in_secs() - BEDTIME_FADE_IN_SECS).abs() < 1e-4);

        // 5. Sleep detected -> AsleepQuiet.
        machine.mark_asleep(t0 + 1800.0);
        assert_eq!(machine.phase(), BedtimePhase::AsleepQuiet);

        // 6. User cancels -> immediately return to Awake with 45-min cooldown.
        let decline_sig = BedtimeSignals {
            hour: 0,
            user_intent:Immediate::CancelBedtime,
            current_activity: "mobile".into(),
            ..Default::default()
        };
        let r_dec = machine.evaluate_and_step(&decline_sig, t0 + 1900.0);
        assert_eq!(r_dec.next_phase, BedtimePhase::Awake);
        assert!(r_dec.should_cancel_with_cooldown);
        assert!(machine.in_cooldown(t0 + 1900.0 + 1000.0));
        assert!(!machine.in_cooldown(t0 + 1900.0 + BEDTIME_COOLDOWN_SECS + 1.0));

        // During cooldown, passive stillness signals do not re-trigger prelude.
        let r_cool = machine.evaluate_and_step(&late_night, t0 + 2500.0);
        assert_eq!(r_cool.next_phase, BedtimePhase::Awake);
        assert_eq!(r_cool.reason, "cooldown");

        // 7. Active gaming never triggers bedtime; switching to gaming during prelude returns to Awake with cooldown.
        let m2 = BedtimeStateMachine::new();
        let _ = m2.evaluate_and_step(&late_night, t0 + 5000.0);
        assert_eq!(m2.phase(), BedtimePhase::PreludeOffer);
        let gaming_sig = BedtimeSignals {
            hour: 23,
            current_activity: "game".into(),
            ..Default::default()
        };
        let r_game = m2.evaluate_and_step(&gaming_sig, t0 + 5010.0);
        assert_eq!(r_game.next_phase, BedtimePhase::Awake);
        assert!(r_game.should_cancel_with_cooldown);
    }
}
