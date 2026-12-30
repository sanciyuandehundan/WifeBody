//! Duplex voice configuration, backchannel soft-ducking DSP, and pre-speech audio masking.

use crate::models::tts_zonos3::AudioChunk;
use crate::outputs::voice::cue_manifest::CueAudioCache;
pub use crate::drivers::wasapi_in::DuckLease;

pub(super) const FIRST_SOFT_MIN_CHARS: usize = 8;
pub(super) const FIRST_STRONG_MIN_CHARS: usize = 3;
pub(super) const FOLLOW_STRONG_MIN_CHARS: usize = 28;
pub(super) const FOLLOW_SOFT_MIN_CHARS: usize = 42;

/// Declarative duplex voice & short-first-packet TTS parameters loaded from
/// `resources/runtime_spec.toml` `[duplex_voice]`.
#[derive(Debug, Clone, Copy)]
pub struct VoiceDuplexSpec {
    pub backchannel_duck_db: f32,
    pub backchannel_duck_attack_ms: f32,
    pub backchannel_duck_release_ms: f32,
    pub first_clause_strong_min_chars: usize,
    pub first_clause_soft_min_chars: usize,
    pub first_clause_window_min_chars: usize,
    pub first_clause_window_max_chars: usize,
    pub first_clause_unpunct_flush_chars: usize,
    pub follow_clause_strong_min_chars: usize,
    pub follow_clause_soft_min_chars: usize,
    pub cross_clause_crossfade_ms: f64,
}

impl Default for VoiceDuplexSpec {
    fn default() -> Self {
        Self {
            backchannel_duck_db: -10.0,
            backchannel_duck_attack_ms: 12.0,
            backchannel_duck_release_ms: 180.0,
            first_clause_strong_min_chars: FIRST_STRONG_MIN_CHARS,
            first_clause_soft_min_chars: FIRST_SOFT_MIN_CHARS,
            first_clause_window_min_chars: 10,
            first_clause_window_max_chars: 16,
            first_clause_unpunct_flush_chars: 24,
            follow_clause_strong_min_chars: FOLLOW_STRONG_MIN_CHARS,
            follow_clause_soft_min_chars: FOLLOW_SOFT_MIN_CHARS,
            cross_clause_crossfade_ms: 14.0,
        }
    }
}

impl VoiceDuplexSpec {
    pub fn global() -> &'static Self {
        static SPEC: std::sync::OnceLock<VoiceDuplexSpec> = std::sync::OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(crate::models::traits::SERVICES_SPEC_TOML))
    }

    pub fn parse_toml(raw: &str) -> Self {
        let mut out = Self::default();
        let mut in_section = false;
        for line in raw.lines() {
            let clean = line.split('#').next().unwrap_or("").trim();
            if clean.is_empty() {
                continue;
            }
            if clean.starts_with('[') && clean.ends_with(']') {
                in_section = clean[1..clean.len() - 1].trim() == "duplex_voice";
                continue;
            }
            if !in_section {
                continue;
            }
            let Some((k, v)) = clean.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "backchannel_duck_db" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_duck_db = x.clamp(-24.0, -1.0);
                    }
                }
                "backchannel_duck_attack_ms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_duck_attack_ms = x.clamp(2.0, 200.0);
                    }
                }
                "backchannel_duck_release_ms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_duck_release_ms = x.clamp(20.0, 1500.0);
                    }
                }
                "first_clause_strong_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_strong_min_chars = x.max(1);
                    }
                }
                "first_clause_soft_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_soft_min_chars = x.max(2);
                    }
                }
                "first_clause_window_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_window_min_chars = x.clamp(6, 20);
                    }
                }
                "first_clause_window_max_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_window_max_chars = x.clamp(10, 24);
                    }
                }
                "first_clause_unpunct_flush_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_unpunct_flush_chars = x.clamp(16, 48);
                    }
                }
                "follow_clause_strong_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.follow_clause_strong_min_chars = x.max(8);
                    }
                }
                "follow_clause_soft_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.follow_clause_soft_min_chars = x.max(12);
                    }
                }
                "cross_clause_crossfade_ms" => {
                    if let Ok(x) = val.parse::<f64>() {
                        out.cross_clause_crossfade_ms = x.clamp(4.0, 40.0);
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// Sample-accurate smooth -10 dB soft-ducking gain envelope applied during user backchannels
/// ("mm/uh-huh") and smoothly released back to 0 dB without cutting off ongoing TTS playback.
#[derive(Debug, Clone)]
pub struct BackchannelDuckEnvelope {
    gain: f32,
    duck_gain: f32,
    attack_alpha: f32,
    release_alpha: f32,
}

impl BackchannelDuckEnvelope {
    pub fn new(sample_rate: u32, spec: &VoiceDuplexSpec) -> Self {
        let sr = sample_rate.max(8_000) as f32;
        let duck_gain = 10.0_f32.powf(spec.backchannel_duck_db / 20.0).clamp(0.05, 0.95);
        let attack_samples = (sr * spec.backchannel_duck_attack_ms * 0.001).max(1.0);
        let release_samples = (sr * spec.backchannel_duck_release_ms * 0.001).max(1.0);
        Self {
            gain: 1.0,
            duck_gain,
            attack_alpha: 1.0 - (-1.0 / attack_samples).exp(),
            release_alpha: 1.0 - (-1.0 / release_samples).exp(),
        }
    }

    pub fn current_gain(&self) -> f32 {
        self.gain
    }

    pub fn target_duck_gain(&self) -> f32 {
        self.duck_gain
    }

    #[inline]
    fn step(&mut self, duck_active: bool) -> f32 {
        let target = if duck_active { self.duck_gain } else { 1.0 };
        let alpha = if target < self.gain {
            self.attack_alpha
        } else {
            self.release_alpha
        };
        self.gain += (target - self.gain) * alpha;
        self.gain
    }

    pub fn apply_stereo(&mut self, frames: &mut [[f32; 2]], duck_active: bool) {
        if !duck_active && (1.0 - self.gain).abs() < 1e-5 {
            self.gain = 1.0;
            return;
        }
        for f in frames {
            let g = self.step(duck_active);
            f[0] *= g;
            f[1] *= g;
        }
    }

    pub fn apply_mono(&mut self, samples: &mut [f64], duck_active: bool) {
        if !duck_active && (1.0 - self.gain).abs() < 1e-5 {
            self.gain = 1.0;
            return;
        }
        for s in samples {
            let g = self.step(duck_active) as f64;
            *s *= g;
        }
    }
}


pub(super) fn pcm16le_to_stereo_f32(pcm: &[u8], frames: &mut Vec<[f32; 2]>) {
    frames.clear();
    frames.extend(pcm.chunks_exact(4).map(|b| {
        let l = i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0;
        let r = i16::from_le_bytes([b[2], b[3]]) as f32 / 32768.0;
        [l, r]
    }));
}

/// Map an active utterance emotion to its primary pre-speech cue scene key in the 8-scene cue pool.
pub(super) fn pre_speech_scene_for_emotion(emotion: &str) -> &'static str {
    match emotion.trim().to_ascii_lowercase().as_str() {
        "aroused" | "desirous" | "nsfw" => "ear_intimate_breath",
        "languid" | "sleepy" | "sleep" | "asmr" => "sleepy_murmur",
        "shy" => "shy_react",
        "aggrieved" | "sad" | "worried" => "aggrieved_whimper",
        "affectionate" => "coquettish_cling",
        "happy" | "excited" => "listen_ack",
        _ => "think_hold",
    }
}

/// Prepare a 300-380 ms pre-speech micro-vocal/foley latency mask from real pre-cached character clips.
/// Returns `None` when no real clip is cached (never synthesizes white noise).
pub(super) fn prepare_pre_speech_mask(
    cue_cache: &CueAudioCache,
    emotion: &str,
    max_ms: u32,
) -> Option<AudioChunk> {
    let primary_scene = pre_speech_scene_for_emotion(emotion);
    let mut chunk = cue_cache
        .get(primary_scene, emotion)
        .or_else(|| cue_cache.get("think_hold", emotion))
        .or_else(|| cue_cache.get("listen_ack", emotion))?;
    if chunk.channels != 2 || chunk.pcm.len() < 4 {
        return None;
    }
    let sr = chunk.sample_rate.max(8000);
    let max_frames = ((sr as u64 * max_ms.clamp(300, 400) as u64) / 1000) as usize;
    let max_bytes = max_frames * 4;
    if chunk.pcm.len() > max_bytes {
        chunk.pcm.truncate(max_bytes);
    }
    let total_frames = chunk.pcm.len() / 4;
    if total_frames < 32 {
        return None;
    }
    // Gentle 10 ms fade-in & 24 ms fade-out at -3 dB so the mask sits naturally behind speech onset.
    let fade_in = ((sr as usize * 10) / 1000).clamp(2, total_frames / 3);
    let fade_out = ((sr as usize * 24) / 1000).clamp(2, total_frames / 2);
    let base_gain = 0.72f64;
    for i in 0..total_frames {
        let mut g = base_gain;
        if i < fade_in {
            let u = i as f64 / (fade_in - 1) as f64;
            g *= (0.5 * std::f64::consts::PI * u).sin().powi(2);
        }
        if i + fade_out >= total_frames {
            let rem = total_frames - 1 - i;
            let u = rem as f64 / (fade_out - 1) as f64;
            g *= (0.5 * std::f64::consts::PI * u).sin().powi(2);
        }
        let off = i * 4;
        for c in 0..2 {
            let s = i16::from_le_bytes([chunk.pcm[off + c * 2], chunk.pcm[off + c * 2 + 1]]) as f64;
            let v = (s * g).round().clamp(-32768.0, 32767.0) as i16;
            let b = v.to_le_bytes();
            chunk.pcm[off + c * 2] = b[0];
            chunk.pcm[off + c * 2 + 1] = b[1];
        }
    }
    Some(chunk)
}
