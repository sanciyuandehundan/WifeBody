//! Full-duplex voice specification, backchannel soft-ducking gate, and barge-in probes.
//!
//! Pure acoustic state machines separating short low-energy user backchannels
//! (`< 350 ms`, soft RMS -> smooth `-10 dB` TTS soft ducking) from genuine barge-in
//! interruptions, with zero threading or I/O dependencies.

/// Declarative full-duplex voice & backchannel parameters parsed from
/// `resources/runtime_spec.toml` `[duplex_voice]`.
#[derive(Debug, Clone, Copy)]
pub struct DuplexVoiceSpec {
    pub speculative_silence_ms: u32,
    pub eou_silence_ms: u32,
    pub speculative_ttl_ms: u64,
    pub adaptive_eou_min_ms: u32,
    pub adaptive_eou_max_ms: u32,
    pub early_acoustic_confidence: f32,
    pub early_semantic_confidence: f32,
    pub early_acoustic_only_confidence: f32,
    pub backchannel_max_ms: u32,
    pub backchannel_max_rms: f32,
    pub barge_in_hard_rms: f32,
    pub interrupted_thought_ttl_turns: u8,
}

impl Default for DuplexVoiceSpec {
    fn default() -> Self {
        Self {
            speculative_silence_ms: 96,
            eou_silence_ms: 192,
            speculative_ttl_ms: 2_500,
            adaptive_eou_min_ms: 160,
            adaptive_eou_max_ms: 420,
            early_acoustic_confidence: 0.78,
            early_semantic_confidence: 0.85,
            early_acoustic_only_confidence: 0.90,
            backchannel_max_ms: 350,
            backchannel_max_rms: 0.045,
            barge_in_hard_rms: 0.065,
            interrupted_thought_ttl_turns: 2,
        }
    }
}

impl DuplexVoiceSpec {
    pub fn global() -> &'static Self {
        static SPEC: std::sync::OnceLock<DuplexVoiceSpec> = std::sync::OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(crate::engines::traits::SERVICES_SPEC_TOML))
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
            let val = v.trim();
            match k.trim() {
                "speculative_silence_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.speculative_silence_ms = x.clamp(64, 160);
                    }
                }
                "eou_silence_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.eou_silence_ms = x.clamp(128, 320);
                    }
                }
                "speculative_ttl_ms" => {
                    if let Ok(x) = val.parse::<u64>() {
                        out.speculative_ttl_ms = x.clamp(500, 10_000);
                    }
                }
                "adaptive_eou_min_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.adaptive_eou_min_ms = x.clamp(96, 240);
                    }
                }
                "adaptive_eou_max_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.adaptive_eou_max_ms = x.clamp(240, 800);
                    }
                }
                "early_acoustic_confidence" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.early_acoustic_confidence = x.clamp(0.5, 0.99);
                    }
                }
                "early_semantic_confidence" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.early_semantic_confidence = x.clamp(0.5, 0.99);
                    }
                }
                "early_acoustic_only_confidence" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.early_acoustic_only_confidence = x.clamp(0.6, 0.99);
                    }
                }
                "backchannel_max_ms" => {
                    if let Ok(x) = val.parse::<u32>() {
                        out.backchannel_max_ms = x.clamp(160, 600);
                    }
                }
                "backchannel_max_rms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_max_rms = x.clamp(0.01, 0.20);
                    }
                }
                "barge_in_hard_rms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.barge_in_hard_rms = x.clamp(0.02, 0.40);
                    }
                }
                "interrupted_thought_ttl_turns" => {
                    if let Ok(x) = val.parse::<u8>() {
                        out.interrupted_thought_ttl_turns = x.clamp(1, 4);
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// Acoustic-duration dual-gate configuration distinguishing short low-energy user backchannels
/// (< 350 ms, soft RMS -> smooth -10 dB TTS soft ducking) from genuine barge-in interruptions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackchannelDuckConfig {
    pub max_duration_ms: u32,
    pub max_rms: f32,
    pub hard_barge_in_rms: f32,
}

impl Default for BackchannelDuckConfig {
    fn default() -> Self {
        let s = DuplexVoiceSpec::global();
        Self {
            max_duration_ms: s.backchannel_max_ms,
            max_rms: s.backchannel_max_rms,
            hard_barge_in_rms: s.barge_in_hard_rms,
        }
    }
}

/// Per-frame acoustic snapshot supplied to `BackchannelDuckGate::on_frame` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct BackchannelFrameInput {
    pub tts_active: bool,
    pub is_speaking: bool,
    pub speech_ended: bool,
    pub frame_ms: f32,
    pub vad_prob: f32,
    pub rms: f32,
}

/// Decision emitted by `BackchannelDuckGate::on_frame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackchannelDecision {
    /// No change needed.
    Idle,
    /// User emitted a short, low-energy cue while TTS is speaking: smoothly soft-duck TTS (-10 dB).
    SoftDuck,
    /// Short low-energy backchannel finished within window: smoothly release ducking without interrupting TTS.
    FinishBackchannelReleaseDuck,
    /// User exceeded backchannel duration or energy threshold: escalate to formal barge-in.
    EscalateBargeIn,
    /// Clear soft-ducking because TTS stopped or speech ended outside backchannel criteria.
    ReleaseDuck,
}

/// Pure acoustic-duration state machine separating backchannels from true barge-in interruptions.
#[derive(Debug, Default, Clone)]
pub struct BackchannelDuckGate {
    voiced_ms: f32,
    peak_rms: f32,
    ducking: bool,
    escalated: bool,
}

impl BackchannelDuckGate {
    pub fn reset(&mut self) {
        self.voiced_ms = 0.0;
        self.peak_rms = 0.0;
        self.ducking = false;
        self.escalated = false;
    }

    pub fn is_ducking(&self) -> bool {
        self.ducking
    }

    /// Resolve any active soft-ducking state when an utterance concludes via
    /// `PauseCheckNeeded -> SpeechEnded`, `SpeechEnded`, or stream `Eof`.
    pub fn finish_on_utterance_end(&mut self, cfg: &BackchannelDuckConfig) -> BackchannelDecision {
        let was_ducking = self.ducking;
        let was_escalated = self.escalated;
        let short_soft = was_ducking
            && !was_escalated
            && self.voiced_ms > 0.0
            && self.voiced_ms < cfg.max_duration_ms as f32
            && self.peak_rms <= cfg.max_rms;
        self.reset();
        if short_soft {
            BackchannelDecision::FinishBackchannelReleaseDuck
        } else if was_ducking {
            BackchannelDecision::ReleaseDuck
        } else {
            BackchannelDecision::Idle
        }
    }

    pub fn on_frame(
        &mut self,
        input: BackchannelFrameInput,
        cfg: &BackchannelDuckConfig,
    ) -> BackchannelDecision {
        if !input.tts_active {
            if self.ducking {
                self.reset();
                return BackchannelDecision::ReleaseDuck;
            }
            self.reset();
            return BackchannelDecision::Idle;
        }
        if input.speech_ended || !input.is_speaking {
            let was_ducking = self.ducking;
            let was_escalated = self.escalated;
            let short_soft = was_ducking
                && !was_escalated
                && self.voiced_ms > 0.0
                && self.voiced_ms < cfg.max_duration_ms as f32
                && self.peak_rms <= cfg.max_rms;
            self.reset();
            if short_soft {
                return BackchannelDecision::FinishBackchannelReleaseDuck;
            }
            return if was_ducking {
                BackchannelDecision::ReleaseDuck
            } else {
                BackchannelDecision::Idle
            };
        }
        if self.escalated {
            return BackchannelDecision::EscalateBargeIn;
        }
        if input.vad_prob >= 0.45 && input.rms >= 0.012 {
            self.voiced_ms += input.frame_ms;
            if input.rms > self.peak_rms {
                self.peak_rms = input.rms;
            }
            if input.rms >= cfg.hard_barge_in_rms
                || self.voiced_ms >= cfg.max_duration_ms as f32
            {
                self.ducking = false;
                self.escalated = true;
                return BackchannelDecision::EscalateBargeIn;
            }
            self.ducking = true;
            return BackchannelDecision::SoftDuck;
        }
        if self.ducking {
            BackchannelDecision::SoftDuck
        } else {
            BackchannelDecision::Idle
        }
    }
}

/// Sliding-window schedule for voiceprint-gated barge-in while TTS is playing:
/// gathers ~0.45s voiced audio and verifies trailing 0.75s, retrying at 0.9s/1.0s and 1.5s/1.5s.
#[derive(Debug, Default, Clone)]
pub struct BargeInProbe {
    step: usize,
}

impl BargeInProbe {
    /// `(accumulated_samples, trailing_window_samples)` at 16 kHz.
    const STEPS: [(usize, usize); 3] = [(7_200, 12_000), (14_400, 16_000), (24_000, 24_000)];

    pub fn reset(&mut self) {
        self.step = 0;
    }

    pub fn next_window(&mut self, accumulated_len: usize) -> Option<usize> {
        let (need, window) = *Self::STEPS.get(self.step)?;
        if accumulated_len < need {
            return None;
        }
        self.step += 1;
        Some(accumulated_len.min(window))
    }

    pub fn exhausted(&self) -> bool {
        self.step >= Self::STEPS.len()
    }
}

/// Anti-echo / anti-noise sustained near-field speech barge-in probe used when voiceprint
/// verification is disabled: avoids self-interrupting on speaker playback leakage or transients;
/// triggers only after >= 12 strong frames (~384 ms) with VAD >= 0.55, SNR >= 9 dB, RMS >= 0.022.
#[derive(Debug, Default, Clone)]
pub struct SustainedBargeInProbe {
    strong_frames: usize,
    total_frames: usize,
}

impl SustainedBargeInProbe {
    pub const REQUIRED_STRONG_FRAMES: usize = 12;
    pub const MAX_PROBE_FRAMES: usize = 36;

    pub fn reset(&mut self) {
        self.strong_frames = 0;
        self.total_frames = 0;
    }

    pub fn push_frame(&mut self, vad_prob: f32, snr_db: f32, rms: f32) -> bool {
        self.total_frames += 1;
        if vad_prob >= 0.55 && snr_db >= 9.0 && rms >= 0.022 {
            self.strong_frames += 1;
        } else {
            self.strong_frames = self.strong_frames.saturating_sub(1);
        }
        self.strong_frames >= Self::REQUIRED_STRONG_FRAMES
    }

    pub fn exhausted(&self) -> bool {
        self.total_frames >= Self::MAX_PROBE_FRAMES
    }
}
