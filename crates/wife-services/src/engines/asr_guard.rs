//! Mic gating uses only voice-activity evidence and whether the transcript is empty. Language is set on the recognizer; raw text goes straight to the brain.

use serde::{Deserialize, Serialize};
use wife_core::config::WifeConfig;

/// Single-source configuration for voice-activity evidence gating.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsrGuardConfig {
    pub strong_min_voiced_secs: f32,
    pub strong_min_voiced_ratio: f32,
    pub noise_check_min_total_secs: f32,
    pub min_voiced_ratio: f32,
}

impl Default for AsrGuardConfig {
    fn default() -> Self {
        Self {
            strong_min_voiced_secs: 1.0,
            strong_min_voiced_ratio: 0.55,
            noise_check_min_total_secs: 1.0,
            min_voiced_ratio: 0.12,
        }
    }
}

impl AsrGuardConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        Self {
            strong_min_voiced_secs: (cfg.get_f64("asr_guard_strong_min_voiced_secs", d.strong_min_voiced_secs as f64) as f32)
                .clamp(0.2, 5.0),
            strong_min_voiced_ratio: (cfg.get_f64("asr_guard_strong_min_voiced_ratio", d.strong_min_voiced_ratio as f64) as f32)
                .clamp(0.2, 0.95),
            noise_check_min_total_secs: (cfg.get_f64("asr_guard_noise_check_min_total_secs", d.noise_check_min_total_secs as f64) as f32)
                .clamp(0.2, 5.0),
            min_voiced_ratio: (cfg.get_f64("asr_guard_min_voiced_ratio", d.min_voiced_ratio as f64) as f32)
                .clamp(0.02, 0.6),
        }
    }
}

/// Voice-activity evidence for an audio clip (from energy/VAD trimming).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechEvidence {
    pub voiced_secs: f32,
    pub total_secs: f32,
}

impl SpeechEvidence {
    pub fn ratio(&self) -> f32 {
        if self.total_secs <= 0.0 {
            0.0
        } else {
            (self.voiced_secs / self.total_secs).clamp(0.0, 1.0)
        }
    }

    /// Long enough with high voiced ratio to trust that real speech occurred.
    pub fn strong(&self) -> bool {
        self.strong_with(&AsrGuardConfig::default())
    }

    pub fn strong_with(&self, cfg: &AsrGuardConfig) -> bool {
        self.voiced_secs >= cfg.strong_min_voiced_secs
            && self.ratio() >= cfg.strong_min_voiced_ratio
    }
}

/// Strip emoji / pictographs (SenseVoice rich text uses them to tag events such as laughter and music).
pub fn strip_pictographs(text: &str) -> String {
    text.chars().filter(|c| !is_pictograph(*c)).collect()
}

pub fn is_pictograph(c: char) -> bool {
    matches!(c as u32,
        0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0x2B00..=0x2BFF | 0xFE00..=0xFE0F | 0x200D | 0x20E3 | 0x2190..=0x21FF)
}

/// When no audio evidence is available, only check whether the transcript is empty or punctuation-only; never filter by words, script, or language.
pub fn judge_transcript(text: &str, evidence: Option<SpeechEvidence>) -> Option<&'static str> {
    judge_transcript_with(text, evidence, &AsrGuardConfig::default())
}

pub fn judge_transcript_with(
    text: &str,
    evidence: Option<SpeechEvidence>,
    cfg: &AsrGuardConfig,
) -> Option<&'static str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Some("empty");
    }
    if !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return Some("punctuation_only");
    }
    if let Some(e) = evidence {
        if !e.total_secs.is_finite()
            || !e.voiced_secs.is_finite()
            || e.voiced_secs <= 0.0
            || e.total_secs <= 0.0
        {
            return Some("no_voice");
        }
        if e.total_secs > cfg.noise_check_min_total_secs && e.ratio() < cfg.min_voiced_ratio {
            return Some("mostly_noise");
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evidence_is_independent_of_the_words_and_language() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/asr_guard_cjk.json")).unwrap();
        for text in fx["non_empty_texts"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()) {
            assert_eq!(
                judge_transcript(text, Some(SpeechEvidence { voiced_secs: 0., total_secs: 1. })),
                Some("no_voice")
            );
            assert_eq!(
                judge_transcript(text, Some(SpeechEvidence { voiced_secs: 0.1, total_secs: 0.22 })),
                None
            );
            assert_eq!(
                judge_transcript(text, Some(SpeechEvidence { voiced_secs: 0.21, total_secs: 3. })),
                Some("mostly_noise")
            );
            assert_eq!(judge_transcript(text, None), None);
        }
        assert_eq!(judge_transcript("   ", None), Some("empty"));
        for text in fx["punctuation_only_texts"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()) {
            assert_eq!(judge_transcript(text, None), Some("punctuation_only"));
        }
    }
}
