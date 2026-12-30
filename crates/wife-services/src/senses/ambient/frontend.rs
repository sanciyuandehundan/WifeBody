//! Layer 2a (`senses/ambient/frontend`): Ambient & paralinguistic auditory frontend
//! connected to `wife_mind::intuition::SensoryIntuition` (moved out of monolithic `ort_speech.rs`).

use std::sync::Arc;

use wife_mind::intuition::{FeelingMatch, SensoryIntuition};
use wife_mind::preference_policy::PreferencePolicy;

use crate::models::audio_dsp::extract_acoustic_features;
use crate::models::traits::{AmbientKind, AudioSourceChannel};

/// Typed input for `AmbientSoundFrontend::classify`.
#[derive(Debug, Clone, Copy)]
pub struct AmbientClassifyInput<'a> {
    pub pcm_f32: &'a [f32],
    pub sv_events: &'a [String],
    pub sv_music: bool,
    pub source: AudioSourceChannel,
}

/// Typed input for `AmbientSoundFrontend::process_audio`.
#[derive(Debug, Clone, Copy)]
pub struct AmbientProcessInput<'a> {
    pub classify: AmbientClassifyInput<'a>,
    pub foreground: &'a str,
    pub now_secs: f64,
    pub policy: &'a PreferencePolicy,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AmbientTrigger {
    pub kind: AmbientKind,
    pub changed_from: Option<AmbientKind>,
    pub description: String,
    pub intuition: Option<FeelingMatch>,
    pub should_proactive: bool,
}

/// Ambient & paralinguistic auditory frontend connected to `wife_mind::intuition::SensoryIntuition`
///
/// Enforces:
/// - `PreferencePolicy::ambient_audio_enabled` hard gate (when false, completely silent zero output).
/// - Anti-spam rule: steady ambient sound triggers proactive remark only on category change.
/// - Independent 25s cooldown for paralinguistic bursts (routed into `SensoryIntuition`).
pub struct AmbientSoundFrontend {
    intuition: Option<Arc<SensoryIntuition>>,
    enabled: bool,
    current_ambient: Option<AmbientKind>,
    pending_ambient: Option<(AmbientKind, usize)>,
    confirm_frames: usize,
    paralinguistic_cooldown_secs: f64,
    last_paralinguistic_at: f64,
    ambient_change_cooldown_secs: f64,
    last_ambient_trigger_at: f64,
}

impl AmbientSoundFrontend {
    pub fn new(intuition: Option<Arc<SensoryIntuition>>) -> Self {
        Self {
            intuition,
            enabled: true,
            current_ambient: None,
            pending_ambient: None,
            confirm_frames: 1,
            paralinguistic_cooldown_secs: 25.0,
            last_paralinguistic_at: -1e9,
            ambient_change_cooldown_secs: 30.0,
            last_ambient_trigger_at: -1e9,
        }
    }

    pub fn sync_policy(&mut self, policy: &PreferencePolicy) {
        self.enabled = policy.ambient_audio_enabled;
        if !self.enabled {
            self.pending_ambient = None;
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.pending_ambient = None;
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn with_confirm_frames(mut self, frames: usize) -> Self {
        self.confirm_frames = frames.max(1);
        self
    }

    pub fn with_cooldowns(mut self, ambient_change_secs: f64, paralinguistic_secs: f64) -> Self {
        self.ambient_change_cooldown_secs = ambient_change_secs.max(0.0);
        self.paralinguistic_cooldown_secs = paralinguistic_secs.max(0.0);
        self
    }

    pub fn current_ambient(&self) -> Option<&AmbientKind> {
        self.current_ambient.as_ref()
    }

    /// Classifies a non-speech audio segment from SenseVoice tags and acoustic features.
    pub fn classify(input: &AmbientClassifyInput<'_>) -> AmbientKind {
        for ev in input.sv_events {
            match ev.as_str() {
                "laugh" => return AmbientKind::Laugh,
                "sigh" => return AmbientKind::Sigh,
                "breath" => return AmbientKind::BreathHeavy,
                "yawn" => return AmbientKind::Yawn,
                "cough" => return AmbientKind::Cough,
                "sneeze" => return AmbientKind::Sneeze,
                "cry" => return AmbientKind::Cry,
                _ => {}
            }
        }
        if input.sv_music {
            return AmbientKind::Music;
        }
        let feat = extract_acoustic_features(input.pcm_f32);
        if feat.rms_dbfs < -60.0 {
            return AmbientKind::Quiet;
        }
        if feat.steady_ambient {
            if feat.zcr >= 0.20 && feat.high_freq_ratio >= 0.18 {
                return AmbientKind::Rain;
            }
            if feat.zcr >= 0.05 && feat.zcr < 0.20 {
                return AmbientKind::Wind;
            }
        }
        match input.source {
            AudioSourceChannel::SystemLoopback => AmbientKind::SystemSound,
            AudioSourceChannel::Microphone => AmbientKind::Noise,
        }
    }

    /// End-to-end audio observation gated by `PreferencePolicy::ambient_audio_enabled`.
    pub fn process_audio(&mut self, input: &AmbientProcessInput<'_>) -> Option<AmbientTrigger> {
        self.sync_policy(input.policy);
        if !self.enabled {
            return None;
        }
        let kind = Self::classify(&input.classify);
        Some(self.observe(kind, input.foreground, input.now_secs, None))
    }

    /// Processes an observed ambient/paralinguistic event, routes it through `SensoryIntuition`,
    /// and determines whether a proactive remark should be triggered without spamming.
    pub fn observe(
        &mut self,
        kind: AmbientKind,
        foreground: &str,
        now_secs: f64,
        sound_vector: Option<&[f32]>,
    ) -> AmbientTrigger {
        if !self.enabled {
            return AmbientTrigger {
                kind,
                changed_from: None,
                description: String::new(),
                intuition: None,
                should_proactive: false,
            };
        }
        let description = kind.event_description();

        // 1. Paralinguistic bursts (sigh / laugh / cough / sneeze / cry / yawn / breath / room motion):
        //    independent 25s cooldown, outputs localized heard prefix through vector intuition, never overwrites room ambient.
        if kind.is_paralinguistic() {
            let can_fire = now_secs - self.last_paralinguistic_at >= self.paralinguistic_cooldown_secs;
            let intuition = if can_fire {
                self.last_paralinguistic_at = now_secs;
                self.route_intuition(&kind, foreground, now_secs, sound_vector, false)
            } else {
                None
            };
            return AmbientTrigger {
                kind,
                changed_from: None,
                description,
                intuition,
                should_proactive: can_fire,
            };
        }

        // 2. Sustained ambient sounds: require change from `current_ambient` (plus confirmation frames) to prevent spam.
        if self.current_ambient.as_ref() == Some(&kind) {
            self.pending_ambient = None;
            return AmbientTrigger {
                kind,
                changed_from: None,
                description,
                intuition: None,
                should_proactive: false,
            };
        }

        let count = match &mut self.pending_ambient {
            Some((pending_kind, n)) if *pending_kind == kind => {
                *n += 1;
                *n
            }
            _ => {
                self.pending_ambient = Some((kind.clone(), 1));
                1
            }
        };
        if count < self.confirm_frames {
            return AmbientTrigger {
                kind,
                changed_from: None,
                description,
                intuition: None,
                should_proactive: false,
            };
        }

        self.pending_ambient = None;
        let prev = self.current_ambient.replace(kind.clone());
        let meaningful = !matches!(kind, AmbientKind::Quiet | AmbientKind::Noise);
        let cooled_down =
            now_secs - self.last_ambient_trigger_at >= self.ambient_change_cooldown_secs;
        let should_proactive = meaningful && cooled_down;
        let intuition = if should_proactive {
            self.last_ambient_trigger_at = now_secs;
            self.route_intuition(&kind, foreground, now_secs, sound_vector, true)
        } else {
            None
        };

        AmbientTrigger {
            kind,
            changed_from: prev,
            description,
            intuition,
            should_proactive,
        }
    }

    fn route_intuition(
        &self,
        kind: &AmbientKind,
        foreground: &str,
        now_secs: f64,
        sound_vector: Option<&[f32]>,
        background: bool,
    ) -> Option<FeelingMatch> {
        let intui = self.intuition.as_deref()?;
        if let Some(vec) = sound_vector {
            if let Some(hit) = intui.match_sound_vector(vec, foreground) {
                return Some(hit);
            }
        }
        let phrase = kind.intuition_phrase();
        if phrase.is_empty() {
            return None;
        }
        if background {
            intui.react_background(&phrase, foreground, Some(now_secs), None, Some(now_secs))
        } else {
            intui.react(&phrase, foreground, Some(now_secs), None, Some(now_secs))
        }
    }
}

/// Dynamically resolved paths for all native CPU ONNX speech / VAD / turn / speaker / SER / tagging models.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::traits::ASR_SAMPLE_RATE;
    use anyhow::Result;
    use std::f32::consts::PI;
    use wife_mind::intuition::{unit, IntuitionEmbedder};

    struct FakeAmbientEmbedder;

    impl IntuitionEmbedder for FakeAmbientEmbedder {
        fn name(&self) -> &str {
            "fake-ambient"
        }

        fn embed_similarity(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let anchors: serde_json::Value =
                serde_json::from_str(wife_core::embedded_assets::INTUITION_ANCHORS_JSON)?;
            let proto_has = |name: &str, t: &str| {
                anchors["prototypes"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|p| p["name"] == name))
                    .and_then(|p| p["phrases"].as_array())
                    .is_some_and(|ps| ps.iter().any(|p| p.as_str() == Some(t)))
            };
            let rain_phrase = AmbientKind::Rain.intuition_phrase();
            let cough_phrase = AmbientKind::Cough.intuition_phrase();
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; 14];
                    if t == &rain_phrase || proto_has("calm_nature", t) {
                        v[4] = 1.0; // calm_nature -> relaxed
                    } else if proto_has("cozy_bed", t) {
                        v[3] = 1.0;
                    } else if t == &cough_phrase || proto_has("worry_sick", t) {
                        v[8] = 1.0; // worry_sick -> worried
                    } else if proto_has("warm_love", t) {
                        v[5] = 1.0; // warm_love -> happy
                    } else {
                        v[12] = 1.0; // neutral
                    }
                    unit(&v)
                })
                .collect())
        }
    }


    #[test]
    fn test_ambient_change_anti_spam_and_intuition_channel() {
        let emb: Arc<dyn IntuitionEmbedder> = Arc::new(FakeAmbientEmbedder);
        let intui = Arc::new(SensoryIntuition::new(Some(emb), None));
        let mut frontend = AmbientSoundFrontend::new(Some(intui))
            .with_confirm_frames(1)
            .with_cooldowns(10.0, 20.0);

        // Transition into Rain triggers proactive + routes into SensoryIntuition (relaxed)
        let t1 = frontend.observe(AmbientKind::Rain, "Desktop", 100.0, None);
        assert!(t1.should_proactive);
        assert_eq!(t1.changed_from, None);
        assert_eq!(t1.intuition.as_ref().map(|m| m.feeling.as_str()), Some("relaxed"));

        // Repeated Rain does NOT re-trigger proactive (anti-spam!)
        let t2 = frontend.observe(AmbientKind::Rain, "Desktop", 130.0, None);
        assert!(!t2.should_proactive);
        assert!(t2.intuition.is_none());
        let t3 = frontend.observe(AmbientKind::Rain, "Desktop", 300.0, None);
        assert!(!t3.should_proactive);

        // Significant change to Music after cooldown DOES trigger proactive
        let t4 = frontend.observe(AmbientKind::Music, "Desktop", 320.0, None);
        assert!(t4.should_proactive);
        assert_eq!(t4.changed_from, Some(AmbientKind::Rain));

        // Paralinguistic event (Cough) fires once, then obeys its own cooldown without resetting ambient
        let c1 = frontend.observe(AmbientKind::Cough, "Desktop", 325.0, None);
        assert!(c1.should_proactive);
        let expected_cough = wife_i18n::global()
            .her()
            .fmt_asr_cue_heard(&AmbientKind::Cough.intuition_phrase());
        assert_eq!(c1.description, expected_cough.as_str());
        assert_eq!(c1.intuition.as_ref().map(|m| m.feeling.as_str()), Some("worried"));
        let c2 = frontend.observe(AmbientKind::Cough, "Desktop", 330.0, None);
        assert!(!c2.should_proactive);
        assert_eq!(frontend.current_ambient(), Some(&AmbientKind::Music));
    }

    #[test]
    fn test_ambient_policy_gate() {
        let mut policy = PreferencePolicy::default();
        policy.ambient_audio_enabled = false;
        let mut frontend = AmbientSoundFrontend::new(None);
        let tone_short: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.1 * (2.0 * PI * 440.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
            .collect();
        assert!(frontend
            .process_audio(&AmbientProcessInput {
                classify: AmbientClassifyInput {
                    pcm_f32: &tone_short,
                    sv_events: &["cough".to_string()],
                    sv_music: false,
                    source: AudioSourceChannel::Microphone,
                },
                foreground: "Desktop",
                now_secs: 10.0,
                policy: &policy,
            })
            .is_none());
    }

}
