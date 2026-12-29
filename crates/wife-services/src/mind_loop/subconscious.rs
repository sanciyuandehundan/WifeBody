//! Layer 3 (`mind_loop/subconscious`): 0-VRAM always-on Subconscious Attention.
//!
//! Absorbs `SensoryPulse`s from `LiveWorld`, executes:
//! - `EmbeddingGemma-2 mmproj` cross-modal Proust flash recall,
//! - `SensoryIntuition` 16D immediate affective shift,
//! - `lived_attitudes` biological habituation lookup from `WifeMemory v2` DB,
//! - Visual/acoustic novelty & third-person social-privacy awareness,
//! and pushes lock-free `BrainClient::set_live_emotion(dim, value)` directly into `hc_combine`
//! even mid-utterance, while raising organic attention tension without hardcoded trigger rules.

use std::sync::Arc;

use parking_lot::RwLock;
use wife_mind::brain::BrainClient;
use wife_mind::db::Database;
use wife_mind::emotion_constants::FeelingId;
use wife_mind::intuition::SensoryIntuition;
use wife_mind::lived_attitudes::match_attitudes;
use wife_mind::memory::{Memory, MemoryQueryChannels, RecallRequest};
use wife_mind::slots::Degree;

use crate::engines::rgb_frame::RgbFrame;
use crate::engines::traits::{MultimodalEmbedder, ServicesSpec};
use crate::senses::world_state::{FrameSource, LiveWorld, SensoryPulse};

/// Map canonical emotion name to its 0..15 index in the 16D lock-free `EmotionStateLink`.
pub fn emotion_dim_index(feeling: &str) -> Option<usize> {
    let low = feeling.trim().to_ascii_lowercase();
    FeelingId::ALL
        .iter()
        .position(|f| f.as_str() == low)
}

/// Snapshot of live subconscious attention & privacy state read by `ContinuousMind`.
#[derive(Debug, Clone, Default)]
pub struct SubconsciousSnapshot {
    pub attention_tension: f32,
    pub privacy_guarded: bool,
    pub third_person_reason: String,
    pub last_proust_hit: Option<String>,
    pub last_habituation_summary: Option<String>,
    pub last_emotion_push: Option<(usize, String, f32)>,
    pub live_emotions: [f32; 16],
}

impl SubconsciousSnapshot {
    pub fn should_wake_conscious(&self) -> bool {
        self.attention_tension >= ServicesSpec::global().subconscious.novelty_attention_threshold
    }
}

/// 0-VRAM always-on Subconscious Attention module sitting between `LiveWorld` and `ContinuousMind`.
pub struct SubconsciousAttention {
    world: Arc<LiveWorld>,
    brain: RwLock<Arc<dyn BrainClient>>,
    embedder: Option<Arc<dyn MultimodalEmbedder>>,
    intuition: Option<Arc<SensoryIntuition>>,
    state: RwLock<SubconsciousSnapshot>,
}

impl SubconsciousAttention {
    pub fn new(
        world: Arc<LiveWorld>,
        brain: Arc<dyn BrainClient>,
        embedder: Option<Arc<dyn MultimodalEmbedder>>,
        intuition: Option<Arc<SensoryIntuition>>,
    ) -> Self {
        Self {
            world,
            brain: RwLock::new(brain),
            embedder,
            intuition,
            state: RwLock::new(SubconsciousSnapshot::default()),
        }
    }

    pub fn set_brain(&self, brain: Arc<dyn BrainClient>) {
        *self.brain.write() = brain;
    }

    pub fn snapshot(&self) -> SubconsciousSnapshot {
        self.state.read().clone()
    }

    pub fn embedder(&self) -> Option<Arc<dyn MultimodalEmbedder>> {
        self.embedder.as_ref().map(Arc::clone)
    }

    pub fn intuition(&self) -> Option<Arc<SensoryIntuition>> {
        self.intuition.as_ref().map(Arc::clone)
    }

    pub fn reset(&self) {
        *self.state.write() = SubconsciousSnapshot::default();
        let brain = self.brain.read();
        for dim in 0..16 {
            brain.set_live_emotion(dim, 0.0);
        }
    }

    // Reject stale, disabled-source, or superseded visual pulses. The source owns its live frame
    // in LiveWorld; SubconsciousAttention never queues or republishes frames for TurnRequest.
    fn current_frame(&self, source: FrameSource, frame: &Arc<RgbFrame>, at: f64, now: f64) -> bool {
        self.world.accepts_frame_pulse(source, frame, at, now)
    }

    /// Decay attention tension after the conscious mind attends to an event.
    pub fn relax_tension(&self, factor: f32) {
        let mut st = self.state.write();
        st.attention_tension = (st.attention_tension * factor.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    }

    fn push_live_emotion(&self, feeling: &str, value: f32, at: f64) {
        let clamped = value.clamp(0.0, 1.0);
        if let Some(dim) = emotion_dim_index(feeling) {
            self.brain.read().set_live_emotion(dim, clamped);
            let mut st = self.state.write();
            st.live_emotions[dim] = clamped;
            st.last_emotion_push = Some((dim, feeling.to_string(), clamped));
            let fid = FeelingId::ALL[dim];
            let deg = if clamped >= 0.80 {
                Degree::Extreme
            } else if clamped >= 0.60 {
                Degree::Very
            } else if clamped >= 0.35 {
                Degree::Quite
            } else {
                Degree::Slight
            };
            drop(st);
            self.world.record_her_mood(vec![(fid, deg)], at);
        }
    }

    /// Absorb one `SensoryPulse`, consulting `WifeMemory v2` (`lived_attitudes` habituation +
    /// Proust flash recall) and `SensoryIntuition`, then pushing lock-free live emotions.
    pub fn absorb_pulse(
        &self,
        pulse: &SensoryPulse,
        db: Option<&Arc<Database>>,
        memory: Option<&Arc<Memory>>,
        now: f64,
    ) -> SubconsciousSnapshot {
        let spec = &ServicesSpec::global().subconscious;
        let is_third_person_pulse = matches!(
            pulse,
            SensoryPulse::ThirdPersonVisual { .. }
                | SensoryPulse::ThirdPersonAudio { .. }
                | SensoryPulse::CameraFrame {
                    third_person_detected: true,
                    ..
                }
                | SensoryPulse::CameraGlance {
                    third_person_detected: true,
                    ..
                }
        );

        match pulse {
            SensoryPulse::CameraFrame {
                frame,
                description,
                third_person_detected,
                at,
            } => {
                if !self.current_frame(FrameSource::Camera, frame, *at, now) {
                    return self.snapshot();
                }
                if *third_person_detected {
                    self.world
                        .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                    {
                        let mut st = self.state.write();
                        st.privacy_guarded = true;
                        st.third_person_reason = description.clone();
                        st.attention_tension = (st.attention_tension + 0.72).clamp(0.0, 1.0);
                    }
                    // Shift live emotion immediately: suppress aroused, raise shy/anxious privacy awareness.
                    self.push_live_emotion("aroused", 0.0, *at);
                    self.push_live_emotion("shy", 0.75, *at);
                    self.push_live_emotion("anxious", 0.55, *at);
                } else {
                    self.evaluate_cue_text(description, Some(frame), db, memory, *at);
                }
            }
            SensoryPulse::ThirdPersonVisual { description, at } => {
                self.world
                    .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                {
                    let mut st = self.state.write();
                    st.privacy_guarded = true;
                    st.third_person_reason = description.clone();
                    st.attention_tension = (st.attention_tension + 0.75).clamp(0.0, 1.0);
                }
                self.push_live_emotion("aroused", 0.0, *at);
                self.push_live_emotion("shy", 0.75, *at);
                self.push_live_emotion("anxious", 0.55, *at);
            }
            SensoryPulse::ThirdPersonAudio {
                speaker_cluster,
                at,
            } => {
                self.world
                    .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                {
                    let mut st = self.state.write();
                    st.privacy_guarded = true;
                    st.third_person_reason = format!("third_person_voice:{speaker_cluster}");
                    st.attention_tension = (st.attention_tension + 0.65).clamp(0.0, 1.0);
                }
                self.push_live_emotion("aroused", 0.0, *at);
                self.push_live_emotion("shy", 0.65, *at);
            }
            SensoryPulse::ScreenFrame {
                frame,
                process,
                title,
                ocr,
                at,
            } => {
                if !self.current_frame(FrameSource::Screen, frame, *at, now) {
                    return self.snapshot();
                }
                let cue = format!("{process} {title} {ocr}");
                self.evaluate_cue_text(&cue, Some(frame), db, memory, *at);
            }
            SensoryPulse::PcAudioGist { gist, at, .. } => {
                // Rolling PC audio gist updates ambient awareness softly without spamming attention tension.
                self.evaluate_cue_text(gist, None, db, memory, *at);
            }
            SensoryPulse::GameWorldDelta { delta, at, .. } => {
                self.evaluate_cue_text(delta, None, db, memory, *at);
            }
            SensoryPulse::VocalBurst { description, at, .. } => {
                {
                    let mut st = self.state.write();
                    st.attention_tension = (st.attention_tension + 0.45).clamp(0.0, 1.0);
                }
                self.evaluate_cue_text(description, None, db, memory, *at);
            }
            SensoryPulse::CameraGlance {
                description,
                third_person_detected,
                at,
            } => {
                if *third_person_detected {
                    self.world
                        .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                    {
                        let mut st = self.state.write();
                        st.privacy_guarded = true;
                        st.third_person_reason = description.clone();
                        st.attention_tension = (st.attention_tension + 0.70).clamp(0.0, 1.0);
                    }
                    self.push_live_emotion("aroused", 0.0, *at);
                    self.push_live_emotion("shy", 0.75, *at);
                    self.push_live_emotion("anxious", 0.55, *at);
                } else {
                    self.evaluate_cue_text(description, None, db, memory, *at);
                }
            }
            SensoryPulse::ScreenChanged {
                process,
                title,
                switched,
                at,
            } => {
                if *switched {
                    let cue = format!("{process} {title}");
                    self.evaluate_cue_text(&cue, None, db, memory, *at);
                }
            }
            SensoryPulse::UserVoice { text, at, .. } => {
                {
                    let mut st = self.state.write();
                    st.attention_tension = 1.0;
                }
                self.evaluate_cue_text(text, None, db, memory, *at);
            }
            SensoryPulse::SpatiotemporalChange {
                observation,
                salience,
                at,
                ..
            } => {
                {
                    let mut st = self.state.write();
                    st.attention_tension =
                        (st.attention_tension + salience.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                }
                self.evaluate_cue_text(observation, None, db, memory, *at);
            }
            _ => {}
        }

        if !is_third_person_pulse {
            let third_person_now = self.world.third_person_present(now);
            let mut st = self.state.write();
            st.privacy_guarded = third_person_now;
            if !third_person_now {
                st.third_person_reason.clear();
            }
        }

        self.snapshot()
    }

    fn evaluate_cue_text(
        &self,
        cue_text: &str,
        frame: Option<&Arc<RgbFrame>>,
        db: Option<&Arc<Database>>,
        memory: Option<&Arc<Memory>>,
        at: f64,
    ) {
        let trimmed = cue_text.trim();
        let spec = &ServicesSpec::global().subconscious;

        // 1. Check `lived_attitudes` biological habituation curve from `WifeMemory v2` DB.
        let mut habituated_scale: Option<(String, f32, String)> = None;
        if let Some(db_ref) = db {
            if !trimmed.is_empty() {
                let query_emb = self
                    .embedder
                    .as_ref()
                    .and_then(|e| e.embed_texts(&[trimmed.to_string()]).ok())
                    .and_then(|mut v| v.pop());
                let matched = match_attitudes(db_ref, &[trimmed], query_emb.as_deref(), 2);
                if let Some(first) = matched.first() {
                    let eff_arousal = (first.attitude.arousal_intensity
                        .max(spec.habituation_arousal_floor)) as f32;
                    habituated_scale = Some((
                        first.attitude.dominant_emotion.clone(),
                        eff_arousal,
                        first.attitude.attitude_summary.clone(),
                    ));
                }
            }
        }

        let mut habituation_pushed = false;
        if let Some((dom_emo, eff_arousal, summary)) = habituated_scale {
            {
                let mut st = self.state.write();
                st.last_habituation_summary = Some(summary);
                st.attention_tension =
                    (st.attention_tension + eff_arousal * 0.70).clamp(0.0, 1.0);
            }
            self.push_live_emotion(&dom_emo, eff_arousal, at);
            habituation_pushed = true;
        }

        // 2. EmbeddingGemma-2 mmproj Proust flash (cross-modal image/text memory resonance).
        // Always runs even when a lived attitude matched so memory flashbacks are never suppressed.
        if let (Some(emb), Some(mem)) = (self.embedder.as_ref(), memory) {
            let probe_vec = frame
                .and_then(|f| emb.embed_image_rgb(f).ok())
                .or_else(|| {
                    (!trimmed.is_empty())
                        .then(|| emb.embed_texts(&[trimmed.to_string()]).ok())
                        .flatten()
                        .and_then(|mut v| v.pop())
                });
            if let Some(vec) = probe_vec {
                let query_vectors = vec![vec.clone()];
                let recalled = mem.recall_structured(&RecallRequest {
                    channels: MemoryQueryChannels {
                        primary: trimmed,
                        recent_context: &[],
                        ambient_cues: &[],
                    },
                    query_vectors: &query_vectors,
                    now: Some(at),
                    ..Default::default()
                });
                if let Some(top) = recalled.first() {
                    if let Some(content) = top["content"].as_str().filter(|s| !s.trim().is_empty()) {
                        let cosine_sim = emb
                            .embed_texts(&[content.to_string()])
                            .ok()
                            .and_then(|mut v| v.pop())
                            .map(|mem_vec| cosine_similarity_f32(&vec, &mem_vec))
                            .unwrap_or_else(|| top["score"].as_f64().unwrap_or(0.0) as f32);
                        if cosine_sim >= spec.proust_flash_threshold {
                            let mut st = self.state.write();
                            st.last_proust_hit = Some(content.to_string());
                            st.attention_tension =
                                (st.attention_tension + 0.55).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }

        // 3. SensoryIntuition 16D immediate feeling impulse.
        // Preserves habituated arousal ceiling when a lived attitude already set the emotion.
        if let Some(ref intui) = self.intuition {
            if !trimmed.is_empty() {
                if let Some(hit) = intui.react(trimmed, "", None, None, Some(at)) {
                    let strength = (hit.strength as f32).clamp(0.1, 1.0);
                    {
                        let mut st = self.state.write();
                        let gain = if habituation_pushed { 0.20 } else { 0.50 };
                        st.attention_tension =
                            (st.attention_tension + strength * gain).clamp(0.0, 1.0);
                    }
                    if !habituation_pushed {
                        self.push_live_emotion(&hit.feeling, strength, at);
                    }
                }
            }
        }
    }
}

fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use wife_mind::brain::{TurnRequest, TurnRoute};

    struct DummyBrain;
    impl BrainClient for DummyBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    #[test]
    fn privacy_guarded_syncs_and_clears_on_non_third_person_pulses_after_hold_expires() {
        let world = Arc::new(LiveWorld::new());
        let brain: Arc<dyn BrainClient> = Arc::new(DummyBrain);
        let sub = SubconsciousAttention::new(Arc::clone(&world), brain, None, None);
        let hold_secs = ServicesSpec::global().subconscious.third_person_privacy_hold_secs;
        let t0 = 1_750_000_000.0;

        // 1. Third-person CameraGlance enables privacy guard.
        let s1 = sub.absorb_pulse(
            &SensoryPulse::CameraGlance {
                description: "someone entered room".into(),
                third_person_detected: true,
                at: t0,
            },
            None,
            None,
            t0,
        );
        assert!(s1.privacy_guarded);
        assert_eq!(s1.third_person_reason, "someone entered room");

        // 2. While within hold window, non-third-person pulses keep privacy_guarded true.
        let t_mid = t0 + (hold_secs * 0.5).max(0.5);
        let s2 = sub.absorb_pulse(
            &SensoryPulse::ScreenChanged {
                process: "code.exe".into(),
                title: "editor".into(),
                switched: true,
                at: t_mid,
            },
            None,
            None,
            t_mid,
        );
        assert!(s2.privacy_guarded);

        // 3. After hold expires, a normal non-third-person pulse (not only `_ =>`) clears privacy_guarded.
        let t_after = t0 + hold_secs + 1.0;
        let s3 = sub.absorb_pulse(
            &SensoryPulse::CameraGlance {
                description: "room clear".into(),
                third_person_detected: false,
                at: t_after,
            },
            None,
            None,
            t_after,
        );
        assert!(!s3.privacy_guarded);
        assert!(s3.third_person_reason.is_empty());

        // 4. Repeat with ThirdPersonAudio followed by UserVoice after expiry.
        let t1 = t_after + 10.0;
        let s4 = sub.absorb_pulse(
            &SensoryPulse::ThirdPersonAudio {
                speaker_cluster: "guest_1".into(),
                at: t1,
            },
            None,
            None,
            t1,
        );
        assert!(s4.privacy_guarded);

        let t1_after = t1 + hold_secs + 1.0;
        let s5 = sub.absorb_pulse(
            &SensoryPulse::UserVoice {
                timing: None,
                text: "they left now".into(),
                alt_hint: String::new(),
                prosody: String::new(),
                route: TurnRoute::default(),
                at: t1_after,
            },
            None,
            None,
            t1_after,
        );
        assert!(!s5.privacy_guarded);
        assert!(s5.third_person_reason.is_empty());
    }
}
