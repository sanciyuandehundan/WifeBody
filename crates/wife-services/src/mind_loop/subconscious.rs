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
use wife_mind::db::Database;
use wife_mind::emotions::Emotions;
use wife_mind::intuition::{
    FeelingMatch, InputReading, PhoneVectorFilter, SensoryIntuition,
};
use wife_mind::lived_attitudes::match_attitudes;
use wife_mind::memory::{Memory, MemoryQueryChannels, RecallRequest};
use wife_mind::slots::{SenseSlotId, SlotValue};

use crate::mind_loop::affective_kernel::AffectiveKernel;
use crate::models::rgb_frame::RgbFrame;
use crate::models::traits::{MultimodalEmbedder, ServicesSpec};
use crate::senses::world_state::{FrameSource, LiveWorld, SensoryPulse};

/// Routing mode for audio vector intuition (`Foreground` = user/direct audio, `Background` = ambient/PC audio).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioIntuitionMode {
    Foreground,
    Background,
}

/// Media modality for paired mobile samples routed into `SensoryIntuition::phone_sample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhoneSampleKind {
    Audio,
    Camera,
}

/// Map canonical emotion name to its 0..15 index in the 16D lock-free `EmotionStateLink`
/// (strictly `wife_mind::steering::CANONICAL_EMOTIONS_16` / `W4CV_ORDER`).
pub fn emotion_dim_index(feeling: &str) -> Option<usize> {
    wife_mind::steering::emotion_dim_index(feeling)
}

/// Modality that triggered the active third-person privacy guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThirdPersonKind {
    #[default]
    None,
    Visual,
    Audio,
}

/// Format a pure-Japanese memory-flash trigger string for `SenseSlotId::ProactiveTrigger`.
/// Avoids leaking raw ASCII tokens into L5 while preserving pure-Japanese memory summaries.
pub(crate) fn localize_memory_flash_trigger(hit: &str) -> String {
    let her = wife_i18n::global().her();
    let trimmed = hit.trim();
    if !trimmed.is_empty() && !trimmed.chars().any(|c| c.is_ascii_alphabetic()) {
        her.fmt_proactive_trigger_kind_memory_flash_with_hit(trimmed)
            .into_string()
    } else {
        her.text(wife_i18n::PromptKey::ProactiveTriggerKindMemoryFlash)
            .into_string()
    }
}

/// Snapshot of live subconscious attention & privacy state read by `ContinuousMind`.
#[derive(Debug, Clone, Default)]
pub struct SubconsciousSnapshot {
    pub attention_tension: f32,
    pub privacy_guarded: bool,
    pub third_person_kind: ThirdPersonKind,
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

    /// Pure-Japanese localized trigger text for `SenseSlotId::ProactiveTrigger` when privacy-guarded.
    pub fn third_person_trigger_note(&self) -> String {
        if !self.privacy_guarded {
            return String::new();
        }
        let her = wife_i18n::global().her();
        let key = match self.third_person_kind {
            ThirdPersonKind::Audio => wife_i18n::PromptKey::ProactiveTriggerKindThirdPersonAudio,
            ThirdPersonKind::Visual | ThirdPersonKind::None => {
                wife_i18n::PromptKey::ProactiveTriggerKindThirdPersonVisual
            }
        };
        her.text(key).into_string()
    }
}

#[derive(Debug, Clone, Default)]
struct SubconsciousState {
    attention_tension: f32,
    third_person_kind: ThirdPersonKind,
    third_person_reason: String,
    last_proust_hit: Option<String>,
    last_habituation_summary: Option<String>,
    last_emotion_push: Option<(usize, String, f32)>,
}

/// 0-VRAM always-on Subconscious Attention module sitting between `LiveWorld` and `ContinuousMind`.
/// Routes 100% of affective updates and acute privacy clamps strictly through `AffectiveKernel`.
pub struct SubconsciousAttention {
    world: Arc<LiveWorld>,
    affective: Arc<AffectiveKernel>,
    embedder: Option<Arc<dyn MultimodalEmbedder>>,
    intuition: Option<Arc<SensoryIntuition>>,
    state: RwLock<SubconsciousState>,
}

impl SubconsciousAttention {
    pub fn new(
        world: Arc<LiveWorld>,
        affective: Arc<AffectiveKernel>,
        embedder: Option<Arc<dyn MultimodalEmbedder>>,
        intuition: Option<Arc<SensoryIntuition>>,
    ) -> Self {
        Self {
            world,
            affective,
            embedder,
            intuition,
            state: RwLock::new(SubconsciousState::default()),
        }
    }

    pub fn affective(&self) -> Arc<AffectiveKernel> {
        Arc::clone(&self.affective)
    }

    pub fn snapshot_at(&self, now: f64) -> SubconsciousSnapshot {
        let privacy_guarded = self.world.third_person_present(now);
        let st = self.state.read();
        let (third_person_kind, third_person_reason) = if privacy_guarded {
            (st.third_person_kind, st.third_person_reason.clone())
        } else {
            (ThirdPersonKind::None, String::new())
        };
        SubconsciousSnapshot {
            attention_tension: st.attention_tension,
            privacy_guarded,
            third_person_kind,
            third_person_reason,
            last_proust_hit: st.last_proust_hit.clone(),
            last_habituation_summary: st.last_habituation_summary.clone(),
            last_emotion_push: st.last_emotion_push.clone(),
            live_emotions: self.affective.snapshot(),
        }
    }

    pub fn snapshot(&self) -> SubconsciousSnapshot {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64());
        self.snapshot_at(now)
    }

    pub fn embedder(&self) -> Option<Arc<dyn MultimodalEmbedder>> {
        self.embedder.as_ref().map(Arc::clone)
    }

    pub fn intuition(&self) -> Option<Arc<SensoryIntuition>> {
        self.intuition.as_ref().map(Arc::clone)
    }

    pub fn reset(&self) {
        *self.state.write() = SubconsciousState::default();
        self.affective.reset(0.0);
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
            self.affective.apply_subconscious_impulse(feeling, clamped, at);
            let live = self.affective.snapshot();
            let mut st = self.state.write();
            st.last_emotion_push = Some((dim, feeling.to_string(), live[dim]));
        }
    }

    /// Resolve a non-empty foreground context label for `SensoryIntuition` guards from
    /// explicit caller info, `SenseSlotId::FgWindow`, or `LiveWorld::active_user_state()`.
    fn resolve_foreground(&self, explicit: &str, at: f64) -> String {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        if let Some(SlotValue::FgWindow { app, .. }) =
            self.world.get_sense_value(SenseSlotId::FgWindow, at)
        {
            if !app.trim().is_empty() {
                return app;
            }
        }
        self.world.active_user_state()
    }

    fn apply_feeling_hit(&self, hit: &FeelingMatch, habituation_pushed: bool, at: f64) {
        let strength = (hit.strength as f32).clamp(0.1, 1.0);
        {
            let mut st = self.state.write();
            let gain = if habituation_pushed { 0.20 } else { 0.50 };
            st.attention_tension = (st.attention_tension + strength * gain).clamp(0.0, 1.0);
        }
        if !habituation_pushed {
            self.push_live_emotion(&hit.feeling, strength, at);
        }
    }

    /// Observe a user utterance in one 0-VRAM `SensoryIntuition` pass, apply its immediate
    /// feeling preview onto `Emotions` (`apply_input_feeling`) and live `AffectiveKernel`,
    /// and return the full `InputReading` (action + sync_query + feeling).
    pub fn absorb_user_input(
        &self,
        text: &str,
        emotions: Option<&Emotions>,
        event_id: i64,
        at: f64,
    ) -> InputReading {
        let Some(ref intui) = self.intuition else {
            return InputReading::default();
        };
        let fg = self.resolve_foreground("", at);
        let reading = intui.observe_input(text, &fg);
        if let Some(emo) = emotions {
            intui.apply_input_feeling(&reading, emo, event_id, at);
        }
        if let Some(ref hit) = reading.feeling {
            self.apply_feeling_hit(hit, false, at);
        }
        reading
    }

    /// Route raw ambient/PC/mic audio bytes through `SensoryIntuition::react_audio` and push any
    /// matched feeling through `AffectiveKernel`.
    pub fn absorb_audio_bytes(
        &self,
        audio_bytes: &[u8],
        mode: AudioIntuitionMode,
        at: f64,
    ) -> Option<FeelingMatch> {
        let intui = self.intuition.as_ref()?;
        if audio_bytes.is_empty() {
            return None;
        }
        let fg = self.resolve_foreground("", at);
        let background = mode == AudioIntuitionMode::Background;
        let hit = intui.react_audio(audio_bytes, &fg, Some(at), background)?;
        self.apply_feeling_hit(&hit, false, at);
        Some(hit)
    }

    /// Route encoded image bytes through `SensoryIntuition::react_image` and push any matched
    /// feeling through `AffectiveKernel`.
    pub fn absorb_image_bytes(
        &self,
        image_bytes: &[u8],
        foreground: &str,
        direct: bool,
        at: f64,
    ) -> Option<FeelingMatch> {
        let intui = self.intuition.as_ref()?;
        if image_bytes.is_empty() {
            return None;
        }
        let fg = self.resolve_foreground(foreground, at);
        let hit = intui.react_image(image_bytes, &fg, Some(at), direct)?;
        self.apply_feeling_hit(&hit, false, at);
        Some(hit)
    }

    /// Route a mobile camera or audio sample into `SensoryIntuition::phone_sample`, rank the
    /// resulting session vector, and push any matched feeling through `AffectiveKernel`.
    pub fn absorb_phone_sample(
        &self,
        session: &str,
        sample: &[u8],
        kind: PhoneSampleKind,
        at: f64,
    ) -> Option<FeelingMatch> {
        let intui = self.intuition.as_ref()?;
        let is_camera = kind == PhoneSampleKind::Camera;
        if !intui.phone_sample(session, at, sample, is_camera, || true) {
            return None;
        }
        let filter = PhoneVectorFilter {
            mic: !is_camera,
            camera: is_camera,
        };
        let vec = intui.phone_vectors(session, at, filter).into_iter().next()?;
        let fg = self.resolve_foreground("mobile", at);
        let hit = if is_camera {
            intui.react_image_vector(&vec, &fg, Some(at))?
        } else {
            intui.match_sound_vector(&vec, &fg)?
        };
        self.apply_feeling_hit(&hit, false, at);
        Some(hit)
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

        match pulse {
            SensoryPulse::CameraFrame {
                frame,
                description,
                third_person_detected,
                at,
            } => {
                if !self.current_frame(FrameSource::Camera, frame, *at, now) {
                    return self.snapshot_at(now);
                }
                if *third_person_detected {
                    self.world
                        .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                    {
                        let mut st = self.state.write();
                        st.third_person_kind = ThirdPersonKind::Visual;
                        st.third_person_reason = description.clone();
                        st.attention_tension = (st.attention_tension + 0.72).clamp(0.0, 1.0);
                    }
                } else {
                    self.evaluate_sensory_cue(SensoryCueInput {
                        cue_text: description,
                        foreground: "",
                        frame: Some(frame),
                        background_only: false,
                        user_input: false,
                        db,
                        memory,
                        at: *at,
                    });
                }
            }
            SensoryPulse::ThirdPersonVisual { description, at } => {
                self.world
                    .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                {
                    let mut st = self.state.write();
                    st.third_person_kind = ThirdPersonKind::Visual;
                    st.third_person_reason = description.clone();
                    st.attention_tension = (st.attention_tension + 0.75).clamp(0.0, 1.0);
                }
            }
            SensoryPulse::ThirdPersonAudio {
                speaker_cluster,
                at,
            } => {
                self.world
                    .mark_third_person_present(spec.third_person_privacy_hold_secs, *at);
                {
                    let mut st = self.state.write();
                    st.third_person_kind = ThirdPersonKind::Audio;
                    st.third_person_reason = format!("third_person_voice:{speaker_cluster}");
                    st.attention_tension = (st.attention_tension + 0.65).clamp(0.0, 1.0);
                }
            }
            SensoryPulse::ScreenFrame {
                frame,
                process,
                title,
                ocr,
                at,
            } => {
                if !self.current_frame(FrameSource::Screen, frame, *at, now) {
                    return self.snapshot_at(now);
                }
                let cue = format!("{process} {title} {ocr}");
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: &cue,
                    foreground: process,
                    frame: Some(frame),
                    background_only: true,
                    user_input: false,
                    db,
                    memory,
                    at: *at,
                });
            }
            SensoryPulse::PcAudioGist { gist, at, .. } => {
                // Rolling PC audio gist routes through background feeling intuition with live foreground.
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: gist,
                    foreground: "",
                    frame: None,
                    background_only: true,
                    user_input: false,
                    db,
                    memory,
                    at: *at,
                });
            }
            SensoryPulse::AmbientShift { description, at } => {
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: description,
                    foreground: "",
                    frame: None,
                    background_only: true,
                    user_input: false,
                    db,
                    memory,
                    at: *at,
                });
            }
            SensoryPulse::GameWorldDelta { delta, at, .. } => {
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: delta,
                    foreground: "game",
                    frame: None,
                    background_only: false,
                    user_input: false,
                    db,
                    memory,
                    at: *at,
                });
            }
            SensoryPulse::VocalBurst { description, at, .. } => {
                {
                    let mut st = self.state.write();
                    st.attention_tension = (st.attention_tension + 0.45).clamp(0.0, 1.0);
                }
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: description,
                    foreground: "",
                    frame: None,
                    background_only: false,
                    user_input: false,
                    db,
                    memory,
                    at: *at,
                });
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
                        st.third_person_kind = ThirdPersonKind::Visual;
                        st.third_person_reason = description.clone();
                        st.attention_tension = (st.attention_tension + 0.70).clamp(0.0, 1.0);
                    }
                } else {
                    self.evaluate_sensory_cue(SensoryCueInput {
                        cue_text: description,
                        foreground: "",
                        frame: None,
                        background_only: false,
                        user_input: false,
                        db,
                        memory,
                        at: *at,
                    });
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
                    self.evaluate_sensory_cue(SensoryCueInput {
                        cue_text: &cue,
                        foreground: process,
                        frame: None,
                        background_only: true,
                        user_input: false,
                        db,
                        memory,
                        at: *at,
                    });
                }
            }
            SensoryPulse::UserVoice { text, at, .. } => {
                {
                    let mut st = self.state.write();
                    st.attention_tension = 1.0;
                }
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: text,
                    foreground: "",
                    frame: None,
                    background_only: false,
                    user_input: true,
                    db,
                    memory,
                    at: *at,
                });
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
                self.evaluate_sensory_cue(SensoryCueInput {
                    cue_text: observation,
                    foreground: "",
                    frame: None,
                    background_only: true,
                    user_input: false,
                    db,
                    memory,
                    at: *at,
                });
            }
            _ => {}
        }

        self.snapshot_at(now)
    }

    fn evaluate_sensory_cue(&self, input: SensoryCueInput<'_>) {
        let trimmed = input.cue_text.trim();
        let spec = &ServicesSpec::global().subconscious;
        let fg = self.resolve_foreground(input.foreground, input.at);

        // 1. Check `lived_attitudes` biological habituation curve from `WifeMemory v2` DB.
        let mut habituated_scale: Option<(String, f32, String)> = None;
        if let Some(db_ref) = input.db {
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
            self.push_live_emotion(&dom_emo, eff_arousal, input.at);
            habituation_pushed = true;
        }

        // Compute image vector once when a visual frame and multimodal embedder are both present.
        let image_vec = input
            .frame
            .and_then(|f| self.embedder.as_ref().and_then(|e| e.embed_image_rgb(f).ok()));

        // 2. EmbeddingGemma-2 mmproj Proust flash (cross-modal image/text memory resonance).
        // Always runs even when a lived attitude matched so memory flashbacks are never suppressed.
        if let (Some(emb), Some(mem)) = (self.embedder.as_ref(), input.memory) {
            let probe_vec = image_vec.clone().or_else(|| {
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
                    now: Some(input.at),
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

        // 3. SensoryIntuition 16D all-input vector feeling (visual frame vector/image, background
        //    ambient/screen cues, and direct user utterances with real foreground context).
        if let Some(ref intui) = self.intuition {
            let visual_hit = if let Some(ref vec) = image_vec {
                intui.react_image_vector(vec, &fg, Some(input.at))
            } else if let Some(frame) = input.frame {
                let bmp = encode_rgb_frame_bmp(frame);
                intui.react_image(&bmp, &fg, Some(input.at), !input.background_only)
            } else {
                None
            };
            if let Some(hit) = visual_hit {
                self.apply_feeling_hit(&hit, habituation_pushed, input.at);
                return;
            }

            if !trimmed.is_empty() {
                let text_hit = if input.user_input {
                    intui.observe_input(trimmed, &fg).feeling
                } else if input.background_only {
                    intui.react_background(trimmed, &fg, Some(input.at), None, Some(input.at))
                } else {
                    intui.react(trimmed, &fg, Some(input.at), None, Some(input.at))
                };
                if let Some(hit) = text_hit {
                    self.apply_feeling_hit(&hit, habituation_pushed, input.at);
                }
            }
        }
    }
}

struct SensoryCueInput<'a> {
    cue_text: &'a str,
    foreground: &'a str,
    frame: Option<&'a Arc<RgbFrame>>,
    background_only: bool,
    user_input: bool,
    db: Option<&'a Arc<Database>>,
    memory: Option<&'a Arc<Memory>>,
    at: f64,
}

fn encode_rgb_frame_bmp(frame: &RgbFrame) -> Vec<u8> {
    let w = frame.width;
    let h = frame.height;
    let row_bytes = w.saturating_mul(3);
    let pad = (4 - (row_bytes % 4)) % 4;
    let stride = row_bytes + pad;
    let pixel_bytes = stride.saturating_mul(h);
    let file_size = 54u32.saturating_add(pixel_bytes);
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let rgb = frame.rgb.as_ref();
    for y in (0..h).rev() {
        for x in 0..w {
            let idx = ((y * w + x) * 3) as usize;
            if idx + 2 < rgb.len() {
                out.push(rgb[idx + 2]);
                out.push(rgb[idx + 1]);
                out.push(rgb[idx]);
            } else {
                out.extend_from_slice(&[0, 0, 0]);
            }
        }
        for _ in 0..pad {
            out.push(0);
        }
    }
    out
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
    use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest, TurnRoute};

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
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    #[test]
    fn privacy_guarded_syncs_and_clears_on_non_third_person_pulses_after_hold_expires() {
        let world = Arc::new(LiveWorld::new());
        let brain: Arc<dyn BrainClient> = Arc::new(DummyBrain);
        let affective = Arc::new(AffectiveKernel::new(Arc::clone(&world), brain));
        let sub = SubconsciousAttention::new(Arc::clone(&world), affective, None, None);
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

    #[test]
    fn all_input_vector_intuition_feeds_visual_audio_mobile_and_user_feelings() {
        use wife_mind::emotions::{Emotions, Leanings};
        use wife_mind::intuition::{prototypes, unit, IntuitionEmbedder};

        struct FakeAllModalEmbedder;
        impl IntuitionEmbedder for FakeAllModalEmbedder {
            fn name(&self) -> &str {
                "fake-all-modal"
            }
            fn supports_multimodal(&self) -> bool {
                true
            }
            fn supports_audio(&self) -> bool {
                true
            }
            fn embed_similarity(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                Ok(texts
                    .iter()
                    .map(|text| {
                        let mut v = vec![0.0f32; 19];
                        if let Some(rest) = text.strip_prefix("PROBE_") {
                            if let Ok(idx) = rest.parse::<usize>() {
                                if idx < v.len() {
                                    v[idx] = 1.0;
                                    return unit(&v);
                                }
                            }
                        }
                        for (idx, proto) in prototypes().iter().enumerate() {
                            if idx < 16 && proto.phrases.iter().any(|p| *p == text) {
                                v[idx] = 1.0;
                                return unit(&v);
                            }
                        }
                        v[17] = 1.0;
                        unit(&v)
                    })
                    .collect())
            }
            fn embed_image(&self, image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
                let mut v = vec![0.0f32; 19];
                v[18] = 2.0;
                if image_bytes == b"PHONE_SPIDER" || image_bytes.len() > 54 && image_bytes[54] == 250 {
                    v[0] = 1.0; // fear_bug -> scared
                } else if image_bytes == b"PHONE_COZY" {
                    v[3] = 1.0; // cozy -> relaxed
                } else {
                    v[17] = 1.0;
                }
                Ok(unit(&v))
            }
            fn embed_audio(&self, audio_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
                let mut v = vec![0.0f32; 19];
                if audio_bytes == b"AUDIO_RAIN" {
                    v[4] = 1.0; // calm_nature -> relaxed (background-allowed)
                } else if audio_bytes == b"AUDIO_ALARM" {
                    v[2] = 1.0; // anxious (foreground only)
                } else {
                    v[17] = 1.0;
                }
                Ok(unit(&v))
            }
        }

        let world = Arc::new(LiveWorld::new());
        let brain: Arc<dyn BrainClient> = Arc::new(DummyBrain);
        let affective = Arc::new(AffectiveKernel::new(Arc::clone(&world), brain));
        let db = Arc::new(Database::open(":memory:").unwrap());
        let emotions = Arc::new(Emotions::new(
            Arc::clone(&db),
            Arc::new(|| true),
            Arc::new(Leanings::default),
        ));
        let intuition = Arc::new(SensoryIntuition::new(
            Some(Arc::new(FakeAllModalEmbedder)),
            Some(Arc::clone(&emotions)),
        ));
        let sub = SubconsciousAttention::new(
            Arc::clone(&world),
            Arc::clone(&affective),
            None,
            Some(intuition),
        );
        let t0 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1_850_000_000.0, |d| d.as_secs_f64());

        // 1. CameraFrame visual vector -> scared via AffectiveKernel.
        let cam_frame = Arc::new(RgbFrame::new(2, 2, vec![0, 0, 250, 0, 0, 250, 0, 0, 250, 0, 0, 250]).unwrap());
        world.set_latest_camera_frame(Arc::clone(&cam_frame), t0);
        let snap_cam = sub.absorb_pulse(
            &SensoryPulse::CameraFrame {
                frame: cam_frame,
                description: String::new(),
                third_person_detected: false,
                at: t0,
            },
            None,
            None,
            t0,
        );
        assert_eq!(
            snap_cam.last_emotion_push.as_ref().map(|(_, f, _)| f.as_str()),
            Some("scared"),
            "camera frame must drive vector feeling even with empty text description"
        );

        // 2. Background audio via absorb_audio_bytes -> relaxed.
        let audio_hit = sub
            .absorb_audio_bytes(b"AUDIO_RAIN", AudioIntuitionMode::Background, t0 + 10.0)
            .expect("ambient rain audio must match relaxed");
        assert_eq!(audio_hit.feeling, "relaxed");
        assert!(sub.absorb_audio_bytes(b"AUDIO_ALARM", AudioIntuitionMode::Background, t0 + 11.0).is_none());
        let fg_alarm = sub
            .absorb_audio_bytes(b"AUDIO_ALARM", AudioIntuitionMode::Foreground, t0 + 12.0)
            .expect("foreground alarm audio must match anxious");
        assert_eq!(fg_alarm.feeling, "anxious");

        // 3. Mobile camera & audio samples via absorb_phone_sample -> AffectiveKernel.
        let phone_cam = sub
            .absorb_phone_sample("sess-1", b"PHONE_COZY", PhoneSampleKind::Camera, t0 + 200.0)
            .expect("mobile camera sample must match feeling");
        assert_eq!(phone_cam.feeling, "relaxed");
        let phone_audio = sub
            .absorb_phone_sample("sess-1", b"AUDIO_ALARM", PhoneSampleKind::Audio, t0 + 205.0)
            .expect("mobile audio sample must match feeling");
        assert_eq!(phone_audio.feeling, "anxious");

        // 4. User input via absorb_user_input -> apply_input_feeling updates Emotions + AffectiveKernel.
        let reading = sub.absorb_user_input("PROBE_5", Some(&emotions), 42, t0 + 300.0);
        assert_eq!(
            reading.feeling.as_ref().map(|f| f.feeling.as_str()),
            Some("happy")
        );
        assert!(
            emotions.values(Some(t0 + 300.0))["happy"] > 0.0,
            "apply_input_feeling must update Emotions preview"
        );
    }
}
