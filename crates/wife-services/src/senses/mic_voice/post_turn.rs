//! Bounded off-hot-path post-turn worker (`emotion2vec+ Large` SER + gated cancellable
//! `Qwen3-ASR` refinement) and prosody/SER label mapping.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};

use anyhow::Result;
use wife_mind::slots::{ProsodyKind, SenseSlotId, SlotValue};

use crate::drivers::wasapi_in::UtteranceProsody;
use crate::models::ser_emotion2vec::EMOTION2VEC_MAX_SAMPLES;
use crate::models::turn_livekit::normalize_turn_lang;
use crate::models::asr_qwen3::{HighAccuracyAsrEngine, Qwen3AsrResult};
use crate::models::traits::{VocalEmotionScore, ASR_SAMPLE_RATE};
use crate::senses::text_sanitize::clean_sensor_line;
use crate::senses::world_state::RefinedUserTranscript;

use super::{MicVoiceCore, MicVoiceSense};

pub(super) struct PostTurnJob {
    generation: u64,
    pcm_16k: Vec<f32>,
    draft_text: String,
    lang: String,
    unsure: bool,
    at: f64,
}

pub(super) struct PostTurnSubmission<'a> {
    pub(super) generation: u64,
    pub(super) samples_16k: &'a [f32],
    pub(super) draft_text: &'a str,
    pub(super) lang: &'a str,
    pub(super) unsure: bool,
    pub(super) at: f64,
}

/// Gate automatic off-hot-path `Qwen3-ASR` refinement strictly to utterances where it adds value:
/// low-confidence/noisy SenseVoice drafts (`unsure == true`) or Chinese utterances where Qwen3-ASR
/// outperforms SenseVoice and applies character/user hotwords. Confident Japanese/English turns
/// never burn background E-core cycles.
fn should_run_qwen3_refinement(unsure: bool, lang: &str) -> bool {
    if unsure {
        return true;
    }
    normalize_turn_lang(lang) == "zh"
}

struct LatestSlotState<T> {
    pending: Option<T>,
    shutdown: bool,
}

impl<T> Default for LatestSlotState<T> {
    fn default() -> Self {
        Self {
            pending: None,
            shutdown: false,
        }
    }
}

/// Capacity-1 latest-wins mailbox for bounded off-hot-path workers (`wife-mic-ser` and
/// `wife-asr-refine`). Guarantees at most one concurrent job and drops stale superseded turns.
pub(super) struct LatestSlotQueue<T> {
    state: StdMutex<LatestSlotState<T>>,
    wake: Condvar,
}

impl<T> LatestSlotQueue<T> {
    pub(super) fn new() -> Self {
        Self {
            state: StdMutex::new(LatestSlotState::default()),
            wake: Condvar::new(),
        }
    }

    pub(super) fn reset(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = false;
            st.pending = None;
        }
    }

    pub(super) fn submit(&self, job: T) {
        if let Ok(mut st) = self.state.lock() {
            if st.shutdown {
                return;
            }
            st.pending = Some(job);
            self.wake.notify_one();
        }
    }

    pub(super) fn recv(&self, running: &AtomicBool) -> Option<T> {
        let mut st = self.state.lock().ok()?;
        loop {
            if st.shutdown || !running.load(Ordering::Acquire) {
                return None;
            }
            if let Some(job) = st.pending.take() {
                return Some(job);
            }
            st = self.wake.wait(st).ok()?;
        }
    }

    pub(super) fn shutdown(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = true;
            st.pending = None;
            self.wake.notify_all();
        }
    }
}

impl MicVoiceCore {
    fn ensure_post_turn_worker(self: &Arc<Self>) {
        if (self.engines.ser.is_none() && self.high_accuracy_asr.read().is_none())
            || !self.running.load(Ordering::Acquire)
        {
            return;
        }
        let mut guard = self.post_turn_worker.lock();
        if guard.is_some() {
            return;
        }
        self.post_turn_queue.reset();
        let core = Arc::clone(self);
        let queue = Arc::clone(&self.post_turn_queue);
        if let Ok(handle) = std::thread::Builder::new()
            .name("wife-post-turn".into())
            .spawn(move || {
                while let Some(job) = queue.recv(&core.running) {
                    let is_cancelled = || {
                        !core.running.load(Ordering::Acquire)
                            || core.utterance_gen.load(Ordering::Acquire) != job.generation
                    };
                    if is_cancelled() {
                        continue;
                    }
                    // 1. Run `emotion2vec+ Large` first, completely uncontended on
                    //    `ECoreThreadPool::global()`, on the bounded 3.0 s salient tail window
                    //    so SER reliably finishes inside `<= 2,000 ms`.
                    if let Some(ref ser) = core.engines.ser {
                        let tail = if job.pcm_16k.len() > EMOTION2VEC_MAX_SAMPLES {
                            &job.pcm_16k[job.pcm_16k.len() - EMOTION2VEC_MAX_SAMPLES..]
                        } else {
                            &job.pcm_16k
                        };
                        if let Ok(score) = ser.recognize_emotion_pcm16k(tail) {
                            if !is_cancelled() {
                                if let Some(pk) = map_ser_to_prosody_kind(&score) {
                                    core.world.set_sense_value(
                                        SenseSlotId::VoiceProsody,
                                        SlotValue::VoiceProsody(pk),
                                        job.at,
                                    );
                                }
                            }
                        }
                    }
                    if is_cancelled() {
                        continue;
                    }
                    // 2. Sequentially run gated `Qwen3-ASR` refinement with cooperative
                    //    mid-decode cancellation so `stop()` and newer turns abort promptly.
                    if job.pcm_16k.len() >= ASR_SAMPLE_RATE / 4
                        && should_run_qwen3_refinement(job.unsure, &job.lang)
                    {
                        if let Some(high_asr) = core.high_accuracy_asr.read().clone() {
                            if let Ok(res) = high_asr.transcribe_high_accuracy_cancellable(
                                &job.pcm_16k,
                                &job.lang,
                                "",
                                &is_cancelled,
                            ) {
                                if !is_cancelled() {
                                    if let Some(refined) = clean_sensor_line(&res.text) {
                                        if !refined.eq_ignore_ascii_case(&job.draft_text) {
                                            core.world.record_refined_asr(RefinedUserTranscript {
                                                generation: job.generation,
                                                draft_text: job.draft_text,
                                                refined_text: refined,
                                                language: res.language,
                                                at: job.at,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            })
        {
            *guard = Some(handle);
        }
    }

    pub(super) fn shutdown_post_turn_worker(&self) {
        self.post_turn_queue.shutdown();
        if let Some(h) = self.post_turn_worker.lock().take() {
            let _ = h.join();
        }
    }

    /// Submits a single bounded latest-wins post-turn job (SER first, then gated cancellable
    /// Qwen3-ASR refinement) on `wife-post-turn` so SER and Qwen3-ASR never contend on
    /// `ECoreThreadPool::global()`.
    pub(super) fn submit_post_turn_work(self: &Arc<Self>, req: PostTurnSubmission<'_>) {
        let has_ser = self.engines.ser.is_some();
        let wants_refine = self.high_accuracy_asr.read().is_some()
            && req.samples_16k.len() >= ASR_SAMPLE_RATE / 4
            && should_run_qwen3_refinement(req.unsure, req.lang);
        if (!has_ser && !wants_refine) || !self.running.load(Ordering::Acquire) {
            return;
        }
        self.ensure_post_turn_worker();
        let pcm = if wants_refine {
            req.samples_16k.to_vec()
        } else if req.samples_16k.len() > EMOTION2VEC_MAX_SAMPLES {
            req.samples_16k[req.samples_16k.len() - EMOTION2VEC_MAX_SAMPLES..].to_vec()
        } else {
            req.samples_16k.to_vec()
        };
        self.post_turn_queue.submit(PostTurnJob {
            generation: req.generation,
            pcm_16k: pcm,
            draft_text: req.draft_text.to_string(),
            lang: req.lang.to_string(),
            unsure: req.unsure,
            at: req.at,
        });
    }
}

impl MicVoiceSense {
    /// Explicit bounded off-hot-path high-accuracy transcription via `Qwen3-ASR-0.6B-ONNX`
    /// (with configured character/user hotwords active). Never runs speculatively or discards results.
    pub fn refine_utterance_high_accuracy(
        &self,
        samples_16k: &[f32],
        lang: &str,
    ) -> Result<Option<Qwen3AsrResult>> {
        let Some(qwen3) = self.core.high_accuracy_asr.read().clone() else {
            return Ok(None);
        };
        if samples_16k.len() < ASR_SAMPLE_RATE / 4 {
            return Ok(None);
        }
        let res = qwen3.transcribe_high_accuracy(samples_16k, lang, "")?;
        Ok(Some(res))
    }

    /// Hot-attaches or replaces the off-hot-path high-accuracy ASR engine (e.g. after onboarding
    /// download completion or runtime model reload).
    pub fn set_high_accuracy_asr(&self, engine: Option<Arc<dyn HighAccuracyAsrEngine>>) {
        *self.core.high_accuracy_asr.write() = engine;
    }

    /// Updates active character/user hotwords on the off-hot-path high-accuracy ASR engine.
    pub fn set_high_accuracy_hotwords(&self, context: &str) {
        if let Some(qwen3) = self.core.high_accuracy_asr.read().clone() {
            qwen3.set_hotwords(context);
        }
    }

    /// Returns the currently configured hotwords string on the high-accuracy ASR engine.
    pub fn high_accuracy_hotwords(&self) -> String {
        self.core
            .high_accuracy_asr
            .read()
            .as_ref()
            .map(|q| q.hotwords())
            .unwrap_or_default()
    }
}

pub(super) fn map_prosody_kind(p: UtteranceProsody) -> ProsodyKind {
    match p {
        UtteranceProsody::WhisperedLow => ProsodyKind::Low,
        UtteranceProsody::LoudRushed => ProsodyKind::Hurried,
        UtteranceProsody::HesitantSlow => ProsodyKind::Tired,
        UtteranceProsody::Normal => ProsodyKind::Calm,
    }
}

/// Maps high-confidence `emotion2vec+ Large` vocal emotion predictions to canonical `ProsodyKind`.
pub fn map_ser_to_prosody_kind(score: &VocalEmotionScore) -> Option<ProsodyKind> {
    if !score.confidence.is_finite() || score.confidence < 0.45 {
        return None;
    }
    match score.label {
        "happy" => Some(ProsodyKind::Happy),
        "sad" => Some(ProsodyKind::Low),
        "angry" | "disgusted" => Some(ProsodyKind::Irritated),
        "fearful" => Some(ProsodyKind::Hurt),
        "surprised" => Some(ProsodyKind::Hurried),
        "neutral" => Some(ProsodyKind::Calm),
        _ => None,
    }
}
