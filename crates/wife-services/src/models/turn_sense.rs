//! Layer 0 (`models/turn_sense`): Pure-CPU ONNX `TurnSense v1.1` acoustic endpoint classifier
//! and `StreamingTurnTracker` state machine (0 VRAM).

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Result};
use wife_core::config::WifeConfig;
use wife_core::cpu_topology::CpuLane;
use wife_infer::onnx_simd::{NativeOnnxSession, OnnxInput};

use crate::models::asr_sensevoice::{SenseVoiceOrt, SenseVoiceResult};
use crate::models::audio_dsp::{trim_voice, CmvnStats, KaldiFbankExtractor};
use crate::models::speaker_campplus::CamPlusPlusOrt;
use crate::models::traits::{TurnEndpointEngine, ASR_SAMPLE_RATE};

/// Maximum utterance tail inspected by TurnSense (last 8 s).
pub const TURNSENSE_MAX_SAMPLES: usize = 8 * ASR_SAMPLE_RATE;

#[derive(Debug, Clone, PartialEq)]
pub struct TurnPrediction {
    pub label: &'static str, // "complete" | "incomplete" | "invalid"
    pub probs: [f32; 3],
}

impl TurnPrediction {
    pub fn confidence(&self) -> f32 {
        match self.label {
            "complete" => self.probs[0],
            "incomplete" => self.probs[1],
            _ => self.probs[2],
        }
    }
}

/// In-process CPU TurnSense 1.1 semantic endpoint classifier (`turnsense-v1.1/model_int8.onnx`, 0 VRAM).
pub struct TurnSenseOrt {
    sess: NativeOnnxSession,
    cmvn: CmvnStats,
    fbank: KaldiFbankExtractor,
}

pub(crate) struct LocalTurn<'a> {
    pub previous: &'a PcmSpan,
    pub audio: &'a PcmSpan,
    pub speech: &'a SenseVoiceOrt,
    pub speaker: &'a CamPlusPlusOrt,
    pub language: &'a str,
    pub min_voiced: f32,
    pub incomplete_confidence: f32,
}

pub(crate) struct TurnReadout {
    pub prediction: TurnPrediction,
    pub speech: Result<SenseVoiceResult>,
    pub speaker: Result<(Vec<f32>, f32)>,
}

impl TurnSenseOrt {
    /// Each local graph borrows the same immutable clip. Only the caller
    /// decides whether to verify, publish or discard these results.
    pub(crate) fn analyze_turn(&self, turn: LocalTurn<'_>) -> Result<TurnReadout> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let samples = turn.audio.samples();
        let discard = AtomicBool::new(false);
        let cancelled = || discard.load(Ordering::Acquire);
        std::thread::scope(|scope| {
            let speaker = scope.spawn(|| {
                let (trimmed, voiced) = trim_voice(&samples, ASR_SAMPLE_RATE)?;
                turn.speaker.extract_trimmed(&trimmed, voiced, turn.min_voiced, &cancelled)
            });
            // Populate the utterance's stable raw frames once before both
            // consumers request their separately normalized LFR features.
            if samples.len() <= TURNSENSE_MAX_SAMPLES {
                turn.audio.raw_features(&self.fbank, &samples, &cancelled);
            }
            let speech = scope.spawn(|| {
                turn.speech.transcribe_span(&samples, turn.language, true, Some(turn.audio), &cancelled)
            });
            let prediction = self.predict_spans(turn.previous, turn.audio);
            let rejected = prediction.as_ref().map_or(true, |p| {
                p.label == "invalid" || (p.label == "incomplete" && p.confidence() >= turn.incomplete_confidence)
            });
            if rejected { discard.store(true, Ordering::Release); }
            Ok(TurnReadout {
                prediction: prediction?,
                speech: speech.join().expect("speech worker panicked"),
                speaker: speaker.join().expect("speaker worker panicked"),
            })
        })
    }

    pub fn load(
        model_path: impl AsRef<Path>,
        mvn_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let sess = crate::models::load_onnx_session(model_path, CpuLane::Realtime, 4)?;
        let cmvn = CmvnStats::from_am_mvn(mvn_path)?;
        Ok(Self {
            sess,
            cmvn,
            fbank: KaldiFbankExtractor::default(),
        })
    }

    /// Evaluates normalized float32 16 kHz PCM (last 8 s).
    pub fn predict(&self, pcm_f32: &[f32]) -> Result<TurnPrediction> {
        let tail = if pcm_f32.len() > TURNSENSE_MAX_SAMPLES {
            &pcm_f32[pcm_f32.len() - TURNSENSE_MAX_SAMPLES..]
        } else {
            pcm_f32
        };
        let (n_frames, raw_fb) = self.fbank.compute_fbank(tail);
        self.predict_from_fbank(n_frames, &raw_fb)
    }

    /// Evaluates raw int16 16 kHz PCM (last 8 s) with zero scaling drift.
    pub fn predict_i16(&self, pcm_i16: &[i16]) -> Result<TurnPrediction> {
        let tail = if pcm_i16.len() > TURNSENSE_MAX_SAMPLES {
            &pcm_i16[pcm_i16.len() - TURNSENSE_MAX_SAMPLES..]
        } else {
            pcm_i16
        };
        let (n_frames, raw_fb) = self.fbank.compute_fbank_i16(tail);
        self.predict_from_fbank(n_frames, &raw_fb)
    }

    /// Two-stage pause judgement: if the current utterance alone
    /// is uncertain and recent context exists, re-checks with `previous_pcm + current_pcm`.
    pub fn predict_with_context(
        &self,
        previous_pcm: &[f32],
        current_pcm: &[f32],
    ) -> Result<TurnPrediction> {
        let current = &current_pcm[current_pcm.len().saturating_sub(TURNSENSE_MAX_SAMPLES)..];
        let (_, raw) = self.fbank.compute_fbank(current);
        self.predict_context_features(previous_pcm, current, &raw)
    }

    pub fn predict_spans(&self, previous: &PcmSpan, current: &PcmSpan) -> Result<TurnPrediction> {
        if current.len > TURNSENSE_MAX_SAMPLES {
            return self.predict(&current.tail(TURNSENSE_MAX_SAMPLES));
        }
        let pcm = current.samples();
        let raw = current.raw_features(&self.fbank, &pcm, &|| false);
        let prefix = previous.tail(TURNSENSE_MAX_SAMPLES - pcm.len());
        self.predict_context_features(&prefix, &pcm, &raw)
    }

    fn predict_context_features(
        &self, previous_pcm: &[f32], current: &[f32], raw: &[f32],
    ) -> Result<TurnPrediction> {
        let first = self.predict_from_fbank(raw.len() / self.fbank.n_mels, raw)?;
        if previous_pcm.is_empty()
            || first.label == "invalid"
            || (first.label == "complete" && first.confidence() >= 0.65)
            || (first.label == "incomplete" && first.confidence() >= 0.90)
        {
            return Ok(first);
        }
        let prefix = &previous_pcm[previous_pcm.len().saturating_sub(TURNSENSE_MAX_SAMPLES - current.len())..];
        if prefix.is_empty() {
            return Ok(first);
        }
        let (frames, combined) = self.fbank.with_context(prefix, current, raw);
        let second = self.predict_from_fbank(frames, &combined)?;
        if (second.label == "complete" && second.confidence() >= 0.80)
            || (second.label == "incomplete" && second.confidence() >= 0.90)
        {
            return Ok(second);
        }
        Ok(first)
    }

    fn predict_from_fbank(&self, n_frames: usize, raw_fb: &[f32]) -> Result<TurnPrediction> {
        if n_frames == 0 {
            return Ok(TurnPrediction {
                label: "invalid",
                probs: [0.0, 0.0, 1.0],
            });
        }
        let (t_lfr, mut feats) = self.fbank.apply_lfr(raw_fb, n_frames, 7, 6);
        self.cmvn.apply_in_place(&mut feats);
        let lengths = [t_lfr as i64];
        let f_shape = [1i64, t_lfr as i64, 560];
        let l_shape = [1i64];
        let outs = self.sess.run_f32_outputs(
            &[
                OnnxInput::SharedF32 {
                    name: "feats",
                    data: Arc::new(feats),
                    shape: &f_shape,
                },
                OnnxInput::I64 {
                    name: "feat_lengths",
                    data: &lengths,
                    shape: &l_shape,
                },
            ],
            &["logits"],
        )?;
        let raw = &outs[0];
        if raw.len() < 3 {
            bail!("unexpected TurnSense output len {}", raw.len());
        }
        Ok(decode_turn_probs([raw[0], raw[1], raw[2]]))
    }
}

fn decode_turn_probs(raw: [f32; 3]) -> TurnPrediction {
    // TurnSense v1.1 ONNX exports already-softmaxed probabilities (`sum ~= 1.0`).
    // Handle both probability outputs and raw logit exports cleanly.
    let sum = raw[0] + raw[1] + raw[2];
    let already_probs =
        raw.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)) && (sum - 1.0).abs() < 0.02;
    let probs = if already_probs && sum > 1e-6 {
        [raw[0] / sum, raw[1] / sum, raw[2] / sum]
    } else {
        let m = raw[0].max(raw[1]).max(raw[2]);
        let e0 = (raw[0] - m).exp();
        let e1 = (raw[1] - m).exp();
        let e2 = (raw[2] - m).exp();
        let s = (e0 + e1 + e2).max(1e-12);
        [e0 / s, e1 / s, e2 / s]
    };
    let labels = ["complete", "incomplete", "invalid"];
    let best_idx = if probs[1] > probs[0] && probs[1] >= probs[2] {
        1
    } else if probs[2] > probs[0] && probs[2] > probs[1] {
        2
    } else {
        0
    };
    TurnPrediction {
        label: labels[best_idx],
        probs,
    }
}

/// Structured output parsed from SenseVoiceSmall CTC decoding (`<|zh|><|HAPPY|><|Speech|>...`).

#[derive(Debug, Clone)]
pub struct TurnTrackerConfig {
    pub vad_strong: f32,
    pub vad_start: f32,
    pub vad_continue: f32,
    pub onset_frames: usize,
    pub pre_roll_frames: usize,
    pub pause_prepare_secs: f32,
    pub turn_check_secs: f32,
    pub silence_secs: f32,
    pub midsentence_hold_secs: f32,
    pub max_utterance_secs: f32,
    pub partial_stride_samples: usize,
    pub complete_confidence: f32,
    pub incomplete_confidence: f32,
    pub invalid_confidence: f32,
}

impl Default for TurnTrackerConfig {
    fn default() -> Self {
        Self {
            vad_strong: 0.50,
            vad_start: 0.35,
            vad_continue: 0.25,
            onset_frames: 2,
            pre_roll_frames: 8, // ~256 ms
            pause_prepare_secs: 0.16,
            turn_check_secs: 0.45,
            silence_secs: 1.0,
            midsentence_hold_secs: 0.8,
            max_utterance_secs: 30.0,
            partial_stride_samples: 10 * 960, // 600 ms
            complete_confidence: 0.65,
            incomplete_confidence: 0.90,
            invalid_confidence: 0.70,
        }
    }
}

impl TurnTrackerConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        let pause_prepare_secs = (cfg.get_f64("asr_pause_prepare_secs", d.pause_prepare_secs as f64) as f32)
            .clamp(0.06, 0.80);
        let turn_check_secs = (cfg.get_f64("asr_turn_check_secs", d.turn_check_secs as f64) as f32)
            .clamp(pause_prepare_secs + 0.06, 2.0);
        let silence_secs = (cfg.get_f64("asr_silence_secs", d.silence_secs as f64) as f32)
            .clamp(turn_check_secs + 0.10, 4.0);
        let midsentence_hold_secs = (cfg.get_f64("asr_midsentence_hold_secs", d.midsentence_hold_secs as f64) as f32)
            .clamp(0.20, 3.0);
        let max_utterance_secs = (cfg.get_f64("asr_max_utterance_secs", d.max_utterance_secs as f64) as f32)
            .clamp(5.0, 120.0);
        let partial_stride_ms = (cfg.get_u64("asr_partial_stride_ms", 600) as usize).clamp(160, 2000);
        Self {
            vad_strong: (cfg.get_f64("asr_vad_strong", d.vad_strong as f64) as f32).clamp(0.20, 0.95),
            vad_start: (cfg.get_f64("asr_vad_start", d.vad_start as f64) as f32).clamp(0.10, 0.90),
            vad_continue: (cfg.get_f64("asr_vad_continue", d.vad_continue as f64) as f32).clamp(0.05, 0.85),
            onset_frames: (cfg.get_u64("asr_vad_onset_frames", d.onset_frames as u64) as usize).clamp(1, 10),
            pre_roll_frames: (cfg.get_u64("asr_vad_pre_roll_frames", d.pre_roll_frames as u64) as usize).clamp(0, 24),
            pause_prepare_secs,
            turn_check_secs,
            silence_secs,
            midsentence_hold_secs,
            max_utterance_secs,
            partial_stride_samples: (ASR_SAMPLE_RATE * partial_stride_ms) / 1000,
            complete_confidence: (cfg.get_f64("asr_turn_complete_conf", d.complete_confidence as f64) as f32)
                .clamp(0.40, 0.98),
            incomplete_confidence: (cfg.get_f64("asr_turn_incomplete_conf", d.incomplete_confidence as f64) as f32)
                .clamp(0.50, 0.99),
            invalid_confidence: (cfg.get_f64("asr_turn_invalid_conf", d.invalid_confidence as f64) as f32)
                .clamp(0.45, 0.99),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointReason {
    TurnComplete,
    TurnInvalid,
    Silence,
    MaxDuration,
    ManualStop,
}

/// Snapshots share complete PCM blocks. Only the consumer that actually runs
/// inference needs contiguous input. Feature history belongs to one utterance.
#[derive(Debug, Clone, Default)]
pub struct PcmSpan {
    blocks: Vec<Arc<Vec<f32>>>,
    len: usize,
    features: Arc<parking_lot::Mutex<Arc<Vec<f32>>>>,
}

impl PartialEq for PcmSpan {
    fn eq(&self, other: &Self) -> bool {
        self.blocks == other.blocks
    }
}

impl From<Vec<f32>> for PcmSpan {
    fn from(samples: Vec<f32>) -> Self {
        Self { len: samples.len(), blocks: vec![Arc::new(samples)], ..Default::default() }
    }
}

impl PcmSpan {
    fn append(&mut self, samples: &[f32]) {
        if let Some(last) = self.blocks.last_mut().and_then(Arc::get_mut) {
            last.extend_from_slice(samples);
        } else {
            self.blocks.push(Arc::new(samples.to_vec()));
        }
        self.len += samples.len();
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn same_snapshot(&self, other: &Self) -> bool {
        self.len == other.len && self.blocks.len() == other.blocks.len()
            && self.blocks.iter().zip(&other.blocks).all(|(a, b)| Arc::ptr_eq(a, b))
    }

    pub fn samples(&self) -> std::borrow::Cow<'_, [f32]> {
        if let [block] = self.blocks.as_slice() {
            return std::borrow::Cow::Borrowed(block.as_slice());
        }
        std::borrow::Cow::Owned(self.tail(self.len))
    }

    pub(crate) fn tail(&self, count: usize) -> Vec<f32> {
        let mut start = self.len.saturating_sub(count);
        let mut samples = Vec::with_capacity(self.len - start);
        for block in &self.blocks {
            if start < block.len() {
                samples.extend_from_slice(&block[start..]);
            }
            start = start.saturating_sub(block.len());
        }
        samples
    }

    // Kaldi raw frames depend only on their own 400 samples. Recompute LFR
    // and CMVN because the former pads its right boundary on every extension.
    pub(crate) fn raw_features(
        &self, fbank: &KaldiFbankExtractor, pcm: &[f32], cancelled: &dyn Fn() -> bool,
    ) -> Arc<Vec<f32>> {
        let cached = self.features.lock().clone();
        let frames = pcm.len().checked_sub(fbank.frame_len).map_or(0, |n| n / fbank.frame_shift + 1);
        let ready = cached.len() / fbank.n_mels;
        if ready == frames {
            return cached;
        }
        if ready > frames {
            return Arc::new(cached[..frames * fbank.n_mels].to_vec());
        }
        let mut raw = Vec::with_capacity(frames * fbank.n_mels);
        raw.extend_from_slice(&cached);
        fbank.append_fbank(&pcm[ready * fbank.frame_shift..], fbank.sample_scale,
            &mut fbank.new_scratch(), &mut raw, cancelled);
        // Cancellation only cuts between frames, so the finished portion
        // remains reusable even if this request will not publish a transcript.
        let raw = Arc::new(raw);
        let mut slot = self.features.lock();
        if slot.len() < raw.len() {
            *slot = raw.clone();
        }
        raw
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TurnTrackerEvent {
    None,
    SpeechStarted { utterance_id: u64 },
    PartialReady { utterance_id: u64, audio: PcmSpan },
    PausePrepare { utterance_id: u64, audio: PcmSpan },
    PauseCheckNeeded { utterance_id: u64, audio: PcmSpan },
    SpeechEnded {
        utterance_id: u64,
        reason: EndpointReason,
        audio: PcmSpan,
    },
}

pub struct StreamingTurnTracker {
    cfg: TurnTrackerConfig,
    utterance_id: u64,
    speaking: bool,
    onset: usize,
    last_frame_voiced: bool,
    silence_secs: f32,
    hold_secs: f32,
    pause_prepared: bool,
    turn_checked: bool,
    last_partial_len: usize,
    pre_roll: VecDeque<Vec<f32>>,
    speech: PcmSpan,
    previous_utterance: PcmSpan,
}

impl StreamingTurnTracker {
    pub fn new(cfg: TurnTrackerConfig) -> Self {
        Self {
            cfg,
            utterance_id: 0,
            speaking: false,
            onset: 0,
            last_frame_voiced: false,
            silence_secs: 0.0,
            hold_secs: 0.0,
            pause_prepared: false,
            turn_checked: false,
            last_partial_len: 0,
            pre_roll: VecDeque::new(),
            speech: PcmSpan::default(),
            previous_utterance: PcmSpan::default(),
        }
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    pub fn last_frame_voiced(&self) -> bool {
        self.last_frame_voiced
    }

    pub fn previous_utterance(&self) -> &PcmSpan {
        &self.previous_utterance
    }

    pub fn utterance_len(&self) -> usize {
        self.speech.len
    }

    pub fn utterance_tail(&self, count: usize) -> Vec<f32> {
        self.speech.tail(count)
    }

    /// Feeds one 512-sample (32 ms) chunk alongside its VAD speech probability and SNR gate flag.
    pub fn push_frame(
        &mut self,
        chunk: &[f32],
        vad_prob: f32,
        soft_gate_ok: bool,
    ) -> TurnTrackerEvent {
        let frame_secs = chunk.len() as f32 / ASR_SAMPLE_RATE as f32;
        let strong = vad_prob >= self.cfg.vad_strong;
        let soft = soft_gate_ok && vad_prob >= self.cfg.vad_start;
        self.last_frame_voiced = strong || soft || (self.speaking && vad_prob >= self.cfg.vad_continue);

        if !self.speaking {
            self.onset = if strong {
                self.cfg.onset_frames
            } else if soft {
                self.onset + 1
            } else {
                0
            };
            if self.onset < self.cfg.onset_frames {
                if self.cfg.pre_roll_frames != 0 {
                    let mut frame = if self.pre_roll.len() == self.cfg.pre_roll_frames {
                        self.pre_roll.pop_front().expect("full pre-roll")
                    } else {
                        Vec::with_capacity(chunk.len())
                    };
                    frame.clear();
                    frame.extend_from_slice(chunk);
                    self.pre_roll.push_back(frame);
                }
                return TurnTrackerEvent::None;
            }
            self.utterance_id += 1;
            self.speaking = true;
            self.onset = 0;
            self.silence_secs = 0.0;
            self.hold_secs = 0.0;
            self.pause_prepared = false;
            self.turn_checked = false;
            self.last_partial_len = 0;
            while let Some(pre) = self.pre_roll.pop_front() {
                self.speech.append(&pre);
            }
            self.speech.append(chunk);
            return TurnTrackerEvent::SpeechStarted {
                utterance_id: self.utterance_id,
            };
        }

        self.speech.append(chunk);

        if self.last_frame_voiced {
            self.silence_secs = 0.0;
            self.hold_secs = 0.0;
            self.pause_prepared = false;
            self.turn_checked = false;
            if self.speech.len - self.last_partial_len >= self.cfg.partial_stride_samples {
                self.last_partial_len = self.speech.len;
                return TurnTrackerEvent::PartialReady {
                    utterance_id: self.utterance_id,
                    audio: self.speech.clone(),
                };
            }
        } else {
            self.silence_secs += frame_secs;
            if !self.pause_prepared
                && self.cfg.pause_prepare_secs > 0.0
                && self.cfg.pause_prepare_secs < self.cfg.turn_check_secs
                && self.silence_secs >= self.cfg.pause_prepare_secs
            {
                self.pause_prepared = true;
                return TurnTrackerEvent::PausePrepare {
                    utterance_id: self.utterance_id,
                    audio: self.speech.clone(),
                };
            }
            if !self.turn_checked && self.silence_secs >= self.cfg.turn_check_secs {
                self.turn_checked = true;
                return TurnTrackerEvent::PauseCheckNeeded {
                    utterance_id: self.utterance_id,
                    audio: self.speech.clone(),
                };
            }
            if self.silence_secs >= self.cfg.silence_secs + self.hold_secs {
                return self.finish(EndpointReason::Silence);
            }
        }

        if self.speech.len as f32 / ASR_SAMPLE_RATE as f32 >= self.cfg.max_utterance_secs {
            return self.finish(EndpointReason::MaxDuration);
        }

        TurnTrackerEvent::None
    }

    /// Applies a `TurnSenseOrt` prediction obtained after `PauseCheckNeeded`.
    pub fn apply_turn_prediction(&mut self, pred: &TurnPrediction) -> TurnTrackerEvent {
        if !self.speaking {
            return TurnTrackerEvent::None;
        }
        if pred.label == "complete" && pred.confidence() >= self.cfg.complete_confidence {
            return self.finish(EndpointReason::TurnComplete);
        }
        if pred.label == "invalid" && pred.confidence() >= self.cfg.invalid_confidence {
            return self.finish(EndpointReason::TurnInvalid);
        }
        if pred.label == "incomplete" && pred.confidence() >= self.cfg.incomplete_confidence {
            self.hold_secs = self.cfg.midsentence_hold_secs;
        }
        TurnTrackerEvent::None
    }

    pub fn stop_utterance(&mut self) -> TurnTrackerEvent {
        if !self.speaking {
            self.pre_roll.clear();
            return TurnTrackerEvent::None;
        }
        self.finish(EndpointReason::ManualStop)
    }

    fn finish(&mut self, reason: EndpointReason) -> TurnTrackerEvent {
        let audio = std::mem::take(&mut self.speech);
        self.previous_utterance = if audio.len > TURNSENSE_MAX_SAMPLES {
            PcmSpan::from(audio.tail(TURNSENSE_MAX_SAMPLES))
        } else {
            audio.clone()
        };
        self.speaking = false;
        self.onset = 0;
        self.silence_secs = 0.0;
        self.hold_secs = 0.0;
        self.pause_prepared = false;
        self.turn_checked = false;
        self.last_partial_len = 0;
        TurnTrackerEvent::SpeechEnded {
            utterance_id: self.utterance_id,
            reason,
            audio,
        }
    }
}

impl TurnEndpointEngine for TurnSenseOrt {
    fn completion_probability(&self, samples_16k: &[f32]) -> Result<f32> {
        Ok(self.predict(samples_16k)?.probs.first().copied().unwrap_or(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use crate::models::audio_dsp::load_wav_mono_16k_f32;
    use crate::models::speaker_campplus::{valid_embedding, VoiceprintExtractor};
    use crate::models::vad_firered::{FIRERED_VAD_CONTEXT_SAMPLES, VAD_CHUNK_SAMPLES};
    use crate::models::SpeechModels;
    use std::path::PathBuf;

    #[test]
    fn voicehost_spans_share_only_stable_raw_frames() {
        let fbank = KaldiFbankExtractor::default();
        let pcm: Vec<_> = (0..7103).map(|i| ((i * 37 % 97) as f32 - 48.0) / 48.0).collect();
        let mut audio = PcmSpan::from(pcm[..1024].to_vec());
        let partial = audio.clone();
        let first = partial.raw_features(&fbank, &partial.samples(), &|| false);
        audio.append(&pcm[1024..]);
        assert!(Arc::ptr_eq(&audio.blocks[0], &partial.blocks[0]));
        assert_eq!(partial.samples().as_ref(), &pcm[..1024]);
        assert_eq!(audio.tail(6500), pcm[603..]);
        let cancelled = audio.raw_features(&fbank, &audio.samples(), &|| true);
        assert_eq!(cancelled, first);
        let extended = audio.raw_features(&fbank, &audio.samples(), &|| false);
        assert_eq!(first.as_slice(), &extended[..first.len()]);
        assert_eq!(*extended, fbank.compute_fbank(&pcm).1);
        for offset in [159, 160, 512, 2560] {
            let current = &pcm[offset..];
            let raw = fbank.compute_fbank(current).1;
            let (frames, combined) = fbank.with_context(&pcm[..offset], current, &raw);
            assert_eq!(frames * 80, extended.len());
            assert_eq!(combined, *extended);
        }
    }


    #[test]
    fn turn_tracker_fires_pause_prepare_and_fast_rejects_turn_invalid() {
        let cfg = TurnTrackerConfig {
            pause_prepare_secs: 0.16,
            turn_check_secs: 0.45,
            silence_secs: 1.0,
            ..TurnTrackerConfig::default()
        };
        let mut tracker = StreamingTurnTracker::new(cfg);
        let frame = [0.1f32; 512];
        assert!(matches!(
            tracker.push_frame(&frame, 0.80, true),
            TurnTrackerEvent::SpeechStarted { utterance_id: 1 }
        ));
        // 5 silent frames (160 ms) should fire PausePrepare before turn_check_secs (450 ms).
        let mut saw_prepare = false;
        let mut saw_check = false;
        for _ in 0..16 {
            match tracker.push_frame(&frame, 0.05, false) {
                TurnTrackerEvent::PausePrepare { utterance_id: 1, .. } => {
                    assert!(!saw_check, "PausePrepare must precede PauseCheckNeeded");
                    saw_prepare = true;
                }
                TurnTrackerEvent::PauseCheckNeeded { utterance_id: 1, .. } => {
                    saw_check = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_prepare, "expected PausePrepare at pause_prepare_secs");
        assert!(saw_check, "expected PauseCheckNeeded at turn_check_secs");

        // TurnSense `invalid` prediction immediately ends utterance with EndpointReason::TurnInvalid.
        let invalid = TurnPrediction {
            label: "invalid",
            probs: [0.05, 0.10, 0.85],
        };
        assert!(matches!(
            tracker.apply_turn_prediction(&invalid),
            TurnTrackerEvent::SpeechEnded {
                utterance_id: 1,
                reason: EndpointReason::TurnInvalid,
                ..
            }
        ));
        assert!(!tracker.is_speaking());
    }


    #[test]
    fn test_turn_tracker_complete_and_incomplete_transitions() {
        let mut tracker = StreamingTurnTracker::new(TurnTrackerConfig::default());
        let chunk = vec![0.1f32; VAD_CHUNK_SAMPLES];
        // Two onset frames trigger SpeechStarted
        assert_eq!(tracker.push_frame(&chunk, 0.40, true), TurnTrackerEvent::None);
        assert!(matches!(
            tracker.push_frame(&chunk, 0.42, true),
            TurnTrackerEvent::SpeechStarted { utterance_id: 1 }
        ));
        assert!(tracker.is_speaking());

        // Feed silence frames until PauseCheckNeeded (~0.45s = 15 frames of 32ms)
        let mut pause_seen = false;
        for _ in 0..16 {
            if matches!(
                tracker.push_frame(&chunk, 0.05, false),
                TurnTrackerEvent::PauseCheckNeeded { .. }
            ) {
                pause_seen = true;
                break;
            }
        }
        assert!(pause_seen);

        // Confident incomplete extends hold, then confident complete ends immediately
        let pred_inc = decode_turn_probs([0.05, 0.92, 0.03]);
        assert_eq!(pred_inc.label, "incomplete");
        assert_eq!(tracker.apply_turn_prediction(&pred_inc), TurnTrackerEvent::None);
        assert!(tracker.is_speaking());

        let pred_done = decode_turn_probs([0.88, 0.08, 0.04]);
        assert_eq!(pred_done.label, "complete");
        assert!(matches!(
            tracker.apply_turn_prediction(&pred_done),
            TurnTrackerEvent::SpeechEnded {
                reason: EndpointReason::TurnComplete,
                ..
            }
        ));
        assert!(!tracker.is_speaking());
    }

    /// Measure the final streaming VAD chunk and the full feature, turn,
    /// speaker and CTC passes. LiveKit is timed separately because the
    /// live tracker requests it only for ambiguous acoustic endpoints.
    #[test]
    #[ignore = "requires WIFE_BODY_MODELS_DIR and WIFE_SPEECH_TEST_WAV"]
    fn real_speech_finalization_latency_and_parity() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("WIFE_BODY_MODELS_DIR").context("model root")?);
        let wave = PathBuf::from(std::env::var_os("WIFE_SPEECH_TEST_WAV").context("speech WAV")?);
        let pcm = load_wav_mono_16k_f32(&wave)?;
        anyhow::ensure!(pcm.len() >= FIRERED_VAD_CONTEXT_SAMPLES, "speech fixture too short");
        let models = SpeechModels::default();
        let workspace = wife_core::TestWorkspace::new("speech_finalization");
        models.set_overlays(vec![root]);
        let paths = models.paths(&workspace.path());
        let mut vad = models.vad_instance(&paths)?;
        let turn = models.turnsense(&paths)?;
        let speaker = models.speaker(&paths)?;
        let sv = models.sensevoice(&paths)?;
        let semantic = models.livekit_turn(&paths)?;
        let mut expected = None;
        let mut serial = Vec::new();
        let mut parallel = Vec::new();
        for trial in 0..6 {
            let span = PcmSpan::from(pcm.clone());
            let tail = &pcm[pcm.len() - FIRERED_VAD_CONTEXT_SAMPLES..];
            let (prefix, last) = tail.split_at(tail.len() - VAD_CHUNK_SAMPLES);
            vad.reset();
            for chunk in prefix.chunks_exact(VAD_CHUNK_SAMPLES) {
                vad.process_chunk_512(chunk)?;
            }
            let clock = std::time::Instant::now();
            let ms = || clock.elapsed().as_secs_f64() * 1e3;
            let prob = vad.process_chunk_512(last)?;
            let vad_end = ms();
            let prediction = turn.predict_spans(&PcmSpan::default(), &span)?;
            let turn_end = ms();
            let (embedding, voiced) = speaker.extract_embedding(&pcm, 0.2)?;
            let speaker_end = ms();
            let transcript = sv.transcribe_span(&pcm, "ja", true, Some(&span), &|| false)?;
            let asr_end = ms();
            let decision = semantic.predict(&transcript.text, "ja")?;
            let semantic_end = ms();
            assert!(!transcript.text.is_empty());
            assert!(prob.is_finite() && decision.probability.is_finite());
            assert!(valid_embedding(&embedding));
            let output = (prob.to_bits(), prediction.probs.map(f32::to_bits), voiced.to_bits(),
                embedding.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                transcript, decision.probability.to_bits());
            assert_eq!(&output, expected.get_or_insert_with(|| output.clone()));
            let fresh = PcmSpan::from(pcm.clone());
            vad.reset();
            for chunk in prefix.chunks_exact(VAD_CHUNK_SAMPLES) {
                vad.process_chunk_512(chunk)?;
            }
            let start = std::time::Instant::now();
            let final_vad = vad.process_chunk_512(last)?;
            let result = turn.analyze_turn(LocalTurn {
                previous: &PcmSpan::default(), audio: &fresh, speech: &sv, speaker: &speaker,
                language: "ja", min_voiced: 0.2,
                incomplete_confidence: TurnTrackerConfig::default().incomplete_confidence,
            })?;
            let concurrent = start.elapsed().as_secs_f64() * 1e3;
            let text = result.speech?;
            let (embedding, voiced) = result.speaker?;
            let semantic_result = semantic.predict(&text.text, "ja")?;
            let with_semantic = start.elapsed().as_secs_f64() * 1e3;
            assert_eq!(output, (final_vad.to_bits(), result.prediction.probs.map(f32::to_bits),
                voiced.to_bits(), embedding.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                text, semantic_result.probability.to_bits()));
            if trial != 0 {
                serial.push(asr_end);
                parallel.push(concurrent);
            }
            println!("[TURN] trial={trial} samples={} vad_ms={vad_end:.2} turn_ms={:.2} speaker_ms={:.2} asr_ms={:.2} serial_ms={asr_end:.2} serial_semantic_ms={semantic_end:.2} concurrent_ms={concurrent:.2} concurrent_semantic_ms={with_semantic:.2}",
                pcm.len(), turn_end - vad_end, speaker_end - turn_end, asr_end - speaker_end);
        }
        serial.sort_by(f64::total_cmp);
        parallel.sort_by(f64::total_cmp);
        println!("[TURN] serial_median_ms={:.2} parallel_median_ms={:.2}",
            serial[serial.len() / 2], parallel[parallel.len() / 2]);
        Ok(())
    }

}
