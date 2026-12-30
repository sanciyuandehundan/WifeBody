//! Dual-threshold Voice-Light early turn-endpointing, speculative prefill probes,
//! and acoustic/semantic turn-completion cascade with single-pass ASR caching.

use anyhow::Result;

use crate::models::turn_livekit::{adaptive_eou_silence_ms, AdaptiveEouWindow};
use crate::models::turn_sense::{
    LocalTurn, PcmSpan, TurnPrediction, TurnTrackerConfig, TurnTrackerEvent,
};
use crate::models::traits::ASR_SAMPLE_RATE;

use super::duplex_gate::DuplexVoiceSpec;
use super::{AsrBackend, MicVoiceCore, SpeakerBackend, TurnEndpointBackend};

/// Dual-threshold Voice-Light early turn-endpoint configuration:
/// - Stage 1 (`speculative_silence_secs`, default `0.096` s = 80-100 ms): triggers cancellable
///   speculative prefill (memory recall + context assembly + prompt prefix warmup) with zero DB/epoch mutation.
/// - Stage 2 (`silence_secs`, default `0.192` s = 160-192 ms): confirms end-of-utterance on joint
///   `TurnSense + LiveKit Turn` confidence so clean completed utterances finalize with zero wait.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarlyTurnLaunchConfig {
    pub enabled: bool,
    /// Stage-1 silence pause duration for cancellable speculative prefill (default `0.096` s).
    pub speculative_silence_secs: f32,
    /// Stage-2 silence pause duration for EoU confirmation (default `0.192` s = 6 x 32 ms frames).
    pub silence_secs: f32,
    /// Minimum acoustic `TurnSense` / endpoint confidence required alongside `LiveKit Turn`.
    pub acoustic_confidence: f32,
    /// Minimum `LiveKit Turn` semantic end-of-turn probability required to finalize early.
    pub semantic_confidence: f32,
    /// Strict acoustic-only confidence required when no semantic turn engine is attached.
    pub acoustic_only_confidence: f32,
}

impl Default for EarlyTurnLaunchConfig {
    fn default() -> Self {
        let s = DuplexVoiceSpec::global();
        Self {
            enabled: true,
            speculative_silence_secs: s.speculative_silence_ms as f32 * 0.001,
            silence_secs: s.eou_silence_ms as f32 * 0.001,
            acoustic_confidence: s.early_acoustic_confidence,
            semantic_confidence: s.early_semantic_confidence,
            acoustic_only_confidence: s.early_acoustic_only_confidence,
        }
    }
}

/// Bundled frame input for `EarlyTurnProbeState::step` (<= 5 params, zero adjacent bools).
pub struct EarlyTurnStepInput<'a> {
    pub speaking: bool,
    pub voiced_frame: bool,
    pub allow_probe: bool,
    pub frame_secs: f32,
    pub event: &'a TurnTrackerEvent,
    pub early: &'a EarlyTurnLaunchConfig,
    pub turn: &'a TurnTrackerConfig,
}

/// Two-stage Voice-Light trigger output produced per audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyTurnAction {
    None,
    /// Stage 1 (80-100 ms silence): launch cancellable speculative prefill without committing state.
    SpeculativePrefill { utterance_id: u64 },
    /// User resumed speaking during the speculative window: atomically roll back speculative prefill.
    CancelSpeculative { utterance_id: u64 },
    /// Stage 2 (160-192 ms silence): run joint TurnSense + LiveKit Turn EoU confirmation.
    ConfirmEndOfTurn { utterance_id: u64 },
}

pub(super) struct DualAsrTranscript {
    pub(super) text: String,
    pub(super) alt_hint: String,
    pub(super) unsure: bool,
    pub(super) detected_language: Option<String>,
}

pub(super) struct PreparedTurn {
    pub(super) language: String,
    pub(super) transcript: Option<DualAsrTranscript>,
    pub(super) embedding: Option<Result<(Vec<f32>, f32)>>,
}

pub(super) struct CachedTurn {
    pub(super) snapshot: PcmSpan,
    pub(super) prepared: PreparedTurn,
}

impl CachedTurn {
    pub(super) fn for_audio(self, audio: &PcmSpan) -> Option<PreparedTurn> {
        self.snapshot.same_snapshot(audio).then_some(self.prepared)
    }
}

#[derive(Default)]
pub(super) struct EarlyTurnProbeState {
    pub(super) utterance_id: u64,
    silence_secs: f32,
    speculative_fired_this_pause: bool,
    probed_this_pause: bool,
    effective_eou_secs: Option<f32>,
    cached_speculative: Option<(usize, PreparedTurn)>,
}

impl EarlyTurnProbeState {
    pub(super) fn reset(&mut self) {
        self.silence_secs = 0.0;
        self.speculative_fired_this_pause = false;
        self.probed_this_pause = false;
        self.effective_eou_secs = None;
        self.cached_speculative = None;
    }

    pub(super) fn on_speech_started(&mut self, utterance_id: u64) {
        self.utterance_id = utterance_id;
        self.reset();
    }

    pub(super) fn set_adaptive_eou_secs(&mut self, secs: f32, turn_check_secs: f32) {
        if secs.is_finite() && secs > 0.0 {
            let max_eou = (turn_check_secs - 0.016).max(0.128);
            self.effective_eou_secs = Some(secs.clamp(0.128, max_eou));
        }
    }

    pub(super) fn store_speculative_cache(&mut self, audio_len: usize, prepared: PreparedTurn) {
        self.cached_speculative = Some((audio_len, prepared));
    }

    pub(super) fn take_speculative_cache(&mut self, audio_len: usize) -> Option<PreparedTurn> {
        self.cached_speculative
            .take()
            .filter(|(len, _)| *len == audio_len)
            .map(|(_, prep)| prep)
    }

    pub(super) fn step(&mut self, input: EarlyTurnStepInput<'_>) -> EarlyTurnAction {
        if let TurnTrackerEvent::SpeechStarted { utterance_id } = input.event {
            self.on_speech_started(*utterance_id);
            return EarlyTurnAction::None;
        }
        if matches!(input.event, TurnTrackerEvent::SpeechEnded { .. }) || !input.speaking {
            self.reset();
            return EarlyTurnAction::None;
        }
        if input.voiced_frame {
            let had_speculative = self.speculative_fired_this_pause;
            let utt = self.utterance_id;
            self.reset();
            return if had_speculative {
                EarlyTurnAction::CancelSpeculative { utterance_id: utt }
            } else {
                EarlyTurnAction::None
            };
        }
        self.silence_secs += input.frame_secs;
        let eou_secs = self.effective_eou_secs.unwrap_or(input.early.silence_secs);
        if !input.allow_probe
            || !input.early.enabled
            || eou_secs <= 0.0
            || eou_secs >= input.turn.turn_check_secs
            || matches!(input.event, TurnTrackerEvent::PauseCheckNeeded { .. })
        {
            return EarlyTurnAction::None;
        }
        // Check Stage-2 EoU confirmation FIRST: if silence already crossed `eou_secs`
        // (e.g. TTS suppression just lifted at >= 192 ms), confirm EoU immediately without
        // wasting an extra frame on Stage-1 speculative prefill.
        if !self.probed_this_pause && self.silence_secs >= eou_secs {
            self.speculative_fired_this_pause = true;
            self.probed_this_pause = true;
            return EarlyTurnAction::ConfirmEndOfTurn {
                utterance_id: self.utterance_id,
            };
        }
        let spec_secs = input.early.speculative_silence_secs;
        if !self.speculative_fired_this_pause
            && spec_secs > 0.0
            && spec_secs < eou_secs
            && self.silence_secs >= spec_secs
        {
            self.speculative_fired_this_pause = true;
            return EarlyTurnAction::SpeculativePrefill {
                utterance_id: self.utterance_id,
            };
        }
        EarlyTurnAction::None
    }
}

pub(super) enum EarlyTurnProbeOutcome {
    Finalize {
        prediction: TurnPrediction,
        prepared: Option<PreparedTurn>,
    },
    Hold {
        partial_text: Option<String>,
    },
}

impl MicVoiceCore {
    pub(super) fn quick_tail_asr(&self, cur: &PcmSpan, lang: &str) -> Option<DualAsrTranscript> {
        let samples = cur.samples();
        if samples.len() < ASR_SAMPLE_RATE / 4 {
            return None;
        }
        self.run_dual_asr_span(&samples, Some(cur), lang, None)
            .ok()
            .flatten()
    }

    /// Run independent local inference on one snapshot. External ASR and
    /// the semantic turn policy retain their original conditional routing.
    pub(super) fn evaluate_turn_endpoint_with_cache(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
    ) -> Option<(TurnPrediction, Option<CachedTurn>)> {
        let lang = self.current_asr_language();
        let complete_thr = self.tuning.turn.complete_confidence;
        let incomplete_thr = self.tuning.turn.incomplete_confidence;
        let mut prepared = None;
        let mut base = match self.engines.endpoint.as_ref() {
            Some(TurnEndpointBackend::TurnSense(ts)) => {
                if let (
                    Some(AsrBackend::SenseVoice(speech)),
                    Some(SpeakerBackend::CamPlusPlus(speaker)),
                ) = (&self.engines.asr, &self.engines.speaker)
                {
                    let local = ts
                        .analyze_turn(LocalTurn {
                            previous: prev,
                            audio: cur,
                            speech,
                            speaker,
                            language: &lang,
                            min_voiced: self.tuning.speaker.min_voiced_secs,
                            incomplete_confidence: incomplete_thr,
                        })
                        .ok()?;
                    if local.prediction.label == "invalid"
                        || (local.prediction.label == "incomplete"
                            && local.prediction.confidence() >= incomplete_thr)
                    {
                        return Some((local.prediction, None));
                    }
                    let transcript = self
                        .run_dual_asr_span(&cur.samples(), Some(cur), &lang, Some(local.speech))
                        .ok()
                        .flatten();
                    prepared = Some(PreparedTurn {
                        language: lang.clone(),
                        transcript,
                        embedding: Some(local.speaker),
                    });
                    local.prediction
                } else {
                    ts.predict_spans(prev, cur).ok()?
                }
            }
            Some(TurnEndpointBackend::Generic(ep)) => {
                let p = ep.completion_probability(&cur.samples()).ok()?.clamp(0.0, 1.0);
                let label = if p >= 0.5 { "complete" } else { "incomplete" };
                TurnPrediction {
                    label,
                    probs: [p, 1.0 - p, 0.0],
                }
            }
            None => return None,
        };

        let decided = base.label == "invalid"
            || (base.label == "complete" && base.confidence() >= complete_thr)
            || (base.label == "incomplete" && base.confidence() >= incomplete_thr);
        if !decided && cur.len() >= ASR_SAMPLE_RATE / 4 {
            if let Some(sem) = &self.engines.semantic_turn {
                if prepared.is_none() {
                    prepared = self.quick_tail_asr(cur, &lang).map(|transcript| PreparedTurn {
                        language: lang.clone(),
                        transcript: Some(transcript),
                        embedding: None,
                    });
                }
                if let Some(asr) = prepared.as_ref().and_then(|p| p.transcript.as_ref()) {
                    let effective_lang = asr
                        .detected_language
                        .as_deref()
                        .filter(|l| !l.is_empty())
                        .unwrap_or(&lang);
                    if let Ok((prob, true)) =
                        sem.semantic_completion_probability(&asr.text, effective_lang)
                    {
                        let promoted = prob.clamp(complete_thr, 1.0);
                        base = TurnPrediction {
                            label: "complete",
                            probs: [promoted, (1.0 - promoted).max(0.0), 0.0],
                        };
                    }
                }
            }
        }
        Some((
            base,
            prepared.map(|prepared| CachedTurn {
                snapshot: cur.clone(),
                prepared,
            }),
        ))
    }

    #[cfg(test)]
    pub(super) fn evaluate_turn_endpoint(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
    ) -> Option<TurnPrediction> {
        self.evaluate_turn_endpoint_with_cache(prev, cur)
            .map(|(pred, _)| pred)
    }

    /// Stage-1 speculative prefill probe fired at `~80-100 ms` silence pause: runs a lightweight
    /// non-invalid check + tail ASR so `ContinuousMind` can speculatively warm up memory recall
    /// and prompt context without writing DB or mutating epoch state, and computes an adaptive
    /// Stage-2 EoU window via `adaptive_eou_silence_ms`.
    pub(super) fn evaluate_speculative_prefill_probe(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
    ) -> Option<(PreparedTurn, Option<f32>)> {
        if cur.len() < ASR_SAMPLE_RATE / 4 {
            return None;
        }
        let lang = self.current_asr_language();
        let mut acoustic_prob: Option<f32> = None;
        let prepared = match self.engines.endpoint.as_ref() {
            Some(TurnEndpointBackend::TurnSense(ts)) => {
                if let (
                    Some(AsrBackend::SenseVoice(speech)),
                    Some(SpeakerBackend::CamPlusPlus(speaker)),
                ) = (&self.engines.asr, &self.engines.speaker)
                {
                    let local = ts
                        .analyze_turn(LocalTurn {
                            previous: prev,
                            audio: cur,
                            speech,
                            speaker,
                            language: &lang,
                            min_voiced: self.tuning.speaker.min_voiced_secs,
                            incomplete_confidence: self.tuning.turn.incomplete_confidence,
                        })
                        .ok()?;
                    if local.prediction.label == "invalid" {
                        return None;
                    }
                    acoustic_prob = Some(local.prediction.probs[0]);
                    let transcript = self
                        .run_dual_asr_span(&cur.samples(), Some(cur), &lang, Some(local.speech))
                        .ok()
                        .flatten();
                    PreparedTurn {
                        language: lang.clone(),
                        transcript,
                        embedding: Some(local.speaker),
                    }
                } else {
                    if let Ok(pred) = ts.predict_spans(prev, cur) {
                        if pred.label == "invalid" {
                            return None;
                        }
                        acoustic_prob = Some(pred.probs[0]);
                    }
                    let transcript = self.quick_tail_asr(cur, &lang)?;
                    PreparedTurn {
                        language: lang.clone(),
                        transcript: Some(transcript),
                        embedding: None,
                    }
                }
            }
            Some(TurnEndpointBackend::Generic(ep)) => {
                if let Ok(p) = ep.completion_probability(&cur.samples()) {
                    if p.is_finite() {
                        acoustic_prob = Some(p.clamp(0.0, 1.0));
                    }
                }
                let transcript = self.quick_tail_asr(cur, &lang)?;
                PreparedTurn {
                    language: lang.clone(),
                    transcript: Some(transcript),
                    embedding: None,
                }
            }
            None => {
                let transcript = self.quick_tail_asr(cur, &lang)?;
                PreparedTurn {
                    language: lang.clone(),
                    transcript: Some(transcript),
                    embedding: None,
                }
            }
        };

        let adaptive_secs = acoustic_prob.map(|a_prob| {
            let semantic_prob = self.engines.semantic_turn.as_ref().and_then(|sem| {
                let asr = prepared.transcript.as_ref()?;
                let eff_lang = asr
                    .detected_language
                    .as_deref()
                    .filter(|l| !l.is_empty())
                    .unwrap_or(&lang);
                sem.semantic_completion_probability(&asr.text, eff_lang)
                    .ok()
                    .map(|(p, _)| p)
            });
            let spec = DuplexVoiceSpec::global();
            let ms = adaptive_eou_silence_ms(
                a_prob,
                semantic_prob,
                AdaptiveEouWindow {
                    min_ms: spec.adaptive_eou_min_ms,
                    nominal_ms: (self.tuning.early_launch.silence_secs * 1000.0).round() as u32,
                    max_ms: spec.adaptive_eou_max_ms,
                },
            );
            ms as f32 * 0.001
        });
        Some((prepared, adaptive_secs))
    }

    /// High-confidence early turn probe evaluated at `~160-192 ms` silence pause.
    /// Finalizes early ONLY when joint `TurnSense + LiveKit Turn` confidence crosses the strict
    /// early-launch thresholds (or strict acoustic-only confidence when LiveKit is absent).
    /// Reuses any Stage-1 speculative `PreparedTurn` when audio length matches.
    #[cfg(test)]
    pub(super) fn evaluate_early_turn_probe(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
    ) -> EarlyTurnProbeOutcome {
        self.evaluate_early_turn_probe_with_cache(prev, cur, None)
    }

    pub(super) fn evaluate_early_turn_probe_with_cache(
        &self,
        prev: &PcmSpan,
        cur: &PcmSpan,
        cached: Option<PreparedTurn>,
    ) -> EarlyTurnProbeOutcome {
        if cur.len() < ASR_SAMPLE_RATE / 4 {
            return EarlyTurnProbeOutcome::Hold { partial_text: None };
        }
        let early = self.tuning.early_launch;
        let complete_thr = self.tuning.turn.complete_confidence;
        let incomplete_thr = self.tuning.turn.incomplete_confidence;
        let lang = self.current_asr_language();

        let mut prepared: Option<PreparedTurn> = cached.filter(|p| p.language == lang);
        let base = match self.engines.endpoint.as_ref() {
            Some(TurnEndpointBackend::TurnSense(ts)) => {
                if prepared.is_none() {
                    if let (
                        Some(AsrBackend::SenseVoice(speech)),
                        Some(SpeakerBackend::CamPlusPlus(speaker)),
                    ) = (&self.engines.asr, &self.engines.speaker)
                    {
                        let Ok(local) = ts.analyze_turn(LocalTurn {
                            previous: prev,
                            audio: cur,
                            speech,
                            speaker,
                            language: &lang,
                            min_voiced: self.tuning.speaker.min_voiced_secs,
                            incomplete_confidence: incomplete_thr,
                        }) else {
                            return EarlyTurnProbeOutcome::Hold { partial_text: None };
                        };
                        if local.prediction.label == "invalid"
                            || (local.prediction.label == "incomplete"
                                && local.prediction.confidence() >= incomplete_thr)
                        {
                            return EarlyTurnProbeOutcome::Hold { partial_text: None };
                        }
                        let transcript = self
                            .run_dual_asr_span(&cur.samples(), Some(cur), &lang, Some(local.speech))
                            .ok()
                            .flatten();
                        prepared = Some(PreparedTurn {
                            language: lang.clone(),
                            transcript,
                            embedding: Some(local.speaker),
                        });
                        local.prediction
                    } else {
                        let Ok(pred) = ts.predict_spans(prev, cur) else {
                            return EarlyTurnProbeOutcome::Hold { partial_text: None };
                        };
                        pred
                    }
                } else {
                    let Ok(pred) = ts.predict_spans(prev, cur) else {
                        return EarlyTurnProbeOutcome::Hold { partial_text: None };
                    };
                    pred
                }
            }
            Some(TurnEndpointBackend::Generic(ep)) => {
                let Ok(raw_p) = ep.completion_probability(&cur.samples()) else {
                    return EarlyTurnProbeOutcome::Hold { partial_text: None };
                };
                let p = raw_p.clamp(0.0, 1.0);
                let label = if p >= 0.5 { "complete" } else { "incomplete" };
                TurnPrediction {
                    label,
                    probs: [p, 1.0 - p, 0.0],
                }
            }
            None => {
                return EarlyTurnProbeOutcome::Hold { partial_text: None };
            }
        };

        let partial_text = |p: &Option<PreparedTurn>| {
            p.as_ref()
                .and_then(|pt| pt.transcript.as_ref())
                .map(|t| t.text.clone())
        };

        if base.label != "complete" {
            return EarlyTurnProbeOutcome::Hold {
                partial_text: partial_text(&prepared),
            };
        }

        let early_defaults = EarlyTurnLaunchConfig::default();
        let acoustic_conf = if early.acoustic_confidence.is_finite() {
            early.acoustic_confidence
        } else {
            early_defaults.acoustic_confidence
        };
        let semantic_conf = if early.semantic_confidence.is_finite() {
            early.semantic_confidence
        } else {
            early_defaults.semantic_confidence
        };
        let acoustic_only_conf = if early.acoustic_only_confidence.is_finite() {
            early.acoustic_only_confidence
        } else {
            early_defaults.acoustic_only_confidence
        };
        if let Some(sem) = &self.engines.semantic_turn {
            let acoustic_gate = acoustic_conf.max(complete_thr);
            if !(base.confidence() >= acoustic_gate) {
                return EarlyTurnProbeOutcome::Hold {
                    partial_text: partial_text(&prepared),
                };
            }
            if prepared.is_none() {
                prepared = self.quick_tail_asr(cur, &lang).map(|transcript| PreparedTurn {
                    language: lang.clone(),
                    transcript: Some(transcript),
                    embedding: None,
                });
            }
            if let Some(asr) = prepared.as_ref().and_then(|p| p.transcript.as_ref()) {
                let effective_lang = asr
                    .detected_language
                    .as_deref()
                    .filter(|l| !l.is_empty())
                    .unwrap_or(&lang);
                if let Ok((sem_prob, true)) =
                    sem.semantic_completion_probability(&asr.text, effective_lang)
                {
                    if sem_prob.is_finite() && sem_prob >= semantic_conf {
                        let joint = base.confidence().min(sem_prob).max(complete_thr).clamp(0.0, 1.0);
                        return EarlyTurnProbeOutcome::Finalize {
                            prediction: TurnPrediction {
                                label: "complete",
                                probs: [joint, (1.0 - joint).max(0.0), 0.0],
                            },
                            prepared,
                        };
                    }
                }
            }
            EarlyTurnProbeOutcome::Hold {
                partial_text: partial_text(&prepared),
            }
        } else {
            let acoustic_only_gate = acoustic_only_conf.max(complete_thr);
            if base.confidence() >= acoustic_only_gate {
                EarlyTurnProbeOutcome::Finalize {
                    prediction: base,
                    prepared,
                }
            } else {
                EarlyTurnProbeOutcome::Hold {
                    partial_text: partial_text(&prepared),
                }
            }
        }
    }
}
