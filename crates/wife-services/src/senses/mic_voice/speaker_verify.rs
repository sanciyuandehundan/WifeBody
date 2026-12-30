//! Voiceprint enrollment handle, per-channel speaker verification, adaptive threshold
//! calibration, and barge-in tail verification for desktop and phone audio paths.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use wife_mind::slots::{AmbientSoundKind, SenseSlotId, SlotValue};

use crate::models::audio_dsp::trim_voice;
use crate::models::speaker_campplus::{
    AutoCollectProbe, SpeakerVerifier, VoiceprintCondition, VoiceprintExtractor,
    VOICEPRINT_ENROLLMENT_PROMPTS,
};
use crate::models::traits::{ServicesSpec, ASR_SAMPLE_RATE};
use crate::senses::world_state::SensoryPulse;

use super::{mic_unix_now, MicAmbientPacket, MicVoiceCore, MicVoiceSense, SpeakerBackend};

/// Minimum seconds after any non-master voice rejection before `solo_confirmed` can become true.
const SOLO_CONFIRM_QUIET_SECS: f64 = 180.0;

/// Pending voiceprint enrollment request submitted by UI / `VoiceInputController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceprintEnrollRequest {
    Manual,
    Slot {
        slot_index: usize,
        condition: VoiceprintCondition,
    },
}

/// Outcome of the most recent voiceprint enrollment attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceprintEnrollOutcome {
    pub ok: bool,
    pub templates_count: usize,
    pub message: String,
    pub at: f64,
}

/// Shared voiceprint enrollment handle consumed directly by `MicVoiceSense`'s live capture worker
/// and exposed to `VoiceInputController` in `bootstrap.rs`.
pub struct VoiceprintEnrollmentHandle {
    pending: Mutex<Option<VoiceprintEnrollRequest>>,
    last_outcome: Mutex<Option<VoiceprintEnrollOutcome>>,
    speaker_dir: PathBuf,
}

impl VoiceprintEnrollmentHandle {
    pub fn new(speaker_dir: PathBuf) -> Self {
        Self {
            pending: Mutex::new(None),
            last_outcome: Mutex::new(None),
            speaker_dir,
        }
    }

    pub fn speaker_dir(&self) -> &Path {
        &self.speaker_dir
    }

    pub fn request_manual(&self) {
        *self.pending.lock() = Some(VoiceprintEnrollRequest::Manual);
    }

    pub fn request_slot(&self, slot_index: usize, condition: VoiceprintCondition) {
        *self.pending.lock() = Some(VoiceprintEnrollRequest::Slot {
            slot_index,
            condition,
        });
    }

    pub fn has_pending(&self) -> bool {
        self.pending.lock().is_some()
    }

    pub fn take_pending(&self) -> Option<VoiceprintEnrollRequest> {
        self.pending.lock().take()
    }

    pub fn set_outcome(&self, outcome: VoiceprintEnrollOutcome) {
        *self.last_outcome.lock() = Some(outcome);
    }

    pub fn last_outcome(&self) -> Option<VoiceprintEnrollOutcome> {
        self.last_outcome.lock().clone()
    }

    pub fn clear_templates(&self) -> Result<usize> {
        if !self.speaker_dir.is_dir() {
            return Ok(0);
        }
        let mut removed = 0usize;
        for entry in std::fs::read_dir(&self.speaker_dir)?.flatten() {
            let p = entry.path();
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy"))
                && std::fs::remove_file(&p).is_ok()
            {
                removed += 1;
            }
        }
        Ok(removed)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VoiceChannel {
    Desktop,
    Phone,
}

pub(super) struct SpeakerVerifyRequest<'a> {
    pub(super) samples_16k: &'a [f32],
    pub(super) embedding: Option<Result<(Vec<f32>, f32)>>,
    pub(super) channel: VoiceChannel,
    pub(super) voiceprint_required: bool,
    pub(super) at: f64,
}

impl MicVoiceCore {
    pub(super) fn has_any_speaker_embedder(&self) -> bool {
        self.engines.speaker.is_some()
    }

    pub(super) fn extract_embedding(&self, samples_16k: &[f32]) -> Result<(Vec<f32>, f32)> {
        let min_voiced = self.tuning.speaker.min_voiced_secs;
        match self.engines.speaker.as_ref() {
            Some(SpeakerBackend::CamPlusPlus(spk)) => {
                spk.extract_embedding(samples_16k, min_voiced)
            }
            Some(SpeakerBackend::Generic(spk)) => {
                let emb = spk.embed_speaker(samples_16k)?;
                let voiced = trim_voice(samples_16k, ASR_SAMPLE_RATE)
                    .map(|(_, v)| v)
                    .unwrap_or(samples_16k.len() as f32 / ASR_SAMPLE_RATE as f32);
                Ok((emb, voiced))
            }
            None => bail!("speaker embedder unavailable"),
        }
    }

    pub(super) fn handle_enrollment_request(
        &self,
        req: VoiceprintEnrollRequest,
        samples_16k: &[f32],
        at: f64,
    ) {
        let dir = self.enrollment.speaker_dir();
        let slot_index = match req {
            VoiceprintEnrollRequest::Manual => None,
            VoiceprintEnrollRequest::Slot { slot_index, .. } => Some(slot_index),
        };
        let res = (|| -> Result<usize> {
            let (emb, _voiced) = self.extract_embedding(samples_16k)?;
            let mut verifier = self.desktop_verifier.lock();
            match req {
                VoiceprintEnrollRequest::Manual => {
                    let _ = verifier.enroll_embedding(dir, "master", &emb)?;
                }
                VoiceprintEnrollRequest::Slot {
                    slot_index,
                    condition,
                } => {
                    let _ = verifier.enroll_multi_condition_slot(dir, slot_index, condition, &emb)?;
                    let _ = verifier.rebuild_multi_condition_clusters(dir)?;
                }
            }
            Ok(verifier.prototypes.len())
        })();
        match res {
            Ok(count) => {
                self.enrollment.set_outcome(VoiceprintEnrollOutcome {
                    ok: true,
                    templates_count: count,
                    message: "voiceprint_enrolled".into(),
                    at,
                });
                self.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
                    slot_index,
                    sample_count: count,
                    ok: true,
                    at,
                });
            }
            Err(e) => {
                let count = self.desktop_verifier.lock().prototypes.len();
                self.enrollment.set_outcome(VoiceprintEnrollOutcome {
                    ok: false,
                    templates_count: count,
                    message: format!("voiceprint_enroll_failed: {e}"),
                    at,
                });
                self.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
                    slot_index,
                    sample_count: count,
                    ok: false,
                    at,
                });
            }
        }
    }

    /// Determine from live single-speaker and privacy context whether the user is confirmed solo
    /// (no visual/audio third-person presence, no background voices, no recent other-speaker
    /// rejection, and at least one confirmed master utterance).
    pub(super) fn is_solo_confirmed(&self, at: f64) -> bool {
        if self.world.third_person_present(at) {
            self.consecutive_master_turns.store(0, Ordering::Release);
            return false;
        }
        if matches!(
            self.world.get_sense_value(SenseSlotId::AmbientSound, at),
            Some(SlotValue::AmbientSounds(list)) if list.contains(&AmbientSoundKind::Voices)
        ) {
            return false;
        }
        if self
            .last_other_speaker_at
            .lock()
            .is_some_and(|t| at - t < SOLO_CONFIRM_QUIET_SECS)
        {
            return false;
        }
        self.consecutive_master_turns.load(Ordering::Acquire) >= 1
    }

    pub(super) fn verify_speaker_channel(&self, req: SpeakerVerifyRequest<'_>) -> bool {
        if !self.has_any_speaker_embedder() {
            return true;
        }
        let is_phone = req.channel == VoiceChannel::Phone;
        let verifier_lock = if is_phone {
            &self.phone_verifier
        } else {
            &self.desktop_verifier
        };
        let has_templates = !verifier_lock.lock().prototypes.is_empty();
        if !has_templates {
            return true;
        }
        let Ok((emb, voiced_secs)) = req
            .embedding
            .unwrap_or_else(|| self.extract_embedding(req.samples_16k))
        else {
            return !req.voiceprint_required;
        };

        if !is_phone {
            if let Some(ref sink) = self.ambient_sink {
                sink(MicAmbientPacket::SpeakerEmbedding {
                    embedding: emb.clone(),
                    voiced_secs,
                    at: req.at,
                });
            }
        }

        let calibrator_lock = if is_phone {
            &self.phone_calibrator
        } else {
            &self.desktop_calibrator
        };
        let threshold = calibrator_lock.lock().threshold();
        let detail = verifier_lock
            .lock()
            .verify_with_recent_detailed(&emb, voiced_secs, threshold, req.at);

        self.world.emit_pulse(SensoryPulse::SpeakerChanged {
            role: if detail.accepted {
                "master".into()
            } else {
                "other".into()
            },
            similarity: detail.similarity,
            is_master: detail.accepted,
            at: req.at,
        });

        if detail.accepted {
            self.consecutive_master_turns.fetch_add(1, Ordering::AcqRel);
            let _ = calibrator_lock
                .lock()
                .record_verified_similarity(detail.similarity);

            // Auto-collect diverse high-confidence embeddings within spec cooldown & cap.
            let spec = &ServicesSpec::global().mic_voice;
            let speaker_dir = if is_phone {
                self.paths.phone_speaker_dir.as_deref()
            } else {
                self.paths.speaker_dir.as_deref()
            };
            if let Some(dir) = speaker_dir {
                let solo_confirmed = self.is_solo_confirmed(req.at);
                let mut last_at = self.last_auto_vp_collect_at.lock();
                if req.at - *last_at >= spec.auto_vp_collect_cooldown_secs {
                    let mut v = verifier_lock.lock();
                    let probe = AutoCollectProbe {
                        probe: &emb,
                        voiced_secs,
                        accepted: detail.accepted,
                        sim: detail.similarity,
                        source: detail.source,
                        solo_confirmed,
                        threshold,
                    };
                    if v.should_auto_collect(&probe)
                        && v.auto_collect_embedding(
                            dir,
                            &emb,
                            req.at.max(0.0) as u64,
                            spec.max_auto_voiceprints,
                        )
                        .is_ok()
                    {
                        *last_at = req.at;
                    }
                }
            }
            return true;
        }

        self.consecutive_master_turns.store(0, Ordering::Release);
        *self.last_other_speaker_at.lock() = Some(req.at);
        !req.voiceprint_required
    }

    pub(super) fn verify_barge_in_tail(&self, tail_samples: &[f32], at: f64) -> bool {
        if !self.has_any_speaker_embedder() {
            return false;
        }
        let mut verifier = self.desktop_verifier.lock();
        if verifier.prototypes.is_empty() {
            return false;
        }
        let Ok((emb, voiced)) = self.extract_embedding(tail_samples) else {
            return false;
        };
        let threshold = self.desktop_calibrator.lock().threshold();
        let detail = verifier.verify_with_recent_detailed(&emb, voiced, threshold, at);
        detail.accepted
    }

    pub(super) fn verify_phone_barge_in_tail(&self, tail_samples: &[f32], at: f64) -> bool {
        if !self.has_any_speaker_embedder() {
            return false;
        }
        let mut verifier = self.phone_verifier.lock();
        if verifier.prototypes.is_empty() {
            return false;
        }
        let Ok((emb, voiced)) = self.extract_embedding(tail_samples) else {
            return false;
        };
        let threshold = self.phone_calibrator.lock().threshold();
        let detail = verifier.verify_with_recent_detailed(&emb, voiced, threshold, at);
        detail.accepted
    }
}

impl MicVoiceSense {
    pub fn enrollment_handle(&self) -> Arc<VoiceprintEnrollmentHandle> {
        Arc::clone(&self.core.enrollment)
    }

    pub fn desktop_speaker_threshold(&self) -> f32 {
        self.core.desktop_calibrator.lock().threshold()
    }

    pub fn phone_speaker_threshold(&self) -> f32 {
        self.core.phone_calibrator.lock().threshold()
    }

    pub fn reload_voiceprints(&self) -> Result<()> {
        if let Some(ref dir) = self.core.paths.speaker_dir {
            let loaded = SpeakerVerifier::load_dir(dir)?.with_config(self.core.tuning.speaker);
            *self.core.desktop_verifier.lock() = loaded;
        }
        if let Some(ref dir) = self.core.paths.phone_speaker_dir {
            let loaded = SpeakerVerifier::load_dir(dir)?.with_config(self.core.tuning.speaker);
            *self.core.phone_verifier.lock() = loaded;
        }
        Ok(())
    }

    /// Enroll a mobile uplink voiceprint sample into `phone_speaker_dir` and reload the phone verifier.
    pub fn enroll_mobile_voiceprint_pcm(
        &self,
        pcm_16k: &[f32],
        slot_index: Option<usize>,
    ) -> Result<usize> {
        let dir = self
            .core
            .paths
            .phone_speaker_dir
            .as_deref()
            .context("phone_speaker_dir not configured")?;
        let (emb, _voiced) = self.core.extract_embedding(pcm_16k)?;
        let mut verifier = self.core.phone_verifier.lock();
        let used_slot = if let Some(slot) = slot_index {
            let cond = VoiceprintCondition::from_slot_index(slot);
            let _ = verifier.enroll_multi_condition_slot(dir, slot, cond, &emb)?;
            let _ = verifier.rebuild_multi_condition_clusters(dir)?;
            Some(slot)
        } else {
            let next_slot = verifier.prototypes.len() % VOICEPRINT_ENROLLMENT_PROMPTS;
            let cond = VoiceprintCondition::from_slot_index(next_slot);
            let _ = verifier.enroll_multi_condition_slot(dir, next_slot, cond, &emb)?;
            let _ = verifier.rebuild_multi_condition_clusters(dir)?;
            Some(next_slot)
        };
        let count = verifier.prototypes.len();
        drop(verifier);
        self.core.world.emit_pulse(SensoryPulse::VoiceprintEnrolled {
            slot_index: used_slot,
            sample_count: count,
            ok: true,
            at: mic_unix_now(),
        });
        Ok(count)
    }

    pub fn phone_voiceprint_count(&self) -> usize {
        self.core.phone_verifier.lock().prototypes.len()
    }

    pub fn clear_phone_voiceprints(&self) -> Result<usize> {
        let mut removed = 0usize;
        if let Some(ref dir) = self.core.paths.phone_speaker_dir {
            if dir.is_dir() {
                for entry in std::fs::read_dir(dir)?.flatten() {
                    let p = entry.path();
                    if p.is_file() && std::fs::remove_file(&p).is_ok() {
                        removed += 1;
                    }
                }
            }
        }
        self.core.phone_verifier.lock().prototypes.clear();
        Ok(removed)
    }

    pub fn has_speaker_embedder(&self) -> bool {
        self.core.has_any_speaker_embedder()
    }
}
