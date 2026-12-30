//! Unit tests for `senses::mic_voice`: turn-endpoint cascade, SER / Qwen3-ASR post-turn
//! workers, early turn-endpointing, backchannel soft-ducking, barge-in probes, enrollment,
//! desktop capture loop, and mobile uplink streaming.

use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use parking_lot::{Mutex, RwLock};
use wife_mind::brain::TurnRoute;
use wife_mind::slots::{ProsodyKind, SenseSlotId, SlotValue};

use crate::drivers::wasapi_in::{
    AudioCaptureSource, MockAudioSource, PHONE_SPEAKER_THRESHOLD_STATE_FILE,
    SPEAKER_THRESHOLD_STATE_FILE,
};
use crate::models::speaker_campplus::VoiceprintCondition;
use crate::models::turn_sense::{
    EndpointReason, PcmSpan, StreamingTurnTracker, TurnPrediction, TurnTrackerConfig,
    TurnTrackerEvent,
};
use crate::models::asr_qwen3::{HighAccuracyAsrEngine, Qwen3AsrResult};
use crate::models::traits::{
    AsrEngine, CapabilityHealth, SemanticTurnEngine, SpeakerEmbedder, SpeechEmotionRecognizer,
    TurnEndpointEngine, VadEngine, VocalEmotionScore, ASR_SAMPLE_RATE,
};
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::SenseSocket;

use super::early_turn::{EarlyTurnProbeOutcome, EarlyTurnProbeState};
use super::post_turn::PostTurnSubmission;
use super::*;

mod cascade_and_ser_tests {
    use super::*;

    struct MockEndpoint(f32);
    impl TurnEndpointEngine for MockEndpoint {
        fn completion_probability(&self, _samples_16k: &[f32]) -> Result<f32> {
            Ok(self.0)
        }
    }

    struct MockAsr(&'static str);
    impl AsrEngine for MockAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
            Ok(self.0.to_string())
        }
    }

    struct MockSemanticTurn(f32, bool);
    impl SemanticTurnEngine for MockSemanticTurn {
        fn semantic_completion_probability(&self, _text: &str, _lang: &str) -> Result<(f32, bool)> {
            Ok((self.0, self.1))
        }
    }

    #[test]
    fn turnsense_uncertain_cascades_to_livekit_semantic_confirmation() {
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            world,
            MicVoiceEngines {
                endpoint: Some(TurnEndpointBackend::Generic(Arc::new(MockEndpoint(0.35)))),
                semantic_turn: Some(Arc::new(MockSemanticTurn(0.92, true))),
                asr: Some(AsrBackend::Generic(Arc::new(MockAsr(
                    "What time is dinner?",
                )))),
                ..Default::default()
            },
        );
        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.1f32; ASR_SAMPLE_RATE / 2]);
        let pred = sense
            .core
            .evaluate_turn_endpoint(&prev, &cur)
            .expect("cascade prediction");
        assert_eq!(pred.label, "complete");
        assert!(pred.confidence() >= sense.core.tuning.turn.complete_confidence);
    }

    #[test]
    fn emotion2vec_mapping_covers_canonical_emotions_and_respects_threshold() {
        let low_conf = VocalEmotionScore {
            label: "happy",
            confidence: 0.30,
            scores: [0.0; 9],
        };
        assert_eq!(map_ser_to_prosody_kind(&low_conf), None);

        let happy = VocalEmotionScore {
            label: "happy",
            confidence: 0.88,
            scores: [0.0; 9],
        };
        assert_eq!(map_ser_to_prosody_kind(&happy), Some(ProsodyKind::Happy));

        let angry = VocalEmotionScore {
            label: "angry",
            confidence: 0.72,
            scores: [0.0; 9],
        };
        assert_eq!(map_ser_to_prosody_kind(&angry), Some(ProsodyKind::Irritated));
    }

    #[test]
    fn high_confidence_incomplete_never_cascades_to_livekit_override() {
        let semantic_calls = Arc::new(AtomicUsize::new(0));
        struct CountingSemantic(Arc<AtomicUsize>);
        impl SemanticTurnEngine for CountingSemantic {
            fn semantic_completion_probability(&self, _text: &str, _lang: &str) -> Result<(f32, bool)> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok((0.99, true))
            }
        }
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            world,
            MicVoiceEngines {
                // p=0.05 -> incomplete confidence 0.95 >= 0.90 (high confidence incomplete)
                endpoint: Some(TurnEndpointBackend::Generic(Arc::new(MockEndpoint(0.05)))),
                semantic_turn: Some(Arc::new(CountingSemantic(Arc::clone(&semantic_calls)))),
                asr: Some(AsrBackend::Generic(Arc::new(MockAsr(
                    "I was going to say",
                )))),
                ..Default::default()
            },
        );
        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.1f32; ASR_SAMPLE_RATE / 2]);
        let pred = sense
            .core
            .evaluate_turn_endpoint(&prev, &cur)
            .expect("prediction");
        assert_eq!(pred.label, "incomplete");
        assert_eq!(
            semantic_calls.load(Ordering::SeqCst),
            0,
            "high-confidence incomplete must NOT invoke LiveKit semantic override"
        );
    }

    #[test]
    fn cached_turn_asr_prevents_duplicate_asr_pass_on_finalization() {
        let asr_calls = Arc::new(AtomicUsize::new(0));
        struct CountingAsr(Arc<AtomicUsize>);
        impl AsrEngine for CountingAsr {
            fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok("hello there".into())
            }
        }
        let world = Arc::new(LiveWorld::new());
        let sense = MicVoiceSense::new(
            Arc::clone(&world),
            MicVoiceEngines {
                endpoint: Some(TurnEndpointBackend::Generic(Arc::new(MockEndpoint(0.35)))),
                semantic_turn: Some(Arc::new(MockSemanticTurn(0.92, true))),
                asr: Some(AsrBackend::Generic(Arc::new(CountingAsr(Arc::clone(
                    &asr_calls,
                ))))),
                ..Default::default()
            },
        );
        let prev = PcmSpan::default();
        let cur = PcmSpan::from(vec![0.15f32; ASR_SAMPLE_RATE / 2]);
        let (pred, cached) = sense
            .core
            .evaluate_turn_endpoint_with_cache(&prev, &cur)
            .expect("cascade with cache");
        assert_eq!(pred.label, "complete");
        let cached = cached.expect("expected cached turn ASR transcript");
        let other = PcmSpan::from(vec![0.15f32; cur.len()]);
        assert!(!cached.snapshot.same_snapshot(&other));
        assert!(cached.snapshot.same_snapshot(&cur));
        assert_eq!(asr_calls.load(Ordering::SeqCst), 1);

        // Finalizing with the cached transcript MUST NOT run ASR a second time.
        sense.core.handle_finalized_desktop_utterance(
            &cur,
            cached.for_audio(&cur),
            &[],
            100.0,
            None,
        );
        assert_eq!(
            asr_calls.load(Ordering::SeqCst),
            1,
            "finalization must reuse cached turn ASR instead of running ASR twice"
        );
    }

    #[test]
    fn eou_hot_path_ser_populates_voice_prosody_before_user_voice_pulse_fires() {
        struct AngrySer;
        impl SpeechEmotionRecognizer for AngrySer {
            fn recognize_emotion_pcm16k(&self, _samples_16k: &[f32]) -> Result<VocalEmotionScore> {
                Ok(VocalEmotionScore {
                    label: "angry",
                    confidence: 0.95,
                    scores: [0.0; 9],
                })
            }
        }
        let world = Arc::new(LiveWorld::new());
        let mut rx = world.subscribe();
        let sense = MicVoiceSense::new(
            Arc::clone(&world),
            MicVoiceEngines {
                asr: Some(AsrBackend::Generic(Arc::new(MockAsr("check now")))),
                ser: Some(Arc::new(AngrySer)),
                ..Default::default()
            },
        );
        let pcm = vec![0.15f32; ASR_SAMPLE_RATE / 2];
        let span = PcmSpan::from(pcm);
        sense
            .core
            .handle_finalized_desktop_utterance(&span, None, &[], 10.0, None);

        // SER must already be stored in VoiceProsody BEFORE the current turn's UserVoice pulse is consumed!
        assert_eq!(
            world.get_sense_value(SenseSlotId::VoiceProsody, 10.1),
            Some(SlotValue::VoiceProsody(ProsodyKind::Irritated))
        );
        let mut saw_voice = false;
        while let Ok(p) = rx.try_recv() {
            if let SensoryPulse::UserVoice { text, .. } = p {
                assert_eq!(text, "check now");
                saw_voice = true;
            }
        }
        assert!(saw_voice, "expected UserVoice pulse after hot-path SER");
        sense.stop();
    }

    #[test]
    fn bounded_asr_refine_worker_delivers_refined_text_and_drops_stale_generations() {
        struct MockHighAccAsr {
            hotwords: RwLock<String>,
            entered: Arc<AtomicBool>,
            aborted: Arc<AtomicBool>,
            calls: Arc<AtomicUsize>,
            hold_until_cancelled: Arc<AtomicBool>,
            next_text: RwLock<String>,
        }
        impl HighAccuracyAsrEngine for MockHighAccAsr {
            fn transcribe_high_accuracy_cancellable(
                &self,
                _pcm_16k: &[f32],
                _lang: &str,
                _hotwords: &str,
                cancelled: &dyn Fn() -> bool,
            ) -> Result<Qwen3AsrResult> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.entered.store(true, Ordering::Release);
                if self.hold_until_cancelled.load(Ordering::Acquire) {
                    let dl = std::time::Instant::now() + Duration::from_secs(2);
                    while std::time::Instant::now() < dl {
                        if cancelled() {
                            self.aborted.store(true, Ordering::Release);
                            bail!("cancelled mid-decode");
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                Ok(Qwen3AsrResult {
                    language: Some("Chinese".into()),
                    text: self.next_text.read().clone(),
                    tokens_generated: 4,
                })
            }
            fn set_hotwords(&self, context: &str) {
                *self.hotwords.write() = context.trim().to_string();
            }
            fn hotwords(&self) -> String {
                self.hotwords.read().clone()
            }
        }

        let entered = Arc::new(AtomicBool::new(false));
        let aborted = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let hold_until_cancelled = Arc::new(AtomicBool::new(false));
        let mock = Arc::new(MockHighAccAsr {
            hotwords: RwLock::new("Alice, Bob".into()),
            entered: Arc::clone(&entered),
            aborted: Arc::clone(&aborted),
            calls: Arc::clone(&calls),
            hold_until_cancelled: Arc::clone(&hold_until_cancelled),
            next_text: RwLock::new("Alice brought warm tea".into()),
        });
        let world = Arc::new(LiveWorld::new());
        let mut rx = world.subscribe();
        let sense = MicVoiceSense::new(
            Arc::clone(&world),
            MicVoiceEngines {
                high_accuracy_asr: Some(Arc::clone(&mock) as Arc<dyn HighAccuracyAsrEngine>),
                ..Default::default()
            },
        );
        let pcm = vec![0.1f32; ASR_SAMPLE_RATE / 2];

        // 0. Confident Japanese turn (unsure=false) MUST NOT waste CPU invoking Qwen3-ASR.
        let gen0 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "konnichiwa".into(),
            alt_hint: String::new(),
            unsure: false,
            prosody: None,
            ser_prosody: None,
            route: TurnRoute::default(),
            at: 19.0,
        });
        sense.core.submit_post_turn_work(PostTurnSubmission {
            generation: gen0,
            samples_16k: &pcm,
            draft_text: "konnichiwa",
            lang: "ja",
            unsure: false,
            at: 19.0,
        });
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "confident Japanese turn must not invoke Qwen3-ASR"
        );

        // 1. Chinese or unsure turn delivers differing refined transcript into LiveWorld + RefinedAsr pulse.
        let gen1 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "Alist brought warm tea".into(),
            alt_hint: String::new(),
            unsure: true,
            prosody: None,
            ser_prosody: None,
            route: TurnRoute::default(),
            at: 20.0,
        });
        sense.core.submit_post_turn_work(PostTurnSubmission {
            generation: gen1,
            samples_16k: &pcm,
            draft_text: "Alist brought warm tea",
            lang: "zh",
            unsure: true,
            at: 20.0,
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while world.latest_refined_asr().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let rec = world
            .latest_refined_asr()
            .expect("refined transcript delivered to LiveWorld");
        assert_eq!(rec.generation, gen1);
        assert_eq!(rec.refined_text, "Alice brought warm tea");
        let mut saw_pulse = false;
        while let Ok(p) = rx.try_recv() {
            if let SensoryPulse::RefinedAsr {
                generation,
                refined_text,
                ..
            } = p
            {
                if generation == gen1 && refined_text == "Alice brought warm tea" {
                    saw_pulse = true;
                }
            }
        }
        assert!(saw_pulse, "expected SensoryPulse::RefinedAsr on LiveWorld");

        // 2. Cooperative cancellation aborts mid-decode promptly when a newer turn supersedes gen2.
        entered.store(false, Ordering::Release);
        aborted.store(false, Ordering::Release);
        hold_until_cancelled.store(true, Ordering::Release);
        *mock.next_text.write() = "stale wrong correction".into();
        let gen2 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn two draft".into(),
            alt_hint: String::new(),
            unsure: true,
            prosody: None,
            ser_prosody: None,
            route: TurnRoute::default(),
            at: 21.0,
        });
        sense.core.submit_post_turn_work(PostTurnSubmission {
            generation: gen2,
            samples_16k: &pcm,
            draft_text: "turn two draft",
            lang: "zh",
            unsure: true,
            at: 21.0,
        });
        let wait_enter = std::time::Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && std::time::Instant::now() < wait_enter {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(entered.load(Ordering::Acquire));

        let _gen3 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn three draft".into(),
            alt_hint: String::new(),
            unsure: false,
            prosody: None,
            ser_prosody: None,
            route: TurnRoute::default(),
            at: 22.0,
        });
        let wait_abort = std::time::Instant::now() + Duration::from_secs(1);
        while !aborted.load(Ordering::Acquire) && std::time::Instant::now() < wait_abort {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            aborted.load(Ordering::Acquire),
            "superseded utterance generation must cooperatively cancel Qwen3-ASR mid-decode"
        );
        assert_eq!(
            world.latest_refined_asr().map(|r| r.refined_text),
            Some("Alice brought warm tea".to_string()),
            "stale gen2 refinement must not overwrite LiveWorld"
        );

        // 3. Explicit hotword update & reachable refine_utterance_high_accuracy API.
        hold_until_cancelled.store(false, Ordering::Release);
        sense.set_high_accuracy_hotwords("Clara, David");
        assert_eq!(sense.high_accuracy_hotwords(), "Clara, David");
        let explicit = sense
            .refine_utterance_high_accuracy(&pcm, "zh")
            .expect("explicit refine")
            .expect("Some result");
        assert_eq!(explicit.text, "stale wrong correction");

        // 4. stop() cooperatively cancels an active decode promptly without stalling.
        entered.store(false, Ordering::Release);
        aborted.store(false, Ordering::Release);
        hold_until_cancelled.store(true, Ordering::Release);
        let gen4 = sense.core.publish_utterance(VoiceUtteranceEvent {
            timing: None,
            transcript: "turn four draft".into(),
            alt_hint: String::new(),
            unsure: true,
            prosody: None,
            ser_prosody: None,
            route: TurnRoute::default(),
            at: 23.0,
        });
        sense.core.submit_post_turn_work(PostTurnSubmission {
            generation: gen4,
            samples_16k: &pcm,
            draft_text: "turn four draft",
            lang: "zh",
            unsure: true,
            at: 23.0,
        });
        let wait_e4 = std::time::Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::Acquire) && std::time::Instant::now() < wait_e4 {
            std::thread::sleep(Duration::from_millis(5));
        }
        let t_stop = std::time::Instant::now();
        sense.stop();
        assert!(
            t_stop.elapsed() < Duration::from_millis(500),
            "stop() must cancel mid-decode promptly without stalling"
        );
        assert!(aborted.load(Ordering::Acquire));
    }
}

struct FakeVad;
impl VadEngine for FakeVad {
    fn speech_probability(&mut self, frame_512: &[f32]) -> Result<f32> {
        Ok(if chunk_rms(frame_512) >= 0.05 { 0.92 } else { 0.02 })
    }
    fn reset_state(&mut self) {}
}

struct FakeEndpoint;
impl TurnEndpointEngine for FakeEndpoint {
    fn completion_probability(&self, _samples_16k: &[f32]) -> Result<f32> {
        Ok(0.95)
    }
}

struct FakeAsr {
    text: String,
}
impl AsrEngine for FakeAsr {
    fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
        Ok(self.text.clone())
    }
}

struct FakeEmbedder {
    vec: Vec<f32>,
}
impl SpeakerEmbedder for FakeEmbedder {
    fn embed_speaker(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
        Ok(self.vec.clone())
    }
}

#[test]
fn barge_in_probes_honor_sliding_window_and_sustained_anti_echo() {
    let mut vp = BargeInProbe::default();
    assert!(vp.next_window(4_000).is_none());
    assert_eq!(vp.next_window(7_200), Some(7_200));
    assert_eq!(vp.next_window(16_000), Some(16_000));
    assert_eq!(vp.next_window(25_000), Some(24_000));
    assert!(vp.exhausted());

    let mut anti_echo = SustainedBargeInProbe::default();
    // Low-SNR playback leakage never triggers barge-in.
    for _ in 0..15 {
        assert!(!anti_echo.push_frame(0.80, 4.0, 0.01));
    }
    // 12 strong near-field speech frames trigger barge-in cleanly.
    let mut fired = false;
    for _ in 0..12 {
        if anti_echo.push_frame(0.90, 14.0, 0.08) {
            fired = true;
        }
    }
    assert!(fired);
}

#[test]
fn mic_voice_worker_runs_vad_turns_dual_asr_barge_in_enrollment_and_mobile_uplink() {
    let tmp = std::env::temp_dir().join(format!(
        "wife_mic_voice_worker_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let spk_dir = tmp.join("desktop_vp");
    let phone_dir = tmp.join("phone_vp");
    let desktop_cal = tmp.join(SPEAKER_THRESHOLD_STATE_FILE);
    let phone_cal = tmp.join(PHONE_SPEAKER_THRESHOLD_STATE_FILE);

    let world = Arc::new(LiveWorld::new());
    let mut pulse_rx = world.subscribe();
    let tts_speaking = Arc::new(AtomicBool::new(true));
    let enroll_handle = Arc::new(VoiceprintEnrollmentHandle::new(spk_dir.clone()));

    let speech_i16: Vec<i16> = (0..12_800)
        .map(|i| (8000.0 * (2.0 * PI * 280.0 * i as f32 / 16_000.0).sin()) as i16)
        .collect();
    let silence_i16 = vec![0i16; 16_000];
    let delivered = Arc::new(AtomicBool::new(false));
    let delivered_c = Arc::clone(&delivered);

    let mut tuning = MicVoiceTuning::default();
    tuning.turn.silence_secs = 0.35;
    tuning.turn.turn_check_secs = 0.18;
    tuning.turn.partial_stride_samples = 8_000;

    let engines = MicVoiceEngines {
        vad: Some(Arc::new(Mutex::new(FakeVad))),
        endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FakeEndpoint))),
        asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
            text: "good evening".into(),
        }))),
        speaker: Some(SpeakerBackend::Generic(Arc::new(FakeEmbedder {
            vec: vec![1.0, 0.0, 0.0, 0.0],
        }))),
        ..Default::default()
    };

    let config = MicVoiceConfig {
        paths: MicVoicePaths {
            preferred_device: None,
            speaker_dir: Some(spk_dir.clone()),
            phone_speaker_dir: Some(phone_dir.clone()),
            desktop_calibrator_path: Some(desktop_cal),
            phone_calibrator_path: Some(phone_cal),
        },
        tuning,
        gates: MicVoiceGates {
            voice_in_gate: None,
            policy: None,
            tts_speaking: Some(Arc::clone(&tts_speaking)),
            enrollment: Some(Arc::clone(&enroll_handle)),
            ..Default::default()
        },
        ambient_sink: None,
        source_factory: Some(Arc::new(move |_| {
            let mut mock = MockAudioSource::new(16_000, 1, "MockDesktopMic");
            if !delivered_c.swap(true, Ordering::AcqRel) {
                mock.push_frame(speech_i16.clone());
                mock.push_frame(silence_i16.clone());
            }
            Ok(Box::new(mock))
        })),
    };

    let sense = MicVoiceSense::with_config(Arc::clone(&world), engines, config);
    sense.start().expect("mic_voice worker starts");

    let mut saw_user_voice = false;
    let mut saw_barge_in = false;
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < deadline && !(saw_user_voice && saw_barge_in) {
        while let Ok(p) = pulse_rx.try_recv() {
            match p {
                SensoryPulse::UserVoice { text, .. } => {
                    assert_eq!(text, "good evening");
                    saw_user_voice = true;
                }
                SensoryPulse::BargeIn { .. } => {
                    saw_barge_in = true;
                }
                _ => {}
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(saw_user_voice, "worker must emit SensoryPulse::UserVoice");
    assert!(saw_barge_in, "worker must emit SensoryPulse::BargeIn while TTS speaking");

    // Test desktop slot voiceprint enrollment via VoiceprintEnrollmentHandle.
    enroll_handle.request_slot(0, VoiceprintCondition::NormalDaily);
    let enroll_pcm: Vec<f32> = (0..16_000)
        .map(|i| 0.25 * (2.0 * PI * 280.0 * i as f32 / 16_000.0).sin())
        .collect();
    let enroll_span = PcmSpan::from(enroll_pcm);
    sense
        .core
        .handle_finalized_desktop_utterance(&enroll_span, None, &[], 450.0, None);
    let outcome = enroll_handle
        .last_outcome()
        .expect("desktop enrollment outcome recorded");
    assert!(outcome.ok, "desktop slot enrollment failed: {}", outcome.message);
    assert!(outcome.templates_count >= 1);

    // Test mobile voiceprint enrollment + mobile uplink ingestion using phone calibrator.
    let mobile_pcm: Vec<f32> = (0..16_000)
        .map(|i| 0.25 * (2.0 * PI * 300.0 * i as f32 / 16_000.0).sin())
        .collect();
    let enrolled_count = sense
        .enroll_mobile_voiceprint_pcm(&mobile_pcm, Some(0))
        .expect("mobile voiceprint enrollment succeeds");
    assert!(enrolled_count >= 1);
    let phone_text = sense
        .ingest_mobile_uplink_pcm(MobileUplinkPcmRequest {
            pcm_16k: mobile_pcm,
            route: TurnRoute::new("wife-mobile", "sess-1"),
            voiceprint_required: true,
            at: 500.0,
        })
        .expect("mobile uplink succeeds");
    assert_eq!(phone_text.as_deref(), Some("good evening"));

    sense.stop();
    assert_eq!(sense.health(), CapabilityHealth::DisabledByUser);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn high_confidence_early_turn_launch_finalizes_at_192ms_and_holds_mid_thought_pauses() {
    struct FixedEndpoint(f32);
    impl TurnEndpointEngine for FixedEndpoint {
        fn completion_probability(&self, _samples_16k: &[f32]) -> Result<f32> {
            Ok(self.0)
        }
    }
    struct FixedSemantic(f32, bool, Arc<AtomicUsize>);
    impl SemanticTurnEngine for FixedSemantic {
        fn semantic_completion_probability(&self, _text: &str, _lang: &str) -> Result<(f32, bool)> {
            self.2.fetch_add(1, Ordering::SeqCst);
            Ok((self.0, self.1))
        }
    }

    let prev = PcmSpan::default();
    let cur = PcmSpan::from(vec![0.15f32; ASR_SAMPLE_RATE / 2]);

    // 1. Joint high-confidence TurnSense (0.86) + LiveKit Turn (0.91, true) finalizes early.
    let sem_calls = Arc::new(AtomicUsize::new(0));
    let sense_hi = MicVoiceSense::new(
        Arc::new(LiveWorld::new()),
        MicVoiceEngines {
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FixedEndpoint(0.86)))),
            semantic_turn: Some(Arc::new(FixedSemantic(0.91, true, Arc::clone(&sem_calls)))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "see you tomorrow".into(),
            }))),
            ..Default::default()
        },
    );
    match sense_hi.core.evaluate_early_turn_probe(&prev, &cur) {
        EarlyTurnProbeOutcome::Finalize { prediction, prepared } => {
            assert_eq!(prediction.label, "complete");
            assert!(prediction.confidence() >= sense_hi.core.tuning.turn.complete_confidence);
            assert!(prepared.is_some());
        }
        EarlyTurnProbeOutcome::Hold { .. } => panic!("expected early finalize on high-confidence joint turn"),
    }
    assert_eq!(sem_calls.load(Ordering::SeqCst), 1);

    // 2. High acoustic (0.90) but LiveKit says mid-thought incomplete (0.35, false) MUST hold.
    let sem_calls_mid = Arc::new(AtomicUsize::new(0));
    let sense_mid = MicVoiceSense::new(
        Arc::new(LiveWorld::new()),
        MicVoiceEngines {
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FixedEndpoint(0.90)))),
            semantic_turn: Some(Arc::new(FixedSemantic(0.35, false, Arc::clone(&sem_calls_mid)))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "I was thinking about".into(),
            }))),
            ..Default::default()
        },
    );
    match sense_mid.core.evaluate_early_turn_probe(&prev, &cur) {
        EarlyTurnProbeOutcome::Hold { partial_text } => {
            assert_eq!(partial_text.as_deref(), Some("I was thinking about"));
        }
        EarlyTurnProbeOutcome::Finalize { .. } => panic!("mid-thought semantic incomplete must hold"),
    }

    // 3. Moderate acoustic (0.70: above normal 0.65 but below early 0.78) holds at 192ms,
    // preserving normal 450ms PauseCheckNeeded policy without clipping.
    let sem_calls_mod = Arc::new(AtomicUsize::new(0));
    let sense_mod = MicVoiceSense::new(
        Arc::new(LiveWorld::new()),
        MicVoiceEngines {
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FixedEndpoint(0.70)))),
            semantic_turn: Some(Arc::new(FixedSemantic(0.95, true, Arc::clone(&sem_calls_mod)))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "maybe later".into(),
            }))),
            ..Default::default()
        },
    );
    assert!(matches!(
        sense_mod.core.evaluate_early_turn_probe(&prev, &cur),
        EarlyTurnProbeOutcome::Hold { .. }
    ));
    assert_eq!(sem_calls_mod.load(Ordering::SeqCst), 0);

    // 4. High-confidence acoustic incomplete (0.05 -> 0.95 incomplete) NEVER calls LiveKit.
    let sem_calls_inc = Arc::new(AtomicUsize::new(0));
    let sense_inc = MicVoiceSense::new(
        Arc::new(LiveWorld::new()),
        MicVoiceEngines {
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FixedEndpoint(0.05)))),
            semantic_turn: Some(Arc::new(FixedSemantic(0.99, true, Arc::clone(&sem_calls_inc)))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "wait a second".into(),
            }))),
            ..Default::default()
        },
    );
    assert!(matches!(
        sense_inc.core.evaluate_early_turn_probe(&prev, &cur),
        EarlyTurnProbeOutcome::Hold { .. }
    ));
    assert_eq!(sem_calls_inc.load(Ordering::SeqCst), 0);

    // 5. Timing & mid-thought resume state machine:
    //    - Fires strictly at 6 silent frames (192 ms < 450 ms turn_check_secs).
    //    - If early probe holds and user resumes speaking, state resets cleanly with 0 clips.
    //    - On final high-confidence pause, finalizes at frame 6 (~256 ms sooner than 480 ms).
    let turn_cfg = TurnTrackerConfig::default();
    let early_cfg = EarlyTurnLaunchConfig::default();
    let mut tracker = StreamingTurnTracker::new(turn_cfg.clone());
    let mut probe_state = EarlyTurnProbeState::default();
    let voiced = vec![0.25f32; 512];
    let silent = vec![0.0f32; 512];
    let frame_secs = 512.0 / ASR_SAMPLE_RATE as f32;

    // First clause: 10 voiced frames (320 ms), then 6 silent frames (192 ms) -> early probe fires.
    for _ in 0..10 {
        let ev = tracker.push_frame(&voiced, 0.92, true);
        assert!(!matches!(
            probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe: true,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            }),
            EarlyTurnAction::ConfirmEndOfTurn { .. }
        ));
    }
    let mut fired_at_frame = None;
    for f in 1..=7 {
        let ev = tracker.push_frame(&silent, 0.02, false);
        assert!(
            !matches!(ev, TurnTrackerEvent::PauseCheckNeeded { .. }),
            "PauseCheckNeeded must not fire before 450 ms"
        );
        if matches!(
            probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe: true,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            }),
            EarlyTurnAction::ConfirmEndOfTurn { .. }
        ) {
            assert!(fired_at_frame.is_none(), "early probe must fire at most once per pause");
            fired_at_frame = Some(f);
        }
    }
    assert_eq!(fired_at_frame, Some(6), "early probe must trigger at 6 frames (192 ms)");

    // User resumes speaking mid-thought: tracker keeps the same utterance without clipping.
    for _ in 0..8 {
        let ev = tracker.push_frame(&voiced, 0.92, true);
        assert!(!matches!(
            probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe: true,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            }),
            EarlyTurnAction::ConfirmEndOfTurn { .. }
        ));
    }
    assert!(tracker.is_speaking());

    // Active TTS suppression at frame 6 must NOT burn `probed_this_pause`; once TTS clears
    // (allow_probe becomes true) on frame 7, the early probe fires immediately and finalizes.
    let mut finalized = false;
    for f in 1..=7 {
        let ev = tracker.push_frame(&silent, 0.02, false);
        let allow_probe = f >= 7;
        let triggered = matches!(
            probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            }),
            EarlyTurnAction::ConfirmEndOfTurn { .. }
        );
        if f <= 6 {
            assert!(!triggered, "suppressed TTS frame {f} must not trigger early probe");
        } else {
            assert!(triggered, "early probe must fire once TTS suppression lifts");
            let pred = TurnPrediction {
                label: "complete",
                probs: [0.90, 0.10, 0.0],
            };
            let end_ev = tracker.apply_turn_prediction(&pred);
            assert!(matches!(
                end_ev,
                TurnTrackerEvent::SpeechEnded {
                    reason: EndpointReason::TurnComplete,
                    ..
                }
            ));
            finalized = true;
        }
    }
    assert!(finalized, "high-confidence early probe must finalize after TTS clears");
    assert!(!tracker.is_speaking());

    // 6. NaN acoustic probability safely holds without finalizing, and NaN config thresholds
    // fall back to strict defaults instead of lowering gates via `f32::max`.
    let sem_calls_nan = Arc::new(AtomicUsize::new(0));
    let sense_nan = MicVoiceSense::new(
        Arc::new(LiveWorld::new()),
        MicVoiceEngines {
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FixedEndpoint(
                f32::NAN,
            )))),
            semantic_turn: Some(Arc::new(FixedSemantic(0.95, true, Arc::clone(&sem_calls_nan)))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "hello".into(),
            }))),
            ..Default::default()
        },
    );
    assert!(matches!(
        sense_nan.core.evaluate_early_turn_probe(&prev, &cur),
        EarlyTurnProbeOutcome::Hold { .. }
    ));

    let mut nan_cfg = MicVoiceConfig::default();
    nan_cfg.tuning.early_launch.acoustic_confidence = f32::NAN;
    nan_cfg.tuning.early_launch.semantic_confidence = f32::NAN;
    nan_cfg.tuning.early_launch.acoustic_only_confidence = f32::NAN;
    let sense_nan_cfg = MicVoiceSense::with_config(
        Arc::new(LiveWorld::new()),
        MicVoiceEngines {
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FixedEndpoint(0.70)))),
            semantic_turn: Some(Arc::new(FixedSemantic(0.95, true, Arc::new(AtomicUsize::new(0))))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "hello".into(),
            }))),
            ..Default::default()
        },
        nan_cfg,
    );
    assert!(matches!(
        sense_nan_cfg.core.evaluate_early_turn_probe(&prev, &cur),
        EarlyTurnProbeOutcome::Hold { .. }
    ));
}

#[test]
fn dual_threshold_voice_light_triggers_speculative_at_96ms_rolls_back_on_resume_and_confirms_at_192ms() {
    let turn_cfg = TurnTrackerConfig::default();
    let early_cfg = EarlyTurnLaunchConfig::default();
    assert!((early_cfg.speculative_silence_secs - 0.096).abs() < 1e-4);
    assert!((early_cfg.silence_secs - 0.192).abs() < 1e-4);

    let mut tracker = StreamingTurnTracker::new(turn_cfg.clone());
    let mut probe_state = EarlyTurnProbeState::default();
    let voiced = vec![0.25f32; 512];
    let silent = vec![0.0f32; 512];
    let frame_secs = 512.0 / ASR_SAMPLE_RATE as f32;

    // 8 voiced frames (256 ms).
    for _ in 0..8 {
        let ev = tracker.push_frame(&voiced, 0.92, true);
        assert_eq!(
            probe_state.step(EarlyTurnStepInput {
                speaking: tracker.is_speaking(),
                voiced_frame: tracker.last_frame_voiced(),
                allow_probe: true,
                frame_secs,
                event: &ev,
                early: &early_cfg,
                turn: &turn_cfg,
            }),
            EarlyTurnAction::None
        );
    }

    // 3 silent frames (96 ms) -> Stage 1 SpeculativePrefill fires at frame 3.
    let mut spec_frame = None;
    for f in 1..=4 {
        let ev = tracker.push_frame(&silent, 0.02, false);
        let act = probe_state.step(EarlyTurnStepInput {
            speaking: tracker.is_speaking(),
            voiced_frame: tracker.last_frame_voiced(),
            allow_probe: true,
            frame_secs,
            event: &ev,
            early: &early_cfg,
            turn: &turn_cfg,
        });
        if matches!(act, EarlyTurnAction::SpeculativePrefill { .. }) {
            spec_frame = Some(f);
        }
    }
    assert_eq!(spec_frame, Some(3), "speculative prefill must fire at 96 ms (3 frames)");

    // User resumes speaking at frame 5 (before 192 ms EoU) -> CancelSpeculative rolls back atomically.
    let ev_resume = tracker.push_frame(&voiced, 0.94, true);
    let resume_act = probe_state.step(EarlyTurnStepInput {
        speaking: tracker.is_speaking(),
        voiced_frame: tracker.last_frame_voiced(),
        allow_probe: true,
        frame_secs,
        event: &ev_resume,
        early: &early_cfg,
        turn: &turn_cfg,
    });
    assert!(matches!(resume_act, EarlyTurnAction::CancelSpeculative { .. }));

    // Subsequent 6 silent frames fire SpeculativePrefill at frame 3 and ConfirmEndOfTurn at frame 6.
    let mut saw_spec = None;
    let mut saw_confirm = None;
    for f in 1..=6 {
        let ev = tracker.push_frame(&silent, 0.02, false);
        match probe_state.step(EarlyTurnStepInput {
            speaking: tracker.is_speaking(),
            voiced_frame: tracker.last_frame_voiced(),
            allow_probe: true,
            frame_secs,
            event: &ev,
            early: &early_cfg,
            turn: &turn_cfg,
        }) {
            EarlyTurnAction::SpeculativePrefill { .. } => saw_spec = Some(f),
            EarlyTurnAction::ConfirmEndOfTurn { .. } => saw_confirm = Some(f),
            _ => {}
        }
    }
    assert_eq!(saw_spec, Some(3));
    assert_eq!(saw_confirm, Some(6));
}

#[test]
fn backchannel_duck_gate_soft_ducks_short_low_energy_and_escalates_true_barge_in() {
    let cfg = BackchannelDuckConfig::default();
    let mut gate = BackchannelDuckGate::default();

    // 1. Short low-energy backchannel (5 x 32 ms = 160 ms < 350 ms, rms = 0.025 <= 0.045)
    //    -> SoftDuck during cue, FinishBackchannelReleaseDuck on end (zero hard barge-in).
    for _ in 0..5 {
        assert_eq!(
            gate.on_frame(
                BackchannelFrameInput {
                    tts_active: true,
                    is_speaking: true,
                    speech_ended: false,
                    frame_ms: 32.0,
                    vad_prob: 0.78,
                    rms: 0.025,
                },
                &cfg,
            ),
            BackchannelDecision::SoftDuck
        );
    }
    assert_eq!(
        gate.on_frame(
            BackchannelFrameInput {
                tts_active: true,
                is_speaking: false,
                speech_ended: true,
                frame_ms: 32.0,
                vad_prob: 0.05,
                rms: 0.002,
            },
            &cfg,
        ),
        BackchannelDecision::FinishBackchannelReleaseDuck
    );

    // 2. Sustained speech past 350 ms (12 x 32 ms = 384 ms) escalates to true barge-in.
    let mut escalated = false;
    for _ in 0..12 {
        let d = gate.on_frame(
            BackchannelFrameInput {
                tts_active: true,
                is_speaking: true,
                speech_ended: false,
                frame_ms: 32.0,
                vad_prob: 0.85,
                rms: 0.030,
            },
            &cfg,
        );
        if d == BackchannelDecision::EscalateBargeIn {
            escalated = true;
        }
    }
    assert!(escalated, "sustained speech >= 350 ms must escalate to true barge-in");

    // 3. Strong vocal onset (rms >= 0.065) escalates immediately on frame 1.
    gate.reset();
    assert_eq!(
        gate.on_frame(
            BackchannelFrameInput {
                tts_active: true,
                is_speaking: true,
                speech_ended: false,
                frame_ms: 32.0,
                vad_prob: 0.90,
                rms: 0.12,
            },
            &cfg,
        ),
        BackchannelDecision::EscalateBargeIn
    );
}

#[test]
fn mobile_and_desktop_pause_check_backchannels_release_duck_and_suppress_brain_turn() {
    // 1. Mobile uplink path: short low-energy backchannel (~192 ms, rms ~0.025) followed by
    //    > 450 ms silence triggers `PauseCheckNeeded -> SpeechEnded` while TTS plays.
    //    Must soft-duck during cue, release duck back to false (never stick at -10 dB),
    //    emit ZERO BargeIn, and emit ZERO UserVoice.
    let world_m = Arc::new(LiveWorld::new());
    let mut rx_m = world_m.subscribe();
    let tts_speaking_m = Arc::new(AtomicBool::new(true));
    let duck_counter_m = Arc::new(AtomicUsize::new(0));
    let mut tuning_m = MicVoiceTuning::default();
    tuning_m.turn.turn_check_secs = 0.20;
    tuning_m.turn.silence_secs = 0.50;
    let sense_m = MicVoiceSense::with_config(
        Arc::clone(&world_m),
        MicVoiceEngines {
            vad: Some(Arc::new(Mutex::new(FakeVad))),
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FakeEndpoint))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "uh huh".into(),
            }))),
            ..Default::default()
        },
        MicVoiceConfig {
            tuning: tuning_m,
            gates: MicVoiceGates {
                voice_in_gate: None,
                policy: None,
                tts_speaking: Some(Arc::clone(&tts_speaking_m)),
                enrollment: None,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .with_tts_duck_counter(Arc::clone(&duck_counter_m));

    // 6 voiced frames (192 ms) at amp 0.035 -> rms ~0.025 (<= 0.045 backchannel_max_rms).
    let short_soft: Vec<f32> = (0..3_072)
        .map(|i| 0.035 * (2.0 * PI * 260.0 * i as f32 / 16_000.0).sin())
        .collect();
    let silence_f32 = vec![0.0f32; 8_192]; // 512 ms silence triggers PauseCheckNeeded -> SpeechEnded
    sense_m.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 7,
        stream_id: 1,
        pcm_16k: short_soft.clone(),
        route: TurnRoute::new("wife-mobile", "m-bc"),
        voiceprint_required: false,
        at: 100.0,
    });
    let dl1 = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_m.load(Ordering::Acquire) == 0 && std::time::Instant::now() < dl1 {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        duck_counter_m.load(Ordering::Acquire) > 0,
        "mobile backchannel must acquire RAII DuckLease"
    );

    sense_m.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 7,
        stream_id: 1,
        pcm_16k: silence_f32,
        route: TurnRoute::new("wife-mobile", "m-bc"),
        voiceprint_required: false,
        at: 100.5,
    });
    let dl2 = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_m.load(Ordering::Acquire) > 0 && std::time::Instant::now() < dl2 {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        duck_counter_m.load(Ordering::Acquire),
        0,
        "mobile PauseCheckNeeded backchannel end must release RAII DuckLease"
    );
    std::thread::sleep(Duration::from_millis(60));
    while let Ok(p) = rx_m.try_recv() {
        assert!(
            !matches!(p, SensoryPulse::BargeIn { .. } | SensoryPulse::UserVoice { .. }),
            "mobile backchannel must not trigger BargeIn or UserVoice, got {p:?}"
        );
    }

    // ClearPeer mid-duck must drop the stream's RAII DuckLease without clobbering sibling leases.
    let sibling_lease = DuckLease::acquire(Arc::clone(&duck_counter_m));
    sense_m.push_mobile_uplink_chunk(MobileUplinkStreamChunk {
        peer_id: 8,
        stream_id: 2,
        pcm_16k: short_soft,
        route: TurnRoute::new("wife-mobile", "m-dc"),
        voiceprint_required: false,
        at: 101.0,
    });
    let dl3 = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_m.load(Ordering::Acquire) < 2 && std::time::Instant::now() < dl3 {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(duck_counter_m.load(Ordering::Acquire), 2);
    sense_m.clear_mobile_uplink_peer(8);
    let dl4 = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_m.load(Ordering::Acquire) > 1 && std::time::Instant::now() < dl4 {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        duck_counter_m.load(Ordering::Acquire),
        1,
        "ClearPeer mid-duck must release only peer 8's lease while preserving sibling lease"
    );
    drop(sibling_lease);
    assert_eq!(duck_counter_m.load(Ordering::Acquire), 0);
    sense_m.stop();

    // 2. Desktop capture path: short low-energy backchannel ending via PauseCheckNeeded -> SpeechEnded
    //    must genuinely engage RAII DuckLease, then release back to 0, and emit ZERO
    //    PartialAsr / BargeIn / UserVoice (proving PausePrepare & PauseCheckNeeded both suppress).
    struct SoftBackchannelVad;
    impl VadEngine for SoftBackchannelVad {
        fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32> {
            Ok(if chunk_rms(samples_16k) >= 0.015 { 0.90 } else { 0.02 })
        }
        fn reset_state(&mut self) {}
    }
    struct ChannelAudioSource {
        rx: std::sync::mpsc::Receiver<Vec<i16>>,
    }
    impl AudioCaptureSource for ChannelAudioSource {
        fn sample_rate(&self) -> u32 {
            16_000
        }
        fn channels(&self) -> u16 {
            1
        }
        fn device_name(&self) -> &str {
            "ChannelDesktopBackchannel"
        }
        fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
            match self.rx.recv_timeout(Duration::from_millis(10)) {
                Ok(pcm) => Ok(Some(pcm)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Ok(None),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Ok(None),
            }
        }
        fn stop(&mut self) {}
    }

    let world_d = Arc::new(LiveWorld::new());
    let mut rx_d = world_d.subscribe();
    let tts_speaking_d = Arc::new(AtomicBool::new(true));
    let duck_counter_d = Arc::new(AtomicUsize::new(0));
    let mut tuning_d = MicVoiceTuning::default();
    tuning_d.agc.enabled = false;
    tuning_d.turn.turn_check_secs = 0.20;
    tuning_d.turn.silence_secs = 0.50;
    // 6 voiced frames (192 ms) at amp 1100/32768 -> rms ~0.0237 (triggers SoftBackchannelVad & <= 0.045 max_rms).
    let short_i16: Vec<i16> = (0..3_072)
        .map(|i| (1100.0 * (2.0 * PI * 260.0 * i as f32 / 16_000.0).sin()) as i16)
        .collect();
    let sil_i16 = vec![0i16; 9_600];
    let (frame_tx, frame_rx) = std::sync::mpsc::channel::<Vec<i16>>();
    let rx_holder = Arc::new(Mutex::new(Some(frame_rx)));
    let sense_d = MicVoiceSense::with_config(
        Arc::clone(&world_d),
        MicVoiceEngines {
            vad: Some(Arc::new(Mutex::new(SoftBackchannelVad))),
            endpoint: Some(TurnEndpointBackend::Generic(Arc::new(FakeEndpoint))),
            asr: Some(AsrBackend::Generic(Arc::new(FakeAsr {
                text: "mm".into(),
            }))),
            ..Default::default()
        },
        MicVoiceConfig {
            tuning: tuning_d,
            gates: MicVoiceGates {
                voice_in_gate: None,
                policy: None,
                tts_speaking: Some(Arc::clone(&tts_speaking_d)),
                enrollment: None,
                ..Default::default()
            },
            source_factory: Some(Arc::new(move |_| {
                let rx = rx_holder
                    .lock()
                    .take()
                    .unwrap_or_else(|| std::sync::mpsc::channel().1);
                Ok(Box::new(ChannelAudioSource { rx }))
            })),
            ..Default::default()
        },
    )
    .with_tts_duck_counter(Arc::clone(&duck_counter_d));
    sense_d.start().expect("desktop backchannel worker starts");

    frame_tx.send(short_i16.clone()).expect("send short low-energy cue");
    let dl_on = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_d.load(Ordering::Acquire) == 0 && std::time::Instant::now() < dl_on {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        duck_counter_d.load(Ordering::Acquire) > 0,
        "desktop short low-energy backchannel MUST acquire RAII DuckLease"
    );

    frame_tx.send(sil_i16).expect("send trailing silence for PauseCheckNeeded");
    let dl_off = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_d.load(Ordering::Acquire) > 0 && std::time::Instant::now() < dl_off {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        duck_counter_d.load(Ordering::Acquire),
        0,
        "desktop PauseCheckNeeded backchannel end must release RAII DuckLease"
    );
    std::thread::sleep(Duration::from_millis(60));
    while let Ok(p) = rx_d.try_recv() {
        assert!(
            !matches!(
                p,
                SensoryPulse::PartialAsr { .. }
                    | SensoryPulse::BargeIn { .. }
                    | SensoryPulse::UserVoice { .. }
            ),
            "desktop backchannel must not emit PartialAsr, BargeIn, or UserVoice, got {p:?}"
        );
    }

    // MicVoiceSense::stop() mid-duck automatically drops the capture thread's active_duck lease!
    frame_tx.send(short_i16).expect("re-engage duck before stop");
    let dl_re = std::time::Instant::now() + Duration::from_secs(2);
    while duck_counter_d.load(Ordering::Acquire) == 0 && std::time::Instant::now() < dl_re {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(duck_counter_d.load(Ordering::Acquire), 1);
    sense_d.stop();
    assert_eq!(
        duck_counter_d.load(Ordering::Acquire),
        0,
        "MicVoiceSense::stop() must drop active RAII DuckLease back to 0"
    );
}

#[test]
fn solo_confirmed_tracks_single_speaker_and_revokes_on_third_person_or_voices() {
    use wife_mind::slots::AmbientSoundKind;

    struct StaticEmbedder(Vec<f32>);
    impl SpeakerEmbedder for StaticEmbedder {
        fn embed_speaker(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
            Ok(self.0.clone())
        }
    }

    let tmp = std::env::temp_dir().join(format!(
        "wife_solo_confirm_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let world = Arc::new(LiveWorld::new());
    let master_emb = vec![1.0f32, 0.0, 0.0, 0.0];
    let sense = MicVoiceSense::with_config(
        Arc::clone(&world),
        MicVoiceEngines {
            speaker: Some(SpeakerBackend::Generic(Arc::new(StaticEmbedder(
                master_emb.clone(),
            )))),
            ..Default::default()
        },
        MicVoiceConfig {
            paths: MicVoicePaths {
                speaker_dir: Some(tmp.clone()),
                ..Default::default()
            },
            ..Default::default()
        },
    );
    // Enroll one master prototype so verification & auto-collect paths execute.
    sense
        .core
        .desktop_verifier
        .lock()
        .enroll_embedding(&tmp, "master", &master_emb)
        .unwrap();

    let t0 = 5_000.0;
    // Before any verified master utterance, solo_confirmed is false.
    assert!(!sense.core.is_solo_confirmed(t0));

    // Verified master utterance in quiet solo room -> solo_confirmed becomes true and auto-collects.
    let pcm = vec![0.2f32; ASR_SAMPLE_RATE * 2];
    let ok = sense.core.verify_speaker_channel(SpeakerVerifyRequest {
        samples_16k: &pcm,
        embedding: Some(Ok((vec![0.88, 0.47, 0.0, 0.0], 2.0))),
        channel: VoiceChannel::Desktop,
        voiceprint_required: true,
        at: t0,
    });
    assert!(ok);
    assert!(
        sense.core.is_solo_confirmed(t0 + 1.0),
        "verified master in solo room must enable solo_confirmed"
    );

    // Background voices immediately revoke solo_confirmed.
    world.set_sense_value(
        SenseSlotId::AmbientSound,
        SlotValue::AmbientSounds(vec![AmbientSoundKind::Voices]),
        t0 + 2.0,
    );
    assert!(!sense.core.is_solo_confirmed(t0 + 3.0));
    world.clear_sense_slot(SenseSlotId::AmbientSound);
    assert!(sense.core.is_solo_confirmed(t0 + 4.0));

    // Third-person presence immediately revokes solo_confirmed.
    world.mark_third_person_present(60.0, t0 + 5.0);
    assert!(!sense.core.is_solo_confirmed(t0 + 10.0));

    // Rejected non-master speaker revokes solo_confirmed for the quiet window.
    let rej = sense.core.verify_speaker_channel(SpeakerVerifyRequest {
        samples_16k: &pcm,
        embedding: Some(Ok((vec![0.0, 0.0, 1.0, 0.0], 2.0))),
        channel: VoiceChannel::Desktop,
        voiceprint_required: true,
        at: t0 + 100.0,
    });
    assert!(!rej);
    assert!(!sense.core.is_solo_confirmed(t0 + 120.0));

    let _ = std::fs::remove_dir_all(&tmp);
}
