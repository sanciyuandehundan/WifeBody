//! `wife-services`: Strictly acyclic 5-layer clean-room dual-socket host runtime.
//!
//! - Layer 0 (`engines`): Pure capability traits & in-process model runners (0 upper imports).
//! - Layer 1 (`drivers`): Pure OS & hardware leaf drivers (0 upper imports).
//! - Layer 2a (`senses`): Plug-and-play input sockets & 38-slot `LiveWorld` (0 cross-sense imports).
//! - Layer 2b (`outputs`): Plug-and-play output sockets & transport (0 cross-output imports).
//! - Layer 3 (`mind_loop`): Subconscious Attention & Continuous Living-Mind loop (0 bootstrap imports).
//! - Layer 4 (`bootstrap`): Linear acyclic DAG lifecycle & startup health verification.

pub mod bootstrap;
pub mod drivers;
pub mod engines;
pub mod mind_loop;
pub mod outputs;
pub mod senses;

// Clean top-level re-exports for external crates (`wife-app`, `wife-ui`, `wife-render`, `wife-eval`).
pub use bootstrap as runtime;
pub use drivers::pc_control;
pub use drivers::wasapi_endpoint;
pub use drivers::wasapi_in as voice_in;
pub use drivers::waveout_sink as audio_player;
#[cfg(not(cpu_only))]
pub use engines::brain_native;
pub use engines::native;
pub use engines::ced_audio;
pub use engines::emotion2vec;
pub use engines::gemma4_e4b as e4b_audio;
pub use engines::gpu_mem;
pub use engines::livekit_turn;
pub use engines::memory_cache;
pub use engines::model_downloader;
pub use engines::models_shelf;
pub use engines::ort_native;
pub use engines::ort_speech as asr_native;
pub use engines::qwen3_asr;
pub use engines::timing;
pub use engines::tts_zonos as tts_client;
pub use mind_loop::characters;
pub use mind_loop::continuous_mind as conversation;
pub use mind_loop::continuous_runtime;
pub use outputs::addons as addon_api;
pub use outputs::tools::bilibili;
pub use outputs::tools::chrome_search;
pub use outputs::tools::her_pc;
pub use outputs::tools::her_sandbox;
pub use outputs::tools::her_world;
pub use outputs::tools::lookup;
pub use outputs::voice::binaural_physics;
pub use outputs::voice::cue_manifest as tts_manager;
pub use outputs::voice::foley;
pub use outputs::voice::sleep_ambience_dsp as sleep_ambience;
pub use outputs::voice::spatial_presence;
pub use outputs::voice::voice_out;
pub use senses::ambient as diarization;
pub use senses::desktop_os as perception;
pub use senses::mobile as mobile_service;

/// Unified external facade for `wife-ui` vision helpers.
pub mod vision {
    pub use crate::drivers::win32_screen::{
        capture_foreground_with_cursor_roi, crop_cursor_roi_1to1, crop_window_rect_from_frame,
        cursor_relative_to_rect, cursor_screen_pos, exclude_window_from_capture,
        foreground_cursor_pos, foreground_window_rect, is_browser_process, is_own_pid,
        is_own_process, own_unexcluded_window_rects, register_child_pid, unregister_child_pid,
        MockScreenCapturer, ScreenCapturer, Win32GdiCapturer,
    };
    pub use crate::engines::ort_vision::{
        ctc_decode, db_postprocess, ocr_policy_allowed, rank_ocr_boxes_with_cursor,
        rank_ocr_by_cursor, redact_ocr_words, redact_tiered_ocr, DbPostConfig, DbPostParams,
        MockOcrReader, NativeOcrEngine, OcrFocusTier, OcrLine, OcrReader, RankedOcrBox,
        Siglip2Config, Siglip2GlanceOutput, Siglip2ImageEmbedder, Siglip2Prompt,
        Siglip2SemanticTag, TieredOcrSelection,
    };
    pub use crate::engines::rgb_frame::{PointI32, RgbFrame, ScreenRect, THUMB_H, THUMB_W};
    pub use crate::senses::camera::{
        camera_format, camera_observation_schema, observation, observation_format,
        MicroExpressionCue, MicroExpressionGate, MicroExpressionGateConfig, MicroExpressionKind,
        Observation,
    };
    pub use crate::senses::screen::{
        coarse_difference, frame_luma_diff, mean_rgb_saturation, DriftKind, DriftResult,
        FrameChange, FrameDriftDetector, OnDemandVisionGate, ScreenFrameDeltaDetector, ScreenMark,
        ScreenTransition, VisionGlance, VisionPipeline,
    };
}

#[cfg(test)]
mod tests {
    use crate::drivers::pc_control::{
        is_blocked_hotkey, is_sensitive_window, MockInputBackend, PcController,
    };
    use crate::drivers::waveout_sink::{AudioSink, EndpointVolume, NullAudioSink, OutputLevelLock};
    use crate::engines::traits::AudioChunk;
    use crate::engines::tts_zonos::{prepare_tts_inference_text, split_tts_text, TTSClient};
    use crate::outputs::addons::frame::{encode_addon_event, parse_addon_frame};
    use crate::outputs::tools::bilibili::md5_hex;
    use crate::outputs::tools::lookup::format_weather_line;
    use crate::outputs::voice::cue_manifest::CueAudioCache;
    use crate::outputs::voice::voice_out::{StreamingSplitter, VoiceOutConfig, VoiceOutPipeline};
    use serde_json::json;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use wife_core::bus::Bus;
    use wife_mind::brain::{ReplySink, Turn};
    use wife_mind::protocol::Control;

    #[test]
    fn test_tts_segmentation_and_decimal_safety() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/lib_cjk.json")).unwrap();
        let short = fx["tts_short"].as_str().unwrap();
        assert_eq!(split_tts_text(short), vec![short.to_string()]);

        let long = fx["tts_long"].as_str().unwrap();
        let segs = split_tts_text(long);
        assert!(segs.len() >= 2);
        assert!(prepare_tts_inference_text(long).contains('\n'));
        assert!(!segs[0].ends_with('.'));

        let quoted = fx["tts_quoted"].as_str().unwrap();
        let qsegs = split_tts_text(quoted);
        assert!((2..=4).contains(&qsegs.len()), "got: {qsegs:?}");
        assert_eq!(qsegs.concat(), quoted);
        for seg in &qsegs {
            assert!(!seg
                .chars()
                .next()
                .is_some_and(|c| matches!(c as u32, 0x201D | 0x300D | 0xFF09 | 0x300B)));
        }
    }

    #[test]
    fn test_pc_control_guards_and_mock_sendinput() {
        assert!(is_sensitive_window("UAC", "consent.exe"));
        assert!(!is_sensitive_window("Bank Checkout - Payment", "chrome.exe"));
        assert!(is_blocked_hotkey(&["alt", "f4"]));
        assert!(is_blocked_hotkey(&["win"]));

        let backend = MockInputBackend::default();
        *backend.fg_process.lock() = "notepad.exe".into();
        *backend.fg_title.lock() = "notes.txt".into();
        let ctrl = PcController::with_policy(
            Box::new(backend),
            wife_mind::preference_policy::PreferencePolicy {
                his_pc_control_allowed: true,
                ..Default::default()
            },
        );
        assert!(ctrl.press_key("a", false).is_ok());
        assert!(ctrl.press_combo(&["alt", "f4"]).is_err());
    }

    #[test]
    fn test_weather_formatting_parity() {
        let daily = json!({
            "weather_code": [0, 61, 3],
            "temperature_2m_min": [12.1, 14.2, 10.0],
            "temperature_2m_max": [22.8, 19.8, 16.0]
        });
        let mut probs = vec![10i64; 72];
        for p in probs.iter_mut().take(24 + 22).skip(24 + 13) {
            *p = 70;
        }
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/lib_cjk.json")).unwrap();
        let city = fx["weather_city"].as_str().unwrap();
        let her = wife_i18n::global().her();
        let base = format!(
            "{city} {}: {}, 14-20C",
            her.text(wife_i18n::PromptKey::LookupWDTomorrow),
            her.text(wife_i18n::PromptKey::LookupWW61),
        );
        let parts = format!(
            "{} / {}",
            her.text(wife_i18n::PromptKey::LookupWPPm),
            her.text(wife_i18n::PromptKey::LookupWPNight),
        );
        let expected = her.fmt_lookup_w_rain(&base, &parts, 70);
        let s = format_weather_line(city, "tomorrow", &daily, &probs).unwrap();
        assert_eq!(s, expected.as_str());
    }

    #[test]
    fn test_addon_protocol_and_md5() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/lib_cjk.json")).unwrap();
        let addon_text = fx["addon_text"].as_str().unwrap();
        let raw = encode_addon_event("reply.final", json!({"text": addon_text}));
        let frame = parse_addon_frame(&raw).unwrap();
        assert_eq!(frame.event, "reply.final");
        assert_eq!(
            frame.body.get("text").and_then(|v| v.as_str()),
            Some(addon_text)
        );
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    }

    #[test]
    fn test_output_level_lock_and_voice_out_mock() {
        let lock = OutputLevelLock::new(1.0);
        let mut loud = Vec::with_capacity(200);
        for _ in 0..100 {
            loud.extend_from_slice(&30000i16.to_le_bytes());
        }
        let gain = lock.pcm16_gain(&loud, 1, EndpointVolume::default());
        assert!(gain < 0.25);

        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let sink = Arc::new(NullAudioSink::new());
        let chunk = AudioChunk {
            pcm: vec![0u8; 64],
            sample_rate: 44100,
            channels: 1,
            spatial: None,
            scene: None,
        };
        assert!(sink.play_chunk(&chunk, &AtomicBool::new(false)).unwrap());
        assert_eq!(*sink.chunks_played.lock(), 1);

        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus,
            tts: None,
            sink,
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        });
        let turn = Turn::new("user", "hi");
        let ctrl = Control::default();
        assert!(pipe.begin(&turn, &ctrl));
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/lib_cjk.json")).unwrap();
        pipe.text(&turn, fx["pipe_piece_1"].as_str().unwrap());
        pipe.text(&turn, fx["pipe_piece_2"].as_str().unwrap());
        pipe.end(&turn);
    }

    #[test]
    fn test_wifepcm1_stream_header_parse() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"WIFEPCM1");
        raw.extend_from_slice(&44100u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&[0u8; 32]);
        let (sr, ch, w, skip) = TTSClient::parse_wifepcm1_header(&raw).expect("valid header");
        assert_eq!((sr, ch, w, skip), (44100, 2, 2, 16));
        assert!(TTSClient::parse_wifepcm1_header(b"BADHDR").is_none());
    }

    #[test]
    fn test_voice_out_two_char_fast_first_flush() {
        let mut sp = StreamingSplitter::default();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/lib_cjk.json")).unwrap();
        assert!(sp.feed(fx["split_1"].as_str().unwrap()).is_empty());
        assert_eq!(
            sp.feed(fx["split_2"].as_str().unwrap()),
            vec![fx["split_1_2"].as_str().unwrap().to_string()]
        );
        assert!(sp.feed(fx["split_3"].as_str().unwrap()).is_empty());
        assert!(sp.feed(fx["split_4"].as_str().unwrap()).is_empty());
        assert_eq!(
            sp.feed(fx["split_5"].as_str().unwrap()),
            vec![fx["split_3_4_5"].as_str().unwrap().to_string()]
        );
    }

    #[test]
    fn test_cue_audio_cache_roundtrip() {
        let cache = CueAudioCache::new();
        cache.insert(
            "wake",
            "happy",
            AudioChunk {
                pcm: vec![1, 2, 3, 4],
                sample_rate: 44100,
                channels: 1,
                spatial: None,
                scene: None,
            },
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get("wake", "happy").unwrap().pcm, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_kaldi_fbank_lfr_and_cmvn() {
        use crate::engines::ort_speech::{CmvnStats, KaldiFbankExtractor};
        let ext = KaldiFbankExtractor::default();
        let pcm: Vec<f32> = (0..4800)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin())
            .collect();
        let (n_frames, fb) = ext.compute_fbank(&pcm);
        assert_eq!(n_frames, 28);
        assert_eq!(fb.len(), 28 * 80);
        let (t_lfr, mut lfr) = ext.apply_lfr(&fb, n_frames, 7, 6);
        assert_eq!(t_lfr, 5);
        assert_eq!(lfr.len(), 5 * 560);

        let shift_vals = vec!["-0.5"; 560].join(" ");
        let scale_vals = vec!["0.25"; 560].join(" ");
        let tmp = std::env::temp_dir().join(format!(
            "wife_synth_am_mvn_{}_{}.mvn",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::write(
            &tmp,
            format!("<AddShift> [ {shift_vals} ]\n<Rescale> [ {scale_vals} ]\n"),
        )
        .unwrap();
        let cmvn = CmvnStats::from_am_mvn(&tmp).expect("parse synthetic am.mvn");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(cmvn.add_shift.len(), 560);
        assert_eq!(cmvn.rescale.len(), 560);
        let first_before = lfr[0];
        cmvn.apply_in_place(&mut lfr);
        assert!(lfr.iter().all(|v| v.is_finite()));
        assert!((lfr[0] - (first_before - 0.5) * 0.25).abs() < 1e-5);
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_turnsense_am_mvn_cmvn_smoke() {
        use crate::engines::ort_speech::{CmvnStats, KaldiFbankExtractor};
        let Ok(body_dir) = std::env::var("WIFE_BODY_MODELS_DIR") else {
            return;
        };
        let mvn_path = std::path::Path::new(&body_dir).join(r"asr\turnsense-v1.1\am.mvn");
        if !mvn_path.is_file() {
            return;
        }
        let ext = KaldiFbankExtractor::default();
        let pcm: Vec<f32> = (0..4800)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin())
            .collect();
        let (n_frames, fb) = ext.compute_fbank(&pcm);
        let (_, mut lfr) = ext.apply_lfr(&fb, n_frames, 7, 6);
        let cmvn = CmvnStats::from_am_mvn(&mvn_path).expect("parse am.mvn");
        assert_eq!(cmvn.add_shift.len(), 560);
        assert_eq!(cmvn.rescale.len(), 560);
        cmvn.apply_in_place(&mut lfr);
        assert!(lfr.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_speaker_verifier_npy_and_cosine() {
        use crate::engines::ort_speech::{read_npy_f32, SpeakerVerifier};
        let tmp = std::env::temp_dir().join("wife_re_test_spk.npy");
        let hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }            \n";
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\x93NUMPY\x01\x00");
        raw.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        raw.extend_from_slice(hdr);
        for v in [1.0f32, 0.0, 0.0, 0.0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&tmp, raw).unwrap();
        let parsed = read_npy_f32(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(parsed, vec![1.0, 0.0, 0.0, 0.0]);

        let ver = SpeakerVerifier::from_vectors(vec![("master".into(), parsed)]);
        assert!(ver.verify(&[2.0, 0.0, 0.0, 0.0], 0.8).0);
        assert!(!ver.verify(&[0.0, 1.0, 0.0, 0.0], 0.8).0);
    }

    #[test]
    fn test_embedding_cache_and_sensory_intuition_guards() {
        use crate::engines::memory_cache::EmbeddingCache;
        use wife_mind::intuition::{unit, IntuitionEmbedder, SensoryIntuition};
        use wife_mind::memory::EmbedClient;

        let cache = EmbeddingCache::new("embedding-gemma", 2);
        assert!(cache.embed_sync_optional("missing").is_none());
        assert!(<EmbeddingCache as EmbedClient>::embed(&cache, &["missing".into()], true).is_err());

        cache.put("a".into(), vec![1.0, 0.0]);
        cache.put("b".into(), vec![0.0, 1.0]);
        assert!(cache.get_cached("a").is_some());
        cache.put("c".into(), vec![1.0, 1.0]);
        assert!(cache.get_cached("a").is_some());
        assert!(cache.get_cached("b").is_none());

        struct MockIntuitionEmb;
        impl IntuitionEmbedder for MockIntuitionEmb {
            fn name(&self) -> &str {
                "mock-mini"
            }
            fn embed_similarity(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                let anchors: serde_json::Value =
                    serde_json::from_str(wife_core::embedded_assets::INTUITION_ANCHORS_JSON)?;
                let protos = anchors["prototypes"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing prototypes"))?;
                let dim = protos.len() + 2;
                Ok(texts
                    .iter()
                    .map(|t| {
                        let mut v = vec![0.0f32; dim];
                        if let Some(idx) = protos.iter().position(|p| {
                            p["phrases"]
                                .as_array()
                                .is_some_and(|ps| ps.iter().any(|ph| ph.as_str() == Some(t)))
                        }) {
                            v[idx] = 1.0;
                        } else {
                            v[dim - 1] = 1.0;
                        }
                        unit(&v)
                    })
                    .collect())
            }
        }

        let anchors: serde_json::Value =
            serde_json::from_str(wife_core::embedded_assets::INTUITION_ANCHORS_JSON).unwrap();
        let first_phrase = |name: &str| -> String {
            anchors["prototypes"]
                .as_array()
                .and_then(|arr| arr.iter().find(|p| p["name"] == name))
                .and_then(|p| p["phrases"].as_array())
                .and_then(|ps| ps.first())
                .and_then(|v| v.as_str())
                .unwrap()
                .to_string()
        };
        let scared_input = first_phrase("fear_bug");
        let calm_input = first_phrase("calm_nature");
        let intui = SensoryIntuition::new(Some(Arc::new(MockIntuitionEmb)), None);
        assert_eq!(
            intui
                .react(&scared_input, "VS Code.exe", None, None, Some(100.0))
                .expect("high-margin match")
                .feeling,
            "scared"
        );
        let m = intui
            .react(&calm_input, "notepad.exe", None, None, Some(100.0))
            .expect("should match relaxed");
        assert_eq!(m.feeling, "relaxed");
        assert!(intui
            .react(&calm_input, "notepad.exe", None, None, Some(105.0))
            .is_none());
    }

    #[test]
    fn test_on_demand_vision_gate_zero_idle() {
        use crate::senses::screen::OnDemandVisionGate;
        let mut gate = OnDemandVisionGate::new(false, 30.0);
        assert!(!gate.should_attach_screen(true));
        gate.set_sees_screen(true);
        assert!(gate.should_attach_screen(true));
    }
}
