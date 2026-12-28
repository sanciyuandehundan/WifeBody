//! Layer 0 (`engines/emotion2vec`): Pure-Rust ONNX speech emotion recognition (`emotion2vec+ Large`).
//!
//! Runs CPU-only (0 VRAM) via `wife-infer/src/onnx_simd.rs` in parallel with `CED-Mini`
//! inside the environmental perception budget.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use wife_core::home::AppHome;

use crate::engines::ort_native::{OrtInputTensor, OrtRuntime, OrtSession};
use crate::engines::traits::{SpeechEmotionRecognizer, VocalEmotionScore, ASR_SAMPLE_RATE};

pub const EMOTION2VEC_CATALOG_SLOT: &str = "asr_ser";

/// Canonical ASCII emotion labels corresponding 1:1 to `emotion2vec+ Large` output indices `0..9`.
pub const EMOTION2VEC_LABELS: [&str; 9] = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unk",
];

/// Maximum trailing speech waveform window passed to `emotion2vec+ Large`
/// (3.0 seconds at 16 kHz = 48,000 samples) to stay well within the `<= 2,000 ms`
/// environmental perception budget while preserving the most salient emotional prosody.
pub const EMOTION2VEC_MAX_SAMPLES: usize = ASR_SAMPLE_RATE * 3;
/// Minimum waveform window required for stable speech emotion recognition (0.1 seconds).
pub const EMOTION2VEC_MIN_SAMPLES: usize = ASR_SAMPLE_RATE / 10;

/// Resolves the `emotion2vec+ Large` ONNX path strictly from `model_catalog.json` + `AppHome`.
pub fn resolve_emotion2vec_model_path(home: &AppHome) -> Result<PathBuf> {
    let entry = crate::engines::model_downloader::catalog_entry(EMOTION2VEC_CATALOG_SLOT)
        .context("missing asr_ser entry in model_catalog.json")?;
    let onnx_file = entry
        .files
        .iter()
        .find(|f| f.rel_path.ends_with(".onnx"))
        .context("missing ONNX file entry in asr_ser catalog slot")?;
    let rel = PathBuf::from(&entry.rel_dir).join(&onnx_file.rel_path);
    Ok(home
        .find_model_path(&rel)
        .unwrap_or_else(|| home.models_dir().join(&rel)))
}

/// Pure-CPU ONNX `emotion2vec+ Large` speech emotion recognizer (0 VRAM).
pub struct Emotion2VecOrt {
    sess: OrtSession,
}

impl Emotion2VecOrt {
    pub fn load(rt: &Arc<OrtRuntime>, model_path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let sess = rt.create_session(model_path, threads.max(1))?;
        Ok(Self { sess })
    }

    pub fn load_from_home(home: &AppHome, threads: usize) -> Result<Self> {
        let path = resolve_emotion2vec_model_path(home)?;
        let rt = if threads <= 1 {
            OrtRuntime::load_with_threads(1)?
        } else {
            OrtRuntime::load_global()?
        };
        Self::load(&rt, path, threads)
    }

    /// Classifies raw 16 kHz mono float32 PCM (`[-1, 1]`) into canonical 9-class vocal emotions.
    pub fn predict(&self, samples_16k: &[f32]) -> Result<VocalEmotionScore> {
        if samples_16k.len() < EMOTION2VEC_MIN_SAMPLES {
            bail!(
                "emotion2vec input too short ({} < {} samples)",
                samples_16k.len(),
                EMOTION2VEC_MIN_SAMPLES
            );
        }
        let window = if samples_16k.len() > EMOTION2VEC_MAX_SAMPLES {
            &samples_16k[samples_16k.len() - EMOTION2VEC_MAX_SAMPLES..]
        } else {
            samples_16k
        };
        self.predict_window(window)
    }

    fn predict_window(&self, window: &[f32]) -> Result<VocalEmotionScore> {
        let shape = [1i64, window.len() as i64];
        let outs = self.sess.run_f32_outputs(
            &[OrtInputTensor::F32 {
                name: "audio",
                data: window,
                shape: &shape,
            }],
            &["scores"],
        )?;
        let raw = outs
            .into_iter()
            .next()
            .context("emotion2vec returned empty outputs")?;
        parse_emotion2vec_scores(&raw)
    }
}

pub fn parse_emotion2vec_scores(raw: &[f32]) -> Result<VocalEmotionScore> {
    if raw.len() != EMOTION2VEC_LABELS.len() {
        bail!(
            "emotion2vec expected {} class scores, got {}",
            EMOTION2VEC_LABELS.len(),
            raw.len()
        );
    }
    if !raw.iter().all(|v| v.is_finite()) {
        bail!("emotion2vec produced non-finite scores");
    }
    let mut scores = [0.0f32; 9];
    scores.copy_from_slice(raw);
    // Normalize cleanly if a model variant emits unnormalized logits.
    let sum: f32 = scores.iter().copied().sum();
    let all_prob_range = scores.iter().all(|&v| (0.0..=1.0).contains(&v));
    if !all_prob_range || (sum - 1.0).abs() > 0.05 {
        let max_v = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut denom = 0.0f32;
        for v in &mut scores {
            *v = (*v - max_v).exp();
            denom += *v;
        }
        if denom > 0.0 && denom.is_finite() {
            for v in &mut scores {
                *v /= denom;
            }
        }
    }
    let (best_idx, best_prob) = scores
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((4, 0.0));
    Ok(VocalEmotionScore {
        label: EMOTION2VEC_LABELS[best_idx],
        confidence: best_prob,
        scores,
    })
}

impl SpeechEmotionRecognizer for Emotion2VecOrt {
    fn recognize_emotion_pcm16k(&self, samples_16k: &[f32]) -> Result<VocalEmotionScore> {
        self.predict(samples_16k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emotion2vec_score_mapping_and_catalog_resolution() {
        let mut probs = [0.02f32; 9];
        probs[3] = 0.84;
        let parsed = parse_emotion2vec_scores(&probs).unwrap();
        assert_eq!(parsed.label, "happy");
        assert!((parsed.confidence - 0.84).abs() < 1e-4);

        let home = AppHome::from_root(PathBuf::from("wife_root"));
        let resolved = resolve_emotion2vec_model_path(&home).expect("asr_ser catalog entry");
        assert!(resolved
            .to_string_lossy()
            .replace('\\', "/")
            .ends_with("asr/emotion2vec-plus-large/emotion2vec_plus_large.onnx"));
    }

    #[test]
    #[ignore = "requires staged emotion2vec+ Large ONNX model and real WAV"]
    fn test_real_emotion2vec_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let model_path = models_root.join("asr").join("emotion2vec-plus-large").join("emotion2vec_plus_large.onnx");
        anyhow::ensure!(model_path.is_file(), "missing {}", model_path.display());

        let wav_path = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV to a 16-bit PCM WAV file"))?,
        );
        let pcm = crate::engines::ort_speech::load_wav_mono_16k_f32(&wav_path)?;
        let rt = OrtRuntime::load_with_threads(8)?;
        let t_load = std::time::Instant::now();
        let ser = Emotion2VecOrt::load(&rt, &model_path, 8)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t0 = std::time::Instant::now();
        let pred = ser.predict(&pcm)?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let sum: f32 = pred.scores.iter().copied().sum();
        println!(
            "[SMOKE emotion2vec+] load={load_ms:.1}ms infer={infer_ms:.1}ms label={} conf={:.4} sum={sum:.4} scores={:?}",
            pred.label, pred.confidence, pred.scores
        );
        assert!(
            infer_ms <= 2000.0,
            "emotion2vec+ bounded-window latency {infer_ms:.1} ms exceeded 2000 ms budget"
        );
        assert!(pred.scores.iter().all(|v| v.is_finite()));
        assert!((sum - 1.0).abs() < 1e-2);
        assert!(EMOTION2VEC_LABELS.contains(&pred.label));
        if pcm.len() > EMOTION2VEC_MAX_SAMPLES {
            let start = std::time::Instant::now();
            let full = ser.predict_window(&pcm)?;
            let full_ms = start.elapsed().as_secs_f64() * 1e3;
            assert!(full.scores.iter().all(|v| v.is_finite()));
            assert!((full.scores.iter().sum::<f32>() - 1.0).abs() < 1e-2);
            println!("[SMOKE emotion2vec+ full] samples={} infer={full_ms:.1}ms scores={:?}", pcm.len(), full.scores);
        }
        Ok(())
    }
}
