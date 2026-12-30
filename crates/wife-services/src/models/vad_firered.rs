//! Layer 0 (`models/vad_firered`): Pure-CPU ONNX `FireRedVAD` streaming voice activity detector (0 VRAM).

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use wife_core::cpu_topology::CpuLane;
use wife_infer::onnx_simd::{NativeOnnxSession, OnnxInput};

use crate::models::audio_dsp::KaldiFbankExtractor;
use crate::models::traits::VadEngine;

/// 32 ms streaming VAD frame size at 16 kHz.
pub const VAD_CHUNK_SAMPLES: usize = 512;
/// Sliding audio context retained by `FireRedVadOrt` for smooth causal DFSMN inference (256 ms).
pub const FIRERED_VAD_CONTEXT_SAMPLES: usize = 4096;


struct FireRedVadRing {
    samples: Vec<f32>,
    max_samples: usize,
}

impl FireRedVadRing {
    fn new(max_samples: usize) -> Self {
        Self {
            samples: Vec::with_capacity(max_samples + VAD_CHUNK_SAMPLES),
            max_samples: max_samples.max(VAD_CHUNK_SAMPLES),
        }
    }

    fn reset(&mut self) {
        self.samples.clear();
    }

    fn push_chunk(&mut self, chunk: &[f32]) -> usize {
        let len = chunk.len().min(VAD_CHUNK_SAMPLES);
        self.samples.extend_from_slice(&chunk[..len]);
        if self.samples.len() > self.max_samples {
            let drop_n = self.samples.len() - self.max_samples;
            self.samples.drain(..drop_n);
        }
        len
    }

    fn as_slice(&self) -> &[f32] {
        &self.samples
    }
}

/// Stateful in-process `FireRedVAD` ONNX detector (`asr/firered-vad/model.onnx`, Apache 2.0, 0 VRAM).
///
/// Maintains a compact 256 ms sliding audio ring buffer so streaming 32 ms (512-sample) chunks
/// emit smooth, calibrated 10 ms frame speech probabilities with zero boundary stutter.
pub struct FireRedVadOrt {
    sess: Arc<NativeOnnxSession>,
    fbank: KaldiFbankExtractor,
    ring: FireRedVadRing,
}

impl FireRedVadOrt {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self> {
        let sess = crate::models::load_onnx_session(model_path, CpuLane::Realtime, 1)?;
        Ok(Self::from_session(Arc::new(sess)))
    }

    pub(crate) fn from_session(sess: Arc<NativeOnnxSession>) -> Self {
        Self {
            sess,
            fbank: KaldiFbankExtractor::default(),
            ring: FireRedVadRing::new(FIRERED_VAD_CONTEXT_SAMPLES),
        }
    }

    pub fn reset(&mut self) {
        self.ring.reset();
    }

    /// Fork an isolated stateful VAD sharing the read-only ONNX session with a fresh sliding ring
    /// buffer (zero weight duplication).
    pub fn fork_state(&self) -> Self {
        Self {
            sess: Arc::clone(&self.sess),
            fbank: KaldiFbankExtractor::default(),
            ring: FireRedVadRing::new(FIRERED_VAD_CONTEXT_SAMPLES),
        }
    }

    /// Runs `FireRedVAD` over a full 16 kHz mono float32 waveform and returns 10 ms speech probabilities.
    pub fn predict_utterance(&self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let (n_frames, feats) = self.fbank.compute_fbank(pcm_16k);
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let f_shape = [1i64, n_frames as i64, self.fbank.n_mels as i64];
        let l_shape = [1i64];
        let lengths = [n_frames as i64];
        let outs = self.sess.run_f32_outputs(
            &[
                OnnxInput::SharedF32 {
                    name: "features",
                    data: Arc::new(feats),
                    shape: &f_shape,
                },
                OnnxInput::I64 {
                    name: "lengths",
                    data: &lengths,
                    shape: &l_shape,
                },
            ],
            &["probabilities"],
        )?;
        let probs = outs
            .into_iter()
            .next()
            .context("missing FireRedVAD probabilities output")?;
        if probs.is_empty() || !probs.iter().all(|v| v.is_finite()) {
            bail!("invalid FireRedVAD probabilities output");
        }
        Ok(probs)
    }

    /// Appends a 32 ms (512-sample) 16 kHz PCM chunk into the sliding context window and returns
    /// the calibrated speech probability for the newly arrived frames.
    pub fn process_chunk_512(&mut self, chunk_512: &[f32]) -> Result<f32> {
        let pushed = self.ring.push_chunk(chunk_512);
        if pushed == 0 {
            return Ok(0.0);
        }
        let probs = self.predict_utterance(self.ring.as_slice())?;
        if probs.is_empty() {
            return Ok(0.0);
        }
        let tail_frames = (pushed / self.fbank.frame_shift).max(1).min(probs.len());
        let tail = &probs[probs.len() - tail_frames..];
        let mean = tail.iter().copied().sum::<f32>() / (tail.len() as f32);
        Ok(mean.clamp(0.0, 1.0))
    }
}


impl VadEngine for FireRedVadOrt {
    fn speech_probability(&mut self, frame_512: &[f32]) -> Result<f32> {
        self.process_chunk_512(frame_512)
    }

    fn reset_state(&mut self) {
        self.reset();
    }

    fn spawn_isolated(&self) -> Option<Box<dyn VadEngine>> {
        Some(Box::new(self.fork_state()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::audio_dsp::load_wav_mono_16k_f32;
    use crate::models::traits::ASR_SAMPLE_RATE;
    use std::path::PathBuf;

    #[test]
    fn voicehost_firered_vad_ring_slides_and_resets_cleanly() {
        let mut ring = FireRedVadRing::new(1024);
        let c1: Vec<f32> = (0..512).map(|i| i as f32).collect();
        let c2: Vec<f32> = (512..1024).map(|i| i as f32).collect();
        let c3: Vec<f32> = (1024..1536).map(|i| i as f32).collect();
        assert_eq!(ring.push_chunk(&c1), 512);
        assert_eq!(ring.as_slice().len(), 512);
        ring.push_chunk(&c2);
        assert_eq!(ring.as_slice().len(), 1024);
        ring.push_chunk(&c3);
        assert_eq!(ring.as_slice().len(), 1024);
        assert_eq!(ring.as_slice()[0], 512.0);
        assert_eq!(*ring.as_slice().last().unwrap(), 1535.0);
        ring.reset();
        assert!(ring.as_slice().is_empty());
    }


    #[test]
    #[ignore = "requires staged FireRedVAD ONNX model and real WAV"]
    fn test_real_firered_vad_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let model_path = models_root.join("asr").join("firered-vad").join("model.onnx");
        anyhow::ensure!(model_path.is_file(), "missing {}", model_path.display());

        let wav_path = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV to a 16-bit PCM WAV file"))?,
        );
        let speech_pcm = load_wav_mono_16k_f32(&wav_path)?;
        let silence_pcm = vec![0.0f32; ASR_SAMPLE_RATE];

        let t_load = std::time::Instant::now();
        let vad = FireRedVadOrt::load(&model_path)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t_sp = std::time::Instant::now();
        let sp_probs = vad.predict_utterance(&speech_pcm)?;
        let sp_ms = t_sp.elapsed().as_secs_f64() * 1000.0;
        let max_speech = sp_probs.iter().copied().fold(0.0f32, f32::max);

        let t_sil = std::time::Instant::now();
        let sil_probs = vad.predict_utterance(&silence_pcm)?;
        let sil_ms = t_sil.elapsed().as_secs_f64() * 1000.0;
        let max_silence = sil_probs.iter().copied().fold(0.0f32, f32::max);

        println!(
            "[SMOKE FireRedVAD] load={load_ms:.1}ms speech_max={max_speech:.4} ({sp_ms:.2}ms, frames={}) silence_max={max_silence:.4} ({sil_ms:.2}ms)",
            sp_probs.len()
        );
        assert!(max_speech > 0.7, "expected speech prob > 0.7, got {max_speech}");
        assert!(max_silence < 0.2, "expected silence prob < 0.2, got {max_silence}");
        Ok(())
    }

}
