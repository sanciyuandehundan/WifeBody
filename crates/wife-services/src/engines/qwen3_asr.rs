//! Layer 0 (`engines/qwen3_asr`): Pure-Rust ONNX `Qwen3-ASR-0.6B-ONNX-INT4` high-accuracy ASR engine.
//!
//! Runs cancellable high-accuracy and hotword transcription on the shared
//! CPU pool, independent of interactive mic and loopback capture.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use parking_lot::RwLock;
use serde::Deserialize;
use wife_core::home::AppHome;
use wife_infer::cpu_simd::{dot_f32_simd, f16_to_f32, ECoreThreadPool};
use wife_infer::Qwen4Tokenizer;

use crate::engines::ort_native::{OrtFeedback, OrtInputTensor, OrtRuntime, OrtSession};
use crate::engines::traits::{AsrEngine, ASR_SAMPLE_RATE};

pub const QWEN3_ASR_CATALOG_SLOT: &str = "asr_high_accuracy";
const QWEN3_MAX_AUDIO_SAMPLES: usize = ASR_SAMPLE_RATE * 30;
const QWEN3_DECODE_RUNAWAY_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Deserialize)]
struct Qwen3AsrConfig {
    decoder: Qwen3DecoderConfig,
    special_tokens: Qwen3SpecialTokens,
}

#[derive(Debug, Clone, Deserialize)]
struct Qwen3DecoderConfig {
    num_layers: usize,
    hidden_size: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct Qwen3SpecialTokens {
    eos_token_ids: Vec<u32>,
    audio_start_token_id: u32,
    audio_end_token_id: u32,
    audio_pad_token_id: u32,
    asr_text_token_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3AsrPaths {
    pub config_json: PathBuf,
    pub tokenizer_json: PathBuf,
    pub encoder_onnx: PathBuf,
    pub decoder_onnx: PathBuf,
    pub embed_tokens_bin: PathBuf,
}

impl Qwen3AsrPaths {
    pub fn from_dir(dir: impl AsRef<Path>) -> Self {
        let d = dir.as_ref();
        Self {
            config_json: d.join("config.json"),
            tokenizer_json: d.join("tokenizer.json"),
            encoder_onnx: d.join("encoder.int4.onnx"),
            decoder_onnx: d.join("decoder_merged.int4.onnx"),
            embed_tokens_bin: d.join("embed_tokens.bin"),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.config_json.is_file()
            && self.tokenizer_json.is_file()
            && self.encoder_onnx.is_file()
            && self.decoder_onnx.is_file()
            && self.embed_tokens_bin.is_file()
    }
}

/// Resolves `Qwen3-ASR-0.6B-ONNX-INT4` asset paths strictly from `model_catalog.json` + `AppHome`.
pub fn resolve_qwen3_asr_paths(home: &AppHome) -> Result<Qwen3AsrPaths> {
    let entry = crate::engines::model_downloader::catalog_entry(QWEN3_ASR_CATALOG_SLOT)
        .context("missing asr_high_accuracy entry in model_catalog.json")?;
    let resolve_name = |name: &str| -> Result<PathBuf> {
        let f = entry
            .files
            .iter()
            .find(|f| f.rel_path == name)
            .with_context(|| format!("missing {name} in asr_high_accuracy catalog slot"))?;
        let rel = PathBuf::from(&entry.rel_dir).join(&f.rel_path);
        Ok(home
            .find_model_path(&rel)
            .unwrap_or_else(|| home.models_dir().join(&rel)))
    };
    Ok(Qwen3AsrPaths {
        config_json: resolve_name("config.json")?,
        tokenizer_json: resolve_name("tokenizer.json")?,
        encoder_onnx: resolve_name("encoder.int4.onnx")?,
        decoder_onnx: resolve_name("decoder_merged.int4.onnx")?,
        embed_tokens_bin: resolve_name("embed_tokens.bin")?,
    })
}

/// Precomputed Whisper 128-mel Slaney log-mel frontend (`sr=16000, n_fft=400, hop=160, n_mels=128`).
struct WhisperMel128 {
    basis: Vec<f32>,
    filters: Vec<Vec<f32>>,
}

impl WhisperMel128 {
    const FFT: usize = 400;
    const HOP: usize = 160;
    const BINS: usize = Self::FFT / 2 + 1;
    const MELS: usize = 128;

    fn new() -> Self {
        let mut basis = vec![0.0f32; Self::BINS * 2 * Self::FFT];
        for (k, row) in basis.chunks_exact_mut(2 * Self::FFT).enumerate() {
            for i in 0..Self::FFT {
                let a = std::f64::consts::TAU * i as f64 / Self::FFT as f64;
                let hann = 0.5 - 0.5 * a.cos();
                let (sin, cos) = (k as f64 * a).sin_cos();
                row[i] = (hann * cos) as f32;
                row[i + Self::FFT] = (hann * sin) as f32;
            }
        }
        // Slaney mel spacing, triangular interpolation in Hz with unit area normalization.
        let log_step = 6.4f64.ln() / 27.0;
        let top = 15.0 + 8.0f64.ln() / log_step;
        let edges: Vec<f64> = (0..Self::MELS + 2)
            .map(|i| {
                let m = i as f64 * top / (Self::MELS + 1) as f64;
                if m < 15.0 {
                    m * 200.0 / 3.0
                } else {
                    1000.0 * ((m - 15.0) * log_step).exp()
                }
            })
            .collect();
        let filters = edges
            .windows(3)
            .map(|edge| {
                let (l, c, r) = (edge[0], edge[1], edge[2]);
                (0..Self::BINS)
                    .map(|k| {
                        let hz = (k * ASR_SAMPLE_RATE) as f64 / Self::FFT as f64;
                        let tri = ((hz - l) / (c - l)).min((r - hz) / (r - c)).max(0.0);
                        (tri * 2.0 / (r - l)) as f32
                    })
                    .collect()
            })
            .collect();
        Self { basis, filters }
    }

    /// Computes channel-first `[1, 128, frames]` log-mel spectrogram matching `encoder.int4.onnx`.
    fn compute_mel_chw(&self, pcm: &[f32]) -> Result<(usize, Vec<f32>)> {
        self.compute_mel_with_pool(pcm, ECoreThreadPool::global())
    }

    fn compute_mel_with_pool(&self, pcm: &[f32], pool: &ECoreThreadPool) -> Result<(usize, Vec<f32>)> {
        anyhow::ensure!(
            pcm.len() >= Self::HOP && pcm.iter().all(|s| s.is_finite()),
            "invalid Qwen3-ASR PCM input (len={})",
            pcm.len()
        );
        let frames = pcm.len() / Self::HOP;
        let mut tf = vec![0.0; frames * Self::MELS];
        let max_idx = pcm.len() - 1;
        pool.for_chunks_mut(&mut tf, 8 * Self::MELS, |start, part| {
            let mut frame = [0.0f32; Self::FFT];
            let mut power = [0.0f32; Self::BINS];
            for (r, mel) in part.chunks_exact_mut(Self::MELS).enumerate() {
                let t = start / Self::MELS + r;
                for (i, sample) in frame.iter_mut().enumerate() {
                    let mut j = (t * Self::HOP + i).abs_diff(Self::FFT / 2);
                    if j > max_idx {
                        j = (2 * max_idx).saturating_sub(j).min(max_idx);
                    }
                    *sample = pcm[j];
                }
                for (v, row) in power.iter_mut().zip(self.basis.chunks_exact(2 * Self::FFT)) {
                    let (re, im) = row.split_at(Self::FFT);
                    *v = dot_f32_simd(re, &frame).powi(2) + dot_f32_simd(im, &frame).powi(2);
                }
                for (value, filter) in mel.iter_mut().zip(&self.filters) {
                    *value = dot_f32_simd(filter, &power).max(1e-10).log10();
                }
            }
        });
        let peak = tf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // Normalize and transpose [frames, 128] -> [128, frames].
        let mut chw = vec![0.0f32; Self::MELS * frames];
        for t in 0..frames {
            let row = &tf[t * Self::MELS..(t + 1) * Self::MELS];
            for m in 0..Self::MELS {
                chw[m * frames + t] = (row[m].max(peak - 8.0) + 4.0) * 0.25;
            }
        }
        Ok((frames, chw))
    }
}

/// Maps short language tag (`"zh"`, `"ja"`, `"en"`, etc.) to Qwen3-ASR canonical language name.
pub fn qwen3_language_name(lang: &str) -> Option<&'static str> {
    let key = lang.trim().to_ascii_lowercase();
    match key.split(['-', '_']).next().unwrap_or("") {
        "zh" | "chinese" => Some("Chinese"),
        "ja" | "japanese" => Some("Japanese"),
        "en" | "english" => Some("English"),
        "yue" | "cantonese" => Some("Cantonese"),
        "ko" | "korean" => Some("Korean"),
        _ => None,
    }
}

/// Parses Qwen3-ASR raw output (`"language Chinese<asr_text>..."`) into clean `(lang, text)`.
pub fn parse_qwen3_asr_output(raw: &str) -> (Option<String>, String) {
    let trimmed = raw.trim();
    if let Some((meta, text)) = trimmed.split_once("<asr_text>") {
        let lang = meta
            .trim()
            .strip_prefix("language ")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        return (lang, text.trim().to_string());
    }
    (None, trimmed.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3AsrResult {
    pub language: Option<String>,
    pub text: String,
    pub tokens_generated: usize,
}

/// Pure-Rust CPU ONNX `Qwen3-ASR-0.6B-ONNX-INT4` engine (0 VRAM, KV-cached, hotword-capable).
pub struct Qwen3AsrOnnx {
    cfg: Qwen3AsrConfig,
    tokenizer: Qwen4Tokenizer,
    encoder: OrtSession,
    decoder: OrtSession,
    embed_mmap: Mmap,
    mel: WhisperMel128,
    hotwords: RwLock<String>,
}

impl Qwen3AsrOnnx {
    pub fn load(rt: &Arc<OrtRuntime>, paths: &Qwen3AsrPaths, threads: usize) -> Result<Self> {
        let raw_cfg = std::fs::read_to_string(&paths.config_json)
            .with_context(|| format!("read Qwen3-ASR config {}", paths.config_json.display()))?;
        let cfg: Qwen3AsrConfig =
            serde_json::from_str(&raw_cfg).context("parse Qwen3-ASR config.json")?;
        let tokenizer = Qwen4Tokenizer::from_tokenizer_json_file(&paths.tokenizer_json)?;
        let enc_threads = threads.max(1);
        let encoder = rt.create_session(&paths.encoder_onnx, enc_threads)?;
        let decoder = rt.create_session(&paths.decoder_onnx, enc_threads)?;

        let emb_file = File::open(&paths.embed_tokens_bin).with_context(|| {
            format!("open Qwen3-ASR embed_tokens.bin {}", paths.embed_tokens_bin.display())
        })?;
        let embed_mmap = unsafe { Mmap::map(&emb_file) }.context("mmap embed_tokens.bin")?;
        let expected_bytes = cfg
            .decoder
            .vocab_size
            .checked_mul(cfg.decoder.hidden_size)
            .and_then(|n| n.checked_mul(2))
            .context("embed_tokens size overflow")?;
        anyhow::ensure!(
            embed_mmap.len() >= expected_bytes,
            "embed_tokens.bin too small ({} < {expected_bytes})",
            embed_mmap.len()
        );

        Ok(Self {
            cfg,
            tokenizer,
            encoder,
            decoder,
            embed_mmap,
            mel: WhisperMel128::new(),
            hotwords: RwLock::new(String::new()),
        })
    }

    pub fn load_from_home(home: &AppHome, threads: usize) -> Result<Self> {
        let paths = resolve_qwen3_asr_paths(home)?;
        let rt = if threads <= 1 {
            OrtRuntime::load_with_threads(1)?
        } else {
            OrtRuntime::load_global()?
        };
        Self::load(&rt, &paths, threads)
    }

    /// Updates default hotwords / context biasing string (e.g. her name, his name, domain terms).
    pub fn set_hotwords(&self, context: impl Into<String>) {
        *self.hotwords.write() = context.into().trim().to_string();
    }

    pub fn hotwords(&self) -> String {
        self.hotwords.read().clone()
    }

    fn lookup_token_embed(&self, token_id: u32, dst: &mut [f32]) -> Result<()> {
        let d = self.cfg.decoder.hidden_size;
        let idx = token_id as usize;
        if idx >= self.cfg.decoder.vocab_size {
            bail!(
                "Qwen3-ASR token_id {token_id} out of vocab range (vocab_size={})",
                self.cfg.decoder.vocab_size
            );
        }
        if dst.len() < d {
            bail!(
                "Qwen3-ASR embed destination len {} < hidden_size {d}",
                dst.len()
            );
        }
        let byte_off = idx
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .context("Qwen3-ASR embed byte offset overflow")?;
        let end = byte_off
            .checked_add(d * 2)
            .context("Qwen3-ASR embed slice end overflow")?;
        if end > self.embed_mmap.len() {
            bail!(
                "Qwen3-ASR embed slice [{byte_off}..{end}] exceeds mmap len {}",
                self.embed_mmap.len()
            );
        }
        let slice = &self.embed_mmap[byte_off..end];
        for (o, c) in dst[..d].iter_mut().zip(slice.chunks_exact(2)) {
            *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
        }
        Ok(())
    }

    /// Builds `(prompt_ids, audio_start_idx, n_audio)` so audio embeddings are placed strictly
    /// at `[audio_start_idx .. audio_start_idx + n_audio]` regardless of hotwords content.
    fn build_prompt_ids(&self, n_audio: usize, lang: &str, hotwords: &str) -> (Vec<u32>, usize, usize) {
        let st = &self.cfg.special_tokens;
        let sys_prompt = format!("<|im_start|>system\n{hotwords}<|im_end|>\n<|im_start|>user\n");
        let mut ids = self.tokenizer.encode(&sys_prompt);
        ids.push(st.audio_start_token_id);
        let audio_start = ids.len();
        ids.resize(ids.len() + n_audio, st.audio_pad_token_id);
        ids.push(st.audio_end_token_id);
        match qwen3_language_name(lang) {
            Some(lang_name) => {
                let prefix = format!("<|im_end|>\n<|im_start|>assistant\nlanguage {lang_name}");
                ids.extend(self.tokenizer.encode(&prefix));
                ids.push(st.asr_text_token_id);
            }
            None => {
                ids.extend(self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"));
            }
        }
        (ids, audio_start, n_audio)
    }

    /// Transcribes 16 kHz mono float32 PCM with optional language hint (`"auto"`, `"zh"`, `"ja"`, `"en"`)
    /// and optional context/hotword biasing string.
    pub fn transcribe_with_context(
        &self,
        pcm_16k: &[f32],
        lang: &str,
        hotwords: &str,
    ) -> Result<Qwen3AsrResult> {
        self.transcribe_with_context_cancellable(pcm_16k, lang, hotwords, &|| false)
    }

    /// Cooperatively cancellable 16 kHz mono transcription (`cancelled` is polled before mel,
    /// inside encoder/prefill ONNX graphs, and on every autoregressive decode step).
    pub fn transcribe_pcm16k_cancellable(
        &self,
        pcm_16k: &[f32],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<String> {
        Ok(self
            .transcribe_with_context_cancellable(pcm_16k, "auto", "", cancelled)?
            .text)
    }

    /// Cooperatively cancellable transcription with language hint and hotword context.
    pub fn transcribe_with_context_cancellable(
        &self,
        pcm_16k: &[f32],
        lang: &str,
        hotwords: &str,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Qwen3AsrResult> {
        anyhow::ensure!(!cancelled(), "Qwen3-ASR cancelled before mel");
        let clipped = if pcm_16k.len() > QWEN3_MAX_AUDIO_SAMPLES {
            &pcm_16k[pcm_16k.len() - QWEN3_MAX_AUDIO_SAMPLES..]
        } else {
            pcm_16k
        };
        let (frames, mel_chw) = self.mel.compute_mel_chw(clipped)?;
        anyhow::ensure!(!cancelled(), "Qwen3-ASR cancelled before encoder");
        let mel_shape = [1i64, WhisperMel128::MELS as i64, frames as i64];
        let enc_outs = self.encoder.run_f32_outputs_with_shapes_cancellable(
            &[OrtInputTensor::SharedF32 {
                name: "mel",
                data: Arc::new(mel_chw),
                shape: &mel_shape,
            }],
            &["audio_features"],
            cancelled,
        )?;
        let (audio_feats, audio_shape) = enc_outs
            .into_iter()
            .next()
            .context("Qwen3-ASR encoder returned empty outputs")?;
        if audio_shape.len() != 3 || audio_shape[2] != self.cfg.decoder.hidden_size {
            bail!("unexpected Qwen3-ASR encoder output shape {:?}", audio_shape);
        }
        let n_audio = audio_shape[1];
        if n_audio == 0 {
            return Ok(Qwen3AsrResult {
                language: None,
                text: String::new(),
                tokens_generated: 0,
            });
        }
        anyhow::ensure!(!cancelled(), "Qwen3-ASR cancelled before decoder prefill");

        let ctx_str = if hotwords.trim().is_empty() {
            self.hotwords.read().clone()
        } else {
            hotwords.trim().to_string()
        };
        let (prompt_ids, audio_start, audio_len) = self.build_prompt_ids(n_audio, lang, &ctx_str);
        let d = self.cfg.decoder.hidden_size;
        let seq = prompt_ids.len();

        let mut embeds = vec![0.0f32; seq * d];
        let audio_end = audio_start + audio_len;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let dst = &mut embeds[pos * d..(pos + 1) * d];
            if pos >= audio_start && pos < audio_end {
                let a_idx = pos - audio_start;
                dst.copy_from_slice(&audio_feats[a_idx * d..(a_idx + 1) * d]);
            } else {
                self.lookup_token_embed(tid, dst)?;
            }
        }

        let pos_ids: Vec<i64> = (0..seq as i64).collect();
        let mut attn_mask = vec![0.0f32; seq * seq];
        for r in 0..seq {
            for c in (r + 1)..seq {
                attn_mask[r * seq + c] = -1.0e9;
            }
        }

        let cfg = &self.cfg.decoder;
        let kv_shape = |time| [cfg.num_layers, 1, cfg.num_key_value_heads, time, cfg.head_dim];
        let mut kv = [
            OrtFeedback::empty("past_keys", "present_keys", &kv_shape(0))?,
            OrtFeedback::empty("past_values", "present_values", &kv_shape(0))?,
        ];
        let emb_shape = [1i64, seq as i64, d as i64];
        let pos_shape = [1i64, seq as i64];
        let mask_shape = [1i64, 1, seq as i64, seq as i64];

        let prefill_outs = self.decoder.run_with_feedback(
            &[
                OrtInputTensor::SharedF32 {
                    name: "input_embeds",
                    data: Arc::new(embeds),
                    shape: &emb_shape,
                },
                OrtInputTensor::I64 {
                    name: "position_ids",
                    data: &pos_ids,
                    shape: &pos_shape,
                },
                OrtInputTensor::SharedF32 {
                    name: "attention_mask",
                    data: Arc::new(attn_mask),
                    shape: &mask_shape,
                },
            ],
            &["next_tokens"],
            &mut kv,
            cancelled,
        )?;
        let token = |outputs: &[Vec<f32>], cache: &[OrtFeedback<'_>], time| -> Result<u32> {
            for state in cache {
                anyhow::ensure!(state.shape()? == kv_shape(time), "unexpected Qwen3-ASR KV dimensions");
            }
            Ok(*outputs.first().and_then(|v| v.last()).context("empty next_tokens")? as u32)
        };
        let mut cur_tok = token(&prefill_outs, &kv, seq)?;
        let mut past_seq = seq;
        let mut generated: Vec<u32> = Vec::new();
        let mut step_embed = vec![0.0f32; d];

        while !self.cfg.special_tokens.eos_token_ids.contains(&cur_tok)
            && generated.len() < QWEN3_DECODE_RUNAWAY_MAX_TOKENS
        {
            anyhow::ensure!(!cancelled(), "Qwen3-ASR cancelled during decode");
            generated.push(cur_tok);
            self.lookup_token_embed(cur_tok, &mut step_embed)?;
            let total_seq = past_seq + 1;
            let step_pos = [past_seq as i64];
            let step_mask = vec![0.0f32; total_seq];
            let s_emb_shape = [1i64, 1, d as i64];
            let s_pos_shape = [1i64, 1];
            let s_mask_shape = [1i64, 1, 1, total_seq as i64];

            let step_outs = self.decoder.run_with_feedback(
                &[
                    OrtInputTensor::F32 {
                        name: "input_embeds",
                        data: &step_embed,
                        shape: &s_emb_shape,
                    },
                    OrtInputTensor::I64 {
                        name: "position_ids",
                        data: &step_pos,
                        shape: &s_pos_shape,
                    },
                    OrtInputTensor::F32 {
                        name: "attention_mask",
                        data: &step_mask,
                        shape: &s_mask_shape,
                    },
                ],
                &["next_tokens"],
                &mut kv,
                cancelled,
            )?;
            cur_tok = token(&step_outs, &kv, total_seq)?;
            past_seq = total_seq;
        }

        let raw_decoded = self.tokenizer.decode(&generated);
        let (detected_lang, text) = parse_qwen3_asr_output(&raw_decoded);
        let final_lang = detected_lang.or_else(|| qwen3_language_name(lang).map(str::to_string));
        Ok(Qwen3AsrResult {
            language: final_lang,
            text,
            tokens_generated: generated.len(),
        })
    }
}

/// Trait abstraction for off-hot-path high-accuracy / hotword-capable ASR engines
/// (implemented by `Qwen3AsrOnnx` and deterministic test doubles).
pub trait HighAccuracyAsrEngine: Send + Sync {
    fn transcribe_high_accuracy(
        &self,
        pcm_16k: &[f32],
        lang: &str,
        hotwords: &str,
    ) -> Result<Qwen3AsrResult> {
        self.transcribe_high_accuracy_cancellable(pcm_16k, lang, hotwords, &|| false)
    }
    fn transcribe_high_accuracy_cancellable(
        &self,
        pcm_16k: &[f32],
        lang: &str,
        hotwords: &str,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Qwen3AsrResult>;
    fn set_hotwords(&self, context: &str);
    fn hotwords(&self) -> String;
}

impl HighAccuracyAsrEngine for Qwen3AsrOnnx {
    fn transcribe_high_accuracy_cancellable(
        &self,
        pcm_16k: &[f32],
        lang: &str,
        hotwords: &str,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Qwen3AsrResult> {
        self.transcribe_with_context_cancellable(pcm_16k, lang, hotwords, cancelled)
    }

    fn set_hotwords(&self, context: &str) {
        Qwen3AsrOnnx::set_hotwords(self, context);
    }

    fn hotwords(&self) -> String {
        Qwen3AsrOnnx::hotwords(self)
    }
}

impl AsrEngine for Qwen3AsrOnnx {
    fn transcribe_pcm16k(&self, samples: &[f32]) -> Result<String> {
        Ok(self.transcribe_with_context(samples, "auto", "")?.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_frames_match_single_thread_including_reflected_edges() -> Result<()> {
        let mel = WhisperMel128::new();
        let serial = ECoreThreadPool::new(Some(1));
        let parallel = ECoreThreadPool::new(Some(4));
        let pcm: Vec<_> = (0..12_123).map(|i| ((i * 103) % 577) as f32 / 381.0 - 0.7).collect();
        for len in [160, 399, 1600, pcm.len()] {
            let (frames, expected) = mel.compute_mel_with_pool(&pcm[..len], &serial)?;
            let (actual_frames, actual) = mel.compute_mel_with_pool(&pcm[..len], &parallel)?;
            assert_eq!(frames, actual_frames);
            assert!(expected.iter().map(|v| v.to_bits()).eq(actual.iter().map(|v| v.to_bits())));
        }
        Ok(())
    }

    #[test]
    fn qwen3_asr_output_parser_and_catalog_paths() {
        let (lang, text) = parse_qwen3_asr_output("language English<asr_text>hello world ");
        assert_eq!(lang.as_deref(), Some("English"));
        assert_eq!(text, "hello world");

        let (lang2, text2) = parse_qwen3_asr_output("plain transcript");
        assert!(lang2.is_none());
        assert_eq!(text2, "plain transcript");

        let home = AppHome::from_root(PathBuf::from("wife_root"));
        let paths = resolve_qwen3_asr_paths(&home).expect("asr_high_accuracy catalog entry");
        assert!(paths
            .encoder_onnx
            .to_string_lossy()
            .replace('\\', "/")
            .ends_with("asr/qwen3-asr-0.6b-onnx/encoder.int4.onnx"));
        assert!(paths
            .decoder_onnx
            .to_string_lossy()
            .replace('\\', "/")
            .ends_with("asr/qwen3-asr-0.6b-onnx/decoder_merged.int4.onnx"));
        assert!(paths
            .embed_tokens_bin
            .to_string_lossy()
            .replace('\\', "/")
            .ends_with("asr/qwen3-asr-0.6b-onnx/embed_tokens.bin"));
    }

    #[test]
    #[ignore = "requires staged Qwen3-ASR-0.6B-ONNX-INT4 model and real WAV"]
    fn test_real_qwen3_asr_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let paths = Qwen3AsrPaths::from_dir(models_root.join("asr").join("qwen3-asr-0.6b-onnx"));
        anyhow::ensure!(paths.is_complete(), "missing Qwen3-ASR assets in {:?}", paths.encoder_onnx);

        let wav_path = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV to a 16-bit PCM WAV file"))?,
        );
        let pcm = crate::engines::ort_speech::load_wav_mono_16k_f32(&wav_path)?;
        let rt = OrtRuntime::load_with_threads(8)?;
        let t_load = std::time::Instant::now();
        let asr = Qwen3AsrOnnx::load(&rt, &paths, 8)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(asr.cfg.special_tokens.asr_text_token_id, 151704);
        assert_eq!(asr.tokenizer.encode("<asr_text>"), vec![151704]);
        let (prompt_ids, audio_start, audio_len) =
            asr.build_prompt_ids(2, "ja", "TestName <|audio_pad|>");
        assert_eq!(audio_len, 2);
        assert_eq!(prompt_ids[audio_start - 1], asr.cfg.special_tokens.audio_start_token_id);
        assert_eq!(prompt_ids[audio_start], asr.cfg.special_tokens.audio_pad_token_id);
        assert_eq!(prompt_ids[audio_start + 1], asr.cfg.special_tokens.audio_pad_token_id);
        assert_eq!(prompt_ids[audio_start + 2], asr.cfg.special_tokens.audio_end_token_id);
        assert_eq!(prompt_ids.last().copied(), Some(151704));
        let mut scratch_embed = vec![0.0f32; asr.cfg.decoder.hidden_size];
        assert!(asr
            .lookup_token_embed(asr.cfg.decoder.vocab_size as u32, &mut scratch_embed)
            .is_err());

        // Cooperative cancellation must abort promptly when already cancelled.
        let t_cancel = std::time::Instant::now();
        assert!(asr.transcribe_pcm16k_cancellable(&pcm, &|| true).is_err());
        assert!(t_cancel.elapsed().as_millis() < 200);

        let t0 = std::time::Instant::now();
        let out = asr.transcribe_with_context(&pcm, "ja", "")?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[SMOKE Qwen3-ASR-0.6B] load={load_ms:.1}ms infer={infer_ms:.1}ms lang={:?} tokens={} text={:?}",
            out.language, out.tokens_generated, out.text
        );
        assert!(!out.text.is_empty(), "expected non-empty Qwen3-ASR transcript");
        Ok(())
    }
}
