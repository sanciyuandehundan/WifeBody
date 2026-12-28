//! Layer 0 (`engines/livekit_turn`): Pure-Rust ONNX semantic end-of-turn detector
//! (`LiveKit Turn Detector v0.4.1-intl`, ~55-95 ms CPU, 0 VRAM).
//!
//! Cascades strictly behind `TurnSense v1.1`: `TurnSense` filters non-speech (`invalid` coughs/sighs)
//! and captures clear acoustic completions; when `TurnSense` is uncertain and ASR text is available,
//! `LiveKitTurnOrt` confirms semantic turn completion using language-calibrated thresholds.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use wife_core::home::AppHome;
use wife_infer::Qwen4Tokenizer;

use crate::engines::ort_native::{OrtInputTensor, OrtRuntime, OrtSession};
use crate::engines::traits::SemanticTurnEngine;

pub const LIVEKIT_TURN_CATALOG_SLOT: &str = "asr_turn_semantic";
pub const LIVEKIT_DEFAULT_THRESHOLD: f32 = 0.011;
const LIVEKIT_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Deserialize)]
struct LanguageThresholdEntry {
    threshold: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveKitTurnPrediction {
    pub probability: f32,
    pub threshold: f32,
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveKitTurnPaths {
    pub model_onnx: PathBuf,
    pub tokenizer_json: PathBuf,
    pub languages_json: PathBuf,
}

/// Resolves `LiveKit Turn v0.4.1-intl` asset paths strictly from `model_catalog.json` + `AppHome`.
pub fn resolve_livekit_turn_paths(home: &AppHome) -> Result<LiveKitTurnPaths> {
    let entry = crate::engines::model_downloader::catalog_entry(LIVEKIT_TURN_CATALOG_SLOT)
        .context("missing asr_turn_semantic entry in model_catalog.json")?;
    let resolve_suffix = |suffix: &str| -> Result<PathBuf> {
        let f = entry
            .files
            .iter()
            .find(|f| f.rel_path.ends_with(suffix))
            .with_context(|| format!("missing {suffix} in asr_turn_semantic catalog slot"))?;
        let rel = PathBuf::from(&entry.rel_dir).join(&f.rel_path);
        Ok(home
            .find_model_path(&rel)
            .unwrap_or_else(|| home.models_dir().join(&rel)))
    };
    Ok(LiveKitTurnPaths {
        model_onnx: resolve_suffix(".onnx")?,
        tokenizer_json: resolve_suffix("tokenizer.json")?,
        languages_json: resolve_suffix("languages.json")?,
    })
}

/// Normalize BCP-47 / locale / SenseVoice language tags (`"zh-CN"`, `"chinese"`, `"ja_JP"`,
/// `"japanese"`, `"auto"`) to canonical `languages.json` keys.
pub fn normalize_turn_lang(lang: &str) -> String {
    let trimmed = lang.trim().to_ascii_lowercase();
    if trimmed.is_empty() || matches!(trimmed.as_str(), "auto" | "unknown" | "noise") {
        return "en".to_string();
    }
    let primary = trimmed.split(['-', '_']).next().unwrap_or("en");
    match primary {
        "zh" | "chinese" | "cantonese" | "yue" => "zh",
        "ja" | "jp" | "japanese" => "ja",
        "en" | "english" => "en",
        "ko" | "korean" => "ko",
        "de" | "german" => "de",
        "fr" | "french" => "fr",
        "es" | "spanish" => "es",
        "it" | "italian" => "it",
        "pt" | "portuguese" => "pt",
        "ru" | "russian" => "ru",
        "nl" | "dutch" => "nl",
        "tr" | "turkish" => "tr",
        "id" | "indonesian" => "id",
        "hi" | "hindi" => "hi",
        other => other,
    }
    .to_string()
}

/// Pure-Rust CPU ONNX `LiveKit Turn Detector v0.4.1-intl` engine (0 VRAM).
pub struct LiveKitTurnOrt {
    sess: OrtSession,
    tokenizer: Qwen4Tokenizer,
    thresholds: HashMap<String, f32>,
}

impl LiveKitTurnOrt {
    pub fn load(
        rt: &Arc<OrtRuntime>,
        paths: &LiveKitTurnPaths,
        threads: usize,
    ) -> Result<Self> {
        let sess = rt.create_session(&paths.model_onnx, threads.max(1))?;
        let tokenizer = Qwen4Tokenizer::from_tokenizer_json_file(&paths.tokenizer_json)?;
        let raw_langs = std::fs::read_to_string(&paths.languages_json).with_context(|| {
            format!("read LiveKit languages.json {}", paths.languages_json.display())
        })?;
        let parsed: HashMap<String, LanguageThresholdEntry> =
            serde_json::from_str(&raw_langs).context("parse LiveKit languages.json")?;
        let thresholds = parsed
            .into_iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.threshold))
            .collect();
        Ok(Self {
            sess,
            tokenizer,
            thresholds,
        })
    }

    pub fn load_from_home(home: &AppHome, threads: usize) -> Result<Self> {
        let paths = resolve_livekit_turn_paths(home)?;
        let rt = if threads <= 1 {
            OrtRuntime::load_with_threads(1)?
        } else {
            OrtRuntime::load_global()?
        };
        Self::load(&rt, &paths, threads)
    }

    pub fn threshold_for_lang(&self, lang: &str) -> f32 {
        let key = normalize_turn_lang(lang);
        self.thresholds
            .get(&key)
            .copied()
            .unwrap_or(LIVEKIT_DEFAULT_THRESHOLD)
    }

    /// Evaluates end-of-turn probability for `text` under `<|im_start|>user\n{trimmed_text}`.
    pub fn predict(&self, text: &str, lang: &str) -> Result<LiveKitTurnPrediction> {
        let trimmed = text.trim();
        let threshold = self.threshold_for_lang(lang);
        if trimmed.is_empty() {
            return Ok(LiveKitTurnPrediction {
                probability: 0.0,
                threshold,
                complete: false,
            });
        }
        let prompt = format!("<|im_start|>user\n{trimmed}");
        let mut ids: Vec<i64> = self
            .tokenizer
            .encode(&prompt)
            .into_iter()
            .map(|id| id as i64)
            .collect();
        if ids.is_empty() {
            bail!("LiveKit turn tokenizer produced empty token sequence");
        }
        if ids.len() > LIVEKIT_MAX_TOKENS {
            let drain_n = ids.len() - LIVEKIT_MAX_TOKENS;
            ids.drain(..drain_n);
        }
        let seq = ids.len();
        let shape = [1i64, seq as i64];
        let outs = self.sess.run_f32_outputs(
            &[OrtInputTensor::I64 {
                name: "input_ids",
                data: &ids,
                shape: &shape,
            }],
            &["prob"],
        )?;
        let probs = outs
            .into_iter()
            .next()
            .context("LiveKit turn model returned empty outputs")?;
        let prob = *probs
            .last()
            .context("LiveKit turn prob tensor was empty")?;
        if !prob.is_finite() {
            bail!("LiveKit turn returned non-finite probability");
        }
        Ok(LiveKitTurnPrediction {
            probability: prob,
            threshold,
            complete: prob >= threshold,
        })
    }

    pub fn is_complete(&self, text: &str, lang: &str) -> Result<bool> {
        Ok(self.predict(text, lang)?.complete)
    }
}

impl SemanticTurnEngine for LiveKitTurnOrt {
    fn semantic_completion_probability(&self, text: &str, lang: &str) -> Result<(f32, bool)> {
        let pred = self.predict(text, lang)?;
        Ok((pred.probability, pred.complete))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn livekit_turn_catalog_paths_and_lang_normalization() {
        assert_eq!(normalize_turn_lang("zh-CN"), "zh");
        assert_eq!(normalize_turn_lang("chinese"), "zh");
        assert_eq!(normalize_turn_lang("cantonese"), "zh");
        assert_eq!(normalize_turn_lang("ja_JP"), "ja");
        assert_eq!(normalize_turn_lang("japanese"), "ja");
        assert_eq!(normalize_turn_lang("korean"), "ko");
        assert_eq!(normalize_turn_lang("unknown"), "en");
        assert_eq!(normalize_turn_lang("auto"), "en");

        let home = AppHome::from_root(PathBuf::from("wife_root"));
        let paths = resolve_livekit_turn_paths(&home).expect("asr_turn_semantic catalog entry");
        assert!(paths
            .model_onnx
            .to_string_lossy()
            .replace('\\', "/")
            .ends_with("asr/livekit-turn/model_q8.onnx"));
        assert!(paths
            .languages_json
            .to_string_lossy()
            .replace('\\', "/")
            .ends_with("asr/livekit-turn/languages.json"));
    }

    #[test]
    #[ignore = "requires staged LiveKit Turn v0.4.1-intl ONNX model"]
    fn test_real_livekit_turn_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let dir = models_root.join(r"asr\livekit-turn");
        let paths = LiveKitTurnPaths {
            model_onnx: dir.join("model_q8.onnx"),
            tokenizer_json: dir.join("tokenizer.json"),
            languages_json: dir.join("languages.json"),
        };
        anyhow::ensure!(paths.model_onnx.is_file(), "missing {}", paths.model_onnx.display());

        let rt = OrtRuntime::load_with_threads(4)?;
        let t_load = std::time::Instant::now();
        let lk = LiveKitTurnOrt::load(&rt, &paths, 4)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t0 = std::time::Instant::now();
        let complete = lk.predict("What time is dinner tonight?", "en")?;
        let ms_complete = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let incomplete = lk.predict("I was thinking maybe we could", "en")?;
        let ms_incomplete = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "[SMOKE LiveKitTurn] load={load_ms:.1}ms complete={:.5} ({ms_complete:.1}ms, thr={:.4}) incomplete={:.5} ({ms_incomplete:.1}ms)",
            complete.probability, complete.threshold, incomplete.probability
        );
        assert!(complete.probability.is_finite());
        assert!(incomplete.probability.is_finite());
        assert!(
            complete.probability > incomplete.probability,
            "expected complete ({}) > incomplete ({})",
            complete.probability,
            incomplete.probability
        );
        Ok(())
    }
}
