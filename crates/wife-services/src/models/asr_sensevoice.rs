//! Layer 0 (`models/asr_sensevoice`): Pure-CPU ONNX `SenseVoiceSmall` streaming ASR + CTC decoder (0 VRAM).

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use wife_core::cpu_topology::CpuLane;
use wife_infer::onnx_simd::{NativeOnnxSession, OnnxInput};

use crate::models::audio_dsp::{CmvnStats, KaldiFbankExtractor};
use crate::models::traits::AsrEngine;
use crate::models::turn_sense::PcmSpan;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SenseVoiceResult {
    pub raw: String,
    pub text: String,
    pub language: String,
    pub emotion: String,
    pub audio_events: Vec<String>,
    pub music: bool,
    /// SenseVoice classified the clip as `<|nospeech|>` / `<|noise|>`: no speech detected.
    #[serde(default)]
    pub no_speech: bool,
    /// SenseVoice detected speech mixed with significant background noise (`<|Speech_Noise|>`, token 25015).
    #[serde(default)]
    pub speech_noise: bool,
    /// Low-confidence character candidates captured during CTC decoding (e.g. `A/B` pairs) at 0 ms extra inference cost.
    #[serde(default)]
    pub low_conf_candidates: Vec<String>,
}

/// Extracts SenseVoice tags (`<|...|>` or `<...>`) and returns `(tags, text_without_tags)`.
fn extract_sensevoice_tags(raw: &str) -> (Vec<String>, String) {
    let mut tags = Vec::new();
    let mut stripped = String::with_capacity(raw.len());
    let mut i = 0usize;
    let bytes = raw.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &raw[i..];
            if let Some(after) = rest.strip_prefix("<|") {
                if let Some(end) = after.find("|>") {
                    tags.push(after[..end].to_string());
                    i += 2 + end + 2;
                    continue;
                }
            } else if let Some(end) = rest[1..].find('>') {
                let inner = &rest[1..1 + end];
                if !inner.contains('<') {
                    tags.push(inner.to_string());
                    i += 1 + end + 1;
                    continue;
                }
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }
    (tags, stripped)
}

/// Parses SenseVoice special tags (`<|zh|>`, `<|HAPPY|>`, `<|Laughter|>`, `<|BGM|>`, `<|withitn|>`...)
/// into clean text, language, emotion, and non-speech audio events.
pub fn parse_sensevoice_output(raw: &str) -> SenseVoiceResult {
    let (raw_tags, stripped_tags) = extract_sensevoice_tags(raw);
    let mut language = "unknown".to_string();
    let mut emotion = String::new();
    let mut audio_events = Vec::new();
    let mut music = false;
    let mut speech_noise = false;

    for raw_tag in raw_tags {
        let tag = raw_tag.trim().to_ascii_uppercase();
        if tag.starts_with('/') {
            continue;
        }
        if language == "unknown" {
            let lang = match tag.as_str() {
                "ZH" => Some("chinese"),
                "EN" => Some("english"),
                "JA" => Some("japanese"),
                "KO" => Some("korean"),
                "YUE" => Some("cantonese"),
                "NOSPEECH" | "NOISE" => Some("noise"),
                _ => None,
            };
            if let Some(l) = lang {
                language = l.to_string();
                continue;
            }
        }
        let emo = match tag.as_str() {
            "HAPPY" => Some("happy"),
            "SAD" => Some("sad"),
            "ANGRY" => Some("angry"),
            "NEUTRAL" => Some("neutral"),
            "FEARFUL" => Some("fearful"),
            "DISGUSTED" => Some("disgusted"),
            "SURPRISED" => Some("surprised"),
            "EMO_UNKNOWN" => Some("unknown"),
            _ => None,
        };
        if let Some(e) = emo {
            if emotion.is_empty() {
                emotion = e.to_string();
            }
            continue;
        }
        if tag == "BGM" {
            music = true;
            continue;
        }
        if tag == "SPEECH_NOISE" {
            speech_noise = true;
            if !audio_events.iter().any(|x| x == "speech_noise") {
                audio_events.push("speech_noise".to_string());
            }
            continue;
        }
        let evt = match tag.as_str() {
            "LAUGH" | "LAUGHTER" => Some("laugh"),
            "SIGH" => Some("sigh"),
            "BREATH" => Some("breath"),
            "COUGH" => Some("cough"),
            "CLAP" | "APPLAUSE" => Some("clap"),
            "CRY" | "CRYING" => Some("cry"),
            "SNEEZE" => Some("sneeze"),
            "SING" => Some("sing"),
            _ => None,
        };
        if let Some(ev) = evt {
            if !audio_events.iter().any(|x| x == ev) {
                audio_events.push(ev.to_string());
            }
        }
    }

    // Rich-text output uses emoji event markers (music, applause, laugh, cry, sneeze/cough): bucket them as events and strip them from text
    // so a standalone emoji is not mistaken for spoken words.
    for c in raw.chars() {
        let ev = match c as u32 {
            0x1f3bc => {
                music = true;
                None
            }
            0x1f44f => Some("clap"),
            0x1f600 | 0x1f606 => Some("laugh"),
            0x1f62d => Some("cry"),
            0x1f927 => Some("sneeze"),
            0x1f637 => Some("cough"),
            _ => None,
        };
        if let Some(ev) = ev {
            if !audio_events.iter().any(|x| x == ev) {
                audio_events.push(ev.to_string());
            }
        }
    }
    let stripped = crate::models::asr_guard::strip_pictographs(&stripped_tags);
    let text = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    SenseVoiceResult {
        raw: raw.to_string(),
        text,
        no_speech: language == "noise",
        speech_noise,
        language,
        emotion,
        audio_events,
        music,
        low_conf_candidates: Vec::new(),
    }
}

/// Maps language name/code to sherpa-onnx SenseVoice `language` input ID.
pub fn sensevoice_language_id(lang: &str) -> i32 {
    match lang.trim().to_ascii_lowercase().as_str() {
        "zh" | "chinese" | "cn" => 3,
        "en" | "english" => 4,
        "yue" | "cantonese" => 7,
        "ja" | "japanese" | "jp" => 11,
        "ko" | "korean" | "kr" => 12,
        "nospeech" | "noise" => 13,
        _ => 0, // auto
    }
}

/// Loads sherpa-onnx `tokens.txt` (`<token> <id>` per line) into an index-addressed table.
pub fn load_sensevoice_tokens(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path.as_ref())
        .with_context(|| format!("read tokens.txt {}", path.as_ref().display()))?;
    let mut pairs: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    for line in raw.lines() {
        let line = line.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            continue;
        }
        let Some((tok, id_str)) = line.rsplit_once(' ') else {
            continue;
        };
        if let Ok(id) = id_str.trim().parse::<usize>() {
            max_id = max_id.max(id);
            pairs.push((id, tok.to_string()));
        }
    }
    if pairs.is_empty() {
        bail!("no valid tokens parsed from {}", path.as_ref().display());
    }
    let mut table = vec![String::new(); max_id + 1];
    for (id, tok) in pairs {
        table[id] = tok;
    }
    Ok(table)
}

/// Greedy CTC decoder for SenseVoice logits `[T, vocab_size]` with `blank_id = 0`.
pub fn ctc_greedy_decode(logits: &[f32], vocab_size: usize, tokens: &[String]) -> String {
    if vocab_size == 0 || tokens.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let mut prev_id: Option<usize> = None;
    for frame in logits.chunks_exact(vocab_size) {
        let (best_id, _) = ctc_top_two(frame, false);
        if best_id != 0 && Some(best_id) != prev_id {
            if let Some(tok) = tokens.get(best_id) {
                out.push_str(tok);
            }
        }
        prev_id = Some(best_id);
    }
    out.replace(wife_infer::tokenizer::SPM_SPACE, " ")
}

// Strict comparison keeps the first index on ties. Once no candidate can be
// emitted, there is no reason to maintain a second maximum.
fn ctc_top_two(frame: &[f32], need_second: bool) -> (usize, usize) {
    let (mut best, mut next) = (0, 0);
    let (mut hi, mut lo) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in frame.iter().enumerate() {
        if v > hi {
            (next, lo) = (best, hi);
            (best, hi) = (i, v);
        } else if need_second && v > lo {
            (next, lo) = (i, v);
        }
    }
    (best, next)
}

fn low_ctc_confidence(frame: &[f32], peak: f32, threshold: f32) -> bool {
    // Preserve f32 reduction order and the strict threshold. A partial sum
    // already below the probability threshold cannot recover except via NaN.
    if !peak.is_finite() {
        return 1.0 < threshold;
    }
    let mut sum = 0.0f32;
    for (i, block) in frame.chunks(64).enumerate() {
        for &value in block {
            sum += (value - peak).exp();
        }
        if sum > 0.0 && 1.0 / sum < threshold {
            let rest = &frame[(64 * i + block.len())..];
            return 1.0 < threshold || !rest.iter().any(|v| v.is_nan());
        }
    }
    (if sum > 0.0 { 1.0 / sum } else { 1.0 }) < threshold
}

/// Greedy CTC decoder with low-confidence character candidate extraction (`0 ms`, reuses logits top-1/top-2 probabilities directly).
pub fn ctc_greedy_decode_with_candidates(
    logits: &[f32],
    vocab_size: usize,
    tokens: &[String],
    low_conf_threshold: f32,
) -> (String, Vec<String>) {
    decode_candidates(logits, vocab_size, tokens, low_conf_threshold, &|| false)
}

fn decode_candidates(
    logits: &[f32], vocab_size: usize, tokens: &[String], low_conf_threshold: f32,
    cancelled: &dyn Fn() -> bool,
) -> (String, Vec<String>) {
    if vocab_size == 0 || tokens.is_empty() {
        return (String::new(), Vec::new());
    }
    let mut out = String::new();
    let mut cands: Vec<String> = Vec::new();
    let mut prev_id: Option<usize> = None;

    for frame in logits.chunks_exact(vocab_size) {
        if cancelled() { return (String::new(), Vec::new()); }
        let (best_id, second_id) = ctc_top_two(frame, cands.len() < 3);
        if best_id != 0 && Some(best_id) != prev_id {
            if let Some(tok) = tokens.get(best_id) {
                out.push_str(tok);
                if cands.len() < 3 && !tok.starts_with("<|") && second_id != 0 {
                    if let Some(alt_tok) = tokens.get(second_id) {
                        if !alt_tok.starts_with("<|")
                            && low_ctc_confidence(frame, frame[best_id], low_conf_threshold)
                        {
                            let a = tok.replace(wife_infer::tokenizer::SPM_SPACE, "").trim().to_string();
                            let b = alt_tok.replace(wife_infer::tokenizer::SPM_SPACE, "").trim().to_string();
                            if !a.is_empty() && !b.is_empty() && !b.starts_with("<|") && a != b {
                                let pair = format!("{a}/{b}");
                                if !cands.contains(&pair) {
                                    cands.push(pair);
                                }
                            }
                        }
                    }
                }
            }
        }
        prev_id = Some(best_id);
    }
    (out.replace(wife_infer::tokenizer::SPM_SPACE, " "), cands)
}



/// Formats a `0 ms` dual-ASR disagreement hint (omits candidate clause when none exist).
pub fn format_asr_alt_hint(alt_text: &str, low_conf_candidates: &[String]) -> String {
    let alt = alt_text.trim();
    if alt.is_empty() {
        return String::new();
    }
    let cands: Vec<&str> = low_conf_candidates
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if cands.is_empty() {
        wife_i18n::global().her().fmt_asr_cue_alt(alt).into_string()
    } else {
        wife_i18n::global().her().fmt_asr_cue_alt_cands(alt, &cands.join(", ")).into_string()
    }
}

/// Native in-process CPU SenseVoiceSmall ONNX recognizer (`sensevoice-onnx/model.int8.onnx`, 0 VRAM).
pub struct SenseVoiceOrt {
    sess: NativeOnnxSession,
    tokens: Vec<String>,
    cmvn: Option<CmvnStats>,
    fbank: KaldiFbankExtractor,
}

impl SenseVoiceOrt {
    pub fn load(
        model_path: impl AsRef<Path>,
        tokens_path: impl AsRef<Path>,
        mvn_path: Option<&Path>,
        threads: usize,
    ) -> Result<Self> {
        let sess = crate::models::load_onnx_session(model_path, CpuLane::Realtime, threads.max(1))?;
        let tokens = load_sensevoice_tokens(tokens_path)?;
        let cmvn = match mvn_path {
            Some(p) if p.is_file() => Some(CmvnStats::from_am_mvn(p)?),
            _ => None,
        };
        Ok(Self {
            sess,
            tokens,
            cmvn,
            fbank: KaldiFbankExtractor::default(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Transcribes 16 kHz float32 `[-1.0, 1.0]` mono audio and parses language/emotion/event tags.
    pub fn transcribe(
        &self,
        pcm_f32: &[f32],
        language: &str,
        use_itn: bool,
    ) -> Result<SenseVoiceResult> {
        self.transcribe_span(pcm_f32, language, use_itn, None, &|| false)
    }

    pub(crate) fn transcribe_span(
        &self, pcm: &[f32], language: &str, use_itn: bool,
        span: Option<&PcmSpan>, cancelled: &dyn Fn() -> bool,
    ) -> Result<SenseVoiceResult> {
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let raw_fb = match span {
            Some(span) => span.raw_features(&self.fbank, pcm, cancelled),
            None => Arc::new(self.fbank.compute_fbank(pcm).1),
        };
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let n_frames = raw_fb.len() / self.fbank.n_mels;
        if n_frames == 0 {
            return Ok(SenseVoiceResult::default());
        }
        let (t_lfr, mut feats) = self.fbank.apply_lfr(&raw_fb, n_frames, 7, 6);
        if let Some(cmvn) = &self.cmvn {
            cmvn.apply_in_place(&mut feats);
        }
        let x_shape = [1i64, t_lfr as i64, 560];
        let x_len = [t_lfr as i32];
        let lang = [sensevoice_language_id(language)];
        let text_norm = [if use_itn { 14i32 } else { 15i32 }];
        let s1 = [1i64];
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let outs = self.sess.run_cancellable(
            &[
                OnnxInput::SharedF32 {
                    name: "x",
                    data: Arc::new(feats),
                    shape: &x_shape,
                },
                OnnxInput::I32 {
                    name: "x_length",
                    data: &x_len,
                    shape: &s1,
                },
                OnnxInput::I32 {
                    name: "language",
                    data: &lang,
                    shape: &s1,
                },
                OnnxInput::I32 {
                    name: "text_norm",
                    data: &text_norm,
                    shape: &s1,
                },
            ],
            &["logits"],
            cancelled,
        )?;
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let (raw, low_conf_candidates) =
            decode_candidates(&outs[0], self.tokens.len(), &self.tokens, 0.65, cancelled);
        anyhow::ensure!(!cancelled(), "obsolete ASR request");
        let mut parsed = parse_sensevoice_output(&raw);
        parsed.low_conf_candidates = low_conf_candidates;
        Ok(parsed)
    }
}

impl AsrEngine for SenseVoiceOrt {
    fn transcribe_pcm16k(&self, samples: &[f32]) -> Result<String> {
        Ok(self.transcribe(samples, "auto", true)?.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::NativeAsrPaths;
    use std::f32::consts::PI;
    use std::path::PathBuf;

    #[test]
    fn voicehost_ctc_keeps_ties_tags_blank_resets_and_strict_confidence() {
        let tokens = ["", "A", "B", "<|Speech|>"].map(String::from);
        let tied = [0.0, 2.0, 2.0, 0.0];
        let blank = [3.0, 2.0, 1.0, 0.0];
        let tag = [0.0, 1.0, 2.0, 3.0];
        let frames = [tied, tied, blank, tied, tag].concat();
        let (text, candidates) = ctc_greedy_decode_with_candidates(&frames, 4, &tokens, 0.65);
        assert_eq!(text, "AA<|Speech|>");
        assert_eq!(text, ctc_greedy_decode(&frames, 4, &tokens));
        assert_eq!(candidates, ["A/B"]);
        let mut row = vec![-15.0f32; 513];
        row[1] = 0.0;
        row[2] = -0.6;
        let threshold = 1.0 / row.iter().map(|v| v.exp()).sum::<f32>();
        assert!(!low_ctc_confidence(&row, 0.0, threshold));
        assert!(low_ctc_confidence(&row, 0.0, f32::from_bits(threshold.to_bits() + 1)));
        row[512] = f32::NAN;
        assert!(!low_ctc_confidence(&row, 0.0, 0.95));
    }


    #[test]
    fn test_sensevoice_tag_parsing_and_ctc_decode() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/asr_native_cjk.json")).unwrap();
        assert_eq!(sensevoice_language_id("yue"), 7);
        assert_eq!(sensevoice_language_id("cantonese"), 7);
        let sn = parse_sensevoice_output("<|zh|><|SAD|><|Speech_Noise|><|withitn|>hello");
        assert!(sn.speech_noise);
        assert_eq!(sn.emotion, "sad");
        assert!(sn.audio_events.iter().any(|e| e == "speech_noise"));
        assert_eq!(parse_sensevoice_output(fx["sv_yue_input"].as_str().unwrap()).language, "cantonese");
        let parsed = parse_sensevoice_output(fx["sv_zh_input"].as_str().unwrap());
        assert_eq!(parsed.language, "chinese");
        assert_eq!(parsed.emotion, "happy");
        assert_eq!(parsed.audio_events, vec!["laugh"]);
        assert!(parsed.music);
        assert_eq!(parsed.text, fx["sv_zh_expected"].as_str().unwrap());

        // CTC greedy collapse test: blank=0, duplicates collapsed, SentencePiece 'SPM:' -> space
        let tokens = vec![
            "<unk>".to_string(),
            "<|en|>".to_string(),
            format!("{}hello", wife_infer::tokenizer::SPM_SPACE),
            format!("{}world", wife_infer::tokenizer::SPM_SPACE),
        ];
        // 5 frames: [1, 1, 0, 2, 3]
        let logits = vec![
            0.0, 5.0, 0.0, 0.0, // <|en|>
            0.0, 4.0, 0.0, 0.0, // dup <|en|>
            9.0, 0.0, 0.0, 0.0, // blank
            0.0, 0.0, 6.0, 0.0, // SPM:hello
            0.0, 0.0, 0.0, 7.0, // SPM:world
        ];
        let raw = ctc_greedy_decode(&logits, 4, &tokens);
        let decoded = parse_sensevoice_output(&raw);
        assert_eq!(decoded.language, "english");
        assert_eq!(decoded.text, "hello world");
    }

    #[test]
    #[ignore = "requires local model weights (run with --release -- --ignored)"]
    fn test_real_sensevoice_ort_smoke() {
        // In-process CPU SenseVoice ONNX SIMD smoke (zero external DLL)
        let (onnx_path, tokens_path, mvn_path) = if let Ok(models_dir) = std::env::var("WIFE_BODY_MODELS_DIR") {
            let dir = PathBuf::from(models_dir).join(r"asr\sensevoice-onnx");
            (dir.join("model.int8.onnx"), dir.join("tokens.txt"), dir.join("am.mvn"))
        } else {
            let paths = NativeAsrPaths::default();
            (paths.sensevoice_onnx, paths.sensevoice_tokens, paths.sensevoice_mvn)
        };
        if !onnx_path.is_file() || !tokens_path.is_file() {
            return;
        }
        let sv = SenseVoiceOrt::load(
            &onnx_path,
            &tokens_path,
            mvn_path.is_file().then_some(mvn_path.as_path()),
            4,
        )
        .expect("load SenseVoiceOrt");
        let tone: Vec<f32> = (0..8000)
            .map(|i| 0.05 * (2.0 * PI * 300.0 * (i as f32) / 16000.0).sin())
            .collect();
        let res = sv.transcribe(&tone, "auto", true).expect("SenseVoice CPU run");
        assert!(!res.raw.is_empty());
    }


    #[test]
    fn test_dual_asr_preserves_alternative_and_low_conf_candidates() {

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/asr_native_cjk.json")).unwrap();
        let alt_text = fx["alt_text"].as_str().unwrap();
        let alt_cands: Vec<String> = fx["alt_candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        // Build 0 ms supplementary hint (with and without low-confidence character candidates).
        let her = wife_i18n::global().her();
        assert_eq!(
            format_asr_alt_hint(alt_text, &[]),
            her.fmt_asr_cue_alt(alt_text).as_str()
        );
        assert_eq!(
            format_asr_alt_hint(alt_text, &alt_cands),
            her.fmt_asr_cue_alt_cands(alt_text, &alt_cands.join(", ")).as_str()
        );

        // CTC low-confidence candidate extraction (vocab: [blank, tok1, tok2]).
        let tokens: Vec<String> = fx["ctc_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        // frame 0: logits [0.0, 2.0, 1.8] -> top-1 p1 ~= 0.51 < 0.65 -> emit top-1/top-2 candidate pair.
        let logits = vec![0.0f32, 2.0, 1.8];
        let (decoded, cands) = ctc_greedy_decode_with_candidates(&logits, 3, &tokens, 0.65);
        assert_eq!(decoded, fx["ctc_decoded"].as_str().unwrap());
        let expected_cands: Vec<String> = fx["ctc_cands"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(cands, expected_cands);
    }

}
