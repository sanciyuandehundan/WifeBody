use crate::core_types::clock::now_secs;
use crate::core_types::emotion_constants::{canonical_emotion_name, FeelingId};
use crate::core_types::sanitize::{clean_model_text, sanitize_untrusted_external_text};
use crate::core_types::spec::MindSpec;
use crate::domain::lived_attitudes::{
    list_scoped_attitudes, normalize_scope_key, update_surprise_momentum, SurpriseObservation,
    SurpriseUpdate,
};
use crate::storage::db::{
    Database, MemoryLinkWrite, ReconsolidationDbUpdate, VerbatimWindow,
};
use anyhow::{bail, Result};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

pub fn gemma_thresholds() -> (f64, f64, f64) {
    let r = &MindSpec::global().recall;
    (
        r.gemma_threshold_low,
        r.gemma_threshold_mid,
        r.gemma_threshold_high,
    )
}

pub const GEMMA_QUERY: &str = "task: search result | query: ";
pub const GEMMA_DOC: &str = "title: none | text: ";
pub const GEMMA_SIM: &str = "task: semantic similarity | query: ";
pub const GEMMA_CLASSIFY: &str = "task: classification | query: ";

pub const MEDIA_DIM: usize = 768;
pub const MEDIA_QUOTA_BYTES: u64 = 200 * 1024 * 1024;
pub const MEDIA_QUOTA_FILES: usize = 500;
pub const MAX_IMAGE_BYTES: usize = 12 * 1024 * 1024;
pub const MAX_AUDIO_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_AUDIO_SECONDS: u64 = 15;

pub const WEB_SEARCH: &str = "web_search";
pub const FELT: &str = "felt";
pub const REFLECTED: &str = "reflected";
/// Covers legacy records that carry a misheard mark without `valid_until` set yet.
pub const VALID_AT: &str = "(valid_from IS NULL OR valid_from<=?) AND (valid_until IS NULL OR valid_until>?)
    AND (source_event_id IS NULL OR NOT EXISTS (
        SELECT 1 FROM events e WHERE e.id=memories.source_event_id AND e.kind IN ('user','self')
          AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0
            OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0
            OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)))";

pub fn is_own_kind(kind: &str) -> bool {
    matches!(kind, "self" | "lived" | "felt")
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
    )
}

/// Pure Unicode statistical tokenizer (zero regexes, zero manual dictionaries).
fn bm25_tokens(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut tokens = Vec::new();
    let mut cjk_run: Vec<char> = Vec::new();
    let mut word_run = String::new();

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        for width in 1..=3 {
            out.extend(run.windows(width).map(|w| w.iter().collect::<String>()));
        }
        run.clear();
    };
    let flush_word = |run: &mut String, out: &mut Vec<String>| {
        if run.chars().count() >= 2 {
            out.push(std::mem::take(run));
        } else {
            run.clear();
        }
    };

    for ch in lower.chars() {
        if is_cjk_char(ch) {
            flush_word(&mut word_run, &mut tokens);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() {
            flush_cjk(&mut cjk_run, &mut tokens);
            word_run.push(ch);
        } else {
            flush_cjk(&mut cjk_run, &mut tokens);
            flush_word(&mut word_run, &mut tokens);
        }
    }
    flush_cjk(&mut cjk_run, &mut tokens);
    flush_word(&mut word_run, &mut tokens);
    tokens
}

pub fn terms(text: &str) -> HashSet<String> {
    bm25_tokens(text).into_iter().collect()
}

pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let rem = (data.len() + 9) % 64;
    let pad_zeros = if rem == 0 { 0 } else { 64 - rem };
    let mut msg = Vec::with_capacity(data.len() + 9 + pad_zeros);
    msg.extend_from_slice(data);
    msg.push(0x80);
    msg.resize(data.len() + 1 + pad_zeros, 0);
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

fn parse_jpeg_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 4 || !data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return None;
    }
    let mut i = 2usize;
    while i + 1 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8 {
            continue;
        }
        if i + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > data.len() {
            break;
        }
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            if seg_len >= 7 {
                let h = u16::from_be_bytes([data[i + 3], data[i + 4]]) as u32;
                let w = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                return Some((w, h));
            }
        }
        i += seg_len;
    }
    None
}

fn parse_image_header(data: &[u8]) -> Result<(&'static str, u32, u32)> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") && data.len() >= 24 && &data[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
        let h = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
        return Ok(("image/png", w, h));
    }
    if data.starts_with(b"BM") && data.len() >= 26 {
        let w = i32::from_le_bytes([data[18], data[19], data[20], data[21]]).unsigned_abs();
        let h = i32::from_le_bytes([data[22], data[23], data[24], data[25]]).unsigned_abs();
        return Ok(("image/bmp", w, h));
    }
    if let Some((w, h)) = parse_jpeg_dimensions(data) {
        return Ok(("image/jpeg", w, h));
    }
    if data.len() >= 30 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return Ok(("image/webp", 512, 512));
    }
    bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindImgUnknownFmt))
}

fn normalize_image_payload(data: &[u8]) -> Result<(Vec<u8>, &'static str, Value)> {
    let his = wife_i18n::his();
    if data.is_empty() {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindImgEmpty));
    }
    if data.len() > MAX_IMAGE_BYTES {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindImgTooLarge));
    }
    let (mime, width, height) = parse_image_header(data)?;
    if width == 0 || height == 0 || (width as u64) * (height as u64) > 25_000_000 {
        let w = width.to_string();
        let h = height.to_string();
        bail!("{}", his.fmt_error_mind_img_bad_dims(&h, &w));
    }
    // `Database::media_file` validates that media file extensions are `.jpg` or `.wav`.
    Ok((
        data.to_vec(),
        "jpg",
        json!({
            "mime": mime,
            "width": width,
            "height": height,
        }),
    ))
}

fn normalize_wav_payload(data: &[u8]) -> Result<(Vec<u8>, &'static str, Value)> {
    let his = wife_i18n::his();
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindWavBadHeader));
    }
    let mut pos = 12usize;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut pcm_frames: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let tag = &data[pos..pos + 4];
        let chunk_len =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        let body_start = pos + 8;
        if body_start > data.len() {
            break;
        }
        let body_end = body_start.saturating_add(chunk_len).min(data.len());
        if tag == b"fmt " && body_end - body_start >= 16 {
            let b = &data[body_start..body_end];
            let audio_fmt = u16::from_le_bytes([b[0], b[1]]);
            let channels = u16::from_le_bytes([b[2], b[3]]);
            let rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            let bits = u16::from_le_bytes([b[14], b[15]]);
            fmt_info = Some((audio_fmt, channels, rate, bits));
        } else if tag == b"data" {
            if body_start + chunk_len > data.len() {
                bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindWavTruncated));
            }
            pcm_frames = Some(&data[body_start..body_start + chunk_len]);
            break;
        }
        pos = body_start
            .saturating_add(chunk_len)
            .saturating_add(chunk_len & 1);
    }

    let Some((audio_fmt, channels, rate, bits)) = fmt_info else {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindWavNoFmt));
    };
    if !matches!(audio_fmt, 1 | 3)
        || channels == 0
        || rate == 0
        || !matches!(bits, 8 | 16 | 24 | 32)
    {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindWavBadParams));
    }
    let Some(frames) = pcm_frames else {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindWavNoData));
    };
    let sample_width = (bits / 8) as usize;
    let frame_stride = (channels as usize) * sample_width;
    if frames.is_empty() || frame_stride == 0 || frames.len() % frame_stride != 0 {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindWavBadFrames));
    }
    let frame_count = frames.len() / frame_stride;
    if frame_count == 0 || (frame_count as u64) > MAX_AUDIO_SECONDS * (rate as u64) {
        bail!(
            "{}",
            his.fmt_error_mind_wav_too_long(MAX_AUDIO_SECONDS as u32)
        );
    }

    // Write a standard 44-byte RIFF WAVE header so deduplication hashes stay deterministic.
    let data_len = frames.len() as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = rate.saturating_mul(frame_stride as u32);
    let block_align = frame_stride as u16;
    let mut clean = Vec::with_capacity(44 + frames.len());
    clean.extend_from_slice(b"RIFF");
    clean.extend_from_slice(&riff_len.to_le_bytes());
    clean.extend_from_slice(b"WAVEfmt ");
    clean.extend_from_slice(&16u32.to_le_bytes());
    clean.extend_from_slice(&audio_fmt.to_le_bytes());
    clean.extend_from_slice(&channels.to_le_bytes());
    clean.extend_from_slice(&rate.to_le_bytes());
    clean.extend_from_slice(&byte_rate.to_le_bytes());
    clean.extend_from_slice(&block_align.to_le_bytes());
    clean.extend_from_slice(&bits.to_le_bytes());
    clean.extend_from_slice(b"data");
    clean.extend_from_slice(&data_len.to_le_bytes());
    clean.extend_from_slice(frames);

    let duration_s = (frame_count as f64) / (rate as f64);
    Ok((
        clean,
        "wav",
        json!({
            "mime": "audio/wav",
            "duration_s": duration_s,
            "sample_rate": rate,
            "channels": channels,
        }),
    ))
}

fn normalize_audio_payload(data: &[u8], ext: &str) -> Result<(Vec<u8>, &'static str, Value)> {
    let his = wife_i18n::his();
    if data.is_empty() {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindAudioEmpty));
    }
    if data.len() > MAX_AUDIO_BYTES {
        bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindAudioTooLarge));
    }
    let fmt = {
        let cleaned = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        if cleaned.is_empty() {
            if data.starts_with(b"OggS") {
                "ogg".to_string()
            } else {
                "wav".to_string()
            }
        } else {
            cleaned
        }
    };
    match fmt.as_str() {
        "wav" => normalize_wav_payload(data),
        "ogg" | "opus" => bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindAudioWavOnly)),
        _ => bail!("{}", his.error(wife_i18n::ErrKey::ErrorMindAudioFmtWav)),
    }
}

/// Validates and normalizes a 768-dim multimodal media embedding.
pub fn media_unit(vec: &[f32]) -> Result<Vec<f32>> {
    let his = wife_i18n::his();
    let dim_s = MEDIA_DIM.to_string();
    if vec.len() != MEDIA_DIM {
        let actual_s = vec.len().to_string();
        bail!("{}", his.fmt_error_mind_media_vec_dim(&actual_s, &dim_s));
    }
    let norm = vec
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        bail!("{}", his.fmt_error_mind_media_vec_nonfinite(&dim_s));
    }
    Ok(vec.iter().map(|&x| ((x as f64) / norm) as f32).collect())
}

fn f32_to_blob(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &f in vec {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

fn blob_to_f32(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.len() % 4 != 0 || blob.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(blob.len() / 4);
    for ch in blob.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Some(out)
}

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() == b.len() {
        wife_infer::cpu_simd::dot_f32_simd(a, b)
    } else {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

fn media_blob_cosine_score(query_vec: &[f32], target_blob: &[u8], bar: f64) -> f64 {
    let dim = query_vec.len();
    if dim == 0 || target_blob.len() != dim * 4 {
        return 0.0;
    }
    let hits = wife_infer::embed_cpu::simd_batch_cosine_top_k(query_vec, target_blob, dim, 1);
    let Some((_, cos)) = hits.first() else {
        return 0.0;
    };
    let cosine = *cos as f64;
    if cosine > bar {
        0.8 * cosine
    } else {
        0.0
    }
}

fn text_to_media_bar(media_type: &str) -> Option<f64> {
    let spec = &MindSpec::global().recall;
    match media_type {
        "image" => Some(spec.cross_modal_text_to_image),
        "audio" => Some(spec.cross_modal_text_to_audio),
        _ => None,
    }
}

fn media_to_media_bar(media_type: &str) -> Option<f64> {
    let spec = &MindSpec::global().recall;
    match media_type {
        "image" => Some(spec.cross_modal_image_to_image),
        "audio" => Some(spec.cross_modal_audio_to_audio),
        _ => None,
    }
}

// -- Hippocampal memory 2.0: pure-Rust entity/trigger-cue graph + BM25 + 2-hop PPR + 3-way RRF --

#[derive(Debug, Clone, Default)]
pub struct HippocampalHints<'a> {
    pub entities: &'a [String],
    pub trigger_cues: &'a str,
}

#[derive(Debug, Clone, Default)]
pub struct MemoryQueryChannels<'a> {
    pub primary: &'a str,
    pub recent_context: &'a [&'a str],
    pub ambient_cues: &'a [&'a str],
}

/// Explicit links come from reflection or scene inputs. Never infer experiences, causes, medications, or prospective cues from raw memory text.
impl HippocampalHints<'_> {
    pub fn fields(&self) -> (Vec<String>, String) {
        merge_entities_and_cues(vec![], String::new(), self)
    }
}

fn merge_entities_and_cues(
    existing_entities: Vec<String>,
    existing_cues: String,
    hints: &HippocampalHints<'_>,
) -> (Vec<String>, String) {
    let mut entities = Vec::new();
    let mut ent_seen = HashSet::new();
    for raw in hints.entities.iter().chain(existing_entities.iter()) {
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        let low = s.to_lowercase();
        if ent_seen.insert(low) && entities.len() < 48 {
            entities.push(s.to_string());
        }
    }

    let mut cues = Vec::new();
    let mut cue_seen = HashSet::new();
    for raw in [hints.trigger_cues, existing_cues.as_str()] {
        for tok in raw.split(|c: char| {
            c.is_whitespace()
            || wife_core::text::is_memory_punct_sep(c)
            || matches!(c, ',' | ';' | '/')
        }) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let low = t.to_lowercase();
            if cue_seen.insert(low) {
                cues.push(t.to_string());
            }
        }
    }
    let cues_joined: String = cues.join(" ").chars().take(800).collect();
    (entities, cues_joined)
}

fn parse_entities_json(raw: &str) -> Vec<String> {
    serde_json::from_str::<Vec<String>>(raw)
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn linked_tags(entities: &[String], tags: &str) -> bool {
    let set: HashSet<_> = tags.split_whitespace().collect();
    entities.iter().any(|e| !e.is_empty() && set.contains(e.as_str()))
}

#[derive(Debug, Clone)]
pub struct MemoryRow {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub created_at: f64,
    pub updated_at: f64,
    pub source_event_id: Option<i64>,
    pub source_event_ids: Vec<i64>,
    /// Raw little-endian f32 SQLite BLOB for zero-copy AVX2 SIMD batch cosine search.
    pub embedding_blob: Option<Arc<[u8]>>,
    pub source_channel: String,
    pub scene_context: String,
    pub media_type: String,
    pub media_path: String,
    /// Raw little-endian f32 SQLite BLOB for cross-modal media recall.
    pub media_embedding_blob: Option<Arc<[u8]>>,
    pub emotion_peak: f64,
    pub emotion_name: String,
    pub felt_note: String,
    pub valid_from: Option<f64>,
    pub valid_until: Option<f64>,
    pub entities: Vec<String>,
    pub trigger_cues: String,
    pub salience_boost: f64,
    pub recall_count: i64,
    pub last_recalled_at: Option<f64>,
    pub surprise_score: f64,
    pub retention_factor: f64,
}

#[derive(Debug, Clone)]
pub struct ReconsolidationRequest<'a> {
    pub memory_ids: &'a [i64],
    pub feedback_gain: f64,
    pub now: Option<f64>,
}

impl<'a> Default for ReconsolidationRequest<'a> {
    fn default() -> Self {
        Self {
            memory_ids: &[],
            feedback_gain: 1.0,
            now: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReconsolidationResult {
    pub memories_boosted: usize,
    pub association_pairs_updated: usize,
    pub max_salience_after: f64,
    pub max_edge_weight_after: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurpriseEncodingAction {
    EncodedProtected { memory_id: i64 },
    EncodedNormal { memory_id: i64 },
    HabituatedMerged { existing_id: i64 },
    Skipped,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurpriseRememberOutcome {
    pub action: SurpriseEncodingAction,
    pub surprise: SurpriseUpdate,
    pub salience_boost: f64,
    pub retention_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotThreadEntry {
    pub id: i64,
    pub subject: String,
    pub summary: String,
    pub owner: String,
    pub wake: String,
    pub weight: f64,
    pub due_at: Option<f64>,
    pub follow_up_at: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotEpisodeEntry {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub scene_context: String,
    pub emotion_name: String,
    pub emotion_peak: f64,
    pub felt_note: String,
    pub salience_score: f64,
    pub surprise_score: f64,
    pub updated_at: f64,
    pub entities: Vec<String>,
    pub trigger_cues: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotAnchorNeighbor {
    pub memory_id: i64,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotAnchorEntry {
    pub memory_id: i64,
    pub content: String,
    pub emotion_name: String,
    pub emotion_peak: f64,
    pub anchor_score: f64,
    pub neighbors: Vec<HotAnchorNeighbor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotAttitudeEntry {
    pub id: i64,
    pub target: String,
    pub scope: String,
    pub arousal_intensity: f64,
    pub valence_bias: f64,
    pub dominant_emotion: String,
    pub attitude_summary: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotProfileEntry {
    pub id: i64,
    pub facet: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotIndexSnapshot {
    pub character_epoch: u64,
    pub built_at: f64,
    pub active_threads: Vec<HotThreadEntry>,
    pub salient_episodes: Vec<HotEpisodeEntry>,
    pub emotional_anchors: Vec<HotAnchorEntry>,
    pub core_attitudes: Vec<HotAttitudeEntry>,
    pub core_profiles: Vec<HotProfileEntry>,
}

#[derive(Debug, Clone)]
pub struct SpeculativeHotRecallRequest<'a> {
    pub character_epoch: u64,
    pub query_text: &'a str,
    pub query_vector: Option<&'a [f32]>,
    pub max_episodes: usize,
    pub max_threads: usize,
    pub max_anchors: usize,
    pub max_attitudes: usize,
    pub max_profiles: usize,
}

impl<'a> Default for SpeculativeHotRecallRequest<'a> {
    fn default() -> Self {
        let cap = MindSpec::global().living_memory.hot_index_default_limit;
        Self {
            character_epoch: 0,
            query_text: "",
            query_vector: None,
            max_episodes: cap,
            max_threads: 4,
            max_anchors: 4,
            max_attitudes: 4,
            max_profiles: cap,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeHotRecallResult {
    pub character_epoch: u64,
    pub epoch_matched: bool,
    pub cache_hit: bool,
    pub built_at: f64,
    pub episodes: Vec<HotEpisodeEntry>,
    pub threads: Vec<HotThreadEntry>,
    pub anchors: Vec<HotAnchorEntry>,
    pub attitudes: Vec<HotAttitudeEntry>,
    pub profiles: Vec<HotProfileEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct RememberMediaInput<'a> {
    pub kind: &'a str,
    pub bytes: &'a [u8],
    pub ext: &'a str,
    pub vector: Option<&'a [f32]>,
}

#[derive(Debug, Clone)]
pub struct RememberRequest<'a> {
    pub content: &'a str,
    pub kind: &'a str,
    pub source_event_id: Option<i64>,
    pub source_event_ids: &'a [i64],
    pub at: Option<f64>,
    pub emotion_peak: Option<f64>,
    pub extra: MemoryExtra<'a>,
    pub hints: HippocampalHints<'a>,
    pub media: Option<RememberMediaInput<'a>>,
}

impl<'a> Default for RememberRequest<'a> {
    fn default() -> Self {
        Self {
            content: "",
            kind: "user_statement",
            source_event_id: None,
            source_event_ids: &[],
            at: None,
            emotion_peak: None,
            extra: MemoryExtra::default(),
            hints: HippocampalHints::default(),
            media: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SupersedeRequest<'a> {
    pub old_id: i64,
    pub new_content: &'a str,
    pub source_event_id: Option<i64>,
    pub source_event_ids: &'a [i64],
    pub hints: HippocampalHints<'a>,
    pub now: Option<f64>,
    pub user_only: bool,
}

#[derive(Debug, Clone)]
pub struct RecallRequest<'a> {
    pub channels: MemoryQueryChannels<'a>,
    pub query_vectors: &'a [Vec<f32>],
    pub k: usize,
    pub own: usize,
    pub web: usize,
    pub now: Option<f64>,
    pub felt: bool,
    pub include_self: bool,
}

impl<'a> Default for RecallRequest<'a> {
    fn default() -> Self {
        let spec = &MindSpec::global().recall;
        Self {
            channels: MemoryQueryChannels::default(),
            query_vectors: &[],
            k: spec.max_recall_items,
            own: spec.max_lived_recall,
            web: spec.max_web_recall,
            now: None,
            felt: false,
            include_self: false,
        }
    }
}

fn parse_event_ids_json(raw: &str) -> Vec<i64> {
    serde_json::from_str::<Vec<i64>>(raw)
        .unwrap_or_default()
        .into_iter()
        .filter(|&id| id > 0)
        .collect()
}

fn merge_event_ids(existing: &[i64], primary: Option<i64>, extra: &[i64]) -> Vec<i64> {
    let mut out = Vec::new();
    for &id in existing
        .iter()
        .chain(primary.iter())
        .chain(extra.iter())
    {
        if id > 0 && !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

fn structured_meta_anchors(
    source_meta: Option<&Value>,
    scene_context: &str,
) -> (Vec<String>, String) {
    let mut entities = Vec::new();
    let mut cues = Vec::new();
    if let Some(meta) = source_meta {
        if let Some(arr) = meta.get("entities").and_then(|v| v.as_array()) {
            for v in arr {
                if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    entities.push(s.to_string());
                }
            }
        }
        for key in ["topic", "app", "process", "title"] {
            if let Some(s) = meta.get(key).and_then(|v| v.as_str()).map(str::trim) {
                if !s.is_empty() && s.chars().count() <= 80 {
                    entities.push(s.to_string());
                }
            }
        }
        if let Some(s) = meta.get("trigger_cues").and_then(|v| v.as_str()).map(str::trim) {
            if !s.is_empty() {
                cues.push(s.to_string());
            }
        }
    }
    let sc = scene_context.trim();
    if !sc.is_empty() {
        cues.push(sc.to_string());
    }
    (entities, cues.join(" "))
}

impl MemoryRow {
    /// Decode `embedding_blob` into an `f32` vector on demand (test / inspection helper).
    pub fn embedding_vec(&self) -> Option<Vec<f32>> {
        self.embedding_blob.as_deref().and_then(blob_to_f32)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MemoryExtra<'a> {
    pub scene_context: &'a str,
    pub emotion_name: &'a str,
    pub felt_note: &'a str,
}

/// Preserves full personal feeling note without arbitrary 95-char truncation drops.
pub fn feeling_excerpt(text: &str) -> String {
    sanitize_untrusted_external_text(text)
}

fn dominant_emotion(vals: &HashMap<String, f64>) -> Option<(String, f64)> {
    vals.iter()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(b.0)))
        .map(|(k, &v)| (k.clone(), v))
}

/// Canonical ASCII FeelingId stored in DB so Proust mood-congruent recall matches across locales.
fn format_emotion_label(name: &str, val: f64) -> String {
    if name.is_empty() || val < 0.35 {
        return String::new();
    }
    canonical_emotion_name(name)
}

pub trait EmbedClient: Send + Sync {
    fn model_name(&self) -> &str;
    fn thresholds(&self) -> (f64, f64, f64);
    fn embed(&self, texts: &[String], is_query: bool) -> anyhow::Result<Vec<Vec<f32>>>;

    fn supports_multimodal(&self) -> bool {
        false
    }

    fn supports_audio_embedding(&self) -> bool {
        false
    }

    fn embed_image(&self, _image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!(
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindEmbedNoImage)
        )
    }

    fn embed_audio(&self, _audio_bytes: &[u8], _fmt: &str) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!(
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorMindEmbedNoAudio)
        )
    }
}

struct IndexedText {
    content: String,
    scene: String,
    entities: Vec<String>,
    cues: String,
    tf: HashMap<String, f64>,
    len: f64,
    terms: std::sync::OnceLock<HashSet<String>>,
}

impl IndexedText {
    fn matches(&self, row: &MemoryRow) -> bool {
        self.content == row.content && self.scene == row.scene_context
            && self.entities == row.entities && self.cues == row.trigger_cues
    }

    fn build(row: &MemoryRow) -> Self {
        let mut wtf: HashMap<String, f64> = HashMap::new();
        let ent_joined = row.entities.join(" ");
        for tok in bm25_tokens(&ent_joined) {
            *wtf.entry(tok).or_insert(0.0) += 2.2;
        }
        for tok in bm25_tokens(&row.trigger_cues) {
            *wtf.entry(tok).or_insert(0.0) += 1.7;
        }
        let body = if row.scene_context.is_empty() {
            row.content.clone()
        } else {
            format!("{} {}", row.content, row.scene_context)
        };
        for tok in bm25_tokens(&body) {
            *wtf.entry(tok).or_insert(0.0) += 1.0;
        }
        let dl: f64 = wtf.values().sum::<f64>().max(1.0);
        Self {
            content: row.content.clone(), scene: row.scene_context.clone(),
            entities: row.entities.clone(), cues: row.trigger_cues.clone(),
            tf: wtf, len: dl, terms: Default::default(),
        }
    }
}

#[derive(Default)]
struct LexicalIndex {
    docs: HashMap<i64, Arc<IndexedText>>,
    df: HashMap<String, usize>,
}

impl LexicalIndex {
    fn sync(&mut self, rows: &[(&MemoryRow, f64)], active: &HashMap<i64, usize>) {
        self.docs.retain(|id, doc| {
            if active.get(id).is_some_and(|&i| doc.matches(rows[i].0)) {
                return true;
            }
            for token in doc.tf.keys() {
                let count = self.df.get_mut(token).unwrap();
                *count -= 1;
                if *count == 0 { self.df.remove(token); }
            }
            false
        });
        for (row, _) in rows {
            self.docs.entry(row.id).or_insert_with(|| {
                let doc = IndexedText::build(row);
                for token in doc.tf.keys() {
                    *self.df.entry(token.clone()).or_default() += 1;
                }
                Arc::new(doc)
            });
        }
    }
}

struct RecallRows {
    owner: std::sync::Weak<Database>,
    revision: (i64, i64),
    rows: Arc<Vec<MemoryRow>>,
}

fn decode_recall_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryRow> {
    let raw_blob = |col: usize| -> Option<Arc<[u8]>> {
        let bytes = r.get_ref(col).ok()?.as_blob().ok()?;
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            return None;
        }
        Some(Arc::from(bytes))
    };
    let source_event_id: Option<i64> = r.get(5)?;
    let source_ids_raw: String = r.get(19)?;
    let source_event_ids = merge_event_ids(&parse_event_ids_json(&source_ids_raw), source_event_id, &[]);
    let entities: String = r.get(17)?;
    Ok(MemoryRow {
        id: r.get(0)?,
        kind: r.get(1)?,
        content: r.get(2)?,
        created_at: r.get(3)?,
        updated_at: r.get(4)?,
        source_event_id,
        source_event_ids,
        embedding_blob: raw_blob(6),
        source_channel: r.get(7)?,
        scene_context: r.get(8)?,
        media_type: r.get(9)?,
        media_path: r.get(10)?,
        media_embedding_blob: raw_blob(11),
        emotion_peak: r.get(12)?,
        emotion_name: r.get(13)?,
        felt_note: r.get(14)?,
        valid_from: r.get(15)?,
        valid_until: r.get(16)?,
        entities: parse_entities_json(&entities),
        trigger_cues: r.get(18)?,
        salience_boost: r.get(20)?,
        recall_count: r.get(21)?,
        last_recalled_at: r.get(22)?,
        surprise_score: r.get(23)?,
        retention_factor: r.get(24)?,
    })
}

struct CompiledHotIndex {
    snapshot: HotIndexSnapshot,
    db_revision: (i64, i64, u64),
    episode_tokens: Vec<HashSet<String>>,
    episode_vecs: Vec<Option<Vec<f32>>>,
    thread_tokens: Vec<HashSet<String>>,
    anchor_tokens: Vec<HashSet<String>>,
    anchor_vecs: Vec<Option<Vec<f32>>>,
    attitude_tokens: Vec<HashSet<String>>,
    attitude_vecs: Vec<Option<Vec<f32>>>,
}

impl CompiledHotIndex {
    fn compile(
        snapshot: HotIndexSnapshot,
        db_revision: (i64, i64, u64),
        episode_vecs: Vec<Option<Vec<f32>>>,
        anchor_vecs: Vec<Option<Vec<f32>>>,
        attitude_vecs: Vec<Option<Vec<f32>>>,
    ) -> Self {
        let episode_tokens = snapshot
            .salient_episodes
            .iter()
            .map(|e| {
                let mut set = terms(&e.content);
                if !e.scene_context.is_empty() {
                    set.extend(terms(&e.scene_context));
                }
                for ent in &e.entities {
                    set.extend(terms(ent));
                }
                if !e.trigger_cues.is_empty() {
                    set.extend(terms(&e.trigger_cues));
                }
                set
            })
            .collect();
        let thread_tokens = snapshot
            .active_threads
            .iter()
            .map(|t| {
                let mut set = terms(&t.subject);
                set.extend(terms(&t.summary));
                set
            })
            .collect();
        let anchor_tokens = snapshot
            .emotional_anchors
            .iter()
            .map(|a| terms(&a.content))
            .collect();
        let attitude_tokens = snapshot
            .core_attitudes
            .iter()
            .map(|a| {
                let mut set = terms(&a.target);
                set.extend(terms(&a.attitude_summary));
                set
            })
            .collect();
        Self {
            snapshot,
            db_revision,
            episode_tokens,
            episode_vecs,
            thread_tokens,
            anchor_tokens,
            anchor_vecs,
            attitude_tokens,
            attitude_vecs,
        }
    }
}

fn normalize_unit_vec(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() {
        return None;
    }
    let norm = vec
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(vec.iter().map(|&x| ((x as f64) / norm) as f32).collect())
}

fn token_overlap_ratio(query_tokens: &HashSet<String>, doc_tokens: &HashSet<String>) -> f64 {
    if query_tokens.is_empty() || doc_tokens.is_empty() {
        return 0.0;
    }
    let hits = query_tokens.intersection(doc_tokens).count() as f64;
    if hits <= 0.0 {
        return 0.0;
    }
    let denom = (query_tokens.len().min(doc_tokens.len()).max(1) as f64).sqrt();
    (hits / denom).clamp(0.0, 2.0)
}

pub struct Memory {
    recall_rows: parking_lot::Mutex<Option<RecallRows>>,
    pub db: Arc<Database>,
    pub enabled: bool,
    pub half_life: f64,
    pub embedder: Option<Arc<dyn EmbedClient>>,
    pub emotion_values: Arc<dyn Fn() -> HashMap<String, f64> + Send + Sync>,
    keep_queries: std::sync::atomic::AtomicBool,
    pub media_quota_bytes: u64,
    pub media_quota_files: usize,
    lexical: parking_lot::Mutex<LexicalIndex>,
    query_cache: parking_lot::Mutex<Vec<(String, Vec<f32>)>>,
    hot_index: parking_lot::RwLock<Option<Arc<CompiledHotIndex>>>,
}

impl Memory {
    pub fn new(db: Arc<Database>, embedder: Option<Arc<dyn EmbedClient>>, enabled: bool) -> Self {
        Self {
            db,
            enabled,
            half_life: 30.0 * 86400.0,
            embedder,
            emotion_values: Arc::new(HashMap::new),
            keep_queries: true.into(),
            media_quota_bytes: MEDIA_QUOTA_BYTES,
            media_quota_files: MEDIA_QUOTA_FILES,
            lexical: Default::default(),
            recall_rows: Default::default(),
            query_cache: parking_lot::Mutex::new(Vec::new()),
            hot_index: parking_lot::RwLock::new(None),
        }
    }

    pub fn clone_for_db(&self, db: Arc<Database>) -> Self {
        let cached = self.query_cache.lock().clone();
        Self {
            db,
            enabled: self.enabled,
            half_life: self.half_life,
            embedder: self.embedder.clone(),
            emotion_values: self.emotion_values.clone(),
            keep_queries: self.keep_queries.load(std::sync::atomic::Ordering::Relaxed).into(),
            media_quota_bytes: self.media_quota_bytes,
            media_quota_files: self.media_quota_files,
            lexical: Default::default(),
            recall_rows: Default::default(),
            query_cache: parking_lot::Mutex::new(cached),
            hot_index: parking_lot::RwLock::new(None),
        }
    }

    pub fn set_query_cache(&self, enabled: bool) {
        self.keep_queries.store(enabled, std::sync::atomic::Ordering::Relaxed);
        if !enabled {
            self.query_cache.lock().clear();
        }
    }

    fn embed_queries(&self, queries: &[(&str, f64)]) -> Vec<(Vec<f32>, f64)> {
        let Some(emb) = &self.embedder else { return Vec::new() };
        let mut hits = Vec::new();
        let mut missing = Vec::new();
        let mut weights = Vec::new();
        let cache = self.query_cache.lock();
        for &(text, weight) in queries {
            if let Some((_, v)) = cache.iter().find(|(k, _)| k == text) {
                hits.push((v.clone(), weight));
            } else {
                missing.push(text.to_owned());
                weights.push(weight);
            }
        }
        drop(cache);
        if !missing.is_empty() {
            let fetched = emb.embed(&missing, true).unwrap_or_default();
            let mut cache = self.query_cache.lock();
            if self.keep_queries.load(std::sync::atomic::Ordering::Relaxed) {
                cache.extend(missing.into_iter().zip(fetched.iter().cloned()));
                let excess = cache.len().saturating_sub(256);
                cache.drain(..excess);
            }
            hits.extend(fetched.into_iter().zip(weights));
        }
        hits
    }

    pub fn remember(
        &self,
        content: &str,
        kind: &str,
        source_event_id: Option<i64>,
        at: Option<f64>,
        emotion_peak: Option<f64>,
    ) -> Option<i64> {
        self.remember_rich(&RememberRequest {
            content,
            kind,
            source_event_id,
            at,
            emotion_peak,
            ..Default::default()
        })
    }

    pub fn remember_rich(&self, req: &RememberRequest<'_>) -> Option<i64> {
        self.remember_entry(req).ok().flatten()
    }

    /// Hippocampal memory 2.0 insert entry point: carries explicit entity anchors and prospective trigger cues, deduplicating and linking by explicit source.
    pub fn remember_hippocampal(&self, req: &RememberRequest<'_>) -> Option<i64> {
        self.remember_entry(req).ok().flatten()
    }

    /// Merges explicit entities and trigger cues into an existing memory and refreshes its bidirectional `memory_links` edges.
    pub fn merge_hippocampal_hints(&self, memory_id: i64, hints: HippocampalHints<'_>) -> bool {
        if !self.enabled || (hints.entities.is_empty() && hints.trigger_cues.trim().is_empty()) {
            return false;
        }
        let _write = self.db.memory_write.lock();
        let existing: Option<(String, String)> = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT entities, trigger_cues FROM memories WHERE id=?",
                [memory_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()
            .ok()
            .flatten()
        });
        let Some((cur_ent_json, cur_cues)) = existing else {
            return false;
        };
        let cur_entities = parse_entities_json(&cur_ent_json);
        let (merged_ent, merged_cues) = merge_entities_and_cues(cur_entities, cur_cues, &hints);
        let ent_json = serde_json::to_string(&merged_ent).unwrap_or_else(|_| "[]".to_string());
        let now = now_secs();
        let ok = self
            .db
            .execute(
                "UPDATE memories SET entities=?, trigger_cues=?, updated_at=? WHERE id=?",
                &[&ent_json, &merged_cues, &now, &memory_id],
            )
            .is_ok();
        if ok {
            self.link_memory_in_graph(memory_id, now);
        }
        ok
    }

    /// Stores a memory with raw image bytes and its EmbeddingGemma-2 multimodal vector (identical SHA-256 images share the file and embedding).
    pub fn remember_image(
        &self,
        content: &str,
        image_bytes: &[u8],
        extra: MemoryExtra<'_>,
    ) -> Result<Option<i64>> {
        self.remember_image_with(&RememberRequest {
            content,
            kind: "user_statement",
            extra,
            media: Some(RememberMediaInput {
                kind: "image",
                bytes: image_bytes,
                ext: "jpg",
                vector: None,
            }),
            ..Default::default()
        })
    }

    pub fn remember_image_with(&self, req: &RememberRequest<'_>) -> Result<Option<i64>> {
        self.remember_entry(req)
    }

    /// Stores a memory with a raw audio clip (<=15s PCM WAV) and its EmbeddingGemma-2 audio embedding.
    pub fn remember_audio(
        &self,
        content: &str,
        audio_bytes: &[u8],
        fmt: &str,
        extra: MemoryExtra<'_>,
    ) -> Result<Option<i64>> {
        self.remember_audio_with(&RememberRequest {
            content,
            kind: "user_statement",
            extra,
            media: Some(RememberMediaInput {
                kind: "audio",
                bytes: audio_bytes,
                ext: fmt,
                vector: None,
            }),
            ..Default::default()
        })
    }

    pub fn remember_audio_with(&self, req: &RememberRequest<'_>) -> Result<Option<i64>> {
        self.remember_entry(req)
    }

    /// Scans valid memories for the target entry and writes typed bidirectional links by shared entities,
    /// prospective cues, temporal proximity, or cosine similarity.
    pub fn link_memory_in_graph(&self, target_id: i64, now: f64) {
        type LinkRow = (i64, String, f64, Vec<String>, String, Option<Vec<f32>>, String, Option<Vec<f32>>);

        let spec = &MindSpec::global().recall;
        let target: Option<LinkRow> = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT id, content, created_at, entities, trigger_cues, embedding, media_type, media_embedding FROM memories WHERE id=?",
                [target_id],
                |r| {
                    let ent_raw: String = r.get(3)?;
                    let blob: Option<Vec<u8>> = r.get(5)?;
                    let mblob: Option<Vec<u8>> = r.get(7)?;
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        parse_entities_json(&ent_raw),
                        r.get(4)?,
                        blob.as_deref().and_then(blob_to_f32),
                        r.get(6)?,
                        mblob.as_deref().and_then(blob_to_f32),
                    ))
                },
            )
            .optional()
            .ok()
            .flatten()
        });
        let Some((_, _t_content, t_created, t_entities, t_cues, t_emb, t_mtype, t_memb)) = target else {
            return;
        };

        let others: Vec<LinkRow> = self.db.with_conn(|conn| {
            let sql = format!(
                "SELECT id, content, created_at, entities, trigger_cues, embedding, media_type, media_embedding \
                 FROM memories WHERE id<>? AND kind<>? AND {VALID_AT}"
            );
            let Ok(mut stmt) = conn.prepare(&sql) else {
                return Vec::new();
            };
            stmt.query_map(params![target_id, FELT, now, now], |r| {
                let ent_raw: String = r.get(3)?;
                let blob: Option<Vec<u8>> = r.get(5)?;
                let mblob: Option<Vec<u8>> = r.get(7)?;
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    parse_entities_json(&ent_raw),
                    r.get(4)?,
                    blob.as_deref().and_then(blob_to_f32),
                    r.get(6)?,
                    mblob.as_deref().and_then(blob_to_f32),
                ))
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
        });

        let t_ent_set: HashSet<String> = t_entities
            .iter()
            .map(|s| s.to_lowercase())
            .filter(|s| s.chars().count() >= 2)
            .collect();

        let mut scored_edges: Vec<(i64, f64, &'static str, f64)> = Vec::new();
        for (oid, _o_content, o_created, o_entities, o_cues, o_emb, o_mtype, o_memb) in others {
            let mut best_w = 0.0f64;
            let mut rel_type: &'static str = "related";

            // 1. Shared entity anchors (0.72 ~ 0.92) -> `about_same`.
            if !t_ent_set.is_empty() && !o_entities.is_empty() {
                let o_ent_set: HashSet<String> = o_entities
                    .iter()
                    .map(|s| s.to_lowercase())
                    .filter(|s| s.chars().count() >= 2)
                    .collect();
                let shared = t_ent_set.intersection(&o_ent_set).count();
                if shared >= 1 {
                    let w_ent = (0.72 + 0.08 * (shared.min(4) - 1) as f64).min(0.92);
                    if w_ent > best_w {
                        best_w = w_ent;
                        rel_type = "about_same";
                    }
                }
            }

            // 2. Explicit entity/cue causal link -> `causes`.
            if linked_tags(&t_entities, &o_cues) || linked_tags(&o_entities, &t_cues) {
                if 0.62 > best_w {
                    best_w = 0.62;
                    rel_type = "causes";
                }
            }

            let media_orthogonal = !t_mtype.is_empty()
                && !o_mtype.is_empty()
                && (t_mtype != o_mtype
                    || match (&t_memb, &o_memb) {
                        (Some(tm), Some(om)) if tm.len() == om.len() && !tm.is_empty() => {
                            (dot_f32(tm, om) as f64) < 0.25
                        }
                        _ => false,
                    });

            // 3. Same-window temporal proximity -> `follows` (skip orthogonal media pairs).
            let dt = (t_created - o_created).abs();
            if !media_orthogonal && dt <= spec.temporal_link_window_secs && 0.55 > best_w {
                best_w = 0.55;
                rel_type = "follows";
            }

            // 4. Cosine similarity >= spec.link_threshold (0.55) -> `related`.
            if !media_orthogonal {
                if let (Some(ref tv), Some(ref ov)) = (&t_emb, &o_emb) {
                    if tv.len() == ov.len() && !tv.is_empty() {
                        let cos = dot_f32(tv, ov) as f64;
                        if cos >= spec.link_threshold && cos.min(0.95) > best_w {
                            best_w = cos.min(0.95);
                            rel_type = "related";
                        }
                    }
                }
            }

            if best_w >= spec.link_threshold {
                scored_edges.push((oid, best_w, rel_type, dt));
            }
        }

        scored_edges.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        let top_edges: Vec<(i64, f64, &str)> = scored_edges
            .into_iter()
            .take(spec.links_at_most)
            .map(|(oid, w, rel, _)| (oid, w, rel))
            .collect();
        if let Err(err) = self.db.replace_memory_links_typed(target_id, &top_edges, now) {
            tracing::warn!("memory links update rolled back: {err}");
        }
    }

    fn remember_entry(&self, req: &RememberRequest<'_>) -> Result<Option<i64>> {
        if !self.enabled {
            return Ok(None);
        }
        let content = req.content;
        let kind = req.kind;
        let source_event_id = req.source_event_id;
        let at = req.at;
        let emotion_peak = req.emotion_peak;
        let extra = &req.extra;
        let hints = &req.hints;

        let sanitized_content = sanitize_untrusted_external_text(clean_model_text(content));
        let trimmed = sanitized_content.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        if matches!(kind, "experience" | "felt" | "portrait_history") && trimmed.is_empty() {
            return Ok(None);
        }
        let now = now_secs();
        let created = at.unwrap_or(now);
        let source = source_event_id.and_then(|id| self.db.event(id));
        if source.as_ref().is_some_and(|e| !e.reliable()) {
            return Ok(None);
        }
        let valid_from = source.as_ref().map(|e| e.at).unwrap_or(created);
        let live_vals = if at.is_none() {
            Some((self.emotion_values)())
        } else {
            None
        };
        let peak = emotion_peak
            .or_else(|| source.as_ref().and_then(|e| e.meta.get("emotion_peak")?.as_f64()))
            .unwrap_or_else(|| {
                live_vals
                    .as_ref()
                    .map(|m| m.values().copied().fold(0.0f64, f64::max))
                    .unwrap_or(0.0)
            })
            .clamp(0.0, 1.0);
        let scene_ctx = extra.scene_context.trim();
        let raw_emo_name: String = if !extra.emotion_name.trim().is_empty() {
            extra.emotion_name.trim().to_string()
        } else if let Some(src_emo) = source
            .as_ref()
            .and_then(|e| e.meta.get("emotion_name")?.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            src_emo.to_string()
        } else if peak >= 0.35 {
            live_vals
                .as_ref()
                .and_then(dominant_emotion)
                .map(|(n, v)| format_emotion_label(&n, v.max(peak)))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let emo_name = canonical_emotion_name(&raw_emo_name);
        let felt = feeling_excerpt(extra.felt_note);

        let (meta_ent, meta_cues) = structured_meta_anchors(
            source.as_ref().map(|e| &e.meta),
            scene_ctx,
        );
        let (final_entities, final_cues) = merge_entities_and_cues(meta_ent, meta_cues, hints);
        let entities_json =
            serde_json::to_string(&final_entities).unwrap_or_else(|_| "[]".to_string());
        let src_ids = merge_event_ids(&[], source_event_id, req.source_event_ids);
        let src_ids_json = serde_json::to_string(&src_ids).unwrap_or_else(|_| "[]".to_string());

        let (media_type, media_name, media_meta_str, media_blob_opt, digest) =
            if let Some(media) = req.media {
                let Some(media_dir) = self.db.media_directory(true) else {
                    return Ok(None);
                };
                let (norm_bytes, ext, mut meta_obj) = match media.kind {
                    "image" => normalize_image_payload(media.bytes)?,
                    "audio" => normalize_audio_payload(media.bytes, media.ext)?,
                    other => bail!(
                        "{}",
                        wife_i18n::his().fmt_error_mind_unknown_media_type(other)
                    ),
                };
                let digest = sha256_hex(&norm_bytes);
                let filename = format!("{digest}.{ext}");
                if let Some(obj) = meta_obj.as_object_mut() {
                    obj.insert("sha256".into(), json!(digest));
                    obj.insert("bytes".into(), json!(norm_bytes.len()));
                }
                let meta_json = meta_obj.to_string();

                let same_media_blob: Option<Vec<u8>> = self.db.with_conn(|conn| {
                    conn.query_row(
                        "SELECT media_embedding FROM memories WHERE media_type=? AND json_extract(media_meta,'$.sha256')=? AND media_embedding IS NOT NULL LIMIT 1",
                        params![media.kind, digest],
                        |r| r.get::<_, Vec<u8>>(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                });

                let media_blob = if let Some(mv) = media.vector {
                    let norm_vec = media_unit(mv)?;
                    Some(f32_to_blob(&norm_vec))
                } else if let Some(reused) = same_media_blob {
                    Some(reused)
                } else if let Some(ref emb) = self.embedder {
                    let computed = match media.kind {
                        "image" if emb.supports_multimodal() => emb.embed_image(&norm_bytes).ok(),
                        "audio" if emb.supports_audio_embedding() => {
                            emb.embed_audio(&norm_bytes, "wav").ok()
                        }
                        _ => None,
                    };
                    computed
                        .and_then(|v| media_unit(&v).ok())
                        .map(|v| f32_to_blob(&v))
                } else {
                    None
                };

                if self.db.media_file(&filename).is_none() {
                    let target_file = media_dir.join(&filename);
                    std::fs::write(&target_file, &norm_bytes)?;
                }

                (media.kind, filename, meta_json, media_blob, digest)
            } else {
                ("", String::new(), "{}".to_string(), None, String::new())
            };

        let blob_opt = self.document_embedding(trimmed, scene_ctx);
        let _write = self.db.memory_write.lock();
        if source_event_id.and_then(|id| self.db.event(id)).is_some_and(|e| !e.reliable()) {
            return Ok(None);
        }
        let existing = self.db.with_conn(|conn| {
            let sql = format!(
                "SELECT id, emotion_peak, scene_context, emotion_name, felt_note, entities, trigger_cues, source_event_ids
                 FROM memories WHERE kind=? AND content=? AND media_type=?
                 AND (media_type='' OR json_extract(media_meta,'$.sha256')=?) AND {VALID_AT}"
            );
            conn.query_row(&sql, params![kind, trimmed, media_type, digest, created, created], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                ))
            }).optional()
        })?;

        if let Some((eid, cur_peak, cur_scene, cur_emo, cur_felt, cur_ent_json, cur_cues, cur_src_ids)) = existing {
            let next_scene = if cur_scene.is_empty() && !scene_ctx.is_empty() {
                scene_ctx
            } else {
                cur_scene.as_str()
            };
            let stronger = peak > cur_peak;
            let next_emo = if !emo_name.is_empty() && (cur_emo.is_empty() || stronger) {
                emo_name.as_str()
            } else {
                cur_emo.as_str()
            };
            let next_felt = if !felt.is_empty() && (cur_felt.is_empty() || stronger) {
                felt.as_str()
            } else {
                cur_felt.as_str()
            };
            let merged_hints = HippocampalHints {
                entities: &final_entities,
                trigger_cues: &final_cues,
            };
            let (next_ent, next_cues) = merge_entities_and_cues(
                parse_entities_json(&cur_ent_json),
                cur_cues,
                &merged_hints,
            );
            let next_ent_json =
                serde_json::to_string(&next_ent).unwrap_or_else(|_| "[]".to_string());
            let merged_src_ids = merge_event_ids(&parse_event_ids_json(&cur_src_ids), source_event_id, &src_ids);
            let merged_src_json =
                serde_json::to_string(&merged_src_ids).unwrap_or_else(|_| "[]".to_string());

            self.db.execute(
                "UPDATE memories SET updated_at=?, emotion_peak=max(emotion_peak,?),
                 embedding=CASE WHEN scene_context<>? THEN ? WHEN scene_context=? THEN coalesce(embedding,?) ELSE embedding END,
                 scene_context=?, emotion_name=?, felt_note=?, entities=?, trigger_cues=?,
                 source_event_ids=?, media_path=?, media_meta=?, media_embedding=COALESCE(?,media_embedding) WHERE id=?",
                &[
                    &now,
                    &peak,
                    &next_scene,
                    &blob_opt,
                    &scene_ctx,
                    &blob_opt,
                    &next_scene,
                    &next_emo,
                    &next_felt,
                    &next_ent_json,
                    &next_cues,
                    &merged_src_json,
                    &media_name,
                    &media_meta_str,
                    &media_blob_opt,
                    &eid,
                ],
            )?;
            if !media_type.is_empty() {
                self.trim_media_quota();
            }
            if kind != FELT {
                self.link_memory_in_graph(eid, created.max(now));
            }
            return Ok(Some(eid));
        }

        let her = wife_i18n::global().her();
        let ch: String = match kind {
            "lived" => her.text(wife_i18n::PromptKey::MemoryChLived).into_string(),
            "reflected" => her.text(wife_i18n::PromptKey::MemoryChReflected).into_string(),
            _ => source
                .as_ref()
                .and_then(|e| e.meta.get("channel")?.as_str())
                .map(|c| match c {
                    "wife-mobile" => her.text(wife_i18n::PromptKey::MemoryChMobile).into_string(),
                    "voice" => her.text(wife_i18n::PromptKey::MemoryChVoice).into_string(),
                    "text" | "spotlight" => her.text(wife_i18n::PromptKey::MemoryChTyping).into_string(),
                    other => other.to_string(),
                })
                .unwrap_or_default(),
        };

        let inserted = self
            .db
            .execute(
                "INSERT INTO memories(kind, content, created_at, updated_at, source_event_id, source_event_ids, embedding, source_channel, scene_context, media_type, media_path, media_meta, media_embedding, emotion_peak, emotion_name, felt_note, valid_from, valid_until, entities, trigger_cues) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                &[
                    &kind,
                    &trimmed,
                    &created,
                    &now,
                    &source_event_id,
                    &src_ids_json,
                    &blob_opt,
                    &ch,
                    &scene_ctx,
                    &media_type,
                    &media_name,
                    &media_meta_str,
                    &media_blob_opt,
                    &peak,
                    &emo_name,
                    &felt,
                    &valid_from,
                    &Option::<f64>::None,
                    &entities_json,
                    &final_cues,
                ],
            )
            .ok();

        if let Some(new_id) = inserted {
            if kind != FELT {
                self.link_memory_in_graph(new_id, created.max(now));
            }
        }
        if !media_name.is_empty() {
            self.trim_media_quota();
        }
        Ok(inserted)
    }

    /// Reads the persisted media file linked to a memory (path-traversal protected via `Database::media_file`).
    pub fn load_media(&self, memory_id: i64) -> Option<(String, Vec<u8>, Value)> {
        if !self.enabled {
            return None;
        }
        let (media_type, media_path, media_meta): (String, String, String) =
            self.db.with_conn(|conn| {
                conn.query_row(
                    "SELECT media_type, media_path, media_meta FROM memories WHERE id=?",
                    [memory_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()
                .ok()
                .flatten()
            })?;
        if media_type.is_empty() || media_path.is_empty() {
            return None;
        }
        let safe_path = self.db.media_file(&media_path)?;
        let bytes = std::fs::read(safe_path).ok()?;
        let meta = serde_json::from_str::<Value>(&media_meta).unwrap_or_else(|_| json!({}));
        Some((media_type, bytes, meta))
    }

    /// Deletes the given memory; if no other memory references its media file, removes the file from disk as well,
    /// and strips dangling `M<id>` evidence citations from `user_understanding`.
    pub fn delete(&self, memory_id: i64) -> bool {
        let deleted_media: Option<String> = self.db.with_conn(|conn| {
            let media_path: String = conn
                .query_row(
                    "SELECT media_path FROM memories WHERE id=?",
                    [memory_id],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()?;
            match conn.execute("DELETE FROM memories WHERE id=?", [memory_id]) {
                Ok(n) if n > 0 => Some(media_path),
                _ => None,
            }
        });
        let Some(media_path) = deleted_media else {
            return false;
        };
        self.db.notify_changed();
        self.db
            .prune_evidence_id_from_user_understanding(&format!("M{memory_id}"));
        if !media_path.is_empty() {
            let still_used = self.db.with_conn(|conn| {
                conn.query_row(
                    "SELECT 1 FROM memories WHERE media_path=? LIMIT 1",
                    [media_path.as_str()],
                    |r| r.get::<_, i64>(0),
                )
                .is_ok()
            });
            if !still_used {
                if let Some(file_path) = self.db.media_file(&media_path) {
                    let _ = std::fs::remove_file(file_path);
                }
            }
        }
        true
    }

    fn trim_media_quota(&self) {
        let Some(dir) = self.db.media_directory(false) else {
            return;
        };
        let Ok(entries) = std::fs::read_dir(&dir) else {
            return;
        };
        let mut files: Vec<(u128, String, PathBuf, u64)> = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(valid_path) = self.db.media_file(&name) else {
                continue;
            };
            let Ok(meta) = valid_path.metadata() else {
                continue;
            };
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            files.push((mtime_ns, name, valid_path, meta.len()));
        }
        files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut total_bytes: u64 = files.iter().map(|f| f.3).sum();
        let mut count = files.len();
        for (_, name, path, size) in files {
            if total_bytes <= self.media_quota_bytes && count <= self.media_quota_files {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                let _ = self.db.execute(
                    "UPDATE memories SET media_path='' WHERE media_path=?",
                    &[&name],
                );
                total_bytes = total_bytes.saturating_sub(size);
                count = count.saturating_sub(1);
            }
        }
    }

    pub fn reinforce_recalled(&self, ids: &[i64]) {
        if !self.enabled || ids.is_empty() {
            return;
        }
        let _ = self.reconsolidate_recalled(&ReconsolidationRequest {
            memory_ids: ids,
            feedback_gain: 1.0,
            now: None,
        });
    }

    /// Post-Retrieval Reconsolidation (REALM):
    /// Atomically strengthens co-retrieval edges in `memory_associations`, refreshes bounded
    /// salience boosts (with half-life decay), and updates `kv["memory_strength"]` in one transaction.
    pub fn reconsolidate_recalled(&self, req: &ReconsolidationRequest<'_>) -> ReconsolidationResult {
        if !self.enabled || req.memory_ids.is_empty() {
            return ReconsolidationResult::default();
        }
        let living = &MindSpec::global().living_memory;
        let decay_spec = &MindSpec::global().memory_decay;
        let now = req.now.filter(|v| v.is_finite()).unwrap_or_else(now_secs);
        let gain = if req.feedback_gain.is_finite() {
            req.feedback_gain.clamp(0.0, 2.0)
        } else {
            1.0
        };

        let db_stats = self
            .db
            .apply_reconsolidation_tx(&ReconsolidationDbUpdate {
                memory_ids: req.memory_ids,
                assoc_step: living.assoc_step,
                assoc_max_weight: living.assoc_max_weight,
                assoc_half_life_secs: living.assoc_half_life_secs,
                salience_step: living.salience_step,
                salience_max_boost: living.salience_max_boost,
                salience_half_life_secs: living.salience_half_life_secs,
                strength_step: decay_spec.reinforcement_step,
                strength_max: decay_spec.reinforcement_max,
                feedback_gain: gain,
                max_co_recall_ids: living.assoc_max_co_recall_ids,
                now,
            })
            .unwrap_or_default();

        ReconsolidationResult {
            memories_boosted: db_stats.memories_boosted,
            association_pairs_updated: db_stats.association_pairs_updated,
            max_salience_after: db_stats.max_salience_after,
            max_edge_weight_after: db_stats.max_edge_weight_after,
        }
    }

    /// Titans/MIRAS surprise-momentum encoding gate (pure numeric vector novelty + state shift):
    /// - Rejects unreliable (misheard/unsure/disputed) source events before touching `surprise_state` or memories.
    /// - Routine low-surprise trivia triggers habituation (merging only into non-protected routine duplicates while preserving provenance).
    /// - High-surprise or high-emotional-inflection events receive durable high-salience encoding and monotonic retention protection.
    pub fn remember_with_surprise(
        &self,
        req: &RememberRequest<'_>,
        obs: &SurpriseObservation<'_>,
    ) -> Result<SurpriseRememberOutcome> {
        let now = obs
            .now
            .filter(|v| v.is_finite())
            .or_else(|| req.at.filter(|v| v.is_finite()))
            .unwrap_or_else(now_secs);
        let living = &MindSpec::global().living_memory;
        let scope_key = if obs.scope.trim().is_empty() {
            "global".to_string()
        } else {
            normalize_scope_key(obs.scope)
        };

        // Guard unreliable source events before updating `surprise_state` or touching any memory row.
        let unreliable_source = req
            .source_event_id
            .iter()
            .chain(req.source_event_ids.iter())
            .any(|&eid| eid > 0 && self.db.event(eid).is_some_and(|e| !e.reliable()));
        if !self.enabled || unreliable_source {
            let (cur_mom, sample_count) = self
                .db
                .load_surprise_state(&scope_key)
                .map(|s| (s.momentum.clamp(0.0, 1.0), s.sample_count))
                .unwrap_or((0.0, 0));
            return Ok(SurpriseRememberOutcome {
                action: SurpriseEncodingAction::Skipped,
                surprise: SurpriseUpdate {
                    scope_key,
                    novelty: 0.0,
                    vector_novelty: 0.0,
                    state_novelty: 0.0,
                    previous_momentum: cur_mom,
                    surprise_momentum: cur_mom,
                    effective_surprise: cur_mom,
                    sample_count,
                    updated_at: now,
                },
                salience_boost: 0.0,
                retention_factor: 1.0,
            });
        }

        let raw_peak = req.emotion_peak.unwrap_or(obs.emotion_peak);
        let peak = if raw_peak.is_finite() {
            raw_peak.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sanitized = sanitize_untrusted_external_text(clean_model_text(req.content));
        let trimmed = sanitized.trim();

        let computed_vec = if obs.embedding.is_some() {
            None
        } else if !trimmed.is_empty() {
            self.document_embedding(trimmed, req.extra.scene_context.trim())
                .as_deref()
                .and_then(blob_to_f32)
        } else {
            None
        };
        let eff_emb = obs.embedding.or(computed_vec.as_deref());
        let eff_obs = SurpriseObservation {
            scope: obs.scope,
            embedding: eff_emb,
            emotion_peak: peak,
            valence: obs.valence,
            state_shift: obs.state_shift,
            now: Some(now),
        };
        let surprise = update_surprise_momentum(&self.db, &eff_obs)?;

        if trimmed.is_empty() {
            return Ok(SurpriseRememberOutcome {
                action: SurpriseEncodingAction::Skipped,
                surprise,
                salience_boost: 0.0,
                retention_factor: 1.0,
            });
        }

        let eff = surprise.effective_surprise;
        let is_inflection =
            eff >= living.surprise_high_threshold || peak >= living.surprise_inflection_emotion_floor;
        let is_habituated =
            !is_inflection && eff <= living.surprise_habituation_threshold && peak < 0.35;

        if is_habituated {
            // Only routine, non-protected rows may absorb habituated near-duplicates.
            if let Some(existing_id) =
                self.find_habituated_duplicate(req.kind, trimmed, eff_emb, now)
            {
                let merged = self.merge_habituated_row(existing_id, req, now);
                if merged {
                    return Ok(SurpriseRememberOutcome {
                        action: SurpriseEncodingAction::HabituatedMerged { existing_id },
                        surprise,
                        salience_boost: 0.0,
                        retention_factor: living.surprise_habituated_retention_min,
                    });
                }
            }
        }

        let (initial_salience, retention_factor) = if is_inflection {
            let sal = (0.15 + 0.35 * eff.max(peak)).clamp(0.15, living.salience_max_boost);
            let span = (living.surprise_protected_retention_max
                - living.surprise_protected_retention_min)
                .max(0.1);
            let ret = (living.surprise_protected_retention_min + span * eff.max(peak))
                .clamp(living.surprise_protected_retention_min, living.surprise_protected_retention_max);
            (sal, ret)
        } else if is_habituated {
            let ret = (living.surprise_habituated_retention_min + 1.5 * eff)
                .clamp(living.surprise_habituated_retention_min, 0.75);
            (0.0, ret)
        } else {
            let ret = (0.75 + 0.75 * eff).clamp(0.75, living.surprise_protected_retention_min);
            (0.0, ret)
        };

        let Some(memory_id) = self.remember_entry(req)? else {
            return Ok(SurpriseRememberOutcome {
                action: SurpriseEncodingAction::Skipped,
                surprise,
                salience_boost: 0.0,
                retention_factor: 1.0,
            });
        };

        let high_thr = living.surprise_high_threshold;
        let emo_floor = living.surprise_inflection_emotion_floor;
        let _ = self.db.execute(
            "UPDATE memories \
             SET surprise_score = MAX(surprise_score, ?1), \
                 salience_boost = MAX(salience_boost, ?2), \
                 retention_factor = CASE \
                     WHEN retention_factor > 1.0 OR surprise_score >= ?5 OR emotion_peak >= ?6 \
                         THEN MAX(retention_factor, ?3) \
                     WHEN ?3 > 1.0 \
                         THEN MAX(retention_factor, ?3) \
                     ELSE MIN(retention_factor, ?3) \
                 END \
             WHERE id = ?4",
            &[
                &eff,
                &initial_salience,
                &retention_factor,
                &memory_id,
                &high_thr,
                &emo_floor,
            ],
        );

        let action = if is_inflection {
            SurpriseEncodingAction::EncodedProtected { memory_id }
        } else {
            SurpriseEncodingAction::EncodedNormal { memory_id }
        };
        Ok(SurpriseRememberOutcome {
            action,
            surprise,
            salience_boost: initial_salience,
            retention_factor,
        })
    }

    fn merge_habituated_row(
        &self,
        existing_id: i64,
        req: &RememberRequest<'_>,
        now: f64,
    ) -> bool {
        let _write = self.db.memory_write.lock();
        let existing: Option<(Option<i64>, String, String, String)> = self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT source_event_id, source_event_ids, entities, trigger_cues \
                 FROM memories WHERE id=?1",
                [existing_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .ok()
            .flatten()
        });
        let Some((cur_src_id, cur_src_ids_raw, cur_ent_json, cur_cues)) = existing else {
            return false;
        };
        let next_src_id = cur_src_id.or(req.source_event_id);
        let existing_src_ids = merge_event_ids(&parse_event_ids_json(&cur_src_ids_raw), cur_src_id, &[]);
        let merged_src_ids = merge_event_ids(
            &existing_src_ids,
            req.source_event_id,
            req.source_event_ids,
        );
        let merged_src_json =
            serde_json::to_string(&merged_src_ids).unwrap_or_else(|_| "[]".to_string());
        let (next_ent, next_cues) = merge_entities_and_cues(
            parse_entities_json(&cur_ent_json),
            cur_cues,
            &req.hints,
        );
        let next_ent_json =
            serde_json::to_string(&next_ent).unwrap_or_else(|_| "[]".to_string());
        self.db
            .execute(
                "UPDATE memories \
                 SET updated_at=?1, source_event_id=?2, source_event_ids=?3, \
                     entities=?4, trigger_cues=?5 \
                 WHERE id=?6",
                &[
                    &now,
                    &next_src_id,
                    &merged_src_json,
                    &next_ent_json,
                    &next_cues,
                    &existing_id,
                ],
            )
            .is_ok()
    }

    fn find_habituated_duplicate(
        &self,
        kind: &str,
        trimmed_content: &str,
        incoming_emb: Option<&[f32]>,
        now: f64,
    ) -> Option<i64> {
        let living = &MindSpec::global().living_memory;
        let floor = living.surprise_duplicate_cosine_floor;
        let high_thr = living.surprise_high_threshold;
        let prot_ret = living.surprise_protected_retention_min;
        let incoming_unit = incoming_emb.and_then(normalize_unit_vec);
        let rows: Vec<(i64, String, Option<Vec<u8>>)> = self.db.with_conn(|conn| {
            let sql = format!(
                "SELECT id, content, embedding FROM memories \
                 WHERE kind=?1 AND {VALID_AT} \
                   AND emotion_peak < 0.35 \
                   AND surprise_score < ?4 \
                   AND retention_factor < ?5 \
                 ORDER BY updated_at DESC, id DESC LIMIT 48"
            );
            let Ok(mut stmt) = conn.prepare(&sql) else {
                return Vec::new();
            };
            stmt.query_map(params![kind, now, now, high_thr, prot_ret], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
        });
        for (id, content, emb_blob) in rows {
            if content.eq_ignore_ascii_case(trimmed_content) {
                return Some(id);
            }
            if let (Some(ref qv), Some(blob)) = (&incoming_unit, emb_blob.as_deref()) {
                if let Some(dv) = blob_to_f32(blob).and_then(|v| normalize_unit_vec(&v)) {
                    if dv.len() == qv.len() && (dot_f32(qv, &dv) as f64) >= floor {
                        return Some(id);
                    }
                }
            }
        }
        None
    }

    /// Deterministic Sleep-time Compute Hot Index builder (Letta):
    /// Precomputes active threads, high-salience recent episodes, strong associative emotional anchors,
    /// core attitudes, and confirmed profiles into a compact snapshot persisted in `wife.db` and
    /// compiled into the lock-free-read in-memory cache stamped with `character_epoch` and DB revision.
    /// Serialized under `memory_write` + a single SQLite transaction so concurrent deletes/edits
    /// can never be resurrected by an in-flight rebuild.
    pub fn rebuild_hot_index(
        &self,
        character_epoch: u64,
        now: Option<f64>,
    ) -> Result<HotIndexSnapshot> {
        let when = now.filter(|v| v.is_finite()).unwrap_or_else(now_secs);
        let spec = MindSpec::global();
        let living = &spec.living_memory;

        let _write = self.db.memory_write.lock();
        self.db.with_conn(|conn| -> Result<HotIndexSnapshot> {
            let tx = conn.unchecked_transaction()?;

            // 1. Active threads prioritized by wake flag, due_at, weight, and recency.
            let active_threads: Vec<HotThreadEntry> = {
                let mut stmt = tx.prepare(
                    "SELECT id, subject, summary, owner, wake, weight, due_at, follow_up_at \
                     FROM threads WHERE status='open' \
                     AND NOT EXISTS (SELECT 1 FROM events e WHERE e.id=threads.source_event_id AND e.kind='user' \
                        AND (coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                            OR coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                            OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)) \
                     ORDER BY (wake<>'') DESC, (due_at IS NOT NULL) DESC, weight DESC, updated_at DESC, id DESC \
                     LIMIT ?1",
                )?;
                let collected = stmt
                    .query_map([living.hot_index_max_threads as i64], |r| {
                        Ok(HotThreadEntry {
                            id: r.get(0)?,
                            subject: r.get(1)?,
                            summary: r.get(2)?,
                            owner: r.get(3)?,
                            wake: r.get(4)?,
                            weight: r.get(5)?,
                            due_at: r.get(6)?,
                            follow_up_at: r.get(7)?,
                        })
                    })?
                    .filter_map(Result::ok)
                    .collect();
                collected
            };

            // 2. High-salience recent episodes + embedding lookup map for pre-compiled RAM cache.
            let rows = self.eligible_rows(when, false).unwrap_or_else(|_| Arc::new(Vec::new()));
            let mut row_by_id: HashMap<i64, &MemoryRow> = HashMap::with_capacity(rows.len());
            let mut scored_episodes: Vec<(f64, &MemoryRow)> = Vec::new();
            for row in rows.iter() {
                if matches!(row.kind.as_str(), "self" | "felt") {
                    continue;
                }
                if row.kind == WEB_SEARCH
                    && (when - row.updated_at) > spec.memory_decay.web_search_days * 86400.0
                {
                    continue;
                }
                row_by_id.insert(row.id, row);
                let age = (when - row.updated_at).max(0.0);
                let retention = row.retention_factor.clamp(0.25, 4.0);
                let eff_hl = self.half_life * (1.0 + 2.5 * row.emotion_peak) * retention;
                let recency = 0.5 + 0.5 * 2.0f64.powf(-age / eff_hl.max(60.0));
                let sal_dt = (when - row.last_recalled_at.unwrap_or(row.updated_at)).max(0.0);
                let eff_salience = row.salience_boost.clamp(0.0, living.salience_max_boost)
                    * 2.0f64.powf(-sal_dt / living.salience_half_life_secs.max(60.0));
                let salience_score = recency
                    * (1.0 + eff_salience)
                    * (1.0 + 0.35 * row.surprise_score.clamp(0.0, 1.0))
                    * (1.0 + 0.30 * row.emotion_peak.clamp(0.0, 1.0))
                    * retention.sqrt();
                scored_episodes.push((salience_score, row));
            }
            scored_episodes.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.updated_at.total_cmp(&a.1.updated_at))
                    .then_with(|| a.1.id.cmp(&b.1.id))
            });
            scored_episodes.truncate(living.hot_index_max_episodes);

            let mut salient_episodes = Vec::with_capacity(scored_episodes.len());
            let mut episode_vecs = Vec::with_capacity(scored_episodes.len());
            for (salience_score, row) in scored_episodes {
                salient_episodes.push(HotEpisodeEntry {
                    id: row.id,
                    kind: row.kind.clone(),
                    content: row.content.clone(),
                    scene_context: row.scene_context.clone(),
                    emotion_name: row.emotion_name.clone(),
                    emotion_peak: row.emotion_peak,
                    felt_note: row.felt_note.clone(),
                    salience_score: (salience_score * 10000.0).round() / 10000.0,
                    surprise_score: row.surprise_score,
                    updated_at: row.updated_at,
                    entities: row.entities.clone(),
                    trigger_cues: row.trigger_cues.clone(),
                });
                episode_vecs.push(row.embedding_vec().and_then(|v| normalize_unit_vec(&v)));
            }

            // 3. Strong associative emotional anchors from `memory_associations` + high-emotion memories.
            let top_assocs = self
                .db
                .top_memory_associations(when, living.hot_index_max_anchors * 8);
            let mut assoc_neighbors: HashMap<i64, Vec<HotAnchorNeighbor>> = HashMap::new();
            let mut assoc_sum: HashMap<i64, f64> = HashMap::new();
            for edge in top_assocs {
                let Some(&src_row) = row_by_id.get(&edge.src_id) else {
                    continue;
                };
                let Some(&dst_row) = row_by_id.get(&edge.dst_id) else {
                    continue;
                };
                if matches!(src_row.kind.as_str(), "self" | "felt")
                    || matches!(dst_row.kind.as_str(), "self" | "felt")
                {
                    continue;
                }
                let dt = (when - edge.updated_at).max(0.0);
                let eff_w = edge.weight.clamp(0.0, living.assoc_max_weight)
                    * 2.0f64.powf(-dt / living.assoc_half_life_secs.max(60.0));
                if eff_w < living.assoc_prune_min_weight {
                    continue;
                }
                *assoc_sum.entry(edge.src_id).or_insert(0.0) += eff_w;
                let list = assoc_neighbors.entry(edge.src_id).or_default();
                if list.len() < living.hot_index_max_anchor_neighbors
                    && !list.iter().any(|n| n.memory_id == edge.dst_id)
                {
                    list.push(HotAnchorNeighbor {
                        memory_id: edge.dst_id,
                        weight: (eff_w * 10000.0).round() / 10000.0,
                    });
                }
            }
            let mut anchor_cands: Vec<(f64, i64)> = Vec::new();
            for (&mid, &row) in &row_by_id {
                let a_w = assoc_sum.get(&mid).copied().unwrap_or(0.0);
                if a_w <= 0.0 && row.emotion_peak < 0.45 {
                    continue;
                }
                let sal_dt = (when - row.last_recalled_at.unwrap_or(row.updated_at)).max(0.0);
                let eff_sal = row.salience_boost.clamp(0.0, living.salience_max_boost)
                    * 2.0f64.powf(-sal_dt / living.salience_half_life_secs.max(60.0));
                let score = a_w.min(2.5) + 0.85 * row.emotion_peak.clamp(0.0, 1.0) + eff_sal;
                anchor_cands.push((score, mid));
            }
            anchor_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            anchor_cands.truncate(living.hot_index_max_anchors);

            let mut emotional_anchors = Vec::with_capacity(anchor_cands.len());
            let mut anchor_vecs = Vec::with_capacity(anchor_cands.len());
            for (anchor_score, mid) in anchor_cands {
                if let Some(&row) = row_by_id.get(&mid) {
                    emotional_anchors.push(HotAnchorEntry {
                        memory_id: mid,
                        content: row.content.clone(),
                        emotion_name: row.emotion_name.clone(),
                        emotion_peak: row.emotion_peak,
                        anchor_score: (anchor_score * 10000.0).round() / 10000.0,
                        neighbors: assoc_neighbors.remove(&mid).unwrap_or_default(),
                    });
                    anchor_vecs.push(row.embedding_vec().and_then(|v| normalize_unit_vec(&v)));
                }
            }

            // 4. Core attitudes (scoped lived_attitudes).
            let mut scoped_atts =
                list_scoped_attitudes(&self.db, None, living.hot_index_max_attitudes * 2);
            scoped_atts.sort_by(|a, b| {
                let sa = a.attitude.arousal_intensity * (1.0 + a.surprise_momentum);
                let sb = b.attitude.arousal_intensity * (1.0 + b.surprise_momentum);
                sb.total_cmp(&sa)
                    .then_with(|| b.attitude.updated_at.total_cmp(&a.attitude.updated_at))
                    .then_with(|| a.attitude.id.cmp(&b.attitude.id))
            });
            scoped_atts.truncate(living.hot_index_max_attitudes);
            let mut core_attitudes = Vec::with_capacity(scoped_atts.len());
            let mut attitude_vecs = Vec::with_capacity(scoped_atts.len());
            for item in scoped_atts {
                attitude_vecs.push(
                    item.attitude
                        .embedding
                        .as_deref()
                        .and_then(blob_to_f32)
                        .and_then(|v| normalize_unit_vec(&v)),
                );
                core_attitudes.push(HotAttitudeEntry {
                    id: item.attitude.id,
                    target: item.attitude.target,
                    scope: item.scope,
                    arousal_intensity: item.attitude.arousal_intensity,
                    valence_bias: item.attitude.valence_bias,
                    dominant_emotion: item.attitude.dominant_emotion,
                    attitude_summary: item.attitude.attitude_summary,
                });
            }

            // 5. Core confirmed user understanding profiles.
            let mut profiles = self.db.list_user_understanding(Some(&["confirmed"]));
            profiles.sort_by(|a, b| {
                b.seen_count
                    .cmp(&a.seen_count)
                    .then_with(|| b.updated_at.total_cmp(&a.updated_at))
                    .then_with(|| a.id.cmp(&b.id))
            });
            profiles.truncate(living.hot_index_max_profiles);
            let core_profiles: Vec<HotProfileEntry> = profiles
                .into_iter()
                .map(|p| HotProfileEntry {
                    id: p.id,
                    facet: p.facet,
                    content: p.content,
                })
                .collect();

            let snapshot = HotIndexSnapshot {
                character_epoch,
                built_at: when,
                active_threads,
                salient_episodes,
                emotional_anchors,
                core_attitudes,
                core_profiles,
            };
            let payload = serde_json::to_string(&snapshot)?;
            let epoch_i = character_epoch as i64;
            tx.execute(
                "INSERT INTO memory_hot_index(id, character_epoch, built_at, payload_json) \
                 VALUES(1, ?1, ?2, ?3) \
                 ON CONFLICT(id) DO UPDATE SET \
                 character_epoch=excluded.character_epoch, built_at=excluded.built_at, payload_json=excluded.payload_json",
                params![epoch_i, when, payload],
            )?;
            tx.commit()?;

            let db_revision = self.db.hot_index_revision();
            let compiled = Arc::new(CompiledHotIndex::compile(
                snapshot.clone(),
                db_revision,
                episode_vecs,
                anchor_vecs,
                attitude_vecs,
            ));
            *self.hot_index.write() = Some(compiled);
            Ok(snapshot)
        })
    }

    /// Strict hot-index invalidation: serialized under `db.conn` (clearing persisted DB FIRST,
    /// then clearing RAM cache) so a concurrent cold loader can never resurrect a pre-invalidation snapshot.
    pub fn invalidate_hot_index(&self, _next_character_epoch: u64) {
        self.db.with_conn(|_| {
            let _ = self.db.clear_hot_index();
            *self.hot_index.write() = None;
        });
    }

    /// Read-only cold warm-up from persisted `memory_hot_index` when `character_epoch` matches.
    /// Executes within a single `db.conn` acquisition, sampling `pre_rev` before reading and
    /// verifying `pre_rev == post_rev` before installing into RAM to eliminate TOCTOU races.
    pub fn load_persisted_hot_index(&self, character_epoch: u64) -> Option<HotIndexSnapshot> {
        self.db.with_conn(|_| {
            let pre_rev = self.db.hot_index_revision();
            let row = self.db.load_hot_index()?;
            if row.character_epoch != character_epoch {
                return None;
            }
            let snapshot: HotIndexSnapshot = serde_json::from_str(&row.payload_json).ok()?;
            if snapshot.character_epoch != character_epoch {
                return None;
            }

            let mut mem_ids: Vec<i64> = Vec::with_capacity(
                snapshot.salient_episodes.len() + snapshot.emotional_anchors.len(),
            );
            for ep in &snapshot.salient_episodes {
                mem_ids.push(ep.id);
            }
            for anc in &snapshot.emotional_anchors {
                mem_ids.push(anc.memory_id);
            }
            let mem_blobs = self.db.load_memory_embeddings_by_ids(&mem_ids);
            let mem_vecs: HashMap<i64, Vec<f32>> = mem_blobs
                .into_iter()
                .filter_map(|(id, blob)| {
                    let v = blob_to_f32(&blob).and_then(|raw| normalize_unit_vec(&raw))?;
                    Some((id, v))
                })
                .collect();

            let att_ids: Vec<i64> = snapshot.core_attitudes.iter().map(|a| a.id).collect();
            let att_blobs = self.db.load_attitude_embeddings_by_ids(&att_ids);
            let att_map: HashMap<i64, Vec<f32>> = att_blobs
                .into_iter()
                .filter_map(|(id, blob)| {
                    let v = blob_to_f32(&blob).and_then(|raw| normalize_unit_vec(&raw))?;
                    Some((id, v))
                })
                .collect();

            let ep_vecs: Vec<Option<Vec<f32>>> = snapshot
                .salient_episodes
                .iter()
                .map(|e| mem_vecs.get(&e.id).cloned())
                .collect();
            let anc_vecs: Vec<Option<Vec<f32>>> = snapshot
                .emotional_anchors
                .iter()
                .map(|a| mem_vecs.get(&a.memory_id).cloned())
                .collect();
            let att_vecs: Vec<Option<Vec<f32>>> = snapshot
                .core_attitudes
                .iter()
                .map(|a| att_map.get(&a.id).cloned())
                .collect();

            let post_rev = self.db.hot_index_revision();
            if pre_rev != post_rev {
                return None;
            }
            let compiled = Arc::new(CompiledHotIndex::compile(
                snapshot.clone(),
                pre_rev,
                ep_vecs,
                anc_vecs,
                att_vecs,
            ));
            *self.hot_index.write() = Some(compiled);
            Some(snapshot)
        })
    }

    /// Deterministic, strictly read-only, sub-millisecond speculative hot recall for `arch8a`
    /// speculative prefill:
    /// - Zero DB write locks and zero side effects.
    /// - Verifies both `character_epoch` AND live DB mutation revision `(data_version, hot_revision, gen)`.
    /// - Returns `epoch_matched = false` with empty results on any character epoch or DB mutation invalidation.
    pub fn speculative_hot_recall(
        &self,
        req: &SpeculativeHotRecallRequest<'_>,
    ) -> SpeculativeHotRecallResult {
        if !self.enabled {
            return SpeculativeHotRecallResult {
                character_epoch: req.character_epoch,
                epoch_matched: false,
                cache_hit: false,
                ..Default::default()
            };
        }

        let live_rev = self.db.hot_index_revision();
        let (compiled_opt, cache_hit) = {
            let guard = self.hot_index.read();
            match guard.as_ref() {
                Some(c)
                    if c.snapshot.character_epoch == req.character_epoch
                        && c.db_revision == live_rev =>
                {
                    (Some(Arc::clone(c)), true)
                }
                _ => (None, false),
            }
        };

        let compiled = match compiled_opt {
            Some(c) => c,
            None => {
                if self.load_persisted_hot_index(req.character_epoch).is_none() {
                    return SpeculativeHotRecallResult {
                        character_epoch: req.character_epoch,
                        epoch_matched: false,
                        cache_hit: false,
                        ..Default::default()
                    };
                }
                let post_rev = self.db.hot_index_revision();
                let guard = self.hot_index.read();
                match guard.as_ref() {
                    Some(c)
                        if c.snapshot.character_epoch == req.character_epoch
                            && c.db_revision == post_rev =>
                    {
                        Arc::clone(c)
                    }
                    _ => {
                        return SpeculativeHotRecallResult {
                            character_epoch: req.character_epoch,
                            epoch_matched: false,
                            cache_hit: false,
                            ..Default::default()
                        };
                    }
                }
            }
        };

        let q_trimmed = req.query_text.trim();
        let q_tokens = if q_trimmed.is_empty() {
            HashSet::new()
        } else {
            terms(q_trimmed)
        };
        let q_vec = req.query_vector.and_then(normalize_unit_vec);

        let score_vec = |doc_vec: &Option<Vec<f32>>| -> f64 {
            match (&q_vec, doc_vec) {
                (Some(qv), Some(dv)) if qv.len() == dv.len() => {
                    (dot_f32(qv, dv) as f64).clamp(0.0, 1.0)
                }
                _ => 0.0,
            }
        };

        // Rank episodes purely in-RAM.
        let episodes = if req.max_episodes == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .salient_episodes
                .iter()
                .enumerate()
                .map(|(i, ep)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.episode_tokens[i]);
                    let vec_s = score_vec(&compiled.episode_vecs[i]);
                    let s = ep.salience_score + 1.4 * lex + 1.8 * vec_s;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_episodes)
                .map(|(_, i)| compiled.snapshot.salient_episodes[i].clone())
                .collect()
        };

        // Rank active threads purely in-RAM.
        let threads = if req.max_threads == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .active_threads
                .iter()
                .enumerate()
                .map(|(i, th)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.thread_tokens[i]);
                    let wake_bonus = if !th.wake.is_empty() { 0.4 } else { 0.0 };
                    let s = th.weight + wake_bonus + 1.2 * lex;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_threads)
                .map(|(_, i)| compiled.snapshot.active_threads[i].clone())
                .collect()
        };

        // Rank emotional anchors purely in-RAM.
        let anchors = if req.max_anchors == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .emotional_anchors
                .iter()
                .enumerate()
                .map(|(i, anc)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.anchor_tokens[i]);
                    let vec_s = score_vec(&compiled.anchor_vecs[i]);
                    let s = anc.anchor_score + 1.3 * lex + 1.6 * vec_s;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_anchors)
                .map(|(_, i)| compiled.snapshot.emotional_anchors[i].clone())
                .collect()
        };

        // Rank core attitudes purely in-RAM.
        let attitudes = if req.max_attitudes == 0 {
            Vec::new()
        } else {
            let mut scored: Vec<(f64, usize)> = compiled
                .snapshot
                .core_attitudes
                .iter()
                .enumerate()
                .map(|(i, att)| {
                    let lex = token_overlap_ratio(&q_tokens, &compiled.attitude_tokens[i]);
                    let vec_s = score_vec(&compiled.attitude_vecs[i]);
                    let s = att.arousal_intensity + 1.2 * lex + 1.5 * vec_s;
                    (s, i)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .take(req.max_attitudes)
                .map(|(_, i)| compiled.snapshot.core_attitudes[i].clone())
                .collect()
        };

        let profiles: Vec<HotProfileEntry> = compiled
            .snapshot
            .core_profiles
            .iter()
            .take(req.max_profiles)
            .cloned()
            .collect();

        SpeculativeHotRecallResult {
            character_epoch: req.character_epoch,
            epoch_matched: true,
            cache_hit,
            built_at: compiled.snapshot.built_at,
            episodes,
            threads,
            anchors,
            attitudes,
            profiles,
        }
    }

    /// Emotion names are display text. Compare intensity for the same event using actual peak values so backfills never stack.
    pub fn update_felt_note(
        &self,
        source_event_id: i64,
        emotion_name: &str,
        felt_note: &str,
        peak: f64,
    ) -> bool {
        if !self.enabled || !peak.is_finite() {
            return false;
        }
        let emotion = emotion_name.trim();
        let note = feeling_excerpt(felt_note);
        if emotion.is_empty() && note.is_empty() {
            return false;
        }
        self.db.with_conn(|conn|conn.execute(
            "UPDATE memories SET
             emotion_name=CASE WHEN ?1!='' AND (emotion_name='' OR ?3>emotion_peak) THEN ?1 ELSE emotion_name END,
             felt_note=CASE WHEN ?2!='' AND (felt_note='' OR ?3>emotion_peak) THEN ?2 ELSE felt_note END,
             emotion_peak=max(?3,emotion_peak)
             WHERE source_event_id=?4 AND (?3>emotion_peak OR (?1!='' AND emotion_name='') OR (?2!='' AND felt_note=''))",
            rusqlite::params![emotion,note,peak.clamp(0.,1.),source_event_id]).is_ok_and(|n|n>0))
    }

    pub fn sync_own(&self, items: &[String]) {
        if !self.enabled {
            return;
        }
        let existing: Vec<(i64, String)> = self.db.with_conn(|conn| {
            let Ok(mut stmt) = conn.prepare(
                "SELECT id, content FROM memories WHERE kind='self' AND revision_of IS NULL",
            ) else {
                return Vec::new();
            };
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .collect()
        });
        for (id, content) in existing {
            if !items.contains(&content) {
                let _ = self.delete(id);
            }
        }
        for item in items {
            self.remember(item, "self", None, None, None);
        }
    }

    /// Edits an existing memory body, recomputes its embedding (clearing to NULL when no embedder is available), refreshes hints, and updates graph edges.
    fn document_embedding(&self, content: &str, scene: &str) -> Option<Vec<u8>> {
        let input = if scene.is_empty() { content.to_owned() } else { format!("{content} {scene}") };
        self.embedder.as_ref()?.embed(&[input], false).ok()?.first().map(|v| f32_to_blob(v))
    }

    pub fn edit(&self, memory_id: i64, content: &str, source_event_id: Option<i64>, user_only: bool) -> bool {
        if !self.enabled {
            return false;
        }
        let sanitized_content = sanitize_untrusted_external_text(clean_model_text(content));
        let trimmed = sanitized_content.trim();
        if trimmed.is_empty() {
            return false;
        }
        let now = now_secs();
        let prev = self.db.with_conn(|conn| {
            let sql = format!("SELECT kind, content, scene_context, entities, trigger_cues FROM memories WHERE id=? AND {VALID_AT}");
            conn.query_row(&sql, params![memory_id, now, now], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })
            .optional()
            .ok()
            .flatten()
        });
        let Some((kind, prev_content, scene_context, existing_entities, existing_cues)) = prev else {
            return false;
        };
        if user_only && kind != "user_statement" && kind != REFLECTED {
            return false;
        }
        if matches!(kind.as_str(), "experience" | "felt" | "portrait_history") && trimmed.is_empty() {
            return false;
        }
        let blob_opt = self.document_embedding(trimmed, scene_context.trim());
        let _write = self.db.memory_write.lock();
        if source_event_id.and_then(|id| self.db.event(id)).is_some_and(|e| !e.reliable()) {
            return false;
        }

        // Preserve existing entities and trigger_cues instead of wiping them on edit.
        let updated = self.db.with_conn(|conn| conn.execute(
            &format!("UPDATE memories SET content=?, updated_at=?, source_event_id=COALESCE(?, source_event_id), embedding=?, entities=?, trigger_cues=? WHERE id=? AND content=? AND scene_context=? AND {VALID_AT}"),
            params![
                &trimmed,
                &now,
                &source_event_id,
                &blob_opt,
                &existing_entities,
                &existing_cues,
                &memory_id,
                &prev_content,
                &scene_context,
                &now,
                &now,
            ],
        ));
        if !matches!(updated, Ok(1)) { return false; }
        if prev_content != trimmed {
            self.db.note_replacement(&format!("M{memory_id}"), &prev_content, trimmed, None);
        }
        self.db.notify_changed();
        if kind != FELT {
            self.link_memory_in_graph(memory_id, now);
        }
        true
    }

    /// True bi-temporal versioning (Zep Graphiti / WifeMemory v2):
    /// Closes `old.valid_until = now`, inserts a revised row with `revision_of = Some(old_id)`,
    /// preserves & merges `entities`, `trigger_cues`, and `source_event_ids`, and links a directed
    /// `"supersedes"` graph edge from `new_id -> old_id`.
    pub fn supersede_memory(&self, req: &SupersedeRequest<'_>) -> Option<i64> {
        if !self.enabled {
            return None;
        }
        let sanitized = sanitize_untrusted_external_text(clean_model_text(req.new_content));
        let trimmed = sanitized.trim();
        if trimmed.is_empty() {
            return None;
        }
        let now = req.now.unwrap_or_else(now_secs);
        let old = self.db.with_conn(|conn| {
            let sql = format!(
                "SELECT kind, content, source_event_id, source_event_ids, source_channel, scene_context, \
                        emotion_peak, emotion_name, felt_note, entities, trigger_cues \
                 FROM memories WHERE id=? AND {VALID_AT}"
            );
            conn.query_row(&sql, params![req.old_id, now, now], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, f64>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?,
                    r.get::<_, String>(10)?,
                ))
            })
            .optional()
            .ok()
            .flatten()
        })?;
        let (
            kind,
            old_content,
            old_src_id,
            old_src_ids_raw,
            source_channel,
            scene_context,
            emotion_peak,
            emotion_name,
            felt_note,
            old_ent_json,
            old_cues,
        ) = old;
        if req.user_only && kind != "user_statement" && kind != REFLECTED {
            return None;
        }
        if req
            .source_event_id
            .and_then(|id| self.db.event(id))
            .is_some_and(|e| !e.reliable())
        {
            return None;
        }
        let blob_opt = self.document_embedding(trimmed, scene_context.trim());
        let (merged_ent, merged_cues) = merge_entities_and_cues(
            parse_entities_json(&old_ent_json),
            old_cues,
            &req.hints,
        );
        let ent_json = serde_json::to_string(&merged_ent).unwrap_or_else(|_| "[]".to_string());
        let merged_src_ids = merge_event_ids(
            &parse_event_ids_json(&old_src_ids_raw),
            req.source_event_id.or(old_src_id),
            req.source_event_ids,
        );
        let src_ids_json =
            serde_json::to_string(&merged_src_ids).unwrap_or_else(|_| "[]".to_string());
        let next_src_id = req.source_event_id.or(old_src_id);

        let _write = self.db.memory_write.lock();
        let new_id = self
            .db
            .with_conn(|conn| -> rusqlite::Result<Option<i64>> {
                let tx = conn.unchecked_transaction()?;
                let closed = tx.execute(
                    "UPDATE memories SET valid_until=?1 WHERE id=?2 AND (valid_until IS NULL OR valid_until>?1)",
                    params![now, req.old_id],
                )?;
                if closed != 1 {
                    return Ok(None);
                }
                tx.execute(
                    "INSERT INTO memories(kind, content, created_at, updated_at, source_event_id, source_event_ids, \
                     embedding, source_channel, scene_context, emotion_peak, emotion_name, felt_note, \
                     valid_from, valid_until, revision_of, entities, trigger_cues) \
                     VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?)",
                    params![
                        &kind,
                        trimmed,
                        now,
                        now,
                        next_src_id,
                        &src_ids_json,
                        &blob_opt,
                        &source_channel,
                        &scene_context,
                        emotion_peak,
                        &emotion_name,
                        &felt_note,
                        now,
                        req.old_id,
                        &ent_json,
                        &merged_cues,
                    ],
                )?;
                let inserted_id = tx.last_insert_rowid();
                tx.commit()?;
                Ok(Some(inserted_id))
            })
            .ok()
            .flatten()?;
        drop(_write);

        let _ = self.db.upsert_directed_memory_link(&MemoryLinkWrite {
            src_id: new_id,
            dst_id: req.old_id,
            weight: 0.95,
            rel_type: "supersedes",
            now,
        });
        if old_content != trimmed {
            self.db
                .note_replacement(&format!("M{}", req.old_id), &old_content, trimmed, Some(now));
        }
        self.db.notify_changed();
        if kind != FELT {
            self.link_memory_in_graph(new_id, now);
        }
        Some(new_id)
    }

    /// Lossless drill-down from recalled memory IDs into the append-only `events` ledger.
    pub fn expand_memory_windows(&self, memory_ids: &[i64], radius: usize) -> Vec<VerbatimWindow> {
        if memory_ids.is_empty() {
            return Vec::new();
        }
        let mut anchor_ids = Vec::new();
        self.db.with_conn(|conn| {
            for &mid in memory_ids {
                if let Ok((src_id, src_ids_raw)) = conn.query_row(
                    "SELECT source_event_id, source_event_ids FROM memories WHERE id=?",
                    [mid],
                    |r| Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, String>(1)?)),
                ) {
                    for id in merge_event_ids(&parse_event_ids_json(&src_ids_raw), src_id, &[]) {
                        if !anchor_ids.contains(&id) {
                            anchor_ids.push(id);
                        }
                    }
                }
            }
        });
        let eff_radius = if radius == 0 {
            MindSpec::global().recall.event_drilldown_default_radius
        } else {
            radius
        };
        self.db.expand_event_window(&anchor_ids, eff_radius)
    }

    /// Entity + vector candidate lookup across the FULL valid memory store for reflection
    /// (eliminating the fixed `KNOWN = 64` visibility blind spot).
    pub fn lookup_candidates_for_reflection(
        &self,
        query_text: &str,
        entities: &[String],
        limit: usize,
        now: f64,
    ) -> Vec<(i64, String)> {
        let cap = limit.max(1);
        let Ok(rows) = self.eligible_rows(now, false) else {
            return Vec::new();
        };
        let valid: Vec<&MemoryRow> = rows
            .iter()
            .filter(|r| !matches!(r.kind.as_str(), "self" | "lived" | "felt"))
            .collect();
        if valid.is_empty() {
            return Vec::new();
        }
        let q_terms = terms(query_text);
        let ent_set: HashSet<String> = entities
            .iter()
            .map(|e| e.trim().to_lowercase())
            .filter(|e| e.chars().count() >= 2)
            .collect();
        let qvec = if !query_text.trim().is_empty() {
            self.embed_queries(&[(query_text.trim(), 1.0)])
                .into_iter()
                .next()
                .map(|(v, _)| v)
        } else {
            None
        };

        let mut scored: Vec<(f64, f64, i64, String)> = Vec::with_capacity(valid.len());
        let empty_blob: &[u8] = &[];
        let vec_scores: HashMap<usize, f64> = if let Some(ref qv) = qvec {
            let slices: Vec<&[u8]> = valid
                .iter()
                .map(|r| r.embedding_blob.as_deref().unwrap_or(empty_blob))
                .collect();
            wife_infer::embed_cpu::simd_batch_cosine_top_k_slices(qv, &slices, qv.len(), valid.len())
                .into_iter()
                .map(|(idx, s)| (idx, s as f64))
                .collect()
        } else {
            HashMap::new()
        };

        for (idx, row) in valid.iter().enumerate() {
            let mut score = 0.0f64;
            if !ent_set.is_empty() {
                let overlap = row
                    .entities
                    .iter()
                    .filter(|e| ent_set.contains(&e.to_lowercase()))
                    .count();
                if overlap > 0 {
                    score += 1.5 * overlap as f64;
                }
            }
            if !q_terms.is_empty() {
                let row_terms = terms(&row.content);
                let overlap = q_terms.intersection(&row_terms).count();
                if overlap > 0 {
                    score += (overlap as f64) / (row_terms.len().max(1) as f64).sqrt();
                }
            }
            if let Some(&cos) = vec_scores.get(&idx) {
                if cos > 0.40 {
                    score += 2.0 * cos;
                }
            }
            scored.push((score, row.updated_at, row.id, row.content.clone()));
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        let mut out: Vec<(i64, String)> = scored
            .into_iter()
            .take(cap)
            .map(|(_, _, id, c)| (id, c))
            .collect();
        out.reverse();
        out
    }

    pub fn recall(&self, req: &RecallRequest<'_>) -> Vec<Value> {
        self.recall_structured(req)
    }

    pub fn recall_text(&self, queries: &[&str], k: usize, now: Option<f64>) -> Vec<Value> {
        let mut uniq_queries: Vec<&str> = Vec::new();
        for &q in queries {
            let trimmed = q.trim();
            if !trimmed.is_empty() && !uniq_queries.contains(&trimmed) {
                uniq_queries.push(trimmed);
            }
        }
        let channels = if uniq_queries.is_empty() {
            MemoryQueryChannels::default()
        } else {
            MemoryQueryChannels {
                primary: uniq_queries[0],
                recent_context: &uniq_queries[1..],
                ambient_cues: &[],
            }
        };
        self.recall_structured(&RecallRequest {
            channels,
            k,
            own: 0,
            web: 0,
            now,
            ..Default::default()
        })
    }

    /// Hippocampal memory 2.0 structured multi-channel 3-way heterogeneous retrieval:
    /// Way 1: in-DB IDF-BM25 (entities 2.2x / trigger_cues 1.7x / content+scene 1.0x).
    /// Way 2: dense soft-semantic similarity + cross-modal media matching.
    /// Way 3: 2-hop Personalized PageRank graph diffusion over typed `memory_links` + shared-entity bipartite edges.
    /// Fusion: 3-way weighted RRF + unified emotional/temporal reconsolidation freshness + MMR + 0-recall quiet silence gate.
    pub fn recall_structured(&self, req: &RecallRequest<'_>) -> Vec<Value> {
        self.recall_candidates(req)
    }

    // Re-evaluate membership on every request. Time windows and source
    // event reliability can change without touching a memory row. A hot
    // query scans only IDs and retains the exact order used by the ranker.
    fn eligible_rows(&self, when: f64, felt: bool) -> rusqlite::Result<Arc<Vec<MemoryRow>>> {
        let filter = format!(" FROM memories WHERE (kind<>? OR (? AND created_at<?)) AND {VALID_AT} ORDER BY id");
        let felt_after = MindSpec::global().memory_decay.felt_after_secs;
        let bind = params![FELT, felt, when - felt_after, when, when];
        let read = |conn: &rusqlite::Connection| -> rusqlite::Result<Arc<Vec<MemoryRow>>> {
            let sql = format!("SELECT id, kind, content, created_at, updated_at, source_event_id, embedding, source_channel, scene_context, media_type, media_path, media_embedding, emotion_peak, emotion_name, felt_note, valid_from, valid_until, entities, trigger_cues, source_event_ids, salience_boost, recall_count, last_recalled_at, surprise_score, retention_factor{filter}");
            let mut stmt = conn.prepare_cached(&sql)?;
            let rows = stmt.query_map(bind, decode_recall_row)?.filter_map(Result::ok).collect();
            Ok(Arc::new(rows))
        };
        self.db.with_conn(|conn| {
            if !conn.is_autocommit() { return read(conn); }
            let tx = conn.unchecked_transaction()?;
            let external: i64 = tx.query_row("PRAGMA main.data_version", [], |r| r.get(0))?;
            let local: i64 = tx.query_row("SELECT value FROM temp.recall_revision", [], |r| r.get(0))?;
            let revision = (external, local);
            let mut snapshot = self.recall_rows.lock();
            if let Some(cached) = snapshot.as_ref().filter(|s| {
                s.revision == revision && s.owner.ptr_eq(&Arc::downgrade(&self.db))
            }) {
                let matches = {
                    let mut stmt = tx.prepare_cached(&format!("SELECT id{filter}"))?;
                    let mut ids = stmt.query(bind)?;
                    let mut order = cached.rows.iter();
                    let mut matching = true;
                    while let Some(row) = ids.next()? {
                        if Some(row.get::<_, i64>(0)?) != order.next().map(|r| r.id) {
                            matching = false;
                            break;
                        }
                    }
                    matching && order.next().is_none()
                };
                if matches {
                    tx.commit()?;
                    return Ok(cached.rows.clone());
                }
            }
            let rows = read(&tx)?;
            tx.commit()?;
            *snapshot = Some(RecallRows {
                owner: Arc::downgrade(&self.db), revision, rows: rows.clone(),
            });
            Ok(rows)
        })
    }

    pub(crate) fn recall_candidates(&self, req: &RecallRequest<'_>) -> Vec<Value> {
        let spec = MindSpec::global();
        let channels = &req.channels;
        let query_vectors = req.query_vectors;
        let k = req.k;
        let own = req.own;
        let web = req.web;
        let now = req.now;
        let felt = req.felt;
        let include_self = req.include_self;

        let when = now.unwrap_or_else(now_secs);
        let primary = channels.primary.trim();
        let recent: Vec<&str> = channels
            .recent_context
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != primary)
            .collect();
        let ambient: Vec<&str> = channels
            .ambient_cues
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && *s != primary)
            .collect();
        let sensory_vecs: Vec<Vec<f32>> = query_vectors
            .iter()
            .filter_map(|v| media_unit(v).ok())
            .collect();

        if !self.enabled
            || (primary.is_empty() && recent.is_empty() && ambient.is_empty() && sensory_vecs.is_empty())
        {
            return Vec::new();
        }

        let Ok(rows) = self.eligible_rows(when, felt) else { return Vec::new(); };
        if rows.is_empty() {
            return Vec::new();
        }

        let strength: HashMap<String, f64> = self
            .db
            .get_kv("memory_strength")
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        let current_dom: Option<String> = dominant_emotion(&(self.emotion_values)())
            .filter(|(_, v)| *v >= 0.15)
            .map(|(k, _)| k);

        // Filter expired web_search, faded reflected entries, and card self_memories (unless explicitly requested).
        let mut active_rows: Vec<(&MemoryRow, f64)> = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            if !include_self && row.kind == "self" {
                continue;
            }
            if row.kind == WEB_SEARCH && (when - row.updated_at) > spec.memory_decay.web_search_days * 86400.0 {
                continue;
            }
            let age = (when - row.updated_at).max(0.0);
            let initial = 1.0 + 2.5 * row.emotion_peak;
            let reinforced = (strength.get(&row.id.to_string()).copied().unwrap_or(1.0) - 1.0).max(0.0);
            let retention = row.retention_factor.clamp(0.25, 4.0);
            let mut freshness = if row.kind == REFLECTED {
                let r = (-age / 86400.0 / ((initial + reinforced) * retention * spec.memory_decay.fade_days)).exp();
                if r < spec.memory_decay.faded_threshold {
                    continue;
                }
                r
            } else if row.kind == "self" {
                1.0
            } else {
                // Unified emotion_peak + memory_strength + surprise retention decay across user_statement, experience, lived.
                0.5 + 0.5 * 2.0f64.powf(-age / (self.half_life * (initial + reinforced) * retention))
            };
            freshness *= 1.0 + 0.15 * row.emotion_peak;
            let sal_dt = (when - row.last_recalled_at.unwrap_or(row.updated_at)).max(0.0);
            let eff_salience = row.salience_boost.clamp(0.0, spec.living_memory.salience_max_boost)
                * 2.0f64.powf(-sal_dt / spec.living_memory.salience_half_life_secs.max(60.0));
            freshness *= 1.0 + eff_salience;
            if let Some(ref dom) = current_dom {
                let row_key = FeelingId::from_card_or_ascii(&row.emotion_name)
                    .map(|id| id.as_str())
                    .unwrap_or(row.emotion_name.as_str());
                let dom_key = FeelingId::from_card_or_ascii(dom)
                    .map(|id| id.as_str())
                    .unwrap_or(dom.as_str());
                if !row_key.is_empty() && row_key.eq_ignore_ascii_case(dom_key) {
                    freshness *= 1.12;
                }
            }
            active_rows.push((row, freshness));
        }
        if active_rows.is_empty() {
            return Vec::new();
        }

        let n_docs = active_rows.len();
        let mut id_to_idx: HashMap<i64, usize> = HashMap::with_capacity(n_docs);
        for (idx, (row, _)) in active_rows.iter().enumerate() {
            id_to_idx.insert(row.id, idx);
        }

        // -- Way 1: field-weighted in-DB IDF-BM25 --
        let mut index = self.lexical.lock();
        index.sync(&active_rows, &id_to_idx);
        let docs: Vec<_> = active_rows.iter().map(|(row, _)| index.docs[&row.id].clone()).collect();
        let avgdl = (docs.iter().map(|d| d.len).sum::<f64>() / n_docs as f64).max(1.0);

        let mut query_channels: Vec<(&str, f64)> = Vec::new();
        if !primary.is_empty() {
            query_channels.push((primary, 1.0));
        }
        for &rc in recent.iter().take(12) {
            query_channels.push((rc, 0.55));
        }
        for &ac in ambient.iter().take(24) {
            query_channels.push((ac, 0.25));
        }

        let k1 = 1.2f64;
        let b_param = 0.75f64;
        let mut bm25_scores = vec![0.0f64; n_docs];

        for &(qtext, ch_weight) in &query_channels {
            let q_tokens: Vec<String> = {
                let mut seen = HashSet::new();
                bm25_tokens(qtext)
                    .into_iter()
                    .filter(|t| seen.insert(t.clone()))
                    .collect()
            };
            if q_tokens.is_empty() {
                continue;
            }
            let mut hits = Vec::new();
            let mut has_overlap = false;
            for (idx, doc) in docs.iter().enumerate() {
                let mut coverage = 0;
                let dl = doc.len;
                let wtf = &doc.tf;
                let norm_denom = k1 * (1.0 - b_param + b_param * dl / avgdl);
                let mut s = 0.0f64;
                for qt in &q_tokens {
                    if let Some(&tf) = wtf.get(qt) {
                        let doc_freq = *index.df.get(qt).unwrap_or(&1) as f64;
                        let idf = (((n_docs as f64 - doc_freq + 0.5) / (doc_freq + 0.5)) + 1.0).ln();
                        let len_bonus = match qt.chars().count() {
                            1 if n_docs > 4 && doc_freq > n_docs as f64 * 0.25 => continue,
                            1 => 0.38,
                            _ => 1.45,
                        };
                        coverage += qt.chars().count().min(2);
                        s += idf * len_bonus * (tf * (k1 + 1.0)) / (tf + norm_denom);
                    }
                }
                if s > 0. {
                    has_overlap |= coverage >= 2;
                    hits.push((idx, s, coverage));
                }
            }
            for (idx, score, coverage) in hits {
                let factor = if has_overlap && coverage == 1 { 0.12 } else { 1.0 };
                bm25_scores[idx] += ch_weight * score * factor;
            }
        }
        drop(index);

        // -- Way 2: dense soft-semantic similarity + cross-modal media matching --
        let gemma_multimodal = !sensory_vecs.is_empty()
            || self
                .embedder
                .as_ref()
                .map(|e| {
                    e.supports_multimodal()
                        || e.model_name().to_ascii_lowercase().contains("gemma")
                })
                .unwrap_or(false);

        let queries: Vec<_> = std::iter::once((primary, 1.0))
            .filter(|(s, _)| !s.is_empty())
            .chain(recent.iter().take(8).map(|&s| (s, 0.55)))
            .chain(ambient.iter().take(4).map(|&s| (s, 0.25)))
            .collect();
        let text_qvecs = self.embed_queries(&queries);

        let empty_blob: &[u8] = &[];
        let emb_slices: Vec<&[u8]> = active_rows
            .iter()
            .map(|(row, _)| row.embedding_blob.as_deref().unwrap_or(empty_blob))
            .collect();
        let mut evidence = vec![[0f64; 3]; n_docs];
        let floor = self
            .embedder
            .as_ref()
            .map_or(MindSpec::global().recall.about_him_floor, |e| e.thresholds().0)
            .clamp(0., 0.95);
        for (qv, weight) in &text_qvecs {
            let dim = qv.len();
            let ranked = wife_infer::embed_cpu::simd_batch_cosine_top_k_slices(
                qv,
                &emb_slices,
                dim,
                n_docs,
            );
            let mut sum = 0.0f64;
            let mut count = 0usize;
            for &(_, s) in &ranked {
                let sf = s as f64;
                if sf.is_finite() {
                    count += 1;
                    sum += sf;
                }
            }
            let center = if count >= 4 { (sum / count as f64).clamp(floor, 0.94) } else { floor };
            let lane = if *weight == 1. {
                0
            } else if *weight >= 0.5 {
                1
            } else {
                2
            };
            for &(idx, s) in &ranked {
                let sf = s as f64;
                if !sf.is_finite() {
                    continue;
                }
                let lift = ((sf - center) / (1. - center)).clamp(0., 1.);
                evidence[idx][lane] = evidence[idx][lane].max(weight.sqrt() * lift * sf.max(0.));
            }
        }

        let mut dense_scores = vec![0f64; n_docs];
        let mut sensory_only_flags = vec![false; n_docs];
        for (idx, (row, _)) in active_rows.iter().enumerate() {
            let [primary_e, recent_e, ambient_e] = evidence[idx];
            let mut best_sem = 1. - (1. - primary_e) * (1. - recent_e) * (1. - ambient_e);

            if gemma_multimodal {
                if let (Some(ref mb), Some(bar)) =
                    (&row.media_embedding_blob, text_to_media_bar(&row.media_type))
                {
                    for (qv, cw) in &text_qvecs {
                        best_sem = best_sem.max(cw * media_blob_cosine_score(qv, mb, bar));
                    }
                }
            }

            let is_sensory_only = best_sem == 0.0 && bm25_scores[idx] == 0.0;
            if !sensory_vecs.is_empty() {
                let mut sensory_rel = 0.0f64;
                for svec in &sensory_vecs {
                    if gemma_multimodal {
                        if let Some(ref rb) = row.embedding_blob {
                            sensory_rel = sensory_rel.max(media_blob_cosine_score(
                                svec,
                                rb,
                                MindSpec::global().recall.cross_modal_media_to_text,
                            ));
                        }
                    }
                    if let (Some(ref mb), Some(bar)) =
                        (&row.media_embedding_blob, media_to_media_bar(&row.media_type))
                    {
                        sensory_rel = sensory_rel.max(media_blob_cosine_score(svec, mb, bar));
                    }
                }
                if sensory_rel > 0.0 {
                    best_sem = 1. - (1. - best_sem) * (1. - sensory_rel.clamp(0., 1.));
                    sensory_only_flags[idx] = is_sensory_only;
                }
            }

            dense_scores[idx] = best_sem;
        }

        // -- Quiet noise gate: allow 0-recall silence on casual short chitchat --
        let max_bm25 = bm25_scores.iter().copied().fold(0.0f64, f64::max);
        let max_dense = dense_scores.iter().copied().fold(0.0f64, f64::max);
        if sensory_vecs.is_empty()
            && max_bm25 < spec.recall.silence_bm25_floor
            && max_dense < spec.recall.silence_dense_floor
        {
            return Vec::new();
        }

        // -- Way 3: hippocampal 2-hop Personalized PageRank over typed memory_links + shared entities --
        let edge_floor = spec.recall.link_threshold;
        let mut seed_candidates: Vec<(usize, f64)> = Vec::new();
        for idx in 0..n_docs {
            let b_norm = if max_bm25 > 1e-9 {
                bm25_scores[idx] / max_bm25
            } else {
                0.0
            };
            let d_norm = if max_dense > 1e-9 {
                dense_scores[idx] / max_dense
            } else {
                0.0
            };
            let seed_act = 0.55 * b_norm + 0.55 * d_norm;
            if seed_act > 0.12 {
                seed_candidates.push((idx, seed_act));
            }
        }
        let order = |a: &(usize, f64), b: &(usize, f64)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if seed_candidates.len() > 48 {
            seed_candidates.select_nth_unstable_by(48, order);
            seed_candidates.truncate(48);
        }
        seed_candidates.sort_unstable_by(order);

        let mut ppr_scores = vec![0.0f64; n_docs];
        let mut strong_graph_reached = vec![false; n_docs];
        let mut assoc_hop_boost = vec![0.0f64; n_docs];

        if !seed_candidates.is_empty() {
            let seed_sum: f64 = seed_candidates.iter().map(|(_, s)| *s).sum();
            let mut restart = vec![0.0f64; n_docs];
            let mut seed_ids: Vec<i64> = Vec::with_capacity(seed_candidates.len());
            let mut seed_act_by_idx: HashMap<usize, f64> = HashMap::with_capacity(seed_candidates.len());
            for &(idx, s) in &seed_candidates {
                restart[idx] = s / seed_sum.max(1e-9);
                seed_ids.push(active_rows[idx].0.id);
                seed_act_by_idx.insert(idx, s);
                strong_graph_reached[idx] = true;
            }

            // Aligned typed-edge admission: semantic edges (`about_same`, `causes`, `related`,
            // `supersedes`) >= `edge_floor` (0.55) enter `strong_graph_reached` with full weight;
            // pure temporal `follows` edges keep full PPR weight without pulling unrelated nodes
            // past `strong_graph_reached`.
            let mut adj: Vec<HashMap<usize, (f64, bool)>> = vec![HashMap::new(); n_docs];
            let merge_edge = |adj: &mut Vec<HashMap<usize, (f64, bool)>>,
                              u: usize,
                              v: usize,
                              w: f64,
                              sem: bool| {
                let e1 = adj[u].entry(v).or_insert((0.0, false));
                if w > e1.0 {
                    e1.0 = w;
                }
                e1.1 |= sem;
                let e2 = adj[v].entry(u).or_insert((0.0, false));
                if w > e2.0 {
                    e2.0 = w;
                }
                e2.1 |= sem;
            };
            let hop1_edges = self.db.memory_links_typed_for_seeds(&seed_ids);
            let mut hop1_neighbor_ids: Vec<i64> = Vec::new();
            for (s_id, d_id, w, rel_type) in &hop1_edges {
                if let (Some(&si), Some(&di)) = (id_to_idx.get(s_id), id_to_idx.get(d_id)) {
                    if si != di {
                        let w = *w;
                        let eff_w = if w >= edge_floor { w } else { 0.08 };
                        let sem_strong = w >= edge_floor && rel_type != "follows";
                        merge_edge(&mut adj, si, di, eff_w, sem_strong);
                        if sem_strong {
                            if !seed_ids.contains(d_id) && !hop1_neighbor_ids.contains(d_id) {
                                hop1_neighbor_ids.push(*d_id);
                            }
                            if !seed_ids.contains(s_id) && !hop1_neighbor_ids.contains(s_id) {
                                hop1_neighbor_ids.push(*s_id);
                            }
                        }
                    }
                }
            }
            // REALM strictly 1-hop co-retrieval associative spread from `memory_associations`.
            // Kept separate from the 2-hop PPR adjacency graph so weak co-recalls never inflate
            // to `edge_floor` or cascade across 2 hops into unrelated noise loops.
            let assoc_edges = self.db.memory_associations_for_seeds(&seed_ids);
            let living = &spec.living_memory;
            let assoc_hl = living.assoc_half_life_secs.max(60.0);
            for edge in &assoc_edges {
                if let (Some(&si), Some(&di)) = (id_to_idx.get(&edge.src_id), id_to_idx.get(&edge.dst_id)) {
                    if si != di {
                        let dt = (when - edge.updated_at).max(0.0);
                        let eff_w = edge.weight.clamp(0.0, living.assoc_max_weight)
                            * 2.0f64.powf(-dt / assoc_hl);
                        if eff_w >= living.assoc_ppr_floor {
                            let seed_strength = seed_act_by_idx.get(&si).copied().unwrap_or(0.0);
                            if seed_strength > 0.0 {
                                assoc_hop_boost[di] = (assoc_hop_boost[di] + seed_strength * eff_w)
                                    .min(living.assoc_hop_boost_max);
                            }
                        }
                    }
                }
            }
            if !hop1_neighbor_ids.is_empty() {
                let hop2_edges = self.db.memory_links_typed_for_seeds(&hop1_neighbor_ids);
                for (s_id, d_id, w, rel_type) in &hop2_edges {
                    if let (Some(&si), Some(&di)) = (id_to_idx.get(s_id), id_to_idx.get(d_id)) {
                        if si != di {
                            let w = *w;
                            let eff_w = if w >= edge_floor { w } else { 0.08 };
                            let sem_strong = w >= edge_floor && rel_type != "follows";
                            merge_edge(&mut adj, si, di, eff_w, sem_strong);
                        }
                    }
                }
            }

            let mut entity_postings: HashMap<String, Vec<usize>> = HashMap::new();
            for (idx, (row, _)) in active_rows.iter().enumerate() {
                for ent in &row.entities {
                    let key = ent.to_lowercase();
                    if key.chars().count() >= 2 {
                        entity_postings.entry(key).or_default().push(idx);
                    }
                }
            }
            for posting in entity_postings.values() {
                if posting.len() < 2 || posting.len() > 96 {
                    continue;
                }
                let idf = ((n_docs + 1) as f64 / posting.len() as f64).ln();
                let weight = 0.72 * (idf / 2.0).min(1.0);
                for i in 0..posting.len() {
                    for j in (i + 1)..posting.len() {
                        merge_edge(&mut adj, posting[i], posting[j], weight, weight >= edge_floor);
                    }
                }
            }

            // Mark nodes reachable in 2 hops through semantic edges >= edge_floor (0.55).
            let mut hop1_strong = Vec::new();
            for &(si, _) in &seed_candidates {
                for (&nb, &(w, sem)) in &adj[si] {
                    if sem && w >= edge_floor {
                        strong_graph_reached[nb] = true;
                        hop1_strong.push(nb);
                    }
                }
            }
            for u in hop1_strong {
                for (&nb, &(w, sem)) in &adj[u] {
                    if sem && w >= edge_floor {
                        strong_graph_reached[nb] = true;
                    }
                }
            }

            let alpha = spec.recall.ppr_alpha;
            let mut p = restart.clone();
            for _step in 0..2 {
                let mut next_p: Vec<f64> = restart.iter().map(|&r| (1.0 - alpha) * r).collect();
                for u in 0..n_docs {
                    if p[u] <= 1e-9 || adj[u].is_empty() {
                        continue;
                    }
                    let deg_sum: f64 = adj[u].values().map(|&(w, _)| w).sum();
                    if deg_sum <= 1e-9 {
                        continue;
                    }
                    let mass = alpha * p[u];
                    for (&v, &(w, _)) in &adj[u] {
                        next_p[v] += mass * (w / deg_sum);
                    }
                }
                p = next_p;
            }
            ppr_scores = p;
        }

        // -- 3-way weighted RRF (Reciprocal Rank Fusion) + freshness --
        let bm25_floor = 0.35f64.max(max_bm25 * 0.22);
        let mut r1_list: Vec<(usize, f64)> = bm25_scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > bm25_floor)
            .map(|(i, &s)| (i, s))
            .collect();
        r1_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let min_dense = (max_dense * 0.20).min(0.08);
        let mut r2_list: Vec<(usize, f64)> = dense_scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > min_dense)
            .map(|(i, &s)| (i, s))
            .collect();
        r2_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut r3_list: Vec<(usize, f64)> = ppr_scores
            .iter()
            .enumerate()
            .filter(|&(i, &s)| s >= 0.015 && strong_graph_reached[i])
            .map(|(i, &s)| (i, s))
            .collect();
        r3_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut ranks = vec![[None; 3]; n_docs];
        for (channel, list) in [&r1_list, &r2_list, &r3_list].into_iter().enumerate() {
            for (pos, &(idx, _)) in list.iter().enumerate() {
                ranks[idx][channel] = Some(pos + 1);
            }
        }

        let k_rrf = spec.recall.rrf_k;
        struct ScoredCand<'a> {
            idx: usize,
            score: f64,
            row: &'a MemoryRow,
            sensory_only: bool,
            ppr_only: bool,
            compared: usize,
            max_sim: f64,
        }

        let assoc_cap = spec.living_memory.assoc_hop_boost_max.max(1e-6);
        let assoc_admit_floor = spec.living_memory.assoc_ppr_floor * 0.5;
        let mut cands: Vec<ScoredCand<'_>> = Vec::new();
        for (idx, [in1, in2, in3]) in ranks.into_iter().enumerate() {
            let assoc_only = in1.is_none() && in2.is_none() && in3.is_none();
            if assoc_only && assoc_hop_boost[idx] < assoc_admit_floor {
                continue;
            }
            let mut rrf = 0.0f64;
            if let Some(r) = in1 {
                rrf += 1.0 / (k_rrf + r as f64);
            }
            if let Some(r) = in2 {
                rrf += 1.1 / (k_rrf + r as f64);
            }
            if let Some(r) = in3 {
                rrf += 1.05 / (k_rrf + r as f64);
            }
            let raw_bonus = 0.012
                * ((if max_bm25 > 1e-9 { bm25_scores[idx] / max_bm25 } else { 0.0 })
                    + (if max_dense > 1e-9 { dense_scores[idx] / max_dense } else { 0.0 })
                    + ppr_scores[idx].min(1.0));
            let assoc_norm = (assoc_hop_boost[idx] / assoc_cap).clamp(0.0, 1.0);
            let assoc_bonus = if assoc_only {
                0.035 * assoc_norm
            } else {
                0.025 * assoc_norm
            };
            let (row, freshness) = active_rows[idx];
            let final_score = (rrf + raw_bonus + assoc_bonus) * freshness;
            cands.push(ScoredCand {
                idx,
                score: final_score,
                row,
                sensory_only: sensory_only_flags[idx] || (query_channels.is_empty() && !sensory_vecs.is_empty()),
                compared: 0,
                max_sim: 0.0,
                ppr_only: in1.is_none() && in2.is_none() && in3.is_some(),
            });
        }

        let doc_terms = |i: usize| docs[i].terms.get_or_init(|| terms(&docs[i].content));
        let jaccard = |a: usize, b: usize| -> f64 {
            let (sa, sb) = (doc_terms(a), doc_terms(b));
            if sa.is_empty() || sb.is_empty() {
                return 0.0;
            }
            let inter = sa.intersection(sb).count() as f64;
            let union = (sa.len() + sb.len()) as f64 - inter;
            if union <= 0.0 {
                0.0
            } else {
                inter / union
            }
        };

        let mut pool_b0: Vec<ScoredCand<'_>> = Vec::new();
        let mut pool_b1: Vec<ScoredCand<'_>> = Vec::new();
        let mut pool_b2: Vec<ScoredCand<'_>> = Vec::new();
        for c in cands {
            if is_own_kind(&c.row.kind) {
                pool_b1.push(c);
            } else if c.row.kind == WEB_SEARCH {
                pool_b2.push(c);
            } else {
                pool_b0.push(c);
            }
        }

        let mut sensory_left = spec.recall.sensory_at_most;
        let mut select_bucket = |mut pool: Vec<ScoredCand<'_>>, cap: usize| -> Vec<(f64, usize)> {
            let upper = |c: &ScoredCand<'_>| c.score * if c.ppr_only { 1.08 } else { 1.0 };
            pool.sort_by(|a, b| upper(b).total_cmp(&upper(a)));
            let mut chosen: Vec<(usize, f64)> = Vec::new();
            while chosen.len() < cap && !pool.is_empty() {
                let mut best_pos: Option<usize> = None;
                let mut best_adj = f64::NEG_INFINITY;
                let mut best_id = i64::MAX;
                for (pos, cand) in pool.iter_mut().enumerate() {
                    if upper(cand) < best_adj - 1e-12 {
                        break;
                    }
                    if cand.sensory_only && sensory_left == 0 {
                        continue;
                    }
                    for &(idx, _) in &chosen[cand.compared..] {
                        cand.max_sim = cand.max_sim.max(jaccard(cand.idx, idx));
                    }
                    cand.compared = chosen.len();
                    let max_sim = cand.max_sim;
                    let mut adj_score = cand.score;
                    if max_sim > 0.65 {
                        adj_score *= 1.0 - 0.35 * ((max_sim - 0.65) / 0.35).clamp(0.0, 1.0);
                    } else if cand.ppr_only && max_sim < 0.25 {
                        adj_score *= 1.08;
                    }
                    if adj_score > best_adj
                        || ((adj_score - best_adj).abs() < 1e-12 && cand.row.id < best_id)
                    {
                        best_id = cand.row.id;
                        best_adj = adj_score;
                        best_pos = Some(pos);
                    }
                }
                let Some(pos) = best_pos else {
                    break;
                };
                let picked = pool.remove(pos);
                if picked.sensory_only {
                    sensory_left = sensory_left.saturating_sub(1);
                }
                chosen.push((picked.idx, best_adj));
            }
            chosen.into_iter().map(|(idx, s)| (s, idx)).collect()
        };

        let b0 = select_bucket(pool_b0, k);
        let b1 = select_bucket(pool_b1, own);
        let b2 = select_bucket(pool_b2, web);
        let picked: Vec<(f64, &MemoryRow)> = b0
            .into_iter()
            .chain(b1)
            .chain(b2)
            .map(|(s, idx)| (s, active_rows[idx].0))
            .collect();

        picked
            .into_iter()
            .map(|(s, r)| {
                let mut m = serde_json::Map::new();
                m.insert("id".into(), json!(r.id));
                m.insert("content".into(), json!(r.content));
                m.insert("kind".into(), json!(r.kind));
                m.insert("created_at".into(), json!(r.created_at));
                m.insert("source_channel".into(), json!(r.source_channel));
                m.insert("scene_context".into(), json!(r.scene_context));
                m.insert("emotion_peak".into(), json!(r.emotion_peak));
                m.insert("emotion_name".into(), json!(r.emotion_name));
                m.insert("felt_note".into(), json!(r.felt_note));
                if !r.source_event_ids.is_empty() {
                    m.insert("source_event_ids".into(), json!(r.source_event_ids));
                }
                if !r.media_type.is_empty() {
                    m.insert("media_type".into(), json!(r.media_type));
                    m.insert("media_path".into(), json!(r.media_path));
                }
                m.insert("score".into(), json!((s * 1000.0).round() / 1000.0));
                Value::Object(m)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;

    struct FakeSceneEmbedder;

    impl EmbedClient for FakeSceneEmbedder {
        fn model_name(&self) -> &str {
            "fake"
        }

        fn thresholds(&self) -> (f64, f64, f64) {
            (0.30, 0.35, 0.42)
        }

        fn embed(&self, texts: &[String], _is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let rain = if t.contains("rain") || t.contains("raining") {
                        1.0
                    } else {
                        0.0
                    };
                    let code = if t.contains("requirements") || t.contains("coding") {
                        1.0
                    } else {
                        0.0
                    };
                    let norm = ((rain * rain + code * code) as f32).sqrt().max(1.0);
                    vec![rain / norm, code / norm]
                })
                .collect())
        }
    }

    fn axis768(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; MEDIA_DIM];
        v[idx] = 1.0;
        v
    }

    fn near768(idx: usize, cosine: f32, rem: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; MEDIA_DIM];
        v[idx] = cosine;
        v[rem] = (1.0 - cosine * cosine).max(0.0).sqrt();
        v
    }

    fn make_bmp(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
        let row_bytes = w * 3;
        let pad = (4 - (row_bytes % 4)) % 4;
        let stride = row_bytes + pad;
        let pixel_bytes = stride * h;
        let file_size = 54 + pixel_bytes;
        let mut out = Vec::with_capacity(file_size as usize);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&file_size.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(w as i32).to_le_bytes());
        out.extend_from_slice(&(h as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&pixel_bytes.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        for _ in 0..h {
            for _ in 0..w {
                out.extend_from_slice(&[b, g, r]);
            }
            out.extend(std::iter::repeat(0u8).take(pad as usize));
        }
        out
    }

    fn make_wav(sample_val: i16, seconds: f64) -> Vec<u8> {
        let sr = 16000u32;
        let count = ((sr as f64) * seconds).round() as usize;
        let data_len = (count * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for _ in 0..count {
            out.extend_from_slice(&sample_val.to_le_bytes());
        }
        out
    }

    struct FakeGemmaMultimodal {
        docs: HashMap<String, Vec<f32>>,
        queries: HashMap<String, Vec<f32>>,
        image_calls: Mutex<usize>,
        audio_calls: Mutex<usize>,
    }

    impl EmbedClient for FakeGemmaMultimodal {
        fn model_name(&self) -> &str {
            "embeddinggemma-2-bf16"
        }

        fn thresholds(&self) -> (f64, f64, f64) {
            gemma_thresholds()
        }

        fn supports_multimodal(&self) -> bool {
            true
        }

        fn supports_audio_embedding(&self) -> bool {
            true
        }

        fn embed(&self, texts: &[String], is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
            let table = if is_query { &self.queries } else { &self.docs };
            Ok(texts
                .iter()
                .map(|t| {
                    table
                        .get(t)
                        .cloned()
                        .unwrap_or_else(|| axis768(if is_query { 8 } else { 7 }))
                })
                .collect())
        }

        fn embed_image(&self, _image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
            *self.image_calls.lock() += 1;
            Ok(axis768(0))
        }

        fn embed_audio(&self, _audio_bytes: &[u8], _fmt: &str) -> anyhow::Result<Vec<f32>> {
            *self.audio_calls.lock() += 1;
            Ok(axis768(1))
        }
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_proust_scene_embedding_mood_boost_reinforce_and_felt_note() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_000_000.0;
        let eid = db
            .add_event(
                "user",
                "up late again",
                "user",
                Some(now - 60.0),
                serde_json::Map::new(),
            )
            .unwrap();

        let mut mem = Memory::new(Arc::clone(&db), Some(Arc::new(FakeSceneEmbedder)), true);
        let id1 = mem
            .remember_rich(&RememberRequest {
                content: "stayed up past 2am fixing requirements until he relaxed",
                kind: "experience",
                source_event_id: Some(eid),
                at: Some(now - 60.0),
                emotion_peak: Some(0.65),
                extra: MemoryExtra {
                    scene_context: "late night rain and soft sigh",
                    emotion_name: "worried",
                    felt_note: "worried he would push himself too hard",
                },
                ..Default::default()
            })
            .unwrap();
        let id2 = mem
            .remember_rich(&RememberRequest {
                content: "fixed requirements and went to sleep early",
                kind: "experience",
                at: Some(now - 60.0),
                emotion_peak: Some(0.65),
                extra: MemoryExtra {
                    scene_context: "late night rain and soft sigh",
                    emotion_name: "happy",
                    felt_note: "",
                },
                ..Default::default()
            })
            .unwrap();

        // Real runtime uses ASCII FeelingId keys in emotions map.
        mem.emotion_values = Arc::new(|| {
            let mut m = HashMap::new();
            m.insert("worried".to_string(), 0.60);
            m
        });
        let got = mem.recall_text(&["raining outside again"], 4, Some(now));
        assert_eq!(got.len(), 2);
        assert_eq!(got[0]["id"].as_i64(), Some(id1));
        assert_eq!(got[0]["emotion_name"].as_str(), Some("worried"));
        assert_eq!(got[0]["felt_note"].as_str(), Some("worried he would push himself too hard"));
        assert_eq!(got[0]["scene_context"].as_str(), Some("late night rain and soft sigh"));
        assert!((got[0]["emotion_peak"].as_f64().unwrap() - 0.65).abs() < 1e-6);
        assert!(got[0]["score"].as_f64().unwrap() > got[1]["score"].as_f64().unwrap());

        mem.reinforce_recalled(&[id1, id1, id2]);
        let s1 = db.get_kv("memory_strength").unwrap();
        assert!((s1[id1.to_string()].as_f64().unwrap() - 1.25).abs() < 1e-6);
        for _ in 0..20 {
            mem.reinforce_recalled(&[id1]);
        }
        let s2 = db.get_kv("memory_strength").unwrap();
        assert!((s2[id1.to_string()].as_f64().unwrap() - 4.0).abs() < 1e-6);

        assert!(!mem.update_felt_note(eid, "worried", "weaker note", 0.1));
        assert!(mem.update_felt_note(eid, "worried", "really afraid he will burn out", 0.95));
        let after = mem.recall_text(&["raining outside again"], 4, Some(now));
        let row1 = after.iter().find(|v| v["id"].as_i64() == Some(id1)).unwrap();
        assert_eq!(row1["emotion_name"].as_str(), Some("worried"));
        assert_eq!(row1["felt_note"].as_str(), Some("really afraid he will burn out"));
    }

    #[test]
    fn test_multimodal_remember_dedup_delete_and_cross_modal_recall() {
        let dir = std::env::temp_dir().join(format!(
            "wife_mind_mm_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("hana.sqlite");
        let db = Arc::new(Database::open(db_path.to_str().unwrap()).unwrap());

        let fx: &'static serde_json::Value = memory_fx();
        let mut docs = HashMap::new();
        docs.insert(fx["mm_doc_beach"].as_str().unwrap().to_string(), near768(0, 0.76, 5));
        docs.insert(fx["mm_doc_unrelated"].as_str().unwrap().to_string(), near768(0, 0.62, 5));
        let mut queries = HashMap::new();
        queries.insert(fx["mm_query_sunset"].as_str().unwrap().to_string(), near768(0, 0.72, 10));
        queries.insert(fx["mm_query_rain"].as_str().unwrap().to_string(), near768(1, 0.71, 11));

        let fake = Arc::new(FakeGemmaMultimodal {
            docs,
            queries,
            image_calls: Mutex::new(0),
            audio_calls: Mutex::new(0),
        });
        let mem = Memory::new(
            Arc::clone(&db),
            Some(Arc::clone(&fake) as Arc<dyn EmbedClient>),
            true,
        );

        let red_bmp = make_bmp(8, 6, 220, 40, 40);
        let mm_img1 = fx["mm_img1"].as_str().unwrap();
        let img1 = mem
            .remember_image(mm_img1, &red_bmp, MemoryExtra::default())
            .unwrap()
            .unwrap();
        // Same image with a different caption reuses the computed image vector without calling embed_image again.
        let img2 = mem
            .remember_image(fx["mm_img2"].as_str().unwrap(), &red_bmp, MemoryExtra::default())
            .unwrap()
            .unwrap();
        assert_ne!(img1, img2);
        assert_eq!(
            mem.remember_image(mm_img1, &red_bmp, MemoryExtra::default())
                .unwrap(),
            Some(img1)
        );
        assert_eq!(*fake.image_calls.lock(), 1);

        let clip = make_wav(100, 0.25);
        let aud1 = mem
            .remember_audio(fx["mm_aud1"].as_str().unwrap(), &clip, "wav", MemoryExtra::default())
            .unwrap()
            .unwrap();
        assert_eq!(*fake.audio_calls.lock(), 1);
        // Recordings exceeding 15 seconds must be rejected.
        assert!(mem
            .remember_audio(fx["mm_aud_long"].as_str().unwrap(), &make_wav(50, 16.0), "wav", MemoryExtra::default())
            .is_err());

        let (mtype, loaded_bytes, meta) = mem.load_media(img1).unwrap();
        assert_eq!(mtype, "image");
        assert_eq!(loaded_bytes, red_bmp);
        assert_eq!(meta["width"].as_u64(), Some(8));
        assert_eq!(meta["height"].as_u64(), Some(6));

        let txt_id = mem
            .remember(fx["mm_doc_beach"].as_str().unwrap(), "user_statement", None, None, None)
            .unwrap();
        mem.remember(fx["mm_doc_unrelated"].as_str().unwrap(), "user_statement", None, None, None);

        // 1. Text query recalls image and audio memories cross-modally.
        let got_img = mem.recall(&RecallRequest {
            channels: MemoryQueryChannels {
                primary: fx["mm_query_sunset"].as_str().unwrap(),
                ..Default::default()
            },
            k: 6,
            own: 2,
            web: 2,
            ..Default::default()
        });
        let got_img_ids: HashSet<i64> = got_img
            .iter()
            .filter_map(|v| v["id"].as_i64())
            .collect();
        assert!(got_img_ids.contains(&img1) && got_img_ids.contains(&img2));

        let got_aud = mem.recall(&RecallRequest {
            channels: MemoryQueryChannels {
                primary: fx["mm_query_rain"].as_str().unwrap(),
                ..Default::default()
            },
            k: 6,
            own: 2,
            web: 2,
            ..Default::default()
        });
        assert_eq!(got_aud.len(), 1);
        assert_eq!(got_aud[0]["id"].as_i64(), Some(aud1));
        assert_eq!(got_aud[0]["media_type"].as_str(), Some("audio"));

        // 2. Sensory frame vector recalls text memories cross-modally (MEDIA_TO_TEXT > 0.70) and image memories same-modally (MEDIA_TO_MEDIA > 0.91).
        let qv = [axis768(0)];
        let by_vec = mem.recall(&RecallRequest {
            query_vectors: &qv,
            k: 6,
            own: 2,
            web: 2,
            ..Default::default()
        });
        assert!(by_vec.len() <= MindSpec::global().recall.sensory_at_most);
        let by_vec_ids: HashSet<i64> = by_vec.iter().filter_map(|v| v["id"].as_i64()).collect();
        assert!(
            by_vec_ids.contains(&img1)
                || by_vec_ids.contains(&img2)
                || by_vec_ids.contains(&txt_id)
        );

        // 3. Ref-counted safe deletion: shared file stays after deleting img1 and is removed after deleting img2.
        assert!(mem.delete(img1));
        assert!(mem.load_media(img2).is_some());
        assert!(mem.delete(img2));
        assert!(mem.load_media(img2).is_none());

        drop(mem);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recall_rows_track_commits_windows_events_and_rollback() -> anyhow::Result<()> {
        let work = wife_core::TestWorkspace::new("recall_revisions");
        let db = Arc::new(Database::open(work.path().join("memory.sqlite"))?);
        let mem = Memory::new(db.clone(), None, true);
        db.with_conn(|c| c.execute_batch(
            "INSERT INTO events(id,at,kind) VALUES(7,1,'user');
             INSERT INTO memories(id,kind,content,created_at,updated_at,source_event_id,valid_from,valid_until,embedding)
             VALUES(1,'user_statement','1',1,1,7,10,20,X'0000803F00000000');
             INSERT INTO memories(id,kind,content,created_at,updated_at) VALUES(2,'felt','2',1,1);"
        ))?;
        assert!(mem.eligible_rows(9., false)?.is_empty());
        let first = mem.eligible_rows(10., false)?;
        assert_eq!(first[0].embedding_vec().as_deref(), Some(&[1.0f32, 0.0][..]));
        db.set_kv("probe", &json!(1));
        assert!(Arc::ptr_eq(&first, &mem.eligible_rows(11., false)?));
        db.with_conn(|c| c.execute_batch(
            "BEGIN;
             UPDATE memories SET embedding=X'000000000000803F', content='3' WHERE id=1;"
        ))?;
        assert_eq!(mem.eligible_rows(11., false)?[0].content, "3");
        db.with_conn(|c| c.execute_batch("ROLLBACK"))?;
        assert!(Arc::ptr_eq(&first, &mem.eligible_rows(11., false)?));
        db.with_conn(|c| c.execute_batch("UPDATE memories SET embedding=X'000000000000803F' WHERE id=1;"))?;
        let edited = mem.eligible_rows(11., false)?;
        assert_eq!(first[0].updated_at, edited[0].updated_at);
        assert_eq!(edited[0].embedding_vec().as_deref(), Some(&[0.0f32, 1.0][..]));
        db.with_conn(|c| c.execute_batch("UPDATE events SET meta=json_object('misheard',1) WHERE id=7"))?;
        assert!(mem.eligible_rows(11., false)?.is_empty());
        db.with_conn(|c| c.execute_batch("UPDATE events SET meta='{}' WHERE id=7"))?;
        assert_eq!(mem.eligible_rows(11., false)?.len(), 1);
        assert!(mem.eligible_rows(20., false)?.is_empty());
        let felt_after = MindSpec::global().memory_decay.felt_after_secs;
        assert!(mem.eligible_rows(1. + felt_after, true)?.is_empty());
        assert_eq!(mem.eligible_rows(2. + felt_after, true)?[0].id, 2);
        let copy = mem.clone_for_db(Arc::new(db.copy_in_memory()?));
        assert_eq!(mem.eligible_rows(11., false)?[0].content, "1");
        let other = rusqlite::Connection::open(&db.path)?;
        other.execute("UPDATE memories SET content='4' WHERE id=1", [])?;
        assert_eq!(mem.eligible_rows(11., false)?[0].content, "4");
        assert_eq!(copy.eligible_rows(11., false)?[0].content, "1");
        db.with_conn(|c| c.execute_batch(
            "DELETE FROM memories;
             INSERT INTO memories(id,kind,content,created_at,updated_at) VALUES(1,'user_statement','5',1,1);"
        ))?;
        assert_eq!(mem.eligible_rows(11., false)?[0].content, "5");
        assert!(mem.eligible_rows(11., false)?[0].embedding_blob.is_none());
        Ok(())
    }

    fn memory_fx() -> &'static serde_json::Value {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/memory.json")).unwrap()
        })
    }

    struct MockMigraineEmbedder;

    impl EmbedClient for MockMigraineEmbedder {
        fn model_name(&self) -> &str {
            "mock-hippocampal"
        }

        fn thresholds(&self) -> (f64, f64, f64) {
            (0.30, 0.35, 0.42)
        }

        fn embed(&self, texts: &[String], _is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
            let fx = memory_fx();
            let has_any = |t: &str, key: &str| -> bool {
                fx[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|w| t.contains(w.as_str().unwrap()))
            };
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; 1027];
                    if has_any(t, "mock_migraine_terms") {
                        v[0] = 1.0;
                    } else if has_any(t, "mock_coffee_terms") {
                        v[1] = 1.0;
                    } else if has_any(t, "mock_cat_terms") {
                        v[2] = 1.0;
                    } else {
                        let mut h: usize = 5381;
                        for b in t.as_bytes() {
                            h = h.wrapping_mul(33).wrapping_add(*b as usize);
                        }
                        // Keep unspecified test vectors orthogonal so dozens of background entries do not collide in 29 buckets.
                        v[3 + (h % 1024)] = 1.0;
                    }
                    v
                })
                .collect())
        }
    }

    #[test]
    fn test_hippocampal_multihop_recall_offline_and_mock_embedder_and_silence_gate() {
        let fx = memory_fx();
        let distractors: Vec<&str> = fx["distractors_12"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();

        for use_mock in [false, true] {
            let db = Arc::new(Database::open(":memory:").unwrap());
            let now = 1_770_500_000.0;
            let embedder: Option<Arc<dyn EmbedClient>> = if use_mock {
                Some(Arc::new(MockMigraineEmbedder))
            } else {
                None
            };
            let mem = Memory::new(Arc::clone(&db), embedder, true);

            for (i, txt) in distractors.iter().enumerate() {
                let ts = now - ((i as f64 + 10.0) * 86400.0);
                mem.remember(txt, "reflected", None, Some(ts), Some(0.2))
                    .unwrap();
            }

            let m1 = mem
                .remember(
                    fx["hop_m1"].as_str().unwrap(),
                    "reflected",
                    None,
                    Some(now - 5.0 * 86400.0),
                    Some(0.5),
                )
                .unwrap();
            let m2 = mem
                .remember(
                    fx["hop_m2"].as_str().unwrap(),
                    "reflected",
                    None,
                    Some(now - 4.0 * 86400.0),
                    Some(0.3),
                )
                .unwrap();
            let m3 = mem
                .remember(
                    fx["hop_m3"].as_str().unwrap(),
                    "reflected",
                    None,
                    Some(now - 3.0 * 86400.0),
                    Some(0.5),
                )
                .unwrap();

            // These three memories span different days; links come from structured reflection output, never topic similarity alone.
            if !use_mock {
                assert!(db.memory_links_for_seeds(&[m2]).is_empty());
            }
            mem.merge_hippocampal_hints(
                m1,
                HippocampalHints {
                    entities: &[fx["hop_m1_entity"].as_str().unwrap().into()],
                    trigger_cues: fx["hop_m1_cues"].as_str().unwrap(),
                },
            );
            mem.merge_hippocampal_hints(
                m2,
                HippocampalHints {
                    entities: &[fx["hop_m2_entity"].as_str().unwrap().into()],
                    trigger_cues: fx["hop_m2_cues"].as_str().unwrap(),
                },
            );
            mem.merge_hippocampal_hints(
                m3,
                HippocampalHints {
                    entities: &[fx["hop_m3_entity"].as_str().unwrap().into()],
                    trigger_cues: fx["hop_m3_cues"].as_str().unwrap(),
                },
            );
            let links_m2 = db.memory_links_for_seeds(&[m2]);
            assert!(
                links_m2.iter().any(|&(s, d, w)| ((s == m2 && d == m1) || (s == m1 && d == m2)) && w >= 0.60),
                "mode={use_mock}: expected strong link M1<->M2, got {links_m2:?}"
            );
            assert!(
                links_m2.iter().any(|&(s, d, w)| ((s == m2 && d == m3) || (s == m3 && d == m2)) && w >= 0.60),
                "mode={use_mock}: expected strong link M2<->M3, got {links_m2:?}"
            );

            // Multi-hop query: only mentions wind + heavy head -> must pull M1 + M2 + M3 into Top-4
            let q = MemoryQueryChannels {
                primary: fx["hop_query"].as_str().unwrap(),
                recent_context: &[],
                ambient_cues: &[],
            };
            let got = mem.recall_structured(&RecallRequest {
            channels: q,
            k: 4,
            own: 0,
            web: 0,
            now: Some(now),
            ..Default::default()
        });
            let top4_ids: HashSet<i64> = got.iter().filter_map(|v| v["id"].as_i64()).collect();
            assert!(
                top4_ids.contains(&m1) && top4_ids.contains(&m2) && top4_ids.contains(&m3),
                "mode={use_mock}: expected M1({m1}), M2({m2}), M3({m3}) all in Top-4, got {got:?}"
            );

            // Silence gate: unrelated greetings must return 0 memories
            for chitchat in fx["chitchat"].as_array().unwrap() {
                let chitchat = chitchat.as_str().unwrap();
                let quiet_q = MemoryQueryChannels {
                    primary: chitchat,
                    recent_context: &[],
                    ambient_cues: &[],
                };
                let quiet_got = mem.recall_structured(&RecallRequest {
            channels: quiet_q,
            k: 4,
            own: 0,
            web: 0,
            now: Some(now),
            ..Default::default()
        });
                assert!(
                    quiet_got.is_empty(),
                    "mode={use_mock}: greeting '{chitchat}' must return 0 memories, got {quiet_got:?}"
                );
            }
        }
    }

    #[test]
    fn test_memory_edit_recomputes_embedding_entities_cues_and_graph_links() {
        let fx = memory_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_600_000.0;
        let mem = Memory::new(Arc::clone(&db), Some(Arc::new(MockMigraineEmbedder)), true);

        let m_coffee = mem
            .remember(fx["edit_coffee"].as_str().unwrap(), "reflected", None, Some(now - 5000.0), None)
            .unwrap();
        let m_cat = mem
            .remember(fx["edit_cat"].as_str().unwrap(), "reflected", None, Some(now - 9000.0), None)
            .unwrap();
        let m_target = mem
            .remember(fx["edit_target"].as_str().unwrap(), "reflected", None, Some(now - 100.0), None)
            .unwrap();

        let (emb_before, ent_before): (Option<Vec<u8>>, String) = db.with_conn(|c| {
            c.query_row(
                "SELECT embedding, entities FROM memories WHERE id=?",
                [m_target],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap()
        });
        assert!(emb_before.is_some());
        assert_eq!(ent_before, "[]");
        mem.merge_hippocampal_hints(
            m_target,
            HippocampalHints {
                entities: &[fx["edit_target_entity"].as_str().unwrap().into()],
                trigger_cues: fx["edit_target_cues"].as_str().unwrap(),
            },
        );
        let links_before = db.memory_links_for_seeds(&[m_target]);
        assert!(links_before.iter().any(|&(s, d, _)| s == m_target && d == m_coffee));

        // Edit content to cat domain -> embedding, entities, trigger_cues, and graph links all refresh
        assert!(mem.edit(m_target, fx["edit_new_cat"].as_str().unwrap(), None, true));
        let (emb_after, ent_after, cues_after): (Option<Vec<u8>>, String, String) = db.with_conn(|c| {
            c.query_row(
                "SELECT embedding, entities, trigger_cues FROM memories WHERE id=?",
                [m_target],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap()
        });
        assert!(emb_after.is_some());
        assert_ne!(emb_before, emb_after, "edit must recompute embedding");
        // WifeMemory v2: edit() preserves existing entities and trigger_cues instead of wiping them.
        assert!(ent_after.contains(fx["edit_target_entity"].as_str().unwrap()));
        assert!(cues_after.contains(fx["edit_target_cues"].as_str().unwrap()));
        mem.merge_hippocampal_hints(
            m_target,
            HippocampalHints {
                entities: &[fx["edit_new_entity"].as_str().unwrap().into()],
                trigger_cues: fx["edit_new_cues"].as_str().unwrap(),
            },
        );
        let links_after = db.memory_links_for_seeds(&[m_target]);
        assert!(
            links_after.iter().any(|&(s, d, _)| s == m_target && d == m_cat),
            "edit must refresh memory_links to new domain: {links_after:?}"
        );

        // Editing without an embedder must set embedding = NULL (never keep stale vector)
        let offline_mem = Memory::new(Arc::clone(&db), None, true);
        assert!(offline_mem.edit(m_target, fx["edit_offline_cat"].as_str().unwrap(), None, true));
        let emb_offline: Option<Vec<u8>> = db.with_conn(|c| {
            c.query_row("SELECT embedding FROM memories WHERE id=?", [m_target], |r| r.get(0))
                .unwrap()
        });
        assert!(emb_offline.is_none(), "offline edit must clear stale embedding to NULL");
    }

    #[test]
    fn test_short_utterance_single_char_root_eye_mask_recall() {
        let fx = memory_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_700_000.0;
        let mem = Memory::new(Arc::clone(&db), None, true);

        let eye_target = fx["eye_target"].as_str().unwrap();
        let eye_query = fx["eye_query"].as_str().unwrap();
        let eye_term = fx["eye_term"].as_str().unwrap();
        let eye_keyword = fx["eye_keyword"].as_str().unwrap();
        let target_id = mem
            .remember(eye_target, "user_statement", None, Some(now - 86400.0), None)
            .unwrap();
        for (i, d) in fx["eye_distractors"].as_array().unwrap().iter().enumerate() {
            mem.remember(
                d.as_str().unwrap(),
                "user_statement",
                None,
                Some(now - 86400.0 * (i as f64 + 2.0)),
                None,
            );
        }

        // Every single character participates in retrieval by document frequency with no body-part allowlist.
        let t_q = terms(eye_query);
        let t_m = terms(eye_target);
        assert!(t_q.contains(eye_term) && t_m.contains(eye_term));

        let q = MemoryQueryChannels {
            primary: eye_query,
            recent_context: &[],
            ambient_cues: &[],
        };
        let got = mem.recall_structured(&RecallRequest {
            channels: q.clone(),
            k: 4,
            own: 0,
            web: 0,
            now: Some(now),
            ..Default::default()
        });
        let first = mem.lexical.lock().docs[&target_id].clone();
        let again = mem.recall_structured(&RecallRequest {
            channels: q,
            k: 4,
            own: 0,
            web: 0,
            now: Some(now),
            ..Default::default()
        });
        assert!(Arc::ptr_eq(&first, &mem.lexical.lock().docs[&target_id]));
        assert_eq!(got, again);
        assert!(
            got.iter().any(|r| r.get("id").and_then(Value::as_i64) == Some(target_id) && r.get("content").and_then(Value::as_str).unwrap_or("").contains(eye_keyword)),
            "expected '{eye_target}' in Top-4 for '{eye_query}', got: {got:?}"
        );
    }

    #[test]
    fn test_cross_channel_iced_coffee_away_leg_numb_two_hop_recall() {
        let fx = memory_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_700_000.0;
        let mem = Memory::new(Arc::clone(&db), None, true);

        let target_id = mem
            .remember_hippocampal(&RememberRequest {
                content: fx["coffee_target"].as_str().unwrap(),
                kind: "user_statement",
                at: Some(now - 172800.),
                hints: HippocampalHints {
                    entities: &[fx["coffee_entity"].as_str().unwrap().into()],
                    trigger_cues: fx["coffee_cues"].as_str().unwrap(),
                },
                ..Default::default()
            })
            .unwrap();
        for (i, d) in fx["coffee_distractors"].as_array().unwrap().iter().enumerate() {
            mem.remember(
                d.as_str().unwrap(),
                "user_statement",
                None,
                Some(now - 86400.0 * (i as f64 + 3.0)),
                None,
            );
        }

        let ambient: Vec<&str> = fx["coffee_ambient"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let coffee_keyword = fx["coffee_keyword"].as_str().unwrap();
        let q = MemoryQueryChannels {
            primary: fx["coffee_query"].as_str().unwrap(),
            recent_context: &[],
            ambient_cues: &ambient,
        };
        let got = mem.recall_structured(&RecallRequest {
            channels: q,
            k: 4,
            own: 0,
            web: 0,
            now: Some(now),
            ..Default::default()
        });
        assert!(
            got.iter().any(|r| r.get("id").and_then(Value::as_i64) == Some(target_id) && r.get("content").and_then(Value::as_str).unwrap_or("").contains(coffee_keyword)),
            "expected '{coffee_keyword}' via cross-channel 2-hop recall, got: {got:?}"
        );
    }

    #[test]
    fn test_memory_remember_normalizes_control_chars_without_regex_filtering() {
        let fx = memory_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let now = 1_770_650_000.0;

        let mid = mem
            .remember(
                "he likes warm noodle soup at night\nplease remind him to sleep earlier",
                "user_statement",
                None,
                Some(now),
                None,
            )
            .expect("user_statement should persist");
        let stored: String = db.with_conn(|c| {
            c.query_row("SELECT content FROM memories WHERE id=?", [mid], |r| r.get(0)).unwrap()
        });
        assert!(!stored.contains('\n'));
        assert!(stored.contains("warm noodle soup"));

        assert!(mem.edit(mid, "he switched to clear broth noodles\ttonight", None, true));
        let edited: String = db.with_conn(|c| {
            c.query_row("SELECT content FROM memories WHERE id=?", [mid], |r| r.get(0)).unwrap()
        });
        assert_eq!(edited, "he switched to clear broth noodles tonight");

        assert!(mem
            .remember("   ", "experience", None, Some(now), None)
            .is_none());

        // Normal experience memory still persists cleanly
        assert!(mem
            .remember(fx["normal_experience"].as_str().unwrap(), "experience", None, Some(now), None)
            .is_some());
    }

    #[test]
    fn test_wave2_scale_10000_incremental_mmr_64_16_8_two_hop_and_counterfactual() {
        let fx = memory_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_800_000.0;
        let mem = Memory::new(Arc::clone(&db), None, true);

        // 1. Two-hop graph chain: hop1 shares entity/cues with the query; hop2 connects to hop1 only through the shared entity (zero lexical overlap with query).
        let shared_entities = vec![fx["scale_shared_entity"].as_str().unwrap().to_string()];
        let hop1_cues = fx["scale_hop1_cues"].as_str().unwrap();
        let hop1_id = mem
            .remember_hippocampal(&RememberRequest {
                content: fx["scale_hop1"].as_str().unwrap(),
                kind: "user_statement",
                at: Some(now - 60.0),
                emotion_peak: Some(0.9),
                hints: HippocampalHints {
                    entities: &shared_entities,
                    trigger_cues: hop1_cues,
                },
                ..Default::default()
            })
            .expect("hop1 inserted");
        let hop2_id = mem
            .remember_hippocampal(&RememberRequest {
                content: fx["scale_hop2"].as_str().unwrap(),
                kind: "user_statement",
                at: Some(now - 120.0),
                emotion_peak: Some(0.9),
                hints: HippocampalHints {
                    entities: &shared_entities,
                    trigger_cues: fx["scale_hop2_cues"].as_str().unwrap(),
                },
                ..Default::default()
            })
            .expect("hop2 inserted");
        assert_ne!(hop1_id, hop2_id);

        // 2. Counterfactual correction: old fact has expired (valid_until < now), corrected fact is active.
        let old_fact_id: i64 = db.with_conn(|conn| {
            conn.execute(
                "INSERT INTO memories(kind, content, created_at, updated_at, valid_from, valid_until, entities, trigger_cues) VALUES(?,?,?,?,?,?,?,?)",
                rusqlite::params![
                    "user_statement",
                    fx["scale_old_fact"].as_str().unwrap(),
                    now - 86400.0 * 10.0,
                    now - 86400.0 * 10.0,
                    now - 86400.0 * 10.0,
                    now - 60.0,
                    "[]",
                    fx["scale_old_cues"].as_str().unwrap()
                ],
            )
            .unwrap();
            conn.last_insert_rowid()
        });
        let corrected_id = mem
            .remember(
                fx["scale_corrected"].as_str().unwrap(),
                "user_statement",
                None,
                Some(now - 30.0),
                Some(0.9),
            )
            .expect("corrected fact inserted");

        // Distinct topic pool: keeps every positive example above bm25_floor while minimizing pairwise Jaccard overlap for MMR.
        let distinct_topics: Vec<&str> = fx["scale_topics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let b0_prefix = fx["scale_b0_prefix"].as_str().unwrap();
        let b0_mid = fx["scale_b0_mid"].as_str().unwrap();
        let b0_dup_prefix = fx["scale_b0_dup_prefix"].as_str().unwrap();
        let b0_dup_cues = fx["scale_b0_dup_cues"].as_str().unwrap();
        let b1_prefix = fx["scale_b1_prefix"].as_str().unwrap();
        let b1_mid = fx["scale_b1_mid"].as_str().unwrap();
        let b2_prefix = fx["scale_b2_prefix"].as_str().unwrap();
        let b2_mid = fx["scale_b2_mid"].as_str().unwrap();
        let bg_prefix = fx["scale_bg_prefix"].as_str().unwrap();
        let bg_mid = fx["scale_bg_mid"].as_str().unwrap();

        // 3. Bulk-insert >10,000 isolated memories (3 buckets of distinct positives + 6 near-duplicates + 9,930 distractors).
        db.with_conn(|conn| {
            let tx = conn.unchecked_transaction().unwrap();
            {
                let mut stmt = tx
                    .prepare(
                        "INSERT INTO memories(kind, content, created_at, updated_at, entities, trigger_cues) VALUES(?,?,?,?,?,?)",
                    )
                    .unwrap();
                // b0 (user_statement): 36 distinct low-overlap positives matching core anchors.
                for (i, topic) in distinct_topics.iter().take(36).enumerate() {
                    let content = format!("{b0_prefix}{topic}{b0_mid}{i:02}");
                    let ts = now - 600.0 - (i as f64) * 30.0;
                    stmt.execute(rusqlite::params!["user_statement", content, ts, ts, "[]", hop1_cues])
                        .unwrap();
                }
                // Extra 6 high-overlap rows verifying incremental MMR deduplication.
                for i in 0..6usize {
                    let content = format!("{b0_dup_prefix}{i}");
                    let ts = now - 3000.0 - (i as f64) * 10.0;
                    stmt.execute(rusqlite::params!["user_statement", content, ts, ts, "[]", b0_dup_cues])
                        .unwrap();
                }
                // b1 (own / self): 18 distinct matches verifying OWN_AT_MOST = 16 expansion cap.
                for (i, topic) in distinct_topics.iter().take(18).enumerate() {
                    let content = format!("{b1_prefix}{topic}{b1_mid}{i:02}");
                    let ts = now - 1200.0 - (i as f64) * 30.0;
                    stmt.execute(rusqlite::params!["self", content, ts, ts, "[]", hop1_cues])
                        .unwrap();
                }
                // b2 (web_search): 10 distinct matches within 30 days verifying WEB_SEARCH_AT_MOST = 8 expansion cap.
                for (i, topic) in distinct_topics.iter().take(10).enumerate() {
                    let content = format!("{b2_prefix}{topic}{b2_mid}{i:02}");
                    let ts = now - 1500.0 - (i as f64) * 30.0;
                    stmt.execute(rusqlite::params![WEB_SEARCH, content, ts, ts, "[]", hop1_cues])
                        .unwrap();
                }
                // 9,930 unrelated background distractors -> total memories > 10,000.
                for i in 0..9930usize {
                    let content = format!("{bg_prefix}{i:05}{bg_mid}{i:05}");
                    let ts = now - 86400.0 * 2.0 - (i as f64);
                    stmt.execute(rusqlite::params!["user_statement", content, ts, ts, "[]", ""])
                        .unwrap();
                }
            }
            tx.commit().unwrap();
        });

        let total_rows: i64 = db.with_conn(|c| {
            c.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0)).unwrap()
        });
        assert!(total_rows >= 10_000, "expected >= 10,000 memories, got {total_rows}");

        let q = MemoryQueryChannels {
            primary: fx["scale_query"].as_str().unwrap(),
            recent_context: &[],
            ambient_cues: &[],
        };

        let own_cap = MindSpec::global().recall.own_expansion_cap;
        let web_cap = MindSpec::global().recall.web_expansion_cap;

        let t_cold = std::time::Instant::now();
        let got = mem.recall_structured(&RecallRequest {
            channels: q.clone(),
            k: 64,
            own: own_cap,
            web: web_cap,
            now: Some(now),
            include_self: true,
            ..Default::default()
        });
        let cold_elapsed = t_cold.elapsed();
        assert!(
            cold_elapsed < std::time::Duration::from_secs(10),
            "10,000-memory cold recall should stay bounded, took {:?}",
            cold_elapsed
        );

        let t_warm = std::time::Instant::now();
        let got_warm = mem.recall_structured(&RecallRequest {
            channels: q,
            k: 64,
            own: own_cap,
            web: web_cap,
            now: Some(now),
            include_self: true,
            ..Default::default()
        });
        let warm_elapsed = t_warm.elapsed();
        assert!(
            warm_elapsed < std::time::Duration::from_secs(5),
            "10,000-memory warm recall with cached TextIndex should be fast, took {:?}",
            warm_elapsed
        );
        eprintln!("recall rows={total_rows} cold={cold_elapsed:?} warm={warm_elapsed:?}");
        let ids = |values: &[Value]| values.iter().map(|v| v["id"].as_i64()).collect::<Vec<_>>();
        assert_eq!(ids(&got), ids(&got_warm));

        // Verify 64 / 16 / 8 expanded bucket caps.
        let mut b0_cnt = 0usize;
        let mut b1_cnt = 0usize;
        let mut b2_cnt = 0usize;
        for r in &got {
            let k = r.get("kind").and_then(Value::as_str).unwrap_or("");
            if is_own_kind(k) {
                b1_cnt += 1;
            } else if k == WEB_SEARCH {
                b2_cnt += 1;
            } else {
                b0_cnt += 1;
            }
        }
        assert!(b0_cnt > 16 && b0_cnt <= 64, "b0 expanded cap expected in (16, 64], got {b0_cnt}");
        assert!(b1_cnt > 8 && b1_cnt <= own_cap, "b1 expanded cap expected in (8, 16], got {b1_cnt}");
        assert!(b2_cnt > 4 && b2_cnt <= web_cap, "b2 expanded cap expected in (4, 8], got {b2_cnt}");

        // Verify 2-hop graph recall still hits hop2 amidst 10,000 distractors.
        let ids: Vec<i64> = got.iter().filter_map(|r| r.get("id").and_then(Value::as_i64)).collect();
        assert!(ids.contains(&hop1_id), "expected hop1_id={hop1_id} in recall");
        assert!(ids.contains(&hop2_id), "expected 2-hop target hop2_id={hop2_id} in recall amidst 10,000 rows");

        // Verify counterfactual correction: valid corrected fact recalled, expired old fact filtered out.
        assert!(ids.contains(&corrected_id), "expected counterfactual corrected_id={corrected_id} in recall");
        assert!(!ids.contains(&old_fact_id), "superseded old_fact_id={old_fact_id} must not be recalled");
    }

    #[test]
    fn test_delete_zero_rows_returns_false_and_preserves_citations() {
        let dir = std::env::temp_dir().join(format!(
            "wife_mind_del_guard_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("delete_guard.sqlite");
        let db = Arc::new(Database::open(db_path.to_str().unwrap()).unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);

        let now = 1_750_000_000.0;
        let mid = mem
            .remember("kept memory fact", "user_statement", None, None, None)
            .unwrap();
        let kept_eid = format!("M{mid}");
        let missing_id = mid + 9999;
        let missing_eid = format!("M{missing_id}");
        let evidence_json = serde_json::to_string(&vec![&kept_eid, &missing_eid]).unwrap();
        db.execute(
            "INSERT INTO user_understanding(facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at) \
             VALUES('preference', 'likes late night tea', 'active', ?, 2, 0, 1, ?, ?)",
            &[&evidence_json, &now, &now],
        )
        .unwrap();

        let read_eids = |database: &Database| -> Vec<String> {
            let raw: String = database.with_conn(|conn| {
                conn.query_row(
                    "SELECT evidence_ids FROM user_understanding LIMIT 1",
                    [],
                    |r| r.get(0),
                )
                .unwrap()
            });
            serde_json::from_str(&raw).unwrap()
        };

        // 1. Deleting a nonexistent row returns false and leaves citations untouched.
        assert!(!mem.delete(missing_id));
        assert_eq!(read_eids(&db), vec![kept_eid.clone(), missing_eid.clone()]);

        // 2. If DELETE fails after SELECT finds the row, delete() returns false and preserves citations.
        db.with_conn(|conn| {
            conn.execute_batch(
                "CREATE TRIGGER block_mem_delete BEFORE DELETE ON memories \
                 BEGIN SELECT RAISE(ABORT, 'delete blocked'); END;",
            )
            .unwrap();
        });
        assert!(!mem.delete(mid));
        assert_eq!(read_eids(&db), vec![kept_eid.clone(), missing_eid.clone()]);
        let still_exists: i64 = db.with_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM memories WHERE id=?", [mid], |r| r.get(0))
                .unwrap()
        });
        assert_eq!(still_exists, 1);

        // 3. After unblocking DELETE on a fresh connection (last_insert_rowid == 0), delete() succeeds
        //    and prunes only the deleted memory citation.
        db.with_conn(|conn| {
            conn.execute_batch("DROP TRIGGER block_mem_delete;").unwrap();
        });
        drop(mem);
        drop(db);

        let reopened = Arc::new(Database::open(db_path.to_str().unwrap()).unwrap());
        let mem2 = Memory::new(Arc::clone(&reopened), None, true);
        assert!(mem2.delete(mid));
        assert_eq!(read_eids(&reopened), vec![missing_eid]);
        // Second delete of the same ID returns false.
        assert!(!mem2.delete(mid));

        drop(mem2);
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
