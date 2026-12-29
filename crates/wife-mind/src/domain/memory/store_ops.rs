use std::path::PathBuf;
use std::time::UNIX_EPOCH;

use anyhow::{bail, Result};
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};

use crate::core_types::clock::now_secs;
use crate::core_types::emotion_constants::canonical_emotion_name;
use crate::core_types::sanitize::{clean_model_text, sanitize_untrusted_external_text};
use crate::core_types::spec::MindSpec;
use crate::domain::lived_attitudes::{
    normalize_scope_key, update_surprise_momentum, SurpriseObservation, SurpriseUpdate,
};
use crate::storage::db::MemoryLinkWrite;

use super::types::{
    blob_to_f32, dominant_emotion, dot_f32, f32_to_blob, feeling_excerpt, format_emotion_label,
    media_unit, merge_entities_and_cues, merge_event_ids, normalize_unit_vec, parse_entities_json,
    parse_event_ids_json, HippocampalHints, MemoryExtra, RememberMediaInput, RememberRequest,
    SupersedeRequest, SurpriseEncodingAction, SurpriseRememberOutcome, FELT, MAX_AUDIO_BYTES,
    MAX_AUDIO_SECONDS, MAX_IMAGE_BYTES, REFLECTED, VALID_AT,
};
use super::Memory;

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

impl Memory {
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

    fn document_embedding(&self, content: &str, scene: &str) -> Option<Vec<u8>> {
        let input = if scene.is_empty() { content.to_owned() } else { format!("{content} {scene}") };
        self.embedder.as_ref()?.embed(&[input], false).ok()?.first().map(|v| f32_to_blob(v))
    }

    /// Edits an existing memory body, recomputes its embedding (clearing to NULL when no embedder is available), refreshes hints, and updates graph edges.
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
}
