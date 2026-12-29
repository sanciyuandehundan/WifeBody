//! Incremental streaming clause splitter, TTS text sanitization, kana guards, and beat text helpers.

use super::duplex::{VoiceDuplexSpec, FIRST_STRONG_MIN_CHARS};
use crate::engines::tts_zonos::{
    split_tts_text_with_limits, tts_segment_limits, TtsOptions, TtsSegmentLimits,
};
use serde_json::{json, Value};

#[inline]
pub(super) fn is_pua_breath_marker(c: char) -> bool {
    matches!(c as u32, 0xE000..=0xE002)
}

fn first_clause_unpunct_cut(chars: &[char], min_chars: usize, max_chars: usize) -> usize {
    let hi = max_chars.min(chars.len());
    let lo = min_chars.min(hi);
    // Prefer whitespace/breath boundary inside [min_chars, max_chars] when available.
    for end in (lo..=hi).rev() {
        let prev = chars[end - 1];
        if prev.is_whitespace() || is_pua_breath_marker(prev) {
            return end;
        }
    }
    // Otherwise cut cleanly at max_chars while avoiding closing/chained punctuation or joiners.
    let mut end = hi;
    while end > lo {
        let next = chars.get(end).copied();
        if next.is_some_and(|c| {
            wife_core::text::is_closing_punct(c)
                || wife_core::text::is_chainable_punct(c)
                || c == wife_core::text::JOINER
        }) {
            end -= 1;
            continue;
        }
        break;
    }
    end
}

fn split_first_clause_on_boundary(
    text: &str,
    min_chars: usize,
    max_chars: usize,
) -> Option<(String, String)> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return None;
    }
    let search_hi = max_chars.min(chars.len());
    let mut i = 0usize;
    while i < search_hi {
        let c = chars[i];
        let is_boundary = wife_core::text::is_hard_sentence_end(c)
            || wife_core::text::is_clause_punct(c)
            || is_pua_breath_marker(c);
        if !is_boundary {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < chars.len() && wife_core::text::is_splitter_punct(chars[end]) {
            end += 1;
        }
        if end > max_chars + 2 || end >= chars.len() {
            i = end;
            continue;
        }
        let head: String = chars[..end].iter().collect();
        let tail: String = chars[end..].iter().collect();
        if meaningful_spoken_chars(&head) >= min_chars
            && meaningful_spoken_chars(&tail) >= FIRST_STRONG_MIN_CHARS
            && !has_unclosed_quote(&chars[..end])
        {
            return Some((head.trim().to_string(), tail.trim().to_string()));
        }
        i = end;
    }
    None
}

#[inline]
pub(super) fn is_splitter_punct(c: char) -> bool {
    wife_core::text::is_splitter_punct(c)
}

pub(super) fn is_meaningful_char(c: char) -> bool {
    !c.is_whitespace() && !is_splitter_punct(c) && !wife_core::text::is_opening_punct(c)
}

fn has_unclosed_quote(chars: &[char]) -> bool {
    let (mut dq, mut cj, mut pa, mut bk) = (0isize, 0isize, 0isize, 0isize);
    for &c in chars {
        match c as u32 {
            0x201C => dq += 1,
            0x201D => dq = (dq - 1).max(0),
            0x300C => cj += 1,
            0x300D => cj = (cj - 1).max(0),
            0xFF08 => pa += 1,
            0xFF09 => pa = (pa - 1).max(0),
            0x300A => bk += 1,
            0x300B => bk = (bk - 1).max(0),
            _ => {}
        }
    }
    dq > 0 || cj > 0 || pa > 0 || bk > 0
}

fn trailing_repeat_is_odd(chars: &[char], ch: char) -> bool {
    chars.iter().rev().take_while(|&&c| c == ch).count() % 2 == 1
}

fn meaningful_spoken_chars(text: &str) -> usize {
    clean_tts_text(text)
        .chars()
        .filter(|&c| is_meaningful_char(c))
        .count()
}

fn ends_with_ellipsis_only(chars: &[char]) -> bool {
    chars
        .iter()
        .rev()
        .find(|&&c| !c.is_whitespace() && !wife_core::text::is_closing_punct(c))
        .copied()
        == Some(wife_core::text::ELLIPSIS)
}

/// Separate actually played sentences from the held-back remainder of an interrupted reply.
pub fn split_spoken_unspoken(full_text: &str, heard: &[String]) -> (String, String) {
    let full = full_text.trim();
    let pieces: Vec<&str> = heard
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if pieces.is_empty() {
        return (String::new(), full.to_string());
    }
    let spoken_joined: String = pieces.concat();
    if full.is_empty() {
        return (spoken_joined, String::new());
    }
    let mut idx = 0usize;
    for piece in &pieces {
        while idx < full.len() {
            let Some(ch) = full[idx..].chars().next() else {
                break;
            };
            if ch.is_whitespace() {
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        let Some(rel) = full[idx..].find(piece) else {
            return (spoken_joined, String::new());
        };
        idx += rel + piece.len();
    }
    (full[..idx].trim().to_string(), full[idx..].trim().to_string())
}

/// Incremental streaming splitter: flushes the first short clause quickly for low TTFA
/// (>=2 meaningful chars on strong end or >=4 on soft pause), then batches subsequent
/// segments (>=28 chars on strong end, >=42 on soft pause, max `limits.max` unpunctuated) while
/// never splitting inside repeated ellipsis/dash or paired marks or before closing quotes/brackets.
#[derive(Default)]
pub struct StreamingSplitter {
    buf: String,
    first_flushed: bool,
    limits: TtsSegmentLimits,
}

impl StreamingSplitter {
    pub fn for_lang(lang: &str) -> Self {
        Self {
            buf: String::new(),
            first_flushed: false,
            limits: tts_segment_limits(lang),
        }
    }

    pub fn feed(&mut self, piece: &str) -> Vec<String> {
        let spec = VoiceDuplexSpec::global();
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            let chars: Vec<char> = self.buf.chars().collect();
            let mut cut: Option<usize> = None;
            let mut i = 0usize;
            while i < chars.len() {
                let c = chars[i];
                let mut is_strong = wife_core::text::is_hard_sentence_end(c);
                let is_soft = wife_core::text::is_clause_punct(c) || is_pua_breath_marker(c);
                if !is_strong && !is_soft {
                    i += 1;
                    continue;
                }
                let mut end = i + 1;
                while end < chars.len() && wife_core::text::is_splitter_punct(chars[end]) {
                    if wife_core::text::is_hard_sentence_end(chars[end]) {
                        is_strong = true;
                    }
                    end += 1;
                }
                // Hold at buffer end only when a paired/chained mark may still be arriving:
                // - odd ellipsis/dash or unclosed quote/bracket waiting for closing mark
                // - in subsequent clauses, `?`/`!` waiting 1 token for chained mark (zero TTFA cost)
                if end == chars.len()
                    && (trailing_repeat_is_odd(&chars[..end], wife_core::text::ELLIPSIS)
                        || trailing_repeat_is_odd(&chars[..end], wife_core::text::EM_DASH)
                        || has_unclosed_quote(&chars[..end])
                        || (self.first_flushed && wife_core::text::is_excl_or_question(chars[end - 1])))
                {
                    break;
                }
                let ok = if !self.first_flushed {
                    let preview: String = chars[..end].iter().collect();
                    let meaningful = meaningful_spoken_chars(&preview);
                    let ellipsis_end = ends_with_ellipsis_only(&chars[..end]);
                    if is_strong && !ellipsis_end {
                        meaningful >= spec.first_clause_strong_min_chars
                    } else if is_pua_breath_marker(c) {
                        meaningful >= spec.first_clause_window_min_chars
                    } else {
                        meaningful >= spec.first_clause_soft_min_chars
                    }
                } else {
                    let seg_len = chars[..end]
                        .iter()
                        .skip_while(|c| c.is_whitespace())
                        .count();
                    if is_strong {
                        seg_len >= spec.follow_clause_strong_min_chars
                    } else {
                        seg_len >= spec.follow_clause_soft_min_chars && !has_unclosed_quote(&chars[..end])
                    }
                };
                if ok {
                    cut = Some(end);
                    break;
                }
                i = end;
            }
            if let Some(end_char) = cut {
                let seg: String = chars[..end_char].iter().collect();
                let rest: String = chars[end_char..].iter().collect();
                self.buf = rest;
                let trimmed = seg.trim();
                if !trimmed.is_empty() {
                    self.first_flushed = true;
                    out.push(trimmed.to_string());
                }
                continue;
            }
            // Tight first-packet startup window (10-16 chars): if the opening clause stays
            // unpunctuated past `first_clause_unpunct_flush_chars`, emit a crisp 10-16 char
            // startup window immediately rather than waiting for `limits.max` (72 chars).
            if !self.first_flushed
                && chars.len() >= spec.first_clause_unpunct_flush_chars
                && !has_unclosed_quote(&chars[..spec.first_clause_window_max_chars.min(chars.len())])
            {
                let end_char = first_clause_unpunct_cut(
                    &chars,
                    spec.first_clause_window_min_chars,
                    spec.first_clause_window_max_chars,
                );
                if end_char > 0 && end_char < chars.len() {
                    let seg: String = chars[..end_char].iter().collect();
                    let rest: String = chars[end_char..].iter().collect();
                    self.buf = rest;
                    let trimmed = seg.trim();
                    if !trimmed.is_empty() {
                        self.first_flushed = true;
                        out.push(trimmed.to_string());
                        continue;
                    }
                }
            }
            if chars.len() > self.limits.max {
                let mut segs = split_tts_text_with_limits(&self.buf, self.limits);
                if segs.len() >= 2 {
                    self.buf = segs.pop().unwrap_or_default();
                    for seg in segs {
                        let trimmed = seg.trim();
                        if !trimmed.is_empty() {
                            self.first_flushed = true;
                            out.push(trimmed.to_string());
                        }
                    }
                }
            }
            break;
        }
        out
    }

    pub fn flush(&mut self) -> Vec<String> {
        let spec = VoiceDuplexSpec::global();
        let was_first_flushed = self.first_flushed;
        let rest = std::mem::take(&mut self.buf);
        self.first_flushed = true;
        let raw = if !was_first_flushed {
            if let Some((head, tail)) = split_first_clause_on_boundary(
                &rest,
                spec.first_clause_window_min_chars,
                spec.first_clause_window_max_chars,
            ) {
                let mut segs = vec![head];
                segs.extend(split_tts_text_with_limits(&tail, self.limits));
                segs
            } else {
                split_tts_text_with_limits(&rest, self.limits)
            }
        } else {
            split_tts_text_with_limits(&rest, self.limits)
        };
        let mut merged: Vec<String> = Vec::new();
        let mut carry = String::new();
        for seg in raw {
            let cand = if carry.is_empty() {
                seg
            } else {
                format!("{carry}{seg}")
            };
            carry.clear();
            if meaningful_spoken_chars(&cand) < spec.first_clause_strong_min_chars {
                if let Some(prev) = merged.last_mut() {
                    prev.push_str(&cand);
                } else {
                    carry = cand;
                }
            } else {
                merged.push(cand);
            }
        }
        if !carry.is_empty() {
            if let Some(prev) = merged.last_mut() {
                prev.push_str(&carry);
            } else {
                merged.push(carry);
            }
        }
        merged
    }
}

pub(super) fn join_beats(first: &str, second: &str) -> String {
    match (first.trim(), second.trim()) {
        ("", text) | (text, "") => text.to_owned(),
        (a, b) => format!("{a}\n{b}"),
    }
}

fn is_emoji_char(c: char) -> bool {
    let cp = c as u32;
    (0x1F000..=0x1FAFF).contains(&cp)
        || (0x1F1E6..=0x1F1FF).contains(&cp)
        || (0x2600..=0x27BF).contains(&cp)
        || (0x2300..=0x23FF).contains(&cp)
        || (0x2B00..=0x2BFF).contains(&cp)
        || (0xFE00..=0xFE0F).contains(&cp)
        || cp == 0x200D
        || cp == 0x20E3
        || matches!(cp, 0x203C | 0x2049 | 0x2139 | 0x2194..=0x21AA | 0x3030 | 0x303D | 0x3297 | 0x3299)
}

/// Optional external Japanese TTS pronunciation dictionary (loaded from `<AppHome>/data/tts_user_dict.json` when present).
pub fn apply_ja_tts_pronunciation_from_root(
    text: &str,
    language: &str,
    project_root: Option<&std::path::Path>,
) -> String {
    if wife_i18n::Lang::from_alias(language) != wife_i18n::Lang::Ja {
        return text.to_string();
    }
    let Some(root) = project_root else {
        return text.to_string();
    };
    let path = wife_core::home::AppHome::from_root(root)
        .data_dir()
        .join("tts_user_dict.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return text.to_string();
    };
    let Ok(pairs) = serde_json::from_str::<Vec<(String, String)>>(&raw) else {
        return text.to_string();
    };
    let mut out = text.to_string();
    for (src, kana) in pairs {
        if out.contains(src.as_str()) {
            out = out.replace(src.as_str(), kana.as_str());
        }
    }
    out
}

pub fn apply_ja_tts_pronunciation(text: &str, language: &str) -> String {
    apply_ja_tts_pronunciation_from_root(text, language, None)
}

/// Pre-TTS passthrough sanitizer: strips Markdown emphasis and emoji, trims trailing protocol noise once (e.g. `} {`),
/// without regex rewriting or indiscriminately deleting parenthetical content.
pub fn clean_tts_text(text: &str) -> String {
    let no_emoji: String = text
        .replace("**", "")
        .replace("__", "")
        .replace('*', "")
        .replace('`', "")
        .chars()
        .filter(|&c| !is_emoji_char(c))
        .collect();
    wife_mind::saying::clean_model_text(&no_emoji).to_string()
}

/// Companion TTS language is pinned strictly to Japanese (`"ja"`).
pub fn normalize_tts_lang(_raw: &str) -> &'static str {
    "ja"
}

pub(super) fn apply_per_clause_text_normalization(opts: &mut TtsOptions, enabled: bool) {
    if !enabled {
        match opts.motion {
            Some(Value::Object(ref mut map)) => {
                map.insert("text_normalization".into(), json!(false));
            }
            _ => {
                opts.motion = Some(json!({ "text_normalization": false }));
            }
        }
    } else if let Some(Value::Object(ref mut map)) = opts.motion {
        if map.contains_key("text_normalization") {
            map.insert("text_normalization".into(), json!(true));
        }
    }
}

/// True when `c` may require an explicit `voice_kana` reading override in Japanese
/// (kanji ideographs or ASCII / fullwidth alphanumerics). Pure kana and punctuation return `false`.
pub(super) fn char_needs_kana_guard(c: char) -> bool {
    let cp = c as u32;
    c.is_ascii_alphanumeric()
        || matches!(
            cp,
            0x3400..=0x4DBF
                | 0x4E00..=0x9FFF
                | 0xF900..=0xFAFF
                | 0x20000..=0x2FA1F
                | 0xFF10..=0xFF19
                | 0xFF21..=0xFF3A
                | 0xFF41..=0xFF5A
        )
}

/// Strips the already-streamed pure-kana prefix from `voice_kana` so previously dispatched clauses
/// are never spoken twice when a later clause triggers `voice_kana`.
pub(super) fn strip_streamed_prefix_from_kana<'a>(
    kana: &'a str,
    streamed_prefix: &str,
    streamed_clauses: usize,
) -> &'a str {
    if streamed_prefix.is_empty() {
        return kana;
    }
    if let Some(rest) = kana.strip_prefix(streamed_prefix) {
        return rest;
    }
    let trimmed_prefix = streamed_prefix.trim();
    if !trimmed_prefix.is_empty() {
        if let Some(rest) = kana.trim_start().strip_prefix(trimmed_prefix) {
            return rest;
        }
    }
    // Fallback if kana normalized punctuation slightly: skip `streamed_clauses` sentence ends.
    if streamed_clauses > 0 {
        let mut seen = 0usize;
        for (idx, c) in kana.char_indices() {
            if wife_core::text::is_hard_sentence_end(c) {
                seen += 1;
                if seen == streamed_clauses {
                    return &kana[idx + c.len_utf8()..];
                }
            }
        }
    }
    let skip_chars = streamed_prefix.chars().count();
    match kana.char_indices().nth(skip_chars) {
        Some((byte_idx, _)) => &kana[byte_idx..],
        None => "",
    }
}

/// Monotonically partitions `orig` across `synth_clauses` proportionally by cumulative char count
/// on valid UTF-8 char boundaries. Guarantees `out.concat() == orig` verbatim and every slice is
/// non-empty whenever `orig.chars().count() >= synth_clauses.len()`.
pub(super) fn partition_heard_labels(orig: &str, synth_clauses: &[String]) -> Vec<String> {
    let m = synth_clauses.len();
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![orig.to_string()];
    }
    let orig_chars: Vec<char> = orig.chars().collect();
    let total_orig = orig_chars.len();
    if total_orig == 0 {
        return vec![String::new(); m];
    }
    let weights: Vec<usize> = synth_clauses
        .iter()
        .map(|c| c.chars().count().max(1))
        .collect();
    let total_w: usize = weights.iter().sum();
    let mut out = Vec::with_capacity(m);
    let mut prev = 0usize;
    let mut cum_w = 0usize;
    for (i, &w) in weights.iter().enumerate() {
        cum_w += w;
        let next = if i + 1 == m {
            total_orig
        } else {
            let target = (total_orig * cum_w + total_w / 2) / total_w;
            if total_orig >= m {
                let min_next = prev + 1;
                let max_next = total_orig - (m - 1 - i);
                target.clamp(min_next, max_next)
            } else {
                target.clamp(prev, total_orig)
            }
        };
        out.push(orig_chars[prev..next].iter().collect());
        prev = next;
    }
    out
}
