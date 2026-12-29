use crate::drivers::wasapi_endpoint::classify_audio_error;
use crate::drivers::wasapi_in::{
    aec_monotonic_us, global_aec_reference_ring, AecRefSource, AecReferenceRing,
};
use crate::drivers::waveout_sink::{AudioSink, Delivery};
use crate::outputs::voice::cue_manifest::CueAudioCache;
use crate::outputs::voice::binaural_physics::{
    stereo_f32_to_pcm16, write_stereo_pcm16, ContinuousStreamStitcher, HeadsetSplLock,
    VoiceSidechainBus,
};
use crate::outputs::voice::sleep_ambience_dsp::SleepAmbience;
use crate::engines::tts_zonos::{
    split_tts_text_with_limits, tts_segment_limits, AudioChunk, TTSClient, TtsOptions,
    TtsSegmentLimits,
};
use parking_lot::{Condvar, Mutex};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use wife_core::bus::{Bus, Topic};
use wife_mind::brain::{ReplySink, Turn};
use wife_mind::db::Database;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::protocol::{is_valid_voice_for_language, Control};

const FIRST_SOFT_MIN_CHARS: usize = 8;
const FIRST_STRONG_MIN_CHARS: usize = 3;
const FOLLOW_STRONG_MIN_CHARS: usize = 28;
const FOLLOW_SOFT_MIN_CHARS: usize = 42;

/// Declarative duplex voice & short-first-packet TTS parameters loaded from
/// `resources/runtime_spec.toml` `[duplex_voice]`.
#[derive(Debug, Clone, Copy)]
pub struct VoiceDuplexSpec {
    pub backchannel_duck_db: f32,
    pub backchannel_duck_attack_ms: f32,
    pub backchannel_duck_release_ms: f32,
    pub first_clause_strong_min_chars: usize,
    pub first_clause_soft_min_chars: usize,
    pub first_clause_window_min_chars: usize,
    pub first_clause_window_max_chars: usize,
    pub first_clause_unpunct_flush_chars: usize,
    pub follow_clause_strong_min_chars: usize,
    pub follow_clause_soft_min_chars: usize,
    pub cross_clause_crossfade_ms: f64,
}

impl Default for VoiceDuplexSpec {
    fn default() -> Self {
        Self {
            backchannel_duck_db: -10.0,
            backchannel_duck_attack_ms: 12.0,
            backchannel_duck_release_ms: 180.0,
            first_clause_strong_min_chars: FIRST_STRONG_MIN_CHARS,
            first_clause_soft_min_chars: FIRST_SOFT_MIN_CHARS,
            first_clause_window_min_chars: 10,
            first_clause_window_max_chars: 16,
            first_clause_unpunct_flush_chars: 24,
            follow_clause_strong_min_chars: FOLLOW_STRONG_MIN_CHARS,
            follow_clause_soft_min_chars: FOLLOW_SOFT_MIN_CHARS,
            cross_clause_crossfade_ms: 14.0,
        }
    }
}

impl VoiceDuplexSpec {
    pub fn global() -> &'static Self {
        static SPEC: std::sync::OnceLock<VoiceDuplexSpec> = std::sync::OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(crate::engines::traits::SERVICES_SPEC_TOML))
    }

    pub fn parse_toml(raw: &str) -> Self {
        let mut out = Self::default();
        let mut in_section = false;
        for line in raw.lines() {
            let clean = line.split('#').next().unwrap_or("").trim();
            if clean.is_empty() {
                continue;
            }
            if clean.starts_with('[') && clean.ends_with(']') {
                in_section = clean[1..clean.len() - 1].trim() == "duplex_voice";
                continue;
            }
            if !in_section {
                continue;
            }
            let Some((k, v)) = clean.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "backchannel_duck_db" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_duck_db = x.clamp(-24.0, -1.0);
                    }
                }
                "backchannel_duck_attack_ms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_duck_attack_ms = x.clamp(2.0, 200.0);
                    }
                }
                "backchannel_duck_release_ms" => {
                    if let Ok(x) = val.parse::<f32>() {
                        out.backchannel_duck_release_ms = x.clamp(20.0, 1500.0);
                    }
                }
                "first_clause_strong_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_strong_min_chars = x.max(1);
                    }
                }
                "first_clause_soft_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_soft_min_chars = x.max(2);
                    }
                }
                "first_clause_window_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_window_min_chars = x.clamp(6, 20);
                    }
                }
                "first_clause_window_max_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_window_max_chars = x.clamp(10, 24);
                    }
                }
                "first_clause_unpunct_flush_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.first_clause_unpunct_flush_chars = x.clamp(16, 48);
                    }
                }
                "follow_clause_strong_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.follow_clause_strong_min_chars = x.max(8);
                    }
                }
                "follow_clause_soft_min_chars" => {
                    if let Ok(x) = val.parse::<usize>() {
                        out.follow_clause_soft_min_chars = x.max(12);
                    }
                }
                "cross_clause_crossfade_ms" => {
                    if let Ok(x) = val.parse::<f64>() {
                        out.cross_clause_crossfade_ms = x.clamp(4.0, 40.0);
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// Sample-accurate smooth -10 dB soft-ducking gain envelope applied during user backchannels
/// ("mm/uh-huh") and smoothly released back to 0 dB without cutting off ongoing TTS playback.
#[derive(Debug, Clone)]
pub struct BackchannelDuckEnvelope {
    gain: f32,
    duck_gain: f32,
    attack_alpha: f32,
    release_alpha: f32,
}

impl BackchannelDuckEnvelope {
    pub fn new(sample_rate: u32, spec: &VoiceDuplexSpec) -> Self {
        let sr = sample_rate.max(8_000) as f32;
        let duck_gain = 10.0_f32.powf(spec.backchannel_duck_db / 20.0).clamp(0.05, 0.95);
        let attack_samples = (sr * spec.backchannel_duck_attack_ms * 0.001).max(1.0);
        let release_samples = (sr * spec.backchannel_duck_release_ms * 0.001).max(1.0);
        Self {
            gain: 1.0,
            duck_gain,
            attack_alpha: 1.0 - (-1.0 / attack_samples).exp(),
            release_alpha: 1.0 - (-1.0 / release_samples).exp(),
        }
    }

    pub fn current_gain(&self) -> f32 {
        self.gain
    }

    pub fn target_duck_gain(&self) -> f32 {
        self.duck_gain
    }

    #[inline]
    fn step(&mut self, duck_active: bool) -> f32 {
        let target = if duck_active { self.duck_gain } else { 1.0 };
        let alpha = if target < self.gain {
            self.attack_alpha
        } else {
            self.release_alpha
        };
        self.gain += (target - self.gain) * alpha;
        self.gain
    }

    pub fn apply_stereo(&mut self, frames: &mut [[f32; 2]], duck_active: bool) {
        if !duck_active && (1.0 - self.gain).abs() < 1e-5 {
            self.gain = 1.0;
            return;
        }
        for f in frames {
            let g = self.step(duck_active);
            f[0] *= g;
            f[1] *= g;
        }
    }

    pub fn apply_mono(&mut self, samples: &mut [f64], duck_active: bool) {
        if !duck_active && (1.0 - self.gain).abs() < 1e-5 {
            self.gain = 1.0;
            return;
        }
        for s in samples {
            let g = self.step(duck_active) as f64;
            *s *= g;
        }
    }
}

#[inline]
fn is_pua_breath_marker(c: char) -> bool {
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

static ONESHOT_UTTERANCE: AtomicI64 = AtomicI64::new(900_000);

#[inline]
fn is_splitter_punct(c: char) -> bool {
    wife_core::text::is_splitter_punct(c)
}

fn is_meaningful_char(c: char) -> bool {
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

/// Summary of an interrupted utterance for recording held-back lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterruptedUtterance {
    pub turn_id: i64,
    pub spoken: String,
    pub unspoken: String,
    pub channel: String,
    pub session: String,
    pub follow_beat: bool,
}

pub type HeldBackCallback = Arc<dyn Fn(&InterruptedUtterance) + Send + Sync>;
pub type UtteranceDoneCallback = Arc<dyn Fn(i64, &str, &str) + Send + Sync>;

enum SynthClause {
    Raw {
        display: String,
        cleaned: String,
    },
    Direct {
        display: String,
        tts_text: String,
        heard_label: String,
        bilingual_clause_idx: Option<usize>,
        text_normalization: bool,
    },
    PreSynthedFollowBeat(FollowBeatPreSynth),
    BeatBarrier(Sender<bool>),
    BeginFollowBeat {
        pause_ms: u64,
    },
    TurnEnd,
}

enum PlayItem {
    PreSpeechMask(AudioChunk),
    Chunk {
        is_new_clause: bool,
        display_clause: Option<String>,
        bilingual_clause_idx: Option<usize>,
        chunk: AudioChunk,
    },
    SilentTextClause {
        text: String,
        bilingual_clause_idx: Option<usize>,
    },
    ClauseEnd {
        heard_label: String,
        bilingual_clause_idx: Option<usize>,
    },
    TurnEnd,
    BeatBarrier(Sender<bool>),
    BeginFollowBeat {
        pause_ms: u64,
    },
}

#[derive(Clone)]
struct ReplySyncMeta {
    share_url: Option<String>,
    turn_id: i64,
    character: String,
    proactive: bool,
    voiced: bool,
    show_subtitle: Arc<AtomicBool>,
    emotion: String,
    channel: String,
    session: String,
}

#[derive(Debug, Clone, Copy)]
struct ReplyPayloadFlags<'a> {
    text: &'a str,
    delta: Option<&'a str>,
    is_final: bool,
    follow_beat_active: bool,
    follow_beat_pause_ms: u64,
}

fn build_reply_payload(meta: &ReplySyncMeta, flags: ReplyPayloadFlags<'_>) -> Value {
    let ReplyPayloadFlags {
        text,
        delta,
        is_final,
        follow_beat_active,
        follow_beat_pause_ms,
    } = flags;
    let mut payload = json!({
        "turn_id": meta.turn_id,
        "character": meta.character,
        "text": text,
        "final": is_final,
        "proactive": meta.proactive,
        "voiced": meta.voiced,
        "show_subtitle": meta.show_subtitle.load(Ordering::Relaxed),
        "emotion": meta.emotion,
        "source": meta.channel,
        "session": meta.session,
    });
    if is_final {
        if let Some(url) = &meta.share_url {
            payload["url"] = json!(url);
        }
    }
    if let Some(d) = delta {
        payload["delta"] = json!(d);
    }
    if follow_beat_active {
        payload["follow_beat"] = json!(true);
        payload["pause_ms"] = json!(follow_beat_pause_ms);
    }
    payload
}

struct AudioDoneGuard(Arc<AtomicBool>);

impl Drop for AudioDoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn join_beats(first: &str, second: &str) -> String {
    match (first.trim(), second.trim()) {
        ("", text) | (text, "") => text.to_owned(),
        (a, b) => format!("{a}\n{b}"),
    }
}

struct DisplayedReply {
    text: String,
    voice: String,
    subtitle_unavailable: bool,
}

type SendFinal = Box<dyn FnOnce(DisplayedReply) + Send>;

#[derive(Default)]
struct BilingualDisplayState {
    reply_text: String,
    follow_text: String,
    originals: [String; 2],
    subtitle_unavailable: bool,
    // If playback finishes first, the last beat translation publishes the final reply; audio never blocks on translation.
    pending_final: Option<SendFinal>,
    splitter: StreamingSplitter,
    consumed_bytes: usize,
    clauses: Vec<usize>,
    reply_closed: bool,
    voice_closed: bool,
    voice_clause_count: usize,
    main_started: bool,
    main_published: bool,
    aborted: bool,
}

impl BilingualDisplayState {
    fn complete(&self) -> Option<DisplayedReply> {
        if self.aborted
            || (!self.originals[0].is_empty() && self.reply_text.is_empty())
            || (!self.originals[1].is_empty() && self.follow_text.is_empty())
        {
            return None;
        }
        Some(DisplayedReply {
            text: join_beats(&self.reply_text, &self.follow_text),
            voice: join_beats(&self.originals[0], &self.originals[1]),
            subtitle_unavailable: self.subtitle_unavailable,
        })
    }

    fn ready_final(&mut self) -> Option<(SendFinal, DisplayedReply)> {
        self.pending_final.as_ref()?;
        let text = self.complete()?;
        self.pending_final.take().map(|send| (send, text))
    }

    fn fallback_missing(&mut self) {
        for (voice, text) in self.originals.iter().zip([&mut self.reply_text, &mut self.follow_text]) {
            if !voice.is_empty() && text.is_empty() {
                *text = wife_i18n::global().her().fmt_voice_tag_orig(&voice).into_string();
                self.subtitle_unavailable = true;
            }
        }
    }

    fn push_piece(&mut self, piece: &str) {
        if piece.is_empty() || self.reply_closed {
            return;
        }
        self.reply_text.push_str(piece);
        for seg in self.splitter.feed(piece) {
            self.record_clause_end(&seg);
        }
    }

    fn finish_reply(&mut self, full_reply: &str) {
        if !full_reply.is_empty() && full_reply.starts_with(&self.reply_text) {
            let tail = full_reply[self.reply_text.len()..].to_string();
            if !tail.is_empty() {
                self.push_piece(&tail);
            }
        } else if !full_reply.is_empty() && self.reply_text != full_reply {
            self.reply_text = full_reply.to_string();
            self.splitter = StreamingSplitter::default();
            self.consumed_bytes = 0;
            self.clauses.clear();
            let cloned = self.reply_text.clone();
            for seg in self.splitter.feed(&cloned) {
                self.record_clause_end(&seg);
            }
        }
        for seg in self.splitter.flush() {
            self.record_clause_end(&seg);
        }
        self.reply_closed = true;
    }

    fn record_clause_end(&mut self, seg: &str) {
        let trimmed = seg.trim();
        if trimmed.is_empty() || self.consumed_bytes >= self.reply_text.len() {
            return;
        }
        if let Some(rel) = self.reply_text[self.consumed_bytes..].find(trimmed) {
            let end = self.consumed_bytes + rel + trimmed.len();
            self.consumed_bytes = end;
            self.clauses.push(end);
        }
    }
}

struct BilingualDisplaySync {
    state: Mutex<BilingualDisplayState>,
    cvar: Condvar,
}

impl BilingualDisplaySync {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(BilingualDisplayState::default()),
            cvar: Condvar::new(),
        })
    }

    fn reset_with_reply(&self, full_reply: &str) {
        let mut g = self.state.lock();
        *g = BilingualDisplayState::default();
        if !full_reply.trim().is_empty() {
            g.finish_reply(full_reply);
        }
        self.cvar.notify_all();
    }

    fn push_reply_piece(&self, piece: &str) {
        let mut g = self.state.lock();
        g.push_piece(piece);
        self.cvar.notify_all();
    }

    fn finish_reply(&self, full_reply: &str) {
        let mut g = self.state.lock();
        g.finish_reply(full_reply);
        self.cvar.notify_all();
    }

    fn register_voice_clause(&self) -> usize {
        let mut g = self.state.lock();
        let idx = g.voice_clause_count;
        g.voice_clause_count += 1;
        self.cvar.notify_all();
        idx
    }

    fn mark_voice_closed(&self) {
        let mut g = self.state.lock();
        g.voice_closed = true;
        self.cvar.notify_all();
    }

    fn mark_aborted(&self) {
        let mut g = self.state.lock();
        g.aborted = true;
        g.pending_final = None;
        g.reply_closed = true;
        g.voice_closed = true;
        self.cvar.notify_all();
    }

    fn send_when_ready(&self, send: impl FnOnce(DisplayedReply) + Send + 'static) {
        let mut g = self.state.lock();
        if g.aborted {
            return;
        }
        if let Some(reply) = g.complete() {
            drop(g);
            send(reply);
        } else {
            g.pending_final = Some(Box::new(send));
        }
    }

    fn wait_for_display(&self, timeout: std::time::Duration) -> Option<DisplayedReply> {
        let deadline = std::time::Instant::now() + timeout;
        let mut g = self.state.lock();
        while !g.aborted {
            if let Some(display) = g.complete() {
                return Some(display);
            }
            if self.cvar.wait_until(&mut g, deadline).timed_out() {
                g.fallback_missing();
                let result = g.complete();
                let ready = g.ready_final();
                drop(g);
                if let Some((send, reply)) = ready {
                    send(reply);
                }
                return result;
            }
        }
        None
    }

    /// Route B non-blocking subtitle read: never stalls first audio frame; returns empty until async bus publishes translation.
    fn try_delta_for_clause(
        &self,
        clause_idx: usize,
        emitted_bytes: &mut usize,
        cancel: &AtomicBool,
    ) -> Option<String> {
        let mut g = self.state.lock();
        if cancel.load(Ordering::Relaxed) || g.aborted {
            return None;
        }
        g.main_started = true;
        if g.main_published {
            return Some(String::new());
        }
        let is_last_voice_clause = g.voice_closed && clause_idx + 1 >= g.voice_clause_count;
        let target_end = if g.reply_closed && is_last_voice_clause {
            g.reply_text.len()
        } else if clause_idx < g.clauses.len() {
            g.clauses[clause_idx]
        } else if g.reply_closed {
            g.reply_text.len()
        } else {
            *emitted_bytes
        };
        if target_end <= *emitted_bytes {
            return Some(String::new());
        }
        let slice = g.reply_text[*emitted_bytes..target_end].to_string();
        *emitted_bytes = target_end;
        Some(slice)
    }
}

struct FollowBeatPreSynth {
    display: String,
    audio: tokio::sync::mpsc::Receiver<PlayItem>,
    remaining: usize,
}

// Both playback and speculative audio have one producer and two slots total per pipe.
// Wake a blocked producer even if the sink is still inside a device call.
struct AudioProducer {
    tx: tokio::sync::mpsc::Sender<PlayItem>,
    cancel: Arc<AtomicBool>,
    wake: tokio::sync::watch::Receiver<()>,
    rt: tokio::runtime::Handle,
}

impl AudioProducer {
    fn pipe(
        rt: &tokio::runtime::Handle,
        cancel: &Arc<AtomicBool>,
        wake: &tokio::sync::watch::Sender<()>,
    ) -> (Self, tokio::sync::mpsc::Receiver<PlayItem>) {
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let writer = Self {
            tx,
            cancel: Arc::clone(cancel),
            wake: wake.subscribe(),
            rt: rt.clone(),
        };
        (writer, rx)
    }

    fn send(&mut self, item: PlayItem) -> anyhow::Result<()> {
        use tokio::sync::mpsc::error::TrySendError;
        anyhow::ensure!(!self.cancel.load(Ordering::Acquire), "tts cancelled");
        match self.tx.try_send(item) {
            Ok(()) => Ok(()),
            Err(TrySendError::Closed(_)) => anyhow::bail!("tts receiver closed"),
            Err(TrySendError::Full(item)) => self.rt.block_on(async {
                tokio::select! {
                    biased;
                    _ = self.wake.changed() => anyhow::bail!("tts cancelled"),
                    result = self.tx.send(item) => {
                        anyhow::ensure!(result.is_ok(), "tts receiver closed");
                        Ok(())
                    }
                }
            }),
        }
    }
}

fn enqueue_tts_clause(
    tx: Option<&Sender<Option<SynthClause>>>,
    display: String,
    cleaned: String,
) {
    let Some(tx) = tx else {
        return;
    };
    let _ = tx.send(Some(SynthClause::Raw { display, cleaned }));
}

#[derive(Debug, Clone, Copy)]
pub struct RemotePlaybackReceipt {
    pub turn_id: i64,
    pub played: bool,
    pub samples: u64,
    pub is_final: bool,
}

#[derive(Debug, Clone)]
pub struct PlaybackSettlement {
    pub status: &'static str,
    pub first: Option<&'static str>,
    pub tail: Option<&'static str>,
    pub confirmed_text: String,
    pub chat_text: bool,
}

type SettleCallback = Arc<dyn Fn(PlaybackSettlement) + Send + Sync>;

#[derive(Default)]
pub(crate) struct PlaybackNotify {
    callbacks: Vec<SettleCallback>,
    settlement: Option<PlaybackSettlement>,
    done: Vec<(std::sync::mpsc::Sender<&'static str>, &'static str)>,
}

impl PlaybackNotify {
    pub(crate) fn dispatch(self) {
        if let Some(settlement) = self.settlement {
            for cb in self.callbacks {
                cb(settlement.clone());
            }
        }
        for (tx, status) in self.done {
            let _ = tx.send(status);
        }
    }
}

fn status_rank(status: &str) -> u8 {
    match status {
        "queued" => 0,
        "forwarded" => 1,
        "cancelled" | "failed" => 2,
        "partial" => 3,
        "text" | "full" => 4,
        _ => 0,
    }
}

#[derive(Default)]
pub struct Playback {
    events: Vec<(Arc<Database>, i64, bool)>,
    first: Option<&'static str>,
    tail: Option<&'static str>,
    delivered_tail: Option<String>,
    chat_text: bool,
    done: Vec<std::sync::mpsc::Sender<&'static str>>,
    settle: Vec<SettleCallback>,
    remote_receipt: Option<&'static str>,
    result: Option<&'static str>,
}

impl Playback {
    pub fn completion(&mut self) -> mpsc::Receiver<&'static str> {
        let (tx, rx) = mpsc::channel();
        if let Some(status) = self.result {
            let _ = tx.send(status);
        } else {
            self.done.push(tx);
        }
        rx
    }

    pub fn status(&self) -> &'static str {
        self.result
            .or(self.remote_receipt)
            .unwrap_or("queued")
    }

    pub fn settlement(&self) -> Option<PlaybackSettlement> {
        let status = self.result?;
        Some(PlaybackSettlement {
            status,
            first: self.first,
            tail: self.tail,
            confirmed_text: self.confirmed_text(),
            chat_text: self.chat_text,
        })
    }

    pub fn on_settle(&mut self, cb: SettleCallback) -> Option<PlaybackSettlement> {
        self.settle.push(cb);
        self.settlement()
    }

    pub fn link(&mut self, db: Arc<Database>, id: i64, follow: bool) {
        if let Some(status) = self.beat_status(follow) {
            self.write(&db, id, follow, status, None);
        }
        // At most two events for two beats; mobile chat may record audio status before waited text arrives.
        self.events.push((db, id, follow));
    }

    fn beat_status(&self, follow: bool) -> Option<&'static str> {
        (if follow { self.tail } else { self.first }).or(self.result)
    }

    fn write(&self, db: &Database, id: i64, follow: bool, audio: &str, text: Option<&str>) {
        let partial = follow && audio == "partial" && self.delivered_tail.is_some() && !self.chat_text;
        let status = if self.chat_text && audio != "full" {
            "text"
        } else if partial {
            // Narrow event text to completely played clauses while storing the beat's true audio status separately.
            "full"
        } else {
            audio
        };
        let text = if partial { self.delivered_tail.as_deref() } else { text };
        let kind = if matches!(status, "full" | "text") { "self" } else { "output" };
        let shown = if self.chat_text || status == "text" { "true" } else { "false" };
        // Delivery state update for an existing event; UI refreshes on reply and audio-done events.
        // Do not call Database::execute here; it reloads device policy synchronously and re-enters the output lock.
        let updated = db.with_conn(|conn| conn.execute(
            "UPDATE events SET kind=?, text=coalesce(?,text),
             meta=json_set(meta,'$.played',?,'$.audio_status',?,'$.text_delivered',json(?))
             WHERE id=? AND kind IN ('output','self')",
            (kind, text, status, audio, shown, id),
        ));
        if let Err(e) = updated {
            tracing::warn!("voice state writeback failed: {e}");
        }
    }

    pub fn confirm_chat_text(&mut self, first: &str, tail: Option<&str>) -> bool {
        if self.events.is_empty() || self.result == Some("cancelled") {
            return false;
        }
        self.chat_text = true;
        for (db, id, follow) in &self.events {
            let text = if *follow { tail } else { Some(first) };
            let status = self.beat_status(*follow).unwrap_or("queued");
            self.write(db, *id, *follow, status, text);
        }
        true
    }

    pub fn confirmed_text(&self) -> String {
        self.events.iter()
            .filter_map(|(db, id, _)| db.event(*id))
            .filter(|event| event.kind == "self")
            .map(|event| event.text)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn beat(&mut self, follow: bool, status: &'static str) {
        if self.beat_status(follow).is_some() {
            return;
        }
        if follow {
            self.tail = Some(status);
        } else {
            self.first = Some(status);
        }
        for (db, id, is_tail) in &self.events {
            if *is_tail == follow {
                self.write(db, *id, follow, status, None);
            }
        }
    }

    fn finish_with_notify(&mut self, status: &'static str) -> PlaybackNotify {
        if self.result.is_some() {
            return PlaybackNotify::default();
        }
        let effective = if status == "forwarded" {
            self.remote_receipt.unwrap_or(status)
        } else {
            status
        };
        self.result = Some(effective);
        for (db, id, follow) in &self.events {
            let already_settled = if *follow { self.tail } else { self.first };
            if already_settled.is_none() || (already_settled == Some("forwarded") && status_rank(effective) > status_rank("forwarded")) {
                self.write(db, *id, *follow, effective, None);
            }
        }
        let settlement = self.settlement();
        let callbacks = self.settle.clone();
        let done = self.done.drain(..).map(|tx| (tx, effective)).collect();
        PlaybackNotify { callbacks, settlement, done }
    }

    #[cfg(test)]
    fn finish(&mut self, status: &'static str) {
        self.finish_with_notify(status).dispatch();
    }

    pub(crate) fn apply_remote_receipt(&mut self, status: &'static str) -> (Option<&'static str>, PlaybackNotify) {
        if self.remote_receipt.is_none_or(|prev| status_rank(status) > status_rank(prev)) {
            self.remote_receipt = Some(status);
        }
        let Some(current) = self.result else {
            return (self.remote_receipt, PlaybackNotify::default());
        };
        // Only forwarded (unconfirmed remote) playback can be resolved or upgraded by late receipts;
        // already-confirmed playback never regresses.
        if current != "forwarded" && status_rank(status) <= status_rank(current) {
            return (Some(current), PlaybackNotify::default());
        }
        if current != "forwarded" && matches!(current, "cancelled" | "failed" | "full" | "text") {
            return (Some(current), PlaybackNotify::default());
        }
        self.result = Some(status);
        for (db, id, follow) in &self.events {
            let cur_beat = if *follow { self.tail } else { self.first };
            if cur_beat.is_none_or(|b| b == "forwarded" || status_rank(status) > status_rank(b)) {
                if *follow {
                    self.tail = Some(status);
                } else {
                    self.first = Some(status);
                }
                self.write(db, *id, *follow, status, None);
            }
        }
        let notify = PlaybackNotify {
            callbacks: self.settle.clone(),
            settlement: self.settlement(),
            done: self.done.drain(..).map(|tx| (tx, status)).collect(),
        };
        (Some(status), notify)
    }
}

struct UtteranceHandle {
    playback: Arc<Mutex<Playback>>,
    wake_cancel: tokio::sync::watch::Sender<()>,
    turn_id: i64,
    character: String,
    text: String,
    first_beat_text: String,
    pending_display_prefix: String,
    emotion: String,
    channel: String,
    session: String,
    proactive: bool,
    voiced: bool,
    input_is_text: bool,
    show_subtitle: Arc<AtomicBool>,
    splitter: StreamingSplitter,
    cancel: Arc<AtomicBool>,
    sent_tx: Option<Sender<Option<SynthClause>>>,
    tts_opts: Arc<Mutex<TtsOptions>>,
    heard: Arc<Mutex<Vec<String>>>,
    follow_beat: Option<(u64, String, Option<String>)>,
    follow_beat_voice_kana: Option<String>,
    follow_beat_pre_synth: Option<FollowBeatPreSynth>,
    follow_beat_active: bool,
    follow_beat_pause_ms: u64,
    in_beat_gap: Arc<AtomicBool>,
    stream_ended: bool,
    audio_done: Arc<AtomicBool>,
    enqueued_clauses: usize,
    bilingual_direct: bool,
    bilingual_sync: Arc<BilingualDisplaySync>,
    raw_voice_text: String,
    target_lang: String,
    kana_stage_held: bool,
    kana_streamed_bytes: usize,
    kana_streamed_clauses: usize,
}

impl UtteranceHandle {
    fn seal_display(&self) {
        let mut g = self.bilingual_sync.state.lock();
        let main = if self.follow_beat_active { &self.first_beat_text } else { &self.text };
        if g.reply_text.is_empty() && !main.trim().is_empty() {
            g.finish_reply(main.trim());
        }
        if g.originals[0].is_empty() {
            g.originals[0] = self.raw_voice_text.trim().to_owned();
        }
        if self.follow_beat_active {
            if g.follow_text.is_empty() {
                g.follow_text = self.text.trim().to_owned();
            }
            if let Some((_, _, Some(voice))) = &self.follow_beat {
                if g.originals[1].is_empty() {
                    g.originals[1] = voice.trim().to_owned();
                }
            }
        }
        self.bilingual_sync.cvar.notify_all();
    }

    fn full_planned_text(&self) -> String {
        if self.follow_beat_active {
            join_beats(&self.first_beat_text, &self.text)
        } else {
            match &self.follow_beat {
                Some((_, tail, _)) if !tail.trim().is_empty() => {
                    if self.text.trim().is_empty() {
                        tail.trim().to_string()
                    } else {
                        format!("{}\n{}", self.text.trim(), tail.trim())
                    }
                }
                _ => self.text.trim().to_string(),
            }
        }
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

fn tts_options_from_turn(turn: &Turn, control: &Control) -> TtsOptions {
    let mut opts = TtsOptions::for_her(control.voice_emotion());
    opts.utterance = Some(turn.id.max(1));
    if let Ok(ctx) = turn.context.lock() {
        if let Some(s) = ctx.get("her_lang").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
            let lang = normalize_tts_lang(s);
            opts.ref_lang = lang.to_string();
            opts.text_lang = lang.to_string();
        }
        if let Some(s) = ctx.get("ref_lang").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            opts.ref_lang = s.to_string();
        }
        if let Some(s) = ctx.get("text_lang").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            opts.text_lang = s.to_string();
        }
        if let Some(b) = ctx.get("asmr_mode").and_then(Value::as_bool) {
            opts.asmr_mode = b;
        }
        if let Some(s) = ctx.get("scene").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            opts.scene = s.to_string();
        }
        if let Some(c) = ctx
            .get("closeness")
            .or_else(|| ctx.get("spatial_proximity"))
            .and_then(Value::as_f64)
        {
            opts.closeness = Some(c);
        }
        if let Some(s) = ctx
            .get("side")
            .or_else(|| ctx.get("spatial_side"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            opts.side = s.to_string();
        }
        if let Some(m) = ctx.get("motion").filter(|v| v.is_object()) {
            opts.motion = Some(m.clone());
        }
    }
    opts
}

type TurnPcm = (Vec<u8>, u32, u16);

/// Replayed speech shares the original turn's permit; late audio cannot resurrect a deleted entry.
struct CachedReply {
    turn: i64,
    input_is_text: bool,
    voice: Option<(String, String)>,
    pcm: Option<(String, TurnPcm)>,
}

#[derive(Default)]
struct TurnAudioCache {
    entries: Mutex<VecDeque<CachedReply>>,
}

impl TurnAudioCache {
    fn begin(&self, turn: i64, input_is_text: bool) {
        let mut entries = self.entries.lock();
        entries.retain(|r| r.turn != turn);
        if entries.len() >= 4 {
            entries.pop_front();
        }
        entries.push_back(CachedReply { turn, input_is_text, voice: None, pcm: None });
    }

    fn allows(&self, turn: i64, policy: &PreferencePolicy) -> bool {
        self.entries.lock().iter().any(|r| r.turn == turn && policy.allows_reply_voice(r.input_is_text))
    }

    fn get(&self, turn: i64, text: &str) -> Option<TurnPcm> {
        let key = clean_tts_text(text);
        let entries = self.entries.lock();
        let (display, pcm) = entries.iter().find(|r| r.turn == turn)?.pcm.as_ref()?;
        (display == &key).then(|| pcm.clone())
    }

    fn put(&self, turn: i64, text: &str, pcm: TurnPcm) {
        let key = clean_tts_text(text);
        if !key.is_empty() && !pcm.0.is_empty() {
            if let Some(r) = self.entries.lock().iter_mut().find(|r| r.turn == turn) {
                r.pcm = Some((key, pcm));
            }
        }
    }

    fn remember_voice(&self, turn: i64, reply: &DisplayedReply) {
        if reply.voice.is_empty() {
            return;
        }
        let key = clean_tts_text(&reply.text);
        let voice = clean_tts_text(&reply.voice);
        if !key.is_empty() && !voice.is_empty() {
            if let Some(r) = self.entries.lock().iter_mut().find(|r| r.turn == turn) {
                r.voice = Some((key, voice));
            }
        }
    }
}

/// Real-time clause-level streaming TTS, reflex backchannels, subtitle & confirmation gate (`ReplySink`).
pub struct VoiceOutPipeline {
    pub(crate) service_gate: Arc<tokio::sync::RwLock<()>>,
    pub bus: Bus,
    pub tts: Option<TTSClient>,
    pub sink: Arc<dyn AudioSink>,
    pub ref_audio_path: Mutex<String>,
    pub voice_dir: Mutex<String>,
    project_root: Mutex<Option<std::path::PathBuf>>,
    pub speak_enabled: Arc<AtomicBool>,
    cue_sink: Mutex<Arc<dyn AudioSink>>,
    cue_cache: Arc<CueAudioCache>,
    cue_cancel: Mutex<Option<Arc<AtomicBool>>>,
    db: Mutex<Option<Arc<Database>>>,
    sleep_ambience: Mutex<Option<Arc<SleepAmbience>>>,
    voice_sidechain: Arc<VoiceSidechainBus>,
    aec_ring: Mutex<Arc<AecReferenceRing>>,
    on_held_back: Mutex<Option<HeldBackCallback>>,
    on_done: Mutex<Option<UtteranceDoneCallback>>,
    rt_handle: tokio::runtime::Handle,
    current: Mutex<Option<UtteranceHandle>>,
    recent_playbacks: Mutex<VecDeque<(i64, Arc<Mutex<Playback>>)>>,
    last_cancelled: AtomicI64,
    last_heard: Arc<Mutex<VecDeque<(i64, String, String)>>>,
    dispatched_tts_clauses: Mutex<Vec<String>>,
    last_tts_options: Mutex<TtsOptions>,
    turn_audio_cache: Arc<TurnAudioCache>,
    head_pose: Mutex<Option<Arc<wife_core::config::SharedListenerHeadPose>>>,
    emit_bus_replies: Arc<AtomicBool>,
    backchannel_duck: Arc<AtomicBool>,
}

/// Typed configuration for constructing `VoiceOutPipeline` (<= 5 params).
pub struct VoiceOutConfig {
    pub bus: Bus,
    pub tts: Option<TTSClient>,
    pub sink: Arc<dyn AudioSink>,
    pub ref_audio_path: String,
    pub speak_enabled: Arc<AtomicBool>,
    pub rt_handle: tokio::runtime::Handle,
}

/// Typed input for `VoiceOutPipeline::complete_translation` (<= 5 params).
pub struct TranslationCommit<'a> {
    pub turn_id: i64,
    pub follow_beat: bool,
    pub pause_ms: u64,
    pub original: &'a str,
    pub subtitle: Option<&'a str>,
}

struct WorkerSpawnArgs {
    meta: ReplySyncMeta,
    playback: Arc<Mutex<Playback>>,
    wake_cancel: tokio::sync::watch::Sender<()>,
    tts_opts: Arc<Mutex<TtsOptions>>,
    cancel: Arc<AtomicBool>,
    heard: Arc<Mutex<Vec<String>>>,
    audio_done: Arc<AtomicBool>,
    bilingual_sync: Arc<BilingualDisplaySync>,
}

impl VoiceOutPipeline {
    pub(crate) fn service_lease(&self) -> tokio::sync::OwnedRwLockReadGuard<()> {
        loop {
            if let Ok(lease) = self.service_gate.clone().try_read_owned() { return lease; }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    pub fn from_config(cfg: VoiceOutConfig) -> Self {
        let VoiceOutConfig {
            bus,
            tts,
            sink,
            ref_audio_path,
            speak_enabled,
            rt_handle,
        } = cfg;
        let cue_sink = Arc::clone(&sink);
        let aec_ring = Arc::clone(global_aec_reference_ring());
        let _ = sink.attach_aec_ring(Arc::clone(&aec_ring));
        Self {
            service_gate: Arc::new(tokio::sync::RwLock::new(())),
            bus,
            tts,
            sink,
            ref_audio_path: Mutex::new(ref_audio_path.into()),
            voice_dir: Mutex::new(String::new()),
            project_root: Mutex::new(None),
            speak_enabled,
            cue_sink: Mutex::new(cue_sink),
            cue_cache: Arc::new(CueAudioCache::new()),
            cue_cancel: Mutex::new(None),
            db: Mutex::new(None),
            sleep_ambience: Mutex::new(None),
            voice_sidechain: Arc::new(VoiceSidechainBus::new()),
            aec_ring: Mutex::new(aec_ring),
            on_held_back: Mutex::new(None),
            on_done: Mutex::new(None),
            rt_handle,
            current: Mutex::new(None),
            recent_playbacks: Mutex::new(VecDeque::with_capacity(32)),
            last_cancelled: AtomicI64::new(0),
            last_heard: Arc::new(Mutex::new(VecDeque::new())),
            dispatched_tts_clauses: Mutex::new(Vec::new()),
            last_tts_options: Mutex::new(TtsOptions::default()),
            turn_audio_cache: Arc::new(TurnAudioCache::default()),
            head_pose: Mutex::new(None),
            emit_bus_replies: Arc::new(AtomicBool::new(true)),
            backchannel_duck: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Shared atomic flag driving smooth -10 dB backchannel soft-ducking during ongoing TTS.
    pub fn backchannel_duck_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.backchannel_duck)
    }

    /// Toggle smooth -10 dB backchannel soft-ducking (smooth attack / smooth release, zero hard cut).
    pub fn set_backchannel_duck(&self, active: bool) {
        self.backchannel_duck.store(active, Ordering::Release);
    }

    pub fn is_backchannel_ducked(&self) -> bool {
        self.backchannel_duck.load(Ordering::Acquire)
    }

    pub fn set_head_pose(&self, head_pose: Option<Arc<wife_core::config::SharedListenerHeadPose>>) {
        *self.head_pose.lock() = head_pose;
    }

    pub fn head_pose(&self) -> Option<Arc<wife_core::config::SharedListenerHeadPose>> {
        self.head_pose.lock().clone()
    }

    pub fn set_emit_bus_replies(&self, enabled: bool) {
        self.emit_bus_replies.store(enabled, Ordering::Release);
    }

    pub fn set_aec_ring(&self, ring: Arc<AecReferenceRing>) {
        let _ = self.sink.attach_aec_ring(Arc::clone(&ring));
        *self.aec_ring.lock() = ring;
    }

    /// Attach SQLite DB so `PreferencePolicy` is freshly compiled on every output decision.
    pub fn with_db(self, db: Arc<Database>) -> Self {
        *self.db.lock() = Some(db);
        self
    }

    pub fn set_db(&self, db: Arc<Database>) {
        self.clear_turn_audio();
        *self.db.lock() = Some(db);
    }

    pub(crate) fn clear_turn_audio(&self) {
        // Stop and character switch also clear motion, side, foley, ducking, and ZONOS3 bridge state.
        self.backchannel_duck.store(false, Ordering::Release);
        self.clear_tts_bridge_tail();
        *self.last_tts_options.lock() = TtsOptions::default();
        self.turn_audio_cache.entries.lock().clear();
    }

    fn clear_tts_bridge_tail(&self) {
        if let Some(rt) = self.tts.as_ref().and_then(|t| t.runtime()) {
            rt.clear_bridge_tail();
        }
    }

    pub fn may_synthesize(&self, turn: Option<i64>) -> bool {
        let policy = self.current_policy();
        self.speak_enabled.load(Ordering::Relaxed)
            && policy.voice_reply_enabled
            && turn.is_none_or(|id| self.turn_audio_cache.allows(id, &policy))
    }

    pub fn with_sleep_ambience(self, ambience: Arc<SleepAmbience>) -> Self {
        ambience.set_sidechain(Arc::clone(&self.voice_sidechain));
        *self.sleep_ambience.lock() = Some(ambience);
        self
    }

    pub fn set_sleep_ambience(&self, ambience: Arc<SleepAmbience>) {
        ambience.set_sidechain(Arc::clone(&self.voice_sidechain));
        *self.sleep_ambience.lock() = Some(ambience);
    }

    pub fn voice_sidechain(&self) -> Arc<VoiceSidechainBus> {
        Arc::clone(&self.voice_sidechain)
    }

    pub fn set_ref_audio(&self, path: impl Into<String>) {
        if let Some(tts) = &self.tts { tts.invalidate_voice(); }
        *self.ref_audio_path.lock() = path.into();
    }

    pub fn set_project_root(&self, root: impl Into<std::path::PathBuf>) {
        *self.project_root.lock() = Some(root.into());
    }

    pub fn set_voice_dir(&self, dir: impl Into<String>) {
        if let Some(tts) = &self.tts { tts.invalidate_voice(); }
        *self.voice_dir.lock() = dir.into();
    }

    pub fn voice_dir(&self) -> String {
        self.voice_dir.lock().clone()
    }

    pub fn effective_ref_audio_path(&self) -> String {
        let p = self.ref_audio_path.lock().clone();
        if p.trim().is_empty() {
            self.voice_dir.lock().clone()
        } else {
            p
        }
    }

    pub fn set_cue_sink(&self, sink: Arc<dyn AudioSink>) {
        *self.cue_sink.lock() = sink;
    }

    pub fn cue_cache(&self) -> &Arc<CueAudioCache> {
        &self.cue_cache
    }

    pub fn set_on_held_back(&self, cb: HeldBackCallback) {
        *self.on_held_back.lock() = Some(cb);
    }

    pub fn set_on_done(&self, cb: UtteranceDoneCallback) {
        *self.on_done.lock() = Some(cb);
    }

    pub fn dispatched_tts_clauses(&self) -> Vec<String> {
        self.dispatched_tts_clauses.lock().clone()
    }

    pub fn last_tts_options(&self) -> TtsOptions {
        self.last_tts_options.lock().clone()
    }

    /// Build base `TtsOptions` from the character's `primary_language` (language, emotion, `voice_dir`,
    /// and binaural spatial coordinates inherited from active state and adjusted by emotion).
    pub fn tts_options_for_language(&self, emotion: &str, primary_language: &str) -> TtsOptions {
        let emo = if emotion.trim().is_empty() || emotion == "neutral" {
            "general"
        } else {
            emotion.trim()
        };
        let lang = normalize_tts_lang(primary_language);
        let last = self.last_tts_options.lock().clone();
        let mut opts = TtsOptions::for_lang(lang, emo);
        opts.voice_dir = self.voice_dir();
        opts.head_pose = self.head_pose.lock().clone();

        let side = if !last.side.trim().is_empty() {
            last.side.trim().to_ascii_lowercase()
        } else if last.scene.contains("left") {
            "left".to_string()
        } else {
            "right".to_string()
        };
        let is_left = side.starts_with('l');
        opts.side = if is_left { "left" } else { "right" }.to_string();

        let emo_lower = emo.to_ascii_lowercase();
        let (default_scene, min_closeness, force_asmr) = match emo_lower.as_str() {
            "aroused" | "desirous" | "nsfw" => (
                if is_left {
                    "asmr_nsfw_2cm_left"
                } else {
                    "asmr_nsfw_2cm_right"
                },
                0.95,
                true,
            ),
            "asmr" => (
                if is_left {
                    "asmr_ear_left"
                } else {
                    "asmr_ear_right"
                },
                0.92,
                true,
            ),
            "shy" | "affectionate" => (
                if is_left {
                    "close_beside_left"
                } else {
                    "close_beside_right"
                },
                0.65,
                false,
            ),
            "sad" | "aggrieved" | "scared" | "worried" => (
                if is_left {
                    "close_cry_left"
                } else {
                    "close_beside_right"
                },
                0.55,
                false,
            ),
            _ => (
                if is_left {
                    "everyday_beside_left"
                } else {
                    "everyday_beside_right"
                },
                0.20,
                false,
            ),
        };

        opts.asmr_mode = force_asmr || last.asmr_mode;
        opts.closeness = Some(last.closeness.unwrap_or(min_closeness).max(min_closeness));
        opts.scene = if !last.scene.trim().is_empty() && !force_asmr {
            if matches!(emo_lower.as_str(), "shy" | "affectionate")
                && last.scene.starts_with("everyday_beside_")
            {
                default_scene.to_string()
            } else {
                last.scene
            }
        } else {
            default_scene.to_string()
        };
        if let Some(mut m) = last.motion {
            if let Some(obj) = m.as_object_mut() {
                obj.insert("emotion".into(), json!(emo));
            }
            opts.motion = Some(m);
        }
        opts
    }

    pub fn cached_turn_pcm(&self, turn: i64, text: &str) -> Option<TurnPcm> {
        self.turn_audio_cache.get(turn, text)
    }

    pub fn cached_turn_voice(&self, turn: i64, text: &str) -> Option<String> {
        let key = clean_tts_text(text);
        let entries = self.turn_audio_cache.entries.lock();
        let (display, voice) = entries.iter().find(|r| r.turn == turn)?.voice.as_ref()?;
        (display == &key).then(|| voice.clone())
    }

    pub fn subtitle_unavailable(&self, turn_id: i64) -> bool {
        self.current.lock().as_ref().is_some_and(|cur| {
            cur.turn_id == turn_id && cur.bilingual_sync.state.lock().subtitle_unavailable
        })
    }

    /// Only waiting mobile inputs block for translation, after releasing the current turn lock.
    pub fn mobile_reply_text(&self, turn_id: i64) -> Option<String> {
        let sync = self.current.lock().as_ref()
            .filter(|cur| cur.turn_id == turn_id && cur.stream_ended)
            .map(|cur| Arc::clone(&cur.bilingual_sync))?;
        let reply = sync.wait_for_display(std::time::Duration::from_secs(15))?;
        self.turn_audio_cache.remember_voice(turn_id, &reply);
        Some(reply.text)
    }

    pub fn is_turn_voiced(&self, turn_id: i64) -> bool {
        self.current
            .lock()
            .as_ref()
            .is_some_and(|c| c.turn_id == turn_id && c.voiced && self.tts.is_some())
    }

    /// Switch the current turn to direct bilingual voice mode: `cur.text` holds display/archive text
    /// while `stage_voice_for_kana` / `commit_voice_with_kana` stream Japanese voice clauses to Zonos3.
    pub fn begin_bilingual_direct(&self, turn: &Turn, display_reply: &str) {
        let mut guard = self.current.lock();
        let Some(ref mut cur) = *guard else {
            return;
        };
        if cur.turn_id != turn.id || cur.stream_ended {
            return;
        }
        cur.bilingual_direct = true;
        cur.text = display_reply.to_string();
        let target_lang = cur.tts_opts.lock().text_lang.clone();
        cur.splitter = StreamingSplitter::for_lang(&target_lang);
        cur.raw_voice_text.clear();
        cur.target_lang = target_lang;
        cur.bilingual_sync.reset_with_reply(display_reply);
        if !display_reply.trim().is_empty() {
            turn.output_started.store(true, Ordering::Relaxed);
        }
    }

    /// Stream a translated `reply` piece during bilingual decode and wake the playback thread waiting for subtitle text.
    pub fn push_bilingual_reply_piece(&self, turn: &Turn, piece: &str) {
        if piece.is_empty() {
            return;
        }
        let mut guard = self.current.lock();
        let Some(ref mut cur) = *guard else {
            return;
        };
        if cur.turn_id != turn.id || cur.stream_ended {
            return;
        }
        cur.text.push_str(piece);
        if !piece.trim().is_empty() {
            turn.output_started.store(true, Ordering::Relaxed);
        }
        cur.bilingual_sync.push_reply_piece(piece);
    }

    /// Finalize translated `reply` text during bilingual decode, wake playback, and update same-turn voice cache.
    pub fn finish_bilingual_reply(&self, turn: &Turn, full_reply: &str) {
        let mut guard = self.current.lock();
        let Some(ref mut cur) = *guard else {
            return;
        };
        if cur.turn_id != turn.id || cur.stream_ended {
            return;
        }
        if !full_reply.is_empty() {
            cur.text = full_reply.to_string();
            turn.output_started.store(true, Ordering::Relaxed);
        }
        cur.bilingual_sync.finish_reply(&cur.text);
    }

    /// Callers that already hold translated text reuse the same subtitle channel.
    pub fn publish_bilingual_subtitle(
        &self,
        turn_id: i64,
        follow_beat: bool,
        pause_ms: u64,
        subtitle: &str,
        cancel: &AtomicBool,
    ) -> bool {
        self.complete_translation(
            TranslationCommit {
                turn_id,
                follow_beat,
                pause_ms,
                original: "",
                subtitle: Some(subtitle),
            },
            cancel,
        )
    }

    /// Store original voice and display text per beat; translation publishes deltas while final is emitted at turn close.
    pub(crate) fn complete_translation(
        &self,
        commit: TranslationCommit<'_>,
        cancel: &AtomicBool,
    ) -> bool {
        let TranslationCommit {
            turn_id,
            follow_beat,
            pause_ms,
            original,
            subtitle,
        } = commit;
        if cancel.load(Ordering::Acquire) {
            return false;
        }
        let original = original.trim();
        let (sub, fallback) = match subtitle.map(str::trim).filter(|s| !s.is_empty()) {
            Some(zh) => (zh.to_owned(), false),
            None if !original.is_empty() => (wife_i18n::global().her().fmt_voice_tag_orig(original).into_string(), true),
            None => return false,
        };
        let (ready, payload, cancelled) = {
            let mut guard = self.current.lock();
            let Some(ref mut cur) = *guard else {
                return false;
            };
            if cur.turn_id != turn_id || cur.cancel.load(Ordering::Acquire) {
                return false;
            }
            let mut g = cur.bilingual_sync.state.lock();
            if g.aborted || (follow_beat && cur.follow_beat.is_none())
                || (if follow_beat { !g.follow_text.is_empty() } else { !g.reply_text.is_empty() })
            {
                return false;
            }
            if !original.is_empty() {
                g.originals[usize::from(follow_beat)] = original.to_owned();
            }
            g.subtitle_unavailable |= fallback;
            if follow_beat {
                g.follow_text = sub.clone();
                if let Some((_, ref mut tail, _)) = cur.follow_beat {
                    *tail = sub.clone();
                }
                if let Some(ref mut pre) = cur.follow_beat_pre_synth {
                    pre.display = sub.clone();
                }
                if cur.follow_beat_active {
                    cur.text = sub.clone();
                }
            } else {
                g.finish_reply(&sub);
                if cur.follow_beat_active {
                    cur.first_beat_text = sub.clone();
                } else {
                    cur.text = sub.clone();
                }
            }
            let ready = g.ready_final();
            cur.bilingual_sync.cvar.notify_all();
            let visible = ready.is_none() && cur.follow_beat_active == follow_beat
                && (!cur.voiced || if follow_beat { cur.follow_beat_pre_synth.is_none() } else { g.main_started })
                && !cur.audio_done.load(Ordering::Acquire);
            g.main_published |= visible && !follow_beat;
            let payload = visible.then(|| json!({
                "turn_id": turn_id,
                "character": cur.character,
                "text": sub,
                "delta": sub,
                "final": false,
                "follow_beat": follow_beat,
                "pause_ms": pause_ms,
                "subtitle_unavailable": fallback,
                "proactive": cur.proactive,
                "voiced": cur.voiced,
                "show_subtitle": cur.show_subtitle.load(Ordering::Relaxed),
                "emotion": cur.emotion,
                "source": cur.channel,
                "session": cur.session,
            }));
            (ready, payload, Arc::clone(&cur.cancel))
        };
        if cancel.load(Ordering::Acquire) || cancelled.load(Ordering::Acquire) {
            return false;
        }
        if let Some((send, reply)) = ready {
            send(reply);
        } else if let Some(payload) = payload {
            if self.emit_bus_replies.load(Ordering::Acquire) {
                self.bus.post(Topic::Reply, payload);
            }
        }
        true
    }

    /// Shared oneshot synthesis helper (e.g. `addon_api::dispatch_tts`):
    /// cleans via `clean_model_text` + `clean_tts_text`, builds `TtsOptions` pinned to Japanese (`ja`),
    /// and synthesizes the provided Japanese `voice` text.
    pub async fn synthesize_oneshot_pcm(
        &self,
        text: &str,
        emotion: &str,
        primary_language: &str,
    ) -> anyhow::Result<(Vec<u8>, u32, u16)> {
        self.synthesize_oneshot_pcm_with_voice(text, Some(text), emotion, primary_language)
            .await
    }

    pub async fn synthesize_oneshot_pcm_with_voice(
        &self,
        _text: &str,
        voice: Option<&str>,
        emotion: &str,
        primary_language: &str,
    ) -> anyhow::Result<(Vec<u8>, u32, u16)> {
        let Some(tts) = self.tts.clone() else {
            anyhow::bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceNotReady));
        };
        let mut opts = self.tts_options_for_language(emotion, primary_language);
        let utt = ONESHOT_UTTERANCE.fetch_add(1, Ordering::Relaxed);
        opts.utterance = Some(utt);
        if let Some(Value::Object(ref mut m)) = opts.motion {
            m.insert("utterance".into(), json!(utt));
        }
        let target_lang = opts.text_lang.clone();
        let source_text = {
            let valid_voice = voice
                .map(clean_tts_text)
                .filter(|v| {
                    v.chars().any(is_meaningful_char)
                        && is_valid_voice_for_language(v, &target_lang)
                });
            valid_voice.ok_or_else(|| anyhow::anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceMissingBilingual)))?
        };
        let mut splitter = StreamingSplitter::default();
        let mut raw_clauses = splitter.feed(&source_text);
        raw_clauses.extend(splitter.flush());
        let clauses: Vec<String> = raw_clauses
            .into_iter()
            .map(|c| clean_tts_text(&c))
            .filter(|c| c.chars().any(is_meaningful_char))
            .collect();
        if clauses.is_empty() {
            anyhow::bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceInvalidText));
        }

        let reference = self.effective_ref_audio_path();
        let cancel = AtomicBool::new(false);
        let mut pcm = Vec::new();
        let mut format: Option<(u32, u16)> = None;
        let mut stitcher: Option<(u32, ContinuousStreamStitcher)> = None;
        let mut stitch_frames: Vec<[f32; 2]> = Vec::new();
        let crossfade_ms = VoiceDuplexSpec::global().cross_clause_crossfade_ms;
        for clause in clauses {
            let root = self.project_root.lock().clone();
            let synth_input = apply_ja_tts_pronunciation_from_root(&clause, &target_lang, root.as_deref());
            // Synthesize only the unfinished clause; never re-run already synthesized prefixes.
            let mut clause_chunks: Vec<AudioChunk> = Vec::new();
            for attempt in 0..3 {
                clause_chunks.clear();
                let result = tts.synthesize_stream(&synth_input, &reference, &opts, &cancel, |chunk| {
                    let current = (chunk.sample_rate, chunk.channels);
                    anyhow::ensure!(format.get_or_insert(current) == &current, "{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceFmtChanged));
                    clause_chunks.push(chunk);
                    Ok(())
                }).await;
                let total_bytes: usize = clause_chunks.iter().map(|c| c.pcm.len()).sum();
                if result.is_ok() && total_bytes > 0 { break; }
                if attempt == 2 {
                    result?;
                    anyhow::bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceEmptyChunk));
                }
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            for (idx, chunk) in clause_chunks.into_iter().enumerate() {
                if chunk.channels == 2 && chunk.pcm.len() >= 4 {
                    let sr = chunk.sample_rate.max(8000);
                    let st = match stitcher {
                        Some((prev_sr, ref mut s)) if prev_sr == sr => s,
                        _ => {
                            stitcher = Some((
                                sr,
                                ContinuousStreamStitcher::new(
                                    sr,
                                    crossfade_ms,
                                    HeadsetSplLock { limit_spl_db: 0.0, ..HeadsetSplLock::default() },
                                ),
                            ));
                            &mut stitcher.as_mut().unwrap().1
                        }
                    };
                    pcm16le_to_stereo_f32(&chunk.pcm, &mut stitch_frames);
                    let stitched = st.push_chunk(&stitch_frames, idx == 0);
                    if !stitched.is_empty() {
                        pcm.extend_from_slice(&stereo_f32_to_pcm16(&stitched));
                    }
                } else {
                    pcm.extend(chunk.pcm);
                }
            }
        }
        if let Some((_, mut st)) = stitcher.take() {
            let tail = st.flush();
            if !tail.is_empty() {
                pcm.extend_from_slice(&stereo_f32_to_pcm16(&tail));
            }
        }
        let Some((rate, channels)) = format else {
            anyhow::bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceNoAudio));
        };
        if pcm.is_empty() {
            anyhow::bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceNoAudio));
        }
        Ok((pcm, rate, channels))
    }

    /// Refresh spatial/ASMR/language `TtsOptions` for the active turn as `body` streams in.
    pub fn update_tts_options(&self, turn_id: i64, update: impl FnOnce(&mut TtsOptions)) {
        let guard = self.current.lock();
        if let Some(ref cur) = *guard {
            if cur.turn_id == turn_id && !cur.audio_done.load(Ordering::Acquire) {
                let mut opts = cur.tts_opts.lock();
                update(&mut opts);
                *self.last_tts_options.lock() = opts.clone();
            }
        }
    }

    /// Synchronize live `PreferencePolicy` changes immediately (stops active audio if voice disabled).
    pub fn sync_policy(&self, policy: &PreferencePolicy) {
        self.turn_audio_cache.entries.lock().retain(|r| policy.allows_reply_voice(r.input_is_text));
        let interrupt = self.current.lock().as_ref().and_then(|cur| {
            cur.show_subtitle.store(policy.reply_subtitles, Ordering::Relaxed);
            (cur.voiced && !policy.allows_reply_voice(cur.input_is_text)).then_some(cur.turn_id)
        });
        if let Some(id) = interrupt {
            self.interrupt_turn(id);
        }
        if !policy.voice_reply_enabled {
            self.interrupt_backchannel();
        }
    }

    pub fn playback(&self, turn: i64) -> Option<Arc<Mutex<Playback>>> {
        if let Some(pb) = self
            .current
            .lock()
            .as_ref()
            .filter(|cur| cur.turn_id == turn && cur.voiced)
            .map(|cur| cur.playback.clone())
        {
            return Some(pb);
        }
        self.recent_playbacks
            .lock()
            .iter()
            .rev()
            .find(|(tid, _)| *tid == turn)
            .map(|(_, pb)| Arc::clone(pb))
    }

    pub fn playback_state(&self, turn: i64) -> &'static str {
        {
            let guard = self.current.lock();
            if let Some(cur) = guard.as_ref().filter(|c| c.turn_id == turn) {
                return if cur.voiced {
                    cur.playback.lock().status()
                } else {
                    "text"
                };
            }
        }
        if let Some(pb) = self.playback(turn) {
            return pb.lock().status();
        }
        "cancelled"
    }

    pub fn record_remote_receipt(
        &self,
        receipt: RemotePlaybackReceipt,
    ) -> Option<&'static str> {
        if !receipt.is_final {
            return None;
        }
        let target = if receipt.played {
            "full"
        } else if receipt.samples > 0 {
            "partial"
        } else {
            "failed"
        };
        let pb = self.playback(receipt.turn_id)?;
        let (status, notify) = pb.lock().apply_remote_receipt(target);
        notify.dispatch();
        status
    }

    pub fn turn_cancelled(&self, turn: i64) -> bool {
        turn > 0 && self.last_cancelled.load(Ordering::Acquire) == turn
    }

    pub fn current_policy(&self) -> PreferencePolicy {
        match self.db.lock().as_ref() {
            Some(db) => PreferencePolicy::from_db(db),
            None => PreferencePolicy::default(),
        }
    }

    /// Hard host gate: whether this turn should produce TTS speech audio.
    pub fn should_voice(&self, turn: &Turn, control: &Control) -> bool {
        let policy = self.current_policy();
        self.should_voice_with_policy(turn, control, &policy)
    }

    pub fn should_voice_with_policy(
        &self,
        turn: &Turn,
        control: &Control,
        policy: &PreferencePolicy,
    ) -> bool {
        turn.voice && self.can_synthesize_reply(turn, control, policy)
    }

    fn can_synthesize_reply(&self, turn: &Turn, control: &Control, policy: &PreferencePolicy) -> bool {
        policy.allows_reply_voice(turn.input_is_text)
            && self.tts.is_some()
            && self.speak_enabled.load(Ordering::Relaxed)
            && control.speak
    }

    /// Hard host gate: whether voice input must wait for user confirmation before sending.
    /// Disabled when a game owns the foreground so confirmation bars never steal game focus.
    pub fn requires_voice_confirm(&self, foreground_is_game: bool) -> bool {
        self.current_policy().voice_confirm_before_send && !foreground_is_game
    }

    /// Notify UI that transcribed voice text is waiting for confirmation.
    pub fn post_pending_confirm(
        &self,
        text: &str,
        utterance_id: Option<i64>,
        unsure: bool,
        character_id: &str,
    ) {
        self.bus.post(
            Topic::VoicePendingConfirm,
            json!({
                "text": text,
                "utterance_id": utterance_id,
                "unsure": unsure,
                "character_id": character_id,
                "show_subtitle": self.current_policy().voice_subtitles,
            }),
        );
    }

    /// Gate and publish ASR voice subtitle to Bus (`Topic::VoicePartial`).
    pub fn publish_voice_subtitle(
        &self,
        text: &str,
        utterance_id: Option<i64>,
        is_final: bool,
        character_id: &str,
    ) -> bool {
        let policy = self.current_policy();
        if !policy.voice_subtitles {
            return false;
        }
        self.bus.post(
            Topic::VoicePartial,
            json!({
                "text": text,
                "utterance_id": utterance_id,
                "final": is_final,
                "character_id": character_id,
                "show_subtitle": true,
            }),
        );
        true
    }

    pub fn is_speaking(&self) -> bool {
        self.current
            .lock()
            .as_ref()
            .map(|u| !u.audio_done.load(Ordering::Acquire))
            .unwrap_or(false)
    }

    pub fn saying(&self) -> String {
        self.current
            .lock()
            .as_ref()
            .filter(|u| !u.audio_done.load(Ordering::Acquire))
            .map(|u| u.text.clone())
            .unwrap_or_default()
    }

    /// Reflex layer: play a short pre-cached backchannel cue, aborted immediately on barge-in.
    pub fn play_backchannel(&self, scene: &str, emotion: &str) -> bool {
        let policy = self.current_policy();
        if !policy.backchannels_enabled
            || !policy.voice_reply_enabled
            || !self.speak_enabled.load(Ordering::Relaxed)
            || self.is_speaking()
        {
            return false;
        }
        let Some(chunk) = self.cue_cache.get(scene, emotion) else {
            return false;
        };
        if let Some(prev) = self.cue_cancel.lock().take() {
            prev.store(true, Ordering::SeqCst);
            self.cue_sink.lock().stop();
        }
        let cancel = Arc::new(AtomicBool::new(false));
        *self.cue_cancel.lock() = Some(Arc::clone(&cancel));
        let sink = Arc::clone(&self.cue_sink.lock());
        let sleep_amb = self.sleep_ambience.lock().clone();
        std::thread::Builder::new()
            .name("reflex-cue".into())
            .spawn(move || {
                let _speech_guard = sleep_amb.as_ref().map(|sa| sa.begin_speech());
                let _ = sink.play_chunk(&chunk, &cancel);
            })
            .ok();
        true
    }

    /// Synchronous reflex backchannel helper (useful for deterministic tests and low-latency inline cues).
    pub fn play_backchannel_sync(&self, scene: &str, emotion: &str) -> bool {
        let policy = self.current_policy();
        if !policy.backchannels_enabled
            || !policy.voice_reply_enabled
            || !self.speak_enabled.load(Ordering::Relaxed)
            || self.is_speaking()
        {
            return false;
        }
        let Some(chunk) = self.cue_cache.get(scene, emotion) else {
            return false;
        };
        if let Some(prev) = self.cue_cancel.lock().take() {
            prev.store(true, Ordering::SeqCst);
            self.cue_sink.lock().stop();
        }
        let cancel = Arc::new(AtomicBool::new(false));
        *self.cue_cancel.lock() = Some(Arc::clone(&cancel));
        let sink = Arc::clone(&self.cue_sink.lock());
        let _speech_guard = self.sleep_ambience.lock().as_ref().map(|sa| sa.begin_speech());
        let played = sink.play_chunk(&chunk, &cancel).unwrap_or(false);
        self.cue_cancel.lock().take();
        played
    }

    /// Immediately stop any playing reflex backchannel cue.
    pub fn interrupt_backchannel(&self) {
        if let Some(flag) = self.cue_cancel.lock().take() {
            flag.store(true, Ordering::SeqCst);
        }
        self.cue_sink.lock().stop();
    }

    /// Shared non-voiced / text-only streaming delivery (used by both `text` and `stage_voice_for_kana`).
    fn emit_unvoiced_delta_locked(&self, cur: &mut UtteranceHandle, turn: &Turn, piece: &str) {
        if !cur.voiced && cur.show_subtitle.load(Ordering::Acquire) && !cur.follow_beat_active {
            turn.context
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert("displayed_text".into(), json!(cur.text));
            cur.heard.lock().push(piece.to_owned());
        }
        let mut payload = json!({
            "turn_id": turn.id,
            "character": cur.character,
            "text": cur.text,
            "delta": piece,
            "final": false,
            "proactive": cur.proactive,
            "voiced": cur.voiced,
            "show_subtitle": cur.show_subtitle.load(Ordering::Relaxed),
            "emotion": cur.emotion,
            "source": cur.channel,
            "session": cur.session,
        });
        if cur.follow_beat_active {
            payload["follow_beat"] = json!(true);
            payload["pause_ms"] = json!(cur.follow_beat_pause_ms);
        }
        if self.emit_bus_replies.load(Ordering::Acquire) {
            self.bus.post(Topic::Reply, payload);
        }
    }

    /// Stage a Route-B JA `voice` delta:
    /// - In unvoiced / text-only mode, mirrors `VoiceOutPipeline::text` immediately so subtitles,
    ///   `displayed_text`, and `cur.heard` are never dropped.
    /// - In voiced mode, streams pure-kana/punctuation clauses immediately for low TTFA and holds
    ///   only once a kanji or ASCII/fullwidth alphanumeric character appears (which may be overridden
    ///   by post-`voice` `voice_kana`).
    pub fn stage_voice_for_kana(&self, turn: &Turn, piece: &str) {
        if piece.is_empty() {
            return;
        }
        let mut dispatched = Vec::new();
        {
            let mut guard = self.current.lock();
            let Some(ref mut cur) = *guard else {
                return;
            };
            if cur.turn_id != turn.id || cur.stream_ended {
                return;
            }
            if !cur.bilingual_direct {
                cur.text.push_str(piece);
            }
            cur.raw_voice_text.push_str(piece);
            if !piece.trim().is_empty() {
                turn.output_started.store(true, Ordering::Relaxed);
            }
            if !(cur.voiced && self.tts.is_some()) {
                if !cur.bilingual_direct {
                    self.emit_unvoiced_delta_locked(cur, turn, piece);
                }
                return;
            }
            if !cur.kana_stage_held && piece.chars().any(char_needs_kana_guard) {
                cur.kana_stage_held = true;
            }
            if !cur.kana_stage_held {
                for raw_s in cur.splitter.feed(piece) {
                    if let Some(rel) = cur.raw_voice_text[cur.kana_streamed_bytes..].find(&raw_s) {
                        cur.kana_streamed_bytes += rel + raw_s.len();
                    }
                    let cleaned = clean_tts_text(&raw_s);
                    if cleaned.chars().any(is_meaningful_char) {
                        let (display, bilingual_clause_idx) = if cur.bilingual_direct {
                            (
                                String::new(),
                                Some(cur.bilingual_sync.register_voice_clause()),
                            )
                        } else {
                            let d = if cur.pending_display_prefix.is_empty() {
                                raw_s
                            } else {
                                format!("{}{raw_s}", std::mem::take(&mut cur.pending_display_prefix))
                            };
                            (d, None)
                        };
                        dispatched.push(cleaned.clone());
                        cur.enqueued_clauses += 1;
                        cur.kana_streamed_clauses += 1;
                        if let Some(ref tx) = cur.sent_tx {
                            let _ = tx.send(Some(SynthClause::Direct {
                                display,
                                tts_text: cleaned.clone(),
                                heard_label: cleaned,
                                bilingual_clause_idx,
                                text_normalization: true,
                            }));
                        }
                    } else if !cur.bilingual_direct {
                        cur.pending_display_prefix.push_str(&raw_s);
                    }
                }
            }
        }
        if !dispatched.is_empty() {
            self.dispatched_tts_clauses.lock().extend(dispatched);
        }
    }

    /// Dispatch Beat-1 JA `voice` to ZONOS3-Mini using optional `voice_kana` override
    /// (`text_normalization: false` strictly per-clause, never mutating `cur.tts_opts` or
    /// `last_tts_options`) while preserving original kanji `voice_text` in UI, DB, and `heard`.
    pub fn commit_voice_with_kana(&self, turn: &Turn, voice_text: &str, voice_kana: Option<&str>) {
        let orig = voice_text.trim();
        if orig.is_empty() {
            return;
        }
        let kana = voice_kana.map(str::trim).filter(|s| !s.is_empty());
        let mut dispatched = Vec::new();
        {
            let mut guard = self.current.lock();
            let Some(ref mut cur) = *guard else {
                return;
            };
            if cur.turn_id != turn.id || cur.stream_ended {
                return;
            }
            let was_empty = cur.text.is_empty();
            let staged_raw = std::mem::replace(&mut cur.raw_voice_text, orig.to_string());
            let streamed_bytes = std::mem::take(&mut cur.kana_streamed_bytes).min(staged_raw.len());
            if !cur.bilingual_direct {
                cur.text = orig.to_string();
            }
            turn.output_started.store(true, Ordering::Relaxed);
            if !(cur.voiced && self.tts.is_some()) {
                if cur.bilingual_direct {
                    cur.bilingual_sync.mark_voice_closed();
                } else if was_empty {
                    self.emit_unvoiced_delta_locked(cur, turn, orig);
                }
                return;
            }
            let (orig_rem, kana_rem) = if streamed_bytes > 0 {
                let streamed_prefix = &staged_raw[..streamed_bytes];
                let rem_o = staged_raw[streamed_bytes..].trim();
                let rem_k = kana
                    .map(|k| {
                        strip_streamed_prefix_from_kana(
                            k,
                            streamed_prefix,
                            cur.kana_streamed_clauses,
                        )
                        .trim()
                    })
                    .filter(|s| !s.is_empty());
                (rem_o, rem_k)
            } else {
                (orig, kana)
            };
            let split_lang = cur.tts_opts.lock().text_lang.clone();
            // Clear any partial tail still buffered inside `cur.splitter` from `stage_voice_for_kana`
            // so `VoiceOutPipeline::end` never flushes the same text a second time.
            cur.splitter = StreamingSplitter::for_lang(&split_lang);
            if orig_rem.is_empty() {
                if cur.bilingual_direct {
                    cur.bilingual_sync.mark_voice_closed();
                }
                return;
            }
            let use_kana = kana_rem.is_some();
            let synth_source = kana_rem.unwrap_or(orig_rem);
            let mut sp = StreamingSplitter::for_lang(&split_lang);
            let mut raw_synth = sp.feed(synth_source);
            raw_synth.extend(sp.flush());
            let synth_clauses: Vec<String> = raw_synth
                .into_iter()
                .map(|c| clean_tts_text(&c))
                .filter(|c| c.chars().any(is_meaningful_char))
                .collect();
            if synth_clauses.is_empty() {
                if cur.bilingual_direct {
                    cur.bilingual_sync.mark_voice_closed();
                }
                return;
            }
            let mut orig_sp = StreamingSplitter::for_lang(&split_lang);
            let mut raw_orig = orig_sp.feed(orig_rem);
            raw_orig.extend(orig_sp.flush());
            let orig_clauses: Vec<String> = raw_orig
                .into_iter()
                .map(|c| clean_tts_text(&c))
                .filter(|c| c.chars().any(is_meaningful_char))
                .collect();
            let heard_labels = if orig_clauses.len() == synth_clauses.len() {
                orig_clauses
            } else {
                partition_heard_labels(&clean_tts_text(orig_rem), &synth_clauses)
            };
            let display_prefix = std::mem::take(&mut cur.pending_display_prefix);
            for (idx, (tts_clause, label)) in synth_clauses
                .into_iter()
                .zip(heard_labels.into_iter())
                .enumerate()
            {
                let (display, bilingual_clause_idx) = if cur.bilingual_direct {
                    (
                        String::new(),
                        Some(cur.bilingual_sync.register_voice_clause()),
                    )
                } else {
                    let d = if idx == 0 && !display_prefix.is_empty() {
                        format!("{display_prefix}{label}")
                    } else {
                        label.clone()
                    };
                    (d, None)
                };
                dispatched.push(tts_clause.clone());
                cur.enqueued_clauses += 1;
                if let Some(ref tx) = cur.sent_tx {
                    let _ = tx.send(Some(SynthClause::Direct {
                        display,
                        tts_text: tts_clause,
                        heard_label: label,
                        bilingual_clause_idx,
                        text_normalization: !use_kana,
                    }));
                }
            }
            if cur.bilingual_direct {
                cur.bilingual_sync.mark_voice_closed();
            }
        }
        if !dispatched.is_empty() {
            self.dispatched_tts_clauses.lock().extend(dispatched);
        }
    }

    /// Attach a `follow_beat` tail to the currently active utterance (`voice_tail` used in bilingual mode).
    pub fn set_follow_beat(&self, turn_id: i64, pause_ms: u64, tail: &str, voice_tail: Option<&str>) {
        let mut guard = self.current.lock();
        if let Some(ref mut cur) = *guard {
            if cur.turn_id == turn_id {
                cur.follow_beat = Some((
                    pause_ms,
                    tail.to_string(),
                    voice_tail.map(str::to_string),
                ));
                cur.follow_beat_voice_kana = None;
            }
        }
    }

    /// Attach optional Japanese kana pronunciation override for the active utterance's `follow_beat`.
    pub fn set_follow_beat_kana(&self, turn_id: i64, voice_kana_tail: Option<&str>) {
        let mut guard = self.current.lock();
        if let Some(ref mut cur) = *guard {
            if cur.turn_id == turn_id {
                cur.follow_beat_voice_kana = voice_kana_tail
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
            }
        }
    }

    fn start_follow_beat_presynth_locked(
        &self,
        cur: &mut UtteranceHandle,
        dispatched: &mut Vec<String>,
    ) {
        if !cur.voiced || self.tts.is_none() || cur.cancel.load(Ordering::Relaxed) {
            return;
        }
        let Some((_, ref tail, ref voice_tail)) = cur.follow_beat else {
            return;
        };
        let lang = if !cur.target_lang.is_empty() {
            cur.target_lang.clone()
        } else {
            cur.tts_opts.lock().text_lang.clone()
        };
        let original_source = match voice_tail.as_deref() {
            Some(v) if is_valid_voice_for_language(v, &lang) => v.to_string(),
            _ => return,
        };
        let kana_override = cur
            .follow_beat_voice_kana
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let use_kana = kana_override.is_some();
        let tts_source = kana_override.unwrap_or_else(|| original_source.clone());
        let mut sp = StreamingSplitter::for_lang(&lang);
        let mut raw_clauses = sp.feed(&tts_source);
        raw_clauses.extend(sp.flush());
        let clauses: Vec<String> = raw_clauses
            .into_iter()
            .map(|c| clean_tts_text(&c))
            .filter(|c| c.chars().any(is_meaningful_char))
            .collect();
        if clauses.is_empty() {
            return;
        }
        let heard_full = clean_tts_text(&original_source);
        let heard_labels = if use_kana {
            let mut orig_sp = StreamingSplitter::for_lang(&lang);
            let mut raw_orig = orig_sp.feed(&original_source);
            raw_orig.extend(orig_sp.flush());
            let orig_clauses: Vec<String> = raw_orig
                .into_iter()
                .map(|c| clean_tts_text(&c))
                .filter(|c| c.chars().any(is_meaningful_char))
                .collect();
            if orig_clauses.len() == clauses.len() {
                orig_clauses
            } else {
                partition_heard_labels(&heard_full, &clauses)
            }
        } else {
            clauses.clone()
        };
        dispatched.extend(clauses.iter().cloned());
        let (mut producer, audio) = AudioProducer::pipe(&self.rt_handle, &cur.cancel, &cur.wake_cancel);
        cur.follow_beat_pre_synth = Some(FollowBeatPreSynth {
            display: tail.clone(),
            audio,
            remaining: clauses.len(),
        });

        let Some(tts) = self.tts.clone() else {
            return;
        };
        let ref_path = self.effective_ref_audio_path();
        let mut opts = cur.tts_opts.lock().clone();
        apply_per_clause_text_normalization(&mut opts, !use_kana);
        if opts.voice_dir.trim().is_empty() {
            let vd = self.voice_dir();
            if !vd.trim().is_empty() {
                opts.voice_dir = vd;
            }
        }
        let cancel = Arc::clone(&cur.cancel);
        let project_root = self.project_root.lock().clone();
        let lease = self.service_lease();
        let turn = cur.turn_id;
        self.rt_handle.spawn_blocking(move || {
            let _lease = lease;
            for (clause, heard_label) in clauses.into_iter().zip(heard_labels.into_iter()) {
                if cancel.load(Ordering::Acquire) || producer.tx.is_closed() {
                    break;
                }
                let input = if use_kana {
                    clause
                } else {
                    apply_ja_tts_pronunciation_from_root(&clause, &opts.text_lang, project_root.as_deref())
                };
                let mut first = true;
                let result = tts.stream_blocking(&input, &ref_path, &opts, &cancel, |chunk| {
                    producer.send(PlayItem::Chunk {
                        is_new_clause: first,
                        display_clause: None,
                        bilingual_clause_idx: None,
                        chunk,
                    })?;
                    first = false;
                    Ok(())
                });
                let end = if result.is_ok() && !first {
                    PlayItem::ClauseEnd { heard_label, bilingual_clause_idx: None }
                } else {
                    PlayItem::SilentTextClause { text: String::new(), bilingual_clause_idx: None }
                };
                if producer.send(end).is_err() {
                    break;
                }
            }
            crate::engines::timing::mark(turn, "tts_follow_stopped", "");
        });
    }

    /// Mark that the main beat finished and we are pausing before delivering `follow_beat`.
    /// When voiced audio for beat 1 is still playing, waits for beat 1 playback to drain (or cancel)
    /// before entering the beat gap, emitting `AiSpeaking: false`, and pre-synthesizing beat 2 in background.
    pub fn open_beat_gap(&self, turn_id: i64) -> bool {
        let mut flushed = Vec::new();
        let mut wait_barrier: Option<(mpsc::Receiver<bool>, Arc<AtomicBool>, Arc<AtomicBool>)> = None;
        {
            let mut guard = self.current.lock();
            if guard.as_ref().is_none_or(|cur| {
                cur.turn_id != turn_id || cur.follow_beat.is_none() || cur.stream_ended
                    || cur.audio_done.load(Ordering::Acquire) || cur.cancel.load(Ordering::Acquire)
            }) {
                return false;
            }
            if let Some(ref mut cur) = *guard {
                if cur.turn_id == turn_id && cur.follow_beat.is_some() {
                    cur.first_beat_text = cur.text.clone();
                    if cur.voiced {
                        if cur.bilingual_direct {
                            cur.bilingual_direct = false;
                            cur.bilingual_sync.mark_voice_closed();
                        }
                        for raw_s in cur.splitter.flush() {
                            let cleaned = clean_tts_text(&raw_s);
                            if cleaned.chars().any(is_meaningful_char) {
                                let display = if cur.pending_display_prefix.is_empty() {
                                    raw_s
                                } else {
                                    format!("{}{raw_s}", std::mem::take(&mut cur.pending_display_prefix))
                                };
                                flushed.push(cleaned.clone());
                                cur.enqueued_clauses += 1;
                                enqueue_tts_clause(cur.sent_tx.as_ref(), display, cleaned);
                            } else {
                                cur.pending_display_prefix.push_str(&raw_s);
                            }
                        }
                        if cur.enqueued_clauses > 0 && !cur.audio_done.load(Ordering::Acquire) {
                            if let Some(ref tx) = cur.sent_tx {
                                let (b_tx, b_rx) = mpsc::channel();
                                if tx.send(Some(SynthClause::BeatBarrier(b_tx))).is_ok() {
                                    wait_barrier = Some((
                                        b_rx,
                                        Arc::clone(&cur.cancel),
                                        Arc::clone(&cur.audio_done),
                                    ));
                                }
                            }
                        }
                    }
                    if wait_barrier.is_none() {
                        cur.in_beat_gap.store(true, Ordering::SeqCst);
                        self.bus.post(Topic::AiSpeaking, json!({"turn_id": turn_id, "speaking": false}));
                        self.start_follow_beat_presynth_locked(cur, &mut flushed);
                    }
                }
            }
        }
        if !flushed.is_empty() {
            self.dispatched_tts_clauses.lock().extend(flushed);
        }
        if let Some((b_rx, cancel, audio_done)) = wait_barrier {
            loop {
                if cancel.load(Ordering::Relaxed) || audio_done.load(Ordering::Acquire) {
                    return false;
                }
                match b_rx.recv_timeout(std::time::Duration::from_millis(20)) {
                    Ok(true) => break,
                    Ok(false) | Err(mpsc::RecvTimeoutError::Disconnected) => return false,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                }
            }
            if !cancel.load(Ordering::Relaxed) {
                let mut presynth_dispatched = Vec::new();
                {
                    let mut guard = self.current.lock();
                    if let Some(ref mut cur) = *guard {
                        if cur.turn_id == turn_id && !cur.cancel.load(Ordering::Relaxed) {
                            cur.in_beat_gap.store(true, Ordering::SeqCst);
                            self.bus.post(Topic::AiSpeaking, json!({"turn_id": turn_id, "speaking": false}));
                            self.start_follow_beat_presynth_locked(cur, &mut presynth_dispatched);
                        }
                    }
                }
                if !presynth_dispatched.is_empty() {
                    self.dispatched_tts_clauses.lock().extend(presynth_dispatched);
                }
            }
            if cancel.load(Ordering::Acquire) {
                return false;
            }
        }
        true
    }

    /// Exit the beat gap and prepare the utterance handle to speak and display the second beat
    /// without letting the first beat overwrite the second beat's final subtitle.
    pub fn begin_follow_beat(&self, turn_id: i64, pause_ms: u64) {
        let mut guard = self.current.lock();
        if let Some(ref mut cur) = *guard {
            if cur.turn_id == turn_id
                && !cur.stream_ended
                && !cur.audio_done.load(Ordering::Acquire)
            {
                if cur.first_beat_text.is_empty() {
                    cur.first_beat_text = cur.text.clone();
                }
                cur.in_beat_gap.store(false, Ordering::SeqCst);
                cur.follow_beat_active = true;
                cur.follow_beat_pause_ms = pause_ms;
                cur.text.clear();
                cur.pending_display_prefix.clear();
                let split_lang = cur.tts_opts.lock().text_lang.clone();
                cur.splitter = StreamingSplitter::for_lang(&split_lang);
                if cur.voiced {
                    if let Some(ref tx) = cur.sent_tx {
                        let _ = tx.send(Some(SynthClause::BeginFollowBeat { pause_ms }));
                    }
                    if cur.follow_beat_pre_synth.is_some() {
                        self.bus.post(Topic::AiSpeaking, json!({"turn_id": turn_id, "speaking": true}));
                    }
                }
            }
        }
    }

    /// Deliver `follow_beat` beat 2 after `pause_ms` completes without interruption.
    /// Uses pre-synthesized audio buffer when available, or emits quiet text-only when beat 2 has no audio.
    pub fn deliver_follow_beat(&self, turn: &Turn, tail: &str) {
        let Some(pre) = ({
            let mut guard = self.current.lock();
            let Some(ref mut cur) = *guard else {
                return;
            };
            if cur.turn_id != turn.id || cur.stream_ended {
                return;
            }
            if !cur.voiced || self.tts.is_none() {
                drop(guard);
                self.text(turn, tail);
                return;
            }
            cur.text = if tail.is_empty() {
                cur.follow_beat.as_ref().map(|(_, text, _)| text.clone()).unwrap_or_default()
            } else {
                tail.to_string()
            };
            cur.follow_beat_pre_synth.take()
        }) else {
            // Bilingual anomaly where beat 2 lacked valid `voice`: quiet text-only without touching Zonos3.
            let mut guard = self.current.lock();
            if let Some(ref mut cur) = *guard {
                if cur.turn_id == turn.id && !cur.stream_ended && cur.voiced {
                    let pause_ms = cur.follow_beat_pause_ms;
                    cur.playback.lock().beat(true, "text");
                    let payload = json!({
                        "turn_id": turn.id,
                        "text": tail,
                        "delta": tail,
                        "final": false,
                        "proactive": cur.proactive,
                        "voiced": false,
                        "show_subtitle": cur.show_subtitle.load(Ordering::Relaxed),
                        "emotion": cur.emotion,
                        "source": cur.channel,
                        "session": cur.session,
                        "character": cur.character,
                        "follow_beat": true,
                        "pause_ms": pause_ms,
                    });
                    if self.emit_bus_replies.load(Ordering::Acquire) {
                        self.bus.post(Topic::Reply, payload);
                    }
                }
            }
            return;
        };
        let mut fail_notify = PlaybackNotify::default();
        {
            let mut guard = self.current.lock();
            if let Some(ref mut cur) = *guard {
                if cur.turn_id == turn.id && !cur.stream_ended {
                    if let Some(ref tx) = cur.sent_tx {
                        if tx.send(Some(SynthClause::PreSynthedFollowBeat(pre))).is_ok() {
                            cur.enqueued_clauses += 1;
                        } else {
                            fail_notify = cur.playback.lock().finish_with_notify("failed");
                        }
                    }
                }
            }
        }
        fail_notify.dispatch();
    }

    /// Returns the exact spoken text prefix actually played out to the audio sink for `turn_id`
    /// (works both during active playback and immediately after barge-in cancellation or completion).
    pub fn heard(&self, turn_id: i64) -> String {
        self.heard_and_unspoken(turn_id).0
    }

    /// Returns `(spoken_prefix, unspoken_remainder)` actually heard by the user for `turn_id`.
    pub fn heard_and_unspoken(&self, turn_id: i64) -> (String, String) {
        {
            let guard = self.current.lock();
            if let Some(ref cur) = *guard {
                if turn_id == 0 || cur.turn_id == turn_id {
                    let heard = cur.heard.lock().clone();
                    let original_tail = cur
                        .follow_beat
                        .as_ref()
                        .and_then(|(_, _, voice)| voice.as_deref())
                        .unwrap_or_default();
                    return if cur.voiced && !cur.raw_voice_text.is_empty() {
                        let planned = join_beats(
                            &clean_tts_text(&cur.raw_voice_text),
                            &clean_tts_text(original_tail),
                        );
                        split_spoken_unspoken(&planned, &heard)
                    } else {
                        split_spoken_unspoken(&cur.full_planned_text(), &heard)
                    };
                }
            }
        }
        let cache = self.last_heard.lock();
        if turn_id == 0 {
            if let Some((_, spoken, unspoken)) = cache.back() {
                return (spoken.clone(), unspoken.clone());
            }
        } else if let Some((_, spoken, unspoken)) = cache.iter().rev().find(|(id, _, _)| *id == turn_id) {
            return (spoken.clone(), unspoken.clone());
        }
        (String::new(), String::new())
    }

    fn record_heard_snapshot(&self, turn_id: i64, spoken: String, unspoken: String) {
        Self::push_heard_snapshot(&self.last_heard, turn_id, spoken, unspoken);
    }

    fn push_heard_snapshot(
        cache: &Mutex<VecDeque<(i64, String, String)>>,
        turn_id: i64,
        spoken: String,
        unspoken: String,
    ) {
        let mut guard = cache.lock();
        guard.retain(|(id, _, _)| *id != turn_id);
        if guard.len() >= 8 {
            guard.pop_front();
        }
        guard.push_back((turn_id, spoken, unspoken));
    }

    /// Record a sentence as actually heard by the user (for accurate held-back splitting on barge-in).
    pub fn mark_sentence_heard(&self, turn_id: i64, sentence: &str) {
        let guard = self.current.lock();
        if let Some(ref cur) = *guard {
            if cur.turn_id == turn_id && !sentence.trim().is_empty() {
                cur.heard.lock().push(sentence.trim().to_string());
            }
        }
    }

    /// Interrupt only if currently paused inside a `follow_beat` gap; returns held-back info if interrupted.
    pub fn interrupt_beat_gap(&self) -> Option<InterruptedUtterance> {
        self.take_interrupted(None, None, true).1
    }

    /// Interrupt active main reply and reflex backchannel; returns held-back summary if any words went unspoken.
    pub fn interrupt_with_held_back(&self) -> Option<InterruptedUtterance> {
        self.interrupt_backchannel();
        self.take_interrupted(None, None, false).1
    }

    pub fn interrupt_turn(&self, id: i64) -> Option<InterruptedUtterance> {
        self.take_interrupted(Some(id), None, false).1
    }

    pub fn cancel_queued(&self, id: i64, channel: &str, session: &str) -> bool {
        self.take_interrupted(Some(id), Some((channel, session)), false).0
    }

    fn take_interrupted(
        &self,
        turn: Option<i64>,
        route: Option<(&str, &str)>,
        gap_only: bool,
    ) -> (bool, Option<InterruptedUtterance>) {
        let current = {
            let mut current = self.current.lock();
            if gap_only && current.as_ref().is_none_or(|cur| {
                cur.audio_done.load(Ordering::Acquire) || !cur.in_beat_gap.load(Ordering::SeqCst)
            }) {
                return (false, None);
            }
            if turn.is_some_and(|id| current.as_ref().is_none_or(|c| c.turn_id != id)) {
                return (false, None);
            }
            if let Some((channel, session)) = route {
                if current.as_ref().is_none_or(|cur| {
                    cur.channel != channel || cur.session != session || !cur.voiced
                        || !cur.stream_ended || cur.audio_done.load(Ordering::Acquire)
                        || cur.playback.lock().result.is_some()
                }) {
                    return (false, None);
                }
            }
            current.take().map(|cur| {
                cur.cancel.store(true, Ordering::SeqCst);
                cur.wake_cancel.send_replace(());
                let was_done = cur.audio_done.swap(true, Ordering::SeqCst);
                let notify = if !was_done {
                    self.last_cancelled.store(cur.turn_id, Ordering::Release);
                    crate::engines::timing::mark(cur.turn_id, "cancel", "");
                    let n = cur.playback.lock().finish_with_notify("cancelled");
                    self.sink.cancel_turn(cur.turn_id);
                    n
                } else {
                    PlaybackNotify::default()
                };
                // Removal and stop belong to the same output; a late cancel after unlock must not stop the next turn.
                self.sink.stop();
                self.aec_ring.lock().clear_source(AecRefSource::VoicePlayback);
                (cur, was_done, notify)
            })
        };
        let interrupted_id = current.as_ref().map(|(cur, _, _)| cur.turn_id);
        let interrupted = if let Some((mut cur, was_done, notify)) = current {
            notify.dispatch();
            cur.bilingual_sync.mark_aborted();
            cur.follow_beat_pre_synth.take();
            if !was_done {
                self.turn_audio_cache.entries.lock().retain(|r| r.turn != cur.turn_id);
                crate::engines::timing::mark(cur.turn_id, "cancel_return", "");
            }
            if let Some(tx) = cur.sent_tx.take() {
                let _ = tx.send(None);
            }
            let was_in_gap = cur.in_beat_gap.swap(false, Ordering::SeqCst);
            if !was_done {
                let heard = cur.heard.lock().clone();
                let original_tail = cur.follow_beat.as_ref()
                    .and_then(|(_, _, voice)| voice.as_deref()).unwrap_or_default();
                let (spoken, unspoken) = if was_in_gap {
                    let tail = cur.follow_beat.as_ref().map(|(_, t, _)| t.trim()).unwrap_or_default();
                    if tail.is_empty() && !original_tail.is_empty() {
                        (cur.raw_voice_text.trim().to_owned(), original_tail.trim().to_owned())
                    } else {
                        (cur.text.trim().to_owned(), tail.to_owned())
                    }
                } else if cur.voiced && !cur.raw_voice_text.is_empty() {
                    // ClauseEnd records the spoken language, independently of subtitle timing.
                    let planned = join_beats(&clean_tts_text(&cur.raw_voice_text), &clean_tts_text(original_tail));
                    split_spoken_unspoken(&planned, &heard)
                } else {
                    split_spoken_unspoken(&cur.full_planned_text(), &heard)
                };
                self.record_heard_snapshot(cur.turn_id, spoken.clone(), unspoken.clone());
                if self.emit_bus_replies.load(Ordering::Acquire) {
                    self.bus.post(
                        Topic::ReplyCancel,
                        json!({
                            "turn_id": cur.turn_id,
                            "source": cur.channel,
                            "session": cur.session,
                        }),
                    );
                }
                if !unspoken.is_empty() {
                    Some(InterruptedUtterance {
                        turn_id: cur.turn_id,
                        spoken,
                        unspoken,
                        channel: cur.channel,
                        session: cur.session,
                        follow_beat: was_in_gap || cur.follow_beat.is_some(),
                    })
                } else {
                    None
                }
            } else {
                let heard = cur.heard.lock().clone();
                let (spoken, unspoken) = split_spoken_unspoken(&cur.full_planned_text(), &heard);
                self.record_heard_snapshot(cur.turn_id, spoken, unspoken);
                None
            }
        } else {
            None
        };

        // Always clear soft-ducking and ZONOS3 cross-clause bridge tail on interrupt/switch,
        // even when no active utterance handle was present.
        self.backchannel_duck.store(false, Ordering::Release);
        self.clear_tts_bridge_tail();
        if let Some(id) = interrupted_id {
            self.voice_sidechain.clear();
            self.bus.post(Topic::AiSpeaking, json!({"turn_id": id, "speaking": false}));
        }

        if let Some(ref info) = interrupted {
            if let Some(cb) = self.on_held_back.lock().clone() {
                cb(info);
            }
        }
        (interrupted_id.is_some(), interrupted)
    }

    pub fn interrupt(&self) {
        let _ = self.interrupt_with_held_back();
    }

    fn spawn_workers(&self, args: WorkerSpawnArgs) -> Sender<Option<SynthClause>> {
        let WorkerSpawnArgs {
            meta,
            playback,
            wake_cancel,
            tts_opts,
            cancel,
            heard,
            audio_done,
            bilingual_sync,
        } = args;
        let (sent_tx, sent_rx) = mpsc::channel::<Option<SynthClause>>();
        // 2-slot pipelined channel overlaps lookahead synthesis of sentence N+1 with playback of N
        let (mut pcm_tx, mut pcm_rx) = AudioProducer::pipe(&self.rt_handle, &cancel, &wake_cancel);

        let tts_opt = self.tts.clone();
        let ref_path = self.effective_ref_audio_path();
        let voice_dir = self.voice_dir();
        let project_root = self.project_root.lock().clone();
        let cue_cache_syn = Arc::clone(&self.cue_cache);
        let bus_syn = self.bus.clone();
        let turn = meta.turn_id;
        let emotion_syn = meta.emotion.clone();
        let cancel_syn = Arc::clone(&cancel);

        let synth_lease = self.service_lease();
        let play_lease = self.service_lease();
        let synth_spawned = std::thread::Builder::new().name("tts-synth".into()).spawn(move || -> anyhow::Result<()> {
            let _lease = synth_lease;
            // The existing synthesis worker can prime the reference codec
            // while the brain generates the first clause and voice_kana.
            // No text, sampling state or turn controls are committed here.
            if let Some(tts) = &tts_opt {
                let initial = tts_opts.lock().clone();
                if let Err(err) = tts.prepare_voice(&ref_path, &initial, &cancel_syn) {
                    if !cancel_syn.load(Ordering::Acquire) {
                        tracing::debug!(turn, %err, "voice reference not prepared");
                    }
                } else {
                    crate::engines::timing::mark(turn, "tts_reference_ready", "");
                }
            }
            let mut masked_first_clause = false;
            while let Ok(Some(item)) = sent_rx.recv() {
                if cancel_syn.load(Ordering::Relaxed) {
                    break;
                }
                let (display_clause, heard_label, cleaned, bilingual_clause_idx, text_normalization) = match item {
                    SynthClause::Raw { display, cleaned } => {
                        let c = clean_tts_text(&cleaned);
                        if !c.chars().any(is_meaningful_char) {
                            if !display.is_empty() {
                                pcm_tx.send(PlayItem::SilentTextClause {
                                    text: display,
                                    bilingual_clause_idx: None,
                                })?;
                            }
                            continue;
                        }
                        (display, cleaned, c, None, true)
                    }
                    SynthClause::Direct { display, tts_text, heard_label, bilingual_clause_idx, text_normalization } => {
                        let c = clean_tts_text(&tts_text);
                        if !c.chars().any(is_meaningful_char) {
                            if !display.is_empty() || bilingual_clause_idx.is_some() {
                                pcm_tx.send(PlayItem::SilentTextClause {
                                    text: display,
                                    bilingual_clause_idx,
                                })?;
                            }
                            continue;
                        }
                        (display, heard_label, c, bilingual_clause_idx, text_normalization)
                    }
                    SynthClause::PreSynthedFollowBeat(mut pre) => {
                        let mut display = Some(pre.display);
                        while let Some(mut item) = pre.audio.blocking_recv() {
                            match &mut item {
                                PlayItem::Chunk { display_clause, .. } => *display_clause = display.take(),
                                PlayItem::SilentTextClause { text, .. } => {
                                    *text = display.take().unwrap_or_default();
                                    pre.remaining -= 1;
                                }
                                PlayItem::ClauseEnd { .. } => pre.remaining -= 1,
                                _ => unreachable!("unexpected prepared audio marker"),
                            }
                            pcm_tx.send(item)?;
                        }
                        if pre.remaining != 0 && !cancel_syn.load(Ordering::Acquire) {
                            pcm_tx.send(PlayItem::SilentTextClause {
                                text: display.unwrap_or_default(),
                                bilingual_clause_idx: None,
                            })?;
                        }
                        continue;
                    }
                    SynthClause::BeatBarrier(ack_tx) => {
                        pcm_tx.send(PlayItem::BeatBarrier(ack_tx))?;
                        continue;
                    }
                    SynthClause::BeginFollowBeat { pause_ms } => {
                        pcm_tx.send(PlayItem::BeginFollowBeat { pause_ms })?;
                        continue;
                    }
                    SynthClause::TurnEnd => {
                        pcm_tx.send(PlayItem::TurnEnd)?;
                        continue;
                    }
                };
                let mut opts = tts_opts.lock().clone();
                if opts.voice_dir.trim().is_empty() && !voice_dir.trim().is_empty() {
                    opts.voice_dir = voice_dir.clone();
                }
                apply_per_clause_text_normalization(&mut opts, text_normalization);
                let synth_input = if text_normalization {
                    apply_ja_tts_pronunciation_from_root(&cleaned, &opts.text_lang, project_root.as_deref())
                } else {
                    cleaned.clone()
                };
                if let Some(ref tts) = tts_opt {
                    // 300-380 ms pre-speech micro-vocal/foley latency masking during TTFA wait
                    // (strictly from real cached character clips, never white noise, cleanly crossfaded into chunk 0).
                    if !masked_first_clause && !cancel_syn.load(Ordering::Acquire) {
                        masked_first_clause = true;
                        if let Some(mask_chunk) = prepare_pre_speech_mask(&cue_cache_syn, &emotion_syn, 360) {
                            let _ = pcm_tx.send(PlayItem::PreSpeechMask(mask_chunk));
                        }
                    }
                    let mut first = true;
                    let mut sent_any = false;
                    let mut pending_clause_text = Some(display_clause);
                    let synth_ok = tts.stream_blocking(
                        &synth_input,
                        &ref_path,
                        &opts,
                        &cancel_syn,
                        |chunk| {
                            pcm_tx.send(PlayItem::Chunk {
                                is_new_clause: first,
                                display_clause: pending_clause_text.take(),
                                bilingual_clause_idx,
                                chunk,
                            })?;
                            first = false;
                            sent_any = true;
                            Ok(())
                        },
                    ).is_ok();
                    crate::engines::timing::mark(turn, "tts_clause_stopped", "");
                    if pcm_tx.tx.is_closed() {
                        break;
                    }
                    if synth_ok && sent_any && !cancel_syn.load(Ordering::Relaxed) {
                        pcm_tx.send(PlayItem::ClauseEnd { heard_label, bilingual_clause_idx })?;
                    } else if !cancel_syn.load(Ordering::Relaxed) {
                        tracing::error!(
                            turn_id = turn,
                            "TTS synthesis failed or yielded zero audio; surfacing explicit unavailability error (zero silent fallback)"
                        );
                        bus_syn.post(
                            Topic::Notify,
                            json!({
                                "kind": "tts_synthesis_error",
                                "turn_id": turn,
                                "reason": "zonos3_synthesis_failed",
                            }),
                        );
                    }
                } else if !cancel_syn.load(Ordering::Relaxed)
                    && (!display_clause.is_empty() || bilingual_clause_idx.is_some())
                {
                    pcm_tx.send(PlayItem::SilentTextClause {
                        text: display_clause,
                        bilingual_clause_idx,
                    })?;
                }
            }
            Ok(())
        });

        let sink = Arc::clone(&self.sink);
        let bus = self.bus.clone();
        let sleep_amb = self.sleep_ambience.lock().clone();
        let sidechain_play = Arc::clone(&self.voice_sidechain);
        let aec_ring_play = self.aec_ring.lock().clone();
        let on_done_play = self.on_done.lock().clone();
        let audio_done_play = Arc::clone(&audio_done);
        let receipt = playback.clone();
        let last_heard_play = Arc::clone(&self.last_heard);
        let turn_cache = Arc::clone(&self.turn_audio_cache);
        let bilingual_sync_play = Arc::clone(&bilingual_sync);
        let emit_bus_replies_play = Arc::clone(&self.emit_bus_replies);
        let backchannel_duck_play = Arc::clone(&self.backchannel_duck);
        let tts_rt_play = self.tts.as_ref().and_then(|t| t.runtime().cloned());
        let play_spawned = std::thread::Builder::new().name("tts-play".into()).spawn(move || {
            let _lease = play_lease;
            let done_guard = AudioDoneGuard(audio_done_play);
            let mut speech_guard = None;
            let duplex_spec = VoiceDuplexSpec::global();
            let spl_lock = HeadsetSplLock { limit_spl_db: 0.0, ..HeadsetSplLock::default() };
            let mut stitcher: Option<(u32, ContinuousStreamStitcher)> = None;
            let mut duck_env: Option<(u32, BackchannelDuckEnvelope)> = None;
            let mut frames = Vec::new();
            let mut clause_ok = true;
            let mut any_clause_failed = false;
            let mut any_played = false;
            let device_failed = std::cell::Cell::new(false);
            let report_failure = |message: &str| {
                if !device_failed.replace(true) {
                    bus.post(Topic::Notify, json!({"kind":"audio_error","message":message}));
                }
            };
            let mut cached_pcm: Vec<u8> = Vec::new();
            let mut cached_fmt: Option<(u32, u16)> = None;
            let mut cache_consistent = true;
            let mut bilingual_emitted_bytes: usize = 0;
            let mut current_bilingual_heard = String::new();
            let route = wife_mind::brain::TurnRoute::new(&meta.channel, &meta.session);
            let forwarded = std::cell::Cell::new(false);
            let mut no_receipt = false;
            let drain = || {
                let sent_remote = forwarded.replace(false);
                match sink.drain(meta.turn_id, &cancel) {
                    Delivery::Forwarded if !sent_remote => Delivery::Played,
                    Delivery::Failed => {
                        report_failure(wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoiceIncomplete).as_str());
                        Delivery::Failed
                    }
                    status => status,
                }
            };
            let first_in_beat = std::cell::Cell::new(1u8);
            let mut play = |chunk: &AudioChunk| {
                if !chunk.pcm.is_empty() {
                    sidechain_play.publish_pcm16(&chunk.pcm);
                }
                if cache_consistent && !chunk.pcm.is_empty() {
                    let fmt = (chunk.sample_rate, chunk.channels);
                    if *cached_fmt.get_or_insert(fmt) == fmt {
                        cached_pcm.extend_from_slice(&chunk.pcm);
                    } else {
                        cache_consistent = false;
                        cached_pcm.clear();
                    }
                }
                let submitted = (first_in_beat.get() != 0).then(crate::engines::timing::now).flatten();
                let mut delivery = sink.play_for(chunk, &cancel, meta.turn_id, &route);
                let needs_hotswap_recovery = match &delivery {
                    Ok(Delivery::Failed) => !cancel.load(Ordering::Acquire),
                    Err(err) => {
                        !cancel.load(Ordering::Acquire) && classify_audio_error(err).is_recoverable()
                    }
                    _ => false,
                };
                if needs_hotswap_recovery && sink.recover_device(&cancel) && !cancel.load(Ordering::Acquire) {
                    delivery = sink.play_for(chunk, &cancel, meta.turn_id, &route);
                }
                if first_in_beat.get() != 0 && matches!(&delivery, Ok(Delivery::Played | Delivery::Forwarded))
                {
                    let event = if first_in_beat.replace(0) == 1 { "first_pcm" } else { "second_pcm" };
                    let result =
                        if matches!(&delivery, Ok(Delivery::Played)) { "local" } else { "forwarded" };
                    let ack = if event == "first_pcm" { "first_pcm_ack" } else { "second_pcm_ack" };
                    crate::engines::timing::mark(meta.turn_id, ack, result);
                    crate::engines::timing::at(meta.turn_id, event, result, submitted);
                }
                match delivery {
                    Ok(Delivery::Played) => {
                        if !sink.feeds_aec_reference_internally()
                            && !chunk.pcm.is_empty()
                            && !cancel.load(Ordering::Acquire)
                        {
                            aec_ring_play.push_pcm16_le_bytes(
                                AecRefSource::VoicePlayback,
                                &chunk.pcm,
                                chunk.channels,
                                chunk.sample_rate,
                                aec_monotonic_us(),
                            );
                        }
                        true
                    }
                    Ok(Delivery::Forwarded) => {
                        forwarded.set(true);
                        true
                    }
                    Ok(Delivery::Skipped) => false,
                    Ok(Delivery::Failed) => {
                        report_failure(wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcVoicePlayFailed).as_str());
                        false
                    }
                    Err(err) => {
                        report_failure(&err.to_string());
                        false
                    }
                }
            };
            let mut turn_ended = false;
            let mut deferred_heard = Vec::new();
            let mut released_text = String::new();
            let mut pending_display: Option<String> = None;
            let mut follow_beat_active = false;
            let mut follow_beat_pause_ms = 0u64;
            let mut delivered_tail = String::new();
            let mut tail_drained = false;

            let emit_delta = |released: &mut String, delta: &str, fb_active: bool, fb_pause: u64| {
                if delta.is_empty() {
                    return;
                }
                released.push_str(delta);
                let payload = build_reply_payload(
                    &meta,
                    ReplyPayloadFlags {
                        text: released.trim(),
                        delta: Some(delta),
                        is_final: false,
                        follow_beat_active: fb_active,
                        follow_beat_pause_ms: fb_pause,
                    },
                );
                // Emit subtitle synchronously before handing audio to sink, routed by that audio's own turn.
                if emit_bus_replies_play.load(Ordering::Acquire) {
                    bus.emit(Topic::Reply, payload);
                }
            };

            while let Some(item) = pcm_rx.blocking_recv() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let (is_new_clause, display_clause, bilingual_clause_idx, chunk) = match item {
                    PlayItem::PreSpeechMask(mask_chunk) => {
                        if !cancel.load(Ordering::Relaxed)
                            && mask_chunk.channels == 2
                            && mask_chunk.pcm.len() >= 4
                        {
                            let sr = mask_chunk.sample_rate.max(8000);
                            if stitcher.as_ref().is_none_or(|(prev_sr, _)| *prev_sr != sr) {
                                stitcher = Some((
                                    sr,
                                    ContinuousStreamStitcher::new(
                                        sr,
                                        duplex_spec.cross_clause_crossfade_ms,
                                        HeadsetSplLock { limit_spl_db: 0.0, ..HeadsetSplLock::default() },
                                    ),
                                ));
                            }
                            pcm16le_to_stereo_f32(&mask_chunk.pcm, &mut frames);
                            if let Some((_, ref mut st)) = stitcher {
                                let stitched = st.push_chunk(&frames, true);
                                if !stitched.is_empty() && !cancel.load(Ordering::Relaxed) {
                                    let out_chunk = AudioChunk {
                                        pcm: stereo_f32_to_pcm16(&stitched),
                                        sample_rate: sr,
                                        channels: 2,
                                        spatial: None,
                                        scene: None,
                                    };
                                    let mut mask_res =
                                        sink.play_for(&out_chunk, &cancel, meta.turn_id, &route);
                                    let mask_needs_recovery = match &mask_res {
                                        Ok(Delivery::Failed) => !cancel.load(Ordering::Acquire),
                                        Err(err) => {
                                            !cancel.load(Ordering::Acquire)
                                                && classify_audio_error(err).is_recoverable()
                                        }
                                        _ => false,
                                    };
                                    if mask_needs_recovery
                                        && sink.recover_device(&cancel)
                                        && !cancel.load(Ordering::Acquire)
                                    {
                                        mask_res = sink.play_for(
                                            &out_chunk,
                                            &cancel,
                                            meta.turn_id,
                                            &route,
                                        );
                                    }
                                    if matches!(mask_res, Ok(Delivery::Played))
                                        && !sink.feeds_aec_reference_internally()
                                        && !cancel.load(Ordering::Acquire)
                                    {
                                        aec_ring_play.push_pcm16_le_bytes(
                                            AecRefSource::VoicePlayback,
                                            &out_chunk.pcm,
                                            out_chunk.channels,
                                            out_chunk.sample_rate,
                                            aec_monotonic_us(),
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    PlayItem::Chunk { is_new_clause, display_clause, bilingual_clause_idx, chunk } => {
                        (is_new_clause, display_clause, bilingual_clause_idx, chunk)
                    }
                    PlayItem::SilentTextClause { text, bilingual_clause_idx } => {
                        if !cancel.load(Ordering::Relaxed) {
                            if let Some(prev) = pending_display.take() {
                                emit_delta(
                                    &mut released_text,
                                    &prev,
                                    follow_beat_active,
                                    follow_beat_pause_ms,
                                );
                            }
                            let resolved = if let Some(idx) = bilingual_clause_idx {
                                bilingual_sync_play
                                    .try_delta_for_clause(idx, &mut bilingual_emitted_bytes, &cancel)
                                    .unwrap_or_default()
                            } else {
                                text
                            };
                            emit_delta(
                                &mut released_text,
                                &resolved,
                                follow_beat_active,
                                follow_beat_pause_ms,
                            );
                        }
                        any_clause_failed = true;
                        continue;
                    }
                    PlayItem::ClauseEnd { heard_label, bilingual_clause_idx } => {
                        // Route B: advance heard progress from played original-voice clauses, decoupled from subtitle latency.
                        let label = if !heard_label.is_empty() {
                            heard_label
                        } else if bilingual_clause_idx.is_some() {
                            std::mem::take(&mut current_bilingual_heard)
                        } else {
                            String::new()
                        };
                        if clause_ok && !cancel.load(Ordering::Relaxed) && !label.is_empty() {
                            if follow_beat_active {
                                delivered_tail.push_str(&label);
                            }
                            if forwarded.get() {
                                deferred_heard.push(label);
                            } else {
                                heard.lock().push(label);
                            }
                        }
                        // Seal clause synchronously before next PCM chunk so mobile bridge encodes per clause while keeping full archive.
                        bus.emit(
                            Topic::ReplyClauseEnd,
                            json!({
                                "turn_id": meta.turn_id, "source": meta.channel, "session": meta.session,
                                "text": released_text.trim(), "ok": clause_ok,
                            }),
                        );
                        clause_ok = true;
                        continue;
                    }
                    PlayItem::TurnEnd => {
                        turn_ended = true;
                        continue;
                    }
                    PlayItem::BeginFollowBeat { pause_ms } => {
                        first_in_beat.set(2);
                        released_text.clear();
                        pending_display = None;
                        follow_beat_active = true;
                        follow_beat_pause_ms = pause_ms;
                        continue;
                    }
                    PlayItem::BeatBarrier(ack_tx) => {
                        if !cancel.load(Ordering::Relaxed) {
                            if let Some(prev) = pending_display.take() {
                                emit_delta(
                                    &mut released_text,
                                    &prev,
                                    follow_beat_active,
                                    follow_beat_pause_ms,
                                );
                            }
                            if let Some((sr, mut st)) = stitcher.take() {
                                let tail = st.flush();
                                if !tail.is_empty() {
                                    let tail_chunk = AudioChunk {
                                        pcm: stereo_f32_to_pcm16(&tail),
                                        sample_rate: sr,
                                        channels: 2,
                                        spatial: None,
                                        scene: None,
                                    };
                                    if play(&tail_chunk) {
                                        any_played = true;
                                    } else {
                                        clause_ok = false;
                                        any_clause_failed = true;
                                    }
                                }
                            }
                        }
                        // Per-beat drain ends only this beat's PCM stream; call speaking state closes on turn-level ReplyAudioDone.
                        let ok = match drain() {
                            Delivery::Failed | Delivery::Skipped => {
                                any_clause_failed = true;
                                false
                            }
                            Delivery::Forwarded => {
                                no_receipt = true;
                                true
                            }
                            Delivery::Played => true,
                        };
                        speech_guard = None;
                        sidechain_play.clear();
                        let delivered =
                            ok && any_played && !any_clause_failed && !cancel.load(Ordering::Acquire);
                        let first = if !delivered {
                            "failed"
                        } else if no_receipt {
                            "forwarded"
                        } else {
                            "full"
                        };
                        if first == "full" {
                            heard.lock().append(&mut deferred_heard);
                        } else {
                            deferred_heard.clear();
                        }
                        receipt.lock().beat(false, first);
                        crate::engines::timing::mark(meta.turn_id, "first_end", first);
                        let _ = ack_tx.send(delivered);
                        continue;
                    }
                };
                if is_new_clause {
                    clause_ok = true;
                    current_bilingual_heard.clear();
                    if let Some(idx) = bilingual_clause_idx {
                        let Some(delta) = bilingual_sync_play.try_delta_for_clause(
                            idx,
                            &mut bilingual_emitted_bytes,
                            &cancel,
                        ) else {
                            break;
                        };
                        if !delta.is_empty() {
                            current_bilingual_heard = delta.trim().to_string();
                            match pending_display {
                                Some(ref mut prev) => prev.push_str(&delta),
                                None => pending_display = Some(delta),
                            }
                        }
                    }
                }
                if let Some(d) = display_clause {
                    if bilingual_clause_idx.is_none() && !d.is_empty() {
                        match pending_display {
                            Some(ref mut prev) => prev.push_str(&d),
                            None => pending_display = Some(d),
                        }
                    }
                }
                if speech_guard.is_none() {
                    speech_guard = sleep_amb.as_ref().map(|sa| sa.begin_speech());
                }
                let voice_share = speech_guard.as_ref().map(|g| g.voice_share).unwrap_or(1.0);
                let play_chunk = if chunk.channels == 2 && chunk.pcm.len() >= 4 {
                    let sr = chunk.sample_rate.max(8000);
                    let st = match stitcher {
                        Some((prev_sr, ref mut s)) if prev_sr == sr => s,
                        _ => {
                            if let Some((prev_sr, mut prev_s)) = stitcher.take() {
                                let tail = prev_s.flush();
                                if !tail.is_empty() && !cancel.load(Ordering::Relaxed) {
                                    let tail_chunk = AudioChunk {
                                        pcm: stereo_f32_to_pcm16(&tail),
                                        sample_rate: prev_sr,
                                        channels: 2,
                                        spatial: None,
                                        scene: None,
                                    };
                                    if play(&tail_chunk) {
                                        any_played = true;
                                    } else {
                                        clause_ok = false;
                                        any_clause_failed = true;
                                    }
                                }
                            }
                            stitcher = Some((
                                sr,
                                ContinuousStreamStitcher::new(
                                    sr,
                                    duplex_spec.cross_clause_crossfade_ms,
                                    HeadsetSplLock { limit_spl_db: 0.0, ..HeadsetSplLock::default() },
                                ),
                            ));
                            &mut stitcher.as_mut().unwrap().1
                        }
                    };
                    pcm16le_to_stereo_f32(&chunk.pcm, &mut frames);
                    if (voice_share - 1.0).abs() > 1e-6 {
                        let g = voice_share as f32;
                        for f in &mut frames {
                            f[0] *= g;
                            f[1] *= g;
                        }
                    }
                    let duck_active = backchannel_duck_play.load(Ordering::Acquire);
                    let env = match duck_env {
                        Some((prev_sr, ref mut e)) if prev_sr == sr => e,
                        _ => {
                            duck_env = Some((sr, BackchannelDuckEnvelope::new(sr, duplex_spec)));
                            &mut duck_env.as_mut().unwrap().1
                        }
                    };
                    env.apply_stereo(&mut frames, duck_active);
                    let stitched = st.push_chunk(&frames, is_new_clause);
                    if stitched.is_empty() {
                        continue;
                    }
                    let mut chunk = chunk;
                    write_stereo_pcm16(&stitched, &mut chunk.pcm);
                    chunk.sample_rate = sr;
                    chunk
                } else if chunk.channels == 1 && chunk.pcm.len() >= 2 {
                    let sr = chunk.sample_rate.max(8000);
                    let duck_active = backchannel_duck_play.load(Ordering::Acquire);
                    let env = match duck_env {
                        Some((prev_sr, ref mut e)) if prev_sr == sr => e,
                        _ => {
                            duck_env = Some((sr, BackchannelDuckEnvelope::new(sr, duplex_spec)));
                            &mut duck_env.as_mut().unwrap().1
                        }
                    };
                    let mut mono_f64: Vec<f64> = chunk
                        .pcm
                        .chunks_exact(2)
                        .map(|b| (i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0) * voice_share)
                        .collect();
                    env.apply_mono(&mut mono_f64, duck_active);
                    let stereo_f64: Vec<[f64; 2]> = mono_f64.into_iter().map(|v| [v, v]).collect();
                    let locked = spl_lock.apply(&stereo_f64, sr);
                    let mono_bytes: Vec<u8> = locked
                        .iter()
                        .flat_map(|f| {
                            let s = (f[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                            s.to_le_bytes()
                        })
                        .collect();
                    AudioChunk {
                        pcm: mono_bytes,
                        sample_rate: sr,
                        channels: 1,
                        spatial: chunk.spatial,
                        scene: chunk.scene,
                    }
                } else {
                    chunk
                };
                // A/V sync core: release the clause subtitle at the instant its first audio chunk enters AudioSink.
                if let Some(delta) = pending_display.take() {
                    emit_delta(&mut released_text, &delta, follow_beat_active, follow_beat_pause_ms);
                }
                if play(&play_chunk) {
                    any_played = true;
                } else {
                    clause_ok = false;
                    any_clause_failed = true;
                }
            }
            if !cancel.load(Ordering::Relaxed) {
                if let Some(delta) = pending_display.take() {
                    emit_delta(&mut released_text, &delta, follow_beat_active, follow_beat_pause_ms);
                }
                if let Some((sr, mut st)) = stitcher.take() {
                    let tail = st.flush();
                    if !tail.is_empty() {
                        let tail_chunk = AudioChunk {
                            pcm: stereo_f32_to_pcm16(&tail),
                            sample_rate: sr,
                            channels: 2,
                            spatial: None,
                            scene: None,
                        };
                        if play(&tail_chunk) {
                            any_played = true;
                        } else {
                            any_clause_failed = true;
                        }
                    }
                }
                if forwarded.get() || any_played {
                    if turn_ended {
                        sink.finish_turn(meta.turn_id, true);
                    }
                    match drain() {
                        Delivery::Failed | Delivery::Skipped => any_clause_failed = true,
                        Delivery::Forwarded => no_receipt = true,
                        Delivery::Played => tail_drained = follow_beat_active,
                    }
                }
            }
            if cancel.load(Ordering::Acquire) && forwarded.get() {
                let _ = drain();
            }
            let result = if cancel.load(Ordering::Acquire) {
                if any_played {
                    "partial"
                } else {
                    "cancelled"
                }
            } else if !any_played || (device_failed.get() && !follow_beat_active) {
                "failed"
            } else if any_clause_failed {
                "partial"
            } else if no_receipt {
                "forwarded"
            } else {
                "full"
            };
            if result == "full" {
                heard.lock().append(&mut deferred_heard);
            }
            if turn_ended {
                let spoken_final = heard
                    .lock()
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("");
                Self::push_heard_snapshot(&last_heard_play, meta.turn_id, spoken_final, String::new());
            }
            if turn_ended && !cancel.load(Ordering::Acquire) {
                let meta = meta.clone();
                let bus = bus.clone();
                let cancel = cancel.clone();
                let pcm = cached_fmt
                    .filter(|_| any_played && !any_clause_failed && cache_consistent && !cached_pcm.is_empty())
                    .map(|(sr, ch)| (cached_pcm, sr, ch));
                bilingual_sync_play.send_when_ready(move |reply| {
                    if cancel.load(Ordering::Acquire) {
                        return;
                    }
                    turn_cache.remember_voice(meta.turn_id, &reply);
                    if let Some(pcm) = pcm {
                        turn_cache.put(meta.turn_id, &reply.text, pcm);
                    }
                    if !reply.text.is_empty() {
                        // Beat 2 delta contains only beat 2 while final contains the full turn; do not take a prefix diff.
                        let remaining = if follow_beat_active {
                            ""
                        } else {
                            reply.text.strip_prefix(released_text.trim()).unwrap_or(&reply.text).trim()
                        };
                        let mut payload = build_reply_payload(
                            &meta,
                            ReplyPayloadFlags {
                                text: &reply.text,
                                delta: (!remaining.is_empty()).then_some(remaining),
                                is_final: true,
                                follow_beat_active,
                                follow_beat_pause_ms,
                            },
                        );
                        payload["subtitle_unavailable"] = json!(reply.subtitle_unavailable);
                        payload["voice_allowed"] = json!(turn_cache.entries.lock().iter().any(|r| r.turn == meta.turn_id));
                        if emit_bus_replies_play.load(Ordering::Acquire) {
                            bus.post(Topic::Reply, payload);
                        }
                    }
                    if let Some(cb) = on_done_play {
                        cb(meta.turn_id, &reply.text, result);
                    }
                });
            }
            let notify = {
                let mut delivery = receipt.lock();
                if result == "partial" && tail_drained && !delivered_tail.is_empty()
                    && !cancel.load(Ordering::Acquire) && !device_failed.get() && !no_receipt
                {
                    delivery.delivered_tail = Some(delivered_tail);
                }
                delivery.finish_with_notify(result)
            };
            notify.dispatch();
            crate::engines::timing::mark(meta.turn_id, "output_end", result);
            backchannel_duck_play.store(false, Ordering::Release);
            if let Some(ref rt) = tts_rt_play {
                rt.clear_bridge_tail();
            }
            sidechain_play.clear();
            drop(speech_guard);
            drop(done_guard);
            bus.post(Topic::AiSpeaking, json!({"turn_id": meta.turn_id, "speaking": false}));
            bus.post(
                Topic::ReplyAudioDone,
                json!({
                    "turn_id": meta.turn_id,
                    "done": true,
                    "played": result == "full", "audio_status": result,
                    "source": meta.channel,
                    "session": meta.session,
                }),
            );
        });

        if synth_spawned.is_err() || play_spawned.is_err() {
            let notify = playback.lock().finish_with_notify("failed");
            notify.dispatch();
            audio_done.store(true, Ordering::SeqCst);
        }

        sent_tx
    }
}

fn apply_per_clause_text_normalization(opts: &mut TtsOptions, enabled: bool) {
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
fn char_needs_kana_guard(c: char) -> bool {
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
fn strip_streamed_prefix_from_kana<'a>(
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
fn partition_heard_labels(orig: &str, synth_clauses: &[String]) -> Vec<String> {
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

fn pcm16le_to_stereo_f32(pcm: &[u8], frames: &mut Vec<[f32; 2]>) {
    frames.clear();
    frames.extend(pcm.chunks_exact(4).map(|b| {
        let l = i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0;
        let r = i16::from_le_bytes([b[2], b[3]]) as f32 / 32768.0;
        [l, r]
    }));
}

/// Prepare a 300-380 ms pre-speech micro-vocal/foley latency mask from real pre-cached character clips.
/// Returns `None` when no real clip is cached (never synthesizes white noise).
pub(crate) fn prepare_pre_speech_mask(
    cue_cache: &CueAudioCache,
    emotion: &str,
    max_ms: u32,
) -> Option<AudioChunk> {
    let mut chunk = cue_cache
        .get("think_hold", emotion)
        .or_else(|| cue_cache.get("listen_ack", emotion))?;
    if chunk.channels != 2 || chunk.pcm.len() < 4 {
        return None;
    }
    let sr = chunk.sample_rate.max(8000);
    let max_frames = ((sr as u64 * max_ms.clamp(300, 400) as u64) / 1000) as usize;
    let max_bytes = max_frames * 4;
    if chunk.pcm.len() > max_bytes {
        chunk.pcm.truncate(max_bytes);
    }
    let total_frames = chunk.pcm.len() / 4;
    if total_frames < 32 {
        return None;
    }
    // Gentle 10 ms fade-in & 24 ms fade-out at -3 dB so the mask sits naturally behind speech onset.
    let fade_in = ((sr as usize * 10) / 1000).clamp(2, total_frames / 3);
    let fade_out = ((sr as usize * 24) / 1000).clamp(2, total_frames / 2);
    let base_gain = 0.72f64;
    for i in 0..total_frames {
        let mut g = base_gain;
        if i < fade_in {
            let u = i as f64 / (fade_in - 1) as f64;
            g *= (0.5 * std::f64::consts::PI * u).sin().powi(2);
        }
        if i + fade_out >= total_frames {
            let rem = total_frames - 1 - i;
            let u = rem as f64 / (fade_out - 1) as f64;
            g *= (0.5 * std::f64::consts::PI * u).sin().powi(2);
        }
        let off = i * 4;
        for c in 0..2 {
            let s = i16::from_le_bytes([chunk.pcm[off + c * 2], chunk.pcm[off + c * 2 + 1]]) as f64;
            let v = (s * g).round().clamp(-32768.0, 32767.0) as i16;
            let b = v.to_le_bytes();
            chunk.pcm[off + c * 2] = b[0];
            chunk.pcm[off + c * 2 + 1] = b[1];
        }
    }
    Some(chunk)
}

impl VoiceOutPipeline {
    fn begin_inner(&self, turn: &Turn, control: &Control, allow_voice: bool) -> bool {
        if turn.cancel.load(Ordering::Relaxed) {
            return false;
        }
        self.interrupt();
        let _ = self.last_cancelled.compare_exchange(turn.id, 0, Ordering::AcqRel, Ordering::Acquire);
        let policy = self.current_policy();
        let allowed = allow_voice && self.can_synthesize_reply(turn, control, &policy);
        if allowed {
            self.turn_audio_cache.begin(turn.id, turn.input_is_text);
        }
        let voiced = allowed && turn.voice;
        let wife_mind::brain::TurnRoute { channel, session } = turn.route();
        let character = turn.context.lock().ok()
            .and_then(|ctx| ctx.get("character_id")?.as_str().map(str::to_owned))
            .unwrap_or_default();

        let cancel = Arc::new(AtomicBool::new(false));
        let heard = Arc::new(Mutex::new(Vec::new()));
        let audio_done = Arc::new(AtomicBool::new(false));
        let (wake_cancel, _) = tokio::sync::watch::channel(());
        let playback = Arc::new(Mutex::new(Playback::default()));
        let show_subtitle = Arc::new(AtomicBool::new(policy.reply_subtitles));
        let mut initial_opts = tts_options_from_turn(turn, control);
        if initial_opts.voice_dir.trim().is_empty() {
            initial_opts.voice_dir = self.voice_dir();
        }
        initial_opts.head_pose = self.head_pose.lock().clone();
        *self.last_tts_options.lock() = initial_opts.clone();
        let tts_opts = Arc::new(Mutex::new(initial_opts));
        let emotion = control.voice_emotion().to_string();
        let proactive = turn.kind == "auto";
        let bilingual_sync = BilingualDisplaySync::new();
        let sent_tx = if voiced {
            self.bus.post(Topic::AiSpeaking, json!({"turn_id": turn.id, "speaking": true}));
            let meta = ReplySyncMeta {
                share_url: turn
                    .context
                    .lock()
                    .ok()
                    .and_then(|c| c.get("share_url")?.as_str().map(str::to_owned)),
                turn_id: turn.id,
                character: character.clone(),
                proactive,
                voiced,
                show_subtitle: Arc::clone(&show_subtitle),
                emotion: emotion.clone(),
                channel: channel.clone(),
                session: session.clone(),
            };
            Some(self.spawn_workers(WorkerSpawnArgs {
                meta,
                playback: playback.clone(),
                wake_cancel: wake_cancel.clone(),
                tts_opts: Arc::clone(&tts_opts),
                cancel: Arc::clone(&cancel),
                heard: Arc::clone(&heard),
                audio_done: Arc::clone(&audio_done),
                bilingual_sync: Arc::clone(&bilingual_sync),
            }))
        } else {
            None
        };
        self.dispatched_tts_clauses.lock().clear();
        if voiced {
            let mut recent = self.recent_playbacks.lock();
            recent.retain(|(tid, _)| *tid != turn.id);
            if recent.len() >= 32 {
                recent.pop_front();
            }
            recent.push_back((turn.id, Arc::clone(&playback)));
        }
        let split_lang = tts_opts.lock().text_lang.clone();
        *self.current.lock() = Some(UtteranceHandle {
            playback,
            wake_cancel,
            turn_id: turn.id,
            character,
            text: String::new(),
            first_beat_text: String::new(),
            pending_display_prefix: String::new(),
            emotion,
            channel,
            session,
            proactive,
            voiced,
            input_is_text: turn.input_is_text,
            show_subtitle,
            splitter: StreamingSplitter::for_lang(&split_lang),
            cancel,
            sent_tx,
            tts_opts,
            heard,
            follow_beat: None,
            follow_beat_voice_kana: None,
            follow_beat_pre_synth: None,
            follow_beat_active: false,
            follow_beat_pause_ms: 0,
            in_beat_gap: Arc::new(AtomicBool::new(false)),
            stream_ended: false,
            audio_done,
            enqueued_clauses: 0,
            bilingual_direct: false,
            bilingual_sync,
            raw_voice_text: String::new(),
            target_lang: String::new(),
            kana_stage_held: false,
            kana_streamed_bytes: 0,
            kana_streamed_clauses: 0,
        });
        true
    }

    /// Start the current turn in text-only silent mode (e.g., bilingual role missing `voice`, skipping Zonos3).
    pub fn begin_text_only(&self, turn: &Turn, control: &Control) -> bool {
        self.begin_inner(turn, control, false)
    }
}

impl ReplySink for VoiceOutPipeline {
    fn begin(&self, turn: &Turn, control: &Control) -> bool {
        self.begin_inner(turn, control, true)
    }

    fn text(&self, turn: &Turn, piece: &str) {
        if piece.is_empty() {
            return;
        }
        let mut dispatched = Vec::new();
        {
            let mut guard = self.current.lock();
            let Some(ref mut cur) = *guard else {
                return;
            };
            if cur.turn_id != turn.id || cur.stream_ended {
                return;
            }
            cur.text.push_str(piece);
            if !piece.trim().is_empty() {
                turn.output_started.store(true, Ordering::Relaxed);
            }
            if cur.voiced && self.tts.is_some() {
                // Voiced mode: hold Topic::Reply until tts-play actually starts playing each clause.
                for raw_s in cur.splitter.feed(piece) {
                    let cleaned = clean_tts_text(&raw_s);
                    if cleaned.chars().any(is_meaningful_char) {
                        let display = if cur.pending_display_prefix.is_empty() {
                            raw_s
                        } else {
                            format!("{}{raw_s}", std::mem::take(&mut cur.pending_display_prefix))
                        };
                        dispatched.push(cleaned.clone());
                        cur.enqueued_clauses += 1;
                        enqueue_tts_clause(cur.sent_tx.as_ref(), display, cleaned);
                    } else {
                        cur.pending_display_prefix.push_str(&raw_s);
                    }
                }
            } else {
                // Text-only mode or no TTS: keep immediate streaming output.
                self.emit_unvoiced_delta_locked(cur, turn, piece);
            }
        }
        if !dispatched.is_empty() {
            self.dispatched_tts_clauses.lock().extend(dispatched);
        }
    }

    fn end(&self, turn: &Turn) {
        let mut flushed = Vec::new();
        let done_payload = {
            let mut guard = self.current.lock();
            let Some(ref mut cur) = *guard else {
                return;
            };
            if cur.turn_id != turn.id || cur.stream_ended {
                return;
            }
            if cur.bilingual_direct {
                cur.bilingual_direct = false;
                cur.bilingual_sync.mark_voice_closed();
            }
            cur.seal_display();
            if cur.voiced && !turn.cancel.load(Ordering::Relaxed) {
                for raw_s in cur.splitter.flush() {
                    let cleaned = clean_tts_text(&raw_s);
                    if cleaned.chars().any(is_meaningful_char) {
                        let display = if cur.pending_display_prefix.is_empty() {
                            raw_s
                        } else {
                            format!("{}{raw_s}", std::mem::take(&mut cur.pending_display_prefix))
                        };
                        flushed.push(cleaned.clone());
                        cur.enqueued_clauses += 1;
                        enqueue_tts_clause(cur.sent_tx.as_ref(), display, cleaned);
                    } else {
                        cur.pending_display_prefix.push_str(&raw_s);
                    }
                }
            }
            let final_text = cur.full_planned_text();
            let defer_done_to_audio = cur.voiced
                && self.tts.is_some()
                && cur.enqueued_clauses > 0
                && !turn.cancel.load(Ordering::Relaxed);
            if let Some(tx) = cur.sent_tx.take() {
                if defer_done_to_audio {
                    let _ = tx.send(Some(SynthClause::TurnEnd));
                }
                let _ = tx.send(None);
            }
            // A prepared beat that was never transferred has no remaining consumer.
            cur.follow_beat_pre_synth.take();
            cur.stream_ended = true;
            if !defer_done_to_audio {
                cur.audio_done.store(true, Ordering::SeqCst);
            }
            let immediate_played = if !cur.voiced || cur.enqueued_clauses == 0 {
                Some("text")
            } else if turn.cancel.load(Ordering::Relaxed) {
                Some("partial")
            } else {
                None
            };
            let mut end_notify = PlaybackNotify::default();
            if !defer_done_to_audio {
                if let Some(status) = immediate_played {
                    end_notify = cur.playback.lock().finish_with_notify(status);
                    crate::engines::timing::mark(turn.id, "output_end", status);
                }
                let display = cur.bilingual_sync.state.lock().complete();
                if let Some(reply) = &display {
                    self.turn_audio_cache.remember_voice(turn.id, reply);
                }
                let mut payload = json!({
                    "turn_id": turn.id,
                    "character": cur.character,
                    "text": final_text,
                    "final": true,
                    "subtitle_unavailable": display.is_some_and(|reply| reply.subtitle_unavailable),
                    "proactive": cur.proactive,
                    "voiced": cur.voiced,
                    "voice_allowed": self.turn_audio_cache.entries.lock().iter().any(|r| r.turn == turn.id),
                    "show_subtitle": cur.show_subtitle.load(Ordering::Relaxed),
                    "emotion": cur.emotion,
                    "source": cur.channel,
                    "session": cur.session,
                });
                if let Some(url) = turn.context.lock().ok().and_then(|c| c.get("share_url").cloned()) {
                    payload["url"] = url;
                }
                if cur.follow_beat_active {
                    payload["follow_beat"] = json!(true);
                    payload["pause_ms"] = json!(cur.follow_beat_pause_ms);
                }
                if self.emit_bus_replies.load(Ordering::Acquire) {
                    self.bus.post(Topic::Reply, payload);
                }
            }
            (turn.id, final_text, immediate_played, end_notify)
        };
        done_payload.3.dispatch();
        if !flushed.is_empty() {
            self.dispatched_tts_clauses.lock().extend(flushed);
        }
        if let Some(played) = done_payload.2 {
            if let Some(cb) = self.on_done.lock().clone() {
                cb(done_payload.0, &done_payload.1, played);
            }
        }
    }

    fn abort(&self, turn: &Turn) {
        self.interrupt_turn(turn.id);
    }
}



/// Plug-and-play `OutputSink` adapter wrapping `VoiceOutPipeline` for Layer-2b `OutputRegistry`.
pub struct VoiceOutputSink {
    pipeline: Arc<VoiceOutPipeline>,
    health: parking_lot::RwLock<crate::engines::traits::CapabilityHealth>,
}

impl VoiceOutputSink {
    pub fn new(pipeline: Arc<VoiceOutPipeline>) -> Self {
        let health = if pipeline.tts.as_ref().is_some_and(|t| t.is_ready_sync()) {
            crate::engines::traits::CapabilityHealth::Active
        } else {
            crate::engines::traits::CapabilityHealth::unavailable("Zonos3 TTS engine unavailable")
        };
        Self {
            pipeline,
            health: parking_lot::RwLock::new(health),
        }
    }

    pub fn pipeline(&self) -> &Arc<VoiceOutPipeline> {
        &self.pipeline
    }
}

impl crate::outputs::OutputSink for VoiceOutputSink {
    fn id(&self) -> crate::outputs::OutputId {
        crate::outputs::OutputId::Voice
    }

    fn name(&self) -> &'static str {
        "output.voice"
    }

    fn health(&self) -> crate::engines::traits::CapabilityHealth {
        self.health.read().clone()
    }

    fn emit(&self, event: &crate::outputs::ExpressionEvent) -> anyhow::Result<()> {
        if let crate::outputs::ExpressionEvent::TurnAborted { turn_id, .. } = event {
            self.abort_turn(*turn_id);
        }
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        if turn_id > 0 {
            let _ = self.pipeline.interrupt_turn(turn_id);
        } else {
            self.pipeline.interrupt();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::waveout_sink::NullAudioSink;

    fn fx(key: &str) -> &'static str {
        static DATA: std::sync::OnceLock<std::collections::HashMap<String, String>> =
            std::sync::OnceLock::new();
        DATA.get_or_init(|| {
            serde_json::from_str(include_str!("../../../tests/fixtures/voice_out_cjk.json"))
                .expect("valid voice_out_cjk.json")
        })
        .get(key)
        .map(String::as_str)
        .unwrap_or_else(|| panic!("missing fixture key: {key}"))
    }

    #[test]
    fn tts_playback_interrupt_releases_the_full_queue_and_synthesis() {
        struct WaitingSink(mpsc::Sender<()>);
        impl AudioSink for WaitingSink {
            fn play_chunk(&self, _: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
                self.0.send(()).unwrap();
                while !cancel.load(Ordering::Acquire) {
                    std::thread::park_timeout(std::time::Duration::from_millis(1));
                }
                Ok(false)
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Runtime::new().unwrap();
        let (sink, playing) = mpsc::channel();
        let (blocked, full) = mpsc::channel();
        let (exit, done) = mpsc::channel();
        let client = TTSClient::with_mock(Arc::new(move |_, flag, send| {
            for i in 0..4 {
                if i == 3 { blocked.send(()).unwrap(); }
                let result = send(AudioChunk {
                    pcm: vec![0; 4096], sample_rate: 44100, channels: 2,
                    spatial: None, scene: None,
                });
                if result.is_err() {
                    exit.send((i, flag.load(Ordering::Acquire))).unwrap();
                    return result;
                }
            }
            panic!("unbounded playback queue")
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: Bus::new(),
            tts: Some(client),
            sink: Arc::new(WaitingSink(sink)),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let turn = Turn::new("user", fx("user_long"));
        turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.text(&turn, fx("long_reply"));
        pipe.end(&turn);
        let wait = std::time::Duration::from_secs(3);
        playing.recv_timeout(wait).unwrap();
        full.recv_timeout(wait).unwrap();
        let start = std::time::Instant::now();
        let receipt = pipe.playback(turn.id).unwrap();
        pipe.interrupt();
        assert_eq!(done.recv_timeout(wait).unwrap(), (3, true));
        eprintln!("playback worker exit {:?}", start.elapsed());
        assert_eq!(receipt.lock().result, Some("cancelled"));
    }

    #[test]
    fn tts_blocked_audio_stops_on_interrupt_or_receiver_loss() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        for interrupt in [true, false] {
            let cancel = Arc::new(AtomicBool::new(false));
            let (wake, _) = tokio::sync::watch::channel(());
            let (mut tx, rx) = AudioProducer::pipe(rt.handle(), &cancel, &wake);
            let (entered, ready) = mpsc::channel();
            tx.send(PlayItem::TurnEnd).unwrap();
            tx.send(PlayItem::TurnEnd).unwrap();
            assert_eq!(tx.tx.capacity(), 0);
            let blocked = std::thread::spawn(move || {
                entered.send(()).unwrap();
                tx.send(PlayItem::TurnEnd)
            });
            ready.recv().unwrap();
            let start = std::time::Instant::now();
            if interrupt {
                cancel.store(true, Ordering::Release);
                wake.send_replace(());
            } else {
                drop(rx);
            }
            assert!(blocked.join().unwrap().is_err());
            eprintln!("blocked sender exit interrupt={interrupt} {:?}", start.elapsed());
        }
    }

    #[test]
    fn tts_follow_preparation_observes_the_live_turn_flag() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (entered, ready) = mpsc::channel();
        let (stopped, done) = mpsc::channel();
        let client = TTSClient::with_mock(Arc::new(move |_, cancel, _| {
            entered.send(cancel as *const AtomicBool as usize).unwrap();
            while !cancel.load(Ordering::Acquire) {
                std::thread::park_timeout(std::time::Duration::from_millis(1));
            }
            stopped.send(()).unwrap();
            Ok(())
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: Bus::new(),
            tts: Some(client),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let turn = Turn::new("user", fx("user_long"));
        turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.set_follow_beat(turn.id, 100, fx("long_reply"), Some(fx("long_reply")));
        let token = {
            let mut guard = pipe.current.lock();
            let cur = guard.as_mut().unwrap();
            pipe.start_follow_beat_presynth_locked(cur, &mut Vec::new());
            Arc::clone(&cur.cancel)
        };
        let ptr = ready.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(ptr, Arc::as_ptr(&token) as usize);
        let start = std::time::Instant::now();
        pipe.interrupt();
        done.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        eprintln!("follow worker exit {:?}", start.elapsed());
    }

    #[test]
    fn test_apply_ja_tts_pronunciation_passes_through_without_bundled_word_list() {
        // Portable single-binary build no longer bundles a word-list dictionary via CARGO_MANIFEST_DIR.
        assert_eq!(apply_ja_tts_pronunciation("hello", "ja"), "hello");
        assert_eq!(apply_ja_tts_pronunciation("hello", "zh"), "hello");
    }

    fn make_pipe(db: Option<Arc<Database>>, tts: Option<TTSClient>) -> (VoiceOutPipeline, Arc<NullAudioSink>, Arc<Mutex<Vec<Value>>>, tokio::runtime::Runtime) {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let replies = Arc::new(Mutex::new(Vec::new()));
        let r_clone = Arc::clone(&replies);
        bus.on(
            Topic::Reply,
            Arc::new(move |v| {
                r_clone.lock().push(v.clone());
            }),
        );
        let sink = Arc::new(NullAudioSink::new());
        let mut pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus,
            tts,
            sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        if let Some(d) = db {
            pipe = pipe.with_db(d);
        }
        (pipe, sink, replies, rt)
    }

    #[test]
    fn translation_failure_keeps_the_other_beat_and_marks_only_the_original() {
        let (pipe, _, replies, _rt) = make_pipe(None, None);
        let turn = Turn::new("user", "M");
        assert!(pipe.begin_text_only(&turn, &Control::default()));
        assert!(pipe.complete_translation(
            TranslationCommit {
                turn_id: turn.id,
                follow_beat: false,
                pause_ms: 0,
                original: "V1",
                subtitle: Some("T1"),
            },
            &turn.cancel,
        ));
        pipe.set_follow_beat(turn.id, 900, "", Some("V2"));
        assert!(pipe.open_beat_gap(turn.id));
        pipe.begin_follow_beat(turn.id, 900);
        assert!(pipe.complete_translation(
            TranslationCommit {
                turn_id: turn.id,
                follow_beat: true,
                pause_ms: 900,
                original: "V2",
                subtitle: None,
            },
            &turn.cancel,
        ));
        pipe.end(&turn);
        let expected_t1_v2 = format!(
            "T1\n{}",
            wife_i18n::global().her().fmt_voice_tag_orig("V2")
        );
        assert_eq!(
            pipe.mobile_reply_text(turn.id).as_deref(),
            Some(expected_t1_v2.as_str())
        );
        assert!(pipe.subtitle_unavailable(turn.id));
        let events = replies.lock();
        assert_eq!(events.iter().filter(|e| e["final"] == true).count(), 1);
        let last = events.last().unwrap();
        assert_eq!(last["text"], expected_t1_v2);
        assert_eq!(last["subtitle_unavailable"], true);
    }

    #[test]
    fn waiting_for_subtitles_honors_timeout_and_cancellation_without_replaying() {
        let sync = BilingualDisplaySync::new();
        {
            let mut state = sync.state.lock();
            state.originals = ["V1".into(), "V2".into()];
            state.follow_text = "T2".into();
        }
        let (tx, rx) = mpsc::channel();
        sync.send_when_ready(move |reply| tx.send(reply.text).unwrap());
        assert!(rx.try_recv().is_err());
        let wait = sync.wait_for_display(std::time::Duration::ZERO).unwrap();
        let expected_v1_t2 = format!(
            "{}\nT2",
            wife_i18n::global().her().fmt_voice_tag_orig("V1")
        );
        assert_eq!(wait.text, expected_v1_t2);
        assert_eq!(wait.voice, "V1\nV2");
        assert!(wait.subtitle_unavailable);
        assert_eq!(rx.try_recv().unwrap(), wait.text);
        assert!(rx.try_recv().is_err());
        let stale = BilingualDisplaySync::new();
        stale.state.lock().originals[0] = "V1".into();
        stale.send_when_ready(|_| panic!("must not send final after abort"));
        stale.mark_aborted();
        assert!(stale.wait_for_display(std::time::Duration::ZERO).is_none());
    }

    #[test]
    fn cleared_audio_forgets_motion_for_independent_synthesis() {
        let (pipe, _sink, _events, _rt) =
            make_pipe(None, Some(TTSClient::unavailable()));
        let mut turn = Turn::new("user", "A");
        turn.voice = false;
        {
            let mut ctx = turn.context.lock().unwrap();
            ctx.insert("motion".into(), json!({"head":"ear","actions":["cup_ear"]}));
            ctx.insert("side".into(), json!("left"));
            ctx.insert("closeness".into(), json!(0.95));
            ctx.insert("asmr_mode".into(), json!(true));
            ctx.insert("scene".into(), json!("asmr_ear_left"));
        }
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.end(&turn);
        assert!(pipe.may_synthesize(Some(turn.id)));
        assert!(pipe.tts_options_for_language("general", "zh").motion.is_some());
        pipe.interrupt();
        pipe.clear_turn_audio();
        assert!(!pipe.may_synthesize(Some(turn.id)));
        assert!(pipe.may_synthesize(None));
        let next = pipe.tts_options_for_language("general", "zh");
        assert!(next.motion.is_none() && !next.asmr_mode);
        assert_eq!(next.scene, "everyday_beside_right");
        assert_eq!(next.closeness, Some(0.20));
    }

    #[test]
    fn playback_updates_existing_events_without_reentering_policy_callbacks() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let event = db.add_event("output", "A", "she", Some(1.), Default::default()).unwrap();
        let changed = Arc::new(AtomicBool::new(false));
        let called = changed.clone();
        db.set_changed(Some(Arc::new(move || called.store(true, Ordering::Release))));
        let mut receipt = Playback::default();
        receipt.link(db.clone(), event, false);
        assert!(receipt.confirm_chat_text("A", None));
        receipt.finish("forwarded");
        assert!(!changed.load(Ordering::Acquire));
        let row = db.event(event).unwrap();
        assert_eq!(row.kind, "self");
        assert_eq!(row.meta["played"], "text");
        assert_eq!(row.meta["audio_status"], "forwarded");
        db.notify_changed();
        assert!(changed.load(Ordering::Acquire));
    }

    #[test]
    fn first_beat_is_independent_of_cancelled_or_unconfirmed_tail() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        for (offset, end) in ["cancelled", "failed", "forwarded", "partial"].iter().copied().enumerate() {
            let mut receipt = Playback::default();
            let rx = receipt.completion();
            let a = db.add_event("output", "a", "she", Some(1.), Default::default()).unwrap();
            let b = db.add_event("output", "b", "she", Some(2.), Default::default()).unwrap();
            receipt.link(db.clone(), a, false);
            assert_eq!(db.events(Some(&["self"]), 0, 0., 16, None).len(), offset);
            receipt.beat(false, "full");
            assert!(rx.try_recv().is_err());
            receipt.finish(end);
            receipt.finish("full");
            receipt.link(db.clone(), b, true);
            assert_eq!(rx.try_recv().unwrap(), end);
            assert_eq!(receipt.completion().try_recv().unwrap(), end);
            let first = db.event(a).unwrap();
            let tail = db.event(b).unwrap();
            assert_eq!(first.kind, "self");
            assert_eq!(first.meta["played"], "full");
            assert_eq!(tail.kind, "output");
            assert_eq!(tail.meta["played"], end);
        }
    }

    #[test]
    fn test_policy_text_input_no_voice_and_subtitle_and_confirm_gates() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        db.save_requirement(fx("req_no_voice_on_type"), None, Some(1.0), None, Some(&wife_mind::preference_policy::Settings::parse(serde_json::json!({"text_input_voice_reply":false})).unwrap()));
        db.save_requirement(fx("req_no_subtitle"), None, Some(2.0), None, Some(&wife_mind::preference_policy::Settings::parse(serde_json::json!({"reply_subtitles":false})).unwrap()));
        db.save_requirement(fx("req_confirm_send"), None, Some(3.0), None, Some(&wife_mind::preference_policy::Settings::parse(serde_json::json!({"voice_confirm_before_send":true})).unwrap()));

        let fake_tts = Some(TTSClient::unavailable());
        let (pipe, _sink, replies, _rt) = make_pipe(Some(Arc::clone(&db)), fake_tts);

        // Text channel must NOT voice under text_input_voice_reply = false
        let text_turn = Turn::new("user", fx("user_gm"));
        text_turn
            .context
            .lock()
            .unwrap()
            .insert("channel".into(), json!("text"));
        let ctrl = Control::default();
        assert!(!pipe.should_voice(&text_turn, &ctrl));

        // Voice channel IS still allowed to voice
        let mut voice_turn = Turn::new("user", fx("user_gm"));
        voice_turn.input_is_text = false;
        voice_turn
            .context
            .lock()
            .unwrap()
            .insert("channel".into(), json!("voice"));
        assert!(pipe.should_voice(&voice_turn, &ctrl));

        // Reply subtitle flag reflects policy (reply_subtitles = false)
        assert!(pipe.begin(&text_turn, &ctrl));
        pipe.text(&text_turn, fx("reply_gm"));
        pipe.end(&text_turn);
        let emitted = replies.lock();
        assert!(!emitted.is_empty());
        assert_eq!(emitted.last().unwrap()["voiced"], json!(false));
        assert_eq!(emitted.last().unwrap()["show_subtitle"], json!(false));

        // Voice confirm gate: enabled on desktop, suppressed while gaming
        assert!(pipe.requires_voice_confirm(false));
        assert!(!pipe.requires_voice_confirm(true));

        // Global voice off blocks even voice channel
        db.save_requirement(fx("req_text_only"), None, Some(4.0), None, Some(&wife_mind::preference_policy::Settings::parse(serde_json::json!({"voice_reply_enabled":false})).unwrap()));
        assert!(!pipe.should_voice(&voice_turn, &ctrl));
    }

    #[test]
    fn typed_silence_follows_the_input_across_devices_and_blocks_late_synthesis() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let (pipe, _sink, replies, _rt) =
            make_pipe(Some(db.clone()), Some(TTSClient::unavailable()));
        let control = Control::default();
        let mut policy = PreferencePolicy::default();
        policy.text_input_voice_reply = false;
        for channel in ["desktop", "wife-mobile", "addon", "game"] {
            let mut turn = Turn::new("user", "a");
            turn.set_route(&wife_mind::brain::TurnRoute::new(channel, "one"));
            assert!(!pipe.should_voice_with_policy(&turn, &control, &policy));
            turn.input_is_text = false;
            assert!(pipe.should_voice_with_policy(&turn, &control, &policy));
            turn.voice = false;
            assert!(!pipe.should_voice_with_policy(&turn, &control, &policy));
        }

        let mut typed = Turn::new("user", "a");
        typed.set_route(&wife_mind::brain::TurnRoute::new("wife-mobile", "one"));
        typed.voice = false;
        assert!(pipe.begin(&typed, &control));
        pipe.text(&typed, "m");
        pipe.end(&typed);
        assert!(pipe.may_synthesize(Some(typed.id)));
        pipe.sync_policy(&policy);
        assert!(!pipe.may_synthesize(Some(typed.id)));
        pipe.turn_audio_cache.put(typed.id, "m", (vec![1, 0], 44100, 1));
        assert!(pipe.cached_turn_pcm(typed.id, "m").is_none());

        let mut voice = Turn::new("user", "v");
        voice.input_is_text = false;
        voice.voice = false;
        assert!(pipe.begin(&voice, &control));
        pipe.sync_policy(&policy);
        assert!(pipe.may_synthesize(Some(voice.id)));
        pipe.set_db(Arc::new(Database::open(":memory:").unwrap()));
        assert!(!pipe.may_synthesize(Some(voice.id)));

        db.save_requirement(
            "a",
            None,
            Some(1.),
            None,
            Some(
                &wife_mind::preference_policy::Settings::parse(json!({"text_input_voice_reply":false}))
                    .unwrap(),
            ),
        );
        pipe.set_db(db);
        typed.voice = true;
        assert!(pipe.begin(&typed, &control));
        pipe.text(&typed, "m");
        pipe.end(&typed);
        let events = replies.lock();
        let last = events.last().unwrap();
        assert_eq!(last["voiced"], false);
        assert_eq!(last["voice_allowed"], false);
        assert!(!pipe.may_synthesize(Some(typed.id)));
    }

    #[test]
    fn test_reflex_backchannel_policy_and_barge_in_stop() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let (pipe, sink, _replies, _rt) = make_pipe(Some(Arc::clone(&db)), None);
        pipe.cue_cache().insert(
            "acknowledge",
            "general",
            AudioChunk {
                pcm: vec![1, 2, 3, 4],
                sample_rate: 44100,
                channels: 1,
                spatial: None,
                scene: None,
            },
        );

        // Plays reflex cue when enabled
        assert!(pipe.play_backchannel_sync("acknowledge", "general"));
        assert_eq!(*sink.chunks_played.lock(), 1);

        // Barge-in interrupt stops cue sink immediately
        pipe.interrupt();
        assert!(sink.stopped.load(Ordering::Relaxed));

        // Policy disables backchannels -> hard blocked
        sink.stopped.store(false, Ordering::SeqCst);
        db.save_requirement(fx("req_no_backchannel"), None, Some(10.0), None, Some(&wife_mind::preference_policy::Settings::parse(serde_json::json!({"backchannels_enabled":false})).unwrap()));
        assert!(!pipe.play_backchannel_sync("acknowledge", "general"));
        assert_eq!(*sink.chunks_played.lock(), 1);
    }

    #[test]
    fn test_split_spoken_unspoken_and_held_back_on_interrupt() {
        let (spoken, unspoken) =
            split_spoken_unspoken(fx("split_full_1"), &[fx("split_s1").to_string()]);
        assert_eq!(spoken, fx("split_s1"));
        assert_eq!(unspoken, fx("split_s2"));

        let (pipe, _sink, _replies, _rt) = make_pipe(None, None);
        let captured = Arc::new(Mutex::new(Vec::<InterruptedUtterance>::new()));
        let cap_clone = Arc::clone(&captured);
        pipe.set_on_held_back(Arc::new(move |info| {
            cap_clone.lock().push(info.clone());
        }));

        let turn = Turn::new("user", fx("user_where_tmrw"));
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.text(&turn, fx("reply_ok_comma"));
        pipe.mark_sentence_heard(turn.id, fx("reply_ok_comma"));
        pipe.set_follow_beat(turn.id, 900, fx("fb_umbrella"), None);
        pipe.open_beat_gap(turn.id);

        let held = pipe.interrupt_beat_gap().expect("should interrupt beat gap");
        assert!(held.follow_beat);
        assert_eq!(held.spoken, fx("reply_ok_comma"));
        assert_eq!(held.unspoken, fx("fb_umbrella"));
        assert_eq!(captured.lock().len(), 1);
    }

    #[test]
    fn test_streaming_splitter_long_story_and_punct_integrity() {
        // 1. First clause merges 1-2 char interjections/pauses (>=3 chars strong end, >=8 chars soft pause)
        let mut sp1 = StreamingSplitter::default();
        assert!(sp1.feed(fx("sp1_a")).is_empty());
        assert!(sp1.feed(fx("sp1_b")).is_empty());
        assert!(sp1.feed(fx("sp1_c")).is_empty());
        assert_eq!(
            sp1.feed(fx("sp1_d")),
            vec![fx("sp1_joined").to_string()]
        );

        let mut sp2 = StreamingSplitter::default();
        assert!(sp2.feed(fx("sp2_ok")).is_empty());
        assert_eq!(sp2.flush(), vec![fx("sp2_ok").to_string()]);

        assert_eq!(StreamingSplitter::default().feed(fx("sp_back")), vec![fx("sp_back")]);
        let mut sp3 = StreamingSplitter::default();
        assert_eq!(sp3.feed(fx("sp3_come")), vec![fx("sp3_come").to_string()]);

        // 2. ~180-char bedtime story fed token-by-token splits smoothly into 3-4 segments
        // and NEVER breaks inside repeated ellipsis/dash/chained marks or before closing quotes/brackets.
        let story = fx("bedtime_story_180");
        assert!((170..=190).contains(&story.chars().count()));

        let mut sp = StreamingSplitter::default();
        let mut segs = Vec::new();
        for ch in story.chars() {
            let s = ch.to_string();
            segs.extend(sp.feed(&s));
        }
        segs.extend(sp.flush());

        assert!(
            (3..=4).contains(&segs.len()),
            "expected 3-4 smooth segments for ~180-char story, got {}: {segs:?}",
            segs.len()
        );
        assert_eq!(segs.concat(), story);
        for seg in &segs {
            assert!(
                !seg.chars()
                    .next()
                    .is_some_and(wife_core::text::is_clause_end_or_closing),
                "split before closing/chained punct: {seg}"
            );
            assert!(!seg.starts_with(wife_core::text::ELLIPSIS) || seg.starts_with(&wife_core::text::ELLIPSIS.to_string().repeat(2)), "split inside ellipsis: {seg}");
            assert!(!seg.ends_with(wife_core::text::ELLIPSIS) || seg.ends_with(&wife_core::text::ELLIPSIS.to_string().repeat(2)), "split inside ellipsis: {seg}");
            assert!(!seg.starts_with(wife_core::text::EM_DASH) || seg.starts_with(&wife_core::text::EM_DASH.to_string().repeat(2)), "split inside dash: {seg}");
            assert!(!seg.ends_with(wife_core::text::EM_DASH) || seg.ends_with(&wife_core::text::EM_DASH.to_string().repeat(2)), "split inside dash: {seg}");
        }

        // 3. Unpunctuated >72 chars flushes safe prefix via split_tts_text
        let mut sp_long = StreamingSplitter::default();
        let unpunct = fx("unpunct_char").repeat(80);
        let emitted = sp_long.feed(&unpunct);
        assert!(!emitted.is_empty(), "must flush prefix when unpunctuated buffer > 72 chars");
        let mut all = emitted;
        all.extend(sp_long.flush());
        assert_eq!(all.concat(), unpunct);
        assert!(all.iter().all(|s| s.chars().count() <= 72));
    }

    #[test]
    fn test_clean_tts_text_and_tts_options_passthrough() {
        assert_eq!(
            clean_tts_text(fx("clean_in_1")),
            fx("clean_out_1")
        );
        assert_eq!(
            clean_tts_text(fx("clean_in_2")),
            fx("clean_out_2")
        );
        assert_eq!(clean_tts_text(fx("clean_in_3")), fx("clean_out_3"));

        // Local loopback mock HTTP server accepting all clause requests; keep Tokio runtime alive until exit.
        let rt = tokio::runtime::Runtime::new().unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_c = Arc::clone(&captured_bodies);
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_c = Arc::clone(&stop_srv);
        let srv_handle = std::thread::spawn(move || {
            use std::io::{Read, Write};
            while !stop_srv_c.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_srv_c.load(Ordering::Relaxed) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr_str.lines() {
                                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                    content_len = rest.trim().parse().unwrap_or(0);
                                }
                            }
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            if let Ok(v) = serde_json::from_slice::<Value>(&buf[he..he + content_len]) {
                                cap_c.lock().push(v);
                            }
                            break;
                        }
                    }
                }
                if header_end.is_none() {
                    continue;
                }
                let mut body = Vec::new();
                body.extend_from_slice(b"WIFEPCM1");
                body.extend_from_slice(&44100u32.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&[0u8; 64]);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let bus = Bus::new();
        let done_rx = {
            let (tx, rx) = std::sync::mpsc::channel();
            bus.on(
                Topic::ReplyAudioDone,
                Arc::new(move |v| {
                    let _ = tx.send(v.clone());
                }),
            );
            rx
        };
        let sink = Arc::new(NullAudioSink::new());
        let cap_m = Arc::clone(&captured_bodies);
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus,
            tts: Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
                cap_m.lock().push(payload.clone());
                on_chunk(AudioChunk {
                    pcm: vec![0u8; 64],
                    sample_rate: 44100,
                    channels: 2,
                    spatial: None,
                    scene: None,
                })
            }))),
            sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });

        let turn = Turn::new("user", fx("user_ear_whisper"));
        {
            let mut ctx = turn.context.lock().unwrap();
            ctx.insert("channel".into(), json!("voice"));
            ctx.insert("session".into(), json!("desktop-main"));
            ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
            ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
            ctx.insert("asmr_mode".into(), json!(true));
            ctx.insert("closeness".into(), json!(0.92));
            ctx.insert("side".into(), json!("left"));
            ctx.insert("scene".into(), json!("asmr_ear_left"));
            ctx.insert(
                "motion".into(),
                json!({"head": "ear", "to": "ear", "side": "left", "voice": "whisper", "utterance": 42}),
            );
        }
        let mut ctrl = Control::default();
        ctrl.tts_emotion = "affectionate".into();

        assert!(pipe.begin(&turn, &ctrl));
        sink.stopped.store(false, Ordering::SeqCst);
        pipe.text(&turn, fx("ear_raw_text"));
        pipe.end(&turn);

        let done_ev = done_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("tts synthesis worker should finish");
        assert_eq!(done_ev["turn_id"], json!(turn.id));
        assert_eq!(done_ev["done"], json!(true));
        assert_eq!(done_ev["played"], json!(true));
        assert_eq!(done_ev["source"], json!("voice"));
        assert_eq!(done_ev["session"], json!("desktop-main"));

        stop_srv.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        let _ = srv_handle.join();

        assert_eq!(
            pipe.dispatched_tts_clauses(),
            vec![fx("ear_c1").to_string(), fx("ear_c2").to_string()]
        );
        let sent_list = captured_bodies.lock().clone();
        assert_eq!(sent_list.len(), 2, "parentheses are preserved without stage_dir_re: {sent_list:?}");
        assert_eq!(sent_list[0]["text"], json!(fx("ear_c1")));
        for sent in &sent_list {
            assert_eq!(sent["emotion"], json!("affectionate"));
            assert_eq!(sent["ref_lang"], json!(fx("lang_ja_alt")));
            assert_eq!(sent["text_lang"], json!(fx("lang_ja_alt")));
            assert_eq!(sent["asmr_mode"], json!(true));
            assert_eq!(sent["closeness"], json!(0.92));
            assert_eq!(sent["side"], json!("left"));
            assert_eq!(sent["scene"], json!("asmr_ear_left"));
            assert_eq!(sent["motion"]["head"], json!("ear"));
            assert_eq!(sent["motion"]["side"], json!("left"));
            assert_eq!(sent["utterance"], json!(turn.id));
        }
    }

    #[test]
    fn test_voice_out_ducks_sleep_ambience_during_backchannel() {
        use crate::outputs::voice::sleep_ambience_dsp::{SleepAmbienceStream, SleepSoundKind, SLEEP_SR};

        struct DuckProbeSink {
            ambience: Arc<SleepAmbience>,
            ducked_peak: Mutex<f32>,
        }
        impl AudioSink for DuckProbeSink {
            fn play_chunk(&self, _chunk: &AudioChunk, _cancel: &AtomicBool) -> anyhow::Result<bool> {
                let mut stream = SleepAmbienceStream::new(SleepSoundKind::WhiteNoise, SLEEP_SR, 1.0, 0.2, 7);
                let mut last_peak = 1.0f32;
                for _ in 0..8 {
                    if let Some(blk) = self.ambience.next_block(&mut stream, (SLEEP_SR / 10) as usize) {
                        last_peak = blk.iter().map(|f| f[0].abs().max(f[1].abs())).fold(0.0f32, f32::max);
                    }
                }
                *self.ducked_peak.lock() = last_peak;
                Ok(true)
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Runtime::new().unwrap();
        let ambience = Arc::new(SleepAmbience::new(true));
        ambience.user_intent(wife_mind::intuition::Immediate::Bedtime);
        assert!(ambience.active());

        // Warm up sleep-ambience envelope to steady state before asserting speech ducking.
        let mut warm_stream = SleepAmbienceStream::new(SleepSoundKind::WhiteNoise, SLEEP_SR, 1.0, 0.2, 7);
        let mut full_peak = 0.0f32;
        for _ in 0..40 {
            if let Some(blk) = ambience.next_block(&mut warm_stream, (SLEEP_SR / 10) as usize) {
                full_peak = blk.iter().map(|f| f[0].abs().max(f[1].abs())).fold(0.0f32, f32::max);
            }
        }
        assert!(full_peak > 0.05);

        let probe = Arc::new(DuckProbeSink {
            ambience: Arc::clone(&ambience),
            ducked_peak: Mutex::new(full_peak),
        });
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: Bus::new(),
            tts: None,
            sink: Arc::clone(&probe) as Arc<dyn AudioSink>,
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        })
        .with_sleep_ambience(Arc::clone(&ambience));

        pipe.cue_cache().insert(
            "listen",
            "general",
            AudioChunk {
                pcm: vec![0u8; 64],
                sample_rate: 44100,
                channels: 1,
                spatial: None,
                scene: None,
            },
        );
        assert!(pipe.play_backchannel("listen", "general"));
        for _ in 0..50 {
            if *probe.ducked_peak.lock() < full_peak * 0.45 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let ducked = *probe.ducked_peak.lock();
        assert!(ducked < full_peak * 0.45, "expected speech ducking: {ducked} vs {full_peak}");
    }

    #[test]
    fn test_stereo_pcm_roundtrip_with_spl_lock_and_stitcher() {
        let sr = 44100u32;
        // Build full-scale 0 dBFS sine stereo; peak after HeadsetSplLock + ContinuousStreamStitcher must be <= 0.88.
        let mut raw_pcm = Vec::with_capacity(2048 * 4);
        for i in 0..2048 {
            let phase = 2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32);
            let s = (phase.sin() * 32767.0).round() as i16;
            raw_pcm.extend_from_slice(&s.to_le_bytes());
            raw_pcm.extend_from_slice(&s.to_le_bytes());
        }
        let mut stitcher = ContinuousStreamStitcher::new(sr, 14.0, HeadsetSplLock::default());
        let mut frames = Vec::new();
        pcm16le_to_stereo_f32(&raw_pcm, &mut frames);
        let mut emitted = stitcher.push_segment(&frames);
        emitted.extend(stitcher.flush());
        assert_eq!(emitted.len(), frames.len());
        let peak = emitted
            .iter()
            .fold(0.0f32, |acc, &[l, r]| acc.max(l.abs()).max(r.abs()));
        assert!(
            peak <= 0.885 && peak > 0.01,
            "HeadsetSplLock + ContinuousStreamStitcher peak out of safe range: actual={peak}"
        );
        let bytes = stereo_f32_to_pcm16(&emitted);
        assert_eq!(bytes.len(), raw_pcm.len());
    }

    #[test]
    fn test_voice_out_stream_ended_vs_audio_done_held_back_and_beat_barrier() {
        use std::io::{Read, Write};
        use std::sync::atomic::AtomicUsize;

        // Local loopback mock TTS server returning valid mono PCM chunks per clause.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_c = Arc::clone(&stop_srv);
        let srv_handle = std::thread::spawn(move || {
            while !stop_srv_c.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_srv_c.load(Ordering::Relaxed) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr_str.lines() {
                                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                    content_len = rest.trim().parse().unwrap_or(0);
                                }
                            }
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            break;
                        }
                    }
                }
                if header_end.is_none() {
                    continue;
                }
                let mut body = Vec::new();
                body.extend_from_slice(b"WIFEPCM1");
                body.extend_from_slice(&24000u32.to_le_bytes());
                body.extend_from_slice(&1u16.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&[0u8; 64]);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        struct GatedSink {
            calls: AtomicUsize,
            block_on_call: usize,
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release: Arc<AtomicBool>,
        }
        impl AudioSink for GatedSink {
            fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                if n == self.block_on_call {
                    if let Some(tx) = self.entered_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    while !self.release.load(Ordering::Acquire) && !cancel.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    if cancel.load(Ordering::Relaxed) {
                        return Ok(false);
                    }
                }
                Ok(!cancel.load(Ordering::Relaxed))
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Runtime::new().unwrap();

        // 1. end() called while clause 2 is still playing -> is_speaking() stays true and interrupt captures held_back.
        let (entered_tx, entered_rx) = mpsc::channel();
        let release = Arc::new(AtomicBool::new(false));
        let sink = Arc::new(GatedSink {
            calls: AtomicUsize::new(0),
            block_on_call: 2,
            entered_tx: Mutex::new(Some(entered_tx)),
            release: Arc::clone(&release),
        });
        let bus = Bus::new();
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
                on_chunk(AudioChunk {
                    pcm: vec![0u8; 64],
                    sample_rate: 24000,
                    channels: 1,
                    spatial: None,
                    scene: None,
                })
            }))),
            sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });

        let turn = Turn::new("user", fx("user_long"));
        turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.text(
            &turn,
            fx("long_reply"),
        );
        pipe.end(&turn);

        entered_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("second clause should enter play_chunk");
        assert!(
            pipe.is_speaking(),
            "is_speaking() must stay true after end() while TTS playback is still in progress"
        );

        let held = pipe
            .interrupt_with_held_back()
            .expect("interrupt during playback after end() must preserve held_back");
        assert_eq!(held.spoken, fx("long_c1"));
        assert_eq!(pipe.heard(turn.id), fx("long_c1"));
        assert_eq!(pipe.heard_and_unspoken(turn.id).1, held.unspoken);
        assert!(
            held.unspoken.contains(fx("long_c2_part")),
            "unexpected unspoken: {}",
            held.unspoken
        );
        assert!(!pipe.is_speaking(), "is_speaking() must become false after interrupt");

        // 2. Voiced turn with empty/stripped text -> is_speaking() cleanly resets to false after end().
        let empty_turn = Turn::new("user", fx("user_nod"));
        empty_turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(pipe.begin(&empty_turn, &Control::default()));
        pipe.text(&empty_turn, voice_symbol_fixture("voice_only_marks"));
        pipe.end(&empty_turn);
        assert!(
            !pipe.is_speaking(),
            "voiced turn with zero meaningful TTS clauses must not stay stuck speaking"
        );

        // 3. open_beat_gap must wait until beat 1 finishes before emitting AiSpeaking: false.
        let (b1_entered_tx, b1_entered_rx) = mpsc::channel();
        let b1_release = Arc::new(AtomicBool::new(false));
        let sink2 = Arc::new(GatedSink {
            calls: AtomicUsize::new(0),
            block_on_call: 1,
            entered_tx: Mutex::new(Some(b1_entered_tx)),
            release: Arc::clone(&b1_release),
        });
        let bus2 = Bus::new();
        let ai_speaking_false_seen = Arc::new(AtomicBool::new(false));
        let flag_c = Arc::clone(&ai_speaking_false_seen);
        bus2.on(
            Topic::AiSpeaking,
            Arc::new(move |v| {
                if v.get("speaking").and_then(Value::as_bool) == Some(false) {
                    flag_c.store(true, Ordering::SeqCst);
                }
            }),
        );
        let pipe2 = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus2,
            tts: Some(TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
                on_chunk(AudioChunk {
                    pcm: vec![0u8; 64],
                    sample_rate: 24000,
                    channels: 1,
                    spatial: None,
                    scene: None,
                })
            }))),
            sink: Arc::clone(&sink2) as Arc<dyn AudioSink>,
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let beat_turn = Turn::new("user", fx("user_going_out"));
        beat_turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(pipe2.begin(&beat_turn, &Control::default()));
        pipe2.text(&beat_turn, fx("beat1_ok"));
        pipe2.set_follow_beat(beat_turn.id, 500, fx("beat2_umbrella"), None);

        b1_entered_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("beat 1 should enter play_chunk");
        // begin() calls interrupt() which emits AiSpeaking:false; reset flag to observe open_beat_gap cleanly.
        ai_speaking_false_seen.store(false, Ordering::SeqCst);

        let pipe2_bg = Arc::clone(&pipe2);
        let tid = beat_turn.id;
        let gap_thread = std::thread::spawn(move || {
            pipe2_bg.open_beat_gap(tid);
        });
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert!(
            !ai_speaking_false_seen.load(Ordering::SeqCst),
            "open_beat_gap must NOT emit AiSpeaking:false while beat 1 audio is still playing"
        );
        b1_release.store(true, Ordering::Release);
        gap_thread.join().unwrap();
        assert!(
            ai_speaking_false_seen.load(Ordering::SeqCst),
            "open_beat_gap must emit AiSpeaking:false once beat 1 finishes"
        );
        pipe2.interrupt();

        stop_srv.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        let _ = srv_handle.join();
    }

    #[test]
    fn test_p1_12_split_spoken_unspoken_preserves_uncompleted_clause() {
        // When a clause is interrupted after its first packet before ClauseEnd, heard is empty
        let full = fx("wind_full");
        let (spoken, unspoken) = split_spoken_unspoken(full, &[]);
        assert!(spoken.is_empty());
        assert_eq!(unspoken, full);

        // Once clause 1 completes (ClauseEnd committed) and clause 2 is interrupted mid-stream
        let (spoken2, unspoken2) = split_spoken_unspoken(full, &[fx("wind_c1").to_string()]);
        assert_eq!(spoken2, fx("wind_c1"));
        assert_eq!(unspoken2, fx("wind_c2"));
    }

    #[test]
    fn test_clean_tts_text_strips_emoji_without_regex_rewriting_braces() {
        assert_eq!(clean_tts_text("hello!"), "hello!");
        assert_eq!(clean_tts_text(voice_symbol_fixture("voice_wait_marks")), "wait...");
        assert_eq!(clean_tts_text("plain {braces} kept"), "plain {braces} kept");
    }

    #[test]
    fn completed_pcm_is_scoped_to_the_reply_turn() {
        let cache = TurnAudioCache::default();
        let pcm = (vec![1, 0, 2, 0], 48000, 2);
        cache.begin(7, true);
        cache.put(7, fx("cache_gm"), pcm.clone());
        assert_eq!(cache.get(7, fx("cache_gm")), Some(pcm));
        assert!(cache.get(8, fx("cache_gm")).is_none());
        assert!(cache.get(7, fx("cache_gn")).is_none());
    }

    #[test]
    fn test_clean_tts_text_preserves_parentheses_and_natural_language() {
        assert_eq!(clean_tts_text(fx("clean_parens")), fx("clean_parens"));
        assert_eq!(clean_tts_text(fx("clean_bold_in")), fx("clean_bold_out"));
    }

    #[test]
    fn test_synthesize_oneshot_pcm_direct_bilingual_voice_and_missing_voice_error() {
        use std::io::{Read, Write};

        let tts_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let tts_addr = tts_listener.local_addr().unwrap();
        let tts_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let tts_b_c = Arc::clone(&tts_bodies);
        let stop_tts = Arc::new(AtomicBool::new(false));
        let stop_tts_c = Arc::clone(&stop_tts);
        let tts_handle = std::thread::spawn(move || {
            while !stop_tts_c.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = tts_listener.accept() else {
                    break;
                };
                if stop_tts_c.load(Ordering::Relaxed) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                    content_len = rest.trim().parse().unwrap_or(0);
                                }
                            }
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            if let Ok(v) = serde_json::from_slice::<Value>(&buf[he..he + content_len]) {
                                tts_b_c.lock().push(v);
                            }
                            break;
                        }
                    }
                }
                let mut body = Vec::new();
                body.extend_from_slice(b"WIFEPCM1");
                body.extend_from_slice(&24000u32.to_le_bytes());
                body.extend_from_slice(&1u16.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&[1u8; 64]);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let rt = tokio::runtime::Runtime::new().unwrap();
        let tts_m = Arc::clone(&tts_bodies);
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: Bus::new(),
            tts: Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
                tts_m.lock().push(payload.clone());
                on_chunk(AudioChunk {
                    pcm: vec![1u8; 64],
                    sample_rate: 24000,
                    channels: 1,
                    spatial: None,
                    scene: None,
                })
            }))),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "kai_ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        pipe.set_voice_dir("voices/kai");

        // 1. Direct Japanese `voice` feeds Zonos3 cleanly and sanitizes laugh-trap sobs
        let (pcm, sr, ch) = rt
            .block_on(pipe.synthesize_oneshot_pcm_with_voice(
                fx("oneshot_gn_zh"),
                Some(fx("ja_oneshot_input")),
                "languid",
                fx("lang_ja"),
            ))
            .expect("oneshot synthesis with Japanese voice should succeed");

        assert_eq!((sr, ch), (24000, 1));
        assert_eq!(pcm.len(), 128);
        let sent = tts_bodies.lock().clone();
        assert_eq!(sent.len(), 2, "expected 2 Japanese clauses, got {sent:?}");
        assert_eq!(sent[0]["text"], json!(fx("ja_oyasumi")));
        assert_eq!(sent[1]["text"], json!(fx("ja_saki_neru")));
        for req in &sent {
            assert_eq!(req["ref_lang"], json!("ja"));
            assert_eq!(req["text_lang"], json!("ja"));
            assert_eq!(req["emotion"], json!("languid"));
            assert_eq!(req["voice_dir"], json!("voices/kai"));
        }

        // 2. Bilingual role missing valid target-language voice rejects cleanly without sending Chinese to Zonos3
        tts_bodies.lock().clear();
        let missing_res = rt.block_on(pipe.synthesize_oneshot_pcm_with_voice(
            fx("oneshot_missing_ja"),
            None,
            "general",
            fx("lang_ja_alt"),
        ));
        assert!(missing_res.is_err());
        assert!(tts_bodies.lock().is_empty(), "must never send Chinese text to Japanese Zonos3");

        stop_tts.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(tts_addr);
        let _ = tts_handle.join();
    }

    #[test]
    fn test_streaming_splitter_merges_short_ellipsis_opening() {
        // 1-2 char ellipsis openers (with leading parens/Markdown) must merge into the next clause.
        for sample in [
            fx("ell_1"),
            fx("ell_2"),
            fx("ell_3"),
        ] {
            let mut sp = StreamingSplitter::default();
            let mut segs = sp.feed(sample);
            segs.extend(sp.flush());
            assert_eq!(
                segs.len(),
                1,
                "short ellipsis opener should merge into next clause for {sample:?}, got {segs:?}"
            );
            assert_eq!(segs[0], sample);
        }
    }

    #[test]
    fn test_voice_out_sync_releases_reply_delta_on_play_chunk_and_instant_in_text_mode() {
        use std::io::{Read, Write};
        use std::sync::atomic::AtomicUsize;

        // 1. Text-only silent mode: emit Topic::Reply immediately on text().
        let (silent_pipe, _sink, silent_replies, _silent_rt) = make_pipe(None, None);
        let silent_turn = Turn::new("user", fx("user_silent_test"));
        assert!(silent_pipe.begin(&silent_turn, &Control::default()));
        silent_pipe.text(&silent_turn, fx("silent_immediate"));
        {
            let evs = silent_replies.lock();
            assert_eq!(evs.len(), 1);
            assert_eq!(evs[0]["delta"], json!(fx("silent_immediate")));
            assert_eq!(evs[0]["final"], json!(false));
        }
        silent_pipe.end(&silent_turn);
        assert_eq!(silent_replies.lock().last().unwrap()["final"], json!(true));

        // 2. Voiced mode: release each clause delta only when its audio enters play_chunk.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_c = Arc::clone(&stop_srv);
        let srv_handle = std::thread::spawn(move || {
            while !stop_srv_c.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_srv_c.load(Ordering::Relaxed) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                    content_len = rest.trim().parse().unwrap_or(0);
                                }
                            }
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            break;
                        }
                    }
                }
                if header_end.is_none() {
                    continue;
                }
                let mut body = Vec::new();
                body.extend_from_slice(b"WIFEPCM1");
                body.extend_from_slice(&24000u32.to_le_bytes());
                body.extend_from_slice(&1u16.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&[0u8; 64]);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        struct StepGateSink {
            calls: AtomicUsize,
            entered_tx: mpsc::Sender<usize>,
            allow_up_to: Arc<AtomicUsize>,
            fail_drain: AtomicBool,
        }
        impl AudioSink for StepGateSink {
            fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                let _ = self.entered_tx.send(n);
                while self.allow_up_to.load(Ordering::Acquire) < n && !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Ok(!cancel.load(Ordering::Relaxed))
            }
            fn drain(&self, _turn: i64, _cancel: &AtomicBool) -> Delivery {
                if self.fail_drain.load(Ordering::Acquire) {
                    Delivery::Failed
                } else {
                    Delivery::Played
                }
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let replies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let r_c = Arc::clone(&replies);
        bus.on(Topic::Reply, Arc::new(move |v| r_c.lock().push(v.clone())));
        let (done_tx, done_rx) = mpsc::channel();
        bus.on(
            Topic::ReplyAudioDone,
            Arc::new(move |v| {
                let _ = done_tx.send(v.clone());
            }),
        );

        let (entered_tx, entered_rx) = mpsc::channel();
        let allow_up_to = Arc::new(AtomicUsize::new(0));
        let sink = Arc::new(StepGateSink {
            calls: AtomicUsize::new(0),
            entered_tx,
            allow_up_to: Arc::clone(&allow_up_to),
            fail_drain: AtomicBool::new(false),
        });
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus,
            tts: Some(TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
                on_chunk(AudioChunk {
                    pcm: vec![0u8; 64],
                    sample_rate: 24000,
                    channels: 1,
                    spatial: None,
                    scene: None,
                })
            }))),
            sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });

        let turn = Turn::new("user", fx("user_av_sync"));
        turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.text(&turn, fx("sync_c1"));

        // Wait for clause 1 to enter play_chunk: only clause 1 delta should be released.
        assert_eq!(
            entered_rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap(),
            1
        );
        {
            let evs = replies.lock();
            assert_eq!(evs.len(), 1, "only clause 1 should be released on play_chunk #1: {evs:?}");
            assert_eq!(evs[0]["delta"], json!(fx("sync_c1")));
            assert_eq!(evs[0]["text"], json!(fx("sync_c1")));
            assert_eq!(evs[0]["final"], json!(false));
        }

        // Clause 1 is already in playback when the mind emits clause 2.
        pipe.text(&turn, fx("sync_c2"));
        pipe.end(&turn);
        // Release clause 1 and wait for clause 2 to enter play_chunk before asserting clause 2 delta.
        allow_up_to.store(1, Ordering::Release);
        assert_eq!(
            entered_rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap(),
            2
        );
        {
            let evs = replies.lock();
            assert_eq!(evs.len(), 2, "clause 2 should be released on play_chunk #2: {evs:?}");
            assert_eq!(evs[1]["delta"], json!(fx("sync_c2")));
            assert_eq!(evs[1]["text"], json!(fx("sync_both")));
            assert_eq!(evs[1]["final"], json!(false));
        }

        // Release clause 2 and await completion: final=true carries full ordered text.
        allow_up_to.store(2, Ordering::Release);
        done_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("ReplyAudioDone should fire");
        {
            let evs = replies.lock();
            assert_eq!(evs.len(), 3, "expected 2 deltas + 1 final: {evs:?}");
            assert_eq!(evs[2]["final"], json!(true));
            assert_eq!(evs[2]["text"], json!(fx("sync_both")));
        }

        let cached = pipe.cached_turn_pcm(turn.id, fx("sync_both")).unwrap();
        assert!(!cached.0.is_empty());
        assert!(pipe.cached_turn_pcm(turn.id + 1, fx("sync_both")).is_none());

        // Device write fails on drain after enqueue; must not record as spoken or cache audio.
        allow_up_to.store(usize::MAX, Ordering::Release);
        sink.fail_drain.store(true, Ordering::Release);
        let db = Arc::new(Database::open(":memory:").unwrap());
        let event = db.add_event("output", "ABCD", "she", Some(1.), Default::default()).unwrap();
        let failed = Turn::new("user", "A");
        assert!(pipe.begin(&failed, &Control::default()));
        let playback = pipe.playback(failed.id).unwrap();
        playback.lock().link(db.clone(), event, false);
        let done = playback.lock().completion();
        pipe.text(&failed, "ABCD");
        pipe.end(&failed);
        let result = done_rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(result["played"], false);
        assert_eq!(result["audio_status"], "failed");
        assert_eq!(done.try_recv().unwrap(), "failed");
        let saved = db.event(event).unwrap();
        assert_eq!(saved.kind, "output");
        assert_eq!(saved.meta["played"], "failed");
        assert!(pipe.cached_turn_pcm(failed.id, "ABCD").is_none());

        // 3. TTS failure fallback: still emits ordered text and final=true without hanging.
        stop_srv.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        let _ = srv_handle.join();

        let (fb_pipe, _fb_sink, fb_replies, _fb_rt) =
            make_pipe(None, Some(TTSClient::unavailable()));
        let (fb_done_tx, fb_done_rx) = mpsc::channel();
        fb_pipe.bus.on(
            Topic::ReplyAudioDone,
            Arc::new(move |v| {
                let _ = fb_done_tx.send(v.clone());
            }),
        );
        let fb_turn = Turn::new("user", fx("user_fb_test"));
        fb_turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
        assert!(fb_pipe.begin(&fb_turn, &Control::default()));
        fb_pipe.text(&fb_turn, fx("fb_text"));
        fb_pipe.end(&fb_turn);
        fb_done_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("fallback turn must complete without hanging");
        let fb_evs = fb_replies.lock();
        assert!(
            fb_evs.iter().any(|e| e["final"] == json!(true)
                && e["text"] == json!(fx("fb_text"))),
            "fallback must deliver complete final text: {fb_evs:?}"
        );
    }

    #[test]
    fn test_synthesize_oneshot_pcm_carries_binaural_spatial_scene_and_stereo() {
        use std::io::{Read, Write};

        let tts_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let tts_addr = tts_listener.local_addr().unwrap();
        let tts_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let tts_b_c = Arc::clone(&tts_bodies);
        let stop_tts = Arc::new(AtomicBool::new(false));
        let stop_tts_c = Arc::clone(&stop_tts);
        let tts_handle = std::thread::spawn(move || {
            while !stop_tts_c.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = tts_listener.accept() else {
                    break;
                };
                if stop_tts_c.load(Ordering::Relaxed) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_len = 0usize;
                let mut header_end = None;
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                    content_len = rest.trim().parse().unwrap_or(0);
                                }
                            }
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            if let Ok(v) = serde_json::from_slice::<Value>(&buf[he..he + content_len]) {
                                tts_b_c.lock().push(v);
                            }
                            break;
                        }
                    }
                }
                if header_end.is_none() {
                    continue;
                }
                // Return 44.1 kHz 2-channel binaural stereo WIFEPCM1.
                let mut body = Vec::new();
                body.extend_from_slice(b"WIFEPCM1");
                body.extend_from_slice(&44100u32.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&2u16.to_le_bytes());
                body.extend_from_slice(&[2u8; 128]);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let rt = tokio::runtime::Runtime::new().unwrap();
        let tts_m2 = Arc::clone(&tts_bodies);
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: Bus::new(),
            tts: Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
                tts_m2.lock().push(payload.clone());
                on_chunk(AudioChunk {
                    pcm: vec![2u8; 128],
                    sample_rate: 44100,
                    channels: 2,
                    spatial: None,
                    scene: None,
                })
            }))),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "kai_ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        pipe.set_voice_dir("voices/kai");

        // 1. Default everyday emotion -> 2-ch 44.1 kHz + everyday_beside_right.
        let (_pcm1, sr1, ch1) = rt
            .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_gm_sensei"), "general", fx("lang_zh")))
            .expect("general oneshot stereo");
        assert_eq!((sr1, ch1), (44100, 2));

        // 2. shy / affectionate -> pulls closeness nearer and selects close binaural scene.
        let (_pcm2, sr2, ch2) = rt
            .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_shy"), "shy", fx("lang_zh")))
            .expect("shy oneshot stereo");
        assert_eq!((sr2, ch2), (44100, 2));

        // 3. aroused -> ultra-close 2 cm ASMR binaural positioning.
        let (_pcm3, sr3, ch3) = rt
            .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_aroused"), "aroused", fx("lang_zh")))
            .expect("aroused oneshot stereo");
        assert_eq!((sr3, ch3), (44100, 2));

        // 4. Inherit currently active left spatial state.
        {
            let mut last = pipe.last_tts_options.lock();
            last.side = "left".into();
            last.scene = "asmr_ear_left".into();
            last.closeness = Some(0.92);
        }
        let (_pcm4, sr4, ch4) = rt
            .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_left_ear"), "affectionate", fx("lang_zh")))
            .expect("inherited left oneshot stereo");
        assert_eq!((sr4, ch4), (44100, 2));

        stop_tts.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(tts_addr);
        let _ = tts_handle.join();

        let sent = tts_bodies.lock().clone();
        assert_eq!(sent.len(), 4);
        assert_eq!(sent[0]["scene"], json!("everyday_beside_right"));
        assert_eq!(sent[0]["side"], json!("right"));
        assert!(sent[0]["closeness"].as_f64().unwrap() >= 0.2);

        assert_eq!(sent[1]["scene"], json!("close_beside_right"));
        assert!(sent[1]["closeness"].as_f64().unwrap() >= 0.65);

        assert_eq!(sent[2]["scene"], json!("asmr_nsfw_2cm_right"));
        assert_eq!(sent[2]["asmr_mode"], json!(true));
        assert!(sent[2]["closeness"].as_f64().unwrap() >= 0.95);

        assert_eq!(sent[3]["scene"], json!("asmr_ear_left"));
        assert_eq!(sent[3]["side"], json!("left"));
        assert!(sent[3]["closeness"].as_f64().unwrap() >= 0.92);
    }

    #[test]
    fn test_bilingual_voice_first_parallel_streaming_and_follow_beat_presynth() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_srv);
        let tts_texts = Arc::new(Mutex::new(Vec::<String>::new()));
        let tts_texts_bg = Arc::clone(&tts_texts);

        let srv = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let header_end;
                loop {
                    let n = stream.read(&mut buf).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = p + 4;
                        let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
                        let clen = head
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.trim().eq_ignore_ascii_case("content-length").then(|| v.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        while raw.len() < header_end + clen {
                            let n2 = stream.read(&mut buf).unwrap_or(0);
                            if n2 == 0 { break; }
                            raw.extend_from_slice(&buf[..n2]);
                        }
                        let path = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
                        let body: Value = serde_json::from_slice(&raw[header_end..header_end + clen.min(raw.len() - header_end)])
                            .unwrap_or_else(|_| json!({}));
                        if path.contains("/tts/stream") {
                            tts_texts_bg.lock().push(body["text"].as_str().unwrap_or("").to_string());
                            let mut pcm = Vec::from(*b"WIFEPCM1");
                            pcm.extend_from_slice(&44100u32.to_le_bytes());
                            pcm.extend_from_slice(&2u16.to_le_bytes());
                            pcm.extend_from_slice(&2u16.to_le_bytes());
                            pcm.extend_from_slice(&[0u8; 64]);
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                pcm.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&pcm);
                        }
                        break;
                    }
                }
            }
        });

        struct CountingSink {
            played: Mutex<Vec<usize>>,
        }
        impl AudioSink for CountingSink {
            fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(false);
                }
                self.played.lock().push(chunk.pcm.len());
                Ok(true)
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let replies = Arc::new(Mutex::new(Vec::new()));
        let r_clone = Arc::clone(&replies);
        bus.on(
            Topic::Reply,
            Arc::new(move |v| {
                r_clone.lock().push(v.clone());
            }),
        );
        let texts_m = Arc::clone(&tts_texts);
        let tts = Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
            if let Some(t) = payload["text"].as_str() {
                texts_m.lock().push(t.to_string());
            }
            on_chunk(AudioChunk {
                pcm: vec![0u8; 128],
                sample_rate: 44100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        })));
        let sink = Arc::new(CountingSink {
            played: Mutex::new(Vec::new()),
        });
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus,
            tts,
            sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let clause_ends = Arc::new(Mutex::new(Vec::<String>::new()));
        let ce_bg = Arc::clone(&clause_ends);
        pipe.bus.on(
            Topic::ReplyClauseEnd,
            Arc::new(move |v| {
                if let Some(t) = v.get("text").and_then(Value::as_str) {
                    ce_bg.lock().push(t.to_string());
                }
            }),
        );
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        pipe.bus.on(
            Topic::ReplyAudioDone,
            Arc::new(move |_| {
                let _ = done_tx.send(());
            }),
        );

        // 1. Route B non-blocking voice-first playback: voice clauses synthesize AND play audio IMMEDIATELY
        //    without blocking on Chinese subtitles, and async subtitle publishes cleanly when ready.
        let turn = Turn::new("user", fx("user_back"));
        {
            let mut ctx = turn.context.lock().unwrap();
            ctx.insert("channel".into(), json!("voice"));
            ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
            ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
        }
        let ctrl = Control::default();
        assert!(pipe.begin(&turn, &ctrl));
        pipe.begin_bilingual_direct(&turn, "");
        pipe.stage_voice_for_kana(&turn, fx("bi_ja_1"));
        pipe.stage_voice_for_kana(&turn, fx("bi_ja_2"));
        let full_bi_ja = format!("{}{}", fx("bi_ja_1"), fx("bi_ja_2"));
        pipe.commit_voice_with_kana(&turn, &full_bi_ja, None);

        // Wait until Zonos3 has synthesized AND AudioSink has ALREADY played audio while subtitle hasn't arrived!
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while (tts_texts.lock().len() < 2 || sink.played.lock().is_empty())
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            tts_texts.lock().clone(),
            vec![fx("bi_ja_1").to_string(), fx("bi_ja_2").to_string()],
            "voice clauses must start Zonos3 synthesis immediately in parallel before subtitle arrives"
        );
        assert!(
            !sink.played.lock().is_empty(),
            "Route B playback must play first audio packet IMMEDIATELY without waiting for Chinese subtitle"
        );
        assert!(
            replies.lock().is_empty(),
            "must NOT emit empty Topic::Reply before Chinese subtitle arrives"
        );

        // Async subtitle finishes and publishes cleanly via publish_bilingual_subtitle
        assert!(pipe.publish_bilingual_subtitle(
            turn.id,
            false,
            0,
            fx("bi_zh_sub"),
            &turn.cancel,
        ));
        pipe.end(&turn);

        done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("bilingual stream done");
        let rep_list = replies.lock().clone();
        assert!(
            rep_list.iter().all(|v| !v["text"].as_str().unwrap_or("").is_empty()),
            "no empty subtitle allowed: {rep_list:?}"
        );
        let final_msg = rep_list.last().cloned().expect("final reply");
        assert_eq!(rep_list.iter().filter(|v| v["final"] == true).count(), 1);
        assert_eq!(final_msg["text"], json!(fx("bi_zh_sub")));
        assert_eq!(final_msg["final"], json!(true));
        assert!(pipe.cached_turn_pcm(turn.id, fx("bi_zh_sub")).is_some());
        assert!(pipe.cached_turn_voice(turn.id, fx("bi_zh_sub")).is_some());
        // Cancelled/stale turn subtitle must be rejected without flashing
        let stale_cancel = AtomicBool::new(true);
        assert!(!pipe.publish_bilingual_subtitle(turn.id, false, 0, fx("stale_sub_late"), &stale_cancel));
        assert!(!pipe.publish_bilingual_subtitle(turn.id + 999, false, 0, fx("stale_sub_wrong"), &turn.cancel));
        assert!(!replies.lock().iter().any(|v| {
            let t = v["text"].as_str().unwrap_or("");
            t.contains(fx("stale_sub_late")) || t.contains(fx("stale_sub_wrong"))
        }));

        // 2. Bilingual follow_beat pre-synthesis during pause_ms gap:
        //    Beat 2 voice is synthesized into buffer during gap, NOT played until deliver_follow_beat;
        //    deliver_follow_beat plays immediately without hitting TTS again.
        tts_texts.lock().clear();
        replies.lock().clear();
        sink.played.lock().clear();
        let fb_turn = Turn::new("user", fx("user_going_out"));
        {
            let mut ctx = fb_turn.context.lock().unwrap();
            ctx.insert("channel".into(), json!("voice"));
            ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
            ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
        }
        assert!(pipe.begin(&fb_turn, &ctrl));
        pipe.begin_bilingual_direct(&fb_turn, "");
        pipe.stage_voice_for_kana(&fb_turn, fx("ja_matte"));
        pipe.commit_voice_with_kana(&fb_turn, fx("ja_matte"), None);
        pipe.push_bilingual_reply_piece(&fb_turn, fx("zh_wait"));
        pipe.finish_bilingual_reply(&fb_turn, fx("zh_wait"));
        pipe.set_follow_beat(fb_turn.id, 900, fx("zh_coming"), Some(fx("ja_coming")));
        pipe.open_beat_gap(fb_turn.id);

        // During pause_ms gap: beat 2 voice MUST be pre-synthesized, but NOT played or displayed yet!
        let gap_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while tts_texts.lock().len() < 2 && std::time::Instant::now() < gap_deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            tts_texts.lock().clone(),
            vec![fx("ja_matte").to_string(), fx("ja_coming").to_string()],
            "follow_beat.voice must pre-synthesize during pause_ms gap"
        );
        let played_before_deliver = sink.played.lock().len();
        assert!(
            !replies.lock().iter().any(|v| v["text"] == json!(fx("zh_coming"))),
            "beat 2 text must wait until pause_ms expires"
        );

        // Now pause_ms expires -> deliver beat 2 from pre-synthesized buffer
        pipe.begin_follow_beat(fb_turn.id, 900);
        pipe.deliver_follow_beat(&fb_turn, fx("zh_coming"));
        pipe.end(&fb_turn);
        done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("follow_beat stream done");
        assert!(sink.played.lock().len() > played_before_deliver, "pre-synthesized beat 2 must play");
        assert_eq!(tts_texts.lock().len(), 2, "must reuse pre-synth buffer without re-calling TTS");
        let fb_final = replies.lock().last().cloned().expect("follow_beat final");
        assert_eq!(fb_final["follow_beat"], json!(true));
        assert_eq!(fb_final["text"], json!(fx("zh_wait_coming")));
        assert!(pipe.cached_turn_pcm(fb_turn.id, fx("zh_wait_coming")).is_some());
        assert!(pipe.cached_turn_pcm(fb_turn.id, fx("zh_coming")).is_none());

        // Beat 2 subtitle arrives first; beat 1 arrives after full playback and must not overwrite beat 2 alone.
        replies.lock().clear();
        let late = Turn::new("user", "M");
        late.context.lock().unwrap().insert("text_lang".into(), json!(fx("lang_ja_alt")));
        assert!(pipe.begin(&late, &ctrl));
        pipe.begin_bilingual_direct(&late, "");
        pipe.stage_voice_for_kana(&late, fx("ja_matte"));
        pipe.commit_voice_with_kana(&late, fx("ja_matte"), None);
        pipe.set_follow_beat(late.id, 900, "", Some(fx("ja_coming")));
        assert!(pipe.open_beat_gap(late.id));
        assert!(pipe.publish_bilingual_subtitle(late.id, true, 900, "B", &late.cancel));
        assert!(replies.lock().is_empty());
        pipe.begin_follow_beat(late.id, 900);
        pipe.deliver_follow_beat(&late, "");
        pipe.end(&late);
        done_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(replies.lock().iter().all(|v| v["final"] != true));
        assert!(pipe.publish_bilingual_subtitle(late.id, false, 0, "A", &late.cancel));
        assert!(!pipe.publish_bilingual_subtitle(late.id, false, 0, "C", &late.cancel));
        let events = replies.lock().clone();
        assert_eq!(events.iter().filter(|v| v["final"] == true).count(), 1);
        assert!(events.iter().all(|v| v["text"] != "A"));
        assert_eq!(events.last().unwrap()["text"], "A\nB");
        assert_eq!(pipe.mobile_reply_text(late.id).as_deref(), Some("A\nB"));
        assert!(pipe.cached_turn_pcm(late.id, "A\nB").is_some());
        assert_eq!(pipe.cached_turn_voice(late.id, "A\nB").as_deref(), Some(fx("ja_matte_coming")));

        // 3. Interrupt during pause_ms gap discards pre-synthesized buffer and records held_back
        tts_texts.lock().clear();
        replies.lock().clear();
        let int_turn = Turn::new("user", fx("user_wait"));
        {
            let mut ctx = int_turn.context.lock().unwrap();
            ctx.insert("channel".into(), json!("voice"));
            ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
            ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
        }
        assert!(pipe.begin(&int_turn, &ctrl));
        pipe.begin_bilingual_direct(&int_turn, "");
        pipe.stage_voice_for_kana(&int_turn, fx("ja_etto"));
        pipe.commit_voice_with_kana(&int_turn, fx("ja_etto"), None);
        pipe.push_bilingual_reply_piece(&int_turn, fx("zh_um"));
        pipe.finish_bilingual_reply(&int_turn, fx("zh_um"));
        pipe.set_follow_beat(int_turn.id, 1100, fx("zh_tmrw_umbrella"), Some(fx("ja_tmrw_umbrella")));
        pipe.open_beat_gap(int_turn.id);
        let int_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while tts_texts.lock().len() < 2 && std::time::Instant::now() < int_deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let held = pipe.interrupt_beat_gap().expect("interrupt in gap must return held_back");
        assert!(held.follow_beat);
        assert_eq!(held.unspoken, fx("zh_tmrw_umbrella"));
        assert!(!replies.lock().iter().any(|v| v["text"] == json!(fx("zh_tmrw_umbrella"))));

        stop_srv.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        let _ = srv.join();
    }

    #[test]
    fn tier1_cue_cache_shuffle_bag_pre_speech_mask_and_sidechain_bus() {
        // 1. Multi-variant CueAudioCache rotates across 5 variants without consecutive repeats.
        let cache = CueAudioCache::new();
        for i in 1u8..=5u8 {
            let chunk = AudioChunk {
                pcm: vec![i; 44_100 * 4 / 2], // 500 ms stereo PCM16
                sample_rate: 44_100,
                channels: 2,
                spatial: None,
                scene: None,
            };
            cache.insert_variant("think_hold", "general", chunk);
        }
        assert_eq!(cache.variant_count("think_hold", "general"), 5);
        let mut seen = Vec::new();
        for _ in 0..10 {
            let c = cache.get("think_hold", "general").unwrap();
            seen.push(c.pcm[0]);
        }
        for w in seen.windows(2) {
            assert_ne!(w[0], w[1], "shuffle-bag must never repeat consecutively: {seen:?}");
        }
        let mut first_cycle = seen[..5].to_vec();
        first_cycle.sort_unstable();
        assert_eq!(first_cycle, vec![1, 2, 3, 4, 5], "first cycle must cover all 5 variants");

        // 2. Pre-speech latency mask trims to 300-380 ms and fades edges cleanly to zero.
        let mask = prepare_pre_speech_mask(&cache, "general", 360).expect("pre-speech mask");
        let frames = mask.pcm.len() / 4;
        assert!(
            frames >= 13_000 && frames <= 17_640,
            "pre-speech mask should be ~300-400 ms, got {frames} frames"
        );
        let first_l = i16::from_le_bytes([mask.pcm[0], mask.pcm[1]]);
        let last_l = i16::from_le_bytes([mask.pcm[mask.pcm.len() - 4], mask.pcm[mask.pcm.len() - 3]]);
        assert_eq!(first_l, 0, "pre-speech mask must fade in from 0");
        assert_eq!(last_l, 0, "pre-speech mask must fade out to 0");

        // 3. Empty cue cache returns None (never synthesizes white noise).
        let empty_cache = CueAudioCache::new();
        assert!(prepare_pre_speech_mask(&empty_cache, "general", 360).is_none());
    }

    #[test]
    fn v59_voice_kana_synthesizes_kana_with_text_normalization_false_while_preserving_kanji_heard() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let captured_texts = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_norm = Arc::new(Mutex::new(Vec::<Option<bool>>::new()));
        let t_cb = Arc::clone(&captured_texts);
        let n_cb = Arc::clone(&captured_norm);
        let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
            let txt = payload["text"].as_str().unwrap_or("").to_string();
            let norm = payload["motion"]["text_normalization"].as_bool();
            t_cb.lock().push(txt);
            n_cb.lock().push(norm);
            emit(AudioChunk {
                pcm: vec![1u8; 4410 * 4],
                sample_rate: 44_100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });

        let render_fx: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();
        let target: Value = serde_json::from_str(
            render_fx["v59_ja_single_kana_req"]["validate_target"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let kanji_voice = target["voice"].as_str().unwrap();
        let kana_voice = target["voice_kana"].as_str().unwrap();

        let mut turn = Turn::new("user", "when?");
        turn.input_is_text = false;
        turn.voice = true;
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.stage_voice_for_kana(&turn, kanji_voice);
        pipe.commit_voice_with_kana(&turn, kanji_voice, Some(kana_voice));
        pipe.end(&turn);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while pipe.is_speaking() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let synth = captured_texts.lock().clone();
        assert_eq!(synth.len(), 1, "expected 1 synthesized kana clause: {synth:?}");
        assert_eq!(synth[0], kana_voice, "ZONOS3 must synthesize from voice_kana");
        assert_eq!(
            captured_norm.lock().clone(),
            vec![Some(false)],
            "voice_kana synthesis must set text_normalization=false"
        );
        assert_eq!(
            pipe.heard(turn.id),
            kanji_voice,
            "heard tracking must retain original kanji voice verbatim"
        );
        bus.stop();
    }

    #[test]
    fn v59_p0_3_partition_heard_labels_monotonic_non_empty_and_pure_kana_streaming() {
        let fx: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();
        let target: Value = serde_json::from_str(
            fx["v59_ja_single_kana_req"]["validate_target"].as_str().unwrap(),
        )
        .unwrap();
        let orig = target["voice"].as_str().unwrap();
        // Simulate kana expansion producing 3 synth clauses for 1 original clause.
        let synth_clauses = vec![
            "aaaaaaaaaa".to_string(),
            "bbbbbbbbbbbb".to_string(),
            "cccccccc".to_string(),
        ];
        let labels = partition_heard_labels(orig, &synth_clauses);
        assert_eq!(labels.len(), synth_clauses.len());
        for (i, lbl) in labels.iter().enumerate() {
            assert!(!lbl.is_empty(), "clause {i} heard_label must be non-empty");
        }
        assert_eq!(labels.concat(), orig, "concatenation must equal orig verbatim");

        // Verify pure-kana sentence streams immediately during stage_voice_for_kana without waiting for commit.
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let dispatched_during_stage = Arc::new(Mutex::new(Vec::<String>::new()));
        let d_cb = Arc::clone(&dispatched_during_stage);
        let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
            d_cb.lock()
                .push(payload["text"].as_str().unwrap_or("").to_string());
            emit(AudioChunk {
                pcm: vec![1u8; 4410 * 4],
                sample_rate: 44_100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let pure_kana = fx["aux_sub_payload"]["voice_text"].as_str().unwrap();
        let pure_kana_sentence = format!("{pure_kana}!");
        let mut turn = Turn::new("user", "hi");
        turn.input_is_text = false;
        turn.voice = true;
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.stage_voice_for_kana(&turn, &pure_kana_sentence);
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while dispatched_during_stage.lock().is_empty() && std::time::Instant::now() < dl {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            dispatched_during_stage.lock().len(),
            1,
            "pure-kana clause must dispatch to TTS immediately during stage_voice_for_kana"
        );
        // Subsequent commit with no kana must NOT double-dispatch the already-streamed clause.
        pipe.commit_voice_with_kana(&turn, &pure_kana_sentence, None);
        pipe.end(&turn);
        let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while pipe.is_speaking() && std::time::Instant::now() < dl2 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            dispatched_during_stage.lock().len(),
            1,
            "commit_voice_with_kana must not duplicate already-streamed pure-kana clause"
        );
        bus.stop();
    }

    #[test]
    fn v59_p0_5_voice_kana_text_normalization_false_does_not_poison_beat2_or_next_turn() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let captured = Arc::new(Mutex::new(Vec::<(String, Option<bool>)>::new()));
        let cap_cb = Arc::clone(&captured);
        let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
            let txt = payload["text"].as_str().unwrap_or("").to_string();
            let norm = payload["motion"]["text_normalization"]
                .as_bool()
                .or_else(|| payload["static_pose"]["text_normalization"].as_bool());
            cap_cb.lock().push((txt, norm));
            emit(AudioChunk {
                pcm: vec![1u8; 4410 * 4],
                sample_rate: 44_100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let fx: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();
        let target: Value = serde_json::from_str(
            fx["v59_ja_single_kana_req"]["validate_target"].as_str().unwrap(),
        )
        .unwrap();
        let kanji_voice = target["voice"].as_str().unwrap();
        let kana_voice = target["voice_kana"].as_str().unwrap();
        let pure_kana = fx["aux_sub_payload"]["voice_text"].as_str().unwrap();

        // Turn 1: Beat 1 WITH voice_kana, Beat 2 WITHOUT voice_kana.
        let mut t1 = Turn::new("user", "when?");
        t1.input_is_text = false;
        t1.voice = true;
        if let Ok(mut ctx) = t1.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin(&t1, &Control::default()));
        pipe.stage_voice_for_kana(&t1, kanji_voice);
        pipe.commit_voice_with_kana(&t1, kanji_voice, Some(kana_voice));
        pipe.set_follow_beat(t1.id, 800, pure_kana, Some(pure_kana));
        assert!(pipe.open_beat_gap(t1.id));
        pipe.begin_follow_beat(t1.id, 800);
        pipe.deliver_follow_beat(&t1, pure_kana);
        pipe.end(&t1);
        let dl1 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while pipe.is_speaking() && std::time::Instant::now() < dl1 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Verify last_tts_options was NOT poisoned with text_normalization=false.
        let last_norm = pipe
            .last_tts_options
            .lock()
            .motion
            .as_ref()
            .and_then(|m| m.get("text_normalization"))
            .and_then(Value::as_bool);
        assert_ne!(last_norm, Some(false), "last_tts_options must never be poisoned with text_normalization=false");

        // Turn 2: plain JA turn WITHOUT voice_kana.
        let mut t2 = Turn::new("user", "hello");
        t2.input_is_text = false;
        t2.voice = true;
        if let Ok(mut ctx) = t2.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin(&t2, &Control::default()));
        pipe.stage_voice_for_kana(&t2, pure_kana);
        pipe.commit_voice_with_kana(&t2, pure_kana, None);
        pipe.end(&t2);
        let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while pipe.is_speaking() && std::time::Instant::now() < dl2 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let calls = captured.lock().clone();
        assert_eq!(calls.len(), 3, "expected Beat 1, Beat 2, and Turn 2 TTS calls: {calls:?}");
        assert_eq!(calls[0].1, Some(false), "Beat 1 with voice_kana must set text_normalization=false");
        assert_ne!(calls[1].1, Some(false), "Beat 2 without voice_kana must NOT inherit text_normalization=false");
        assert_ne!(calls[2].1, Some(false), "Turn 2 without voice_kana must NOT inherit text_normalization=false");
        bus.stop();
    }

    #[test]
    fn v59_p1_7_unvoiced_route_b_ja_streams_reply_deltas_and_records_heard() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let replies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let r_cb = Arc::clone(&replies);
        let _sub = bus.subscribe(Topic::Reply, Arc::new(move |v| r_cb.lock().push(v.clone())));

        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        });
        let fx: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();
        let target: Value = serde_json::from_str(
            fx["v59_ja_single_kana_req"]["validate_target"].as_str().unwrap(),
        )
        .unwrap();
        let kanji_voice = target["voice"].as_str().unwrap();
        let mid = kanji_voice.char_indices().nth(4).map(|(i, _)| i).unwrap();

        let mut turn = Turn::new("user", "when?");
        turn.input_is_text = true;
        turn.voice = false;
        if let Ok(mut ctx) = turn.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin_text_only(&turn, &Control::default()));
        pipe.stage_voice_for_kana(&turn, &kanji_voice[..mid]);
        pipe.stage_voice_for_kana(&turn, &kanji_voice[mid..]);
        pipe.commit_voice_with_kana(&turn, kanji_voice, None);
        pipe.end(&turn);

        let seen = replies.lock().clone();
        let deltas: Vec<&str> = seen
            .iter()
            .filter(|v| v["final"] == false)
            .filter_map(|v| v["delta"].as_str())
            .collect();
        assert_eq!(deltas.len(), 2, "unvoiced Route-B JA must stream Topic::Reply deltas: {seen:?}");
        assert_eq!(deltas.concat(), kanji_voice);
        assert_eq!(
            pipe.heard(turn.id),
            kanji_voice,
            "unvoiced Route-B JA must record cur.heard verbatim"
        );
        let displayed = turn
            .context
            .lock()
            .unwrap()
            .get("displayed_text")
            .and_then(Value::as_str)
            .map(str::to_string);
        assert_eq!(displayed.as_deref(), Some(kanji_voice));
        bus.stop();
    }

    #[test]
    fn v59_r2_p1_1_inter_clause_whitespace_between_pure_kana_clauses_never_duplicates() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let captured = Arc::new(Mutex::new(Vec::<(String, Option<bool>)>::new()));
        let cap_cb = Arc::clone(&captured);
        let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
            let txt = payload["text"].as_str().unwrap_or("").to_string();
            let norm = payload["motion"]["text_normalization"]
                .as_bool()
                .or_else(|| payload["static_pose"]["text_normalization"].as_bool());
            cap_cb.lock().push((txt, norm));
            emit(AudioChunk {
                pcm: vec![1u8; 4410 * 4],
                sample_rate: 44_100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });

        let fx: Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/wife_render_cjk.json"
        ))
        .unwrap();
        let target: Value = serde_json::from_str(
            fx["v59_ja_single_kana_req"]["validate_target"].as_str().unwrap(),
        )
        .unwrap();
        let pure_kana_short = fx["aux_sub_payload"]["voice_text"].as_str().unwrap();
        let kanji_voice = target["voice"].as_str().unwrap();
        let kana_voice = target["voice_kana"].as_str().unwrap();

        // Clause 1 flushes at >=3 meaningful chars; Clause 2 (>=28 chars) follows an ASCII space
        // and flushes trimmed during stage_voice_for_kana.
        let clause1 = format!("{pure_kana_short}!");
        let clause2 = kana_voice.to_string();
        let two_clause_voice = format!("{clause1} {clause2}");

        let mut t1 = Turn::new("user", "bye");
        t1.input_is_text = false;
        t1.voice = true;
        if let Ok(mut ctx) = t1.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin(&t1, &Control::default()));
        pipe.stage_voice_for_kana(&t1, &two_clause_voice);
        let dl1 = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while captured.lock().len() < 2 && std::time::Instant::now() < dl1 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            captured.lock().len(),
            2,
            "both pure-kana clauses must flush during stage_voice_for_kana"
        );
        pipe.commit_voice_with_kana(&t1, &two_clause_voice, None);
        pipe.end(&t1);
        let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while pipe.is_speaking() && std::time::Instant::now() < dl2 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let t1_calls = std::mem::take(&mut *captured.lock());
        assert_eq!(
            t1_calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
            vec![clause1.as_str(), clause2.as_str()],
            "inter-clause space must never cause duplicate TTS synthesis"
        );
        assert_eq!(
            pipe.heard_and_unspoken(t1.id),
            (two_clause_voice.clone(), String::new()),
            "inter-clause space must never cause duplicate cur.heard entries or corrupt split_spoken_unspoken"
        );

        // Turn 2: two flushed pure-kana clauses separated by ASCII space, followed by a held kanji
        // clause overridden by voice_kana.
        let full_voice = format!("{clause1} {clause2} {kanji_voice}");
        let full_kana = format!("{clause1} {clause2} {kana_voice}");
        let mut t2 = Turn::new("user", "when?");
        t2.input_is_text = false;
        t2.voice = true;
        if let Ok(mut ctx) = t2.context.lock() {
            ctx.insert("her_lang".into(), json!("ja"));
        }
        assert!(pipe.begin(&t2, &Control::default()));
        pipe.stage_voice_for_kana(&t2, &format!("{clause1} {clause2} "));
        pipe.stage_voice_for_kana(&t2, kanji_voice);
        pipe.commit_voice_with_kana(&t2, &full_voice, Some(&full_kana));
        pipe.end(&t2);
        let dl3 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while pipe.is_speaking() && std::time::Instant::now() < dl3 {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let t2_calls = captured.lock().clone();
        assert_eq!(
            t2_calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
            vec![clause1.as_str(), clause2.as_str(), kana_voice],
            "kanji tail must synthesize once without replaying clause 2"
        );
        assert_ne!(t2_calls[0].1, Some(false));
        assert_ne!(t2_calls[1].1, Some(false));
        assert_eq!(
            t2_calls[2].1,
            Some(false),
            "kanji tail overridden by voice_kana must set text_normalization=false"
        );
        assert_eq!(
            pipe.heard_and_unspoken(t2.id),
            (full_voice.clone(), String::new()),
            "heard must preserve pure-kana prefix + verbatim kanji tail once each"
        );
        bus.stop();
    }

    #[test]
    fn voice_out_feeds_aec_reference_ring_and_recovers_on_hotswap_disconnect() {
        use std::sync::atomic::AtomicUsize;

        struct HotSwapTestSink {
            fail_first: AtomicBool,
            recoveries: AtomicUsize,
            played_chunks: AtomicUsize,
        }
        impl AudioSink for HotSwapTestSink {
            fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
                if cancel.load(Ordering::Acquire) {
                    return Ok(false);
                }
                if self.fail_first.swap(false, Ordering::AcqRel) {
                    anyhow::bail!("waveOutWrite failed with code 6");
                }
                self.played_chunks.fetch_add(1, Ordering::AcqRel);
                Ok(true)
            }
            fn drain(&self, _turn: i64, cancel: &AtomicBool) -> Delivery {
                if cancel.load(Ordering::Acquire) {
                    Delivery::Skipped
                } else {
                    Delivery::Played
                }
            }
            fn recover_device(&self, cancel: &AtomicBool) -> bool {
                if cancel.load(Ordering::Acquire) {
                    return false;
                }
                self.recoveries.fetch_add(1, Ordering::AcqRel);
                true
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let bus = Bus::new();
        let sink = Arc::new(HotSwapTestSink {
            fail_first: AtomicBool::new(true),
            recoveries: AtomicUsize::new(0),
            played_chunks: AtomicUsize::new(0),
        });
        let ring = Arc::new(AecReferenceRing::new());
        let tone_pcm: Vec<u8> = (0..1600)
            .flat_map(|i| {
                let s = (8000.0 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
                    as i16;
                s.to_le_bytes()
            })
            .collect();
        let tts = TTSClient::with_mock(Arc::new(move |_payload, _cancel, emit| {
            emit(AudioChunk {
                pcm: tone_pcm.clone(),
                sample_rate: 16_000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(tts),
            sink: sink.clone(),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        pipe.set_aec_ring(Arc::clone(&ring));

        let mut turn = Turn::new("user", "hi");
        turn.input_is_text = false;
        turn.voice = true;
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.text(&turn, "hello there.");
        pipe.end(&turn);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while pipe.is_speaking() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        assert_eq!(sink.recoveries.load(Ordering::Acquire), 1);
        assert!(sink.played_chunks.load(Ordering::Acquire) >= 1);
        assert!(
            ring.buffered_samples(AecRefSource::VoicePlayback) >= 1600,
            "expected played TTS PCM in AEC reference ring"
        );
        let mut ref_buf = vec![0.0f32; 320];
        let status = ring.read_aligned(&mut ref_buf, aec_monotonic_us());
        assert!(status.has_reference);
        assert!(status.ref_rms > 0.05);
        bus.stop();
    }

    #[test]
    fn backchannel_soft_duck_envelope_attenuates_10db_and_recovers_smoothly() {
        let spec = VoiceDuplexSpec::global();
        let mut env = BackchannelDuckEnvelope::new(16_000, spec);
        assert!((env.current_gain() - 1.0).abs() < 1e-5);

        // Engage -10 dB ducking for 100 ms (1600 samples) -> settles near 0.3162 (-10 dB).
        let mut frames = vec![[1.0f32, 1.0f32]; 1_600];
        env.apply_stereo(&mut frames, true);
        let target = env.target_duck_gain();
        assert!(
            (target - 0.31622777).abs() < 0.01,
            "expected -10 dB target (~0.316), got {target}"
        );
        assert!(
            (env.current_gain() - target).abs() < 0.02,
            "gain must reach -10 dB smoothly, got {}",
            env.current_gain()
        );
        // No abrupt jump between consecutive samples during attack.
        let max_attack_step = frames
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_attack_step < 0.02, "attack must be click-free, got {max_attack_step}");

        // Release ducking for 900 ms (14_400 samples) -> recovers smoothly back toward 1.0.
        let mut release_frames = vec![[1.0f32, 1.0f32]; 14_400];
        env.apply_stereo(&mut release_frames, false);
        assert!(
            env.current_gain() > 0.98,
            "gain must recover smoothly toward 1.0, got {}",
            env.current_gain()
        );
    }

    #[test]
    fn voice_out_live_playback_soft_ducks_during_backchannel_without_interrupting() {
        struct DuckCaptureSink {
            peaks: Mutex<Vec<f32>>,
            duck_flag: Arc<AtomicBool>,
            idx: std::sync::atomic::AtomicUsize,
        }
        impl AudioSink for DuckCaptureSink {
            fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
                if cancel.load(Ordering::Acquire) {
                    return Ok(false);
                }
                let n = self.idx.fetch_add(1, Ordering::AcqRel);
                let peak = chunk
                    .pcm
                    .chunks_exact(2)
                    .map(|b| (i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).abs())
                    .fold(0.0f32, f32::max);
                self.peaks.lock().push(peak);
                if n == 0 {
                    self.duck_flag.store(true, Ordering::Release);
                } else if n == 2 {
                    self.duck_flag.store(false, Ordering::Release);
                }
                Ok(true)
            }
            fn drain(&self, _turn_id: i64, _cancel: &AtomicBool) -> Delivery {
                Delivery::Played
            }
            fn stop(&self) {}
        }

        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let pcm_chunk: Vec<u8> = (0..3_200)
            .flat_map(|_| {
                let s = (0.5f32 * 32767.0) as i16;
                let b = s.to_le_bytes();
                [b[0], b[1], b[0], b[1]]
            })
            .collect();
        let tts = TTSClient::with_mock(Arc::new(move |_payload, _cancel, emit| {
            for _ in 0..5 {
                emit(AudioChunk {
                    pcm: pcm_chunk.clone(),
                    sample_rate: 16_000,
                    channels: 2,
                    spatial: None,
                    scene: None,
                })?;
            }
            Ok(())
        }));
        let tmp_duck = Arc::new(AtomicBool::new(false));
        let sink = Arc::new(DuckCaptureSink {
            peaks: Mutex::new(Vec::new()),
            duck_flag: Arc::clone(&tmp_duck),
            idx: std::sync::atomic::AtomicUsize::new(0),
        });
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: Some(tts),
            sink: sink.clone(),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let pipe_duck = pipe.backchannel_duck_flag();
        let src_duck = Arc::clone(&tmp_duck);
        let stop_watch = Arc::new(AtomicBool::new(false));
        let stop_w = Arc::clone(&stop_watch);
        let watcher = std::thread::spawn(move || {
            while !stop_w.load(Ordering::Acquire) {
                pipe_duck.store(src_duck.load(Ordering::Acquire), Ordering::Release);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });

        let mut turn = Turn::new("user", "keep talking");
        turn.input_is_text = false;
        turn.voice = true;
        assert!(pipe.begin(&turn, &Control::default()));
        pipe.text(&turn, "Here is a story with smooth backchannel ducking.");
        pipe.end(&turn);

        let dl = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while pipe.is_speaking() && std::time::Instant::now() < dl {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        stop_watch.store(true, Ordering::Release);
        let _ = watcher.join();

        let peaks = sink.peaks.lock().clone();
        assert!(peaks.len() >= 3, "expected stitched chunks, got {peaks:?}");
        let min_peak = peaks.iter().copied().fold(f32::INFINITY, f32::min);
        let max_peak = peaks.iter().copied().fold(0.0f32, f32::max);
        assert!(
            min_peak < max_peak * 0.65,
            "live playback must soft-duck smoothly without aborting (peaks={peaks:?})"
        );
        bus.stop();
    }

    #[test]
    fn streaming_splitter_first_clause_short_window_flushes_10_to_16_chars_fast() {
        // 1. Unpunctuated long first clause flushes a crisp 10-16 char startup packet well before 72 chars.
        let mut sp = StreamingSplitter::for_lang("ja");
        let long_opening = "abcdefghijklmnopqrstuvwxyz012345";
        let emitted = sp.feed(long_opening);
        assert_eq!(emitted.len(), 1);
        assert!(
            (10..=16).contains(&emitted[0].chars().count()),
            "first unpunctuated packet should be 10..=16 chars, got {:?}",
            emitted[0]
        );
        let mut all = emitted;
        all.extend(sp.flush());
        assert_eq!(all.concat(), long_opening);

        // 2. Batch flush on a multi-clause opening with a comma at char 13 splits the 13-char
        //    first packet immediately while keeping the remaining clause intact.
        let mut sp_batch = StreamingSplitter::for_lang("ja");
        let batch_text = "good morning, let us take our time and enjoy the whole afternoon together.";
        let first_split = sp_batch.feed("good morning,");
        assert_eq!(first_split, vec!["good morning,".to_string()]);
        let rest_split = sp_batch.feed(" let us take our time and enjoy the whole afternoon together.");
        let mut full = first_split;
        full.extend(rest_split);
        full.extend(sp_batch.flush());
        assert_eq!(full.join(" "), batch_text);
    }

    #[test]
    fn voice_out_interrupt_and_clear_turn_audio_always_reset_duck_flag_and_stitch_sine_seam() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = Bus::new();
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        });
        // Even with no active utterance handle, interrupt() and clear_turn_audio() clear stale ducking.
        pipe.set_backchannel_duck(true);
        assert!(pipe.is_backchannel_ducked());
        pipe.interrupt();
        assert!(!pipe.is_backchannel_ducked());

        pipe.set_backchannel_duck(true);
        pipe.clear_turn_audio();
        assert!(!pipe.is_backchannel_ducked());

        // Non-constant oscillating sine wave across two adjacent clauses stitched through
        // ContinuousStreamStitcher (14 ms held-back equal-power crossfade): verify zero replay
        // jump and smooth sample-to-sample continuity across the seam.
        let sr = 16_000u32;
        let freq = 440.0f32;
        let make_sine = |start: usize, len: usize| -> Vec<[f32; 2]> {
            (0..len)
                .map(|i| {
                    let t = (start + i) as f32 / sr as f32;
                    let s = 0.45 * (2.0 * std::f32::consts::PI * freq * t).sin();
                    [s, s]
                })
                .collect()
        };
        let mut st = ContinuousStreamStitcher::new(
            sr,
            VoiceDuplexSpec::global().cross_clause_crossfade_ms,
            HeadsetSplLock {
                limit_spl_db: 0.0,
                ..HeadsetSplLock::default()
            },
        );
        let c1 = make_sine(0, 1_600);
        let c2 = make_sine(1_600, 1_600);
        let mut out = st.push_chunk(&c1, true);
        out.extend(st.push_chunk(&c2, true));
        out.extend(st.flush());
        // True held-back overlap-add reduces total length by 1 crossfade window (~224 samples),
        // proving the 14 ms tail is crossfaded rather than replayed twice.
        assert!(
            out.len() < c1.len() + c2.len(),
            "held-back overlap-add must shorten total length instead of replaying tail (len={})",
            out.len()
        );
        let max_step = out
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_step < 0.12,
            "non-constant sine clause seam must be click-free (max_step={max_step})"
        );
        bus.stop();
    }
}

#[cfg(test)]
fn voice_symbol_fixture(key: &str) -> &'static str {
    static FIXTURES: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    FIXTURES.get_or_init(|| serde_json::from_str(include_str!("../../../tests/fixtures/conversation_cjk.json")).unwrap())
        [key].as_str().unwrap()
}
