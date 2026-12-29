//! Bilingual subtitle timing alignment, display synchronization, and reply bus payload assembly.

use super::splitter::{join_beats, StreamingSplitter};
use parking_lot::{Condvar, Mutex};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct ReplySyncMeta {
    pub(super) share_url: Option<String>,
    pub(super) turn_id: i64,
    pub(super) character: String,
    pub(super) proactive: bool,
    pub(super) voiced: bool,
    pub(super) show_subtitle: Arc<AtomicBool>,
    pub(super) emotion: String,
    pub(super) channel: String,
    pub(super) session: String,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ReplyPayloadFlags<'a> {
    pub(super) text: &'a str,
    pub(super) delta: Option<&'a str>,
    pub(super) is_final: bool,
    pub(super) follow_beat_active: bool,
    pub(super) follow_beat_pause_ms: u64,
}

pub(super) fn build_reply_payload(meta: &ReplySyncMeta, flags: ReplyPayloadFlags<'_>) -> Value {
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

pub(super) struct DisplayedReply {
    pub(super) text: String,
    pub(super) voice: String,
    pub(super) subtitle_unavailable: bool,
}

pub(super) type SendFinal = Box<dyn FnOnce(DisplayedReply) + Send>;

#[derive(Default)]
pub(super) struct BilingualDisplayState {
    pub(super) reply_text: String,
    pub(super) follow_text: String,
    pub(super) originals: [String; 2],
    pub(super) subtitle_unavailable: bool,
    // If playback finishes first, the last beat translation publishes the final reply; audio never blocks on translation.
    pub(super) pending_final: Option<SendFinal>,
    pub(super) splitter: StreamingSplitter,
    pub(super) consumed_bytes: usize,
    pub(super) clauses: Vec<usize>,
    pub(super) reply_closed: bool,
    pub(super) voice_closed: bool,
    pub(super) voice_clause_count: usize,
    pub(super) main_started: bool,
    pub(super) main_published: bool,
    pub(super) aborted: bool,
}

impl BilingualDisplayState {
    pub(super) fn complete(&self) -> Option<DisplayedReply> {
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

    pub(super) fn ready_final(&mut self) -> Option<(SendFinal, DisplayedReply)> {
        self.pending_final.as_ref()?;
        let text = self.complete()?;
        self.pending_final.take().map(|send| (send, text))
    }

    pub(super) fn fallback_missing(&mut self) {
        for (voice, text) in self.originals.iter().zip([&mut self.reply_text, &mut self.follow_text]) {
            if !voice.is_empty() && text.is_empty() {
                *text = wife_i18n::global().her().fmt_voice_tag_orig(&voice).into_string();
                self.subtitle_unavailable = true;
            }
        }
    }

    pub(super) fn push_piece(&mut self, piece: &str) {
        if piece.is_empty() || self.reply_closed {
            return;
        }
        self.reply_text.push_str(piece);
        for seg in self.splitter.feed(piece) {
            self.record_clause_end(&seg);
        }
    }

    pub(super) fn finish_reply(&mut self, full_reply: &str) {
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

    pub(super) fn record_clause_end(&mut self, seg: &str) {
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

pub(super) struct BilingualDisplaySync {
    pub(super) state: Mutex<BilingualDisplayState>,
    pub(super) cvar: Condvar,
}

impl BilingualDisplaySync {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(BilingualDisplayState::default()),
            cvar: Condvar::new(),
        })
    }

    pub(super) fn reset_with_reply(&self, full_reply: &str) {
        let mut g = self.state.lock();
        *g = BilingualDisplayState::default();
        if !full_reply.trim().is_empty() {
            g.finish_reply(full_reply);
        }
        self.cvar.notify_all();
    }

    pub(super) fn push_reply_piece(&self, piece: &str) {
        let mut g = self.state.lock();
        g.push_piece(piece);
        self.cvar.notify_all();
    }

    pub(super) fn finish_reply(&self, full_reply: &str) {
        let mut g = self.state.lock();
        g.finish_reply(full_reply);
        self.cvar.notify_all();
    }

    pub(super) fn register_voice_clause(&self) -> usize {
        let mut g = self.state.lock();
        let idx = g.voice_clause_count;
        g.voice_clause_count += 1;
        self.cvar.notify_all();
        idx
    }

    pub(super) fn mark_voice_closed(&self) {
        let mut g = self.state.lock();
        g.voice_closed = true;
        self.cvar.notify_all();
    }

    pub(super) fn mark_aborted(&self) {
        let mut g = self.state.lock();
        g.aborted = true;
        g.pending_final = None;
        g.reply_closed = true;
        g.voice_closed = true;
        self.cvar.notify_all();
    }

    pub(super) fn send_when_ready(&self, send: impl FnOnce(DisplayedReply) + Send + 'static) {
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

    pub(super) fn wait_for_display(&self, timeout: std::time::Duration) -> Option<DisplayedReply> {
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
    pub(super) fn try_delta_for_clause(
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

/// Typed input for `VoiceOutPipeline::complete_translation` (<= 5 params).
pub struct TranslationCommit<'a> {
    pub turn_id: i64,
    pub follow_beat: bool,
    pub pause_ms: u64,
    pub original: &'a str,
    pub subtitle: Option<&'a str>,
}
