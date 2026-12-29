//! Playback settlement tracking, turn audio cache, and pipelined `tts-synth` / `tts-play` worker threads.

use super::bilingual_sync::{
    build_reply_payload, BilingualDisplaySync, DisplayedReply, ReplyPayloadFlags, ReplySyncMeta,
};
use super::duplex::{
    pcm16le_to_stereo_f32, prepare_pre_speech_mask, BackchannelDuckEnvelope, VoiceDuplexSpec,
};
use super::splitter::{
    apply_ja_tts_pronunciation_from_root, apply_per_clause_text_normalization, clean_tts_text,
    is_meaningful_char, partition_heard_labels, StreamingSplitter,
};
use super::{UtteranceHandle, VoiceOutPipeline};
use crate::drivers::wasapi_endpoint::classify_audio_error;
use crate::drivers::wasapi_in::{aec_monotonic_us, AecRefSource};
use crate::drivers::waveout_sink::Delivery;
use crate::engines::tts_zonos::{AudioChunk, TtsOptions};
use crate::outputs::voice::binaural_physics::{
    stereo_f32_to_pcm16, write_stereo_pcm16, ContinuousStreamStitcher, HeadsetSplLock,
};
use parking_lot::Mutex;
use serde_json::json;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use wife_core::bus::Topic;
use wife_mind::db::Database;
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::protocol::is_valid_voice_for_language;

pub(super) enum SynthClause {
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

pub(super) enum PlayItem {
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

pub(super) struct AudioDoneGuard(pub(super) Arc<AtomicBool>);

impl Drop for AudioDoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

pub(super) struct FollowBeatPreSynth {
    pub(super) display: String,
    pub(super) audio: tokio::sync::mpsc::Receiver<PlayItem>,
    pub(super) remaining: usize,
}

// Both playback and speculative audio have one producer and two slots total per pipe.
// Wake a blocked producer even if the sink is still inside a device call.
pub(super) struct AudioProducer {
    pub(super) tx: tokio::sync::mpsc::Sender<PlayItem>,
    cancel: Arc<AtomicBool>,
    wake: tokio::sync::watch::Receiver<()>,
    rt: tokio::runtime::Handle,
}

impl AudioProducer {
    pub(super) fn pipe(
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

    pub(super) fn send(&mut self, item: PlayItem) -> anyhow::Result<()> {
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

pub(super) fn enqueue_tts_clause(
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
    pub(super) delivered_tail: Option<String>,
    chat_text: bool,
    done: Vec<std::sync::mpsc::Sender<&'static str>>,
    settle: Vec<SettleCallback>,
    remote_receipt: Option<&'static str>,
    pub(super) result: Option<&'static str>,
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

    pub(super) fn beat(&mut self, follow: bool, status: &'static str) {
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

    pub(super) fn finish_with_notify(&mut self, status: &'static str) -> PlaybackNotify {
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
    pub(super) fn finish(&mut self, status: &'static str) {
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

pub(super) type TurnPcm = (Vec<u8>, u32, u16);

/// Replayed speech shares the original turn's permit; late audio cannot resurrect a deleted entry.
pub(super) struct CachedReply {
    pub(super) turn: i64,
    pub(super) input_is_text: bool,
    pub(super) voice: Option<(String, String)>,
    pub(super) pcm: Option<(String, TurnPcm)>,
}

#[derive(Default)]
pub(super) struct TurnAudioCache {
    pub(super) entries: Mutex<VecDeque<CachedReply>>,
}

impl TurnAudioCache {
    pub(super) fn begin(&self, turn: i64, input_is_text: bool) {
        let mut entries = self.entries.lock();
        entries.retain(|r| r.turn != turn);
        if entries.len() >= 4 {
            entries.pop_front();
        }
        entries.push_back(CachedReply { turn, input_is_text, voice: None, pcm: None });
    }

    pub(super) fn allows(&self, turn: i64, policy: &PreferencePolicy) -> bool {
        self.entries.lock().iter().any(|r| r.turn == turn && policy.allows_reply_voice(r.input_is_text))
    }

    pub(super) fn get(&self, turn: i64, text: &str) -> Option<TurnPcm> {
        let key = clean_tts_text(text);
        let entries = self.entries.lock();
        let (display, pcm) = entries.iter().find(|r| r.turn == turn)?.pcm.as_ref()?;
        (display == &key).then(|| pcm.clone())
    }

    pub(super) fn put(&self, turn: i64, text: &str, pcm: TurnPcm) {
        let key = clean_tts_text(text);
        if !key.is_empty() && !pcm.0.is_empty() {
            if let Some(r) = self.entries.lock().iter_mut().find(|r| r.turn == turn) {
                r.pcm = Some((key, pcm));
            }
        }
    }

    pub(super) fn remember_voice(&self, turn: i64, reply: &DisplayedReply) {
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

pub(super) struct WorkerSpawnArgs {
    pub(super) meta: ReplySyncMeta,
    pub(super) playback: Arc<Mutex<Playback>>,
    pub(super) wake_cancel: tokio::sync::watch::Sender<()>,
    pub(super) tts_opts: Arc<Mutex<TtsOptions>>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) heard: Arc<Mutex<Vec<String>>>,
    pub(super) audio_done: Arc<AtomicBool>,
    pub(super) bilingual_sync: Arc<BilingualDisplaySync>,
}

impl VoiceOutPipeline {
    pub(super) fn start_follow_beat_presynth_locked(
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

    pub(super) fn push_heard_snapshot(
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

    pub(super) fn spawn_workers(&self, args: WorkerSpawnArgs) -> Sender<Option<SynthClause>> {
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
