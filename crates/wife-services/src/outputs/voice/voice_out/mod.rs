//! Streaming barge-in voice output pipeline (`VoiceOutPipeline`), duplex audio gating,
//! streaming clause splitting, bilingual subtitle sync, and pipelined synthesis/playback workers.

mod bilingual_sync;
mod duplex;
mod splitter;
mod workers;
#[cfg(test)]
mod tests;

pub use bilingual_sync::TranslationCommit;
pub use duplex::{BackchannelDuckEnvelope, VoiceDuplexSpec};
pub use splitter::{
    apply_ja_tts_pronunciation, apply_ja_tts_pronunciation_from_root, clean_tts_text,
    normalize_tts_lang, split_spoken_unspoken, StreamingSplitter,
};
pub use workers::{Playback, PlaybackSettlement, RemotePlaybackReceipt};
pub(crate) use workers::PlaybackNotify;

use bilingual_sync::{BilingualDisplaySync, ReplySyncMeta};
use duplex::pcm16le_to_stereo_f32;
use splitter::{
    char_needs_kana_guard, is_meaningful_char, join_beats, partition_heard_labels,
    strip_streamed_prefix_from_kana,
};
use workers::{
    enqueue_tts_clause, FollowBeatPreSynth, SynthClause, TurnAudioCache, TurnPcm, WorkerSpawnArgs,
};

use crate::drivers::wasapi_in::{global_aec_reference_ring, AecRefSource, AecReferenceRing};
use crate::drivers::waveout_sink::AudioSink;
use crate::engines::tts_zonos::{AudioChunk, TTSClient, TtsOptions};
use crate::outputs::voice::binaural_physics::{
    stereo_f32_to_pcm16, ContinuousStreamStitcher, HeadsetSplLock, VoiceSidechainBus,
};
use crate::outputs::voice::cue_manifest::CueAudioCache;
use crate::outputs::voice::sleep_ambience_dsp::SleepAmbience;
use parking_lot::Mutex;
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

static ONESHOT_UTTERANCE: AtomicI64 = AtomicI64::new(900_000);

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
