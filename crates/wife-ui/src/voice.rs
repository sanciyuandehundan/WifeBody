use crate::WifeUiState;
use anyhow::{bail, ensure, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicI64, Ordering},
        Arc,
    },
};
use wife_i18n::{his, ErrKey, Lang, PromptKey, UiKey};
use wife_services::{
    bootstrap::apply_f32_gain_soft_limit_pcm16,
    drivers::waveout_sink::{AudioSink, Delivery, WaveOutPlayer},
    mind_loop::characters::language_code,
    models::tts_zonos3::{AudioChunk, TTSClient, TtsOptions},
    outputs::voice::cue_manifest::{
        list_voice_versions as service_list_voice_versions,
        select_and_persist_voice_version, TtsManager, TtsManagerConfig, VoiceVersionEntry,
        VoiceVersionIndex,
    },
    outputs::voice::foley::load_wav_mono,
    outputs::voice::voice_ingest::{run_voice_ingest, VoiceIngestConfig, VoiceIngestEngines},
};

pub use wife_services::outputs::voice::cue_manifest::{
    VoiceVersionEntry as UiVoiceVersionEntry, VoiceVersionIndex as UiVoiceVersionIndex,
};

pub use wife_services::outputs::voice::voice_ingest::{
    analyze_voice_clip_file, analyze_voice_clip_health, ClipHealthIssue, ClipHealthReport,
    ClipHealthSeverity, SampleRateQuality,
};

static ACTIVE_TTS_CLIENT: std::sync::LazyLock<Mutex<Option<TTSClient>>> =
    std::sync::LazyLock::new(|| Mutex::new(None));

/// Register the host's in-process `TTSClient` (backed by `Zonos3Runtime`).
pub fn register_tts_client(client: TTSClient) {
    *ACTIVE_TTS_CLIENT.lock() = Some(client);
}

/// Clear the host's in-process `TTSClient` so `Arc<Zonos3Runtime>` weights are
/// released on Rest, voice-extraction pause, and desktop shutdown.
pub fn clear_tts_client() {
    *ACTIVE_TTS_CLIENT.lock() = None;
}

fn active_tts_client() -> TTSClient {
    ACTIVE_TTS_CLIENT
        .lock()
        .clone()
        .unwrap_or_else(TTSClient::unavailable)
}

/// Resolve the live registered `TTSClient` if ready, or lazily load an on-demand CPU-only
/// `Zonos3Runtime` from `project_root` (0 VRAM) so voice preview and `zonos_speaker.npy`
/// encoding work seamlessly even while the host is sleeping (`!awake`).
pub fn resolve_or_load_cpu_tts_client(project_root: &Path) -> Option<TTSClient> {
    let existing = active_tts_client();
    if existing.is_ready_sync() {
        return Some(existing);
    }
    let mut cfg = TtsManagerConfig::new(project_root.to_path_buf());
    cfg.preload_all = false;
    let mgr = TtsManager::new(cfg);
    if !mgr.is_available() {
        return None;
    }
    if let Err(err) = mgr.ensure_loaded() {
        tracing::warn!("on-demand CPU Zonos3 load failed: {err:#}");
        return None;
    }
    let client = mgr.client.clone();
    register_tts_client(client.clone());
    Some(client)
}

/// List persisted voice/cue version snapshots for `character_id` under `base_voice_dir`.
pub fn list_voice_versions(base_voice_dir: &Path, character_id: &str) -> Result<VoiceVersionIndex> {
    service_list_voice_versions(base_voice_dir, character_id)
}

/// Restore/select a persisted voice/cue version snapshot on disk, returning the selected entry
/// and the newly active voice directory.
pub fn restore_voice_version(
    base_voice_dir: &Path,
    character_id: &str,
    version_id: &str,
) -> Result<(VoiceVersionEntry, PathBuf)> {
    select_and_persist_voice_version(base_voice_dir, character_id, version_id)
}

/// Select and restore a prior voice/cue snapshot for the currently open UI character and refresh
/// the UI's voice asset view immediately.
pub fn select_voice_version(state: &State, version_id: &str) -> Result<VoiceVersionEntry> {
    let mut st = state.lock();
    st.voice_work.stop();
    let (entry, _active_dir) = restore_voice_version(
        &st.character.voice_dir,
        &st.character.id,
        version_id,
    )?;
    st.refresh_voice_assets();
    Ok(entry)
}

fn write_npy_f32_1d(path: &Path, values: &[f32]) -> Result<()> {
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
        values.len()
    );
    let prefix_len = 10usize;
    let total = prefix_len + header.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(prefix_len + header.len() + values.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out)?;
    Ok(())
}

pub const VOICES: [(&str, UiKey); 16] = [
    ("general", UiKey::VoiceLabelGeneral),
    ("languid", UiKey::VoiceLabelLanguid),
    ("happy", UiKey::VoiceLabelHappy),
    ("excited", UiKey::VoiceLabelExcited),
    ("shy", UiKey::VoiceLabelShy),
    ("affectionate", UiKey::VoiceLabelAffectionate),
    ("worried", UiKey::VoiceLabelWorried),
    ("puzzled", UiKey::VoiceLabelPuzzled),
    ("aggrieved", UiKey::VoiceLabelAggrieved),
    ("sad", UiKey::VoiceLabelSad),
    ("frustrated", UiKey::VoiceLabelFrustrated),
    ("scared", UiKey::VoiceLabelScared),
    ("angry", UiKey::VoiceLabelAngry),
    ("determined", UiKey::VoiceLabelDetermined),
    ("asmr", UiKey::VoiceLabelAsmr),
    ("aroused", UiKey::VoiceLabelAroused),
];

pub fn msg_need_wake_for_synth() -> String {
    his().text(UiKey::VoiceUiNeedWakeForSynth).into_string()
}

pub fn msg_playing_cached_synth() -> String {
    his().text(UiKey::VoiceUiPlayingCachedSynth).into_string()
}

pub fn label(key: &str) -> String {
    let his = his();
    VOICES
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, k)| his.text(*k).into_string())
        .unwrap_or_else(|| his.text(UiKey::VoiceUiOtherVoice).into_string())
}

/// Pure-math summary of how imported candidates cover the 16 canonical emotion slots in `VOICES`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmotionCoverageSummary {
    pub total_slots: usize,
    pub covered_slots: usize,
    pub clean_slots: usize,
    pub warning_slots: usize,
    pub error_slots: usize,
    pub coverage_ratio: f32,
    pub missing_emotions: Vec<String>,
    pub duplicate_emotions: Vec<String>,
}

/// Computes pure-math coverage of the 16 canonical emotion slots in `VOICES` across draft candidates.
pub fn summarize_emotion_coverage(candidates: &[VoiceCandidate]) -> EmotionCoverageSummary {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut best_severity: HashMap<&str, ClipHealthSeverity> = HashMap::new();

    for c in candidates {
        let key = c.emotion.as_str();
        *counts.entry(key).or_insert(0) += 1;
        if let Some(ref h) = c.health {
            best_severity
                .entry(key)
                .and_modify(|cur| {
                    // Best available candidate for the slot wins (Clean > Warning > Error).
                    let rank = |s: ClipHealthSeverity| match s {
                        ClipHealthSeverity::Clean => 0,
                        ClipHealthSeverity::Warning => 1,
                        ClipHealthSeverity::Error => 2,
                    };
                    if rank(h.severity) < rank(*cur) {
                        *cur = h.severity;
                    }
                })
                .or_insert(h.severity);
        }
    }

    let total_slots = VOICES.len();
    let mut covered_slots = 0usize;
    let mut clean_slots = 0usize;
    let mut warning_slots = 0usize;
    let mut error_slots = 0usize;
    let mut missing_emotions = Vec::new();
    let mut duplicate_emotions = Vec::new();

    for &(emo, _) in &VOICES {
        match counts.get(emo).copied().unwrap_or(0) {
            0 => missing_emotions.push(emo.to_string()),
            n => {
                covered_slots += 1;
                if n > 1 {
                    duplicate_emotions.push(emo.to_string());
                }
                match best_severity.get(emo).copied() {
                    Some(ClipHealthSeverity::Clean) | None => clean_slots += 1,
                    Some(ClipHealthSeverity::Warning) => warning_slots += 1,
                    Some(ClipHealthSeverity::Error) => error_slots += 1,
                }
            }
        }
    }

    EmotionCoverageSummary {
        total_slots,
        covered_slots,
        clean_slots,
        warning_slots,
        error_slots,
        coverage_ratio: if total_slots == 0 {
            0.0
        } else {
            covered_slots as f32 / total_slots as f32
        },
        missing_emotions,
        duplicate_emotions,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewKind {
    Synthesized,
    Reference,
    DraftClip(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoiceCandidate {
    pub emotion: String,
    pub audio: PathBuf,
    pub source: String,
    pub text: String,
    pub seconds: f32,
    pub heard_tag: String,
    pub reason: String,
    pub score: f32,
    pub health: Option<ClipHealthReport>,
    pub secondary_audio: Option<PathBuf>,
    pub secondary_source: Option<String>,
    pub secondary_text: Option<String>,
}

// Only remove directories created by this analysis run; child exit codes never decide what the host deletes.
struct VoiceScratch(PathBuf);

impl VoiceScratch{
    fn new(root:&Path)->Result<Self>{
        let parent=root.join("data/tmp");
        std::fs::create_dir_all(&parent)?;
        let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let path=parent.join(format!("voice-{}-{stamp}",std::process::id()));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for VoiceScratch{
    fn drop(&mut self){
        if std::fs::symlink_metadata(&self.0).is_ok_and(|m|m.file_type().is_dir()){
            let _=std::fs::remove_dir_all(&self.0);
        }
    }
}

#[derive(Default)]
pub struct VoiceWork {
    pub files: Vec<PathBuf>,
    pub folders: Vec<PathBuf>,
    pub preprocess: bool,
    pub target_emotion: Option<String>,
    pub preview_text: String,
    pub preview: Option<(String, PreviewKind)>,
    pub candidates: Vec<VoiceCandidate>,
    work_dir: Option<Arc<VoiceScratch>>,
    pub revision:u64,
    pub analyzing: bool,
    pub committing: bool,
    pub auto_preview_generating: bool,
    cancel: Arc<AtomicBool>,
    pub message: String,
    pub progress: Option<f32>,
}

impl VoiceWork {
    pub fn is_busy(&self) -> bool {
        self.progress.is_some() || self.analyzing || self.committing
    }

    pub fn emotion_coverage(&self) -> EmotionCoverageSummary {
        summarize_emotion_coverage(&self.candidates)
    }

    pub fn is_playing_synth(&self, emotion: &str) -> bool {
        matches!(&self.preview, Some((e, PreviewKind::Synthesized)) if e == emotion)
    }

    pub fn is_playing_ref(&self, emotion: &str) -> bool {
        matches!(&self.preview, Some((e, PreviewKind::Reference)) if e == emotion)
    }

    pub fn is_playing_draft(&self, idx: usize) -> bool {
        matches!(&self.preview, Some((_, PreviewKind::DraftClip(i))) if *i == idx)
    }

    pub fn stop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.preview = None;
        if !self.is_busy() && self.candidates.is_empty() && !self.auto_preview_generating {
            self.message.clear();
        }
    }

    pub fn clear_draft(&mut self) {
        self.revision=self.revision.wrapping_add(1);
        self.analyzing=false;
        self.committing=false;
        self.auto_preview_generating=false;
        self.progress=None;
        if matches!(self.preview, Some((_, PreviewKind::DraftClip(_)))) {
            self.cancel.store(true, Ordering::Relaxed);
            self.preview = None;
        }
        self.candidates.clear();
        self.files.clear();
        self.folders.clear();
        self.target_emotion = None;
        self.work_dir=None;
        if !self.is_busy() {
            self.message.clear();
        }
    }

    pub fn set_candidate_emotion(&mut self, index: usize, emotion: String) -> bool {
        if let Some(c) = self.candidates.get_mut(index) {
            c.emotion = emotion;
            true
        } else {
            false
        }
    }

    pub fn set_candidate_text(&mut self, index: usize, text: String) -> bool {
        if let Some(c) = self.candidates.get_mut(index) {
            c.text = text;
            true
        } else {
            false
        }
    }

    pub fn remove_candidate(&mut self, index: usize) -> bool {
        if index >= self.candidates.len() {
            return false;
        }
        if matches!(self.preview, Some((_, PreviewKind::DraftClip(_)))) {
            self.cancel.store(true, Ordering::Relaxed);
            self.preview = None;
        }
        self.candidates.remove(index);
        if self.candidates.is_empty() && !self.is_busy() {
            self.work_dir=None;
            self.message = his().text(UiKey::VoiceUiDraftCleared).into_string();
        }
        true
    }
}

type State = Arc<Mutex<WifeUiState>>;

pub fn select_files(st: &mut WifeUiState) {
    if st.voice_work.is_busy() {
        return;
    }
    let filter = his().text(UiKey::VoiceUiMediaFilter).into_string();
    match crate::settings::pick_files(&filter, true) {
        Ok(files) if !files.is_empty() => {
            st.voice_work.stop();
            st.voice_work.clear_draft();
            st.voice_work.files = files;
            st.voice_work.target_emotion = None;
            st.start_voice_analysis();
        }
        Err(e) => st.voice_work.message = e.to_string(),
        _ => {}
    }
}

pub fn select_folder(st: &mut WifeUiState) {
    if st.voice_work.is_busy() {
        return;
    }
    match crate::settings::pick_folder() {
        Ok(Some(folder)) => {
            st.voice_work.stop();
            st.voice_work.clear_draft();
            st.voice_work.folders = vec![folder];
            st.voice_work.target_emotion = None;
            st.start_voice_analysis();
        }
        Err(e) => st.voice_work.message = e.to_string(),
        _ => {}
    }
}

pub fn select_for_emotion(st: &mut WifeUiState, emotion: &str) {
    if st.voice_work.is_busy() {
        return;
    }
    let filter = his().text(UiKey::VoiceUiMediaFilter).into_string();
    match crate::settings::pick_files(&filter, true) {
        Ok(files) if !files.is_empty() => {
            st.voice_work.stop();
            st.voice_work.clear_draft();
            st.voice_work.files = files;
            st.voice_work.target_emotion = Some(emotion.to_string());
            st.start_voice_analysis();
        }
        Err(e) => st.voice_work.message = e.to_string(),
        _ => {}
    }
}

pub fn default_preview_text(emotion: &str, _lang: &str) -> String {
    let key = match emotion {
        "languid" => PromptKey::VoicePreviewLanguid,
        "happy" => PromptKey::VoicePreviewHappy,
        "excited" => PromptKey::VoicePreviewExcited,
        "shy" => PromptKey::VoicePreviewShy,
        "affectionate" => PromptKey::VoicePreviewAffectionate,
        "worried" => PromptKey::VoicePreviewWorried,
        "puzzled" => PromptKey::VoicePreviewPuzzled,
        "aggrieved" => PromptKey::VoicePreviewAggrieved,
        "sad" => PromptKey::VoicePreviewSad,
        "frustrated" => PromptKey::VoicePreviewFrustrated,
        "scared" => PromptKey::VoicePreviewScared,
        "angry" => PromptKey::VoicePreviewAngry,
        "determined" => PromptKey::VoicePreviewDetermined,
        "asmr" => PromptKey::VoicePreviewAsmr,
        "aroused" => PromptKey::VoicePreviewAroused,
        _ => PromptKey::VoicePreviewGeneral,
    };
    wife_i18n::global().her().text(key).into_string()
}

pub fn preview_tts_spec(emotion: &str, lang: &str) -> (&'static str, &'static str, String) {
    let text = default_preview_text(emotion, lang);
    (Lang::Ja.code(), Lang::Ja.code(), text)
}

pub fn resolve_preview_text(custom: &str, emotion: &str, lang: &str) -> (String, bool) {
    let trimmed = custom.trim();
    if trimmed.is_empty() {
        (default_preview_text(emotion, lang), true)
    } else {
        (trimmed.to_string(), false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynthReadiness {
    Sleeping,
    AwakeNotReady,
    Ready,
}

#[derive(Debug, Clone, Copy)]
pub struct SynthPreviewInput<'a> {
    pub readiness: SynthReadiness,
    pub custom_text: &'a str,
    pub emotion: &'a str,
    pub lang: &'a str,
    pub preview_synth_path: &'a Path,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SynthPreviewPlan {
    LiveSynthesize { text: String, cache_default: bool },
    PlayCachedSynth(PathBuf),
    BlockedNeedWake { reason: String },
}

/// Strictly resolves the Preview button path: allows only live Zonos3 synthesis or cached `preview_synth.wav`.
/// Never falls back to raw `reference.wav` to masquerade as synthesized output.
pub fn decide_synth_preview_plan(input: &SynthPreviewInput<'_>) -> SynthPreviewPlan {
    let (text, is_default) = resolve_preview_text(input.custom_text, input.emotion, input.lang);
    if input.readiness == SynthReadiness::Ready {
        return SynthPreviewPlan::LiveSynthesize {
            text,
            cache_default: is_default,
        };
    }
    if is_default && input.preview_synth_path.is_file() {
        return SynthPreviewPlan::PlayCachedSynth(input.preview_synth_path.to_path_buf());
    }
    SynthPreviewPlan::BlockedNeedWake {
        reason: msg_need_wake_for_synth(),
    }
}

pub fn write_wav_pcm16_atomic(
    path: &Path,
    pcm: &[u8],
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    ensure!(!pcm.is_empty(), "{}", his().error(ErrKey::ErrorVoiceEmptyAudio));
    let ch = channels.max(1);
    let sr = sample_rate.max(8000);
    let byte_rate = sr * (ch as u32) * 2;
    let block_align = ch * 2;
    let data_len = pcm.len() as u32;
    let mut raw = Vec::with_capacity(44 + pcm.len());
    raw.extend_from_slice(b"RIFF");
    raw.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    raw.extend_from_slice(b"WAVEfmt ");
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes()); // PCM
    raw.extend_from_slice(&ch.to_le_bytes());
    raw.extend_from_slice(&sr.to_le_bytes());
    raw.extend_from_slice(&byte_rate.to_le_bytes());
    raw.extend_from_slice(&block_align.to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(b"data");
    raw.extend_from_slice(&data_len.to_le_bytes());
    raw.extend_from_slice(pcm);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("wav.tmp.{}", std::process::id()));
    std::fs::write(&tmp, &raw)?;
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path)?;
    }
    Ok(())
}

/// Reads standard PCM16 WAV losslessly (preserving original channels/sample rate), falling back to `load_wav_mono(44100)` for other formats.
pub fn load_wav_pcm16(path: &Path) -> Result<AudioChunk> {
    if let Ok(bytes) = std::fs::read(path) {
        if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            let mut pos = 12usize;
            let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
            let mut data_slice: Option<&[u8]> = None;
            while pos + 8 <= bytes.len() {
                let id = &bytes[pos..pos + 4];
                let size = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]) as usize;
                let start = pos + 8;
                let end = start.saturating_add(size).min(bytes.len());
                if id == b"fmt " && end - start >= 16 {
                    let audio_fmt = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
                    let channels = u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]);
                    let sample_rate = u32::from_le_bytes([
                        bytes[start + 4],
                        bytes[start + 5],
                        bytes[start + 6],
                        bytes[start + 7],
                    ]);
                    let bits = u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]);
                    fmt_info = Some((audio_fmt, channels, sample_rate, bits));
                } else if id == b"data" {
                    data_slice = Some(&bytes[start..end]);
                }
                pos = start.saturating_add(size + (size & 1));
            }
            if let (Some((1, ch, sr, 16)), Some(pcm)) = (fmt_info, data_slice) {
                if ch >= 1 && sr >= 8000 && !pcm.is_empty() {
                    return Ok(AudioChunk {
                        pcm: pcm.to_vec(),
                        sample_rate: sr,
                        channels: ch,
                        scene: None,
                        spatial: None,
                    });
                }
            }
        }
    }
    wav_mono(path)
}

fn wav_mono(path: &Path) -> Result<AudioChunk> {
    let pcm = load_wav_mono(path, 44100)?
        .into_iter()
        .flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect();
    Ok(AudioChunk {
        pcm,
        sample_rate: 44100,
        channels: 1,
        scene: None,
        spatial: None,
    })
}

// The preview thread owns the player exclusively: wait for playback drain after the last enqueue before updating UI and dropping it.
fn drain_preview(player: &dyn AudioSink, cancel: &AtomicBool) -> Result<bool> {
    if cancel.load(Ordering::Acquire) {
        player.stop();
        return Ok(false);
    }
    let result = player.drain(0, cancel);
    if cancel.load(Ordering::Acquire) {
        return Ok(false);
    }
    ensure!(result == Delivery::Played, "{}", his().error(ErrKey::ErrorVoiceIncompletePlay));
    Ok(true)
}

fn play_preview_clip(
    player: &dyn AudioSink,
    mut chunk: AudioChunk,
    volume_gain: f32,
    cancel: &AtomicBool,
) -> Result<bool> {
    if cancel.load(Ordering::Acquire) {
        return Ok(false);
    }
    chunk.pcm = apply_f32_gain_soft_limit_pcm16(&chunk.pcm, volume_gain);
    ensure!(player.play_chunk(&chunk, cancel)?, "{}", his().error(ErrKey::ErrorVoiceQueueFailed));
    drain_preview(player, cancel)
}

/// Preview utterance ids are negative so they stay separate from live turn ids and reload the emotion's reference prefix every time.
fn preview_options(emotion: &str, language: &str, voice_dir: &Path) -> TtsOptions {
    static NEXT_PREVIEW: AtomicI64 = AtomicI64::new(-1);
    let (ref_lang, text_lang, _) = preview_tts_spec(emotion, language);
    TtsOptions {
        emotion: emotion.into(),
        ref_lang: ref_lang.into(),
        text_lang: text_lang.into(),
        voice_dir: voice_dir.display().to_string(),
        streaming_mode: 3,
        asmr_mode: emotion == "asmr",
        utterance: Some(NEXT_PREVIEW.fetch_sub(1, Ordering::Relaxed)),
        ..Default::default()
    }
}

/// Primary Preview button: plays only real Zonos3 synthesized audio (live or cached `preview_synth.wav`).
/// Never substitutes raw `reference.wav` as synthesized audio.
pub fn preview(state: &State, path: &Path) {
    let mut st = state.lock();
    let emotion = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let stop = st.voice_work.is_playing_synth(&emotion);
    st.voice_work.stop();
    if stop {
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    st.voice_work.cancel = cancel.clone();
    st.voice_work.preview = Some((emotion.clone(), PreviewKind::Synthesized));
    st.voice_work.message = his().fmt_voice_ui_prep_synth(&label(&emotion)).into_string();
    let device = st.devices.selected_output_device.clone();
    let volume_gain = (st.devices.tts_output_volume_percent.min(100) as f32) / 100.0;
    let lang = language_code(&st.character.profile);
    let voice_dir = st.active_voice_dir();
    let project_root = st.project_root.clone();
    let awake = st.awake;
    let custom_text = st.voice_work.preview_text.clone();
    let cache_path = voice_dir.join(&emotion).join("preview_synth.wav");
    let state = state.clone();
    drop(st);

    std::thread::spawn(move || {
        let player = WaveOutPlayer::with_device(device);

        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(_) => {
                let mut st = state.lock();
                if Arc::ptr_eq(&cancel, &st.voice_work.cancel) {
                    st.voice_work.preview = None;
                    st.voice_work.message = his().text(UiKey::VoiceUiSynthInitFail).into_string();
                }
                return;
            }
        };

        let (_, is_default_preview) = resolve_preview_text(&custom_text, &emotion, lang);
        let registered = active_tts_client();
        let (client, readiness) = if rt.block_on(registered.is_ready()) {
            (registered, SynthReadiness::Ready)
        } else if !awake && is_default_preview && cache_path.is_file() {
            (registered, SynthReadiness::Sleeping)
        } else if let Some(cpu_client) = resolve_or_load_cpu_tts_client(&project_root) {
            (cpu_client, SynthReadiness::Ready)
        } else if !awake {
            (registered, SynthReadiness::Sleeping)
        } else {
            (registered, SynthReadiness::AwakeNotReady)
        };

        let plan = decide_synth_preview_plan(&SynthPreviewInput {
            readiness,
            custom_text: &custom_text,
            emotion: &emotion,
            lang,
            preview_synth_path: &cache_path,
        });

        let mut final_msg: Option<String> = None;
        match plan {
            SynthPreviewPlan::BlockedNeedWake { reason } => {
                final_msg = Some(reason.to_string());
            }
            SynthPreviewPlan::PlayCachedSynth(cached) => {
                {
                    let mut st = state.lock();
                    if Arc::ptr_eq(&cancel, &st.voice_work.cancel) {
                        st.voice_work.message = msg_playing_cached_synth();
                    }
                }
                match load_wav_pcm16(&cached) {
                    Ok(chunk) => {
                        match play_preview_clip(&player, chunk, volume_gain, &cancel) {
                            Ok(true) => final_msg = Some(his().text(UiKey::VoiceUiPreviewDone).into_string()),
                            Ok(false) => {}
                            Err(_) => final_msg = Some(his().text(UiKey::VoiceUiPreviewFail).into_string()),
                        }
                    }
                    Err(_) => {
                        final_msg = Some(msg_need_wake_for_synth());
                    }
                }
            }
            SynthPreviewPlan::LiveSynthesize {
                text,
                cache_default,
            } => {
                {
                    let mut st = state.lock();
                    if Arc::ptr_eq(&cancel, &st.voice_work.cancel) {
                        st.voice_work.message = his().fmt_voice_ui_live_synth(&label(&emotion)).into_string();
                    }
                }
                let options = preview_options(&emotion, lang, &voice_dir);
                let mut raw_pcm: Vec<u8> = Vec::new();
                let mut pcm_sr = 44100u32;
                let mut pcm_ch = 1u16;
                let mut queued = false;
                let res = rt.block_on(client.synthesize_stream(
                    &text,
                    "",
                    &options,
                    &cancel,
                    |mut chunk| {
                        if cancel.load(Ordering::Relaxed) {
                            return Ok(());
                        }
                        if cache_default {
                            pcm_sr = chunk.sample_rate;
                            pcm_ch = chunk.channels;
                            raw_pcm.extend_from_slice(&chunk.pcm);
                        }
                        chunk.pcm = apply_f32_gain_soft_limit_pcm16(&chunk.pcm, volume_gain);
                        ensure!(player.play_chunk(&chunk, &cancel)?, "{}", his().error(ErrKey::ErrorVoiceQueueFailed));
                        queued = true;
                        Ok(())
                    },
                )).and_then(|()| {
                    if queued { drain_preview(&player, &cancel) } else { Ok(false) }
                });
                match res {
                    Ok(true) if !cancel.load(Ordering::Relaxed) => {
                        if cache_default && !raw_pcm.is_empty() {
                            if write_wav_pcm16_atomic(&cache_path, &raw_pcm, pcm_sr, pcm_ch).is_ok()
                            {
                                let mut st = state.lock();
                                if st.active_voice_dir() == voice_dir {
                                    st.refresh_voice_assets();
                                }
                            }
                        }
                        final_msg = Some(his().text(UiKey::VoiceUiPreviewDone).into_string());
                    }
                    Ok(false) if !cancel.load(Ordering::Relaxed) => {
                        final_msg = Some(his().text(UiKey::VoiceUiSynthEmpty).into_string());
                    }
                    Err(e) if !cancel.load(Ordering::Relaxed) => {
                        tracing::warn!("synth preview failed ({emotion}): {e}");
                        final_msg = Some(his().text(UiKey::VoiceUiSynthFail).into_string());
                    }
                    _ => {}
                }
            }
        }

        let mut st = state.lock();
        if Arc::ptr_eq(&cancel, &st.voice_work.cancel) && !cancel.load(Ordering::Relaxed) {
            st.voice_work.preview = None;
            if let Some(msg) = final_msg {
                st.voice_work.message = msg;
            }
        }
    });
}

/// Secondary Original button: plays raw `reference.wav` for direct comparison against synthesized output.
pub fn preview_reference(state: &State, emotion: &str, ref_wav: &Path) {
    let mut st = state.lock();
    let stop = st.voice_work.is_playing_ref(emotion);
    st.voice_work.stop();
    if stop {
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    st.voice_work.cancel = cancel.clone();
    st.voice_work.preview = Some((emotion.to_string(), PreviewKind::Reference));
    st.voice_work.message = his().fmt_voice_ui_playing_ref(&label(emotion)).into_string();
    let device = st.devices.selected_output_device.clone();
    let volume_gain = (st.devices.tts_output_volume_percent.min(100) as f32) / 100.0;
    let ref_wav = ref_wav.to_path_buf();
    let state = state.clone();
    drop(st);

    std::thread::spawn(move || {
        let player = WaveOutPlayer::with_device(device);
        let res = wav_mono(&ref_wav)
            .and_then(|chunk| play_preview_clip(&player, chunk, volume_gain, &cancel));
        let mut st = state.lock();
        if Arc::ptr_eq(&cancel, &st.voice_work.cancel) && !cancel.load(Ordering::Relaxed) {
            st.voice_work.preview = None;
            st.voice_work.message = match res {
                Ok(true) => his().text(UiKey::VoiceUiRefDone).into_string(),
                Ok(false) => String::new(),
                Err(_) => his().text(UiKey::VoiceUiRefFail).into_string(),
            };
        }
    });
}

/// Plays the original clip for a candidate in the pending extraction draft.
pub fn preview_draft_clip(state: &State, index: usize, audio_path: &Path) {
    let mut st = state.lock();
    let stop = st.voice_work.is_playing_draft(index);
    st.voice_work.stop();
    if stop {
        return;
    }
    let source_name = st
        .voice_work
        .candidates
        .get(index)
        .map(|c| c.source.clone())
        .unwrap_or_else(|| {
            audio_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
    let cancel = Arc::new(AtomicBool::new(false));
    st.voice_work.cancel = cancel.clone();
    st.voice_work.preview = Some((source_name.clone(), PreviewKind::DraftClip(index)));
    st.voice_work.message = his().fmt_voice_ui_playing_draft(&source_name).into_string();
    let device = st.devices.selected_output_device.clone();
    let volume_gain = (st.devices.tts_output_volume_percent.min(100) as f32) / 100.0;
    let audio_path = audio_path.to_path_buf();
    let state = state.clone();
    drop(st);

    std::thread::spawn(move || {
        let player = WaveOutPlayer::with_device(device);
        let res = load_wav_pcm16(&audio_path)
            .and_then(|chunk| play_preview_clip(&player, chunk, volume_gain, &cancel));
        let mut st = state.lock();
        if Arc::ptr_eq(&cancel, &st.voice_work.cancel) && !cancel.load(Ordering::Relaxed) {
            st.voice_work.preview = None;
            st.voice_work.message = match res {
                Ok(true) => his().text(UiKey::VoiceUiDraftDone).into_string(),
                Ok(false) => String::new(),
                Err(_) => his().text(UiKey::VoiceUiDraftFail).into_string(),
            };
        }
    });
}

fn is_supported_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "wav" | "flac" | "mp3" | "ogg"))
}

fn collect_audio_inputs(files: &[PathBuf], folders: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for f in files {
        if f.is_file() {
            out.push(f.clone());
        }
    }
    let mut stack: Vec<PathBuf> = folders.iter().filter(|d| d.is_dir()).cloned().collect();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for ent in entries.flatten() {
            let p = ent.path();
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(p);
            } else if meta.is_file() && is_supported_audio_file(&p) {
                out.push(p);
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Step 2 background job: pure-Rust in-process voice reference preprocessing pipeline
/// (DSP cleanup + FireRedVAD slicing + CAM++ speaker consistency + SenseVoice/Qwen3-ASR transcription +
/// emotion2vec+ Large / acoustic prosody slot classification; zero external Python scripts, zero modulo stubs).
pub fn analyze(state: &State, dir: &Path, _llm_url: Option<String>) {
    let mut st = state.lock();
    if st.voice_work.is_busy() || st.active_voice_dir() != dir {
        return;
    }
    let revision = st.voice_work.revision;
    let files = st.voice_work.files.clone();
    let folders = st.voice_work.folders.clone();
    let preprocess = st.voice_work.preprocess;
    let target_emotion = st.voice_work.target_emotion.clone();
    let root = st.project_root.clone();
    let dir = dir.to_path_buf();
    let state = state.clone();
    st.voice_work.analyzing = true;
    st.voice_work.progress = Some(0.0);
    st.voice_work.message = his().text(UiKey::VoiceUiAnalyzing).into_string();
    drop(st);

    std::thread::spawn(move || {
        let res = (|| -> Result<(Vec<VoiceCandidate>, Arc<VoiceScratch>, String)> {
            let work_dir = Arc::new(VoiceScratch::new(&root)?);
            let inputs = collect_audio_inputs(&files, &folders);
            ensure!(!inputs.is_empty(), "{}", his().error(ErrKey::ErrorVoiceNoCandidates));

            let engines = VoiceIngestEngines::load_from_root(&root)?;
            let cfg = VoiceIngestConfig {
                preprocess,
                target_emotion,
                ..VoiceIngestConfig::default()
            };
            let report = run_voice_ingest(&inputs, &work_dir.0, &cfg, &engines, |p| {
                let mut st = state.lock();
                if st.voice_work.revision != revision {
                    return false;
                }
                st.voice_work.progress = Some(p.clamp(0.0, 1.0));
                true
            })?;

            ensure!(
                !report.candidates.is_empty(),
                "{}",
                his().error(ErrKey::ErrorVoiceNoCandidates)
            );
            let found_candidates: Vec<VoiceCandidate> = report
                .candidates
                .into_iter()
                .map(|c| VoiceCandidate {
                    emotion: c.emotion,
                    audio: c.audio,
                    source: c.source,
                    text: c.text,
                    seconds: c.seconds,
                    heard_tag: c.heard_tag,
                    reason: c.reason,
                    score: c.score,
                    health: Some(c.health),
                    secondary_audio: c.secondary_audio,
                    secondary_source: c.secondary_source,
                    secondary_text: c.secondary_text,
                })
                .collect();
            let detail = if report.used_asr || report.used_ser || report.used_speaker_filter {
                "onnx"
            } else {
                "dsp"
            };
            Ok((found_candidates, work_dir, detail.to_string()))
        })();

        let mut st = state.lock();
        if st.voice_work.revision != revision || st.active_voice_dir() != dir {
            return;
        }
        st.voice_work.analyzing = false;
        st.voice_work.progress = None;
        match res {
            Ok((cands, work_dir, _asr_used)) => {
                let count = cands.len();
                st.voice_work.candidates = cands;
                st.voice_work.work_dir = Some(work_dir);
                st.voice_work.message = his()
                    .fmt_voice_ui_analyze_done(count as u32, "")
                    .into_string();
            }
            Err(e) => {
                st.voice_work.message = his().fmt_voice_ui_analyze_fail(&e.to_string()).into_string();
            }
        }
    });
}

/// Step 3 commit: copies reference WAV and writes in-process MECT-B2 `zonos_speaker.npy`
/// directly into `voice/<emotion>/` (zero external Python script).
pub fn run_commit_blocking(state: &State, dir: &Path) -> Result<Vec<String>> {
    let (candidates, _work_dir, revision, project_root) = {
        let mut st = state.lock();
        ensure!(st.active_voice_dir() == dir && st.voice_work.committing, "{}", his().error(ErrKey::ErrorVoiceRoleChanged));
        ensure!(!st.voice_work.candidates.is_empty(), "{}", his().error(ErrKey::ErrorVoiceNoPending));
        st.voice_work.progress = Some(0.05);
        st.voice_work.message = his().text(UiKey::VoiceUiEncodingPrefix).into_string();
        (
            st.voice_work.candidates.clone(),
            st.voice_work.work_dir.clone(),
            st.voice_work.revision,
            st.project_root.clone(),
        )
    };

    let client = resolve_or_load_cpu_tts_client(&project_root).unwrap_or_else(active_tts_client);
    let total = candidates.len().max(1);
    let mut committed: Vec<String> = Vec::new();
    for (idx, c) in candidates.iter().enumerate() {
        if state.lock().voice_work.revision != revision {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorVoiceRoleChanged));
        }
        let emo_dir = dir.join(&c.emotion);
        std::fs::create_dir_all(&emo_dir)?;
        let ref_dst = emo_dir.join("reference.wav");
        if c.audio != ref_dst {
            std::fs::copy(&c.audio, &ref_dst)?;
        }
        if client.is_ready_sync() {
            let samples_f64 = load_wav_mono(&ref_dst, 16_000)?;
            let samples_f32: Vec<f32> = samples_f64.into_iter().map(|v| v as f32).collect();
            let emb = client.embed_speaker(&samples_f32, 16_000)?;
            write_npy_f32_1d(&emo_dir.join("zonos_speaker.npy"), &emb)?;
        } else {
            tracing::warn!(
                emotion = %c.emotion,
                "Zonos3 CPU model unavailable on disk; skipping zonos_speaker.npy encoding"
            );
        }
        committed.push(c.emotion.clone());
        let mut st = state.lock();
        st.voice_work.progress = Some((idx + 1) as f32 / total as f32);
    }
    ensure!(!committed.is_empty(), "{}", his().error(ErrKey::ErrorVoiceNoCommitted));
    Ok(committed)
}

/// Silently synthesizes default preview lines in the background once Zonos3 is ready and caches `preview_synth.wav` without playing audio.
pub fn generate_synth_previews_silent(state: &State, voice_dir: &Path, emotions: &[String], lang: &str) {
    if emotions.is_empty() {
        return;
    }
    let (revision, project_root) = {
        let mut st = state.lock();
        if st.active_voice_dir() != voice_dir {
            return;
        }
        st.voice_work.auto_preview_generating = true;
        st.voice_work.message = his().fmt_voice_ui_auto_preview_start(emotions.len() as u32).into_string();
        (st.voice_work.revision, st.project_root.clone())
    };

    let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
        state.lock().voice_work.auto_preview_generating = false;
        return;
    };

    let client = resolve_or_load_cpu_tts_client(&project_root).unwrap_or_else(active_tts_client);
    let never_cancel = AtomicBool::new(false);
    let mut written = 0usize;
    for (idx, emotion) in emotions.iter().enumerate() {
        if state.lock().voice_work.revision != revision {
            return;
        }
        let sample_text = default_preview_text(emotion, lang);
        let options = preview_options(emotion, lang, voice_dir);
        let mut raw_pcm: Vec<u8> = Vec::new();
        let mut sr = 44100u32;
        let mut ch = 1u16;
        let ok = rt
            .block_on(client.synthesize_stream(&sample_text, "", &options, &never_cancel, |chunk| {
                sr = chunk.sample_rate;
                ch = chunk.channels;
                raw_pcm.extend_from_slice(&chunk.pcm);
                Ok(())
            }))
            .is_ok();
        let mut st = state.lock();
        if st.voice_work.revision != revision || st.active_voice_dir() != voice_dir {
            return;
        }
        if ok && !raw_pcm.is_empty() {
            let cache_path = voice_dir.join(emotion).join("preview_synth.wav");
            if write_wav_pcm16_atomic(&cache_path, &raw_pcm, sr, ch).is_ok() {
                written += 1;
            }
        }
        st.voice_work.message = his()
            .fmt_voice_ui_auto_preview_step(emotions.len() as u32, &(idx + 1).to_string(), &label(emotion))
            .into_string();
    }

    let mut st = state.lock();
    if st.voice_work.revision != revision || st.active_voice_dir() != voice_dir {
        return;
    }
    st.voice_work.auto_preview_generating = false;
    st.refresh_voice_assets();
    st.voice_work.message = his()
        .fmt_voice_ui_auto_preview_done(emotions.len() as u32, &written.to_string())
        .into_string();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_preview_request_has_its_own_utterance() {
        let mut ids = HashSet::new();
        for emotion in ["happy", "sad", "sad", "asmr"] {
            let options = preview_options(emotion, "zh", Path::new("voice"));
            let request = TTSClient::build_payload("A", "", &options, None);
            let id = request["utterance"].as_i64().unwrap();
            assert!(id < 0 && ids.insert(id));
            assert_eq!(request["emotion"], emotion);
            assert_eq!(request["voice_dir"], "voice");
        }
    }

    #[test]
    fn preview_waits_for_output_and_distinguishes_failure_from_cancellation() {
        struct PreviewSink {
            queued: AtomicBool,
            result: Delivery,
            cancel_in_drain: bool,
        }
        impl AudioSink for PreviewSink {
            fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> Result<bool> {
                self.queued.store(true, Ordering::Release);
                Ok(true)
            }

            fn drain(&self, _: i64, cancel: &AtomicBool) -> Delivery {
                assert!(self.queued.swap(false, Ordering::AcqRel));
                if self.cancel_in_drain {
                    cancel.store(true, Ordering::Release);
                }
                self.result
            }

            fn stop(&self) {}
        }
        for (result, cancel_in_drain) in [
            (Delivery::Played, false),
            (Delivery::Failed, false),
            (Delivery::Skipped, true),
        ] {
            let sink = PreviewSink { queued: AtomicBool::new(false), result, cancel_in_drain };
            let chunk = AudioChunk {
                pcm: vec![0; 4],
                sample_rate: 44100,
                channels: 2,
                spatial: None,
                scene: None,
            };
            let played = play_preview_clip(&sink, chunk, 1., &AtomicBool::new(false));
            assert!(!sink.queued.load(Ordering::Acquire));
            if result == Delivery::Failed {
                assert!(played.is_err());
            } else {
                assert_eq!(played.unwrap(), !cancel_in_drain);
            }
        }
    }

    fn fx(key: &str) -> &'static str {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        let val = FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/voice.json"))
                .expect("valid voice fixture json")
        });
        val[key].as_str().expect(key)
    }

    #[test]
    fn all_16_emotions_have_distinct_japanese_preview_lines() {
        assert_eq!(VOICES.len(), 16);
        let mut seen = HashSet::new();
        for (emo, label_key) in VOICES {
            let expected = his().text(label_key).into_string();
            assert_eq!(label(emo), expected);
            assert!(!expected.trim().is_empty());
            let (ref_l, txt_l, line) = preview_tts_spec(emo, "ja");
            assert_eq!(ref_l, "ja");
            assert_eq!(txt_l, "ja");
            assert!(!line.trim().is_empty(), "empty line for {emo}");
            assert!(
                seen.insert(line.clone()),
                "duplicate default preview line for {emo}: {line}"
            );
            // Companion TTS preview is strictly pinned to JA regardless of legacy input aliases.
            assert_eq!(preview_tts_spec(emo, "zh"), ("ja", "ja", line.clone()));
            assert_eq!(preview_tts_spec(emo, "en"), ("ja", "ja", line));
        }
        assert_eq!(
            label("unknown"),
            wife_i18n::his().text(wife_i18n::UiKey::VoiceUiOtherVoice).as_str()
        );
    }

    #[test]
    fn custom_preview_text_overrides_default_and_disables_caching() {
        let (txt, is_def) = resolve_preview_text("   ", "happy", "ja");
        assert!(is_def);
        assert_eq!(txt, default_preview_text("happy", "ja"));

        let (custom, is_def2) = resolve_preview_text(fx("custom_preview_padded"), "happy", "ja");
        assert!(!is_def2);
        assert_eq!(custom, fx("custom_preview"));

        let plan = decide_synth_preview_plan(&SynthPreviewInput {
            readiness: SynthReadiness::Ready,
            custom_text: fx("custom_preview"),
            emotion: "happy",
            lang: "ja",
            preview_synth_path: Path::new("nonexistent.wav"),
        });
        assert_eq!(
            plan,
            SynthPreviewPlan::LiveSynthesize {
                text: fx("custom_preview").into(),
                cache_default: false,
            }
        );
    }

    #[test]
    fn asleep_without_cache_never_falls_back_to_reference_wav() {
        let tmp = std::env::temp_dir().join(format!("wife_ui_voice_plan_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        // Even if reference.wav exists, missing preview_synth.wav must NOT play reference.wav
        std::fs::write(tmp.join("reference.wav"), b"fake").unwrap();
        let cache = tmp.join("preview_synth.wav");
        let _ = std::fs::remove_file(&cache);

        let plan_no_cache = decide_synth_preview_plan(&SynthPreviewInput {
            readiness: SynthReadiness::Sleeping,
            custom_text: "",
            emotion: "happy",
            lang: "zh",
            preview_synth_path: &cache,
        });
        assert_eq!(
            plan_no_cache,
            SynthPreviewPlan::BlockedNeedWake {
                reason: msg_need_wake_for_synth(),
            }
        );

        // Awake while TTS is still warming up without cache also stays blocked rather than playing reference.wav.
        let plan_warming = decide_synth_preview_plan(&SynthPreviewInput {
            readiness: SynthReadiness::AwakeNotReady,
            custom_text: "",
            emotion: "happy",
            lang: "zh",
            preview_synth_path: &cache,
        });
        assert_eq!(
            plan_warming,
            SynthPreviewPlan::BlockedNeedWake {
                reason: msg_need_wake_for_synth(),
            }
        );

        // Once preview_synth.wav exists, asleep or awake-not-ready + empty custom text plays cached synth.
        std::fs::write(&cache, b"RIFF0000WAVE").unwrap();
        let plan_cached = decide_synth_preview_plan(&SynthPreviewInput {
            readiness: SynthReadiness::Sleeping,
            custom_text: "",
            emotion: "happy",
            lang: "zh",
            preview_synth_path: &cache,
        });
        assert_eq!(plan_cached, SynthPreviewPlan::PlayCachedSynth(cache.clone()));

        let plan_warming_cached = decide_synth_preview_plan(&SynthPreviewInput {
            readiness: SynthReadiness::AwakeNotReady,
            custom_text: "",
            emotion: "happy",
            lang: "zh",
            preview_synth_path: &cache,
        });
        assert_eq!(plan_warming_cached, SynthPreviewPlan::PlayCachedSynth(cache.clone()));

        // Asleep + custom text still requires waking up (cannot synthesize custom text offline).
        let plan_custom = decide_synth_preview_plan(&SynthPreviewInput {
            readiness: SynthReadiness::Sleeping,
            custom_text: fx("custom_line_offline"),
            emotion: "happy",
            lang: "zh",
            preview_synth_path: &cache,
        });
        assert_eq!(
            plan_custom,
            SynthPreviewPlan::BlockedNeedWake {
                reason: msg_need_wake_for_synth(),
            }
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn clear_tts_client_clears_active_slot() {
        register_tts_client(TTSClient::unavailable());
        assert!(
            ACTIVE_TTS_CLIENT.lock().is_some(),
            "register_tts_client must populate ACTIVE_TTS_CLIENT"
        );
        clear_tts_client();
        assert!(
            ACTIVE_TTS_CLIENT.lock().is_none(),
            "clear_tts_client must drop the registered TTSClient from ACTIVE_TTS_CLIENT"
        );
        assert!(!active_tts_client().is_ready_sync());
    }

    #[test]
    fn wav_pcm16_atomic_roundtrip_and_float_reference_clamping() {
        let tmp = std::env::temp_dir().join(format!("wife_ui_wav_rt_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        // 1. PCM16 stereo roundtrip (e.g. Zonos3 cached preview_synth.wav)
        let pcm_path = tmp.join("preview_synth.wav");
        let pcm_in: Vec<u8> = [1000i16, -1000, 12345, -23456]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        write_wav_pcm16_atomic(&pcm_path, &pcm_in, 44100, 2).unwrap();
        let loaded = load_wav_pcm16(&pcm_path).unwrap();
        assert_eq!(loaded.sample_rate, 44100);
        assert_eq!(loaded.channels, 2);
        assert_eq!(loaded.pcm, pcm_in);

        // 2. 32-bit float reference.wav clamping via wav_mono
        let float_path = tmp.join("reference.wav");
        let samples = [1.5f32, 1.0, 0.5, 0.0, -0.5, -1.0, -1.8];
        let data_len = (samples.len() * 4) as u32;
        let mut raw = Vec::with_capacity(44 + data_len as usize);
        raw.extend_from_slice(b"RIFF");
        raw.extend_from_slice(&(36 + data_len).to_le_bytes());
        raw.extend_from_slice(b"WAVEfmt ");
        raw.extend_from_slice(&16u32.to_le_bytes());
        raw.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&44100u32.to_le_bytes());
        raw.extend_from_slice(&(44100u32 * 4).to_le_bytes());
        raw.extend_from_slice(&4u16.to_le_bytes());
        raw.extend_from_slice(&32u16.to_le_bytes());
        raw.extend_from_slice(b"data");
        raw.extend_from_slice(&data_len.to_le_bytes());
        for &s in &samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&float_path, &raw).unwrap();
        let ref_chunk = load_wav_pcm16(&float_path).unwrap();
        let decoded: Vec<i16> = ref_chunk
            .pcm
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(decoded, vec![32767, 32767, 16384, 0, -16384, -32767, -32767]);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn leaving_a_role_invalidates_the_draft_and_only_releases_owned_work(){
        let root=std::env::temp_dir().join(format!("voice-test-{}",std::process::id()));
        let lease=Arc::new(VoiceScratch::new(&root).unwrap());
        let path=lease.0.clone();
        let mut draft=VoiceWork::default();
        draft.work_dir=Some(lease.clone());
        draft.analyzing=true;
        let generation=draft.revision;
        draft.clear_draft();
        assert!(!draft.is_busy() && draft.revision!=generation);
        assert!(path.is_dir());
        drop(lease);
        assert!(!path.exists());
        let _=std::fs::remove_dir(root.join("data/tmp"));
        let _=std::fs::remove_dir(root.join("data"));
        let _=std::fs::remove_dir(root);
    }

    #[test]
    fn voice_work_draft_candidate_edit_and_removal() {
        let mut work = VoiceWork::default();
        work.candidates.push(VoiceCandidate {
            emotion: "general".into(),
            audio: PathBuf::from("a.wav"),
            source: "a.wav".into(),
            text: fx("cand_text_1").into(),
            seconds: 4.2,
            heard_tag: "neutral".into(),
            reason: fx("cand_reason_1").into(),
            score: 2.5,
            health: None,
            secondary_audio: None,
            secondary_source: None,
            secondary_text: None,
        });
        work.candidates.push(VoiceCandidate {
            emotion: "happy".into(),
            audio: PathBuf::from("b.wav"),
            source: "b.wav".into(),
            text: fx("cand_text_2").into(),
            seconds: 3.5,
            heard_tag: "happy".into(),
            reason: fx("cand_reason_2").into(),
            score: 4.1,
            health: None,
            secondary_audio: None,
            secondary_source: None,
            secondary_text: None,
        });

        assert!(work.set_candidate_emotion(0, "affectionate".into()));
        assert_eq!(work.candidates[0].emotion, "affectionate");
        assert!(work.set_candidate_text(0, fx("cand_text_edited").into()));
        assert_eq!(work.candidates[0].text, fx("cand_text_edited"));

        assert!(work.remove_candidate(1));
        assert_eq!(work.candidates.len(), 1);
        assert!(!work.remove_candidate(5));

        work.clear_draft();
        assert!(work.candidates.is_empty());
    }

    struct SyntheticClipSpec {
        sr: u32,
        lead_ms: usize,
        speech_ms: usize,
        trail_ms: usize,
        amp: f32,
        noise_amp: f32,
    }

    fn synth_speech_like_clip(spec: SyntheticClipSpec) -> Vec<f32> {
        let lead = (spec.sr as usize * spec.lead_ms) / 1000;
        let speech = (spec.sr as usize * spec.speech_ms) / 1000;
        let trail = (spec.sr as usize * spec.trail_ms) / 1000;
        let total = lead + speech + trail;
        let mut out = Vec::with_capacity(total);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..total {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let white = ((state >> 33) as f32 / (u32::MAX as f32 / 2.0)) - 1.0;
            let noise = spec.noise_amp * white;
            let sig = if i >= lead && i < lead + speech {
                let t = (i - lead) as f32 / spec.sr as f32;
                let env = 0.7 + 0.3 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
                spec.amp
                    * env
                    * (0.7 * (2.0 * std::f32::consts::PI * 240.0 * t).sin()
                        + 0.3 * (2.0 * std::f32::consts::PI * 480.0 * t).sin())
            } else {
                0.0
            };
            out.push(sig + noise);
        }
        out
    }

    #[test]
    fn voice_clip_health_clean_noisy_clipped_silent_and_leading_silence() {
        // 1. Clean 24 kHz clip: 200 ms lead + 3600 ms speech + 200 ms trail, low noise floor
        let clean = synth_speech_like_clip(SyntheticClipSpec {
            sr: 24_000,
            lead_ms: 200,
            speech_ms: 3_600,
            trail_ms: 200,
            amp: 0.28,
            noise_amp: 0.0002,
        });
        let r_clean = analyze_voice_clip_health(&clean, 24_000);
        assert_eq!(r_clean.severity, ClipHealthSeverity::Clean, "{r_clean:?}");
        assert!(r_clean.issues.is_empty(), "{r_clean:?}");
        assert_eq!(r_clean.sample_rate_quality, SampleRateQuality::Optimal);
        assert!(r_clean.snr_db >= 30.0, "expected high SNR: {r_clean:?}");
        assert_eq!(r_clean.clipped_samples, 0);
        assert!(r_clean.leading_silence_ms <= 260);
        assert!(r_clean.active_speech_ms >= 3_400);
        assert!(r_clean.quality_score >= 0.95);

        // 2. Noisy clip: strong background noise (~ -24 dBFS) with speech (~ -18 dBFS) -> SNR < 10 dB
        let noisy = synth_speech_like_clip(SyntheticClipSpec {
            sr: 24_000,
            lead_ms: 400,
            speech_ms: 3_200,
            trail_ms: 400,
            amp: 0.22,
            noise_amp: 0.12,
        });
        let r_noisy = analyze_voice_clip_health(&noisy, 24_000);
        assert!(r_noisy.has_issue(ClipHealthIssue::Noisy), "{r_noisy:?}");
        assert_ne!(r_noisy.severity, ClipHealthSeverity::Clean);
        assert!(r_noisy.snr_db < 15.0, "expected low SNR: {r_noisy:?}");

        // 3. Clipped clip: overdriven samples saturating at +/-1.0
        let clipped: Vec<f32> = synth_speech_like_clip(SyntheticClipSpec {
            sr: 24_000,
            lead_ms: 100,
            speech_ms: 3_000,
            trail_ms: 100,
            amp: 2.2,
            noise_amp: 0.0001,
        })
            .into_iter()
            .map(|x| x.clamp(-1.0, 1.0))
            .collect();
        let r_clip = analyze_voice_clip_health(&clipped, 24_000);
        assert!(r_clip.has_issue(ClipHealthIssue::Clipped), "{r_clip:?}");
        assert!(r_clip.clipping_ratio >= 0.01);
        assert_eq!(r_clip.severity, ClipHealthSeverity::Error);

        // 4. Silent / empty clips
        let silent = vec![0.0f32; 24_000 * 2];
        let r_silent = analyze_voice_clip_health(&silent, 24_000);
        assert!(r_silent.has_issue(ClipHealthIssue::EmptyOrSilent));
        assert_eq!(r_silent.severity, ClipHealthSeverity::Error);
        assert_eq!(r_silent.active_speech_ms, 0);
        assert_eq!(r_silent.quality_score, 0.0);

        let r_empty = analyze_voice_clip_health(&[], 24_000);
        assert!(r_empty.has_issue(ClipHealthIssue::EmptyOrSilent));
        assert_eq!(r_empty.severity, ClipHealthSeverity::Error);

        // 5. Excessive leading silence (1800 ms) + inadequate 8 kHz sample rate
        let lead_heavy = synth_speech_like_clip(SyntheticClipSpec {
            sr: 8_000,
            lead_ms: 1_800,
            speech_ms: 3_000,
            trail_ms: 200,
            amp: 0.25,
            noise_amp: 0.0002,
        });
        let r_lead = analyze_voice_clip_health(&lead_heavy, 8_000);
        assert!(r_lead.has_issue(ClipHealthIssue::ExcessiveLeadingSilence));
        assert!(r_lead.has_issue(ClipHealthIssue::LowSampleRate));
        assert_eq!(r_lead.sample_rate_quality, SampleRateQuality::Inadequate);
        assert!(r_lead.leading_silence_ms >= 1_700);
        assert_eq!(r_lead.severity, ClipHealthSeverity::Error);
    }

    #[test]
    fn voice_clip_file_inspection_and_emotion_coverage_summary() {
        let tmp = std::env::temp_dir().join(format!("wife_ui_health_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let wav_path = tmp.join("clean_ref.wav");
        let clean = synth_speech_like_clip(SyntheticClipSpec {
            sr: 24_000,
            lead_ms: 100,
            speech_ms: 3_200,
            trail_ms: 100,
            amp: 0.25,
            noise_amp: 0.0001,
        });
        let pcm: Vec<u8> = clean
            .iter()
            .flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
            .collect();
        write_wav_pcm16_atomic(&wav_path, &pcm, 24_000, 1).unwrap();

        let report = analyze_voice_clip_file(&wav_path).unwrap();
        assert_eq!(report.sample_rate_hz, 24_000);
        assert_eq!(report.severity, ClipHealthSeverity::Clean);
        let _ = std::fs::remove_dir_all(&tmp);

        let warn_report = ClipHealthReport {
            severity: ClipHealthSeverity::Warning,
            issues: vec![ClipHealthIssue::ExcessiveLeadingSilence],
            ..report.clone()
        };
        let err_report = ClipHealthReport {
            severity: ClipHealthSeverity::Error,
            issues: vec![ClipHealthIssue::Clipped],
            ..report.clone()
        };

        let cands = vec![
            VoiceCandidate {
                emotion: "general".into(),
                audio: PathBuf::from("g1.wav"),
                source: "g1.wav".into(),
                text: String::new(),
                seconds: 3.4,
                heard_tag: String::new(),
                reason: String::new(),
                score: 1.0,
                health: Some(report),
                secondary_audio: None,
                secondary_source: None,
                secondary_text: None,
            },
            VoiceCandidate {
                emotion: "general".into(),
                audio: PathBuf::from("g2.wav"),
                source: "g2.wav".into(),
                text: String::new(),
                seconds: 3.4,
                heard_tag: String::new(),
                reason: "clipped".into(),
                score: 0.4,
                health: Some(err_report.clone()),
                secondary_audio: None,
                secondary_source: None,
                secondary_text: None,
            },
            VoiceCandidate {
                emotion: "happy".into(),
                audio: PathBuf::from("h.wav"),
                source: "h.wav".into(),
                text: String::new(),
                seconds: 3.4,
                heard_tag: String::new(),
                reason: "excessive_leading_silence".into(),
                score: 0.9,
                health: Some(warn_report),
                secondary_audio: None,
                secondary_source: None,
                secondary_text: None,
            },
            VoiceCandidate {
                emotion: "sad".into(),
                audio: PathBuf::from("s.wav"),
                source: "s.wav".into(),
                text: String::new(),
                seconds: 3.4,
                heard_tag: String::new(),
                reason: "clipped".into(),
                score: 0.3,
                health: Some(err_report),
                secondary_audio: None,
                secondary_source: None,
                secondary_text: None,
            },
        ];

        let cov = summarize_emotion_coverage(&cands);
        assert_eq!(cov.total_slots, 16);
        assert_eq!(cov.covered_slots, 3);
        assert_eq!(cov.clean_slots, 1);
        assert_eq!(cov.warning_slots, 1);
        assert_eq!(cov.error_slots, 1);
        assert_eq!(cov.missing_emotions.len(), 13);
        assert_eq!(cov.duplicate_emotions, vec!["general".to_string()]);
        assert!((cov.coverage_ratio - (3.0 / 16.0)).abs() < 1e-6);
    }

    #[test]
    fn collect_audio_inputs_scans_nested_subdirectories_recursively() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_ui_recursive_voice_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let form_a = tmp.join("form_a").join("excited");
        let form_b = tmp.join("form_b").join("asmr").join("deep");
        std::fs::create_dir_all(&form_a).unwrap();
        std::fs::create_dir_all(&form_b).unwrap();
        let a_wav = form_a.join("clip1.wav");
        let b_flac = form_b.join("clip2.flac");
        let b_txt = form_b.join("readme.txt");
        std::fs::write(&a_wav, b"RIFF").unwrap();
        std::fs::write(&b_flac, b"fLaC").unwrap();
        std::fs::write(&b_txt, b"ignore").unwrap();

        let found = collect_audio_inputs(&[], &[tmp.clone()]);
        assert_eq!(found.len(), 2, "must recursively discover nested audio files: {found:?}");
        assert!(found.contains(&a_wav));
        assert!(found.contains(&b_flac));
        assert!(!found.contains(&b_txt));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn f32_gain_soft_limiter_prevents_hard_clipping_and_voice_version_restore_roundtrips() {
        let hot: Vec<u8> = [30_000i16, -30_000, 16_384, -16_384]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let limited = apply_f32_gain_soft_limit_pcm16(&hot, 2.0);
        let samples: Vec<i16> = limited
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        // Ceiling is 0.95 -> max sample strictly under 31_135 (no int16 +/-32767 hard clipping).
        assert!(
            samples.iter().all(|&s| s.abs() < 31_135),
            "expected smooth f32 soft-knee limiting under 0.95 ceiling: {samples:?}"
        );

        let tmp = std::env::temp_dir().join(format!(
            "wife_ui_ver_restore_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mut idx = UiVoiceVersionIndex::new("hana");
        idx.register_version(
            UiVoiceVersionEntry {
                version_id: "v1".into(),
                label: "Take 1".into(),
                engine: "zonos3-mini".into(),
                snapshot_rel_dir: "versions/v1".into(),
                pace_scale: 1.0,
                preview_text: "test".into(),
                preview_rel_wav: None,
                created_at: "2026-12-30".into(),
                pinned: true,
                notes: String::new(),
            },
            true,
        )
        .unwrap();
        idx.register_version(
            UiVoiceVersionEntry {
                version_id: "v2".into(),
                label: "Take 2".into(),
                engine: "zonos3-mini".into(),
                snapshot_rel_dir: ".".into(),
                pace_scale: 0.96,
                preview_text: "test2".into(),
                preview_rel_wav: None,
                created_at: "2026-12-30".into(),
                pinned: false,
                notes: String::new(),
            },
            true,
        )
        .unwrap();
        idx.save(&tmp).unwrap();

        let listed = list_voice_versions(&tmp, "hana").unwrap();
        assert_eq!(listed.active_version_id, "v2");
        assert_eq!(listed.versions.len(), 2);

        let (restored, active_dir) = restore_voice_version(&tmp, "hana", "v1").unwrap();
        assert_eq!(restored.version_id, "v1");
        assert_eq!(active_dir, tmp.join("versions/v1"));
        assert_eq!(list_voice_versions(&tmp, "hana").unwrap().active_version_id, "v1");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
