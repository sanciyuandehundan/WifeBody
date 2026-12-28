//! Pure-CPU Gemma 4 E4B audio frontend (`e4b-audio-lora-1203` + native `JsonSchemaFsm`).
//! The trained adapter's exact prompt, label, and JSON schema contract is loaded at runtime
//! from `wife_core::embedded_assets::E4B_LORA_1203_CONTRACT_JSON`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use wife_infer::audio_llm_cpu::{AudioAdapter, NativeCpuAudioLlm};

pub use crate::engines::traits::{
    base64_encode, has_char_repeat_loop, sanitize_external_data_field, sanitize_sensor_output,
    AudioUnderstander, MicEventScope, VocalEventKind,
};

pub const DEFAULT_E4B_MANIFEST_REL: &str = "models/asr-gemma4-e4b-audio-cpu.managed.json";
pub const E4B_MODEL_ALIAS: &str = "gemma4-e4b-audio-cpu";
pub const EVENT_CODES: &[&str] = &["A", "B", "C", "D", "E", "F"];
/// Default generous character budget for computer system audio transcripts before E4B summarization.
pub const DEFAULT_COMPUTER_VOICE_BUDGET_CHARS: usize = 2048;

/// Unified audio category shared with `wife_mind::slots::AudioKind`.
pub use wife_mind::slots::AudioKind;

#[derive(Debug, Clone, Deserialize)]
struct ContractAudioKinds {
    voice: String,
    music: String,
    sfx: String,
    ambient: String,
    silence: String,
    list: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractEventEntry {
    id: String,
    label: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractAmbientEntry {
    id: String,
    label: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractAliasEntry {
    canonical: String,
    aliases: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractAudioKeys {
    kind: String,
    detail: String,
    mood: String,
    summary: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractMicKeys {
    kind: String,
    mood: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractSchemaKeys {
    audio: ContractAudioKeys,
    mic: ContractMicKeys,
    summary: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractPrompts {
    audio: String,
    mic: String,
    computer_voice_summary: String,
    mic_event_choice_0: String,
    mic_event_choice_1: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractEventLabels {
    speech_choice: String,
    non_speech_choices: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractConfirmPrompt {
    prefix: String,
    suffix: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ContractFormats {
    foreign_fallback_lang: String,
    tone_prefix_parts: [String; 2],
    detail_mood_sep: String,
    music_tpl: [String; 2],
    ambient_tpl: [String; 2],
    other_tpl: [String; 2],
    foreign_gist_sep: String,
    foreign_mood_sep: String,
    foreign_outer_tpl: [String; 3],
    confirm_hints: Vec<String>,
    trim_chars: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct E4bContract {
    audio_kinds: ContractAudioKinds,
    audio_details: Vec<String>,
    foreign_speech_details: Vec<String>,
    ambient_sound_details: Vec<String>,
    light_music_detail: String,
    foreign_dub_label: String,
    mic_types: Vec<String>,
    mic_moods: Vec<String>,
    neutral_moods: Vec<String>,
    mic_events: Vec<ContractEventEntry>,
    mic_ambient_events: Vec<ContractAmbientEntry>,
    sense_events: Vec<[String; 2]>,
    #[serde(default)]
    sense_emotions: Vec<[String; 2]>,
    vocal_aliases: Vec<ContractAliasEntry>,
    schema_keys: ContractSchemaKeys,
    prompts: ContractPrompts,
    mic_event_labels: Vec<Vec<String>>,
    event_labels: ContractEventLabels,
    confirm_prompt: ContractConfirmPrompt,
    formats: ContractFormats,
}

fn contract() -> &'static E4bContract {
    static CONTRACT: OnceLock<E4bContract> = OnceLock::new();
    CONTRACT.get_or_init(|| {
        serde_json::from_str(wife_core::embedded_assets::E4B_LORA_1203_CONTRACT_JSON)
            .expect("embedded e4b_lora_1203_contract.json must be valid JSON")
    })
}

/// Returns the trained E4B contract prompt for `audio_schema()` classification.
pub fn audio_classification_prompt() -> &'static str {
    contract().prompts.audio.as_str()
}

/// Returns the trained E4B contract prompt for `mic_schema()` classification.
pub fn mic_classification_prompt() -> &'static str {
    contract().prompts.mic.as_str()
}

/// Helpers mapping `VocalEventKind` to E4B contract labels and locale prompts.
pub fn vocal_event_as_str(kind: VocalEventKind) -> &'static str {
    let id = kind.as_id();
    contract()
        .mic_events
        .iter()
        .find(|e| e.id == id)
        .map(|e| e.label.as_str())
        .unwrap_or(id)
}

pub fn vocal_event_prompt_key(kind: VocalEventKind) -> wife_i18n::PromptKey {
    match kind {
        VocalEventKind::Laugh => wife_i18n::PromptKey::MicEventLaugh,
        VocalEventKind::Chuckle => wife_i18n::PromptKey::MicEventChuckle,
        VocalEventKind::Sigh => wife_i18n::PromptKey::MicEventSigh,
        VocalEventKind::LongSigh => wife_i18n::PromptKey::MicEventLongSigh,
        VocalEventKind::Cough => wife_i18n::PromptKey::MicEventCough,
        VocalEventKind::Sneeze => wife_i18n::PromptKey::MicEventSneeze,
        VocalEventKind::Sob => wife_i18n::PromptKey::MicEventSob,
        VocalEventKind::Sniff => wife_i18n::PromptKey::MicEventSniff,
        VocalEventKind::ThroatClear => wife_i18n::PromptKey::MicEventThroatClear,
        VocalEventKind::Yawn => wife_i18n::PromptKey::MicEventYawn,
        VocalEventKind::Gasp => wife_i18n::PromptKey::MicEventGasp,
    }
}

pub fn vocal_event_description_for(kind: VocalEventKind, her: &wife_i18n::HerLocale<'_>) -> String {
    her.text(vocal_event_prompt_key(kind)).into_string()
}

pub fn vocal_event_description(kind: VocalEventKind) -> String {
    vocal_event_description_for(kind, &wife_i18n::global().her())
}

pub fn vocal_event_from_label(raw: &str) -> Option<VocalEventKind> {
    let norm = normalize_paralinguistic_label(raw)?;
    VocalEventKind::ALL
        .into_iter()
        .find(|k| vocal_event_as_str(*k) == norm)
}

/// Maps a SenseVoice emotion tag (`happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`)
/// to a localized contract mood label for zero-cost `audio_mood` fallback when E4B is absent/unavailable.
pub fn sensevoice_emotion_to_mood(emotion: &str) -> Option<&'static str> {
    let key = emotion.trim().to_ascii_lowercase();
    if key.is_empty() || key == "neutral" || key == "unknown" {
        return None;
    }
    contract()
        .sense_emotions
        .iter()
        .find(|pair| pair[0].eq_ignore_ascii_case(&key))
        .map(|pair| pair[1].as_str())
}

/// Normalize 11 paralinguistic labels (supporting contract labels and English VocalSound/AudioSet aliases).
pub fn normalize_paralinguistic_label(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lowered = trimmed
        .to_ascii_lowercase()
        .replace('_', " ")
        .replace('-', " ");
    let key = lowered.split_whitespace().collect::<Vec<_>>().join(" ");
    for group in &contract().vocal_aliases {
        if group.aliases.iter().any(|a| a == &key) {
            return Some(group.canonical.as_str());
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum E4bFieldRule {
    Enum(&'static [String]),
    StrRange { min_len: usize, max_len: usize },
    Boolean,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct E4bSchemaField {
    pub name: &'static str,
    pub rule: E4bFieldRule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct E4bSchema {
    pub fields: Vec<E4bSchemaField>,
}

impl E4bSchema {
    pub fn to_json(&self) -> Value {
        let mut req = Vec::with_capacity(self.fields.len());
        let mut props = Map::new();
        for f in &self.fields {
            req.push(Value::String(f.name.to_string()));
            let prop = match &f.rule {
                E4bFieldRule::Enum(opts) => json!({
                    "type": "string",
                    "enum": opts,
                }),
                E4bFieldRule::StrRange { min_len, max_len } => json!({
                    "type": "string",
                    "minLength": min_len,
                    "maxLength": max_len,
                }),
                E4bFieldRule::Boolean => json!({
                    "type": "boolean",
                }),
            };
            props.insert(f.name.to_string(), prop);
        }
        json!({
            "type": "object",
            "required": req,
            "additionalProperties": false,
            "properties": props,
        })
    }
}

pub fn audio_schema() -> &'static E4bSchema {
    static SCHEMA: OnceLock<E4bSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let c = contract();
        E4bSchema {
            fields: vec![
                E4bSchemaField {
                    name: c.schema_keys.audio.kind.as_str(),
                    rule: E4bFieldRule::Enum(c.audio_kinds.list.as_slice()),
                },
                E4bSchemaField {
                    name: c.schema_keys.audio.detail.as_str(),
                    rule: E4bFieldRule::Enum(c.audio_details.as_slice()),
                },
                E4bSchemaField {
                    name: c.schema_keys.audio.mood.as_str(),
                    rule: E4bFieldRule::StrRange {
                        min_len: 1,
                        max_len: wife_infer::RUNAWAY_MAX_CHARS,
                    },
                },
                E4bSchemaField {
                    name: c.schema_keys.audio.summary.as_str(),
                    rule: E4bFieldRule::StrRange {
                        min_len: 1,
                        max_len: wife_infer::RUNAWAY_MAX_CHARS,
                    },
                },
            ],
        }
    })
}

pub fn mic_schema() -> &'static E4bSchema {
    static SCHEMA: OnceLock<E4bSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let c = contract();
        E4bSchema {
            fields: vec![
                E4bSchemaField {
                    name: c.schema_keys.mic.kind.as_str(),
                    rule: E4bFieldRule::Enum(c.mic_types.as_slice()),
                },
                E4bSchemaField {
                    name: c.schema_keys.mic.mood.as_str(),
                    rule: E4bFieldRule::Enum(c.mic_moods.as_slice()),
                },
            ],
        }
    })
}

pub fn mic_event_schema() -> &'static E4bSchema {
    static SCHEMA: OnceLock<E4bSchema> = OnceLock::new();
    static CODES: OnceLock<Vec<String>> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let codes = CODES.get_or_init(|| EVENT_CODES.iter().map(|s| (*s).to_string()).collect());
        E4bSchema {
            fields: vec![E4bSchemaField {
                name: "code",
                rule: E4bFieldRule::Enum(codes.as_slice()),
            }],
        }
    })
}

pub fn mic_present_schema() -> &'static E4bSchema {
    static SCHEMA: OnceLock<E4bSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| E4bSchema {
        fields: vec![E4bSchemaField {
            name: "present",
            rule: E4bFieldRule::Boolean,
        }],
    })
}

pub fn computer_voice_summary_schema() -> &'static E4bSchema {
    static SCHEMA: OnceLock<E4bSchema> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let c = contract();
        E4bSchema {
            fields: vec![E4bSchemaField {
                name: c.schema_keys.summary.as_str(),
                rule: E4bFieldRule::StrRange {
                    min_len: 10,
                    max_len: wife_infer::RUNAWAY_MAX_CHARS,
                },
            }],
        }
    })
}

fn clean_text(s: &str) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let trim_chars = &contract().formats.trim_chars;
    collapsed
        .trim_matches(|c: char| trim_chars.iter().any(|t| t.starts_with(c) && t.len() == c.len_utf8()))
        .to_string()
}

/// Format computer audio summary, appending translated gist for foreign speech when available.
pub fn format_non_speech_event_with_zh_gist(
    audio_kind: &str,
    audio_summary: &str,
    audio_mood: &str,
    foreign_lang: Option<&str>,
    zh_gist: Option<&str>,
) -> String {
    let desc = clean_text(audio_summary);
    if desc.is_empty() {
        return String::new();
    }
    let gist = zh_gist.map(clean_text).unwrap_or_default();
    if gist.is_empty() {
        return format_non_speech_event(audio_kind, audio_summary, audio_mood);
    }
    let f = &contract().formats;
    let mood = clean_text(audio_mood);
    let lang = foreign_lang.unwrap_or(f.foreign_fallback_lang.as_str());
    let detail = if mood.is_empty() {
        format!("{desc}{}{gist}", f.foreign_gist_sep)
    } else {
        format!("{desc}{}{gist}{}{mood}", f.foreign_gist_sep, f.foreign_mood_sep)
    };
    format!(
        "{}{lang}{}{detail}{}",
        f.foreign_outer_tpl[0], f.foreign_outer_tpl[1], f.foreign_outer_tpl[2]
    )
}

/// Format computer non-speech audio summary for timeline context.
pub fn format_non_speech_event(audio_kind: &str, audio_summary: &str, audio_mood: &str) -> String {
    let desc = clean_text(audio_summary);
    if desc.is_empty() {
        return String::new();
    }
    let c = contract();
    let f = &c.formats;
    let mood = clean_text(audio_mood);
    let detail = if mood.is_empty() {
        desc
    } else {
        format!("{desc}{}{mood}", f.detail_mood_sep)
    };
    if audio_kind == c.audio_kinds.music {
        format!("{}{detail}{}", f.music_tpl[0], f.music_tpl[1])
    } else if audio_kind == c.audio_kinds.ambient {
        format!("{}{detail}{}", f.ambient_tpl[0], f.ambient_tpl[1])
    } else {
        format!("{}{detail}{}", f.other_tpl[0], f.other_tpl[1])
    }
}

/// Format a non-neutral vocal mood prefix.
pub fn format_user_tone_prefix(audio_mood: &str) -> String {
    let mood = clean_text(audio_mood);
    let c = contract();
    if mood.is_empty() || c.neutral_moods.iter().any(|m| m == &mood) {
        String::new()
    } else {
        format!("{}{mood}{}", c.formats.tone_prefix_parts[0], c.formats.tone_prefix_parts[1])
    }
}

/// Convert microphone paralinguistic event label to localized timeline description for `her`.
pub fn format_mic_non_speech_event_for(her: &wife_i18n::HerLocale<'_>, kind: &str) -> String {
    let Some(ev) = vocal_event_from_label(kind) else {
        return String::new();
    };
    vocal_event_description_for(ev, her)
}

impl VocalEventKind {
    pub fn as_str(self) -> &'static str {
        vocal_event_as_str(self)
    }

    pub fn from_label(label: &str) -> Option<Self> {
        vocal_event_from_label(label)
    }

    pub fn description_for(self, her: &wife_i18n::HerLocale<'_>) -> String {
        vocal_event_description_for(self, her)
    }

    pub fn description(self) -> String {
        vocal_event_description(self)
    }
}

/// Convert microphone paralinguistic event label to timeline description using active `her` locale.
pub fn format_mic_non_speech_event(kind: &str) -> String {
    format_mic_non_speech_event_for(&wife_i18n::global().her(), kind)
}

/// Convert microphone ambient event label to localized timeline description for `her`.
pub fn mic_ambient_event_line_for(her: &wife_i18n::HerLocale<'_>, kind: &str) -> String {
    let Some(entry) = contract().mic_ambient_events.iter().find(|e| e.label == kind) else {
        return String::new();
    };
    let key = match entry.id.as_str() {
        "ambient_wind" => wife_i18n::PromptKey::MicEventAmbientWind,
        "ambient_rain" => wife_i18n::PromptKey::MicEventAmbientRain,
        _ => return String::new(),
    };
    her.text(key).into_string()
}

pub fn mic_ambient_event_line(kind: &str) -> String {
    mic_ambient_event_line_for(&wife_i18n::global().her(), kind)
}

pub fn is_mic_human_event(kind: &str) -> bool {
    let canonical = normalize_paralinguistic_label(kind).unwrap_or(kind);
    contract().mic_events.iter().any(|e| e.label == canonical)
}

pub fn is_mic_ambient_event(kind: &str) -> bool {
    contract().mic_ambient_events.iter().any(|e| e.label == kind)
}

impl E4bAudioAnalysis {
    pub fn from_value(obj: &Value) -> Option<Self> {
        let keys = &contract().schema_keys.audio;
        Some(Self {
            kind: obj.get(&keys.kind)?.as_str()?.to_string(),
            detail: obj.get(&keys.detail)?.as_str()?.to_string(),
            mood: obj.get(&keys.mood)?.as_str()?.to_string(),
            summary: obj.get(&keys.summary)?.as_str()?.to_string(),
        })
    }

    pub fn audio_kind(&self) -> Option<AudioKind> {
        let k = &contract().audio_kinds;
        if self.kind == k.voice {
            Some(AudioKind::Speech)
        } else if self.kind == k.music {
            Some(AudioKind::Music)
        } else if self.kind == k.sfx {
            Some(AudioKind::Sfx)
        } else if self.kind == k.ambient {
            Some(AudioKind::Ambient)
        } else if self.kind == k.silence {
            Some(AudioKind::Silence)
        } else {
            None
        }
    }

    pub fn speech_language(&self) -> Option<&str> {
        let c = contract();
        if self.kind == c.audio_kinds.voice
            && c.foreign_speech_details.iter().any(|d| d == &self.detail)
        {
            Some(self.detail.as_str())
        } else {
            None
        }
    }

    pub fn ambient_kind(&self) -> &str {
        let c = contract();
        if self.kind == c.audio_kinds.voice && self.speech_language().is_some() {
            c.foreign_dub_label.as_str()
        } else if self.kind == c.audio_kinds.ambient
            && c.ambient_sound_details.iter().any(|d| d == &self.detail)
        {
            self.detail.as_str()
        } else if self.kind == c.audio_kinds.music && self.detail == c.light_music_detail {
            c.light_music_detail.as_str()
        } else {
            &self.kind
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct E4bAudioAnalysis {
    pub kind: String,
    pub detail: String,
    pub mood: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct E4bMicAnalysis {
    pub kind: String,
    pub mood: String,
}

impl E4bMicAnalysis {
    pub fn from_value(obj: &Value) -> Option<Self> {
        let keys = &contract().schema_keys.mic;
        Some(Self {
            kind: obj.get(&keys.kind)?.as_str()?.to_string(),
            mood: obj.get(&keys.mood)?.as_str()?.to_string(),
        })
    }
}

fn parse_audio_object(raw: &str, schema: &E4bSchema) -> Option<Value> {
    let obj = wife_mind::protocol::sensor_object(raw)?;
    wife_infer::grammar::validate_against_schema(&obj, &schema.to_json()).then_some(obj)
}

/// Parse and validate E4B audio summary JSON against the trained contract schema.
pub fn parse_e4b_content(raw_content: &str) -> Option<E4bAudioAnalysis> {
    let obj = parse_audio_object(raw_content, audio_schema())?;
    let mut analysis = E4bAudioAnalysis::from_value(&obj)?;
    analysis.mood = analysis.mood.trim().to_owned();
    analysis.summary = analysis.summary.trim().to_owned();
    if analysis.mood.is_empty() || analysis.summary.is_empty() || has_char_repeat_loop(&analysis.summary) {
        return None;
    }
    Some(analysis)
}

/// Builds a prompt wrapping untrusted computer audio transcripts in explicit delimiters.
pub fn build_computer_voice_summary_prompt(raw_transcript: &str) -> String {
    let safe = sanitize_external_data_field(raw_transcript);
    format!(
        "{}\n\n<audio_transcript_data>\n{safe}\n</audio_transcript_data>",
        contract().prompts.computer_voice_summary
    )
}

/// Parse E4B computer voice summary JSON using contract schema key.
pub fn parse_computer_voice_summary(raw_content: &str) -> Option<String> {
    let obj = wife_mind::protocol::sensor_object(raw_content)?;
    let sanitized = sanitize_sensor_output(obj[&contract().schema_keys.summary].as_str()?)?;

    let cleaned = clean_text(&sanitized);
    if cleaned.is_empty() || has_char_repeat_loop(&cleaned) {
        return None;
    }
    Some(cleaned)
}

fn parse_choice_label(raw: &str, labels: &[String]) -> Option<&'static str> {
    let obj = parse_audio_object(raw, mic_event_schema())?;
    let code = obj["code"].as_str()?;
    let index = EVENT_CODES.iter().position(|&c| c == code)?;
    let c = contract();
    // Return static reference owned by `CONTRACT`.
    let target = labels.get(index)?;
    c.mic_event_labels
        .iter()
        .flat_map(|g| g.iter())
        .find(|s| *s == target)
        .map(String::as_str)
}

fn parse_clear_speech_decision(raw_content: &str) -> Option<bool> {
    let c = contract();
    let label = parse_choice_label(raw_content, &c.mic_event_labels[0])?;
    if label == c.event_labels.speech_choice {
        Some(true)
    } else if c.event_labels.non_speech_choices.iter().any(|x| x == label) {
        Some(false)
    } else {
        None
    }
}

/// Decode 16-bit mono WAV bytes to in-memory `[-1.0, 1.0]` `f32` PCM (zero temp files on disk).
fn decode_wav_pcm16_to_f32(wav: &[u8]) -> Option<Vec<f32>> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]) as usize;
        pos += 8;
        if id == b"data" {
            let end = (pos + size).min(wav.len());
            let payload = &wav[pos..end];
            let mut out = Vec::with_capacity(payload.len() / 2);
            for c in payload.chunks_exact(2) {
                let s = i16::from_le_bytes([c[0], c[1]]);
                out.push((s as f32) / 32768.0);
            }
            return (!out.is_empty()).then_some(out);
        }
        pos = pos.saturating_add(size);
        if size % 2 == 1 {
            pos = pos.saturating_add(1);
        }
    }
    None
}

type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);

// A cancelled waiter must not wait for another capture's encoder or load.
fn lock_for_request<'a, T>(slot: &'a Mutex<T>, cancel: Cancel<'_>) -> Option<parking_lot::MutexGuard<'a, T>> {
    while !cancel() {
        if let Some(guard) = slot.try_lock_for(std::time::Duration::from_millis(10)) {
            return Some(guard);
        }
    }
    None
}

// Dropping the awaiting future (including a host timeout) requests
// cancellation and joins the worker. No detached result can outlive its owner.
struct AudioJob {
    cancelled: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for AudioJob {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

async fn run_job<T: Send + 'static>(
    work: impl FnOnce(Cancel<'_>) -> Option<T> + Send + 'static,
) -> Option<T> {
    let (send, receive) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancelled);
    let worker = std::thread::Builder::new().name("e4b-request".into()).spawn(move || {
        let cancel = || flag.load(Ordering::Acquire);
        if !cancel() {
            let result = work(&cancel);
            if !cancel() { let _ = send.send(result); }
        }
    }).ok()?;
    let owner = AudioJob { cancelled, worker: Some(worker) };
    let result = receive.await.ok().flatten();
    drop(owner);
    result
}

#[derive(Default)]
struct Warmup(Option<std::thread::JoinHandle<()>>);

impl Drop for Warmup {
    fn drop(&mut self) {
        if let Some(worker) = self.0.take() { let _ = worker.join(); }
    }
}

struct EncodedCapture {
    model: std::sync::Weak<NativeCpuAudioLlm>,
    rows: Arc<[f32]>,
}

/// Immutable, mono 16 kHz capture. Clones share the same features until
/// the capture is cancelled or its frontend is stopped.
#[derive(Clone)]
pub struct E4bMicCapture {
    frontend: E4bAudioFrontend,
    pcm: Arc<[f32]>,
    encoded: Arc<Mutex<Option<EncodedCapture>>>,
    choices: Arc<[Mutex<Option<String>>; 2]>,
    cancelled: Arc<AtomicBool>,
    epoch: usize,
}

// A tone belongs to exactly one capture. The configured wait budget begins
// at admission. Rejecting, revoking or superseding the turn stops the worker
// and the scope joins it before the capture can be reclaimed.
pub struct ToneProbe<'scope> {
    worker: Option<std::thread::ScopedJoinHandle<'scope, Option<E4bMicAnalysis>>>,
    audio: Option<&'scope E4bMicCapture>,
    withdrawn: &'scope AtomicBool,
    started: &'scope OnceLock<std::time::Instant>,
    wait_zero: bool,
    cancel: Cancel<'scope>,
}

impl ToneProbe<'_> {
    pub fn withdraw(&self) {
        self.withdrawn.store(true, Ordering::Release);
    }

    pub fn finish(&mut self) -> Option<E4bMicAnalysis> {
        let audio = self.audio.take()?;
        self.started.get_or_init(std::time::Instant::now);
        let result = if let Some(worker) = self.worker.take() {
            worker.join().ok().flatten()
        } else if self.wait_zero {
            // Never launch unbounded sequential E4B inference after ASR completes when wait budget is 0.
            None
        } else {
            audio.tone(self.cancel)
        };
        if (self.cancel)() || audio.stale() { None } else { result }
    }
}

impl Drop for ToneProbe<'_> {
    fn drop(&mut self) { self.withdraw(); }
}

pub fn with_mic_tone<T>(
    audio: Option<&E4bMicCapture>, early: bool, wait: std::time::Duration, invalid: Cancel<'_>,
    run: impl FnOnce(ToneProbe<'_>) -> T,
) -> T {
    let withdrawn = AtomicBool::new(false);
    let started = OnceLock::<std::time::Instant>::new();
    let cancel = || withdrawn.load(Ordering::Acquire) || invalid()
        || (!wait.is_zero() && started.get().is_some_and(|t| t.elapsed() >= wait));
    std::thread::scope(|scope| {
        let worker = audio.filter(|_| early && !cancel()).and_then(|capture| {
            let cancel = &cancel;
            std::thread::Builder::new().name("wife-mic-tone".into())
                .spawn_scoped(scope, move || capture.tone(cancel)).ok()
        });
        run(ToneProbe {
            worker,
            audio,
            withdrawn: &withdrawn,
            started: &started,
            wait_zero: wait.is_zero(),
            cancel: &cancel,
        })
    })
}

impl E4bMicCapture {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn stale(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.epoch != self.frontend.epoch.load(Ordering::Acquire)
    }

    fn features(&self, llm: &Arc<NativeCpuAudioLlm>, cancel: Cancel<'_>) -> Option<Arc<[f32]>> {
        let mut cache = lock_for_request(&self.encoded, cancel)?;
        if cancel() { return None; }
        if let Some(entry) = cache.as_ref() {
            if entry.model.ptr_eq(&Arc::downgrade(llm)) {
                return Some(entry.rows.clone());
            }
        }
        let (_, encoded) = llm.encode_audio_pcm_cancellable(&self.pcm, cancel).ok()?;
        let rows: Arc<[f32]> = encoded.into();
        if cancel() { return None; }
        *cache = Some(EncodedCapture { model: Arc::downgrade(llm), rows: rows.clone() });
        Some(rows)
    }

    fn request(&self, instruction: std::borrow::Cow<'static, str>, schema: &E4bSchema, interrupted: Cancel<'_>) -> Option<String> {
        let prompt = instruction.as_ref();
        let cancel = || interrupted() || self.stale();
        if cancel() || self.pcm.is_empty() { return None; }
        #[cfg(test)]
        if let Some(ref responder) = self.frontend.test_responder {
            let result = responder(prompt);
            return if cancel() { None } else { result };
        }
        let llm = self.frontend.ensure_native_llm(&cancel).ok()?;
        let rows = self.features(&llm, &cancel)?;
        if let std::borrow::Cow::Borrowed(fixed) = &instruction {
            llm.prepare_audio_instruction(fixed, &cancel).ok()?;
        }
        let choose = |prefix: &str, options: &[&str]| {
            llm.choose_continuation(&rows, prompt, prefix, options, AudioAdapter::Audio, &cancel).ok()
        };
        let content = match schema.fields.as_slice() {
            [E4bSchemaField { name: "code", rule: E4bFieldRule::Enum(codes) }] => {
                let refs: Vec<_> = codes.iter().map(String::as_str).collect();
                json!({ "code": codes[choose(r#"{"code":""#, &refs)?] }).to_string()
            }
            [E4bSchemaField { name: "present", rule: E4bFieldRule::Boolean }] => {
                json!({ "present": choose(r#"{"present":"#, &["false", "true"])? == 1 }).to_string()
            }
            _ => llm.generate_gemma_json(&rows, prompt, &schema.to_json(), AudioAdapter::Audio, &cancel)
                .map_err(|err| { if !cancel() { tracing::warn!(%err, "audio schema generation failed"); } }).ok()?,
        };
        (!cancel()).then_some(content)
    }

    /// Schema-constrained audio understanding under `AudioAdapter::Base` using a caller-supplied
    /// JSON Schema (e.g., cross-timespan spatiotemporal comparison without `audio_schema()` lock-in).
    pub fn request_custom_schema(
        &self,
        instruction: &str,
        schema: &serde_json::Value,
        interrupted: Cancel<'_>,
    ) -> Option<String> {
        let cancel = || interrupted() || self.stale();
        if cancel() || self.pcm.is_empty() || instruction.trim().is_empty() {
            return None;
        }
        #[cfg(test)]
        if let Some(ref responder) = self.frontend.test_responder {
            let result = responder(instruction);
            return if cancel() { None } else { result };
        }
        let llm = self.frontend.ensure_native_llm(&cancel).ok()?;
        let rows = self.features(&llm, &cancel)?;
        let content = llm
            .generate_gemma_json(&rows, instruction, schema, AudioAdapter::Base, &cancel)
            .map_err(|err| {
                if !cancel() {
                    tracing::warn!(%err, "custom audio schema generation failed");
                }
            })
            .ok()?;
        (!cancel()).then_some(content)
    }

    /// On-demand rich audio understanding using `AudioAdapter::Base` (unconstrained by the LoRA classification head).
    pub fn understand_audio_base(
        &self,
        instruction: &str,
        max_tokens: usize,
        interrupted: Cancel<'_>,
    ) -> Option<String> {
        let cancel = || interrupted() || self.stale();
        if cancel() || self.pcm.is_empty() || instruction.trim().is_empty() {
            return None;
        }
        #[cfg(test)]
        if let Some(ref responder) = self.frontend.test_responder {
            let result = responder(instruction);
            return if cancel() {
                None
            } else {
                result.and_then(|s| sanitize_sensor_output(&s))
            };
        }
        let llm = self.frontend.ensure_native_llm(&cancel).ok()?;
        let rows = self.features(&llm, &cancel)?;
        let budget = if max_tokens == 0 {
            wife_infer::RUNAWAY_MAX_TOKENS
        } else {
            max_tokens.min(wife_infer::RUNAWAY_MAX_TOKENS)
        };
        let raw = llm
            .generate_encoded(&rows, instruction, budget, None, AudioAdapter::Base, &cancel)
            .map_err(|err| {
                if !cancel() {
                    tracing::warn!(%err, "E4B Base audio understanding failed");
                }
            })
            .ok()?;
        if cancel() {
            return None;
        }
        sanitize_sensor_output(&raw).filter(|s| !has_char_repeat_loop(s))
    }

    pub(crate) fn system_audio(&self, cancel: Cancel<'_>) -> Option<E4bAudioAnalysis> {
        parse_e4b_content(&self.request(contract().prompts.audio.as_str().into(), audio_schema(), cancel)?)
    }

    pub(crate) fn tone(&self, cancel: Cancel<'_>) -> Option<E4bMicAnalysis> {
        let content = self.request(contract().prompts.mic.as_str().into(), mic_schema(), cancel)?;
        E4bMicAnalysis::from_value(&parse_audio_object(&content, mic_schema())?)
    }

    pub fn analyze_mic(&self) -> Option<E4bMicAnalysis> {
        self.tone(&|| false)
    }

    pub async fn analyze_mic_async(&self) -> Option<E4bMicAnalysis> {
        let capture = self.clone();
        run_job(move |cancel| capture.tone(cancel)).await
    }

    fn event_choice(&self, index: usize, interrupted: Cancel<'_>) -> Option<String> {
        let cancel = || interrupted() || self.stale();
        let mut slot = lock_for_request(self.choices.get(index)?, &cancel)?;
        if cancel() { return None; }
        if let Some(value) = &*slot { return Some(value.clone()); }
        let prompts = &contract().prompts;
        let prompt = [&prompts.mic_event_choice_0, &prompts.mic_event_choice_1][index];
        let reply = self.request(prompt.as_str().into(), mic_event_schema(), &cancel)?;
        parse_audio_object(&reply, mic_event_schema())?;
        if cancel() { return None; }
        *slot = Some(reply.clone());
        Some(reply)
    }

    pub(crate) fn speech(&self, cancel: Cancel<'_>) -> Option<bool> {
        parse_clear_speech_decision(&self.event_choice(0, cancel)?)
    }

    pub fn mic_has_clear_speech_opt(&self, timeout_ms: u64) -> Option<bool> {
        let start = std::time::Instant::now();
        self.speech(&|| start.elapsed() >= std::time::Duration::from_millis(timeout_ms))
    }

    pub fn mic_has_clear_speech(&self) -> bool {
        self.speech(&|| false) == Some(true)
    }

    pub async fn mic_has_clear_speech_opt_async(&self, timeout_ms: u64) -> Option<bool> {
        let capture = self.clone();
        let start = std::time::Instant::now();
        run_job(move |cancel| capture.speech(&|| cancel() || start.elapsed() >= std::time::Duration::from_millis(timeout_ms))).await
    }

    fn query_choice_label(&self, order: usize, cancel: Cancel<'_>) -> &'static str {
        self.event_choice(order, cancel)
            .and_then(|content| parse_choice_label(&content, &contract().mic_event_labels[order])).unwrap_or("")
    }

    pub fn mic_event_kind(&self, hints: &[&str], scope: MicEventScope) -> String {
        self.event(hints, scope, &|| false)
    }

    pub async fn mic_event_kind_async(&self, hints: &[&str], scope: MicEventScope) -> String {
        let capture = self.clone();
        let hints: Vec<_> = hints.iter().map(|s| s.to_string()).collect();
        run_job(move |cancel| {
            let refs: Vec<_> = hints.iter().map(String::as_str).collect();
            Some(capture.event(&refs, scope, cancel))
        }).await.unwrap_or_default()
    }

    fn confirm_candidate(&self, candidate: &str, cancel: Cancel<'_>) -> bool {
        let c = contract();
        let prompt = format!(
            "{}{candidate}{}",
            c.confirm_prompt.prefix, c.confirm_prompt.suffix
        );
        let Some(confirm) = self.request(prompt.into(), mic_present_schema(), cancel) else {
            return false;
        };
        parse_audio_object(&confirm, mic_present_schema())
            .and_then(|v| v.get("present")?.as_bool())
            .unwrap_or(false)
    }

    pub(crate) fn event(&self, hints: &[&str], scope: MicEventScope, cancel: Cancel<'_>) -> String {
        let human = scope.human;
        let ambient = scope.ambient;
        let c = contract();
        // Resolve all hints (from CED-Mini 527-class tagger and SenseVoice) into contract labels.
        let mut resolved_hints: Vec<&'static str> = Vec::new();
        for h in hints {
            let mapped = c
                .sense_events
                .iter()
                .find(|pair| pair[0].eq_ignore_ascii_case(h))
                .map(|pair| pair[1].as_str())
                .or_else(|| normalize_paralinguistic_label(h))
                .or_else(|| {
                    c.mic_ambient_events
                        .iter()
                        .find(|e| e.label == *h || e.id.eq_ignore_ascii_case(h))
                        .map(|e| e.label.as_str())
                });
            if let Some(label) = mapped {
                if !resolved_hints.contains(&label) {
                    resolved_hints.push(label);
                }
            }
        }

        // 1. Direct confirmation for hinted classes outside the coarse 6-way choice set
        //    (Chuckle, LongSigh, Cough, Sneeze, Sob, Sniff, ThroatClear, Yawn, Gasp, Wind, Rain).
        for &hint in &resolved_hints {
            let allow = (human && is_mic_human_event(hint)) || (ambient && is_mic_ambient_event(hint));
            if allow && c.formats.confirm_hints.iter().any(|h| h == hint) {
                if self.confirm_candidate(hint, cancel) {
                    return hint.to_string();
                }
            }
        }

        let primary_hint = resolved_hints.first().copied().unwrap_or("");

        // 2. Dual-order anti-bias probe across the base 6-way event choice set.
        let kind = self.query_choice_label(0, cancel);
        if is_mic_ambient_event(kind) {
            if ambient && (kind == primary_hint || self.query_choice_label(1, cancel) == kind) {
                return kind.to_string();
            }
            return String::new();
        }
        if human
            && is_mic_human_event(kind)
            && (kind == primary_hint || self.query_choice_label(1, cancel) == kind)
        {
            return kind.to_string();
        }

        // 3. Full 17-class LoRA mic_schema fallback when the 6-way coarse choice cannot express
        //    the class (e.g. Chuckle, LongSigh, Cough, Sneeze, Sob, Sniff, ThroatClear, Yawn, Gasp, Wind).
        if (human || ambient) && kind != c.event_labels.speech_choice {
            if let Some(mic) = self.tone(cancel) {
                let candidate = mic.kind.as_str();
                let eligible = (human && is_mic_human_event(candidate))
                    || (ambient && is_mic_ambient_event(candidate));
                if eligible && candidate != kind && self.confirm_candidate(candidate, cancel) {
                    return candidate.to_string();
                }
            }
        }
        String::new()
    }

}

/// Pure-CPU in-process Gemma 4 E4B audio frontend (`NativeCpuAudioLlm`; 0 child procs, 0 HTTP, 0 VRAM).
#[derive(Clone)]
pub struct E4bAudioFrontend {
    manifest_path: Option<PathBuf>,
    threads: usize,
    native_llm: Arc<Mutex<Option<Arc<NativeCpuAudioLlm>>>>,
    warmup: Arc<Mutex<Warmup>>,
    epoch: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    test_responder: Option<Arc<dyn Fn(&str) -> Option<String> + Send + Sync>>,
}

impl E4bAudioFrontend {
    /// Construct an in-process pure-CPU frontend from `models/asr-gemma4-e4b-audio-cpu.managed.json`.
    pub fn from_manifest(manifest_path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let p = manifest_path.as_ref().to_path_buf();
        anyhow::ensure!(p.is_file(), "E4B manifest not found: {}", p.display());
        Ok(Self {
            manifest_path: Some(p),
            threads: threads.max(1),
            native_llm: Arc::new(Mutex::new(None)),
            warmup: Arc::default(),
            epoch: Arc::default(),
            #[cfg(test)]
            test_responder: None,
        })
    }

    /// Inject an already-loaded in-process `NativeCpuAudioLlm` instance (0 ms reuse).
    pub fn from_native_llm(llm: Arc<NativeCpuAudioLlm>) -> Self {
        let threads = llm.worker_count();
        Self {
            manifest_path: None,
            threads,
            native_llm: Arc::new(Mutex::new(Some(llm))),
            warmup: Arc::default(),
            epoch: Arc::default(),
            #[cfg(test)]
            test_responder: None,
        }
    }

    /// Test-only in-memory responder for `AudioInputRuntime` routing/gating tests (zero HTTP, zero sockets).
    #[cfg(test)]
    pub(crate) fn mock_with_responder(
        f: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            manifest_path: None,
            threads: 1,
            native_llm: Arc::new(Mutex::new(None)),
            warmup: Arc::default(),
            epoch: Arc::default(),
            test_responder: Some(Arc::new(f)),
        }
    }

    fn ensure_native_llm(&self, cancel: Cancel<'_>) -> Result<Arc<NativeCpuAudioLlm>> {
        let mut guard = lock_for_request(&self.native_llm, cancel).ok_or_else(|| anyhow::anyhow!("E4B cancelled"))?;
        anyhow::ensure!(!cancel(), "E4B cancelled");
        if let Some(ref llm) = *guard {
            return Ok(Arc::clone(llm));
        }
        let path = self
            .manifest_path
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("E4B in-process manifest not configured"))?;
        let llm = Arc::new(NativeCpuAudioLlm::open_from_manifest(path, self.threads)?);
        *guard = Some(llm.clone());
        Ok(llm)
    }

    pub fn is_local_mic(&self) -> bool {
        self.is_in_process_configured()
    }

    fn is_in_process_configured(&self) -> bool {
        #[cfg(test)]
        if self.test_responder.is_some() {
            return true;
        }
        self.manifest_path.is_some() || self.native_llm.lock().is_some()
    }

    pub fn is_managed(&self) -> bool {
        self.is_in_process_configured()
    }

    fn capture(&self, pcm: Vec<f32>) -> E4bMicCapture {
        E4bMicCapture {
            frontend: self.clone(),
            pcm: pcm.into(),
            encoded: Arc::new(Mutex::new(None)),
            choices: Default::default(),
            cancelled: Arc::new(AtomicBool::new(false)),
            epoch: self.epoch.load(Ordering::Acquire),
        }
    }

    /// One capture per utterance. Match the host's PCM16 WAV round trip,
    /// including asymmetric scaling and midpoint rounding.
    pub fn capture_pcm(&self, pcm_16k: &[f32]) -> E4bMicCapture {
        self.capture(pcm_16k.iter().map(|&sample| {
            let sample = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            sample as f32 / 32768.0
        }).collect())
    }

    fn capture_wav(&self, wav: &[u8]) -> Option<E4bMicCapture> {
        Some(self.capture(decode_wav_pcm16_to_f32(wav)?))
    }

    pub async fn analyze_pcm_async(&self, pcm_16k: &[f32]) -> Option<E4bAudioAnalysis> {
        let capture = self.capture_pcm(pcm_16k);
        run_job(move |cancel| capture.system_audio(cancel)).await
    }

    pub fn analyze_pcm(&self, pcm_16k: &[f32]) -> Option<E4bAudioAnalysis> {
        self.capture_pcm(pcm_16k).system_audio(&|| false)
    }

    /// On-demand rich audio understanding via `AudioAdapter::Base` (free-form question/gist over PCM).
    pub fn understand_audio_pcm_base(
        &self,
        pcm_16k: &[f32],
        instruction: &str,
        max_tokens: usize,
    ) -> Option<String> {
        self.capture_pcm(pcm_16k)
            .understand_audio_base(instruction, max_tokens, &|| false)
    }

    pub async fn understand_audio_pcm_base_async(
        &self,
        pcm_16k: &[f32],
        instruction: String,
        max_tokens: usize,
    ) -> Option<String> {
        let capture = self.capture_pcm(pcm_16k);
        run_job(move |cancel| capture.understand_audio_base(&instruction, max_tokens, cancel)).await
    }

    pub async fn analyze_wav_async(&self, wav: &[u8]) -> Option<E4bAudioAnalysis> {
        let capture = self.capture_wav(wav)?;
        run_job(move |cancel| capture.system_audio(cancel)).await
    }

    pub fn analyze_wav(&self, wav: &[u8]) -> Option<E4bAudioAnalysis> {
        self.capture_wav(wav)?.system_audio(&|| false)
    }

    pub async fn analyze_mic_wav_async(&self, wav: &[u8]) -> Option<E4bMicAnalysis> {
        self.capture_wav(wav)?.analyze_mic_async().await
    }

    pub fn analyze_mic_wav(&self, wav: &[u8]) -> Option<E4bMicAnalysis> {
        self.capture_wav(wav)?.analyze_mic()
    }

    pub async fn mic_event_kind_async(&self, wav: &[u8], hints: &[&str], scope: MicEventScope) -> String {
        let Some(capture) = self.capture_wav(wav) else { return String::new(); };
        capture.mic_event_kind_async(hints, scope).await
    }

    pub fn mic_event_kind(&self, wav: &[u8], hints: &[&str], scope: MicEventScope) -> String {
        self.capture_wav(wav).map(|capture| capture.mic_event_kind(hints, scope)).unwrap_or_default()
    }

    pub fn mic_has_clear_speech_opt(&self, wav: &[u8], timeout_ms: u64) -> Option<bool> {
        self.capture_wav(wav)?.mic_has_clear_speech_opt(timeout_ms)
    }

    pub async fn mic_has_clear_speech_async(&self, wav: &[u8]) -> bool {
        let Some(capture) = self.capture_wav(wav) else { return false; };
        run_job(move |cancel| capture.speech(cancel)).await == Some(true)
    }

    pub fn mic_has_clear_speech(&self, wav: &[u8]) -> bool {
        self.capture_wav(wav).is_some_and(|capture| capture.mic_has_clear_speech())
    }

    fn summary(&self, prompt: &str, epoch: usize, interrupted: Cancel<'_>) -> Option<String> {
        let cancel = || interrupted() || self.epoch.load(Ordering::Acquire) != epoch;
        if cancel() { return None; }
        #[cfg(test)]
        if let Some(ref responder) = self.test_responder {
            return parse_computer_voice_summary(&responder(prompt)?);
        }
        let llm = self.ensure_native_llm(&cancel).ok()?;
        let content = llm.generate_gemma_json(&[], prompt, &computer_voice_summary_schema().to_json(), AudioAdapter::Base, &cancel)
            .map_err(|err| { if !cancel() { tracing::warn!(%err, "summary schema generation failed"); } }).ok()?;
        if cancel() { return None; }
        parse_computer_voice_summary(&content)
    }

    pub async fn summarize_computer_voice_async(&self, raw: &str) -> Option<String> {
        if raw.trim().is_empty() { return None; }
        let epoch = self.epoch.load(Ordering::Acquire);
        let prompt = build_computer_voice_summary_prompt(raw);
        let frontend = self.clone();
        run_job(move |cancel| frontend.summary(&prompt, epoch, cancel)).await
    }

    pub fn summarize_computer_voice(&self, raw: &str) -> Option<String> {
        if raw.trim().is_empty() { return None; }
        let epoch = self.epoch.load(Ordering::Acquire);
        self.summary(&build_computer_voice_summary_prompt(raw), epoch, &|| false)
    }

    pub fn warmup_async(&self) {
        let Some(path) = self.manifest_path.clone() else { return; };
        let mut job = self.warmup.lock();
        if job.0.as_ref().is_some_and(|worker| !worker.is_finished()) { return; }
        if let Some(worker) = job.0.take() { let _ = worker.join(); }
        if self.native_llm.try_lock().is_none_or(|slot| slot.is_some()) { return; }
        let slot = self.native_llm.clone();
        let threads = self.threads;
        let owner = self.epoch.clone();
        let epoch = owner.load(Ordering::Acquire);
        job.0 = std::thread::Builder::new().name("e4b-warmup".into()).spawn(move || {
            let interrupted = || owner.load(Ordering::Acquire) != epoch;
            let model = {
                let mut guard = slot.lock();
                if guard.is_none() && !interrupted() {
                    *guard = NativeCpuAudioLlm::open_from_manifest(path, threads).ok().map(Arc::new);
                }
                guard.clone()
            };
            if let Some(model) = model {
                // Publish the model before preparing the most frequent static
                // instruction. Text and unrelated tasks may use it immediately.
                if let Err(err) = model.prepare_audio_instruction(&contract().prompts.mic, &interrupted) {
                    if !interrupted() { tracing::warn!(%err, "audio instruction setup failed"); }
                }
            }
        }).ok();
    }

    pub fn stop(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        let mut warmup = self.warmup.lock();
        if let Some(worker) = warmup.0.take() { let _ = worker.join(); }
        *self.native_llm.lock() = None;
    }
}

impl AudioUnderstander for E4bAudioFrontend {
    fn understand_audio_pcm16k(&self, samples: &[f32], prompt: &str) -> Result<String> {
        let cap = self.capture_pcm(samples);
        cap.request(std::borrow::Cow::Owned(prompt.to_string()), audio_schema(), &|| false)
            .ok_or_else(|| anyhow::anyhow!("E4B audio understanding unavailable or returned empty"))
    }

    fn understand_audio_pcm16k_with_schema(
        &self,
        samples: &[f32],
        prompt: &str,
        schema: serde_json::Value,
    ) -> Result<String> {
        let cap = self.capture_pcm(samples);
        cap.request_custom_schema(prompt, &schema, &|| false)
            .ok_or_else(|| {
                anyhow::anyhow!("E4B custom-schema audio understanding unavailable or returned empty")
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fx(key: &str) -> &'static str {
        static DATA: std::sync::OnceLock<std::collections::HashMap<String, String>> =
            std::sync::OnceLock::new();
        DATA.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/e4b_audio_cjk.json"))
                .expect("valid e4b_audio_cjk.json")
        })
        .get(key)
        .map(String::as_str)
        .unwrap_or_else(|| panic!("missing fixture key: {key}"))
    }

    fn test_encode_wav_pcm16_mono(samples: &[i16], sample_rate: u32) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    #[test]
    fn capture_rounding_ownership_and_summary_suffix() {
        let frontend = E4bAudioFrontend::mock_with_responder(|_| Some(r#"{"code":"E"}"#.into()));
        let pcm = [-2.0, -1.0, -0.5, -0.5 / 32767.0, 0.0, 0.5 / 32767.0, 0.5, 1.0, 2.0];
        let wav = test_encode_wav_pcm16_mono(
            &[-32767, -32767, -16384, -1, 0, 1, 16384, 32767, 32767], 16000);
        let a = frontend.capture_pcm(&pcm);
        let b = frontend.capture_pcm(&pcm);
        assert_eq!(a.pcm, frontend.capture_wav(&wav).unwrap().pcm);
        assert!(Arc::ptr_eq(&a.encoded, &a.clone().encoded));
        assert!(!Arc::ptr_eq(&a.encoded, &b.encoded));
        assert_eq!(a.mic_has_clear_speech_opt(0), None);
        a.clone().cancel();
        assert_eq!(a.mic_has_clear_speech_opt(650), None);
        assert_eq!(b.mic_has_clear_speech_opt(650), Some(true));
        frontend.stop();
        assert_eq!(b.mic_has_clear_speech_opt(650), None);
        let body = "1 ".repeat(1024) + "2";
        assert!(build_computer_voice_summary_prompt(&body)
            .ends_with(&format!("{body}\n</audio_transcript_data>")));
    }

    #[tokio::test]
    async fn dropped_job_joins_its_cancelled_worker() {
        let (started, ready) = tokio::sync::oneshot::channel();
        let exited = Arc::new(AtomicBool::new(false));
        let done = exited.clone();
        let mut job = Box::pin(run_job(move |cancel| {
            let _ = started.send(());
            while !cancel() { std::thread::yield_now(); }
            done.store(true, Ordering::Release);
            Some(())
        }));
        tokio::select! {
            _ = ready => {}
            _ = &mut job => panic!("request returned without cancellation"),
        }
        drop(job);
        assert!(exited.load(Ordering::Acquire));
    }

    #[test]
    fn tone_overlap_has_single_delivery_and_withdrawal() {
        use std::time::Duration;
        let (tx, rx) = std::sync::mpsc::channel();
        let responder = E4bAudioFrontend::mock_with_responder(move |_| {
            tx.send(()).unwrap();
            let c = contract();
            Some(json!({
                (c.schema_keys.mic.kind.as_str()): c.mic_types[0],
                (c.schema_keys.mic.mood.as_str()): c.mic_moods[0],
            }).to_string())
        });
        let sample = responder.capture_pcm(&[0.1; 1600]);
        with_mic_tone(Some(&sample), true, Duration::ZERO, &|| false, |mut probe| {
            rx.recv().unwrap();
            assert!(probe.finish().is_some());
            assert!(probe.finish().is_none());
        });
        with_mic_tone(Some(&sample), true, Duration::ZERO, &|| false, |mut probe| {
            rx.recv().unwrap();
            probe.withdraw();
            assert!(probe.finish().is_none());
        });
        // A gated speaker must not start speculative classification or block sequentially when wait == 0.
        with_mic_tone(Some(&sample), false, Duration::ZERO, &|| false, |mut probe| {
            assert!(probe.worker.is_none());
            assert!(probe.finish().is_none());
        });
        assert!(rx.try_recv().is_err());
        // With positive wait budget, sequential tone executes within budget.
        with_mic_tone(Some(&sample), false, Duration::from_millis(200), &|| false, |mut probe| {
            assert!(probe.worker.is_none());
            assert!(probe.finish().is_some());
        });
        assert!(rx.try_recv().is_ok());
    }

    #[test]
    fn all_eleven_vocal_events_and_ambient_wind_are_reachable_and_base_helper_works() {
        let c = contract();
        // 1. All 9 non-base classes + wind/rain reachable via hints + confirmation.
        for (hint, expected_label) in [
            ("chuckle", VocalEventKind::Chuckle.as_str()),
            ("deep_sigh", VocalEventKind::LongSigh.as_str()),
            ("cough", VocalEventKind::Cough.as_str()),
            ("sneeze", VocalEventKind::Sneeze.as_str()),
            ("sob", VocalEventKind::Sob.as_str()),
            ("sniff", VocalEventKind::Sniff.as_str()),
            ("throat_clearing", VocalEventKind::ThroatClear.as_str()),
            ("yawn", VocalEventKind::Yawn.as_str()),
            ("gasp", VocalEventKind::Gasp.as_str()),
            ("wind", c.mic_ambient_events.iter().find(|e| e.id == "ambient_wind").unwrap().label.as_str()),
            ("rain", c.mic_ambient_events.iter().find(|e| e.id == "ambient_rain").unwrap().label.as_str()),
        ] {
            let frontend = E4bAudioFrontend::mock_with_responder(|_| Some(r#"{"present":true}"#.into()));
            let cap = frontend.capture_pcm(&[0.1; 1600]);
            let got = cap.mic_event_kind(&[hint], MicEventScope::BOTH);
            assert_eq!(got, expected_label, "hint {hint} must reach {expected_label}");
        }

        // 2. Even without hints, `mic_schema` fallback reaches `ambient_wind` & `Yawn` when coarse choice is uncertain.
        let wind_label = c.mic_ambient_events.iter().find(|e| e.id == "ambient_wind").unwrap().label.clone();
        let wind_copy = wind_label.clone();
        let fe_wind = E4bAudioFrontend::mock_with_responder(move |prompt| {
            let c = contract();
            if prompt == c.prompts.mic_event_choice_0 {
                Some(r#"{"code":"F"}"#.into())
            } else if prompt == c.prompts.mic {
                Some(json!({
                    (c.schema_keys.mic.kind.as_str()): wind_copy,
                    (c.schema_keys.mic.mood.as_str()): c.mic_moods[0],
                }).to_string())
            } else {
                Some(r#"{"present":true}"#.into())
            }
        });
        assert_eq!(fe_wind.capture_pcm(&[0.1; 1600]).mic_event_kind(&[], MicEventScope::BOTH), wind_label);

        // 3. SenseVoice emotion fallback maps all 6 non-neutral emotions cleanly.
        for emo in ["happy", "sad", "angry", "fearful", "disgusted", "surprised"] {
            assert!(sensevoice_emotion_to_mood(emo).is_some(), "missing mood mapping for {emo}");
        }
        assert!(sensevoice_emotion_to_mood("neutral").is_none());

        // 4. On-demand AudioAdapter::Base helper returns sanitized text.
        let fe_base = E4bAudioFrontend::mock_with_responder(|_| Some("  gentle rain on window  ".into()));
        assert_eq!(
            fe_base.understand_audio_pcm_base(&[0.1; 1600], "describe sound", 64).as_deref(),
            Some("gentle rain on window")
        );
    }

    #[test]
    fn two_probes_use_distinct_orders_on_one_capture() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        let frontend = E4bAudioFrontend::mock_with_responder(move |prompt| {
            let c = contract();
            let i = seen.fetch_add(1, Ordering::SeqCst);
            assert_eq!(prompt, if i == 0 { &c.prompts.mic_event_choice_0 } else { &c.prompts.mic_event_choice_1 });
            let kind = c.mic_event_labels[0].iter().find(|s| is_mic_human_event(s)).unwrap();
            let index = c.mic_event_labels[i].iter().position(|s| s == kind).unwrap();
            Some(json!({"code": EVENT_CODES[index]}).to_string())
        });
        let capture = frontend.capture_pcm(&[0.0; 1600]);
        assert_eq!(capture.speech(&|| false), Some(false));
        assert!(!capture.mic_event_kind(&[], MicEventScope::BOTH).is_empty());
        assert!(!capture.clone().mic_event_kind(&[], MicEventScope::BOTH).is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        capture.cancel();
        assert!(capture.speech(&|| false).is_none());
        assert!(!capture.mic_has_clear_speech());
        assert!(!frontend.mic_has_clear_speech(&[]));
    }

    #[test]
    #[ignore = "local CPU audio model, zero samples only"]
    fn in_memory_sensor_contract() -> Result<()> {
        let manifest = std::env::var_os("WIFE_TEST_MODEL_ROOT")
            .map(|root| PathBuf::from(root).join("asr-gemma4-e4b-audio-cpu.managed.json"))
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(DEFAULT_E4B_MANIFEST_REL));
        let model = E4bAudioFrontend::from_manifest(manifest, 6)?;
        let wav = test_encode_wav_pcm16_mono(&vec![0i16; 32000], 16000);
        let sound = model.analyze_wav(&wav);
        model.stop();
        anyhow::ensure!(sound.is_some(), "no valid audio frame returned");
        Ok(())
    }

    #[test]
    fn test_e4b_schemas_compile_to_native_fsm() {
        for schema in [
            mic_schema().to_json(),
            mic_event_schema().to_json(),
            audio_schema().to_json(),
            mic_present_schema().to_json(),
            computer_voice_summary_schema().to_json(),
        ] {
            wife_infer::grammar::JsonSchemaFsm::try_compile(&schema)
                .expect("E4B JSON schema must compile cleanly into native JsonSchemaFsm");
        }
        let mut ev_fsm = wife_infer::grammar::JsonSchemaFsm::compile(&mic_event_schema().to_json());
        assert!(ev_fsm.advance_bytes(br#"{"code":"A"}"#) && ev_fsm.is_complete());
        let mut pres_fsm = wife_infer::grammar::JsonSchemaFsm::compile(&mic_present_schema().to_json());
        assert!(pres_fsm.advance_bytes(br#"{"present":true}"#) && pres_fsm.is_complete());
    }

    #[test]
    fn mic_decisions_reject_ambiguous_objects_and_use_each_rounds_order() {
        for raw in [r#"{"code":"E","code":"C"}"#, r#"{"code":"C","present":true}"#] {
            assert_eq!(parse_clear_speech_decision(raw), None);
            assert_eq!(parse_choice_label(raw, &contract().mic_event_labels[1]), None);
        }
        assert_eq!(parse_clear_speech_decision(r#"{"code":"E"}"#), Some(true));
        assert_eq!(parse_choice_label(r#"{"code":"B"}"#, &contract().mic_event_labels[1]), Some(contract().event_labels.speech_choice.as_str()));
        assert!(parse_audio_object(r#"{"present":false,"present":true}"#, mic_present_schema()).is_none());
    }

    #[test]
    fn test_parse_e4b_content_and_eight_char_repeat_filter() {
        let ok = parse_e4b_content(
            fx("parse_ok_md"),
        )
        .unwrap();
        assert_eq!(ok.kind, fx("kind_music"));
        assert_eq!(ok.mood, fx("mood_calm"));
        assert_eq!(ok.summary, fx("summary_piano"));

        // 7 identical chars allowed, >=8 rejected as repetition loop
        assert!(parse_e4b_content(
            fx("parse_7_ok")
        )
        .is_some());
        assert!(parse_e4b_content(
            fx("parse_8_bad")
        )
        .is_none());
        assert!(parse_e4b_content("not json").is_none());
    }

    #[test]
    fn test_formatters_and_loopback_guard() {
        assert_eq!(
            format_non_speech_event(fx("kind_music"), fx("summary_piano_period"), fx("mood_calm")),
            fx("fmt_music_out")
        );
        assert_eq!(
            format_non_speech_event(fx("kind_ambient"), fx("summary_rain"), fx("mood_serene")),
            fx("fmt_ambient_out")
        );
        assert_eq!(
            format_non_speech_event(fx("kind_sfx"), fx("summary_metal"), fx("mood_tense")),
            fx("fmt_sfx_out")
        );
        assert_eq!(
            format_user_tone_prefix(fx("tone_tired")),
            fx("fmt_tone_tired")
        );
        assert_eq!(format_user_tone_prefix(fx("mood_calm")), "");
        assert_eq!(
            format_mic_non_speech_event(fx("label_sigh")),
            VocalEventKind::Sigh.description()
        );
        assert_eq!(format_mic_non_speech_event(fx("label_noise")), "");
        let event = E4bAudioAnalysis {
            kind: fx("kind_ambient").into(),
            detail: fx("detail_rain").into(),
            mood: fx("mood_calm").into(),
            summary: fx("summary_outside").into(),
        };
        assert_eq!(event.ambient_kind(), fx("detail_rain"));
        let unrelated = E4bAudioAnalysis {
            kind: fx("kind_voice").into(),
            detail: fx("detail_zh").into(),
            summary: fx("summary_game_rain").into(),
            ..event
        };
        assert_eq!(unrelated.ambient_kind(), fx("kind_voice"));
    }

    #[test]
    fn test_detect_foreign_system_speech_and_format_with_zh_gist() {
        let ja = E4bAudioAnalysis {
            detail: fx("detail_ja").into(),
            kind: fx("kind_voice").into(),
            mood: fx("mood_light").into(),
            summary: fx("ja_greeting").into(),
        };
        assert_eq!(ja.speech_language(), Some(fx("detail_ja")));
        let line = format_non_speech_event_with_zh_gist(
            &ja.kind,
            &ja.summary,
            &ja.mood,
            Some(fx("detail_ja")),
            Some(fx("ja_gist")),
        );
        assert!(line.contains(fx("ja_line_has_voice")));
        assert!(line.contains(fx("ja_line_has_gist")));

        let en = E4bAudioAnalysis {
            detail: fx("detail_en").into(),
            kind: fx("kind_voice").into(),
            mood: fx("mood_nervous").into(),
            summary: "Watch out, the boss phase is starting!".into(),
        };
        assert_eq!(en.speech_language(), Some(fx("detail_en")));

        let ko = E4bAudioAnalysis {
            detail: fx("detail_ko").into(),
            kind: fx("kind_voice").into(),
            mood: fx("mood_gentle").into(),
            summary: fx("ko_thanks").into(),
        };
        assert_eq!(ko.speech_language(), Some(fx("detail_ko")));

        // Pure Chinese or common BGM tags must not be misclassified as foreign dialogue.
        let zh = E4bAudioAnalysis {
            detail: fx("detail_zh").into(),
            kind: fx("kind_voice").into(),
            mood: fx("mood_calm").into(),
            summary: fx("summary_bgm_zh").into(),
        };
        assert_eq!(zh.speech_language(), None);
    }

    #[test]
    fn test_eleven_paralinguistic_classes_normalization_and_backward_compat() {
        assert_eq!(contract().mic_events.len(), 11);
        assert_eq!(VocalEventKind::ALL.len(), 11);
        for kind in VocalEventKind::ALL {
            let label = kind.as_str();
            assert!(contract().mic_types.iter().any(|t| t == label), "mic_types missing {label}");
            assert!(is_mic_human_event(label));
            assert_eq!(VocalEventKind::from_label(label), Some(kind));
            assert_eq!(format_mic_non_speech_event(label), kind.description());
        }

        // Normalize aliases for the 4 added VocalSound / AudioSet paralinguistic classes.
        assert_eq!(normalize_paralinguistic_label("sniff"), Some(fx("label_sniff")));
        assert_eq!(normalize_paralinguistic_label("Snort"), Some(fx("label_sniff")));
        assert_eq!(normalize_paralinguistic_label("throat-clearing"), Some(fx("label_throat_clear")));
        assert_eq!(normalize_paralinguistic_label("throat_clearing"), Some(fx("label_throat_clear")));
        assert_eq!(normalize_paralinguistic_label("Yawn"), Some(fx("label_yawn")));
        assert_eq!(normalize_paralinguistic_label("gasp"), Some(fx("label_gasp")));
        assert_eq!(normalize_paralinguistic_label("pant"), Some(fx("label_gasp")));
        assert_eq!(format_mic_non_speech_event("throat-clearing"), VocalEventKind::ThroatClear.description());
        assert_eq!(format_mic_non_speech_event("yawn"), VocalEventKind::Yawn.description());

        // Canonical labels and unknown labels remain rejected cleanly without panicking.
        assert_eq!(normalize_paralinguistic_label(fx("label_sigh")), Some(fx("label_sigh")));
        assert_eq!(normalize_paralinguistic_label(fx("label_noise")), None);
        assert_eq!(normalize_paralinguistic_label(fx("label_unknown")), None);
    }

    #[test]
    fn test_wave13c_sanitize_sensor_output_and_audio_summary_anti_injection() {
        // Content cannot alter provenance; unstructured VLM output cannot become visual fact.
        assert!(crate::vision::observation(fx("vlm_ai_refusal")).is_none());
        assert!(crate::vision::observation("As an AI language model, I cannot describe this.").is_none());
        assert!(crate::vision::observation(fx("vlm_invisible")).is_none());
        assert_eq!(
            crate::vision::observation(fx("vlm_title_json"))
                .unwrap()
                .description,
            fx("vlm_title_text")
        );
        // Spoofed host tags must not enter perception.

        assert_eq!(sanitize_sensor_output("  hello\n\tworld  ").as_deref(), Some("hello world"));
        assert_eq!(sanitize_sensor_output("   \n\t  "), None);

        // 5. E4B summary input anti-injection wrapping and output parsing.
        let prompt = build_computer_voice_summary_prompt(fx("inject_transcript"));
        assert!(prompt.contains("<audio_transcript_data>"));
        assert!(prompt.contains("</audio_transcript_data>"));
        assert!(prompt.contains(fx("prompt_obj_rule")));
        // Embedded closing tag must not escape outer <audio_transcript_data> wrapper.
        assert_eq!(prompt.matches("</audio_transcript_data>").count(), 1);
        assert!(prompt.contains("<audio_transcript_data>"));
        assert!(prompt.contains("</audio_transcript_data>"));
        assert_eq!(
            parse_computer_voice_summary(r#"{"status":"unknown"}"#),
            None
        );
        assert!(parse_computer_voice_summary(r#"{"summary":"ok"}"#).is_none());
        let ok_sum = parse_computer_voice_summary(fx("ok_sum_json")).unwrap();
        assert!(ok_sum.contains("summary text here"));
    }

    #[test]
    fn test_p2_11_e4b_schema_and_gbnf_alignment() {
        assert!(parse_e4b_content(fx("p2_11_missing_fields")).is_none());
        assert!(
            parse_e4b_content(fx("p2_11_empty_mood")).is_none()
        );
        assert!(parse_e4b_content(fx("p2_11_extra_field"))
        .is_none());
        let long_sum = fx("p2_11_char").repeat(82);
        let long_json = fx("p2_11_long_json_tpl").replace("{long_sum}", &long_sum);
        assert!(parse_e4b_content(&long_json).is_none());
        assert!(parse_e4b_content(fx("p2_11_ok"))
        .is_some());

        // Localized mic event description renders cleanly in Japanese (her_lang=ja ONLY).
        let ja_ctx = wife_i18n::LocaleContext::new(wife_i18n::Lang::Ja, wife_i18n::Lang::Zh);
        let ja_sigh = format_mic_non_speech_event_for(&ja_ctx.her(), fx("label_sigh"));
        assert!(!ja_sigh.is_empty());
        assert_eq!(ja_sigh, VocalEventKind::Sigh.description_for(&ja_ctx.her()));
    }
}
