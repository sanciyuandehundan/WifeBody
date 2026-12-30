//! Character directory management, `character_profile.json` CRUD, switching, avatar resolution,
//! voice sample scanning, add-on `VoiceBank`, and local-only backup/migration packaging.

use anyhow::{bail, Context, Result};
use chrono::Local;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;
use wife_core::character::{avatar_picture, default_address, load_character, Character, CHARACTER_SCHEMA_VERSION};
use wife_core::config::{portable_project_path, write_text_atomic, WifeConfig};
use wife_mind::brain::{production_max_tokens, BrainClient, SamplingParams, TurnRequest};
use wife_mind::emotions::FeelingId;

pub const REFERENCE_MIN_SECONDS: f64 = 3.0;
pub const REFERENCE_MAX_SECONDS: f64 = 20.0;
pub const MOVE_MANIFEST_NAME: &str = "migration_manifest.json";

const BACKUP_SKIP_DIRS: &[&str] = &[
    "tts_output",
    "weights",
    "training_checkpoints",
    "candidates",
];

fn is_unsafe_filename_char(c: char) -> bool {
    matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control()
}

pub fn safe_name(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|c| if is_unsafe_filename_char(c) { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "character".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn language_code(_profile: &Value) -> &'static str {
    "ja"
}

pub fn default_backchannels(_primary_language: &str) -> Vec<String> {
    static TABLE: std::sync::OnceLock<BTreeMap<String, Vec<String>>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        serde_json::from_str(wife_core::embedded_assets::BACKCHANNELS_JSON)
            .expect("embedded backchannels.json must be valid JSON")
    });
    table.get("ja").cloned().unwrap_or_default()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceEmotionAsset {
    pub emotion: String,
    pub has_prefix: bool,
    pub has_reference: bool,
    pub reference_wav: Option<PathBuf>,
    #[serde(default)]
    pub preview_synth_wav: Option<PathBuf>,
    pub ref_text: String,
    pub prefix_source: String,
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterSummary {
    pub id: String,
    pub name: String,
    pub address: String,
    pub primary_language: String,
    pub dir: PathBuf,
    pub profile_path: PathBuf,
    pub avatar_path: Option<PathBuf>,
    pub has_zonos3_voice: bool,
    pub ready_emotions: Vec<String>,
}

pub fn load_profile(char_dir: &Path) -> Result<Value> {
    let path = char_dir.join("character_profile.json");
    if !path.is_file() {
        return Ok(json!({}));
    }
    let raw = std::fs::read_to_string(&path)
        .with_context(|| wife_i18n::his().fmt_error_svc_char_read_failed(&path.display().to_string()).into_string())?;
    let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
    Ok(serde_json::from_str(clean)?)
}

pub fn save_profile(char_dir: &Path, profile: &Value) -> Result<PathBuf> {
    std::fs::create_dir_all(char_dir)?;
    let path = char_dir.join("character_profile.json");
    let text = serde_json::to_string_pretty(profile)?;
    write_text_atomic(&path, &text)?;
    Ok(path)
}

pub fn resolve_avatar(char_dir: &Path, project_root: &Path) -> Option<PathBuf> {
    let profile_path = char_dir.join("character_profile.json");
    if let Some(found) = avatar_picture(&profile_path, project_root) {
        return Some(found);
    }
    for rel in ["state/avatar.png", "avatar.png", "state/avatar.jpg", "avatar.jpg"] {
        let cand = char_dir.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

pub fn has_prefix(emotion_dir: &Path) -> bool {
    emotion_dir.join("zonos_prefix.npy").is_file()
}

pub fn is_zonos3_voice(voice_dir: &Path) -> bool {
    let path = voice_dir.join("general").join("model.json");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    val.get("version")
        .and_then(|v| v.as_str())
        .map(|s| s.starts_with("zonos3"))
        .unwrap_or(false)
}

pub fn prefix_sources(emotion_dir: &Path) -> String {
    let path = emotion_dir.join("zonos_profile.json");
    let profile: Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    let mut names = HashSet::new();
    for key in ["prefixes", "asmr_prefixes"] {
        if let Some(arr) = profile.get(key).and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    names.insert(s.to_string());
                }
            }
        }
    }
    let count = names.len().max(1);
    let clip = profile
        .get("source_clip")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("zonos_prefix.npy");
    if count == 1 {
        clip.to_string()
    } else {
        wife_i18n::global().for_lang(wife_i18n::his().lang()).fmt_chars_lbl_clip_more(&clip, count as u32).into_string()
    }
}

fn character_root(dir:&Path)->Option<&Path>{
    dir.ancestors().find(|p|p.file_name().is_some_and(|s|s=="voice")).unwrap_or(dir).parent()
}

fn reference_wav(dir:&Path,emotion:&str,profile:&Value)->Option<PathBuf>{
    let char_dir=character_root(dir)?;
    let folder=dir.join(emotion);
    let valid=|p:&Path|p.is_file() && p.extension().is_some_and(|s|s.eq_ignore_ascii_case("wav"));
    for path in [folder.join("reference.wav"),char_dir.join("dataset/character_generation").join(emotion).join("reference.wav")]{
        if valid(&path){return Some(path);}
    }
    if let Some(rel)=profile["bucket_stats"][emotion]["reference_audio"].as_str(){
        for path in [char_dir.join(rel),dir.join(rel),char_dir.join("dataset").join(rel)]{
            if valid(&path){return Some(path);}
        }
    }
    std::fs::read_dir(folder)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            valid(p)
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("preview_synth.wav"))
        })
}

pub fn scan_voice_samples(voice_dir: &Path) -> Vec<VoiceEmotionAsset> {
    let mut out = Vec::new();
    let Some(root)=character_root(voice_dir) else{return out;};
    let profile=load_profile(root).unwrap_or_default();
    let mut names=std::collections::BTreeSet::new();
    for folder in [voice_dir.to_owned(),root.join("dataset/character_generation")]{
        if let Ok(entries)=std::fs::read_dir(folder){
            names.extend(entries.flatten().filter(|e|e.path().is_dir()).map(|e|e.file_name().to_string_lossy().into_owned()));
        }
    }
    if let Some(stats)=profile["bucket_stats"].as_object(){names.extend(stats.keys().cloned());}
    for emotion in names {
        if emotion=="foley" || !emotion.chars().all(|c|c.is_alphanumeric()||matches!(c,'_'|'-')){continue;}
        let dir=voice_dir.join(&emotion);
        let ref_wav = reference_wav(voice_dir, &emotion, &profile);
        let has_ref = ref_wav.is_some();
        let preview_synth_wav = {
            let p = dir.join("preview_synth.wav");
            p.is_file().then_some(p)
        };
        let has_pre = has_prefix(&dir);
        let ref_text = std::fs::read_to_string(dir.join("ref_text.txt"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let version = std::fs::read_to_string(dir.join("model.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.get("version").and_then(|x| x.as_str()).map(str::to_string))
            .unwrap_or_default();
        let src = if has_pre {
            prefix_sources(&dir)
        } else {
            String::new()
        };
        if has_pre
            || has_ref
            || preview_synth_wav.is_some()
            || !version.is_empty()
            || dir.join("speaker_emb.pt").is_file()
            || dir.join("zonos_speaker.npy").is_file()
            || !profile["bucket_stats"][&emotion].is_null()
        {
            out.push(VoiceEmotionAsset {
                emotion,
                has_prefix: has_pre,
                has_reference: has_ref,
                reference_wav: ref_wav,
                preview_synth_wav,
                ref_text,
                prefix_source: src,
                version,
            });
        }
    }

    out
}

pub fn summarize_character(char_dir: &Path, project_root: &Path) -> Result<CharacterSummary> {
    let profile_path = char_dir.join("character_profile.json");
    let profile = load_profile(char_dir)?;
    let id = char_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Wife".to_string());
    let runtime = profile.get("runtime_persona");
    let lang_code = language_code(&profile);
    if !lang_code.trim().eq_ignore_ascii_case("ja") {
        anyhow::bail!(
            "character '{}' has unsupported her_lang '{}' (only 'ja' is supported)",
            id,
            lang_code
        );
    }
    let lang = wife_i18n::Lang::Ja;
    let name = profile["ui_display"][wife_i18n::his().lang().code()]["name"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| runtime?.get("character_name")?.as_str().filter(|s| !s.trim().is_empty()))
        .unwrap_or(&id)
        .to_string();
    let address = runtime
        .and_then(|r| r.get("husband_address"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| default_address(lang));
    let primary_language = lang.code().to_string();

    let voice_dir = char_dir.join("voice");
    let samples = scan_voice_samples(&voice_dir);
    let ready_emotions = samples
        .into_iter()
        .filter(|s| s.has_prefix || s.has_reference)
        .map(|s| s.emotion)
        .collect();

    Ok(CharacterSummary {
        id,
        name,
        address,
        primary_language,
        dir: char_dir.to_path_buf(),
        profile_path,
        avatar_path: resolve_avatar(char_dir, project_root),
        has_zonos3_voice: is_zonos3_voice(&voice_dir),
        ready_emotions,
    })
}

pub fn scan_characters(characters_dir: &Path, project_root: &Path) -> Result<Vec<CharacterSummary>> {
    if !characters_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(characters_dir)? {
        let entry = entry?;
        let dir = entry.path();
        if !dir.is_dir() || !dir.join("character_profile.json").is_file() {
            continue;
        }
        if let Ok(summary) = summarize_character(&dir, project_root) {
            out.push(summary);
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

/// Typed request for `create_character` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct CreateCharacterRequest<'a> {
    pub characters_dir: &'a Path,
    pub project_root: &'a Path,
    pub name: &'a str,
    pub husband_address: &'a str,
    pub primary_language: &'a str,
    pub character_profile: &'a str,
    pub scenario: &'a str,
}

pub fn create_character(req: CreateCharacterRequest<'_>) -> Result<CharacterSummary> {
    let CreateCharacterRequest {
        characters_dir,
        project_root,
        name,
        husband_address,
        primary_language,
        character_profile,
        scenario,
    } = req;
    if !primary_language.trim().eq_ignore_ascii_case("ja") {
        anyhow::bail!(
            "unsupported companion primary_language '{}' (only 'ja' is supported)",
            primary_language
        );
    }
    let folder_name = safe_name(name);
    let dir = characters_dir.join(&folder_name);
    std::fs::create_dir_all(characters_dir)?;
    std::fs::create_dir(&dir)?;
    std::fs::create_dir(dir.join("state"))?;
    std::fs::create_dir(dir.join("voice"))?;
    let lang = wife_i18n::Lang::Ja;
    let addr = if husband_address.trim().is_empty() {
        default_address(lang)
    } else {
        husband_address.trim().to_string()
    };
    let notes_personality = character_profile.trim();
    let notes_scenario = scenario.trim();
    let display_entry = json!({"name": name.trim(), "summary": notes_personality});
    // Store raw user notes in user_notes and mark needs_card_compile so the LLM card compiler
    // generates pure-Japanese Schema v6 runtime_persona + scenario without polluting L3 prompts
    // with raw non-Japanese user input.
    let profile = json!({
        "schema_version": CHARACTER_SCHEMA_VERSION,
        "her_lang": lang.code(),
        "needs_card_compile": true,
        "user_notes": {
            "personality": notes_personality,
            "scenario": notes_scenario,
        },
        "ui_display": {
            "zh": display_entry,
            "ja": display_entry,
            "en": display_entry,
        },
        "scenario": "",
        "runtime_persona": {
            "character_name": name.trim(),
            "husband_address": addr,
            "initial_address": addr,
            "intimate_address": addr,
            "baseline_feeling": "",
            "emotion_leanings": {},
            "tags": {
                "personality": [], "speech": [], "fillers": [], "catchphrases": [], "expressions": {}
            },
            "self": [],
            "summary": "",
        },
        "backchannel_lines": default_backchannels(lang.code()),
    });
    save_profile(&dir, &profile)?;
    summarize_character(&dir, project_root)
}

/// Validates whether an imported Schema v6 card is a complete pure-Japanese (`her_lang == "ja"`)
/// compiled card whose fields satisfy `validate_compiled_card`.
fn validate_complete_v6_import(card: &Value) -> Result<CompiledCharacterCard> {
    anyhow::ensure!(
        card["schema_version"].as_u64() == Some(CHARACTER_SCHEMA_VERSION)
            && card["her_lang"].as_str() == Some("ja"),
        "imported card must be pure-Japanese (her_lang == \"ja\") Schema v6"
    );
    let rp = card
        .get("runtime_persona")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("imported card missing runtime_persona"))?;
    let payload = json!({
        "scenario": card.get("scenario").cloned().unwrap_or(Value::Null),
        "summary": rp.get("summary").cloned().unwrap_or(Value::Null),
        "initial_address": rp.get("initial_address").cloned().unwrap_or(Value::Null),
        "intimate_address": rp.get("intimate_address").cloned().unwrap_or(Value::Null),
        "baseline_feeling": rp.get("baseline_feeling").cloned().unwrap_or(Value::Null),
        "emotion_leanings": rp.get("emotion_leanings").cloned().unwrap_or(Value::Null),
        "tags": rp.get("tags").cloned().unwrap_or(Value::Null),
        "self": rp.get("self").cloned().unwrap_or(Value::Null),
        "backchannel_lines": card.get("backchannel_lines").cloned().unwrap_or(Value::Null),
    });
    validate_compiled_card(&payload)
}

/// Normalizes an imported Schema v6 JSON card:
/// - Complete pure-JA cards (`her_lang == "ja"` + passes `validate_compiled_card`) keep all fields
///   and set `needs_card_compile = false`.
/// - Incomplete or legacy non-JA (`zh`/`en`) cards preserve their source notes under `user_notes`,
///   clear raw/incomplete L3 fields so non-JA prose never leaks into L3 prompts, and set
///   `needs_card_compile = true` so the LLM card compiler converts them cleanly to pure Japanese.
fn normalize_imported_card(raw_json: &str) -> Result<(String, Value)> {
    let mut card: Value = serde_json::from_str(raw_json)?;
    anyhow::ensure!(
        card["schema_version"].as_u64() == Some(CHARACTER_SCHEMA_VERSION)
            && matches!(card["her_lang"].as_str(), Some("zh" | "ja" | "en"))
            && card["runtime_persona"].is_object(),
        "{}",
        wife_i18n::his().text(wife_i18n::UiKey::ProfileCardFormatError)
    );
    let name = card
        .get("runtime_persona")
        .and_then(|rp| rp.get("character_name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("{}", wife_i18n::his().text(wife_i18n::UiKey::ProfileNeedName)))?
        .to_string();

    if !card["ui_display"].is_object() {
        let summary_fallback = card
            .get("user_notes")
            .and_then(|n| n.get("personality"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                card.get("runtime_persona")
                    .and_then(|rp| rp.get("summary"))
                    .and_then(Value::as_str)
                    .map(str::trim)
            })
            .unwrap_or("")
            .to_string();
        let display_entry = json!({"name": name, "summary": summary_fallback});
        if let Some(obj) = card.as_object_mut() {
            obj.insert(
                "ui_display".into(),
                json!({
                    "zh": display_entry,
                    "ja": display_entry,
                    "en": display_entry,
                }),
            );
        }
    }

    if let Some(raw_lang) = card
        .get("her_lang")
        .or_else(|| card.get("primary_language"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !raw_lang.eq_ignore_ascii_case("ja") {
            anyhow::bail!(
                "unsupported companion her_lang '{}' in imported character card (only 'ja' is supported)",
                raw_lang
            );
        }
    }

    if validate_complete_v6_import(&card).is_ok() {
        let obj = card
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("{}", wife_i18n::his().text(wife_i18n::UiKey::ProfileCardFormatError)))?;
        obj.insert("schema_version".into(), json!(CHARACTER_SCHEMA_VERSION));
        obj.insert("her_lang".into(), json!("ja"));
        obj.insert("needs_card_compile".into(), json!(false));
        return Ok((name, card));
    }

    // Incomplete pure-JA Schema v6 card: extract source notes cleanly and stage for pure-JA compilation.
    let rp = card.get("runtime_persona").unwrap_or(&Value::Null);
    let addr = rp
        .get("husband_address")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| default_address(wife_i18n::Lang::Ja));
    let mut personality_parts: Vec<String> = Vec::new();
    if let Some(s) = card
        .get("user_notes")
        .and_then(|n| n.get("personality"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        personality_parts.push(s.to_string());
    } else {
        if let Some(s) = rp
            .get("summary")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            personality_parts.push(s.to_string());
        }
        if let Some(arr) = rp
            .get("tags")
            .and_then(|t| t.get("personality"))
            .and_then(Value::as_array)
        {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    personality_parts.push(s.to_string());
                }
            }
        }
    }
    let notes_personality = personality_parts.join("\n");
    let notes_scenario = card
        .get("user_notes")
        .and_then(|n| n.get("scenario"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            card.get("scenario")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("")
        .to_string();

    let display_entry = json!({"name": name, "summary": notes_personality});
    let staged = json!({
        "schema_version": CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "needs_card_compile": true,
        "user_notes": {
            "personality": notes_personality,
            "scenario": notes_scenario,
        },
        "ui_display": card.get("ui_display").cloned().unwrap_or_else(|| json!({
            "zh": display_entry,
            "ja": display_entry,
            "en": display_entry,
        })),
        "scenario": "",
        "runtime_persona": {
            "character_name": name,
            "husband_address": addr,
            "initial_address": addr,
            "intimate_address": addr,
            "baseline_feeling": "",
            "emotion_leanings": {},
            "tags": {
                "personality": [], "speech": [], "fillers": [], "catchphrases": [], "expressions": {}
            },
            "self": [],
            "summary": "",
        },
        "backchannel_lines": default_backchannels("ja"),
    });
    Ok((name, staged))
}

/// Imports a Schema v6 character card JSON into a new character folder.
/// Complete pure-JA Schema v6 cards set `needs_card_compile = false`; incomplete or legacy non-JA
/// cards preserve source notes in `user_notes` and set `needs_card_compile = true` for compilation.
pub fn import_character_card(
    characters_dir: &Path,
    project_root: &Path,
    raw_json: &str,
) -> Result<CharacterSummary> {
    let (name, card) = normalize_imported_card(raw_json)?;
    let folder_name = safe_name(&name);
    let dir = characters_dir.join(&folder_name);
    std::fs::create_dir_all(characters_dir)?;
    std::fs::create_dir(&dir)?;
    std::fs::create_dir(dir.join("state"))?;
    std::fs::create_dir(dir.join("voice"))?;
    save_profile(&dir, &card)?;
    summarize_character(&dir, project_root)
}

/// Applies an imported Schema v6 JSON card onto an existing character directory,
/// preserving non-card metadata (e.g. `bucket_stats`). Complete pure-JA cards clear
/// `needs_card_compile`; incomplete or legacy non-JA cards stage `user_notes` with
/// `needs_card_compile = true`.
pub fn apply_imported_card_to_dir(char_dir: &Path, raw_json: &str) -> Result<Value> {
    let (_name, mut imported) = normalize_imported_card(raw_json)?;
    let existing = load_profile(char_dir).unwrap_or_else(|_| json!({}));
    if let (Some(obj), Some(stats)) = (imported.as_object_mut(), existing.get("bucket_stats")) {
        obj.entry("bucket_stats".to_string())
            .or_insert_with(|| stats.clone());
    }
    save_profile(char_dir, &imported)?;
    clear_compile_failure(char_dir);
    Ok(imported)
}

pub fn switch_character(config: &mut WifeConfig, char_dir: &Path) -> Result<Character> {
    let profile_path = char_dir.join("character_profile.json");
    if !profile_path.is_file() {
        bail!("{}", wife_i18n::his().fmt_error_svc_char_missing(&profile_path.display().to_string()));
    }
    let portable = portable_project_path(&profile_path, &config.project_root);
    let mut next = config.clone();
    next.values.insert("active_character_profile".to_string(), Value::String(portable));
    let character = load_character(&next)?;
    next.save()?;
    *config = next;
    Ok(character)
}

// -- Schema v6 JSON character card ------------------------------------------

pub fn card_text(card: &Value) -> String {
    card.to_string()
}

pub fn parse_card(text: &str) -> Result<Value> {
    let card: Value = serde_json::from_str(text)?;
    anyhow::ensure!(
        card["schema_version"].as_u64() == Some(CHARACTER_SCHEMA_VERSION)
            && matches!(card["her_lang"].as_str(), Some("zh" | "ja" | "en"))
            && card["runtime_persona"].is_object()
            && card["ui_display"].is_object(),
        "{}",
        wife_i18n::his().text(wife_i18n::UiKey::ProfileCardFormatError)
    );
    Ok(card)
}

// -- Automatic LLM Pure-Japanese Schema v6 Card Compiler ------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardCompileStatus {
    Ready,
    Pending,
    Compiling,
    Failed,
}

impl CardCompileStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Pending => "pending",
            Self::Compiling => "compiling",
            Self::Failed => "failed",
        }
    }
}

fn active_compiles() -> &'static Mutex<HashSet<PathBuf>> {
    static SET: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

fn failed_compiles() -> &'static Mutex<HashMap<PathBuf, String>> {
    static MAP: OnceLock<Mutex<HashMap<PathBuf, String>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn normalize_char_dir_key(char_dir: &Path) -> PathBuf {
    std::fs::canonicalize(char_dir).unwrap_or_else(|_| char_dir.to_path_buf())
}

struct CompileStatusGuard {
    key: PathBuf,
}

impl CompileStatusGuard {
    fn enter(char_dir: &Path) -> Self {
        let key = normalize_char_dir_key(char_dir);
        failed_compiles().lock().remove(&key);
        active_compiles().lock().insert(key.clone());
        Self { key }
    }
}

impl Drop for CompileStatusGuard {
    fn drop(&mut self) {
        active_compiles().lock().remove(&self.key);
    }
}

pub fn clear_compile_failure(char_dir: &Path) {
    let key = normalize_char_dir_key(char_dir);
    failed_compiles().lock().remove(&key);
}

pub fn profile_needs_card_compile(profile: &Value) -> bool {
    profile
        .get("needs_card_compile")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Returns the live compilation state for a character directory (combining in-flight compiler
/// status, last compile failure, and the atomic on-disk `needs_card_compile` flag).
/// Returns `Compiling` strictly when a compilation task is actively running for `char_dir`.
pub fn live_card_compile_status(char_dir: &Path, _brain_awake: bool) -> CardCompileStatus {
    let key = normalize_char_dir_key(char_dir);
    if active_compiles().lock().contains(&key) {
        return CardCompileStatus::Compiling;
    }
    let profile = load_profile(char_dir).unwrap_or_else(|_| json!({}));
    if !profile_needs_card_compile(&profile) {
        return CardCompileStatus::Ready;
    }
    if failed_compiles().lock().contains_key(&key) {
        return CardCompileStatus::Failed;
    }
    CardCompileStatus::Pending
}

/// Deterministic `JsonSchemaFsm`-compatible JSON Schema for compiled Schema v6 cards.
pub fn compiled_card_schema() -> Value {
    let feeling_enum: Vec<Value> = FeelingId::ALL
        .iter()
        .map(|f| Value::String(f.as_str().to_string()))
        .collect();
    let mut leaning_props = Map::new();
    let mut expr_props = Map::new();
    let mut expr_req = Vec::with_capacity(FeelingId::ALL.len());
    for f in FeelingId::ALL {
        let k = f.as_str().to_string();
        leaning_props.insert(
            k.clone(),
            json!({ "type": "number", "minimum": 0.2, "maximum": 2.5 }),
        );
        expr_props.insert(
            k.clone(),
            json!({ "type": "string", "minLength": 1, "maxLength": 240 }),
        );
        expr_req.push(Value::String(k));
    }

    json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "scenario",
            "summary",
            "initial_address",
            "intimate_address",
            "baseline_feeling",
            "emotion_leanings",
            "tags",
            "self",
            "backchannel_lines"
        ],
        "properties": {
            "scenario": { "type": "string", "minLength": 1, "maxLength": 800 },
            "summary": { "type": "string", "minLength": 1, "maxLength": 400 },
            "initial_address": { "type": "string", "minLength": 1, "maxLength": 40 },
            "intimate_address": { "type": "string", "minLength": 1, "maxLength": 40 },
            "baseline_feeling": { "type": "string", "enum": feeling_enum },
            "emotion_leanings": {
                "type": "object",
                "additionalProperties": false,
                "properties": Value::Object(leaning_props)
            },
            "tags": {
                "type": "object",
                "additionalProperties": false,
                "required": ["personality", "speech", "fillers", "catchphrases", "expressions"],
                "properties": {
                    "personality": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 8,
                        "items": { "type": "string", "minLength": 1, "maxLength": 200 }
                    },
                    "speech": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 8,
                        "items": { "type": "string", "minLength": 1, "maxLength": 200 }
                    },
                    "fillers": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 10,
                        "items": { "type": "string", "minLength": 1, "maxLength": 32 }
                    },
                    "catchphrases": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8,
                        "items": { "type": "string", "minLength": 1, "maxLength": 80 }
                    },
                    "expressions": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": expr_req,
                        "properties": Value::Object(expr_props)
                    }
                }
            },
            "self": {
                "type": "array",
                "minItems": 2,
                "maxItems": 8,
                "items": { "type": "string", "minLength": 1, "maxLength": 240 }
            },
            "backchannel_lines": {
                "type": "array",
                "minItems": 3,
                "maxItems": 12,
                "items": { "type": "string", "minLength": 1, "maxLength": 40 }
            }
        }
    })
}

/// Validated, strongly-typed pure-Japanese Schema v6 compiled card payload.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCharacterCard {
    pub scenario: String,
    pub summary: String,
    pub initial_address: String,
    pub intimate_address: String,
    pub baseline_feeling: FeelingId,
    pub emotion_leanings: BTreeMap<String, f64>,
    pub personality: Vec<String>,
    pub speech: Vec<String>,
    pub fillers: Vec<String>,
    pub catchphrases: Vec<String>,
    pub expressions: BTreeMap<String, String>,
    pub self_memories: Vec<String>,
    pub backchannel_lines: Vec<String>,
}

fn require_trimmed_str(obj: &Map<String, Value>, key: &str) -> Result<String> {
    let val = obj
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("compiled card missing non-empty string field '{key}'"))?;
    Ok(val.to_string())
}

fn require_trimmed_str_list(obj: &Map<String, Value>, key: &str, min_items: usize) -> Result<Vec<String>> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("compiled card missing array field '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("compiled card array '{key}' contains empty or non-string item"))?;
        out.push(s.to_string());
    }
    if out.len() < min_items {
        bail!("compiled card array '{key}' has {} items, need at least {min_items}", out.len());
    }
    Ok(out)
}

/// Pure deterministic structural/enum/type/non-empty validator for compiled Schema v6 cards
/// (zero regex, zero programmatic NLP).
pub fn validate_compiled_card(val: &Value) -> Result<CompiledCharacterCard> {
    let schema = compiled_card_schema();
    anyhow::ensure!(
        wife_infer::grammar::validate_against_schema(val, &schema),
        "compiled card failed JSON Schema validation"
    );
    let obj = val
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("compiled card must be a JSON object"))?;
    let scenario = require_trimmed_str(obj, "scenario")?;
    let summary = require_trimmed_str(obj, "summary")?;
    let initial_address = require_trimmed_str(obj, "initial_address")?;
    let intimate_address = require_trimmed_str(obj, "intimate_address")?;

    let baseline_raw = require_trimmed_str(obj, "baseline_feeling")?;
    let baseline_feeling = FeelingId::from_ascii_id(&baseline_raw)
        .ok_or_else(|| anyhow::anyhow!("invalid baseline_feeling '{baseline_raw}'"))?;

    let mut emotion_leanings = BTreeMap::new();
    let lean_obj = obj
        .get("emotion_leanings")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("compiled card missing emotion_leanings object"))?;
    for (k, v) in lean_obj {
        let fid = FeelingId::from_ascii_id(k)
            .ok_or_else(|| anyhow::anyhow!("invalid emotion_leanings key '{k}'"))?;
        let n = v
            .as_f64()
            .filter(|x| x.is_finite() && (0.2..=2.5).contains(x))
            .ok_or_else(|| anyhow::anyhow!("invalid emotion_leanings multiplier for '{k}'"))?;
        emotion_leanings.insert(fid.as_str().to_string(), n);
    }

    let tags = obj
        .get("tags")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("compiled card missing tags object"))?;
    let personality = require_trimmed_str_list(tags, "personality", 2)?;
    let speech = require_trimmed_str_list(tags, "speech", 2)?;
    let fillers = require_trimmed_str_list(tags, "fillers", 2)?;
    let catchphrases = require_trimmed_str_list(tags, "catchphrases", 1)?;

    let expr_obj = tags
        .get("expressions")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("compiled card missing tags.expressions object"))?;
    let mut expressions = BTreeMap::new();
    for fid in FeelingId::ALL {
        let key = fid.as_str();
        let desc = require_trimmed_str(expr_obj, key)?;
        expressions.insert(key.to_string(), desc);
    }

    let self_memories = require_trimmed_str_list(obj, "self", 2)?;
    let backchannel_lines = require_trimmed_str_list(obj, "backchannel_lines", 3)?;

    Ok(CompiledCharacterCard {
        scenario,
        summary,
        initial_address,
        intimate_address,
        baseline_feeling,
        emotion_leanings,
        personality,
        speech,
        fillers,
        catchphrases,
        expressions,
        self_memories,
        backchannel_lines,
    })
}

/// Writes a validated `CompiledCharacterCard` cleanly into a `character_profile.json` Value,
/// preserving `character_name`, `husband_address`, `ui_display`, `user_notes`, and extra metadata,
/// and clearing `needs_card_compile`.
pub fn apply_compiled_card_to_profile(profile: &mut Value, card: &CompiledCharacterCard) {
    let Some(obj) = profile.as_object_mut() else {
        return;
    };
    obj.insert("schema_version".into(), json!(CHARACTER_SCHEMA_VERSION));
    obj.insert("her_lang".into(), json!("ja"));
    obj.insert("needs_card_compile".into(), json!(false));
    obj.insert("scenario".into(), json!(card.scenario));
    obj.insert("backchannel_lines".into(), json!(card.backchannel_lines));

    let rp = obj
        .entry("runtime_persona".to_string())
        .or_insert_with(|| json!({}));
    if !rp.is_object() {
        *rp = json!({});
    }
    if let Some(rp_obj) = rp.as_object_mut() {
        rp_obj.insert("summary".into(), json!(card.summary));
        rp_obj.insert("initial_address".into(), json!(card.initial_address));
        rp_obj.insert("intimate_address".into(), json!(card.intimate_address));
        rp_obj.insert(
            "baseline_feeling".into(),
            json!(card.baseline_feeling.as_str()),
        );
        rp_obj.insert("emotion_leanings".into(), json!(card.emotion_leanings));
        rp_obj.insert("self".into(), json!(card.self_memories));

        let tags = rp_obj
            .entry("tags".to_string())
            .or_insert_with(|| json!({}));
        if !tags.is_object() {
            *tags = json!({});
        }
        if let Some(tags_obj) = tags.as_object_mut() {
            tags_obj.insert("personality".into(), json!(card.personality));
            tags_obj.insert("speech".into(), json!(card.speech));
            tags_obj.insert("fillers".into(), json!(card.fillers));
            tags_obj.insert("catchphrases".into(), json!(card.catchphrases));
            tags_obj.insert("expressions".into(), json!(card.expressions));
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CardCompileSeed {
    character_name: String,
    husband_address: String,
    personality_notes: String,
    scenario_notes: String,
}

fn card_compile_seed(profile: &Value) -> CardCompileSeed {
    let rp = profile.get("runtime_persona").unwrap_or(&Value::Null);
    let notes = profile.get("user_notes").unwrap_or(&Value::Null);
    let character_name = rp
        .get("character_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let husband_address = rp
        .get("husband_address")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let personality_notes = notes
        .get("personality")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            profile
                .get("character_profile")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .or_else(|| rp.get("summary").and_then(Value::as_str).map(str::trim))
        .unwrap_or("")
        .to_string();
    let scenario_notes = notes
        .get("scenario")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| profile.get("scenario").and_then(Value::as_str).map(str::trim))
        .unwrap_or("")
        .to_string();
    CardCompileSeed {
        character_name,
        husband_address,
        personality_notes,
        scenario_notes,
    }
}

/// Builds a structured `TurnRequest` instructing the active brain to compile user notes
/// into a pure-Japanese Schema v6 character card.
pub fn build_card_compile_request(profile: &Value) -> TurnRequest {
    let her = wife_i18n::global().her();
    let system = her.fmt_aux_onboarding(wife_i18n::Lang::Ja).into_string();

    let s = card_compile_seed(profile);
    let seed = json!({
        "character_name": s.character_name,
        "husband_address": s.husband_address,
        "personality_notes": s.personality_notes,
        "scenario_notes": s.scenario_notes,
    });
    let user = serde_json::to_string_pretty(&seed).unwrap_or_else(|_| seed.to_string());

    TurnRequest {
        cloud_scope: None,
        messages: vec![("system".to_string(), system), ("user".to_string(), user)],
        schema: Some(compiled_card_schema()),
        max_tokens: production_max_tokens("onboarding"),
        think: false,
        think_budget: None,
        sampling: SamplingParams {
            temperature: 0.4,
            top_p: 0.9,
            top_k: 20,
            dry_multiplier: 0.0,
            ..SamplingParams::default()
        },
        adapter: "base".to_string(),
        control_vectors: Vec::new(),
        task_id: "onboarding".to_string(),
        images: Vec::new(),
        epoch_checkpoint_id: None,
        assistant_prefill: None,
    }
}

/// Compiles a character's `user_notes` into a validated pure-Japanese Schema v6 card using
/// the active brain's structured JSON generation (`compiled_card_schema`) and atomically saves
/// `character_profile.json` with `needs_card_compile = false`.
///
/// Guards against TOCTOU lost-update races by snapshotting the input seed before calling the
/// brain and re-reading `character_profile.json` before persisting: concurrent non-seed edits
/// (metadata/avatar) are preserved, while concurrent seed edits discard the stale compilation
/// result without clearing `needs_card_compile` (re-running cleanly against the fresh seed).
///
/// Returns `Ok(true)` if compilation ran and updated disk, or `Ok(false)` if already compiled
/// or superseded by a newer edit.
pub fn compile_character_card(
    brain: &dyn BrainClient,
    char_dir: &Path,
    cancel: &AtomicBool,
) -> Result<bool> {
    let initial = load_profile(char_dir)?;
    if !profile_needs_card_compile(&initial) {
        return Ok(false);
    }

    let _guard = CompileStatusGuard::enter(char_dir);
    let mut last_err: Option<anyhow::Error> = None;

    for _seed_pass in 0..2 {
        last_err = None;
        let current = load_profile(char_dir)?;
        if !profile_needs_card_compile(&current) {
            clear_compile_failure(char_dir);
            return Ok(false);
        }
        let seed_before = card_compile_seed(&current);
        let req = build_card_compile_request(&current);

        let mut compiled_opt: Option<CompiledCharacterCard> = None;
        for _attempt in 0..2 {
            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                bail!("card compilation cancelled");
            }
            match brain.base_call(&req, cancel) {
                Ok(raw) => {
                    let parsed = wife_mind::protocol::task_object(&raw).ok_or_else(|| {
                        anyhow::anyhow!("compiled card output was not a JSON object")
                    });
                    match parsed.and_then(|val| validate_compiled_card(&val)) {
                        Ok(compiled) => {
                            last_err = None;
                            compiled_opt = Some(compiled);
                            break;
                        }
                        Err(err) => {
                            last_err = Some(err);
                        }
                    }
                }
                Err(err) => {
                    last_err = Some(anyhow::anyhow!("brain base_call failed: {err}"));
                }
            }
        }

        let Some(compiled) = compiled_opt else {
            break;
        };

        anyhow::ensure!(!cancel.load(std::sync::atomic::Ordering::Acquire), "card compilation cancelled");
        // Re-read fresh profile from disk before committing to eliminate TOCTOU lost updates.
        let mut latest = load_profile(char_dir)?;
        if !profile_needs_card_compile(&latest) {
            clear_compile_failure(char_dir);
            return Ok(false);
        }
        if card_compile_seed(&latest) != seed_before {
            // Concurrent user edit changed name/address/user_notes mid-compile: discard stale
            // result without clearing needs_card_compile and re-run against fresh seed.
            continue;
        }
        apply_compiled_card_to_profile(&mut latest, &compiled);
        save_profile(char_dir, &latest)?;
        clear_compile_failure(char_dir);
        return Ok(true);
    }

    // If a concurrent edit invalidated every pass without an LLM failure, leave needs_card_compile
    // true so the queued recompile runs cleanly on the latest notes.
    if let Some(err) = last_err {
        failed_compiles()
            .lock()
            .insert(normalize_char_dir_key(char_dir), err.to_string());
        return Err(err);
    }
    Ok(false)
}

// -- Dataset entries & reference quality ranking --------------------------

pub fn load_entries(char_dir: &Path) -> Result<Vec<Value>> {
    let path = char_dir.join("dataset").join("manifest.json");
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let val: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let mut entries = val
        .get("entries")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    for e in &mut entries {
        if let Some(obj) = e.as_object_mut() {
            if !obj.contains_key("emotions") {
                obj.insert("emotions".to_string(), json!(["general"]));
            }
        }
    }
    Ok(entries)
}

pub fn save_entries(char_dir: &Path, entries: &[Value]) -> Result<()> {
    let path = char_dir.join("dataset").join("manifest.json");
    let mut data: Map<String, Value> = if path.is_file() {
        serde_json::from_str(&std::fs::read_to_string(&path)?).unwrap_or_default()
    } else {
        Map::new()
    };
    data.insert("entries".to_string(), Value::Array(entries.to_vec()));
    write_text_atomic(&path, &serde_json::to_string_pretty(&Value::Object(data))?)
}

pub fn reference_problem(q: &Value) -> String {
    let f = |k: &str, def: f64| q.get(k).and_then(|v| v.as_f64()).unwrap_or(def);
    if f("reverb_tail_ratio", 0.0) > 0.30
        && f("reverb_tail_p75_s", 0.0) >= 0.18
        && f("reverb_tail_transition_count", 0.0) >= 2.0
    {
        return wife_i18n::global().for_lang(wife_i18n::his().lang()).text(wife_i18n::PromptKey::CharsLblQReverb).into_string();
    }
    if f("speech_active_ratio", 1.0) < 0.35
        || f("speech_island_count", 0.0) > 6.0
        || f("max_internal_silence_s", 0.0) > 0.8
    {
        return wife_i18n::global().for_lang(wife_i18n::his().lang()).text(wife_i18n::PromptKey::CharsLblQChoppy).into_string();
    }
    if f("clipping_ratio", 0.0) > 0.002 || f("dc_offset", 0.0) > 0.08 {
        return wife_i18n::global().for_lang(wife_i18n::his().lang()).text(wife_i18n::PromptKey::CharsLblQDistort).into_string();
    }
    if f("snr_reliable", 0.0) >= 0.5 && f("estimated_snr_db", 99.0) < 8.0 {
        return wife_i18n::global().for_lang(wife_i18n::his().lang()).text(wife_i18n::PromptKey::CharsLblQNoise).into_string();
    }
    String::new()
}

pub fn choose_reference<'a>(entries: &'a [Value]) -> Option<&'a Value> {
    let mut best: Option<((bool, i64, bool, bool, i64, i64), &'a Value)> = None;
    for entry in entries {
        let q = entry.get("quality").unwrap_or(&Value::Null);
        let dur = q.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if !(REFERENCE_MIN_SECONDS..=REFERENCE_MAX_SECONDS).contains(&dur)
            || !reference_problem(q).is_empty()
        {
            continue;
        }
        let raw_text = entry.get("text").and_then(|v| v.as_str()).unwrap_or("");
        let trimmed = raw_text.trim();
        let visible = trimmed
            .chars()
            .filter(|c| c.is_alphanumeric() || (0x3400..=0x9FFF).contains(&(*c as u32)))
            .count();
        let has_both_asr = entry.get("sensevoice_text").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
            && entry.get("whisper_text").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty());
        let agree = (entry.get("asr_agreement").and_then(|v| v.as_f64()).unwrap_or(0.0) * 1000.0) as i64;
        let ends_punct = trimmed.ends_with(wife_core::text::is_terminal_punct);
        let dur_dist = ((dur - 7.0).abs() * 1000.0) as i64;
        let snr = (q.get("estimated_snr_db").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0) as i64;
        let key = (
            !has_both_asr,
            -agree,
            !(8..=120).contains(&visible),
            !ends_punct,
            dur_dist,
            -snr,
        );
        if best.as_ref().map_or(true, |(bk, _)| key < *bk) {
            best = Some((key, entry));
        }
    }
    best.map(|(_, e)| e)
}

// -- VoiceBank (services/voice_bank.py) -----------------------------------

#[derive(Debug, Clone, Deserialize)]
struct VoiceBankLine {
    text: String,
    #[serde(default)]
    spoken_text: Option<String>,
    #[serde(default)]
    audio: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct VoiceBankScene {
    id: String,
    #[serde(default)]
    lines: Vec<VoiceBankLine>,
}

#[derive(Debug, Default)]
struct VoiceBankCache {
    modified_ns: u128,
    scenes: Vec<VoiceBankScene>,
}

/// Reads an add-on's existing character recordings from `<root>/catalog.json` (never synthesizes).
pub struct VoiceBank {
    pub root: PathBuf,
    cache: Mutex<VoiceBankCache>,
}

impl VoiceBank {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            cache: Mutex::new(VoiceBankCache::default()),
        }
    }

    fn reload_if_needed<'a>(&self, guard: &'a mut VoiceBankCache) {
        let path = self.root.join("catalog.json");
        let modified_ns = std::fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        if modified_ns == guard.modified_ns {
            return;
        }
        guard.modified_ns = modified_ns;
        guard.scenes = if modified_ns == 0 {
            Vec::new()
        } else {
            std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v.get("scenes").cloned())
                .and_then(|s| serde_json::from_value::<Vec<VoiceBankScene>>(s).ok())
                .unwrap_or_default()
        };
    }

    fn audio_path(&self, line: &VoiceBankLine) -> Option<PathBuf> {
        let rel = line.audio.as_deref().filter(|s| !s.is_empty())?;
        let full = self.root.join(rel);
        full.is_file().then_some(full)
    }

    pub fn ready_count(&self) -> usize {
        let mut g = self.cache.lock();
        self.reload_if_needed(&mut g);
        g.scenes
            .iter()
            .flat_map(|s| s.lines.iter())
            .filter(|l| self.audio_path(l).is_some())
            .count()
    }

    pub fn pack_lines(&self) -> BTreeMap<String, Vec<String>> {
        let mut g = self.cache.lock();
        self.reload_if_needed(&mut g);
        let mut out = BTreeMap::new();
        for scene in &g.scenes {
            let lines: Vec<String> = scene
                .lines
                .iter()
                .filter(|l| self.audio_path(l).is_some())
                .map(|l| {
                    l.spoken_text
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or(&l.text)
                        .to_string()
                })
                .collect();
            out.insert(scene.id.clone(), lines);
        }
        out
    }

    pub fn exact_audio(&self, text: &str) -> Option<Vec<u8>> {
        let mut g = self.cache.lock();
        self.reload_if_needed(&mut g);
        for scene in &g.scenes {
            for line in &scene.lines {
                let matches = line.text == text || line.spoken_text.as_deref() == Some(text);
                if matches {
                    if let Some(p) = self.audio_path(line) {
                        return std::fs::read(p).ok();
                    }
                }
            }
        }
        None
    }
}

// Character backup and restore.

/// Detects cloud-backed / placeholder folders purely via OS file attributes
/// (Windows reparse point / offline / recall-on-data-access flags), with zero
/// hardcoded third-party cloud app names.
pub fn is_cloud_sync_folder(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        const FILE_ATTRIBUTE_OFFLINE: u32 = 0x1000;
        const FILE_ATTRIBUTE_RECALL_ON_OPEN: u32 = 0x0004_0000;
        const FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS: u32 = 0x0040_0000;
        const CLOUD_MASK: u32 = FILE_ATTRIBUTE_REPARSE_POINT
            | FILE_ATTRIBUTE_OFFLINE
            | FILE_ATTRIBUTE_RECALL_ON_OPEN
            | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS;
        let mut cur = Some(path);
        while let Some(p) = cur {
            if let Ok(meta) = std::fs::symlink_metadata(p) {
                if (meta.file_attributes() & CLOUD_MASK) != 0 {
                    return true;
                }
            }
            cur = p.parent();
        }
        false
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupFileEntry {
    pub path: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackupSummary {
    pub package_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub file_count: usize,
    pub total_bytes: u64,
}

fn collect_backup_files(
    root: &Path,
    cur: &Path,
    include_dataset: bool,
    out: &mut Vec<(PathBuf, String, u64)>,
) -> Result<()> {
    for entry in std::fs::read_dir(cur)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            if BACKUP_SKIP_DIRS.contains(&name.as_str())
                || (!include_dataset && name == "dataset")
            {
                continue;
            }
            collect_backup_files(root, &path, include_dataset, out)?;
        } else if entry.file_type()?.is_file() {
            let rel = path
                .strip_prefix(root)?
                .to_string_lossy()
                .replace('\\', "/");
            let size = entry.metadata()?.len();
            out.push((path, rel, size));
        }
    }
    Ok(())
}

/// Packs a character directory into `<dest_parent>/her-luggage-<char_id>-<timestamp>/` (localized archive prefix).
/// Refuses cloud-synced destinations (voice recordings stay local-only).
pub fn pack_character_backup(
    char_dir: &Path,
    dest_parent: &Path,
    include_dataset: bool,
) -> Result<BackupSummary> {
    if !char_dir.is_dir() {
        bail!("{}", wife_i18n::his().fmt_error_svc_char_dir_missing(&char_dir.display().to_string()));
    }
    if is_cloud_sync_folder(dest_parent) {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcCharNoCloudBackup));
    }
    let char_id = char_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "character".to_string());
    let stamp = Local::now().format("%Y%m%d-%H%M%S");
    let pkg_dir = dest_parent.join(format!("character-backup-{char_id}-{stamp}"));
    std::fs::create_dir_all(&pkg_dir)?;

    let mut files = Vec::new();
    collect_backup_files(char_dir, char_dir, include_dataset, &mut files)?;
    files.sort_by(|a, b| a.1.cmp(&b.1));

    let mut entries = Vec::with_capacity(files.len());
    let mut total_bytes = 0u64;
    for (src, rel, size) in files {
        let dst = pkg_dir.join(&rel);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(&src, &dst)?;
        total_bytes += size;
        entries.push(BackupFileEntry { path: rel, size });
    }

    let manifest_path = pkg_dir.join(MOVE_MANIFEST_NAME);
    let manifest = json!({
        "format": 1,
        "character_id": char_id,
        "include_dataset": include_dataset,
        "files": entries,
    });
    write_text_atomic(&manifest_path, &serde_json::to_string_pretty(&manifest)?)?;

    Ok(BackupSummary {
        package_dir: pkg_dir,
        manifest_path,
        file_count: entries.len(),
        total_bytes,
    })
}

fn is_safe_rel_path(rel: &str) -> bool {
    let p = Path::new(rel);
    !p.is_absolute()
        && p.components()
            .all(|c| matches!(c, Component::Normal(_)))
}

pub fn restore_character_backup(package_dir: &Path, target_char_dir: &Path) -> Result<usize> {
    let manifest_path = package_dir.join(MOVE_MANIFEST_NAME);
    if !manifest_path.is_file() {
        bail!("{}", wife_i18n::his().fmt_error_svc_char_backup_no_manifest(&manifest_path.display().to_string()));
    }
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    let files = manifest
        .get("files")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcCharBackupNoFiles)))?;
    let mut planned = Vec::with_capacity(files.len());
    for item in files {
        let rel = item
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcCharBackupNoPath)))?;
        if !is_safe_rel_path(rel) {
            bail!("{}", wife_i18n::his().fmt_error_svc_char_backup_bad_rel(rel));
        }
        let src = package_dir.join(rel);
        if !src.is_file() {
            bail!("{}", wife_i18n::his().fmt_error_svc_char_backup_missing_file(rel));
        }
        planned.push((src, rel.to_string()));
    }
    std::fs::create_dir_all(target_char_dir)?;
    for (src, rel) in &planned {
        let dst = target_char_dir.join(rel);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(src, &dst)?;
    }
    Ok(planned.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_characters_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_character_crud_switch_avatar_and_card_roundtrip() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/characters_cjk.json")).unwrap();
        let name = fx["name"].as_str().unwrap();
        let address = fx["address"].as_str().unwrap();
        let lang = fx["language"].as_str().unwrap();
        let personality = fx["personality"].as_str().unwrap();
        let background = fx["background"].as_str().unwrap();
        let ref_text = fx["ref_text"].as_str().unwrap();
        let invalid_card = fx["invalid_card"].as_str().unwrap();
        let root = temp_dir("crud");
        let chars_dir = root.join("data").join("characters");
        // Non-ja primary_language is rejected fail-closed.
        assert!(create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &root,
            name,
            husband_address: address,
            primary_language: lang,
            character_profile: personality,
            scenario: background,
        })
        .is_err());
        let created = create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &root,
            name,
            husband_address: address,
            primary_language: "ja",
            character_profile: personality,
            scenario: background,
        })
        .unwrap();
        assert_eq!(created.name, name);
        assert_eq!(created.address, address);
        assert!(created.profile_path.is_file());

        // Add avatar + voice sample
        std::fs::write(created.dir.join("state").join("avatar.png"), b"PNG").unwrap();
        let gen_voice = created.dir.join("voice").join("general");
        std::fs::create_dir_all(&gen_voice).unwrap();
        std::fs::write(gen_voice.join("zonos_prefix.npy"), b"NPY").unwrap();
        std::fs::write(gen_voice.join("reference.wav"), b"RIFF").unwrap();
        std::fs::write(gen_voice.join("ref_text.txt"), ref_text).unwrap();
        std::fs::write(
            gen_voice.join("model.json"),
            r#"{"version":"zonos3-mini-fullmr"}"#,
        )
        .unwrap();

        let scanned = scan_characters(&chars_dir, &root).unwrap();
        assert_eq!(scanned.len(), 1);
        assert!(scanned[0].avatar_path.is_some());
        assert!(scanned[0].has_zonos3_voice);
        assert_eq!(scanned[0].ready_emotions, vec!["general".to_string()]);

        let samples = scan_voice_samples(&created.dir.join("voice"));
        assert_eq!(samples.len(), 1);
        assert!(samples[0].has_prefix);
        assert_eq!(samples[0].ref_text, ref_text);

        // Switch character via WifeConfig
        let mut cfg = WifeConfig::load(&root, None).unwrap();
        let active = switch_character(&mut cfg, &created.dir).unwrap();
        assert_eq!(active.name, name);
        assert_eq!(active.address, address);

        assert_eq!(active.profile["schema_version"], CHARACTER_SCHEMA_VERSION);
        assert_eq!(active.profile["her_lang"], "ja");
        assert_eq!(active.initial_address, address);
        assert_eq!(active.intimate_address, address);
        let txt = card_text(&active.profile);
        assert_eq!(parse_card(&txt).unwrap(), active.profile);
        assert!(parse_card(invalid_card).is_err());
        assert!(create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &root,
            name,
            husband_address: "",
            primary_language: "ja",
            character_profile: "",
            scenario: "",
        })
        .is_err());
        assert_eq!(load_profile(&created.dir).unwrap(), active.profile);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_voice_bank_and_local_backup_packaging() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/characters_cjk.json")).unwrap();
        let catalog_json = fx["catalog_json"].as_str().unwrap();
        let greet_text = fx["greet_text"].as_str().unwrap();
        let greet_spoken = fx["greet_spoken"].as_str().unwrap();
        let missing_text = fx["missing_text"].as_str().unwrap();
        let root = temp_dir("voice_bank");
        let bank_dir = root.join("bank");
        std::fs::create_dir_all(bank_dir.join("clips")).unwrap();
        std::fs::write(bank_dir.join("clips/hi.wav"), b"WAVDATA").unwrap();
        std::fs::write(bank_dir.join("catalog.json"), catalog_json).unwrap();

        let bank = VoiceBank::new(bank_dir);
        assert_eq!(bank.ready_count(), 1);
        let packed = bank.pack_lines();
        assert_eq!(packed.get("greet").unwrap(), &vec![greet_spoken.to_string()]);
        assert_eq!(bank.exact_audio(greet_text).unwrap(), b"WAVDATA");
        assert_eq!(bank.exact_audio(greet_spoken).unwrap(), b"WAVDATA");
        assert!(bank.exact_audio(missing_text).is_none());

        // OS-attribute cloud check does not rely on hardcoded third-party folder name tables.
        assert!(!is_cloud_sync_folder(Path::new(r"D:\PlainLocalBackupDir_NonExistent")));

        // Pack and restore local character backup
        let char_dir = root.join("chars").join("Hana");
        std::fs::create_dir_all(char_dir.join("state")).unwrap();
        std::fs::create_dir_all(char_dir.join("state/tts_output")).unwrap();
        std::fs::create_dir_all(char_dir.join("dataset")).unwrap();
        std::fs::write(char_dir.join("character_profile.json"), r#"{"character_name":"Hana"}"#).unwrap();
        std::fs::write(char_dir.join("state/wife.db"), b"sqlite").unwrap();
        std::fs::write(char_dir.join("state/tts_output/temp.wav"), b"skipme").unwrap();
        std::fs::write(char_dir.join("dataset/raw.wav"), b"skipdataset").unwrap();

        let dest = root.join("usb_backup");
        let summary = pack_character_backup(&char_dir, &dest, false).unwrap();
        assert_eq!(summary.file_count, 2); // profile + wife.db (skipped tts_output & dataset)

        let restored = root.join("restored_hana");
        let count = restore_character_backup(&summary.package_dir, &restored).unwrap();
        assert_eq!(count, 2);
        assert!(restored.join("character_profile.json").is_file());
        assert!(!restored.join("dataset/raw.wav").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    fn sample_compiled_card_json() -> Value {
        let mut exprs = Map::new();
        for f in FeelingId::ALL {
            exprs.insert(
                f.as_str().to_string(),
                json!(format!("expressive {} reaction", f.as_str())),
            );
        }
        json!({
            "scenario": "Everyday life together in quiet warmth.",
            "summary": "Warm, observant partner who stays close and speaks honestly.",
            "initial_address": "you",
            "intimate_address": "darling",
            "baseline_feeling": "relaxed",
            "emotion_leanings": {
                "longing": 1.3,
                "happy": 1.2,
                "aroused": 1.25,
                "angry": 0.6
            },
            "tags": {
                "personality": ["warm and attentive", "curious and direct"],
                "speech": ["short natural lines", "gentle cadence"],
                "fillers": ["mm", "hey"],
                "catchphrases": ["right here"],
                "expressions": Value::Object(exprs)
            },
            "self": [
                "likes quiet late-night chats",
                "remembers small everyday preferences"
            ],
            "backchannel_lines": ["mm", "yeah", "listening"]
        })
    }

    struct MockCompileBrain {
        reply: String,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl BrainClient for MockCompileBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            Ok(())
        }
        fn adapter_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(self.reply.clone())
        }
        fn base_call(&self, req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert_eq!(req.task_id, "onboarding");
            assert!(req.schema.is_some());
            Ok(self.reply.clone())
        }
    }

    #[test]
    fn test_compiled_card_schema_compiles_with_json_schema_fsm_and_validates() {
        let schema = compiled_card_schema();
        let fsm = wife_infer::grammar::JsonSchemaFsm::try_compile(&schema);
        assert!(fsm.is_ok(), "compiled_card_schema must compile with JsonSchemaFsm: {:?}", fsm.err());

        let valid = sample_compiled_card_json();
        let parsed = validate_compiled_card(&valid).expect("valid card must pass");
        assert_eq!(parsed.baseline_feeling, FeelingId::Relaxed);
        assert_eq!(parsed.expressions.len(), FeelingId::ALL.len());
        assert!(parsed.expressions.contains_key("aroused"));

        // Reject invalid baseline_feeling
        let mut bad_baseline = valid.clone();
        bad_baseline["baseline_feeling"] = json!("not_a_feeling");
        assert!(validate_compiled_card(&bad_baseline).is_err());

        // Reject missing aroused expression
        let mut missing_aroused = valid.clone();
        missing_aroused["tags"]["expressions"].as_object_mut().unwrap().remove("aroused");
        assert!(validate_compiled_card(&missing_aroused).is_err());

        // Reject out-of-range emotion leaning
        let mut bad_leaning = valid.clone();
        bad_leaning["emotion_leanings"]["happy"] = json!(9.9);
        assert!(validate_compiled_card(&bad_leaning).is_err());
    }

    #[test]
    fn test_compile_character_card_lifecycle_and_direct_import() {
        let root = temp_dir("card_compile");
        let chars_dir = root.join("data").join("characters");

        // 1. Created character stores user_notes, sets needs_card_compile=true, and keeps raw notes out of L3 fields
        let created = create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &root,
            name: "Ren",
            husband_address: "dear",
            primary_language: "ja",
            character_profile: "Gentle, playful, teases lightly",
            scenario: "Quiet evenings together",
        })
        .unwrap();
        let raw_profile = load_profile(&created.dir).unwrap();
        assert_eq!(raw_profile["needs_card_compile"], json!(true));
        assert_eq!(raw_profile["user_notes"]["personality"], json!("Gentle, playful, teases lightly"));
        assert_eq!(raw_profile["user_notes"]["scenario"], json!("Quiet evenings together"));
        assert_eq!(raw_profile["scenario"], json!(""));
        assert_eq!(raw_profile["runtime_persona"]["summary"], json!(""));
        assert_eq!(live_card_compile_status(&created.dir, false), CardCompileStatus::Pending);

        // 2. Compile via mock brain -> populates all Schema v6 fields, clears needs_card_compile, preserves user_notes
        let brain = MockCompileBrain {
            reply: sample_compiled_card_json().to_string(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let cancel = AtomicBool::new(false);
        assert!(compile_character_card(&brain, &created.dir, &cancel).unwrap());
        assert_eq!(brain.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(live_card_compile_status(&created.dir, true), CardCompileStatus::Ready);

        let compiled = load_profile(&created.dir).unwrap();
        assert_eq!(compiled["needs_card_compile"], json!(false));
        assert_eq!(compiled["user_notes"]["personality"], json!("Gentle, playful, teases lightly"));
        assert_eq!(compiled["scenario"], json!("Everyday life together in quiet warmth."));
        assert_eq!(compiled["runtime_persona"]["initial_address"], json!("you"));
        assert_eq!(compiled["runtime_persona"]["intimate_address"], json!("darling"));
        assert_eq!(compiled["runtime_persona"]["baseline_feeling"], json!("relaxed"));
        assert_eq!(compiled["runtime_persona"]["tags"]["personality"].as_array().unwrap().len(), 2);
        assert_eq!(compiled["runtime_persona"]["tags"]["expressions"].as_object().unwrap().len(), 15);
        assert_eq!(compiled["runtime_persona"]["self"].as_array().unwrap().len(), 2);
        assert_eq!(compiled["backchannel_lines"].as_array().unwrap().len(), 3);

        // 3. Second call is a deterministic no-op (zero extra LLM calls)
        assert!(!compile_character_card(&brain, &created.dir, &cancel).unwrap());
        assert_eq!(brain.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // 4. Direct complete pure-JA Schema v6 JSON import sets needs_card_compile=false
        let mut import_doc = compiled.clone();
        import_doc["runtime_persona"]["character_name"] = json!("Imported");
        import_doc["needs_card_compile"] = json!(true);
        let imported = import_character_card(&chars_dir, &root, &import_doc.to_string()).unwrap();
        let imported_profile = load_profile(&imported.dir).unwrap();
        assert_eq!(imported_profile["needs_card_compile"], json!(false));
        assert_eq!(live_card_compile_status(&imported.dir, false), CardCompileStatus::Ready);

        // 5. Non-JA card import is rejected fail-closed
        let mut legacy_zh = compiled.clone();
        legacy_zh.as_object_mut().unwrap().remove("user_notes");
        legacy_zh["her_lang"] = json!("zh");
        legacy_zh["runtime_persona"]["character_name"] = json!("LegacyZh");
        assert!(import_character_card(&chars_dir, &root, &legacy_zh.to_string()).is_err());

        // 6. Incomplete pure-JA Schema v6 import preserves notes & sets needs_card_compile=true
        let mut incomplete_ja = compiled.clone();
        incomplete_ja.as_object_mut().unwrap().remove("user_notes");
        incomplete_ja["her_lang"] = json!("ja");
        incomplete_ja["runtime_persona"]["character_name"] = json!("IncompleteJa");
        incomplete_ja["runtime_persona"]["summary"] = json!("Incomplete JA summary");
        incomplete_ja["scenario"] = json!("Incomplete JA scenario");
        incomplete_ja["runtime_persona"]["tags"]["expressions"] = json!({});
        let staged = import_character_card(&chars_dir, &root, &incomplete_ja.to_string()).unwrap();
        let staged_profile = load_profile(&staged.dir).unwrap();
        assert_eq!(staged_profile["her_lang"], json!("ja"));
        assert_eq!(staged_profile["needs_card_compile"], json!(true));
        assert_eq!(staged_profile["scenario"], json!(""));
        assert_eq!(staged_profile["runtime_persona"]["summary"], json!(""));
        assert!(staged_profile["user_notes"]["personality"]
            .as_str()
            .unwrap()
            .contains("Incomplete JA summary"));
        assert_eq!(staged_profile["user_notes"]["scenario"], json!("Incomplete JA scenario"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_compile_character_card_handles_concurrent_mid_compile_edit() {
        let root = temp_dir("card_compile_toctou");
        let chars_dir = root.join("data").join("characters");
        let created = create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &root,
            name: "Yuki",
            husband_address: "dear",
            primary_language: "ja",
            character_profile: "Initial notes v1",
            scenario: "Quiet vibe v1",
        })
        .unwrap();

        struct ConcurrentEditBrain {
            char_dir: PathBuf,
            calls: std::sync::atomic::AtomicUsize,
        }

        impl BrainClient for ConcurrentEditBrain {
            fn stream_turn(
                &self,
                _req: &TurnRequest,
                _cancel: &AtomicBool,
                _on_piece: &mut dyn FnMut(&str),
            ) -> std::result::Result<(), String> {
                Ok(())
            }
            fn adapter_call(&self, _req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                Ok(String::new())
            }
            fn base_call(&self, req: &TurnRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
                let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut card = sample_compiled_card_json();
                if n == 0 {
                    // Simulate user editing notes + adding bucket_stats mid-compile while v1 is in flight!
                    let mut on_disk = load_profile(&self.char_dir).unwrap();
                    on_disk["user_notes"]["personality"] = json!("Updated notes v2");
                    on_disk["bucket_stats"] = json!({"happy": 7});
                    on_disk["needs_card_compile"] = json!(true);
                    save_profile(&self.char_dir, &on_disk).unwrap();
                    card["summary"] = json!("STALE_V1_SUMMARY");
                } else {
                    // Second pass sees fresh v2 seed!
                    assert!(req.messages[1].1.contains("Updated notes v2"));
                    card["summary"] = json!("FRESH_V2_SUMMARY");
                }
                Ok(card.to_string())
            }
        }

        let brain = ConcurrentEditBrain {
            char_dir: created.dir.clone(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let cancel = AtomicBool::new(false);
        assert!(compile_character_card(&brain, &created.dir, &cancel).unwrap());
        assert_eq!(brain.calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        let final_profile = load_profile(&created.dir).unwrap();
        assert_eq!(final_profile["needs_card_compile"], json!(false));
        assert_eq!(final_profile["user_notes"]["personality"], json!("Updated notes v2"));
        assert_eq!(final_profile["bucket_stats"]["happy"], json!(7));
        assert_eq!(final_profile["runtime_persona"]["summary"], json!("FRESH_V2_SUMMARY"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
