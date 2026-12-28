use crate::privacy::PrivacyMode;
use anyhow::Context;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Fallback reference heights used only when spatial geometry requires a numeric value and the
/// user has not configured explicit heights in `wife_config.json` / `character_profile.json`.
pub const DEFAULT_USER_HEIGHT_CM: f64 = 158.0;
pub const DEFAULT_DOLL_HEIGHT_CM: f64 = 145.0;

/// Live listener head orientation streamed from mobile headphones (`CMHeadphoneMotionManager` /
/// Android `Sensor.TYPE_HEAD_TRACKER`) for lock-free consumption by PC spatial audio rendering.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ListenerHeadPose {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub updated_at_ms: u64,
}

/// Lock-free atomic container for the latest listener head pose.
pub struct SharedListenerHeadPose {
    yaw_bits: AtomicU32,
    pitch_bits: AtomicU32,
    roll_bits: AtomicU32,
    updated_at_ms: AtomicU64,
}

impl Default for SharedListenerHeadPose {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedListenerHeadPose {
    pub const fn new() -> Self {
        Self {
            yaw_bits: AtomicU32::new(0),
            pitch_bits: AtomicU32::new(0),
            roll_bits: AtomicU32::new(0),
            updated_at_ms: AtomicU64::new(0),
        }
    }

    pub fn update(&self, yaw_deg: f32, pitch_deg: f32, roll_deg: f32, updated_at_ms: u64) {
        if !yaw_deg.is_finite() || !pitch_deg.is_finite() || !roll_deg.is_finite() {
            return;
        }
        let ts = if updated_at_ms > 0 {
            updated_at_ms
        } else {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0)
        };
        self.yaw_bits.store(yaw_deg.to_bits(), Ordering::Relaxed);
        self.pitch_bits.store(pitch_deg.to_bits(), Ordering::Relaxed);
        self.roll_bits.store(roll_deg.to_bits(), Ordering::Relaxed);
        self.updated_at_ms.store(ts, Ordering::Release);
    }

    pub fn clear(&self) {
        self.updated_at_ms.store(0, Ordering::Release);
        self.yaw_bits.store(0, Ordering::Relaxed);
        self.pitch_bits.store(0, Ordering::Relaxed);
        self.roll_bits.store(0, Ordering::Relaxed);
    }

    pub fn load(&self) -> Option<ListenerHeadPose> {
        let ts = self.updated_at_ms.load(Ordering::Acquire);
        if ts == 0 {
            return None;
        }
        Some(ListenerHeadPose {
            yaw_deg: f32::from_bits(self.yaw_bits.load(Ordering::Relaxed)),
            pitch_deg: f32::from_bits(self.pitch_bits.load(Ordering::Relaxed)),
            roll_deg: f32::from_bits(self.roll_bits.load(Ordering::Relaxed)),
            updated_at_ms: ts,
        })
    }

    pub fn load_fresh(&self, now_ms: u64, max_age_ms: u64) -> Option<ListenerHeadPose> {
        let pose = self.load()?;
        if now_ms.saturating_sub(pose.updated_at_ms) <= max_age_ms {
            Some(pose)
        } else {
            None
        }
    }
}

pub fn shared_listener_head_pose() -> &'static SharedListenerHeadPose {
    static STATE: OnceLock<SharedListenerHeadPose> = OnceLock::new();
    STATE.get_or_init(SharedListenerHeadPose::new)
}

pub fn update_listener_head_pose(yaw_deg: f32, pitch_deg: f32, roll_deg: f32, updated_at_ms: u64) {
    shared_listener_head_pose().update(yaw_deg, pitch_deg, roll_deg, updated_at_ms);
}

pub fn current_listener_head_pose(max_age_ms: u64) -> Option<ListenerHeadPose> {
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    shared_listener_head_pose().load_fresh(now_ms, max_age_ms)
}

/// Maps a BCP-47 / POSIX locale tag (e.g. `"ja-JP"`, `"zh_CN.UTF-8"`, `"en-US"`) to `wife_i18n::Lang`.
pub fn lang_from_locale_tag(tag: &str) -> Option<wife_i18n::Lang> {
    let clean = tag.trim().to_ascii_lowercase();
    if clean.is_empty() || clean == "c" || clean == "posix" {
        return None;
    }
    let primary = clean
        .split(['-', '_', '.', '@'])
        .next()
        .unwrap_or_default();
    match primary {
        "zh" => Some(wife_i18n::Lang::Zh),
        "ja" => Some(wife_i18n::Lang::Ja),
        "en" => Some(wife_i18n::Lang::En),
        _ => None,
    }
}

/// Detects the initial UI display language (`his_lang`) from the OS user UI locale.
pub fn detect_os_ui_language() -> wife_i18n::Lang {
    #[cfg(windows)]
    {
        let lang_id = unsafe { windows_sys::Win32::Globalization::GetUserDefaultUILanguage() };
        match lang_id & 0x03FF {
            0x04 => return wife_i18n::Lang::Zh,
            0x11 => return wife_i18n::Lang::Ja,
            0x09 => return wife_i18n::Lang::En,
            _ => {}
        }
    }
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(var) {
            if let Some(lang) = lang_from_locale_tag(&val) {
                return lang;
            }
        }
    }
    wife_i18n::Lang::En
}

/// Cloud/API secret keys that MUST live only in `.env`, never in `wife_config.json`.
pub const SECRET_CONFIG_KEYS: &[&str] = &[
    "xai_api_key",
    "deepseek_api_key",
    "local_cognition_api_key",
    "cloud_cognition_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "gemini_api_key",
    "llm_api_key",
];

/// Retired legacy configuration keys pruned deterministically on `WifeConfig` load and save.
///
/// Includes retired R2T2 ASR keys and retired non-Japanese companion language switches
/// (`her_lang` is strictly Japanese-only after `ZONOS3-Mini` blind-listen evaluation).
pub const RETIRED_LEGACY_CONFIG_KEYS: &[&str] = &[
    "asr_r2t2",
    "asr_r2t2_enabled",
    "asr_r2t2_model_path",
    "r2t2_asr_enabled",
    "r2t2_model_path",
    "companion_language",
    "companion_lang",
    "her_lang",
    "her_language",
    "primary_companion_language",
    "zh_companion_enabled",
    "en_companion_enabled",
    "enable_zh_companion",
    "enable_en_companion",
];

/// Managed model manifest keys checked for stale or missing disk paths during config hygiene.
const MANAGED_MANIFEST_PATH_KEYS: &[&str] = &[
    "local_cognition_managed_manifest_path",
    "visual_semantic_model_manifest_path",
];

/// Reason why a configured managed path failed hygiene validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StalePathReason {
    MissingOnDisk,
}

/// Structured diagnostic for a stale or missing configured path (reported without silently
/// overwriting the user's explicit selection with a random model).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StalePathDiagnostic {
    pub key: String,
    pub configured_value: String,
    pub resolved_path: PathBuf,
    pub reason: StalePathReason,
}

/// Structured report emitted by `sanitize_legacy_config_keys` and `WifeConfig::load_with_report`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConfigHygieneReport {
    pub removed_legacy_keys: Vec<String>,
    pub stale_paths: Vec<StalePathDiagnostic>,
}

impl ConfigHygieneReport {
    pub fn is_clean(&self) -> bool {
        self.removed_legacy_keys.is_empty() && self.stale_paths.is_empty()
    }

    pub fn has_stale_local_cognition_manifest(&self) -> bool {
        self.stale_paths
            .iter()
            .any(|d| d.key == "local_cognition_managed_manifest_path")
    }
}

pub fn is_retired_legacy_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    RETIRED_LEGACY_CONFIG_KEYS.contains(&lower.as_str())
}

/// Deterministically removes retired legacy config keys from `values` and checks configured
/// managed model manifest paths against `project_root`.
///
/// Stale or missing manifest paths (such as an obsolete `v44` manifest) are reported in
/// `ConfigHygieneReport::stale_paths` WITHOUT silently mutating or replacing the user's selection.
pub fn sanitize_legacy_config_keys(
    values: &mut Map<String, Value>,
    project_root: &Path,
) -> ConfigHygieneReport {
    let mut removed_legacy_keys: Vec<String> = values
        .keys()
        .filter(|k| is_retired_legacy_key(k))
        .cloned()
        .collect();
    removed_legacy_keys.sort();
    for key in &removed_legacy_keys {
        values.remove(key);
    }

    let stale_paths = collect_stale_path_diagnostics(values, project_root);

    ConfigHygieneReport {
        removed_legacy_keys,
        stale_paths,
    }
}

fn collect_stale_path_diagnostics(
    values: &Map<String, Value>,
    project_root: &Path,
) -> Vec<StalePathDiagnostic> {
    let mut stale_paths = Vec::new();
    for &key in MANAGED_MANIFEST_PATH_KEYS {
        let Some(raw) = values.get(key).and_then(Value::as_str) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resolved = resolve_project_path(trimmed, project_root);
        if !resolved.is_file() {
            stale_paths.push(StalePathDiagnostic {
                key: key.to_string(),
                configured_value: trimmed.to_string(),
                resolved_path: resolved,
                reason: StalePathReason::MissingOnDisk,
            });
        }
    }
    stale_paths
}

/// Class B (hardware / OS / external path) configuration keys persisted in `wife_config.json`.
/// Note: Windows auto-start itself is stored directly in `HKCU\...\Run` via `crate::autostart`.
pub const CLASS_B_KEYS: &[&str] = &[
    // Device selection & volume/gain
    "audio_input_device",
    "audio_output_device",
    "tts_output_volume_percent",
    "asr_low_volume_max_gain_db",
    "bluetooth_always_listen",
    // Startup, overlay bar & livestream room
    "auto_wake",
    "spotlight_pinned",
    "bilibili_room_id",
    "ui_language",
    "theme_mode",
    "glass_idle_opacity",
    "glass_active_opacity",
    "her_text_opacity",
    "glass_blur_px",
    "glass_collapse_delay_secs",
    "avatar_size_px",
    "mouse_invisible",
    "show_inner_thought",
    "capsule_anchor_x",
    "capsule_anchor_y",
    "first_launch_completed",
    // Hotkeys
    "hotkey_toggle_mic",
    "hotkey_push_to_talk",
    "hotkey_toggle_window",
    "hotkey_type_focus",
    "hotkey_toggle_recap",
    // External paths, ports & VRAM helper process
    "active_character_profile",
    "local_cognition_managed_manifest_path",
    "visual_semantic_model_manifest_path",
    "model_search_dirs",
    "her_world_server",
    "her_world_save",
    "her_pc_browser_path",
    "her_pc_search_base",
    "her_sandbox_enabled",
    "her_sandbox_memory_mb",
    "igpu_offload_programs", "vram_mode", "cognition_execution_mode",
    "cloud_provider","cloud_base_url","cloud_model","cloud_key_env","cloud_permissions",
    "microphone_enabled","voiceprint_check","system_audio_enabled","camera",
    "heart_rate","health_sleep","motion_activity","device_state","location_enabled","disabled_addons","registered_addons",
    "mobile_enabled",
    "addon_api_port",
    // Doll body & height geometry
    "doll_carrier",
    "user_height_cm",
    "doll_height_cm",
    // E4B audio frontend, TTS CPU threads & non-secret privacy toggles
    "e4b_audio_frontend",
    "e4b_audio_threads",
    "tts_cpu_threads",
    "sees_screen", "screen_text_enabled", "system_audio_focus_only", "asr_language",
    "her_life_enabled", "her_pc", "his_pc_control", "her_sandbox_install",
    "addons_acting_allowed", "phone_messages_enabled", "window_title_redacted",
    "reply_subtitles", "voice_subtitles", "voice_confirm_before_send", "backchannels_enabled",
    "mic_recordings_enabled",
];

/// Class C (fully automatic runtime defaults, never shown on an explicit settings UI).
pub const CLASS_C_KEYS: &[&str] = &[
    "speech_system_note",
    "errand_goes_on_after_reply",
    "brain_think_when_needed",
    "brain_start_early",
    "mood_before_reply",
    "e4b_mic_tone",
    "e4b_mic_wait_ms",
    "go_on_after_pause",
    "asr_unsure_below",
    "away_minutes",
    "greet_after_hours",
    "his_works_grow",
    "her_own_feelings",
    "listen_feelings_base",
    "visual_describe_interval_seconds",
];

pub fn default_config_map() -> Map<String, Value> {
    let mut map = Map::new();
    let entries: &[(&str, Value)] = &[
        // Class B: hardware, devices, volume, hotkeys, external paths (autostart uses registry).
        ("audio_input_device", json!("")),
        ("audio_output_device", json!("")),
        ("tts_output_volume_percent", json!(100)),
        ("asr_low_volume_max_gain_db", json!(24)),
        ("bluetooth_always_listen", json!(false)),
        ("auto_wake", json!(false)),
        ("spotlight_pinned", json!(false)),
        ("bilibili_room_id", json!("")),
        ("ui_language", json!(detect_os_ui_language().code())),
        ("theme_mode", json!("system")),
        ("glass_idle_opacity", json!(0.46)),
        ("glass_active_opacity", json!(0.94)),
        ("her_text_opacity", json!(1.0)),
        ("glass_blur_px", json!(24)),
        ("glass_collapse_delay_secs", json!(10)),
        ("avatar_size_px", json!(56)),
        ("mouse_invisible", json!(true)),
        ("show_inner_thought", json!(true)),
        ("first_launch_completed", json!(false)),
        ("hotkey_toggle_mic", json!("")),
        ("hotkey_push_to_talk", json!("")),
        ("hotkey_toggle_window", json!("rctrl")),
        ("hotkey_type_focus", json!("alt+space")),
        ("hotkey_toggle_recap", json!("alt+r")),
        ("active_character_profile", json!("data/characters/Wife/character_profile.json")),
        ("local_cognition_managed_manifest_path", json!("")),
        ("visual_semantic_model_manifest_path", json!("")),
        ("model_search_dirs", json!([])),
        ("her_world_server", json!("")),
        ("her_world_save", json!("")),
        ("her_sandbox_enabled", json!(false)),
        ("igpu_offload_programs", json!([])),
        ("vram_mode", json!("auto")),
        ("mobile_enabled", json!(true)),
        ("location_enabled", json!(true)),
        ("addon_api_port", json!(18765)),
        ("doll_carrier", json!(false)),
        ("user_height_cm", Value::Null),
        ("doll_height_cm", Value::Null),
        // Class C: automatic built-in defaults (not exposed in settings UI).
        ("cognition_execution_mode", json!("local_first")),
        ("speech_system_note", json!("")),
        ("errand_goes_on_after_reply", json!(true)),
        ("brain_think_when_needed", json!(true)),
        ("brain_start_early", json!(true)),
        ("mood_before_reply", json!(true)),
        ("e4b_audio_frontend", json!(true)),
        ("e4b_audio_threads", json!(8)),
        ("tts_cpu_threads", Value::Null),
        ("e4b_mic_tone", json!(true)),
        ("e4b_mic_wait_ms", json!(0)),
        ("go_on_after_pause", json!(false)),
        ("asr_unsure_below", Value::Null),
        ("away_minutes", json!(30)),
        ("greet_after_hours", json!(6)),
        ("her_life_enabled", json!(true)),
        ("his_works_grow", json!(true)),
        ("her_own_feelings", json!(true)),
        ("listen_feelings_base", json!(true)),
        ("visual_describe_interval_seconds", json!(30.0)),
    ];
    for (k, v) in entries {
        map.insert((*k).to_string(), v.clone());
    }
    map
}

pub fn read_dotenv_file(env_file: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(env_file) else {
        return out;
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            if key.is_empty() {
                continue;
            }
            let val = v.trim().trim_matches('"').trim_matches('\'');
            out.insert(key.to_string(), val.to_string());
        }
    }
    out
}

pub fn read_dotenv(project_root: &Path) -> BTreeMap<String, String> {
    read_dotenv_file(&project_root.join(".env"))
}

pub fn load_dotenv(project_root: &Path) {
    for (key, val) in read_dotenv(project_root) {
        if std::env::var_os(&key).is_none() {
            std::env::set_var(key, val);
        }
    }
}

/// Atomically upsert `KEY=VALUE` entries into `.env` (preserving comments and unrelated lines).
/// Used exclusively for cloud API keys; secrets must never be written into `wife_config.json`.
pub fn update_dotenv_file(
    env_file: &Path,
    values: &BTreeMap<String, String>,
) -> anyhow::Result<()> {
    for (key, value) in values {
        let k = key.trim();
        if k.is_empty() || k.contains('=') || k.contains('\n') || k.contains('\r') {
            anyhow::bail!("{}", wife_i18n::his().fmt_error_env_invalid_key(key));
        }
        if value.contains('\n') || value.contains('\r') {
            anyhow::bail!("{}", wife_i18n::his().fmt_error_env_newline(key));
        }
    }
    let existing = std::fs::read_to_string(env_file).unwrap_or_default();
    let mut lines: Vec<String> = existing
        .lines()
        .filter(|line| {
            let key = line.split_once('=').map(|(k, _)| k.trim()).unwrap_or("");
            !values.contains_key(key)
        })
        .map(str::to_string)
        .collect();
    for (key, value) in values {
        lines.push(format!("{}={}", key.trim(), value));
    }
    let body = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    write_text_atomic(env_file, &body)
}

/// Atomically upsert `KEY=VALUE` entries into `<project_root>/.env` and refresh process env.
pub fn update_dotenv(
    project_root: &Path,
    values: &BTreeMap<String, String>,
) -> anyhow::Result<()> {
    update_dotenv_file(&project_root.join(".env"), values)?;
    for (key, value) in values {
        std::env::set_var(key.trim(), value);
    }
    Ok(())
}

/// Atomically remove specified keys from `.env` (preserving comments and other entries).
pub fn remove_dotenv_keys(project_root: &Path, keys: &[&str]) -> anyhow::Result<()> {
    let env_file = project_root.join(".env");
    if !env_file.exists() {
        return Ok(());
    }
    let remove_set: HashSet<&str> = keys.iter().copied().collect();
    let existing = std::fs::read_to_string(&env_file)?;
    let lines: Vec<&str> = existing
        .lines()
        .filter(|line| {
            let key = line.split_once('=').map(|(k, _)| k.trim()).unwrap_or("");
            !remove_set.contains(key)
        })
        .collect();
    let body = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    write_text_atomic(&env_file, &body)?;
    for &k in keys {
        std::env::remove_var(k);
    }
    Ok(())
}

pub fn is_secret_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SECRET_CONFIG_KEYS.contains(&lower.as_str()) || lower.ends_with("_api_key")
}

pub fn resolve_project_path(value: impl AsRef<Path>, project_root: &Path) -> PathBuf {
    let p = value.as_ref();
    if p.is_absolute() {
        std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
    } else {
        let joined = project_root.join(p);
        std::fs::canonicalize(&joined).unwrap_or(joined)
    }
}

fn rel_path_posix(target: &Path, base: &Path) -> Option<String> {
    let target_comps: Vec<Component<'_>> = target.components().collect();
    let base_comps: Vec<Component<'_>> = base.components().collect();
    if target_comps.first() != base_comps.first() {
        return None;
    }
    let mut common = 0usize;
    while common < target_comps.len()
        && common < base_comps.len()
        && target_comps[common] == base_comps[common]
    {
        common += 1;
    }
    let mut parts = Vec::new();
    for _ in common..base_comps.len() {
        parts.push("..".to_string());
    }
    for comp in &target_comps[common..] {
        parts.push(comp.as_os_str().to_string_lossy().into_owned());
    }
    if parts.is_empty() {
        Some(".".to_string())
    } else {
        Some(parts.join("/"))
    }
}

pub fn portable_project_path(value: impl AsRef<Path>, project_root: &Path) -> String {
    let p = value.as_ref();
    if !p.is_absolute() {
        return p.to_string_lossy().replace('\\', "/");
    }
    let root = std::fs::canonicalize(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    let real = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let in_root = real.starts_with(&root);
    let in_sibling = root
        .parent()
        .filter(|parent| parent.parent().is_some())
        .map(|parent| real.starts_with(parent))
        .unwrap_or(false);
    if in_root || in_sibling {
        if let Some(rel) = rel_path_posix(&real, &root) {
            return rel;
        }
    }
    p.to_string_lossy().into_owned()
}

fn is_windows_abs(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
}

pub fn portable_settings(values: &Map<String, Value>, project_root: &Path) -> Map<String, Value> {
    fn conv(v: &Value, root: &Path) -> Value {
        match v {
            Value::String(s) if is_windows_abs(s) => Value::String(portable_project_path(s, root)),
            Value::Array(arr) => Value::Array(arr.iter().map(|i| conv(i, root)).collect()),
            other => other.clone(),
        }
    }
    values.iter().map(|(k, v)| (k.clone(), conv(v, project_root))).collect()
}

pub fn write_text_atomic(path: &Path, text: &str) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{}.{}.{}.tmp", name, std::process::id(), seq));
    if let Err(e) = std::fs::write(&tmp, text.as_bytes()) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("failed writing temp file {}", tmp.display()));
    }
    // Serialize atomic commit phase on Windows to avoid ERROR_ACCESS_DENIED races.
    #[cfg(windows)]
    static REPLACE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    #[cfg(windows)]
    let _guard = REPLACE.lock().unwrap_or_else(|e| e.into_inner());
    let mut delay = 2;
    loop {
        match std::fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) if cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32 | 33)) && delay <= 64 => {
                std::thread::sleep(std::time::Duration::from_millis(delay));
                delay *= 2;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                return Err(e).with_context(|| format!("failed replacing {}", path.display()));
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct WifeConfig {
    pub project_root: PathBuf,
    pub data_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub config_file: PathBuf,
    pub values: Map<String, Value>,
}

impl WifeConfig {
    pub fn load(project_root: &Path, config_override: Option<&Path>) -> Self {
        let (cfg, _report) = Self::load_with_report(project_root, config_override);
        cfg
    }

    /// Loads `wife_config.json`, applies deterministic legacy-key hygiene via
    /// `sanitize_legacy_config_keys`, and returns both the config and its structured hygiene report.
    pub fn load_with_report(
        project_root: &Path,
        config_override: Option<&Path>,
    ) -> (Self, ConfigHygieneReport) {
        load_dotenv(project_root);
        let home = crate::home::AppHome::from_root(project_root);
        let data_dir = home.data_dir();
        let logs_dir = home.logs_dir();
        let _ = std::fs::create_dir_all(&logs_dir);
        let _ = std::fs::create_dir_all(home.config_dir());
        let config_file = config_override
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| home.config_file());

        let mut values = default_config_map();
        if let Ok(bytes) = std::fs::read(&config_file) {
            let text = String::from_utf8_lossy(&bytes);
            let clean = text.strip_prefix(crate::text::BOM).unwrap_or(&text);
            // Preserve unknown non-retired keys verbatim atop defaults; retired legacy keys are
            // deterministically pruned immediately below.
            if let Ok(Value::Object(loaded)) = serde_json::from_str::<Value>(clean) {
                for (k, v) in portable_settings(&loaded, project_root) {
                    values.insert(k, v);
                }
            }
        }

        let report = sanitize_legacy_config_keys(&mut values, project_root);
        if !report.removed_legacy_keys.is_empty() {
            tracing::info!(
                removed_keys = ?report.removed_legacy_keys,
                "pruned retired legacy keys from wife_config"
            );
        }
        for stale in &report.stale_paths {
            tracing::warn!(
                key = %stale.key,
                configured = %stale.configured_value,
                resolved = %stale.resolved_path.display(),
                "configured managed manifest path does not exist on disk"
            );
        }

        let cfg = Self {
            project_root: project_root.to_path_buf(),
            data_dir,
            logs_dir,
            config_file,
            values,
        };
        (cfg, report)
    }

    /// Computes a read-only hygiene report for the currently loaded configuration values.
    pub fn hygiene_report(&self) -> ConfigHygieneReport {
        let mut removed_legacy_keys: Vec<String> = self
            .values
            .keys()
            .filter(|k| is_retired_legacy_key(k))
            .cloned()
            .collect();
        removed_legacy_keys.sort();
        ConfigHygieneReport {
            removed_legacy_keys,
            stale_paths: collect_stale_path_diagnostics(&self.values, &self.project_root),
        }
    }

    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        self.values.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
    }

    pub fn get_str(&self, key: &str) -> &str {
        self.values.get(key).and_then(|v| v.as_str()).unwrap_or("")
    }

    /// UI display language (`his_lang`): `"zh"`, `"ja"`, or `"en"`, defaulting to OS UI locale.
    /// Completely isolated from each character's `her_lang`.
    pub fn ui_language(&self) -> wife_i18n::Lang {
        wife_i18n::Lang::try_from_code(self.get_str("ui_language"))
            .unwrap_or_else(detect_os_ui_language)
    }

    /// Additional read-only model root directories configured in `config/wife_config.json`.
    pub fn model_search_dirs(&self) -> Vec<PathBuf> {
        self.get_string_list("model_search_dirs")
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .map(|s| resolve_project_path(s.trim(), &self.project_root))
            .collect()
    }

    pub fn set_ui_language(&mut self, lang: wife_i18n::Lang) {
        self.values.insert("ui_language".into(), json!(lang.code()));
    }

    /// VRAM mode: `"auto"` (default), `"full"` (max VRAM), or `"low"` (game coexistence).
    /// Unrecognized values fall back to `"auto"`.
    pub fn vram_mode(&self) -> &'static str {
        match self.get_str("vram_mode").trim().to_ascii_lowercase().as_str() {
            "low" => "low",
            "full" => "full",
            _ => "auto",
        }
    }

    pub fn get_f64(&self, key: &str, default: f64) -> f64 {
        self.values.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
    }

    pub fn get_u64(&self, key: &str, default: u64) -> u64 {
        self.values.get(key).and_then(|v| v.as_u64()).unwrap_or(default)
    }

    pub fn get_string_list(&self, key: &str) -> Vec<String> {
        self.values
            .get(key)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Cloud redaction toggle: applies only in `full_cloud` mode (defaults to true).
    pub fn privacy_mode(&self) -> PrivacyMode {
        if self.get_str("cognition_execution_mode") != "full_cloud" {
            return PrivacyMode::NoPrivacy;
        }
        let redact = self
            .values
            .get("cloud_permissions")
            .and_then(|p| p.get("redact"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if redact {
            PrivacyMode::ConditionalPrivacy
        } else {
            PrivacyMode::NoPrivacy
        }
    }

    /// Conditional redaction level is fixed at maximum.
    pub fn redaction_level(&self) -> &'static str {
        "maximum"
    }

    pub fn resolve_optional_path(&self, key: &str) -> Option<PathBuf> {
        let raw = self.get_str(key).trim();
        if raw.is_empty() {
            return None;
        }
        let p = resolve_project_path(raw, &self.project_root);
        p.exists().then_some(p)
    }

    /// Explicitly configured user height (cm), or `None` when not set by the user.
    pub fn configured_user_height_cm(&self) -> Option<f64> {
        self.values
            .get("user_height_cm")
            .and_then(|v| v.as_f64())
            .filter(|h| h.is_finite() && *h > 0.0)
    }

    pub fn user_height_cm(&self) -> f64 {
        self.configured_user_height_cm()
            .unwrap_or(DEFAULT_USER_HEIGHT_CM)
    }

    /// Explicitly configured doll height (cm) from `character_profile.json` or global config,
    /// returning `None` when neither is configured.
    pub fn configured_doll_height_cm(&self, character_profile: Option<&Value>) -> Option<f64> {
        if let Some(h) = character_profile.and_then(character_doll_height_cm) {
            return Some(h);
        }
        if character_profile.is_none() {
            if let Some(profile_path) = self.resolve_optional_path("active_character_profile") {
                if let Ok(bytes) = std::fs::read(&profile_path) {
                    let text = String::from_utf8_lossy(&bytes);
                    let clean = text.strip_prefix(crate::text::BOM).unwrap_or(&text);
                    if let Ok(val) = serde_json::from_str::<Value>(clean) {
                        if let Some(h) = character_doll_height_cm(&val) {
                            return Some(h);
                        }
                    }
                }
            }
        }
        self.values
            .get("doll_height_cm")
            .and_then(|v| v.as_f64())
            .filter(|h| h.is_finite() && *h > 0.0)
    }

    /// Returns effective doll height (cm): optional `character_profile.json` `"doll_height_cm"`
    /// overrides the global `doll_height_cm`.
    pub fn doll_height_cm(&self, character_profile: Option<&Value>) -> f64 {
        self.configured_doll_height_cm(character_profile)
            .unwrap_or(DEFAULT_DOLL_HEIGHT_CM)
    }

    /// Atomically persist `self.values` to `self.config_file`:
    /// preserves existing non-secret keys already on disk (such as `cognition_execution_mode`,
    /// `cloud_permissions`, `e4b_*`), updates all `CLASS_B_KEYS` from `self.values`, strips all
    /// API keys, and refuses to overwrite an existing corrupted JSON file.
    pub fn save(&self) -> anyhow::Result<()> {
        let mut sanitized = Map::new();
        if self.config_file.exists() {
            let bytes = std::fs::read(&self.config_file)?;
            let text = String::from_utf8_lossy(&bytes);
            let clean = text.strip_prefix(crate::text::BOM).unwrap_or(&text);
            let existing = serde_json::from_str::<Value>(clean).map_err(|e| {
                anyhow::anyhow!(
                    "{}",
                    wife_i18n::his().fmt_error_config_corrupt(
                        &self.config_file.display().to_string(),
                        &e.to_string(),
                    )
                )
            })?;
            let Some(obj) = existing.as_object() else {
                anyhow::bail!(
                    "{}",
                    wife_i18n::his()
                        .fmt_error_config_not_object(&self.config_file.display().to_string())
                );
            };
            for (k, v) in obj {
                if !is_secret_key(k) && !is_retired_legacy_key(k) {
                    let next_val = self.values.get(k).cloned().unwrap_or_else(|| v.clone());
                    sanitized.insert(k.clone(), next_val);
                }
            }
        }
        for (k, v) in &self.values {
            if CLASS_B_KEYS.contains(&k.as_str()) && !is_secret_key(k) {
                sanitized.insert(k.clone(), v.clone());
            }
        }
        let portable = portable_settings(&sanitized, &self.project_root);
        let json_text = serde_json::to_string_pretty(&Value::Object(portable))?;
        write_text_atomic(&self.config_file, &json_text)
    }
}

/// Extract an optional positive `doll_height_cm` override from a `character_profile.json` value.
pub fn character_doll_height_cm(profile: &Value) -> Option<f64> {
    profile
        .get("doll_height_cm")
        .and_then(|v| v.as_f64())
        .filter(|h| h.is_finite() && *h > 0.0)
}

/// Resolve effective doll height (cm): per-character `doll_height_cm` overrides the global value.
pub fn effective_doll_height_cm(profile: Option<&Value>, global_doll_height_cm: f64) -> f64 {
    profile
        .and_then(character_doll_height_cm)
        .unwrap_or_else(|| {
            if global_doll_height_cm.is_finite() && global_doll_height_cm > 0.0 {
                global_doll_height_cm
            } else {
                DEFAULT_DOLL_HEIGHT_CM
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_core_cfg_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_dotenv_atomic_roundtrip_and_validation() {
        let dir = temp_dir("dotenv");
        let env_path = dir.join(".env");
        write_text_atomic(&env_path, "# Cloud keys\nEXISTING_KEY=keep_me\n").unwrap();

        let mut updates = BTreeMap::new();
        updates.insert("CLOUD_API_KEY".to_string(), "sk-test-123".to_string());
        update_dotenv_file(&env_path, &updates).unwrap();

        let parsed = read_dotenv(&dir);
        assert_eq!(parsed.get("EXISTING_KEY").map(String::as_str), Some("keep_me"));
        assert_eq!(parsed.get("CLOUD_API_KEY").map(String::as_str), Some("sk-test-123"));

        // Overwrite existing key atomically while preserving comments
        let mut updates2 = BTreeMap::new();
        updates2.insert("CLOUD_API_KEY".to_string(), "sk-updated-456".to_string());
        update_dotenv_file(&env_path, &updates2).unwrap();
        let raw = std::fs::read_to_string(&env_path).unwrap();
        assert!(raw.contains("# Cloud keys"));
        assert_eq!(
            read_dotenv(&dir).get("CLOUD_API_KEY").map(String::as_str),
            Some("sk-updated-456")
        );

        // Rejects newlines in values
        let mut bad = BTreeMap::new();
        bad.insert("BAD_KEY".to_string(), "line1\nline2".to_string());
        assert!(update_dotenv_file(&env_path, &bad).is_err());

        // Remove key
        remove_dotenv_keys(&dir, &["CLOUD_API_KEY"]).unwrap();
        assert!(!read_dotenv(&dir).contains_key("CLOUD_API_KEY"));
        assert!(read_dotenv(&dir).contains_key("EXISTING_KEY"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_config_strips_secrets_and_guards_corrupt_json() {
        let dir = temp_dir("save");
        let cfg_path = dir.join("config").join("wife_config.json");
        let mut cfg = WifeConfig::load(&dir, None);
        assert_eq!(cfg.config_file, cfg_path);
        assert_eq!(cfg.logs_dir, dir.join("logs"));
        assert!(cfg.logs_dir.is_dir());
        assert!(dir.join("config").is_dir());
        cfg.values.insert("xai_api_key".into(), json!("secret-should-not-persist"));
        cfg.values.insert("custom_api_key".into(), json!("secret-2"));
        cfg.values.insert("tts_output_volume_percent".into(), json!(80));
        cfg.save().unwrap();

        let saved_text = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(!saved_text.contains("secret-should-not-persist"));
        assert!(!saved_text.contains("secret-2"));
        assert!(saved_text.contains("\"tts_output_volume_percent\": 80"));

        // Corrupt JSON is not overwritten
        for invalid in ["{ broken json", "[]", "null"] {
            std::fs::write(&cfg_path, invalid).unwrap();
            assert!(cfg.save().is_err());
            assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), invalid);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_only_persists_class_b_and_defaults_rctrl() {
        let dir = temp_dir("class_b_only");
        let cfg_path = dir.join("config").join("wife_config.json");
        // Seed disk config with valid cloud/E4B entries and secrets; save() strips only secrets.
        std::fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        std::fs::write(
            &cfg_path,
            serde_json::to_string_pretty(&json!({
                "cognition_execution_mode": "full_cloud",
                "cloud_permissions": {"redact": true},
                "e4b_audio_frontend": true,
                "e4b_audio_threads": 6,
                "xai_api_key": "sk-must-be-stripped",
                "auto_wake": true,
                "spotlight_pinned": true,
                "bilibili_room_id": "22637261"
            }))
            .unwrap(),
        )
        .unwrap();

        let mut cfg = WifeConfig::load(&dir, Some(&cfg_path));
        assert_eq!(cfg.get_str("hotkey_toggle_window"), "rctrl");
        assert!(cfg.get_bool("auto_wake", false));
        assert!(cfg.get_bool("spotlight_pinned", false));
        assert_eq!(cfg.get_str("bilibili_room_id"), "22637261");

        // Updating Class B hardware keys must not wipe existing cloud/privacy/E4B entries.
        cfg.values.insert("tts_output_volume_percent".into(), json!(75));
        cfg.save().unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let obj = saved.as_object().unwrap();

        assert_eq!(obj.get("auto_wake"), Some(&json!(true)));
        assert_eq!(obj.get("spotlight_pinned"), Some(&json!(true)));
        assert_eq!(obj.get("bilibili_room_id"), Some(&json!("22637261")));
        assert_eq!(obj.get("hotkey_toggle_window"), Some(&json!("rctrl")));
        assert_eq!(obj.get("tts_output_volume_percent"), Some(&json!(75)));
        // Existing non-secret valid config entries must remain intact.
        assert_eq!(obj.get("cognition_execution_mode"), Some(&json!("full_cloud")));
        assert_eq!(obj.get("cloud_permissions"), Some(&json!({"redact": true})));
        assert_eq!(obj.get("e4b_audio_frontend"), Some(&json!(true)));
        assert_eq!(obj.get("e4b_audio_threads"), Some(&json!(6)));
        // Secrets and untouched non-B defaults must not be persisted.
        assert!(!obj.contains_key("xai_api_key"));
        assert!(!obj.contains_key("away_minutes"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_e4b_audio_frontend_defaults_and_override() {
        let dir = temp_dir("e4b_defaults");
        let cfg_path = dir.join("config").join("wife_config.json");
        let cfg = WifeConfig::load(&dir, Some(&cfg_path));
        assert!(cfg.get_bool("e4b_audio_frontend", false));
        assert_eq!(cfg.get_u64("e4b_audio_threads", 0), 8);
        assert!(cfg.get_bool("e4b_mic_tone", false));
        assert_eq!(cfg.get_u64("e4b_mic_wait_ms", 99), 0);

        std::fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        std::fs::write(
            &cfg_path,
            serde_json::to_string_pretty(&json!({
                "e4b_audio_frontend": false,
                "e4b_audio_threads": 6,
                "e4b_mic_tone": true,
                "e4b_mic_wait_ms": 50
            }))
            .unwrap(),
        )
        .unwrap();
        let loaded = WifeConfig::load(&dir, Some(&cfg_path));
        assert!(!loaded.get_bool("e4b_audio_frontend", true));
        assert_eq!(loaded.get_u64("e4b_audio_threads", 8), 6);
        assert!(loaded.get_bool("e4b_mic_tone", false));
        assert_eq!(loaded.get_u64("e4b_mic_wait_ms", 0), 50);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_write_text_atomic_multithreaded_no_temp_collision() {
        let dir = temp_dir("mt_atomic");
        let target = dir.join("wife_config.json");
        let handles: Vec<_> = (0..8)
            .map(|tid| {
                let p = target.clone();
                std::thread::spawn(move || {
                    for i in 0..10 {
                        write_text_atomic(&p, &format!("{{\"t\":{tid},\"i\":{i}}}")).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let content = std::fs::read_to_string(&target).unwrap();
        let parsed: Value = serde_json::from_str(&content).unwrap();
        assert!(parsed.is_object());
        // No leftover .tmp files
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_height_config_defaults_and_character_profile_override() {
        assert!(CLASS_B_KEYS.contains(&"user_height_cm"));
        assert!(CLASS_B_KEYS.contains(&"doll_height_cm"));
        let defaults = default_config_map();
        assert_eq!(defaults.get("user_height_cm"), Some(&Value::Null));
        assert_eq!(defaults.get("doll_height_cm"), Some(&Value::Null));

        let dir = temp_dir("doll_height_override");
        let cfg_path = dir.join("config").join("wife_config.json");
        let profile_path = dir.join("data").join("characters").join("Sakura").join("character_profile.json");
        std::fs::create_dir_all(profile_path.parent().unwrap()).unwrap();
        std::fs::write(&profile_path, r#"{"name":"Sakura","doll_height_cm":154.0}"#).unwrap();

        let mut cfg = WifeConfig::load(&dir, Some(&cfg_path));
        assert_eq!(cfg.configured_user_height_cm(), None);
        assert_eq!(cfg.configured_doll_height_cm(None), None);
        assert_eq!(cfg.user_height_cm(), DEFAULT_USER_HEIGHT_CM);
        assert_eq!(cfg.doll_height_cm(None), DEFAULT_DOLL_HEIGHT_CM);
        assert_eq!(cfg.configured_doll_height_cm(Some(&json!({"doll_height_cm": 152.5}))), Some(152.5));
        assert_eq!(cfg.doll_height_cm(Some(&json!({"doll_height_cm": 152.5}))), 152.5);

        cfg.values.insert("user_height_cm".into(), json!(175.0));
        assert_eq!(cfg.configured_user_height_cm(), Some(175.0));
        assert_eq!(cfg.user_height_cm(), 175.0);

        cfg.values.insert(
            "active_character_profile".into(),
            json!("data/characters/Sakura/character_profile.json"),
        );
        assert_eq!(cfg.configured_doll_height_cm(None), Some(154.0));
        assert_eq!(cfg.doll_height_cm(None), 154.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_shared_listener_head_pose_lock_free_roundtrip() {
        let store = SharedListenerHeadPose::new();
        assert_eq!(store.load(), None);
        store.update(22.5, -4.0, 1.25, 10_000);
        let p = store.load().expect("head pose");
        assert_eq!(p.yaw_deg, 22.5);
        assert_eq!(p.pitch_deg, -4.0);
        assert_eq!(p.roll_deg, 1.25);
        assert_eq!(p.updated_at_ms, 10_000);
        assert!(store.load_fresh(10_200, 500).is_some());
        assert!(store.load_fresh(11_000, 500).is_none());
        store.clear();
        assert_eq!(store.load(), None);
    }

    #[test]
    fn test_locale_tag_mapping() {
        assert_eq!(lang_from_locale_tag("zh-CN"), Some(wife_i18n::Lang::Zh));
        assert_eq!(lang_from_locale_tag("ja_JP.UTF-8"), Some(wife_i18n::Lang::Ja));
        assert_eq!(lang_from_locale_tag("en-US"), Some(wife_i18n::Lang::En));
        assert_eq!(lang_from_locale_tag("C"), None);
    }

    #[test]
    fn test_fresh_save_persists_doll_carrier_and_e4b_switches() {
        assert!(CLASS_B_KEYS.contains(&"doll_carrier"));
        assert!(CLASS_B_KEYS.contains(&"e4b_audio_frontend"));
        assert!(CLASS_B_KEYS.contains(&"e4b_audio_threads"));
        assert!(CLASS_B_KEYS.contains(&"cloud_permissions"));
        assert_eq!(default_config_map().get("doll_carrier"), Some(&json!(false)));

        let dir = temp_dir("fresh_save_class_b");
        let cfg_path = dir.join("config").join("wife_config.json");
        assert!(!cfg_path.exists());

        let mut cfg = WifeConfig::load(&dir, Some(&cfg_path));
        assert!(!cfg.get_bool("doll_carrier", true));
        assert!(!cfg.get_bool("her_sandbox_enabled", true));
        cfg.values.insert("her_sandbox_enabled".into(), json!(true));
        cfg.values.insert("mic_recordings_enabled".into(), json!(false));
        cfg.values.insert("doll_carrier".into(), json!(true));
        cfg.values.insert("e4b_audio_frontend".into(), json!(false));
        cfg.values.insert("e4b_audio_threads".into(), json!(4));
        cfg.values
            .insert("cloud_permissions".into(), json!({"redact": false}));
        cfg.save().unwrap();

        let mut reloaded = WifeConfig::load(&dir, Some(&cfg_path));
        assert!(reloaded.get_bool("her_sandbox_enabled", false));
        assert!(!reloaded.get_bool("mic_recordings_enabled", true));
        assert!(reloaded.get_bool("doll_carrier", false));
        assert!(!reloaded.get_bool("e4b_audio_frontend", true));
        assert_eq!(reloaded.get_u64("e4b_audio_threads", 8), 4);
        assert_eq!(reloaded.values.get("cloud_permissions"), Some(&json!({"redact": false})));
        reloaded.values.insert("her_sandbox_enabled".into(), json!(false));
        reloaded.save().unwrap();
        assert!(!WifeConfig::load(&dir, Some(&cfg_path)).get_bool("her_sandbox_enabled", true));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_vram_mode_default_and_explicit() {
        assert!(CLASS_B_KEYS.contains(&"vram_mode"));
        assert_eq!(default_config_map().get("vram_mode"), Some(&json!("auto")));

        let dir = temp_dir("vram_mode");
        let cfg_path = dir.join("config").join("wife_config.json");
        std::fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();

        // Default mode is auto.
        let fresh = WifeConfig::load(&dir, Some(&cfg_path));
        assert_eq!(fresh.vram_mode(), "auto");

        // Explicit values take effect; unknown values fall back to auto.
        for (raw, expected) in [("low", "low"), ("full", "full"), ("auto", "auto"), ("bogus", "auto")] {
            std::fs::write(&cfg_path, format!(r#"{{"vram_mode": "{raw}"}}"#)).unwrap();
            assert_eq!(WifeConfig::load(&dir, Some(&cfg_path)).vram_mode(), expected);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_privacy_mode_follows_cloud_permissions_only() {
        let dir = temp_dir("privacy_mode");
        let cfg_path = dir.join("config").join("wife_config.json");
        let mut cfg = WifeConfig::load(&dir, Some(&cfg_path));

        // Non-full_cloud: no redaction.
        assert_eq!(cfg.privacy_mode(), PrivacyMode::NoPrivacy);

        // full_cloud without partition table: default conditional redaction.
        cfg.values.insert("cognition_execution_mode".into(), json!("full_cloud"));
        assert_eq!(cfg.privacy_mode(), PrivacyMode::ConditionalPrivacy);

        // Partition redact flag controls redaction.
        cfg.values.insert("cloud_permissions".into(), json!({"redact": false}));
        assert_eq!(cfg.privacy_mode(), PrivacyMode::NoPrivacy);
        cfg.values.insert("cloud_permissions".into(), json!({"redact": true}));
        assert_eq!(cfg.privacy_mode(), PrivacyMode::ConditionalPrivacy);
        assert_eq!(cfg.redaction_level(), "maximum");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_unknown_keys_are_kept_verbatim_on_load() {
        let dir = temp_dir("unknown_keys");
        let cfg_path = dir.join("config").join("wife_config.json");
        std::fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();
        std::fs::write(&cfg_path, r#"{"some_unknown_key": 7, "auto_wake": true}"#).unwrap();

        let loaded = WifeConfig::load(&dir, Some(&cfg_path));
        assert_eq!(loaded.values.get("some_unknown_key"), Some(&json!(7)));
        assert!(loaded.get_bool("auto_wake", false));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sanitize_legacy_config_keys_prunes_retired_and_flags_stale_manifest() {
        let dir = temp_dir("config_hygiene");
        let cfg_path = dir.join("config").join("wife_config.json");
        std::fs::create_dir_all(cfg_path.parent().unwrap()).unwrap();

        let obsolete_manifest = "models/brains/v44_obsolete/manifest.json";
        std::fs::write(
            &cfg_path,
            serde_json::to_string_pretty(&json!({
                "asr_r2t2": true,
                "asr_r2t2_model_path": "models/asr/r2t2.onnx",
                "zh_companion_enabled": true,
                "en_companion_enabled": true,
                "companion_language": "zh",
                "local_cognition_managed_manifest_path": obsolete_manifest,
                "auto_wake": true,
                "custom_user_extension_key": "keep"
            }))
            .unwrap(),
        )
        .unwrap();

        let (cfg, report) = WifeConfig::load_with_report(&dir, Some(&cfg_path));
        assert!(!report.is_clean());
        assert_eq!(
            report.removed_legacy_keys,
            vec![
                "asr_r2t2".to_string(),
                "asr_r2t2_model_path".to_string(),
                "companion_language".to_string(),
                "en_companion_enabled".to_string(),
                "zh_companion_enabled".to_string(),
            ]
        );
        // Retired keys are pruned from loaded values, while custom & valid keys survive.
        assert!(!cfg.values.contains_key("asr_r2t2"));
        assert!(!cfg.values.contains_key("zh_companion_enabled"));
        assert!(!cfg.values.contains_key("en_companion_enabled"));
        assert!(!cfg.values.contains_key("companion_language"));
        assert_eq!(cfg.values.get("custom_user_extension_key"), Some(&json!("keep")));
        assert!(cfg.get_bool("auto_wake", false));

        // Stale v44 manifest is flagged cleanly WITHOUT silently overwriting user choice.
        assert!(report.has_stale_local_cognition_manifest());
        assert_eq!(report.stale_paths.len(), 1);
        assert_eq!(
            report.stale_paths[0].key,
            "local_cognition_managed_manifest_path"
        );
        assert_eq!(report.stale_paths[0].configured_value, obsolete_manifest);
        assert_eq!(report.stale_paths[0].reason, StalePathReason::MissingOnDisk);
        assert_eq!(
            cfg.get_str("local_cognition_managed_manifest_path"),
            obsolete_manifest
        );

        // Saving persists cleaned config with retired keys removed from disk too.
        cfg.save().unwrap();
        let on_disk: Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        let disk_obj = on_disk.as_object().unwrap();
        assert!(!disk_obj.contains_key("asr_r2t2"));
        assert!(!disk_obj.contains_key("zh_companion_enabled"));
        assert_eq!(
            disk_obj.get("local_cognition_managed_manifest_path"),
            Some(&json!(obsolete_manifest))
        );

        // A directory at the manifest path must STILL be flagged as stale (not a regular file).
        let dir_as_manifest = dir.join("models/brains/v44_dir_only");
        std::fs::create_dir_all(&dir_as_manifest).unwrap();
        let mut dir_cfg_values = cfg.values.clone();
        dir_cfg_values.insert(
            "local_cognition_managed_manifest_path".into(),
            json!("models/brains/v44_dir_only"),
        );
        let dir_report = sanitize_legacy_config_keys(&mut dir_cfg_values, &dir);
        assert!(dir_report.has_stale_local_cognition_manifest());

        // Once the manifest file exists on disk, hygiene report becomes clean.
        let real_manifest = dir.join(obsolete_manifest);
        std::fs::create_dir_all(real_manifest.parent().unwrap()).unwrap();
        std::fs::write(&real_manifest, "{}").unwrap();
        let (reloaded, clean_report) = WifeConfig::load_with_report(&dir, Some(&cfg_path));
        assert!(clean_report.is_clean());
        assert!(!clean_report.has_stale_local_cognition_manifest());
        assert!(reloaded.hygiene_report().is_clean());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
