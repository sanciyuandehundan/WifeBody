//! Brain shelf discovery (`AppHome::models_brains_dir()` + `WIFE_EXTRA_MODEL_DIRS` + `model_search_dirs`),
//! native `.w4m` manifest parsing, contract validation, and SHA-256 / BLAKE3 registry reading.
//!
//! Ensures active and candidate brains are discovered exclusively from configured model shelves
//! (never from experiment folders in `WifeBrain` and without hardcoded sibling directory paths).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use wife_core::config::resolve_project_path;
use wife_infer::w4m::{W4M_FORMAT_VERSION, W4M_MAGIC};
#[cfg(test)]
use wife_infer::w4m::{W4CV_MAGIC, W4LORA_MAGIC};
use wife_mind::steering::ControlVectorEntry;

pub const LARGE_BRAIN_PROFILE: &str = "large_brain";
/// The sole native inference backend constant (external `llama-server.exe` brain removed).
pub const BACKEND_WIFE_INFER_NATIVE: &str = "wife_infer_native";
/// The sole main brain architecture constant.
pub const ARCH_QWEN4_MOE: &str = "qwen4_moe_hybrid";
/// Fixed canonical manifest filename inside each brain subdirectory `<shelf>/<folder>/manifest.json`.
pub const BRAIN_MANIFEST_FILENAME: &str = "manifest.json";

/// The sole input contract currently supported by the host, sourced from embedded `protocol_contract.json`.
pub fn current_layout() -> &'static str {
    static LAYOUT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    LAYOUT
        .get_or_init(|| {
            serde_json::from_str::<Value>(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)
                .ok()
                .and_then(|v| v["current_layout"].as_str().map(str::to_owned))
                .filter(|s| !s.trim().is_empty())
                .expect("embedded protocol_contract.json missing current_layout")
        })
        .as_str()
}

pub fn default_brain_shelf(project_root: &Path) -> PathBuf {
    wife_core::home::AppHome::from_root(project_root).models_brains_dir()
}

/// Ordered brain manifest search directories: `<AppHome>/models/brains`, `WIFE_EXTRA_MODEL_DIRS`,
/// and `config.model_search_dirs` (no hardcoded sibling `../WifeModels`).
pub fn brain_search_dirs(
    project_root: &Path,
    cfg: Option<&wife_core::config::WifeConfig>,
) -> Vec<PathBuf> {
    let mut home = wife_core::home::AppHome::from_root(project_root);
    if let Some(c) = cfg {
        home = home.with_extra_model_dirs(c.model_search_dirs());
    }
    home.brain_search_dirs()
}

pub fn default_registry_path(shelf: &Path) -> PathBuf {
    shelf.parent().unwrap_or(shelf).join("registry.json")
}

/// Single `.w4m` main container asset descriptor (routine startup checks path, byte length, and magic/header BLAKE3 instead of full SHA-256).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct W4mModelAsset {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub expected_bytes: u64,
    #[serde(default)]
    pub header_blake3: String,
}

/// Companion native asset descriptor (`.w4ple` / `.w4cv`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeFileAsset {
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub expected_bytes: Option<u64>,
    #[serde(default)]
    pub sha256: Option<String>,
}

/// Native `.w4lora` adapter descriptor (supports hot switching by `language` / `task`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
/// Native `.w4lora` adapter descriptor (hard-gated by strongly typed `family` and `(her_lang, his_lang)`).
///
/// Fuzzy `task = "all"` matching is retired.
/// When `family` is omitted, it is strictly inferred from `task`.
pub struct BrainAdapterSpec {
    #[serde(default)] pub name: String,
    #[serde(default)] pub path: String,
    #[serde(default)] pub language: Option<String>,
    #[serde(default)] pub task: Option<String>,
    #[serde(default)] pub family: Option<wife_infer::w4m::LoraFamily>,
    #[serde(default)] pub input: Value,
}

/// Native `wife_infer_native` single-`.w4m` brain manifest contract (no `executable`, no `llama-server` legacy).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BrainManifest {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub w4m_model: W4mModelAsset,
    #[serde(default)]
    pub ple_file: Option<NativeFileAsset>,
    #[serde(default)]
    pub mask_dir: String,
    #[serde(default)]
    pub adapters: Vec<BrainAdapterSpec>,
    #[serde(default)]
    pub control_vectors_file: Option<NativeFileAsset>,
    #[serde(default)]
    pub control_vectors: Vec<ControlVectorEntry>,
    #[serde(default)]
    pub seka_file: Option<NativeFileAsset>,
    #[serde(default)]
    pub memory_inception_file: Option<NativeFileAsset>,
    #[serde(default)]
    pub gdn_deltas: Option<wife_infer::arch7_seka::GdnDeltaSConfig>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub resource_profile: String,
    #[serde(default)]
    pub input: String,
    #[serde(default)]
    pub thought: String,
    #[serde(default)]
    pub protocol: String,
    #[serde(default)]
    pub context_per_slot: Option<usize>,
    #[serde(default)]
    pub total_l1_cap: Option<f64>,
    #[serde(default)]
    pub mtp_enabled: Option<bool>,
    #[serde(default)]
    pub has_vision: Option<bool>,
    #[serde(default)]
    pub game_coexist_mode: Option<bool>,
    #[serde(default)]
    pub note: String,
}

impl BrainManifest {
    pub fn is_native_backend(&self) -> bool {
        self.backend.trim() == BACKEND_WIFE_INFER_NATIVE
    }

    pub fn is_qwen4_moe(&self) -> bool {
        self.architecture.trim() == ARCH_QWEN4_MOE
    }

    /// Strictly validates single-file `.w4cv` scalar table fields and `total_l1_cap`.
    pub fn validate_control_vectors(&self) -> std::result::Result<(), String> {
        if let Some(cap) = self.total_l1_cap {
            if !cap.is_finite() || cap < 0.0 {
                return Err(wife_i18n::his()
                    .fmt_error_svc_shelf_bad_cap(&cap.to_string())
                    .into_string());
            }
        }
        wife_mind::steering::validate_table(&self.control_vectors)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegistryFileEntry {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub category: String,
    pub method: String,
    pub manifests: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainShelfItem {
    pub manifest_path: PathBuf,
    pub display_name: String,
    pub model: String,
    pub title: String,
    pub resource_profile: String,
    pub input_layout: String,
    pub startable: bool,
    pub layout_error: Option<String>,
    pub capabilities: Vec<String>,
    pub control_vector_count: usize,
    /// Map of relative path / filename -> registered 64-hex digest.
    pub registered_sha256: BTreeMap<String, String>,
}

pub fn read_manifest(path: &Path) -> Result<BrainManifest> {
    let raw = std::fs::read_to_string(path).with_context(|| {
        wife_i18n::his()
            .fmt_error_svc_shelf_read(&path.display().to_string())
            .into_string()
    })?;
    let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
    let manifest: BrainManifest = serde_json::from_str(clean).with_context(|| {
        wife_i18n::his()
            .fmt_error_svc_shelf_parse(&path.display().to_string())
            .into_string()
    })?;
    Ok(manifest)
}

pub fn is_large_brain(manifest: &BrainManifest) -> bool {
    manifest.resource_profile == LARGE_BRAIN_PROFILE
}

fn read_header_prefix(path: &Path, len: usize) -> std::io::Result<(Vec<u8>, u64)> {
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len();
    let mut buf = vec![0u8; len.min(size as usize)];
    if !buf.is_empty() {
        f.read_exact(&mut buf)?;
    }
    Ok((buf, size))
}

fn lexical_normalize(path: &Path) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    Some(out)
}

fn canonicalize_existing_prefix(path: &Path) -> Option<PathBuf> {
    let mut probe = path;
    let mut tail = Vec::new();
    loop {
        if probe.exists() {
            let mut canon = std::fs::canonicalize(probe).ok()?;
            for seg in tail.into_iter().rev() {
                canon.push(seg);
            }
            return Some(canon);
        }
        let name = probe.file_name()?;
        tail.push(name.to_os_string());
        probe = probe.parent()?;
    }
}

fn resolve_contained_relative(
    base_dir: &Path,
    root_dir: &Path,
    raw: &str,
    field: &str,
) -> std::result::Result<PathBuf, String> {
    let rel = raw.trim();
    if rel.is_empty() {
        return Err(format!("empty {field}"));
    }
    let p = Path::new(rel);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                std::path::Component::Prefix(_) | std::path::Component::RootDir
            )
        })
    {
        return Err(format!(
            "absolute path forbidden in {field}: {rel} (must be relative to brain folder)"
        ));
    }
    let norm_root = lexical_normalize(root_dir)
        .ok_or_else(|| format!("cannot normalize root dir for {field}"))?;
    let norm_target = lexical_normalize(&base_dir.join(p))
        .ok_or_else(|| format!("path traversal escapes root in {field}: {rel}"))?;
    if !norm_target.starts_with(&norm_root) {
        return Err(format!(
            "path traversal forbidden in {field}: {rel} escapes {}",
            root_dir.display()
        ));
    }
    if let (Ok(canon_root), Some(canon_target)) = (
        std::fs::canonicalize(root_dir),
        canonicalize_existing_prefix(&norm_target),
    ) {
        if !canon_target.starts_with(&canon_root) {
            return Err(format!(
                "symlink or canonical escape forbidden in {field}: {rel} escapes {}",
                canon_root.display()
            ));
        }
    }
    Ok(norm_target)
}

/// Strictly validates that a brain-local manifest asset path (`adapters`, `control_vectors_file`,
/// `seka_file`, `memory_inception_file`, `mask_dir`) is a pure relative path contained strictly
/// inside `base_dir` (forbids absolute paths, `..` traversal, and symlink escapes).
pub fn resolve_relative_asset(
    base_dir: &Path,
    raw: &str,
    field: &str,
) -> std::result::Result<PathBuf, String> {
    resolve_contained_relative(base_dir, base_dir, raw, field)
}

/// Strictly validates that a brain base/companion asset (`w4m_model.path`, `ple_file.path`) is a
/// pure relative path either inside `base_dir` or pointing to a shared base asset strictly inside
/// `<models_root>` (`base_dir.parent().parent()` when `base_dir` lives under `brains/<folder>/`).
/// Rejects absolute paths, escapes above `<models_root>`, and symlink escapes fail-closed.
pub fn resolve_shared_or_local_asset(
    base_dir: &Path,
    raw: &str,
    field: &str,
) -> std::result::Result<PathBuf, String> {
    let rel = raw.trim();
    let has_parent = Path::new(rel)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir));
    if !has_parent {
        return resolve_contained_relative(base_dir, base_dir, rel, field);
    }
    let models_root = base_dir
        .parent()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("brains"))
        })
        .and_then(Path::parent)
        .ok_or_else(|| {
            format!(
                "parent traversal forbidden in {field}: {rel} (brain folder is not inside brains/)"
            )
        })?;
    resolve_contained_relative(base_dir, models_root, rel, field)
}

fn validate_w4m_asset(base_dir: &Path, asset: &W4mModelAsset) -> std::result::Result<(usize, [u8; 32]), String> {
    let rel = asset.path.trim();
    let full = resolve_shared_or_local_asset(base_dir, rel, "w4m_model.path")?;
    if !rel.to_ascii_lowercase().ends_with(".w4m") {
        return Err(format!("expected .w4m extension: {rel}"));
    }
    let (hdr, size) = read_header_prefix(&full, 512)
        .map_err(|e| format!("{}: {e}", full.display()))?;
    if asset.expected_bytes > 0 && size != asset.expected_bytes {
        return Err(format!(
            "size mismatch: expected {} got {}",
            asset.expected_bytes, size
        ));
    }
    if hdr.len() < 512 || hdr[0..4] != W4M_MAGIC {
        return Err("invalid W4M magic header".into());
    }
    if u32::from_le_bytes(hdr[8..12].try_into().unwrap())!=1 || u64::from_le_bytes(hdr[416..424].try_into().unwrap())!=size {
        return Err("invalid W4M architecture or total_file_bytes".into());
    }
    let digest:String=hdr[424..456].iter().map(|b|format!("{b:02x}")).collect();
    if !asset.header_blake3.is_empty() && !asset.header_blake3.eq_ignore_ascii_case(&digest) {
        return Err("W4M header_blake3 mismatch".into());
    }
    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if ver != W4M_FORMAT_VERSION {
        return Err(format!(
            "unsupported W4M format_version {ver} (strictly requires v{W4M_FORMAT_VERSION})"
        ));
    }
    let hidden = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
    Ok((hidden, hdr[424..456].try_into().unwrap()))
}

fn validate_w4cv_file(base_dir: &Path, asset: &NativeFileAsset, model: (usize, [u8; 32])) -> std::result::Result<(), String> {
    let rel = asset.path.trim();
    let full = resolve_relative_asset(base_dir, rel, "control_vectors_file.path")?;
    if !rel.to_ascii_lowercase().ends_with(".w4cv") {
        return Err(format!("expected .w4cv extension: {rel}"));
    }
    let size = std::fs::metadata(&full)
        .map_err(|e| format!("{}: {e}", full.display()))?.len();
    if let Some(exp) = asset.expected_bytes.filter(|&n| n > 0) {
        if size != exp {
            return Err(format!("size mismatch: expected {exp} got {size}"));
        }
    }
    wife_infer::qwen4_runner::check_w4cv_layout(&full, model).map_err(|e| e.to_string())
}

fn validate_seka_file(base_dir: &Path, asset: &NativeFileAsset) -> std::result::Result<(), String> {
    let rel = asset.path.trim();
    let full = resolve_relative_asset(base_dir, rel, "seka_file.path")?;
    let size = std::fs::metadata(&full)
        .map_err(|e| format!("{}: {e}", full.display()))?
        .len();
    if let Some(exp) = asset.expected_bytes.filter(|&n| n > 0) {
        if size != exp {
            return Err(format!("seka_file size mismatch: expected {exp} got {size}"));
        }
    }
    wife_infer::load_seka_binary(&full)
        .map(|_| ())
        .map_err(|e| format!("invalid seka_file {rel}: {e}"))
}

fn validate_memory_inception_file(
    base_dir: &Path,
    asset: &NativeFileAsset,
) -> std::result::Result<(), String> {
    let rel = asset.path.trim();
    let full = resolve_relative_asset(base_dir, rel, "memory_inception_file.path")?;
    let size = std::fs::metadata(&full)
        .map_err(|e| format!("{}: {e}", full.display()))?
        .len();
    if let Some(exp) = asset.expected_bytes.filter(|&n| n > 0) {
        if size != exp {
            return Err(format!(
                "memory_inception_file size mismatch: expected {exp} got {size}"
            ));
        }
    }
    wife_infer::load_memory_inception_binary(&full)
        .map(|_| ())
        .map_err(|e| format!("invalid memory_inception_file {rel}: {e}"))
}

fn validate_w4lora_file(base_dir: &Path, rel: &str, digest: &[u8; 32]) -> std::result::Result<(), String> {
    let rel = rel.trim();
    let full = resolve_relative_asset(base_dir, rel, "adapter.path")?;
    if !rel.to_ascii_lowercase().ends_with(".w4lora") {
        return Err(format!("expected .w4lora extension: {rel}"));
    }
    let (hdr, size) = read_header_prefix(&full, 128)
        .map_err(|e| format!("{}: {e}", full.display()))?;
    wife_infer::qwen4_runner::check_w4lora_header(&hdr, size, Some(digest))
        .map(|_| ()).map_err(|e| e.to_string())
}

/// Strictly verifies that all required files in a native `.w4m` manifest exist with valid magic and size.
pub fn brain_startable(manifest: &BrainManifest, manifest_path: &Path) -> bool {
    brain_layout_error(manifest,manifest_path).is_none()
}

/// Returns the folder name `<folder>` of `<shelf>/<folder>/manifest.json`.
pub fn brain_folder_name(manifest_path: &Path) -> String {
    manifest_path
        .parent()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub fn brain_name(manifest: &BrainManifest, manifest_path: &Path) -> String {
    [manifest.title.trim(), manifest.model.trim()]
        .into_iter()
        .find(|name| !name.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| brain_folder_name(manifest_path))
}

/// Validates that the manifest conforms to the host's sole native contract: `wife_infer_native` + `qwen4_moe_hybrid` + `.w4m` v2.
pub fn brain_layout_error(manifest: &BrainManifest, manifest_path: &Path) -> Option<String> {
    let name = manifest_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "manifest".to_string());
    for her in wife_i18n::Lang::ALL {
        for his in wife_i18n::Lang::ALL {
            let hc = her.code();
            let uc = his.code();
            if manifest.adapters_for_pair(hc, uc).len() > wife_infer::engine::MAX_ACTIVE_LORA_SLOTS {
                return Some(format!(
                    "({hc}, {uc}) LoRA slots exceed {}",
                    wife_infer::engine::MAX_ACTIVE_LORA_SLOTS
                ));
            }
        }
    }
    let layout = manifest.input.trim();
    let expected_layout = current_layout();
    if layout != expected_layout {
        return Some(
            wife_i18n::his()
                .fmt_error_svc_shelf_bad_layout(expected_layout, layout, &name)
                .into_string(),
        );
    }
    if !manifest.is_native_backend() || !manifest.is_qwen4_moe() {
        return Some(
            wife_i18n::his()
                .fmt_error_svc_shelf_bad_backend(ARCH_QWEN4_MOE, BACKEND_WIFE_INFER_NATIVE, &name)
                .into_string(),
        );
    }
    if manifest.w4m_model.path.trim().is_empty() {
        return Some(
            wife_i18n::his()
                .fmt_error_svc_shelf_no_base(&name)
                .into_string(),
        );
    }
    if let Some(base_dir) = manifest_path.parent() {
        let model = match validate_w4m_asset(base_dir, &manifest.w4m_model) {
            Ok(identity) => identity,
            Err(reason) => return Some(
                wife_i18n::his().fmt_error_svc_shelf_bad_w4m(&name, &reason).into_string()
            ),
        };
        if let Some(ref ple) = manifest.ple_file {
            let rel = ple.path.trim();
            let full = match resolve_shared_or_local_asset(base_dir, rel, "ple_file.path") {
                Ok(p) => p,
                Err(reason) => {
                    return Some(
                        wife_i18n::his()
                            .fmt_error_svc_shelf_bad_ple(&name, &reason)
                            .into_string(),
                    );
                }
            };
            match std::fs::metadata(&full) {
                Ok(meta) if meta.is_file() => {
                    if rel.to_ascii_lowercase().ends_with(".gguf") {
                        match read_header_prefix(&full, 4) {
                            Ok((hdr, _)) if hdr.len() >= 4 && &hdr[0..4] == b"GGUF" => {}
                            Ok(_) => {
                                return Some(
                                    wife_i18n::his()
                                        .fmt_error_svc_shelf_bad_ple(
                                            &name,
                                            &format!("invalid GGUF magic header: {rel}"),
                                        )
                                        .into_string(),
                                );
                            }
                            Err(e) => {
                                return Some(
                                    wife_i18n::his()
                                        .fmt_error_svc_shelf_bad_ple(&name, &format!("{rel}: {e}"))
                                        .into_string(),
                                );
                            }
                        }
                    }
                    if let Some(exp) = ple.expected_bytes.filter(|&n| n > 0) {
                        if meta.len() != exp {
                            return Some(
                                wife_i18n::his()
                                    .fmt_error_svc_shelf_bad_ple(
                                        &name,
                                        &format!("size mismatch: expected {exp} got {}", meta.len()),
                                    )
                                    .into_string(),
                            );
                        }
                    }
                }
                Ok(_) => {
                    return Some(
                        wife_i18n::his()
                            .fmt_error_svc_shelf_bad_ple(&name, &format!("not a file: {rel}"))
                            .into_string(),
                    );
                }
                Err(e) => {
                    return Some(
                        wife_i18n::his()
                            .fmt_error_svc_shelf_bad_ple(&name, &format!("{rel}: {e}"))
                            .into_string(),
                    );
                }
            }
        }
        if !manifest.mask_dir.trim().is_empty() {
            let md = match resolve_relative_asset(base_dir, &manifest.mask_dir, "mask_dir") {
                Ok(p) => p,
                Err(reason) => {
                    return Some(
                        wife_i18n::his()
                            .fmt_error_svc_shelf_bad_mask_dir(&name, &reason)
                            .into_string(),
                    );
                }
            };
            if !md.is_dir() {
                return Some(
                    wife_i18n::his()
                        .fmt_error_svc_shelf_bad_mask_dir(&name, &md.display().to_string())
                        .into_string(),
                );
            }
        }
        for a in &manifest.adapters {
            if a.name.trim().is_empty() || a.name.trim() == "base" {
                return Some(
                    wife_i18n::his()
                        .fmt_error_svc_shelf_bad_lora(&name, &a.name, "invalid adapter name")
                        .into_string(),
                );
            }
            if let Err(reason) = validate_w4lora_file(base_dir, &a.path, &model.1) {
                return Some(
                    wife_i18n::his()
                        .fmt_error_svc_shelf_bad_lora(&name, &a.name, &reason)
                        .into_string(),
                );
            }
        }
        if let Some(ref cvf) = manifest.control_vectors_file {
            if let Err(reason) = validate_w4cv_file(base_dir, cvf, model) {
                return Some(
                    wife_i18n::his()
                        .fmt_error_svc_shelf_bad_w4cv(&name, &reason)
                        .into_string(),
                );
            }
        } else if !manifest.control_vectors.is_empty() {
            return Some(
                wife_i18n::his()
                    .fmt_error_svc_shelf_no_w4cv_file(&name)
                    .into_string(),
            );
        }
        if let Some(ref seka) = manifest.seka_file {
            if let Err(reason) = validate_seka_file(base_dir, seka) {
                return Some(format!("{name}: {reason}"));
            }
        }
        if let Some(ref mem_inc) = manifest.memory_inception_file {
            if let Err(reason) = validate_memory_inception_file(base_dir, mem_inc) {
                return Some(format!("{name}: {reason}"));
            }
        }
    }
    if let Some(ref gdn) = manifest.gdn_deltas {
        if let Err(err) = gdn.validate() {
            return Some(format!("{name}: invalid gdn_deltas: {err}"));
        }
    }
    if let Err(err) = manifest.validate_control_vectors() {
        return Some(
            wife_i18n::his()
                .fmt_error_svc_shelf_bad_cv(&err, &name)
                .into_string(),
        );
    }
    if let Some(ctx) = manifest.context_per_slot {
        if ctx == 0 {
            return Some(
                wife_i18n::his()
                    .fmt_error_svc_shelf_zero_ctx(&name)
                    .into_string(),
            );
        }
    }
    None
}

pub fn extract_note_sha256(note: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for seg in note.split(|c: char| c.is_whitespace() || wife_core::text::is_semi_or_colon(c)) {
        if let Some((k, v)) = seg.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() && val.len() == 64 && val.bytes().all(|b| b.is_ascii_hexdigit()) {
                map.insert(key.to_string(), val.to_ascii_lowercase());
            }
        }
    }
    map
}

pub fn load_registry(registry_path: &Path) -> Result<Vec<RegistryFileEntry>> {
    if !registry_path.is_file() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(registry_path)?;
    let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
    let val: Value = serde_json::from_str(clean)?;
    let mut out = Vec::new();
    if let Some(arr) = val.get("files").and_then(|v| v.as_array()) {
        for item in arr {
            let path = item
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let sha256 = item
                .get("sha256")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if path.is_empty() || sha256.is_empty() {
                continue;
            }
            let bytes = item.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
            let category = item
                .get("category")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let method = item
                .get("method")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let manifests = item
                .get("manifests")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            out.push(RegistryFileEntry {
                path,
                sha256,
                bytes,
                category,
                method,
                manifests,
            });
        }
    }
    Ok(out)
}

/// Ensures a manifest path strictly resides at `<shelf>/<brain_folder>/manifest.json`
/// (never flat files, never `WifeBrain`, never symlink escapes).
pub fn is_inside_shelf(manifest_path: &Path, shelf: &Path) -> bool {
    if manifest_path.file_name().and_then(|s| s.to_str()) != Some(BRAIN_MANIFEST_FILENAME) {
        return false;
    }
    let Ok(real_shelf) = std::fs::canonicalize(shelf) else {
        return false;
    };
    let Ok(real_manifest) = std::fs::canonicalize(manifest_path) else {
        return false;
    };
    real_manifest
        .parent()
        .and_then(|folder| folder.parent())
        == Some(real_shelf.as_path())
}

fn shelf_item(
    path: PathBuf, manifest: BrainManifest, registry: &[RegistryFileEntry],
) -> BrainShelfItem {
    let mut sha_map = extract_note_sha256(&manifest.note);
    if let Some(ref ple) = manifest.ple_file {
        if let Some(ref s) = ple.sha256 {
            sha_map.insert(ple.path.clone(), s.to_ascii_lowercase());
        }
    }
    if let Some(ref cvf) = manifest.control_vectors_file {
        if let Some(ref s) = cvf.sha256 {
            sha_map.insert(cvf.path.clone(), s.to_ascii_lowercase());
        }
    }
    if let Some(ref seka) = manifest.seka_file {
        if let Some(ref s) = seka.sha256 {
            sha_map.insert(seka.path.clone(), s.to_ascii_lowercase());
        }
    }
    if let Some(ref mem_inc) = manifest.memory_inception_file {
        if let Some(ref s) = mem_inc.sha256 {
            sha_map.insert(mem_inc.path.clone(), s.to_ascii_lowercase());
        }
    }
    let folder_name = brain_folder_name(&path);
    for reg in registry {
        if reg.manifests.iter().any(|m| m == &folder_name || m == &manifest.model) {
            sha_map.insert(reg.path.clone(), reg.sha256.clone());
        }
    }

    let layout_error = brain_layout_error(&manifest, &path);
    let startable=layout_error.is_none();
    let display_name = brain_name(&manifest, &path);
    BrainShelfItem {
        manifest_path: path,
        display_name,
        model: manifest.model,
        title: manifest.title,
        resource_profile: manifest.resource_profile,
        input_layout: manifest.input,
        startable,
        layout_error,
        capabilities: manifest.capabilities,
        control_vector_count: manifest.control_vectors.len(),
        registered_sha256: sha_map,
    }
}

fn is_offered(item: &BrainShelfItem) -> bool {
    !item.title.trim().is_empty() && item.resource_profile == LARGE_BRAIN_PROFILE
        && item.startable && item.layout_error.is_none()
}

/// Scans `<shelf>/*/manifest.json` subdirectories. Fails closed on corrupt `manifest.json`.
pub fn scan_shelf(shelf: &Path) -> Result<Vec<BrainShelfItem>> {
    if !shelf.is_dir() {
        return Ok(Vec::new());
    }
    let registry = load_registry(&default_registry_path(shelf))?;
    let mut items = Vec::new();
    for entry in std::fs::read_dir(shelf)? {
        let entry = entry?;
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let path = dir.join(BRAIN_MANIFEST_FILENAME);
        if !path.is_file() || !is_inside_shelf(&path, shelf) {
            continue;
        }
        let manifest = read_manifest(&path)?;
        items.push(shelf_item(path, manifest, &registry));
    }
    items.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    Ok(items)
}

/// Returns only promoted, titled, startable, layout-valid `large_brain` manifests from `shelf`.
pub fn offered_brains(shelf: &Path) -> Result<Vec<BrainShelfItem>> {
    Ok(scan_shelf(shelf)?.into_iter().filter(is_offered).collect())
}

/// Resolves the active brain folder inside `shelf`.
/// - When `configured` is non-empty, accepts a relative folder name `<folder>` inside `shelf`
///   (or a relative path pointing to `<shelf>/<folder>` or `<shelf>/<folder>/manifest.json`).
///   Rejects legacy `.managed.json` filenames, absolute paths, and out-of-shelf paths fail-closed.
/// - When `configured` is empty, auto-selects ONLY when `shelf` has exactly 1 valid brain folder;
///   returns `Ok(None)` if 0 and `Err(...)` if >1.
pub fn resolve_active_brain(
    shelf: &Path,
    configured: &str,
    project_root: &Path,
) -> Result<Option<BrainShelfItem>> {
    let offered = offered_brains(shelf)?;
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        if trimmed.to_ascii_lowercase().ends_with(".managed.json") {
            anyhow::bail!(
                "legacy flat brain manifest '{trimmed}' is retired; configure a brain folder name under brains/<folder>/manifest.json"
            );
        }
        let p = Path::new(trimmed);
        if p.is_absolute()
            || p.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::Prefix(_) | std::path::Component::RootDir
                )
            })
        {
            anyhow::bail!(
                "absolute path forbidden for active_brain: '{trimmed}' (use relative folder name)"
            );
        }
        let direct_folder_manifest = shelf.join(p).join(BRAIN_MANIFEST_FILENAME);
        let resolved = if direct_folder_manifest.is_file() {
            direct_folder_manifest
        } else {
            let proj_rel = resolve_project_path(trimmed, project_root);
            if proj_rel.is_dir() {
                proj_rel.join(BRAIN_MANIFEST_FILENAME)
            } else {
                proj_rel
            }
        };
        if is_inside_shelf(&resolved, shelf) {
            let canon = std::fs::canonicalize(&resolved)?;
            if let Some(found) = offered.iter().find(|item| {
                std::fs::canonicalize(&item.manifest_path).ok().as_deref()
                    == Some(canon.as_path())
            }) {
                return Ok(Some(found.clone()));
            }
            let manifest = read_manifest(&resolved)?;
            if let Some(err) = brain_layout_error(&manifest, &resolved) {
                anyhow::bail!("{err}");
            }
            anyhow::bail!(
                "{}",
                wife_i18n::his().fmt_error_svc_shelf_selected_bad(&resolved.display().to_string())
            );
        }
        anyhow::bail!(
            "{}",
            wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcShelfSelectedMissing)
        );
    }
    Ok(automatic_brain(&offered)?.cloned())
}

pub fn automatic_brain(offered: &[BrainShelfItem]) -> Result<Option<&BrainShelfItem>> {
    let mut candidates = offered.iter();
    let first = candidates.next();
    if candidates.next().is_some() {
        anyhow::bail!(
            "{}",
            wife_i18n::his().fmt_error_svc_shelf_ambiguous(current_layout())
        );
    }
    Ok(first)
}

impl BrainAdapterSpec {
    /// Resolve strongly typed LoRA family; explicitly forbids ambiguous `"all"` bindings.
    pub fn family_resolved(&self) -> Option<wife_infer::w4m::LoraFamily> {
        use wife_infer::w4m::LoraFamily;
        if let Some(fam) = self.family {
            return Some(fam);
        }
        let binding = self.task.as_deref().unwrap_or(&self.name).trim();
        match binding {
            "think" => Some(LoraFamily::Think),
            t if t == "speech" || t.starts_with("speech_") => Some(LoraFamily::SpeechPersona),
            "act" | "profile" | "reflect" | "episodic_bridge" | "vision" | "vision_zh" | "vision_ja" => {
                Some(LoraFamily::ThinkStructured)
            }
            "listen" | "calculator" => Some(LoraFamily::ListenHis),
            "subtitle" => Some(LoraFamily::Subtitle),
            _ if binding.starts_with("think_") || binding.starts_with("thinking_") => {
                Some(LoraFamily::Think)
            }
            _ if binding.starts_with("speech_") => Some(LoraFamily::SpeechPersona),
            _ if binding.starts_with("shared_listen") || binding.starts_with("listen") => {
                Some(LoraFamily::ListenHis)
            }
            _ if binding.starts_with("subtitle") => Some(LoraFamily::Subtitle),
            _ => None, // Reject "all" or unknown bindings cleanly!
        }
    }
}

impl BrainManifest {
    /// Return `.w4lora` adapters matching the active `(her_lang, his_lang)` pair:
    ///   - `ListenHis` binds ONLY to `his_lang` (kept across `her_lang` hot-switch!)
    ///   - `Subtitle` is loaded ONLY when `her_lang != his_lang`
    ///   - `Think` / `SpeechPersona` / `ThinkStructured` bind to `her_lang`
    pub fn adapters_for_pair(&self, her_lang: &str, his_lang: &str) -> Vec<&BrainAdapterSpec> {
        use wife_infer::w4m::LoraFamily;
        let same_lang = her_lang.eq_ignore_ascii_case(his_lang);
        self.adapters
            .iter()
            .filter(|a| {
                let Some(fam) = a.family_resolved() else {
                    return false;
                };
                let lang_opt = a.language.as_deref().map(str::trim).filter(|s| !s.is_empty());
                match fam {
                    LoraFamily::ListenHis => lang_opt.is_none_or(|l| {
                        l.eq_ignore_ascii_case("shared") || l.eq_ignore_ascii_case(his_lang)
                    }),
                    LoraFamily::Subtitle => {
                        !same_lang && lang_opt.is_none_or(|l| l.eq_ignore_ascii_case(her_lang))
                    }
                    LoraFamily::Think | LoraFamily::SpeechPersona | LoraFamily::ThinkStructured => {
                        lang_opt.is_none_or(|l| l.eq_ignore_ascii_case(her_lang))
                    }
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_models_shelf_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_stub_w4m(path: &Path) -> u64 {
        let mut bytes = vec![0u8; 512];
        bytes[0..4].copy_from_slice(&W4M_MAGIC);
        bytes[4..8].copy_from_slice(&W4M_FORMAT_VERSION.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[32..36].copy_from_slice(&1u32.to_le_bytes());
        bytes[416..424].copy_from_slice(&512u64.to_le_bytes());
        bytes[424..456].fill(0xaa);
        std::fs::write(path, &bytes).unwrap();
        bytes.len() as u64
    }

    fn write_stub_w4lora(path: &Path) {
        let mut bytes = vec![0u8; 514];
        bytes[0..4].copy_from_slice(&W4LORA_MAGIC);
        for (offset, value) in [(4, 2u32), (8, 1), (16, 1), (20, 1), (64, 128), (72, 256),
            (80, 514), (224, 256), (232, 512), (240, 1), (244, 1), (248, 0x0001_0001)] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[32..64].fill(0xaa);
        bytes[128] = b'x';
        std::fs::write(path, &bytes).unwrap();
    }

    fn write_stub_w4cv_v2(path: &Path) -> u64 {
        use wife_infer::arch7_seka::{
            serialize_w4cv_v2_bytes, W4CvV2Bundle, W4CvV2Header, W4CV_V2_CONTAINER_VERSION,
            W4CV_V2_SCHEMA_VERSION,
        };
        let mut axis_configs = BTreeMap::new();
        axis_configs.insert(
            "happy".to_string(),
            wife_infer::default_axis_gcad_config("happy", wife_infer::DEFAULT_GCAD_MAX_ANGLE_RAD),
        );
        let bundle = W4CvV2Bundle {
            header: W4CvV2Header {
                magic: W4CV_MAGIC,
                format_version: W4CV_V2_CONTAINER_VERSION,
                arch_id: 1,
                flags: 0,
                layer_start: 12,
                layer_end_inclusive: 12,
                num_layers: 1,
                num_channels: 1,
                hidden_size: 1,
                dtype: 1,
                _pad0: 0,
                default_total_l1_cap: 7.5,
                base_model_blake3: [0xaa; 32],
                names_offset: 0,
                names_bytes: 0,
                data_offset: 0,
                data_bytes: 0,
                total_file_bytes: 0,
                cvec_schema_version: W4CV_V2_SCHEMA_VERSION,
                steering_mode: wife_infer::STEERING_MODE_ANGULAR_GCAD,
                meta_bytes: 0,
                max_angle_rad: wife_infer::DEFAULT_GCAD_MAX_ANGLE_RAD,
            },
            axis_names: vec!["happy".to_string()],
            vectors: vec![1.0f32],
            axis_configs,
        };
        let bytes = serialize_w4cv_v2_bytes(&bundle).unwrap();
        std::fs::write(path, &bytes).unwrap();
        bytes.len() as u64
    }

    fn native_manifest(model: &str, title: &str, w4m_path: &str, w4m_bytes: u64) -> serde_json::Value {
        let layout = current_layout();
        json!({
            "model": model,
            "title": title,
            "backend": BACKEND_WIFE_INFER_NATIVE,
            "architecture": ARCH_QWEN4_MOE,
            "w4m_model": {
                "path": w4m_path,
                "expected_bytes": w4m_bytes,
                "header_blake3": "a".repeat(64)
            },
            "mask_dir": "masks",
            "adapters": [
                {"name": "speech_ja", "path": "adapters/speech_ja.w4lora", "language": "ja", "task": "speech", "input": layout}
            ],
            "capabilities": ["chat"],
            "resource_profile": "large_brain",
            "input": layout,
            "note": format!("{}{}", serde_json::from_str::<serde_json::Value>(include_str!("../../tests/fixtures/models_shelf_cjk.json")).unwrap()["note_prefix"].as_str().unwrap(), "b".repeat(64))
        })
    }

    #[test]
    fn test_shelf_scan_offered_brains_registry_and_boundary() {
        let root = temp_dir("shelf");
        let models_root = root.join("WifeModels");
        let shelf = models_root.join("brains");
        let project = root.join("WifeBody-re");
        std::fs::create_dir_all(&shelf).unwrap();
        std::fs::create_dir_all(&project).unwrap();

        let good_dir = shelf.join("good_brain");
        std::fs::create_dir_all(good_dir.join("adapters")).unwrap();
        std::fs::create_dir_all(good_dir.join("masks")).unwrap();
        let w4m_bytes = write_stub_w4m(&good_dir.join("model.w4m"));
        write_stub_w4lora(&good_dir.join("adapters/speech_ja.w4lora"));

        let digest = "c".repeat(64);
        std::fs::write(
            models_root.join("registry.json"),
            serde_json::to_string_pretty(&json!({
                "files": [{
                    "path": "brains/good_brain/model.w4m",
                    "sha256": digest,
                    "bytes": w4m_bytes,
                    "category": "base",
                    "method": "single",
                    "manifests": ["good_brain"]
                }]
            }))
            .unwrap(),
        )
        .unwrap();

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/models_shelf_cjk.json")).unwrap();
        let good_manifest = good_dir.join(BRAIN_MANIFEST_FILENAME);
        std::fs::write(
            &good_manifest,
            serde_json::to_string_pretty(&native_manifest(
                "wife-good",
                fx["good_title"].as_str().unwrap(),
                "model.w4m",
                w4m_bytes,
            ))
            .unwrap(),
        )
        .unwrap();

        // Non-current layout folder must be excluded from offered_brains.
        let old_dir = shelf.join("old_brain");
        std::fs::create_dir_all(old_dir.join("adapters")).unwrap();
        std::fs::create_dir_all(old_dir.join("masks")).unwrap();
        write_stub_w4m(&old_dir.join("model.w4m"));
        write_stub_w4lora(&old_dir.join("adapters/speech_ja.w4lora"));
        let mut old = native_manifest("wife-old", fx["old_title"].as_str().unwrap(), "model.w4m", w4m_bytes);
        old["input"] = json!("retired_layout");
        std::fs::write(
            old_dir.join(BRAIN_MANIFEST_FILENAME),
            serde_json::to_string_pretty(&old).unwrap(),
        )
        .unwrap();

        // Missing weight file must be excluded from offered_brains.
        let missing_dir = shelf.join("missing_brain");
        std::fs::create_dir_all(missing_dir.join("masks")).unwrap();
        std::fs::write(
            missing_dir.join(BRAIN_MANIFEST_FILENAME),
            serde_json::to_string_pretty(&native_manifest(
                "wife-missing",
                fx["missing_title"].as_str().unwrap(),
                "not_here.w4m",
                w4m_bytes,
            ))
            .unwrap(),
        )
        .unwrap();

        // Retired flat file at shelf root must be ignored.
        std::fs::write(
            shelf.join("retired.managed.json"),
            std::fs::read_to_string(&good_manifest).unwrap(),
        )
        .unwrap();

        // Out-of-shelf manifest must be rejected.
        let outside = root.join("WifeBrain").join("exp").join(BRAIN_MANIFEST_FILENAME);
        std::fs::create_dir_all(outside.parent().unwrap()).unwrap();
        std::fs::write(&outside, std::fs::read_to_string(&good_manifest).unwrap()).unwrap();
        assert!(!is_inside_shelf(&outside, &shelf));
        assert!(is_inside_shelf(&good_manifest, &shelf));

        assert_eq!(default_brain_shelf(&project), project.join("models").join("brains"));
        let mut cfg = wife_core::config::WifeConfig::load(&project, None).unwrap();
        cfg.values.insert(
            "model_search_dirs".into(),
            serde_json::json!([models_root.to_string_lossy().to_string()]),
        );
        cfg.save().unwrap();
        let all = scan_shelf(&shelf).unwrap();
        assert_eq!(all.len(), 3);

        let offered = offered_brains(&shelf).unwrap();
        assert_eq!(offered.len(), 1);
        assert_eq!(offered[0].model, "wife-good");
        assert_eq!(
            offered[0].registered_sha256.get("brains/good_brain/model.w4m").map(String::as_str),
            Some(digest.as_str())
        );

        // Absolute paths, retired flat filenames, and `..` traversal are rejected fail-closed.
        assert!(resolve_active_brain(&shelf, &outside.to_string_lossy(), &project).is_err());
        assert!(resolve_active_brain(&shelf, "retired.managed.json", &project).is_err());
        assert!(resolve_active_brain(&shelf, "../outside", &project).is_err());
        assert!(resolve_active_brain(&shelf, "../../../../etc", &project).is_err());

        // Path traversal containment checks for brain-local vs shared base assets.
        assert!(resolve_relative_asset(&good_dir, "../other/a.w4lora", "adapter.path").is_err());
        assert!(resolve_relative_asset(&good_dir, "../../../../escape.w4cv", "control_vectors_file.path").is_err());
        assert!(resolve_shared_or_local_asset(&good_dir, "../../base/qwen4/ngram.gguf", "ple_file.path").is_ok());
        assert!(resolve_shared_or_local_asset(&good_dir, "../../../outside.gguf", "ple_file.path").is_err());
        assert!(resolve_shared_or_local_asset(&good_dir, "../../../../outside.w4m", "w4m_model.path").is_err());
        // Relative folder name resolves cleanly.
        assert_eq!(
            resolve_active_brain(&shelf, "good_brain", &project)
                .unwrap()
                .unwrap()
                .model,
            "wife-good"
        );
        // Auto mode resolves the single valid folder.
        assert_eq!(
            std::fs::canonicalize(
                resolve_active_brain(&shelf, "", &project)
                    .unwrap()
                    .unwrap()
                    .manifest_path,
            )
            .unwrap(),
            std::fs::canonicalize(&good_manifest).unwrap()
        );

        // Corrupt manifest.json in shelf must fail closed in scan_shelf.
        let corrupt_dir = shelf.join("corrupt_brain");
        std::fs::create_dir_all(&corrupt_dir).unwrap();
        std::fs::write(corrupt_dir.join(BRAIN_MANIFEST_FILENAME), "{corrupt").unwrap();
        assert!(scan_shelf(&shelf).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_native_manifest_schema_w4m_v2_w4cv_v2_and_strict_relative_paths() {
        let root = temp_dir("native_manifest");
        let models_root = root.join("WifeModels");
        let shelf = models_root.join("brains");
        let brain_dir = shelf.join("default");
        for dir in ["adapters", "masks"] {
            std::fs::create_dir_all(brain_dir.join(dir)).unwrap();
        }
        let w4m_bytes = write_stub_w4m(&brain_dir.join("model.w4m"));
        std::fs::write(brain_dir.join("ple.w4ple"), b"PLE0").unwrap();
        write_stub_w4lora(&brain_dir.join("adapters/thinking_ja.w4lora"));
        write_stub_w4lora(&brain_dir.join("adapters/lm_head_ja.w4lora"));
        let cvec_bytes = write_stub_w4cv_v2(&brain_dir.join("emotions.w4cv"));

        let path = brain_dir.join(BRAIN_MANIFEST_FILENAME);
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&json!({
                "model": "wife-qwen4-native",
                "title": "Qwen4 35B Native",
                "backend": "wife_infer_native",
                "architecture": "qwen4_moe_hybrid",
                "w4m_model": {
                    "path": "model.w4m",
                    "expected_bytes": w4m_bytes,
                    "header_blake3": "a".repeat(64)
                },
                "ple_file": {"path": "ple.w4ple", "expected_bytes": 4},
                "mask_dir": "masks",
                "adapters": [
                    {"name": "thinking_ja", "path": "adapters/thinking_ja.w4lora", "language": "ja", "task": "think"},
                    {"name": "lm_head_ja", "path": "adapters/lm_head_ja.w4lora", "language": "ja", "task": "speech"}
                ],
                "control_vectors_file": {"path": "emotions.w4cv", "expected_bytes": cvec_bytes},
                "total_l1_cap": 7.5,
                "control_vectors": [
                    {"emotion": serde_json::from_str::<serde_json::Value>(include_str!("../../tests/fixtures/models_shelf_cjk.json")).unwrap()["emotion_happy"].as_str().unwrap(), "index": 2, "per_unit": 2.0, "max": 3.5},
                    {"emotion": "puzzled", "index": 14, "per_unit": 1.5, "max": 3.0},
                    {"emotion": "angry", "index": 15, "per_unit": 1.5, "max": 3.0}
                ],
                "context_per_slot": 131072,
                "has_vision": true,
                "mtp_enabled": true,
                "resource_profile": "large_brain",
                "input": current_layout()
            }))
            .unwrap(),
        )
        .unwrap();

        let m = read_manifest(&path).unwrap();
        assert!(m.is_native_backend());
        assert!(m.is_qwen4_moe());
        assert!(brain_startable(&m, &path));
        assert!(brain_layout_error(&m, &path).is_none());

        // Absolute paths inside manifest.json must be rejected fail-closed!
        let mut abs_w4m = m.clone();
        abs_w4m.w4m_model.path = brain_dir.join("model.w4m").to_string_lossy().into_owned();
        let abs_err = brain_layout_error(&abs_w4m, &path).expect("absolute w4m path must fail");
        assert!(abs_err.contains("absolute path forbidden"), "unexpected err: {abs_err}");

        let mut abs_mask = m.clone();
        abs_mask.mask_dir = brain_dir.join("masks").to_string_lossy().into_owned();
        assert!(brain_layout_error(&abs_mask, &path).is_some());

        // Retired .w4m v1 format must be rejected fail-closed!
        {
            let dst = brain_dir.join("model.w4m");
            let mut bytes = std::fs::read(&dst).unwrap();
            bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
            std::fs::write(&dst, &bytes).unwrap();
            let err = brain_layout_error(&m, &path).expect(".w4m v1 must fail");
            assert!(err.contains("strictly requires v2"), "unexpected err: {err}");
            bytes[4..8].copy_from_slice(&W4M_FORMAT_VERSION.to_le_bytes());
            std::fs::write(&dst, &bytes).unwrap();
        }
        assert!(brain_startable(&m, &path));

        // Equal-length assets from a different base must fail.
        for (file, offset) in [("adapters/thinking_ja.w4lora", 32), ("emotions.w4cv", 44)] {
            let dst = brain_dir.join(file);
            let mut bytes = std::fs::read(&dst).unwrap();
            bytes[offset] ^= 1;
            std::fs::write(&dst, &bytes).unwrap();
            assert!(!brain_startable(&m, &path));
            bytes[offset] ^= 1;
            std::fs::write(&dst, &bytes).unwrap();
        }
        assert!(brain_startable(&m, &path));

        // Legacy backend/architecture must be rejected.
        let mut legacy = m.clone();
        legacy.backend = "llama_server".into();
        assert!(brain_layout_error(&legacy, &path).is_some());

        let mut bad_arch = m.clone();
        bad_arch.architecture = "qwen4exp".into();
        assert!(brain_layout_error(&bad_arch, &path).is_some());

        // Byte-size & digest mismatch must be rejected.
        let mut bad_hash = m.clone();
        bad_hash.w4m_model.header_blake3 = "d".repeat(64);
        assert!(!brain_startable(&bad_hash, &path));
        let mut bad_size = m.clone();
        bad_size.w4m_model.expected_bytes += 16;
        assert!(!brain_startable(&bad_size, &path));

        // Scalar table without single-file .w4cv must be rejected.
        let mut no_cvf = m.clone();
        no_cvf.control_vectors_file = None;
        assert!(!brain_startable(&no_cvf, &path));

        // Duplicate emotions or non-positive coefficients must be rejected.
        let mut dup = m.clone();
        dup.control_vectors.push(m.control_vectors[0].clone());
        assert!(brain_layout_error(&dup, &path).is_some());

        let mut zero_pu = m.clone();
        zero_pu.control_vectors[0].per_unit = 0.0;
        assert!(brain_layout_error(&zero_pu, &path).is_some());

        // Corrupted .w4m magic must be rejected.
        std::fs::write(brain_dir.join("model.w4m"), vec![0u8; 512]).unwrap();
        assert!(!brain_startable(&m, &path));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_three_family_think_lora_resolution_and_pair_slot_limit() {
        use wife_infer::w4m::LoraFamily;

        let root = temp_dir("qwen4_think_lora");
        let shelf = root.join("WifeModels").join("brains");
        let brain_dir = shelf.join("qwen4_test");
        std::fs::create_dir_all(brain_dir.join("adapters")).unwrap();
        std::fs::create_dir_all(brain_dir.join("masks")).unwrap();
        let w4m_bytes = write_stub_w4m(&brain_dir.join("model.w4m"));
        for fname in [
            "think_ja_in_zh.w4lora",
            "lpfchan_ja_rank37.w4lora",
            "listen_his_zh.w4lora",
            "subtitle_ja_to_zh.w4lora",
            "extra_ja.w4lora",
        ] {
            write_stub_w4lora(&brain_dir.join("adapters").join(fname));
        }

        let spec = |name: &str, file: &str, lang: &str, task: &str, family: Option<LoraFamily>| BrainAdapterSpec {
            name: name.into(),
            path: format!("adapters/{file}"),
            language: Some(lang.into()),
            task: Some(task.into()),
            family,
            input: json!(current_layout()),
        };

        let m = BrainManifest {
            model: "wife-qwen4-test".into(),
            title: "qwen4-test".into(),
            backend: BACKEND_WIFE_INFER_NATIVE.into(),
            architecture: ARCH_QWEN4_MOE.into(),
            w4m_model: W4mModelAsset {
                path: "model.w4m".into(),
                expected_bytes: w4m_bytes,
                header_blake3: "a".repeat(64),
            },
            mask_dir: "masks".into(),
            adapters: vec![
                spec("think_ja_in_zh", "think_ja_in_zh.w4lora", "ja", "think", None),
                spec("lpfchan_ja_rank37", "lpfchan_ja_rank37.w4lora", "ja", "speech_ja", Some(LoraFamily::SpeechPersona)),
                spec("listen_his_zh", "listen_his_zh.w4lora", "shared", "listen", Some(LoraFamily::ListenHis)),
                spec("subtitle_ja_to_zh", "subtitle_ja_to_zh.w4lora", "ja", "subtitle", Some(LoraFamily::Subtitle)),
            ],
            resource_profile: "large_brain".into(),
            input: current_layout().into(),
            ..Default::default()
        };

        // `"think"` resolves to `LoraFamily::Think`, while `"all"` is rejected.
        assert_eq!(m.adapters[0].family_resolved(), Some(LoraFamily::Think));
        let all_spec = spec("bad_all", "extra_ja.w4lora", "ja", "all", None);
        assert_eq!(all_spec.family_resolved(), None);

        let path = brain_dir.join(BRAIN_MANIFEST_FILENAME);
        assert_eq!(
            m.adapters_for_pair("ja", "zh").iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["think_ja_in_zh", "lpfchan_ja_rank37", "listen_his_zh", "subtitle_ja_to_zh"]
        );
        assert_eq!(
            m.adapters_for_pair("ja", "ja").iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["think_ja_in_zh", "lpfchan_ja_rank37", "listen_his_zh"]
        );
        assert!(brain_layout_error(&m, &path).is_none());

        // Adding a 5th active adapter for `(ja, zh)` must be rejected by `brain_layout_error`.
        let mut overflow = m.clone();
        overflow.adapters.push(spec("extra_ja", "extra_ja.w4lora", "ja", "act", Some(LoraFamily::ThinkStructured)));
        let err = brain_layout_error(&overflow, &path).expect("should reject 5 active (ja, zh) slots");
        assert!(err.contains("(ja, zh)"), "unexpected error: {err}");

        // Layout version comes dynamically from embedded protocol_contract.json.
        let contract: serde_json::Value =
            serde_json::from_str(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON).unwrap();
        assert_eq!(current_layout(), contract["current_layout"].as_str().unwrap());

        let _ = std::fs::remove_dir_all(&root);
    }
}
