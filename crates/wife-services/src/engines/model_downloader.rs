//! Pure-Rust resumable on-demand model downloader (`AppHome::models_dir()`).
//!
//! Mirror priority strictly follows project policy: ModelScope first, Hugging Face fallback.
//! Writes to `<target>.part` with HTTP `Range` resume, computes SHA-256 while streaming on
//! first ingest, atomically renames into place on match, and writes `.verified.json`.
//! Daily startup checks verify only path existence and exact byte length (never re-hashing
//! multi-gigabyte weights on every launch).

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use wife_core::bus::{Bus, Topic};
use wife_core::home::AppHome;

/// Open-world model catalog slot identifier loaded from `resources/model_catalog.json`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelSlotId(pub String);

pub type ModelSlot = ModelSlotId;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFileSpec {
    pub rel_path: String,
    pub expected_bytes: u64,
    pub sha256: String,
    /// Ordered URLs: ModelScope mirror first, Hugging Face fallback second.
    pub mirrors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalogEntry {
    pub slot: ModelSlot,
    /// Retain discoverability for explicit consumers without requiring a
    /// download during startup when the host does not run this model.
    #[serde(default)]
    pub on_demand: bool,
    pub id: String,
    /// Relative directory under `<AppHome>/models/` (must never contain `..`).
    pub rel_dir: String,
    /// Optional managed manifest filename (Single Source of Truth in `model_catalog.json`).
    #[serde(default)]
    pub managed_manifest: Option<String>,
    pub files: Vec<ModelFileSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub version: u32,
    pub entries: Vec<ModelCatalogEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedReceipt {
    pub id: String,
    pub verified_files: Vec<(String, u64, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotStatus {
    Ready(PathBuf),
    Missing { expected_bytes: u64, missing_files: usize },
}

fn validate_rel_path(rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if rel.trim().is_empty() || p.is_absolute() {
        bail!("model path must be a non-empty relative path: {rel}");
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            _ => bail!("model path escapes root directory: {rel}"),
        }
    }
    Ok(p.to_path_buf())
}

/// Load the single compile-time embedded `ModelCatalog`.
pub fn embedded_catalog() -> Result<ModelCatalog> {
    serde_json::from_str(wife_core::embedded_assets::MODEL_CATALOG_JSON)
        .context("failed to parse embedded resources/model_catalog.json")
}

/// Look up a catalog entry by slot name from `resources/model_catalog.json`.
pub fn catalog_entry(slot: &str) -> Option<ModelCatalogEntry> {
    embedded_catalog()
        .ok()?
        .entries
        .into_iter()
        .find(|e| e.slot.0 == slot)
}

/// Return the validated relative directory for `slot` from `resources/model_catalog.json`.
pub fn slot_rel_dir(slot: &str) -> Option<PathBuf> {
    let entry = catalog_entry(slot)?;
    validate_rel_path(&entry.rel_dir).ok()
}

/// Return the managed manifest filename for `slot` from `resources/model_catalog.json`.
pub fn slot_managed_manifest(slot: &str) -> Option<String> {
    catalog_entry(slot)?.managed_manifest
}

/// Inspect active runtime slots under `home` without re-hashing large weights.
pub fn check_catalog_status(home: &AppHome) -> Result<Vec<(ModelSlot, String, SlotStatus)>> {
    let catalog = embedded_catalog()?;
    Ok(catalog
        .entries
        .iter()
        .filter(|entry| !entry.on_demand)
        .map(|entry| (entry.slot.clone(), entry.id.clone(), check_slot_status(home, entry)))
        .collect())
}

fn normalize_slash_path(path: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    for comp in path.components() {
        if let Component::Normal(os) = comp {
            parts.push(os.to_string_lossy().into_owned());
        }
    }
    parts.join("/")
}

/// Lexically resolves `raw_ref` relative to `base_dir` and returns a validated
/// slash-separated relative path inside `models_root` (rejecting absolute paths
/// and parent traversal outside `models_root`).
fn normalize_models_rel_path(
    models_root: &Path,
    base_dir: &Path,
    raw_ref: &str,
) -> Option<String> {
    let trimmed = raw_ref.trim();
    if trimmed.is_empty() {
        return None;
    }
    let ref_path = Path::new(trimmed);
    if ref_path.is_absolute() {
        return None;
    }
    let rel_base = base_dir.strip_prefix(models_root).ok()?;
    let mut stack: Vec<String> = Vec::new();
    for comp in rel_base.components().chain(ref_path.components()) {
        match comp {
            Component::CurDir => {}
            Component::Normal(os) => stack.push(os.to_string_lossy().into_owned()),
            Component::ParentDir => {
                stack.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if stack.is_empty() {
        return None;
    }
    let rel = stack.join("/");
    validate_rel_path(&rel).ok()?;
    Some(rel)
}

fn mirror_override_url(base: &str, rel_dir: &str, rel_path: &str) -> String {
    let clean_dir = rel_dir.trim().trim_matches('/');
    let clean_file = rel_path.trim().trim_start_matches('/');
    if clean_dir.is_empty() || clean_dir == "." {
        format!("{base}/{clean_file}")
    } else {
        format!("{base}/{clean_dir}/{clean_file}")
    }
}

fn dir_contains_json_file(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
                && p.metadata().is_ok_and(|m| m.len() > 0)
            {
                return true;
            }
        } else if p.is_dir() && dir_contains_json_file(&p) {
            return true;
        }
    }
    false
}

fn brain_manifest_rel_path(entry: &ModelCatalogEntry) -> Option<String> {
    if let Some(m) = entry.managed_manifest.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(m.to_string());
    }
    entry.files.first().map(|f| f.rel_path.clone())
}

fn brain_manifest_file_name(entry: &ModelCatalogEntry) -> Option<String> {
    let rel = brain_manifest_rel_path(entry)?;
    Path::new(&rel)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
}

fn derive_mirrors_from_manifest(
    manifest_spec: Option<&ModelFileSpec>,
    dep_rel: &str,
) -> Vec<String> {
    let Some(ms) = manifest_spec else {
        return Vec::new();
    };
    let manifest_rel = ms.rel_path.trim().trim_start_matches('/');
    let mut out = Vec::new();
    for url in &ms.mirrors {
        if let Some(prefix) = url.strip_suffix(manifest_rel) {
            out.push(format!("{prefix}{dep_rel}"));
        }
    }
    out
}

fn find_catalog_spec_for_dep<'a>(
    entry: &'a ModelCatalogEntry,
    dep_rel: &str,
    expected_bytes: u64,
    sha256: &str,
) -> Option<&'a ModelFileSpec> {
    if let Some(exact) = entry.files.iter().find(|f| f.rel_path == dep_rel) {
        return Some(exact);
    }
    let sha_trim = sha256.trim();
    if sha_trim.len() == 64 {
        if let Some(by_sha) = entry
            .files
            .iter()
            .find(|f| f.sha256.eq_ignore_ascii_case(sha_trim))
        {
            return Some(by_sha);
        }
    }
    if expected_bytes > 0 && dep_rel.to_ascii_lowercase().ends_with(".gguf") {
        if let Some(by_gguf) = entry.files.iter().find(|f| {
            f.expected_bytes == expected_bytes && f.rel_path.to_ascii_lowercase().ends_with(".gguf")
        }) {
            return Some(by_gguf);
        }
    }
    None
}

struct ExpandedBrainBundle {
    specs: Vec<ModelFileSpec>,
    external_existing_bytes: u64,
}

fn expand_brain_manifest_bundle(
    models_root: &Path,
    manifest_path: &Path,
    entry: &ModelCatalogEntry,
) -> Result<ExpandedBrainBundle> {
    let manifest = crate::engines::models_shelf::read_manifest(manifest_path)?;
    if !manifest.is_native_backend()
        || !manifest.is_qwen4_moe()
        || manifest.w4m_model.path.trim().is_empty()
    {
        bail!(
            "invalid brain manifest contract in {}",
            manifest_path.display()
        );
    }
    let manifest_dir = manifest_path
        .parent()
        .context("brain manifest path has no parent directory")?;
    let manifest_rel = manifest_path
        .strip_prefix(models_root)
        .ok()
        .map(normalize_slash_path)
        .or_else(|| brain_manifest_rel_path(entry))
        .context("unable to determine manifest relative path")?;
    let manifest_catalog_spec = entry
        .files
        .iter()
        .find(|f| f.rel_path == manifest_rel)
        .or_else(|| entry.files.first());

    let mut seen: HashSet<String> = HashSet::new();
    let mut specs: Vec<ModelFileSpec> = Vec::new();
    let mut external_existing_bytes: u64 = 0;

    // 1. Manifest JSON itself
    let manifest_spec = if let Some(spec) = manifest_catalog_spec.filter(|s| s.rel_path == manifest_rel) {
        spec.clone()
    } else {
        let len = std::fs::metadata(manifest_path).map(|m| m.len()).unwrap_or(0);
        ModelFileSpec {
            rel_path: manifest_rel.clone(),
            expected_bytes: len,
            sha256: String::new(),
            mirrors: derive_mirrors_from_manifest(manifest_catalog_spec, &manifest_rel),
        }
    };
    seen.insert(manifest_spec.rel_path.clone());
    specs.push(manifest_spec);

    let mut push_dep = |raw_path: &str, exp_bytes: u64, sha: &str| -> Result<()> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let p = Path::new(trimmed);
        if p.is_absolute() {
            if let Ok(meta) = std::fs::metadata(p) {
                if meta.is_file() && meta.len() > 0 && (exp_bytes == 0 || meta.len() == exp_bytes) {
                    external_existing_bytes =
                        external_existing_bytes.saturating_add(exp_bytes.max(meta.len()));
                    return Ok(());
                }
            }
            bail!("brain manifest dependency uses non-portable missing absolute path: {trimmed}");
        }
        let Some(dep_rel) = normalize_models_rel_path(models_root, manifest_dir, trimmed) else {
            bail!("brain manifest dependency escapes models root: {trimmed}");
        };
        if !seen.insert(dep_rel.clone()) {
            return Ok(());
        }
        let matched = find_catalog_spec_for_dep(entry, &dep_rel, exp_bytes, sha);
        let expected_bytes = if exp_bytes > 0 {
            exp_bytes
        } else {
            matched.map(|m| m.expected_bytes).unwrap_or(0)
        };
        let sha256 = if !sha.trim().is_empty() {
            sha.trim().to_string()
        } else {
            matched.map(|m| m.sha256.clone()).unwrap_or_default()
        };
        let mirrors = matched
            .map(|m| m.mirrors.clone())
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| derive_mirrors_from_manifest(manifest_catalog_spec, &dep_rel));
        specs.push(ModelFileSpec {
            rel_path: dep_rel,
            expected_bytes,
            sha256,
            mirrors,
        });
        Ok(())
    };

    // 2. Main .w4m model container
    push_dep(&manifest.w4m_model.path, manifest.w4m_model.expected_bytes, "")?;

    // 3. Companion PLE file
    if let Some(ref ple) = manifest.ple_file {
        push_dep(
            &ple.path,
            ple.expected_bytes.unwrap_or(0),
            ple.sha256.as_deref().unwrap_or(""),
        )?;
    }

    // 4. All declared .w4lora adapters
    for adapter in &manifest.adapters {
        push_dep(&adapter.path, 0, "")?;
    }

    // 5. Control vectors file (.w4cv)
    if let Some(ref cvf) = manifest.control_vectors_file {
        push_dep(
            &cvf.path,
            cvf.expected_bytes.unwrap_or(0),
            cvf.sha256.as_deref().unwrap_or(""),
        )?;
    }

    // 6. Mask JSON files under declared mask_dir and game_mask_dir
    let mut mask_dirs: Vec<String> = Vec::new();
    for raw_dir in std::iter::once(manifest.mask_dir.as_str())
        .chain(manifest.game_mask_dir.as_deref())
    {
        let trimmed = raw_dir.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(norm_dir) = normalize_models_rel_path(models_root, manifest_dir, trimmed) {
            if !mask_dirs.contains(&norm_dir) {
                mask_dirs.push(norm_dir);
            }
        }
    }
    for mask_dir in &mask_dirs {
        let prefix = format!("{mask_dir}/");
        for f in &entry.files {
            if f.rel_path.starts_with(&prefix) && seen.insert(f.rel_path.clone()) {
                specs.push(f.clone());
            }
        }
    }

    Ok(ExpandedBrainBundle {
        specs,
        external_existing_bytes,
    })
}

/// Expands a managed `BrainManifest` on disk into the ordered list of `ModelFileSpec`
/// dependencies under `models_root` (`.w4m`, optional PLE, `adapters`, optional `.w4cv`,
/// and `mask_dir` / `game_mask_dir` JSON masks).
///
/// Any dependency with an absolute path is permitted only if it already exists on disk
/// with matching byte length (portable downloads never write outside `models_root`).
pub fn expand_brain_manifest_specs(
    models_root: &Path,
    manifest_path: &Path,
    entry: &ModelCatalogEntry,
) -> Result<Vec<ModelFileSpec>> {
    expand_brain_manifest_bundle(models_root, manifest_path, entry).map(|b| b.specs)
}

fn brain_manifest_bundle_ready(
    manifest: &crate::engines::models_shelf::BrainManifest,
    manifest_path: &Path,
    entry: &ModelCatalogEntry,
) -> bool {
    if manifest.title.trim().is_empty()
        || manifest.resource_profile != crate::engines::models_shelf::LARGE_BRAIN_PROFILE
        || !crate::engines::models_shelf::brain_startable(manifest, manifest_path)
    {
        return false;
    }
    let Some(manifest_dir) = manifest_path.parent() else {
        return false;
    };
    let catalog_fname = brain_manifest_file_name(entry);
    let matches_catalog = catalog_fname.as_deref()
        == manifest_path.file_name().and_then(|s| s.to_str());
    for raw_dir in std::iter::once(manifest.mask_dir.as_str())
        .chain(manifest.game_mask_dir.as_deref())
    {
        let trimmed = raw_dir.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resolved_dir = manifest_dir.join(trimmed);
        if !dir_contains_json_file(&resolved_dir) {
            return false;
        }
        if matches_catalog {
            if let Some(models_root) = manifest_dir.parent() {
                if let Some(norm_dir) =
                    normalize_models_rel_path(models_root, manifest_dir, trimmed)
                {
                    let prefix = format!("{norm_dir}/");
                    for f in &entry.files {
                        if f.rel_path.starts_with(&prefix) {
                            let p = models_root.join(&f.rel_path);
                            let ok = p.metadata().is_ok_and(|m| {
                                m.is_file()
                                    && m.len() > 0
                                    && (f.expected_bytes == 0 || m.len() == f.expected_bytes)
                            });
                            if !ok {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

fn resolve_ready_brain_manifest(home: &AppHome, entry: &ModelCatalogEntry) -> Option<PathBuf> {
    let cfg = wife_core::config::WifeConfig::load(home.root(), None);
    let active_cfg = cfg.get_str("active_brain_manifest").trim().to_string();
    let managed_cfg = cfg
        .get_str("local_cognition_managed_manifest_path")
        .trim()
        .to_string();

    let mut search_dirs = home.brain_search_dirs();
    for dir in cfg.model_search_dirs() {
        let brains = dir.join("brains");
        if !search_dirs.contains(&brains) {
            search_dirs.push(brains);
        }
        if !search_dirs.contains(&dir) {
            search_dirs.push(dir);
        }
    }

    // 1. Honor explicitly configured formal brain manifest strictly (never silently fall through
    // to another manifest when explicit config is invalid, broken, or outside configured shelves).
    let explicit_configured = !active_cfg.is_empty() || !managed_cfg.is_empty();
    if explicit_configured {
        if !active_cfg.is_empty() {
            let mut active_candidates: Vec<PathBuf> = Vec::new();
            for shelf in &search_dirs {
                active_candidates.push(shelf.join(&active_cfg));
            }
            active_candidates.push(wife_core::config::resolve_project_path(
                &active_cfg,
                home.root(),
            ));
            for cand in active_candidates {
                if cand.is_file() {
                    if let Ok(m) = crate::engines::models_shelf::read_manifest(&cand) {
                        if brain_manifest_bundle_ready(&m, &cand, entry) {
                            return Some(cand);
                        }
                    }
                }
            }
        }
        if !managed_cfg.is_empty() {
            let mut managed_candidates: Vec<PathBuf> = Vec::new();
            managed_candidates.push(wife_core::config::resolve_project_path(
                &managed_cfg,
                home.root(),
            ));
            for shelf in &search_dirs {
                managed_candidates.push(shelf.join(&managed_cfg));
            }
            for cand in managed_candidates {
                let inside_any_shelf = search_dirs
                    .iter()
                    .any(|shelf| crate::engines::models_shelf::is_inside_shelf(&cand, shelf));
                if cand.is_file() && inside_any_shelf {
                    if let Ok(m) = crate::engines::models_shelf::read_manifest(&cand) {
                        if brain_manifest_bundle_ready(&m, &cand, entry) {
                            return Some(cand);
                        }
                    }
                }
            }
        }
        return None;
    }

    // 2. Check the catalog's formal manifest across <AppHome>/models/brains and overlays.
    if let Some(fname) = brain_manifest_file_name(entry) {
        for shelf in &search_dirs {
            let cand = shelf.join(&fname);
            if cand.is_file() {
                if let Ok(m) = crate::engines::models_shelf::read_manifest(&cand) {
                    if brain_manifest_bundle_ready(&m, &cand, entry) {
                        return Some(cand);
                    }
                }
            }
        }
    }

    // 3. Recognize any valid startable formal large_brain manifest offered in configured shelves
    // (never untitled/experimental drafts).
    for shelf in &search_dirs {
        if let Ok(offered) = crate::engines::models_shelf::offered_brains(shelf) {
            for item in offered {
                if let Ok(m) = crate::engines::models_shelf::read_manifest(&item.manifest_path) {
                    if brain_manifest_bundle_ready(&m, &item.manifest_path, entry) {
                        return Some(item.manifest_path);
                    }
                }
            }
        }
    }

    None
}

fn check_brain_primary_status(home: &AppHome, entry: &ModelCatalogEntry) -> SlotStatus {
    if let Some(manifest_path) = resolve_ready_brain_manifest(home, entry) {
        return SlotStatus::Ready(
            manifest_path
                .parent()
                .unwrap_or(manifest_path.as_path())
                .to_path_buf(),
        );
    }

    // Not ready: compute exact expected bytes and missing file count from the manifest-expanded
    // bundle (preserving any already-existing external absolute dependency bytes, or falling back
    // to catalog specs before the manifest is downloaded).
    let models_root = home.models_dir();
    let local_manifest = brain_manifest_rel_path(entry)
        .and_then(|rel| validate_rel_path(&rel).ok())
        .map(|rel| models_root.join(rel));
    let expanded = local_manifest
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| expand_brain_manifest_bundle(&models_root, p, entry).ok())
        .filter(|b| !b.specs.is_empty());

    let (resolved_specs, external_existing_bytes) = match expanded {
        Some(bundle) => (bundle.specs, bundle.external_existing_bytes),
        None => (entry.files.clone(), 0),
    };

    let catalog_total = entry
        .files
        .iter()
        .map(|f| f.expected_bytes)
        .fold(0u64, u64::saturating_add);
    let expanded_total = resolved_specs
        .iter()
        .map(|f| f.expected_bytes)
        .fold(external_existing_bytes, u64::saturating_add);
    let expected_bytes = if expanded_total > 0 {
        expanded_total
    } else {
        catalog_total
    };
    let absent = resolved_specs
        .iter()
        .filter(|f| {
            let Ok(rel) = validate_rel_path(&f.rel_path) else {
                return true;
            };
            !models_root.join(rel).metadata().is_ok_and(|m| {
                m.is_file()
                    && m.len() > 0
                    && (f.expected_bytes == 0 || m.len() == f.expected_bytes)
            })
        })
        .count()
        .max(1);

    SlotStatus::Missing {
        expected_bytes,
        missing_files: absent,
    }
}

pub(crate) fn foley_dir_missing_count(dir: &Path, entry: &ModelCatalogEntry) -> usize {
    if entry.files.is_empty() || !dir.is_dir() {
        return entry.files.len().max(1);
    }
    entry
        .files
        .iter()
        .filter(|f| {
            let Ok(name) = validate_rel_path(&f.rel_path) else {
                return true;
            };
            !dir.join(name).metadata().is_ok_and(|m| {
                m.is_file()
                    && m.len() > 0
                    && (f.expected_bytes == 0 || m.len() == f.expected_bytes)
            })
        })
        .count()
}

/// Returns true when `dir` holds the complete, coherent `foley_pack` bundle declared in
/// `resources/model_catalog.json` (shared single source of truth with `binaural_physics::resolve_foley_dir`).
pub fn is_complete_foley_dir(dir: &Path) -> bool {
    let Some(entry) = catalog_entry("foley_pack") else {
        return false;
    };
    foley_dir_missing_count(dir, &entry) == 0
}

fn check_foley_pack_status(home: &AppHome, entry: &ModelCatalogEntry) -> SlotStatus {
    let total = entry
        .files
        .iter()
        .map(|f| f.expected_bytes)
        .fold(0u64, u64::saturating_add);
    let mut missing = entry.files.len().max(1);

    let cfg = wife_core::config::WifeConfig::load(home.root(), None);
    let mut extra_dirs = home.extra_model_dirs().to_vec();
    for dir in cfg.model_search_dirs() {
        if !extra_dirs.contains(&dir) {
            extra_dirs.push(dir);
        }
    }

    for cand in crate::outputs::voice::binaural_physics::foley_candidate_dirs(
        home.root(),
        &extra_dirs,
    ) {
        if !cand.is_dir() {
            continue;
        }
        let absent = foley_dir_missing_count(&cand, entry);
        if absent == 0 {
            return SlotStatus::Ready(cand);
        }
        missing = missing.min(absent);
    }

    SlotStatus::Missing {
        expected_bytes: total,
        missing_files: missing,
    }
}

// Each loader opens a coherent bundle. Never count a directory assembled
// from unrelated partial overlays as ready.
pub fn check_slot_status(home: &AppHome, entry: &ModelCatalogEntry) -> SlotStatus {
    if entry.slot.0 == "brain_primary" {
        return check_brain_primary_status(home, entry);
    }
    if entry.slot.0 == "foley_pack" {
        return check_foley_pack_status(home, entry);
    }
    let total = entry
        .files
        .iter()
        .map(|f| f.expected_bytes)
        .fold(0u64, u64::saturating_add);
    let mut missing = entry.files.len().max(1);
    if let Ok(rel) = validate_rel_path(&entry.rel_dir) {
        for base in std::iter::once(home.models_dir()).chain(home.extra_model_dirs().iter().cloned())
        {
            let root = base.join(&rel);
            let absent = entry
                .files
                .iter()
                .filter(|f| {
                    let Ok(name) = validate_rel_path(&f.rel_path) else {
                        return true;
                    };
                    !root.join(name).metadata().is_ok_and(|m| {
                        m.is_file()
                            && m.len() > 0
                            && (f.expected_bytes == 0 || m.len() == f.expected_bytes)
                    })
                })
                .count();
            if absent > 0 {
                missing = missing.min(absent);
                continue;
            }
            if entry.files.is_empty() {
                continue;
            }
            return SlotStatus::Ready(root);
        }
    }
    SlotStatus::Missing {
        expected_bytes: total,
        missing_files: missing,
    }
}

// A runtime descriptor is metadata only. Read-only overlays never receive
// generated files, even when a bundle lacks its sidecar.
pub fn runtime_manifest(home: &AppHome, slot: &str) -> Result<Option<PathBuf>> {
    let catalog = embedded_catalog()?;
    let entry = catalog
        .entries
        .iter()
        .find(|e| e.slot.0 == slot)
        .cloned()
        .context("missing catalog entry for slot")?;
    if slot == "brain_primary" {
        return Ok(resolve_ready_brain_manifest(home, &entry));
    }
    let sidecar = entry
        .managed_manifest
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("catalog entry for slot '{slot}' lacks managed_manifest"))?;
    let SlotStatus::Ready(dir) = check_slot_status(home, &entry) else { return Ok(None); };
    let base = std::iter::once(home.models_dir()).chain(home.extra_model_dirs().iter().cloned())
        .find(|b| b.join(&entry.rel_dir) == dir).context("model root")?;
    let metadata = base.join(sidecar);
    let root = std::fs::canonicalize(&dir)?;
    let mut paths = Vec::new();
    let mut adapter = None;
    for file in &entry.files {
        let path = root.join(validate_rel_path(&file.rel_path)?);
        if file.rel_path.ends_with("-lora.gguf") {
            adapter = Some(path);
        } else {
            paths.push(serde_json::json!({"path": path}));
        }
    }
    // Include companion multimodal projector when present for the embedding slot.
    if slot == "embedding" {
        if let Some(proj) = catalog.entries.iter().find(|e| e.slot.0 == "embedding_projector") {
            if let SlotStatus::Ready(pdir) = check_slot_status(home, proj) {
                if let Ok(proot) = std::fs::canonicalize(&pdir) {
                    for pf in &proj.files {
                        if let Ok(rel) = validate_rel_path(&pf.rel_path) {
                            let p = proot.join(rel);
                            if p.is_file() {
                                paths.push(serde_json::json!({"path": p}));
                            }
                        }
                    }
                }
            }
        }
    }
    if metadata.is_file() {
        let bytes = std::fs::read_to_string(&metadata)?;
        let value: serde_json::Value = serde_json::from_str(bytes.trim_start_matches(wife_core::text::BOM))?;
        let complete = value["model_files"].as_array().is_some_and(|list| {
            list.len() == paths.len() && list.iter().zip(&paths).all(|(found, expected)| {
                found["path"].as_str().and_then(|s| std::fs::canonicalize(base.join(s)).ok())
                    .is_some_and(|abs| Some(abs.as_path()) == expected["path"].as_str().map(Path::new))
            })
        });
        let lora = value["lora_file"].as_str().and_then(|path| std::fs::canonicalize(base.join(path)).ok());
        if complete && lora == adapter { return Ok(Some(metadata)); }
    }
    let value = serde_json::json!({"model":entry.id, "model_files":paths, "lora_file":adapter});
    let path = home.cache_dir().join("model-metadata").join(sidecar);
    let text = serde_json::to_string_pretty(&value)?;
    if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
        std::fs::create_dir_all(path.parent().context("metadata parent")?)?;
        wife_core::config::write_text_atomic(&path, &text)?;
    }
    Ok(Some(path))
}

pub fn installed_manifest(home: &AppHome, slot: &str) -> Option<PathBuf> {
    runtime_manifest(home, slot).unwrap_or_else(|err| {
        tracing::warn!(%err, slot, "model descriptor unavailable");
        None
    })
}

pub async fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finish_hex())
}

/// Downloads and verifies every file in `entry` into `<AppHome>/models/<rel_dir>`.
/// Supports HTTP `Range` resume on `<target>.part` and optional `WIFE_MODEL_MIRROR_BASE` override.
pub async fn download_entry(
    home: &AppHome,
    entry: &ModelCatalogEntry,
    bus: Option<&Bus>,
) -> Result<PathBuf> {
    let never_cancel = AtomicBool::new(false);
    download_entry_cancellable(home, entry, bus, &never_cancel).await
}

fn existing_file_format_valid_sync(dst: &Path, len: u64) -> bool {
    let lower = dst
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if lower.ends_with(".managed.json") {
        return crate::engines::models_shelf::read_manifest(dst).is_ok_and(|m| {
            m.is_native_backend() && m.is_qwen4_moe() && !m.w4m_model.path.trim().is_empty()
        });
    }
    if lower.ends_with(".json") {
        return std::fs::read_to_string(dst)
            .ok()
            .and_then(|raw| {
                let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
                serde_json::from_str::<serde_json::Value>(clean).ok()
            })
            .is_some();
    }
    let read_prefix = |n: usize| -> Option<Vec<u8>> {
        use std::io::Read as _;
        let mut f = std::fs::File::open(dst).ok()?;
        let take = n.min(len as usize);
        let mut buf = vec![0u8; take];
        f.read_exact(&mut buf).ok()?;
        Some(buf)
    };
    if lower.ends_with(".w4m") {
        let Some(hdr) = read_prefix(512) else {
            return false;
        };
        return hdr.len() >= 512
            && hdr[0..4] == wife_infer::w4m::W4M_MAGIC
            && u32::from_le_bytes(hdr[4..8].try_into().unwrap())
                == wife_infer::w4m::W4M_FORMAT_VERSION
            && u32::from_le_bytes(hdr[8..12].try_into().unwrap()) == 1
            && u64::from_le_bytes(hdr[416..424].try_into().unwrap()) == len;
    }
    if lower.ends_with(".gguf") {
        return read_prefix(4).is_some_and(|hdr| hdr.len() >= 4 && &hdr[0..4] == b"GGUF");
    }
    if lower.ends_with(".w4lora") {
        let Some(hdr) = read_prefix(128) else {
            return false;
        };
        return wife_infer::qwen4_runner::check_w4lora_header(&hdr, len, None).is_ok();
    }
    if lower.ends_with(".w4cv") {
        let Some(hdr) = read_prefix(128) else {
            return false;
        };
        return hdr.len() >= 128 && hdr[0..4] == wife_infer::w4m::W4CV_MAGIC;
    }
    true
}

async fn existing_file_is_valid(dst: &Path, spec: &ModelFileSpec) -> Option<u64> {
    let meta = tokio::fs::metadata(dst).await.ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    if spec.expected_bytes > 0 && meta.len() != spec.expected_bytes {
        return None;
    }
    let expected_sha = spec.sha256.trim();
    if !expected_sha.is_empty() {
        let actual_sha = sha256_file_hex(dst).await.ok()?;
        if !actual_sha.eq_ignore_ascii_case(expected_sha) {
            return None;
        }
        return Some(meta.len());
    }
    if !existing_file_format_valid_sync(dst, meta.len()) {
        return None;
    }
    Some(meta.len())
}

async fn ensure_single_spec_downloaded(
    client: &reqwest::Client,
    target_dir: &Path,
    entry: &ModelCatalogEntry,
    file: &ModelFileSpec,
    mirror_override: Option<&str>,
    completed_before: u64,
    bundle_total_bytes: u64,
    bus: Option<&Bus>,
    cancel: &AtomicBool,
) -> Result<u64> {
    if cancel.load(Ordering::Relaxed) {
        bail!("download paused");
    }
    let rel_file = validate_rel_path(&file.rel_path)?;
    let dst = target_dir.join(&rel_file);
    if let Some(parent) = dst.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    if let Some(valid_len) = existing_file_is_valid(&dst, file).await {
        return Ok(valid_len);
    }
    // Remove corrupt or wrong-length existing file so download replaces it cleanly.
    if tokio::fs::metadata(&dst).await.is_ok() {
        let _ = tokio::fs::remove_file(&dst).await;
    }
    let part = PathBuf::from(format!("{}.part", dst.display()));
    let mut urls: Vec<String> = Vec::new();
    if let Some(base) = mirror_override {
        urls.push(mirror_override_url(base, &entry.rel_dir, &file.rel_path));
    }
    urls.extend(file.mirrors.iter().cloned());
    if urls.is_empty() {
        bail!("no download mirrors configured for {}/{}", entry.id, file.rel_path);
    }

    let mut last_err = None;
    for url in &urls {
        if cancel.load(Ordering::Relaxed) {
            bail!("download paused");
        }
        let req = FileDownloadRequest {
            url,
            part: &part,
            dst: &dst,
            slot: entry.slot.clone(),
            spec: file,
            completed_before,
            bundle_total_bytes,
        };
        match download_one_file(client, &req, bus, cancel).await {
            Ok(actual_len) => return Ok(actual_len),
            Err(e) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err(e);
                }
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("download failed")))
}

/// Cancellable resumable download: setting `cancel` stops streaming cleanly while preserving `.part`
/// so the user can resume seamlessly via HTTP `Range`.
pub async fn download_entry_cancellable(
    home: &AppHome,
    entry: &ModelCatalogEntry,
    bus: Option<&Bus>,
    cancel: &AtomicBool,
) -> Result<PathBuf> {
    if let SlotStatus::Ready(dir) = check_slot_status(home, entry) {
        return Ok(dir);
    }
    let rel_dir = validate_rel_path(&entry.rel_dir)?;
    let target_dir = if entry.rel_dir.trim() == "." {
        home.models_dir()
    } else {
        home.models_dir().join(&rel_dir)
    };
    tokio::fs::create_dir_all(&target_dir).await?;
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()?;
    let mirror_override = std::env::var("WIFE_MODEL_MIRROR_BASE")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty());

    let files_to_download: Vec<ModelFileSpec> = if entry.slot.0 == "brain_primary" {
        let manifest_rel = brain_manifest_rel_path(entry)
            .context("brain_primary catalog entry has no manifest file")?;
        let manifest_spec = entry
            .files
            .iter()
            .find(|f| f.rel_path == manifest_rel)
            .or_else(|| entry.files.first())
            .cloned()
            .context("brain_primary catalog entry has no files")?;
        let initial_total = entry
            .files
            .iter()
            .map(|f| f.expected_bytes)
            .fold(0u64, u64::saturating_add);
        ensure_single_spec_downloaded(
            &client,
            &target_dir,
            entry,
            &manifest_spec,
            mirror_override.as_deref(),
            0,
            initial_total,
            bus,
            cancel,
        )
        .await?;
        let manifest_path = target_dir.join(validate_rel_path(&manifest_spec.rel_path)?);
        expand_brain_manifest_specs(&target_dir, &manifest_path, entry)?
    } else {
        entry.files.clone()
    };

    let bundle_total_bytes = files_to_download
        .iter()
        .map(|f| f.expected_bytes)
        .fold(0u64, u64::saturating_add);
    let mut completed_bytes: u64 = 0;
    let mut receipts = Vec::with_capacity(files_to_download.len());
    for file in &files_to_download {
        let actual_len = ensure_single_spec_downloaded(
            &client,
            &target_dir,
            entry,
            file,
            mirror_override.as_deref(),
            completed_bytes,
            bundle_total_bytes,
            bus,
            cancel,
        )
        .await?;
        completed_bytes = completed_bytes.saturating_add(actual_len);
        receipts.push((file.rel_path.clone(), actual_len, file.sha256.clone()));
        if let Some(bus) = bus {
            bus.post(
                Topic::Notify,
                serde_json::json!({
                    "kind": "model_download_progress",
                    "slot": entry.slot,
                    "file": file.rel_path,
                    "downloaded_bytes": completed_bytes,
                    "total_bytes": bundle_total_bytes.max(completed_bytes),
                    "speed_bps": 0,
                }),
            );
        }
    }

    let ready_dir = if entry.slot.0 == "brain_primary" {
        let manifest_rel = brain_manifest_rel_path(entry)
            .context("brain_primary catalog entry has no manifest file")?;
        let manifest_path = target_dir.join(validate_rel_path(&manifest_rel)?);
        let manifest = crate::engines::models_shelf::read_manifest(&manifest_path)
            .with_context(|| format!("incomplete model bundle: {}", entry.id))?;
        anyhow::ensure!(
            brain_manifest_bundle_ready(&manifest, &manifest_path, entry),
            "incomplete model bundle: {}",
            entry.id
        );
        manifest_path
            .parent()
            .unwrap_or(manifest_path.as_path())
            .to_path_buf()
    } else {
        let SlotStatus::Ready(dir) = check_slot_status(home, entry) else {
            bail!("incomplete model bundle: {}", entry.id);
        };
        dir
    };
    let receipt = VerifiedReceipt {
        id: entry.id.clone(),
        verified_files: receipts,
    };
    let receipt_dir = if entry.slot.0 == "brain_primary" {
        home.models_brains_dir()
    } else {
        target_dir
    };
    tokio::fs::create_dir_all(&receipt_dir).await?;
    let receipt_path = receipt_dir.join(".verified.json");
    wife_core::config::write_text_atomic(&receipt_path, &serde_json::to_string_pretty(&receipt)?)?;
    Ok(ready_dir)
}

struct FileDownloadRequest<'a> {
    url: &'a str,
    part: &'a Path,
    dst: &'a Path,
    slot: ModelSlot,
    spec: &'a ModelFileSpec,
    completed_before: u64,
    bundle_total_bytes: u64,
}

async fn download_one_file(
    client: &reqwest::Client,
    req_info: &FileDownloadRequest<'_>,
    bus: Option<&Bus>,
    cancel: &AtomicBool,
) -> Result<u64> {
    let url = req_info.url;
    let part = req_info.part;
    let dst = req_info.dst;
    let slot = req_info.slot.clone();
    let spec = req_info.spec;
    let mut existing = tokio::fs::metadata(part).await.map(|m| m.len()).unwrap_or(0);
    if spec.expected_bytes > 0 && existing >= spec.expected_bytes {
        let _ = tokio::fs::remove_file(part).await;
        existing = 0;
    }
    let mut req = client.get(url);
    if existing > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    if !status.is_success() {
        bail!("HTTP {status} for {url}");
    }
    let resuming = status == reqwest::StatusCode::PARTIAL_CONTENT && existing > 0;
    let mut out = if resuming {
        tokio::fs::OpenOptions::new().append(true).open(part).await?
    } else {
        tokio::fs::File::create(part).await?
    };
    let mut downloaded = if resuming { existing } else { 0 };
    let mut session_bytes: u64 = 0;
    let started = std::time::Instant::now();
    let mut last_report = started;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            out.flush().await?;
            bail!("download paused");
        }
        let bytes = chunk?;
        out.write_all(&bytes).await?;
        let chunk_len = bytes.len() as u64;
        downloaded = downloaded.saturating_add(chunk_len);
        session_bytes = session_bytes.saturating_add(chunk_len);
        if let Some(bus) = bus {
            if last_report.elapsed() >= std::time::Duration::from_millis(250) {
                let secs = started.elapsed().as_secs_f64().max(0.001);
                let speed = (session_bytes as f64 / secs) as u64;
                let agg_downloaded = req_info.completed_before.saturating_add(downloaded);
                let agg_total = req_info
                    .bundle_total_bytes
                    .max(req_info.completed_before.saturating_add(spec.expected_bytes))
                    .max(agg_downloaded);
                bus.post(
                    Topic::Notify,
                    serde_json::json!({
                        "kind": "model_download_progress",
                        "slot": slot,
                        "file": spec.rel_path,
                        "downloaded_bytes": agg_downloaded,
                        "total_bytes": agg_total,
                        "speed_bps": speed,
                    }),
                );
                last_report = std::time::Instant::now();
            }
        }
    }
    out.flush().await?;
    drop(out);

    if spec.expected_bytes > 0 && downloaded != spec.expected_bytes {
        bail!(
            "byte length mismatch for {}: expected {}, got {}",
            spec.rel_path,
            spec.expected_bytes,
            downloaded
        );
    }
    if !spec.sha256.trim().is_empty() {
        let actual_sha = sha256_file_hex(part).await?;
        if !actual_sha.eq_ignore_ascii_case(spec.sha256.trim()) {
            let _ = tokio::fs::remove_file(part).await;
            bail!(
                "sha256 mismatch for {}: expected {}, got {}",
                spec.rel_path,
                spec.sha256,
                actual_sha
            );
        }
    }
    tokio::fs::rename(part, dst).await?;
    Ok(downloaded)
}

/// Minimal FIPS 180-4 streaming SHA-256 (zero external crate dependency).
struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
    }

    fn finish_hex(mut self) -> String {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress(&mut self.h, &self.buf);
        let mut out = String::with_capacity(64);
        for word in self.h {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_streaming_matches_nist_abc() {
        let mut s = Sha256::new();
        s.update(b"a");
        s.update(b"bc");
        assert_eq!(
            s.finish_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn rel_path_rejects_traversal_and_absolute() {
        assert!(validate_rel_path("../escape").is_err());
        assert!(validate_rel_path("a/../b").is_err());
        assert!(validate_rel_path("/abs/path").is_err());
        assert!(validate_rel_path("asr/firered-vad/model.onnx").is_ok());
    }

    #[test]
    fn embedded_model_catalog_deserializes_and_checks_empty_home() {
        let catalog = embedded_catalog().expect("embedded model_catalog.json must match ModelCatalog");
        assert_eq!(catalog.version, 1);
        assert!(catalog.entries.len() >= 10);
        for entry in &catalog.entries {
            assert!(!entry.rel_dir.contains(".."), "no parent traversal in {}", entry.rel_dir);
            assert!(!entry.rel_dir.contains("WifeModels"), "no hardcoded WifeModels in {}", entry.rel_dir);
            assert!(!entry.files.is_empty(), "slot {:?} has no files", entry.slot);
            for f in &entry.files {
                assert!(validate_rel_path(&f.rel_path).is_ok());
                assert!(f.expected_bytes > 0, "zero expected_bytes in {:?}/{}", entry.slot, f.rel_path);
                assert_eq!(f.sha256.len(), 64, "missing sha256 in {:?}/{}", entry.slot, f.rel_path);
                assert!(
                    f.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                    "invalid sha256 hex in {:?}/{}",
                    entry.slot,
                    f.rel_path
                );
                assert!(!f.mirrors.is_empty(), "file {} missing mirrors", f.rel_path);
            }
        }
        let brain = catalog.entries.iter().find(|e| e.slot.0 == "brain_primary").unwrap();
        assert_eq!(brain.id, "wife-qwen4-v56-native");
        assert!(brain.files.iter().any(|f| f.rel_path.ends_with("wife-qwen4-v56-native.managed.json")));
        assert!(brain.files.iter().any(|f| f.rel_path.ends_with(".w4m")));
        assert!(brain.files.iter().any(|f| f.rel_path.ends_with(".gguf")));
        assert!(brain.files.iter().any(|f| f.rel_path.ends_with(".w4lora")));
        assert!(brain.files.iter().any(|f| f.rel_path.ends_with(".w4cv")));
        assert!(brain.files.iter().any(|f| f.rel_path.ends_with(".mask.json")));
        for slot in ["asr_high_accuracy", "tts_engine", "ocr", "asr_streaming", "asr_turn"] {
            let entry = catalog.entries.iter().find(|e| e.slot.0 == slot).unwrap();
            for f in &entry.files {
                assert!(
                    f.mirrors[0].starts_with("https://www.modelscope.cn/"),
                    "slot {slot} file {} should prefer ModelScope mirror first, got {}",
                    f.rel_path,
                    f.mirrors[0]
                );
            }
        }
        let tmp = std::env::temp_dir().join(format!(
            "wife_catalog_check_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = AppHome::from_root(&tmp);
        home.bootstrap().unwrap();
        let statuses = check_catalog_status(&home).unwrap();
        assert_eq!(statuses.len(), catalog.entries.iter().filter(|entry| !entry.on_demand).count());
        for slot in ["asr_audio_tagging", "vision_semantic", "embedding_projector"] {
            assert!(catalog.entries.iter().any(|e| e.slot.0 == slot && e.on_demand));
            assert!(!statuses.iter().any(|(id, _, _)| id.0 == slot));
        }
        let text = catalog.entries.iter().find(|e| e.slot.0 == "embedding").unwrap();
        assert_eq!(text.files.len(), 1);
        assert!(!text.files[0].rel_path.contains("mmproj"));
        assert!(statuses
            .iter()
            .all(|(_, _, st)| matches!(st, SlotStatus::Missing { expected_bytes, missing_files } if *expected_bytes > 0 && *missing_files > 0)));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn coherent_bundle_and_real_runtime_requirements() -> Result<()> {
        let catalog = embedded_catalog()?;
        let tts = catalog.entries.iter().find(|e| e.slot.0 == "tts_engine").unwrap();
        for file in ["model.safetensors", "config.json", "tokenizer.json", "voices.json", "voices.safetensors"] {
            assert!(tts.files.iter().any(|f| f.rel_path == file && f.expected_bytes > 0 && f.sha256.len() == 64));
        }
        let tmp = std::env::temp_dir().join(format!("wb-asset-contract-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let extra = tmp.join("overlay");
        let home = AppHome::from_root(tmp.join("portable")).with_extra_model_dirs(vec![extra.clone()]);
        let mut entry = tts.clone();
        entry.rel_dir = "slots/check".into();
        for f in &mut entry.files { f.expected_bytes = 1; }
        let local = home.models_dir().join(&entry.rel_dir);
        let remote = extra.join(&entry.rel_dir);
        std::fs::create_dir_all(&local)?;
        std::fs::create_dir_all(&remote)?;
        for (i, f) in entry.files.iter().enumerate() {
            let dir = if i == 0 { &local } else { &remote };
            std::fs::write(dir.join(&f.rel_path), b"x")?;
        }
        assert!(matches!(check_slot_status(&home, &entry), SlotStatus::Missing { .. }));
        std::fs::write(remote.join(&entry.files[0].rel_path), b"x")?;
        assert_eq!(check_slot_status(&home, &entry), SlotStatus::Ready(remote.clone()));

        let brain = catalog.entries.iter().find(|e| e.slot.0 == "brain_primary").unwrap();
        let brain_manifest_path = home.models_dir().join(&brain.rel_dir).join(&brain.files[0].rel_path);
        std::fs::create_dir_all(brain_manifest_path.parent().unwrap())?;
        std::fs::write(&brain_manifest_path, b"{}")?;
        assert!(matches!(
            check_slot_status(&home, brain),
            SlotStatus::Missing { expected_bytes, .. } if expected_bytes > 35_000_000_000
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    #[ignore = "requires a complete read-only model root"]
    fn installed_cpu_models_resolve_in_read_only_overlays() -> Result<()> {
        let root = PathBuf::from(std::env::var_os("WIFE_TEST_MODEL_ROOT").context("asset root")?);
        let tmp = std::env::temp_dir().join(format!("wb-asset-live-{}", std::process::id()));
        let home = AppHome::from_root(tmp).with_extra_model_dirs(vec![root]);
        for slot in ["embedding", "asr_audio_frontend"] {
            let path = runtime_manifest(&home, slot)?.context("manifest")?;
            assert!(path.is_file());
            assert_eq!(runtime_manifest(&home, slot)?, Some(path));
        }
        Ok(())
    }

    #[test]
    fn zero_byte_file_is_never_ready_and_ocr_slot_has_det_and_rec() {
        let catalog = embedded_catalog().unwrap();
        let ocr = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "ocr")
            .expect("ocr entry");
        let rels: Vec<&str> = ocr.files.iter().map(|f| f.rel_path.as_str()).collect();
        assert!(rels.contains(&"PP-OCRv6_small_det_onnx/inference.onnx"));
        assert!(rels.contains(&"PP-OCRv6_small_det_onnx/inference.yml"));
        assert!(rels.contains(&"PP-OCRv6_small_rec_onnx/inference.onnx"));
        assert!(rels.contains(&"PP-OCRv6_small_rec_onnx/inference.yml"));

        let tmp = std::env::temp_dir().join(format!(
            "wife_zero_byte_check_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = AppHome::from_root(&tmp);
        home.bootstrap().unwrap();
        let dummy_path = home.models_dir().join("dummy/model.bin");
        std::fs::create_dir_all(dummy_path.parent().unwrap()).unwrap();
        std::fs::write(&dummy_path, b"").unwrap();
        let entry = ModelCatalogEntry {
            slot: ModelSlotId("dummy".into()),
            on_demand: false,
            id: "dummy".into(),
            rel_dir: "dummy".into(),
            managed_manifest: None,
            files: vec![ModelFileSpec {
                rel_path: "model.bin".into(),
                expected_bytes: 0,
                sha256: String::new(),
                mirrors: vec!["https://example.invalid/model.bin".into()],
            }],
        };
        assert!(matches!(check_slot_status(&home, &entry), SlotStatus::Missing { .. }));
        std::fs::write(&dummy_path, b"abc").unwrap();
        assert!(matches!(check_slot_status(&home, &entry), SlotStatus::Ready(_)));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn model_catalog_matches_native_asr_and_onnx_simd_paths() {
        let catalog = embedded_catalog().unwrap();
        let fake_root = PathBuf::from("wife_root");
        let native = crate::asr_native::NativeAsrPaths::from_base_dir(&fake_root);
        let models_root = fake_root.join("models");

        let find_slot = |slot: &str| -> &ModelCatalogEntry {
            catalog
                .entries
                .iter()
                .find(|e| e.slot.0 == slot)
                .unwrap_or_else(|| panic!("missing slot {slot} in model_catalog.json"))
        };
        let slot_paths = |slot: &str| -> Vec<PathBuf> {
            let e = find_slot(slot);
            e.files
                .iter()
                .map(|f| models_root.join(&e.rel_dir).join(&f.rel_path))
                .collect()
        };

        assert!(slot_paths("asr_vad").contains(&native.firered_vad_onnx));
        assert!(slot_paths("asr_turn").contains(&native.turnsense_onnx));
        assert!(slot_paths("asr_turn").contains(&native.turnsense_mvn));
        assert!(slot_paths("asr_turn_semantic").contains(&native.livekit_turn_onnx));
        assert!(slot_paths("asr_speaker").contains(&native.campplus_onnx));
        assert!(slot_paths("asr_streaming").contains(&native.sensevoice_onnx));
        assert!(slot_paths("asr_streaming").contains(&native.sensevoice_tokens));
        assert!(slot_paths("asr_high_accuracy")
            .contains(&native.qwen3_asr_dir.join("encoder.int4.onnx")));
        assert!(slot_paths("asr_audio_tagging")
            .contains(&models_root.join("asr/ced-audio-tagging/model.onnx")));
        assert!(slot_paths("asr_ser").contains(&native.emotion2vec_onnx));
        assert!(slot_paths("asr_audio_frontend")
            .contains(&models_root.join("asr/gemma4-e4b-audio/e4b-audio-lora.gguf")));
        assert!(slot_paths("embedding")
            .contains(&models_root.join("embedding/embeddinggemma-2-gguf/embeddinggemma-2-BF16.gguf")));
        assert!(slot_paths("tts_engine")
            .contains(&models_root.join("tts/zonos3-mini-hf/model.safetensors")));
        assert!(slot_paths("vision_semantic").contains(
            &models_root.join("vision_semantic/siglip2-base-patch16-224/ba1f3b0843f24bc5417d38e19c37b287d719b2f4/ONNX-Q4/model_q4.onnx")
        ));

        // Verify e4b managed manifest has zero parent traversal escapes
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let e4b_manifest = repo_root.join("models/asr-gemma4-e4b-audio-cpu.managed.json");
        if e4b_manifest.is_file() {
            let raw = std::fs::read_to_string(&e4b_manifest).unwrap();
            let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
            let lora = v["lora_file"].as_str().unwrap_or("");
            assert!(
                !lora.contains("..") && !lora.contains("WifeModels"),
                "lora_file must be AppHome-relative without traversal: {lora}"
            );
            assert_eq!(lora, "asr/gemma4-e4b-audio/e4b-audio-lora.gguf");
        }
    }

    fn stub_w4m_bytes() -> Vec<u8> {
        let mut bytes = vec![0u8; 512];
        bytes[0..4].copy_from_slice(&wife_infer::w4m::W4M_MAGIC);
        bytes[4..8].copy_from_slice(&wife_infer::w4m::W4M_FORMAT_VERSION.to_le_bytes());
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        bytes[32..36].copy_from_slice(&1u32.to_le_bytes());
        bytes[416..424].copy_from_slice(&512u64.to_le_bytes());
        bytes[424..456].fill(0xaa);
        bytes
    }

    fn stub_w4lora_bytes() -> Vec<u8> {
        let mut bytes = vec![0u8; 514];
        bytes[0..4].copy_from_slice(&wife_infer::w4m::W4LORA_MAGIC);
        for (offset, value) in [
            (4, 2u32),
            (8, 1),
            (16, 1),
            (20, 1),
            (64, 128),
            (72, 256),
            (80, 514),
            (224, 256),
            (232, 512),
            (240, 1),
            (244, 1),
            (248, 0x0001_0001),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[32..64].fill(0xaa);
        bytes[128] = b'x';
        bytes
    }

    fn stub_w4cv_bytes() -> Vec<u8> {
        let keys = serde_json::to_vec(&wife_infer::qwen4_runner::W4CV_ORDER).unwrap();
        let mut bytes = vec![0u8; 1056];
        bytes[0..4].copy_from_slice(&wife_infer::w4m::W4CV_MAGIC);
        for (offset, value) in [
            (4, 2u32),
            (8, 1),
            (16, 12),
            (20, 28),
            (24, 17),
            (28, 16),
            (32, 1),
            (36, 1),
            (76, 128),
            (84, keys.len() as u32),
            (92, 512),
            (100, 544),
            (108, 1056),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes[44..76].fill(0xaa);
        bytes[128..128 + keys.len()].copy_from_slice(&keys);
        bytes
    }

    fn sha256_bytes_hex(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finish_hex()
    }

    fn write_startable_formal_brain(
        models_root: &Path,
        manifest_fname: &str,
        title: &str,
    ) -> PathBuf {
        let brains = models_root.join("brains");
        let base = models_root.join("ours/test_brain");
        let adapters = base.join("adapters");
        let masks = base.join("masks/masks_ja_daily");
        std::fs::create_dir_all(&brains).unwrap();
        std::fs::create_dir_all(&adapters).unwrap();
        std::fs::create_dir_all(&masks).unwrap();

        let w4m = stub_w4m_bytes();
        let ple = b"GGUF_STUB_PLE".to_vec();
        let lora = stub_w4lora_bytes();
        let cvec = stub_w4cv_bytes();
        std::fs::write(base.join("model.w4m"), &w4m).unwrap();
        std::fs::write(base.join("ple.gguf"), &ple).unwrap();
        std::fs::write(adapters.join("think_ja.w4lora"), &lora).unwrap();
        std::fs::write(base.join("cvec_ja.w4cv"), &cvec).unwrap();
        std::fs::write(masks.join("think_ja.mask.json"), b"{\"layers\":[]}").unwrap();

        let manifest_path = brains.join(manifest_fname);
        let manifest_json = serde_json::json!({
            "model": "wife-qwen4-test-formal",
            "title": title,
            "backend": "wife_infer_native",
            "architecture": "qwen4_moe_hybrid",
            "w4m_model": {
                "path": "../ours/test_brain/model.w4m",
                "expected_bytes": w4m.len() as u64,
                "header_blake3": "a".repeat(64)
            },
            "ple_file": {
                "path": "../ours/test_brain/ple.gguf",
                "expected_bytes": ple.len() as u64,
                "sha256": sha256_bytes_hex(&ple)
            },
            "mask_dir": "../ours/test_brain/masks",
            "game_mask_dir": "../ours/test_brain/masks",
            "adapters": [
                {
                    "name": "think_ja_in_zh",
                    "path": "../ours/test_brain/adapters/think_ja.w4lora",
                    "language": "ja",
                    "family": "think"
                }
            ],
            "control_vectors_file": {
                "path": "../ours/test_brain/cvec_ja.w4cv",
                "expected_bytes": cvec.len() as u64,
                "sha256": sha256_bytes_hex(&cvec)
            },
            "control_vectors": [
                {"emotion": "happy", "index": 1, "per_unit": 0.7, "max": 0.9}
            ],
            "capabilities": ["chat"],
            "resource_profile": "large_brain",
            "input": crate::engines::models_shelf::current_layout(),
            "thought": "always",
            "protocol": "say"
        });
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest_json).unwrap(),
        )
        .unwrap();
        manifest_path
    }

    #[test]
    fn brain_primary_recognizes_installed_formal_manifests_and_rejects_unoffered_drafts() {
        let catalog = embedded_catalog().unwrap();
        let brain = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "brain_primary")
            .unwrap();

        // 1. Formal startable brain in extra_model_dirs is immediately Ready (even if filename differs from catalog).
        let tmp = std::env::temp_dir().join(format!(
            "wife_brain_formal_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let extra = tmp.join("shared_shelf");
        write_startable_formal_brain(&extra, "wife-qwen4-v55-native.managed.json", "Wife Formal v55");
        let home = AppHome::from_root(tmp.join("portable")).with_extra_model_dirs(vec![extra.clone()]);
        home.bootstrap().unwrap();
        assert_eq!(check_slot_status(&home, brain), SlotStatus::Ready(extra.join("brains")));

        // 2. Untitled experimental draft must NEVER be auto-accepted as Ready.
        let tmp2 = tmp.join("draft_only");
        let home2 = AppHome::from_root(&tmp2);
        home2.bootstrap().unwrap();
        write_startable_formal_brain(&home2.models_dir(), "exp-draft.managed.json", "");
        assert!(matches!(
            check_slot_status(&home2, brain),
            SlotStatus::Missing { expected_bytes, .. } if expected_bytes > 35_000_000_000
        ));

        // 3. Explicit local_cognition_managed_manifest_path must stay inside a configured shelf,
        // is honored when valid, and NEVER falls through to Step 2 when broken/missing.
        let tmp3 = tmp.join("explicit_cfg");
        let custom_manifest =
            write_startable_formal_brain(&extra, "wife-qwen4-custom.managed.json", "Wife Custom");
        let outside_root = tmp.join("outside_experimental");
        let outside_manifest = write_startable_formal_brain(
            &outside_root,
            "wife-qwen4-outside.managed.json",
            "Wife Outside",
        );
        // Also place a valid catalog-named v56 manifest in `extra` to prove broken explicit config
        // never silently falls through into Step 2.
        write_startable_formal_brain(&extra, "wife-qwen4-v56-native.managed.json", "Wife Formal v56");

        let home3 = AppHome::from_root(&tmp3).with_extra_model_dirs(vec![extra.clone()]);
        home3.bootstrap().unwrap();
        let mut cfg = wife_core::config::WifeConfig::load(home3.root(), None);
        cfg.values.insert(
            "local_cognition_managed_manifest_path".into(),
            serde_json::json!(custom_manifest.to_string_lossy().to_string()),
        );
        cfg.save().unwrap();
        match check_slot_status(&home3, brain) {
            SlotStatus::Ready(dir) => assert_eq!(
                std::fs::canonicalize(dir).unwrap(),
                std::fs::canonicalize(extra.join("brains")).unwrap()
            ),
            other => panic!("expected Ready for in-shelf explicit manifest, got {other:?}"),
        }
        // P2: runtime_manifest(home, "brain_primary") returns the resolved BrainManifest path directly.
        let rt_manifest = runtime_manifest(&home3, "brain_primary")
            .expect("runtime_manifest must not error on brain_primary")
            .expect("expected Some manifest path");
        assert_eq!(
            std::fs::canonicalize(rt_manifest).unwrap(),
            std::fs::canonicalize(&custom_manifest).unwrap()
        );

        // Out-of-shelf explicit path must be rejected (matching models_shelf::resolve_active_brain).
        cfg.values.insert(
            "local_cognition_managed_manifest_path".into(),
            serde_json::json!(outside_manifest.to_string_lossy().to_string()),
        );
        cfg.save().unwrap();
        assert!(matches!(check_slot_status(&home3, brain), SlotStatus::Missing { .. }));
        assert_eq!(runtime_manifest(&home3, "brain_primary").unwrap(), None);

        // Broken explicit path must NOT fall through into Step 2 even though v56 exists in `extra`.
        cfg.values.insert(
            "local_cognition_managed_manifest_path".into(),
            serde_json::json!("models/brains/does-not-exist.managed.json"),
        );
        cfg.save().unwrap();
        assert!(matches!(check_slot_status(&home3, brain), SlotStatus::Missing { .. }));
        assert_eq!(runtime_manifest(&home3, "brain_primary").unwrap(), None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn portable_v56_manifest_contract_matches_catalog_and_preserves_external_ple_bytes() {
        let catalog = embedded_catalog().unwrap();
        let brain = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "brain_primary")
            .unwrap();
        let ced = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "asr_audio_tagging")
            .unwrap();
        for f in &ced.files {
            assert!(
                f.mirrors
                    .iter()
                    .all(|u| !u.contains("mispeech/ced-mini")),
                "mismatched mispeech/ced-mini fallback must not exist"
            );
        }

        // Canonical portable v56 manifest (pure ASCII, relative ple_file.path, sorted keys).
        let portable_val = serde_json::json!({
            "adapters": [
                {
                    "family": "think",
                    "language": "ja",
                    "name": "think_ja_in_zh",
                    "path": "../ours/qwen4-v56/adapters/think_ja_in_zh.w4lora"
                },
                {
                    "family": "speech_persona",
                    "language": "ja",
                    "name": "lpfchan_ja_rank64",
                    "path": "../ours/qwen4-v56/adapters/lpfchan_ja_rank64.w4lora"
                },
                {
                    "family": "subtitle",
                    "language": "ja",
                    "name": "subtitle_ja_to_zh",
                    "path": "../ours/qwen4-v56/adapters/subtitle_ja_to_zh.w4lora"
                },
                {
                    "family": "listen_his",
                    "language": "zh",
                    "name": "listen_his_zh",
                    "path": "../ours/qwen4-v56/adapters/listen_his_zh.w4lora"
                },
                {
                    "family": "think",
                    "language": "zh",
                    "name": "think_zh_in_zh",
                    "path": "../ours/qwen4-v56/adapters/think_zh_in_zh.w4lora"
                }
            ],
            "architecture": "qwen4_moe_hybrid",
            "backend": "wife_infer_native",
            "capabilities": ["chat", "vision"],
            "context_per_slot": 131072,
            "control_vectors": [
                {"emotion": "longing", "index": 0, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""},
                {"emotion": "happy", "index": 1, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""},
                {"emotion": "shy", "index": 2, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""},
                {"emotion": "aroused", "index": 3, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""},
                {"emotion": "relaxed", "index": 4, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""},
                {"emotion": "excited", "index": 5, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""},
                {"emotion": "worried", "index": 6, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "puzzled", "index": 7, "max": 0.6, "path": "", "per_unit": 0.45, "sha256": ""},
                {"emotion": "aggrieved", "index": 8, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "sad", "index": 9, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "frustrated", "index": 10, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "angry", "index": 11, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "anxious", "index": 12, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "scared", "index": 13, "max": 0.5, "path": "", "per_unit": 0.35, "sha256": ""},
                {"emotion": "sleepy", "index": 14, "max": 0.6, "path": "", "per_unit": 0.45, "sha256": ""},
                {"emotion": "love", "index": 15, "max": 0.9, "path": "", "per_unit": 0.7, "sha256": ""}
            ],
            "control_vectors_file": {
                "expected_bytes": 1118208,
                "path": "../ours/qwen4-v56/cvec_ja.w4cv",
                "sha256": "c9b4b6e41ca42e506c284d8ee53237ef9278238d8f95bd581382e7a4e8e7f5b5"
            },
            "game_coexist_mode": false,
            "game_mask_dir": "../ours/qwen4-v56/masks",
            "has_vision": true,
            "input": "v44",
            "mask_dir": "../ours/qwen4-v56/masks",
            "model": "wife-qwen4-v56-native",
            "mtp_enabled": true,
            "note": "Portable v56 native manifest (relative AppHome/models paths for single .w4m, companion PLE GGUF, adapters, masks, and control vectors).",
            "ple_file": {
                "expected_bytes": 21760487616u64,
                "path": "../base/ISTA-DASLab__Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                "sha256": "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
            },
            "protocol": "say",
            "resource_profile": "large_brain",
            "thought": "always",
            "title": "Wife Qwen4-35B-A3B v56 Native Dual-Tier (Daily 7.2G / Game 3.6G)",
            "total_l1_cap": 7.5,
            "w4m_model": {
                "expected_bytes": 18629824512u64,
                "header_blake3": "d77ef7885e4a44dcff269411a4355b907c2fc4dc26456ac0c31707055760ffb1",
                "path": "../ours/qwen4-v54/qwen4-wife-official.w4m"
            }
        });
        let portable_bytes = format!("{}\n", serde_json::to_string_pretty(&portable_val).unwrap())
            .into_bytes();
        assert_eq!(portable_bytes.len() as u64, brain.files[0].expected_bytes);
        assert_eq!(sha256_bytes_hex(&portable_bytes), brain.files[0].sha256);

        let tmp = std::env::temp_dir().join(format!(
            "wife_portable_v56_contract_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = AppHome::from_root(&tmp);
        home.bootstrap().unwrap();
        let manifest_path = home.models_dir().join(&brain.files[0].rel_path);
        std::fs::write(&manifest_path, &portable_bytes).unwrap();

        let expanded = expand_brain_manifest_specs(&home.models_dir(), &manifest_path, brain)
            .expect("portable v56 manifest must expand cleanly");
        assert_eq!(expanded.len(), brain.files.len());
        for (got, expected) in expanded.iter().zip(&brain.files) {
            assert_eq!(got.rel_path, expected.rel_path);
            assert_eq!(got.expected_bytes, expected.expected_bytes);
            assert_eq!(got.sha256, expected.sha256);
        }

        // Also verify an existing external absolute PLE path preserves its byte count in expected_bytes.
        let ext_ple = tmp.join("external_ple.gguf");
        std::fs::write(&ext_ple, b"GGUF_EXT").unwrap();
        let mut dev_val = portable_val;
        dev_val["ple_file"] = serde_json::json!({
            "path": ext_ple.to_string_lossy().to_string(),
            "expected_bytes": 8u64
        });
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&dev_val).unwrap(),
        )
        .unwrap();
        let dev_bundle = expand_brain_manifest_bundle(&home.models_dir(), &manifest_path, brain)
            .expect("existing external PLE must expand cleanly");
        assert_eq!(dev_bundle.external_existing_bytes, 8);
        let sum_with_ext: u64 = dev_bundle
            .specs
            .iter()
            .map(|f| f.expected_bytes)
            .fold(dev_bundle.external_existing_bytes, u64::saturating_add);
        assert!(sum_with_ext > 18_600_000_000);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn foley_pack_readiness_unifies_with_resolve_foley_dir() {
        let catalog = embedded_catalog().unwrap();
        let foley = catalog
            .entries
            .iter()
            .find(|e| e.slot.0 == "foley_pack")
            .unwrap();
        assert_eq!(foley.files.len(), 64);
        assert!(!foley.files.iter().any(|f| f.rel_path == "manifest.json"));
        for forbidden in ["puff_intimate", "puff_subtle", "moan_soft", "contact_air"] {
            assert!(
                !foley.files.iter().any(|f| f.rel_path.contains(forbidden)),
                "foley_pack catalog must not contain private voice clip prefix '{forbidden}'"
            );
        }

        // 1. Real repository root has resources/foley/ -> Ready without copying to models/foley/,
        // and matches model_catalog.json 1-to-1 in file set, byte sizes, and SHA-256 checksums.
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let repo_home = AppHome::from_root(repo_root);
        let expected_repo_foley = repo_root.join("resources").join("foley");
        let mut disk_rel_paths: Vec<String> = Vec::new();
        fn collect_foley_files(base: &Path, dir: &Path, out: &mut Vec<String>) {
            for ent in std::fs::read_dir(dir).unwrap().flatten() {
                let p = ent.path();
                if p.is_dir() {
                    collect_foley_files(base, &p, out);
                } else if p.is_file() {
                    if p.file_name().and_then(|s| s.to_str()) == Some("SOURCES.txt") {
                        continue;
                    }
                    let rel = p
                        .strip_prefix(base)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/");
                    out.push(rel);
                }
            }
        }
        collect_foley_files(&expected_repo_foley, &expected_repo_foley, &mut disk_rel_paths);
        disk_rel_paths.sort();
        let mut catalog_rel_paths: Vec<String> =
            foley.files.iter().map(|f| f.rel_path.clone()).collect();
        catalog_rel_paths.sort();
        assert_eq!(
            disk_rel_paths, catalog_rel_paths,
            "resources/foley/ files must match model_catalog.json foley_pack 1-to-1"
        );
        for f in &foley.files {
            let bytes = std::fs::read(expected_repo_foley.join(&f.rel_path)).unwrap();
            assert_eq!(bytes.len() as u64, f.expected_bytes, "size mismatch for {}", f.rel_path);
            assert_eq!(sha256_bytes_hex(&bytes), f.sha256, "sha256 mismatch for {}", f.rel_path);
        }
        assert_eq!(
            check_slot_status(&repo_home, foley),
            SlotStatus::Ready(expected_repo_foley.clone())
        );
        assert_eq!(
            crate::outputs::voice::binaural_physics::resolve_foley_dir(Some(repo_root)),
            Some(expected_repo_foley.clone())
        );

        // 2. Empty portable AppHome -> Missing with real non-zero byte total.
        let tmp = std::env::temp_dir().join(format!(
            "wife_foley_check_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let empty_home = AppHome::from_root(&tmp);
        empty_home.bootstrap().unwrap();
        assert_eq!(
            crate::outputs::voice::binaural_physics::resolve_foley_dir(Some(empty_home.root())),
            None
        );
        match check_slot_status(&empty_home, foley) {
            SlotStatus::Missing {
                expected_bytes,
                missing_files,
            } => {
                assert_eq!(missing_files, foley.files.len());
                assert!(expected_bytes > 3_000_000);
            }
            SlotStatus::Ready(p) => panic!("empty home should not report foley ready at {p:?}"),
        }

        // 3. Partial models/foley with only neural/ subset must remain Missing AND never pass resolve_foley_dir.
        std::fs::create_dir_all(empty_home.models_foley_dir().join("neural")).unwrap();
        std::fs::write(
            empty_home.models_foley_dir().join("neural/cloth_01.wav"),
            std::fs::read(repo_root.join("resources/foley/neural/cloth_01.wav")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            crate::outputs::voice::binaural_physics::resolve_foley_dir(Some(empty_home.root())),
            None
        );
        assert!(matches!(
            check_slot_status(&empty_home, foley),
            SlotStatus::Missing { missing_files, .. } if missing_files == foley.files.len() - 1
        ));

        // 4. Partial models/foley alongside complete resources/foley must NOT shadow complete resources/foley
        // in EITHER check_slot_status OR runtime resolve_foley_dir.
        let shadowed = tmp.join("shadow_check");
        let shadow_home = AppHome::from_root(&shadowed);
        shadow_home.bootstrap().unwrap();
        std::fs::create_dir_all(shadow_home.models_foley_dir().join("neural")).unwrap();
        std::fs::write(
            shadow_home.models_foley_dir().join("neural/cloth_01.wav"),
            b"partial",
        )
        .unwrap();
        for f in &foley.files {
            let src = expected_repo_foley.join(&f.rel_path);
            let dst = shadowed.join("resources/foley").join(&f.rel_path);
            std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
            std::fs::copy(&src, &dst).unwrap();
        }
        let shadow_expected = shadowed.join("resources/foley");
        assert_eq!(
            crate::outputs::voice::binaural_physics::resolve_foley_dir(Some(shadow_home.root())),
            Some(shadow_expected.clone())
        );
        assert_eq!(
            check_slot_status(&shadow_home, foley),
            SlotStatus::Ready(shadow_expected)
        );

        // 5. Configured model_search_dirs overlay resolves identically in BOTH runtime resolve_foley_dir
        // (called by bootstrap.rs) and check_slot_status (zero split-brain).
        let overlay_root = tmp.join("portable_overlay");
        let overlay_home = AppHome::from_root(&overlay_root);
        overlay_home.bootstrap().unwrap();
        let mut cfg = wife_core::config::WifeConfig::load(overlay_home.root(), None);
        cfg.values.insert(
            "model_search_dirs".into(),
            serde_json::json!([repo_root.to_string_lossy().to_string()]),
        );
        cfg.save().unwrap();
        let runtime_overlay =
            crate::outputs::voice::binaural_physics::resolve_foley_dir(Some(overlay_home.root()))
                .expect("runtime resolve_foley_dir must find configured overlay");
        assert_eq!(
            std::fs::canonicalize(&runtime_overlay).unwrap(),
            std::fs::canonicalize(&expected_repo_foley).unwrap()
        );
        match check_slot_status(&overlay_home, foley) {
            SlotStatus::Ready(dir) => assert_eq!(
                std::fs::canonicalize(dir).unwrap(),
                std::fs::canonicalize(&expected_repo_foley).unwrap()
            ),
            other => panic!("expected Ready for configured foley overlay, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn brain_primary_manifest_expanded_download_fetches_full_dependency_chain() -> Result<()> {
        use std::collections::HashMap;
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let w4m = stub_w4m_bytes();
        let ple = b"GGUF_TEST_PLE_PAYLOAD".to_vec();
        let lora_primary = stub_w4lora_bytes();
        let lora_manifest_only = stub_w4lora_bytes();
        let cvec = stub_w4cv_bytes();
        let mask_bytes = b"{\"layers\":[0,1]}".to_vec();

        let manifest_json = serde_json::json!({
            "model": "wife-qwen4-dl-test",
            "title": "Wife Download Test Brain",
            "backend": "wife_infer_native",
            "architecture": "qwen4_moe_hybrid",
            "w4m_model": {
                "path": "../ours/dl_test/model.w4m",
                "expected_bytes": w4m.len() as u64,
                "header_blake3": "a".repeat(64)
            },
            "ple_file": {
                "path": "../ours/dl_test/ple.gguf",
                "expected_bytes": ple.len() as u64,
                "sha256": sha256_bytes_hex(&ple)
            },
            "mask_dir": "../ours/dl_test/masks",
            "game_mask_dir": "../ours/dl_test/masks",
            "adapters": [
                {
                    "name": "think_ja_in_zh",
                    "path": "../ours/dl_test/adapters/think_ja.w4lora",
                    "language": "ja",
                    "family": "think"
                },
                {
                    "name": "subtitle_ja_to_zh",
                    "path": "../ours/dl_test/adapters/subtitle_ja.w4lora",
                    "language": "ja",
                    "family": "subtitle"
                }
            ],
            "control_vectors_file": {
                "path": "../ours/dl_test/cvec_ja.w4cv",
                "expected_bytes": cvec.len() as u64,
                "sha256": sha256_bytes_hex(&cvec)
            },
            "control_vectors": [
                {"emotion": "happy", "index": 1, "per_unit": 0.7, "max": 0.9}
            ],
            "capabilities": ["chat"],
            "resource_profile": "large_brain",
            "input": crate::engines::models_shelf::current_layout(),
            "thought": "always",
            "protocol": "say"
        });
        let manifest_bytes = serde_json::to_vec_pretty(&manifest_json)?;

        let mut files_map: HashMap<String, Vec<u8>> = HashMap::new();
        files_map.insert(
            "/brains/wife-qwen4-dl-test.managed.json".into(),
            manifest_bytes.clone(),
        );
        files_map.insert("/ours/dl_test/model.w4m".into(), w4m.clone());
        files_map.insert("/ours/dl_test/ple.gguf".into(), ple.clone());
        files_map.insert(
            "/ours/dl_test/adapters/think_ja.w4lora".into(),
            lora_primary.clone(),
        );
        files_map.insert(
            "/ours/dl_test/adapters/subtitle_ja.w4lora".into(),
            lora_manifest_only.clone(),
        );
        files_map.insert("/ours/dl_test/cvec_ja.w4cv".into(), cvec.clone());
        files_map.insert(
            "/ours/dl_test/masks/masks_ja_daily/think_ja.mask.json".into(),
            mask_bytes.clone(),
        );
        let served = Arc::new(files_map);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server_files = Arc::clone(&served);
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let files = Arc::clone(&server_files);
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let Ok(n) = sock.read(&mut buf).await else {
                        return;
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("/");
                    if let Some(body) = files.get(path) {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = sock.write_all(header.as_bytes()).await;
                        let _ = sock.write_all(body).await;
                    } else {
                        let _ = sock
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await;
                    }
                });
            }
        });

        let base_url = format!("http://{addr}");
        let make_spec = |rel: &str, data: &[u8]| ModelFileSpec {
            rel_path: rel.into(),
            expected_bytes: data.len() as u64,
            sha256: sha256_bytes_hex(data),
            mirrors: vec![format!("{base_url}/{rel}")],
        };

        // Intentionally omit subtitle_ja.w4lora from catalog files to verify that
        // expand_brain_manifest_specs discovers and downloads manifest-declared dependencies!
        let entry = ModelCatalogEntry {
            slot: ModelSlotId("brain_primary".into()),
            on_demand: false,
            id: "wife-qwen4-dl-test".into(),
            rel_dir: ".".into(),
            managed_manifest: Some("brains/wife-qwen4-dl-test.managed.json".into()),
            files: vec![
                make_spec("brains/wife-qwen4-dl-test.managed.json", &manifest_bytes),
                make_spec("ours/dl_test/model.w4m", &w4m),
                make_spec("ours/dl_test/ple.gguf", &ple),
                make_spec("ours/dl_test/adapters/think_ja.w4lora", &lora_primary),
                make_spec("ours/dl_test/cvec_ja.w4cv", &cvec),
                make_spec(
                    "ours/dl_test/masks/masks_ja_daily/think_ja.mask.json",
                    &mask_bytes,
                ),
            ],
        };

        let tmp = std::env::temp_dir().join(format!(
            "wife_brain_dl_test_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = AppHome::from_root(&tmp);
        home.bootstrap()?;
        assert!(matches!(
            check_slot_status(&home, &entry),
            SlotStatus::Missing { .. }
        ));

        let ready_dir = download_entry(&home, &entry, None).await?;
        assert_eq!(ready_dir, home.models_brains_dir());
        assert_eq!(
            check_slot_status(&home, &entry),
            SlotStatus::Ready(home.models_brains_dir())
        );
        assert!(home
            .models_dir()
            .join("ours/dl_test/adapters/subtitle_ja.w4lora")
            .is_file());
        assert!(home.models_brains_dir().join(".verified.json").is_file());

        // P1-3 regression: corrupt BOTH a SHA-256-pinned file (same byte length, flipped magic)
        // AND a manifest-only file (expected_bytes == 0, empty sha256) in place, then re-run
        // download_entry and verify it repairs both instead of deadlocking.
        let w4m_path = home.models_dir().join("ours/dl_test/model.w4m");
        let mut corrupt_w4m = vec![0x55u8; w4m.len()];
        corrupt_w4m[0] = 0xff;
        std::fs::write(&w4m_path, &corrupt_w4m)?;
        let extra_lora_path = home
            .models_dir()
            .join("ours/dl_test/adapters/subtitle_ja.w4lora");
        std::fs::write(&extra_lora_path, vec![0x77u8; lora_manifest_only.len()])?;
        assert!(matches!(
            check_slot_status(&home, &entry),
            SlotStatus::Missing { .. }
        ));
        let repaired_dir = download_entry(&home, &entry, None).await?;
        assert_eq!(repaired_dir, home.models_brains_dir());
        assert_eq!(
            check_slot_status(&home, &entry),
            SlotStatus::Ready(home.models_brains_dir())
        );
        assert_eq!(std::fs::read(&w4m_path)?, w4m);
        assert_eq!(std::fs::read(&extra_lora_path)?, lora_manifest_only);

        server.abort();
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }
}
