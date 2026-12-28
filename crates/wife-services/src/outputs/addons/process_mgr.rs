//! Layer 2b (`outputs/addons/process_mgr`): `wife-addon.json` manifest discovery and child process lifecycle.

use anyhow::{anyhow, Result};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::outputs::addons::frame::{
    is_valid_addon_id, ADDON_MANIFEST_NAME,
    MOBILE_ADDON_ID,
};

const KEEP_ENV_KEYS: &[&str] = &[
    "systemroot",
    "windir",
    "systemdrive",
    "comspec",
    "path",
    "pathext",
    "temp",
    "tmp",
    "userprofile",
    "appdata",
    "localappdata",
    "programdata",
    "programfiles",
    "programfiles(x86)",
    "public",
    "homedrive",
    "homepath",
    "username",
    "userdomain",
    "processor_architecture",
    "number_of_processors",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddonEntrypoint {
    pub entrypoint: PathBuf,
    pub args: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddonManifest {
    pub manifest_path: PathBuf,
    pub addon_dir: PathBuf,
    pub schema_version: u32,
    pub addon_id: String,
    pub name: String,
    pub description: String,
    pub settings: Option<AddonEntrypoint>,
    pub background: Option<AddonEntrypoint>,
    pub binding_file: Option<PathBuf>,
    pub decisions: HashMap<String, PathBuf>,
    pub adapter: Option<PathBuf>,
    pub voice_bank: String,
}

#[derive(Debug, Default)]
pub struct DiscoveryResult {
    pub addons: Vec<AddonManifest>,
    pub errors: Vec<(PathBuf, String)>,
}

pub fn load_addon_manifest(path: &Path) -> Result<AddonManifest> {
    let manifest_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let addon_dir = manifest_path
        .parent()
        .ok_or_else(|| anyhow!("manifest has no parent directory"))?
        .to_path_buf();
    let raw = std::fs::read_to_string(&manifest_path)?;
    let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
    let data: Value = serde_json::from_str(clean)?;
    let obj = data
        .as_object()
        .ok_or_else(|| anyhow!("wife-addon.json must be a JSON object"))?;

    let addon_id = obj
        .get("addon_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if !is_valid_addon_id(&addon_id) {
        return Err(anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonBadId)));
    }

    let parse_entry = |key: &str| -> Option<AddonEntrypoint> {
        let sec = obj.get(key)?.as_object()?;
        let ep = sec.get("entrypoint")?.as_str()?.trim();
        if ep.is_empty() {
            return None;
        }
        let args = sec
            .get("args")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Some(AddonEntrypoint {
            entrypoint: addon_dir.join(ep),
            args,
        })
    };

    let settings = parse_entry("settings");
    let background = parse_entry("background");
    if settings.is_none() && background.is_none() {
        return Err(anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonNoEntry)));
    }

    let binding_file = obj
        .get("binding")
        .and_then(|v| v.get("file"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| addon_dir.join(s));

    let mut decisions = HashMap::new();
    if let Some(dec_map) = obj.get("decisions").and_then(|v| v.as_object()) {
        for (task, rel) in dec_map {
            if let Some(s) = rel.as_str() {
                decisions.insert(task.clone(), addon_dir.join(s));
            }
        }
    }

    let adapter = obj
        .get("adapter")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| addon_dir.join(s));

    let default_name = addon_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&addon_id)
        .to_string();
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&default_name)
        .to_string();

    Ok(AddonManifest {
        manifest_path,
        addon_dir,
        schema_version: obj
            .get("schema_version")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32,
        addon_id,
        name,
        description: obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        settings,
        background,
        binding_file,
        decisions,
        adapter,
        voice_bank: obj
            .get("voice_bank")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
    })
}

fn is_os_temp_dir(path: &Path) -> bool {
    let temp = std::env::temp_dir();
    if path == temp {
        return true;
    }
    match (std::fs::canonicalize(path), std::fs::canonicalize(&temp)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Scans registered manifests (highest priority) plus one-folder-deep `*/wife-addon.json`
/// under each search root, deduplicating by `addon_id`.
pub fn desktop_addons(cfg:&wife_core::config::WifeConfig)->Vec<AddonManifest>{
    let mut roots=vec![cfg.project_root.join("addons"),cfg.data_dir.join("addons")];
    if let Some(parent)=cfg.project_root.parent(){
        if !is_os_temp_dir(parent) {
            roots.extend([parent.to_owned(),parent.join("WifeAddons")]);
        }
    }
    let registered=cfg.get_string_list("registered_addons").into_iter().map(|s|{
        let path=wife_core::config::resolve_project_path(s,&cfg.project_root);
        if path.is_dir(){path.join(ADDON_MANIFEST_NAME)}else{path}
    }).collect::<Vec<_>>();
    discover_addons(&roots,&registered).addons
}

pub fn discover_addons(search_roots: &[PathBuf], registered: &[PathBuf]) -> DiscoveryResult {
    let mut candidates: Vec<PathBuf> = Vec::new();
    candidates.extend(registered.iter().cloned());

    for root in search_roots {
        if !root.is_dir() {
            continue;
        }
        let direct = root.join(ADDON_MANIFEST_NAME);
        if direct.is_file() {
            candidates.push(direct);
        }
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .filter(|e| e.file_type().is_ok_and(|ft| ft.is_dir() || ft.is_symlink()))
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for sub in subdirs {
                let m = sub.join(ADDON_MANIFEST_NAME);
                if m.is_file() {
                    candidates.push(m);
                }
            }
        }
    }

    let mut seen_paths = HashSet::new();
    let mut seen_ids = HashSet::new();
    let mut result = DiscoveryResult::default();
    for path in candidates {
        let canon = std::fs::canonicalize(&path).unwrap_or(path);
        if !seen_paths.insert(canon.clone()) {
            continue;
        }
        match load_addon_manifest(&canon) {
            Ok(manifest) => {
                if manifest.addon_id == MOBILE_ADDON_ID
                    || manifest.addon_id.replace(['-','_'],"").eq_ignore_ascii_case("vrwife")
                    || manifest.name.eq_ignore_ascii_case("VRWife"){continue;}
                if seen_ids.insert(manifest.addon_id.clone()) {
                    result.addons.push(manifest);
                }
            }
            Err(err) => {
                result.errors.push((canon, err.to_string()));
            }
        }
    }
    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchKind {
    Background,
    Settings,
}

/// Manages on-demand subprocess start/stop for discovered add-ons (cleans up on drop).
pub struct AddonProcessManager {
    children: RwLock<HashMap<String, Child>>,
    wife_root: RwLock<Option<PathBuf>>,
}

impl Default for AddonProcessManager {
    fn default() -> Self {
        Self::new(None)
    }
}

impl AddonProcessManager {
    pub fn new(wife_root: Option<PathBuf>) -> Self {
        Self {
            children: RwLock::new(HashMap::new()),
            wife_root: RwLock::new(wife_root),
        }
    }

    pub fn set_wife_root(&self, root: PathBuf) {
        *self.wife_root.write() = Some(root);
    }

    fn resolve_command(&self, manifest: &AddonManifest, entry: &AddonEntrypoint) -> Result<Command> {
        let prog = &entry.entrypoint;
        if !prog.is_file() {
            return Err(anyhow!("{}", wife_i18n::his().fmt_error_svc_addon_no_prog(&prog.display().to_string())));
        }
        let ext = prog
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut cmd = if ext == "py" || ext == "pyw" {
            let py = self
                .find_python(&manifest.addon_dir)
                .unwrap_or_else(|| PathBuf::from("python"));
            let mut c = Command::new(py);
            c.arg(prog);
            c
        } else if ext == "cmd" || ext == "bat" {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(prog);
            c
        } else {
            Command::new(prog)
        };
        cmd.args(&entry.args)
            .current_dir(&manifest.addon_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .env_clear();
        for (k, v) in std::env::vars() {
            if KEEP_ENV_KEYS.contains(&k.to_ascii_lowercase().as_str()) {
                cmd.env(k, v);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        Ok(cmd)
    }

    fn find_python(&self, addon_dir: &Path) -> Option<PathBuf> {
        let mut candidates = vec![
            addon_dir.join(".venv").join("Scripts").join("python.exe"),
            addon_dir.join("runtime").join("Scripts").join("python.exe"),
        ];
        if let Some(root) = self.wife_root.read().as_ref() {
            candidates.push(root.join("runtime").join("Scripts").join("python.exe"));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    pub fn start_addon(&self, manifest: &AddonManifest, kind: LaunchKind) -> Result<u32> {
        anyhow::ensure!(manifest.addon_id != MOBILE_ADDON_ID, "{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonMobileBuiltin));
        // Return existing PID if already alive
        {
            let mut map = self.children.write();
            if let Some(child) = map.get_mut(&manifest.addon_id) {
                if matches!(child.try_wait(), Ok(None)) {
                    return Ok(child.id());
                }
                map.remove(&manifest.addon_id);
            }
        }
        let entry = match kind {
            LaunchKind::Background => manifest.background.as_ref(),
            LaunchKind::Settings => manifest.settings.as_ref(),
        }
        .ok_or_else(|| anyhow!("{}", wife_i18n::his().fmt_error_svc_addon_no_kind_entry(&format!("{kind:?}"), &manifest.addon_id)))?;

        let mut cmd = self.resolve_command(manifest, entry)?;
        let child = cmd.spawn()?;
        let pid = child.id();
        self.children.write().insert(manifest.addon_id.clone(), child);
        Ok(pid)
    }

    pub fn start_background_addons(&self, manifests: &[AddonManifest]) -> Vec<(String, Result<u32>)> {
        let mut started = Vec::new();
        for m in manifests {
            if m.background.is_some() {
                started.push((m.addon_id.clone(), self.start_addon(m, LaunchKind::Background)));
            }
        }
        started
    }

    pub fn is_running(&self, addon_id: &str) -> bool {
        let mut map = self.children.write();
        if let Some(child) = map.get_mut(addon_id) {
            if matches!(child.try_wait(), Ok(None)) {
                return true;
            }
            map.remove(addon_id);
        }
        false
    }

    pub fn stop_addon(&self, addon_id: &str) -> Result<bool> {
        let child = self.children.write().remove(addon_id);
        if let Some(mut c) = child {
            let pid = c.id();
            wife_core::proc::kill_tree(pid);
            let _ = c.kill();
            let _ = c.wait();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn stop_all(&self) {
        let mut all = std::mem::take(&mut *self.children.write());
        for (_, mut child) in all.drain() {
            let pid = child.id();
            wife_core::proc::kill_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub fn running_addons(&self) -> Vec<String> {
        let mut map = self.children.write();
        map.retain(|_, c| matches!(c.try_wait(), Ok(None)));
        map.keys().cloned().collect()
    }
}

impl Drop for AddonProcessManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}
