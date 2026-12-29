//! Headless desktop settings operations: native file pickers, hardware/brain/addon discovery,
//! iGPU offload registry control, Windows Sandbox setup, and policy persistence.
//! Zero `egui` dependency.

use crate::state::WifeUiState;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    process::Command,
    sync::LazyLock,
};
use wife_core::{
    autostart::{AutoStartBackend, GPU_PREFERENCES},
    config::WifeConfig,
};
use wife_i18n::{his, ErrKey, UiKey};
use wife_services::{
    gpu_mem::{
        exe_file_name, is_excluded_igpu_candidate, normalize_exe_path, sample_live_gpu_processes,
        LiveGpuProcessSnapshot,
    },
    her_sandbox::{
        launch_enable_windows_sandbox_elevated, prepare_her_sandbox_dirs_with_memory,
        sandbox_feature_status,
    },
    her_world::HerWorldConfig,
    models_shelf,
};

const EMBEDDED_CLOUD_PROVIDERS_JSON: &str = include_str!("../assets/cloud_providers.json");

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CloudProviderPreset {
    pub id: String,
    pub base_url: String,
    pub key_env: String,
    #[serde(default)]
    pub models_endpoint: String,
    #[serde(default)]
    pub models: Vec<String>,
}

/// Loads cloud provider presets from `<project_root>/config/cloud_providers.json` or
/// `<project_root>/resources/cloud_providers.json`, falling back to the embedded JSON resource.
pub fn load_cloud_provider_presets(project_root: Option<&Path>) -> Vec<CloudProviderPreset> {
    if let Some(root) = project_root {
        for rel in ["config/cloud_providers.json", "resources/cloud_providers.json"] {
            let candidate = root.join(rel);
            if let Ok(raw) = std::fs::read_to_string(&candidate) {
                if let Ok(parsed) = serde_json::from_str::<Vec<CloudProviderPreset>>(
                    raw.trim_start_matches(wife_core::text::BOM),
                ) {
                    if !parsed.is_empty() {
                        return parsed;
                    }
                }
            }
        }
    }
    serde_json::from_str::<Vec<CloudProviderPreset>>(EMBEDDED_CLOUD_PROVIDERS_JSON)
        .unwrap_or_default()
}

pub static CLOUD_PROVIDERS: LazyLock<
    Vec<(&'static str, &'static str, &'static str, &'static [&'static str])>,
> = LazyLock::new(|| {
    load_cloud_provider_presets(None)
        .into_iter()
        .map(|preset| {
            let id: &'static str = Box::leak(preset.id.into_boxed_str());
            let base_url: &'static str = Box::leak(preset.base_url.into_boxed_str());
            let key_env: &'static str = Box::leak(preset.key_env.into_boxed_str());
            let models_vec: Vec<&'static str> = preset
                .models
                .into_iter()
                .map(|m| &*Box::leak(m.into_boxed_str()))
                .collect();
            let models: &'static [&'static str] = Box::leak(models_vec.into_boxed_slice());
            (id, base_url, key_env, models)
        })
        .collect()
});

const GPU_VALUE: &str = "GpuPreference=1;";

/// Live runtime status of a configured iGPU offload rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IgpuRuntimeState {
    RunningIgpu,
    RunningDgpu,
    Stopped,
    PrefMissing,
}

impl IgpuRuntimeState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RunningIgpu => "running_igpu",
            Self::RunningDgpu => "running_dgpu",
            Self::Stopped => "stopped",
            Self::PrefMissing => "pref_missing",
        }
    }
}

/// Live discrete-GPU VRAM consumer offered as a one-click iGPU offload candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IgpuCandidateItem {
    pub name: String,
    pub path: String,
    pub dgpu_mib: u64,
}

/// Configured iGPU offload app annotated with real-time runtime status and dGPU VRAM usage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IgpuAssignedItem {
    pub path: String,
    pub name: String,
    pub assigned: bool,
    pub state: IgpuRuntimeState,
    pub dgpu_mib: u64,
}

/// Live probe snapshot used to classify an app's iGPU offload runtime state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IgpuRuntimeProbe {
    pub pref_applied: bool,
    pub is_running: bool,
    pub dgpu_mib: u64,
}

pub fn classify_igpu_runtime_state(probe: IgpuRuntimeProbe) -> IgpuRuntimeState {
    if !probe.pref_applied {
        IgpuRuntimeState::PrefMissing
    } else if !probe.is_running && probe.dgpu_mib == 0 {
        IgpuRuntimeState::Stopped
    } else if probe.dgpu_mib > 0 {
        IgpuRuntimeState::RunningDgpu
    } else {
        IgpuRuntimeState::RunningIgpu
    }
}

/// Builds live selectable candidates holding discrete-GPU VRAM, excluding Wife's own exe,
/// core Windows shell/DWM/IME executables, and apps already in `assigned_paths`.
pub fn build_igpu_candidates(
    snapshot: &LiveGpuProcessSnapshot,
    assigned_paths: &[String],
    self_exe: Option<&Path>,
) -> Vec<IgpuCandidateItem> {
    let assigned_norm: Vec<String> = assigned_paths
        .iter()
        .map(|p| normalize_exe_path(p))
        .collect();
    snapshot
        .dgpu_processes
        .iter()
        .filter(|p| p.dgpu_mib > 0)
        .filter(|p| !is_excluded_igpu_candidate(&p.path, self_exe))
        .filter(|p| {
            let norm = normalize_exe_path(&p.path);
            !assigned_norm.iter().any(|a| a == &norm)
        })
        .take(24)
        .map(|p| IgpuCandidateItem {
            name: p.name.clone(),
            path: p.path.clone(),
            dgpu_mib: p.dgpu_mib,
        })
        .collect()
}

/// Annotates each configured iGPU offload app with its real live runtime status and dGPU VRAM usage.
pub fn build_igpu_assigned(
    gpu_status: &BTreeMap<String, bool>,
    snapshot: &LiveGpuProcessSnapshot,
) -> Vec<IgpuAssignedItem> {
    let dgpu_map: HashMap<String, u64> = snapshot
        .dgpu_processes
        .iter()
        .map(|p| (normalize_exe_path(&p.path), p.dgpu_mib))
        .collect();
    gpu_status
        .iter()
        .map(|(path, &pref_applied)| {
            let norm = normalize_exe_path(path);
            let dgpu_mib = dgpu_map.get(&norm).copied().unwrap_or(0);
            let is_running = snapshot.running_exe_paths.contains(&norm) || dgpu_mib > 0;
            let state = classify_igpu_runtime_state(IgpuRuntimeProbe {
                pref_applied,
                is_running,
                dgpu_mib,
            });
            IgpuAssignedItem {
                path: path.clone(),
                name: exe_file_name(path),
                assigned: pref_applied,
                state,
                dgpu_mib,
            }
        })
        .collect()
}

/// Refreshes live discrete-GPU VRAM processes, running process table, and Windows GPU preference registry status
/// using native Win32/DXGI/CUDA/PDH APIs (zero PowerShell subprocesses).
pub fn refresh_igpu_processes(st: &mut WifeUiState) {
    let dp = &mut st.devices;
    dp.igpu_snapshot = sample_live_gpu_processes();
    dp.gpu_status.clear();
    for path in st.config.get_string_list("igpu_offload_programs") {
        dp.gpu_status.insert(
            path.clone(),
            GPU_PREFERENCES.query(&path).ok().flatten().as_deref() == Some(GPU_VALUE),
        );
    }
}

fn windows_paths(script: &str) -> Result<Vec<PathBuf>> {
    let mut command = Command::new("powershell.exe");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let out = command
        .args([
            "-NoProfile",
            "-STA",
            "-Command",
            &format!("[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);{script}"),
        ])
        .output()?;
    ensure!(
        out.status.success(),
        "{}",
        his().error(ErrKey::ErrorPickerFailed)
    );
    Ok(String::from_utf8(out.stdout)?
        .lines()
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .collect())
}

pub fn pick_files(filter: &str, multi: bool) -> Result<Vec<PathBuf>> {
    let escaped = filter.replace('\'', "''");
    windows_paths(&format!(
        "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; $d.Filter='{escaped}'; $d.Multiselect=${multi}; if ($d.ShowDialog() -eq 'OK') {{$d.FileNames}}"
    ))
}

pub fn pick_folder() -> Result<Option<PathBuf>> {
    let desc = his()
        .text(UiKey::SettingsFolderPickerDesc)
        .into_string()
        .replace('\'', "''");
    let paths = windows_paths(&format!(
        "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description='{desc}'; if ($d.ShowDialog() -eq 'OK') {{$d.SelectedPath}}"
    ))?;
    Ok(paths.into_iter().next())
}

pub fn display_path(path: &Path) -> String {
    path.to_string_lossy().trim_start_matches(r"\\?\").into()
}

pub fn refresh(st: &mut WifeUiState) {
    st.refresh_hardware_devices();
    st.refresh_voiceprint_status();
    st.refresh_discovered_addons();
    st.refresh_model_catalog_status();
    let dp = &mut st.devices;
    let mut brains = Vec::new();
    let mut seen_paths = std::collections::HashSet::new();
    for shelf in models_shelf::brain_search_dirs(&st.project_root, Some(&st.config)) {
        if let Ok(items) = models_shelf::offered_brains(&shelf) {
            for item in items {
                if seen_paths.insert(item.manifest_path.clone()) {
                    brains.push(item);
                }
            }
        }
    }
    dp.brains = brains;
    dp.world = HerWorldConfig::from_wife_config(&st.config)
        .map(|w| (display_path(&w.server_dir), display_path(&w.save_dir)));
    dp.sandbox_available = sandbox_feature_status().available;
    refresh_igpu_processes(st);
}

pub(crate) fn gpu(
    cfg: &mut WifeConfig,
    reg: &dyn AutoStartBackend,
    path: &str,
    enable: bool,
) -> Result<()> {
    ensure!(
        Path::new(path).is_absolute() && path.to_ascii_lowercase().ends_with(".exe"),
        "{}",
        his().error(ErrKey::ErrorSelectExe)
    );
    let mut paths = cfg.get_string_list("igpu_offload_programs");
    paths.retain(|p| !p.eq_ignore_ascii_case(path));
    if enable {
        reg.set(path, GPU_VALUE)?;
        ensure!(
            reg.query(path)?.as_deref() == Some(GPU_VALUE),
            "{}",
            his().error(ErrKey::ErrorGpuPrefNotSaved)
        );
        paths.push(path.to_owned());
    } else {
        reg.delete(path)?;
    }
    cfg.values
        .insert("igpu_offload_programs".into(), json!(paths));
    cfg.save()
}

pub fn toggle_igpu_app(st: &mut WifeUiState, path: &str, enable: bool) {
    match gpu(&mut st.config, &GPU_PREFERENCES, path, enable) {
        Ok(()) => {
            refresh_igpu_processes(st);
        }
        Err(e) => {
            st.status_message = his()
                .fmt_settings_igpu_update_fail(&e.to_string())
                .into_string();
        }
    }
}

pub fn toggle_sandbox(st: &mut WifeUiState, enabled: bool) {
    st.config
        .values
        .insert("her_sandbox_enabled".into(), json!(enabled));
    if enabled {
        let sandbox_root = st.project_root.join("data").join("her_sandbox");
        let configured_mem = st
            .config
            .values
            .get("her_sandbox_memory_mb")
            .and_then(|v| v.as_u64())
            .and_then(|m| u32::try_from(m).ok());
        match prepare_her_sandbox_dirs_with_memory(&st.project_root, &sandbox_root, configured_mem) {
            Ok(wsb) => {
                st.status_message = his()
                    .fmt_settings_sandbox_ready(&display_path(&wsb))
                    .into_string();
            }
            Err(e) => {
                st.status_message = his()
                    .fmt_settings_sandbox_init_fail(&e.to_string())
                    .into_string();
            }
        }
    }
    save_policy(st);
}

pub fn launch_enable_sandbox(st: &mut WifeUiState) {
    match launch_enable_windows_sandbox_elevated() {
        Ok(()) => {
            st.status_message = his()
                .text(UiKey::SettingsSandboxElevatedStarted)
                .into_string();
        }
        Err(e) => {
            st.status_message = his()
                .fmt_settings_sandbox_elevated_fail(&e.to_string())
                .into_string();
        }
    }
}

pub(crate) fn save_policy(st: &mut WifeUiState) {
    if let Err(err) = st.config.save() {
        tracing::warn!(context = "save_policy", error = %err, "failed to persist wife config");
        st.status_message = his().fmt_error_config_save(&err.to_string()).into_string();
        return;
    }
    st.refresh_requirements();
    st.notify_policy_updated();
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_services::lookup::parse_discovered_models;

    #[test]
    fn test_cloud_providers_loaded_from_external_json_and_model_discovery_parser() {
        let presets = load_cloud_provider_presets(None);
        assert!(presets.iter().any(|p| p.id == "OpenAI" && p.base_url == "https://api.openai.com/v1"));
        assert!(presets.iter().any(|p| p.id == "custom_openai"));
        assert_eq!(CLOUD_PROVIDERS.len(), presets.len());

        let openai_models = parse_discovered_models(&json!({
            "data": [{"id": "model-b"}, {"id": "model-a"}, {"id": "model-b"}]
        }));
        assert_eq!(openai_models, vec!["model-a".to_string(), "model-b".to_string()]);

        let gemini_models = parse_discovered_models(&json!({
            "models": [{"name": "models/gemini-pro"}, {"name": "models/gemini-flash"}]
        }));
        assert_eq!(gemini_models, vec!["gemini-flash".to_string(), "gemini-pro".to_string()]);
    }

    #[test]
    fn igpu_candidates_filter_self_shell_and_assigned_and_assigned_reports_all_4_states() {
        use std::collections::HashSet;
        use wife_services::gpu_mem::DgpuProcessUsage;

        const MIB: u64 = 1024 * 1024;
        let self_exe = Path::new(r"C:\Apps\Wife\Wife.exe");
        let chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe";
        let discord = r"C:\Apps\Discord\Discord.exe";
        let edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe";
        let spotify = r"C:\Apps\Spotify\Spotify.exe";
        let slack = r"C:\Apps\Slack\slack.exe";
        let dwm = r"C:\Windows\System32\dwm.exe";
        let explorer = r"C:\Windows\explorer.exe";

        let mut running = HashSet::new();
        for p in [chrome, discord, edge, slack, dwm, explorer, r"C:\Apps\Wife\Wife.exe"] {
            running.insert(normalize_exe_path(p));
        }

        let snapshot = LiveGpuProcessSnapshot {
            dgpu_processes: vec![
                DgpuProcessUsage {
                    name: "Wife.exe".into(),
                    path: r"C:\Apps\Wife\Wife.exe".into(),
                    dgpu_bytes: 9000 * MIB,
                    dgpu_mib: 9000,
                },
                DgpuProcessUsage {
                    name: "dwm.exe".into(),
                    path: dwm.into(),
                    dgpu_bytes: 600 * MIB,
                    dgpu_mib: 600,
                },
                DgpuProcessUsage {
                    name: "chrome.exe".into(),
                    path: chrome.into(),
                    dgpu_bytes: 412 * MIB,
                    dgpu_mib: 412,
                },
                DgpuProcessUsage {
                    name: "Discord.exe".into(),
                    path: discord.into(),
                    dgpu_bytes: 185 * MIB,
                    dgpu_mib: 185,
                },
                DgpuProcessUsage {
                    name: "explorer.exe".into(),
                    path: explorer.into(),
                    dgpu_bytes: 90 * MIB,
                    dgpu_mib: 90,
                },
            ],
            running_exe_paths: running,
        };

        let mut gpu_status = BTreeMap::new();
        gpu_status.insert(edge.to_string(), true); // running, 0 dGPU -> running_igpu
        gpu_status.insert(discord.to_string(), true); // running, 185 MiB dGPU -> running_dgpu
        gpu_status.insert(spotify.to_string(), true); // not running -> stopped
        gpu_status.insert(slack.to_string(), false); // registry missing -> pref_missing

        let assigned_paths: Vec<String> = gpu_status.keys().cloned().collect();
        let candidates = build_igpu_candidates(&snapshot, &assigned_paths, Some(self_exe));
        // Excludes Wife.exe, dwm.exe, explorer.exe, and Discord.exe (already assigned).
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].name, "chrome.exe");
        assert_eq!(candidates[0].dgpu_mib, 412);

        let assigned = build_igpu_assigned(&gpu_status, &snapshot);
        assert_eq!(assigned.len(), 4);

        let by_name = |n: &str| assigned.iter().find(|a| a.name == n).unwrap();
        let edge_item = by_name("msedge.exe");
        assert_eq!(edge_item.state, IgpuRuntimeState::RunningIgpu);
        assert_eq!(edge_item.state.as_str(), "running_igpu");
        assert_eq!(edge_item.dgpu_mib, 0);

        let discord_item = by_name("Discord.exe");
        assert_eq!(discord_item.state, IgpuRuntimeState::RunningDgpu);
        assert_eq!(discord_item.state.as_str(), "running_dgpu");
        assert_eq!(discord_item.dgpu_mib, 185);

        let spotify_item = by_name("Spotify.exe");
        assert_eq!(spotify_item.state, IgpuRuntimeState::Stopped);
        assert_eq!(spotify_item.state.as_str(), "stopped");
        assert_eq!(spotify_item.dgpu_mib, 0);

        let slack_item = by_name("slack.exe");
        assert_eq!(slack_item.state, IgpuRuntimeState::PrefMissing);
        assert_eq!(slack_item.state.as_str(), "pref_missing");
        assert!(!slack_item.assigned);
    }
}
