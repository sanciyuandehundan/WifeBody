//! Windows Sandbox (`.wsb`) configuration generator, lifecycle manager, mailbox IPC, and hard
//! install permission gate (`PreferencePolicy::her_sandbox_install_allowed`).

use anyhow::{bail, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wife_core::config::write_text_atomic;
use wife_mind::policy::{EffectivePolicy, PolicyAuthority, PreferencePolicy};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    SetWindowPos, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER,
};

pub const DEFAULT_VGPU: &str = "Disable";
pub const MIN_SANDBOX_MEMORY_MB: u32 = 2048;
pub const MAX_SANDBOX_MEMORY_MB: u32 = 16384;
pub const SIGN_IN_TIMEOUT_SECS: u64 = 180;
pub const HER_GAMES_FOLDER: &str = "HerGames";
pub const SANDBOX_AGENT_PS1_NAME: &str = "agent.ps1";
pub const SANDBOX_AGENT_PATH: &str = r"C:\her\agent\agent.ps1";
pub const HER_SANDBOX_DESKTOP: &str = r"C:\Users\WDAGUtilityAccount\Desktop\HerGames";
pub const SANDBOX_AGENT_PS1_SRC: &str = include_str!("her_sandbox_agent.ps1");
pub const OFF_SCREEN_POS: i32 = -32000;

/// Queries host total physical RAM in MiB via Win32 `GlobalMemoryStatusEx`.
#[cfg(windows)]
pub fn host_physical_memory_mb() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys > 0 {
        Some(status.ullTotalPhys / (1024 * 1024))
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn host_physical_memory_mb() -> Option<u64> {
    None
}

/// Dynamically computes Windows Sandbox memory allocation (MiB) from explicit `WifeConfig` override
/// or 25% of host physical RAM (clamped to `[2048, 16384]` MiB, rounded to 512 MiB increments).
/// Fails closed if neither `configured_mb` nor host physical RAM query succeeds.
pub fn recommended_sandbox_memory_mb(configured_mb: Option<u32>) -> Result<u32> {
    if let Some(mb) = configured_mb.filter(|&m| m >= MIN_SANDBOX_MEMORY_MB) {
        return Ok(mb.min(MAX_SANDBOX_MEMORY_MB));
    }
    let total_mb = host_physical_memory_mb()
        .ok_or_else(|| anyhow::anyhow!("unable to query host physical memory for Windows Sandbox"))?;
    let quarter = (total_mb / 4) as u32;
    let rounded = (quarter / 512) * 512;
    Ok(rounded.clamp(MIN_SANDBOX_MEMORY_MB, MAX_SANDBOX_MEMORY_MB))
}

fn windows_system32_dir() -> Option<PathBuf> {
    std::env::var_os("WINDIR")
        .or_else(|| std::env::var_os("SystemRoot"))
        .map(|root| PathBuf::from(root).join("System32"))
}

pub fn find_powershell_exe() -> PathBuf {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("powershell.exe");
            if cand.is_file() {
                return cand;
            }
        }
    }
    if let Some(sys32) = windows_system32_dir() {
        let cand = sys32
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("powershell.exe")
}

pub fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn find_wsb_exe() -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("wsb.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let mut fallbacks = Vec::new();
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        fallbacks.push(
            PathBuf::from(local)
                .join("Microsoft")
                .join("WindowsApps")
                .join("wsb.exe"),
        );
    }
    if let Some(sys32) = windows_system32_dir() {
        fallbacks.push(sys32.join("wsb.exe"));
    }
    fallbacks.into_iter().find(|p| p.is_file())
}

pub fn find_windows_sandbox_exe() -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("WindowsSandbox.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    windows_system32_dir()
        .map(|sys32| sys32.join("WindowsSandbox.exe"))
        .filter(|p| p.is_file())
}

/// Local Windows Sandbox feature probe result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxFeatureStatus {
    pub available: bool,
    pub wsb_exe: Option<PathBuf>,
    pub windows_sandbox_exe: Option<PathBuf>,
}

/// Checks whether Windows Sandbox is enabled locally (`wsb.exe` or `WindowsSandbox.exe` via PATH / `%WINDIR%\System32`).
pub fn sandbox_feature_status() -> SandboxFeatureStatus {
    let wsb_exe = find_wsb_exe();
    let windows_sandbox_exe = find_windows_sandbox_exe();
    let available = wsb_exe.is_some() || windows_sandbox_exe.is_some();
    SandboxFeatureStatus {
        available,
        wsb_exe,
        windows_sandbox_exe,
    }
}

/// Launches an elevated UAC PowerShell prompt to enable Windows Sandbox directly via Win32 `ShellExecuteW`.
pub fn launch_enable_windows_sandbox_elevated() -> Result<()> {
    let msg = wife_i18n::global()
        .for_lang(wife_i18n::his().lang())
        .text(wife_i18n::PromptKey::SandboxElevEnabledMsg);
    let safe_msg = msg.as_str().replace('\'', "''");
    let params = format!(
        "-NoProfile -ExecutionPolicy Bypass -Command \"Enable-WindowsOptionalFeature -Online -FeatureName Containers-DisposableClientVM -All -NoRestart; Write-Host '{safe_msg}'; Pause\""
    );
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        let to_wide = |s: &str| -> Vec<u16> {
            std::ffi::OsStr::new(s).encode_wide().chain(Some(0)).collect()
        };
        let verb = to_wide("runas");
        let ps_exe = find_powershell_exe();
        let file = to_wide(&ps_exe.to_string_lossy());
        let args = to_wide(&params);
        let code = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                args.as_ptr(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            )
        } as isize;
        if code <= 32 {
            bail!("ShellExecuteW runas failed with code {code}");
        }
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        let _ = params;
        bail!("Windows Sandbox elevation is only supported on Windows");
    }
}

/// Creates `agent`/`box`/`games`/`policy` directories, materializes the embedded pure-ASCII
/// sandbox agent, and writes the `.wsb` config file, returning its path.
pub fn prepare_her_sandbox_dirs(_body_root: &Path, sandbox_root: &Path) -> Result<PathBuf> {
    prepare_her_sandbox_dirs_with_memory(_body_root, sandbox_root, None)
}

pub fn prepare_her_sandbox_dirs_with_memory(
    _body_root: &Path,
    sandbox_root: &Path,
    configured_memory_mb: Option<u32>,
) -> Result<PathBuf> {
    let agent_dir = sandbox_root.join("agent");
    let box_dir = sandbox_root.join("box");
    let games_dir = sandbox_root.join("games");
    let policy_dir = sandbox_root.join("policy");
    std::fs::create_dir_all(&agent_dir)?;
    std::fs::create_dir_all(box_dir.join("in"))?;
    std::fs::create_dir_all(box_dir.join("out"))?;
    std::fs::create_dir_all(&games_dir)?;
    std::fs::create_dir_all(&policy_dir)?;
    write_text_atomic(&agent_dir.join(SANDBOX_AGENT_PS1_NAME), SANDBOX_AGENT_PS1_SRC)?;
    let install_flag = policy_dir.join("install");
    if !install_flag.exists() {
        write_text_atomic(&install_flag, "0")?;
    }
    let wsb_path = sandbox_root.join("her_sandbox.wsb");
    WsbConfig::for_her_sandbox_with_memory(_body_root, sandbox_root, configured_memory_mb)?
        .write_wsb_file(&wsb_path)?;
    Ok(wsb_path)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsbMappedFolder {
    pub host_folder: PathBuf,
    pub sandbox_folder: String,
    pub read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsbConfig {
    pub vgpu: String,
    pub networking: bool,
    pub mapped_folders: Vec<WsbMappedFolder>,
    pub logon_command: String,
    pub audio_input: bool,
    pub video_input: bool,
    pub printer_redirection: bool,
    pub clipboard_redirection: bool,
    pub memory_in_mb: u32,
}

impl WsbConfig {
    pub fn for_her_sandbox(_body_root: &Path, sandbox_root: &Path) -> Result<Self> {
        Self::for_her_sandbox_with_memory(_body_root, sandbox_root, None)
    }

    pub fn for_her_sandbox_with_memory(
        _body_root: &Path,
        sandbox_root: &Path,
        configured_memory_mb: Option<u32>,
    ) -> Result<Self> {
        let agent_dir = sandbox_root.join("agent");
        let box_dir = sandbox_root.join("box");
        let games_dir = sandbox_root.join("games");
        let policy_dir = sandbox_root.join("policy");
        Ok(Self {
            vgpu: DEFAULT_VGPU.to_string(),
            networking: true,
            mapped_folders: vec![
                WsbMappedFolder {
                    host_folder: agent_dir,
                    sandbox_folder: r"C:\her\agent".into(),
                    read_only: true,
                },
                WsbMappedFolder {
                    host_folder: policy_dir,
                    sandbox_folder: r"C:\her\policy".into(),
                    read_only: true,
                },
                WsbMappedFolder {
                    host_folder: box_dir,
                    sandbox_folder: r"C:\her\box".into(),
                    read_only: false,
                },
                WsbMappedFolder {
                    host_folder: games_dir,
                    sandbox_folder: HER_SANDBOX_DESKTOP.into(),
                    read_only: false,
                },
            ],
            logon_command: format!(
                r"powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File {SANDBOX_AGENT_PATH} C:\her\box {HER_GAMES_FOLDER}"
            ),
            audio_input: false,
            video_input: false,
            printer_redirection: false,
            clipboard_redirection: false,
            memory_in_mb: recommended_sandbox_memory_mb(configured_memory_mb)?,
        })
    }

    pub fn render_xml(&self) -> String {
        let flag = |b: bool| if b { "Enable" } else { "Disable" };
        let mut folders = String::new();
        for m in &self.mapped_folders {
            folders.push_str(&format!(
                "<MappedFolder><HostFolder>{}</HostFolder><SandboxFolder>{}</SandboxFolder><ReadOnly>{}</ReadOnly></MappedFolder>",
                xml_escape(&m.host_folder.to_string_lossy()),
                xml_escape(&m.sandbox_folder),
                if m.read_only { "true" } else { "false" }
            ));
        }
        format!(
            "<Configuration><vGPU>{}</vGPU><Networking>{}</Networking><MappedFolders>{}</MappedFolders><LogonCommand><Command>{}</Command></LogonCommand><AudioInput>{}</AudioInput><VideoInput>{}</VideoInput><PrinterRedirection>{}</PrinterRedirection><ClipboardRedirection>{}</ClipboardRedirection><MemoryInMB>{}</MemoryInMB></Configuration>",
            xml_escape(&self.vgpu),
            flag(self.networking),
            folders,
            xml_escape(&self.logon_command),
            flag(self.audio_input),
            flag(self.video_input),
            flag(self.printer_redirection),
            flag(self.clipboard_redirection),
            self.memory_in_mb
        )
    }

    pub fn write_wsb_file(&self, path: &Path) -> Result<()> {
        write_text_atomic(path, &self.render_xml())
    }
}

#[derive(Debug, Clone, Default)]
pub struct WsbCmdOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

pub trait SandboxRunner: Send + Sync {
    fn available(&self) -> bool;
    fn run_wsb(&self, args: &[String]) -> Result<WsbCmdOutput>;
    fn connect(&self, sandbox_id: &str) -> Result<()>;
    fn sandbox_windows(&self) -> Vec<isize> {
        Vec::new()
    }
    fn move_window(&self, hwnd: isize, x: i32, y: i32) {
        if hwnd != 0 {
            unsafe {
                let _ = SetWindowPos(
                    hwnd as HWND,
                    std::ptr::null_mut(),
                    x,
                    y,
                    0,
                    0,
                    SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
        }
    }
    fn sleep(&self, dur: Duration) {
        if !dur.is_zero() {
            std::thread::sleep(dur);
        }
    }
}

pub struct Win32SandboxRunner;

impl SandboxRunner for Win32SandboxRunner {
    fn available(&self) -> bool {
        find_wsb_exe().is_some()
    }

    fn run_wsb(&self, args: &[String]) -> Result<WsbCmdOutput> {
        let Some(exe) = find_wsb_exe() else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxFeatureOff));
        };
        let mut cmd = Command::new(exe);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let out = cmd.output()?;
        Ok(WsbCmdOutput {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }

    fn connect(&self, sandbox_id: &str) -> Result<()> {
        let Some(exe) = find_wsb_exe() else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxFeatureOff));
        };
        let mut cmd = Command::new(exe);
        cmd.args(["connect", "--id", sandbox_id])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let _ = cmd.spawn()?;
        Ok(())
    }
}

fn find_uuid(s: &str) -> Option<String> {
    let b = s.as_bytes();
    if b.len() < 36 {
        return None;
    }
    for i in 0..=b.len() - 36 {
        let win = &b[i..i + 36];
        if win[8] == b'-'
            && win[..8].iter().all(|c| c.is_ascii_hexdigit())
            && win[9..].iter().all(|c| c.is_ascii_hexdigit() || *c == b'-')
        {
            return Some(std::str::from_utf8(win).ok()?.to_string());
        }
    }
    None
}

pub struct HerSandbox {
    pub folder: PathBuf,
    pub box_dir: PathBuf,
    pub games_dir: PathBuf,
    pub policy_dir: PathBuf,
    pub body_root: PathBuf,
    policy: Arc<PolicyAuthority>,
    runner: Box<dyn SandboxRunner>,
    lifecycle: Mutex<()>,
    id: Mutex<String>,
    configured_memory_mb: Mutex<Option<u32>>,
    seq: AtomicU64,
    sign_in_timeout_secs: u64,
}

impl HerSandbox {
    pub fn new(folder: PathBuf, body_root: PathBuf, policy: Arc<PolicyAuthority>) -> Self {
        Self::with_runner(folder, body_root, policy, Box::new(Win32SandboxRunner))
    }

    pub fn with_runner(
        folder: PathBuf,
        body_root: PathBuf,
        policy: Arc<PolicyAuthority>,
        runner: Box<dyn SandboxRunner>,
    ) -> Self {
        Self {
            box_dir: folder.join("box"),
            games_dir: folder.join("games"),
            policy_dir: folder.join("policy"),
            folder,
            body_root,
            policy,
            runner,
            lifecycle: Mutex::new(()),
            id: Mutex::new(String::new()),
            configured_memory_mb: Mutex::new(None),
            seq: AtomicU64::new(0),
            sign_in_timeout_secs: SIGN_IN_TIMEOUT_SECS,
        }
    }

    pub fn with_memory_mb(self, mb: Option<u32>) -> Self {
        *self.configured_memory_mb.lock() = mb;
        self
    }

    pub fn set_memory_mb(&self, mb: Option<u32>) {
        *self.configured_memory_mb.lock() = mb;
    }

    pub fn configured_memory_mb(&self) -> Option<u32> {
        *self.configured_memory_mb.lock()
    }

    pub fn with_sign_in_timeout(mut self, secs: u64) -> Self {
        self.sign_in_timeout_secs = secs.max(1);
        self
    }

    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        let _ = self.write_policy_file();
        if !effective.preferences.her_life_enabled
            || !effective.preferences.her_pc_enabled
            || !effective.preferences.her_sandbox_enabled
        {
            let _ = self.stop();
        }
    }

    pub fn install_allowed(&self) -> bool {
        self.policy.snapshot().preferences.her_sandbox_install_allowed
    }

    pub fn available(&self) -> bool {
        self.runner.available()
    }

    pub fn sandbox_id(&self) -> String {
        self.id.lock().clone()
    }

    pub fn running(&self) -> bool {
        if self.id.lock().is_empty() {
            return false;
        }
        let Ok(raw) = std::fs::read_to_string(self.box_dir.join("alive")) else {
            return false;
        };
        let Ok(ts) = raw.trim().parse::<f64>() else {
            return false;
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        (now - ts) < 10.0
    }

    pub fn wsb_config(&self) -> Result<WsbConfig> {
        let mem = *self.configured_memory_mb.lock();
        WsbConfig::for_her_sandbox_with_memory(&self.body_root, &self.folder, mem)
    }

    pub fn config_xml(&self) -> Result<String> {
        Ok(self.wsb_config()?.render_xml())
    }

    pub fn write_wsb_file(&self, path: &Path) -> Result<()> {
        self.wsb_config()?.write_wsb_file(path)
    }

    pub fn write_policy_file(&self) -> Result<()> {
        let flag = if self.install_allowed() { "1" } else { "0" };
        write_text_atomic(&self.policy_dir.join("install"), flag)
    }

    pub fn start(&self) -> Result<String> {
        let _guard = self.lifecycle.lock();
        {
            let eff = self.policy.snapshot();
            let pol = &eff.preferences;
            if !pol.her_life_enabled || !pol.her_pc_enabled || !pol.her_sandbox_enabled {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxLifeOff));
            }
        }
        if self.running() {
            return Ok(self.sandbox_id());
        }
        self.stop_owned()?;
        if !self.available() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxFeatureOff));
        }
        std::fs::create_dir_all(self.box_dir.join("in"))?;
        std::fs::create_dir_all(self.box_dir.join("out"))?;
        std::fs::create_dir_all(&self.games_dir)?;
        self.write_policy_file()?;
        let _ = std::fs::remove_file(self.box_dir.join("alive"));

        let args = vec!["start".into(), "--config".into(), self.config_xml()?];
        let out = self.runner.run_wsb(&args)?;
        let found = find_uuid(&out.stdout);
        let Some(sid) = found.filter(|_| out.code == 0) else {
            let detail = if !out.stderr.trim().is_empty() {
                out.stderr.trim()
            } else {
                out.stdout.trim()
            };
            bail!("{}", wife_i18n::his().fmt_error_svc_sandbox_start_failed(&detail.chars().take(100).collect::<String>()));
        };
        *self.id.lock() = sid.clone();
        if let Err(err) = self.runner.connect(&sid) { self.stop_owned()?; return Err(err); }

        for _ in 0..self.sign_in_timeout_secs {
            self.park();
            if self.running() {
                return Ok(sid);
            }
            self.runner.sleep(Duration::from_secs(1));
        }
        self.stop_owned()?;
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxLoginFailed))
    }

    pub fn stop(&self) -> Result<()> {
        let _guard = self.lifecycle.lock();
        self.stop_owned()
    }

    fn stop_owned(&self) -> Result<()> {
        let sid = self.sandbox_id();
        if !sid.is_empty() {
            let out = self.runner.run_wsb(&["stop".into(), "--id".into(), sid])?;
            anyhow::ensure!(out.code == 0, "{}", wife_i18n::his().fmt_error_svc_sandbox_stop_failed(&out.stderr));
            self.id.lock().clear();
        }
        Ok(())
    }

    pub fn park(&self) {
        for hwnd in self.runner.sandbox_windows() {
            self.runner.move_window(hwnd, OFF_SCREEN_POS, OFF_SCREEN_POS);
        }
    }

    pub fn show(&self) -> Result<Value> {
        let windows = self.runner.sandbox_windows();
        if !self.running() || windows.is_empty() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxNotRunning));
        }
        for hwnd in windows {
            self.runner.move_window(hwnd, 80, 80);
        }
        Ok(serde_json::json!({
            "window_id": "her_box",
            "title": wife_i18n::global().her().text(wife_i18n::PromptKey::HerboxTitle).into_string(),
            "shown": true
        }))
    }

    /// Send a mailbox action to the in-sandbox agent. Hard-gates `"install"` on
    /// `PreferencePolicy::her_sandbox_install_allowed`.
    pub fn ask(&self, action: &str, mut arguments: Map<String, Value>, wait_secs: f64) -> Result<Value> {
        if action.trim().eq_ignore_ascii_case("install") && !self.install_allowed() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxInstallOff));
        }
        if !self.running() {
            self.start()?;
        }
        self.write_policy_file()?;
        let n = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        arguments.insert("do".to_string(), Value::String(action.to_string()));
        let req_path = self.box_dir.join("in").join(format!("{n}.json"));
        let body = serde_json::to_string(&Value::Object(arguments))?;
        write_text_atomic(&req_path, &body)?;

        let ans_path = self.box_dir.join("out").join(format!("{n}.json"));
        let deadline = Instant::now() + Duration::from_secs_f64(wait_secs.max(0.1));
        while Instant::now() < deadline {
            if ans_path.exists() {
                let raw = std::fs::read_to_string(&ans_path)?;
                let _ = std::fs::remove_file(&ans_path);
                let got: Value = serde_json::from_str(&raw)?;
                if !got.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
                    let msg = got
                        .get("error_code")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .or_else(|| {
                            got.get("result")
                                .and_then(Value::as_str)
                                .filter(|s| !s.trim().is_empty())
                        })
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            wife_i18n::his()
                                .error(wife_i18n::ErrKey::ErrorSvcSandboxExecFailed)
                                .into_string()
                        });
                    bail!("{msg}");
                }
                return Ok(got.get("result").cloned().unwrap_or(Value::Null));
            }
            self.runner.sleep(Duration::from_millis(50));
        }
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxNoReply))
    }

    pub fn describe(&self) -> Result<String> {
        let got = self.ask("windows", Map::new(), 10.0)?;
        let front = got.get("front").and_then(|v| v.as_str()).unwrap_or("");
        let others: Vec<&str> = got
            .get("windows")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .filter(|&w| w != front)
                    .collect()
            })
            .unwrap_or_default();
        let her = wife_i18n::global().her();
        let desk = her.text(wife_i18n::PromptKey::HerboxDesktop);
        let fg_name = if front.is_empty() { desk.as_str() } else { front };
        let mut line = her.fmt_herbox_fg(fg_name).into_string();
        if !others.is_empty() {
            line.push_str(her.text(wife_i18n::PromptKey::HerboxAlsoOpen).as_str());
            line.push_str(&others.join("/"));
        }
        Ok(line)
    }

    pub fn screenshot(&self) -> Result<Vec<u8>> {
        let _ = self.ask("look", Map::new(), 10.0)?;
        Ok(std::fs::read(self.box_dir.join("screen.png"))?)
    }
}

// -- Sandbox batch-2 tool definitions, read-only roguelike/turn-based validation, and background window wake policy --

/// Metadata declaration for sandbox batch-2 tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SandboxToolDef {
    pub name: &'static str,
    pub description: String,
    pub required_args: &'static [&'static str],
    pub read_only: bool,
}

/// Returns sandbox batch-2 tool definitions (roguelike/turn-based minigames and background window wake policy).
pub fn second_batch_sandbox_tools() -> Vec<SandboxToolDef> {
    vec![
        SandboxToolDef {
            name: "sandbox_roguelike_move",
            description: wife_i18n::global().her().text(wife_i18n::PromptKey::HerboxToolMove).into_string(),
            required_args: &["direction"],
            read_only: false,
        },
        SandboxToolDef {
            name: "sandbox_turn_action",
            description: wife_i18n::global().her().text(wife_i18n::PromptKey::HerboxToolTurn).into_string(),
            required_args: &["verb"],
            read_only: false,
        },
        SandboxToolDef {
            name: "sandbox_inspect_board",
            description: wife_i18n::global().her().text(wife_i18n::PromptKey::HerboxToolInspect).into_string(),
            required_args: &[],
            read_only: true,
        },
        SandboxToolDef {
            name: "sandbox_bring_window_front",
            description: wife_i18n::global().her().text(wife_i18n::PromptKey::HerboxToolShow).into_string(),
            required_args: &["window_title"],
            read_only: false,
        },
    ]
}

pub use crate::outputs::tools::her_sandbox_roguelike::{GridDirection, RoguelikeAction, TurnVerb};

/// Performs pure read-only static validation on batch-2 sandbox tool inputs and returns normalized JSON without launching or mutating the sandbox.
pub fn validate_second_batch_tool_args(tool_name: &str, args: &Map<String, Value>) -> Result<Value> {
    if let Some(res) = crate::outputs::tools::her_sandbox_roguelike::validate_roguelike_tool_args(tool_name, args) {
        return res;
    }
    match tool_name.trim() {
        "sandbox_bring_window_front" => {
            let title = args
                .get("window_title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if title.is_empty() || title.chars().count() > 80 || title.chars().any(|c| c.is_control())
            {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxBadTitle));
            }
            let reason = args
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            Ok(serde_json::json!({
                "window_title": title,
                "reason": reason,
            }))
        }
        other => bail!("{}", wife_i18n::his().fmt_error_svc_sandbox_unknown_tool(other)),
    }
}

/// Evaluation request for autonomously bringing a background window to the foreground.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundWindowWakeRequest {
    pub window_title: String,
    pub user_state: String,
    pub user_requested: bool,
    pub foreground_is_fullscreen: bool,
    pub current_hour: u8,
}

/// Gate decision for background window wake requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WindowWakeDecision {
    pub allowed: bool,
    pub reason: &'static str,
}

fn hour_in_dnd(dnd: (u8, u8), hour: u8) -> bool {
    let (start, end) = dnd;
    if start == end {
        return false;
    }
    if start < end {
        hour >= start && hour < end
    } else {
        hour >= start || hour < end
    }
}

/// Evaluates user preferences and desktop state to decide whether a background window may be raised (never steals fullscreen or DND focus).
pub fn evaluate_background_window_wake(
    policy: &PreferencePolicy,
    req: &BackgroundWindowWakeRequest,
) -> WindowWakeDecision {
    if !policy.her_life_enabled || !policy.her_pc_enabled {
        return WindowWakeDecision {
            allowed: false,
            reason: "her_pc_disabled",
        };
    }
    let title = req.window_title.trim();
    if title.is_empty() {
        return WindowWakeDecision {
            allowed: false,
            reason: "empty_window_title",
        };
    }
    if policy.is_process_blocked(title) {
        return WindowWakeDecision {
            allowed: false,
            reason: "window_blocked",
        };
    }
    if req.user_requested {
        return WindowWakeDecision {
            allowed: true,
            reason: "user_requested",
        };
    }
    if req.foreground_is_fullscreen {
        return WindowWakeDecision {
            allowed: false,
            reason: "user_fullscreen",
        };
    }
    if policy.quiet_modes.is_quiet_for(&req.user_state) {
        return WindowWakeDecision {
            allowed: false,
            reason: "quiet_mode",
        };
    }
    if let Some(dnd) = policy.dnd_range {
        if hour_in_dnd(dnd, req.current_hour % 24) {
            return WindowWakeDecision {
                allowed: false,
                reason: "dnd_active",
            };
        }
    }
    WindowWakeDecision {
        allowed: true,
        reason: "allowed",
    }
}

impl HerSandbox {
    /// Read-only query checking whether current policy allows raising background windows (does not launch the sandbox).
    pub fn can_wake_background_window(&self, req: &BackgroundWindowWakeRequest) -> WindowWakeDecision {
        let eff = self.policy.snapshot();
        if !eff.preferences.her_sandbox_enabled {
            return WindowWakeDecision {
                allowed: false,
                reason: "her_sandbox_disabled",
            };
        }
        evaluate_background_window_wake(&eff.preferences, req)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_mind::policy::HardwareMasterPolicy;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_her_sandbox_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct MockSandboxRunner {
        box_dir: PathBuf,
        cmds: Arc<Mutex<Vec<Vec<String>>>>,
        moved: Arc<Mutex<Vec<(isize, i32, i32)>>>,
    }

    impl SandboxRunner for MockSandboxRunner {
        fn available(&self) -> bool {
            true
        }
        fn run_wsb(&self, args: &[String]) -> Result<WsbCmdOutput> {
            self.cmds.lock().push(args.to_vec());
            if args.first().map(String::as_str) == Some("start") {
                Ok(WsbCmdOutput {
                    code: 0,
                    stdout: "Started sandbox 12345678-1234-1234-1234-123456789abc".into(),
                    stderr: String::new(),
                })
            } else {
                Ok(WsbCmdOutput::default())
            }
        }
        fn connect(&self, _sandbox_id: &str) -> Result<()> {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs_f64();
            std::fs::write(self.box_dir.join("alive"), format!("{now}")).unwrap();
            Ok(())
        }
        fn sandbox_windows(&self) -> Vec<isize> {
            vec![777]
        }
        fn move_window(&self, hwnd: isize, x: i32, y: i32) {
            self.moved.lock().push((hwnd, x, y));
        }
        fn sleep(&self, _dur: Duration) {}
    }

    #[test]
    fn test_wsb_xml_generation_and_install_policy_gate() {
        let dir = temp_dir("xml_gate");
        let body = dir.join("body");
        let sb_dir = dir.join("her_sandbox");
        let cmds = Arc::new(Mutex::new(Vec::new()));
        let moved = Arc::new(Mutex::new(Vec::new()));

        let runner = MockSandboxRunner {
            box_dir: sb_dir.join("box"),
            cmds: cmds.clone(),
            moved: moved.clone(),
        };
        let auth = Arc::new(PolicyAuthority::default());
        let sb = HerSandbox::with_runner(
            sb_dir.clone(),
            body,
            Arc::clone(&auth),
            Box::new(runner),
        )
        .with_sign_in_timeout(5);

        let xml = sb.config_xml().unwrap();
        let expected_mem = recommended_sandbox_memory_mb(None).unwrap();
        assert!(xml.starts_with("<Configuration>"));
        assert!(xml.contains("<vGPU>Disable</vGPU>"));
        assert!(xml.contains("<AudioInput>Disable</AudioInput>"));
        assert!(xml.contains("<ClipboardRedirection>Disable</ClipboardRedirection>"));
        assert!(xml.contains(&format!("<MemoryInMB>{expected_mem}</MemoryInMB>")));
        assert!(xml.contains(SANDBOX_AGENT_PATH));
        assert!(!xml.contains(r"C:\Windows\System32\WindowsPowerShell"));
        assert_eq!(recommended_sandbox_memory_mb(Some(6144)).unwrap(), 6144);
        assert_eq!(recommended_sandbox_memory_mb(Some(32768)).unwrap(), MAX_SANDBOX_MEMORY_MB);

        // set_memory_mb updates the generated .wsb XML MemoryInMB cleanly.
        sb.set_memory_mb(Some(6144));
        assert!(sb.config_xml().unwrap().contains("<MemoryInMB>6144</MemoryInMB>"));
        sb.set_memory_mb(None);

        let wsb_path = dir.join("her.wsb");
        sb.write_wsb_file(&wsb_path).unwrap();
        assert_eq!(std::fs::read_to_string(&wsb_path).unwrap(), xml);

        // Default policy keeps her_sandbox_enabled == false -> start() fails closed.
        assert!(sb.start().is_err());

        // Enabling her_sandbox_enabled in HardwareMasterPolicy allows start and writes policy/install = "1".
        let mut enabled_hw = HardwareMasterPolicy::default();
        enabled_hw.her_sandbox_enabled = true;
        auth.update_hardware(enabled_hw.clone());

        let sid = sb.start().unwrap();
        assert_eq!(sid, "12345678-1234-1234-1234-123456789abc");
        assert!(sb.running());
        assert_eq!(
            std::fs::read_to_string(sb.policy_dir.join("install")).unwrap(),
            "1"
        );
        assert_eq!(moved.lock().first().copied(), Some((777, OFF_SCREEN_POS, OFF_SCREEN_POS)));

        // Hard gate blocks "install" when her_sandbox_install_allowed == false
        let mut deny_hw = enabled_hw.clone();
        deny_hw.her_sandbox_install = false;
        let eff_deny = auth.update_hardware(deny_hw);
        sb.on_policy_update(&eff_deny);
        assert_eq!(
            std::fs::read_to_string(sb.policy_dir.join("install")).unwrap(),
            "0"
        );
        let err = sb.ask("install", Map::new(), 1.0).unwrap_err();
        assert_eq!(
            err.to_string(),
            wife_i18n::his()
                .error(wife_i18n::ErrKey::ErrorSvcSandboxInstallOff)
                .as_str()
        );

        // Allow install via policy -> policy file flips to "1" and mailbox request goes through
        let eff_allow = auth.update_hardware(enabled_hw);
        sb.on_policy_update(&eff_allow);
        assert_eq!(
            std::fs::read_to_string(sb.policy_dir.join("install")).unwrap(),
            "1"
        );

        // Pre-populate mailbox response for seq #1
        std::fs::write(
            sb.box_dir.join("out").join("1.json"),
            r#"{"ok": true, "result": "installed"}"#,
        )
        .unwrap();
        let res = sb.ask("install", Map::new(), 1.0).unwrap();
        assert_eq!(res, Value::String("installed".into()));

        // Revoking her_sandbox_enabled at runtime immediately stops the running sandbox.
        let eff_revoke = auth.update_hardware(HardwareMasterPolicy::default());
        sb.on_policy_update(&eff_revoke);
        assert!(!sb.running());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_second_batch_tools_and_roguelike_arg_validation() {
        let tools = second_batch_sandbox_tools();
        assert_eq!(tools.len(), 4);
        assert!(tools.iter().any(|t| t.name == "sandbox_inspect_board" && t.read_only));

        let mut move_args = Map::new();
        move_args.insert("direction".into(), Value::String("up".into()));
        move_args.insert("steps".into(), Value::from(3));
        let ok_move = validate_second_batch_tool_args("sandbox_roguelike_move", &move_args).unwrap();
        let parsed: RoguelikeAction = serde_json::from_value(ok_move).unwrap();
        let (act, payload) = parsed.to_mailbox_payload();
        assert_eq!(act, "roguelike_move");
        assert_eq!(payload.get("direction").and_then(|v| v.as_str()), Some("up"));
        assert_eq!(payload.get("steps").and_then(|v| v.as_u64()), Some(3));

        // Out-of-range step count is rejected.
        move_args.insert("steps".into(), Value::from(9));
        assert!(validate_second_batch_tool_args("sandbox_roguelike_move", &move_args).is_err());

        // skill missing slot is rejected; passes once supplied.
        let mut turn_args = Map::new();
        turn_args.insert("verb".into(), Value::String("skill".into()));
        assert!(validate_second_batch_tool_args("sandbox_turn_action", &turn_args).is_err());
        turn_args.insert("slot".into(), Value::from(2));
        turn_args.insert("target_index".into(), Value::from(1));
        assert!(validate_second_batch_tool_args("sandbox_turn_action", &turn_args).is_ok());

        // Read-only tool rejects unknown write arguments.
        let mut bad_inspect = Map::new();
        bad_inspect.insert("mutate".into(), Value::Bool(true));
        assert!(validate_second_batch_tool_args("sandbox_inspect_board", &bad_inspect).is_err());
        assert!(validate_second_batch_tool_args("sandbox_inspect_board", &Map::new()).is_ok());
    }

    #[test]
    fn test_background_window_wake_policy_gate_without_starting_sandbox() {
        let mut policy = PreferencePolicy::default();
        policy.her_life_enabled = true;
        policy.her_pc_enabled = true;
        policy.quiet_modes.gaming = true;
        policy.dnd_range = Some((23, 7));

        let base = BackgroundWindowWakeRequest {
            window_title: serde_json::from_str::<serde_json::Value>(include_str!("../../../tests/fixtures/her_sandbox_cjk.json")).unwrap()["window_title"].as_str().unwrap().into(),
            user_state: "idle".into(),
            user_requested: false,
            foreground_is_fullscreen: false,
            current_hour: 15,
        };
        assert_eq!(
            evaluate_background_window_wake(&policy, &base),
            WindowWakeDecision {
                allowed: true,
                reason: "allowed",
            }
        );

        // Autonomous focus stealing is forbidden under exclusive fullscreen.
        let mut fs_req = base.clone();
        fs_req.foreground_is_fullscreen = true;
        assert_eq!(
            evaluate_background_window_wake(&policy, &fs_req).reason,
            "user_fullscreen"
        );

        // Blocked by gaming quiet mode and cross-midnight DND hours.
        let mut game_req = base.clone();
        game_req.user_state = "gaming".into();
        assert_eq!(
            evaluate_background_window_wake(&policy, &game_req).reason,
            "quiet_mode"
        );

        let mut night_req = base.clone();
        night_req.current_hour = 1;
        assert_eq!(
            evaluate_background_window_wake(&policy, &night_req).reason,
            "dnd_active"
        );

        // Explicit user request overrides quiet/fullscreen restrictions.
        night_req.user_requested = true;
        night_req.foreground_is_fullscreen = true;
        assert_eq!(
            evaluate_background_window_wake(&policy, &night_req),
            WindowWakeDecision {
                allowed: true,
                reason: "user_requested",
            }
        );

        // Hard block when her_pc_enabled is false.
        policy.her_pc_enabled = false;
        assert_eq!(
            evaluate_background_window_wake(&policy, &night_req).reason,
            "her_pc_disabled"
        );
    }

    #[test]
    fn test_prepare_her_sandbox_dirs_creates_layout_and_valid_wsb_xml() {
        let dir = temp_dir("prepare_dirs");
        let body = dir.join("WifeBody");
        let sandbox_root = dir.join("data").join("her_sandbox");

        let wsb_path = prepare_her_sandbox_dirs(&body, &sandbox_root).unwrap();
        assert!(sandbox_root.join("agent").join(SANDBOX_AGENT_PS1_NAME).is_file());
        assert!(sandbox_root.join("box").join("in").is_dir());
        assert!(sandbox_root.join("box").join("out").is_dir());
        assert!(sandbox_root.join("games").is_dir());
        assert!(sandbox_root.join("policy").is_dir());
        assert_eq!(
            std::fs::read_to_string(sandbox_root.join("policy").join("install")).unwrap(),
            "0"
        );
        assert!(wsb_path.is_file());

        let xml = std::fs::read_to_string(&wsb_path).unwrap();
        assert!(xml.starts_with("<Configuration>") && xml.ends_with("</Configuration>"));
        assert!(xml.contains("<MappedFolders>") && xml.contains("</MappedFolders>"));
        assert!(xml.contains("<vGPU>Disable</vGPU>"));
        assert!(xml.contains("<AudioInput>Disable</AudioInput>"));
        assert!(xml.contains(r"C:\her\box"));
        assert!(xml.contains(HER_SANDBOX_DESKTOP));
        assert!(!xml.contains("python310"));
        assert!(!xml.contains("agent.py"));
        assert!(xml.contains(SANDBOX_AGENT_PATH));

        // Verify embedded PowerShell agent never emits UTF-8 BOM via [Text.Encoding]::UTF8.
        let ps1 = std::fs::read_to_string(sandbox_root.join("agent").join(SANDBOX_AGENT_PS1_NAME)).unwrap();
        assert!(ps1.contains("UTF8Encoding($false)"));
        assert!(!ps1.contains("[Text.Encoding]::UTF8"));
        assert!(ps1.contains("$Utf8NoBom"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
