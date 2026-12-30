//! Her Minecraft world (NeoForge dedicated server) configuration, pre-start backup, lifecycle,
//! console/RCON interaction, and log tailing.
//!
//! Server/save bindings come from Class B config (`her_world_server`, `her_world_save`), and
//! launching is gated by `PreferencePolicy::her_life_enabled`.

use anyhow::{bail, Context, Result};
use chrono::Local;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wife_core::config::{resolve_project_path, WifeConfig};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority};

pub const DEFAULT_STOP_WAIT_SECS: u64 = 120;
pub const DEFAULT_BACKUPS_KEPT: usize = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HerWorldConfig {
    #[serde(default)]
    pub addon_id: String,
    pub server_dir: PathBuf,
    pub save_dir: PathBuf,
    pub java: String,
    pub backups_kept: usize,
    pub rcon_enabled: bool,
    pub rcon_host: String,
    pub rcon_port: u16,
    pub rcon_password: String,
}

impl HerWorldConfig {
    pub fn new(server_dir: PathBuf, save_dir: Option<PathBuf>) -> Self {
        let save = save_dir
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| server_dir.join("world"));
        let props = parse_server_properties(&server_dir.join("server.properties"));
        let rcon_enabled = props
            .get("enable-rcon")
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let rcon_port = props
            .get("rcon.port")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(25575);
        let rcon_password = props.get("rcon.password").cloned().unwrap_or_default();
        Self {
            addon_id: String::new(),
            server_dir,
            save_dir: save,
            java: "java".to_string(),
            backups_kept: DEFAULT_BACKUPS_KEPT,
            rcon_enabled,
            rcon_host: "127.0.0.1".to_string(),
            rcon_port,
            rcon_password,
        }
    }

    pub fn from_wife_config(cfg: &WifeConfig) -> Option<Self> {
        let disabled = cfg.get_string_list("disabled_addons");
        let preferred = cfg.get_str("her_world_addon_id").trim().to_string();
        let (addon_id, server_dir) = if let Some(path) = cfg.resolve_optional_path("her_world_server").filter(|p| p.is_dir()) {
            (preferred, path)
        } else {
            let (addon_id, addon_dir) = discover_world_addon_dir(cfg, &disabled, &preferred)?;
            let dir = ["server", "."]
                .into_iter()
                .map(|rel| addon_dir.join(rel))
                .find(|dir| dir.join("server.properties").is_file())?;
            (addon_id, dir)
        };
        let save_raw = cfg.get_str("her_world_save").trim();
        let save_dir = if save_raw.is_empty() {
            parse_server_properties(&server_dir.join("server.properties")).get("level-name").map(|name|server_dir.join(name))
        } else {
            Some(resolve_project_path(save_raw, &cfg.project_root))
        };
        let mut out = Self::new(server_dir, save_dir);
        out.addon_id = addon_id;
        Some(out)
    }
}

pub fn parse_server_properties(path: &Path) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return map;
    };
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HerWorldStatus {
    pub allowed: bool,
    pub eula_accepted: bool,
    pub ready: bool,
    pub running: bool,
    pub pid: Option<u32>,
    pub server_dir: PathBuf,
    pub save_dir: PathBuf,
    pub rcon_enabled: bool,
    pub rcon_port: u16,
}

fn find_neoforge_args_in_bat(bat: &str) -> Option<&str> {
    for tok in bat.split_whitespace() {
        let cleaned = tok.trim_matches('"').trim_matches('\'');
        if let Some(rel) = cleaned.strip_prefix("@libraries/") {
            if rel.ends_with("/win_args.txt") {
                return Some(&cleaned[1..]);
            }
        }
    }
    None
}

fn is_eula_accepted(raw: &str) -> bool {
    raw.lines().any(|line| {
        if let Some((k, v)) = line.split_once('=') {
            k.trim().eq_ignore_ascii_case("eula") && v.trim().eq_ignore_ascii_case("true")
        } else {
            false
        }
    })
}

pub trait WorldProcessHandle: Send + Sync {
    fn pid(&self) -> u32;
    fn is_running(&self) -> bool;
    fn send_stdin(&self, line: &str) -> Result<()>;
    fn wait_exit(&self, timeout: Duration) -> bool;
    fn kill(&self);
}

pub trait WorldLauncher: Send + Sync {
    fn spawn(&self, program: &str, args: &[String], cwd: &Path) -> Result<Box<dyn WorldProcessHandle>>;
}

struct RealWorldProcess(Mutex<Child>);

impl WorldProcessHandle for RealWorldProcess {
    fn pid(&self) -> u32 {
        self.0.lock().id()
    }

    fn is_running(&self) -> bool {
        self.0.lock().try_wait().ok().flatten().is_none()
    }

    fn send_stdin(&self, line: &str) -> Result<()> {
        let mut child = self.0.lock();
        let Some(ref mut stdin) = child.stdin else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldNoStdin));
        };
        stdin.write_all(format!("{line}\n").as_bytes())?;
        stdin.flush()?;
        Ok(())
    }

    fn wait_exit(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if !self.is_running() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        !self.is_running()
    }

    fn kill(&self) {
        let mut child = self.0.lock();
        let pid = child.id();
        wife_core::proc::kill_tree(pid);
        let _ = child.kill();
        let _ = child.wait();
    }
}

pub struct RealWorldLauncher;

impl WorldLauncher for RealWorldLauncher {
    fn spawn(&self, program: &str, args: &[String], cwd: &Path) -> Result<Box<dyn WorldProcessHandle>> {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::{
                BELOW_NORMAL_PRIORITY_CLASS, CREATE_NO_WINDOW,
            };
            cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
        }
        let child = cmd.spawn().with_context(|| wife_i18n::his().fmt_error_svc_world_spawn_failed(&program).into_string())?;
        Ok(Box::new(RealWorldProcess(Mutex::new(child))))
    }
}

fn copy_dir_skip_lock(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == "session.lock" {
            continue;
        }
        let from = entry.path();
        let to = dst.join(name);
        if entry.file_type()?.is_dir() {
            copy_dir_skip_lock(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)?;
        }
    }
    Ok(())
}

pub struct HerWorld {
    pub config: HerWorldConfig,
    policy: Arc<PolicyAuthority>,
    launcher: Box<dyn WorldLauncher>,
    process: Mutex<Option<Box<dyn WorldProcessHandle>>>,
}

impl HerWorld {
    pub fn addon_id(&self) -> &str {
        &self.config.addon_id
    }

    pub fn new(config: HerWorldConfig, policy: Arc<PolicyAuthority>) -> Self {
        Self::with_launcher(config, policy, Box::new(RealWorldLauncher))
    }

    pub fn with_launcher(
        config: HerWorldConfig,
        policy: Arc<PolicyAuthority>,
        launcher: Box<dyn WorldLauncher>,
    ) -> Self {
        Self {
            config,
            policy,
            launcher,
            process: Mutex::new(None),
        }
    }

    pub fn is_allowed_by(&self, effective: &EffectivePolicy) -> bool {
        effective.preferences.her_life_enabled
            && (self.config.addon_id.is_empty()
                || !effective.is_addon_disabled(&self.config.addon_id))
    }

    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        if !self.is_allowed_by(effective) {
            let _ = self.stop(10);
        }
    }

    pub fn find_neoforge_args(&self) -> Option<String> {
        let bat = std::fs::read_to_string(self.config.server_dir.join("run.bat")).ok()?;
        let rel = find_neoforge_args_in_bat(&bat)?;
        self.config.server_dir.join(rel).is_file().then(|| rel.to_string())
    }

    /// Reads `eula.txt` (never modifies it).
    pub fn eula_accepted(&self) -> bool {
        let Ok(raw) = std::fs::read_to_string(self.config.server_dir.join("eula.txt")) else {
            return false;
        };
        is_eula_accepted(&raw)
    }

    pub fn ready(&self) -> bool {
        self.eula_accepted() && self.find_neoforge_args().is_some() && self.config.save_dir.is_dir()
    }

    pub fn running(&self) -> bool {
        self.process
            .lock()
            .as_ref()
            .map(|p| p.is_running())
            .unwrap_or(false)
    }

    pub fn status(&self) -> HerWorldStatus {
        let eff = self.policy.snapshot();
        let guard = self.process.lock();
        let (running, pid) = match guard.as_ref() {
            Some(p) if p.is_running() => (true, Some(p.pid())),
            _ => (false, None),
        };
        HerWorldStatus {
            allowed: self.is_allowed_by(&eff),
            eula_accepted: self.eula_accepted(),
            ready: self.ready(),
            running,
            pid,
            server_dir: self.config.server_dir.clone(),
            save_dir: self.config.save_dir.clone(),
            rcon_enabled: self.config.rcon_enabled,
            rcon_port: self.config.rcon_port,
        }
    }

    pub fn build_launch_args(&self) -> Result<Vec<String>> {
        let Some(nf_args) = self.find_neoforge_args() else {
            bail!("{}", wife_i18n::his().fmt_error_svc_world_not_neoforge(&self.config.server_dir.display().to_string()));
        };
        if !self.config.save_dir.is_dir() {
            bail!("{}", wife_i18n::his().fmt_error_svc_world_no_save(&self.config.save_dir.display().to_string()));
        }
        let mut args = vec![
            "-Dtouhoulittlewife.herTime=true".to_string(),
            "@user_jvm_args.txt".to_string(),
            format!("@{nf_args}"),
            "nogui".to_string(),
        ];
        let server_canon = std::fs::canonicalize(&self.config.server_dir)
            .unwrap_or_else(|_| self.config.server_dir.clone());
        let save_parent = self
            .config
            .save_dir
            .parent()
            .map(|p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));
        if save_parent.as_deref() != Some(server_canon.as_path()) {
            if let (Some(parent), Some(name)) = (
                self.config.save_dir.parent(),
                self.config.save_dir.file_name(),
            ) {
                args.push("--universe".to_string());
                args.push(parent.to_string_lossy().into_owned());
                args.push("--world".to_string());
                args.push(name.to_string_lossy().into_owned());
            }
        }
        Ok(args)
    }

    /// Copies the save into `<server_dir.parent()>/her-world-backups/<save>-<timestamp>`, skipping
    /// `session.lock`, and prunes old backups beyond `backups_kept`.
    pub fn backup(&self) -> Result<PathBuf> {
        if !self.config.save_dir.is_dir() {
            bail!("{}", wife_i18n::his().fmt_error_svc_world_no_save(&self.config.save_dir.display().to_string()));
        }
        let backups_root = self
            .config
            .server_dir
            .parent()
            .unwrap_or(&self.config.server_dir)
            .join("her-world-backups");
        let save_name = self
            .config
            .save_dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "world".to_string());
        let stamp = Local::now().format("%Y%m%d-%H%M%S");
        let mut target = backups_root.join(format!("{save_name}-{stamp}"));
        if target.exists() {
            target = backups_root.join(format!("{save_name}-{stamp}-{}", rand::random::<u16>()));
        }
        copy_dir_skip_lock(&self.config.save_dir, &target)?;

        let prefix = format!("{save_name}-");
        let mut existing: Vec<PathBuf> = std::fs::read_dir(&backups_root)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with(&prefix))
                    .unwrap_or(false)
            })
            .collect();
        existing.sort();
        let kept = self.config.backups_kept.max(1);
        if existing.len() > kept {
            for old in &existing[..existing.len() - kept] {
                let _ = std::fs::remove_dir_all(old);
            }
        }
        Ok(target)
    }

    pub fn start(&self) -> Result<u32> {
        let eff = self.policy.snapshot();
        if !self.is_allowed_by(&eff) {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldLifeDisabled));
        }
        if let Some(ref p) = *self.process.lock() {
            if p.is_running() {
                return Ok(p.pid());
            }
        }
        if !self.eula_accepted() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldEula));
        }
        let args = self.build_launch_args()?;
        self.backup()?;
        let handle = self
            .launcher
            .spawn(&self.config.java, &args, &self.config.server_dir)?;
        let pid = handle.pid();
        *self.process.lock() = Some(handle);
        Ok(pid)
    }

    pub fn command(&self, line: &str) -> Result<()> {
        let guard = self.process.lock();
        let Some(ref p) = *guard else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldNotRunning));
        };
        if !p.is_running() {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldNotRunning));
        }
        p.send_stdin(line)
    }

    pub fn stop(&self, wait_secs: u64) -> Result<()> {
        let handle = self.process.lock().take();
        let Some(p) = handle else {
            return Ok(());
        };
        if !p.is_running() {
            return Ok(());
        }
        let _ = p.send_stdin("stop");
        if !p.wait_exit(Duration::from_secs(wait_secs.max(1))) {
            p.kill();
        }
        Ok(())
    }

    pub fn tail_latest_log(&self, max_lines: usize) -> Result<Vec<String>> {
        let log_path = self.config.server_dir.join("logs").join("latest.log");
        if !log_path.is_file() {
            return Ok(Vec::new());
        }
        let bytes = std::fs::read(&log_path)?;
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<String> = text.lines().map(str::to_string).collect();
        let skip = lines.len().saturating_sub(max_lines);
        Ok(lines[skip..].to_vec())
    }

    pub fn rcon_command(&self, cmd: &str) -> Result<String> {
        if !self.config.rcon_enabled {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldRconDisabled));
        }
        rcon_exec(
            &format!("{}:{}", self.config.rcon_host, self.config.rcon_port),
            &self.config.rcon_password,
            cmd,
            Duration::from_secs(5),
        )
    }
}

impl Drop for HerWorld {
    fn drop(&mut self) {
        let _ = self.stop(10);
    }
}

// -- Source RCON binary packet codec & client -----------------------------

pub const RCON_TYPE_AUTH: i32 = 3;
pub const RCON_TYPE_AUTH_RESPONSE: i32 = 2;
pub const RCON_TYPE_EXEC: i32 = 2;
pub const RCON_TYPE_RESPONSE: i32 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RconPacket {
    pub id: i32,
    pub kind: i32,
    pub body: String,
}

pub fn encode_rcon_packet(id: i32, kind: i32, body: &str) -> Vec<u8> {
    let body_bytes = body.as_bytes();
    let len = (4 + 4 + body_bytes.len() + 2) as i32;
    let mut out = Vec::with_capacity(4 + len as usize);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(body_bytes);
    out.extend_from_slice(&[0u8, 0u8]);
    out
}

pub fn decode_rcon_packet(buf: &[u8]) -> Result<RconPacket> {
    if buf.len() < 14 {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldRconShort));
    }
    let len = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len < 10 || buf.len() < 4 + len {
        bail!("{}", wife_i18n::his().fmt_error_svc_world_rcon_bad_len(&len.to_string()));
    }
    let id = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let kind = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let body_end = 4 + len - 2;
    let body = String::from_utf8_lossy(&buf[12..body_end]).into_owned();
    Ok(RconPacket { id, kind, body })
}

fn read_rcon_packet(stream: &mut TcpStream) -> Result<RconPacket> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = i32::from_le_bytes(len_buf) as usize;
    if !(10..=65536).contains(&len) {
        bail!("{}", wife_i18n::his().fmt_error_svc_world_rcon_bad_resp(&len.to_string()));
    }
    let mut rest = vec![0u8; len];
    stream.read_exact(&mut rest)?;
    let mut full = Vec::with_capacity(4 + len);
    full.extend_from_slice(&len_buf);
    full.extend_from_slice(&rest);
    decode_rcon_packet(&full)
}

pub fn rcon_exec(addr: &str, password: &str, cmd: &str, timeout: Duration) -> Result<String> {
    let mut stream = TcpStream::connect(addr)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    stream.write_all(&encode_rcon_packet(1, RCON_TYPE_AUTH, password))?;
    stream.flush()?;
    let auth_resp = read_rcon_packet(&mut stream)?;
    if auth_resp.id == -1 {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcWorldRconAuth));
    }

    stream.write_all(&encode_rcon_packet(2, RCON_TYPE_EXEC, cmd))?;
    stream.flush()?;
    let resp = read_rcon_packet(&mut stream)?;
    Ok(resp.body)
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

/// Self-contained filesystem discovery for local Minecraft/world addon directories containing
/// `wife-addon.json` + `server.properties` (zero cross-output coupling to `outputs/addons/`).
fn discover_world_addon_dir(
    cfg: &WifeConfig,
    disabled: &[String],
    preferred: &str,
) -> Option<(String, PathBuf)> {
    let mut roots: Vec<PathBuf> = vec![cfg.project_root.join("addons")];
    if let Some(parent) = cfg.project_root.parent() {
        if !is_os_temp_dir(parent) {
            roots.push(parent.to_path_buf());
        }
    }
    for extra in cfg.get_string_list("addon_search_dirs") {
        let p = resolve_project_path(&extra, &cfg.project_root);
        if p.is_dir() {
            roots.push(p);
        }
    }
    for root in roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let is_dir_or_link = entry
                .file_type()
                .is_ok_and(|ft| ft.is_dir() || ft.is_symlink());
            if !is_dir_or_link {
                continue;
            }
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let manifest_path = dir.join("wife-addon.json");
            let Ok(raw) = std::fs::read_to_string(&manifest_path) else {
                continue;
            };
            let clean = raw.strip_prefix(wife_core::text::BOM).unwrap_or(&raw);
            let Ok(val) = serde_json::from_str::<serde_json::Value>(clean) else {
                continue;
            };
            let Some(addon_id) = val.get("addon_id").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if disabled.iter().any(|d| d == addon_id) {
                continue;
            }
            if !preferred.is_empty() && addon_id != preferred {
                continue;
            }
            let has_props = ["server", "her-server-trial/server", "."]
                .into_iter()
                .any(|rel| dir.join(rel).join("server.properties").is_file());
            if has_props {
                return Some((addon_id.to_string(), dir));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_mind::policy::HardwareMasterPolicy;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_her_world_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct MockWorldHandle {
        running: Arc<AtomicBool>,
        cmds: Arc<Mutex<Vec<String>>>,
    }

    impl WorldProcessHandle for MockWorldHandle {
        fn pid(&self) -> u32 {
            4242
        }
        fn is_running(&self) -> bool {
            self.running.load(Ordering::SeqCst)
        }
        fn send_stdin(&self, line: &str) -> Result<()> {
            self.cmds.lock().push(line.to_string());
            if line == "stop" {
                self.running.store(false, Ordering::SeqCst);
            }
            Ok(())
        }
        fn wait_exit(&self, _timeout: Duration) -> bool {
            !self.is_running()
        }
        fn kill(&self) {
            self.running.store(false, Ordering::SeqCst);
        }
    }

    struct MockWorldLauncher {
        spawned_args: Arc<Mutex<Vec<Vec<String>>>>,
        stdin_cmds: Arc<Mutex<Vec<String>>>,
    }

    impl WorldLauncher for MockWorldLauncher {
        fn spawn(&self, _program: &str, args: &[String], _cwd: &Path) -> Result<Box<dyn WorldProcessHandle>> {
            self.spawned_args.lock().push(args.to_vec());
            Ok(Box::new(MockWorldHandle {
                running: Arc::new(AtomicBool::new(true)),
                cmds: self.stdin_cmds.clone(),
            }))
        }
    }

    #[test]
    fn test_her_world_ready_backup_lifecycle_and_rcon_codec() {
        let dir = temp_dir("lifecycle");
        let server = dir.join("mc_server");
        let save = dir.join("external_saves").join("MyWorld");
        let win_args = server.join("libraries/net/neoforged/neoforge/21.1/win_args.txt");
        std::fs::create_dir_all(win_args.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&save).unwrap();
        std::fs::create_dir_all(server.join("logs")).unwrap();
        std::fs::write(&win_args, "-cp test").unwrap();
        std::fs::write(
            server.join("run.bat"),
            "java @user_jvm_args.txt @libraries/net/neoforged/neoforge/21.1/win_args.txt %*\n",
        )
        .unwrap();
        std::fs::write(server.join("eula.txt"), "eula=true\n").unwrap();
        std::fs::write(
            server.join("server.properties"),
            "enable-rcon=true\nrcon.port=25575\nrcon.password=secret\n",
        )
        .unwrap();
        std::fs::write(save.join("level.dat"), b"worlddata").unwrap();
        std::fs::write(save.join("session.lock"), b"lock").unwrap();
        std::fs::write(server.join("logs/latest.log"), "line1\nline2\nline3\n").unwrap();

        let cfg = HerWorldConfig::new(server.clone(), Some(save.clone()));
        assert!(cfg.rcon_enabled);
        assert_eq!(cfg.rcon_port, 25575);

        let spawned = Arc::new(Mutex::new(Vec::new()));
        let stdin_cmds = Arc::new(Mutex::new(Vec::new()));
        let mut hw = HardwareMasterPolicy::default();
        hw.her_life_enabled = false;
        let auth = Arc::new(PolicyAuthority::new(hw, Default::default()));
        let world = HerWorld::with_launcher(
            cfg,
            Arc::clone(&auth),
            Box::new(MockWorldLauncher {
                spawned_args: spawned.clone(),
                stdin_cmds: stdin_cmds.clone(),
            }),
        );
        assert!(world.ready());
        // Denied while her_life_enabled == false
        assert!(world.start().is_err());

        // Enable policy and start
        let eff = auth.update_hardware(HardwareMasterPolicy::default());
        world.on_policy_update(&eff);
        let pid = world.start().unwrap();
        assert_eq!(pid, 4242);
        assert!(world.running());
        let args = spawned.lock()[0].clone();
        assert!(args.iter().any(|a| a == "-Dtouhoulittlewife.herTime=true"));
        assert!(args.iter().any(|a| a == "--world"));

        // Backup created without session.lock
        let backups_dir = dir.join("her-world-backups");
        let entries: Vec<_> = std::fs::read_dir(&backups_dir).unwrap().collect();
        assert_eq!(entries.len(), 1);
        let bdir = entries[0].as_ref().unwrap().path();
        assert!(bdir.join("level.dat").is_file());
        assert!(!bdir.join("session.lock").exists());

        world.command("wife undo").unwrap();
        world.stop(2).unwrap();
        assert!(!world.running());
        assert_eq!(*stdin_cmds.lock(), vec!["wife undo", "stop"]);
        assert_eq!(world.tail_latest_log(2).unwrap(), vec!["line2", "line3"]);

        // RCON binary packet roundtrip
        let raw = encode_rcon_packet(7, RCON_TYPE_EXEC, "list");
        let dec = decode_rcon_packet(&raw).unwrap();
        assert_eq!(
            dec,
            RconPacket {
                id: 7,
                kind: RCON_TYPE_EXEC,
                body: "list".into()
            }
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disabled_addon_revokes_her_world_and_stops_running_server() {
        let dir = temp_dir("disabled_addon");
        let server = dir.join("mc_server");
        let save = server.join("world");
        let win_args = server.join("libraries/net/neoforged/neoforge/21.1/win_args.txt");
        std::fs::create_dir_all(win_args.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&save).unwrap();
        std::fs::write(&win_args, "-cp test").unwrap();
        std::fs::write(
            server.join("run.bat"),
            "java @user_jvm_args.txt @libraries/net/neoforged/neoforge/21.1/win_args.txt %*\n",
        )
        .unwrap();
        std::fs::write(server.join("eula.txt"), "eula=true\n").unwrap();
        std::fs::write(server.join("server.properties"), "enable-rcon=false\n").unwrap();
        std::fs::write(save.join("level.dat"), b"worlddata").unwrap();

        let mut cfg = HerWorldConfig::new(server, Some(save));
        cfg.addon_id = "mc-her-world".to_string();

        let spawned = Arc::new(Mutex::new(Vec::new()));
        let stdin_cmds = Arc::new(Mutex::new(Vec::new()));
        let auth = Arc::new(PolicyAuthority::default());
        let world = HerWorld::with_launcher(
            cfg,
            Arc::clone(&auth),
            Box::new(MockWorldLauncher {
                spawned_args: spawned,
                stdin_cmds: stdin_cmds.clone(),
            }),
        );

        assert!(world.is_allowed_by(&auth.snapshot()));
        assert!(world.status().allowed);
        assert_eq!(world.start().unwrap(), 4242);
        assert!(world.running());

        let mut hw = HardwareMasterPolicy::default();
        hw.disabled_addons.push("mc-her-world".to_string());
        let eff = auth.update_hardware(hw);
        assert!(!world.is_allowed_by(&eff));
        assert!(!world.status().allowed);

        world.on_policy_update(&eff);
        assert!(!world.running(), "on_policy_update must stop running world when addon disabled");
        assert_eq!(*stdin_cmds.lock(), vec!["stop"]);
        assert!(
            world.start().is_err(),
            "start must fail closed while world addon is in disabled_addons"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
