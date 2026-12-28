//! Her own computer: an isolated browser profile driven over CDP, guarded by
//! `PreferencePolicy::her_life_enabled` and `PreferencePolicy::her_pc_enabled`.
//!
//! Her clicks and keystrokes go only to her own page (never his desktop/mouse/keyboard),
//! downloads are denied, and only `http://` / `https://` pages can open.

use anyhow::{bail, Result};
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::Message;
use url::Url;
use wife_mind::preference_policy::PreferencePolicy;

pub const BROWSER_EXECUTABLES: &[&str] = &[
    "msedge.exe",
    "chrome.exe",
    "brave.exe",
    "chromium.exe",
];

pub const DEFAULT_SEARCH_BASE: &str = "https://www.bing.com/search?q=";
pub const SEARCH_BASE: &str = DEFAULT_SEARCH_BASE;
pub const VIEWPORT_WIDTH: u32 = 1280;
pub const VIEWPORT_HEIGHT: u32 = 800;
pub const MAX_CLICKABLE_ITEMS: usize = 15;
pub const MAX_PAGE_WORDS: usize = 200;
const MAX_ACTION_LOG: usize = 32;

pub const LOOK_JS: &str = r#"(() => {
  const items = [], seen = new Set();
  for (const el of document.querySelectorAll(
      'a[href],button,input,textarea,select,[role=button],[role=link],[role=tab],[onclick]')) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.right < 0 || r.top > innerHeight || r.left > innerWidth) continue;
    const s = getComputedStyle(el);
    if (s.visibility === 'hidden' || s.display === 'none') continue;
    const typing = el.tagName === 'INPUT' || el.tagName === 'TEXTAREA';
    let label = (el.innerText || el.value || el.getAttribute('aria-label') || el.title || el.placeholder || '')
      .trim().split(' ').join(' ').split('\n').join(' ').split('\t').join(' ').split(' ').filter(Boolean).join(' ').slice(0, 24);
    if (!label && typing) label = 'input';
    if (!label || seen.has(label)) continue;
    seen.add(label);
    items.push({label: typing ? label + ' (input)' : label, x: r.left + r.width / 2, y: r.top + r.height / 2,
                menu: !!el.closest('header,nav,footer,[role=navigation],[role=banner]')});
  }
  items.sort((a, b) => a.menu - b.menu);
  items.splice(15);
  items.sort((a, b) => a.y - b.y || a.x - b.x);
  const words = (document.body ? document.body.innerText : '').split('\n').join(' ').split('\t').join(' ').split('\r').join(' ').split(' ').filter(Boolean).join(' ').trim().slice(0, 200);
  return {title: document.title, url: location.href, words, items};
})()"#;

pub const ONE_TAB_JS: &str = r#"addEventListener('click', e => {
  const a = e.target.closest && e.target.closest('a[target]');
  if (a) a.target = '_self';
}, true);
window.open = (url) => { if (url) location.href = url; return window; };"#;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageItem {
    pub label: String,
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub menu: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PageView {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub words: String,
    #[serde(default)]
    pub items: Vec<PageItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HerPcActionRecord {
    pub timestamp_ms: i64,
    pub action: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HerPcStatus {
    pub allowed: bool,
    pub running: bool,
    pub last_title: String,
    pub last_url: String,
    pub clickable_count: usize,
    pub recent_actions: Vec<HerPcActionRecord>,
}

/// Lookup CDP key tuple `(key, code, windowsVirtualKeyCode)` matching `her_pc.py::KEYS`.
pub fn cdp_key(name: &str) -> Option<(String, String, u16)> {
    let k = name.trim().to_ascii_lowercase();
    if k.len() == 1 {
        let ch = k.chars().next().unwrap();
        if ch.is_ascii_lowercase() {
            let up = ch.to_ascii_uppercase();
            return Some((k, format!("Key{up}"), up as u16));
        }
        if ch.is_ascii_digit() {
            return Some((k, format!("Digit{ch}"), ch as u16));
        }
    }
    let tuple = match k.as_str() {
        "up" => ("ArrowUp", "ArrowUp", 38),
        "down" => ("ArrowDown", "ArrowDown", 40),
        "left" => ("ArrowLeft", "ArrowLeft", 37),
        "right" => ("ArrowRight", "ArrowRight", 39),
        "space" => (" ", "Space", 32),
        "enter" => ("Enter", "Enter", 13),
        "esc" => ("Escape", "Escape", 27),
        "tab" => ("Tab", "Tab", 9),
        "backspace" => ("Backspace", "Backspace", 8),
        "pageup" => ("PageUp", "PageUp", 33),
        "pagedown" => ("PageDown", "PageDown", 34),
        _ => return None,
    };
    Some((tuple.0.into(), tuple.1.into(), tuple.2))
}

fn has_url_scheme(s: &str) -> bool {
    let Some((scheme, _)) = s.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
}

fn looks_like_domain(s: &str) -> bool {
    let (host, path) = match s.split_once('/') {
        Some((h, p)) => (h, Some(p)),
        None => (s, None),
    };
    if path.is_some_and(|p| p.chars().any(char::is_whitespace)) {
        return false;
    }
    let labels: Vec<&str> = host.split('.').collect();
    labels.len() >= 2
        && labels.iter().all(|lbl| {
            !lbl.is_empty()
                && lbl
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
        })
}

pub fn resolve_search_base(configured: Option<&str>) -> String {
    let raw = configured
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("WIFE_HER_PC_SEARCH_BASE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_SEARCH_BASE.to_string());
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        raw
    } else {
        DEFAULT_SEARCH_BASE.to_string()
    }
}

/// Resolve a user/model target into an allowed `http://`/`https://` URL (rejects `file:`, `javascript:`, etc.).
pub fn resolve_open_url(raw: &str) -> Result<String> {
    resolve_open_url_with_search_base(raw, None)
}

pub fn resolve_open_url_with_search_base(raw: &str, search_base: Option<&str>) -> Result<String> {
    let where_s = raw.trim();
    if where_s.is_empty() {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcNoTarget));
    }
    let lower = where_s.to_ascii_lowercase();
    if has_url_scheme(where_s) && !lower.starts_with("http://") && !lower.starts_with("https://")
    {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcWebOnly));
    }
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Ok(where_s.to_string());
    }
    if looks_like_domain(where_s) {
        return Ok(format!("https://{where_s}"));
    }
    let base = resolve_search_base(search_base);
    if let Some((prefix, param)) = base.rsplit_once('?') {
        if let Some(key) = param.strip_suffix('=') {
            if !key.is_empty() && !key.contains('&') {
                if let Ok(mut url) = Url::parse(prefix) {
                    url.query_pairs_mut().append_pair(key, where_s);
                    return Ok(url.into());
                }
            }
        }
    }
    let mut url = Url::parse(&base).or_else(|_| Url::parse("https://www.bing.com/search"))?;
    url.query_pairs_mut().append_pair("q", where_s);
    Ok(url.into())
}

#[cfg(windows)]
fn query_windows_app_path(exe_name: &str) -> Option<PathBuf> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            lp_sub_key: *const u16,
            lp_value: *const u16,
            dw_flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut u8,
            pcb_data: *mut u32,
        ) -> i32;
    }
    const HKEY_CURRENT_USER: isize = -2147483647;
    const HKEY_LOCAL_MACHINE: isize = -2147483646;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
    const RRF_RT_REG_EXPAND_SZ: u32 = 0x0000_0004;
    let subkey: Vec<u16> = OsStr::new(&format!(
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
    ))
    .encode_wide()
    .chain(Some(0))
    .collect();
    for root in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        let mut size: u32 = 0;
        let rc = unsafe {
            RegGetValueW(
                root,
                subkey.as_ptr(),
                std::ptr::null(),
                RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut size,
            )
        };
        if rc != 0 || size < 2 {
            continue;
        }
        let mut buf = vec![0u16; (size as usize).div_ceil(2)];
        let rc2 = unsafe {
            RegGetValueW(
                root,
                subkey.as_ptr(),
                std::ptr::null(),
                RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
                std::ptr::null_mut(),
                buf.as_mut_ptr() as *mut u8,
                &mut size,
            )
        };
        if rc2 == 0 {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let raw = String::from_utf16_lossy(&buf[..end]).trim().trim_matches('"').to_string();
            let pb = PathBuf::from(raw);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    None
}

#[cfg(not(windows))]
fn query_windows_app_path(_exe_name: &str) -> Option<PathBuf> {
    None
}

pub fn find_browser_with_override(configured: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(env_p) = std::env::var("WIFE_HER_PC_BROWSER") {
        let pb = PathBuf::from(env_p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    // 1. Windows App Paths registry (zero hardcoded drive letters)
    for exe in BROWSER_EXECUTABLES {
        if let Some(found) = query_windows_app_path(exe) {
            return Some(found);
        }
    }
    // 2. PATH environment variable
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            for exe in BROWSER_EXECUTABLES {
                let cand = dir.join(exe);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    // 3. Env-derived standard install directories (ProgramFiles(x86), ProgramFiles, LOCALAPPDATA)
    let rel_paths = [
        &["Microsoft", "Edge", "Application", "msedge.exe"][..],
        &["Google", "Chrome", "Application", "chrome.exe"][..],
        &["BraveSoftware", "Brave-Browser", "Application", "brave.exe"][..],
    ];
    for env_var in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
        if let Ok(base) = std::env::var(env_var) {
            for rel in &rel_paths {
                let mut cand = PathBuf::from(&base);
                for seg in *rel {
                    cand.push(seg);
                }
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

pub fn find_browser() -> Option<PathBuf> {
    find_browser_with_override(None)
}

/// Checks Windows per-app GPU preference (`GpuPreference=1;` = integrated GPU power saving).
pub fn saves_power(exe: &Path) -> bool {
    use wife_core::autostart::AutoStartBackend;
    wife_core::autostart::GPU_PREFERENCES
        .query(&exe.to_string_lossy())
        .ok()
        .flatten()
        .is_some_and(|val| val.contains("GpuPreference=1;"))
}

/// Injectable CDP tab session for her browser.
pub trait HerPcTab: Send + Sync {
    fn call(&self, method: &str, params: Value) -> Result<Value>;
    fn is_alive(&self) -> bool {
        true
    }
    fn close(&self) {}
}

pub trait HerPcLauncher: Send + Sync {
    fn launch(&self, folder: &Path) -> Result<Box<dyn HerPcTab>>;
    fn sleep(&self, dur: Duration) {
        if !dur.is_zero() {
            std::thread::sleep(dur);
        }
    }
}

fn block_on_async<F, T>(fut: F) -> Result<T>
where
    F: std::future::Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| h.block_on(fut))
        }
        Ok(_) => std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            rt.block_on(fut)
        })
        .join()
        .map_err(|_| anyhow::anyhow!("blocking async worker thread panicked"))?,
        Err(_) => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            rt.block_on(fut)
        }
    }
}

struct RealCdpTab {
    ws_url: String,
    child: Mutex<Option<Child>>,
    seq: AtomicU64,
}

impl RealCdpTab {
    async fn send_once_owned(
        ws_url: String,
        id: u64,
        method: String,
        params: Value,
    ) -> Result<Value> {
        let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url).await?;
        let payload = json!({"id": id, "method": method, "params": params}).to_string();
        ws.send(Message::Text(payload.into()))
            .await
            .map_err(|e| anyhow::anyhow!("CDP send failed: {e}"))?;
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            let next = tokio::time::timeout(rem, ws.next())
                .await
                .map_err(|_| anyhow::anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcTimeout)))?;
            let Some(Ok(frame)) = next else {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcDisconnected));
            };
            if let Message::Text(txt) = frame {
                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                    if v.get("id").and_then(|x| x.as_u64()) == Some(id) {
                        if let Some(err) = v.get("error") {
                            bail!("{}", wife_i18n::his().fmt_error_svc_her_pc_failed(&err.to_string()));
                        }
                        return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                    }
                }
            }
        }
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcUnresponsive))
    }
}

impl HerPcTab for RealCdpTab {
    fn call(&self, method: &str, params: Value) -> Result<Value> {
        let ws_url = self.ws_url.clone();
        let id = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let method = method.to_string();
        block_on_async(Self::send_once_owned(ws_url, id, method, params))
    }

    fn is_alive(&self) -> bool {
        self.child
            .lock()
            .as_mut()
            .map(|c| c.try_wait().ok().flatten().is_none())
            .unwrap_or(false)
    }

    fn close(&self) {
        if let Some(mut c) = self.child.lock().take() {
            let pid = c.id();
            wife_core::proc::kill_tree(pid);
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for RealCdpTab {
    fn drop(&mut self) {
        self.close();
    }
}

pub struct BrowserLauncher;

impl HerPcLauncher for BrowserLauncher {
    fn launch(&self, folder: &Path) -> Result<Box<dyn HerPcTab>> {
        let Some(exe) = find_browser() else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcNoBrowser));
        };
        std::fs::create_dir_all(folder)?;
        let port_file = folder.join("DevToolsActivePort");
        let _ = std::fs::remove_file(&port_file);

        let mut args = vec![
            "--headless=new".to_string(),
            "--remote-debugging-port=0".to_string(),
            format!("--user-data-dir={}", folder.display()),
            "--mute-audio".to_string(),
        ];
        if !saves_power(&exe) {
            args.push("--disable-gpu".to_string());
        }
        args.extend([
            "--no-first-run".to_string(),
            "--no-default-browser-check".to_string(),
            format!("--window-size={VIEWPORT_WIDTH},{VIEWPORT_HEIGHT}"),
            "about:blank".to_string(),
        ]);

        let mut cmd = Command::new(&exe);
        cmd.args(&args)
            .stdin(Stdio::null())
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
        let mut child = cmd.spawn()?;

        let mut port = String::new();
        for _ in 0..100 {
            if let Ok(text) = std::fs::read_to_string(&port_file) {
                if let Some(first) = text.split_whitespace().next() {
                    if !first.is_empty() {
                        port = first.to_string();
                        break;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        if port.is_empty() {
            let pid = child.id();
            wife_core::proc::kill_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcStartFailed));
        }

        let ws_url = {
            let url = format!("http://127.0.0.1:{port}/json/list");
            let fetch = async move {
                let pages: Vec<Value> = reqwest::Client::builder()
                    .no_proxy()
                    .timeout(Duration::from_secs(5))
                    .build()?
                    .get(url)
                    .send()
                    .await?
                    .json()
                    .await?;
                pages
                    .into_iter()
                    .find(|t| t.get("type").and_then(|v| v.as_str()) == Some("page"))
                    .and_then(|t| {
                        t.get("webSocketDebuggerUrl")
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                    })
                    .ok_or_else(|| anyhow::anyhow!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcNoPage)))
            };
            match block_on_async(fetch) {
                Ok(u) => u,
                Err(err) => {
                    let pid = child.id();
                    wife_core::proc::kill_tree(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(err);
                }
            }
        };

        Ok(Box::new(RealCdpTab {
            ws_url,
            child: Mutex::new(Some(child)),
            seq: AtomicU64::new(0),
        }))
    }
}

struct HerPcInner {
    tab: Option<Box<dyn HerPcTab>>,
    items: Vec<PageItem>,
    last_title: String,
    last_url: String,
    last_frame: Vec<u8>,
    actions: VecDeque<HerPcActionRecord>,
}

impl Default for HerPcInner {
    fn default() -> Self {
        Self {
            tab: None,
            items: Vec::new(),
            last_title: String::new(),
            last_url: String::new(),
            last_frame: Vec::new(),
            actions: VecDeque::with_capacity(MAX_ACTION_LOG),
        }
    }
}

pub struct HerPc {
    folder: PathBuf,
    policy: Arc<Mutex<PreferencePolicy>>,
    launcher: Box<dyn HerPcLauncher>,
    search_base: Mutex<Option<String>>,
    inner: Mutex<HerPcInner>,
}

impl HerPc {
    pub fn new(folder: PathBuf, policy: PreferencePolicy) -> Self {
        Self::with_launcher(folder, Arc::new(Mutex::new(policy)), Box::new(BrowserLauncher))
    }

    pub fn with_launcher(
        folder: PathBuf,
        policy: Arc<Mutex<PreferencePolicy>>,
        launcher: Box<dyn HerPcLauncher>,
    ) -> Self {
        Self {
            folder,
            policy,
            launcher,
            search_base: Mutex::new(None),
            inner: Mutex::new(HerPcInner::default()),
        }
    }

    pub fn set_search_base(&self, base: Option<String>) {
        *self.search_base.lock() = base.filter(|s| !s.trim().is_empty());
    }

    pub fn set_policy(&self, policy: PreferencePolicy) {
        let allowed = policy.her_life_enabled && policy.her_pc_enabled;
        *self.policy.lock() = policy;
        if !allowed {
            self.stop();
        }
    }

    pub fn is_allowed(&self) -> bool {
        let pol = self.policy.lock();
        pol.her_life_enabled && pol.her_pc_enabled
    }

    fn ensure_allowed(&self) -> Result<()> {
        let pol = self.policy.lock();
        if !pol.her_life_enabled {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcLifeOff));
        }
        if !pol.her_pc_enabled {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcDisabled));
        }
        Ok(())
    }

    fn record_action(inner: &mut HerPcInner, action: &str, detail: impl Into<String>) {
        if inner.actions.len() >= MAX_ACTION_LOG {
            inner.actions.pop_front();
        }
        inner.actions.push_back(HerPcActionRecord {
            timestamp_ms: Utc::now().timestamp_millis(),
            action: action.to_string(),
            detail: detail.into(),
        });
    }

    pub fn running(&self) -> bool {
        self.inner
            .lock()
            .tab
            .as_ref()
            .map(|t| t.is_alive())
            .unwrap_or(false)
    }

    pub fn start(&self) -> Result<()> {
        self.ensure_allowed()?;
        let mut inner = self.inner.lock();
        if inner.tab.as_ref().map(|t| t.is_alive()).unwrap_or(false) {
            return Ok(());
        }
        if let Some(old) = inner.tab.take() {
            old.close();
        }
        let tab = self.launcher.launch(&self.folder)?;
        tab.call("Page.enable", json!({}))?;
        tab.call("Browser.setDownloadBehavior", json!({"behavior": "deny"}))?;
        tab.call("Emulation.setFocusEmulationEnabled", json!({"enabled": true}))?;
        tab.call(
            "Page.addScriptToEvaluateOnNewDocument",
            json!({"source": ONE_TAB_JS}),
        )?;
        let ver = tab.call("Browser.getVersion", json!({})).unwrap_or_default();
        let ua = ver
            .get("userAgent")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .replace("Headless", "");
        if !ua.is_empty() {
            let _ = tab.call("Network.setUserAgentOverride", json!({"userAgent": ua}));
        }
        Self::record_action(&mut inner, "start", wife_i18n::global().for_lang(wife_i18n::his().lang()).text(wife_i18n::PromptKey::HerpcStartAction).as_str());
        inner.tab = Some(tab);
        Ok(())
    }

    pub fn stop(&self) {
        let mut inner = self.inner.lock();
        if let Some(tab) = inner.tab.take() {
            let _ = tab.call("Browser.close", json!({}));
            tab.close();
            Self::record_action(&mut inner, "stop", wife_i18n::global().for_lang(wife_i18n::his().lang()).text(wife_i18n::PromptKey::HerpcStopAction).as_str());
        }
        inner.items.clear();
    }

    fn call_cdp(&self, method: &str, params: Value) -> Result<Value> {
        self.ensure_allowed()?;
        if !self.running() {
            self.start()?;
        }
        let inner = self.inner.lock();
        let Some(ref tab) = inner.tab else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcHerPcStartFailed));
        };
        tab.call(method, params)
    }

    fn settle(&self) {
        for _ in 0..10 {
            if let Ok(v) = self.call_cdp(
                "Runtime.evaluate",
                json!({"expression": "document.readyState", "returnByValue": true}),
            ) {
                if v.pointer("/result/value").and_then(|s| s.as_str()) == Some("complete") {
                    break;
                }
            }
            self.launcher.sleep(Duration::from_millis(100));
        }
    }

    pub fn open(&self, target: &str) -> Result<String> {
        self.ensure_allowed()?;
        let base = self.search_base.lock().clone();
        let url = resolve_open_url_with_search_base(target, base.as_deref())?;
        self.call_cdp("Page.navigate", json!({"url": url}))?;
        self.settle();
        let page = self.view()?;
        Self::record_action(&mut self.inner.lock(), "open", &url);
        Ok(if page.title.is_empty() { url } else { page.title })
    }

    pub fn view(&self) -> Result<PageView> {
        let got = self.call_cdp(
            "Runtime.evaluate",
            json!({"expression": LOOK_JS, "returnByValue": true}),
        )?;
        let val = got
            .pointer("/result/value")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let page: PageView = serde_json::from_value(val).unwrap_or_default();
        let mut inner = self.inner.lock();
        inner.items = page.items.clone();
        inner.last_title = page.title.clone();
        inner.last_url = page.url.clone();
        Ok(page)
    }

    pub fn describe(&self) -> Result<String> {
        let page = self.view()?;
        let items = page
            .items
            .iter()
            .enumerate()
            .map(|(i, it)| format!("{} {}", i + 1, it.label))
            .collect::<Vec<_>>()
            .join("; ");
        let words = if page.words.is_empty() {
            wife_i18n::global().her().text(wife_i18n::PromptKey::HerpcNoText).into_string()
        } else {
            page.words.clone()
        };
        let mut out = wife_i18n::global().her().fmt_herpc_page_summary(&page.title, &page.url, &words).into_string();
        if !items.is_empty() {
            out.push_str(wife_i18n::global().her().text(wife_i18n::PromptKey::HerpcClickableSep).as_str());
            out.push_str(&items);
        }
        Ok(out)
    }

    pub fn click(&self, item_1based: usize) -> Result<String> {
        self.ensure_allowed()?;
        let target = {
            let inner = self.inner.lock();
            if item_1based == 0 || item_1based > inner.items.len() {
                bail!("{}", wife_i18n::his().fmt_error_svc_her_pc_bad_item(&item_1based.to_string()));
            }
            inner.items[item_1based - 1].clone()
        };
        for kind in ["mouseMoved", "mousePressed", "mouseReleased"] {
            self.call_cdp(
                "Input.dispatchMouseEvent",
                json!({
                    "type": kind,
                    "x": target.x,
                    "y": target.y,
                    "button": "left",
                    "clickCount": 1
                }),
            )?;
        }
        self.settle();
        Self::record_action(&mut self.inner.lock(), "click", &target.label);
        Ok(target.label)
    }

    pub fn type_text(&self, text: &str, enter: bool) -> Result<()> {
        self.call_cdp("Input.insertText", json!({"text": text}))?;
        Self::record_action(&mut self.inner.lock(), "type", text);
        if enter {
            self.key("enter", 1)?;
        }
        Ok(())
    }

    pub fn key(&self, name: &str, times: usize) -> Result<()> {
        self.ensure_allowed()?;
        let Some((key, code, vk)) = cdp_key(name) else {
            bail!("{}", wife_i18n::his().fmt_error_svc_her_pc_bad_key(name));
        };
        let text = if name.eq_ignore_ascii_case("enter") {
            "\r"
        } else if key.len() == 1 {
            &key
        } else {
            ""
        };
        let count = times.clamp(1, 10);
        for _ in 0..count {
            let mut down = json!({
                "type": if text.is_empty() { "rawKeyDown" } else { "keyDown" },
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": vk,
            });
            if !text.is_empty() {
                down["text"] = json!(text);
            }
            self.call_cdp("Input.dispatchKeyEvent", down)?;
            self.call_cdp(
                "Input.dispatchKeyEvent",
                json!({
                    "type": "keyUp",
                    "key": key,
                    "code": code,
                    "windowsVirtualKeyCode": vk,
                }),
            )?;
            self.launcher.sleep(Duration::from_millis(50));
        }
        Self::record_action(&mut self.inner.lock(), "key", format!("{name} x{count}"));
        Ok(())
    }

    pub fn screenshot_base64(&self) -> Result<String> {
        let got = self.call_cdp(
            "Page.captureScreenshot",
            json!({"format": "jpeg", "quality": 70}),
        )?;
        let data = got
            .get("data")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        self.inner.lock().last_frame = data.as_bytes().to_vec();
        Ok(data)
    }

    pub fn status(&self) -> HerPcStatus {
        let inner = self.inner.lock();
        HerPcStatus {
            allowed: self.is_allowed(),
            running: inner.tab.as_ref().map(|t| t.is_alive()).unwrap_or(false),
            last_title: inner.last_title.clone(),
            last_url: inner.last_url.clone(),
            clickable_count: inner.items.len(),
            recent_actions: inner.actions.iter().cloned().collect(),
        }
    }
}

impl Drop for HerPc {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockTab {
        calls: Arc<Mutex<Vec<(String, Value)>>>,
        page: PageView,
    }

    impl HerPcTab for MockTab {
        fn call(&self, method: &str, params: Value) -> Result<Value> {
            self.calls.lock().push((method.to_string(), params.clone()));
            match method {
                "Browser.getVersion" => Ok(json!({"userAgent": "HeadlessChrome/130"})),
                "Runtime.evaluate" => {
                    let expr = params.get("expression").and_then(|v| v.as_str()).unwrap_or("");
                    if expr == "document.readyState" {
                        Ok(json!({"result": {"value": "complete"}}))
                    } else {
                        Ok(json!({"result": {"value": serde_json::to_value(&self.page)?}}))
                    }
                }
                _ => Ok(json!({})),
            }
        }
    }

    struct MockLauncher {
        calls: Arc<Mutex<Vec<(String, Value)>>>,
        page: PageView,
    }

    impl HerPcLauncher for MockLauncher {
        fn launch(&self, _folder: &Path) -> Result<Box<dyn HerPcTab>> {
            Ok(Box::new(MockTab {
                calls: self.calls.clone(),
                page: self.page.clone(),
            }))
        }
        fn sleep(&self, _dur: Duration) {}
    }

    #[test]
    fn test_her_pc_policy_gate_and_actions() {
        assert!(resolve_open_url("file:///C:/Windows/win.ini").is_err());
        assert_eq!(resolve_open_url("example.com/a").unwrap(), "https://example.com/a");
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/her_pc_cjk.json")).unwrap();
        let query = fx["search_query"].as_str().unwrap();
        let page_title = fx["page_title"].as_str().unwrap();
        let page_words = fx["page_words"].as_str().unwrap();
        let start_label = fx["start_game_label"].as_str().unwrap();
        let quoted_title = fx["quoted_title"].as_str().unwrap();
        let numbered_item = fx["numbered_item"].as_str().unwrap();
        assert!(resolve_open_url(query).unwrap().starts_with(SEARCH_BASE));

        let calls = Arc::new(Mutex::new(Vec::new()));
        let page = PageView {
            title: page_title.into(),
            url: "https://example.com".into(),
            words: page_words.into(),
            items: vec![PageItem {
                label: start_label.into(),
                x: 100.0,
                y: 200.0,
                menu: false,
            }],
        };

        let mut blocked_pol = PreferencePolicy::default();
        blocked_pol.her_pc_enabled = false;
        let pc = HerPc::with_launcher(
            PathBuf::from("her_pc_mock"),
            Arc::new(Mutex::new(blocked_pol)),
            Box::new(MockLauncher {
                calls: calls.clone(),
                page,
            }),
        );
        assert!(pc.open("example.com").is_err());
        assert!(calls.lock().is_empty());

        // Enable policy and exercise open / describe / click / key
        pc.set_policy(PreferencePolicy::default());
        assert_eq!(pc.open("example.com").unwrap(), page_title);
        let desc = pc.describe().unwrap();
        let _ = quoted_title;
        assert!(desc.contains(page_title));
        assert!(desc.contains(numbered_item));
        assert_eq!(pc.click(1).unwrap(), start_label);
        pc.key("enter", 1).unwrap();
        let st = pc.status();
        assert!(st.running);
        assert_eq!(st.clickable_count, 1);
        assert!(st.recent_actions.len() >= 3);
    }

    #[test]
    fn test_block_on_async_safe_in_current_thread_runtime() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let val = block_on_async(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
                Ok::<_, anyhow::Error>(42u32)
            })
            .unwrap();
            assert_eq!(val, 42);
        });

        let sync_val = block_on_async(async { Ok::<_, anyhow::Error>(7u32) }).unwrap();
        assert_eq!(sync_val, 7);
    }
}
