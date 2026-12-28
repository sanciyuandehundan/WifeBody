//! Structured web search with mandatory source provenance (`SEARCH_SOURCE_TAG`).
//!
//! Backends are injectable (off-screen Chrome CDP, HTTP JSON proxy, or test mock) so tests never
//! launch a real browser or hit the network. Never attempts to solve or bypass any CAPTCHA gate:
//! if Google returns `/sorry` or a CAPTCHA, gracefully falls back to Bing Search, and aborts
//! honestly if Bing is also blocked.

use anyhow::{bail, Result};
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio_tungstenite::tungstenite::Message;
use url::Url;

/// Mandatory provenance marker attached to every web search result so the model never confuses
/// web search facts with what she directly saw on his screen.
pub fn search_source_tag() -> String { wife_i18n::global().her().text(wife_i18n::PromptKey::SearchSourceTag).into_string() }

pub const MIN_INTERVAL_SECONDS: f64 = 3.0;
pub const CACHE_TTL_SECONDS: f64 = 6.0 * 3600.0;

#[derive(Debug, Clone, Deserialize)]
struct SuffixBlockRule {
    suffix: String,
    contains: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ExactSiteLabelRule {
    domain: String,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    i18n_key: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct SuffixSiteLabelRule {
    suffix: String,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    i18n_key: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct SearchConfig {
    #[serde(default)]
    blocked_domains: Vec<String>,
    #[serde(default)]
    blocked_domain_suffix_rules: Vec<SuffixBlockRule>,
    #[serde(default)]
    exact_site_labels: Vec<ExactSiteLabelRule>,
    #[serde(default)]
    suffix_site_labels: Vec<SuffixSiteLabelRule>,
    #[serde(default)]
    strip_domain_prefixes: Vec<String>,
}

fn search_config() -> &'static SearchConfig {
    static CFG: std::sync::OnceLock<SearchConfig> = std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        if let Ok(path) = std::env::var("WIFE_SEARCH_CONFIG") {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(parsed) = serde_json::from_str::<SearchConfig>(&raw) {
                    return parsed;
                }
            }
        }
        serde_json::from_str(include_str!("../../../../../resources/search_config.json"))
            .expect("valid embedded resources/search_config.json")
    })
}

fn resolve_site_label_entry(label: Option<&str>, i18n_key: Option<&str>) -> Option<String> {
    if let Some(key) = i18n_key {
        let her = wife_i18n::global().her();
        let pk = match key {
            "search_wiki" => Some(wife_i18n::PromptKey::SearchWiki),
            "search_moegirl" => Some(wife_i18n::PromptKey::SearchMoegirl),
            "search_bilibili" => Some(wife_i18n::PromptKey::SearchBilibili),
            "search_zhihu" => Some(wife_i18n::PromptKey::SearchZhihu),
            _ => None,
        };
        if let Some(pk) = pk {
            return Some(her.text(pk).into_string());
        }
    }
    label.map(str::to_owned)
}

pub const EXTRACT_SERP_JS: &str = r#"
(() => {
  const url = location.href;
  const title = document.title || '';
  const bodyText = (document.body && document.body.innerText) ? document.body.innerText : '';
  const bodyLower = bodyText.toLowerCase();
  const isSorry = url.includes('/sorry') || bodyLower.includes('unusual traffic') || bodyLower.includes('recaptcha') || bodyLower.includes('captcha');
  if (isSorry) {
    return { blocked: true, reason: 'google_sorry_or_captcha', url, title, items: [] };
  }
  const items = [];
  const seen = new Set();
  for (const h3 of document.querySelectorAll('h3')) {
    const a = h3.closest('a');
    if (!a || !a.href || !a.href.startsWith('http')) continue;
    if (a.href.includes('google.com/search')) continue;
    if (seen.has(a.href)) continue;
    seen.add(a.href);
    const box = h3.closest('div.MjjYud, div.g, div[data-hveid]') || h3.parentElement?.parentElement;
    let snippet = '';
    if (box) {
      const sp = box.querySelector('div.VwiC3b, span.aCOpRe, div[data-sncf]');
      snippet = sp ? sp.innerText.trim() : box.innerText.replace(h3.innerText, '').trim();
    }
    items.push({ title: h3.innerText.trim(), url: a.href, snippet });
    if (items.length >= 6) break;
  }
  return { blocked: false, url, title, items };
})()
"#;

pub const EXTRACT_BING_SERP_JS: &str = r#"
(() => {
  const url = location.href;
  const title = document.title || '';
  const bodyText = (document.body && document.body.innerText) ? document.body.innerText : '';
  const bodyLower = bodyText.toLowerCase();
  const isBlocked = (bodyLower.includes('captcha') || bodyLower.includes('are you a robot') || bodyLower.includes('verify you are human')) && !document.querySelector('li.b_algo h2 a');
  if (isBlocked) {
    return { blocked: true, reason: 'bing_captcha', url, title, items: [] };
  }
  const items = [];
  const seen = new Set();
  for (const li of document.querySelectorAll('li.b_algo')) {
    const a = li.querySelector('h2 a');
    if (!a || !a.href || !a.href.startsWith('http')) continue;
    if (seen.has(a.href)) continue;
    seen.add(a.href);
    const sp = li.querySelector('.b_caption p, .b_algoSlug, p');
    const snippet = sp ? sp.innerText.trim() : '';
    items.push({ title: (a.innerText || '').trim(), url: a.href, snippet });
    if (items.length >= 6) break;
  }
  return { blocked: false, url, title, items };
})()
"#;

#[derive(Debug, Error)]
pub enum SearchError {
    #[error("search verification challenge ({0})")]
    Blocked(String),
    #[error("{0}")]
    Backend(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RawSearchItem {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub snippet: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RawSearchPage {
    #[serde(default)]
    pub blocked: bool,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub items: Vec<RawSearchItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub domain: String,
    pub site: String,
    pub snippet: String,
    /// Always [`SEARCH_SOURCE_TAG`] (localized web-search provenance tag).
    pub source_tag: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchResult {
    pub query: String,
    /// Always [`SEARCH_SOURCE_TAG`] (localized web-search provenance tag).
    pub source_tag: String,
    pub hits: Vec<SearchHit>,
}

impl SearchResult {
    /// Formats structured results for model context with explicit [`SEARCH_SOURCE_TAG`] provenance.
    pub fn format_for_model(&self) -> String {
        if self.hits.is_empty() {
            return wife_i18n::global().her().fmt_search_empty(&self.query, &self.source_tag).into_string();
        }
        let mut lines = vec![wife_i18n::global().her().fmt_search_header(&self.query, &self.source_tag).into_string()];
        for (idx, h) in self.hits.iter().enumerate() {
            let sep = wife_i18n::global().her().text(wife_i18n::PromptKey::WireSourceSeparator).into_string();
            let mut line = format!("{}. [{}{sep}{}] {}", idx + 1, h.source_tag, h.site, h.title);
            if !h.snippet.is_empty() {
                line.push_str(wife_i18n::global().her().text(wife_i18n::PromptKey::WireExcerptSeparator).as_str());
                line.push_str(&h.snippet);
            }
            lines.push(line);
        }
        lines.join("\n")
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn unwrap_google_url(raw_url: &str) -> String {
    let Ok(parsed) = Url::parse(raw_url) else {
        return raw_url.to_string();
    };
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    if host.ends_with("google.com") && matches!(parsed.path(), "/goto" | "/url") {
        for (k, v) in parsed.query_pairs() {
            if (k == "url" || k == "q") && (v.starts_with("http://") || v.starts_with("https://")) {
                return v.into_owned();
            }
        }
    }
    raw_url.to_string()
}

pub fn site_label(raw_url: &str) -> (String, String) {
    let cfg = search_config();
    let domain = Url::parse(raw_url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .unwrap_or_default();
    for rule in &cfg.exact_site_labels {
        if rule.domain.eq_ignore_ascii_case(&domain) {
            if let Some(label) = resolve_site_label_entry(rule.label.as_deref(), rule.i18n_key.as_deref()) {
                return (domain, label);
            }
        }
    }
    for rule in &cfg.suffix_site_labels {
        if domain.ends_with(&rule.suffix) {
            if let Some(label) = resolve_site_label_entry(rule.label.as_deref(), rule.i18n_key.as_deref()) {
                return (domain, label);
            }
        }
    }
    let mut clean = domain.as_str();
    for pfx in &cfg.strip_domain_prefixes {
        if let Some(rest) = clean.strip_prefix(pfx.as_str()) {
            clean = rest;
        }
    }
    let label = if clean.is_empty() {
        wife_i18n::global().her().text(wife_i18n::PromptKey::SearchWebpage).into_string()
    } else {
        clean.to_string()
    };
    (domain, label)
}

fn is_domain_blocked(domain: &str) -> bool {
    let cfg = search_config();
    if cfg.blocked_domains.iter().any(|d| d.eq_ignore_ascii_case(domain)) {
        return true;
    }
    cfg.blocked_domain_suffix_rules
        .iter()
        .any(|r| domain.ends_with(&r.suffix) && domain.contains(&r.contains))
}

/// Filter out configured blocked domains, duplicates, and empty entries, attaching [`SEARCH_SOURCE_TAG`].
pub fn filter_hits(raw_items: &[RawSearchItem]) -> Vec<SearchHit> {
    let mut hits = Vec::new();
    let mut seen_urls = HashSet::new();
    for item in raw_items {
        let url = unwrap_google_url(item.url.trim());
        if url.is_empty() || seen_urls.contains(&url) {
            continue;
        }
        let (domain, site) = site_label(&url);
        if is_domain_blocked(&domain) {
            continue;
        }
        let title = collapse_ws(&item.title);
        let snippet = collapse_ws(&item.snippet);
        if title.is_empty() && snippet.is_empty() {
            continue;
        }
        seen_urls.insert(url.clone());
        hits.push(SearchHit {
            title,
            url,
            domain,
            site,
            snippet,
            source_tag: search_source_tag(),
        });
    }
    hits
}

#[cfg(windows)]
fn query_windows_app_paths_chrome() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    const HKEY_CURRENT_USER: isize = -2_147_483_647; // 0x80000001
    const HKEY_LOCAL_MACHINE: isize = -2_147_483_646; // 0x80000002
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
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
    let subkey: Vec<u16> = "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\chrome.exe\0"
        .encode_utf16()
        .collect();
    for root in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        let mut size: u32 = 0;
        let rc = unsafe {
            RegGetValueW(
                root,
                subkey.as_ptr(),
                std::ptr::null(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut size,
            )
        };
        if rc == 0 && size >= 2 {
            let mut buf = vec![0u16; (size as usize).div_ceil(2)];
            let rc2 = unsafe {
                RegGetValueW(
                    root,
                    subkey.as_ptr(),
                    std::ptr::null(),
                    RRF_RT_REG_SZ,
                    std::ptr::null_mut(),
                    buf.as_mut_ptr() as *mut u8,
                    &mut size,
                )
            };
            if rc2 == 0 {
                let nul = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                let raw = OsString::from_wide(&buf[..nul]);
                let candidate = PathBuf::from(raw.to_string_lossy().trim().trim_matches('"'));
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Discover Chrome dynamically via explicit env/config -> Windows `App Paths` registry ->
/// `%LOCALAPPDATA%` / `%PROGRAMFILES%` / `%PROGRAMFILES(X86)%` -> `PATH` (zero hardcoded drive paths).
pub fn find_chrome() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("WIFE_CHROME_PATH") {
        let p = PathBuf::from(explicit.trim().trim_matches('"'));
        if p.is_file() {
            return Some(p);
        }
    }
    #[cfg(windows)]
    if let Some(reg_path) = query_windows_app_paths_chrome() {
        return Some(reg_path);
    }
    for env_key in ["LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"] {
        if let Ok(base) = std::env::var(env_key) {
            let candidate = PathBuf::from(base)
                .join("Google")
                .join("Chrome")
                .join("Application")
                .join("chrome.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for bin in ["chrome.exe", "google-chrome", "chromium"] {
                let candidate = dir.join(bin);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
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

pub trait SearchBackend: Send + Sync {
    fn query(&self, query: &str) -> Result<RawSearchPage>;
    /// Optional graceful fallback query (e.g. Bing when Google returns `/sorry` or CAPTCHA).
    fn query_fallback(&self, _query: &str) -> Option<Result<RawSearchPage>> {
        None
    }
    fn close(&self) {}
}

/// Off-screen Chrome CDP search backend.
pub struct ChromeCdpBackend {
    chrome_exe: Option<PathBuf>,
    profile_dir: PathBuf,
    fixed_port: Option<u16>,
    state: Mutex<Option<(Child, u16)>>,
}

impl ChromeCdpBackend {
    pub fn new(chrome_exe: Option<PathBuf>, profile_dir: PathBuf, fixed_port: Option<u16>) -> Self {
        Self {
            chrome_exe: chrome_exe.or_else(find_chrome),
            profile_dir,
            fixed_port,
            state: Mutex::new(None),
        }
    }

    pub fn build_launch_args(&self, port: u16) -> Result<(PathBuf, Vec<String>)> {
        let Some(ref exe) = self.chrome_exe else {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcChromeNotFound));
        };
        let args = vec![
            format!("--remote-debugging-port={port}"),
            format!("--user-data-dir={}", self.profile_dir.display()),
            "--no-first-run".into(),
            "--no-default-browser-check".into(),
            "--disable-extensions".into(),
            "--lang=zh-CN".into(),
            "--window-position=-2400,-2400".into(),
            "--window-size=1280,800".into(),
            "about:blank".into(),
        ];
        Ok((exe.clone(), args))
    }

    fn free_port() -> Result<u16> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        Ok(listener.local_addr()?.port())
    }

    fn ensure_browser(&self) -> Result<u16> {
        let mut guard = self.state.lock();
        if let Some((ref mut child, port)) = *guard {
            if child.try_wait()?.is_none() {
                return Ok(port);
            }
        }
        *guard = None;
        let port = match self.fixed_port {
            Some(p) => p,
            None => Self::free_port()?,
        };
        let (exe, args) = self.build_launch_args(port)?;
        if !exe.is_file() {
            bail!("{}", wife_i18n::his().fmt_error_svc_chrome_path_missing(&exe.display().to_string()));
        }
        std::fs::create_dir_all(&self.profile_dir)?;
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd.spawn()?;
        *guard = Some((child, port));
        Ok(port)
    }

    async fn query_cdp_async(port: u16, query: &str, use_bing: bool) -> Result<RawSearchPage> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(3))
            .build()?;
        let deadline = Instant::now() + Duration::from_secs(12);
        let ws_url = loop {
            if let Ok(resp) = http.get(format!("http://127.0.0.1:{port}/json/list")).send().await {
                if let Ok(pages) = resp.json::<Vec<Value>>().await {
                    if let Some(ws) = pages.iter().find_map(|p| {
                        (p.get("type").and_then(|v| v.as_str()) == Some("page"))
                            .then(|| p.get("webSocketDebuggerUrl").and_then(|v| v.as_str()))
                            .flatten()
                            .map(str::to_string)
                    }) {
                        break ws;
                    }
                }
            }
            if Instant::now() >= deadline {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcChromePortTimeout));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        };

        let (search_url, extract_js) = if use_bing {
            let mut u = Url::parse("https://www.bing.com/search")?;
            u.query_pairs_mut()
                .append_pair("q", query)
                .append_pair("setlang", "zh-Hans");
            (u, EXTRACT_BING_SERP_JS)
        } else {
            let mut u = Url::parse("https://www.google.com/search")?;
            u.query_pairs_mut()
                .append_pair("q", query)
                .append_pair("hl", "zh-CN")
                .append_pair("num", "6");
            (u, EXTRACT_SERP_JS)
        };

        let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url).await?;
        let mut seq = 0u64;
        async fn send_cdp<S>(ws: &mut S, seq: &mut u64, method: &str, params: Value) -> Result<Value>
        where
            S: SinkExt<Message> + StreamExt<Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
            S::Error: std::fmt::Display,
        {
            *seq += 1;
            let id = *seq;
            let req = json!({"id": id, "method": method, "params": params}).to_string();
            ws.send(Message::Text(req.into()))
                .await
                .map_err(|e| anyhow::anyhow!("CDP send failed: {e}"))?;
            let timeout = Instant::now() + Duration::from_secs(15);
            while Instant::now() < timeout {
                let rem = timeout.saturating_duration_since(Instant::now());
                let msg = tokio::time::timeout(rem, ws.next())
                    .await
                    .map_err(|_| anyhow::anyhow!("Chrome CDP timeout on {method}"))?;
                let Some(Ok(frame)) = msg else {
                    bail!("Chrome CDP closed on {method}");
                };
                if let Message::Text(txt) = frame {
                    if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                        if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                            if let Some(err) = val.get("error") {
                                bail!("Chrome CDP error on {method}: {err}");
                            }
                            return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                        }
                    }
                }
            }
            bail!("Chrome CDP timeout on {method}")
        }

        let _ = send_cdp(&mut ws, &mut seq, "Page.enable", json!({})).await?;
        let _ = send_cdp(
            &mut ws,
            &mut seq,
            "Page.navigate",
            json!({"url": search_url.as_str()}),
        )
        .await?;

        let mut last = RawSearchPage::default();
        for _ in 0..25 {
            tokio::time::sleep(Duration::from_millis(350)).await;
            let ev = send_cdp(
                &mut ws,
                &mut seq,
                "Runtime.evaluate",
                json!({"expression": extract_js, "returnByValue": true}),
            )
            .await?;
            if let Some(val) = ev.pointer("/result/value") {
                if let Ok(page) = serde_json::from_value::<RawSearchPage>(val.clone()) {
                    let done = page.blocked || !page.items.is_empty();
                    last = page;
                    if done {
                        return Ok(last);
                    }
                }
            }
        }
        Ok(last)
    }
}

impl SearchBackend for ChromeCdpBackend {
    fn query(&self, query: &str) -> Result<RawSearchPage> {
        let port = self.ensure_browser()?;
        let q = query.to_string();
        let res = block_on_async(async move { Self::query_cdp_async(port, &q, false).await });
        if res.is_err() {
            self.close();
        }
        res
    }

    fn query_fallback(&self, query: &str) -> Option<Result<RawSearchPage>> {
        let port = match self.ensure_browser() {
            Ok(p) => p,
            Err(e) => return Some(Err(e)),
        };
        let q = query.to_string();
        let res = block_on_async(async move { Self::query_cdp_async(port, &q, true).await });
        if res.is_err() {
            self.close();
        }
        Some(res)
    }

    fn close(&self) {
        if let Some((mut child, _)) = self.state.lock().take() {
            let pid = child.id();
            wife_core::proc::kill_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChromeCdpBackend {
    fn drop(&mut self) {
        self.close();
    }
}

/// Optional HTTP JSON search backend (e.g. local Playwright/SearXNG bridge).
pub struct HttpJsonSearchBackend {
    endpoint: String,
    http: reqwest::Client,
}

impl HttpJsonSearchBackend {
    pub fn new(endpoint: impl Into<String>, timeout_secs: u64) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            endpoint: endpoint.into(),
            http,
        }
    }
}

impl SearchBackend for HttpJsonSearchBackend {
    fn query(&self, query: &str) -> Result<RawSearchPage> {
        let endpoint = self.endpoint.clone();
        let http = self.http.clone();
        let q = query.to_string();
        let fut = async move {
            let resp = http
                .get(&endpoint)
                .query(&[("q", q.as_str())])
                .send()
                .await?
                .error_for_status()?;
            let page: RawSearchPage = resp.json().await?;
            Ok::<_, anyhow::Error>(page)
        };
        block_on_async(fut)
    }
}

/// Thread-safe structured web search client with rate limiting, TTL caching, graceful Bing
/// fallback on Google CAPTCHA/empty SERP, and mandatory [`SEARCH_SOURCE_TAG`] provenance tagging.
pub struct ChromeGoogleSearch {
    backend: Box<dyn SearchBackend>,
    fallback_backend: Option<Box<dyn SearchBackend>>,
    min_interval: Duration,
    cache_ttl: Duration,
    state: Mutex<SearchState>,
}

#[derive(Default)]
struct SearchState {
    last_query_at: Option<Instant>,
    cache: HashMap<String, (Instant, Vec<SearchHit>)>,
}

impl ChromeGoogleSearch {
    pub fn new(profile_dir: PathBuf) -> Self {
        Self::with_backend(
            Box::new(ChromeCdpBackend::new(None, profile_dir, None)),
            Duration::from_secs_f64(MIN_INTERVAL_SECONDS),
            Duration::from_secs_f64(CACHE_TTL_SECONDS),
        )
    }

    pub fn with_backend(
        backend: Box<dyn SearchBackend>,
        min_interval: Duration,
        cache_ttl: Duration,
    ) -> Self {
        Self {
            backend,
            fallback_backend: None,
            min_interval,
            cache_ttl,
            state: Mutex::new(SearchState::default()),
        }
    }

    pub fn with_fallback_backend(
        backend: Box<dyn SearchBackend>,
        fallback_backend: Box<dyn SearchBackend>,
        min_interval: Duration,
        cache_ttl: Duration,
    ) -> Self {
        Self {
            backend,
            fallback_backend: Some(fallback_backend),
            min_interval,
            cache_ttl,
            state: Mutex::new(SearchState::default()),
        }
    }

    pub fn default_profile_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("chrome_search_profile")
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<SearchResult> {
        let clean = collapse_ws(query);
        if clean.is_empty() || limit == 0 {
            return Ok(SearchResult {
                query: clean,
                source_tag: search_source_tag(),
                hits: Vec::new(),
            });
        }
        let key = clean.to_lowercase();
        let wait_dur = {
            let mut st = self.state.lock();
            let now = Instant::now();
            if let Some((ts, cached)) = st.cache.get(&key) {
                if now.duration_since(*ts) < self.cache_ttl {
                    return Ok(SearchResult {
                        query: clean,
                        source_tag: search_source_tag(),
                        hits: cached.iter().take(limit).cloned().collect(),
                    });
                }
            }
            if let Some(last) = st.last_query_at {
                let target = last + self.min_interval;
                if target > now {
                    st.last_query_at = Some(target);
                    Some(target.duration_since(now))
                } else {
                    st.last_query_at = Some(now);
                    None
                }
            } else {
                st.last_query_at = Some(now);
                None
            }
        };

        if let Some(dur) = wait_dur {
            std::thread::sleep(dur);
        }

        let raw_res = self.backend.query(&clean);
        {
            let mut st = self.state.lock();
            let finished = Instant::now();
            if st.last_query_at.map(|t| finished > t).unwrap_or(true) {
                st.last_query_at = Some(finished);
            }
        }
        let raw = raw_res?;
        let primary_hits = if raw.blocked {
            Vec::new()
        } else {
            filter_hits(&raw.items)
        };

        let hits = if !raw.blocked && !primary_hits.is_empty() {
            primary_hits
        } else {
            // Gracefully fall back to Bing Search when Google hits `/sorry` / CAPTCHA or returns no hits.
            let fallback_opt = match self.fallback_backend {
                Some(ref fb) => Some(fb.query(&clean)),
                None => self.backend.query_fallback(&clean),
            };
            match fallback_opt {
                Some(Ok(fb_raw)) => {
                    if fb_raw.blocked {
                        return Err(SearchError::Blocked(if fb_raw.reason.is_empty() {
                            "captcha".into()
                        } else {
                            fb_raw.reason
                        })
                        .into());
                    }
                    filter_hits(&fb_raw.items)
                }
                Some(Err(err)) => {
                    if raw.blocked {
                        return Err(SearchError::Blocked(if raw.reason.is_empty() {
                            "captcha".into()
                        } else {
                            raw.reason
                        })
                        .into());
                    }
                    return Err(err);
                }
                None => {
                    if raw.blocked {
                        return Err(SearchError::Blocked(if raw.reason.is_empty() {
                            "captcha".into()
                        } else {
                            raw.reason
                        })
                        .into());
                    }
                    primary_hits
                }
            }
        };
        {
            let mut st = self.state.lock();
            st.cache.insert(key, (Instant::now(), hits.clone()));
        }
        Ok(SearchResult {
            query: clean,
            source_tag: search_source_tag(),
            hits: hits.into_iter().take(limit).collect(),
        })
    }

    pub fn close(&self) {
        self.backend.close();
        if let Some(ref fb) = self.fallback_backend {
            fb.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct MockSearchBackend {
        page: RawSearchPage,
        calls: Arc<AtomicUsize>,
    }

    impl SearchBackend for MockSearchBackend {
        fn query(&self, _query: &str) -> Result<RawSearchPage> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.page.clone())
        }
    }

    #[test]
    fn test_search_tags_source_filters_baike_and_caches() {
        let calls = Arc::new(AtomicUsize::new(0));
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/chrome_search_cjk.json")).unwrap();
        let touhou_title = fx["touhou_title"].as_str().unwrap();
        let source_tag = search_source_tag();
        let moegirl_site = fx["moegirl_site"].as_str().unwrap();
        let page = RawSearchPage {
            blocked: false,
            items: vec![
                RawSearchItem {
                    title: "Example Wiki Entry".into(),
                    url: "https://baike.baidu.com/item/test".into(),
                    snippet: fx["filtered_snippet"].as_str().unwrap().into(),
                },
                RawSearchItem {
                    title: touhou_title.into(),
                    url: "https://www.google.com/url?q=https://zh.moegirl.org.cn/Touhou".into(),
                    snippet: fx["touhou_snippet"].as_str().unwrap().into(),
                },
            ],
            ..Default::default()
        };

        let client = ChromeGoogleSearch::with_backend(
            Box::new(MockSearchBackend {
                page,
                calls: calls.clone(),
            }),
            Duration::ZERO,
            Duration::from_secs(60),
        );

        let res = client.search(touhou_title, 4).unwrap();
        assert_eq!(res.source_tag, source_tag);
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].site, moegirl_site);
        assert_eq!(res.hits[0].url, "https://zh.moegirl.org.cn/Touhou");
        assert_eq!(res.hits[0].source_tag, source_tag);
        let rendered = res.format_for_model();
        assert!(rendered.contains(&source_tag));
        assert!(rendered.contains(moegirl_site));

        // Second query hits cache (backend still called once)
        let res2 = client.search(touhou_title, 4).unwrap();
        assert_eq!(res2.hits.len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_captcha_aborts_honestly() {
        let calls = Arc::new(AtomicUsize::new(0));
        let client = ChromeGoogleSearch::with_backend(
            Box::new(MockSearchBackend {
                page: RawSearchPage {
                    blocked: true,
                    reason: "google_sorry_or_captcha".into(),
                    ..Default::default()
                },
                calls: calls.clone(),
            }),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        let err = client.search("rust", 4).unwrap_err();
        assert!(err.to_string().contains("verification challenge"));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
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
                Ok::<_, anyhow::Error>("safe".to_string())
            })
            .unwrap();
            assert_eq!(val, "safe");
        });

        let sync_val = block_on_async(async { Ok::<_, anyhow::Error>(99usize) }).unwrap();
        assert_eq!(sync_val, 99);
    }

    #[test]
    fn test_search_releases_state_lock_during_slow_backend_io() {
        struct SlowBackend {
            started: Arc<std::sync::atomic::AtomicBool>,
        }
        impl SearchBackend for SlowBackend {
            fn query(&self, q: &str) -> Result<RawSearchPage> {
                if q == "slow-query" {
                    self.started.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(200));
                }
                let fx: serde_json::Value =
                    serde_json::from_str(include_str!("../../../tests/fixtures/chrome_search_cjk.json")).unwrap();
                Ok(RawSearchPage {
                    blocked: false,
                    items: vec![RawSearchItem {
                        title: format!("{}{q}", fx["result_prefix"].as_str().unwrap()),
                        url: format!("https://example.org/{q}"),
                        snippet: fx["summary_snippet"].as_str().unwrap().into(),
                    }],
                    ..Default::default()
                })
            }
        }

        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let client = Arc::new(ChromeGoogleSearch::with_backend(
            Box::new(SlowBackend {
                started: Arc::clone(&started),
            }),
            Duration::ZERO,
            Duration::from_secs(60),
        ));

        // Warm up cache entry.
        let warm = client.search("cached-query", 4).unwrap();
        assert_eq!(warm.hits.len(), 1);

        let c_bg = Arc::clone(&client);
        let bg = std::thread::spawn(move || c_bg.search("slow-query", 4).unwrap());

        while !started.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }

        // While the slow query is running, cached lookups must return immediately without blocking 200 ms on the state lock.
        let t0 = Instant::now();
        let fast = client.search("cached-query", 4).unwrap();
        assert_eq!(fast.hits.len(), 1);
        assert!(
            t0.elapsed() < Duration::from_millis(120),
            "cached search blocked on state lock: {:?}",
            t0.elapsed()
        );
        let slow = bg.join().unwrap();
        assert_eq!(slow.hits.len(), 1);
    }

    #[test]
    fn test_google_blocked_falls_back_to_bing_preserving_source_tag_and_baike_filter() {
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let bing_calls = Arc::new(AtomicUsize::new(0));

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/chrome_search_cjk.json")).unwrap();
        let must_block = fx["must_block_snippet"].as_str().unwrap();
        let source_tag = search_source_tag();
        let bing_page = RawSearchPage {
            blocked: false,
            items: vec![
                RawSearchItem {
                    title: "Rust Reference Wiki".into(),
                    url: "https://baike.baidu.com/item/Rust".into(),
                    snippet: must_block.into(),
                },
                RawSearchItem {
                    title: fx["rust_jingyan_title"].as_str().unwrap().into(),
                    url: "https://jingyan.baidu.com/article/rust".into(),
                    snippet: must_block.into(),
                },
                RawSearchItem {
                    title: "The Rust Programming Language".into(),
                    url: "https://github.com/rust-lang/rust".into(),
                    snippet: "A language empowering everyone to build reliable software.".into(),
                },
            ],
            ..Default::default()
        };

        let client = ChromeGoogleSearch::with_fallback_backend(
            Box::new(MockSearchBackend {
                page: RawSearchPage {
                    blocked: true,
                    reason: "google_sorry_or_captcha".into(),
                    ..Default::default()
                },
                calls: Arc::clone(&primary_calls),
            }),
            Box::new(MockSearchBackend {
                page: bing_page,
                calls: Arc::clone(&bing_calls),
            }),
            Duration::ZERO,
            Duration::from_secs(60),
        );

        let res = client.search("rust lang", 4).unwrap();
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(bing_calls.load(Ordering::SeqCst), 1);
        assert_eq!(res.source_tag, search_source_tag());
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].site, "GitHub");
        assert_eq!(res.hits[0].source_tag, search_source_tag());
        assert!(res.format_for_model().contains(&source_tag));

        // If Bing is also blocked, honestly return SearchError::Blocked
        let both_blocked = ChromeGoogleSearch::with_fallback_backend(
            Box::new(MockSearchBackend {
                page: RawSearchPage {
                    blocked: true,
                    reason: "google_sorry_or_captcha".into(),
                    ..Default::default()
                },
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            Box::new(MockSearchBackend {
                page: RawSearchPage {
                    blocked: true,
                    reason: "bing_captcha".into(),
                    ..Default::default()
                },
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        let err = both_blocked.search("rust", 4).unwrap_err();
        assert!(err.to_string().contains("bing_captcha"));
    }

    #[test]
    fn external_search_config_filters_domains_and_preserves_full_snippets() {
        let cfg = search_config();
        assert!(!cfg.blocked_domains.is_empty());
        assert!(!cfg.exact_site_labels.is_empty());
        assert_eq!(site_label("https://github.com/rust-lang/rust").1, "GitHub");
        assert!(is_domain_blocked("baike.baidu.com"));
        assert!(!is_domain_blocked("docs.rs"));

        let long_snippet = "alpha beta gamma ".repeat(30); // > 500 chars
        assert!(long_snippet.chars().count() > 260);
        let page = RawSearchPage {
            items: vec![RawSearchItem {
                title: "Long Snippet Test".into(),
                url: "https://docs.rs/anyhow/latest".into(),
                snippet: long_snippet.clone(),
            }],
            ..Default::default()
        };
        let client = ChromeGoogleSearch::with_backend(
            Box::new(MockSearchBackend {
                page,
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        let res = client.search("anyhow", 4).unwrap();
        assert_eq!(res.hits.len(), 1);
        assert!(
            res.hits[0].snippet.chars().count() > 260,
            "snippet must not be clipped by a 260-char scissor"
        );
    }
}
